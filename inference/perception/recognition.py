"""OWLv2 detection and optional box-prompted SAM masks from the lab services."""

from __future__ import annotations

import base64
from importlib import import_module
from io import BytesIO
import pickle

import numpy as np
from PIL import Image

from ._http import encode_rgb, post_json
from .services import Detection


class _MaskUnpickler(pickle.Unpickler):
    """Read the legacy SAM endpoint's NumPy masks with a limited global allowlist."""

    def find_class(self, module: str, name: str):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        core = "numpy._core" if hasattr(np, "_core") else "numpy.core"
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return import_module(f"{core}.multiarray")._reconstruct
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return import_module(f"{core}.numeric")._frombuffer
        raise pickle.UnpicklingError(f"Unsupported SAM mask global {module}.{name}")


def _decode_mask(encoded: str, shape: tuple[int, int]) -> np.ndarray:
    data = base64.b64decode(encoded, validate=True)
    raw = np.asarray(_MaskUnpickler(BytesIO(data)).load())
    if raw.ndim > 2:
        raw = raw.squeeze()
    if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "bfiu":
        raise ValueError("SAM must return a numeric or boolean 2-D mask")
    mask = raw > 0
    if mask.shape != shape:
        height, width = shape
        mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST))
    return mask


def request_sam_masks(
    encoded_image: str, boxes: list[np.ndarray], shape: tuple[int, int], *, url: str, timeout: float,
) -> list[np.ndarray]:
    """Request one mask per pixel-space XYXY box."""
    results = post_json(url, {
        "image": encoded_image,
        "bboxes": [[np.rint(box).astype(int).tolist()] for box in boxes],
        "return_best": True,
    }, timeout)["result"]
    if len(results) != len(boxes):
        raise ValueError(f"SAM returned {len(results)} masks for {len(boxes)} boxes")
    return [_decode_mask(item["segmentation"], shape) for item in results]


def _iou(box: np.ndarray, other: np.ndarray) -> float:
    intersection = np.maximum(0, np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])).prod()
    union = (box[2:] - box[:2]).prod() + (other[2:] - other[:2]).prod() - intersection
    return float(intersection / union)


class OWLv2Recognizer:
    """Detect configured object names and optionally get a remote mask for each retained box."""

    def __init__(
        self, url: str, text_queries: list[str], *, sam_url: str | None = None, timeout: float = 60,
        confidence_threshold: float = 0.15, nms_iou_threshold: float = 0.5, max_box_area_fraction: float = 0.25,
    ):
        if isinstance(text_queries, str) or not text_queries or any(not query.strip() for query in text_queries):
            raise ValueError("OWLv2 requires a list of nonempty text queries")
        if not url.strip() or not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("OWLv2 requires a URL and a positive timeout")
        if not (0 <= confidence_threshold <= 1 and 0 <= nms_iou_threshold <= 1 and 0 < max_box_area_fraction <= 1):
            raise ValueError("Invalid OWLv2 confidence, NMS IoU or box area threshold")
        self.url = url
        self.text_queries = [query.strip() for query in text_queries]
        self.sam_url = sam_url
        self.timeout = timeout
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_box_area_fraction = max_box_area_fraction

    def recognize(self, rgb: np.ndarray) -> list[Detection]:
        encoded = encode_rgb(rgb)
        result = post_json(self.url, {
            "text_queries": self.text_queries,
            "image": encoded,
            "bbox_score_top_k": 20,
            "bbox_conf_threshold": self.confidence_threshold,
        }, self.timeout)
        labels, boxes, scores = (result.get(key, []) for key in ("box_names", "bboxes", "scores"))
        if not len(labels) == len(boxes) == len(scores):
            raise ValueError("OWLv2 returned inconsistent labels, boxes and scores")
        candidates = []
        for label, box, score in zip(labels, boxes, scores):
            box = np.asarray(box, dtype=np.float64)
            score = float(score)
            if box.shape != (4,) or not np.isfinite(box).all() or not np.isfinite(score):
                raise ValueError("OWLv2 returned an invalid box or score")
            box = np.clip(box, 0, 1)
            extent = box[2:] - box[:2]
            if (extent > 0).all() and extent.prod() <= self.max_box_area_fraction and score >= self.confidence_threshold:
                candidates.append(Detection(str(label), box, score, None))

        kept = []
        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
            if not any(
                candidate.name == other.name and _iou(candidate.box_xyxy, other.box_xyxy) > self.nms_iou_threshold
                for other in kept
            ):
                kept.append(candidate)

        height, width = rgb.shape[:2]
        pixel_scale = [width, height, width, height]
        pixel_limit = [width - 1, height - 1, width - 1, height - 1]
        for detection in kept:
            detection.box_xyxy = np.minimum(detection.box_xyxy * pixel_scale, pixel_limit)
        if self.sam_url and kept:
            masks = request_sam_masks(
                encoded, [item.box_xyxy for item in kept], (height, width), url=self.sam_url, timeout=self.timeout,
            )
            for detection, mask in zip(kept, masks):
                detection.mask = mask
        return kept
