"""Local SAM 3 object masks for FoundationPose's registration and re-registration.

A service round trip is too slow mid-grasp, so the mask a (re-)registration needs comes from SAM 3 on the local GPU. A
box prompt gives the single object inside the box (SAM 3's interactive instance task, SAM 1 style); a text prompt
gives SAM 3's best-scoring detection of the concept; both together give the text detection that overlaps the box most
(the recognition service's name and the object's last box). Runs in the SAM 3 venv (torch, numpy < 2), as its own
process next to the rest of the loop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


class Segmenter:
    """SAM 3 image model with its interactive instance head, bfloat16 autocast on the GPU."""

    def __init__(self, checkpoint_dir: str, device: str = "cuda"):
        """Loads the model.

        Args:
            checkpoint_dir: Directory of SAM 3's ``sam3.pt``.
            device: Torch device of the model.
        """
        self.device = torch.device(device)
        model = build_sam3_image_model(
            device=str(self.device),
            checkpoint_path=str(Path(checkpoint_dir) / "sam3.pt"),
            load_from_HF=False,
            enable_inst_interactivity=True,
        )
        self.model = model.to(self.device).eval()
        self.processor = Sam3Processor(self.model, device=str(self.device))

    def segment(
        self, rgb: np.ndarray, *, box_xyxy: np.ndarray | None = None, text: str | None = None
    ) -> np.ndarray:
        """The object's mask in one image.

        Args:
            rgb: Image (H, W, 3) uint8, RGB.
            box_xyxy: Box (x_min, y_min, x_max, y_max) [px] around the object.
            text: The object's name.

        Returns:
            Mask (H, W) bool; all False when a text prompt finds no matching detection.
        """
        if box_xyxy is None and text is None:
            raise ValueError("segment needs a box, a text prompt or both.")
        image = torch.from_numpy(np.array(rgb, dtype=np.uint8)).permute(2, 0, 1)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            if text is None:
                box = np.asarray(box_xyxy, dtype=np.float32)
                masks, _, _ = self.model.predict_inst(state, box=box, multimask_output=False)
                return masks[0] > 0.5
            state = self.processor.set_text_prompt(prompt=text, state=state)
            masks, boxes, scores = state["masks"][:, 0], state["boxes"].float(), state["scores"].float()
            if len(scores) == 0:
                return np.zeros(rgb.shape[:2], dtype=bool)
            if box_xyxy is None:
                return masks[int(torch.argmax(scores))].cpu().numpy()
            box = torch.as_tensor(box_xyxy, dtype=torch.float32, device=boxes.device)
            low = torch.maximum(boxes[:, :2], box[:2])
            high = torch.minimum(boxes[:, 2:], box[2:])
            overlap = (high - low).clamp(min=0.0).prod(dim=1)
            union = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1) + (box[2:] - box[:2]).prod() - overlap
            iou = overlap / union
            best = int(torch.argmax(iou))
            if iou[best] <= 0.0:
                return np.zeros(rgb.shape[:2], dtype=bool)
            return masks[best].cpu().numpy()
