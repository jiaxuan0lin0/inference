"""Reconstruct and align objects from a recorded RGB-D frame or one L515 capture."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

from .mesh_alignment import align_mesh
from .recognition import OWLv2Recognizer
from .sam3d import SAM3DReconstructor, validate_transform
from .services import RGBDView


def load_snapshot(path: Path) -> RGBDView:
    """Load aligned metric RGB-D in the repo or TAMP snapshot format."""
    with np.load(path, allow_pickle=False) as data:
        if "rgb" in data:
            rgb = data["rgb"]
            camera = data["T_base_camera"]
        else:
            rgb = data["rgb_bgr"][..., ::-1].copy()
            map_from_base, map_from_camera = data["map_from_base"], data["map_from_camera"]
            validate_transform(map_from_base, "map_from_base")
            validate_transform(map_from_camera, "map_from_camera")
            camera = np.linalg.solve(map_from_base, map_from_camera)
        depth, K = data["depth_m"], data["K"]
    validate_transform(camera, "T_base_camera")
    if depth.shape != rgb.shape[:2] or depth.dtype.kind != "f":
        raise ValueError("depth_m must be floating-point metric depth aligned to RGB")
    return RGBDView(rgb, depth, K, camera, np.zeros(depth.shape, dtype=bool), 0)


def onboard(view: RGBDView, args: argparse.Namespace) -> dict:
    recognizer = OWLv2Recognizer(
        args.owl_url, args.objects, sam_url=args.sam_url, timeout=args.detection_timeout,
        confidence_threshold=args.confidence, nms_iou_threshold=args.nms_iou,
        max_box_area_fraction=args.max_box_area,
    )
    segmenter = None
    if args.sam3_checkpoint_dir:
        from .segmentation import Segmenter

        segmenter = Segmenter(args.sam3_checkpoint_dir, device=args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "snapshot.npz", rgb=view.rgb, depth_m=view.depth_m, K=view.K, T_base_camera=view.T_base_camera,
    )
    manifest = {"frame_id": args.base_frame, "objects": [], "errors": []}
    try:
        detections = recognizer.recognize(view.rgb)
        if not detections:
            raise ValueError(f"No objects detected for {args.objects}")
    except Exception as exc:
        detections = []
        manifest["errors"].append({"stage": "detection/segmentation", "error": str(exc)})

    for index, detection in enumerate(detections, 1):
        label = re.sub(r"[^A-Za-z0-9_-]+", "_", detection.name).strip("_") or "object"
        object_id = f"{index:03d}_{label}"
        directory = args.output / object_id
        directory.mkdir()
        print(f"Onboarding {object_id}", flush=True)
        try:
            mask = detection.mask if segmenter is None else segmenter.segment(view.rgb, box_xyxy=detection.box_xyxy)
            if mask is None:
                raise ValueError("No object mask")
            Image.fromarray(np.asarray(mask, dtype=bool)).save(directory / "mask.png")
            masked = dataclasses.replace(view, mask=np.asarray(mask, dtype=bool))
            reconstruction = SAM3DReconstructor(
                args.sam3d_url, directory, timeout=args.request_timeout,
                target_faces=args.target_faces, foundationpose_url=args.fp_url,
            ).reconstruct([masked])
            aligned = align_mesh(
                reconstruction.mesh_path, [masked], str(directory / "object.obj"),
                initial_pose_base=reconstruction.pose_base,
            )
            pose = {
                "frame_id": args.base_frame,
                "position_m": aligned.pose_base[:3].tolist(),
                "quaternion_xyzw": aligned.pose_base[3:].tolist(),
            }
            (directory / "object_pose.json").write_text(json.dumps(pose, indent=2) + "\n")
            manifest["objects"].append({
                "id": object_id, "label": detection.name, "score": detection.score,
                "box_xyxy": detection.box_xyxy.tolist(), "mesh": f"{object_id}/object.obj",
                "accepted": aligned.accepted, "scale": aligned.scale, "fitness": aligned.fitness,
                "inlier_rmse_m": aligned.inlier_rmse_m if np.isfinite(aligned.inlier_rmse_m) else None,
                "texture": str(Path(aligned.texture_path).relative_to(args.output)) if aligned.texture_path else None,
                "pose": f"{object_id}/object_pose.json",
            })
        except Exception as exc:
            manifest["errors"].append({"id": object_id, "label": detection.name, "error": str(exc)})

    (args.output / "results.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Aligned metric RGB-D snapshot (.npz)")
    source.add_argument("--l515", action="store_true", help="Capture an aligned L515 RGB-D frame")
    parser.add_argument("--calibration", help="L515 calibration YAML with T_base_camera")
    parser.add_argument("--serial", default="", help="L515 serial number")
    parser.add_argument("--base-frame", default="fr3_link0")
    parser.add_argument("--objects", nargs="+", required=True, help="OWLv2 text queries")
    parser.add_argument("--output", type=Path, required=True, help="New directory for meshes and poses")
    parser.add_argument("--owl-url", required=True, help="Full OWLv2 /owl_detect endpoint")
    segment = parser.add_mutually_exclusive_group(required=True)
    segment.add_argument("--sam-url", help="Full SAM /sam_mask_by_bbox endpoint")
    segment.add_argument("--sam3-checkpoint-dir", help="Use a local SAM 3 checkpoint for box prompts")
    parser.add_argument("--device", default="cuda", help="Device for local SAM 3")
    parser.add_argument("--sam3d-url", required=True, help="Full SAM3D /sam3d_query endpoint")
    parser.add_argument("--fp-url", help="Full FoundationPose endpoint for the initial pose")
    parser.add_argument("--detection-timeout", type=float, default=60)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-box-area", type=float, default=0.25)
    parser.add_argument("--target-faces", type=int, default=0, help="Decimation target (0 preserves the full mesh)")
    args = parser.parse_args()
    if args.l515 and not args.calibration:
        parser.error("--l515 requires --calibration")
    if args.data and args.calibration:
        parser.error("--data already includes calibration")
    if args.target_faces < 0 or not np.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("--target-faces must be nonnegative and --request-timeout must be positive")
    try:
        if args.l515:
            from .fp_live import L515Source, load_calibration

            camera = load_calibration(args.calibration)
            validate_transform(camera, "T_base_camera")
            l515 = L515Source(serial=args.serial)
            try:
                frame = l515.newest()
                view = RGBDView(frame.color, frame.depth, l515.K, camera, np.zeros(frame.depth.shape, dtype=bool), 0)
            finally:
                l515.pipeline.stop()
        else:
            view = load_snapshot(args.data)
        result = onboard(view, args)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    accepted = sum(item["accepted"] for item in result["objects"])
    print(f"{accepted} accepted alignment(s), {len(result['errors'])} error(s). See {args.output / 'results.json'}")
    return int(accepted == 0)


if __name__ == "__main__":
    sys.exit(main())
