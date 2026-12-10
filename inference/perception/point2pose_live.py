"""Run the upstream model-free Point2Pose pipeline on the L515."""

from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("NUMBA_NUM_THREADS", "4")

from .fp_live import Frame, L515Source, ReplaySource

import cv2
import numpy as np

from .recognition import OWLv2Recognizer

ROOT = Path(__file__).resolve().parents[2]
WINDOW = "Point2Pose Viewer"
COLORS = [(70, 230, 130), (255, 160, 65), (205, 100, 240)]


def load_config(checkout: Path, config_path: Path | None):
    from omegaconf import OmegaConf

    config = OmegaConf.load(config_path or checkout / "configs/realsense/default.yaml")
    if config_path is None:
        config.segmenter.params.checkpoint = str(checkout / "checkpoints/sam2.1/sam2.1_hiera_small.pt")
        config.tracker.params.checkpoint_path = str(checkout / "checkpoints/tapir/causal_bootstapir_checkpoint.pt")
        config.reconstructor.params.sdf_use_gpu = False
        config.pipeline.params.debug_dir = str(ROOT / "artifacts/point2pose")
        config.pipeline.params.sdf_mesh_save_every = 0
        config.pipeline.params.save_pose = False
    return config


def upstream_frame(frame: Frame, K: np.ndarray, index: int, max_width: int):
    from point2pose.data_types.frame import Frame as Point2PoseFrame

    rgb, depth = frame.color, frame.depth
    height, width = depth.shape
    if width > max_width:
        resized_height = round(height * max_width / width)
        size = (max_width, resized_height)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
        K = np.diag([max_width / width, resized_height / height, 1.0]) @ K
    return Point2PoseFrame(
        id=index, rgb=rgb, depth=depth, intrinsics=K, depth_factor=1.0, timestamp=frame.stamp,
    )


def detection_points(recognizer: OWLv2Recognizer, frame) -> list[list[int]]:
    detections = recognizer.recognize(frame.rgb)
    if not detections:
        return []
    mask = detections[0].mask & np.isfinite(frame.depth) & (frame.depth >= 0.1)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    points = []
    for _ in range(3):
        _, score, _, point = cv2.minMaxLoc(distance)
        if score < 2.0:
            break
        points.append(list(point))
        cv2.circle(distance, point, max(8, round(score)), 0, -1)
    return points


class Viewer:
    def __init__(self, args: argparse.Namespace, config):
        from point2pose.pipeline.modular_pipeline import ModularPipeline

        self.args = args
        self.make_pipeline = lambda: ModularPipeline(config)
        self.pipeline = self.make_pipeline()
        self.groups: list[list[tuple[int, int, int]]] = [[]]
        self.tracking = False
        self.index = 0
        self.frame = None
        self.timings: deque[tuple[float, float]] = deque(maxlen=30)
        self.report_at = 0.0
        self.status = "Click on the object, then press S."
        self.recognizer = (
            OWLv2Recognizer(args.owl_url, [args.object], sam_url=args.sam_url, max_box_area_fraction=0.8, timeout=20)
            if args.object else None
        )

    def mouse(self, event, x, y, _flags, _param):
        if self.tracking or self.frame is None:
            return
        height, width = self.frame.depth.shape
        if 0 <= x < width and 0 <= y < height and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.groups[-1].append((x, y, int(event == cv2.EVENT_LBUTTONDOWN)))

    def detect(self):
        if self.recognizer is None:
            return
        try:
            points = detection_points(self.recognizer, self.frame)
        except (RuntimeError, OSError, ValueError) as exc:
            self.status = f"Detection failed: {exc}"
            print(self.status, flush=True)
            return
        if points:
            self.groups = [[(x, y, 1) for x, y in points]]
            self.start()
        else:
            self.status = f"Could not find {self.args.object}. Click it and press S."
            print(self.status, flush=True)

    def start(self):
        groups = [group for group in self.groups if any(label for _, _, label in group)]
        if not groups:
            self.status = "Click at least one point on the object."
            return
        self.pipeline.add_user_points(
            [[[x, y] for x, y, _ in group] for group in groups],
            [[label for _, _, label in group] for group in groups],
        )
        self.tracking = True
        print(f"Point2Pose starting with {len(groups)} object(s)", flush=True)

    def overlay(self, canvas: np.ndarray) -> tuple[np.ndarray, int]:
        from point2pose.utils.visualization import (
            _box_corners_from_center_extent, draw_oriented_3d_box, draw_xyz_axis,
        )

        tracked = 0
        K = self.frame.intrinsics
        for index, obj in enumerate(self.pipeline.objects):
            color = COLORS[index % len(COLORS)]
            points, _, _ = self.pipeline.track_table.get_visible_2d_and_uncertainties_for_obj(obj.id)
            for x, y in points[np.isfinite(points).all(axis=1)].round().astype(int):
                cv2.circle(canvas, (x, y), 2, color, -1, cv2.LINE_AA)
            if obj.lost or obj.pose is None or obj.bbox is None:
                continue
            pose = obj.pose @ obj.init_pose
            if not np.isfinite(pose).all() or pose[2, 3] <= 0:
                continue
            box = getattr(obj, "bbox_local", None)
            corners = (_box_corners_from_center_extent(box.center, box.extent, box.R) if box is not None
                       else _box_corners_from_center_extent(np.zeros(3), obj.bbox.extent, np.eye(3)))
            canvas = draw_oriented_3d_box(K, canvas, pose, corners, line_color=color)
            canvas = draw_xyz_axis(canvas, pose, K=K, scale=0.06)
            tracked += 1
        return canvas, tracked

    def run(self, source):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 980, 650)
        cv2.setMouseCallback(WINDOW, self.mouse)
        preview_frames = 0
        while cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
            captured = source.newest()
            if captured is None:
                break
            self.frame = upstream_frame(captured, source.K, self.index if self.tracking else 0, self.args.width)
            preview_frames += 1
            if preview_frames == 8 and self.recognizer and not self.tracking:
                self.detect()
            canvas = cv2.cvtColor(self.frame.rgb, cv2.COLOR_RGB2BGR)
            details = ""
            if self.tracking:
                start = time.perf_counter()
                self.pipeline.step(self.frame)
                self.index += 1
                self.timings.append((time.monotonic(), (time.perf_counter() - start) * 1000))
                canvas, tracked = self.overlay(canvas)
                self.status = f"Tracking {tracked}/{len(self.pipeline.objects)} objects"
                if len(self.timings) > 1:
                    stamps, times = np.asarray(self.timings).T
                    fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
                    details = f"{fps:.1f} FPS  |  Step p50 {np.median(times):.1f} ms  |  p95 {np.percentile(times, 95):.1f} ms"
                    if stamps[-1] >= self.report_at:
                        print(f"{self.status}  |  {details}", flush=True)
                        self.report_at = stamps[-1] + 2
            else:
                for index, group in enumerate(self.groups):
                    for x, y, label in group:
                        cv2.circle(canvas, (x, y), 4, COLORS[index % len(COLORS)] if label else (25, 25, 250), -1)
            height = canvas.shape[0]
            canvas = cv2.copyMakeBorder(canvas, 0, 76, 0, 0, cv2.BORDER_CONSTANT, value=(25, 29, 32))
            controls = "Left + / Right -   S: track   N: next   R: reset   B: refine box   Q: quit"
            if self.recognizer is not None:
                controls += "   D: detect"
            for row, text in enumerate((self.status, details, controls)):
                cv2.putText(canvas, text, (12, height + 20 + row * 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.43, (230, 235, 238), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                self.pipeline = None
                self.pipeline = self.make_pipeline()
                self.groups = [[]]
                self.tracking = False
                self.index = 0
                self.timings.clear()
                self.status = "Click on the object, then press S."
            if not self.tracking:
                if key == ord("n") and self.groups[-1]:
                    self.groups.append([])
                if key == ord("s"):
                    self.start()
                if key == ord("d"):
                    self.detect()
            elif key == ord("b"):
                print(self.pipeline.toggle_bbox_refine(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", help="Find this object with OWLv2 before starting Point2Pose")
    parser.add_argument("--serial", default="", help="RealSense camera serial")
    parser.add_argument("--replay", help="Replay directory with rgb/, depth/ and cam_K.txt")
    parser.add_argument("--width", type=int, default=640, help="Maximum RGB-D processing width")
    parser.add_argument("--checkout", type=Path, default=ROOT / "third_party/point-to-pose")
    parser.add_argument("--config", type=Path, help="Override the upstream YAML profile")
    parser.add_argument("--owl-url", default="http://127.0.0.1:4000/owl_detect")
    parser.add_argument("--sam-url", default="http://127.0.0.1:4000/sam_mask_by_bbox")
    args = parser.parse_args()
    if args.width < 160:
        parser.error("--width must be at least 160")
    if not (args.checkout / "point2pose/pipeline/modular_pipeline.py").is_file():
        parser.error(f"Point2Pose checkout missing at {args.checkout}. Run bash env/setup_point2pose.sh.")
    sys.path.insert(0, str(args.checkout.resolve()))
    config = load_config(args.checkout.resolve(), args.config)
    try:
        source = ReplaySource(args.replay) if args.replay else L515Source(args.serial)
    except RuntimeError as exc:
        parser.exit(1, f"L515 unavailable: {exc}\n")
    try:
        Viewer(args, config).run(source)
    finally:
        if isinstance(source, L515Source):
            source.pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
