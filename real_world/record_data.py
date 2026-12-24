#!/usr/bin/env python3
"""Show the live object twin. Press R to record RGB-D, then R again to save and quit."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FP = ROOT / ".venv-fp"
if __name__ == "__main__" and (Path(sys.prefix) != FP or not os.environ.get("FP_TRT_DIR")):
    os.execv("/bin/bash", ["bash", "-c", 'source "$1" && shift && exec python "$@"',
                           "record-data", str(FP / "bin/activate"), str(Path(__file__).resolve()), *sys.argv[1:]])
sys.path.insert(0, str(ROOT))

from real_world import book_twin as twin  # sets the MuJoCo backend before importing the renderer
import cv2
import mujoco
import numpy as np


def object_mesh(args):
    if args.mesh is not None:
        if not args.mesh.is_file():
            raise ValueError(f"Mesh does not exist: {args.mesh}")
        return args.mesh.resolve()
    args.object, targets = twin.select_object(args.object, None)
    directory = twin.cache_directory(args.object)
    if targets is None:
        targets = directory / "targets.npz"
    if targets in twin.TRACKING_MESHES:
        return twin.TRACKING_MESHES[targets]
    if targets.is_file():
        with np.load(targets, allow_pickle=False) as data:
            mesh = Path(str(data["mesh_path"]))
        if mesh.is_file():
            return mesh.resolve()
    mesh = directory / "recording-mesh.glb"
    if not mesh.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as work:
            twin.reconstruct_object(args, Path(work))
            (Path(work) / "object.glb").replace(mesh)
    return mesh


class Recording:
    """Queue capture pairs before tracking/display can skip them. Commit each snapshot atomically."""

    def __init__(self, writer, K, transform):
        self.writer = writer
        self.K = K
        self.transform = transform
        self.directory = None
        self.since = float("inf")
        self.pending = deque()
        self.count = 0

    def start(self, args):
        since = time.time()
        root = args.output_dir.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("%Y%m%d-%H%M%S-")
        self.directory = Path(mkdtemp(prefix=prefix, dir=root))
        (self.directory / "session.json").write_text(json.dumps({
            "object": args.object, "tracking_mesh": str(args.mesh), "started_unix_s": since,
            "depth_frame": "rectified color optical frame", "timestamp_unit": "Unix seconds",
        }, indent=2) + "\n")
        self.since = since
        print(f"Recording RGB-D to {self.directory}", flush=True)

    def capture(self, frame):
        if frame.stamp < self.since:
            return
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        if len(self.pending) >= 32:
            raise RuntimeError("Recording stopped because the disk writer fell 32 RGB-D frames behind")
        self.pending.append(self.writer.submit(self.write, frame))

    def write(self, frame):
        path = self.directory / f"{self.count:06d}.npz"
        temp = path.with_suffix(".part")
        try:
            with temp.open("wb") as stream:
                np.savez(stream, rgb=frame.color, depth_m=frame.depth, K=self.K, T_base_camera=self.transform,
                         color_stamp=frame.stamp, depth_stamp=frame.depth_stamp,
                         received_stamp=frame.received, color_frame_number=frame.index)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.count += 1

    def finish(self):
        # The capture worker has stopped. Wait for all accepted writes and surface storage errors.
        for job in self.pending:
            job.result()
        if self.directory is not None:
            print(f"Saved {self.count} RGB-D frames in {self.directory}", flush=True)


def run(args):
    cv2.setNumThreads(1)
    transform, _ = twin.load_sim_camera(args.calibration)
    args.mesh = object_mesh(args)
    with ExitStack() as stack:
        camera = twin.L515Source(serial=args.serial, color_fps=args.l515_color_fps,
                                 depth_preset="short-range", require_capture_time=True)
        stack.callback(camera.close)
        frame = camera.newest()
        K = camera.K.copy()
        h, w = frame.color.shape[:2]
        cv2.namedWindow(twin.WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        stack.callback(cv2.destroyAllWindows)
        cv2.resizeWindow(twin.WINDOW, 1500, round(1500 * (h + 76) / (2 * w)))
        twin.display(frame.color, np.zeros_like(frame.color), args.object, "Loading scene", "")
        cv2.waitKey(1)
        model, data, _, renderer, offset = twin.live_scene(stack, args.mesh, transform, K, w, h)
        option = twin.rgbd_scene_option()
        writer = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd-writer"))
        recording = Recording(writer, K, transform)
        stack.callback(recording.finish)
        workers = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        frames, preview, updates = Queue(maxsize=1), Queue(maxsize=1), Queue(maxsize=1)
        stop = Event()
        stack.callback(stop.set)
        capture = workers.submit(twin.capture, camera, frames, preview, stop, recording.capture)
        track = workers.submit(twin.track, frames, updates, stop, K, transform, None, args)
        label = f"Looking for {args.object}"
        try:
            while True:
                for job in (capture, track):
                    if job.done():
                        job.result()
                        return
                try:
                    frame = preview.get(timeout=0.03)
                except Empty:
                    pass
                try:
                    pose, _, label = updates.get_nowait()
                    if pose is None:
                        data.qpos[offset + 2] = -10
                    else:
                        data.qpos[offset:offset + 7] = pose[[0, 1, 2, 6, 3, 4, 5]]
                except Empty:
                    pass
                mujoco.mj_kinematics(model, data)
                mujoco.mj_camlight(model, data)
                renderer.update_scene(data, camera=twin.RGBD_CAMERA, scene_option=option)
                simulation = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                controls = ("R: start recording   Q: quit" if recording.directory is None else
                            f"REC   {recording.count} RGB-D frames saved   R: save and quit")
                twin.display(frame.color, simulation, label, "Robot at reference pose", controls)
                key = cv2.waitKey(1) & 0xff
                if key in (ord("r"), ord("R")):
                    if recording.directory is not None:
                        break
                    recording.start(args)
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(twin.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            recording.since = float("inf")
            stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", required=True, help="object name used by the detector")
    parser.add_argument("--output-dir", type=Path, default=twin.ARTIFACTS / "recordings",
                        help="parent directory for recording sessions (default: artifacts/recordings)")
    parser.add_argument("--mesh", type=Path, help="use this metric object mesh for the twin")
    parser.add_argument("--calibration", type=Path, default=ROOT / "inference/l515_camera.yaml")
    parser.add_argument("--l515-color-fps", type=int, choices=(30, 60), default=30)
    parser.add_argument("--serial", default="")
    parser.add_argument("--owl-url", default="http://127.0.0.1:4000/owl_detect")
    parser.add_argument("--sam-url", default="http://127.0.0.1:4000/sam_mask_by_bbox")
    parser.add_argument("--sam3d-url", default="http://127.0.0.1:4021/sam3d_query")
    parser.set_defaults(save_mesh=None, track_refine_iter=2)
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
