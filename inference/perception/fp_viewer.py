"""Desktop FoundationPose viewer for an L515 or a recorded RGB-D sequence."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import tempfile
import threading
import time

from .fp_live import Frame, L515Source, ReplaySource, load_calibration, matrix_to_pose

import cv2
import numpy as np
import trimesh

from ._http import encode_rgb
from .fp_mesh_view import PREVIEW_WIDTH, MeshPreview
from .fp_tracking import TrackingSession, pose_matrix
from .recognition import OWLv2Recognizer, request_sam_masks
from .sam3d import SAM3DReconstructor, validate_transform
from .services import RGBDView

WINDOW = "FoundationPose Viewer"
Box = tuple[int, int, int, int]


class TargetNotVisible(ValueError):
    pass


def detect_box(frame: Frame, args: argparse.Namespace) -> Box:
    recognizer = OWLv2Recognizer(
        args.owl_url, [args.object], confidence_threshold=0.15, max_box_area_fraction=0.5, timeout=30,
    )
    detections = recognizer.recognize(frame.color)
    if not detections:
        raise TargetNotVisible(f"Could not find '{args.object}'. Draw a box around it.")
    return tuple(np.rint(detections[0].box_xyxy).astype(int))


def masked_crop(frame: Frame, K: np.ndarray, box: Box, args: argparse.Namespace) -> tuple[RGBDView, np.ndarray]:
    """Segment the box and keep depth and intrinsics aligned in the crop."""
    x1, y1, x2, y2 = box
    height, width = frame.depth.shape
    padding = max(24, (max(x2 - x1, y2 - y1) + 1) // 2)
    x, y = max(0, x1 - padding), max(0, y1 - padding)
    region = np.s_[y:min(height, y2 + padding + 1), x:min(width, x2 + padding + 1)]
    rgb = frame.color[region]
    depth = frame.depth[region]
    intrinsics = K.copy()
    intrinsics[:2, 2] -= [x, y]
    crop_box = np.array([x1 - x, y1 - y, x2 - x, y2 - y])
    mask, = request_sam_masks(encode_rgb(rgb), [crop_box], depth.shape, url=args.sam_url, timeout=30)
    view = RGBDView(rgb, depth, intrinsics, np.eye(4), mask, 0)
    full_mask = np.zeros((height, width), dtype=bool)
    full_mask[region] = mask
    return view, full_mask


def register(
    frame: Frame, K: np.ndarray, box: Box | None, mask: np.ndarray | None, args: argparse.Namespace,
    previous: TrackingSession | None = None, robot=None,
) -> tuple[TrackingSession, float]:
    """Registers the object in the frame. ``robot``: the robot's view at a capture time (``RobotObserver``) for the
    new session's occlusion handling; ``previous`` keeps its own."""
    from foundationpose_tensorrt import FoundationPoseWrapperConfig

    from .refiner import Tracker

    automatic = box is None and mask is None
    if automatic:
        box = detect_box(frame, args)

    view = None
    if mask is None and (not args.mesh or automatic):
        view, mask = masked_crop(frame, K, box, args)
    if mask is None:
        x1, y1, x2, y2 = box
        mask = np.zeros(frame.depth.shape, dtype=bool)
        mask[y1:y2 + 1, x1:x2 + 1] = True
    depth = np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, 0)
    mask = mask & (depth > 0)
    if np.count_nonzero(mask) < 20:
        raise ValueError("Too little depth inside the object. Move it farther from the camera.")

    if previous is not None:
        tracker = previous.wrapper
        # Update the registration inputs while retaining the mesh and TensorRT engines.
        tracker.set_camera_intrinsics(K)
        previous.model.K = K
        tracker.color, tracker.depth = frame.color, depth
        tracker.masks["target"] = mask
        started = time.perf_counter()
        if previous.quick_reacquire(frame, mask):
            elapsed = time.perf_counter() - started
            print(f"Fast re-track with the last trusted orientation: {elapsed * 1000:.0f} ms", flush=True)
            return previous, elapsed
        print("Local refinement could not verify the pose. Running FoundationPose's full search.", flush=True)
        pose = tracker.register_object("target")
        elapsed = time.perf_counter() - started
        previous.anchor(frame, pose)
        return previous, elapsed

    mesh_path = args.mesh
    # Keep using the same mesh frame after a reset once this viewer has exported it.
    if args.save_mesh is not None and args.save_mesh.is_file():
        mesh_path = args.save_mesh
    if mesh_path:
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
    else:
        with tempfile.TemporaryDirectory(prefix="foundationpose-viewer-") as directory:
            reconstruction = SAM3DReconstructor(
                args.sam3d_url, directory, target_faces=args.target_faces,
            ).reconstruct([view])
            mesh = trimesh.load(reconstruction.mesh_path, force="mesh", process=False)
    if not len(mesh.faces):
        raise ValueError("The object mesh has no faces")
    if mesh.visual.kind == "texture":
        material = mesh.visual.material
        if isinstance(material, trimesh.visual.material.PBRMaterial):
            mesh.visual.material = material.to_simple()
        if mesh.visual.uv is None or getattr(mesh.visual.material, "image", None) is None:
            mesh.visual = mesh.visual.to_color()
    tracker = Tracker(cfg=FoundationPoseWrapperConfig(
        chunk_size=252, track_refine_iter=args.track_refine_iter,
    ))
    tracker.set_camera_intrinsics(K)
    tracker.reset_scene(frame.color, depth)
    started = time.perf_counter()
    pose = tracker.add_object("target", mesh, mask)
    elapsed = time.perf_counter() - started
    session = TrackingSession(tracker, mesh, mesh_label="Object mesh" if args.mesh else "SAM3D mesh", robot=robot)
    session.anchor(frame, pose)
    if args.save_mesh is not None and mesh_path is None:
        args.save_mesh.parent.mkdir(parents=True, exist_ok=True)
        estimate = session.filter.latest()
        with tempfile.TemporaryDirectory(dir=args.save_mesh.parent) as directory:
            export = Path(directory) / "object.glb"
            mesh.export(export)
            pose = Path(directory) / "object.pose.json"
            pose.write_text(json.dumps({
                "frame_id": "camera_color_optical_frame", "stamp_s": estimate.stamp_s,
                "position_m": estimate.pose_base[:3].tolist(), "quaternion_xyzw": estimate.pose_base[3:].tolist(),
                "depth_fit": estimate.score,
            }, indent=2) + "\n")
            pose.replace(args.save_mesh.with_suffix(".pose.json"))
            export.replace(args.save_mesh)
        print(f"Saved the tracked mesh to {args.save_mesh}", flush=True)
    return session, elapsed


class Viewer:
    """The tracker with its window. :meth:`run` keeps the window on the main thread, as OpenCV requires; a worker thread
    owns everything else: it takes the camera's newest frame, tracks, publishes and composes the picture. A slow window
    delays only the picture. The window's mouse and key events reach the worker through a queue."""

    def __init__(self, args: argparse.Namespace, publish_pose=None, publish_frame=None, robot=None):
        self.args = args
        self.publish_pose = publish_pose
        self.publish_frame = publish_frame
        self.robot = robot
        self.source = ReplaySource(args.replay) if args.replay else None
        self.frame: Frame | None = None
        self.selected: Frame | None = None
        self.start: tuple[int, int] | None = None
        self.box: Box | None = None
        self.job: Future[tuple[TrackingSession, float]] | None = None
        self.job_source = None
        self.job_started = 0.0
        self.tracker: TrackingSession | None = None
        self.recovery: TrackingSession | None = None
        self.detection: Future[tuple[Frame, np.ndarray]] | None = None
        self.detection_source = None
        self.detection_loss = 0.0
        self.detection_started = 0.0
        self.lost_at = 0.0
        self.local_at = 0.0
        self.previous_index = None
        self.samples = deque(maxlen=60)
        self.status = "Connecting to the L515"
        self.retry_at = 0.0
        self.recover_at = 0.0
        self.report_at = 0.0
        self.auto_start = bool(args.object or args.replay)
        self.preview = MeshPreview()
        self.view_width = 960
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.picture: np.ndarray | None = None
        self.failure: BaseException | None = None
        self.finished = threading.Event()

    def mouse(self, event, x, y, _flags, _param):
        if self.start is None and (x >= self.view_width or self.preview.drag is not None):
            self.preview.mouse(event, x - self.view_width, y)
            return
        if self.frame is None or self.job is not None or self.tracker is not None:
            return
        height, width = self.frame.depth.shape
        point = (min(max(x, 0), width - 1), min(max(y, 0), height - 1))
        if event == cv2.EVENT_LBUTTONDOWN and x < width and y < height:
            self.selected = self.frame
            self.start = point
            self.box = None
        if self.start is not None and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            x0, y0 = self.start
            px, py = point
            self.box = (min(x0, px), min(y0, py), max(x0, px), max(y0, py))
            if event == cv2.EVENT_LBUTTONUP:
                self.start = None
                if self.box[2] - self.box[0] < 8 or self.box[3] - self.box[1] < 8:
                    self.selected = self.box = None
                else:
                    self.status = "Box selected. Press Enter to register."

    def start_registration(
        self, frame: Frame, box: Box | None = None, mask: np.ndarray | None = None,
        previous: TrackingSession | None = None, started: float | None = None,
    ):
        job: Future = Future()
        self.job = job
        self.job_source = self.source
        self.job_started = time.perf_counter() if started is None else started
        if previous is not None:
            self.status = f"Track lost. Finding {self.args.object} and registering again..."
        elif self.args.mesh:
            self.status = "Registering with FoundationPose..."
        else:
            self.status = "Sending the selection to lab SAM3D, then registering..."
        K = self.source.K.copy()

        def work():
            try:
                job.set_result(register(frame, K, box, mask, self.args, previous, self.robot))
            except Exception as exc:
                job.set_exception(exc)

        threading.Thread(target=work, name="foundationpose-registration", daemon=True).start()

    def start_redetection(self, frame: Frame):
        detection: Future[tuple[Frame, np.ndarray]] = Future()
        self.detection = detection
        self.detection_started = time.perf_counter()
        self.detection_loss = self.lost_at
        self.detection_source = self.source
        self.recover_at = time.monotonic() + self.args.redetect_interval
        K = self.source.K.copy()
        self.status = f"Looking for {self.args.object}..."

        def work():
            try:
                _, mask = masked_crop(frame, K, detect_box(frame, self.args), self.args)
                detection.set_result((frame, mask))
            except Exception as exc:
                detection.set_exception(exc)

        threading.Thread(target=work, name="foundationpose-redetection", daemon=True).start()

    def recover(self, new_frame: Frame | None) -> None:
        if self.recovery is not None and self.job is None and self.selected is None and new_frame is not None:
            now = time.monotonic()
            if now >= self.local_at:
                self.local_at = now + 0.06
                started = time.perf_counter()
                try:
                    recovered = self.recovery.local_reacquire(new_frame)
                except (RuntimeError, ValueError, cv2.error) as exc:
                    print(f"Local recovery failed: {exc}", flush=True)
                    recovered = False
                if recovered:
                    elapsed = (time.perf_counter() - started) * 1000
                    gap = (time.perf_counter() - self.lost_at) * 1000
                    self.tracker, self.recovery = self.recovery, None
                    self.previous_index = new_frame.index
                    self.status = f"Reacquired locally  |  pose {elapsed:.0f} ms / gap {gap:.0f} ms"
                    print(self.status, flush=True)

        if self.detection is not None and self.detection.done():
            detection, self.detection = self.detection, None
            if (self.recovery is not None and self.job is None and self.selected is None
                    and self.detection_source is self.source and self.detection_loss == self.lost_at):
                try:
                    frame, mask = detection.result()
                    self.start_registration(frame, mask=mask, previous=self.recovery, started=self.detection_started)
                except TargetNotVisible:
                    self.status = f"Waiting for {self.args.object} to return..."
                    print(f"Redetection: {self.args.object} not visible", flush=True)
                except Exception as exc:
                    self.recover_at = time.monotonic() + 2.0
                    self.status = f"Redetection failed: {exc}"
                    print(self.status, flush=True)

        if (
            self.recovery is not None and self.job is None and self.detection is None and self.selected is None
            and self.args.object and not self.args.replay and new_frame is not None
            and time.monotonic() >= self.recover_at
        ):
            self.start_redetection(new_frame)

    def camera_frame(self) -> Frame | None:
        if self.source is None:
            if time.monotonic() < self.retry_at:
                return None
            try:
                self.source = L515Source(
                    self.args.serial, color_fps=self.args.l515_color_fps, depth_preset=self.args.l515_preset,
                    require_capture_time=self.publish_pose is not None,
                )
                self.status = "Draw a box around the object."
            except RuntimeError as exc:
                self.status = f"L515 unavailable: {exc}"
                self.retry_at = time.monotonic() + 2
                return None
        try:
            return self.source.newest()
        except RuntimeError as exc:
            if not isinstance(self.source, L515Source):
                raise
            self.stop_camera()
            self.frame = self.selected = self.box = self.tracker = self.recovery = None
            self.preview.set_session(None)
            self.samples.clear()
            self.retry_at = time.monotonic() + 2
            self.status = f"L515 stream interrupted: {exc}"
            return None

    def stop_camera(self):
        if isinstance(self.source, L515Source):
            self.source.close()
        self.source = None

    def update(self):
        if self.job is not None and self.job.done():
            if self.job_source is self.source:
                try:
                    self.tracker, seconds = self.job.result()
                    self.preview.set_session(self.tracker)
                    event = "Reacquired" if self.recovery is not None else "Tracking"
                    self.recovery = None
                    self.previous_index = None
                    total = (time.perf_counter() - self.job_started) * 1000
                    self.status = (
                        f"{event}  |  Kalman filter active  |  pose {seconds * 1000:.0f} ms / total {total:.0f} ms"
                    )
                    print(self.status, flush=True)
                except Exception as exc:
                    self.status = str(exc)
                    self.recover_at = time.monotonic() + 2.0
                    print(f"Registration failed: {exc}", flush=True)
            self.job = self.job_source = self.selected = self.box = None

        new_frame = None
        if self.selected is None or self.job is not None or self.publish_frame is not None:
            new_frame = self.camera_frame()
            if new_frame is not None:
                self.frame = new_frame
            elif self.args.replay and self.job is None:
                self.tracker = None
                self.status = "Replay finished. Press R to restart."

        if self.auto_start and self.frame is not None:
            self.auto_start = False
            if self.args.replay:
                self.start_registration(self.frame, mask=self.source.mask())
            else:
                self.start_registration(self.frame)
        self.recover(new_frame)

        display = self.selected or self.frame
        image = (np.full((540, 960, 3), 25, dtype=np.uint8) if display is None
                 else cv2.cvtColor(display.color, cv2.COLOR_RGB2BGR))
        pose_base = None
        if self.tracker is not None and self.frame.index != self.previous_index:
            try:
                delivered = []

                def deliver(estimate):
                    pose = None if self.publish_pose is None else self.publish_pose(estimate)
                    delivered.append((estimate, pose, (time.time() - self.frame.stamp) * 1000))

                overlay, elapsed, support = self.tracker.step(self.frame, deliver)
                skipped = 0 if self.previous_index is None else max(0, self.frame.index - self.previous_index - 1)
                self.previous_index = self.frame.index
                if overlay is not None:
                    image = overlay
                    (estimate, published_pose, age), = delivered
                    if new_frame is not None and estimate.stamp_s == new_frame.stamp:
                        pose_base = published_pose
                    self.preview.observe(self.frame, self.source.K, pose_matrix(estimate.pose_base))
                    if self.status.startswith("Pose rejected"):
                        self.status = "Tracking  |  Kalman filter active"
                    self.samples.append((
                        time.monotonic(), elapsed, age, skipped, support,
                        (self.frame.received - self.frame.stamp) * 1000,
                    ))
                else:
                    self.status = f"Pose rejected: {self.tracker.reason}"
                    if self.tracker.lost:
                        self.status = f"Track lost: {self.tracker.reason}"
                        print(self.status, flush=True)
                        self.recovery = self.tracker
                        self.lost_at = time.perf_counter()
                        self.local_at = self.recover_at = time.monotonic()
                        self.tracker = None
                        self.samples.clear()
            except (RuntimeError, ValueError, cv2.error) as exc:
                self.tracker = None
                self.samples.clear()
                self.status = f"Tracking stopped: {exc}"
                print(self.status, flush=True)
        if new_frame is not None and self.publish_frame is not None:
            self.publish_frame(new_frame, self.source.K, pose_base)
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            cv2.rectangle(image, (x1, y1), (x2, y2), (65, 215, 125), 2, cv2.LINE_AA)
        self.view_width = image.shape[1]
        preview = self.preview.panes(image.shape[0], tracking=self.tracker is not None, busy=self.job is not None)
        return self.panel(np.hstack((image, preview)))

    def panel(self, image: np.ndarray) -> np.ndarray:
        rows = [self.status]
        if len(self.samples) > 1:
            stamps, tracking, age, skipped, support, camera = np.asarray(self.samples).T
            fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
            metrics = (f"{fps:.1f} FPS   |   Track p50 {np.median(tracking):.1f} ms / "
                       f"p95 {np.percentile(tracking, 95):.1f} ms   |   "
                       f"Published at {np.median(age):.0f} ms (camera {np.median(camera):.0f})   |   Skipped {int(skipped.sum())}   |   "
                       f"Depth fit {support[-1]:.0%}")
            rows.append(metrics)
            if len(stamps) >= 30 and stamps[-1] >= self.report_at:
                print(metrics, flush=True)
                self.report_at = stamps[-1] + 2.0
        controls = "Drag to select  |  Enter: register  |  R: reset  |  Q: quit"
        if self.args.object:
            controls += f"  |  D: find {self.args.object}"
        rows.append(controls)
        width = image.shape[1]
        height = image.shape[0]
        canvas = cv2.copyMakeBorder(image, 0, 89, 0, 0, cv2.BORDER_CONSTANT, value=(28, 32, 36))
        for index, line in enumerate(rows):
            size, _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.57, 1)
            scale = min(0.57, 0.57 * (width - 20) / max(size[0], 1))
            color = (225, 235, 235) if index == 0 else (175, 200, 200)
            cv2.putText(canvas, line, (10, height + 22 + index * 25), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 1, cv2.LINE_AA)
        return canvas

    def key(self, key: int) -> None:
        if self.job is not None:
            return
        if key == ord("r"):
            self.tracker = self.recovery = self.selected = self.box = self.start = None
            self.preview.set_session(None)
            self.samples.clear()
            self.status = "Draw a box around the object."
            if self.args.replay:
                self.source = ReplaySource(self.args.replay)
                self.frame = None
                self.auto_start = True
        if key in (10, 13) and self.selected is not None and self.box is not None:
            self.recovery = None
            self.start_registration(self.selected, self.box)
        if (key == ord("d") and self.args.object and self.frame is not None and self.source is not None
                and self.detection is None):
            previous = self.tracker or self.recovery
            self.recovery = previous
            self.lost_at = time.perf_counter()
            self.tracker = self.selected = self.box = self.start = None
            self.samples.clear()
            self.start_registration(self.frame, previous=previous)

    def work(self) -> None:
        """The worker thread: the window's events, then one frame, until the window closes."""
        try:
            while not self.finished.is_set():
                while not self.events.empty():
                    handler, values = self.events.get()
                    handler(*values)
                index = None if self.frame is None else self.frame.index
                self.picture = self.update()
                if self.frame is None or self.frame.index == index:
                    # Without a new frame nothing paced this round.
                    time.sleep(0.01)
        except BaseException as error:  # noqa: BLE001 - raised again by run()
            self.failure = error
        finally:
            self.stop_camera()
            self.finished.set()

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960 + 2 * PREVIEW_WIDTH, 660)
        cv2.setMouseCallback(WINDOW, lambda *event: self.events.put((self.mouse, event)))
        worker = threading.Thread(target=self.work, name="tracking", daemon=True)
        worker.start()
        shown = None
        try:
            while not self.finished.is_set() and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
                picture = self.picture
                if picture is not None and picture is not shown:
                    cv2.imshow(WINDOW, picture)
                    shown = picture
                key = cv2.waitKey(15) & 0xFF
                if key in (27, ord("q")):
                    break
                if key != 0xFF:
                    self.events.put((self.key, (key,)))
        except KeyboardInterrupt:
            pass
        finally:
            self.finished.set()
            worker.join(timeout=5.0)
            cv2.destroyAllWindows()
        if self.failure is not None:
            raise self.failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l515-color-fps", type=int, choices=(30, 60), default=30,
                        help="L515 color rate; inference.perception.l515_latency measures which one arrives earlier")
    parser.add_argument("--serial", default="", help="L515 serial number")
    parser.add_argument("--l515-preset", choices=("short-range", "max-range"), default="short-range",
                        help="L515 depth preset (default: short-range for close objects)")
    parser.add_argument("--replay", help="RGB-D replay directory with rgb/, depth/, masks/ and cam_K.txt")
    parser.add_argument("--mesh", type=Path, help="Use a metric mesh file for local registration")
    parser.add_argument("--save-mesh", type=Path, help="Save the tracked SAM3D mesh and its initial optical-frame pose")
    parser.add_argument("--policy-host", help="Publish live tracked poses to this ZeroMQ policy PC")
    parser.add_argument("--state-port", type=int, help="policy state port for tracked poses")
    parser.add_argument("--diagnostics-port", type=int, help="policy diagnostics port for the robot's measured joints")
    parser.add_argument("--twin-stream", help="local ipc:// endpoint for RGB frames and matching tracked poses")
    parser.add_argument("--calibration", help="L515 color optical frame to FR3 base calibration YAML")
    parser.add_argument("--object", help="Run OWLv2 with this text query at startup and on D")
    parser.add_argument("--owl-url", default="http://127.0.0.1:4000/owl_detect")
    parser.add_argument("--sam-url", default="http://127.0.0.1:4000/sam_mask_by_bbox")
    parser.add_argument("--sam3d-url", default="http://127.0.0.1:4021/sam3d_query")
    parser.add_argument("--target-faces", type=int, default=10000, help="SAM3D mesh face target (0 keeps the full mesh)")
    parser.add_argument("--track-refine-iter", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--redetect-interval", type=float, default=0.4,
                        help="Minimum seconds between OWLv2/SAM recovery attempts")
    args = parser.parse_args()
    if args.replay and not args.mesh:
        parser.error("--replay requires --mesh")
    if args.save_mesh and (args.mesh or args.save_mesh.suffix.lower() != ".glb" or args.save_mesh.exists()):
        parser.error("--save-mesh requires SAM3D and a new .glb path")
    if args.policy_host and (args.replay or not args.calibration or not (args.mesh or args.save_mesh)):
        parser.error("--policy-host requires a live camera, --calibration, and --mesh or --save-mesh")
    if args.calibration and not args.policy_host:
        parser.error("--calibration requires --policy-host")
    if args.twin_stream and not args.twin_stream.startswith("ipc://"):
        parser.error("--twin-stream requires a local ipc:// endpoint")
    if args.target_faces < 0:
        parser.error("--target-faces must be nonnegative")
    if not np.isfinite(args.redetect_interval) or args.redetect_interval <= 0:
        parser.error("--redetect-interval must be positive")
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        publish_frame = publish_pose = robot = None
        if args.twin_stream:
            from .twin_stream import publish_frames

            publish_frame = stack.enter_context(publish_frames(args.twin_stream))
        if args.policy_host:
            import zmq

            from inference.zmq_io import protocol

            try:
                T_base_camera = load_calibration(args.calibration)
                validate_transform(T_base_camera, "T_base_camera")
            except (OSError, KeyError, ValueError) as exc:
                parser.error(str(exc))

            address = f"tcp://{args.policy_host}:{args.state_port or protocol.STATE_PORT}"
            socket = stack.enter_context(zmq.Context.instance().socket(zmq.PUB))
            socket.linger = 0
            socket.connect(address)
            print(f"Publishing tracked poses in the FR3 base frame to {address}", flush=True)
            from .robot_view import RobotObserver

            stop = threading.Event()
            stack.callback(stop.set)
            # The robot's joints at each frame's capture time: where the arm and the hand hide the object.
            robot = RobotObserver.connect(
                T_base_camera, f"tcp://{args.policy_host}:{args.diagnostics_port or protocol.DIAGNOSTICS_PORT}", stop)

            def publish_pose(estimate):
                pose = matrix_to_pose(T_base_camera @ pose_matrix(estimate.pose_base))
                socket.send_multipart(protocol.message(protocol.OBJECT_POSE, {
                    "stamp": estimate.stamp_s, "pose": pose, "camera_id": estimate.camera_id, "score": estimate.score,
                }))
                return pose

        Viewer(args, publish_pose, publish_frame, robot).run()


if __name__ == "__main__":
    main()
