"""The live object pose without ROS: one camera -> FoundationPose (seawee1/FoundationPose-TensorRT: TensorRT refiner and
scorer, the Isaac ROS FoundationPose ONNX models) -> the FR3 base frame -> :class:`.pose_fusion.PoseFusion` ->
ZeroMQ ``object_pose`` to the policy server (inference/zmq_io/protocol.py). Runs in the FoundationPose venv
(env/setup_fp_env.sh: ``.venv-fp``).

    # replay a recorded RGB-D sequence (FoundationPose's YCBInEOAT layout: rgb/, depth/ [mm png], masks/, cam_K.txt)
    python -m inference.perception.fp_live --replay DIR --mesh DIR/mesh/textured_simple.obj --no-publish
    # the L515 (pyrealsense2 built for this Python), the registration mask from a box drawn on the first frame
    python -m inference.perception.fp_live --l515 --mesh object.obj --calibration camera_0.yaml --policy-host 127.0.0.1

Each camera frame: the first one registers (FoundationPose's 252-hypothesis search on the masked object), every later
one tracks from the last pose. The newest frame is always the one processed: frames that arrive while a step runs are
dropped (counted), so the delivered pose is as fresh as the computation allows. Each estimate goes to the fusion with
its capture stamp; the fused pose is published with that capture stamp, so the policy reads its true age
(object_age_s; training: delays up to 150 ms at 30 Hz).

Timing printed every ``--report-s``: register / track step times, the age at publication (publish time minus capture
time: the perception's whole latency on this PC), the processed and dropped frame rates.
"""

from __future__ import annotations

import os

# One thread for BLAS / OpenMP before NumPy loads: the fusion's 12x12 algebra gains nothing from threads, and idle
# OpenBLAS / torch worker threads spin and slow FoundationPose's launch-bound tracking step (measured: 36 -> 17 ms).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from collections import deque
import glob
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inference.core import Rectifier

from .pose_fusion import CameraNoise, PoseEstimate, PoseFusion, PoseFusionConfig


@dataclass
class Frame:
    color: np.ndarray
    """(H, W, 3) uint8 RGB."""
    depth: np.ndarray
    """(H, W) float32 [m], 0 = no return, aligned to the color."""
    stamp: float
    """Capture time, Unix [s]."""
    index: int
    received: float = float("nan")
    """When the camera's frame reached this PC, Unix [s]."""
    depth_stamp: float = float("nan")
    """The depth image's own capture time, Unix [s]."""


class ReplaySource:
    """A recorded sequence at ``fps``, stamped as if captured now (the camera's newest frame semantics)."""

    def __init__(self, directory: str, fps: float = 30.0):
        import cv2

        self.cv2 = cv2
        self.files = sorted(glob.glob(os.path.join(directory, "rgb", "*.png")))
        if not self.files:
            raise FileNotFoundError(f"no rgb/*.png in {directory}")
        self.K = np.loadtxt(os.path.join(directory, "cam_K.txt")).reshape(3, 3)
        self.period = 1.0 / fps
        self.start = None
        self.last = -1

    def mask(self) -> np.ndarray:
        mask = self.cv2.imread(self.files[0].replace("rgb", "masks"), -1)
        return (mask if mask.ndim == 2 else mask.max(axis=2)) > 0

    def newest(self) -> Frame | None:
        """The newest frame after the last one returned (None after the last); blocks until its frame time."""
        now = time.monotonic()
        if self.start is None:
            self.start = now
        index = max(int((now - self.start) / self.period), self.last + 1)
        self.last = index
        if index >= len(self.files):
            return None
        wait = self.start + index * self.period - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        color = self.cv2.imread(self.files[index])[..., ::-1].copy()
        depth = self.cv2.imread(self.files[index].replace("rgb", "depth"), -1).astype(np.float32) / 1e3
        return Frame(color, depth, time.time(), index)


class FramePairs:
    """The newest depth frame with the color frame nearest to it in time, handed out once.

    The camera's two sensors deliver on their own threads (:meth:`add_color`, :meth:`add_depth`). A depth frame that is not
    taken before the next one arrives is dropped. A pair is ready as soon as a color frame within ``tolerance_s`` of the
    depth frame has arrived (librealsense's own pairing rule: half a depth period)."""

    def __init__(self, tolerance_s: float):
        self.tolerance_s = tolerance_s
        self.changed = threading.Condition()
        self.colors: deque[tuple[float, object]] = deque(maxlen=4)
        self.depth: tuple[float, object] | None = None

    def add_color(self, stamp: float, frame) -> None:
        with self.changed:
            self.colors.append((stamp, frame))
            self.changed.notify_all()

    def add_depth(self, stamp: float, frame) -> None:
        with self.changed:
            self.depth = stamp, frame
            self.changed.notify_all()

    def _pair(self):
        if self.depth is None or not self.colors:
            return None
        color = min(self.colors, key=lambda item: abs(item[0] - self.depth[0]))
        return (*color, *self.depth) if abs(color[0] - self.depth[0]) <= self.tolerance_s else None

    def take(self, timeout_s: float):
        """(color stamp, color frame, depth stamp, depth frame); None when no pair came within ``timeout_s``."""
        with self.changed:
            pair = self.changed.wait_for(self._pair, timeout_s)
            self.depth = None
            return pair


def _profile(rs, sensor, stream, size, fmt, fps):
    """The sensor's stream profile of this size, format and rate."""
    rates = set()
    for profile in sensor.get_stream_profiles():
        if profile.stream_type() != stream or profile.format() != fmt:
            continue
        video = profile.as_video_stream_profile()
        if (video.width(), video.height()) == tuple(size):
            rates.add(profile.fps())
            if profile.fps() == fps:
                return video
    raise RuntimeError(f"The camera has no {stream} at {size[0]}x{size[1]} and {fps} fps (rates: {sorted(rates)})")


class L515Source:
    """Live frames of one L515: color undistorted, depth aligned to it, the color frame's capture time.

    Both sensors stream straight into :class:`FramePairs`, without librealsense's pipeline and its synchronizer. A thread
    of its own rectifies each pair (inference.core.Rectifier, which releases the interpreter lock) and keeps the newest one,
    while the caller tracks the one before. The depth is measured along the color camera's axis, the frame T_base_camera
    is calibrated for; librealsense's own alignment keeps the depth lens's value, off by the lenses' distance along the axis.

    ``color_fps`` 60 beside the 30 Hz depth: the color frame nearest to a depth frame has then usually arrived before it.
    ``python -m inference.perception.l515_latency`` measures both rates on this machine."""

    def __init__(
        self, serial: str = "", fps: int = 30, color_size=(960, 540), depth_size=(640, 480),
        *, color_fps: int = 30, depth_preset: str | None = None, require_capture_time: bool = False,
    ):
        import cv2
        import pyrealsense2 as rs

        self.rs = rs
        self.require_capture_time = require_capture_time
        self.context = rs.context()
        devices = [device for device in self.context.query_devices()
                   if not serial or device.get_info(rs.camera_info.serial_number) == serial]
        if not devices:
            raise RuntimeError(f"No RealSense camera {serial or ''} is connected")
        self.device = devices[0]
        depth_sensor = self.device.first_depth_sensor()
        color_sensor = next(sensor for sensor in self.device.query_sensors()
                            if any(profile.stream_type() == rs.stream.color for profile in sensor.get_stream_profiles()))
        depth_stream = _profile(rs, depth_sensor, rs.stream.depth, depth_size, rs.format.z16, fps)
        color_stream = _profile(rs, color_sensor, rs.stream.color, color_size, rs.format.rgb8, color_fps)
        for sensor in (depth_sensor, color_sensor):
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)
        self.depth_scale = depth_sensor.get_depth_scale()
        intrinsics, lens = color_stream.get_intrinsics(), depth_stream.get_intrinsics()
        if any(lens.coeffs):
            raise RuntimeError(f"The depth stream has lens distortion {lens.coeffs}: L515Source expects none")
        # The factory calibration between the two lenses (librealsense stores the rotation by columns).
        between = depth_stream.get_extrinsics_to(color_stream)
        self.K = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]])
        self.rectify = Rectifier(
            depth_size=(lens.width, lens.height), size=(intrinsics.width, intrinsics.height),
            depth_K=(lens.fx, lens.fy, lens.ppx, lens.ppy), rotation=np.reshape(between.rotation, (3, 3)).T,
            translation=between.translation, K=self.K, depth_unit=self.depth_scale,
            maps=cv2.initUndistortRectifyMap(
                self.K, np.asarray(intrinsics.coeffs), None, self.K, color_size, cv2.CV_32FC1),
        )
        print("L515 depth lens in the color frame [mm]: "
              + ", ".join(f"{1e3 * value:.1f}" for value in between.translation), flush=True)
        self.pairs = FramePairs(0.5 / fps)
        # Each sensor's last frames: their age on arrival at this process [s].
        self.arrival_age_s = {"color": deque(maxlen=600), "depth": deque(maxlen=600)}
        self.domain_checked = False
        self.last_stamp = float("-inf")
        self.changed = threading.Condition()
        self.frame: Frame | None = None
        self.failure: Exception | None = None
        self.stopping = False
        self.sensors = []
        try:
            for sensor, stream, name, add in ((depth_sensor, depth_stream, "depth", self.pairs.add_depth),
                                              (color_sensor, color_stream, "color", self.pairs.add_color)):
                sensor.open(stream)
                self.sensors.append(sensor)
                sensor.start(self._receiver(name, add))
            if depth_preset is not None:
                # The L515 stores depth settings per resolution. Apply them to the active stream.
                preset = {"short-range": rs.l500_visual_preset.short_range,
                          "max-range": rs.l500_visual_preset.max_range}[depth_preset]
                depth_sensor.set_option(rs.option.visual_preset, float(preset))
                print(f"L515 {depth_preset} preset | firmware minimum depth "
                      f"{depth_sensor.get_option(rs.option.min_distance):g} mm", flush=True)
        except Exception:
            self._stop_sensors()
            raise
        self.thread = threading.Thread(target=self._capture, name="l515-capture", daemon=True)
        self.thread.start()

    def _receiver(self, name: str, add):
        """The sensor's callback: the frame with its capture time (the arrival time without a global clock)."""
        ages, global_time = self.arrival_age_s[name], self.rs.timestamp_domain.global_time

        def receive(frame) -> None:
            now = time.time()
            frame.keep()
            stamp = frame.get_timestamp() * 1e-3 if frame.get_frame_timestamp_domain() == global_time else now
            ages.append(now - stamp)
            add(stamp, (frame, now))

        return receive

    def _capture(self) -> None:
        try:
            while not self.stopping:
                frame = self._read()
                with self.changed:
                    self.frame = frame
                    self.changed.notify_all()
        except Exception as error:  # noqa: BLE001 - handed to the caller of newest()
            with self.changed:
                self.failure = error
                self.changed.notify_all()

    def newest(self) -> Frame:
        """The newest frame not returned yet; blocks until there is one. Raises what stopped the camera."""
        with self.changed:
            while self.frame is None and self.failure is None:
                self.changed.wait()
            if self.frame is None:
                raise self.failure
            frame, self.frame = self.frame, None
            return frame

    def _stop_sensors(self) -> None:
        for sensor in self.sensors:
            try:
                sensor.stop()
            except RuntimeError:
                pass
            sensor.close()
        self.sensors = []

    def close(self) -> None:
        self.stopping = True
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=6.0)
        self._stop_sensors()

    def _read(self) -> Frame:
        sync_deadline = time.monotonic() + 5.0
        while True:
            pair = self.pairs.take(5.0)
            if pair is None:
                raise RuntimeError("No color and depth frame arrived from the L515 within 5 s")
            stamp, (color_frame, color_at), depth_stamp, (depth_frame, depth_at) = pair
            received = max(color_at, depth_at)
            global_time = color_frame.get_frame_timestamp_domain() == self.rs.timestamp_domain.global_time
            if not self.require_capture_time or (
                global_time and 0.0 <= received - stamp <= 1.0 and stamp > self.last_stamp
            ):
                break
            # Librealsense's hardware clock fit can briefly put capture times in the future at startup.
            if time.monotonic() >= sync_deadline:
                raise RuntimeError("L515 did not produce valid global-time capture stamps")
        if not self.domain_checked:
            if not global_time:
                print("WARNING: frame timestamps use host receipt time", flush=True)
            self.domain_checked = True
        color, depth = self.rectify(np.asanyarray(color_frame.get_data()), np.asanyarray(depth_frame.get_data()))
        self.last_stamp = stamp
        return Frame(color, depth, stamp, color_frame.get_frame_number(), received, depth_stamp)

    def box_mask(self, frame: Frame) -> np.ndarray:
        """A registration mask from a box drawn on the frame (OpenCV window; WSLg shows it)."""
        import cv2

        x, y, w, h = cv2.selectROI("draw a box around the object, then Enter", frame.color[..., ::-1].copy())
        cv2.destroyAllWindows()
        mask = np.zeros(frame.depth.shape, dtype=bool)
        mask[y:y + h, x:x + w] = True
        return mask & (frame.depth > 0)


def load_calibration(path: str | None) -> np.ndarray:
    """T_base_camera (4, 4) from the l515_camera calibration YAML; identity without one (poses in the camera frame)."""
    if not path:
        return np.eye(4)
    import yaml

    return np.asarray(yaml.safe_load(Path(path).read_text())["T_base_camera"], dtype=np.float64)


def matrix_to_pose(T: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()])


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.track_ms, self.fusion_ms, self.ages_ms = [], [], []
        self.frames, self.dropped, self.rejected = 0, 0, 0
        self.started = time.monotonic()

    def report(self, label: str = "") -> str:
        with self.lock:
            elapsed = time.monotonic() - self.started
            def stat(values, name):
                values = np.array(values)
                if not values.size:
                    return f"{name} ms -"
                return f"{name} ms median {np.median(values):5.1f} p95 {np.percentile(values, 95):5.1f}"

            line = (f"{label}{self.frames / elapsed:5.1f} Hz processed, {self.dropped / elapsed:5.1f} Hz dropped, "
                    f"{self.rejected} rejected | {stat(self.track_ms, 'track')} | {stat(self.fusion_ms, 'kalman')} | "
                    f"{stat(self.ages_ms, 'age at publish')}")
            self.reset()
        return line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", help="a recorded sequence directory (rgb/, depth/, masks/, cam_K.txt)")
    source.add_argument("--l515", action="store_true")
    parser.add_argument("--l515-color-fps", type=int, choices=(30, 60), default=30,
                        help="L515 color rate; inference.perception.l515_latency measures which one arrives earlier")
    parser.add_argument("--serial", default="")
    parser.add_argument("--mesh", required=True, help="the object mesh [m]; its frame is the object frame")
    parser.add_argument("--calibration", help="T_base_camera YAML (l515_camera README); default: the camera frame")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--no-publish", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=252)
    parser.add_argument("--est-refine-iter", type=int, default=5)
    parser.add_argument("--track-refine-iter", type=int, default=1)  # vs 3: 0.2 mm / 0.26 deg median
    parser.add_argument("--downsample-width", type=int, default=0, help="0: full resolution")
    parser.add_argument("--report-s", type=float, default=2.0)
    parser.add_argument("--duration-s", type=float, default=0.0, help="stop after this long (0: run until Ctrl-C)")
    args = parser.parse_args()

    from foundationpose_tensorrt import FoundationPoseWrapperConfig

    from .refiner import Tracker

    camera = ReplaySource(args.replay) if args.replay else L515Source(args.serial, color_fps=args.l515_color_fps)
    T_base_camera = load_calibration(args.calibration)
    fusion = PoseFusion(PoseFusionConfig(cameras={args.camera_id: CameraNoise()}))
    socket = None
    if not args.no_publish:
        import zmq

        from inference.zmq_io import protocol as p

        socket = zmq.Context.instance().socket(zmq.PUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{args.policy_host}:{p.STATE_PORT}")

    # Engines: weights/tensorrt/{refiner,scorer}_cs<chunk>.plan of the FoundationPose-TensorRT checkout.
    estimator = Tracker(cfg=FoundationPoseWrapperConfig(
        downsample_width=args.downsample_width or None, est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter, chunk_size=args.chunk_size))
    estimator.set_camera_intrinsics(camera.K)
    mesh = Tracker.load_mesh(args.mesh)

    first = camera.newest()
    mask = camera.mask() if args.replay else camera.box_mask(first)
    estimator.reset_scene(first.color, first.depth)
    started = time.perf_counter()
    pose_cam = estimator.add_object("object", mesh, mask)
    print(f"registration (first call, engines loaded and warmed): {(time.perf_counter() - started) * 1e3:.0f} ms",
          flush=True)
    started = time.perf_counter()
    pose_cam = estimator.register_object("object")
    print(f"registration: {(time.perf_counter() - started) * 1e3:.0f} ms", flush=True)
    fusion.add(PoseEstimate(args.camera_id, first.stamp, matrix_to_pose(T_base_camera @ pose_cam), 1.0, "register"))

    stats = Stats()
    last_index = first.index
    last_report = time.monotonic()
    end = time.monotonic() + args.duration_s if args.duration_s else float("inf")
    try:
        while time.monotonic() < end:
            frame = camera.newest()
            if frame is None:
                break
            stats.dropped += max(0, frame.index - last_index - 1)
            last_index = frame.index
            started = time.perf_counter()
            pose_cam = estimator.step_scene(frame.color, frame.depth)["object"]
            stats.track_ms.append((time.perf_counter() - started) * 1e3)
            stats.frames += 1
            started = time.perf_counter()
            update = fusion.add(PoseEstimate(args.camera_id, frame.stamp,
                                             matrix_to_pose(T_base_camera @ pose_cam), 1.0, "track"))
            stats.fusion_ms.append((time.perf_counter() - started) * 1e3)
            stats.rejected += int(not update.accepted)
            if update.delivered is not None and socket is not None:
                socket.send_multipart(p.message(p.OBJECT_POSE, {
                    "stamp": update.delivered.stamp_s, "pose": update.delivered.pose_base,
                    "camera_id": args.camera_id, "score": update.delivered.score}))
            if update.delivered is not None:
                stats.ages_ms.append((time.time() - update.delivered.stamp_s) * 1e3)
            if time.monotonic() - last_report >= args.report_s:
                print(stats.report(), flush=True)
                last_report = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        if args.l515:
            camera.close()
    print(stats.report("final: "), flush=True)


if __name__ == "__main__":
    main()
