"""The L515's frames: one pinhole camera from the two lenses, and the thread that keeps the newest frame."""

import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from inference.core import Rectifier
from inference.perception.fp_live import FramePairs, L515Source

K = np.array([[678.0, 0, 489.0], [0, 678.5, 272.0], [0, 0, 1]])
LENS = (459.0, 460.0, 331.0, 253.0)
UNIT = 0.00025


def rectifier(rotation=np.eye(3), translation=(0.0, 0.0, 0.0), coeffs=(0.0,) * 5, threads=2) -> Rectifier:
    maps = cv2.initUndistortRectifyMap(K, np.array(coeffs), None, K, (960, 540), cv2.CV_32FC1)
    return Rectifier(depth_size=(640, 480), size=(960, 540), depth_K=LENS, rotation=rotation, translation=translation,
                     K=K, maps=maps, depth_unit=UNIT, threads=threads)


def test_depth_is_measured_from_the_color_camera():
    """A slanted plane given in the color camera's frame comes back at its depth there."""
    rotation = cv2.Rodrigues(np.array([0.004, -0.006, 0.012]))[0]
    translation = np.array([0.0005, 0.014, -0.005])
    normal, offset = np.array([0.2, -0.1, 1.0]), 0.6
    v, u = np.mgrid[:480, :640]
    rays = np.stack(((u - LENS[2]) / LENS[0], (v - LENS[3]) / LENS[1], np.ones(u.shape)), axis=-1) @ rotation.T
    raw = np.rint((offset - normal @ translation) / (rays @ normal) / UNIT).astype(np.uint16)
    _, depth = rectifier(rotation, translation)(np.zeros((540, 960, 3), np.uint8), raw)
    v, u = np.mgrid[:540, :960]
    expected = offset / (np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)), axis=-1) @ normal)
    inside = np.zeros(depth.shape, bool)
    inside[20:-20, 60:-60] = True
    assert np.all(depth[inside] > 0)
    assert np.abs(depth - expected)[inside].max() < 1e-3


def test_the_nearer_surface_hides_the_farther_and_missing_depth_stays_missing():
    raw = np.full((480, 640), 3200, np.uint16)
    raw[200:280, 280:360] = 2000
    raw[:, :100] = 0
    _, depth = rectifier()(np.zeros((540, 960, 3), np.uint8), raw)
    row, column = (int(round((pixel - LENS[2 + axis]) / LENS[axis] * K[axis, axis] + K[axis, 2]))
                   for axis, pixel in ((1, 240), (0, 320)))
    assert depth[row, column] == pytest.approx(0.5) and depth[row, column + 200] == pytest.approx(0.8)
    assert np.all(depth[:, :100] == 0)


@pytest.mark.parametrize("threads", [1, 4])
def test_color_is_undistorted_as_opencv_does(threads):
    color = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (540, 960, 3), dtype=np.uint8), (9, 9), 0)
    coeffs = (0.146, -0.492, -0.0006, 0.0004, 0.442)
    maps = cv2.initUndistortRectifyMap(K, np.array(coeffs), None, K, (960, 540), cv2.CV_32FC1)
    undistorted, _ = rectifier(coeffs=coeffs, threads=threads)(color, np.zeros((480, 640), np.uint16))
    assert np.abs(undistorted.astype(int) - cv2.remap(color, *maps, cv2.INTER_LINEAR)).max() <= 2


class Sensor:
    """A camera sensor that delivers its frames from a thread of its own, ``age_s`` after their capture."""

    def __init__(self, stream, size, fps, image, age_s, count=10**6):
        self.stream, self.size, self.fps, self.image, self.age_s, self.count = stream, size, fps, image, age_s, count
        self.streaming, self.opened, self.sent = threading.Event(), None, 0

    def get_stream_profiles(self):
        intrinsics = SimpleNamespace(width=self.size[0], height=self.size[1], coeffs=[0.0] * 5, **dict(zip(
            ("fx", "fy", "ppx", "ppy"), LENS if self.stream == "depth" else (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))))
        profile = SimpleNamespace(
            stream_type=lambda: self.stream, format=lambda: {"depth": "z16", "color": "rgb8"}[self.stream],
            fps=lambda: self.fps, width=lambda: self.size[0], height=lambda: self.size[1],
            get_intrinsics=lambda: intrinsics,
            get_extrinsics_to=lambda _: SimpleNamespace(rotation=np.eye(3).ravel().tolist(), translation=[0.0] * 3))
        profile.as_video_stream_profile = lambda: profile
        return [profile]

    def supports(self, _):
        return False

    def get_depth_scale(self):
        return UNIT

    def open(self, profile):
        self.opened = profile

    def start(self, callback):
        self.streaming.set()

        def deliver():
            while self.streaming.is_set() and self.sent < self.count:
                stamp, number = time.time() - self.age_s, self.sent
                callback(SimpleNamespace(
                    keep=lambda: None, get_timestamp=lambda stamp=stamp: stamp * 1e3, get_data=lambda: self.image,
                    get_frame_timestamp_domain=lambda: "global", get_frame_number=lambda number=number: number))
                self.sent += 1
                time.sleep(1 / self.fps)

        self.thread = threading.Thread(target=deliver, daemon=True)
        self.thread.start()

    def stop(self):
        self.streaming.clear()
        self.thread.join()

    def close(self):
        self.opened = None


@pytest.fixture
def camera(monkeypatch):
    def make(depth_count=10**6, **options):
        depth = Sensor("depth", (640, 480), 30, np.full((480, 640), 3200, np.uint16), 0.030, depth_count)
        color = Sensor("color", (960, 540), options.get("color_fps", 30), np.full((540, 960, 3), 90, np.uint8), 0.035)
        device = SimpleNamespace(first_depth_sensor=lambda: depth, query_sensors=lambda: [depth, color])
        monkeypatch.setitem(sys.modules, "pyrealsense2", SimpleNamespace(
            context=lambda: SimpleNamespace(query_devices=lambda: [device]), option=SimpleNamespace(global_time_enabled=0),
            stream=SimpleNamespace(depth="depth", color="color"), format=SimpleNamespace(z16="z16", rgb8="rgb8"),
            timestamp_domain=SimpleNamespace(global_time="global")))
        return L515Source(require_capture_time=True, **options), depth, color
    return make


@pytest.mark.parametrize("color_fps", [30, 60])
def test_pairs_are_current_and_close_in_time(camera, color_fps):
    source, depth, color = camera(color_fps=color_fps)
    frames = [source.newest() for _ in range(20)]
    source.close()
    stamps = np.array([frame.stamp for frame in frames])
    assert np.all(np.diff(stamps) > 0)
    assert max(abs(frame.stamp - frame.depth_stamp) for frame in frames) <= 0.5 / 30
    assert np.median([frame.received - frame.stamp for frame in frames]) < 0.06
    assert frames[-1].depth[270, 480] == pytest.approx(0.8) and frames[-1].color[270, 480, 0] == 90
    assert depth.opened is None and color.opened is None and not source.thread.is_alive()


def test_a_slow_caller_gets_the_newest_frame_once(camera):
    source, _, _ = camera()
    first = source.newest()
    time.sleep(0.3)
    second, third = source.newest(), source.newest()
    source.close()
    assert second.index >= first.index + 6 and third.index == second.index + 1


def test_a_camera_that_stops_reaches_the_caller(camera, monkeypatch):
    monkeypatch.setattr(FramePairs, "take", lambda self, _, take=FramePairs.take: take(self, 0.2))
    source, _, _ = camera(depth_count=3)
    with pytest.raises(RuntimeError, match="within 5 s"):
        for _ in range(10):
            source.newest()
    source.close()


def test_a_depth_frame_waits_for_a_color_frame_close_to_it():
    pairs = FramePairs(0.0167)
    pairs.add_color(1.000, "old")
    pairs.add_depth(1.030, "depth")
    assert pairs.take(0.01) is None
    pairs.add_depth(1.030, "depth")
    pairs.add_color(1.033, "near")
    pairs.add_color(1.050, "late")
    assert pairs.take(0.01) == (1.033, "near", 1.030, "depth")
    assert pairs.take(0.01) is None
