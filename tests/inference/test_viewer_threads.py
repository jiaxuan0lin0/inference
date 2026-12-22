"""The viewer's threads: a slow window does not slow the tracking, and events and failures cross between them."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from inference.perception import fp_viewer
from inference.perception.fp_live import Frame


class Source:
    """Frames at 100 Hz."""

    K = np.eye(3)
    index = 0

    def newest(self) -> Frame:
        time.sleep(0.01)
        self.index += 1
        now = time.time()
        return Frame(np.zeros((540, 960, 3), np.uint8), np.zeros((540, 960), np.float32), now, self.index, now)


class Tracker:
    """Accepts every frame."""

    lost, reason, mesh_label, diameter = False, "", "Mesh", 0.1

    def __init__(self) -> None:
        self.threads, self.order = set(), []

    def step(self, frame, deliver):
        self.threads.add(threading.current_thread().name)
        deliver(SimpleNamespace(stamp_s=frame.stamp, pose_base=np.array([0, 0, 0.6, 0, 0, 0, 1.0])))
        self.order.append("bookkeeping")
        return np.zeros((540, 960, 3), np.uint8), 1.0, 1.0


@pytest.fixture
def viewer(monkeypatch):
    published = []
    viewer = fp_viewer.Viewer(SimpleNamespace(replay=None, object=None, redetect_interval=0.4), published.append)
    viewer.source, viewer.tracker = Source(), Tracker()
    viewer.preview = SimpleNamespace(observe=lambda *a: None, set_session=lambda *a: None, drag=None,
                                     panes=lambda height, **_: np.zeros((height, 100, 3), np.uint8))
    viewer.published = published
    for name in ("namedWindow", "resizeWindow", "setMouseCallback", "destroyAllWindows"):
        monkeypatch.setattr(fp_viewer.cv2, name, lambda *a: None, raising=False)
    monkeypatch.setattr(fp_viewer.cv2, "getWindowProperty", lambda *a: 1.0, raising=False)
    return viewer


def test_a_slow_window_does_not_slow_the_tracking(viewer, monkeypatch):
    end = time.monotonic() + 1.0
    monkeypatch.setattr(fp_viewer.cv2, "imshow", lambda *a: time.sleep(0.2), raising=False)
    monkeypatch.setattr(fp_viewer.cv2, "waitKey", lambda _: ord("q") if time.monotonic() > end else 0xFF, raising=False)
    viewer.run()
    assert len(viewer.published) > 40 and viewer.tracker.threads == {"tracking"}


def test_keys_reach_the_worker(viewer, monkeypatch):
    keys = iter([0xFF] * 5 + [ord("r")] + [0xFF] * 20)
    monkeypatch.setattr(fp_viewer.cv2, "imshow", lambda *a: None, raising=False)

    def wait_key(_):
        time.sleep(0.01)
        return next(keys, ord("q"))

    monkeypatch.setattr(fp_viewer.cv2, "waitKey", wait_key, raising=False)
    viewer.run()
    assert viewer.tracker is None and viewer.status == "Draw a box around the object."


def test_a_failure_in_the_worker_ends_the_window(viewer, monkeypatch):
    monkeypatch.setattr(fp_viewer.cv2, "imshow", lambda *a: None, raising=False)
    monkeypatch.setattr(fp_viewer.cv2, "waitKey", lambda _: 0xFF, raising=False)
    monkeypatch.setattr(viewer, "update", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        viewer.run()
