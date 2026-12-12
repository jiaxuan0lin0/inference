"""The desktop viewer's depth checks and FoundationPose seed handoff."""

from concurrent.futures import Future
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh

from inference.perception.fp_live import Frame
from inference.perception.fp_mesh_view import object_cloud, render_cloud
from inference.perception.fp_motion import MotionReference, rigid_motion
from inference.perception.fp_tracking import (
    TrackingSession, depth_match, depth_support, depth_without_robot, robot_depth,
)
from inference.perception.robot_view import RobotView
from inference.perception.fp_viewer import TargetNotVisible, Viewer


class Seed:
    def __init__(self, value):
        self.value = np.array(value)

    def clone(self):
        return Seed(self.value)

    def new_tensor(self, value):
        return Seed(value)

    def __setitem__(self, key, value):
        self.value[key] = value.value


def frame(stamp: float, depth_m: float) -> Frame:
    return Frame(np.zeros((120, 160, 3), dtype=np.uint8), np.full((120, 160), depth_m), stamp, 0)


def test_depth_check_rejects_background_occlusion_and_missing_depth():
    K = np.array([[200, 0, 80], [0, 200, 60], [0, 0, 1]])
    x, y = np.meshgrid(np.linspace(-0.08, 0.08, 32), np.linspace(-0.08, 0.08, 32))
    samples = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    pose = np.eye(4)
    pose[2, 3] = 0.5
    assert depth_support(samples, pose, frame(0, 0.5).depth, K) == 1.0
    for depth in (0.65, 0.35, 0):
        assert depth_support(samples, pose, frame(0, depth).depth, K) == 0.0


CAMERA = np.array([[200, 0, 80], [0, 200, 60], [0, 0, 1]])


def plate_scene(stamp: float, x_m: float = 0.0, occluder_columns: slice | None = None) -> Frame:
    """A 16 cm plate 0.5 m from the camera, ``x_m`` to the right, before a wall at 0.8 m; an occluder at 0.3 m."""
    depth = np.full((120, 160), 0.8)
    left = 46 + round(x_m * 400)  # Two pixels wider than the plate: the grid's border cells see it too.
    depth[26:94, left:left + 68] = 0.495
    if occluder_columns is not None:
        depth[:, occluder_columns] = 0.3
    return Frame(np.zeros((120, 160, 3), dtype=np.uint8), depth, stamp, 0)


def plate_pose(x_m: float = 0.0) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = [x_m, 0, 0.5]
    return pose


def plate_tracker(robot=None) -> tuple[TrackingSession, list]:
    """A session on the plate whose refiner returns its seed unchanged."""
    mesh = trimesh.creation.box(extents=(0.16, 0.16, 0.01))
    model = SimpleNamespace(model_center=np.zeros(3), tracking_pose=Seed(plate_pose()))
    refined = []

    def step_scene(color, depth):
        refined.append(model.tracking_pose.value.copy())
        return {"target": refined[-1]}

    wrapper = SimpleNamespace(est={"target": model}, camera_intrinsics=CAMERA, step_scene=step_scene)
    return TrackingSession(wrapper, mesh, robot=robot), refined


def test_depth_check_leaves_out_what_an_occluder_hides_and_rejects_a_see_through_pose():
    samples, _ = trimesh.sample.sample_surface(trimesh.creation.box(extents=(0.16, 0.16, 0.01)), 6000, seed=0)
    # The occluder covers the left 60 % of the plate: the visible 40 % agrees with the pose.
    covered = depth_match(samples, plate_pose(), plate_scene(0, occluder_columns=slice(0, 86)).depth, CAMERA)
    assert covered.verifiable and covered.support > 0.95
    assert 0.35 < covered.visible_fraction < 0.45
    # Counted against the whole silhouette, as before, the right pose would have failed a 45 % threshold.
    assert np.count_nonzero(covered.matched) / np.count_nonzero(covered.silhouette) < 0.45
    # A pose 10 cm off sees through to the wall on most of its silhouette: contradicted, not hidden.
    wrong = depth_match(samples, plate_pose(0.10), plate_scene(0).depth, CAMERA)
    assert wrong.verifiable and wrong.support < 0.45
    # With 90 % of the plate covered the pose cannot be verified.
    hidden = depth_match(samples, plate_pose(), plate_scene(0, occluder_columns=slice(0, 106)).depth, CAMERA)
    assert not hidden.verifiable and hidden.support == 0.0


def test_robot_on_the_object_is_hidden_from_the_check_and_blanked_for_the_refiner():
    samples, _ = trimesh.sample.sample_surface(trimesh.creation.box(extents=(0.16, 0.16, 0.01)), 6000, seed=0)
    frame = plate_scene(0)
    # A finger 1.5 cm thick lies on the plate's left half: inside the depth tolerance, so it looks like the plate.
    frame.depth[40:80, 48:80] = 0.48
    x, y = np.meshgrid(np.linspace(-0.08, 0.0, 40), np.linspace(-0.05, 0.05, 50))
    finger = RobotView(np.c_[x.ravel(), y.ravel(), np.full(x.size, 0.48)], np.eye(4))
    robot = robot_depth(finger, CAMERA, frame.depth)
    blind = depth_match(samples, plate_pose(), frame.depth, CAMERA)
    aware = depth_match(samples, plate_pose(), frame.depth, CAMERA, robot)
    assert blind.visible_fraction == 1.0 and blind.support > 0.95
    assert 0.4 < aware.visible_fraction < 0.75 and aware.support > 0.95
    assert not aware.matched[15, 16] and aware.matched[15, 26]

    blanked = depth_without_robot(frame.depth, robot)
    assert blanked[60, 64] == 0 and blanked[60, 104] == 0.495 and blanked[10, 10] == 0.8
    # Where the robot is expected but the camera sees far behind it, the depth is not the robot's: kept.
    frame.depth[40:80, 48:80] = 0.8
    assert depth_without_robot(frame.depth, robot)[60, 64] == 0.8


def test_hidden_object_is_not_lost_and_tracks_again_when_it_shows():
    tracker, _ = plate_tracker()
    tracker.anchor(plate_scene(1.0), plate_pose())
    for index in range(5):
        overlay, _, _ = tracker.step(plate_scene(1.03 + 0.03 * index, occluder_columns=slice(0, 160)))
        assert overlay is None and tracker.reason.startswith("occluded")
    assert tracker.rejected == 0 and not tracker.lost
    overlay, _, support = tracker.step(plate_scene(1.2))
    assert overlay is not None and support > 0.95


def hand_at(x_m: float) -> RobotView:
    hand = np.eye(4)
    hand[0, 3] = x_m
    return RobotView(np.array([[5.0, 5.0, 1.0]]), hand)  # The robot's surface is outside the image.


def test_carried_object_is_found_with_the_hand_only_when_its_old_place_is_seen_empty():
    views = {1.0: hand_at(0.3), 2.0: hand_at(0.4), 3.0: hand_at(0.5)}
    tracker, refined = plate_tracker(robot=views.get)
    tracker.anchor(plate_scene(1.0), plate_pose())
    # A second later the grasp has carried the plate 10 cm: its old place shows the wall.
    refined.clear()
    overlay, _, _ = tracker.step(plate_scene(2.0, x_m=0.10))
    assert overlay is not None
    np.testing.assert_allclose([seed[0, 3] for seed in refined], [0.0, 0.10])
    np.testing.assert_allclose(tracker.filter.latest().pose_base[:3], [0.10, 0, 0.5], atol=1e-3)
    # The hand moves on while something covers the plate's place: the plate may still be there, so the pose moved
    # with the hand is not tried.
    refined.clear()
    overlay, _, _ = tracker.step(plate_scene(3.0, x_m=0.10, occluder_columns=slice(0, 160)))
    assert overlay is None and tracker.reason.startswith("occluded") and len(refined) == 1


def test_point_cloud_uses_measured_depth_rgb_and_object_frame():
    rgb = np.zeros((6, 6, 3), dtype=np.uint8)
    rgb[3, 3] = [69, 9, 164]
    depth = np.full((6, 6), np.nan)
    depth[3, 0] = 2.0
    depth[3, 3] = 0.5
    K = np.array([[100, 0, 3], [0, 100, 3], [0, 0, 1]])
    pose = np.eye(4)
    pose[2, 3] = 0.5
    points, colors = object_cloud(rgb, depth, K, pose, np.array([[-0.1] * 3, [0.1] * 3]), 0.02)
    np.testing.assert_array_equal(points, [[0, 0, 0]])
    np.testing.assert_array_equal(colors, [[164, 9, 69]])
    pose[2, 3] = 0.4
    pixels = render_cloud(np.vstack((points, [0, 0, 0.1])), np.vstack((colors, [1, 2, 3])),
                          12, pose, np.array([[12, 0, 6], [0, 12, 6], [0, 0, 1]]))
    np.testing.assert_array_equal(pixels[6, 6], colors[0])


def test_tracking_uses_centered_prediction_and_keeps_last_trusted_seed_on_loss():
    mesh = trimesh.creation.box(extents=(0.16, 0.16, 0.01))
    mesh.apply_translation((0.03, 0, 0))
    pose = np.eye(4)
    pose[2, 3] = 0.5
    centered = pose.copy()
    centered[0, 3] = 0.03
    model = SimpleNamespace(
        model_center=np.array([0.03, 0, 0]), tracking_pose=Seed(centered), draw_image=lambda color, transform: color,
    )
    seeds_seen = []

    def step_scene(color, depth):
        seeds_seen.append(model.tracking_pose.value.copy())
        model.tracking_pose = Seed(centered if depth[0, 0] < 0.6 else centered + 3)
        return {"target": pose}

    wrapper = SimpleNamespace(
        est={"target": model}, camera_intrinsics=np.array([[200, 0, 80], [0, 200, 60], [0, 0, 1]]),
        step_scene=step_scene,
    )
    tracker = TrackingSession(wrapper, mesh)
    tracker.anchor(frame(1, 0.5), pose)
    overlay, _, _ = tracker.step(frame(1.03, 0.5))
    assert overlay is not None
    np.testing.assert_allclose(seeds_seen[0], centered)
    accepted = tracker.filter.latest()
    for index in range(3):
        overlay, _, score = tracker.step(frame(1.06 + index * 0.03, 0.8))
        assert overlay is None and score == 0.0
        np.testing.assert_allclose(model.tracking_pose.value, centered)
    assert tracker.lost and tracker.filter.latest() is accepted

    tracker.anchor(frame(1.3, 0.5), pose)
    assert not tracker.lost
    assert tracker.filter.latest().stamp_s == 1.3


def test_rigid_motion_rejects_occluding_tracks_on_a_nearly_planar_surface():
    rng = np.random.default_rng(3)
    old = np.c_[rng.uniform(-0.1, 0.1, size=(24, 2)), np.full(24, 0.55)]
    angle = 0.28
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    translation = np.array([0.08, -0.05, 0.02])
    new = old @ rotation.T + translation
    new[::4] += [0.12, 0, -0.15]
    result = rigid_motion(old, new)
    np.testing.assert_allclose(result[:3, :3], rotation, atol=1e-10)
    np.testing.assert_allclose(result[:3, 3], translation, atol=1e-10)


def test_image_motion_seeds_a_fast_translation_using_measured_depth():
    rng = np.random.default_rng(5)
    previous = np.zeros((120, 160), dtype=np.uint8)
    previous[26:94, 45:105] = rng.integers(10, 245, (68, 60), dtype=np.uint8)
    previous = cv2.GaussianBlur(previous, (3, 3), 0)
    dx = 14
    current = cv2.warpAffine(previous, np.float32([[1, 0, dx], [0, 1, 0]]), (160, 120))
    depth = np.full((240, 320), 0.6, dtype=np.float32)
    support = previous > 0
    K = np.array([[300, 0, 160], [0, 300, 120], [0, 0, 1]])
    pose = np.eye(4)
    pose[2, 3] = 0.6
    reference = MotionReference.capture(previous, depth, support, K, pose, 1.0)
    result = reference.predict(current, depth, K, 1.03)
    np.testing.assert_allclose(result[:3, 3], [2 * dx * 0.6 / 300, 0, 0.6], atol=0.002)
    assert reference.predict(current, depth, K, 1.3) is None
    recovered = reference.predict(current, depth, K, 1.3, recovering=True)
    np.testing.assert_allclose(recovered, result, atol=0.002)


def test_quick_retrack_reuses_orientation_only_when_it_matches_the_new_mask():
    K = np.array([[200, 0, 80], [0, 200, 60], [0, 0, 1]])
    mesh = trimesh.creation.box(extents=(0.08, 0.08, 0.01))
    pose = np.eye(4)
    pose[2, 3] = 0.5
    model = SimpleNamespace(
        model_center=np.zeros(3), tracking_pose=Seed(pose[None]),
        guess_translation=lambda depth, mask, K: np.array([0.08, 0, 0.5]),
    )
    seen = []
    refined = pose.copy()
    refined[0, 3] = 0.08

    def step_scene(color, depth):
        seen.append(model.tracking_pose.value.copy())
        model.tracking_pose = Seed(refined[None])
        return {"target": refined}

    session = TrackingSession(SimpleNamespace(est={"target": model}, camera_intrinsics=K, step_scene=step_scene), mesh)
    session.anchor(frame(1.0, 0.5), pose)
    target = np.zeros((120, 160), dtype=bool)
    target[44:77, 96:129] = True
    assert not session.quick_reacquire(frame(1.03, 0.8), target)
    np.testing.assert_allclose(model.tracking_pose.value, pose[None])
    newer = frame(1.06, 0.8)
    newer.depth[target] = 0.5
    assert session.quick_reacquire(newer, target)
    np.testing.assert_allclose(seen[-1][0, :3, :3], pose[:3, :3])
    np.testing.assert_allclose(session.filter.latest().pose_base[:3], refined[:3, 3])


def test_missed_redetection_retries_without_a_fixed_pause(monkeypatch):
    viewer = Viewer(SimpleNamespace(replay=None, object="mug", redetect_interval=0.4))
    viewer.source = object()
    viewer.recovery = SimpleNamespace(local_reacquire=lambda current: False)
    viewer.detection = Future()
    viewer.detection_source = viewer.source
    started = []
    monkeypatch.setattr(viewer, "start_redetection", started.append)
    current = frame(2, 0.8)
    viewer.recover(current)
    assert started == []
    viewer.detection.set_exception(TargetNotVisible("mug is hidden"))
    viewer.recover(current)
    assert len(started) == 1 and started[0] is current


def test_local_recovery_discards_late_server_mask(monkeypatch):
    viewer = Viewer(SimpleNamespace(replay=None, object="mug", redetect_interval=0.4))
    viewer.source = object()
    recovered = SimpleNamespace(local_reacquire=lambda current: True)
    viewer.recovery = recovered
    viewer.detection = Future()
    viewer.detection_source = viewer.source
    monkeypatch.setattr(viewer, "start_registration", lambda *args, **kwargs: pytest.fail("stale mask submitted"))
    current = frame(2, 0.5)
    viewer.detection.set_result((current, current.depth > 0))
    viewer.recover(current)
    assert viewer.tracker is recovered and viewer.recovery is None and viewer.detection is None
