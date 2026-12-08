"""The pose stream: the filter's posterior at the newest fused capture time, out-of-order fusion, light smoothing, the
chi-square gate, re-registration and registration disputes."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from inference.perception.pose_fusion import CameraNoise, PoseEstimate, PoseFusion, PoseFusionConfig

NOISE = CameraNoise()


def _estimate(camera, stamp, x=0.5, yaw_deg=0.0, mode="track", score=1.0):
    quaternion = Rotation.from_euler("z", yaw_deg, degrees=True).as_quat()
    return PoseEstimate(camera, float(stamp), np.array([x, 0.0, 0.05, *quaternion]), score, mode)


def _config(cameras, **config):
    return PoseFusionConfig(cameras={camera: NOISE for camera in range(cameras)}, **config)


def _started(cameras, **config):
    """A stream started by every camera registering the object at x = 0.5 m."""
    fusion = PoseFusion(_config(cameras, **config))
    for camera in range(cameras):
        update = fusion.add(_estimate(camera, 0.01 * camera, mode="register"))
    assert update.accepted and update.delivered is not None
    return fusion


def _stamps(cameras, start, duration):
    """30 Hz frames of every camera, interleaved, in capture order: (stamps, cameras)."""
    frames = np.arange(start, start + duration, 1.0 / 30.0)
    stamps = np.concatenate([frames + camera / (30.0 * cameras) for camera in range(cameras)])
    order = np.argsort(stamps, kind="stable")
    return stamps[order], np.repeat(np.arange(cameras), frames.size)[order]


def _tracking(cameras):
    """A started stream tracking the static object for 1 s; the last capture stamp."""
    fusion = _started(cameras)
    stamps, ids = _stamps(cameras, 0.05, 1.0)
    for stamp, camera in zip(stamps, ids):
        assert fusion.add(_estimate(camera, stamp)).accepted
    return fusion, stamps[-1]


def _noisy(camera, stamp, rng, x=0.5):
    position = np.array([x, 0.0, 0.05]) + rng.normal(0.0, NOISE.position_m, 3)
    rotation = Rotation.from_rotvec(rng.normal(0.0, NOISE.rotation_rad, 3)).as_quat()
    return PoseEstimate(int(camera), float(stamp), np.concatenate([position, rotation]), 1.0, "track")


@pytest.mark.parametrize("cameras", [1, 2])
def test_the_delivered_pose_is_the_posterior_at_the_newest_fused_capture_time(cameras):
    rng = np.random.default_rng(0)
    stamps, ids = _stamps(cameras, 0.05, 1.0)
    estimates = [_noisy(camera, stamp, rng) for stamp, camera in zip(stamps, ids)]
    in_order = _started(cameras)
    for estimate in estimates:
        update = in_order.add(estimate)
        assert update.accepted and update.delivered.stamp_s == estimate.stamp_s
        assert update.delivered.camera_id == estimate.camera_id
    # The same estimates arriving out of order (up to 4 frames late): each is fused at its capture time, the delivered
    # stamp stays the newest fused one, and the result equals fusing them in capture order.
    shuffled = _started(cameras)
    arrival = np.argsort(np.arange(len(estimates)) + rng.uniform(0.0, 4.0, len(estimates)))
    newest = -math.inf
    for k in arrival:
        newest = max(newest, estimates[k].stamp_s)
        update = shuffled.add(estimates[k])
        assert update.accepted and update.delivered.stamp_s == newest
    np.testing.assert_allclose(shuffled.latest().pose_base, in_order.latest().pose_base, atol=1e-9)
    # An estimate captured before the kept history is ignored.
    held = shuffled.latest()
    update = shuffled.add(_estimate(0, stamps[-1] - 2.5, x=0.5))
    assert not update.accepted and update.delivered is held


@pytest.mark.parametrize("cameras", [1, 2])
def test_the_filter_smooths_lightly(cameras):
    rng = np.random.default_rng(1)
    # Noise of the configured size: reduced, never rejected.
    fusion = _started(cameras)
    stamps, ids = _stamps(cameras, 0.05, 20.0)
    delivered = []
    for stamp, camera in zip(stamps, ids):
        update = fusion.add(_noisy(camera, stamp, rng))
        assert update.accepted
        delivered.append(update.delivered.pose_base[:3])
    ratio = np.std(np.array(delivered)[60:] - [0.5, 0.0, 0.05]) / NOISE.position_m
    assert {1: 0.8, 2: 0.65}[cameras] < ratio < {1: 0.95, 2: 0.8}[cameras]
    # A 0.3 m/s ramp from rest: at most 10 ms of motion behind at its onset, none once the velocity is estimated.
    fusion = _started(cameras)
    stamps, ids = _stamps(cameras, 0.05, 2.0)
    errors = []
    for stamp, camera in zip(stamps, ids):
        x = 0.5 + 0.3 * max(stamp - 1.0, 0.0)
        errors.append(x - fusion.add(_estimate(camera, stamp, x=x)).delivered.pose_base[0])
    errors = np.array(errors)
    assert errors.max() / 0.3 < 0.010 and np.abs(errors[stamps > 1.5]).max() < 1e-5
    # A 1 cm step: more than 60 % of it at the first estimate after it, an overshoot below 20 %.
    fusion = _started(cameras)
    response = []
    for stamp, camera in zip(stamps, ids):
        x = 0.5 + 0.01 * (stamp >= 1.0)
        response.append((fusion.add(_estimate(camera, stamp, x=x)).delivered.pose_base[0] - 0.5) / 0.01)
    after = np.array(response)[stamps >= 1.0]
    assert after[0] > 0.6 and after.max() < 1.2 and abs(after[-1] - 1.0) < 1e-3


@pytest.mark.parametrize("cameras", [1, 2])
def test_the_gate_is_the_filters_and_stops_growing_with_the_gap(cameras):
    tracking, last = _tracking(cameras)
    # One frame after: 3 cm / 15 deg pass, 6 cm / 35 deg do not (the gate: 45 mm, 25 deg).
    for offset, passes in (({"x": 0.56}, False), ({"yaw_deg": 35.0}, False), ({"x": 0.53}, True), ({"yaw_deg": 15.0}, True)):
        fusion = copy.deepcopy(tracking)
        assert fusion.add(_estimate(0, last + 1.0 / 30.0, **offset)).accepted == passes
    # After a long silence the prediction spans 200 ms: 20 cm passes, 40 cm does not (the gate: 29 cm).
    for x, passes in ((0.7, True), (0.9, False)):
        fusion = copy.deepcopy(tracking)
        assert fusion.add(_estimate(0, last + 5.0, x=x)).accepted == passes


@pytest.mark.parametrize("cameras", [1, 2])
def test_consecutive_rejections_ask_the_camera_to_reregister(cameras):
    fusion, last = _tracking(cameras)
    stamps = last + np.arange(1, 13) / 30.0
    requests = [fusion.add(_estimate(0, stamp, x=1.0)).reregister_camera for stamp in stamps[:2]]
    assert fusion.add(_estimate(0, stamps[2])).accepted  # an accepted estimate resets the count
    requests += [fusion.add(_estimate(0, stamp, x=1.0)).reregister_camera for stamp in stamps[3:]]
    assert requests == [None, None, None, None, 0, None, None, None, None, None, None]
    # Still failing after the re-registration interval: asked again.
    assert fusion.add(_estimate(0, stamps[5] + 2.01, x=1.0)).reregister_camera == 0


def test_the_stream_starts_when_all_cameras_agree():
    fusion = PoseFusion(_config(2))
    assert fusion.add(_estimate(0, 0.0, mode="register", score=0.9)).delivered is None
    assert fusion.add(_estimate(0, 0.033)).delivered is None
    # Camera 1 registers 10 cm away with the lower score: it is asked to register again.
    update = fusion.add(_estimate(1, 0.02, x=0.6, mode="register", score=0.5))
    assert not update.accepted and update.delivered is None and update.reregister_camera == 1
    update = fusion.add(_estimate(1, 0.05, x=0.502, mode="register", score=0.8))
    assert update.accepted and update.delivered.stamp_s == 0.05 and update.delivered.camera_id == 1
    assert 0.5 < update.delivered.pose_base[0] < 0.502


def test_a_single_camera_starts_on_its_first_registration():
    fusion = PoseFusion(PoseFusionConfig(cameras={3: NOISE}))
    registration = _estimate(3, 0.0, mode="register")
    delivered = fusion.add(registration).delivered
    assert delivered.stamp_s == 0.0 and delivered.camera_id == 3 and delivered.mode == "register"
    np.testing.assert_allclose(delivered.pose_base, registration.pose_base)


@pytest.mark.parametrize("referee_x, outcome", [(0.5, "kept"), (0.7, "re-anchored"), (0.9, "paused")])
def test_a_registration_against_a_corroborated_stream_is_refereed(referee_x, outcome):
    fusion, last = _tracking(2)
    held = fusion.latest()
    # Camera 0 registers 20 cm away, captured before camera 1's last estimate: camera 1 referees.
    update = fusion.add(_estimate(0, last - 0.01, x=0.7, mode="register"))
    assert not update.accepted and update.delivered is held and update.reregister_camera == 1
    referee = _estimate(1, last + 0.02, x=referee_x, mode="register")
    update = fusion.add(referee)
    if outcome == "kept":
        assert update.accepted and update.delivered.stamp_s == referee.stamp_s
        assert update.delivered.pose_base[0] == pytest.approx(0.5)
        assert not fusion.add(_estimate(0, last + 0.03, x=0.7)).accepted
    elif outcome == "re-anchored":
        assert update.accepted and update.delivered.stamp_s == referee.stamp_s
        assert update.delivered.pose_base[0] == pytest.approx(0.7)
        assert fusion.add(_estimate(0, last + 0.03, x=0.7)).accepted
    else:
        assert not update.accepted and update.delivered is held
        update = fusion.add(_estimate(0, last + 0.03, x=0.9))  # both cameras agree again: restarted
        assert update.accepted and update.delivered.pose_base[0] == pytest.approx(0.9)


@pytest.mark.parametrize("cameras", [1, 2])
def test_a_registration_nobody_contradicts_re_anchors_the_filter(cameras):
    fusion, last = _tracking(cameras)
    # The object is knocked 40 cm: every camera's tracking is rejected and asks for a re-registration.
    stamps = last + np.arange(1, 4) / 30.0
    for camera in range(cameras):
        requests = [fusion.add(_estimate(camera, t + 0.01 * camera, x=0.9)).reregister_camera for t in stamps]
        assert requests[-1] == camera
    registration = _estimate(0, stamps[-1] + 0.1, x=0.9, mode="register")
    update = fusion.add(registration)
    assert update.accepted and update.delivered.stamp_s == registration.stamp_s
    np.testing.assert_allclose(update.delivered.pose_base, registration.pose_base)
    assert fusion.add(_estimate(cameras - 1, registration.stamp_s + 0.03, x=0.9, mode="register")).accepted


def test_a_symmetric_registration_is_mapped_onto_the_stream():
    half_turn = np.eye(4)
    half_turn[:3, :3] = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
    fusion = _started(1, symmetry_transforms=np.stack([np.eye(4), half_turn]))
    update = fusion.add(_estimate(0, 0.1, yaw_deg=178.0, mode="register"))
    assert update.accepted
    yaw = Rotation.from_quat(update.delivered.pose_base[3:]).as_euler("xyz", degrees=True)[2]
    assert -2.0 <= yaw < -1.0
