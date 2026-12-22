"""The evaluation's command delivery, object frames and arm ramp."""

import numpy as np

from evalbench.plant import ArmRamp
from evalbench.scene import DECIMATION
from evalbench.sensing import Sensing

START = np.linspace(0.0, 1.0, 29)
QUIET = {"hand_action_delay_ticks": (0, 0), "arm_action_delay_ticks": (0, 0), "proprioception_delay_ticks": (0, 0),
         "object_pose_delay_ticks": (0, 0), "object_pose_delay_jitter_ticks": 0, "object_frame_period_ticks": (8, 8),
         "object_fixed_bias_position_radius_m": 0.0, "object_fixed_bias_rotation_max_rad": 0.0,
         "object_fit_residual_position_radius_m": 0.0, "object_fit_residual_rotation_max_rad": 0.0,
         "object_jitter_position_std_m": 0.0, "object_jitter_rotation_max_rad": 0.0, "object_frame_dropout": 0.0,
         "hand_joint_position_noise_std_rad": 0.0, "hand_joint_velocity_noise_std_rad_s": 0.0,
         "hand_hold_probability": 0.0, "hand_hold_joints": 3, "hand_hold_steps": (1, 6),
         "command_miss_probability": 0.0}
COMMAND = {"velocity_limit_rad_s": [2.0] * 7, "velocity_envelope": {
    "offset_rad_s": [0.3] * 7, "gain_rad_s2": [8.0] * 7, "upper_rad": [2.8] * 7, "lower_rad": [-2.8] * 7,
    "tolerance_rad_s": 0.001}}


def run(changes: dict, steps: int = 40):
    """Every tick's delivery and every control step's reading of a scene whose state counts the ticks."""
    sensing, delivered, readings = Sensing({**QUIET, **changes}, np.random.default_rng(3), START), [], []
    for tick in range(steps * DECIMATION):
        pose = np.array([tick, 0, 0, 0, 0, 0, 1.0])
        sensing.record(np.full(29, float(tick)), np.full(29, -float(tick)), pose)
        if tick % DECIMATION == 0:
            readings.append(sensing.read())
            step = tick // DECIMATION
            sensing.send(np.full(7, 100.0 + step), np.full(22, 200.0 + step), np.full(22, 300.0 + step))
        delivered.append(sensing.deliver(START[7:], DECIMATION))
    return delivered, readings


def test_commands_arrive_after_their_own_delays():
    delivered, readings = run({"hand_action_delay_ticks": (6, 6), "arm_action_delay_ticks": (5, 5),
                               "proprioception_delay_ticks": (3, 3)})
    for tick, (arm, hand, feedforward) in enumerate(delivered):
        assert (arm is not None) == (tick >= 5 and (tick - 5) % 4 == 0)
        assert arm is None or arm[0] == 100 + (tick - 5) // 4
        np.testing.assert_array_equal(hand, START[7:] if tick < 6 else np.full(22, 200 + (tick - 6) // 4))
        assert feedforward[0] == (0 if tick < 6 else 300 + (tick - 6) // 4)
    assert [reading[0][0] for reading in readings[:4]] == [0, 1, 5, 9]


def test_a_missed_command_keeps_the_last_one():
    assert all(arm is None and hand[0] == START[7] for arm, hand, _ in run({"command_miss_probability": 1.0})[0])


def test_a_hold_keeps_three_joints():
    delivered = run({"hand_hold_probability": 1.0, "hand_hold_steps": (1, 1)})[0]
    fresh = np.array([hand == 200 + tick // DECIMATION for tick, (_, hand, _) in enumerate(delivered)])
    np.testing.assert_array_equal(fresh.sum(-1), 19)
    assert (fresh[4 * np.arange(39)] != fresh[4 * np.arange(1, 40)]).any()


def test_the_newest_arrived_frame_is_read():
    _, readings = run({"object_pose_delay_ticks": (20, 20), "object_pose_delay_jitter_ticks": 4})
    stamps = np.array([reading[2][0] for reading in readings])
    ages = np.array([reading[3] for reading in readings])
    np.testing.assert_array_equal(stamps + ages, 4 * np.arange(40))
    assert (np.diff(stamps) >= 0).all() and len(set(stamps)) > 10 and (np.diff(np.unique(stamps)[1:]) % 8 == 0).all()
    assert 12 <= ages[10:].min() and ages[10:].max() <= 20 + 4 + 8 + 8


def test_the_arm_ramps_within_its_envelope():
    ramp = ArmRamp(COMMAND, np.zeros(7))
    target = np.array([0.02, -0.02, 0.0, 0.001, 0.02, 0.5, -0.5])
    positions = [ramp.tick(target if tick == 0 else None) for tick in range(6)]
    for tick, (position, velocity) in enumerate(positions[:4]):
        np.testing.assert_allclose(position[:5], target[:5] * (tick + 1) / 4, atol=1e-12)
        np.testing.assert_allclose(velocity[:5], target[:5] * 60, atol=1e-9)
        assert abs(velocity[5]) == abs(velocity[6]) <= 2.0
    np.testing.assert_array_equal(positions[5][1], 0)
    np.testing.assert_allclose(positions[5][0], positions[3][0])
