"""The sensing draws of one episode: every random quantity of the checkpoint's sensor model, from ``spec.sensing_seed``.

The distributions are the checkpoint contract's sensor model (``shared.sensor_model``; core/sensing/sensor_model.py,
the kernels of core/sensing/sensor_kernels.py), drawn per episode and independent of the lane, the batch and the
method:

* the delays [physics ticks]: hand command U{0..6}, arm command U{0..8}, proprioception U{0..6}, the object pose's base
  delay B U{0..36} (contract ranges, inclusive) - SensorModelAction.reset's torch draws, here from the episode's own
  generator. Each exposure's own delay B + U1 - U2 (U1, U2 uniform on {0..object_pose_delay_jitter_ticks}, 4; B where
  the sum leaves the range) is not drawn here: the repository's kernels draw U1, U2 from the exposure's key below;
* the object estimator's frame clock: the period U{8..8} ticks (30 Hz) and the phase U{0..period-1};
* ``estimator_seed`` (int32): the seed of the repository's ``_episode_begin`` kernel launched for this episode alone
  (sensing/tiers.py): its fixed world bias (3 mm ball, <= 1.5 deg), first fit residual (2 mm, <= 1 deg) and their
  composition, the gap onset rate (U(0, 0) / s in the contract: no tracking loss since schema 138; the stress tier's
  U(0, 0.2) / s) and the episode's estimator key - which then keys every per-exposure draw (the 7 mm per-axis / +-3.54
  deg uniform-angle jitter, the 2.5 % dropout, the delay jitter U1 - U2, the stress tier's gaps, re-locks and
  registrations) by the exposure's episode-relative index;
* the command events of every control step (``command_miss`` (steps,) bool, ``hand_hold`` (steps, 22) bool): the whole
  command missed with p 0.01; a hand hold, when none is active, starting with p 0.05 on 3 distinct joints for U{1..6}
  control steps (the starting step included) - sensor_kernels._hand_pre's process, state-independent, pre-drawn here.

Builder A's robot-side delivery (evalbench/control) consumes the command part: per control step the PC's
``RobotCommand`` is sent on the step's first physics tick unless ``command_miss[step]`` (then the last sent command
repeats, hand and arm alike); a held hand joint resends its last sent (q*, tau_ff); the sent hand command reaches the
actuators ``hand_action_delay_ticks`` ticks later and the arm target ``arm_action_delay_ticks`` later (per-tick FIFOs;
before the episode's first command arrives, the command the reset left - the start joints, zero feed-forward - is
applied; the arm controller starts a new ramp only when a newly sent target arrives). The perception part is consumed by
sensing/tiers.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The contract keys of the sensor model this module draws (shared.sensor_model).
REQUIRED = ("hand_action_delay_ticks", "arm_action_delay_ticks", "proprioception_delay_ticks",
            "object_pose_delay_ticks", "object_frame_period_ticks", "hand_hold_probability", "hand_hold_joints",
            "hand_hold_steps", "command_miss_probability")
HAND_JOINTS = 22
EPISODE_STEPS = 900


@dataclass(frozen=True)
class SensingDraw:
    """One episode's sensing draws (module docstring)."""

    hand_action_delay_ticks: int
    arm_action_delay_ticks: int
    proprioception_delay_ticks: int
    object_pose_delay_ticks: int
    object_frame_period_ticks: int
    object_frame_phase_ticks: int
    estimator_seed: int
    command_miss: np.ndarray
    hand_hold: np.ndarray

    @property
    def delays(self) -> dict:
        return {"hand_action": self.hand_action_delay_ticks, "arm_action": self.arm_action_delay_ticks,
                "proprioception": self.proprioception_delay_ticks, "object_pose": self.object_pose_delay_ticks}


def zero_draw(steps: int = EPISODE_STEPS) -> SensingDraw:
    """The live sensing (the GT tier): no delay, a frame every tick, no command event."""
    return SensingDraw(0, 0, 0, 0, 1, 0, 0, np.zeros(steps, dtype=bool), np.zeros((steps, HAND_JOINTS), dtype=bool))


def draw_sensing(spec, sensor_model: dict, steps: int = EPISODE_STEPS) -> SensingDraw:
    """The draws of an episode from its specification's ``sensing_seed`` (``spec``: an EpisodeSpec, or the seed itself)
    with the checkpoint's ``sensor_model`` contract section (CheckpointContract.shared["sensor_model"])."""
    sensing_seed = int(getattr(spec, "sensing_seed", spec))
    missing = [key for key in REQUIRED if key not in sensor_model]
    if missing:
        raise ValueError(f"The sensor model contract lacks {missing}.")
    rng = np.random.default_rng([int(sensing_seed), 0x5E45])

    def ticks(name):
        low, high = (int(v) for v in sensor_model[name])
        return int(rng.integers(low, high + 1))

    hand, arm, proprio, obj = (ticks(name) for name in ("hand_action_delay_ticks", "arm_action_delay_ticks",
                                                        "proprioception_delay_ticks", "object_pose_delay_ticks"))
    period = ticks("object_frame_period_ticks")
    phase = min(int(np.floor(rng.random() * period)), period - 1)
    estimator_seed = int(rng.integers(0, 2 ** 31 - 1))
    p_miss, p_hold = float(sensor_model["command_miss_probability"]), float(sensor_model["hand_hold_probability"])
    joints = int(sensor_model["hand_hold_joints"])
    low, high = (int(v) for v in sensor_model["hand_hold_steps"])
    miss = rng.random(steps) < p_miss
    hold = np.zeros((steps, HAND_JOINTS), dtype=bool)
    left, mask = 0, np.zeros(HAND_JOINTS, dtype=bool)
    for step in range(steps):
        if left > 0:
            left -= 1
        else:
            mask = np.zeros(HAND_JOINTS, dtype=bool)
            if rng.random() < p_hold:
                left = int(rng.integers(low, high + 1)) - 1
                mask[rng.choice(HAND_JOINTS, size=joints, replace=False)] = True
        hold[step] = mask
    return SensingDraw(hand, arm, proprio, obj, period, phase, estimator_seed, miss, hold)


__all__ = ["EPISODE_STEPS", "SensingDraw", "draw_sensing", "zero_draw"]
