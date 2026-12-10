"""Robot-side command delivery: the sensor model's command path between the PC and the robot (training:
core/sensing/sensor_model.py ``hand_begin`` / ``hand_command`` / ``arm_begin`` / ``arm_command`` and their kernels
core/sensing/sensor_kernels.py ``_hand_pre`` / ``_hand_fifo`` / ``_arm_pre`` / ``_arm_fifo``), the same for every
method.

Interface with builder B (the draws come from B's ``draw_sensing(spec)``; this module only consumes them)::

    CommandDraws(hand_delay_ticks: int, arm_delay_ticks: int,
                 miss: (steps,) bool,           # control step k's whole command is missed (neither arm nor hand sends)
                 hand_hold: (steps, 22) bool)   # the hand joints held during control step k (they keep their last
                                                #   sent (q*, tau_ff); the state of _hand_pre after step k's update)

Training distributions (B draws them): hand delay U{0..6} ticks, arm delay U{0..8} ticks per episode; miss 0.01 per
control step; a hold starts with 0.05 per control step while none is active, on 3 distinct joints, for U{1..6} steps.

Semantics per lane (tick counter t, the episode's start tick s = the tick of its reset):

* episode start: the pre-episode commands are the reset's held commands - the hand (q* = the start hand joints,
  tau_ff = 0), the arm (its controller's ramp end = the start arm joints); they are also the last sent commands;
* each physics tick the hand sends its held (q*, tau_ff) per joint unless the step is missed or the joint is held
  (then the last sent value repeats); the arm sends its held joint target on the control step's first tick unless the
  step is missed (flagged "new"), every other tick repeats the last sent target unflagged;
* the actuators receive what was sent ``delay`` ticks earlier (per-tick rings), the pre-episode command while that
  tick precedes the episode (the arm: never flagged, so its controller continues the reset's ramp).

Batched over lanes in numpy (float32 like the kernels); gate: evalbench/gates/physics_control.py compares it with the
repository's Warp kernels on identical inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HAND_JOINTS = 22
ARM_JOINTS = 7
# The training ranges' upper ends (sensor_model.TRAINING_HAND_ACTION_DELAY_TICKS / TRAINING_ARM_ACTION_DELAY_TICKS):
# the rings hold that many past ticks plus this one.
MAX_HAND_DELAY_TICKS = 6
MAX_ARM_DELAY_TICKS = 8


@dataclass
class CommandDraws:
    """One episode's command-path draws (module docstring). ``none(steps)``: no delay, no event."""
    hand_delay_ticks: int
    arm_delay_ticks: int
    miss: np.ndarray
    hand_hold: np.ndarray
    info: dict = field(default_factory=dict)

    @classmethod
    def none(cls, steps: int = 900) -> "CommandDraws":
        return cls(0, 0, np.zeros(steps, dtype=bool), np.zeros((steps, HAND_JOINTS), dtype=bool))


class CommandDelivery:
    """The command path of ``lanes`` lanes (module docstring)."""

    def __init__(self, lanes: int, max_hand_delay: int = MAX_HAND_DELAY_TICKS, max_arm_delay: int = MAX_ARM_DELAY_TICKS):
        self.n = lanes
        f = np.float32
        self.hand_ring = np.zeros((max_hand_delay + 1, lanes, 2 * HAND_JOINTS), f)
        self.arm_ring = np.zeros((max_arm_delay + 1, lanes, ARM_JOINTS + 1), f)
        self.hand_pre = np.zeros((lanes, 2 * HAND_JOINTS), f)
        self.hand_sent = np.zeros((lanes, 2 * HAND_JOINTS), f)
        self.arm_pre = np.zeros((lanes, ARM_JOINTS), f)
        self.arm_sent = np.zeros((lanes, ARM_JOINTS + 1), f)
        self.hand_target = np.zeros((lanes, HAND_JOINTS), f)      # the PC's held commands of the current step
        self.hand_feedforward = np.zeros((lanes, HAND_JOINTS), f)
        self.arm_target = np.zeros((lanes, ARM_JOINTS), f)
        self.hand_delay = np.zeros(lanes, np.int64)
        self.arm_delay = np.zeros(lanes, np.int64)
        self.miss = np.zeros(lanes, bool)
        self.hold = np.zeros((lanes, HAND_JOINTS), bool)
        self.start = np.zeros(lanes, np.int64)
        self.step = np.zeros(lanes, np.int64)
        self.draws: list[CommandDraws | None] = [None] * lanes
        self.tick = 0
        self.lanes = np.arange(lanes)

    def reset(self, lane: int, start_hand_q: np.ndarray, start_arm_q: np.ndarray, draws: CommandDraws) -> None:
        if not 0 <= draws.hand_delay_ticks < self.hand_ring.shape[0] or not 0 <= draws.arm_delay_ticks < self.arm_ring.shape[0]:
            raise ValueError("A command delay exceeds the ring.")
        self.hand_pre[lane, :HAND_JOINTS] = start_hand_q
        self.hand_pre[lane, HAND_JOINTS:] = 0.0
        self.hand_sent[lane] = self.hand_pre[lane]
        self.hand_target[lane] = start_hand_q
        self.hand_feedforward[lane] = 0.0
        self.arm_pre[lane] = start_arm_q
        self.arm_sent[lane, :ARM_JOINTS] = start_arm_q
        self.arm_sent[lane, ARM_JOINTS] = 0.0
        self.arm_target[lane] = start_arm_q
        self.hand_delay[lane] = draws.hand_delay_ticks
        self.arm_delay[lane] = draws.arm_delay_ticks
        self.start[lane] = self.tick
        self.step[lane] = 0
        self.miss[lane] = False
        self.hold[lane] = False
        self.draws[lane] = draws

    def begin_step(self, lanes, arm_target: np.ndarray, hand_target: np.ndarray, hand_feedforward: np.ndarray) -> None:
        """A control step's PC commands of ``lanes`` (the held targets after the PC side) and the step's events."""
        for k, lane in enumerate(np.atleast_1d(lanes)):
            draws, step = self.draws[lane], int(self.step[lane])
            self.miss[lane] = bool(draws.miss[step])
            self.hold[lane] = draws.hand_hold[step]
            self.step[lane] = step + 1
            self.arm_target[lane] = arm_target[k]
            self.hand_target[lane] = hand_target[k]
            self.hand_feedforward[lane] = hand_feedforward[k]

    def deliver(self, first: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """This physics tick at the actuators: (arm received target (L, 7), arm arrived (L,) int32, hand q* (L, 22),
        hand tau_ff (L, 22)); advances the tick counter."""
        t = self.tick
        J = HAND_JOINTS
        send = ~self.miss[:, None] & ~self.hold
        self.hand_sent[:, :J] = np.where(send, self.hand_target, self.hand_sent[:, :J])
        self.hand_sent[:, J:] = np.where(send, self.hand_feedforward, self.hand_sent[:, J:])
        hl = self.hand_ring.shape[0]
        self.hand_ring[t % hl] = self.hand_sent
        source = t - self.hand_delay
        before = source < self.start
        hand = np.where(before[:, None], self.hand_pre, self.hand_ring[source % hl, self.lanes])
        new = bool(first) & ~self.miss
        self.arm_sent[:, :ARM_JOINTS] = np.where(new[:, None], self.arm_target, self.arm_sent[:, :ARM_JOINTS])
        self.arm_sent[:, ARM_JOINTS] = new.astype(np.float32)
        al = self.arm_ring.shape[0]
        self.arm_ring[t % al] = self.arm_sent
        source = t - self.arm_delay
        before = source < self.start
        row = self.arm_ring[source % al, self.lanes]
        arm = np.where(before[:, None], self.arm_pre, row[:, :ARM_JOINTS])
        arrived = np.where(before, 0, (row[:, ARM_JOINTS] > 0.5).astype(np.int32)).astype(np.int32)
        self.tick = t + 1
        return arm, arrived, hand[:, :J].copy(), hand[:, J:].copy()


__all__ = ["ARM_JOINTS", "CommandDelivery", "CommandDraws", "HAND_JOINTS", "MAX_ARM_DELAY_TICKS",
           "MAX_HAND_DELAY_TICKS"]
