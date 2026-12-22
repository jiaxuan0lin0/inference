"""What the policy reads and what the robot receives: the training's sensor model for one episode.

``gt`` reads the live state and delivers every command at once. ``gt_noise`` draws, per episode, the distributions the
checkpoint's contract records (``shared.sensor_model``): fixed command and proprioception delays, hand joint reading
noise, missed commands and held hand joints, and an object pose estimator with frames at 30 Hz, a fixed bias, per-frame
jitter, dropout and a delivery delay. The training's kernels are core/sensing/sensor_kernels.py.
"""
from __future__ import annotations

import numpy as np

HAND_JOINTS = 22


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _turn(rng: np.random.Generator, turn: float) -> np.ndarray:
    axis = rng.normal(size=3)
    return np.append(axis / np.linalg.norm(axis) * np.sin(turn / 2), np.cos(turn / 2))


class Sensing:
    """``record`` before every physics tick, ``read`` at a control step after its record, ``send`` the step's commands,
    ``deliver`` at every tick. ``model`` the contract's sensor model, None for the live state."""

    def __init__(self, model: dict | None, rng: np.random.Generator, joint_pos: np.ndarray) -> None:
        self.model, self.rng, self.tick = model, rng, -1
        self.history: list[tuple[np.ndarray, np.ndarray]] = []
        self.sent_hand = np.stack((joint_pos[7:], np.zeros(HAND_JOINTS)))
        self.hand_commands: list[np.ndarray] = []
        self.arm_commands: list[np.ndarray | None] = []
        self.hold, self.hold_left = np.zeros(HAND_JOINTS, bool), 0
        self.frames: list[tuple[int, int, np.ndarray]] = []
        self.delivered: tuple[int, np.ndarray] | None = None
        if model is None:
            self.hand_delay = self.arm_delay = self.joint_delay = 0
            return
        ticks = lambda name: int(rng.integers(model[name][0], model[name][1] + 1))  # noqa: E731
        self.hand_delay, self.arm_delay, self.joint_delay, self.object_delay, self.period = map(ticks, (
            "hand_action_delay_ticks", "arm_action_delay_ticks", "proprioception_delay_ticks", "object_pose_delay_ticks",
            "object_frame_period_ticks"))
        self.phase = int(rng.integers(self.period))
        self.bias = self._bias()

    def _bias(self) -> tuple[np.ndarray, np.ndarray]:
        """The episode's fixed bias composed with its fit residual: a translation and a rotation, world frame."""
        position, turn = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
        for name in ("fixed_bias", "fit_residual"):
            direction = self.rng.normal(size=3)
            radius = self.model[f"object_{name}_position_radius_m"] * self.rng.random() ** (1 / 3)
            position = position + direction / np.linalg.norm(direction) * radius
            turn = _quat_mul(_turn(self.rng, self.rng.uniform(0, self.model[f"object_{name}_rotation_max_rad"])), turn)
        return position, turn

    def _frame(self, pose: np.ndarray) -> np.ndarray:
        limit = self.model["object_jitter_rotation_max_rad"]
        jitter = _turn(self.rng, self.rng.uniform(-limit, limit))
        position = pose[:3] + self.bias[0] + self.rng.normal(scale=self.model["object_jitter_position_std_m"], size=3)
        return np.concatenate((position, _quat_mul(jitter, _quat_mul(self.bias[1], pose[3:]))))

    def _latency(self) -> int:
        jitter = int(self.model["object_pose_delay_jitter_ticks"])
        delay = self.object_delay + int(self.rng.integers(jitter + 1)) - int(self.rng.integers(jitter + 1))
        low, high = self.model["object_pose_delay_ticks"]
        return delay if low <= delay <= high else self.object_delay

    def record(self, joint_pos: np.ndarray, joint_vel: np.ndarray, object_pose: np.ndarray) -> None:
        """This tick's state before its physics step."""
        self.tick += 1
        self.history.append((joint_pos, joint_vel))
        if self.model is None:
            self.delivered = (self.tick, object_pose)
            return
        if self.tick == 0:
            self.delivered = (0, self._frame(object_pose))
        elif self.tick >= self.phase and (self.tick - self.phase) % self.period == 0:
            if self.rng.random() >= self.model["object_frame_dropout"]:
                self.frames.append((self.tick + self._latency(), self.tick, self._frame(object_pose)))
        for due, stamp, pose in self.frames:
            if due <= self.tick and stamp > self.delivered[0]:
                self.delivered = (stamp, pose)
        self.frames = [frame for frame in self.frames if frame[0] > self.tick]

    def read(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """The joint positions and velocities, the object's pose and its age in ticks, as the policy reads them."""
        joint_pos, joint_vel = (np.array(value) for value in self.history[max(self.tick - self.joint_delay, 0)])
        if self.model is not None:
            joint_pos[7:] += self.rng.normal(scale=self.model["hand_joint_position_noise_std_rad"], size=HAND_JOINTS)
            joint_vel[7:] += self.rng.normal(scale=self.model["hand_joint_velocity_noise_std_rad_s"], size=HAND_JOINTS)
        stamp, pose = self.delivered
        return joint_pos, joint_vel, pose, self.tick - stamp

    def send(self, arm_target: np.ndarray, hand_target: np.ndarray, hand_feedforward: np.ndarray) -> None:
        """A control step's command, sent over its ticks unless it is missed; a held hand joint repeats its last one."""
        hand, miss = np.stack((hand_target, hand_feedforward)), False
        if self.model is not None:
            miss = self.rng.random() < self.model["command_miss_probability"]
            if self.hold_left > 0:
                self.hold_left -= 1
            else:
                self.hold = np.zeros(HAND_JOINTS, bool)
                if self.rng.random() < self.model["hand_hold_probability"]:
                    low, high = self.model["hand_hold_steps"]
                    self.hold_left = int(self.rng.integers(low, high + 1)) - 1
                    self.hold[self.rng.choice(HAND_JOINTS, int(self.model["hand_hold_joints"]), replace=False)] = True
        if not miss:
            self.sent_hand = np.where(self.hold, self.sent_hand, hand)
        self.arm_commands.append(None if miss else arm_target)
        self.hand_commands.append(self.sent_hand)

    def deliver(self, start: np.ndarray, decimation: int) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
        """This tick at the robot: a newly arrived arm target or None, the hand's target and feed-forward; ``start``
        the hand joints commanded before the episode's first command arrives."""
        source = self.tick - self.arm_delay
        arm = self.arm_commands[source // decimation] if source >= 0 and source % decimation == 0 else None
        source = self.tick - self.hand_delay
        hand = self.hand_commands[source // decimation] if source >= 0 else np.stack((start, np.zeros(HAND_JOINTS)))
        return arm, hand[0], hand[1]


__all__ = ["Sensing"]
