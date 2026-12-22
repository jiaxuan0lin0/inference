"""``InferenceRuntime``: a trained AdjustOnTable policy on the real FR3 + Sharpa Wave, one 60 Hz control step at a time.

Per control step the native core (inference/core) turns the readings into the palm pose, the actor's inputs, the network's
output and the commands held until the next step. It runs on one CPU thread; PyTorch reads the checkpoint and encodes a
new object, and nothing here needs the training code or a simulator.

Commands: the arm's held joint target after the acceleration limit, the windup bound and the joint limits; the low-level
PC ramps linearly to each arrived target over one control step (its rate within libfranka's velocity envelope) and tracks
the ramp with its joint PD and gravity compensation. The hand's MIT command (q*, qd* = 0, tau_ff) is held for the step.
The gains are in real_world/ROBOT_SETTINGS.md.

Frames (every reading, the task and the commands are in the FR3 base frame, link0):
* The table top is level with the base's mounting face (training: within +-1 cm) and spans x in [0.25, 0.80],
  y in [-0.35, 0.35] m.
* The palm is the Sharpa ``right_hand_C_MC`` link frame, from the arm joints by the FR3 chain and the hand mount the
  checkpoint records; ``TaskSpec``'s palm pose is that frame in the object frame.
* The object frame is the frame of the mesh given to :meth:`set_object`: the perception reports its pose, ``TaskSpec`` is
  expressed in it (objects.py).
* The lift target is the height H above the base (training: H ~ U(0.25, 0.35) m per episode).

The real setup must calibrate the camera -> FR3 base extrinsics, the camera clock against the robot's
(``Reading.object_age_s``, which the actor does not read) and the joint orders and zeros (robot.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from inference.core import PolicyCore

from .api import HubCheckpoint, Reading, RobotCommand, TaskSpec
from .checkpoint import CheckpointConstants, check_structure, network, read_checkpoint, resolve_checkpoint
from .objects import ObjectEncoder, ObjectRows


class InferenceRuntime:
    """One trained checkpoint as a 60 Hz controller (module docstring): ``checkpoint`` a local file or a hub reference,
    ``shape_encoder`` the frozen v2 shape encoder file (a local file or a hub reference), ``block`` the SAPG block it
    plays."""

    def __init__(self, checkpoint: str | Path | HubCheckpoint, *, shape_encoder: str | Path | HubCheckpoint,
                 block: int) -> None:
        weights, contract = read_checkpoint(checkpoint)
        check_structure(contract)
        self.constants = CheckpointConstants.from_contract(contract)
        if not 0 <= int(block) < self.constants.sapg_blocks:
            raise ValueError(f"block must be 0..{self.constants.sapg_blocks - 1} (the leader is "
                             f"{self.constants.sapg_leader}).")
        arrays, layers = network(weights, int(block))
        self.core = PolicyCore({**self.constants.arrays(), **arrays}, layers)
        self.encoder = ObjectEncoder(resolve_checkpoint(shape_encoder))
        self.objects: ObjectRows | None = None

    def set_object(self, mesh_path: str | Path) -> None:
        """Encode the object of the metric mesh file ``mesh_path`` (objects.py) and use it."""
        self.use_object(self.encoder.mesh_rows(mesh_path))

    def use_object(self, rows: ObjectRows) -> None:
        for name, value in rows.arrays().items():
            self.core.set(name, value)
        self.objects = rows

    def reset(self, task: TaskSpec, reading: Reading) -> None:
        """A new episode: the held targets at the measured joints, no feed-forward, the LSTM memory zero, the task fixed
        for the episode."""
        if self.objects is None:
            raise RuntimeError("No object is set.")
        quaternion = np.asarray(task.palm_quaternion_object, dtype=np.float64)
        self.core.reset(np.concatenate((task.palm_position_object, quaternion / np.linalg.norm(quaternion),
                                        task.hand_q_target, [task.lift_height_m])), reading.arm_q, reading.hand_q)

    def step(self, reading: Reading) -> RobotCommand:
        """One control step: this step's readings in, the command to hold until the next step out."""
        command = self.core.step(np.concatenate(
            (reading.arm_q, reading.arm_dq, reading.hand_q, reading.hand_dq, reading.object_pose))).astype(np.float64)
        return RobotCommand(arm_q_target=command[:7], hand_q_target=command[7:29], hand_qd_target=np.zeros(22),
                            hand_tau_ff=command[29:])


__all__ = ["InferenceRuntime"]
