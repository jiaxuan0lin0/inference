"""``InferenceRuntime``: a trained AdjustOnTable policy on the real FR3 + Sharpa Wave, one 60 Hz control step at a time.

Per control step (:meth:`InferenceRuntime.step`): the readings -> the palm by forward kinematics -> the actor's
observation groups (observations.py) -> the actor (its LSTM memory advanced; the D2 split head's env actions) -> the PC
side (commands.py) -> the command, held until the next step. No simulator runs: every definition is the training code's,
imported (checkpoint.py, observations.py, commands.py, objects.py say which).

The checkpoint's line has no force unloading: its action terms read no contact force (commands.py).

Commands: the arm's held joint target after the PC-side processing (command filter, acceleration limit, windup
projection, joint limits); the low-level PC ramps linearly to each arrived target over one control step (its rate
within libfranka's velocity envelope) and tracks the ramp with its joint PD and gravity compensation (training's plant:
K = 600, 1000, 600, 1000, 250, 450, 112.5 N m/rad, D = 64, 90, 62, 77, 11.2, 18, 6.8 N m s/rad). The hand's MIT command
(q*, qd* = 0, tau_ff), held for the step, runs with the MIT gains of the training's hand USD.

Frames (every reading, the task and the commands are in the FR3 base frame, link0):
* Training's world: per environment, the table top at z = 0 (the box x in [-0.25, 0.30], y in [-0.35, 0.35] m, 0.30 m
  thick) and the FR3 base at (-0.50, 0, -dh) with identity orientation; dh ~ U(-1, 1) cm per training episode (the
  table-height randomization moves the base), 0 in playback. A training-world pose maps to the base frame by
  subtracting the base position (no rotation). In the base frame the table top is at z = dh (nominal 0: the base's
  mounting face level with the table top) and the table spans x in [0.25, 0.80], y in [-0.35, 0.35] m.
* The palm is the Sharpa ``right_hand_C_MC`` link frame, from the arm joints by the FR3 chain and the link8 -> C_MC
  transform of manipulation/robots/fr3_sharpa_geometry (the S2 mount: its no-tie-ears adapter, which the checkpoint
  trained with, and the V3 AxialNut adapter on the real robot share it; checkpoint.check_robot_geometry compares the
  transform, not the adapter); ``TaskSpec``'s palm pose is that frame in the object frame.
* The object frame is the frame of the mesh given to :meth:`set_object` (the asset's root origin in training): the
  perception reports its pose, ``TaskSpec`` is expressed in it. Training objects have their origin at their
  axis-aligned bounding-box centre (objects.py).
* The lift target T is the base height + H (H ~ U(0.25, 0.35) m drawn per training episode, fixed for the episode):
  T = H here. The actor reads (T - z_obj) / 0.30 m clamped to [-1, 2], z_obj the perceived object origin's height.

The real setup must calibrate: the camera -> FR3 base extrinsics (the object pose in the base frame); the table top
level with the base's mounting face (trained within +-1 cm) and the table at the trained place; the hand mount's transform as the
checkpoint's (checked against fr3_sharpa_geometry at construction); the object mesh in metres, in the perception's
model frame, its origin at the bounding-box centre; the camera clock against the robot's (``object_age_s``); joint
orders (FR3_JOINT_NAMES, SHARPA_JOINT_NAMES) and zeros as the simulator's. Training's sensing ranges the real loop
should stay within: proprioception delay 0-25 ms, arm / hand command delay 0-33 / 0-25 ms, object pose delay
0-150 ms with 30 Hz frames and 2.5 % dropped frames (no outages), its age clipped to 3 s (core/sensing/sensor_model.py,
the checkpoint's sensor_model record).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from manipulation.tasks.functional_grasping.core.sensing.sensor_model import OBJECT_POSE_AGE_MAX_S

from .api import HubCheckpoint, Reading, RobotCommand, TaskSpec
from .checkpoint import (
    CheckpointConstants,
    build_actor,
    check_robot_geometry,
    read_checkpoint,
    resolve_checkpoint,
    use_training_numerics,
)
from .commands import CommandSide
from .objects import ObjectEncoder, ObjectRows
from .observations import GROUP_WIDTHS, ActorObservations, Readings, Task
from .palm import PalmReading


class InferenceRuntime:
    """One trained AdjustOnTable checkpoint as a 60 Hz controller (module docstring): ``checkpoint`` a local file or a
    hub reference, ``shape_encoder`` the frozen v2 shape encoder file the training's shape table was built with (a
    local file or a hub reference; :meth:`set_object` encodes the object with it), ``block`` the SAPG block it plays,
    ``device`` the actor's device (the CPU, or CUDA with the training's TF32 numerics)."""

    def __init__(self, checkpoint: str | Path | HubCheckpoint, *, shape_encoder: str | Path | HubCheckpoint,
                 block: int, device: str = "cpu") -> None:
        self.device = torch.device(device)
        loaded, contract = read_checkpoint(checkpoint)
        check_robot_geometry(contract)
        self.constants = CheckpointConstants.from_contract(contract)
        if not 0 <= int(block) < self.constants.sapg_blocks:
            raise ValueError(f"block must be 0..{self.constants.sapg_blocks - 1} (the leader is "
                             f"{self.constants.sapg_leader}).")
        use_training_numerics(self.device)
        self.actor = build_actor(loaded, self.constants, GROUP_WIDTHS, self.device)
        self.actor.ensure_memory(1)
        self.commands = CommandSide(self.constants, 1, self.device)
        self.observations = ActorObservations(self.constants, 1, self.device, block=int(block))
        self.palm = PalmReading(1, self.device)
        self.encoder = ObjectEncoder(resolve_checkpoint(shape_encoder))
        self.objects: ObjectRows | None = None
        self.task: Task | None = None
        # The latest step's observation groups and env actions (diagnostics).
        self.last_observations = None
        self.last_actions = None

    def set_object(self, mesh_path: str) -> None:
        """Encode the object of the metric mesh file ``mesh_path`` (objects.py) and use it."""
        self.use_object(self.encoder.mesh_rows(mesh_path))

    def use_object(self, rows: ObjectRows) -> None:
        """Use one object's encoding rows (slot 0): the ``object_shape`` row, the snapshot's and the actor attention's
        point-token row."""
        self.objects = rows.to(self.device)
        self.actor.hand_object_attention.set_token_table(self.objects.points, self.objects.normals,
                                                         self.objects.scales)

    @torch.inference_mode()
    def reset(self, task: TaskSpec, reading: Reading) -> None:
        """A new episode: the held targets at the measured joints, both command filters at rest, no feed-forward, the
        LSTM memory zero, the task fixed for the episode."""
        f = self._tensor
        quaternion = f(task.palm_quaternion_object)
        self.task = Task(palm_position=f(task.palm_position_object),
                         palm_quaternion=quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True),
                         hand_q=f(task.hand_q_target), object_slot=torch.zeros(1, dtype=torch.long, device=self.device),
                         lift_target=f([task.lift_height_m])[0],
                         prelift=torch.zeros(1, dtype=torch.bool, device=self.device))
        lanes = torch.zeros(1, dtype=torch.long, device=self.device)
        self.commands.reset(lanes, f(reading.arm_q), f(reading.hand_q))
        self.actor.reset(torch.ones(1, dtype=torch.bool, device=self.device))

    @torch.inference_mode()
    def step(self, reading: Reading) -> RobotCommand:
        """One control step: this step's readings in, the command to hold until the next step out."""
        f = self._tensor
        arm_q, arm_dq = f(reading.arm_q), f(reading.arm_dq)
        palm_pose, palm_vel = self.palm(arm_q, arm_dq)
        age = min(max(float(reading.object_age_s), 0.0), OBJECT_POSE_AGE_MAX_S)
        readings = Readings(arm_q=arm_q, arm_dq=arm_dq, hand_q=f(reading.hand_q), hand_dq=f(reading.hand_dq),
                            palm_pose=palm_pose, palm_vel=palm_vel, object_pose=f(reading.object_pose),
                            object_age=f([[age]])[0])
        obs = self.observations.build(readings, self.task, self.commands, self.objects)
        actions = self.actor.env_actions(self.actor(obs), obs)
        self.commands.step(actions, readings.arm_q, readings.hand_q)
        # The course's prelift latch: training latches it at the episode's first physics tick, so from the second
        # observation on.
        self.task.prelift.fill_(True)
        self.last_observations, self.last_actions = obs, actions
        numpy = lambda value: value[0].detach().cpu().numpy().astype(np.float64)  # noqa: E731
        return RobotCommand(arm_q_target=numpy(self.commands.held_target),
                            hand_q_target=numpy(self.commands.hand_target),
                            hand_qd_target=np.zeros(len(self.constants.hand_command_velocity)),
                            hand_tau_ff=numpy(self.commands.feedforward_torque))

    def _tensor(self, value) -> torch.Tensor:
        """A (1, ...) float32 lane tensor of a reading or task value."""
        return torch.as_tensor(np.asarray(value, dtype=np.float32), device=self.device)[None]


__all__ = ["InferenceRuntime"]
