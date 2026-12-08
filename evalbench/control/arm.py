"""The FR3's controller per physics tick: the repository's ``fr3_joint_drive_kernel``
(manipulation/controllers/fr3_joint_delta.py), launched on the CPU exactly as the training arm action launches it
(core/control/arm_actions.py ``FR3JointDeltaAction.apply_actions``: ``wp.launch`` with the same arguments; the
articulation's target buffers are this controller's (N, 7) arm columns).

Per tick, on what the command path delivered (evalbench/control/delivery.py): the ramp from its current position toward
a newly arrived target over one control step within the libfranka velocity envelope, then the joint drive's targets -
the position target the ramp's position, the velocity target its rate (zero once the ramp has ended) - and the joint
effort target PhysX's gravity compensation of the arm joints (engine.gravity_compensation). The joint PD itself is
PhysX's implicit drive, the plant's (the engine's ``drive/<joint>`` actuators, their gains nominal x the episode's draw):
the robot side hands these targets to the engine. Every constant is the export's ``arm_action`` (the term as built in
IsaacLab).

State (N, 7) float32: ramp start / end / velocity, ramp ticks (N,). Outputs: ``position_target``, ``velocity_target``,
``effort_target`` (N, 7).
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp

from manipulation.controllers.fr3_joint_delta import fr3_joint_drive_kernel

ARM_JOINTS = 7


class ArmController:
    # The controller's state carried from tick to tick (the ramp).
    STATE = ("ramp_start", "ramp_end", "ramp_velocity", "ramp_ticks")

    def __init__(self, arm_action: dict, lanes: int):
        a = arm_action
        self.n = lanes
        f32 = dict(dtype=torch.float32)
        self.decimation = int(a["decimation"])
        self.dt = float(a["control_dt"])
        self.velocity_limit = torch.as_tensor(np.asarray(a["velocity_limit"]), **f32)
        self.envelope = tuple(torch.as_tensor(np.asarray(v), **f32) for v in a["envelope"])
        self.envelope_tolerance = float(a["envelope_tolerance"])
        self.joint_ids = torch.arange(ARM_JOINTS, dtype=torch.int32)
        self.gravity_ids = torch.arange(ARM_JOINTS, dtype=torch.int32)
        zeros = lambda *s: torch.zeros(*s, **f32)  # noqa: E731
        self.ramp_start, self.ramp_end, self.ramp_velocity = zeros(lanes, 7), zeros(lanes, 7), zeros(lanes, 7)
        self.ramp_ticks = torch.full((lanes,), self.decimation + 1, dtype=torch.int32)
        self.position_target, self.velocity_target, self.effort_target = zeros(lanes, 7), zeros(lanes, 7), zeros(lanes, 7)

    def reset(self, lane: int, arm_q: np.ndarray) -> None:
        """The reset: the ramp holds the measured joints (arm_actions.FR3JointDeltaAction.reset)."""
        q = torch.as_tensor(np.asarray(arm_q, dtype=np.float32))
        self.ramp_start[lane] = q
        self.ramp_end[lane] = q
        self.ramp_velocity[lane] = 0.0
        self.ramp_ticks[lane] = self.decimation + 1

    def _bind(self) -> None:
        """The kernel's arguments as zero-copy warp views of persistent buffers, recorded once as a launch command:
        a tick copies its inputs into the buffers and relaunches (no per-tick argument conversion)."""
        wp.init()
        f32 = dict(dtype=torch.float32)
        n = self.n
        self.inputs = dict(received=torch.zeros(n, 7, **f32), arrived=torch.zeros(n, dtype=torch.int32),
                           gravity=torch.zeros(n, 7, **f32))
        self.views = {k: v.numpy() for k, v in self.inputs.items()}
        i, w = self.inputs, wp.from_torch
        args = [w(i["received"]), w(i["arrived"]), self.decimation, self.dt, w(self.velocity_limit),
                *(w(e) for e in self.envelope), self.envelope_tolerance, w(self.ramp_start), w(self.ramp_end),
                w(self.ramp_velocity), w(self.ramp_ticks), w(self.joint_ids), w(i["gravity"]), w(self.gravity_ids),
                w(self.position_target), w(self.velocity_target), w(self.effort_target)]
        self.command = wp.launch(fr3_joint_drive_kernel, dim=n, inputs=args, device="cpu", record_cmd=True)

    def tick(self, received: np.ndarray, arrived: np.ndarray, gravity: np.ndarray):
        """One tick of every lane: ``received`` (N, 7) the delivered targets, ``arrived`` (N,) their arrival flags,
        ``gravity`` (N, 7) the gravity compensation. Returns the drive's position and velocity targets and the joint
        effort target, (N, 7) float64 each."""
        if getattr(self, "command", None) is None:
            self._bind()
        v = self.views
        v["received"][:] = received
        v["arrived"][:] = arrived
        v["gravity"][:] = gravity
        self.command.launch()
        return (self.position_target.numpy().astype(np.float64), self.velocity_target.numpy().astype(np.float64),
                self.effort_target.numpy().astype(np.float64))


__all__ = ["ArmController"]
