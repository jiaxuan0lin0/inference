"""The palm reading the actor's proprioception reads: the FR3 + mount forward kinematics of the measured arm joints.

Training reads the palm link (``right_hand_C_MC``) pose and velocity of the simulator at the proprioception's delayed
tick, the tick of the arm joints the actor reads (core/sensing/sensor_model.py); on the robot they are the forward
kinematics of those joints: the repository's FR3 chain with the hand mount (manipulation/controllers/fr3_kinematics.py
``_palm_fk`` on the arm cell's chain, core/mdp/arm_starts.cell_kinematics; the mount is fr3_sharpa_geometry.HAND_MOUNT,
the ``FR3_ADAPTER`` variant the simulator's asset was built with, default ``v3_axialnut``). The twist is the palm link
origin's velocity and the angular velocity, the simulator's ``body_link_vel_w``:
``w = sum_i a_i dq_i``, ``v = sum_i a_i x (p - o_i) dq_i`` with the joint axes ``a_i`` through the joint origins
``o_i``.
One Warp launch per step, every pose and velocity in the FR3 base frame.
"""
from __future__ import annotations

import torch
import warp as wp

from manipulation.controllers.fr3_kinematics import ArmChain, _palm_fk, vec7

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _palm_reading(arm_q: wp.array2d(dtype=wp.float32), arm_dq: wp.array2d(dtype=wp.float32), chain: ArmChain,
                  palm_pose: wp.array2d(dtype=wp.float32), palm_vel: wp.array2d(dtype=wp.float32)):
    n = wp.tid()
    q = vec7()
    for i in range(7):
        q[i] = arm_q[n, i]
    position, rotation, axes, nodes, flange_rotation = _palm_fk(q, chain)
    linear = wp.vec3(0.0, 0.0, 0.0)
    angular = wp.vec3(0.0, 0.0, 0.0)
    for i in range(7):
        axis = wp.vec3(axes[i, 0], axes[i, 1], axes[i, 2])
        origin = wp.vec3(nodes[i, 0], nodes[i, 1], nodes[i, 2])
        rate = arm_dq[n, i]
        angular = angular + axis * rate
        linear = linear + wp.cross(axis, position - origin) * rate
    for c in range(3):
        palm_pose[n, c] = position[c]
        palm_vel[n, c] = linear[c]
        palm_vel[n, 3 + c] = angular[c]
    for c in range(4):
        palm_pose[n, 3 + c] = rotation[c]


def launch(kernel, dim, inputs, device: torch.device) -> None:
    """``wp.launch`` on the tensors' device (on CUDA in PyTorch's current stream); tensors pass as Warp arrays."""
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None
    wp.launch(kernel, dim=dim, inputs=[wp.from_torch(value) if isinstance(value, torch.Tensor) else value
                                       for value in inputs], device=str(device), stream=stream)


class PalmReading:
    """The palm pose (N, 7: xyz, xyzw) and twist (N, 6: linear, angular) in the FR3 base frame from the measured arm
    joints, into persistent buffers."""

    def __init__(self, num_lanes: int, device: torch.device) -> None:
        from manipulation.tasks.functional_grasping.core.mdp.arm_starts import cell_kinematics

        self.device = device
        self.chain = cell_kinematics(device).chain
        self.pose = torch.zeros(num_lanes, 7, device=device)
        self.velocity = torch.zeros(num_lanes, 6, device=device)

    def __call__(self, arm_q: torch.Tensor, arm_dq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        launch(_palm_reading, self.pose.shape[0], (arm_q.contiguous(), arm_dq.contiguous(), self.chain, self.pose,
                                                   self.velocity), self.device)
        return self.pose, self.velocity


__all__ = ["PalmReading", "launch"]
