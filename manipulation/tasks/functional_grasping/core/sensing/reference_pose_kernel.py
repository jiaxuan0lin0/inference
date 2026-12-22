"""The tracker's reference pose metrics of a tick (TaskStateTracker._reference_pose_metrics) in one Warp launch
(TickSample fusion, group 4).

Per environment: the final target's palm position in the palm frame (Isaac Lab's subtract_frame_transforms twice: the
palm in the object frame, then the target in the palm frame; its norm is the reference distance), the proximity blend,
the tolerance-banded hand pose quality (pose_metrics.reference_band_quality: the unit Huber of each joint's normalised
excess, mean plus maximum) and its all-joints-inside flag, the pose cost, the effective blend under the pose gate, the
gated pose quality and the position approach quality - the torch steps' float32 operations in the same order, compiled
without contracted multiply-adds, the row reductions in ATen's lane order (warp_math.torch_tree16_t, torch_norm3_t)
and a division by a Python number as PyTorch's float32 reciprocal: the hand quality, cost and flag are bit-identical.
The distance alone may differ by rounding: Isaac Lab's quaternion helpers are TorchScript functions, fused by the
profiling executor after their first calls; within a few float32 ulps, and so the blend, the gated and the approach
quality (tests/functional_grasping/core/test_reference_pose_kernel.py).

One launch per sampled tick in place of about 80 torch launches, no host synchronisation; the outputs are fresh tensors
per tick (a tick sample's consumers may keep them).
"""

from __future__ import annotations

import torch
import warp as wp
from warp._src.types import is_array

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    f32,
    lanes16,
    reciprocal_f32,
    torch_clamp_max_t,
    torch_clamp_min_t,
    torch_clamp_t,
    torch_lane_add_t,
    torch_maximum_t,
    torch_norm3_t,
    torch_sum4_t,
    torch_tree16_t,
)

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

HAND_JOINTS = 22


@wp.func
def quat_inv_t(q: wp.vec4) -> wp.vec4:
    """isaaclab.utils.math.quat_inv (x, y, z, w): the conjugate over the squared norm (a row sum) clamped at 1e-9."""
    s = torch_clamp_min_t(torch_sum4_t(wp.vec4(q[0] * q[0], q[1] * q[1], q[2] * q[2], q[3] * q[3])), 1.0e-9)
    return wp.vec4(-q[0] / s, -q[1] / s, -q[2] / s, q[3] / s)


@wp.func
def quat_mul_t(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    """isaaclab.utils.math.quat_mul (x, y, z, w)."""
    x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1]
    y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0]
    z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3]
    w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
    return wp.vec4(x, y, z, w)


@wp.func
def _cross(a: wp.vec3, b: wp.vec3) -> wp.vec3:
    return wp.vec3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@wp.func
def quat_apply_t(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    """isaaclab.utils.math.quat_apply (x, y, z, w): v + w t + xyz x t with t = 2 xyz x v."""
    xyz = wp.vec3(q[0], q[1], q[2])
    c = _cross(xyz, v)
    t = wp.vec3(c[0] * 2.0, c[1] * 2.0, c[2] * 2.0)
    d = _cross(xyz, t)
    return wp.vec3(v[0] + q[3] * t[0] + d[0], v[1] + q[3] * t[1] + d[1], v[2] + q[3] * t[2] + d[2])


@wp.func
def palm_in_object_t(object_position: wp.vec3, object_quaternion: wp.vec4, palm_position: wp.vec3,
                     palm_quaternion: wp.vec4):
    """isaaclab.utils.math.subtract_frame_transforms(object, palm): the palm's pose in the object frame."""
    inverse = quat_inv_t(object_quaternion)
    position = quat_apply_t(inverse, wp.vec3(palm_position[0] - object_position[0],
                                             palm_position[1] - object_position[1],
                                             palm_position[2] - object_position[2]))
    return position, quat_mul_t(inverse, palm_quaternion)


@wp.kernel
def reference_pose_kernel(
    object_pose: wp.array2d(dtype=float), body_pose: wp.array3d(dtype=float), palm: int,
    target_position: wp.array2d(dtype=float), target_quaternion: wp.array2d(dtype=float),
    joint_pos: wp.array2d(dtype=float), hand_ids: wp.array(dtype=wp.int32), target_hand_q: wp.array2d(dtype=float),
    tolerance: wp.array(dtype=float), pose_gate_latched: wp.array(dtype=wp.bool), activation_start: float,
    inverse_span: float, inverse_std: float, excess_cap: float, inverse_joints: float,
    position_error: wp.array(dtype=float), gated_quality: wp.array(dtype=float), pose_quality: wp.array(dtype=float),
    approach_quality: wp.array(dtype=float), pose_cost: wp.array(dtype=float), within: wp.array(dtype=wp.bool),
):
    n = wp.tid()
    palm_position, palm_quaternion = palm_in_object_t(
        wp.vec3(object_pose[n, 0], object_pose[n, 1], object_pose[n, 2]),
        wp.vec4(object_pose[n, 3], object_pose[n, 4], object_pose[n, 5], object_pose[n, 6]),
        wp.vec3(body_pose[n, palm, 0], body_pose[n, palm, 1], body_pose[n, palm, 2]),
        wp.vec4(body_pose[n, palm, 3], body_pose[n, palm, 4], body_pose[n, palm, 5], body_pose[n, palm, 6]))
    target = quat_apply_t(quat_inv_t(palm_quaternion), wp.vec3(target_position[n, 0] - palm_position[0],
                                                               target_position[n, 1] - palm_position[1],
                                                               target_position[n, 2] - palm_position[2]))
    distance = torch_norm3_t(target)
    # proximity_blend: smoothstep of the clamped progress (PyTorch divides by a Python number as a float32 reciprocal).
    progress = torch_clamp_t((activation_start - distance) * inverse_span, 0.0, 1.0)
    blend = progress * progress * (3.0 - 2.0 * progress)
    # reference_band_quality / reference_band_satisfied.
    joints = target_hand_q.shape[1]
    lanes = lanes16()
    peak = float(0.0)
    inside = int(1)
    for j in range(joints):
        error = wp.abs(joint_pos[n, hand_ids[j]] - target_hand_q[n, j])
        excess = torch_clamp_max_t(torch_clamp_min_t(error / tolerance[j] - 1.0, 0.0), excess_cap)
        quadratic = torch_clamp_max_t(excess, 1.0)
        huber = 0.5 * (quadratic * quadratic) + torch_clamp_min_t(excess - 1.0, 0.0)
        lanes = torch_lane_add_t(lanes, j, huber * inverse_joints)
        if j == 0:
            peak = huber
        else:
            peak = torch_maximum_t(peak, huber)
        if not (error <= tolerance[j]):
            inside = 0
    quality = 1.0 / (1.0 + (torch_tree16_t(lanes) + peak))
    effective = blend
    if pose_gate_latched[n]:
        effective = torch_maximum_t(blend, 1.0)
    else:
        effective = torch_maximum_t(blend, 0.0)
    scaled = distance * inverse_std
    position_error[n] = distance
    gated_quality[n] = torch_clamp_t(effective, 0.0, 1.0) * torch_clamp_t(quality, 0.0, 1.0)
    pose_quality[n] = quality
    approach_quality[n] = wp.exp(-0.5 * (scaled * scaled))
    pose_cost[n] = 1.0 - quality
    within[n] = inside != 0


def _index(ids, count: int, device) -> torch.Tensor:
    """A stored joint-id list, slice or tensor (core/control/joint_index.select_joints) as an int32 index."""
    if isinstance(ids, slice):
        return torch.arange(count, device=device)[ids].to(torch.int32)
    return torch.as_tensor(ids, device=device).to(torch.int32)


class ReferencePoseKernel:
    """The fused reference pose metrics of a tracker (module docstring). ``applies`` names the layouts it reads (the
    float32 tracker); ``__call__`` returns the metrics' (position error, gated quality, pose quality, approach quality,
    pose cost, within) as fresh tensors."""

    def __init__(self, tracker) -> None:
        cfg = tracker.cfg
        self.tracker = tracker
        self.device = torch.device(tracker._target_hand_q.device)
        self._hand_ids = _index(tracker._hand_joint_ids, tracker._robot.data.joint_pos.torch.shape[1], self.device)
        self._constants = (f32(cfg.hand_activation_start_m),
                           reciprocal_f32(cfg.hand_activation_start_m - cfg.hand_activation_full_m),
                           reciprocal_f32(cfg.position_approach_std_m), float(torch.finfo(torch.float32).max / 4.0),
                           reciprocal_f32(HAND_JOINTS))
        if self.device.type == "cuda":
            self._launch = CachedLaunch(reference_pose_kernel, self.device)
        else:
            dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in reference_pose_kernel.adj.args]

            def launch(dim, args):
                wp.launch(reference_pose_kernel, dim=dim, device="cpu", inputs=[
                    value if dtype is None else wp.from_torch(value, dtype=dtype)
                    for value, dtype in zip(args, dtypes, strict=True)])
            self._launch = launch

    def applies(self) -> bool:
        t = self.tracker
        values = (t._target_hand_q, t._hand_reference_tolerance, t._final_target_palm_position_object,
                  t._final_target_palm_quaternion_object, t._asset.data.root_link_pose_w.torch,
                  t._robot.data.body_link_pose_w.torch, t._robot.data.joint_pos.torch)
        count = t._target_hand_q.shape[0]
        return (all(value.dtype == torch.float32 and value.device == self.device for value in values)
                and t._target_hand_q.shape == (count, HAND_JOINTS) and self._hand_ids.shape == (HAND_JOINTS,)
                and t._final_target_palm_position_object.shape == (count, 3)
                and t._final_target_palm_quaternion_object.shape == (count, 4))

    def __call__(self):
        t = self.tracker
        count = t._target_hand_q.shape[0]
        outputs = [torch.empty(count, device=self.device) for _ in range(5)]
        within = torch.empty(count, dtype=torch.bool, device=self.device)
        self._launch(count, (
            t._asset.data.root_link_pose_w.torch, t._robot.data.body_link_pose_w.torch, int(t._goal_palm_body_id),
            t._final_target_palm_position_object, t._final_target_palm_quaternion_object, t._robot.data.joint_pos.torch,
            self._hand_ids, t._target_hand_q, t._hand_reference_tolerance, t.lifecycle.pose_gate_latched,
            *self._constants, *outputs, within))
        return (*outputs, within)


__all__ = ["ReferencePoseKernel", "palm_in_object_t", "quat_apply_t", "quat_inv_t", "quat_mul_t",
           "reference_pose_kernel"]
