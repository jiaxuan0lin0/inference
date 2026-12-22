"""AdjustOnTableTaskState._target_metrics as one CUDA kernel (TickSample fusion, group 4: until 12-18 the torch head of
about 150 launches per tick fed a fused tail).

Per environment, from the object and palm poses, the hand joints and the episode's final target: the quaternion norms,
the palm in the object frame and the goal in the palm frame (Isaac Lab's subtract_frame_transforms; the goal as a
rotation vector, axis_angle_from_quat), the normalised cost components (pose_metrics.normalized_target_pose_cost_
components: pseudo-Huber translation plus geodesic rotation, the hand's mean plus weighted maximum), the position /
rotation / hand errors (norm or six-point m6, geodesic, RMS, maximum), then what the torch tail builds from them - the
live-state mask (finite poses and joints, unit quaternions), the capped costs and their qualities ``1 / (1 + cost)``,
the finite mask (with the episode's captured reference the target metrics' full validity, tracker.target_metrics_valid,
which the ladder's geometric bands read), the final eligibilities and the episode eligibility with the hand
requirement - and writes the tracker's buffers. The module compiles without floating-point contraction or fast math:
comparisons and boolean algebra, nan_to_num / clamp with CUDA's NaN and signed-zero rules, Python numbers rounded to
float32 as PyTorch converts them (a division by one as its float32 reciprocal), the row reductions in ATen's lane order
(warp_math.torch_norm4_t, torch_norm3_t, torch_tree16_t). Bit-identical to the torch steps: the live-state mask, the
hand errors, the node conditions and every flag given the same errors. Within float32 rounding (a few ulps,
tests/functional_grasping/adjustontable/test_target_metrics_kernel.py): the frame transforms (Isaac Lab's quaternion
helpers are TorchScript functions, fused by the profiling executor after their first calls) and everything that reads
them - the position and rotation errors, the costs and qualities, the goal - and the hypotenuse of the pseudo-Huber
cost (scaled, finite for every finite input); a flag compared on such a value may differ only within that rounding of
its bound. exp/way-potential-20261122: the hand condition of every band is the worst gate node (the node kernel's gate
maxima, hand_nodes.py) within the band's node limits (11-24: the nodes' own band; until then the palm's), not the
joint-angle hand bands. Plan C (11-25): the episode eligibility judges the palm and the pads only where the current
ladder row's palm_gate / pad_gate flag is on (ladder.LadderRow; the lift and strict rows judge the final bands; until
12-02 C0's preparation bands, the same numbers, overrode them there). The palm position errors (palm_points.py): the
wrist's distance and the six-point m6 (palm_points.six_point_error, the function PalmPointError's launch uses - the same
bits); the configured metric is the gates' position (and the cost's) and the other one feeds the alternative final
eligibility (the same-start dual criterion); both are written to the tracker. The episode's first valid state (still
pending: _initial_pose_pending) is captured here too - its start errors and the reference the full validity needs -
with no host flag (until 12-18 a host check of the pending rows per tick).
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    f32,
    lanes16,
    nan_to_num_t,
    reciprocal_f32,
    torch_clamp_max_t,
    torch_clamp_min_t,
    torch_clamp_t,
    torch_lane_add_t,
    torch_maximum_t,
    torch_norm3_t,
    torch_norm4_t,
    torch_tree16_t,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_over_limit_tick import pseudo_huber_t
from manipulation.tasks.functional_grasping.core.sensing.reference_pose_kernel import (
    palm_in_object_t,
    quat_apply_t,
    quat_inv_t,
    quat_mul_t,
)

from .palm_points import six_point_error

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

_HAND_JOINTS = 22
_POSE = 7


@wp.func
def geodesic_error_t(q: wp.vec4, target: wp.vec4, tiny: float):
    """pose_metrics.quaternion_geodesic_error_rad: both normalised (norms clamped at the float32 tiny), the relative
    rotation target * conj(q), 2 atan2(|xyz|, |w|)."""
    qn = torch_clamp_min_t(torch_norm4_t(q), tiny)
    tn = torch_clamp_min_t(torch_norm4_t(target), tiny)
    a = wp.vec4(q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn)
    b = wp.vec4(target[0] / tn, target[1] / tn, target[2] / tn, target[3] / tn)
    relative = quat_mul_t(b, wp.vec4(-a[0], -a[1], -a[2], a[3]))
    return 2.0 * wp.atan2(torch_norm3_t(wp.vec3(relative[0], relative[1], relative[2])), wp.abs(relative[3]))


@wp.func
def axis_angle_t(q: wp.vec4):
    """isaaclab.utils.math.axis_angle_from_quat (eps 1e-6): the w >= 0 hemisphere, the angle 2 atan2(|xyz|, w), xyz over
    sin(angle / 2) / angle (its Taylor value 1/2 - angle^2 / 48 at or below eps)."""
    sign = float(1.0)
    if q[3] < 0.0:
        sign = -1.0
    x = q[0] * sign
    y = q[1] * sign
    z = q[2] * sign
    angle = 2.0 * wp.atan2(torch_norm3_t(wp.vec3(x, y, z)), q[3] * sign)
    scale = float(0.0)
    if wp.abs(angle) <= 1.0e-6:
        scale = 0.5 - angle * angle / 48.0
    else:
        scale = wp.sin(0.5 * angle) / angle
    return wp.vec3(x / scale, y / scale, z / scale)


@wp.kernel
def _target_metrics(
    rows: wp.array(dtype=wp.int64),
    object_pose: wp.array2d(dtype=float),
    body_pose: wp.array3d(dtype=float),
    palm: int,
    hand_q: wp.array2d(dtype=float),
    target_hand_q: wp.array2d(dtype=float),
    hand_scale: wp.array(dtype=float),
    hand_max_weight: float,
    inverse_joints: float,
    error_cap: float,
    tiny: float,
    target_position_object: wp.array2d(dtype=float),
    target_quaternion_object: wp.array2d(dtype=float),
    palm_points: wp.array(dtype=wp.vec3),
    six: int,
    node_way_max: wp.array(dtype=float),
    node_angle_max: wp.array(dtype=float),
    episode_position_tolerance: wp.array(dtype=float),
    episode_rotation_tolerance: wp.array(dtype=float),
    episode_node_position_tolerance: wp.array(dtype=float),
    episode_node_rotation_tolerance: wp.array(dtype=float),
    final_position: float,
    final_rotation: float,
    final_node_position: float,
    final_node_rotation: float,
    palm_gate: wp.array(dtype=wp.bool),
    pad_gate: wp.array(dtype=wp.bool),
    reference_valid: wp.array(dtype=wp.bool),
    pending: wp.array(dtype=wp.bool),
    initial_position: wp.array(dtype=float),
    initial_rotation: wp.array(dtype=float),
    quality_out: wp.array(dtype=float),
    bounded_penalty_cost: wp.array(dtype=float),
    eligible_out: wp.array(dtype=wp.bool),
    metrics_valid: wp.array(dtype=wp.bool),
    final_pose_eligible: wp.array(dtype=wp.bool),
    final_pose_eligible_alt: wp.array(dtype=wp.bool),
    target_position_error: wp.array(dtype=float),
    target_wrist_error: wp.array(dtype=float),
    target_palm6_error: wp.array(dtype=float),
    target_rotation_error: wp.array(dtype=float),
    target_hand_rms_error: wp.array(dtype=float),
    target_hand_max_error: wp.array(dtype=float),
    target_hand_abs_error: wp.array2d(dtype=float),
    target_quality: wp.array(dtype=float),
    target_cost: wp.array(dtype=float),
    hand_quality_out: wp.array(dtype=float),
    hand_cost_out: wp.array(dtype=float),
    goal_position_palm: wp.array2d(dtype=float),
    goal_rotation_vector_palm: wp.array2d(dtype=float),
):
    n = int(rows[wp.tid()])
    cap = float(1000000.0)
    object_position = wp.vec3(object_pose[n, 0], object_pose[n, 1], object_pose[n, 2])
    object_quaternion = wp.vec4(object_pose[n, 3], object_pose[n, 4], object_pose[n, 5], object_pose[n, 6])
    palm_position_w = wp.vec3(body_pose[n, palm, 0], body_pose[n, palm, 1], body_pose[n, palm, 2])
    palm_quaternion_w = wp.vec4(body_pose[n, palm, 3], body_pose[n, palm, 4], body_pose[n, palm, 5],
                                body_pose[n, palm, 6])
    target_position = wp.vec3(target_position_object[n, 0], target_position_object[n, 1],
                              target_position_object[n, 2])
    target_quaternion = wp.vec4(target_quaternion_object[n, 0], target_quaternion_object[n, 1],
                                target_quaternion_object[n, 2], target_quaternion_object[n, 3])
    # live_state_valid
    live = (wp.abs(torch_norm4_t(object_quaternion) - 1.0) <= 0.001
            and wp.abs(torch_norm4_t(palm_quaternion_w) - 1.0) <= 0.001)
    for k in range(_POSE):
        if not wp.isfinite(object_pose[n, k]):
            live = False
        if not wp.isfinite(body_pose[n, palm, k]):
            live = False
    # The palm in the object frame, the goal in the palm frame.
    palm_position, palm_quaternion = palm_in_object_t(object_position, object_quaternion, palm_position_w,
                                                      palm_quaternion_w)
    palm_inverse = quat_inv_t(palm_quaternion)
    goal_position = quat_apply_t(palm_inverse, wp.vec3(target_position[0] - palm_position[0],
                                                       target_position[1] - palm_position[1],
                                                       target_position[2] - palm_position[2]))
    goal_rotation_vector = axis_angle_t(quat_mul_t(palm_inverse, target_quaternion))
    # The palm position errors (palm_points.py): the wrist's distance and m6 of the same pose; the configured metric is
    # the position every gate (and the cost) reads, the other one feeds the alternative final eligibility (the
    # same-start dual criterion).
    wrist = torch_norm3_t(wp.vec3(palm_position[0] - target_position[0], palm_position[1] - target_position[1],
                                  palm_position[2] - target_position[2]))
    m6 = six_point_error(
        palm_position, wp.quat(palm_quaternion[0], palm_quaternion[1], palm_quaternion[2], palm_quaternion[3]),
        target_position, wp.quat(target_quaternion[0], target_quaternion[1], target_quaternion[2],
                                 target_quaternion[3]), palm_points)
    position = wrist
    other = m6
    if six != 0:
        position = m6
        other = wrist
    rotation = geodesic_error_t(palm_quaternion, target_quaternion, tiny)
    # The hand: absolute errors, their RMS and maximum, the normalised pseudo-Huber costs' mean and maximum (the
    # means in ATen's lane order); a non-finite joint fails the live-state and the finite masks.
    squares = lanes16()
    costs = lanes16()
    hand_max = float(0.0)
    cost_max = float(0.0)
    abs_finite = bool(True)
    for joint in range(_HAND_JOINTS):
        q = hand_q[n, joint]
        if not wp.isfinite(q):
            live = False
        error = wp.abs(q - target_hand_q[n, joint])
        target_hand_abs_error[n, joint] = error
        if not wp.isfinite(error):
            abs_finite = False
        element = pseudo_huber_t(torch_clamp_max_t(error / hand_scale[joint], error_cap))
        squares = torch_lane_add_t(squares, joint, error * error)
        costs = torch_lane_add_t(costs, joint, element)
        if joint == 0:
            hand_max = error
            cost_max = element
        else:
            hand_max = torch_maximum_t(hand_max, error)
            cost_max = torch_maximum_t(cost_max, element)
    rms = wp.sqrt(torch_tree16_t(squares) * inverse_joints)
    cost_raw = (pseudo_huber_t(torch_clamp_max_t(position / episode_position_tolerance[n], error_cap))
                + pseudo_huber_t(torch_clamp_max_t(rotation / episode_rotation_tolerance[n], error_cap)))
    hand_cost_raw = torch_tree16_t(costs) * inverse_joints + hand_max_weight * cost_max
    # The capped costs and their qualities.
    cost = cap
    quality = float(0.0)
    if live:
        cost = torch_clamp_t(nan_to_num_t(cost_raw, cap, cap, cap), 0.0, cap)
        quality = 1.0 / (1.0 + cost)
    hand_cost = cap
    hand_quality = float(0.0)
    if live:
        hand_cost = torch_clamp_t(nan_to_num_t(hand_cost_raw, cap, cap, cap), 0.0, cap)
        hand_quality = 1.0 / (1.0 + hand_cost)
    way = node_way_max[n]
    angle = node_angle_max[n]
    finite = (live and wp.isfinite(position) and wp.isfinite(rotation) and abs_finite and wp.isfinite(cost)
              and wp.isfinite(quality))
    hand_eligible = way <= episode_node_position_tolerance[n] and angle <= episode_node_rotation_tolerance[n]
    final_hand = way <= final_node_position and angle <= final_node_rotation
    final_pose_eligible[n] = finite and position <= final_position and rotation <= final_rotation and final_hand
    final_pose_eligible_alt[n] = (finite and wp.isfinite(other) and other <= final_position
                                  and rotation <= final_rotation and final_hand)
    # The row's gates (plan C): the palm and the pads only where the current row judges them.
    palm_ok = (not palm_gate[n]) or (position <= episode_position_tolerance[n]
                                     and rotation <= episode_rotation_tolerance[n])
    hand_ok = (not pad_gate[n]) or hand_eligible
    # The episode's first valid state: its start errors, and the reference the full validity needs (the torch path's
    # capture in AdjustOnTableTaskState._target_metrics; no host flag).
    if pending[n] and live and wp.isfinite(position) and wp.isfinite(rotation):
        initial_position[n] = position
        initial_rotation[n] = rotation
        reference_valid[n] = True
        pending[n] = False
    finite_reference = finite and reference_valid[n]
    metrics_valid[n] = finite_reference
    eligible_out[n] = finite_reference and palm_ok and hand_ok
    quality_out[n] = quality
    bounded_penalty_cost[n] = 1.0 - quality
    target_position_error[n] = position
    target_wrist_error[n] = wrist
    target_palm6_error[n] = m6
    target_rotation_error[n] = rotation
    target_hand_rms_error[n] = rms
    target_hand_max_error[n] = hand_max
    target_quality[n] = quality
    target_cost[n] = cost
    hand_quality_out[n] = hand_quality
    hand_cost_out[n] = hand_cost
    for k in range(3):
        goal_position_palm[n, k] = nan_to_num_t(goal_position[k], 0.0, 0.0, 0.0)
        goal_rotation_vector_palm[n, k] = nan_to_num_t(goal_rotation_vector[k], 0.0, 0.0, 0.0)




class TargetMetricsKernel:
    """``AdjustOnTableTaskState._target_metrics`` on CUDA (module docstring): it returns (quality, bounded penalty cost,
    eligible) as fresh tensors and writes the tracker's target, eligibility, capture and goal buffers. ``applies`` names
    the layouts it reads; anything else takes the torch steps."""

    def __init__(self, tracker) -> None:
        self._tracker = tracker
        self.device = tracker.final_pose_eligible.device
        self._launch = CachedLaunch(_target_metrics, self.device)
        self._all = None
        bounds = tracker._course_tolerance_bounds
        self._final = (f32(bounds.final_position_m), f32(bounds.final_rotation_rad), f32(bounds.final_node_position_m),
                       f32(bounds.final_node_rotation_rad))
        from .palm_points import PALM_POINTS_M

        self._points = torch.tensor(PALM_POINTS_M, dtype=torch.float32, device=self.device)
        self._six = int(tracker.cfg.palm_points == "six")
        self._hand = (f32(tracker.cfg.hand_band_max_weight), reciprocal_f32(_HAND_JOINTS),
                      float(torch.finfo(torch.float32).max / 8.0), float(torch.finfo(torch.float32).tiny))

    def applies(self, hand_q) -> bool:
        t = self._tracker
        count = t.final_pose_eligible.shape[0]

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == (count, *shape))

        floats = (t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad, t.episode_node_position_tolerance_m,
                  t.episode_node_rotation_tolerance_rad,
                  t.target_node_way_max_m, t.target_node_angle_max_rad, t.target_position_error_m,
                  t.target_wrist_position_error_m, t.target_palm6_error_m,
                  t.target_rotation_error_rad, t.target_hand_rms_error_rad, t.target_hand_max_error_rad,
                  t.target_quality, t.target_cost, t.hand_quality, t.hand_cost, t.episode_initial_position_error_m,
                  t.episode_initial_rotation_error_rad)
        flags = (t._reference_valid, t._initial_pose_pending, t.target_metrics_valid, t.final_pose_eligible,
                 t.final_pose_eligible_alt, t.episode_palm_gate, t.episode_pad_gate)
        body_pose = t._robot.data.body_link_pose_w.torch
        scale = t._hand_reward_scale
        return (all(ok(value, torch.float32) for value in floats)
                and ok(t.target_hand_abs_error_rad, torch.float32, _HAND_JOINTS)
                and all(ok(value, torch.bool) for value in flags)
                and ok(hand_q, torch.float32, _HAND_JOINTS)
                and ok(t._final_target_hand_q, torch.float32, _HAND_JOINTS)
                and ok(t._final_target_palm_position_object, torch.float32, 3)
                and ok(t._final_target_palm_quaternion_object, torch.float32, 4)
                and isinstance(scale, torch.Tensor) and scale.dtype == torch.float32 and scale.device == self.device
                and tuple(scale.shape) == (_HAND_JOINTS,)
                and ok(t._asset.data.root_link_pose_w.torch, torch.float32, _POSE)
                and isinstance(body_pose, torch.Tensor) and body_pose.dtype == torch.float32 and body_pose.ndim == 3
                and body_pose.shape[0] == count and body_pose.shape[2] == _POSE and body_pose.device == self.device
                and ok(t.goal_position_palm, torch.float32, 3) and ok(t.goal_rotation_vector_palm, torch.float32, 3))

    def __call__(self, hand_q, rows: torch.Tensor | None = None):
        """Every environment (``rows`` None), or only the environments ``rows`` (M,) int64 (a restore's rows: only
        those rows of the tracker's buffers and of the returned tensors are written)."""
        t = self._tracker
        count = t.final_pose_eligible.shape[0]
        if rows is None:
            if self._all is None or self._all.shape[0] != count:
                self._all = torch.arange(count, dtype=torch.int64, device=self.device)
            rows = self._all
        quality = torch.empty(count, dtype=torch.float32, device=self.device)
        bounded_penalty_cost = torch.empty_like(quality)
        eligible = torch.empty(count, dtype=torch.bool, device=self.device)
        self._launch(rows.shape[0], (
            rows,
            t._asset.data.root_link_pose_w.torch, t._robot.data.body_link_pose_w.torch, int(t._grasp_palm_body_id),
            hand_q, t._final_target_hand_q, t._hand_reward_scale, *self._hand, t._final_target_palm_position_object,
            t._final_target_palm_quaternion_object, self._points, self._six, t.target_node_way_max_m,
            t.target_node_angle_max_rad, t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad,
            t.episode_node_position_tolerance_m, t.episode_node_rotation_tolerance_rad, *self._final,
            t.episode_palm_gate, t.episode_pad_gate, t._reference_valid, t._initial_pose_pending,
            t.episode_initial_position_error_m, t.episode_initial_rotation_error_rad,
            quality, bounded_penalty_cost, eligible, t.target_metrics_valid, t.final_pose_eligible,
            t.final_pose_eligible_alt,
            t.target_position_error_m, t.target_wrist_position_error_m, t.target_palm6_error_m,
            t.target_rotation_error_rad, t.target_hand_rms_error_rad, t.target_hand_max_error_rad,
            t.target_hand_abs_error_rad, t.target_quality, t.target_cost, t.hand_quality, t.hand_cost,
            t.goal_position_palm, t.goal_rotation_vector_palm))
        return quality, bounded_penalty_cost, eligible


__all__ = ["TargetMetricsKernel", "axis_angle_t", "geodesic_error_t"]
