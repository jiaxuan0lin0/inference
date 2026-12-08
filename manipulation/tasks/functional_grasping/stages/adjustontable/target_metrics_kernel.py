"""The tail of AdjustOnTableTaskState._target_metrics as one CUDA kernel.

The torch steps keep every reduction and transform: the quaternion norms, the palm in the object frame, the normalised
cost components, the position / rotation / hand errors (norm, geodesic, RMS, maximum) and the goal in the palm frame.
One launch then evaluates what the torch tail builds from them - the live-state mask (finite poses and joints, unit
quaternions), the capped costs and their qualities ``1 / (1 + cost)``, the finite mask (with the episode's captured reference
the target metrics' full validity, tracker.target_metrics_valid, which the ladder's geometric bands read), the final and
the preparation eligibilities, the episode eligibility with the hand requirement, the final stage's preparation bands -
and writes the tracker's buffers. Every value is the torch tail's: comparisons and boolean algebra, nan_to_num / clamp
with CUDA's NaN and signed-zero rules, ``1 + cost`` and the IEEE reciprocal, Python numbers rounded to float32 as
PyTorch converts them; the module compiles without floating-point contraction or fast math. exp/way-potential-20261122:
the hand condition of every band is the worst gate node (the node kernel's gate maxima, hand_nodes.py) within the
band's node limits (11-24: the nodes' own band; until then the palm's), not the joint-angle hand bands. Plan C (11-25):
the episode eligibility judges the palm and the pads only where the current ladder row's palm_gate / pad_gate flag is on
(ladder.LadderRow); the regime level only names the lift / strict rows' preparation bands. The palm position errors
(palm_points.py): the wrist's distance comes in, the six-point m6 is evaluated here (palm_points.six_point_error, the
function the six-point arm's pre-cost launch uses - the same bits), the configured metric is the gates' position and the
other one feeds the alternative final eligibility (the same-start dual criterion); both are written to the tracker.
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import f32, nan_to_num_t, torch_clamp_t

from .ladder import FINAL_STAGE_TICK, TICKS_PER_LEVEL
from .palm_points import six_point_error

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

_HAND_JOINTS = 22
_POSE = 7


@wp.func
def _band(position: float, rotation: float, way: float, angle: float, position_bound: float, rotation_bound: float,
          way_bound: float, angle_bound: float):
    """The palm within its band and every gate node within the node band (the worst node's way / angle)."""
    return position <= position_bound and rotation <= rotation_bound and way <= way_bound and angle <= angle_bound


@wp.kernel
def _target_metrics_tail(
    object_pose: wp.array2d(dtype=float),
    body_pose: wp.array3d(dtype=float),
    palm: int,
    hand_q: wp.array2d(dtype=float),
    object_quaternion_norm: wp.array(dtype=float),
    palm_quaternion_norm: wp.array(dtype=float),
    cost_raw: wp.array(dtype=float),
    hand_cost_raw: wp.array(dtype=float),
    wrist_error: wp.array(dtype=float),
    palm_position_object: wp.array2d(dtype=float),
    palm_quaternion_object: wp.array2d(dtype=float),
    target_position_object: wp.array2d(dtype=float),
    target_quaternion_object: wp.array2d(dtype=float),
    palm_points: wp.array(dtype=wp.vec3),
    six: int,
    rotation_error: wp.array(dtype=float),
    hand_abs_error: wp.array2d(dtype=float),
    hand_rms_error: wp.array(dtype=float),
    hand_max_error: wp.array(dtype=float),
    node_way_max: wp.array(dtype=float),
    node_angle_max: wp.array(dtype=float),
    goal_position: wp.array2d(dtype=float),
    goal_rotation_vector: wp.array2d(dtype=float),
    episode_position_tolerance: wp.array(dtype=float),
    episode_rotation_tolerance: wp.array(dtype=float),
    episode_node_position_tolerance: wp.array(dtype=float),
    episode_node_rotation_tolerance: wp.array(dtype=float),
    final_position: float,
    final_rotation: float,
    final_node_position: float,
    final_node_rotation: float,
    level_in: wp.array(dtype=float),
    palm_gate: wp.array(dtype=wp.bool),
    pad_gate: wp.array(dtype=wp.bool),
    reference_valid: wp.array(dtype=wp.bool),
    preparation_position: float,
    preparation_rotation: float,
    preparation_node_position: float,
    preparation_node_rotation: float,
    ticks_per_level: float,
    final_stage_tick: float,
    quality_out: wp.array(dtype=float),
    bounded_penalty_cost: wp.array(dtype=float),
    eligible_out: wp.array(dtype=wp.bool),
    metrics_valid: wp.array(dtype=wp.bool),
    final_pose_eligible: wp.array(dtype=wp.bool),
    final_pose_eligible_alt: wp.array(dtype=wp.bool),
    preparation_pose_eligible: wp.array(dtype=wp.bool),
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
    n = wp.tid()
    cap = float(1000000.0)
    # live_state_valid
    live = wp.abs(object_quaternion_norm[n] - 1.0) <= 0.001 and wp.abs(palm_quaternion_norm[n] - 1.0) <= 0.001
    for k in range(_POSE):
        if not wp.isfinite(object_pose[n, k]):
            live = False
        if not wp.isfinite(body_pose[n, palm, k]):
            live = False
    for joint in range(_HAND_JOINTS):
        if not wp.isfinite(hand_q[n, joint]):
            live = False
    # The capped costs and their qualities.
    cost = cap
    quality = float(0.0)
    if live:
        cost = torch_clamp_t(nan_to_num_t(cost_raw[n], cap, cap, cap), 0.0, cap)
        quality = 1.0 / (1.0 + cost)
    hand_cost = cap
    hand_quality = float(0.0)
    if live:
        hand_cost = torch_clamp_t(nan_to_num_t(hand_cost_raw[n], cap, cap, cap), 0.0, cap)
        hand_quality = 1.0 / (1.0 + hand_cost)
    # The palm position errors (palm_points.py): the wrist's distance and m6 of the same pose; the configured metric is
    # the position every gate reads, the other one feeds the alternative final eligibility (the same-start dual
    # criterion).
    wrist = wrist_error[n]
    m6 = six_point_error(
        wp.vec3(palm_position_object[n, 0], palm_position_object[n, 1], palm_position_object[n, 2]),
        wp.quat(palm_quaternion_object[n, 0], palm_quaternion_object[n, 1], palm_quaternion_object[n, 2],
                palm_quaternion_object[n, 3]),
        wp.vec3(target_position_object[n, 0], target_position_object[n, 1], target_position_object[n, 2]),
        wp.quat(target_quaternion_object[n, 0], target_quaternion_object[n, 1], target_quaternion_object[n, 2],
                target_quaternion_object[n, 3]), palm_points)
    position = wrist
    other = m6
    if six != 0:
        position = m6
        other = wrist
    rotation = rotation_error[n]
    rms = hand_rms_error[n]
    way = node_way_max[n]
    angle = node_angle_max[n]
    # The joint errors' finiteness (the finite mask; all(), NaN fails every comparison).
    abs_finite = bool(True)
    for joint in range(_HAND_JOINTS):
        error = hand_abs_error[n, joint]
        target_hand_abs_error[n, joint] = error
        if not wp.isfinite(error):
            abs_finite = False
    finite = (live and wp.isfinite(position) and wp.isfinite(rotation) and abs_finite and wp.isfinite(cost)
              and wp.isfinite(quality))
    hand_eligible = way <= episode_node_position_tolerance[n] and angle <= episode_node_rotation_tolerance[n]
    final_hand = way <= final_node_position and angle <= final_node_rotation
    final_pose_eligible[n] = finite and position <= final_position and rotation <= final_rotation and final_hand
    final_pose_eligible_alt[n] = (finite and wp.isfinite(other) and other <= final_position and rotation <= final_rotation
                                  and final_hand)
    level = level_in[n]
    # The row's gates (plan C): the palm and the pads only where the current row judges them.
    palm_ok = (not palm_gate[n]) or (position <= episode_position_tolerance[n] and rotation <= episode_rotation_tolerance[n])
    hand_ok = (not pad_gate[n]) or hand_eligible
    finite_reference = finite and reference_valid[n]
    metrics_valid[n] = finite_reference
    eligible = finite_reference and palm_ok and hand_ok
    preparation = finite_reference and _band(position, rotation, way, angle, preparation_position, preparation_rotation,
                                             preparation_node_position, preparation_node_rotation)
    preparation_pose_eligible[n] = preparation
    if wp.isfinite(level) and level * ticks_per_level >= final_stage_tick:
        eligible = preparation
    eligible_out[n] = eligible
    quality_out[n] = quality
    bounded_penalty_cost[n] = 1.0 - quality
    target_position_error[n] = position
    target_wrist_error[n] = wrist
    target_palm6_error[n] = m6
    target_rotation_error[n] = rotation
    target_hand_rms_error[n] = rms
    target_hand_max_error[n] = hand_max_error[n]
    target_quality[n] = quality
    target_cost[n] = cost
    hand_quality_out[n] = hand_quality
    hand_cost_out[n] = hand_cost
    for k in range(3):
        goal_position_palm[n, k] = nan_to_num_t(goal_position[n, k], 0.0, 0.0, 0.0)
        goal_rotation_vector_palm[n, k] = nan_to_num_t(goal_rotation_vector[n, k], 0.0, 0.0, 0.0)


class TargetMetricsKernel:
    """The tail of ``AdjustOnTableTaskState._target_metrics`` on CUDA: it returns (quality, bounded penalty cost,
    eligible) as fresh tensors and writes the tracker's target, eligibility and goal buffers. ``applies`` names the
    layouts it reads; anything else takes the torch tail."""

    def __init__(self, tracker) -> None:
        self._tracker = tracker
        self.device = tracker.final_pose_eligible.device
        self._launch = CachedLaunch(_target_metrics_tail, self.device)
        bounds, preparation = tracker._course_tolerance_bounds, tracker._preparation_bounds
        self._final = (f32(bounds.final_position_m), f32(bounds.final_rotation_rad), f32(bounds.final_node_position_m),
                       f32(bounds.final_node_rotation_rad))
        self._preparation = (f32(preparation.position_m), f32(preparation.rotation_rad),
                             f32(preparation.node_position_m), f32(preparation.node_rotation_rad))
        self._levels = (f32(TICKS_PER_LEVEL), f32(FINAL_STAGE_TICK - 0.01))
        from .palm_points import PALM_POINTS_M

        self._points = torch.tensor(PALM_POINTS_M, dtype=torch.float32, device=self.device)
        self._six = int(tracker.cfg.palm_points == "six")

    def applies(self, hand_q) -> bool:
        t = self._tracker
        count = t.final_pose_eligible.shape[0]

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == (count, *shape))

        floats = (t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad, t.episode_node_position_tolerance_m,
                  t.episode_node_rotation_tolerance_rad, t.episode_course_lambda,
                  t.target_node_way_max_m, t.target_node_angle_max_rad, t.target_position_error_m,
                  t.target_wrist_position_error_m, t.target_palm6_error_m,
                  t.target_rotation_error_rad, t.target_hand_rms_error_rad, t.target_hand_max_error_rad,
                  t.target_quality, t.target_cost, t.hand_quality, t.hand_cost)
        flags = (t._reference_valid, t.target_metrics_valid, t.final_pose_eligible, t.final_pose_eligible_alt,
                 t.preparation_pose_eligible, t.episode_palm_gate, t.episode_pad_gate)
        body_pose = t._robot.data.body_link_pose_w.torch
        return (all(ok(value, torch.float32) for value in floats)
                and ok(t.target_hand_abs_error_rad, torch.float32, _HAND_JOINTS)
                and all(ok(value, torch.bool) for value in flags)
                and ok(hand_q, torch.float32, _HAND_JOINTS)
                and ok(t._asset.data.root_link_pose_w.torch, torch.float32, _POSE)
                and isinstance(body_pose, torch.Tensor) and body_pose.dtype == torch.float32 and body_pose.ndim == 3
                and body_pose.shape[0] == count and body_pose.shape[2] == _POSE and body_pose.device == self.device
                and ok(t.goal_position_palm, torch.float32, 3) and ok(t.goal_rotation_vector_palm, torch.float32, 3))

    def __call__(self, object_pose, hand_q, object_quaternion_norm, palm_quaternion_norm, cost, hand_cost,
                 wrist_error, palm_position_object, palm_quaternion_object, target_position_object,
                 target_quaternion_object, rotation_error, hand_abs_error, hand_rms_error, hand_max_error, goal_position,
                 goal_rotation_vector):
        t = self._tracker
        count = t.final_pose_eligible.shape[0]
        quality = torch.empty(count, dtype=torch.float32, device=self.device)
        bounded_penalty_cost = torch.empty_like(quality)
        eligible = torch.empty(count, dtype=torch.bool, device=self.device)
        self._launch(count, (
            object_pose, t._robot.data.body_link_pose_w.torch, int(t._grasp_palm_body_id), hand_q,
            object_quaternion_norm, palm_quaternion_norm, cost, hand_cost, wrist_error,
            palm_position_object.contiguous(), palm_quaternion_object.contiguous(), target_position_object.contiguous(),
            target_quaternion_object.contiguous(), self._points, self._six, rotation_error,
            hand_abs_error, hand_rms_error, hand_max_error, t.target_node_way_max_m, t.target_node_angle_max_rad,
            goal_position, goal_rotation_vector, t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad,
            t.episode_node_position_tolerance_m, t.episode_node_rotation_tolerance_rad, *self._final,
            t.episode_course_lambda, t.episode_palm_gate, t.episode_pad_gate, t._reference_valid, *self._preparation,
            *self._levels, quality, bounded_penalty_cost, eligible, t.target_metrics_valid, t.final_pose_eligible,
            t.final_pose_eligible_alt, t.preparation_pose_eligible,
            t.target_position_error_m, t.target_wrist_position_error_m, t.target_palm6_error_m,
            t.target_rotation_error_rad, t.target_hand_rms_error_rad, t.target_hand_max_error_rad,
            t.target_hand_abs_error_rad, t.target_quality, t.target_cost, t.hand_quality, t.hand_cost,
            t.goal_position_palm, t.goal_rotation_vector_palm))
        return quality, bounded_penalty_cost, eligible


__all__ = ["TargetMetricsKernel"]
