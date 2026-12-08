"""Fused CUDA AdjustOnTable lifecycle update with the same arithmetic as the Python steps.

One thread per environment runs ``AdjustOnTableLifecycle``'s physics-tick update (``TouchLifecycle``'s steps with the
AdjustOnTable rules: records of quality 1, the latched contact-ready rule, the target / hand records and costs, the
success hold and its hold windows, the pose-reference cost off after the prelift, no drop). Every value is computed by
the same IEEE single-precision operations in the same order as the per-tensor Python steps: floating-point
contraction is off, Python numbers enter as PyTorch converts them (float32, and a division by a Python number as the
multiplication by its float32 reciprocal), nan_to_num is PyTorch's (core/kernels/warp_math.py), and clamp / maximum
are PyTorch's CUDA ones including signed zeros (below).
"""

from __future__ import annotations

import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    f32,
    nan_to_num_t,
    reciprocal_f32,
)

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def fmax_t(a: float, b: float):
    """CUDA's ``fmaxf`` of two non-NaN values, which PyTorch's maximum and clamp call: +0 is above -0."""
    if a == b and a == 0.0:
        return a + b
    if a > b:
        return a
    return b


@wp.func
def fmin_t(a: float, b: float):
    """CUDA's ``fminf`` of two non-NaN values, which PyTorch's clamp calls: -0 is below +0."""
    if a == b and a == 0.0:
        return -((-a) + (-b))
    if a < b:
        return a
    return b


@wp.func
def maximum_t(a: float, b: float):
    """``torch.maximum(a, b)`` on CUDA: NaN propagates, else ``fmaxf``."""
    if wp.isnan(a):
        return a
    if wp.isnan(b):
        return b
    return fmax_t(a, b)


@wp.func
def clamp_min_t(x: float, low: float):
    """``torch.clamp_min(x, low)`` on CUDA: NaN stays NaN, else ``fmaxf(x, low)``."""
    if wp.isnan(x):
        return x
    return fmax_t(x, low)


@wp.func
def clamp_t(x: float, low: float, high: float):
    """``torch.clamp(x, low, high)`` on CUDA: NaN stays NaN, else ``fminf(fmaxf(x, low), high)``."""
    if wp.isnan(x):
        return x
    return fmin_t(fmax_t(x, low), high)


@wp.func
def unit_quality_t(x: float):
    """``clamp(nan_to_num(x, nan=0, posinf=1, neginf=0), 0, 1)``: the lifecycle's quality normalization."""
    return clamp_t(nan_to_num_t(x, 0.0, 1.0, 0.0), 0.0, 1.0)


@wp.func
def unit_cost_t(x: float):
    """``clamp(nan_to_num(x, nan=1, posinf=1, neginf=1), 0, 1)``: the lifecycle's cost normalization."""
    return clamp_t(nan_to_num_t(x, 1.0, 1.0, 1.0), 0.0, 1.0)


@wp.kernel
def _adjustontable_progress_update(
    possession: wp.array(dtype=wp.bool),
    pose_within_tolerance_in: wp.array(dtype=wp.bool),
    halted: wp.array(dtype=wp.bool),
    thumb_in: wp.array(dtype=wp.bool),
    other_in: wp.array(dtype=wp.bool),
    far_from_reference: wp.array(dtype=wp.bool),
    contact_pose_quality_in: wp.array(dtype=float),
    lift_pose_quality_in: wp.array(dtype=float),
    lift_progress_quality_in: wp.array(dtype=float),
    position_approach_quality_in: wp.array(dtype=float),
    pose_approach_quality_in: wp.array(dtype=float),
    pose_reference_cost_in: wp.array(dtype=float),
    target_quality_in: wp.array(dtype=float),
    target_cost_in: wp.array(dtype=float),
    hand_quality_in: wp.array(dtype=float),
    hand_cost_in: wp.array(dtype=float),
    post_lift_clearance_cost_in: wp.array(dtype=float),
    object_table_cost_rate_in: wp.array(dtype=float),
    target_pose_eligible_in: wp.array(dtype=wp.bool),
    target_height_ready: wp.array(dtype=wp.bool),
    contact_required: wp.array(dtype=wp.bool),
    success_possession: wp.array(dtype=wp.bool),
    success_hold_threshold: wp.array(dtype=wp.int64),
    pose_gate_release_steps: wp.int64,
    grasp_confirm_steps: wp.int64,
    touch_ready_steps: wp.int64,
    grasp_stable_steps: wp.int64,
    inverse_contact_ready_steps: float,
    inverse_grasp_confirm_steps: float,
    inverse_grasp_stable_steps: float,
    contact_cost_rate: float,
    grasp_cost_rate: float,
    physics_dt: float,
    target_contact_cost_rate: float,
    target_pose_cost_rate: float,
    hand_band_cost_rate: float,
    post_lift_clearance_cost_rate: float,
    full_blend: float,
    drop_latched: wp.array(dtype=wp.bool),
    thumb_touching: wp.array(dtype=wp.bool),
    other_finger_touching: wp.array(dtype=wp.bool),
    both_groups_touching: wp.array(dtype=wp.bool),
    contact_pose_quality: wp.array(dtype=float),
    lift_pose_quality: wp.array(dtype=float),
    terminal_pose_eligible: wp.array(dtype=wp.bool),
    pose_within_tolerance: wp.array(dtype=wp.bool),
    target_pose_eligible: wp.array(dtype=wp.bool),
    current_lift_score: wp.array(dtype=float),
    grasp_established: wp.array(dtype=wp.bool),
    approach_record_initialized: wp.array(dtype=wp.bool),
    best_position_approach_quality: wp.array(dtype=float),
    best_pose_approach_quality: wp.array(dtype=float),
    cumulative_pose_approach_gain: wp.array(dtype=float),
    best_thumb_contact_quality: wp.array(dtype=float),
    best_other_finger_contact_quality: wp.array(dtype=float),
    object_contact_latched: wp.array(dtype=wp.bool),
    pose_gate_latched: wp.array(dtype=wp.bool),
    pose_gate_release_counter: wp.array(dtype=wp.int64),
    grasp_contact_steps: wp.array(dtype=wp.int64),
    best_grasp_contact_steps: wp.array(dtype=wp.int64),
    best_contact_ready_quality: wp.array(dtype=float),
    contact_ready_latched: wp.array(dtype=wp.bool),
    best_grasp_confirmation_quality: wp.array(dtype=float),
    grasp_stable_steps_count: wp.array(dtype=wp.int64),
    best_grasp_stable_steps: wp.array(dtype=wp.int64),
    physical_grasp_stable_latched: wp.array(dtype=wp.bool),
    grasp_stable_latched: wp.array(dtype=wp.bool),
    best_grasp_stable_quality: wp.array(dtype=float),
    cumulative_pose_reference_cost: wp.array(dtype=float),
    retention_loss_steps: wp.array(dtype=wp.int64),
    best_lift_quality: wp.array(dtype=float),
    phase: wp.array(dtype=wp.int64),
    prelift_latched: wp.array(dtype=wp.bool),
    target_active_latched: wp.array(dtype=wp.bool),
    target_blend: wp.array(dtype=float),
    target_record_initialized: wp.array(dtype=wp.bool),
    best_target_quality: wp.array(dtype=float),
    best_hand_quality: wp.array(dtype=float),
    cumulative_target_gain: wp.array(dtype=float),
    cumulative_hand_gain: wp.array(dtype=float),
    cumulative_target_cost: wp.array(dtype=float),
    cumulative_hand_cost: wp.array(dtype=float),
    success_hold_steps_count: wp.array(dtype=wp.int64),
    best_success_hold_steps: wp.array(dtype=wp.int64),
    best_success_hold_fraction: wp.array(dtype=float),
):
    n = wp.tid()
    # _prepare: the conditions, the normalized qualities and costs; AdjustOnTable records with quality 1.
    retaining = possession[n]
    establishing = possession[n]
    running = not (drop_latched[n] or halted[n])
    thumb = thumb_in[n]
    other = other_in[n]
    both = thumb and other
    any_fingertip = thumb or other
    contact_quality = unit_quality_t(contact_pose_quality_in[n])
    lift_quality = unit_quality_t(lift_pose_quality_in[n])
    lift_progress = unit_quality_t(lift_progress_quality_in[n])
    position_quality = unit_quality_t(position_approach_quality_in[n])
    pose_quality = unit_quality_t(pose_approach_quality_in[n])
    reference_cost = unit_quality_t(pose_reference_cost_in[n])
    record_quality = float(1.0)
    target_quality = unit_quality_t(target_quality_in[n])
    pose_cost = unit_cost_t(target_cost_in[n])
    hand_quality = unit_quality_t(hand_quality_in[n])
    hand_cost = unit_cost_t(hand_cost_in[n])
    clearance_cost = unit_cost_t(post_lift_clearance_cost_in[n])
    pose_eligible = target_pose_eligible_in[n]
    height_ready = target_height_ready[n]
    # _record_inputs (the terminal pose rule's value is replaced by the final pose eligibility below).
    thumb_touching[n] = thumb
    other_finger_touching[n] = other
    both_groups_touching[n] = both
    contact_pose_quality[n] = contact_quality
    lift_pose_quality[n] = lift_quality
    if running:
        pose_within_tolerance[n] = pose_within_tolerance_in[n]
        target_pose_eligible[n] = pose_eligible
    current_lift_score[n] = lift_progress
    # _approach_records
    established = grasp_established[n]
    approach_running = running and (not established)
    initialize_record = approach_running and (not approach_record_initialized[n])
    best_position = best_position_approach_quality[n]
    best_pose = best_pose_approach_quality[n]
    if initialize_record:
        best_position = position_quality
        best_pose = pose_quality
        approach_record_initialized[n] = True
    pose_gain = float(0.0)
    if approach_running and (not initialize_record):
        pose_gain = clamp_min_t(pose_quality - best_pose, 0.0)
    cumulative_pose_approach_gain[n] = cumulative_pose_approach_gain[n] + pose_gain
    if approach_running:
        best_position = maximum_t(best_position, position_quality)
        best_pose = maximum_t(best_pose, pose_quality)
    best_position_approach_quality[n] = best_position
    best_pose_approach_quality[n] = best_pose
    thumb_score = float(0.0)
    if running and thumb:
        thumb_score = record_quality
    best_thumb_contact_quality[n] = maximum_t(best_thumb_contact_quality[n], thumb_score)
    other_score = float(0.0)
    if running and other:
        other_score = record_quality
    best_other_finger_contact_quality[n] = maximum_t(best_other_finger_contact_quality[n], other_score)
    contact_latched = object_contact_latched[n] or (running and any_fingertip)
    object_contact_latched[n] = contact_latched
    gate = pose_gate_latched[n] or (running and any_fingertip)
    releasing = running and gate and (not established) and (not any_fingertip) and far_from_reference[n]
    counter = wp.int64(0)
    if releasing:
        counter = pose_gate_release_counter[n] + wp.int64(1)
    release = releasing and counter >= pose_gate_release_steps
    if release:
        gate = False
        counter = wp.int64(0)
    # _confirmation with the latched contact-ready rule.
    awaiting = running and (not established)
    confirming = awaiting and establishing
    contact_steps = grasp_contact_steps[n]
    if confirming:
        contact_steps = contact_steps + wp.int64(1)
    elif awaiting:
        contact_steps = wp.int64(0)
    grasp_contact_steps[n] = contact_steps
    capped = contact_steps
    if capped > grasp_confirm_steps:
        capped = grasp_confirm_steps
    if capped > best_grasp_contact_steps[n]:
        best_grasp_contact_steps[n] = capped
    ready_fraction = clamp_t(float(contact_steps) * inverse_contact_ready_steps, 0.0, 1.0)
    ready_score = float(0.0)
    if confirming:
        ready_score = ready_fraction * record_quality
    best_contact_ready_quality[n] = maximum_t(best_contact_ready_quality[n], ready_score)
    if confirming and contact_steps >= touch_ready_steps:
        contact_ready_latched[n] = True
    newly_established = awaiting and contact_steps >= grasp_confirm_steps
    established = established or newly_established
    grasp_established[n] = established
    gate = gate or established
    if established:
        counter = wp.int64(0)
    pose_gate_latched[n] = gate
    pose_gate_release_counter[n] = counter
    confirmation_fraction = clamp_t(float(contact_steps) * inverse_grasp_confirm_steps, 0.0, 1.0)
    confirmation_score = float(0.0)
    if running and (confirming or (established and retaining)):
        confirmation_score = confirmation_fraction * record_quality
    best_grasp_confirmation_quality[n] = maximum_t(best_grasp_confirmation_quality[n], confirmation_score)
    # _stability
    stable_retention = running and established and (not newly_established) and retaining
    stable_steps = grasp_stable_steps_count[n]
    if stable_retention:
        stable_steps = stable_steps + wp.int64(1)
    elif running and established:
        stable_steps = wp.int64(0)
    grasp_stable_steps_count[n] = stable_steps
    capped = stable_steps
    if capped > grasp_stable_steps:
        capped = grasp_stable_steps
    if capped > best_grasp_stable_steps[n]:
        best_grasp_stable_steps[n] = capped
    if stable_retention and stable_steps >= grasp_stable_steps:
        physical_grasp_stable_latched[n] = True
    # _target_progress (AdjustOnTable)
    prelift = prelift_latched[n] or running
    prelift_latched[n] = prelift
    active = target_active_latched[n] or running
    target_active_latched[n] = active
    blend = target_blend[n]
    if running:
        blend = 1.0
    target_blend[n] = blend
    record_active = running and prelift
    initialize_target = record_active and (not target_record_initialized[n])
    best_target = best_target_quality[n]
    best_hand = best_hand_quality[n]
    if initialize_target:
        best_target = target_quality
        best_hand = hand_quality
        target_record_initialized[n] = True
    gain_active = record_active and retaining and height_ready and (not initialize_target)
    target_gain = float(0.0)
    hand_gain = float(0.0)
    if gain_active:
        target_gain = clamp_min_t(target_quality - best_target, 0.0)
        hand_gain = clamp_min_t(hand_quality - best_hand, 0.0)
    cumulative_target_gain[n] = cumulative_target_gain[n] + target_gain
    cumulative_hand_gain[n] = cumulative_hand_gain[n] + hand_gain
    if record_active:
        best_target = maximum_t(best_target, target_quality)
        best_hand = maximum_t(best_hand, hand_quality)
    best_target_quality[n] = best_target
    best_hand_quality[n] = best_hand
    staged_cost = unit_quality_t(pose_cost)
    pose_rate = float(0.0)
    if established:
        pose_rate = target_pose_cost_rate * staged_cost
    elif blend > 0.0:
        pose_rate = target_contact_cost_rate * staged_cost
    pose_rate = pose_rate * blend
    clearance_rate = float(0.0)
    table_rate = float(0.0)
    if active:
        clearance_rate = clearance_cost * post_lift_clearance_cost_rate
        table_rate = clamp_min_t(nan_to_num_t(object_table_cost_rate_in[n], 0.0, 0.0, 0.0), 0.0)
    pose_rate = pose_rate + clearance_rate + table_rate
    target_charge = float(0.0)
    hand_charge = float(0.0)
    if running:
        target_charge = pose_rate * physics_dt
        hand_charge = hand_cost * hand_band_cost_rate * blend * physics_dt
    cumulative_target_cost[n] = cumulative_target_cost[n] + target_charge
    cumulative_hand_cost[n] = cumulative_hand_cost[n] + hand_charge
    final_pose_eligible = pose_eligible and (active and blend >= full_blend) and height_ready
    if running:
        terminal_pose_eligible[n] = final_pose_eligible
    candidate = running and final_pose_eligible
    if contact_required[n]:
        candidate = candidate and success_possession[n]
    hold = success_hold_steps_count[n]
    if candidate:
        hold = hold + wp.int64(1)
    elif running:
        hold = wp.int64(0)
    success_hold_steps_count[n] = hold
    threshold = success_hold_threshold[n]
    capped = hold
    if capped > threshold:
        capped = threshold
    best_hold = best_success_hold_steps[n]
    if capped > best_hold:
        best_hold = capped
    best_success_hold_steps[n] = best_hold
    best_success_hold_fraction[n] = fmin_t(float(best_hold) / float(threshold), 1.0)
    if candidate and hold >= threshold:
        grasp_stable_latched[n] = True
    # _stable_record
    stable_fraction = clamp_t(float(stable_steps) * inverse_grasp_stable_steps, 0.0, 1.0)
    stable_score = float(0.0)
    if stable_retention:
        stable_score = stable_fraction * record_quality
    best_grasp_stable_quality[n] = maximum_t(best_grasp_stable_quality[n], stable_score)
    # _pose_reference_cost: TouchLifecycle's staged rate times "not after the prelift".
    reference_rate = float(0.0)
    if established:
        reference_rate = grasp_cost_rate * unit_quality_t(reference_cost)
    elif contact_latched:
        reference_rate = contact_cost_rate * unit_quality_t(reference_cost)
    before_prelift = float(1.0)
    if prelift:
        before_prelift = 0.0
    reference_rate = reference_rate * before_prelift
    reference_charge = float(0.0)
    if running:
        reference_charge = reference_rate * physics_dt
    cumulative_pose_reference_cost[n] = cumulative_pose_reference_cost[n] + reference_charge
    # _retention_and_drop (AdjustOnTable never drops: releasing and regrasping on the table is legal).
    loss_steps = retention_loss_steps[n]
    if running:
        loss_steps = wp.int64(0)
        if established and (not retaining):
            loss_steps = retention_loss_steps[n] + wp.int64(1)
    retention_loss_steps[n] = loss_steps
    # _lift_record_and_phase
    if running and (not drop_latched[n]) and established and retaining:
        best_lift_quality[n] = maximum_t(best_lift_quality[n], lift_progress)
    else:
        best_lift_quality[n] = maximum_t(best_lift_quality[n], 0.0)
    if running:
        next_phase = wp.int64(0)
        if gate:
            next_phase = wp.int64(1)
        if established:
            next_phase = wp.int64(2)
        phase[n] = next_phase


ADJUSTONTABLE_LIFECYCLE_STATE = (
    "drop_latched",
    "thumb_touching",
    "other_finger_touching",
    "both_groups_touching",
    "contact_pose_quality",
    "lift_pose_quality",
    "terminal_pose_eligible",
    "pose_within_tolerance",
    "target_pose_eligible",
    "current_lift_score",
    "grasp_established",
    "approach_record_initialized",
    "best_position_approach_quality",
    "best_pose_approach_quality",
    "cumulative_pose_approach_gain",
    "best_thumb_contact_quality",
    "best_other_finger_contact_quality",
    "object_contact_latched",
    "pose_gate_latched",
    "pose_gate_release_counter",
    "grasp_contact_steps",
    "best_grasp_contact_steps",
    "best_contact_ready_quality",
    "contact_ready_latched",
    "best_grasp_confirmation_quality",
    "grasp_stable_steps_count",
    "best_grasp_stable_steps",
    "physical_grasp_stable_latched",
    "grasp_stable_latched",
    "best_grasp_stable_quality",
    "cumulative_pose_reference_cost",
    "retention_loss_steps",
    "best_lift_quality",
    "phase",
    "prelift_latched",
    "target_active_latched",
    "target_blend",
    "target_record_initialized",
    "best_target_quality",
    "best_hand_quality",
    "cumulative_target_gain",
    "cumulative_hand_gain",
    "cumulative_target_cost",
    "cumulative_hand_cost",
    "success_hold_steps_count",
    "best_success_hold_steps",
    "best_success_hold_fraction",
)

# The update's inputs in the kernel's order: (name, dtype, trailing shape).
ADJUSTONTABLE_LIFECYCLE_INPUTS = (
    ("establishing_grasp", "bool", ()),
    ("pose_within_tolerance", "bool", ()),
    ("halted", "bool", ()),
    ("thumb_touching", "bool", ()),
    ("other_finger_touching", "bool", ()),
    ("far_from_reference", "bool", ()),
    ("contact_pose_quality", "float", ()),
    ("lift_pose_quality", "float", ()),
    ("lift_progress_quality", "float", ()),
    ("position_approach_quality", "float", ()),
    ("pose_approach_quality", "float", ()),
    ("pose_reference_cost", "float", ()),
    ("target_quality", "float", ()),
    ("target_cost", "float", ()),
    ("hand_quality", "float", ()),
    ("hand_cost", "float", ()),
    ("post_lift_clearance_cost", "float", ()),
    ("object_table_cost_rate", "float", ()),
    ("target_pose_eligible", "bool", ()),
    ("target_height_ready", "bool", ()),
    ("contact_required", "bool", ()),
    ("success_possession", "bool", ()),
)


class AdjustOnTableLifecycleKernel:
    def __init__(self, lifecycle) -> None:
        self.device = lifecycle.grasp_established.device
        self._lifecycle = lifecycle
        self._launch = CachedLaunch(_adjustontable_progress_update, self.device)
        self._constants = [
            int(lifecycle.pose_gate_release_steps),
            int(lifecycle.grasp_confirm_steps),
            int(lifecycle.touch_ready_steps),
            int(lifecycle.grasp_stable_steps),
            reciprocal_f32(float(lifecycle.touch_ready_steps)),
            reciprocal_f32(float(lifecycle.grasp_confirm_steps)),
            reciprocal_f32(float(lifecycle.grasp_stable_steps)),
            f32(lifecycle.pose_reference_contact_cost_rate),
            f32(lifecycle.pose_reference_grasp_cost_rate),
            f32(lifecycle.physics_dt),
            f32(lifecycle.target_contact_cost_rate),
            f32(lifecycle.target_pose_cost_rate),
            f32(lifecycle.hand_band_cost_rate),
            f32(lifecycle.post_lift_clearance_cost_rate),
            f32(1.0 - 1e-06),
        ]

    def applies(self, inputs: dict) -> bool:
        """Whether these inputs are the ones the kernel reads: the Python steps' inputs as float32 / bool tensors of
        the lifecycle's shape on its device, the same possession for establishing and retaining and a per-environment
        success-hold threshold. Anything else takes the Python steps (which also
        raise on invalid inputs)."""
        import torch

        lifecycle = self._lifecycle
        count = lifecycle.grasp_established.shape[0]
        if inputs["establishing_grasp"] is not inputs["retaining_object"]:
            return False
        # Validated but not read by the AdjustOnTable rules (the terminal pose rule replaces the quality hysteresis;
        # the prelift gate is the target height gate).
        terminal, prelift = inputs["terminal_pose_quality"], inputs["prelift_ready"]
        if terminal is not None and (tuple(terminal.shape) != (count,) or not terminal.dtype.is_floating_point):
            return False
        if prelift is not None and (tuple(prelift.shape) != (count,) or prelift.dtype != torch.bool):
            return False
        dtypes = {"bool": torch.bool, "float": torch.float32}
        for name, dtype, shape in ADJUSTONTABLE_LIFECYCLE_INPUTS:
            value = inputs[name]
            if (not isinstance(value, torch.Tensor) or value.dtype != dtypes[dtype] or value.device != self.device
                    or tuple(value.shape) != (count, *shape)):
                return False
        threshold = lifecycle.success_hold_steps_by_env
        return (isinstance(threshold, torch.Tensor) and threshold.dtype == torch.int64
                and threshold.device == self.device and tuple(threshold.shape) == (count,))

    def __call__(self, inputs: dict) -> None:
        lifecycle = self._lifecycle
        values = [inputs[name] for name, _, _ in ADJUSTONTABLE_LIFECYCLE_INPUTS]
        values.append(lifecycle.success_hold_steps_by_env)
        values += self._constants
        values += [getattr(lifecycle, name) for name in ADJUSTONTABLE_LIFECYCLE_STATE]
        self._launch(lifecycle.grasp_established.shape[0], values)


__all__ = ["ADJUSTONTABLE_LIFECYCLE_INPUTS", "ADJUSTONTABLE_LIFECYCLE_STATE", "AdjustOnTableLifecycleKernel"]
