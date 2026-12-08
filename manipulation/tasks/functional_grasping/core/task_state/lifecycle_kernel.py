"""Fused CUDA lifecycle update with the same arithmetic as the Python steps."""

from __future__ import annotations
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    f32,
    reciprocal_f32,
    clamp_t,
    clamp_min_t,
    maximum_t,
    unit_quality_t,
    nan_to_num_t,
    _wp,
    _stream,
)
import warp as wp
from manipulation.tasks.functional_grasping.core.kernels.warp_math import f32
from manipulation.tasks.functional_grasping.core.kernels.warp_math import reciprocal_f32
from manipulation.tasks.functional_grasping.core.kernels.warp_math import clamp_t
from manipulation.tasks.functional_grasping.core.kernels.warp_math import clamp_min_t
from manipulation.tasks.functional_grasping.core.kernels.warp_math import maximum_t
from manipulation.tasks.functional_grasping.core.kernels.warp_math import unit_quality_t
from manipulation.tasks.functional_grasping.core.kernels.warp_math import _wp
from manipulation.tasks.functional_grasping.core.kernels.warp_math import _stream

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _contact_progress_update(
    possession: wp.array(dtype=wp.bool),
    pose_within_tolerance_in: wp.array(dtype=wp.bool),
    halted: wp.array(dtype=wp.bool),
    thumb_in: wp.array(dtype=wp.bool),
    other_in: wp.array(dtype=wp.bool),
    far_from_reference: wp.array(dtype=wp.bool),
    contact_pose_quality_in: wp.array(dtype=float),
    lift_pose_quality_in: wp.array(dtype=float),
    terminal_pose_quality_in: wp.array(dtype=float),
    lift_progress_quality_in: wp.array(dtype=float),
    position_approach_quality_in: wp.array(dtype=float),
    pose_approach_quality_in: wp.array(dtype=float),
    pose_reference_cost_in: wp.array(dtype=float),
    terminal_keep: float,
    terminal_enter: float,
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
    contact_ready_steps_count: wp.array(dtype=wp.int64),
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
):
    n = wp.tid()
    retaining = possession[n]
    establishing = possession[n]
    running = not (drop_latched[n] or halted[n])
    thumb = thumb_in[n]
    other = other_in[n]
    both = thumb and other
    any_fingertip = thumb or other
    contact_quality = unit_quality_t(contact_pose_quality_in[n])
    lift_quality = unit_quality_t(lift_pose_quality_in[n])
    terminal_quality = unit_quality_t(terminal_pose_quality_in[n])
    lift_progress = unit_quality_t(lift_progress_quality_in[n])
    position_quality = unit_quality_t(position_approach_quality_in[n])
    pose_quality = unit_quality_t(pose_approach_quality_in[n])
    reference_cost = unit_quality_t(pose_reference_cost_in[n])
    thumb_touching[n] = thumb
    other_finger_touching[n] = other
    both_groups_touching[n] = both
    contact_pose_quality[n] = contact_quality
    lift_pose_quality[n] = lift_quality
    eligible = terminal_quality >= terminal_enter
    if terminal_pose_eligible[n]:
        eligible = terminal_quality >= terminal_keep
    if running:
        terminal_pose_eligible[n] = eligible
        pose_within_tolerance[n] = pose_within_tolerance_in[n]
        target_pose_eligible[n] = False
    current_lift_score[n] = lift_progress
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
        thumb_score = contact_quality
    best_thumb_contact_quality[n] = maximum_t(
        best_thumb_contact_quality[n], thumb_score
    )
    other_score = float(0.0)
    if running and other:
        other_score = contact_quality
    best_other_finger_contact_quality[n] = maximum_t(
        best_other_finger_contact_quality[n], other_score
    )
    contact_latched = object_contact_latched[n] or (running and any_fingertip)
    object_contact_latched[n] = contact_latched
    gate = pose_gate_latched[n] or (running and any_fingertip)
    releasing = (
        running
        and gate
        and (not established)
        and (not any_fingertip)
        and far_from_reference[n]
    )
    counter = wp.int64(0)
    if releasing:
        counter = pose_gate_release_counter[n] + wp.int64(1)
    release = releasing and counter >= pose_gate_release_steps
    if release:
        gate = False
        counter = wp.int64(0)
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
    ready_fraction = clamp_t(
        float(contact_steps) * inverse_contact_ready_steps, 0.0, 1.0
    )
    ready_score = float(0.0)
    if confirming:
        ready_score = ready_fraction * contact_quality
    best_contact_ready_quality[n] = maximum_t(
        best_contact_ready_quality[n], ready_score
    )
    if running:
        ready_count = wp.int64(0)
        if establishing:
            ready_count = contact_ready_steps_count[n] + wp.int64(1)
        contact_ready_steps_count[n] = ready_count
        contact_ready_latched[n] = ready_count >= touch_ready_steps
    newly_established = awaiting and contact_steps >= grasp_confirm_steps
    established = established or newly_established
    grasp_established[n] = established
    gate = gate or established
    if established:
        counter = wp.int64(0)
    pose_gate_latched[n] = gate
    pose_gate_release_counter[n] = counter
    confirmation_fraction = clamp_t(
        float(contact_steps) * inverse_grasp_confirm_steps, 0.0, 1.0
    )
    confirmation_score = float(0.0)
    if running and (confirming or (established and retaining)):
        confirmation_score = confirmation_fraction * contact_quality
    best_grasp_confirmation_quality[n] = maximum_t(
        best_grasp_confirmation_quality[n], confirmation_score
    )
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
    physical = physical_grasp_stable_latched[n] or (
        stable_retention and stable_steps >= grasp_stable_steps
    )
    physical_grasp_stable_latched[n] = physical
    if running and established and retaining and physical and terminal_pose_eligible[n]:
        grasp_stable_latched[n] = True
    stable_fraction = clamp_t(
        float(stable_steps) * inverse_grasp_stable_steps, 0.0, 1.0
    )
    stable_score = float(0.0)
    if stable_retention:
        stable_score = stable_fraction * lift_quality
    best_grasp_stable_quality[n] = maximum_t(best_grasp_stable_quality[n], stable_score)
    pose_cost = unit_quality_t(reference_cost)
    rate = float(0.0)
    if established:
        rate = grasp_cost_rate * pose_cost
    elif contact_latched:
        rate = contact_cost_rate * pose_cost
    charge = float(0.0)
    if running:
        charge = rate * physics_dt
    cumulative_pose_reference_cost[n] = cumulative_pose_reference_cost[n] + charge
    loss_steps = retention_loss_steps[n]
    if running:
        loss_steps = wp.int64(0)
        if established and (not retaining):
            loss_steps = retention_loss_steps[n] + wp.int64(1)
    retention_loss_steps[n] = loss_steps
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


TOUCH_LIFECYCLE_STATE = (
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
    "contact_ready_steps_count",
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
)


class TouchLifecycleKernel:
    def __init__(self, lifecycle) -> None:
        self.device = lifecycle.grasp_established.device
        self._lifecycle = lifecycle
        self._bind_state()
        self._constants = [
            f32(lifecycle.terminal_pose_quality_keep),
            f32(lifecycle.terminal_pose_quality_enter),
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
        ]

    def _bind_state(self) -> None:
        tensors = [getattr(self._lifecycle, name) for name in TOUCH_LIFECYCLE_STATE]
        self._pointers = [tensor.data_ptr() for tensor in tensors]
        self._state = [_wp(tensor) for tensor in tensors]

    def __call__(
        self,
        *,
        possession,
        pose_within_tolerance,
        halted,
        thumb_touching,
        other_finger_touching,
        far_from_reference,
        contact_pose_quality,
        lift_pose_quality,
        terminal_pose_quality,
        lift_progress_quality,
        position_approach_quality,
        pose_approach_quality,
        pose_reference_cost,
    ) -> None:
        if any(
            (
                getattr(self._lifecycle, name).data_ptr() != pointer
                for name, pointer in zip(TOUCH_LIFECYCLE_STATE, self._pointers)
            )
        ):
            self._bind_state()
        inputs = [
            possession,
            pose_within_tolerance,
            halted,
            thumb_touching,
            other_finger_touching,
            far_from_reference,
            contact_pose_quality,
            lift_pose_quality,
            terminal_pose_quality,
            lift_progress_quality,
            position_approach_quality,
            pose_approach_quality,
            pose_reference_cost,
        ]
        wp.launch(
            _contact_progress_update,
            dim=possession.shape[0],
            inputs=[_wp(value) for value in inputs] + self._constants + self._state,
            device=str(self.device),
            stream=_stream(self.device),
        )


__all__ = ["TOUCH_LIFECYCLE_STATE", "TouchLifecycleKernel"]
