from __future__ import annotations
from manipulation.tasks.functional_grasping.core.task_state.lifecycle import (
    TouchLifecycle,
    LifecycleStep,
)
import math
from collections.abc import Sequence
import torch
from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_REFERENCE_CONTACT_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_REFERENCE_GRASP_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TERMINAL_POSE_QUALITY_ENTER,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TERMINAL_POSE_QUALITY_KEEP,
)
from manipulation.tasks.functional_grasping.core.task_state.lifecycle import (
    staged_pose_reference_cost_rate,
)


class AdjustOnTableLifecycle(TouchLifecycle):
    USES_REFERENCE_POSE_REWARDS = False

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        grasp_confirm_steps: int,
        touch_ready_steps: int = 1,
        grasp_stable_steps: int = 1,
        drop_grace_steps: int = 1,
        pose_gate_release_steps: int = 1,
        physics_dt: float = 1.0,
        pose_reference_contact_cost_rate: float = POSE_REFERENCE_CONTACT_COST_RATE,
        pose_reference_grasp_cost_rate: float = POSE_REFERENCE_GRASP_COST_RATE,
        terminal_pose_quality_enter: float = TERMINAL_POSE_QUALITY_ENTER,
        terminal_pose_quality_keep: float = TERMINAL_POSE_QUALITY_KEEP,
        success_hold_steps: int = 1,
        target_contact_cost_rate: float = 0.0,
        target_pose_cost_rate: float = 0.1,
        hand_band_cost_rate: float = 0.05,
        post_lift_clearance_cost_rate: float = 1.0,
        prelift_hold_steps: int = 1,
    ) -> None:
        super().__init__(
            num_envs=num_envs,
            device=device,
            grasp_confirm_steps=grasp_confirm_steps,
            touch_ready_steps=touch_ready_steps,
            grasp_stable_steps=grasp_stable_steps,
            pose_gate_release_steps=pose_gate_release_steps,
            physics_dt=physics_dt,
            pose_reference_contact_cost_rate=pose_reference_contact_cost_rate,
            pose_reference_grasp_cost_rate=pose_reference_grasp_cost_rate,
            terminal_pose_quality_enter=terminal_pose_quality_enter,
            terminal_pose_quality_keep=terminal_pose_quality_keep,
        )
        if drop_grace_steps <= 0:
            raise ValueError("drop_grace_steps must be positive.")
        if success_hold_steps <= 0:
            raise ValueError("success_hold_steps must be positive.")
        if prelift_hold_steps <= 0:
            raise ValueError("prelift_hold_steps must be positive.")
        if (
            not math.isfinite(target_contact_cost_rate)
            or not math.isfinite(target_pose_cost_rate)
            or (not math.isfinite(post_lift_clearance_cost_rate))
            or (not math.isfinite(hand_band_cost_rate))
            or (target_contact_cost_rate < 0.0)
            or (target_pose_cost_rate < 0.0)
            or (post_lift_clearance_cost_rate < 0.0)
            or (hand_band_cost_rate < 0.0)
        ):
            raise ValueError("Target cost rates must be finite and non-negative.")
        self.drop_grace_steps = drop_grace_steps
        self.success_hold_steps = success_hold_steps
        self.success_hold_steps_by_env = None
        self.prelift_hold_steps = prelift_hold_steps
        self.target_contact_cost_rate = float(target_contact_cost_rate)
        self.target_pose_cost_rate = float(target_pose_cost_rate)
        self.hand_band_cost_rate = float(hand_band_cost_rate)
        self.post_lift_clearance_cost_rate = float(post_lift_clearance_cost_rate)
        self.hold_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.best_hold_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.best_hold_reward_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.lift_target_reached_latched = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.target_record_initialized = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.best_target_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.cumulative_target_gain = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.cumulative_target_cost = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_hand_quality = torch.zeros_like(self.best_target_quality)
        self.cumulative_hand_gain = torch.zeros_like(self.best_target_quality)
        self.cumulative_hand_cost = torch.zeros_like(self.best_target_quality)
        self.success_hold_steps_count = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.best_success_hold_steps = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.best_success_hold_fraction = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.prelift_steps_count = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.best_prelift_hold_fraction = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.target_active_latched = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.target_blend = torch.zeros(num_envs, dtype=torch.float32, device=device)

    def reset(
        self, env_ids: Sequence[int] | torch.Tensor | slice | None = None
    ) -> None:
        super().reset(env_ids)
        ids = row_index(env_ids)
        fill_rows(self.hold_steps, ids, 0)
        fill_rows(self.best_hold_steps, ids, 0)
        fill_rows(self.best_hold_reward_quality, ids, 0.0)
        fill_rows(self.lift_target_reached_latched, ids, False)
        fill_rows(self.target_record_initialized, ids, False)
        fill_rows(self.best_target_quality, ids, 0.0)
        fill_rows(self.cumulative_target_gain, ids, 0.0)
        fill_rows(self.cumulative_target_cost, ids, 0.0)
        fill_rows(self.best_hand_quality, ids, 0.0)
        fill_rows(self.cumulative_hand_gain, ids, 0.0)
        fill_rows(self.cumulative_hand_cost, ids, 0.0)
        fill_rows(self.success_hold_steps_count, ids, 0)
        fill_rows(self.best_success_hold_steps, ids, 0)
        fill_rows(self.best_success_hold_fraction, ids, 0.0)
        fill_rows(self.prelift_steps_count, ids, 0)
        fill_rows(self.best_prelift_hold_fraction, ids, 0.0)
        fill_rows(self.target_active_latched, ids, False)
        fill_rows(self.target_blend, ids, float(False))

    def enable_kernel(self) -> bool:
        self._kernel = None
        if type(self) is not AdjustOnTableLifecycle or self.grasp_established.device.type != "cuda":
            return False
        from manipulation.tasks.functional_grasping.stages.adjustontable.lifecycle_kernel import (
            AdjustOnTableLifecycleKernel,
        )

        self._kernel = AdjustOnTableLifecycleKernel(self)
        return True

    def _advance(self, inputs: dict) -> None:
        if self._kernel is not None and self._kernel.applies(inputs):
            # The fused update (stages/adjustontable/lifecycle_kernel.py) is the Python steps below.
            self._kernel(inputs)
            return
        s = self._prepare(inputs)
        self._record_inputs(s)
        self._approach_records(s)
        self._confirmation(s)
        self._stability(s)
        self._target_progress(s)
        self._stable_record(s)
        self._pose_reference_cost(s)
        self._retention_and_drop(s)
        self._lift_record_and_phase(s)

    @property
    def success_hold_threshold(self):
        if self.success_hold_steps_by_env is not None:
            return self.success_hold_steps_by_env
        return self.success_hold_steps

    def update(
        self,
        establishing_grasp: torch.Tensor,
        retaining_object: torch.Tensor,
        pose_within_tolerance: torch.Tensor,
        halted: torch.Tensor | None = None,
        thumb_touching: torch.Tensor | None = None,
        other_finger_touching: torch.Tensor | None = None,
        far_from_reference: torch.Tensor | None = None,
        contact_pose_quality: torch.Tensor | None = None,
        lift_pose_quality: torch.Tensor | None = None,
        terminal_pose_quality: torch.Tensor | None = None,
        lift_progress_quality: torch.Tensor | None = None,
        position_approach_quality: torch.Tensor | None = None,
        pose_approach_quality: torch.Tensor | None = None,
        pose_reference_cost: torch.Tensor | None = None,
        target_quality: torch.Tensor | None = None,
        target_cost: torch.Tensor | None = None,
        hand_quality: torch.Tensor | None = None,
        hand_cost: torch.Tensor | None = None,
        post_lift_clearance_cost: torch.Tensor | None = None,
        target_pose_eligible: torch.Tensor | None = None,
        target_height_ready: torch.Tensor | None = None,
        prelift_ready: torch.Tensor | None = None,
        object_table_cost_rate: torch.Tensor | None = None,
        contact_required: torch.Tensor | None = None,
        success_possession: torch.Tensor | None = None,
    ) -> None:
        self._advance(
            dict(
                establishing_grasp=establishing_grasp,
                retaining_object=retaining_object,
                pose_within_tolerance=pose_within_tolerance,
                halted=halted,
                thumb_touching=thumb_touching,
                other_finger_touching=other_finger_touching,
                far_from_reference=far_from_reference,
                contact_pose_quality=contact_pose_quality,
                lift_pose_quality=lift_pose_quality,
                terminal_pose_quality=terminal_pose_quality,
                lift_progress_quality=lift_progress_quality,
                position_approach_quality=position_approach_quality,
                pose_approach_quality=pose_approach_quality,
                pose_reference_cost=pose_reference_cost,
                target_quality=target_quality,
                target_cost=target_cost,
                hand_quality=hand_quality,
                hand_cost=hand_cost,
                post_lift_clearance_cost=post_lift_clearance_cost,
                target_pose_eligible=target_pose_eligible,
                target_height_ready=target_height_ready,
                prelift_ready=prelift_ready,
                object_table_cost_rate=object_table_cost_rate,
                contact_required=contact_required,
                success_possession=success_possession,
            )
        )

    def _prepare(self, inputs):
        s = super()._prepare(inputs)
        expected_shape = s.expected_shape
        pose_within_tolerance = inputs["pose_within_tolerance"]
        target_quality = inputs["target_quality"]
        target_cost = inputs["target_cost"]
        hand_quality = inputs["hand_quality"]
        hand_cost = inputs["hand_cost"]
        post_lift_clearance_cost = inputs["post_lift_clearance_cost"]
        target_pose_eligible = inputs["target_pose_eligible"]
        target_height_ready = inputs["target_height_ready"]
        prelift_ready = inputs["prelift_ready"]
        object_table_cost_rate = inputs["object_table_cost_rate"]
        if (
            target_quality is None
            or target_cost is None
            or post_lift_clearance_cost is None
            or (target_pose_eligible is None)
            or (target_height_ready is None)
        ):
            raise ValueError(
                "AdjustOnTable lifecycle requires target quality, cost, pose eligibility and clearance cost."
            )
        # No table-clear gate (the user 11-26: the success hold and the records do not judge the hand side's table
        # contact; until then table_clear = the hand side off the table gated both).
        optional_conditions = {
            "target_pose_eligible": target_pose_eligible,
            "target_height_ready": target_height_ready,
            "prelift_ready": target_height_ready
            if prelift_ready is None
            else prelift_ready,
        }
        optional_conditions = {
            name: torch.zeros_like(self.grasp_established) if value is None else value
            for name, value in optional_conditions.items()
        }
        for name, value in optional_conditions.items():
            if value.shape != expected_shape or value.dtype != torch.bool:
                raise ValueError(
                    f"{name} must be a bool tensor with shape {tuple(expected_shape)}, got shape {tuple(value.shape)} and dtype {value.dtype}."
                )
        s.optional_conditions.update(optional_conditions)
        float_conditions = {
            "target_quality": target_quality,
            "target_cost": target_cost,
            "hand_quality": hand_quality,
            "hand_cost": hand_cost,
            "post_lift_clearance_cost": post_lift_clearance_cost,
            "object_table_cost_rate": object_table_cost_rate,
        }
        float_conditions = {
            name: torch.ones_like(self.contact_pose_quality)
            if value is None and name in ("contact_pose_quality", "lift_pose_quality")
            else pose_within_tolerance.to(self.contact_pose_quality.dtype)
            if value is None and name == "terminal_pose_quality"
            else torch.zeros_like(self.contact_pose_quality)
            if value is None
            else value
            for name, value in float_conditions.items()
        }
        for name, value in float_conditions.items():
            if value.shape != expected_shape or not value.dtype.is_floating_point:
                raise ValueError(
                    f"{name} must be a floating tensor with shape {tuple(expected_shape)}, got shape {tuple(value.shape)} and dtype {value.dtype}."
                )
        s.float_conditions.update(float_conditions)
        s.contact_record_quality = torch.ones_like(s.contact_quality)
        s.lift_record_quality = torch.ones_like(s.lift_quality)
        s.target_quality = torch.clamp(
            torch.nan_to_num(
                s.float_conditions["target_quality"], nan=0.0, posinf=1.0, neginf=0.0
            ),
            0.0,
            1.0,
        ).to(dtype=self.best_target_quality.dtype)
        s.pose_cost = (
            torch.clamp_min(
                torch.nan_to_num(
                    s.float_conditions["target_cost"], nan=1.0, posinf=1.0, neginf=1.0
                ),
                0.0,
            )
            .clamp_max(1.0)
            .to(dtype=self.cumulative_target_cost.dtype)
        )
        s.hand_quality = torch.nan_to_num(
            s.float_conditions["hand_quality"], nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        s.hand_cost = torch.nan_to_num(
            s.float_conditions["hand_cost"], nan=1.0, posinf=1.0, neginf=1.0
        ).clamp(0.0, 1.0)
        s.post_lift_clearance_cost = torch.clamp(
            torch.nan_to_num(
                s.float_conditions["post_lift_clearance_cost"],
                nan=1.0,
                posinf=1.0,
                neginf=1.0,
            ),
            0.0,
            1.0,
        ).to(dtype=self.cumulative_target_cost.dtype)
        s.target_pose_eligible = s.optional_conditions["target_pose_eligible"]
        s.contact_required = inputs["contact_required"]
        s.success_possession = inputs["success_possession"]
        return s

    def _terminal_pose_rule(self, s, hysteresis_pose_eligible):
        return (
            s.target_pose_eligible
            & self.target_active_latched
            & (self.target_blend >= 1.0 - 1e-06)
            & s.optional_conditions["target_height_ready"]
        )

    def _contact_ready_rule(self, s):
        self.contact_ready_latched |= s.confirming & (
            self.grasp_contact_steps >= self.touch_ready_steps
        )

    def _target_progress(self, s):
        s.height_ready = s.optional_conditions["target_height_ready"]
        self.prelift_latched |= s.running
        self.target_active_latched |= s.running
        self.target_blend.copy_(torch.where(s.running, torch.ones_like(self.target_blend), self.target_blend))
        s.target_record_active = (
            s.running & self.prelift_latched
        )
        s.initialize_target_record = (
            s.target_record_active & ~self.target_record_initialized
        )
        self.best_target_quality.copy_(
            torch.where(
                s.initialize_target_record, s.target_quality, self.best_target_quality
            )
        )
        self.best_hand_quality.copy_(
            torch.where(
                s.initialize_target_record, s.hand_quality, self.best_hand_quality
            )
        )
        self.target_record_initialized |= s.initialize_target_record
        s.pose_gain_active = (
            s.target_record_active
            & s.retaining_object
            & s.height_ready
            & ~s.initialize_target_record
        )
        s.pose_gain = torch.where(
            s.pose_gain_active,
            torch.clamp_min(s.target_quality - self.best_target_quality, 0.0),
            torch.zeros_like(s.target_quality),
        )
        s.hand_gain = torch.where(
            s.pose_gain_active,
            torch.clamp_min(s.hand_quality - self.best_hand_quality, 0.0),
            torch.zeros_like(s.hand_quality),
        )
        self.cumulative_target_gain += s.pose_gain
        self.cumulative_hand_gain += s.hand_gain
        self.best_target_quality.copy_(
            torch.where(
                s.target_record_active,
                torch.maximum(self.best_target_quality, s.target_quality),
                self.best_target_quality,
            )
        )
        self.best_hand_quality.copy_(
            torch.where(
                s.target_record_active,
                torch.maximum(self.best_hand_quality, s.hand_quality),
                self.best_hand_quality,
            )
        )
        s.pose_cost_rate = (
            staged_pose_reference_cost_rate(
                self.target_blend > 0.0,
                self.grasp_established,
                s.pose_cost,
                contact_cost_rate=self.target_contact_cost_rate,
                grasp_cost_rate=self.target_pose_cost_rate,
            )
            * self.target_blend
        )
        s.post_lift_clearance_cost_rate = torch.where(
            self.target_active_latched,
            s.post_lift_clearance_cost * self.post_lift_clearance_cost_rate,
            torch.zeros_like(s.post_lift_clearance_cost),
        )
        s.object_table_cost_rate = torch.where(
            self.target_active_latched,
            torch.nan_to_num(
                s.float_conditions["object_table_cost_rate"],
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp_min(0.0),
            torch.zeros_like(s.post_lift_clearance_cost),
        )
        s.pose_cost_rate = (
            s.pose_cost_rate
            + s.post_lift_clearance_cost_rate
            + s.object_table_cost_rate
        )
        self.cumulative_target_cost += torch.where(
            s.running,
            s.pose_cost_rate * self.physics_dt,
            torch.zeros_like(s.pose_cost_rate),
        )
        self.cumulative_hand_cost += torch.where(
            s.running,
            s.hand_cost
            * self.hand_band_cost_rate
            * self.target_blend
            * self.physics_dt,
            torch.zeros_like(s.hand_cost),
        )
        s.full_target_active = self.target_active_latched & (
            self.target_blend >= 1.0 - 1e-06
        )
        s.final_pose_eligible = (
            s.target_pose_eligible & s.full_target_active & s.height_ready
        )
        self.terminal_pose_eligible.copy_(
            torch.where(s.running, s.final_pose_eligible, self.terminal_pose_eligible)
        )
        s.success_hold_candidate = s.running & s.final_pose_eligible
        if s.contact_required is None:
            raise ValueError("AdjustOnTable requires the episode contact-stage mask")
        if s.success_possession is None:
            raise ValueError("AdjustOnTable requires the success gate's possession (task_state reference possession)")
        # The contact-required success hold takes the success gate's possession (reference fingers, gates v2); the
        # rest of the lifecycle keeps retaining_object (physical S2).
        s.success_hold_candidate = torch.where(s.contact_required, s.success_hold_candidate & s.success_possession,
                                               s.success_hold_candidate)
        self.success_hold_steps_count.copy_(
            torch.where(
                s.success_hold_candidate,
                self.success_hold_steps_count + 1,
                torch.where(
                    s.running,
                    torch.zeros_like(self.success_hold_steps_count),
                    self.success_hold_steps_count,
                ),
            )
        )
        self.best_success_hold_steps.copy_(
            torch.maximum(
                self.best_success_hold_steps,
                torch.clamp(
                    self.success_hold_steps_count, max=self.success_hold_threshold
                ),
            )
        )
        self.best_success_hold_fraction.copy_(
            torch.clamp(
                self.best_success_hold_steps.to(dtype=s.target_quality.dtype)
                / self.success_hold_threshold,
                max=1.0,
            )
        )
        self.grasp_stable_latched |= s.success_hold_candidate & (
            self.success_hold_steps_count >= self.success_hold_threshold
        )

    def _pose_reference_rate(self, s):
        return super()._pose_reference_rate(s) * ~self.prelift_latched

    def _drop(self, s):
        # Releasing and regrasping on the table is legal. Workspace/safety terms terminate separately.
        return torch.zeros_like(s.running)


__all__ = ["AdjustOnTableLifecycle"]
