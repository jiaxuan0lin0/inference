"""Physics-tick lifecycle shared by the task stages."""

from __future__ import annotations
from types import SimpleNamespace
from typing import ClassVar
from collections.abc import Sequence
from enum import IntEnum
from types import SimpleNamespace
import torch
from manipulation.tensor_rows import row_index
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

LifecycleStep = SimpleNamespace


class LifecyclePhase(IntEnum):
    APPROACH = 0
    TOUCH = 1
    LIFT = 2


def staged_pose_reference_cost_rate(
    object_contact_latched: torch.Tensor,
    grasp_established: torch.Tensor,
    reference_pose_cost: torch.Tensor,
    *,
    contact_cost_rate: float,
    grasp_cost_rate: float,
) -> torch.Tensor:
    expected_shape = object_contact_latched.shape
    tensors = {
        "grasp_established": grasp_established,
        "reference_pose_cost": reference_pose_cost,
    }
    if object_contact_latched.dtype != torch.bool:
        raise ValueError("object_contact_latched must be boolean.")
    if grasp_established.dtype != torch.bool:
        raise ValueError("grasp_established must be boolean.")
    for name, value in tensors.items():
        if value.shape != expected_shape:
            raise ValueError(f"{name} must have shape {tuple(expected_shape)}.")
    if contact_cost_rate < 0.0 or grasp_cost_rate < 0.0:
        raise ValueError("Reference-pose cost rates must be non-negative.")
    if not reference_pose_cost.dtype.is_floating_point:
        raise ValueError("Reference-pose cost must use a floating dtype.")
    pose_cost = torch.clamp(
        torch.nan_to_num(reference_pose_cost, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
    )
    return torch.where(
        grasp_established,
        grasp_cost_rate * pose_cost,
        torch.where(
            object_contact_latched,
            contact_cost_rate * pose_cost,
            torch.zeros_like(pose_cost),
        ),
    )


class TouchLifecycle:
    _kernel = None
    # The reset's row fills in one launch (core/kernels/row_fills.py), built on first use.
    _fixed_row_fills = None
    USES_REFERENCE_POSE_REWARDS: ClassVar[bool] = True

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        grasp_confirm_steps: int,
        touch_ready_steps: int = 1,
        grasp_stable_steps: int = 1,
        pose_gate_release_steps: int = 1,
        physics_dt: float = 1.0,
        pose_reference_contact_cost_rate: float = POSE_REFERENCE_CONTACT_COST_RATE,
        pose_reference_grasp_cost_rate: float = POSE_REFERENCE_GRASP_COST_RATE,
        terminal_pose_quality_enter: float = TERMINAL_POSE_QUALITY_ENTER,
        terminal_pose_quality_keep: float = TERMINAL_POSE_QUALITY_KEEP,
    ) -> None:
        if touch_ready_steps <= 0:
            raise ValueError("touch_ready_steps must be positive.")
        if grasp_confirm_steps <= 0:
            raise ValueError("grasp_confirm_steps must be positive.")
        if grasp_stable_steps <= 0:
            raise ValueError("grasp_stable_steps must be positive.")
        if pose_gate_release_steps <= 0:
            raise ValueError("pose_gate_release_steps must be positive.")
        if physics_dt <= 0.0:
            raise ValueError("physics_dt must be positive.")
        if (
            pose_reference_contact_cost_rate < 0.0
            or pose_reference_grasp_cost_rate < 0.0
        ):
            raise ValueError("Reference-pose cost rates must be non-negative.")
        if not 0.0 <= terminal_pose_quality_keep <= terminal_pose_quality_enter <= 1.0:
            raise ValueError(
                "Terminal pose-quality thresholds must satisfy 0 <= keep <= enter <= 1."
            )
        self.touch_ready_steps = touch_ready_steps
        self.grasp_confirm_steps = grasp_confirm_steps
        self.grasp_stable_steps = grasp_stable_steps
        self.pose_gate_release_steps = pose_gate_release_steps
        self.physics_dt = float(physics_dt)
        self.pose_reference_contact_cost_rate = float(pose_reference_contact_cost_rate)
        self.pose_reference_grasp_cost_rate = float(pose_reference_grasp_cost_rate)
        self.terminal_pose_quality_enter = float(terminal_pose_quality_enter)
        self.terminal_pose_quality_keep = float(terminal_pose_quality_keep)
        self.grasp_contact_steps = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.best_grasp_contact_steps = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.grasp_stable_steps_count = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.best_grasp_stable_steps = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.retention_loss_steps = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.grasp_established = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.contact_ready_latched = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.contact_ready_steps_count = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.physical_grasp_stable_latched = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.grasp_stable_latched = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.pose_gate_latched = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.object_contact_latched = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.pose_gate_release_counter = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.phase = torch.full(
            (num_envs,), int(LifecyclePhase.APPROACH), dtype=torch.long, device=device
        )
        self.thumb_touching = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.other_finger_touching = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.both_groups_touching = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.contact_pose_quality = torch.ones(
            num_envs, dtype=torch.float32, device=device
        )
        self.lift_pose_quality = torch.ones(
            num_envs, dtype=torch.float32, device=device
        )
        self.pose_within_tolerance = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.terminal_pose_eligible = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.current_lift_score = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_thumb_contact_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_other_finger_contact_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_grasp_confirmation_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_contact_ready_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_grasp_stable_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_lift_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_position_approach_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.best_pose_approach_quality = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.cumulative_pose_approach_gain = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.cumulative_pose_reference_cost = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.approach_record_initialized = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.target_pose_eligible = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.prelift_latched = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.drop_latched = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset (a subclass extends the list)."""
        return [
            (self.grasp_contact_steps, 0), (self.best_grasp_contact_steps, 0), (self.grasp_stable_steps_count, 0),
            (self.best_grasp_stable_steps, 0), (self.retention_loss_steps, 0), (self.grasp_established, False),
            (self.contact_ready_latched, False), (self.contact_ready_steps_count, 0),
            (self.physical_grasp_stable_latched, False), (self.grasp_stable_latched, False),
            (self.pose_gate_latched, False), (self.object_contact_latched, False),
            (self.pose_gate_release_counter, 0), (self.phase, int(LifecyclePhase.APPROACH)),
            (self.thumb_touching, False), (self.other_finger_touching, False), (self.both_groups_touching, False),
            (self.contact_pose_quality, 1.0), (self.lift_pose_quality, 1.0), (self.pose_within_tolerance, False),
            (self.terminal_pose_eligible, False), (self.current_lift_score, 0.0),
            (self.best_thumb_contact_quality, 0.0), (self.best_other_finger_contact_quality, 0.0),
            (self.best_grasp_confirmation_quality, 0.0), (self.best_contact_ready_quality, 0.0),
            (self.best_grasp_stable_quality, 0.0), (self.best_lift_quality, 0.0),
            (self.best_position_approach_quality, 0.0), (self.best_pose_approach_quality, 0.0),
            (self.cumulative_pose_approach_gain, 0.0), (self.cumulative_pose_reference_cost, 0.0),
            (self.approach_record_initialized, False), (self.target_pose_eligible, False),
            (self.prelift_latched, False), (self.drop_latched, False),
        ]

    def reset(
        self, env_ids: Sequence[int] | torch.Tensor | slice | None = None
    ) -> None:
        """The reset's row fills (reset_rows) in one launch."""
        fills = self._fixed_row_fills
        if fills is None:
            from manipulation.tasks.functional_grasping.core.kernels.row_fills import RowFills

            fills = self._fixed_row_fills = RowFills(self.grasp_established.device)
        fills(row_index(env_ids), self.reset_rows())

    def enable_kernel(self) -> bool:
        self._kernel = None
        if (
            type(self) is not TouchLifecycle
            or self.grasp_established.device.type != "cuda"
        ):
            return False
        from manipulation.tasks.functional_grasping.core.task_state.lifecycle_kernel import (
            TouchLifecycleKernel,
        )

        self._kernel = TouchLifecycleKernel(self)
        return True

    def initialize_approach_records(
        self, position_quality: torch.Tensor, pose_quality: torch.Tensor
    ) -> None:
        expected_shape = self.approach_record_initialized.shape
        for name, value in (
            ("position_quality", position_quality),
            ("pose_quality", pose_quality),
        ):
            if value.shape != expected_shape or not value.dtype.is_floating_point:
                raise ValueError(
                    f"{name} must be a floating tensor with shape {tuple(expected_shape)}."
                )
        pending = ~self.approach_record_initialized
        finite_position = torch.clamp(
            torch.nan_to_num(position_quality, nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        ).to(dtype=self.best_position_approach_quality.dtype)
        finite_pose = torch.clamp(
            torch.nan_to_num(pose_quality, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
        ).to(dtype=self.best_pose_approach_quality.dtype)
        self.best_position_approach_quality.copy_(
            torch.where(pending, finite_position, self.best_position_approach_quality)
        )
        self.best_pose_approach_quality.copy_(
            torch.where(pending, finite_pose, self.best_pose_approach_quality)
        )
        self.approach_record_initialized |= pending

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
            )
        )

    def _advance(self, inputs: dict) -> None:
        if self._kernel is not None and self._kernel_applies(inputs):
            self._kernel(
                possession=inputs["establishing_grasp"],
                **{
                    name: inputs[name]
                    for name in (
                        "pose_within_tolerance",
                        "halted",
                        "thumb_touching",
                        "other_finger_touching",
                        "far_from_reference",
                        "contact_pose_quality",
                        "lift_pose_quality",
                        "terminal_pose_quality",
                        "lift_progress_quality",
                        "position_approach_quality",
                        "pose_approach_quality",
                        "pose_reference_cost",
                    )
                },
            )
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

    def _kernel_applies(self, inputs: dict) -> bool:
        return (
            inputs["establishing_grasp"] is inputs["retaining_object"]
            and all(
                (
                    inputs[name] is not None and inputs[name].dtype == torch.float32
                    for name in (
                        "contact_pose_quality",
                        "lift_pose_quality",
                        "terminal_pose_quality",
                        "lift_progress_quality",
                        "position_approach_quality",
                        "pose_approach_quality",
                        "pose_reference_cost",
                    )
                )
            )
            and all(
                (
                    inputs[name] is not None and inputs[name].dtype == torch.bool
                    for name in (
                        "establishing_grasp",
                        "pose_within_tolerance",
                        "halted",
                        "thumb_touching",
                        "other_finger_touching",
                        "far_from_reference",
                    )
                )
            )
        )

    def _prepare(self, inputs: dict) -> LifecycleStep:
        establishing_grasp = inputs["establishing_grasp"]
        retaining_object = inputs["retaining_object"]
        pose_within_tolerance = inputs["pose_within_tolerance"]
        halted = inputs["halted"]
        thumb_touching = inputs["thumb_touching"]
        other_finger_touching = inputs["other_finger_touching"]
        far_from_reference = inputs["far_from_reference"]
        contact_pose_quality = inputs["contact_pose_quality"]
        lift_pose_quality = inputs["lift_pose_quality"]
        terminal_pose_quality = inputs["terminal_pose_quality"]
        lift_progress_quality = inputs["lift_progress_quality"]
        position_approach_quality = inputs["position_approach_quality"]
        pose_approach_quality = inputs["pose_approach_quality"]
        pose_reference_cost = inputs["pose_reference_cost"]
        expected_shape = self.grasp_established.shape
        optional_conditions = {
            "halted": halted,
            "thumb_touching": thumb_touching,
            "other_finger_touching": other_finger_touching,
            "far_from_reference": far_from_reference,
        }
        optional_conditions = {
            name: torch.zeros_like(self.grasp_established) if value is None else value
            for name, value in optional_conditions.items()
        }
        for name, value in (
            ("establishing_grasp", establishing_grasp),
            ("retaining_object", retaining_object),
            ("pose_within_tolerance", pose_within_tolerance),
            *optional_conditions.items(),
        ):
            if value.shape != expected_shape or value.dtype != torch.bool:
                raise ValueError(
                    f"{name} must be a bool tensor with shape {tuple(expected_shape)}, got shape {tuple(value.shape)} and dtype {value.dtype}."
                )
        float_conditions = {
            "contact_pose_quality": contact_pose_quality,
            "lift_pose_quality": lift_pose_quality,
            "terminal_pose_quality": terminal_pose_quality,
            "lift_progress_quality": lift_progress_quality,
            "position_approach_quality": position_approach_quality,
            "pose_approach_quality": pose_approach_quality,
            "pose_reference_cost": pose_reference_cost,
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
        running = ~(self.drop_latched | optional_conditions["halted"])
        thumb_touching = optional_conditions["thumb_touching"]
        other_finger_touching = optional_conditions["other_finger_touching"]
        both_groups_touching = thumb_touching & other_finger_touching
        any_fingertip_touching = thumb_touching | other_finger_touching
        contact_quality = torch.clamp(
            torch.nan_to_num(
                float_conditions["contact_pose_quality"],
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            min=0.0,
            max=1.0,
        ).to(dtype=self.contact_pose_quality.dtype)
        lift_quality = torch.clamp(
            torch.nan_to_num(
                float_conditions["lift_pose_quality"], nan=0.0, posinf=1.0, neginf=0.0
            ),
            min=0.0,
            max=1.0,
        ).to(dtype=self.lift_pose_quality.dtype)
        contact_record_quality = contact_quality
        lift_record_quality = lift_quality
        terminal_quality = torch.clamp(
            torch.nan_to_num(
                float_conditions["terminal_pose_quality"],
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            min=0.0,
            max=1.0,
        ).to(dtype=self.contact_pose_quality.dtype)
        lift_progress_quality = torch.clamp(
            torch.nan_to_num(
                float_conditions["lift_progress_quality"],
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            min=0.0,
            max=1.0,
        ).to(dtype=self.best_lift_quality.dtype)
        position_quality = torch.clamp(
            torch.nan_to_num(
                float_conditions["position_approach_quality"],
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            min=0.0,
            max=1.0,
        ).to(dtype=self.best_position_approach_quality.dtype)
        pose_quality = torch.clamp(
            torch.nan_to_num(
                float_conditions["pose_approach_quality"],
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            min=0.0,
            max=1.0,
        ).to(dtype=self.best_pose_approach_quality.dtype)
        reference_cost = torch.clamp(
            torch.nan_to_num(
                float_conditions["pose_reference_cost"], nan=0.0, posinf=1.0, neginf=0.0
            ),
            0.0,
            1.0,
        ).to(dtype=self.cumulative_pose_reference_cost.dtype)
        target_pose_eligible = torch.zeros_like(self.grasp_established)
        return LifecycleStep(
            any_fingertip_touching=any_fingertip_touching,
            both_groups_touching=both_groups_touching,
            contact_pose_quality=contact_pose_quality,
            contact_quality=contact_quality,
            contact_record_quality=contact_record_quality,
            establishing_grasp=establishing_grasp,
            expected_shape=expected_shape,
            far_from_reference=far_from_reference,
            float_conditions=float_conditions,
            halted=halted,
            lift_pose_quality=lift_pose_quality,
            lift_progress_quality=lift_progress_quality,
            lift_quality=lift_quality,
            lift_record_quality=lift_record_quality,
            optional_conditions=optional_conditions,
            other_finger_touching=other_finger_touching,
            pose_approach_quality=pose_approach_quality,
            pose_quality=pose_quality,
            pose_reference_cost=pose_reference_cost,
            pose_within_tolerance=pose_within_tolerance,
            position_approach_quality=position_approach_quality,
            position_quality=position_quality,
            reference_cost=reference_cost,
            retaining_object=retaining_object,
            running=running,
            target_pose_eligible=target_pose_eligible,
            terminal_pose_quality=terminal_pose_quality,
            terminal_quality=terminal_quality,
            thumb_touching=thumb_touching,
        )

    def _record_inputs(self, s: LifecycleStep) -> None:
        self.thumb_touching.copy_(s.thumb_touching)
        self.other_finger_touching.copy_(s.other_finger_touching)
        self.both_groups_touching.copy_(s.both_groups_touching)
        self.contact_pose_quality.copy_(s.contact_quality)
        self.lift_pose_quality.copy_(s.lift_quality)
        s.hysteresis_pose_eligible = torch.where(
            self.terminal_pose_eligible,
            s.terminal_quality >= self.terminal_pose_quality_keep,
            s.terminal_quality >= self.terminal_pose_quality_enter,
        )
        s.terminal_pose_eligible = self._terminal_pose_rule(
            s, s.hysteresis_pose_eligible
        )
        self.terminal_pose_eligible.copy_(
            torch.where(
                s.running, s.terminal_pose_eligible, self.terminal_pose_eligible
            )
        )
        self.pose_within_tolerance.copy_(
            torch.where(s.running, s.pose_within_tolerance, self.pose_within_tolerance)
        )
        self.target_pose_eligible.copy_(
            torch.where(s.running, s.target_pose_eligible, self.target_pose_eligible)
        )
        self.current_lift_score.copy_(s.lift_progress_quality)

    def _terminal_pose_rule(
        self, s: LifecycleStep, hysteresis: torch.Tensor
    ) -> torch.Tensor:
        return hysteresis

    def _approach_records(self, s: LifecycleStep) -> None:
        s.approach_running = s.running & ~self.grasp_established
        s.initialize_record = s.approach_running & ~self.approach_record_initialized
        self.best_position_approach_quality.copy_(
            torch.where(
                s.initialize_record,
                s.position_quality,
                self.best_position_approach_quality,
            )
        )
        self.best_pose_approach_quality.copy_(
            torch.where(
                s.initialize_record, s.pose_quality, self.best_pose_approach_quality
            )
        )
        self.approach_record_initialized |= s.initialize_record
        s.pose_gain = torch.where(
            s.approach_running & ~s.initialize_record,
            torch.clamp_min(s.pose_quality - self.best_pose_approach_quality, 0.0),
            torch.zeros_like(s.pose_quality),
        )
        self.cumulative_pose_approach_gain += s.pose_gain
        self.best_position_approach_quality.copy_(
            torch.where(
                s.approach_running,
                torch.maximum(self.best_position_approach_quality, s.position_quality),
                self.best_position_approach_quality,
            )
        )
        self.best_pose_approach_quality.copy_(
            torch.where(
                s.approach_running,
                torch.maximum(self.best_pose_approach_quality, s.pose_quality),
                self.best_pose_approach_quality,
            )
        )
        self.best_thumb_contact_quality.copy_(
            torch.maximum(
                self.best_thumb_contact_quality,
                torch.where(
                    s.running & s.thumb_touching,
                    s.contact_record_quality,
                    torch.zeros_like(s.contact_record_quality),
                ),
            )
        )
        self.best_other_finger_contact_quality.copy_(
            torch.maximum(
                self.best_other_finger_contact_quality,
                torch.where(
                    s.running & s.other_finger_touching,
                    s.contact_record_quality,
                    torch.zeros_like(s.contact_record_quality),
                ),
            )
        )
        self.object_contact_latched |= s.running & s.any_fingertip_touching
        self.pose_gate_latched |= s.running & s.any_fingertip_touching
        s.releasing_pose_gate = (
            s.running
            & self.pose_gate_latched
            & ~self.grasp_established
            & ~s.any_fingertip_touching
            & s.optional_conditions["far_from_reference"]
        )
        self.pose_gate_release_counter.copy_(
            torch.where(
                s.releasing_pose_gate,
                self.pose_gate_release_counter + 1,
                torch.zeros_like(self.pose_gate_release_counter),
            )
        )
        s.release_gate = s.releasing_pose_gate & (
            self.pose_gate_release_counter >= self.pose_gate_release_steps
        )
        self.pose_gate_latched &= ~s.release_gate
        self.pose_gate_release_counter.copy_(
            torch.where(
                s.release_gate,
                torch.zeros_like(self.pose_gate_release_counter),
                self.pose_gate_release_counter,
            )
        )

    def _confirmation(self, s: LifecycleStep) -> None:
        s.awaiting_grasp = s.running & ~self.grasp_established
        s.confirming = s.awaiting_grasp & s.establishing_grasp
        self.grasp_contact_steps.copy_(
            torch.where(
                s.confirming,
                self.grasp_contact_steps + 1,
                torch.where(
                    s.awaiting_grasp,
                    torch.zeros_like(self.grasp_contact_steps),
                    self.grasp_contact_steps,
                ),
            )
        )
        self.best_grasp_contact_steps.copy_(
            torch.maximum(
                self.best_grasp_contact_steps,
                torch.clamp(self.grasp_contact_steps, max=self.grasp_confirm_steps),
            )
        )
        s.contact_ready_fraction = torch.clamp(
            self.grasp_contact_steps.to(dtype=s.contact_quality.dtype)
            / float(self.touch_ready_steps),
            min=0.0,
            max=1.0,
        )
        s.contact_ready_score = torch.where(
            s.confirming,
            s.contact_ready_fraction * s.contact_record_quality,
            torch.zeros_like(s.contact_record_quality),
        )
        self.best_contact_ready_quality.copy_(
            torch.maximum(self.best_contact_ready_quality, s.contact_ready_score)
        )
        self._contact_ready_rule(s)
        s.newly_established = s.awaiting_grasp & (
            self.grasp_contact_steps >= self.grasp_confirm_steps
        )
        self.grasp_established |= s.newly_established
        self.pose_gate_latched |= self.grasp_established
        self.pose_gate_release_counter.copy_(
            torch.where(
                self.grasp_established,
                torch.zeros_like(self.pose_gate_release_counter),
                self.pose_gate_release_counter,
            )
        )
        s.confirmation_fraction = torch.clamp(
            self.grasp_contact_steps.to(dtype=s.contact_quality.dtype)
            / float(self.grasp_confirm_steps),
            min=0.0,
            max=1.0,
        )
        s.confirmation_active = s.running & (
            s.confirming | self.grasp_established & s.retaining_object
        )
        s.confirmation_score = torch.where(
            s.confirmation_active,
            s.confirmation_fraction * s.contact_record_quality,
            torch.zeros_like(s.contact_record_quality),
        )
        self.best_grasp_confirmation_quality.copy_(
            torch.maximum(self.best_grasp_confirmation_quality, s.confirmation_score)
        )

    def _contact_ready_rule(self, s: LifecycleStep):
        self.contact_ready_steps_count.copy_(
            torch.where(
                s.running,
                torch.where(
                    s.establishing_grasp,
                    self.contact_ready_steps_count + 1,
                    torch.zeros_like(self.contact_ready_steps_count),
                ),
                self.contact_ready_steps_count,
            )
        )
        self.contact_ready_latched.copy_(
            torch.where(
                s.running,
                self.contact_ready_steps_count >= self.touch_ready_steps,
                self.contact_ready_latched,
            )
        )

    def _stability(self, s: LifecycleStep) -> None:
        s.stable_retention = (
            s.running
            & self.grasp_established
            & ~s.newly_established
            & s.retaining_object
        )
        self.grasp_stable_steps_count.copy_(
            torch.where(
                s.stable_retention,
                self.grasp_stable_steps_count + 1,
                torch.where(
                    s.running & self.grasp_established,
                    torch.zeros_like(self.grasp_stable_steps_count),
                    self.grasp_stable_steps_count,
                ),
            )
        )
        self.best_grasp_stable_steps.copy_(
            torch.maximum(
                self.best_grasp_stable_steps,
                torch.clamp(self.grasp_stable_steps_count, max=self.grasp_stable_steps),
            )
        )
        s.physical_stable_now = s.stable_retention & (
            self.grasp_stable_steps_count >= self.grasp_stable_steps
        )
        self.physical_grasp_stable_latched |= s.physical_stable_now

    def _target_progress(self, s: LifecycleStep) -> None:
        self.grasp_stable_latched |= (
            s.running
            & self.grasp_established
            & s.retaining_object
            & self.physical_grasp_stable_latched
            & self.terminal_pose_eligible
        )

    def _stable_record(self, s: LifecycleStep) -> None:
        s.stable_fraction = torch.clamp(
            self.grasp_stable_steps_count.to(dtype=s.lift_quality.dtype)
            / float(self.grasp_stable_steps),
            min=0.0,
            max=1.0,
        )
        s.stable_score = torch.where(
            s.stable_retention,
            s.stable_fraction * s.lift_record_quality,
            torch.zeros_like(s.lift_record_quality),
        )
        self.best_grasp_stable_quality.copy_(
            torch.maximum(self.best_grasp_stable_quality, s.stable_score)
        )

    def _pose_reference_cost(self, s: LifecycleStep) -> None:
        s.pose_reference_rate = self._pose_reference_rate(s)
        self.cumulative_pose_reference_cost += torch.where(
            s.running,
            s.pose_reference_rate * self.physics_dt,
            torch.zeros_like(s.pose_reference_rate),
        )

    def _pose_reference_rate(self, s: LifecycleStep) -> torch.Tensor:
        return staged_pose_reference_cost_rate(
            self.object_contact_latched,
            self.grasp_established,
            s.reference_cost,
            contact_cost_rate=self.pose_reference_contact_cost_rate,
            grasp_cost_rate=self.pose_reference_grasp_cost_rate,
        )

    def _retention_and_drop(self, s: LifecycleStep) -> None:
        s.losing_retention = s.running & self.grasp_established & ~s.retaining_object
        s.next_retention_loss_steps = torch.where(
            s.losing_retention,
            self.retention_loss_steps + 1,
            torch.zeros_like(self.retention_loss_steps),
        )
        self.retention_loss_steps.copy_(
            torch.where(
                s.running, s.next_retention_loss_steps, self.retention_loss_steps
            )
        )
        s.newly_dropped = self._drop(s)
        self.drop_latched |= s.newly_dropped

    def _drop(self, s: LifecycleStep) -> torch.Tensor:
        return torch.zeros_like(s.losing_retention)

    def _lift_record_and_phase(self, s: LifecycleStep) -> None:
        s.valid_lift = (
            s.running & ~self.drop_latched & self.grasp_established & s.retaining_object
        )
        self.best_lift_quality.copy_(
            torch.maximum(
                self.best_lift_quality,
                torch.where(
                    s.valid_lift,
                    s.lift_progress_quality,
                    torch.zeros_like(s.lift_progress_quality),
                ),
            )
        )
        s.next_phase = torch.full_like(self.phase, int(LifecyclePhase.APPROACH))
        s.next_phase = torch.where(
            self.pose_gate_latched,
            torch.full_like(s.next_phase, int(LifecyclePhase.TOUCH)),
            s.next_phase,
        )
        s.next_phase = torch.where(
            self.grasp_established,
            torch.full_like(s.next_phase, int(LifecyclePhase.LIFT)),
            s.next_phase,
        )
        self.phase.copy_(torch.where(s.running, s.next_phase, self.phase))


__all__ = [
    "LifecyclePhase",
    "LifecycleStep",
    "TouchLifecycle",
    "staged_pose_reference_cost_rate",
]
