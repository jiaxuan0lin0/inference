from __future__ import annotations

from collections.abc import Sequence

import torch

from manipulation.tensor_rows import fill_rows, row_index


def table_contact_cost_rate(
    table_body_forces_n: torch.Tensor,
    *,
    detection_force_n: float,
    duration_cost_rate: float,
    excess_force_cost_rate: float,
    maximum_cost_rate: float,
) -> torch.Tensor:
    """Return a bounded table-contact cost rate from per-body force magnitudes.

    The numerical dead zone is applied once after summing all unique hand-body
    loads. This keeps an equivalent total load equally costly whether it is
    concentrated on one link or distributed across several fingers.
    """

    if table_body_forces_n.ndim != 2 or table_body_forces_n.shape[1] < 1:
        raise ValueError(
            "table_body_forces_n must have shape (num_envs, num_hand_bodies)."
        )
    if detection_force_n < 0.0:
        raise ValueError("detection_force_n must be non-negative.")
    if duration_cost_rate < 0.0 or excess_force_cost_rate < 0.0:
        raise ValueError("Table-contact cost coefficients must be non-negative.")
    if maximum_cost_rate <= 0.0:
        raise ValueError("maximum_cost_rate must be positive.")
    if not table_body_forces_n.dtype.is_floating_point:
        raise ValueError("table_body_forces_n must use a floating dtype.")

    finite_limit = torch.finfo(table_body_forces_n.dtype).max / max(
        1, table_body_forces_n.shape[1]
    )
    forces_n = torch.clamp_min(
        torch.nan_to_num(
            table_body_forces_n,
            nan=0.0,
            posinf=finite_limit,
            neginf=0.0,
        ),
        0.0,
    )
    total_force_n = forces_n.sum(dim=1)
    contacting = total_force_n > detection_force_n
    excess_force_n = torch.clamp_min(total_force_n - detection_force_n, 0.0)
    raw_rate = (
        duration_cost_rate * contacting.to(dtype=total_force_n.dtype)
        + excess_force_cost_rate * excess_force_n
    )
    return torch.clamp(raw_rate, min=0.0, max=maximum_cost_rate)


class ContactSafetyState:
    """Physics-rate table-cost and overload state for every environment."""

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        *,
        physics_dt: float,
        hand_table_allowance_n: float,
        hand_table_duration_cost_rate: float,
        hand_table_excess_force_cost_rate: float,
        hand_table_max_cost_rate: float,
        hand_table_sustained_limit_n: float,
        sustained_limit_window_steps: int,
        hand_table_instant_limit_n: float,
        hand_object_instant_limit_n: float,
        hand_object_sustained_limit_n: float | None = None,
        table_force_ema_limit_n: float | None = None,
        table_force_ema_alpha: float = 0.1,
    ) -> None:
        if physics_dt <= 0.0:
            raise ValueError("physics_dt must be positive.")
        if hand_table_sustained_limit_n <= hand_table_allowance_n:
            raise ValueError(
                "table_sustained_force_n must exceed the contact detection force."
            )
        if sustained_limit_window_steps <= 0:
            raise ValueError("table_sustained_steps must be positive.")
        if hand_table_instant_limit_n <= hand_table_sustained_limit_n:
            raise ValueError(
                "table_instant_force_n must exceed table_sustained_force_n."
            )
        if hand_object_instant_limit_n <= 0.0:
            raise ValueError("object_overload_force_n must be positive.")
        if hand_object_sustained_limit_n is not None and not 0.0 < hand_object_sustained_limit_n < hand_object_instant_limit_n:
            raise ValueError("object_sustained_force_n must lie between zero and object_overload_force_n.")
        if table_force_ema_limit_n is not None and not (
                table_force_ema_limit_n > 0.0 and 0.0 < table_force_ema_alpha <= 1.0):
            raise ValueError("table_force_ema_limit_n must be positive and table_force_ema_alpha in (0, 1].")

        # Validate the soft-cost parameters once using an empty-contact batch.
        table_contact_cost_rate(
            torch.zeros(num_envs, 1, dtype=torch.float32, device=device),
            detection_force_n=hand_table_allowance_n,
            duration_cost_rate=hand_table_duration_cost_rate,
            excess_force_cost_rate=hand_table_excess_force_cost_rate,
            maximum_cost_rate=hand_table_max_cost_rate,
        )

        self.physics_dt = physics_dt
        self.hand_table_allowance_n = hand_table_allowance_n
        self.hand_table_duration_cost_rate = hand_table_duration_cost_rate
        self.hand_table_excess_force_cost_rate = hand_table_excess_force_cost_rate
        self.hand_table_max_cost_rate = hand_table_max_cost_rate
        self.hand_table_sustained_limit_n = hand_table_sustained_limit_n
        self.sustained_limit_window_steps = sustained_limit_window_steps
        self.hand_table_instant_limit_n = hand_table_instant_limit_n
        self.hand_object_instant_limit_n = hand_object_instant_limit_n
        # With a sustained force the hand/object rule copies the hand/table one (user 10-13, Grasp and the contact
        # search): one hand body at or above it for the same sustained window, or at or above the overload force at
        # once. None keeps the overload force alone.
        self.hand_object_sustained_limit_n = hand_object_sustained_limit_n
        # The table backstop (exp/fr3-table-clamp-20261127; SimToolReal's EMA): with a limit the table latch is the
        # total table force's per-tick EMA (weight alpha) at or above it, in place of the per-body sustained and instant
        # rules (the arm controller bounds its push into the table, core/control/arm_actions.py). None keeps the
        # per-body rules.
        self.table_force_ema_limit_n = table_force_ema_limit_n
        self.table_force_ema_alpha = float(table_force_ema_alpha)

        def zeros(dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(num_envs, dtype=dtype, device=device)

        self.cumulative_table_cost = zeros(torch.float32)
        self.table_contact_duration_s = zeros(torch.float32)
        self.table_excess_impulse_n_s = zeros(torch.float32)
        self.table_peak_force_n = zeros(torch.float32)
        self.object_peak_force_n = zeros(torch.float32)
        self.table_force_ema_n = zeros(torch.float32)
        # The current control step's largest per-body normal-force resultant for
        # each partner, maximized over all hand bodies and physics ticks.
        self.step_table_force_max_n = zeros(torch.float32)
        self.step_object_force_max_n = zeros(torch.float32)
        self.table_contact_events = zeros(torch.long)
        self.table_sustained_force_steps = zeros(torch.long)
        self.object_sustained_force_steps = zeros(torch.long)
        self._table_was_contacting = zeros(torch.bool)
        self.severe_table_collision_latched = zeros(torch.bool)
        self.excessive_object_contact_latched = zeros(torch.bool)

    def begin_control_step(self) -> None:
        """Start the control step's hand/table and hand/object force maxima."""

        self.step_table_force_max_n.zero_()
        self.step_object_force_max_n.zero_()

    def reset(
        self,
        env_ids: Sequence[int] | torch.Tensor | slice | None = None,
    ) -> None:
        """Clear safety state for all or selected environments."""

        ids = row_index(env_ids)
        for buffer, value in self.reset_rows():
            fill_rows(buffer, ids, value)

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset (the tracker's reset writes them in one launch)."""
        return [
            (self.cumulative_table_cost, 0.0), (self.table_contact_duration_s, 0.0),
            (self.table_excess_impulse_n_s, 0.0), (self.table_peak_force_n, 0.0), (self.object_peak_force_n, 0.0),
            (self.table_force_ema_n, 0.0), (self.step_table_force_max_n, 0.0), (self.step_object_force_max_n, 0.0),
            (self.table_contact_events, 0), (self.table_sustained_force_steps, 0),
            (self.object_sustained_force_steps, 0), (self._table_was_contacting, False),
            (self.severe_table_collision_latched, False), (self.excessive_object_contact_latched, False),
        ]

    def update(
        self,
        table_body_forces_n: torch.Tensor,
        object_body_forces_n: torch.Tensor,
    ) -> None:
        """Accumulate one physics tick of partner-separated hand forces."""

        expected_shape = (self.cumulative_table_cost.shape[0],)
        if (
            table_body_forces_n.ndim != 2
            or table_body_forces_n.shape[0] != expected_shape[0]
            or table_body_forces_n.shape[1] < 1
        ):
            raise ValueError(
                "table_body_forces_n must have shape (num_envs, num_hand_bodies)."
            )
        if object_body_forces_n.shape != table_body_forces_n.shape:
            raise ValueError(
                "Object and Table force tensors must have identical shapes."
            )
        if (
            not table_body_forces_n.dtype.is_floating_point
            or not object_body_forces_n.dtype.is_floating_point
        ):
            raise ValueError("Contact force tensors must use floating dtypes.")

        invalid_table = ~torch.isfinite(table_body_forces_n).all(dim=1)
        invalid_object = ~torch.isfinite(object_body_forces_n).all(dim=1)
        table_forces_n = torch.clamp_min(
            torch.nan_to_num(
                table_body_forces_n,
                nan=0.0,
                posinf=self.hand_table_instant_limit_n,
                neginf=0.0,
            ),
            0.0,
        ).to(dtype=self.cumulative_table_cost.dtype)
        object_forces_n = torch.clamp_min(
            torch.nan_to_num(
                object_body_forces_n,
                nan=0.0,
                posinf=self.hand_object_instant_limit_n,
                neginf=0.0,
            ),
            0.0,
        ).to(dtype=self.cumulative_table_cost.dtype)

        total_table_force_n = table_forces_n.sum(dim=1)
        table_peak_n = table_forces_n.amax(dim=1)
        object_peak_n = object_forces_n.amax(dim=1)
        contacting = total_table_force_n > self.hand_table_allowance_n
        excess_force_n = torch.clamp_min(
            total_table_force_n - self.hand_table_allowance_n,
            0.0,
        )
        cost_rate = table_contact_cost_rate(
            table_forces_n,
            detection_force_n=self.hand_table_allowance_n,
            duration_cost_rate=self.hand_table_duration_cost_rate,
            excess_force_cost_rate=self.hand_table_excess_force_cost_rate,
            maximum_cost_rate=self.hand_table_max_cost_rate,
        )

        self.cumulative_table_cost += cost_rate * self.physics_dt
        self.table_contact_duration_s += contacting.to(torch.float32) * self.physics_dt
        self.table_excess_impulse_n_s += excess_force_n * self.physics_dt
        self.table_peak_force_n.copy_(
            torch.maximum(self.table_peak_force_n, table_peak_n)
        )
        self.step_table_force_max_n.copy_(
            torch.maximum(self.step_table_force_max_n, table_peak_n)
        )
        self.step_object_force_max_n.copy_(
            torch.maximum(self.step_object_force_max_n, object_peak_n)
        )
        self.object_peak_force_n.copy_(
            torch.maximum(self.object_peak_force_n, object_peak_n)
        )
        self.table_contact_events += (contacting & ~self._table_was_contacting).to(
            torch.long
        )
        self._table_was_contacting.copy_(contacting)

        sustained = table_peak_n >= self.hand_table_sustained_limit_n
        self.table_sustained_force_steps.copy_(
            torch.where(
                sustained,
                self.table_sustained_force_steps + 1,
                torch.zeros_like(self.table_sustained_force_steps),
            )
        )
        if self.table_force_ema_limit_n is None:
            self.severe_table_collision_latched |= (
                invalid_table
                | (table_peak_n >= self.hand_table_instant_limit_n)
                | (self.table_sustained_force_steps >= self.sustained_limit_window_steps)
            )
        else:
            self.table_force_ema_n.lerp_(total_table_force_n, self.table_force_ema_alpha)
            self.severe_table_collision_latched |= invalid_table | (
                self.table_force_ema_n >= self.table_force_ema_limit_n)
        self._update_object(object_forces_n, object_peak_n, invalid_object, table_forces_n, table_peak_n)

    def _update_object(
        self,
        object_forces_n: torch.Tensor,
        object_peak_n: torch.Tensor,
        invalid_object: torch.Tensor,
        table_forces_n: torch.Tensor,
        table_peak_n: torch.Tensor,
    ) -> None:
        """The hand/object overload latch of one physics tick (after the table part): one hand body at or above the
        instant force, or at or above the sustained force for the sustained window; a stage may replace the rule.
        ``object_forces_n`` / ``table_forces_n`` the tick's sanitized per-body forces, their peaks and the invalid
        object rows."""
        del object_forces_n, table_forces_n, table_peak_n
        self.excessive_object_contact_latched |= invalid_object | (
            object_peak_n >= self.hand_object_instant_limit_n
        )
        if self.hand_object_sustained_limit_n is not None:
            self.object_sustained_force_steps.copy_(
                torch.where(
                    object_peak_n >= self.hand_object_sustained_limit_n,
                    self.object_sustained_force_steps + 1,
                    torch.zeros_like(self.object_sustained_force_steps),
                )
            )
            self.excessive_object_contact_latched |= (
                self.object_sustained_force_steps >= self.sustained_limit_window_steps
            )

    @property
    def current_table_contacting(self) -> torch.Tensor:
        """Current-tick hand--Table contact above the numerical force dead zone."""

        return self._table_was_contacting

