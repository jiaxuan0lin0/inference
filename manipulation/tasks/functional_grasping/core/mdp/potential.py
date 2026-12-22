"""Shared mdp potential."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
import math
from collections.abc import Sequence
import torch
from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.newton.solver_health import SOLVER_FAULT_TERM


def log_potential(error: torch.Tensor, *, scale: float, epsilon: float) -> torch.Tensor:
    if (
        isinstance(scale, bool)
        or isinstance(epsilon, bool)
        or (not math.isfinite(scale))
        or (not math.isfinite(epsilon))
        or (not 0.0 < epsilon < scale)
    ):
        raise ValueError("log_potential requires finite 0 < epsilon < scale.")
    valid = torch.isfinite(error) & (error >= 0.0)
    safe = torch.where(valid, error, torch.full_like(error, scale)).clamp_min(epsilon)
    value = (math.log(scale) - torch.log(safe)) / math.log(scale / epsilon)
    return value.clamp(0.0, 1.0)


class AbsolutePotentialCredit:
    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        *,
        discount: float = 0.99,
        components: int = 2,
        upper_bound: float = 1.0,
    ):
        if not math.isfinite(discount) or not 0.0 < discount <= 1.0:
            raise ValueError("Progress discount must be in (0, 1].")
        self.discount = float(discount)
        # The largest potential the owner can produce (1 for the [0, 1] potentials): a numerical guard at that exact
        # maximum, never a binding ceiling.
        if isinstance(upper_bound, bool) or not math.isfinite(upper_bound) or upper_bound < 1.0:
            raise ValueError("The potential upper bound must be finite and at least 1.")
        self.upper_bound = float(upper_bound)
        self.current_potential = torch.zeros((num_envs, components), device=device)
        self.terminal_potential = torch.zeros_like(self.current_potential)
        self.previous_potential = torch.zeros_like(self.current_potential)
        self.cumulative_reward = torch.zeros_like(self.current_potential)
        self._cached_reward = torch.zeros_like(self.current_potential)
        self._last_control_step: int | None = None

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        ids = row_index(env_ids)
        for value in (
            self.current_potential,
            self.terminal_potential,
            self.previous_potential,
            self.cumulative_reward,
            self._cached_reward,
        ):
            fill_rows(value, ids, 0.0)

    def sample(
        self,
        potential: torch.Tensor,
        *,
        gate: torch.Tensor,
        terminal_potential: torch.Tensor | None = None,
    ) -> None:
        if gate.dtype != torch.bool or potential.shape != self.current_potential.shape:
            raise ValueError(
                "Potential samples need shape (N, components) and a boolean gate."
            )
        if (
            terminal_potential is not None
            and terminal_potential.shape != potential.shape
        ):
            raise ValueError(
                "The terminal potential needs the running potential's shape."
            )
        value = torch.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0).clamp(
            0.0, self.upper_bound
        )
        terminal = (
            value
            if terminal_potential is None
            else torch.nan_to_num(
                terminal_potential, nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(0.0, self.upper_bound)
        )
        self.current_potential.copy_(
            torch.where(gate[:, None], value, torch.zeros_like(value))
        )
        self.terminal_potential.copy_(
            torch.where(gate[:, None], terminal, torch.zeros_like(terminal))
        )

    def install(self, env_ids: torch.Tensor, potential: torch.Tensor) -> None:
        value = torch.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0).clamp(
            0.0, self.upper_bound
        )
        self.current_potential[env_ids] = value
        self.terminal_potential[env_ids] = value
        self.previous_potential[env_ids] = value

    def settle(
        self, control_step: int, terminal: torch.Tensor, failed: torch.Tensor
    ) -> torch.Tensor:
        if control_step == self._last_control_step:
            return self._cached_reward
        if (
            self._last_control_step is not None
            and control_step < self._last_control_step
        ):
            raise ValueError("Control-step index cannot move backwards.")
        if failed.dtype != torch.bool or terminal.dtype != torch.bool:
            raise ValueError("Terminal and failure masks must be boolean.")
        require(~(failed & ~terminal), ValueError, "A failure must be a terminal transition.")
        potential = torch.where(
            failed[:, None],
            torch.zeros_like(self.current_potential),
            torch.where(
                terminal[:, None], self.terminal_potential, self.current_potential
            ),
        )
        self._cached_reward.copy_(self.discount * potential - self.previous_potential)
        self.previous_potential.copy_(potential)
        self.cumulative_reward += self._cached_reward
        self._last_control_step = int(control_step)
        return self._cached_reward


def failure_term_names(termination_manager) -> tuple[str, ...]:
    """The failure endings: every active termination that is neither ``success``, a time-out nor the solver fault (an
    ending without a task outcome, core/newton/solver_health.solver_fault). (Until 11-22 AdjustOnTable's lift_drop was
    a neutral ending - stopped, potentials kept, no failure settlement; the drop ending is gone,
    stages/adjustontable/lift.py.)"""
    return tuple(name for name in termination_manager.active_terms
                 if name not in ("success", SOLVER_FAULT_TERM) and not termination_manager.get_term_cfg(name).time_out)


def failure_terminations(env: ManagerBasedRLEnv) -> torch.Tensor:
    manager = env.termination_manager
    failed = torch.zeros_like(manager.dones)
    for name in failure_term_names(manager):
        failed |= manager.get_term(name)
    return failed


def settle_progress_credit(
    env: ManagerBasedRLEnv, credit: AbsolutePotentialCredit
) -> torch.Tensor:
    dones = env.termination_manager.dones
    failed = failure_terminations(env)
    return credit.settle(int(env._sim_step_counter), dones, failed)


__all__ = [
    "AbsolutePotentialCredit",
    "failure_term_names",
    "failure_terminations",
    "log_potential",
    "settle_progress_credit",
]
