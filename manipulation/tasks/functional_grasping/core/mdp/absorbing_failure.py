"""Absorbing failure settlement: a failure ending may not be cheaper than staying in the episode.

History: in the r16e2 line the 213 hover starts dived onto the lying bottle (>= 45 N, a hand-object overload) at step ~10:
the crash cost ~-5, surviving to the time-out -11..-24 of per-step costs, so the policy learned to self-terminate
(logs/analysis/coupling213_20261104/findings_20261105.md; Codex round 4, 11-05, arm D with the reference-contact guidance
solved 213). The bounded-FF line repeats it from the 2-epoch Contact on (213 episodes ~4 steps, hand_object_overload).
User 11-06: port both parts of D ("两个都要移植"). In AdjustOnTable only, as arm D: in a from-scratch Contact the policy
waited for the time-out in 95 % of its episodes at iteration 60 (a failure at step 10 cost ~-22, a time-out -5;
S_acc: 48 % successes), so the user removed both from Contact ("Contact 两项都去掉后重跑").

A failure ending (any non-time-out termination except the stage's ``success``) is treated as entering an absorbing state
that keeps paying ``-kappa`` per second until the episode's time limit: the terminal transition receives

    delta_r = -kappa * dt * sum_{k=1..N} gamma^k,   N = max(0, H - t),

with ``H`` the stage's ``max_episode_length`` (control steps), ``t`` the episode clock after IsaacLab's step increment
(the terminal transition included; terminations are computed before rewards, resets after), ``dt`` the control step and
``gamma`` the PPO discount. Several failure flags, or a failure with a simultaneous success, are charged once (the failure
wins); a success or a time-out without a failure gets nothing. Continuation restores start a fresh clock
(``episode_length_buf = 0``). The native failure penalties, costs and potentials are unchanged; the term is additive. The
term returns ``delta_r / dt`` at weight 1 so that the reward manager applies ``dt`` once.
"""

from __future__ import annotations

import math

import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg

from ..constants import DISCOUNT
from .potential import failure_term_names

KAPPA_PER_SECOND = 2.0
TERM_NAME = "absorbing_failure_tail"
SUCCESS_TERM = "success"


def discounted_tail_table(horizon: int, dt: float, gamma: float, kappa: float, *, device="cpu",
                          dtype=torch.float32) -> torch.Tensor:
    """``table[n] = -kappa * dt * sum_{k=1..n} gamma^k`` for ``n = 0..horizon`` (exact geometric sum, no clipping)."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("The horizon must be a positive integer number of control steps.")
    if any(isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in (dt, gamma, kappa)):
        raise ValueError("dt, gamma and kappa must be finite and positive.")
    if gamma > 1:
        raise ValueError("gamma must not exceed one.")
    n = torch.arange(horizon + 1, dtype=torch.float64)
    duration = dt * n if gamma == 1 else dt * gamma * (-torch.expm1(n * math.log(gamma))) / (1 - gamma)
    return (-kappa * duration).to(device=device, dtype=dtype)


def failure_settlement(elapsed: torch.Tensor, failed: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """The tail of each environment: ``table[H - elapsed]`` where it failed (``elapsed`` includes the terminal
    transition, so future steps begin at ``gamma^1``), zero elsewhere and beyond the horizon."""
    remaining = (len(table) - 1 - elapsed.long()).clamp(0, len(table) - 1)
    value = table[remaining]
    return torch.where(failed, value, torch.zeros_like(value))


def failure_termination_names(termination_manager) -> tuple[str, ...]:
    """The native failure endings: every active termination that is neither a time-out nor ``success``."""
    names = failure_term_names(termination_manager)
    if not names:
        raise ValueError("The absorbing failure settlement needs at least one failure termination.")
    return names


class AbsorbingFailureTail(ManagerTermBase):
    """Reward term ``absorbing_failure_tail`` (weight 1): the absorbing tail of this step's failure endings."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        if not bool(env.cfg.is_finite_horizon):
            raise ValueError("The absorbing failure settlement needs finite-horizon endings (no time-out bootstrap).")
        if float(cfg.weight) != 1.0:
            raise ValueError("absorbing_failure_tail must have weight 1 (the term returns delta_r / dt).")
        self.horizon = int(env.max_episode_length)
        self.dt = float(env.step_dt)
        # A constant: the _fixed prefix keeps it out of continuation snapshots.
        self._fixed_tail_table = discounted_tail_table(self.horizon, self.dt, DISCOUNT, KAPPA_PER_SECOND,
                                                       device=env.device)
        self.failure_names = failure_termination_names(env.termination_manager)

    def __call__(self, env) -> torch.Tensor:
        manager = env.termination_manager
        failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for name in self.failure_names:
            failed |= manager.get_term(name)
        return failure_settlement(env.episode_length_buf, failed, self._fixed_tail_table) / self.dt


def _term_class(func):
    return func if isinstance(func, type) else type(func)


def absorbing_failure_contract(env) -> dict | None:
    """The settlement as the checkpoint records it, from the configuration (the reward term, the endings, the time
    limit and the control step), or None when the stage does not configure it."""
    rewards = getattr(env.cfg, "rewards", None)
    term = getattr(rewards, TERM_NAME, None) if rewards is not None else None
    if term is None:
        return None
    if _term_class(term.func) is not AbsorbingFailureTail or float(term.weight) != 1.0:
        raise ValueError("absorbing_failure_tail must be the AbsorbingFailureTail term at weight 1.")
    dt = float(env.step_dt)
    mask = sorted(name for name, done in vars(env.cfg.terminations).items()
                  if done is not None and hasattr(done, "func") and not done.time_out and name != SUCCESS_TERM)
    return {"kind": "finite_horizon_absorbing_failure_tail", "kappa_per_second": KAPPA_PER_SECOND,
            "gamma": float(DISCOUNT), "control_dt_s": dt,
            # IsaacLab's max_episode_length.
            "horizon_steps": math.ceil(float(env.cfg.episode_length_s) / dt),
            "transition_reward": "-kappa*dt*sum(gamma**k for k in 1..max(0, H - episode_length_buf))",
            "clock": "episode_length_buf_after_step_increment_before_reset", "mask": mask,
            "simultaneous_events": "failure_wins_charged_once", "success_or_time_out": "zero",
            "restore": "fresh_clock", "weight": 1.0}


__all__ = ["AbsorbingFailureTail", "KAPPA_PER_SECOND", "TERM_NAME", "absorbing_failure_contract",
           "discounted_tail_table", "failure_settlement", "failure_termination_names"]
