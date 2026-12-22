from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab.managers.manager_base import ManagerTermBase

from . import physics_draws

"""Pad stiffness randomization (user 2026-12-18): one factor per environment, log-uniform in [0.5, 2], scales the
contact stiffness of all five fingertip pads (the nominal 5800 N/m: 2900 .. 11600 N/m); the pads' damping stays at its
nominal 200 N s/m (P1's pad sweep at 240 Hz: fixed 200 is steady at 2900 / 5800 / 11600 N/m with 15 - 100 g objects).
One factor for the five pads: one material, the spread is the hand's as a whole.

Newton: the per-patch pad compliance of P1's solver (manipulation/physics/newton/pad_compliance.py) reads
``pad_ke`` ((world_count, 5) [N/m]) in every physics step's contact conversion; ``write`` sets it in place to the
nominal row x the factor (device work, no model-change notification; the captured physics step reads the new values from
the next step on). ``factor`` (N, 1) holds the draws; a continuation-pool restore installs the stored episode's factor
for the restored episode only (core/scene/physics_draws.py). The critic reads log(factor) (core/scene/
physics_context.py); the actor does not.
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


TRAINING_PAD_STIFFNESS_FACTOR_RANGE = (0.5, 2.0)


def pad_compliance(env: ManagerBasedEnv):
    """P1's per-world pad compliance of the scene's solver (``pad_ke`` / ``pad_kd``, (world_count, 5))."""
    return env.sim.backend_manager.backend.solver.pad_compliance


class PadStiffnessRandomization(ManagerTermBase):
    """Startup event: the per-environment pad stiffness factor (``factor``, (N, 1); 1 without the event) written into
    the pads' contact stiffness."""

    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        low, high = (float(v) for v in cfg.params["factor_range"])
        if not 0.0 < low <= high:
            raise ValueError(f"The pad stiffness factor range needs 0 < low <= high; got {(low, high)}.")
        self._log_range = (math.log(low), math.log(high))
        # Bound at the first write: the solver is built after the event terms (Isaac Lab's PHYSICS_READY).
        self._pad_ke = self._nominal = None
        self.factor = torch.ones(env.num_envs, 1, device=env.device)
        self.drawn = False
        env._pad_stiffness_randomization = self
        # A continuation-pool restore carries the episode's factor (core/scene/physics_draws.py).
        self.draw_key = "pad_stiffness"
        self.draw_fields = {"factor": self.factor}
        physics_draws.register(env, self)

    def write(self, ids: torch.Tensor) -> None:
        """``factor`` of the environments ``ids`` (device) into the pads' stiffness, in place."""
        if self._pad_ke is None:
            self._pad_ke = wp.to_torch(pad_compliance(self._env).pad_ke)
            if self._pad_ke.shape != (self._env.num_envs, 5):
                raise ValueError(f"pad_ke must be (num_envs, 5); got {tuple(self._pad_ke.shape)}.")
            self._nominal = self._pad_ke.clone()
        self._pad_ke[ids] = self._nominal[ids] * self.factor[ids]

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, factor_range) -> None:
        low, high = self._log_range
        self.factor.copy_(torch.exp(low + (high - low) * torch.rand_like(self.factor)))
        self.write(torch.arange(env.num_envs, device=env.device))
        self.drawn = True

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Back to the nominal pad stiffness in every environment (playback)."""
        self.factor.fill_(1.0)
        self.write(torch.arange(env.num_envs, device=env.device))


def pad_stiffness_factor(env: ManagerBasedEnv) -> torch.Tensor:
    """(N,) each environment's pad stiffness factor (1 in a scene without the draw)."""
    term = getattr(env, "_pad_stiffness_randomization", None)
    return torch.ones(env.num_envs, device=env.device) if term is None else term.factor[:, 0]


def pad_stiffness_event(factor_range=TRAINING_PAD_STIFFNESS_FACTOR_RANGE):
    from isaaclab.managers import EventTermCfg

    return EventTermCfg(func=PadStiffnessRandomization, mode="startup",
                        params={"factor_range": tuple(float(v) for v in factor_range)})


def pad_stiffness_contract(env_cfg) -> dict | None:
    event = getattr(getattr(env_cfg, "events", None), "pad_stiffness", None)
    if event is None:
        return None
    return {"factor_range": list(event.params["factor_range"]), "distribution": "log_uniform",
            "shared_by": "all_five_pads", "schedule": "per_env_startup", "damping": "nominal_fixed",
            "writer": "newton_pad_compliance_pad_ke", "critic_context": "log_factor", "playback": "nominal",
            "continuation_restore": "the_stored_episodes_factor_for_the_restored_episode_then_the_environments_own"}


def restore_nominal_pad_stiffness(env: ManagerBasedEnv) -> None:
    """Playback: the nominal pad stiffness, whatever the training run drew."""
    term = getattr(env, "_pad_stiffness_randomization", None)
    if term is not None:
        term.restore_nominal(env)


__all__ = ["TRAINING_PAD_STIFFNESS_FACTOR_RANGE", "PadStiffnessRandomization", "pad_stiffness_contract",
           "pad_stiffness_event", "pad_stiffness_factor", "restore_nominal_pad_stiffness"]
