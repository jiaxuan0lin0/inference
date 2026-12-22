from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from . import physics_draws
from .friction import SURFACES, friction_factors
from .object_density import DENSITY_CONTEXT_REFERENCE_KG_M3, object_density
from .pad_stiffness import pad_stiffness_factor

"""The critic's view of each environment's randomized physics: log(object density / 900 kg/m^3) (core/scene/
object_density.py; 0 in a scene without the density draw), the four log friction factors (core/scene/friction.py)
and the log pad stiffness factor (core/scene/pad_stiffness.py; 0 without the draw), recomputed after a
continuation-pool restore changed them (core/scene/physics_draws.py). The actor never reads it."""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


PHYSICS_CONTEXT_KEY = "physics_context"
PHYSICS_CONTEXT_COLUMNS = ("log_object_density_over_900", *(f"log_friction_factor_{name}" for name in SURFACES),
                           "log_pad_stiffness_factor")
PHYSICS_CONTEXT_DIM = len(PHYSICS_CONTEXT_COLUMNS)


class PhysicsContextObservation(ManagerTermBase):
    """(N, 6) PHYSICS_CONTEXT_COLUMNS: per environment the startup draws or the restored episode's."""

    feature_dim = PHYSICS_CONTEXT_DIM
    COLUMNS = PHYSICS_CONTEXT_COLUMNS

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._context: torch.Tensor | None = None
        self._version = -1

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        # A continuation-pool restore installs the stored episode's draws (physics_draws.version).
        if self._context is not None and self._version == physics_draws.version(env):
            return self._context
        density = object_density(env)
        log_density = (torch.zeros(env.num_envs, device=env.device) if density is None
                       else torch.log(density / DENSITY_CONTEXT_REFERENCE_KG_M3))
        context = torch.cat((log_density.unsqueeze(-1), torch.log(friction_factors(env)),
                             torch.log(pad_stiffness_factor(env)).unsqueeze(-1)), dim=-1)
        # Kept once the startup draws are in (the observation manager also calls this before them, for the shapes).
        terms = (getattr(env, "_object_density", None), getattr(env, "_friction_randomization", None),
                 getattr(env, "_pad_stiffness_randomization", None))
        if all(term is None or getattr(term, "drawn", False) for term in terms):
            self._context, self._version = context, physics_draws.version(env)
        return context


@configclass
class PhysicsContextCfg(ObsGroup):
    context = ObsTerm(func=PhysicsContextObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


__all__ = ["PHYSICS_CONTEXT_COLUMNS", "PHYSICS_CONTEXT_DIM", "PHYSICS_CONTEXT_KEY", "PhysicsContextCfg",
           "PhysicsContextObservation"]
