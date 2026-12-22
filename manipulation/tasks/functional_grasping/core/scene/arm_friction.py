from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from manipulation.robots.fr3_sharpa_geometry import FR3_FRICTION_NM, FR3_JOINT_NAMES

from . import physics_draws

"""Joint friction randomization of the FR3 arm: one Coulomb friction torque per environment and arm joint, drawn at
startup (user 11-20).

In torque mode the real FR3 compensates its joint friction itself (tau_c = tau_d + tau_f + tau_g); what its model leaves
is randomized: static = dynamic friction, J1-J4 U(0, 1.2) N m, J5-J7 U(0, 0.8) N m, independent draws, no viscous
term; the nominal friction (FR3_FRICTION_NM, playback) is 0.

Newton: the torque is the model's ``joint_friction`` (Isaac Lab's ``write_joint_friction_coefficient_to_sim_index``,
device-side, flag ``JOINT_DOF_FORCE_PROPERTIES``), which MuJoCo Warp takes as ``dof_frictionloss``: a dry-friction
constraint row whose force is bounded by that torque [N m] and opposes the joint's motion - the same quantity as
PhysX's static = dynamic friction effort [N m]. MuJoCo has one value for sticking and sliding (static = dynamic, as
drawn) and solves it as a soft constraint (``solreffriction`` / ``solimpfriction``, the defaults), so a joint loaded
below the bound creeps slowly instead of sticking exactly. The viscous term is the joint's passive damping, left as
the asset authors it. ``friction_nm`` (N, 7) holds the draws, one tensor; ``write`` puts any rows into the model,
device work only. A continuation-pool restore installs the stored episode's friction in the restoring environment
(core/scene/physics_draws.py) for the restored episode only: the environment's next native episode gets its own back
(physics_draws.revert). Neither the actor nor the critic reads them; the hand's joints are unchanged.
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# User 11-20: the arm's residual Coulomb friction after the robot's own compensation [N m], per joint (low, high).
TRAINING_ARM_FRICTION_RANGES_NM: tuple[tuple[float, float], ...] = ((0.0, 1.2),) * 4 + ((0.0, 0.8),) * 3


class ArmFrictionRandomization(ManagerTermBase):
    """Startup event: the per-environment arm joint friction (``friction_nm``, (N, 7) [N m]; the nominal friction
    without the event) written into the Newton model."""

    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        ranges = torch.tensor(cfg.params["ranges_nm"], dtype=torch.float32)
        if ranges.shape != (len(FR3_JOINT_NAMES), 2) or bool((ranges[:, 0] < 0.0).any()) or bool(
                (ranges[:, 0] > ranges[:, 1]).any()):
            raise ValueError(f"The arm friction needs 0 <= low <= high per FR3 joint; got {ranges.tolist()}.")
        self._ranges = ranges.to(env.device)
        self._nominal = torch.tensor(FR3_FRICTION_NM, dtype=torch.float32, device=env.device)
        self.friction_nm = self._nominal.expand(env.num_envs, len(FR3_JOINT_NAMES)).clone()
        self._arm_ids = None
        self.drawn = False
        env._arm_friction_randomization = self
        # A continuation-pool restore carries the episode's friction (core/scene/physics_draws.py).
        self.draw_key = "arm_friction"
        self.draw_fields = {"friction_nm": self.friction_nm}
        physics_draws.register(env, self)

    def write(self, ids: torch.Tensor) -> None:
        """``friction_nm`` of the environments ``ids`` (device) into the model's joint friction."""
        robot = self._env.scene["robot"]
        if self._arm_ids is None:
            self._arm_ids = torch.tensor(robot.find_joints(list(FR3_JOINT_NAMES), preserve_order=True)[0],
                                         dtype=torch.int32, device=self._env.device)
        robot.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=self.friction_nm[ids],
                                                            joint_ids=self._arm_ids, env_ids=ids.to(torch.int32))

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, ranges_nm) -> None:
        low, high = self._ranges[:, 0], self._ranges[:, 1]
        self.friction_nm.copy_(low + (high - low) * torch.rand_like(self.friction_nm))
        self.write(torch.arange(env.num_envs, device=env.device))
        self.drawn = True

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Back to the nominal friction in every environment (playback)."""
        self.friction_nm.copy_(self._nominal.expand_as(self.friction_nm))
        self.write(torch.arange(env.num_envs, device=env.device))


def arm_friction_event(ranges_nm=TRAINING_ARM_FRICTION_RANGES_NM):
    from isaaclab.managers import EventTermCfg

    return EventTermCfg(func=ArmFrictionRandomization, mode="startup",
                        params={"ranges_nm": tuple((float(low), float(high)) for low, high in ranges_nm)})


def arm_friction_contract(env_cfg) -> dict | None:
    event = getattr(getattr(env_cfg, "events", None), "arm_friction", None)
    if event is None:
        return None
    return {"ranges_nm": [list(pair) for pair in event.params["ranges_nm"]], "model": "coulomb_static_equals_dynamic",
            "writer": "newton_joint_friction_mujoco_dof_frictionloss", "viscous": "asset_passive_damping",
            "distribution": "uniform_independent_per_joint", "schedule": "per_env_startup",
            "nominal_nm": list(FR3_FRICTION_NM), "critic_context": None, "playback": "nominal",
            "continuation_restore": "the_stored_episodes_friction_for_the_restored_episode_then_the_environments_own"}


def restore_nominal_arm_friction(env: ManagerBasedEnv) -> None:
    """Playback: the nominal arm joint friction, whatever the training run drew."""
    term = getattr(env, "_arm_friction_randomization", None)
    if term is not None:
        term.restore_nominal(env)


__all__ = ["TRAINING_ARM_FRICTION_RANGES_NM", "ArmFrictionRandomization", "arm_friction_contract",
           "arm_friction_event", "restore_nominal_arm_friction"]
