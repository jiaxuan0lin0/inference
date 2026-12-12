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
term; the nominal friction (FR3_FRICTION_NM, playback) is 0. The friction is PhysX's articulation joint friction (Isaac
Sim 5+ / PhysX 5: static and dynamic friction efforts - a torque in N m for a revolute joint - and a viscous
coefficient, Isaac Lab's write_joint_friction_coefficient_to_sim_index), a model property PhysX takes on the host:
written once at startup and by playback's restore, never at a reset. ``friction_nm`` (N, 7) holds the draws, one tensor.
A continuation-pool restore installs the stored episode's friction in the restoring environment (core/scene/
physics_draws.py: the articulation's device copies, then PhysX from host copies within the restore's one host
transfer) for the restored episode only: the environment's next native episode gets its own back (physics_draws.revert).
Neither the actor nor the critic reads them; the hand's joints are unchanged.
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# User 11-20: the arm's residual Coulomb friction after the robot's own compensation [N m], per joint (low, high).
TRAINING_ARM_FRICTION_RANGES_NM: tuple[tuple[float, float], ...] = ((0.0, 1.2),) * 4 + ((0.0, 0.8),) * 3


class ArmFrictionRandomization(ManagerTermBase):
    """Startup event: the per-environment arm joint friction (``friction_nm``, (N, 7) [N m]; the nominal friction
    without the event) written into PhysX."""

    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        ranges = torch.tensor(cfg.params["ranges_nm"], dtype=torch.float32)
        if ranges.shape != (len(FR3_JOINT_NAMES), 2) or bool((ranges[:, 0] < 0.0).any()) or bool(
                (ranges[:, 0] > ranges[:, 1]).any()):
            raise ValueError(f"The arm friction needs 0 <= low <= high per FR3 joint; got {ranges.tolist()}.")
        self._ranges = ranges.to(env.device)
        self._nominal = torch.tensor(FR3_FRICTION_NM, dtype=torch.float32, device=env.device)
        self.friction_nm = self._nominal.expand(env.num_envs, len(FR3_JOINT_NAMES)).clone()
        self.drawn = False
        env._arm_friction_randomization = self
        # A continuation-pool restore carries the episode's friction (core/scene/physics_draws.py).
        self.draw_key = "arm_friction"
        self.draw_fields = {"friction_nm": self.friction_nm}
        self._host = None
        physics_draws.register(env, self)

    def write(self, env_ids: torch.Tensor | None = None) -> None:
        """Write ``friction_nm`` of the environments ``env_ids`` (all: None) into PhysX: static = dynamic friction, no
        viscous friction (a host-side model write)."""
        robot = self._env.scene["robot"]
        arm_ids = robot.find_joints(list(FR3_JOINT_NAMES), preserve_order=True)[0]
        values = (self.friction_nm if env_ids is None else self.friction_nm[env_ids]).contiguous()
        robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=values, joint_dynamic_friction_coeff=values,
            joint_viscous_friction_coeff=torch.zeros_like(values), joint_ids=arm_ids, env_ids=env_ids)
        # What a restore writes from: the arm's joint ids (device and host) and the host copy of PhysX's friction
        # properties (static, dynamic, viscous per environment and joint).
        import warp as wp

        self._arm_ids = (torch.tensor(arm_ids, device=self._env.device), torch.tensor(arm_ids))
        self._host = wp.to_torch(robot.root_view.get_dof_friction_properties()).clone()

    def restore_device(self, ids: torch.Tensor) -> torch.Tensor:
        """The restored environments' friction (the record is set) into the articulation's device copies; the
        (len(ids), 7) values for the PhysX write."""
        data = self._env.scene["robot"].data
        values = self.friction_nm[ids]
        rows, joints = ids[:, None], self._arm_ids[0][None, :]
        data.joint_friction_coeff.torch[rows, joints] = values
        data.joint_dynamic_friction_coeff.torch[rows, joints] = values
        data.joint_viscous_friction_coeff.torch[rows, joints] = 0.0
        return values

    def restore_host(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        import warp as wp

        rows, joints = ids[:, None], self._arm_ids[1][None, :]
        self._host[rows, joints, 0] = values
        self._host[rows, joints, 1] = values
        self._host[rows, joints, 2] = 0.0
        self._env.scene["robot"].root_view.set_dof_friction_properties(
            wp.from_torch(self._host, dtype=wp.float32), indices=wp.from_torch(ids.to(torch.int32), dtype=wp.int32))

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, ranges_nm) -> None:
        low, high = self._ranges[:, 0], self._ranges[:, 1]
        self.friction_nm.copy_(low + (high - low) * torch.rand_like(self.friction_nm))
        self.write()
        self.drawn = True

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Back to the nominal friction in every environment (playback)."""
        self.friction_nm.copy_(self._nominal.expand_as(self.friction_nm))
        self.write()


def arm_friction_event(ranges_nm=TRAINING_ARM_FRICTION_RANGES_NM):
    from isaaclab.managers import EventTermCfg

    return EventTermCfg(func=ArmFrictionRandomization, mode="startup",
                        params={"ranges_nm": tuple((float(low), float(high)) for low, high in ranges_nm)})


def arm_friction_contract(env_cfg) -> dict | None:
    event = getattr(getattr(env_cfg, "events", None), "arm_friction", None)
    if event is None:
        return None
    return {"ranges_nm": [list(pair) for pair in event.params["ranges_nm"]], "model": "coulomb_static_equals_dynamic",
            "viscous": 0.0, "distribution": "uniform_independent_per_joint", "schedule": "per_env_startup",
            "nominal_nm": list(FR3_FRICTION_NM), "critic_context": None, "playback": "nominal",
            "continuation_restore": "the_stored_episodes_friction_for_the_restored_episode_then_the_environments_own"}


def restore_nominal_arm_friction(env: ManagerBasedEnv) -> None:
    """Playback: the nominal arm joint friction, whatever the training run drew."""
    term = getattr(env, "_arm_friction_randomization", None)
    if term is not None:
        term.restore_nominal(env)


__all__ = ["TRAINING_ARM_FRICTION_RANGES_NM", "ArmFrictionRandomization", "arm_friction_contract",
           "arm_friction_event", "restore_nominal_arm_friction"]
