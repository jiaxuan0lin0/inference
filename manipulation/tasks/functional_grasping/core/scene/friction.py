from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from manipulation.robots import SHARPA_FINGERTIP_CONTACT_BODY_NAMES
from manipulation.robots.fr3_sharpa_geometry import FR3_ARM_BODY_NAMES

from . import physics_draws

"""Friction randomization: one factor per environment for each of four surfaces, drawn at startup.

* ``hand_pad`` - the five fingertip elastomer pads;
* ``hand_shell`` - every other hand collider (palm and finger shells, the hard distal shells);
* ``object`` - the object's colliders;
* ``table`` - the table top.

The FR3-mounted hand's arm links and bracket keep their spawned materials (no hand surface). Playback restores every
spawned material (``restore_nominal_friction``).

Each factor scales the surface's static and dynamic friction (restitution unchanged); a contact's friction is the
average of its two surfaces' values (the materials' combine mode). The factors are log-uniform in their ranges and
take one of ``levels`` log-spaced values: PhysX holds at most 64000 distinct materials per scene, so a continuous
value per environment and shape (8192 environments x some 40 shapes) would exceed it; 64 levels over x0.5-2 differ by
2.2 % per step. The critic reads the four log factors (core/scene/physics_context.py); the actor never does. A
continuation-pool restore writes the stored episode's factors into the restoring environment (core/scene/physics_draws.py)
for the restored episode only: the environment's next native episode gets its own draw back (physics_draws.revert).
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


SURFACES = ("hand_pad", "hand_shell", "object", "table")
# User 11-10 ("摩擦随机化可以"): hand pads and shells x0.6-2, object and table x0.5-2.
TRAINING_FRICTION_RANGES = {"hand_pad": (0.6, 2.0), "hand_shell": (0.6, 2.0), "object": (0.5, 2.0), "table": (0.5, 2.0)}
FRICTION_LEVELS = 64
# PhysX's per-scene limit is 64000 materials; the tensor API reuses one material per distinct (static, dynamic,
# restitution) value (8192 environments, 11-10: 128 / 65 / 64 distinct hand / object / table values, no limit
# warning). The draw refuses a scene whose distinct values exceed this budget (a scale-up with more objects per
# process or more levels) instead of letting shapes fall back to the default material.
MATERIAL_BUDGET = 60000


def friction_levels(low: float, high: float, levels: int) -> torch.Tensor:
    """The ``levels`` log-spaced factors from ``low`` to ``high`` (both included)."""
    if levels == 1 or low == high:
        return torch.tensor([float(low)])
    return torch.exp(torch.linspace(math.log(low), math.log(high), levels, dtype=torch.float64)).float()


def _shapes_per_body(asset) -> list[int]:
    """Collision shapes of every articulation link, in the view's shape order (IsaacLab's material term parses them
    the same way: the articulation view gives no direct shape-to-body map)."""
    counts = [asset._physics_sim_view.create_rigid_body_view(path).max_shapes for path in asset.root_view.link_paths[0]]
    if sum(counts) != asset.root_view.max_shapes:
        raise ValueError(f"Parsed {sum(counts)} hand shapes; the view holds {asset.root_view.max_shapes}.")
    return counts


class FrictionRandomization(ManagerTermBase):
    """Startup event: the four friction factors per environment (``factors``, (N, 4) in ``SURFACES`` order; 1 without
    the event) written into the shapes' materials through the PhysX tensor API."""

    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        ranges = cfg.params["ranges"]
        if set(ranges) != set(SURFACES):
            raise ValueError(f"Friction ranges need exactly {SURFACES}; got {sorted(ranges)}.")
        for name in SURFACES:
            low, high = (float(v) for v in ranges[name])
            if not 0.0 < low <= high or not math.isfinite(high):
                raise ValueError(f"The {name} friction range needs 0 < low <= high; got {(low, high)}.")
        levels = int(cfg.params["levels"])
        if levels < 1:
            raise ValueError("At least one friction level is needed.")
        self.levels = {name: friction_levels(*(float(v) for v in ranges[name]), levels) for name in SURFACES}
        self.factors = torch.ones(env.num_envs, len(SURFACES), device=env.device)
        self.drawn = False
        self._nominal = {}
        # Each asset's current materials (CPU, every environment): the nominal ones with the factors applied.
        self._materials = {}
        env._friction_randomization = self
        # A continuation-pool restore carries the episode's factors (core/scene/physics_draws.py).
        self.draw_key = "friction"
        self.draw_fields = {"factors": self.factors}
        self._env_ref = env
        physics_draws.register(env, self)

    def _hand_columns(self, robot) -> tuple[torch.Tensor, torch.Tensor]:
        """The robot's (pad, shell) shape masks: the fingertip pads' shapes and every other shape but the FR3 arm's
        (its links and the bracket, FR3_ARM_BODY_NAMES: in neither)."""
        counts = _shapes_per_body(robot)
        names = list(robot.body_names)
        pads, arm = set(SHARPA_FINGERTIP_CONTACT_BODY_NAMES), set(FR3_ARM_BODY_NAMES)
        if not pads <= set(names):
            raise ValueError("The fingertip pad bodies are missing from the robot.")
        pad_mask = torch.zeros(sum(counts), dtype=torch.bool)
        shell_mask = torch.zeros_like(pad_mask)
        start = 0
        for name, count in zip(names, counts):
            pad_mask[start:start + count] = name in pads
            shell_mask[start:start + count] = name not in pads and name not in arm
            start += count
        if not pad_mask.any() or not shell_mask.any():
            raise ValueError("No collision shape belongs to a fingertip pad or a hand shell.")
        return pad_mask, shell_mask

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, ranges, levels) -> None:
        import warp as wp

        n = env.num_envs
        ids = torch.arange(n) if env_ids is None else env_ids.cpu().long()
        draws = {name: self.levels[name][torch.randint(len(self.levels[name]), (len(ids),))] for name in SURFACES}
        for column, name in enumerate(SURFACES):
            self.factors[ids.to(self.factors.device), column] = draws[name].to(self.factors.device)
        writes = self._write(env, ids, draws)
        distinct = torch.cat([wp.to_torch(asset.root_view.get_material_properties()).cpu().reshape(-1, 3)
                              for _, asset in writes]).unique(dim=0).shape[0]
        self.distinct_materials = int(distinct)
        if distinct > MATERIAL_BUDGET:
            raise RuntimeError(f"{distinct} distinct friction materials exceed the budget {MATERIAL_BUDGET} (PhysX holds "
                               "64000 per scene): fewer levels or fewer objects per process.")
        print(f"[INFO] Friction randomization: {distinct} distinct materials in this process.", flush=True)
        self.drawn = True

    def _write(self, env: ManagerBasedEnv, ids: torch.Tensor, draws: dict) -> tuple:
        """The materials of the environments ``ids`` (CPU int64) from their factors ``draws`` (surface -> (len(ids),)
        CPU): each nominal friction times its surface's factor, written through the PhysX tensor API (CPU). The FR3
        arm's links and bracket keep their spawned materials."""
        import warp as wp

        robot, obj, table = env.scene["robot"], env.scene["object"], env.scene["table"]
        writes = (("robot", robot), ("object", obj), ("table", table))
        for key, asset in writes:
            view = asset.root_view
            if key not in self._nominal:
                self._nominal[key] = wp.to_torch(view.get_material_properties()).clone().cpu()
                self._materials[key] = self._nominal[key].clone()
            nominal, materials = self._nominal[key], self._materials[key]
            if key == "robot":
                if "pads" not in self._nominal:
                    self._nominal["pads"], self._nominal["shells"] = self._hand_columns(robot)
                for mask, name in ((self._nominal["pads"], "hand_pad"), (self._nominal["shells"], "hand_shell")):
                    rows = (ids[:, None], mask.nonzero().flatten()[None, :])
                    materials[(*rows, slice(0, 2))] = nominal[(*rows, slice(0, 2))] * draws[name].view(-1, 1, 1)
            else:
                materials[ids, :, :2] = nominal[ids, :, :2] * draws[key].view(-1, 1, 1)
            index = ids.to(torch.int32)
            view.set_material_properties(wp.from_torch(materials, dtype=wp.float32), wp.from_torch(index, dtype=wp.int32))
        return writes

    def restore_device(self, ids: torch.Tensor) -> torch.Tensor:
        """The restored environments' factors (the records are set): no device-side simulator buffer."""
        return self.factors[ids]

    def restore_host(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        self._write(self._env_ref, ids, {name: values[:, column] for column, name in enumerate(SURFACES)})

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Every environment's spawned materials and unit factors (playback)."""
        import warp as wp

        if not self._nominal:
            return
        index = torch.arange(env.num_envs, dtype=torch.int32)
        for key in ("robot", "object", "table"):
            self._materials[key] = self._nominal[key].clone()
            env.scene[key].root_view.set_material_properties(
                wp.from_torch(self._materials[key], dtype=wp.float32), wp.from_torch(index, dtype=wp.int32))
        self.factors.fill_(1.0)


def restore_nominal_friction(env: ManagerBasedEnv) -> None:
    """Playback: the spawned materials, whatever the training run drew."""
    term = getattr(env, "_friction_randomization", None)
    if term is not None:
        term.restore_nominal(env)


def friction_factors(env: ManagerBasedEnv) -> torch.Tensor:
    """(N, 4) each environment's friction factors in ``SURFACES`` order: the startup draw, or ones without one."""
    term = getattr(env, "_friction_randomization", None)
    if term is None:
        return torch.ones(env.num_envs, len(SURFACES), device=env.device)
    return term.factors


def friction_event(ranges=None, levels: int = FRICTION_LEVELS):
    from isaaclab.managers import EventTermCfg

    ranges = TRAINING_FRICTION_RANGES if ranges is None else ranges
    return EventTermCfg(func=FrictionRandomization, mode="startup",
                        params={"ranges": {name: tuple(float(v) for v in ranges[name]) for name in SURFACES},
                                "levels": int(levels)})


def friction_contract(env_cfg) -> dict | None:
    event = getattr(getattr(env_cfg, "events", None), "friction", None)
    if event is None:
        return None
    return {"surfaces": list(SURFACES), "ranges": {name: [float(v) for v in event.params["ranges"][name]] for name in SURFACES},
            "levels": int(event.params["levels"]), "distribution": "log_uniform_levels",
            "schedule": "per_environment_at_startup",
            "continuation_restore": "the_stored_episodes_factors_for_the_restored_episode_then_the_environments_own",
            "applies_to": "static_and_dynamic_friction",
            "combine": "average_of_the_two_surfaces", "robot_bodies": "hand_pads_and_hand_shells_fr3_arm_and_bracket_spawned",
            "playback": "spawned"}


__all__ = ["FRICTION_LEVELS", "MATERIAL_BUDGET", "FrictionRandomization", "SURFACES", "TRAINING_FRICTION_RANGES",
           "friction_contract", "friction_event", "friction_factors", "friction_levels", "restore_nominal_friction"]
