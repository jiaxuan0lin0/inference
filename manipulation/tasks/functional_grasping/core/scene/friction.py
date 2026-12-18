from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from manipulation.robots import SHARPA_DISTAL_PHALANX_BODY_NAMES, SHARPA_FINGERTIP_CONTACT_BODY_NAMES
from manipulation.robots.fr3_sharpa_geometry import FR3_ARM_BODY_NAMES

from . import physics_draws

"""Friction randomization: one factor per environment for each of four surfaces, drawn at startup.

* ``hand_pad`` - the five fingertip elastomer pads and, on each distal phalanx, the rigid piece of its shell under the
  pad (scripts/functional_grasping/build_sharpa_hifi_colliders.py: spawned with the pads' friction, user 12-18 - the real
  hand's silicone covers it);
* ``hand_shell`` - every other hand collider (Sharpa's metal and gray-skin hulls of the palm and fingers);
* ``object`` - the object's colliders;
* ``table`` - the table top.

The FR3-mounted hand's arm links and bracket keep their spawned materials (no hand surface). Playback restores every
spawned material (``restore_nominal_friction``).

Each factor scales the surface's static and dynamic friction; every shape keeps its restitution and its compliant contact
stiffness and damping (the fingertip pads' compliance), written through the PhysX tensor API's compliant material setter
(the plain material setter makes materials without compliant damping: written once, a 280 / 20 pad became an undamped
spring, logs/analysis/torsion_probe_20261215 material_setter). A contact's friction is the
average of its two surfaces' values (the materials' combine mode). The factors are uniform in their ranges and
take one of ``levels`` evenly spaced values: PhysX holds at most 64000 distinct materials per scene, so a continuous
value per environment and shape (8192 environments x some 40 shapes) would exceed it; 64 levels over x0.5-2 are
0.024 apart. The critic reads the four log factors (core/scene/physics_context.py); the actor never does. A
continuation-pool restore writes the stored episode's factors into the restoring environment (core/scene/physics_draws.py)
for the restored episode only: the environment's next native episode gets its own draw back (physics_draws.revert).
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


SURFACES = ("hand_pad", "hand_shell", "object", "table")
# User 12-15: every surface x0.5-2, drawn uniformly (Sharpa's sharpa-rl-lab and WM-Craftnet draw U(0.5, 2) too) around
# the spawned materials (the hand's: metal 0.1, gray skin 0.6, pads and the shells under them 0.8; the objects' 0.5,
# core/scene/materials.OBJECT_FRICTION, user 12-18; the table's 0.5).
TRAINING_FRICTION_RANGES = {"hand_pad": (0.5, 2.0), "hand_shell": (0.5, 2.0), "object": (0.5, 2.0), "table": (0.5, 2.0)}
FRICTION_LEVELS = 64
# PhysX's per-scene limit is 64000 materials; the tensor API reuses one material per distinct (static, dynamic,
# restitution) value (8192 environments, 11-10: 128 / 65 / 64 distinct hand / object / table values, no limit
# warning). The draw refuses a scene whose distinct values exceed this budget (a scale-up with more objects per
# process or more levels) instead of letting shapes fall back to the default material.
MATERIAL_BUDGET = 60000


def friction_levels(low: float, high: float, levels: int) -> torch.Tensor:
    """The ``levels`` evenly spaced factors from ``low`` to ``high`` (both included)."""
    if levels == 1 or low == high:
        return torch.tensor([float(low)])
    return torch.linspace(float(low), float(high), levels, dtype=torch.float64).float()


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
        # Each asset's spawned compliant stiffness and damping (N, S, 2) and combine modes (N, S, 3: friction - average
        # on every project surface - stiffness, damping), CPU.
        self._compliant = {}
        self._combine = {}
        # Each asset's current materials (CPU, every environment): the nominal ones with the factors applied.
        self._materials = {}
        env._friction_randomization = self
        # A continuation-pool restore carries the episode's factors (core/scene/physics_draws.py).
        self.draw_key = "friction"
        self.draw_fields = {"factors": self.factors}
        self._env_ref = env
        physics_draws.register(env, self)

    def _hand_columns(self, robot, nominal: torch.Tensor, compliant: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The robot's (pad, shell) shape masks from its spawned materials ``nominal`` (N, S, 3) and compliance
        ``compliant`` (N, S, 2; a rigid shape's stiffness 0): the pad class is the fingertip pads' shapes (compliant,
        one friction) and, on each distal phalanx, its one rigid shape spawned with the pads' friction (the shell's piece
        under the pad); the shell class every other shape but the FR3 arm's (its links and the bracket,
        FR3_ARM_BODY_NAMES: in neither)."""
        counts = _shapes_per_body(robot)
        names = list(robot.body_names)
        pads, distal, arm = (set(SHARPA_FINGERTIP_CONTACT_BODY_NAMES), set(SHARPA_DISTAL_PHALANX_BODY_NAMES),
                             set(FR3_ARM_BODY_NAMES))
        if not pads <= set(names) or not distal <= set(names):
            raise ValueError("The fingertip pad or distal phalanx bodies are missing from the robot.")
        body = torch.repeat_interleave(torch.arange(len(names)), torch.tensor(counts))
        member = lambda group: torch.tensor([names[b] in group for b in body.tolist()], dtype=torch.bool)  # noqa: E731
        on_pad, on_distal, on_arm = member(pads), member(distal), member(arm)
        friction, stiffness = nominal[0, :, 0], compliant[0, :, 0]
        pad_friction = friction[on_pad].unique()
        if len(pad_friction) != 1 or not bool((stiffness[on_pad] > 0.0).all()):
            raise ValueError(f"The fingertip pads need one friction and compliant contact; got {pad_friction.tolist()}.")
        under_pad = on_distal & (friction == pad_friction) & (stiffness == 0.0)
        per_distal = torch.bincount(body[under_pad], minlength=len(names))[[names.index(n) for n in sorted(distal)]]
        if not bool((per_distal == 1).all()):
            raise ValueError("Every distal phalanx needs exactly one rigid shape at the pads' friction (its shell under "
                             f"the pad); found {per_distal.tolist()} on {sorted(distal)}.")
        pad_mask = on_pad | under_pad
        shell_mask = ~pad_mask & ~on_arm
        if not shell_mask.any():
            raise ValueError("No collision shape belongs to a hand shell.")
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

    def _set(self, key: str, view, ids: torch.Tensor) -> None:
        """Write the current materials of the environments ``ids`` (CPU) through the compliant material setter: the
        friction columns of ``_materials`` with every shape's spawned compliant stiffness and damping and combine modes
        (a rigid shape is written with stiffness 0, damping 0)."""
        import warp as wp

        data = torch.cat((self._materials[key][..., :2], self._compliant[key]), dim=-1).contiguous()
        view.set_compliant_material_properties(wp.from_torch(data, dtype=wp.float32),
                                               wp.from_torch(self._combine[key], dtype=wp.uint8),
                                               wp.from_torch(ids.to(torch.int32), dtype=wp.int32))

    def _write(self, env: ManagerBasedEnv, ids: torch.Tensor, draws: dict) -> tuple:
        """The materials of the environments ``ids`` (CPU int64) from their factors ``draws`` (surface -> (len(ids),)
        CPU): each nominal friction times its surface's factor, written through the PhysX tensor API (CPU) with every
        shape's compliant stiffness and damping kept. The FR3 arm's links and bracket keep their spawned materials."""
        import warp as wp

        robot, obj, table = env.scene["robot"], env.scene["object"], env.scene["table"]
        writes = (("robot", robot), ("object", obj), ("table", table))
        for key, asset in writes:
            view = asset.root_view
            if key not in self._nominal:
                self._nominal[key] = wp.to_torch(view.get_material_properties()).clone().cpu()
                compliant, combine = view.get_compliant_material_properties()
                compliant = wp.to_torch(compliant).clone().cpu()
                # A rigid shape reads stiffness inf and is written as stiffness 0, PhysX's rigid value: written back,
                # inf made the GPU physics step 6x slower at 2048 environments (logs/analysis/hifi_hand_20261216).
                compliant[..., 0] = torch.where(torch.isinf(compliant[..., 0]), 0.0, compliant[..., 0])
                self._compliant[key] = compliant
                combine = wp.to_torch(combine).clone().cpu()
                # Friction combine "average" on every surface (the project's materials and PhysX's default material).
                self._combine[key] = torch.cat((torch.zeros_like(combine[..., :1]), combine), dim=-1).contiguous()
                self._materials[key] = self._nominal[key].clone()
            nominal, materials = self._nominal[key], self._materials[key]
            if key == "robot":
                if "pads" not in self._nominal:
                    self._nominal["pads"], self._nominal["shells"] = self._hand_columns(robot, nominal,
                                                                                        self._compliant[key])
                for mask, name in ((self._nominal["pads"], "hand_pad"), (self._nominal["shells"], "hand_shell")):
                    rows = (ids[:, None], mask.nonzero().flatten()[None, :])
                    materials[(*rows, slice(0, 2))] = nominal[(*rows, slice(0, 2))] * draws[name].view(-1, 1, 1)
            else:
                materials[ids, :, :2] = nominal[ids, :, :2] * draws[key].view(-1, 1, 1)
            self._set(key, view, ids)
        return writes

    def restore_device(self, ids: torch.Tensor) -> torch.Tensor:
        """The restored environments' factors (the records are set): no device-side simulator buffer."""
        return self.factors[ids]

    def restore_host(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        self._write(self._env_ref, ids, {name: values[:, column] for column, name in enumerate(SURFACES)})

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Every environment's spawned materials (compliance kept) and unit factors (playback)."""
        if not self._nominal:
            return
        index = torch.arange(env.num_envs)
        for key in ("robot", "object", "table"):
            self._materials[key] = self._nominal[key].clone()
            self._set(key, env.scene[key].root_view, index)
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
            "levels": int(event.params["levels"]), "distribution": "uniform_levels",
            "schedule": "per_environment_at_startup",
            "continuation_restore": "the_stored_episodes_factors_for_the_restored_episode_then_the_environments_own",
            "applies_to": "static_and_dynamic_friction",
            "writer": "physx_compliant_material_setter_keeping_each_shapes_compliant_stiffness_damping_friction_combine_average",
            "combine": "average_of_the_two_surfaces",
            "robot_bodies": "hand_pads_with_the_distal_shells_under_them_and_hand_shells_fr3_arm_and_bracket_spawned",
            "playback": "spawned"}


__all__ = ["FRICTION_LEVELS", "MATERIAL_BUDGET", "FrictionRandomization", "SURFACES", "TRAINING_FRICTION_RANGES",
           "friction_contract", "friction_event", "friction_factors", "friction_levels", "restore_nominal_friction"]
