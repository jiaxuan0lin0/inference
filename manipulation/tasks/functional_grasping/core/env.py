from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv

"""The task environment of every registration: Isaac Lab's manager-based RL environment with typed channels.

``frozen_action_mask`` is the place search's action freeze (the terminal frozen-command verification,
mdp/place_verification.py): every environment in a verification hold acts with zeros. The dataset-object catalog
(object_catalog.object_catalog) is kept here once built. Both stay ``None`` until bound, so without them the environment
steps exactly as Isaac Lab's.

The tools build it directly: ``FunctionalGraspingEnv(cfg=cfg)`` is the environment ``gym.make(task, cfg=cfg).unwrapped``
returns, without gym's ``spec`` record. They import this module with the app running: Isaac Lab's environment module
needs it.
"""


if TYPE_CHECKING:
    from isaaclab.envs.common import VecEnvStepReturn

    from manipulation.tasks.functional_grasping.core.scene.object_catalog import (
        ObjectCatalog,
    )


class FunctionalGraspingEnv(ManagerBasedRLEnv):
    """``ManagerBasedRLEnv`` whose step first applies the place search's action freeze (``frozen_action_mask``)."""

    # (num_envs,) bool: the environments whose action this step is replaced by zeros. The place search's task-state term
    # binds its verification's hold flag (PlaceVerification.active, updated in place) at its first process_actions call,
    # inside the first step's action processing: the first step is never frozen, and every later step reads the flag
    # as the previous step left it.
    frozen_action_mask: torch.Tensor | None = None
    # The scene's dataset-object catalog, under object_catalog.CATALOG_ATTRIBUTE: object_catalog() builds it at its
    # first call and keeps it here; False for the single DexCube.
    _object_catalog: ObjectCatalog | bool | None = None

    def __init__(self, cfg, *args, **kwargs):
        from manipulation.tasks.functional_grasping.core.env_cfg import ensure_configured_targets
        ensure_configured_targets(cfg)
        # The dataset objects' variants by the object-balanced strategy (core/scene/clone_strategy.py; the user 11-25):
        # the scene's clone strategy for this construction only (the configuration keeps its own, serializable one).
        from manipulation.tasks.functional_grasping.core.scene.clone_strategy import ObjectBalancedClone
        slots = tuple(getattr(cfg, "object_spawn_slots", ()))
        keys = tuple(getattr(cfg, "object_keys", ()))
        if slots:
            # The dataset objects' rigid contact material, authored on every variant source: a variant selection copies
            # its source's material, gap and margin into the object's rows (P1, object_collision_props), Isaac Lab's
            # initial one included; nothing is written at reset. From the solver's materials at construction, so a
            # configuration override of them reaches the objects too.
            from manipulation.physics.newton.isaaclab_solver import object_collision_props

            cfg.scene.object.spawn.collision_props = object_collision_props(cfg.sim.physics.solver_cfg.contact_materials)
        quotas = tuple(getattr(cfg, "object_lane_quotas", ())) or None
        strategy = (ObjectBalancedClone(tuple(keys[slot] for slot in slots), quotas=quotas) if len(slots) > 1
                    else None)
        # Every environment's object variant, known before the scene exists: the catalog reads it while the managers'
        # terms are built (object_catalog.env_object_indices_from_clone_plan), before Newton selects the variants.
        num_envs = cfg.scene.num_envs
        self.object_variant_layout = (strategy.layout(num_envs) if strategy is not None
                                      else np.zeros(num_envs, dtype=np.int64))
        clone_cfg = cfg.scene.clone_cfg
        configured = clone_cfg.clone_strategy
        self._selects_object_variants = strategy is not None
        if strategy is not None:
            clone_cfg.clone_strategy = strategy
        try:
            super().__init__(cfg, *args, **kwargs)
        finally:
            clone_cfg.clone_strategy = configured
        # One physics step per sim.step from here on, the resets' direct steps included (_handle_physics_actions).
        self.sim.backend_manager.set_decimation(1)
        if strategy is not None:
            self._check_object_variants()

    def _init_sim(self) -> None:
        """Isaac Lab's construction, with the object variants of ``object_variant_layout`` selected once the solver
        exists: the scene is built in the strategy's sorted order (ObjectBalancedClone), which Isaac Lab also selects in
        ``init_solver``. Registered between the assets' initialization (PHYSICS_READY order 10: the object's variant
        bodies) and the managers' terms (order 20, whose solver-init hooks, e.g. the catalog's mass check, read the
        variants), so the selection is the first solver-init hook: before the initial FK and any graph capture."""
        if self._selects_object_variants:
            from isaaclab.physics import PhysicsEvent

            self.sim.backend_manager.register_callback(self._queue_object_variant_selection,
                                                       PhysicsEvent.PHYSICS_READY, order=15, owner=self)
        super()._init_sim()

    def _queue_object_variant_selection(self, event) -> None:
        self.sim.backend_manager.register_solver_init_callback(self._select_object_variants, owner=self)

    def _select_object_variants(self) -> None:
        """Every environment's layout variant, through the reset's variant write (the variant's colliders, materials and
        authored mass properties), notified to the solver at once as Isaac Lab notifies its initial selection."""
        variants = torch.as_tensor(self.object_variant_layout, dtype=torch.int32, device=self.device)
        self.scene["object"].write_mesh_variant_to_sim(variants)
        self.sim.backend_manager.backend.notify_model_changes()

    def _check_object_variants(self) -> None:
        """Every environment holds the object variant the clone strategy chose: Newton's selected body variants against
        ``object_variant_layout`` (one host read at construction)."""
        selected = self.scene["object"].mesh_variant_ids.torch.to(dtype=torch.long).cpu().numpy()
        layout = self.object_variant_layout
        if selected.shape != layout.shape or (selected != layout).any():
            raise RuntimeError("The object's selected body variants differ from the clone strategy's layout: "
                               f"selected {selected[:32].tolist()}, layout {layout[:32].tolist()}.")

    def _handle_physics_actions(self) -> None:
        """Every physics tick runs between the action terms' applies, as the task needs: the task-state tracker samples
        each tick (contacts, hand over-limit, overloads) at the next tick's apply, and the arm term's gravity
        compensation follows each tick's joint positions. Isaac Lab 3.1 would hand Newton the whole decimation loop
        (the hand's drive is a Newton actuator), which applies the actions once per control step; here one sim.step is
        one physics step (its CUDA graph replayed ``decimation`` times; the backend's decimation is 1 since __init__),
        the task code eager between them."""
        self._physics_handles_actions = False
        self._physics_handles_decimation = False

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """With the freeze bound, the frozen environments' actions are zeros before the action manager splits them over
        its terms (frozen_action), so the base and hand terms compose zero increments on their held commands (the base
        pose command, the hand joint targets and the feed-forward torques stay) and every action-reading term sees the
        zeros.

        ``extras["discards"]``: the environments whose episode the solver fault discarded this step
        (core/newton/solver_health.py; all False without the termination), read by PPO
        (FunctionalGraspingPPO.process_env_step)."""
        from manipulation.tasks.functional_grasping.core.newton.solver_health import fault_mask

        if self.frozen_action_mask is not None:
            action = self.frozen_action(action)
        result = super().step(action)
        self.extras["discards"] = fault_mask(self)
        return result

    def frozen_action(self, action: torch.Tensor) -> torch.Tensor:
        """The freeze: zeros for the frozen environments' actions; the executed hand increments are then exactly zero
        and the held commands stay (no command filter since 2026-12-18)."""
        # On the environment's device first, then the mask; the base step's own .to(device) is then a no-op.
        action = action.to(self.device)
        mask = self.frozen_action_mask.unsqueeze(-1)
        return torch.where(mask, torch.zeros_like(action), action)

    def _reset_idx(self, env_ids):
        """Isaac Lab's reset with environment indices: Isaac Lab 3.1's reset of every environment passes a slice; the
        task's reset terms take environment indices."""
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)[env_ids]
        return super()._reset_idx(env_ids)


__all__ = ['FunctionalGraspingEnv']

