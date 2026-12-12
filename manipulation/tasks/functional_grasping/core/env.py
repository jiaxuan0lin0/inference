from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.envs import ManagerBasedRLEnv

"""The task environment of every registration: Isaac Lab's manager-based RL environment with typed channels.

``frozen_action_mask`` is the place search's action freeze (the terminal frozen-command verification,
mdp/place_verification.py): every environment in a verification hold acts with zeros. ``smoothness_lanes`` is the hand
mean high-pass's noise-free lanes (core/rl/smoothness_lanes.py, bound by their constructor during the runner's
construction): the reset's target slots and outcome filter, the course's gate rows, the continuation pools, the balanced
failure and the episode logs read it to leave those lanes out. The dataset-object catalog (object_catalog.object_catalog)
is kept here once built. All stay ``None`` until bound, so without them the environment steps exactly as Isaac Lab's.

The tools build it directly: ``FunctionalGraspingEnv(cfg=cfg)`` is the environment ``gym.make(task, cfg=cfg).unwrapped``
returns, without gym's ``spec`` record. They import this module with the app running: Isaac Lab's environment module
needs it.
"""


if TYPE_CHECKING:
    from isaaclab.envs.common import VecEnvStepReturn

    from manipulation.tasks.functional_grasping.core.rl.smoothness_lanes import SmoothnessLanes
    from manipulation.tasks.functional_grasping.core.scene.object_catalog import (
        ObjectCatalog,
    )


# PhysX contact patches per environment the GPU buffer holds (the stages' 524288 at 8192 environments per GPU).
PATCHES_PER_ENV = 64


def disable_physx_profile_stats() -> None:
    """Turn omni.physx's custom profiling off for this process (before the first scene is built).

    omni.physx 110.1.13 (libomni.physx.plugin.so, the same file in the stock and the patched-PhysX venv) records
    profile zones by default: each PhysXReplicator::replicate task - run in parallel on carb.tasking workers during the
    GPU stage attach of a replicated scene (Isaac Lab's physx_replicate; our heterogeneous clone runs one per object
    prototype) - ends with an unlocked push_back into one global {zone, ms} vector. Two workers growing it at once free
    a buffer the other still uses: "double free or corruption (!prev)" or a corrupted tcache a later malloc trips on
    ("malloc(): unaligned tcache chunk detected"), right after "Replicate physics: True". Measured on sutai (FR3
    AdjustOnTable, 128 environments, 11-26): 8 / 143 default builds aborted (7 / 88 sequential), 0 / 72 with the
    profiling off (Fisher one-sided p = 0.036); 7 of the 14 heap-abort cores since 11-23 die in that vector's growth,
    the others are later detections of the same corruption; the 4-rank plan-C smoke of 11-26 00:46 died the same way.
    Nothing reads the profile stats; with them off the built and stepped state is bit-identical (state sha256 after the
    reset and 5 steps) and the build takes the same time."""

    from omni.physx import get_physx_benchmarks_interface

    get_physx_benchmarks_interface().enable_profile(False)


class FunctionalGraspingEnv(ManagerBasedRLEnv):
    """``ManagerBasedRLEnv`` whose step first applies the place search's action freeze (``frozen_action_mask``)."""

    # (num_envs,) bool: the environments whose action this step is replaced by zeros. The place search's task-state term
    # binds its verification's hold flag (PlaceVerification.active, updated in place) at its first process_actions call,
    # inside the first step's action processing: the first step is never frozen, and every later step reads the flag
    # as the previous step left it.
    frozen_action_mask: torch.Tensor | None = None
    # The smoothness lanes (core/rl/smoothness_lanes.SmoothnessLanes), bound after the initial reset.
    smoothness_lanes: SmoothnessLanes | None = None
    # The scene's dataset-object catalog, under object_catalog.CATALOG_ATTRIBUTE: object_catalog() builds it at its
    # first call and keeps it here; False for the single DexCube.
    _object_catalog: ObjectCatalog | bool | None = None

    def __init__(self, cfg, *args, **kwargs):
        # Every environment build (training, playback and recording, the check tools) passes here after the app is up
        # and before the scene exists: the PhysX profiling race of the replicated attach is off (see the function).
        disable_physx_profile_stats()
        from manipulation.tasks.functional_grasping.core.env_cfg import ensure_configured_targets
        ensure_configured_targets(cfg)
        # The PhysX contact-patch buffer holds PATCHES_PER_ENV patches per environment (the stages' 524288 for 8192
        # environments per GPU): raised with the per-GPU environment count, never lowered (11-19, more environments).
        physics = cfg.sim.physics
        physics.gpu_max_rigid_patch_count = max(physics.gpu_max_rigid_patch_count, PATCHES_PER_ENV * cfg.scene.num_envs)
        # The dataset objects' variants by the object-balanced strategy (core/scene/clone_strategy.py; the user 11-25).
        from manipulation.tasks.functional_grasping.core.scene.clone_strategy import (ObjectBalancedClone,
                                                                                      object_balanced_cloning,
                                                                                      scene_training_lanes)
        slots = tuple(getattr(cfg, "object_spawn_slots", ()))
        keys = tuple(getattr(cfg, "object_keys", ()))
        # The runner's training lanes (cfg.smoothness_lanes, bound from the agent by train.py; the runner checks its
        # layout against them): every object on one of them.
        reserve = scene_training_lanes(cfg)
        quotas = tuple(getattr(cfg, "object_lane_quotas", ())) or None
        strategy = (ObjectBalancedClone(tuple(keys[slot] for slot in slots), reserve, quotas) if len(slots) > 1
                    else None)
        with object_balanced_cloning(strategy):
            super().__init__(cfg, *args, **kwargs)
        self.clone_training_lanes = None if strategy is None else reserve

    def load_managers(self) -> None:
        """Isaac Lab's managers, then their resets (and the termination rows) without host synchronizations
        (core/sync_free_managers.py; the same buffers and logged values)."""
        super().load_managers()
        from manipulation.tasks.functional_grasping.core import sync_free_managers

        sync_free_managers.install(self)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """With the freeze bound, the frozen environments' actions are zeros before the action manager splits them over
        its terms (frozen_action), so the base and hand terms compose zero increments on their held commands (the base
        pose command, the hand joint targets and the feed-forward torques stay) and every action-reading term sees the
        zeros."""
        if self.frozen_action_mask is not None:
            action = self.frozen_action(action)
        return super().step(action)

    def frozen_action(self, action: torch.Tensor) -> torch.Tensor:
        """The freeze: zeros for the frozen environments' actions, and every action term's command filter
        (core/control/command_filter.py) of those environments at rest - a zero request alone is no freeze through the
        filter (its executed request would decay w (1 - w)^k, moving the held q* and tau_ff); with both zero the executed
        increment is exactly zero and the held commands stay (Codex review r20, 11-23)."""
        # On the environment's device first, then the mask; the base step's own .to(device) is then a no-op.
        action = action.to(self.device)
        mask = self.frozen_action_mask.unsqueeze(-1)
        for term in self.action_manager._terms.values():
            command_filter = getattr(term, "command_filter", None)
            if command_filter is not None:
                for value in command_filter.channels().values():
                    value.masked_fill_(mask, 0.0)
        return torch.where(mask, torch.zeros_like(action), action)

    def _reset_idx(self, env_ids):
        """Isaac Lab's reset; with smoothness lanes bound, the reward and termination managers' episode logs describe
        the training lanes only: ``Episode_Reward/*`` is the mean episode sum of the training lanes among ``env_ids``
        (absent when none of them resets), ``Episode_Termination/*`` the share over the training lanes' last
        episodes. Every lane's state resets as before."""
        lanes = self.smoothness_lanes
        if lanes is None:
            return super()._reset_idx(env_ids)
        from manipulation.tasks.functional_grasping.core.rl.smoothness_lanes import training_episode_logs

        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        training = ids[ids < lanes.first]
        # The training lanes' episode sums, before the reward manager's reset clears them.
        sums = {key: value[training] for key, value in self.reward_manager._episode_sums.items()}
        result = super()._reset_idx(env_ids)
        terminations = self.termination_manager
        training_episode_logs(self.extras["log"], sums, self.max_episode_length_s,
                              terminations._last_episode_dones[: lanes.first], terminations._term_names)
        return result


__all__ = ['FunctionalGraspingEnv']

