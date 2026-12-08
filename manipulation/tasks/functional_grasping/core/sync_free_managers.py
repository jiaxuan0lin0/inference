"""Isaac Lab's reward, termination, action and event managers and the scene sensors' resets without host synchronizations.

Every reset step (most control steps at 9216 environments) Isaac Lab writes Python numbers into indexed rows
(``buffer[env_ids] = 0.0``: a pageable host-to-device copy and a stream synchronization per statement, see
manipulation/tensor_rows.py), reads every termination share with ``.item()``, and every step selects the rows a
termination fired in with ``nonzero``: about 68 synchronizations per control step. Isaac Lab's reset selection itself (the
``nonzero`` of the reset buffer in ManagerBasedRLEnv.step) and its ``episode_length_buf[env_ids] = 0`` stay. The subclasses
below are Isaac Lab's methods with those statements replaced by ``fill_rows`` (``index_fill_``), a ``torch.where`` and
0-dim tensors; every buffer holds the same bits afterwards and the logged values are the same numbers (core/rl/episode_metrics.metric_totals
reads a tensor value as the float a ``.item()`` returns). ``install`` switches the environment's managers and sensors
after Isaac Lab built them (FunctionalGraspingEnv.load_managers); the managers keep their state and configuration.
"""

from __future__ import annotations

import inspect
import types

import torch
from isaaclab.managers import ActionManager, EventManager, RewardManager, TerminationManager

from manipulation.tensor_rows import fill_rows, row_index


class SyncFreeRewardManager(RewardManager):
    def reset(self, env_ids=None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        rows = row_index(env_ids)
        extras = {}
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self._env.max_episode_length_s
            fill_rows(self._episode_sums[key], rows, 0.0)
        for term_cfg in self._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        return extras


class SyncFreeTerminationManager(TerminationManager):
    def reset(self, env_ids=None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        extras = {}
        last_episode_done_stats = self._last_episode_dones.float().mean(dim=0)
        for i, key in enumerate(self._term_names):
            # A 0-dim tensor instead of .item(): the same float32 value, read on the host at the log.
            extras["Episode_Termination/" + key] = last_episode_done_stats[i]
        for term_cfg in self._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        return extras

    def compute(self) -> torch.Tensor:
        self._truncated_buf[:] = False
        self._terminated_buf[:] = False
        for i, term_cfg in enumerate(self._term_cfgs):
            value = term_cfg.func(self._env, **term_cfg.params)
            if term_cfg.time_out:
                self._truncated_buf |= value
            else:
                self._terminated_buf |= value
            self._term_dones[:, i] = value
        # The environments a term fired in take this step's dones as their last episode's, every other keeps its own
        # (Isaac Lab selects the same rows with nonzero).
        fired = self._term_dones.any(dim=1, keepdim=True)
        self._last_episode_dones.copy_(torch.where(fired, self._term_dones, self._last_episode_dones))
        return self._truncated_buf | self._terminated_buf


class SyncFreeActionManager(ActionManager):
    def reset(self, env_ids=None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        rows = row_index(env_ids)
        fill_rows(self._prev_action, rows, 0.0)
        fill_rows(self._action, rows, 0.0)
        for term in self._terms.values():
            term.reset(env_ids=env_ids)
        return {}


class SyncFreeEventManager(EventManager):
    def apply(self, mode, env_ids=None, dt=None, global_env_step_count=None):
        """Isaac Lab's reset mode for terms applied at every reset (min_step_count_between_reset = 0) with the trigger
        bookkeeping written by fill_rows; every other mode or term configuration runs Isaac Lab's apply."""
        cfgs = self._mode_term_cfgs.get(mode)
        if (mode != "reset" or cfgs is None or global_env_step_count is None or not self._is_scene_entities_resolved
                or any(inspect.isclass(cfg.func) or cfg.min_step_count_between_reset != 0 for cfg in cfgs)):
            return super().apply(mode, env_ids, dt, global_env_step_count)
        if env_ids is None:
            env_ids = slice(None)
        rows = row_index(env_ids)
        for index, term_cfg in enumerate(cfgs):
            fill_rows(self._reset_term_last_triggered_step_id[index], rows, global_env_step_count)
            fill_rows(self._reset_term_last_triggered_once[index], rows, True)
            term_cfg.func(self._env, env_ids, **term_cfg.params)


def _resolve_indices_and_mask(self, env_ids=None, env_mask=None):
    """SensorBase._resolve_indices_and_mask with the reset rows set by index_fill_."""
    if env_ids is None and env_mask is None:
        return self._ALL_ENV_MASK
    if env_mask is not None:
        return env_mask
    self._reset_mask.zero_()
    fill_rows(self._reset_mask_torch, row_index(env_ids), True)
    return self._reset_mask


_MANAGERS = {"reward_manager": (RewardManager, SyncFreeRewardManager),
             "termination_manager": (TerminationManager, SyncFreeTerminationManager),
             "action_manager": (ActionManager, SyncFreeActionManager),
             "event_manager": (EventManager, SyncFreeEventManager)}


def install(env) -> None:
    for name, (base, sync_free) in _MANAGERS.items():
        manager = getattr(env, name, None)
        if type(manager) is base:
            manager.__class__ = sync_free
    for sensor in env.scene.sensors.values():
        if hasattr(sensor, "_resolve_indices_and_mask"):
            sensor._resolve_indices_and_mask = types.MethodType(_resolve_indices_and_mask, sensor)


__all__ = ["SyncFreeActionManager", "SyncFreeEventManager", "SyncFreeRewardManager", "SyncFreeTerminationManager", "install"]
