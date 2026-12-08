from __future__ import annotations
import math
import os
from typing import TYPE_CHECKING
import torch
from manipulation.tasks.functional_grasping.core.rl.smoothness_lanes import training_lanes
from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state
from manipulation.tasks.functional_grasping.stages.grasp.course.course import ToleranceCourse
DEFAULT_TRAINING_EMA_ALPHA = 0.5
from collections.abc import Sequence
from isaaclab.managers import ManagerTermBase
from manipulation.tasks.functional_grasping.stages.grasp.course.course import MARGIN_M_SCALE, TICKS_PER_LEVEL, ToleranceCourse
from manipulation.tasks.functional_grasping.stages.grasp.course.course_sync import concatenate_trial_batches
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg

class ToleranceCourseTerm(ManagerTermBase):

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        initial_level = cfg.params.get('initial_level', 0.0)
        task_state = env.cfg.actions.task_state
        margin_rate = task_state.promotion_margin_rate
        self._controller = ToleranceCourse(env.cfg.events.reset_scene.params['selected_target_ids'], initial_level=initial_level, stage_progress_enabled=True, endpoint_margin_rate=margin_rate)
        env.event_manager.get_term_cfg('reset_scene').func.course_cohort = self
        self.continuation_pool = None
        self._rank = int(os.environ.get('RANK', '0'))
        self._distributed_trials = []
        self._episode_serial = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._episode_target = torch.full_like(self._episode_serial, -1)
        self._episode_tick = torch.zeros_like(self._episode_serial)
        self._episode_epoch = torch.zeros_like(self._episode_serial)
        self._episode_registered = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._target_ids = torch.tensor(self._controller.target_ids, dtype=torch.long, device=env.device)
        self._distributed_state_enabled = int(os.environ.get('WORLD_SIZE', '1')) > 1
        self._outcome_ready = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    @property
    def controller(self) -> ToleranceCourse:
        return self._controller

    def state_dict(self) -> dict:
        snapshot = self._controller.state_dict()
        snapshot['state']['batches'] = []
        snapshot['state']['members'] = []
        snapshot['state']['start_serials'] = []
        snapshot['state']['finish_serials'] = []
        return snapshot

    def load_state_dict(self, state: dict) -> None:
        self._controller.load_state_dict(state)
        self._controller.reset_cohort()
        self._distributed_trials.clear()
        self._episode_registered.zero_()
        self._episode_serial.zero_()
        self._outcome_ready.zero_()
        ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        sampler = self._env.event_manager.get_term_cfg('reset_scene').func
        slots = sampler._episode_target_slot[ids]
        targets = slots.new_tensor(sampler._selected_target_ids)[slots.clamp_min(0)]
        targets = torch.where(slots >= 0, targets, targets.new_tensor(self._controller.target_ids[0]))
        self._bind_difficulty(self._env, ids, targets)
        self._episode_target[ids[slots < 0]] = -1

    def reset(self, env_ids: Sequence[int] | None=None) -> None:
        del env_ids

    def prepare_training_update(self) -> None:
        trials, hands = concatenate_trial_batches(self._distributed_trials)
        self._controller.observe_trial_tensor(trials[:, 1:], hands)
        self._distributed_trials.clear()

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice, initial_level: float=0.0) -> dict[str, float]:
        self._validate_immutable_call_config(initial_level=initial_level)
        ids = self._resolve_env_ids(env, env_ids)
        tracker = get_task_state(env)
        has_runtime_episode = hasattr(env, 'reset_buf')
        completed = torch.zeros(ids.numel(), dtype=torch.bool, device=env.device)
        if has_runtime_episode:
            completed = env.reset_buf[ids] & (env.episode_length_buf[ids] > 0)
        registered_ids = ids[self._episode_registered[ids]]
        if registered_ids.numel():
            self._record_trials(env, registered_ids, kind=1, success=self._finish_success(env, registered_ids))
            self._episode_registered[registered_ids] = False
        self._outcome_ready[ids] |= completed
        return self._controller.metrics()

    @staticmethod
    def _finish_success(env, ids):
        terminations = env.termination_manager
        success = terminations.get_term('success')[ids]
        for name in terminations.active_terms:
            if name != 'success' and (not terminations.get_term_cfg(name).time_out):
                success = success & ~terminations.get_term(name)[ids]
        return success & env.reset_buf[ids] & (env.episode_length_buf[ids] > 0)

    def _record_trials(self, env, ids, *, kind, success=None):
        zeros = torch.zeros_like(ids)
        columns = [zeros + kind, zeros + self._rank, ids, self._episode_serial[ids], self._episode_target[ids], self._episode_tick[ids], self._episode_epoch[ids], zeros if success is None else success.to(torch.long)]
        if self._controller.margin_enabled:
            if kind == 1:
                margin, passed, dimensions = get_task_state(env).promotion_margin(ids)
                won = success.to(torch.bool)
                tracker = get_task_state(env)
                contact = torch.zeros_like(ids, dtype=torch.bool)
                bits = torch.cat((dimensions[:, :4], tracker.episode_margin_hand_enabled[ids, None], dimensions[:, 4:5], contact[:, None]), -1)
                bits = (bits.long() << torch.arange(bits.shape[-1], device=ids.device)).sum(-1)
                columns += [(won & passed).long(), torch.where(won, (margin * MARGIN_M_SCALE).round().long(), zeros), torch.where(won, bits, zeros)]
            else:
                columns += [zeros, zeros, zeros]
        rows = torch.stack(columns, dim=1)
        hand_errors = None
        if kind == 1:
            # The stage-8 hand calibration's samples: the finished gate rows' success holds (the controller keeps those
            # of collecting targets).
            tracker = get_task_state(env)
            samples = tracker.success_hand_window_errors[ids].detach()
            valid = tracker.success_hand_window_valid[ids] & success.bool()
            hand_errors = torch.where(valid.unsqueeze(-1), samples, torch.full_like(samples, float('nan')))
        batch = (int(env.common_step_counter), rows.detach().clone())
        self._distributed_trials.append(batch if hand_errors is None else (*batch, hand_errors))

    def record_episode_starts(self, env, env_ids, target_ids):
        """Bind every new episode to its target's course difficulty and enrol the fresh ones (the lane finished its
        previous episode, no continuation-pool restore) as the promotion gate's rows. Every environment is a stochastic
        training lane, so the gate rows are the same at every tick, also while a target collects its stage-8 hand
        calibration, whose samples their finishes give."""
        ids = self._resolve_env_ids(env, env_ids)
        valid = target_ids > 0
        self._episode_target[ids[~valid]] = -1
        self._bind_difficulty(env, ids[valid], target_ids[valid])
        # The smoothness lanes (core/rl/smoothness_lanes.py) run at their target's difficulty but are no gate rows.
        mask = self._outcome_ready[ids] & valid & training_lanes(env)[ids]
        replay = self.continuation_pool
        if replay is not None:
            mask &= replay.curriculum_eligible[ids]
        self._episode_registered[ids] = mask
        ids, targets = (ids[mask], target_ids[mask])
        if not ids.numel():
            return
        self._episode_serial[ids] += 1
        self._episode_target[ids] = targets
        self._record_trials(env, ids, kind=0)

    def _bind_difficulty(self, env, ids, targets, ticks=None):
        if not ids.numel():
            return
        target_list = targets.cpu().tolist()
        current = ids.new_tensor(self._controller.target_ticks(target_list))
        ticks = current if ticks is None else ticks
        above = ticks > current
        grid = ids.new_tensor(self._controller._regular_grid())
        self._episode_target[ids] = targets
        tracker = get_task_state(env)
        references = self._controller.target_hand_baselines(target_list)
        values = torch.tensor([reference if reference is not None else [0.0] * 23 for reference in references], dtype=torch.float32, device=env.device)
        valid = torch.tensor([reference is not None for reference in references], dtype=torch.bool, device=env.device)
        tracker.set_hand_course_reference(ids, values[:, 0], values[:, 1:], valid)
        level_tensor = (ticks.double() / TICKS_PER_LEVEL).float()
        if self._controller.margin_enabled:
            position = torch.searchsorted(grid, ticks, right=True)
            following = grid[position.clamp_max(len(grid) - 1)].double() / TICKS_PER_LEVEL
            next_level = torch.where(position < len(grid), following, math.nan).float()
            tracker.set_course(ids, level_tensor, next_level=next_level)
        else:
            tracker.set_course(ids, level_tensor)
        self._episode_tick[ids] = ticks
        self._episode_epoch[ids] = ids.new_tensor(self._controller.target_epochs(target_list))
        if self._controller.stage_progress_enabled:
            intervals = tracker.episode_course_level_fraction_width.new_tensor(self._controller.target_stage_intervals())[torch.searchsorted(self._target_ids, targets)]
            below = torch.maximum(current, grid[(torch.searchsorted(grid, ticks) - 1).clamp_min(0)]).double()
            ahead = torch.stack((0.1 + 0.9 * below / TICKS_PER_LEVEL, 0.9 * (ticks.double() - below) / TICKS_PER_LEVEL), -1)
            intervals = torch.where(above[:, None], ahead.to(intervals.dtype), intervals)
            tracker.episode_course_level_start_fraction[ids] = intervals[:, 0]
            tracker.episode_course_level_fraction_width[ids] = intervals[:, 1]

    @staticmethod
    def _resolve_env_ids(env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(env.num_envs, dtype=torch.long, device=env.device)[env_ids]
        return torch.as_tensor(env_ids, dtype=torch.long, device=env.device).flatten()

    def _validate_immutable_call_config(self, *, initial_level: float) -> None:
        if isinstance(initial_level, bool) or not isinstance(initial_level, (int, float)):
            raise TypeError('initial_level must be a real scalar.')
        normalized_initial = float(initial_level)
        if not math.isfinite(normalized_initial) or not 0.0 <= normalized_initial <= 1.0:
            raise ValueError('initial_level must be finite and in [0, 1].')
        configured_initial = float(self.cfg.params.get('initial_level', 0.0))
        if normalized_initial != configured_initial:
            raise ValueError('Strict success curriculum config cannot change at runtime.')
__all__ = ['ToleranceCourseTerm']
