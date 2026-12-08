from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import time
import torch
import torch.distributed as dist
from manipulation.tasks.functional_grasping.stages.grasp.continuation_pool.core import PASSED_LEVEL, UID_RANK_MODULUS, ContinuationPoolConfig, condition_keys, endpoint_hold_steps, lexsort, make_uid, uniform_keys
from manipulation.tasks.functional_grasping.stages.grasp.continuation_pool.sampling import ContinuationStates, EpisodeGroups
from manipulation.tasks.functional_grasping.stages.grasp.continuation_pool.state_codec import ContinuationStateCodec
from manipulation.tasks.functional_grasping.core.mdp.potential import AbsolutePotentialCredit
SOURCES = ('original', 'pool')

def next_gates(controller, target, states, errors, codec, archive_ticks=()):
    from manipulation.tasks.functional_grasping.stages.grasp.course.course import HAND_CALIBRATION_TICK, TICKS_PER_LEVEL
    from manipulation.tasks.functional_grasping.stages.grasp.course.tolerances import interpolate_course_tolerances
    device = states.device
    rows = len(states)
    none = (torch.zeros(rows, 3, dtype=torch.float64, device=device), torch.zeros(rows, dtype=torch.bool, device=device))
    state = controller._targets[target]
    ticks = set(controller._regular_grid())
    ticks.add(state.tick)
    ticks.update((int(t) for t in archive_ticks))
    hand_valid = controller.target_hand_baselines([target])[0]
    baseline = hand_valid if hand_valid is not None else [0.0] * 23
    candidates = [tick for tick in sorted(ticks) if hand_valid is not None or tick <= HAND_CALIBRATION_TICK]
    if not candidates or not rows:
        return none

    def column(name):
        return states[:, codec.columns['tracker.' + name]]
    reference_position = column('episode_reference_position_error_m').flatten()
    reference_rotation = column('episode_reference_rotation_error_rad').flatten()
    hand_errors = column('target_hand_abs_error_rad') if candidates[-1] > HAND_CALIBRATION_TICK else None
    level = torch.tensor([tick / TICKS_PER_LEVEL for tick in candidates], device=device, dtype=states.dtype)
    limits = interpolate_course_tolerances(level.expand(rows, -1), bounds=codec.tracker._course_tolerance_bounds, reference_position_error_m=reference_position[:, None], reference_rotation_error_rad=reference_rotation[:, None], reference_hand_rms_rad=torch.full((rows, 1), float(baseline[0]), device=device, dtype=states.dtype), reference_hand_joint_rad=torch.tensor(baseline[1:], device=device, dtype=states.dtype).expand(rows, 1, -1))
    passed = (errors[:, :1] <= limits.position_m) & (errors[:, 1:2] <= limits.rotation_rad)
    if hand_errors is not None:
        hand_ticks = torch.tensor([tick > HAND_CALIBRATION_TICK for tick in candidates], device=device)
        passed &= ~hand_ticks | (errors[:, 2:3] <= limits.hand_rms_rad) & (hand_errors[:, None, :] <= limits.hand_joint_rad).all(-1)
    failing = ~passed
    has = failing.any(1)
    first = failing.long().argmax(1)
    levels = torch.tensor([tick / TICKS_PER_LEVEL for tick in candidates], dtype=torch.float64, device=device)
    tick_table = torch.tensor(candidates, dtype=torch.int64, device=device)
    level = levels[first]
    previous = torch.where(first > 0, levels[(first - 1).clamp_min(0)], torch.zeros_like(level))
    option = torch.stack((level, 0.1 + 0.9 * previous, 0.9 * (level - previous)), 1)
    zero_tick = tick_table[first] == 0
    option = torch.where(zero_tick[:, None], torch.tensor([0.0, 0.0, 0.1], dtype=torch.float64, device=device).expand(rows, -1), option)
    return (option, has)

class TensorRows:

    def __init__(self, capacity, fields, device):
        self.capacity, self.device = (int(capacity), torch.device(device))
        self.data = {name: torch.zeros(self.capacity, *shape, dtype=dtype, device=self.device) for name, (shape, dtype) in fields.items()}
        self.valid = torch.zeros(self.capacity, dtype=torch.bool, device=self.device)

    def __len__(self):
        return int(self.valid.sum())

    def rows(self):
        return self.valid.nonzero().flatten()

    def select(self, rows):
        return {name: value[rows] for name, value in self.data.items()}

    def keep(self, rows):
        self.valid.zero_()
        self.valid[rows] = True

    def append(self, batch):
        n = len(next(iter(batch.values())))
        free = (~self.valid).nonzero().flatten()
        if len(free) < n:
            raise RuntimeError('Replay staging overflow')
        rows = free[:n]
        for name, value in batch.items():
            self.data[name][rows] = value.to(self.data[name].dtype)
        self.valid[rows] = True
        return rows

    def clear(self):
        self.valid.zero_()

    def gathered(self, world_size):
        rows = self.rows()
        if world_size == 1:
            return self.select(rows)
        count = torch.tensor([len(rows)], dtype=torch.int64, device=self.device)
        counts = [torch.zeros_like(count) for _ in range(world_size)]
        dist.all_gather(counts, count)
        counts = [int(c) for c in counts]
        result = {}
        for name, value in self.data.items():
            send = torch.zeros_like(value)
            send[:len(rows)] = value[rows]
            if send.dtype == torch.bool:
                send = send.to(torch.uint8)
            received = [torch.empty_like(send) for _ in range(world_size)]
            dist.all_gather(received, send)
            result[name] = torch.cat([piece[:c] for piece, c in zip(received, counts)]).to(value.dtype)
        return result

class ContinuationPool:
    # 9: every environment is a training lane; the yields and outcomes count the original and the pool lanes.
    VERSION = 9
    YIELDS = ('success_episodes', 'candidates', 'staging_rejected', 'admitted')
    OUTCOMES = ('completed_episodes', 'certified_episodes', 'postcert_table_contact_episodes', 'next_tick_bonus_episodes', 'next_tick_bonus_ineligible_episodes', 'next_tick_bonus_blocked_episodes', 'failure_candidates', 'failure_unretained_candidates', 'failure_admitted')

    def __init__(self, env, alg, curriculum, reset_sampler, configuration):
        self.cfg = ContinuationPoolConfig(**configuration)
        # The endpoint hold in this run's control steps (15 at 60 Hz).
        self.endpoint_hold_steps = endpoint_hold_steps(self.cfg.endpoint_hold_s, float(env.step_dt))
        self.env, self.alg, self.curriculum, self.reset_sampler = (env, alg, curriculum, reset_sampler)
        self.target_ids = tuple((int(t) for t in curriculum.controller.target_ids))
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.device = torch.device(env.device)
        # The PPO training lanes 0 .. training - 1; the smoothness lanes after them (core/rl/smoothness_lanes.py) are
        # never recorded, restored or counted: they start every episode from the original starts.
        lanes = getattr(env, 'smoothness_lanes', None)
        self.training = env.num_envs if lanes is None else lanes.first
        self.state_codec = ContinuationStateCodec(env)
        self.pool = ContinuationStates(self.cfg.states_per_target, self.target_ids, state_width=self.state_codec.width, device=self.device)
        self._target_index = self.pool.index
        size = len(self._target_index)
        self.episode_groups = EpisodeGroups(self.target_ids, device=self.device)
        self.episode_metrics = {}
        n = env.num_envs
        self.kind = torch.zeros(n, dtype=torch.long, device=self.device)
        self.curriculum_eligible = torch.arange(n, device=self.device) < self.training
        self.restore_row = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.serial = 0
        self.updates = 0
        self.source_steps = torch.zeros(2, device=self.device)
        self.source_outcomes = torch.zeros(2, 2, device=self.device)
        self.last_levels = dict(zip(self.target_ids, curriculum.controller.target_levels()))
        self.last_epochs = {t: curriculum.controller._targets[t].epoch for t in self.target_ids}
        self.timings = defaultdict(float)
        self.pool_metrics = {}
        self._yield_local = torch.zeros(size, len(SOURCES), len(self.YIELDS), dtype=torch.long, device=self.device)
        self._yield_step = torch.zeros_like(self._yield_local)
        self._yield_total = torch.zeros_like(self._yield_local)
        self._outcome_local = torch.zeros(size, len(SOURCES), len(self.OUTCOMES), dtype=torch.long, device=self.device)
        self._outcome_step = torch.zeros_like(self._outcome_local)
        columns = self.state_codec.columns
        width = next((start for name, _, start, _ in self.state_codec.layout if name.startswith('tracker.')))
        self._fingerprint_columns = torch.cat((torch.arange(width, device=self.device), torch.arange(columns['tracker.episode_reference_position_error_m'].start, columns['tracker.episode_reference_position_error_m'].stop, device=self.device), torch.arange(columns['tracker.episode_reference_rotation_error_rad'].start, columns['tracker.episode_reference_rotation_error_rad'].stop, device=self.device)))
        self._allocate_recorder()
        self.candidates = TensorRows(self.cfg.candidates_per_update, dict(states=((self.state_codec.width,), torch.float32), errors=((4,), torch.float32), target=((), torch.int64), uid=((), torch.int64), fingerprint=((2,), torch.int64), recorded=((), torch.int64), score=((), torch.float32), source=((), torch.int64), failed=((), torch.bool)), self.device)
        self._original_reset = env._reset_idx
        env._reset_idx = self.reset
        reset_sampler.continuation_pool = self
        curriculum.continuation_pool = self
        self.state_codec.tracker.continuation_pool = self
        alg.continuation_pool = self

    def _lane_hash(self, ids):
        return ((ids * 2654435761 + self.rank * 97531) % 10000).double() / 10000.0

    def _allocate_recorder(self):
        n = self.env.num_envs
        lanes = torch.arange(n, device=self.device)
        original = ((self._lane_hash(lanes) < self.cfg.original_reset_share) & (lanes < self.training)).nonzero().flatten()
        chosen = torch.zeros(n, dtype=torch.bool, device=self.device)
        count = min(self.cfg.recording_envs, len(original))
        chosen[original[torch.randperm(len(original), device=self.device)[:count]]] = True
        self.record_ids = chosen.nonzero().flatten()
        rows = len(self.record_ids)
        self.record_slot = torch.full((n,), rows, dtype=torch.long, device=self.device)
        self.record_slot[self.record_ids] = torch.arange(rows, device=self.device)
        ring, width = (self.endpoint_hold_steps + 1, self.state_codec.width)
        self.ring_states = torch.zeros(ring, rows + 1, width, device=self.device)
        self.ring_errors = torch.zeros(ring, rows + 1, 4, device=self.device)
        self.ring_restorable = torch.zeros(ring, rows + 1, dtype=torch.bool, device=self.device)
        self.record_frame = torch.zeros(rows + 1, dtype=torch.long, device=self.device)
        self.record_run = torch.zeros(rows + 1, dtype=torch.long, device=self.device)
        self.record_ready = torch.zeros(rows + 1, dtype=torch.bool, device=self.device)
        self.best_states = torch.zeros(rows + 1, width, device=self.device)
        self.best_errors = torch.zeros(rows + 1, 4, device=self.device)
        self.best_score = torch.full((rows + 1,), torch.inf, device=self.device)

    @contextmanager
    def _timed(self, name, *, sync=False):
        if sync and self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            if sync and self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            self.timings[name] += time.perf_counter() - start

    def _new_uids(self, count):
        first = self.serial + 1
        self.serial += count
        return make_uid(torch.arange(first, first + count, dtype=torch.int64, device=self.device), self.rank)

    def _count_yield(self, name, targets, sources, mask):
        slots = self._target_index.slots(targets.long())
        index = (slots.clamp_min(0) * len(SOURCES) + sources.long()) * len(self.YIELDS) + self.YIELDS.index(name)
        self._yield_local.view(-1).index_add_(0, index, (mask & (slots >= 0)).long())

    def _count_outcome(self, name, targets, sources, mask):
        slots = self._target_index.slots(targets.long())
        index = (slots.clamp_min(0) * len(SOURCES) + sources.long()) * len(self.OUTCOMES) + self.OUTCOMES.index(name)
        self._outcome_local.view(-1).index_add_(0, index, (mask & (slots >= 0)).long())

    def _count_episode_outcomes(self, tracker, ids, source, completed):
        target = tracker.episode_goal_index[ids]
        self._count_outcome('completed_episodes', target, source, completed)
        self._count_outcome('certified_episodes', target, source, completed & tracker.lifecycle.prelift_latched[ids])
        self._count_outcome('postcert_table_contact_episodes', target, source, completed & (tracker.post_lift_object_table_contact[ids] | tracker.post_lift_hand_table_contact[ids]))
        self._count_outcome('next_tick_bonus_episodes', target, source, completed & tracker.next_tick_bonus_paid[ids])
        self._count_outcome('next_tick_bonus_ineligible_episodes', target, source, completed & ~tracker.next_tick_bonus_eligible[ids])
        self._count_outcome('next_tick_bonus_blocked_episodes', target, source, completed & tracker.next_tick_bonus_blocked[ids])

    def _begin_rollout(self):
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                if torch.cuda.mem_get_info(self.device)[0] < 1 << 30:
                    torch.cuda.empty_cache()

    def _score_weights(self, ids):
        hand = (self.state_codec.tracker.episode_course_lambda[ids] > 7 / 9).float()
        ones = torch.ones_like(hand)
        return torch.stack((100.0 * ones, 5.0 * ones, 10.0 * hand, 5.0 * hand), -1)

    def _record_frames(self, ids, slots, active):
        codec, hold = (self.state_codec, self.endpoint_hold_steps)
        frame = self.record_frame[slots]
        ring = frame % (hold + 1)
        self.ring_states[ring, slots] = codec.capture(ids)
        errors = codec.errors(ids)
        self.ring_errors[ring, slots] = errors
        self.ring_restorable[ring, slots] = codec.restorable(ids)
        run = torch.where(codec.supported(ids), self.record_run[slots] + 1, torch.zeros_like(frame))
        self.record_run[slots] = torch.where(active, run, self.record_run[slots])
        decided = frame - hold
        past = decided.clamp_min(0) % (hold + 1)
        candidate = self.ring_states[past, slots]
        candidate_errors = self.ring_errors[past, slots]
        score = (candidate_errors * self._score_weights(ids)).sum(-1)
        better = active & (decided >= 1) & (run > hold) & self.ring_restorable[past, slots] & torch.isfinite(candidate).all(-1) & torch.isfinite(score) & (score < self.best_score[slots])
        self.best_states[slots] = torch.where(better[:, None], candidate, self.best_states[slots])
        self.best_errors[slots] = torch.where(better[:, None], candidate_errors, self.best_errors[slots])
        self.best_score[slots] = torch.where(better, score, self.best_score[slots])
        self.record_frame[slots] = frame + active.long()
        return (ring, errors)

    def record_step(self):
        if self.alg.storage.step == 0:
            self._begin_rollout()
        pool = self.kind[:self.training].sum()
        self.source_steps += torch.stack((self.training - pool, pool)).float()
        rows = len(self.record_ids)
        slots = torch.arange(rows, device=self.device)
        self._record_frames(self.record_ids, slots, self.record_ready[:rows])

    def _success(self, ids):
        manager = self.env.termination_manager
        success = manager.get_term('success')[ids].clone()
        for name in manager.active_terms:
            if name != 'success' and (not manager.get_term_cfg(name).time_out):
                success &= ~manager.get_term(name)[ids]
        return success & self.env.reset_buf[ids] & (self.env.episode_length_buf[ids] > 0)

    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # The pool's statistics and recordings: the ending episodes of the training lanes.
        counted = ids if self.training == self.env.num_envs else ids[ids < self.training]
        success = self._success(counted)
        completed = self.env.reset_buf[counted] & (self.env.episode_length_buf[counted] > 0)
        tracker = self.state_codec.tracker
        source = self.kind[counted]
        self._count_yield('success_episodes', tracker.episode_goal_index[counted], source, success)
        self._count_episode_outcomes(tracker, counted, source, completed)
        self._record_episode_groups(counted, source, success, completed)
        self.source_outcomes.index_add_(0, source, torch.stack((completed, success), -1).float())
        with self._timed('finish_recordings'):
            self._finish_recordings(counted, success)
        self._original_reset(env_ids)
        with self._timed('restore'):
            self._apply_restores(ids)
        slots = self.record_slot[ids]
        self.record_frame[slots] = 0
        self.record_run[slots] = 0
        self.best_score[slots] = torch.inf
        self.record_ready[slots] = True
        self.record_ready[-1] = False

    def _record_episode_groups(self, ids, source, success, completed):
        tracker = self.state_codec.tracker
        hand = tracker.episode_course_lambda[ids] > 7 / 9
        hand_max = tracker.episode_hand_joint_tolerance_rad[ids]
        common = (hand_max == hand_max[:, :1]).all(-1)
        limits = torch.stack((tracker.episode_position_tolerance_m[ids], tracker.episode_rotation_tolerance_rad[ids], torch.where(hand, tracker.episode_hand_rms_tolerance_rad[ids], -1.0), torch.where(hand, torch.where(common, hand_max[:, 0], -2.0), -1.0)), -1)
        self.episode_groups.add(tracker.episode_goal_index[ids], tracker.episode_course_lambda[ids], source, self.state_codec.errors(ids), limits, success, tracker.fixed_final_success[ids], self.env.episode_length_buf[ids], mask=completed)

    def _finish_recordings(self, ids, success):
        slots = self.record_slot[ids]
        recorded = slots < len(self.record_ids)
        if not bool(recorded.any()):
            return
        ids, slots, success = (ids[recorded], slots[recorded], success[recorded])
        ready = self.record_ready[slots]
        ring, terminal_errors = self._record_frames(ids, slots, ready)
        terminal = self.ring_states[ring, slots]
        terminal_score = (terminal_errors * self._score_weights(ids)).sum(-1)
        terminal_ok = self.ring_restorable[ring, slots] & torch.isfinite(terminal).all(-1) & (self.record_frame[slots] > 1)
        states = torch.where(success[:, None], terminal, self.best_states[slots])
        errors = torch.where(success[:, None], terminal_errors, self.best_errors[slots])
        score = torch.where(success, terminal_score, self.best_score[slots])
        target = self.state_codec.tracker.episode_goal_index[ids]
        valid = ready & torch.where(success, terminal_ok, torch.isfinite(self.best_score[slots])) & (self._target_index.slots(target) >= 0)
        source = torch.zeros_like(target)
        self._count_yield('candidates', target, source, valid)
        failed = valid & ~success
        self._count_outcome('failure_candidates', target, source, failed)
        self._count_outcome('failure_unretained_candidates', target, source, failed & ~self.state_codec.stored_possession(states))
        if not bool(valid.any()):
            return
        keep = valid.nonzero().flatten()
        states = states[keep]
        batch = dict(states=states, errors=errors[keep], target=target[keep], uid=self._new_uids(len(keep)), fingerprint=condition_keys((states[:, self._fingerprint_columns] / 0.0001).round().long()), recorded=torch.full((len(keep),), self.updates, dtype=torch.long, device=self.device), score=score[keep], source=source[keep], failed=failed[keep])
        self._stage(batch)

    def _stage(self, batch):
        staged = self.candidates.select(self.candidates.rows())
        n_new = len(batch['uid'])
        if len(staged['uid']) + n_new <= self.candidates.capacity:
            self.candidates.append(batch)
            return
        union = {name: torch.cat((staged[name], batch[name].to(staged[name].dtype))) for name in staged}
        order = lexsort(uniform_keys(union['uid']))
        kept, dropped = (order[:self.candidates.capacity], order[self.candidates.capacity:])
        self._count_yield('staging_rejected', union['target'][dropped], union['source'][dropped], torch.ones_like(dropped))
        self.candidates.clear()
        self.candidates.append({name: value[kept] for name, value in union.items()})

    def plan_reset(self, ids, targets):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        targets = torch.as_tensor(targets, device=self.device, dtype=torch.long)
        continuation = (self._lane_hash(ids) >= self.cfg.original_reset_share) & (targets > 0) & (ids < self.training)
        rows = self.pool.sample(targets)
        use = continuation & (rows >= 0)
        self.restore_row[ids] = torch.where(use, rows, torch.full_like(rows, -1))
        self.kind[ids] = use.long()
        # A smoothness lane's episode is no promotion row either.
        self.curriculum_eligible[ids] = ~use & (ids < self.training)

    def _apply_restores(self, ids):
        rows = self.restore_row[ids]
        chosen = rows >= 0
        if not bool(chosen.any()):
            return
        selected, rows = (ids[chosen], rows[chosen])
        states = self.pool.states[rows]
        tracker = self.state_codec.tracker
        # The rows' exact int64 targets (the float state carries no id). plan_reset drew each row among the rows of
        # the target the reset had just given the episode: a row of another target is refused before anything moves.
        targets = self.pool.target[rows]
        if not torch.equal(targets, tracker.episode_goal_index[selected]):
            raise RuntimeError('A continuation-pool row would restore into an episode of another target')
        self.state_codec.restore(selected, states)
        self.curriculum._bind_difficulty(self.env, selected, targets, ticks=self._restore_ticks(targets, states, self.pool.errors[rows]))
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        tracker.refresh_target_cache()
        tracker.next_tick_bonus_eligible[selected] = ~tracker.next_tick_bonus_met(selected, endpoint=False)
        credit = tracker.lifecycle.potential_credit
        if isinstance(credit, AbsolutePotentialCredit):
            potential = tracker.postlift_potential(selected)
            gate = self.state_codec.progress_supported(selected)
            credit.install(selected, torch.where(gate[:, None], potential, 0.0))
        self.restore_row[selected] = -1

    def _restore_ticks(self, targets, states, errors):
        from manipulation.tasks.functional_grasping.stages.grasp.course.course import TICKS_PER_LEVEL
        controller = self.curriculum.controller
        ticks = torch.zeros(len(targets), dtype=torch.long, device=self.device)
        for target, current in zip(self.target_ids, controller.target_ticks(self.target_ids)):
            option, has = next_gates(controller, target, states, errors, self.state_codec)
            gate = (option[:, 0] * TICKS_PER_LEVEL).round().long().clamp_min(current)
            ticks = torch.where(targets == target, torch.where(has, gate, current), ticks)
        return ticks

    def _levels(self, targets, states, errors):
        level = torch.full((len(targets),), PASSED_LEVEL, dtype=torch.float64, device=self.device)
        for target in self.target_ids:
            rows = (targets == target).nonzero().flatten()
            if rows.numel():
                option, has = next_gates(self.curriculum.controller, target, states[rows], errors[rows], self.state_codec)
                level[rows] = torch.where(has, option[:, 0], PASSED_LEVEL)
        return level

    def _merge_pool(self, candidates):
        with self._timed('merge', sync=True):
            admitted = self.pool.merge(candidates, update=self.updates, max_age=self.cfg.max_state_age_updates, levels=self._levels)
        return admitted

    def before_update(self):
        # Every state captured since the last merge, before any of them can enter the pool.
        self.state_codec.check_exact_capture()
        with self._timed('gather', sync=True):
            candidates = self.candidates.gathered(self.world_size)
            self._yield_step.copy_(self._yield_local)
            self._outcome_step.copy_(self._outcome_local)
            if self.world_size > 1:
                dist.all_reduce(self._yield_step)
                dist.all_reduce(self._outcome_step)
            self._yield_local.zero_()
            self._outcome_local.zero_()
        self.candidates.clear()
        admitted = self._merge_pool(candidates)
        row = self._target_index.slots(candidates['target']).clamp_min(0) * len(SOURCES) + candidates['source']
        self._yield_step.view(-1).index_add_(0, row * len(self.YIELDS) + self.YIELDS.index('admitted'), admitted.long())
        self._outcome_step.view(-1).index_add_(0, row * len(self.OUTCOMES) + self.OUTCOMES.index('failure_admitted'), (admitted & candidates['failed']).long())
        self._yield_total += self._yield_step
        self.episode_metrics = self.episode_groups.collect(distributed=self.world_size > 1)
        levels = dict(zip(self.target_ids, self.curriculum.controller.target_levels()))
        epochs = {t: self.curriculum.controller._targets[t].epoch for t in self.target_ids}
        changed = {t for t in self.target_ids if epochs[t] != self.last_epochs[t] or abs(levels[t] - self.last_levels[t]) > 1e-07}
        self.last_epochs, self.last_levels = (epochs, levels)
        for target in changed:
            self.curriculum._episode_registered[self.curriculum._episode_target == target] = False

    def after_update(self):
        self.updates += 1
        steps, outcomes = (self.source_steps.clone(), self.source_outcomes.clone())
        if self.world_size > 1:
            dist.all_reduce(steps)
            dist.all_reduce(outcomes)
        self.source_steps.zero_()
        self.source_outcomes.zero_()
        size = len(self.pool.count)
        pool = self.pool
        controller = self.curriculum.controller
        index = self._target_index.slots(torch.tensor(self.target_ids, device=self.device))
        current = torch.zeros(size, dtype=torch.float64, device=self.device)
        current[index] = torch.tensor(controller.target_levels(self.target_ids), dtype=torch.float64, device=self.device)
        following = torch.full((size,), float('inf'), dtype=torch.float64, device=self.device)
        following[index] = torch.tensor(controller.target_next_levels(self.target_ids), dtype=torch.float64, device=self.device).nan_to_num(nan=float('inf'))
        pool_slots = self._target_index.slots(pool.target)
        at_current = pool.level <= current[pool_slots]
        beyond = pool.level > following[pool_slots]
        age = (self.updates - pool.recorded).float()
        summary = torch.stack((pool.count.float(), torch.bincount(pool_slots, weights=at_current.float(), minlength=size), torch.bincount(pool_slots, weights=(~at_current & ~beyond).float(), minlength=size), torch.bincount(pool_slots, weights=beyond.float(), minlength=size), torch.full((size,), -1.0, dtype=torch.float64, device=self.device).scatter_reduce(0, pool_slots, pool.level, reduce='amax').float(), torch.bincount(pool_slots, weights=age, minlength=size) / pool.count.clamp_min(1)))
        fractions = (steps / steps.sum().clamp_min(1)).tolist()
        summary, outcomes, yield_step, yield_total, outcome_step = (value.tolist() for value in (summary, outcomes, self._yield_step, self._yield_total, self._outcome_step))
        metrics = dict(continuation_pool_pool_states=float(len(pool)))
        for name, fraction, (count, successes) in zip(('original', 'pool'), fractions, outcomes):
            metrics[f'continuation_pool_source_{name}'] = fraction
            metrics[f'continuation_pool_outcomes/{name}/episodes'] = count
            if count:
                metrics[f'continuation_pool_outcomes/{name}/success'] = successes / count
        for t in self.target_ids:
            slot = self._target_index.slot_of[t]
            metrics[f'continuation_pool_pool/{t}/states'] = summary[0][slot]
            for column, name in enumerate(('bind_current', 'bind_next', 'bind_beyond'), 1):
                metrics[f'continuation_pool_pool/{t}/{name}'] = summary[column][slot]
            metrics[f'continuation_pool_pool/{t}/best_next_stage'] = 1.0 + 9.0 * summary[4][slot] if summary[4][slot] >= 0 else 0.0
            metrics[f'continuation_pool_pool/{t}/mean_age'] = summary[5][slot]
            for source, name in enumerate(SOURCES):
                for column, metric in enumerate(self.YIELDS):
                    metrics[f'continuation_pool_yield/{t}/{name}/{metric}'] = yield_step[slot][source][column]
                    metrics[f'continuation_pool_yield_total/{t}/{name}/{metric}'] = yield_total[slot][source][column]
                for column, metric in enumerate(self.OUTCOMES):
                    metrics[f'continuation_pool_outcome/{t}/{name}/{metric}'] = outcome_step[slot][source][column]
        metrics.update({f'continuation_pool_time/{name}': value for name, value in self.timings.items()})
        self.timings.clear()
        metrics.update(self.episode_metrics)
        self.episode_metrics = {}
        return metrics

    def state_dict(self):
        serial = self.serial
        if len(self.pool):
            serial = max(serial, int(self.pool.uid.max()) // UID_RANK_MODULUS)
        return dict(version=self.VERSION, config={**asdict(self.cfg)}, target_ids=list(self.target_ids), simulator=self.state_codec.state_dict(), pool=self.pool.state_dict(), serial=serial, updates=self.updates, last_levels=self.last_levels, last_epochs=self.last_epochs, yield_total=self._yield_total.cpu().clone())

    def load_state_dict(self, state, *, curriculum_overridden=False):
        if state.get('version') != self.VERSION or tuple(state.get('target_ids', ())) != self.target_ids:
            raise ValueError('Incompatible Grasp replay checkpoint')
        pool = state['pool']
        self.state_codec.validate_state_dict(state['simulator'])
        self.pool.load_state_dict(pool)
        self.serial, self.updates = (state['serial'], state['updates'])
        self.last_levels, self.last_epochs = (state['last_levels'], state['last_epochs'])
        self._yield_total.copy_(state['yield_total'].to(self.device))
        if curriculum_overridden:
            self.last_levels = dict(zip(self.target_ids, self.curriculum.controller.target_levels()))
            self.last_epochs = {t: self.curriculum.controller._targets[t].epoch for t in self.target_ids}
        self.kind.zero_()
        self.curriculum_eligible.copy_(torch.arange(len(self.curriculum_eligible), device=self.device) < self.training)
        self.restore_row.fill_(-1)
        self.record_ready.zero_()
        self.record_frame.zero_()
        self.record_run.zero_()
        self.best_score.fill_(torch.inf)
        self.candidates.clear()
        self.episode_groups.clear()
        self.source_steps.zero_()
        self.source_outcomes.zero_()
        self._yield_local.zero_()
        self._yield_step.zero_()
        self._outcome_local.zero_()
        self._outcome_step.zero_()
        self.timings.clear()
        empty = {name: value[:0] for name, value in self.candidates.data.items()}
        self._merge_pool(empty)
        self.timings.clear()
__all__ = ['ContinuationStates', 'SOURCES', 'next_gates']
