from __future__ import annotations
import copy
import math
from dataclasses import dataclass, field
import torch
TICKS_PER_LEVEL = 9 * 1024
DEFAULT_STEP_TICKS = 1024
HAND_CALIBRATION_TICK = 7 * 1024
HAND_JOINT_COUNT = 22
_SCHEMA = 'grasp_tolerance_course'
HAND_CALIBRATION_SAMPLES = 256
HAND_CALIBRATION_ORDER_STATISTIC = 244
HAND_FINAL_TOLERANCES = (0.1, *[0.2] * HAND_JOINT_COUNT)
HAND_CALIBRATION_RELATIVE_MARGIN = 1e-09
HAND_PROMOTION_TICKS = tuple((HAND_CALIBRATION_TICK + round(i * (TICKS_PER_LEVEL - HAND_CALIBRATION_TICK) / 10) for i in range(1, 11)))
_MAX_INT = 2 ** 63 - 1
_HAND_BASELINE_POLICY = 'stage8_fixed_rms95_joint_max95_first_trial_margin'
HAND_JOINT_CAP_POLICY = 'shared_max_joint_error'
HAND_FIRST_TRIAL_TICK = HAND_PROMOTION_TICKS[0]
HAND_FIRST_TRIAL_MARGIN_RAD = 1e-06
_SELECTION_POLICY = 'all_starts_per_ppo_complete_batches_in_start_order'

def _integer(value, name, minimum=0, maximum=_MAX_INT):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum}]')
    return value

def _rate(value, name, *, optional=False):
    if value is None and optional:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or (not 0 <= value <= 1):
        raise ValueError(f'{name} must be finite and in [0, 1]')
    return float(value)

def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f'Invalid {name} fields')

def _hand_errors(value, *, allow_unusable=False):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != HAND_JOINT_COUNT + 1:
        raise ValueError('Hand errors must contain RMS and 22 absolute joint errors')
    if any((type(item) not in (int, float) for item in value)):
        raise ValueError('Hand errors must contain real numbers')
    if any((not math.isfinite(item) or item < 0 for item in value)):
        if allow_unusable:
            return None
        raise ValueError('Hand errors must be finite and nonnegative')
    return [float(item) for item in value]

def _same_configuration(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all((_same_configuration(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, list):
        return len(actual) == len(expected) and all((_same_configuration(a, b) for a, b in zip(actual, expected)))
    return actual == expected
# v22 / v23: every environment is a training lane; the batches and the stage-8 hand calibration read the stochastic
# original-start episodes, and promotion has no training-success floor.
_VERSION = 22
_PROMOTION_POLICY = 'stage8_hand_gated_first_step_then_regular_grid_forward_only'
_MARGIN_VERSION = 23
# Training always runs the endpoint-margin course; the runner resumes only this snapshot version.
COURSE_SNAPSHOT_VERSION = _MARGIN_VERSION
_MARGIN_PROMOTION_POLICY = 'per_target_stochastic_complete_batches_forward_only_success_ema_endpoint_margin'
MARGIN_ROW_FIELDS = 3
MARGIN_M_SCALE = 1000
MARGIN_DIMENSION_BITS = ('position', 'rotation', 'hand_rms', 'hand_joints', 'hand_enabled', 'contact', 'contact_enabled')
MARGIN_MONITOR_FIELDS = ('successes', 'margin_rate', 'm_mean', 'm_q25', 'm_q50', 'm_q75', 'hand_enabled', 'pass_position', 'pass_rotation', 'pass_hand_rms', 'pass_hand_joints', 'contact_enabled', 'pass_contact')
_STAGE_PROGRESS_VERSION = 2
_HAND_PHASES = ('waiting', 'collecting', 'validated')

@dataclass
class _TargetState:
    tick: int
    epoch: int = 0
    success_ema: float | None = None
    completed_windows: int = 0
    epoch_windows: int = 0
    observed_episodes: int = 0
    last_window_episodes: int = 0
    last_window_successes: int = 0
    hand_phase: str = 'waiting'
    hand_samples: list = field(default_factory=list)
    hand_baseline: list | None = None
    hand_validated: bool = False
    hand_calibration_resets: int = 0
    margin_ema: float | None = None
    last_window_margins: int = 0
_TARGET_FIELDS = tuple(_TargetState.__dataclass_fields__)
_MARGIN_TARGET_FIELDS = ('margin_ema', 'last_window_margins')

class ToleranceCourse:

    def __init__(self, target_ids, *, initial_level=0.0, min_windows_before_decision=2, promotion_success_rate=0.9, ema_alpha=0.5, initial_step_ticks=DEFAULT_STEP_TICKS, stage_progress_enabled=False, endpoint_margin_rate=None):
        target_ids = tuple(target_ids)
        if not target_ids or any((type(t) is not int or not 1 <= t <= _MAX_INT for t in target_ids)) or len(set(target_ids)) != len(target_ids):
            raise ValueError('target_ids must be unique positive integers')
        self.target_ids = tuple(sorted(target_ids))
        self.min_windows_before_decision = _integer(min_windows_before_decision, 'min_windows_before_decision', 1)
        self.promotion_success_rate = _rate(promotion_success_rate, 'promotion_success_rate')
        self.ema_alpha = _rate(ema_alpha, 'ema_alpha')
        if self.ema_alpha == 0:
            raise ValueError('ema_alpha must be positive')
        self.initial_step_ticks = _integer(initial_step_ticks, 'initial_step_ticks', 1, TICKS_PER_LEVEL)
        self.endpoint_margin_rate = _rate(endpoint_margin_rate, 'endpoint_margin_rate', optional=True)
        self.final_tick = TICKS_PER_LEVEL
        self.margin_monitor = {}
        tick = min(HAND_CALIBRATION_TICK, round(_rate(initial_level, 'initial_level') * TICKS_PER_LEVEL))
        self._targets = {target: _TargetState(tick) for target in self.target_ids}
        self.members = {}
        self.start_serials = {}
        self.finish_serials = {}
        self.rollout_index = 0
        self.batches = {target: {} for target in self.target_ids}
        self.completed_batches = {}
        self.stage_progress_enabled = bool(stage_progress_enabled)
        self._stage_start_ticks = {target: self._grid_floor(tick) for target in self.target_ids}

    def _selected_targets(self, target_ids):
        ids = self.target_ids if target_ids is None else tuple(target_ids)
        if any((type(t) is not int or t not in self._targets for t in ids)):
            raise ValueError('Unknown curriculum target ID')
        return ids

    def target_ticks(self, target_ids=None):
        return [self._targets[t].tick for t in self._selected_targets(target_ids)]

    def target_levels(self, target_ids=None):
        return [tick / TICKS_PER_LEVEL for tick in self.target_ticks(target_ids)]

    def target_epochs(self, target_ids=None):
        return [self._targets[t].epoch for t in self._selected_targets(target_ids)]

    def target_next_levels(self, target_ids=None):
        grid = self._regular_grid()
        table = {}
        for target in self.target_ids:
            following = next((value for value in grid if value > self._targets[target].tick), None)
            table[target] = float('nan') if following is None else following / TICKS_PER_LEVEL
        return [table[target] for target in self._selected_targets(target_ids)]

    @property
    def margin_enabled(self):
        return self.endpoint_margin_rate is not None

    @property
    def row_integers(self):
        return 8 + (MARGIN_ROW_FIELDS if self.margin_enabled else 0)

    def target_success_rates(self, target_ids=None):
        return [self._targets[t].success_ema if self._targets[t].success_ema is not None else 0.5 for t in self._selected_targets(target_ids)]

    def target_hand_baselines(self, target_ids=None):
        return [None if self._targets[t].hand_baseline is None else self._targets[t].hand_baseline.copy() for t in self._selected_targets(target_ids)]

    def target_hand_validated(self, target_ids=None):
        return [self._targets[t].hand_validated for t in self._selected_targets(target_ids)]

    def target_mastered(self, target_ids=None):
        result = []
        for target in self._selected_targets(target_ids):
            state = self._targets[target]
            result.append(state.tick == self.final_tick and state.epoch_windows >= self.min_windows_before_decision and (state.success_ema >= self.promotion_success_rate))
        return result

    def target_stage_intervals(self, target_ids=None):
        if not self.stage_progress_enabled:
            raise RuntimeError('Stage progress interval tracking is not enabled.')
        result = []
        for target in self._selected_targets(target_ids):
            start, end = (self._stage_start_ticks[target], self._targets[target].tick)
            result.append((0.0, 0.1) if start is None else (0.1 + 0.9 * start / TICKS_PER_LEVEL, 0.9 * (end - start) / TICKS_PER_LEVEL))
        return result

    @property
    def level(self):
        return min(self.target_levels())

    @property
    def stage(self):
        return 1.0 + 9.0 * self.level

    @property
    def improvement_fraction(self):
        return 0.1 + 0.9 * self.level

    @property
    def success_ema(self):
        rates = [state.success_ema for state in self._targets.values()]
        return min(rates) if all((rate is not None for rate in rates)) else None

    @property
    def readiness(self):
        return float(all((self._promotable(state) and (state.tick != HAND_CALIBRATION_TICK or state.hand_validated) for state in self._targets.values())))

    def _promotable(self, state):
        return self._ready(state) and (not self.margin_enabled or (state.margin_ema is not None and state.margin_ema >= self.endpoint_margin_rate))

    def _ready(self, state):
        return state.epoch_windows >= self.min_windows_before_decision and state.success_ema >= self.promotion_success_rate

    @property
    def completed_windows(self):
        return sum((state.completed_windows for state in self._targets.values()))

    @property
    def total_outcomes(self):
        return sum((state.observed_episodes for state in self._targets.values()))

    def restart_target(self, target_id, *, level):
        self._selected_targets([target_id])
        final_level = self.final_tick / TICKS_PER_LEVEL
        if isinstance(level, bool) or not isinstance(level, (int, float)) or (not math.isfinite(level)) or (not 0.0 <= level <= final_level):
            raise ValueError(f'level must be in [0, {final_level:g}]')
        tick = round(level * TICKS_PER_LEVEL)
        previous = self._targets[target_id]
        if not previous.hand_validated:
            tick = min(tick, HAND_CALIBRATION_TICK)
        state = _TargetState(tick)
        if previous.hand_validated:
            for name in ('hand_baseline', 'hand_samples', 'hand_validated', 'hand_phase'):
                setattr(state, name, copy.deepcopy(getattr(previous, name)))
        self._targets[target_id] = state
        self.completed_batches.pop(target_id, None)
        self._clear_target_cohort(target_id)
        self._stage_start_ticks[target_id] = self._grid_floor(tick)

    def reset_cohort(self):
        self.members.clear()
        self.start_serials.clear()
        self.finish_serials.clear()
        self.batches = {target: {} for target in self.target_ids}

    def _clear_target_cohort(self, target):
        self.members = {key: member for key, member in self.members.items() if member[0] != target}
        self.batches[target].clear()

    def observe_trials(self, rows):
        width, margins = (self.row_integers, {})
        parsed = [self._parse_trial(row, width, margins) for row in rows]
        self._apply_trials(sorted(parsed, key=lambda row: (row[1], row[2], row[3], row[0])), margins)

    def observe_trial_tensor(self, rows, hand_errors=None):
        width, count = (self.row_integers, len(rows))
        if hand_errors is not None and tuple(hand_errors.shape) != (count, HAND_JOINT_COUNT + 1):
            raise ValueError('Strict hand samples must contain RMS and 22 joint errors per trial.')
        if not count:
            self._apply_trials([], {})
            return
        if rows.dtype != torch.long or rows.ndim != 2 or rows.shape[1] != width:
            raise ValueError(f'Trial rows must contain {width} integers and optional finish hand errors')
        rows = rows.cpu()
        kind, rank, env, serial, target, tick, epoch, success = rows[:, :8].T
        extra = rows[:, 8:]
        invalid = (kind != 0) & (kind != 1) | (rank < 0) | (env < 0) | (epoch < 0) | (serial < 1) | ~torch.isin(target, rows.new_tensor(self.target_ids)) | (tick < 0) | (tick > self.final_tick) | (success != 0) & (success != 1) | (kind == 0) & ((success != 0) | (extra != 0).any(1))
        if self.margin_enabled:
            passed, milli, bits = extra.T
            invalid |= (kind == 1) & ((passed != 0) & (passed != 1) | (passed > success) | (milli < 0) | (milli > MARGIN_M_SCALE) | (passed != 0) & (milli != MARGIN_M_SCALE) | (bits < 0) | (bits >= 1 << len(MARGIN_DIMENSION_BITS)) | (success == 0) & ((milli != 0) | (bits != 0)))
        if invalid.any():
            self._parse_trial(rows[torch.nonzero(invalid)[0, 0]].tolist(), width, {})
            raise RuntimeError('Tensor and row validation of curriculum trials disagree')
        order = torch.arange(count)
        for column in (kind, serial, env, rank):
            order = order[torch.sort(column[order], stable=True).indices]
        ordered = rows[order]
        hands = [None] * count
        collecting = [t for t in self.target_ids if self._targets[t].hand_phase == 'collecting']
        if hand_errors is not None and collecting:
            samples = hand_errors.cpu()[order]
            wanted = torch.nonzero((ordered[:, 0] == 1) & (ordered[:, 7] == 1) & torch.isin(ordered[:, 4], rows.new_tensor(collecting)) & torch.isfinite(samples).all(1) & (samples >= 0).all(1)).flatten()
            for index, sample in zip(wanted.tolist(), samples[wanted].tolist()):
                hands[index] = sample
        margins = {}
        if self.margin_enabled:
            finishes = rows[kind == 1]
            margins = dict(zip(map(tuple, finishes[:, 1:4].tolist()), map(tuple, finishes[:, 8:].tolist())))
        self._apply_trials(list(zip(*ordered[:, :8].T.contiguous().tolist(), hands)), margins)

    def _parse_trial(self, row, width, margins):
        if not isinstance(row, (list, tuple)) or len(row) not in (width, width + 1) or any((type(v) is not int for v in row[:width])):
            raise ValueError(f'Trial rows must contain {width} integers and optional finish hand errors')
        kind, rank, env, serial, target, tick, epoch, success = row[:8]
        if kind not in (0, 1) or min(rank, env, epoch) < 0 or serial < 1 or (target not in self._targets) or (not 0 <= tick <= self.final_tick) or (success not in (0, 1)):
            raise ValueError('Invalid trial identity, target, tick, epoch or outcome')
        extra = tuple(row[8:width])
        if kind == 0 and (success or len(row) != width or any(extra)):
            raise ValueError('An episode start cannot contain an outcome, margin or hand errors')
        if self.margin_enabled and kind == 1:
            passed, m_milli, bits = extra
            if passed not in (0, 1) or passed > success or (not 0 <= m_milli <= MARGIN_M_SCALE) or (passed and m_milli != MARGIN_M_SCALE) or (not 0 <= bits < 1 << len(MARGIN_DIMENSION_BITS)) or (not success and (m_milli or bits)):
                raise ValueError('Invalid endpoint margin of a finished trial')
            margins[rank, env, serial] = extra
        if max(rank, env, serial, epoch) > _MAX_INT:
            raise ValueError('Trial identity exceeds the supported integer range')
        hand = _hand_errors(row[width], allow_unusable=True) if len(row) == width + 1 else None
        return (*row[:8], hand)

    def _apply_trials(self, events, margins):
        targets, members, batches = (self._targets, self.members, self.batches)
        start_serials, finish_serials = (self.start_serials, self.finish_serials)
        monitor = {target: [] for target in self.target_ids}
        finished = set()
        if any((kind == 0 and tick == targets[target].tick and (epoch == targets[target].epoch) and (serial > start_serials.get((rank, env), 0)) for kind, rank, env, serial, target, tick, epoch, _, _ in events)):
            self.rollout_index = _integer(self.rollout_index + 1, 'rollout_index', 1)
        rollout, margin_enabled = (self.rollout_index, self.margin_enabled)
        for kind, rank, env, serial, target, tick, epoch, success, hand in events:
            state = targets[target]
            if tick != state.tick or epoch != state.epoch:
                continue
            identity, key = ((rank, env), (rank, env, serial))
            if kind == 0:
                member = members.get(key)
                if member is not None and (member[0] != target or member[1] != tick or member[2] != epoch):
                    raise ValueError('An episode changed its target or difficulty')
                previous_serial = start_serials.get(identity)
                if previous_serial is not None:
                    if serial <= previous_serial:
                        continue
                    if (rank, env, previous_serial) in members:
                        raise ValueError('A new episode cannot erase an unfinished batch member')
                start_serials[identity] = serial
                pending = batches[target]
                batch = pending.get(rollout)
                if batch is None:
                    batch = pending[rollout] = self._new_batch(tick, epoch)
                batch['count'] += 1
                members[key] = [target, tick, epoch, rollout]
            else:
                if serial <= finish_serials.get(identity, 0):
                    continue
                member = members.get(key)
                if member is None:
                    continue
                if member[0] != target or member[1] != tick or member[2] != epoch:
                    raise ValueError('An episode changed its target or difficulty')
                finish_serials[identity] = serial
                del members[key]
                batch = batches[target][member[3]]
                batch['finished'] += 1
                batch['successes'] += success
                if margin_enabled:
                    margin = margins[key]
                    batch['margins'] += margin[0]
                    finished.add(target)
                    if success:
                        monitor[target].append(margin)
                if success and hand is not None and (state.hand_phase == 'collecting') and (len(batch['hand_samples']) < HAND_CALIBRATION_SAMPLES):
                    batch['hand_samples'].append(hand)
        if margin_enabled:
            self._update_margin_monitor({target: monitor[target] for target in finished})
        for target in self.target_ids:
            generation = self._targets[target].epoch
            while self.batches[target]:
                batch_id = next(iter(self.batches[target]))
                batch = self.batches[target][batch_id]
                if batch['finished'] != batch['count']:
                    break
                del self.batches[target][batch_id]
                self.completed_batches[target] = (batch_id, batch['tick'], batch['epoch'])
                self._complete_batch(target, batch)
                if self._targets[target].epoch != generation:
                    break

    def _new_batch(self, tick, epoch):
        batch = dict(tick=tick, epoch=epoch, count=0, finished=0, successes=0, hand_samples=[])
        if self.margin_enabled:
            batch['margins'] = 0
        return batch

    def _update_margin_monitor(self, monitor):
        for target, values in monitor.items():
            if not values:
                self.margin_monitor[target] = dict(successes=0)
                continue
            m = sorted((value[1] / MARGIN_M_SCALE for value in values))

            def quantile(q):
                position = q * (len(m) - 1)
                low = int(position)
                high = min(low + 1, len(m) - 1)
                return m[low] + (m[high] - m[low]) * (position - low)
            hand = [value for value in values if value[2] >> 4 & 1]
            contact = [value for value in values if value[2] >> 6 & 1]
            summary = dict(successes=len(values), margin_rate=sum((value[0] for value in values)) / len(values), m_mean=sum(m) / len(m), m_q25=quantile(0.25), m_q50=quantile(0.5), m_q75=quantile(0.75), hand_enabled=len(hand) / len(values), contact_enabled=len(contact) / len(values))
            for bit, name in enumerate(MARGIN_DIMENSION_BITS[:2]):
                summary['pass_' + name] = sum((value[2] >> bit & 1 for value in values)) / len(values)
            if hand:
                for bit, name in enumerate(MARGIN_DIMENSION_BITS[2:4], start=2):
                    summary['pass_' + name] = sum((value[2] >> bit & 1 for value in hand)) / len(hand)
            if contact:
                summary['pass_contact'] = sum((value[2] >> 5 & 1 for value in contact)) / len(contact)
            self.margin_monitor[target] = summary

    def _complete_batch(self, target, batch):
        state = self._targets[target]
        count, successes = (batch['count'], batch['successes'])
        rate = successes / count
        state.last_window_episodes, state.last_window_successes = (count, successes)
        state.observed_episodes += count
        state.success_ema = rate if state.success_ema is None else (1 - self.ema_alpha) * state.success_ema + self.ema_alpha * rate
        if self.margin_enabled:
            margin_rate = batch['margins'] / count
            state.last_window_margins = batch['margins']
            state.margin_ema = margin_rate if state.margin_ema is None else (1 - self.ema_alpha) * state.margin_ema + self.ema_alpha * margin_rate
        state.completed_windows += 1
        state.epoch_windows += 1
        self._decide(target, batch['hand_samples'])

    def set_endpoint_margin_rate(self, rate):
        if not self.margin_enabled:
            raise ValueError('The endpoint-margin rate requires the endpoint-margin curriculum')
        self.endpoint_margin_rate = _rate(rate, 'endpoint_margin_rate')
        for target in self.target_ids:
            state = self._targets[target]
            if state.tick < self.final_tick and self._promotable(state) and (state.tick != HAND_CALIBRATION_TICK or state.hand_validated):
                self._promote_target(target)

    def _decide(self, target, hand_samples=()):
        if self._advance_hand_calibration(target, hand_samples):
            return
        state = self._targets[target]
        if self._promotable(state) and (state.tick != HAND_CALIBRATION_TICK or state.hand_validated):
            self._promote_target(target)

    def _advance_hand_calibration(self, target, hand_samples):
        state = self._targets[target]
        if state.tick != HAND_CALIBRATION_TICK or state.hand_validated:
            return False
        if state.hand_phase == 'waiting':
            if self._ready(state):
                state.hand_phase = 'collecting'
                self._change_tick(target, state.tick, new_hand_generation=True)
                return True
            return False
        remaining = HAND_CALIBRATION_SAMPLES - len(state.hand_samples)
        state.hand_samples.extend(copy.deepcopy(hand_samples[:remaining]))
        if len(state.hand_samples) < HAND_CALIBRATION_SAMPLES:
            return False
        state.hand_baseline = self._fit_hand_baseline(state.hand_samples)
        state.hand_validated = True
        state.hand_phase = 'validated'
        self._change_tick(target, state.tick, new_hand_generation=True)
        return True

    @staticmethod
    def _fit_hand_baseline(samples):
        if not isinstance(samples, (list, tuple)) or len(samples) != HAND_CALIBRATION_SAMPLES or any((not isinstance(row, (list, tuple)) for row in samples)):
            raise ValueError('Hand calibration requires exactly 256 valid certificates')
        samples = [_hand_errors(list(row)) for row in samples]
        rms = max(HAND_FINAL_TOLERANCES[0], sorted((row[0] for row in samples))[HAND_CALIBRATION_ORDER_STATISTIC - 1]) * (1.0 + HAND_CALIBRATION_RELATIVE_MARGIN)
        joint_maxima = sorted((max(row[1:]) for row in samples if row[0] <= rms))
        final = HAND_FINAL_TOLERANCES[1]
        covered_cap = max(final, joint_maxima[HAND_CALIBRATION_ORDER_STATISTIC - 1])
        first_fraction = (HAND_FIRST_TRIAL_TICK - HAND_CALIBRATION_TICK) / (TICKS_PER_LEVEL - HAND_CALIBRATION_TICK)
        baseline_cap = final + (covered_cap + HAND_FIRST_TRIAL_MARGIN_RAD - final) / (1.0 - first_fraction)
        candidate = [rms, *[baseline_cap] * HAND_JOINT_COUNT]
        if not all((math.isfinite(value) for value in candidate)):
            raise ValueError('Hand calibration candidate exceeds finite numeric range')
        return candidate

    def _regular_grid(self):
        return (0, *range(self.initial_step_ticks, HAND_CALIBRATION_TICK, self.initial_step_ticks), HAND_CALIBRATION_TICK, *HAND_PROMOTION_TICKS, *())

    def _grid_floor(self, tick):
        return None if tick == 0 else max((value for value in self._regular_grid() if value < tick))

    def _promote_target(self, target):
        state = self._targets[target]
        candidate = next((tick for tick in self._regular_grid() if tick > state.tick), self.final_tick)
        self._change_tick(target, candidate, progress_start_tick=state.tick)

    def _change_tick(self, target, tick, *, progress_start_tick=None, new_hand_generation=False):
        state = self._targets[target]
        if tick == state.tick and (not new_hand_generation):
            return
        if new_hand_generation:
            state.hand_calibration_resets += 1
        elif not state.hand_validated:
            state.hand_phase = 'waiting'
            state.hand_samples.clear()
            state.hand_baseline = None
        if tick != state.tick:
            self._stage_start_ticks[target] = progress_start_tick
        state.tick = tick
        state.epoch = _integer(state.epoch + 1, 'epoch')
        state.success_ema = None
        state.margin_ema = None
        state.epoch_windows = 0
        self._clear_target_cohort(target)

    def _configuration(self):
        configuration = self._base_configuration()
        if self.margin_enabled:
            configuration.update(promotion_policy=_MARGIN_PROMOTION_POLICY, endpoint_margin_rate=self.endpoint_margin_rate)
        return configuration

    def _base_configuration(self):
        return dict(target_ids=list(self.target_ids), progress_ticks=TICKS_PER_LEVEL, initial_step_ticks=self.initial_step_ticks, min_windows_before_decision=self.min_windows_before_decision, promotion_success_rate=self.promotion_success_rate, ema_alpha=self.ema_alpha, selection=_SELECTION_POLICY, promotion_policy=_PROMOTION_POLICY, hand_promotion_ticks=list(HAND_PROMOTION_TICKS), hand_calibration_tick=HAND_CALIBRATION_TICK, hand_joint_count=HAND_JOINT_COUNT, hand_baseline_policy=_HAND_BASELINE_POLICY, hand_calibration_samples=HAND_CALIBRATION_SAMPLES, hand_calibration_order_statistic=HAND_CALIBRATION_ORDER_STATISTIC, hand_final_tolerances=list(HAND_FINAL_TOLERANCES), hand_calibration_relative_margin=HAND_CALIBRATION_RELATIVE_MARGIN, hand_joint_cap_policy=HAND_JOINT_CAP_POLICY, hand_first_trial_tick=HAND_FIRST_TRIAL_TICK, hand_first_trial_margin_rad=HAND_FIRST_TRIAL_MARGIN_RAD)

    @property
    def _version(self):
        return _MARGIN_VERSION if self.margin_enabled else _VERSION

    @property
    def _target_fields(self):
        return _TARGET_FIELDS if self.margin_enabled else tuple((name for name in _TARGET_FIELDS if name not in _MARGIN_TARGET_FIELDS))

    def state_dict(self):
        snapshot = dict(schema=_SCHEMA, version=self._version, configuration=self._configuration(), state=dict(targets=[dict(target_id=target, **{name: copy.deepcopy(getattr(state, name)) for name in self._target_fields}) for target, state in self._targets.items()], members=[[*key, *member] for key, member in sorted(self.members.items())], rollout_index=self.rollout_index, batches=[[target, batch_id, copy.deepcopy(batch)] for target in self.target_ids for batch_id, batch in self.batches[target].items()], start_serials=[[*key, serial] for key, serial in sorted(self.start_serials.items())], finish_serials=[[*key, serial] for key, serial in sorted(self.finish_serials.items())]))
        if self.stage_progress_enabled:
            snapshot['course_pose_progress'] = {'version': _STAGE_PROGRESS_VERSION, 'intervals': [[target, self._stage_start_ticks[target]] for target in self.target_ids]}
        snapshot['completed_batches'] = [[target, *identity] for target, identity in sorted(self.completed_batches.items())]
        if self.margin_enabled:
            snapshot['margin_monitor'] = [[target, copy.deepcopy(self.margin_monitor[target])] for target in self.target_ids if target in self.margin_monitor]
        return snapshot

    def replica_summary(self):

        def counted(items):
            return [(name, len(value) if name == 'hand_samples' else value) for name, value in items]
        return (self.rollout_index, len(self.members), len(self.start_serials), len(self.finish_serials), [(target, counted(((name, getattr(self._targets[target], name)) for name in _TARGET_FIELDS)), self._stage_start_ticks[target], [(batch_id, sorted(counted(batch.items()))) for batch_id, batch in self.batches[target].items()], self.completed_batches.get(target), sorted(self.margin_monitor.get(target, {}).items())) for target in self.target_ids])

    def _new_like(self):
        return type(self)(self.target_ids, min_windows_before_decision=self.min_windows_before_decision, promotion_success_rate=self.promotion_success_rate, ema_alpha=self.ema_alpha, initial_step_ticks=self.initial_step_ticks, stage_progress_enabled=self.stage_progress_enabled, endpoint_margin_rate=self.endpoint_margin_rate)

    def load_state_dict(self, snapshot):
        replacement = self._new_like()
        version = snapshot.get('version') if isinstance(snapshot, dict) else None
        if self.margin_enabled and version != _MARGIN_VERSION:
            raise ValueError(f'Endpoint-margin curriculum requires a v{_MARGIN_VERSION} snapshot')
        replacement._load_current(snapshot)
        self.__dict__.update(replacement.__dict__)

    def _load_current(self, snapshot):
        monitor = snapshot.get('margin_monitor', []) if isinstance(snapshot, dict) else []
        if isinstance(snapshot, dict) and 'margin_monitor' in snapshot:
            if not self.margin_enabled:
                raise ValueError('A margin monitor requires the endpoint-margin curriculum')
            snapshot = {key: value for key, value in snapshot.items() if key != 'margin_monitor'}
        self._load_margin_monitor(monitor)
        completed = snapshot.get('completed_batches', []) if isinstance(snapshot, dict) else []
        if isinstance(snapshot, dict) and 'completed_batches' in snapshot:
            snapshot = {key: value for key, value in snapshot.items() if key != 'completed_batches'}
        progress = snapshot.get('course_pose_progress') if isinstance(snapshot, dict) else None
        if self.stage_progress_enabled and progress is None:
            raise ValueError('Grasp stage progress requires saved actual intervals; old checkpoints are unsupported.')
        if progress is not None:
            snapshot = {key: value for key, value in snapshot.items() if key != 'course_pose_progress'}
        _keys(snapshot, ('schema', 'version', 'configuration', 'state'), 'snapshot')
        if snapshot['schema'] != _SCHEMA or type(snapshot['version']) is not int or snapshot['version'] != self._version:
            raise ValueError('Unsupported bisection curriculum snapshot')
        if not _same_configuration(snapshot['configuration'], self._configuration()):
            raise ValueError('Bisection curriculum configuration differs')
        payload = snapshot['state']
        _keys(payload, ('targets', 'members', 'start_serials', 'finish_serials', 'rollout_index', 'batches'), 'state')
        self.rollout_index = _integer(payload['rollout_index'], 'rollout_index')
        self.completed_batches = {}
        if not isinstance(completed, list):
            raise ValueError('Invalid completed evaluation batch identities')
        for row in completed:
            if not isinstance(row, (list, tuple)) or len(row) != 4 or row[0] not in self.target_ids or (row[0] in self.completed_batches):
                raise ValueError('Invalid completed evaluation batch identity')
            target, batch_id, tick, epoch = row
            self.completed_batches[target] = (_integer(batch_id, 'batch_id', 1, self.rollout_index), _integer(tick, 'tick', 0, self.final_tick), _integer(epoch, 'epoch', 0))
        if not isinstance(payload['targets'], list) or len(payload['targets']) != len(self.target_ids):
            raise ValueError('Invalid target state count')
        for expected, row in zip(self.target_ids, payload['targets']):
            _keys(row, ('target_id', *self._target_fields), 'target state')
            if type(row['target_id']) is not int or row['target_id'] != expected:
                raise ValueError('Target state order or identity differs')
            state = _TargetState(**{name: copy.deepcopy(row[name]) for name in self._target_fields})
            self._load_target(state)
            self._targets[expected] = state
        self._stage_start_ticks = {target: self._grid_floor(state.tick) for target, state in self._targets.items()}
        self.members, self.start_serials, self.finish_serials = ({}, {}, {})
        self.batches = {target: {} for target in self.target_ids}
        for name, destination in (('start_serials', self.start_serials), ('finish_serials', self.finish_serials)):
            if not isinstance(payload[name], list):
                raise ValueError(f'Invalid {name}')
            for row in payload[name]:
                if not isinstance(row, list) or len(row) != 3:
                    raise ValueError(f'Invalid {name} record')
                rank, env, serial = row
                _integer(rank, 'rank')
                _integer(env, 'env')
                _integer(serial, 'serial', 1)
                if (rank, env) in destination:
                    raise ValueError('Duplicate episode watermark identity')
                destination[rank, env] = serial
        if any((serial > self.start_serials.get(key, 0) for key, serial in self.finish_serials.items())):
            raise ValueError('Completion watermark exceeds its start watermark')
        self._load_batches(payload['batches'], payload['members'])
        if progress is not None:
            self._load_stage_progress(progress)

    def _load_margin_monitor(self, rows):
        self.margin_monitor = {}
        if not isinstance(rows, list):
            raise ValueError('Invalid margin monitor')
        for row in rows:
            if not isinstance(row, list) or len(row) != 2 or row[0] not in self._targets or (row[0] in self.margin_monitor) or (not isinstance(row[1], dict)) or any((not isinstance(key, str) or type(value) not in (int, float) for key, value in row[1].items())):
                raise ValueError('Invalid margin monitor')
            self.margin_monitor[row[0]] = dict(row[1])

    def _load_target(self, state):
        _integer(state.tick, 'tick', 0, self.final_tick)
        _integer(state.epoch, 'epoch')
        _integer(0, 'epoch_origin', 0, state.epoch)
        _integer(state.completed_windows, 'completed_windows')
        _integer(state.epoch_windows, 'epoch_windows', 0, state.completed_windows)
        _integer(state.observed_episodes, 'observed_episodes', state.completed_windows)
        _integer(state.last_window_episodes, 'last_window_episodes', 0, state.observed_episodes)
        _integer(state.last_window_successes, 'last_window_successes', 0, state.last_window_episodes)
        if (state.completed_windows == 0) != (state.last_window_episodes == 0):
            raise ValueError('Last PPO window and completed window count disagree')
        state.success_ema = _rate(state.success_ema, 'success_ema', optional=True)
        if (state.epoch_windows == 0) != (state.success_ema is None):
            raise ValueError('EMA and current-epoch window count disagree')
        _integer(state.hand_calibration_resets, 'hand_calibration_resets', 0, state.epoch - 0)
        self._load_hand_state(state)
        state.margin_ema = _rate(state.margin_ema, 'margin_ema', optional=True)
        _integer(state.last_window_margins, 'last_window_margins', 0, state.last_window_successes)
        if self.margin_enabled and (state.epoch_windows == 0) != (state.margin_ema is None):
            raise ValueError('Margin EMA and current-epoch window count disagree')
        changes = state.epoch - 0
        direct_fit_allowance = self.min_windows_before_decision - 1 if state.hand_validated else 0
        if changes > state.completed_windows or (changes - state.hand_calibration_resets) * self.min_windows_before_decision + state.epoch_windows > state.completed_windows + direct_fit_allowance:
            raise ValueError('Curriculum epochs exceed their completed evidence windows')
        if self._promotable(state) and state.tick < self.final_tick and (state.tick != HAND_CALIBRATION_TICK or state.hand_validated):
            raise ValueError('Unapplied promotion')
        if self._ready(state) and state.tick == HAND_CALIBRATION_TICK and (state.hand_phase == 'waiting'):
            raise ValueError('Unapplied calibration-entry stability transition')

    def _load_hand_state(self, state):
        if state.hand_phase not in _HAND_PHASES:
            raise ValueError('Invalid hand calibration phase')
        if type(state.hand_validated) is not bool or state.hand_validated != (state.hand_phase == 'validated'):
            raise ValueError('Frozen hand flag and phase disagree')
        if not isinstance(state.hand_samples, list) or len(state.hand_samples) > HAND_CALIBRATION_SAMPLES:
            raise ValueError('Invalid hand calibration samples')
        if any((not isinstance(sample, list) for sample in state.hand_samples)):
            raise ValueError('Hand calibration samples must be lists')
        state.hand_samples = [_hand_errors(sample) for sample in state.hand_samples]
        if state.hand_baseline is not None and (not isinstance(state.hand_baseline, list)):
            raise ValueError('Frozen hand baseline must be a list')
        state.hand_baseline = _hand_errors(state.hand_baseline)
        if state.hand_validated:
            if len(state.hand_samples) != HAND_CALIBRATION_SAMPLES or state.hand_baseline != self._fit_hand_baseline(state.hand_samples):
                raise ValueError('Frozen hand baseline differs from its recorded coverage fit')
        elif state.hand_baseline is not None or len(state.hand_samples) == HAND_CALIBRATION_SAMPLES:
            raise ValueError('Unfitted calibration contains fitted evidence')
        if state.hand_phase == 'waiting' and state.hand_samples:
            raise ValueError('Calibration samples precede stable entry-stage evidence')
        if state.hand_phase == 'collecting' and state.tick != HAND_CALIBRATION_TICK:
            raise ValueError('Pending calibration must remain at stage 8')
        if state.tick > HAND_CALIBRATION_TICK and (not state.hand_validated):
            raise ValueError('Difficulty above stage 8 requires frozen hand thresholds')

    def _load_batches(self, batches, members):
        if not isinstance(batches, list):
            raise ValueError('Invalid pending batches')
        for entry in batches:
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError('Invalid pending batch record')
            target, batch_id, batch = entry
            if type(target) is not int or target not in self._targets:
                raise ValueError('Unknown batch target')
            _integer(batch_id, 'batch_id', 1, self.rollout_index)
            if self.batches[target] and batch_id <= next(reversed(self.batches[target])):
                raise ValueError('Batches must retain unique start order')
            _keys(batch, ('tick', 'epoch', 'count', 'finished', 'successes', 'hand_samples', *(('margins',) if self.margin_enabled else ())), 'batch')
            current = self._targets[target]
            if type(batch['tick']) is not int or batch['tick'] != current.tick or type(batch['epoch']) is not int or (batch['epoch'] != current.epoch):
                raise ValueError('Batch difficulty or epoch is stale')
            _integer(batch['count'], 'batch count', 1)
            _integer(batch['finished'], 'batch finished', 0, batch['count'])
            _integer(batch['successes'], 'batch successes', 0, batch['finished'])
            if self.margin_enabled:
                _integer(batch['margins'], 'batch margins', 0, batch['successes'])
            samples = batch['hand_samples']
            if not isinstance(samples, list) or len(samples) > min(HAND_CALIBRATION_SAMPLES, batch['successes']) or (samples and current.hand_phase != 'collecting'):
                raise ValueError('Invalid pending batch hand certificates')
            batch = copy.deepcopy(batch)
            batch['hand_samples'] = [_hand_errors(sample) for sample in samples]
            self.batches[target][batch_id] = batch
        if not isinstance(members, list):
            raise ValueError('Invalid pending episodes')
        pending_counts = {}
        for row in members:
            if not isinstance(row, list) or len(row) != 7:
                raise ValueError('Invalid member record')
            rank, env, serial, target, tick, epoch, batch_id = row
            for value, name in ((rank, 'rank'), (env, 'env'), (serial, 'serial')):
                _integer(value, name, 1 if name == 'serial' else 0)
            if type(target) is not int or target not in self._targets:
                raise ValueError('Unknown pending episode target')
            current = self._targets[target]
            if type(tick) is not int or type(epoch) is not int or tick != current.tick or (epoch != current.epoch):
                raise ValueError('Member difficulty or epoch is stale')
            _integer(batch_id, 'member batch_id', 1, self.rollout_index)
            if batch_id not in self.batches[target]:
                raise ValueError('Pending episode has no natural batch')
            identity, key = ((rank, env), (rank, env, serial))
            if key in self.members or self.start_serials.get(identity) != serial or self.finish_serials.get(identity, 0) >= serial:
                raise ValueError('Invalid pending episode watermark')
            self.members[key] = [target, tick, epoch, batch_id]
            pending_counts[target, batch_id] = pending_counts.get((target, batch_id), 0) + 1
        for target in self.target_ids:
            for batch_id, batch in self.batches[target].items():
                if pending_counts.get((target, batch_id), 0) != batch['count'] - batch['finished']:
                    raise ValueError('Batch unfinished count differs from live members')
            if self.batches[target]:
                first = next(iter(self.batches[target].values()))
                if first['finished'] == first['count']:
                    raise ValueError('Unconsumed complete leading batch')

    def _load_stage_progress(self, progress):
        _keys(progress, ('version', 'intervals'), 'stage progress')
        if type(progress['version']) is not int or progress['version'] != _STAGE_PROGRESS_VERSION:
            raise ValueError('Unsupported stage progress snapshot')
        rows = progress['intervals']
        if not isinstance(rows, list) or len(rows) != len(self.target_ids):
            raise ValueError('Invalid stage progress interval count')
        for target, row in zip(self.target_ids, rows):
            if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or (row[0] != target):
                raise ValueError('Invalid stage progress target identity')
            start, tick = (row[1], self._targets[target].tick)
            if tick == 0:
                if start is not None:
                    raise ValueError('Stage 1 must have no start tick')
            else:
                _integer(start, 'stage progress start tick', 0, tick - 1)
            self._stage_start_ticks[target] = start
        self.stage_progress_enabled = True

    def metrics(self):
        result = {'lambda': self.level, 'stage': self.stage, 'improvement_fraction': self.improvement_fraction, 'min_target_success_ema': self.success_ema if self.success_ema is not None else float('nan'), 'readiness': self.readiness, 'completed_ppo_windows': float(self.completed_windows), 'completed_start_batches': float(self.completed_windows), 'observed_episodes': float(self.total_outcomes), 'hand_calibration_stage': 1.0 + HAND_CALIBRATION_TICK / 1024}
        for target, state in self._targets.items():
            prefix = f'target_{target}/'
            pending = self.batches[target].values()
            result.update({prefix + 'lambda': state.tick / TICKS_PER_LEVEL, prefix + 'stage': 1 + state.tick / 1024, prefix + 'progress_tick': float(state.tick), prefix + 'epoch': float(state.epoch), prefix + 'epoch_origin': float(0), prefix + 'success_ema': state.success_ema if state.success_ema is not None else float('nan'), prefix + 'mastered': float(self.target_mastered([target])[0]), prefix + 'completed_windows': float(state.completed_windows), prefix + 'epoch_windows': float(state.epoch_windows), prefix + 'promotion_min_windows': float(self.min_windows_before_decision), prefix + 'hand_baseline_ready': float(state.hand_baseline is not None), prefix + 'hand_calibration_stage': 1 + HAND_CALIBRATION_TICK / 1024, prefix + 'hand_baseline_validated': float(state.hand_validated), prefix + 'hand_calibration_phase': float(('waiting', 'collecting', 'validating', 'validated').index(state.hand_phase)), prefix + 'hand_calibration_samples': float(len(state.hand_samples)), prefix + 'hand_calibration_required_samples': float(HAND_CALIBRATION_SAMPLES), prefix + 'hand_baseline_rms_rad': state.hand_baseline[0] if state.hand_baseline is not None else float('nan'), prefix + 'hand_calibration_resets': float(state.hand_calibration_resets), prefix + 'pending_batches': float(len(self.batches[target])), prefix + 'pending_batch_episodes': float(sum((batch['count'] for batch in pending))), prefix + 'pending_batch_finished': float(sum((batch['finished'] for batch in pending))), prefix + 'observed_episodes': float(state.observed_episodes), prefix + 'last_window_episodes': float(state.last_window_episodes), prefix + 'last_window_successes': float(state.last_window_successes)})
            if self.margin_enabled:
                result.update({prefix + 'margin_ema': state.margin_ema if state.margin_ema is not None else float('nan'), prefix + 'margin_rate_threshold': self.endpoint_margin_rate, prefix + 'last_window_margins': float(state.last_window_margins), prefix + 'next_level': self.target_next_levels([target])[0]})
                monitor = self.margin_monitor.get(target, {})
                result.update({prefix + 'success_margin/' + name: float(monitor.get(name, 0 if name == 'successes' else float('nan'))) for name in MARGIN_MONITOR_FIELDS})
        return result
__all__ = ['ToleranceCourse', 'DEFAULT_STEP_TICKS', 'TICKS_PER_LEVEL', 'MARGIN_DIMENSION_BITS', 'MARGIN_M_SCALE', 'MARGIN_ROW_FIELDS', 'HAND_CALIBRATION_TICK', 'HAND_JOINT_COUNT', 'HAND_CALIBRATION_SAMPLES', 'HAND_CALIBRATION_ORDER_STATISTIC', 'HAND_FINAL_TOLERANCES', 'HAND_PROMOTION_TICKS']
