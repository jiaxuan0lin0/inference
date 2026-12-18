"""Balanced failure settlement for a from-scratch Contact: a failure costs about what waiting to the time-out costs.

Used in Contact and AdjustOnTable (user 11-06: "adjustontable也可以带上平衡版奖励", replacing the fixed-2/s tail there).
History (11-06): the absorbing tail at a fixed 2/s (core/mdp/absorbing_failure.py, arm D) in the from-scratch Contact
made 95 % of the episodes wait for the time-out (cheap crashes had been the exploration drive; without the tail 213 kept
diving onto its bottle, a crash never resolved by a success). User: "调整下奖励让他和超时大致处于一致水平", "平衡的这个可以和
codex6 astra max一起讨论". Agreed with Codex (logs/analysis/balanced_settlement_20261106/codex_dialog, rounds 1-2).

A failure ending (any non-time-out termination except ``success``; a failure wins over a simultaneous success) adds

    -kappa_e * dt * sum_{k=1..H-t} gamma^k

to its terminal transition, with the episode's rate ``kappa_e = kappa_b`` of its environment's SAPG block ``b``
latched at its reset, ``kappa_b = g_b * [c_hat_b - delta]_+``. Every block keeps its own schedule (user 12-03:
"改成各算各的"; until then the leader's statistics set one rate for every block, and in aot_fr3_T5_nt_straight_4g the
leader's rising waiting cost drove kappa from 0 to 0.89 while the leader collapsed): its statistics come from its own
training lanes' episodes, and every environment pays its block's rate - the smoothness lanes
(core/rl/smoothness_lanes.py), which act with their own block's id, pay their block's and feed no block. Without SAPG
every training lane is one block.

- ``c_hat_b`` [1/s]: block b's waiting path's cost rate - an EMA over its completed time-out episodes (neither failure
  nor success) of ``c_i = sum_j gamma^(j-1) cost_ij / (dt sum_j gamma^(j-1))`` (cost_ij = minus the weighted per-step
  reward of the ``*_cost`` terms); per update the counts-weighted EMA ``A = beta A + (1 - beta) sum_i c_i``,
  ``B = beta B + (1 - beta) n``, ``beta = 2^(-1/20)``; ``c_hat_b = A / B`` is published only with >= 32 of the block's
  time-outs in the last 20 updates (else held), initially 1.6/s (the 6cb2def waiting path).
- ``delta`` [1/s]: the waiting cost rate the surcharge starts above, the term's param ``delta`` (each stage's config).
  ``early_failure_rate`` = 5 (1 - gamma) / (dt gamma) (3.03/s at 60 Hz and gamma 0.99; 0.6012/s at 0.998) is the rate at which a failure paying its -5
  earlier than the time-out breaks even - Contact's delta; AdjustOnTable's is 0.49/s (user 12-11, option C: without
  the hand over-limit cost's range parts, removed with the clip map, its c_hat stayed below 0.6012).
- ``g_b``: a monotone ramp 0 -> 1 on block b's success share ``S_b`` over start cohorts of HOVER-start episodes - near
  (wrap) starts and continuation-pool restores are not counted (user 11-11, like the promotion and the Contact stop:
  in drfull_v3 the near starts carried ``S`` to g = 1 while hover starts were at .73 and the hover episodes turned to
  waiting) - grouped by their start update and counted once all of them ended (H steps later),
  ``S_b = EMA(successes) / EMA(starts)`` with the same beta; ``h(S) = clip((S - 0.2) / 0.4, 0, 1)``,
  ``g_b += min(0.01, [h(S_b) - g_b]_+)`` per update. A stage whose reset draws neither kind counts every episode.
  With the in-episode ladder (AdjustOnTable plan B, logs/analysis/fr3_ladder_20261125/PLAN_B_DESIGN.md A7; plan C,
  PLAN_C_v2.md 4.5: a stage whose task state keeps the ladder's end-of-step snapshot ``tracker.ladder`` over its
  layout's K rows) S's numerator is the cohort's episodes that paid a row (``ended_paid > 0``, the paid count) and did
  not fail (``ended_failed``), its cohort the native hover starts of the snapshot's ``ended_source``; the final success
  alone would keep g at 0 for most of the run. An episode that confirms row 0 and then fails, or never touches, is not in
  the numerator. Alongside (same cohorts, same EMAs, logged only): S_any (paid a row), S_final_hold (the final-hold row
  confirmed), S_final (the strict row), P(failed | paid) overall, by the start row h0, by the highest PAID row
  (``ended_paid_mask``), and the share of those failures by the time from the first paid row to the failure, and per
  update the mean tail and latched kappa of the block's failures. ``c_hat`` is unchanged (pure time-outs).

Early, ``g = 0`` keeps the crash-driven exploration; once most targets succeed a dive costs about what waiting would.
The statistics of every block are pooled across ranks (one all-reduce of a vector over the blocks and one host transfer
per update; the schedule itself is updated on the device). Updates are ``update_steps`` environment steps (the PPO
rollout length). The term returns ``delta_r / dt`` at weight 1. Horizon: ``H = max_episode_length`` (plan B removed
AdjustOnTable's stage 0, the only episodes shorter than their environment's).
Logs (``Metrics/balanced_failure/``): ``g``, ``cost_rate``, ``kappa``, ``success_share`` and ``time_outs_20`` of every
block (suffix ``_block<b>``; with the ladder also its share diagnostics, failure tail and failure kappa); ``g``,
``cost_rate`` and ``kappa`` without a suffix are the means over the training lanes (each block weighted by its lanes),
the other names without a suffix are the leader's (the last block), as before the per-block schedule.
Pilot limitation: the schedule state (g, c_hat, EMAs, cohorts) is not checkpointed; a resume restarts it from the
params ``initial_g`` / ``initial_cost_rate`` (defaults 0 and 1.6/s; a number for every block or one value per block),
set to the logged per-block values when continuing a run.

11-13: exp/sapg-hover-ramp-20261113 carries a8401e6's hover-start rule (feat/domain-randomization-20261110) onto the new
SAPG recipe line; logs/analysis/kl_collapse_20261111/codex_dialog/CLAUDE_ANALYSIS.md sections 67 and 70 re-derived its
motivation there. ``Metrics/balanced_failure/success_share`` logs the hover-start ``S``.
11-14 (exp/main0-newsapg-20261114, main 0afeee8 + that line): in AdjustOnTable g leaves out the same start kinds as the
course's promotion evidence (course/term.py record_episode_starts: near starts and pool restores). 11-25 (plan B): the
ladder's snapshot names the start kind (``ended_source``), the same kinds as the ladder target sampler's.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import SimpleNamespace

import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg

from manipulation.tensor_rows import fill_rows, row_index

from ..constants import DISCOUNT
from ..rl.sapg import POLICY_BLOCK_GROUP
from ..rl.smoothness_lanes import training_lanes
from ..targets.target_sampling import LADDER_START_SOURCE_NATIVE_HOVER
from ..task_state.tracker import get_task_state
from . import balanced_failure_kernel as cohort
from .absorbing_failure import SUCCESS_TERM, discounted_tail_table, failure_termination_names

TERM_NAME = "balanced_failure_tail"
FAILURE_PENALTY = 5.0
INITIAL_COST_RATE = 1.6
HALF_LIFE_UPDATES = 20
MIN_TIME_OUTS = 32
RAMP = (0.20, 0.60)
RAMP_STEP = 0.01
LOG_PREFIX = "Metrics/balanced_failure/"
# The per-block schedule values logged with a ``_block<b>`` suffix, in the order of the schedule's log rows.
BLOCK_LOG_NAMES = ("g", "cost_rate", "kappa", "success_share", "time_outs_20")
# The ones logged without a suffix as the means over the training lanes (the other names: the leader's).
LANE_MEAN_LOG_NAMES = ("g", "cost_rate", "kappa")


def early_failure_rate(gamma: float, dt: float, penalty: float = FAILURE_PENALTY) -> float:
    """delta [1/s]: the cost rate whose discounted sum over the steps a failure skips equals what paying ``penalty`` now
    instead of at the time-out saves, ``penalty (1 - gamma^N) = delta dt sum_{k=1..N} gamma^k`` for every N - so
    ``penalty (1 - gamma) / (dt gamma)``, exact at any (gamma, dt); about ``penalty x`` the discount rate per second."""
    if not (math.isfinite(gamma) and math.isfinite(dt) and 0.0 < gamma < 1.0 and dt > 0.0):
        raise ValueError("The early-failure rate needs 0 < gamma < 1 and a positive control step.")
    return penalty * (1.0 - gamma) / (dt * gamma)


def ramp_target(success_share: torch.Tensor) -> torch.Tensor:
    """g's target ``h(S) = clip((S - 0.2) / 0.4, 0, 1)`` of every block's success share."""
    low, high = RAMP
    return ((success_share - low) / (high - low)).clamp(0.0, 1.0)


def policy_blocks(env) -> int:
    """The number of SAPG blocks: the policy block observation's ``blocks`` (core/mdp/observations.py), 1 without it."""
    group = getattr(getattr(env.cfg, "observations", None), POLICY_BLOCK_GROUP, None)
    return 1 if group is None else int(group.block.params["blocks"])


class BalancedFailureTail(ManagerTermBase):
    """Reward term ``balanced_failure_tail`` (weight 1, params ``update_steps`` and ``delta`` [1/s])."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        if not bool(env.cfg.is_finite_horizon):
            raise ValueError("The balanced failure settlement needs finite-horizon endings.")
        if float(cfg.weight) != 1.0:
            raise ValueError("balanced_failure_tail must have weight 1 (the term returns delta_r / dt).")
        self.update_steps = int(cfg.params["update_steps"])
        self.horizon = int(env.max_episode_length)
        self.dt = float(env.step_dt)
        self.delta = float(cfg.params["delta"])
        if not (math.isfinite(self.delta) and self.delta >= 0.0):
            raise ValueError("balanced_failure_tail's delta must be a finite cost rate >= 0 [1/s].")
        self.beta = 2.0 ** (-1.0 / HALF_LIFE_UPDATES)
        self.blocks = policy_blocks(env)
        self.failure_names = failure_termination_names(env.termination_manager)
        self.time_out_names = tuple(name for name in env.termination_manager.active_terms
                                    if env.termination_manager.get_term_cfg(name).time_out)
        # Constants (the _fixed prefix keeps them out of continuation snapshots).
        self._fixed_unit_tail = discounted_tail_table(self.horizon, self.dt, DISCOUNT, 1.0, device=env.device)
        self._fixed_discount_powers = DISCOUNT ** torch.arange(self.horizon + 1, device=env.device, dtype=torch.float32)
        self._fixed_block_ids = torch.arange(self.blocks, device=env.device)
        # Cohorts: an episode starting in update b has ended by the end of update b + ceil(H / update_steps).
        self.cohort_delay = math.ceil(self.horizon / self.update_steps) + 1
        self.cohort_slots = self.cohort_delay + 2
        n = env.num_envs
        # The ladder's end-of-step snapshot (plan B / C; None for a stage without the ladder): g's numerator and cohort
        # and the ladder diagnostics over its layout's rows.
        tracker = get_task_state(env) if getattr(env, "action_manager", None) is not None else None
        self._ladder = getattr(tracker, "ladder", None)
        self._ladder_counts = None
        if self._ladder is not None:
            layout = self._ladder.layout
            self._ladder_counts = cohort.LadderTailCounts(env.device, float(env.step_dt), layout.K,
                                                          layout.final_hold_row)
            self._ladder_labels = layout.labels()
        # Per-environment episode state and the per-block schedule, in plain objects (not continuation state).
        self.episodes = SimpleNamespace(kappa=torch.zeros(n, device=env.device),
                                        start_update=torch.zeros(n, dtype=torch.long, device=env.device),
                                        cost_num=torch.zeros(n, device=env.device),
                                        cost_den=torch.zeros(n, device=env.device),
                                        first_paid=torch.full((n,), -1, dtype=torch.long, device=env.device))
        initial_g = self._block_values(cfg.params.get("initial_g", 0.0), "initial_g")
        if not bool(((initial_g >= 0.0) & (initial_g <= 1.0)).all()):
            raise ValueError("initial_g must lie in [0, 1].")
        columns = self._ladder_counts.columns.count if self._ladder is not None else 2
        blocks = self._block_values(0.0, "")
        # Every field a float64 tensor over the blocks (the time-out window: updates x blocks; the ladder diagnostics'
        # EMAs, cohort columns 2..: blocks x columns), updated on the device; ``lanes`` are the blocks' training lanes
        # over every rank (the weights of the logged lane means).
        self.schedule = SimpleNamespace(g=initial_g,
                                        cost_rate=self._block_values(cfg.params.get("initial_cost_rate",
                                                                                    INITIAL_COST_RATE),
                                                                     "initial_cost_rate"),
                                        cost_a=blocks.clone(), cost_b=blocks.clone(),
                                        success_a=blocks.clone(), success_b=blocks.clone(),
                                        success_share=blocks.clone(),
                                        time_out_window=blocks.new_zeros(HALF_LIFE_UPDATES, self.blocks), update=0,
                                        steps=0, ladder_a=blocks.new_zeros(self.blocks, columns - 2),
                                        failure_tail=blocks.clone(), failure_kappa=blocks.clone(),
                                        lanes=self._block_membership().sum(0).double())
        # Per start update and block (numerator, starts[, ladder columns]); each environment's (time-out rate sum,
        # time-out count) this update; with the ladder each environment's (tail, latched kappa, count) sums of its
        # failures this update.
        self.counters = SimpleNamespace(cohorts=torch.zeros(self.cohort_slots, self.blocks, columns, device=env.device),
                                        waits=torch.zeros(n, 2, device=env.device),
                                        failures=None if self._ladder is None else torch.zeros(n, 3, device=env.device))
        self._cost_ids = None
        # The reset term whose start-kind markers select g's hover-start episodes (_hover_start_episodes).
        self._reset_term = None
        self._block_kappa = self.kappa().float()
        self._schedule_log = self._build_schedule_log()

    # -- helpers -------------------------------------------------------------------------------------------------
    def _block_values(self, value, name: str) -> torch.Tensor:
        """A schedule parameter as a float64 tensor over the blocks: one number for every block, or one per block."""
        values = [float(value)] * self.blocks if isinstance(value, (int, float)) else [float(v) for v in value]
        if len(values) != self.blocks:
            raise ValueError(f"{name} needs one number or one value per SAPG block ({self.blocks}), got {value!r}.")
        return torch.tensor(values, dtype=torch.float64, device=self._env.device)

    def _hover_start_episodes(self) -> torch.Tensor:
        """(N,) whether each environment's current episode began at a hover start: not a near (wrap) start of the
        reset (its ``contact_start``) and not a continuation-pool restore (``continuation_pool.kind``). Rewards run
        before the reset, so for an ending episode both still describe that episode. A stage whose reset has neither
        counts every episode."""
        env = self._env
        if self._reset_term is None:
            term = None
            manager = getattr(env, "event_manager", None)
            if manager is not None:
                try:
                    term = manager.get_term_cfg("reset_scene").func
                except (KeyError, ValueError):
                    term = None
            self._reset_term = term if term is not None else False
        hover = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        if self._reset_term is not False:
            near = getattr(self._reset_term, "contact_start", None)
            if near is not None:
                hover &= ~near
            pool = getattr(self._reset_term, "continuation_pool", None)
            if pool is not None:
                hover &= pool.kind == 0
        return hover

    def _policy_blocks(self) -> torch.Tensor:
        """(N,) every environment's SAPG block (sapg.bind_policy_blocks; 0 without SAPG): the block whose rate its
        episodes pay. The smoothness lanes carry their own block's (sapg.BlockLayout)."""
        env = self._env
        ids = getattr(env, "policy_block_ids", None)
        return torch.zeros(env.num_envs, dtype=torch.long, device=env.device) if ids is None else ids

    def _statistics_blocks(self) -> torch.Tensor:
        """(N,) the block whose statistics each environment's episodes feed: its block on a training lane, -1 on a
        smoothness lane (in no block's statistics, core/rl/smoothness_lanes.py)."""
        return torch.where(training_lanes(self._env), self._policy_blocks(), -1)

    def _block_membership(self) -> torch.Tensor:
        """(N, blocks) bool: the training lanes of every block."""
        return self._statistics_blocks()[:, None] == self._fixed_block_ids

    def _step_cost(self) -> torch.Tensor:
        """Minus this step's weighted reward of the *_cost terms (computed before this term) [reward units]."""
        manager = self._env.reward_manager
        if self._cost_ids is None:
            names = list(manager.active_terms)
            own = names.index(TERM_NAME)
            self._cost_ids = [i for i, name in enumerate(names) if name.endswith("_cost")]
            if not self._cost_ids or max(self._cost_ids) > own:
                raise ValueError("The balanced failure settlement must come after every *_cost reward term.")
            # The columns as a device index: a Python list index uploads (and synchronizes) at every step.
            self._fixed_cost_columns = torch.tensor(self._cost_ids, dtype=torch.long, device=manager._step_reward.device)
        return -manager._step_reward.index_select(1, self._fixed_cost_columns).sum(-1) * self.dt

    def _all_reduce(self, values: torch.Tensor) -> torch.Tensor:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(values)
        return values

    # -- reward -------------------------------------------------------------------------------------------------
    def __call__(self, env, update_steps: int | None = None, initial_g: float | Sequence[float] | None = None,
                 initial_cost_rate: float | Sequence[float] | None = None, delta: float | None = None) -> torch.Tensor:
        manager = env.termination_manager
        elapsed = env.episode_length_buf
        failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for name in self.failure_names:
            failed |= manager.get_term(name)
        succeeded = manager.get_term(SUCCESS_TERM) & ~failed
        timed_out = torch.zeros_like(failed)
        for name in self.time_out_names:
            timed_out |= manager.get_term(name)
        timed_out &= ~failed & ~succeeded
        # Discounted per-episode cost rate of the step that just happened (j = elapsed, 1-based).
        weight = self._fixed_discount_powers[(elapsed - 1).clamp(0, self.horizon)]
        self.episodes.cost_num += weight * self._step_cost()
        self.episodes.cost_den += weight * self.dt
        done = manager.dones
        blocks = self._statistics_blocks()
        ended = done & (blocks >= 0)
        remaining = (self.horizon - elapsed).clamp(0, self.horizon)
        tail = torch.where(failed, self.episodes.kappa * self._fixed_unit_tail[remaining], torch.zeros_like(remaining,
                                                                                                          dtype=torch.float32))
        if self._ladder is None:
            # g's success share: hover-start episodes only; the waiting path's cost (c_hat) keeps every time-out. The
            # cohort counts are sums of 0 / 1 (exact in any order): every environment adds its share to its block's
            # row, 0 unless it ended counted (no host selection).
            counted = (ended & self._hover_start_episodes()).float()
            slots = self.episodes.start_update % self.cohort_slots
            rows = blocks.clamp_min(0)
            self.counters.cohorts.index_put_((slots, rows, torch.zeros_like(slots)), succeeded.float() * counted,
                                             accumulate=True)
            self.counters.cohorts.index_put_((slots, rows, torch.ones_like(slots)), counted, accumulate=True)
        else:
            # The ladder's cohorts (native hover starts; g's numerator: paid a row, did not fail), its diagnostics
            # and the failures' tails, by block: one launch, no host read.
            ladder = self._ladder
            self._ladder_counts(done=done, block=blocks, source=ladder.ended_source, confirmed=ladder.ended_h,
                                start=ladder.ended_h0, paid=ladder.ended_paid, paid_mask=ladder.ended_paid_mask,
                                final=ladder.ended_final, ended_failed=ladder.ended_failed, failure=failed,
                                elapsed=elapsed,
                                start_update=self.episodes.start_update, tail=tail, kappa=self.episodes.kappa,
                                native_hover=LADDER_START_SOURCE_NATIVE_HOVER, cohort_slots=self.cohort_slots,
                                first_paid=self.episodes.first_paid, cohorts=self.counters.cohorts,
                                failures=self.counters.failures)
        # Every environment's ending time-out adds its episode's cost rate to its own row (summed per block once per
        # update; no host selection).
        waits = ended & timed_out
        rates = self.episodes.cost_num / self.episodes.cost_den.clamp_min(1e-9)
        self.counters.waits += torch.stack((torch.where(waits, rates, 0.0), waits.float()), dim=1)
        self.schedule.steps += 1
        if self.schedule.steps % self.update_steps == 0:
            self._end_update()
        return tail / self.dt

    def _end_update(self) -> None:
        state = self.schedule
        state.update += 1
        complete = state.update - self.cohort_delay
        slot = complete % self.cohort_slots
        columns = self.counters.cohorts.shape[2]
        member = self._block_membership()
        # Every block's sums of the environments' time-out (and failure) rows and its training lanes.
        rows = (self.counters.waits if self._ladder is None
                else torch.cat((self.counters.waits, self.counters.failures), dim=1))
        sums = (rows[:, None, :] * member[:, :, None]).sum(0)
        cohorts = (self.counters.cohorts[slot] if complete >= 0
                   else self.counters.cohorts.new_zeros(self.blocks, columns))
        # One all-reduce of every block's (cohort row, time-out sums[, failure sums], lanes).
        totals = self._all_reduce(torch.cat((cohorts, sums, member.sum(0, dtype=torch.float32)[:, None]), dim=1))
        totals = totals.double()
        if complete >= 0:
            self.counters.cohorts[slot] = 0.0
            successes, starts = totals[:, cohort.NUMERATOR], totals[:, cohort.STARTS]
            state.success_a = self.beta * state.success_a + (1 - self.beta) * successes
            state.success_b = self.beta * state.success_b + (1 - self.beta) * starts
            state.success_share = torch.where(state.success_b > 0, state.success_a / state.success_b,
                                              state.success_share)
            state.ladder_a = self.beta * state.ladder_a + (1 - self.beta) * totals[:, 2:columns]
        cost_sum, count = totals[:, columns], totals[:, columns + 1]
        self.counters.waits.zero_()
        if self._ladder is not None:
            tail_sum, kappa_sum, failures = totals[:, columns + 2], totals[:, columns + 3], totals[:, columns + 4]
            self.counters.failures.zero_()
            state.failure_tail = torch.where(failures > 0, tail_sum / failures, state.failure_tail)
            state.failure_kappa = torch.where(failures > 0, kappa_sum / failures, state.failure_kappa)
        state.lanes = totals[:, -1]
        state.cost_a = self.beta * state.cost_a + (1 - self.beta) * cost_sum
        state.cost_b = self.beta * state.cost_b + (1 - self.beta) * count
        state.time_out_window = torch.cat((state.time_out_window[1:], count[None]))
        published = (state.time_out_window.sum(0) >= MIN_TIME_OUTS) & (state.cost_b > 0)
        state.cost_rate = torch.where(published, state.cost_a / state.cost_b, state.cost_rate)
        state.g = state.g + (ramp_target(state.success_share) - state.g).clamp(0.0, RAMP_STEP)
        self._block_kappa = self.kappa().float()
        self._schedule_log = self._build_schedule_log()

    def kappa(self) -> torch.Tensor:
        """(blocks,) float64: every block's rate ``g_b [c_hat_b - delta]_+`` [1/s]."""
        return self.schedule.g * (self.schedule.cost_rate - self.delta).clamp_min(0.0)

    def _build_schedule_log(self) -> dict[str, float]:
        """The schedule's log entries (they change once per update; the update's one host transfer): every block's g,
        c_hat, kappa, S and time-outs, the lane means of g, c_hat and kappa, the leader's S and time-outs; with the
        ladder every block's share diagnostics, failure tail and failure kappa and the leader's diagnostics under the
        unsuffixed names - ratios of the cohort EMAs, an entry only once its denominator is positive."""
        state = self.schedule
        values = [state.g, state.cost_rate, self.kappa(), state.success_share, state.time_out_window.sum(0),
                  state.lanes]
        if self._ladder is not None:
            values += [state.failure_tail, state.failure_kappa, state.success_a, state.success_b]
        host = torch.cat((torch.stack(values, dim=1), state.ladder_a), dim=1).tolist()
        lanes = [row[5] for row in host]
        weights = [lane / sum(lanes) for lane in lanes]
        log = {}
        for index, name in enumerate(BLOCK_LOG_NAMES):
            for block, row in enumerate(host):
                log[f"{LOG_PREFIX}{name}_block{block}"] = row[index]
            if name in LANE_MEAN_LOG_NAMES:
                log[LOG_PREFIX + name] = sum(weight * row[index] for weight, row in zip(weights, host))
            else:
                log[LOG_PREFIX + name] = host[-1][index]
        if self._ladder is None:
            return log
        for block, row in enumerate(host):
            suffix = f"_block{block}"
            log[f"{LOG_PREFIX}failure_tail{suffix}"], log[f"{LOG_PREFIX}failure_kappa{suffix}"] = row[6], row[7]
            # The cohort EMAs by column: (numerator, starts, ladder columns 2..).
            ema = row[8:]
            for name, numerator, denominator in (("share_earned", cohort.EARNED, cohort.STARTS),
                                                 ("share_final_hold", cohort.FINAL_HOLD, cohort.STARTS),
                                                 ("share_final", cohort.FINAL, cohort.STARTS),
                                                 ("failed_given_earned", cohort.EARNED_FAILED, cohort.EARNED)):
                if ema[denominator] > 0:
                    log[f"{LOG_PREFIX}{name}{suffix}"] = ema[numerator] / ema[denominator]
        ema = host[-1][8:]  # the leader's

        def share(name, numerator, denominator):
            if ema[denominator] > 0:
                log[LOG_PREFIX + name] = ema[numerator] / ema[denominator]

        columns, labels = self._ladder_counts.columns, self._ladder_labels
        share("share_earned", cohort.EARNED, cohort.STARTS)
        share("share_final_hold", cohort.FINAL_HOLD, cohort.STARTS)
        share("share_final", cohort.FINAL, cohort.STARTS)
        share("failed_given_earned", cohort.EARNED_FAILED, cohort.EARNED)
        # By the start row h0 (0: none passed, else the label of the last row the start passed) and by the highest paid
        # row's label.
        for h0, label in enumerate(("none",) + labels):
            share(f"failed_given_earned_start_h0_{label}", columns.failed_by_start + h0, columns.earned_by_start + h0)
        for index, label in enumerate(labels):
            share(f"failed_given_earned_highest_paid_row_{label}", columns.failed_by_row + index,
                  columns.earned_by_row + index)
        edges = ("0",) + tuple(f"{edge:g}" for edge in cohort.FAILURE_TIME_EDGES_S) + ("inf",)
        for index in range(len(edges) - 1):
            share(f"earned_failure_time_{edges[index]}_{edges[index + 1]}s", columns.failed_by_time + index,
                  cohort.EARNED_FAILED)
        log[LOG_PREFIX + "failure_tail"] = host[-1][6]
        log[LOG_PREFIX + "failure_kappa"] = host[-1][7]
        return log

    def reset(self, env_ids=None) -> None:
        ids = row_index(env_ids)
        # Every environment latches its block's rate.
        self.episodes.kappa[ids] = self._block_kappa[self._policy_blocks()[ids]]
        fill_rows(self.episodes.start_update, ids, self.schedule.update)
        fill_rows(self.episodes.cost_num, ids, 0.0)
        fill_rows(self.episodes.cost_den, ids, 0.0)
        fill_rows(self.episodes.first_paid, ids, -1)
        log = getattr(self._env, "extras", {}).get("log")
        if isinstance(log, dict):
            log.update(self._schedule_log)


def balanced_failure_contract(env) -> dict | None:
    rewards = getattr(env.cfg, "rewards", None)
    term = getattr(rewards, TERM_NAME, None) if rewards is not None else None
    if term is None:
        return None
    func = term.func if isinstance(term.func, type) else type(term.func)
    if func is not BalancedFailureTail or float(term.weight) != 1.0:
        raise ValueError("balanced_failure_tail must be the BalancedFailureTail term at weight 1.")
    tracker = get_task_state(env) if getattr(env, "action_manager", None) is not None else None
    if getattr(tracker, "ladder", None) is None:
        statistic = ("the block's success share over its hover-start cohorts (EMA counts; near starts and "
                     "continuation-pool restores excluded)")
    else:
        statistic = ("the block's share of paid-row episodes that did not fail (ended_paid > 0 and not ended_failed) "
                     "over its native-hover start cohorts (EMA counts; tracker.ladder.ended_source)")
    return {"kind": "balanced_absorbing_failure_tail", "gamma": float(DISCOUNT),
            "blocks": "every SAPG block its own schedule from its own training lanes (one block without SAPG); every "
                      "environment pays its block's kappa (a smoothness lane its own block's)",
            "kappa": "g_b * max(c_hat_b - delta, 0) of the environment's block, latched at reset",
            "delta": float(term.params["delta"]),
            "c_hat": {"samples": "completed time-out episodes of the block's stochastic training lanes",
                      "rate": "discounted mean of the *_cost terms per second", "half_life_updates": HALF_LIFE_UPDATES,
                      "min_time_outs_20_updates": MIN_TIME_OUTS, "initial": INITIAL_COST_RATE},
            "g": {"statistic": statistic, "ramp": list(RAMP), "step_per_update": RAMP_STEP, "monotone": True},
            "update_steps": int(term.params["update_steps"]), "checkpointed": False, "weight": 1.0}


__all__ = ["BalancedFailureTail", "TERM_NAME", "balanced_failure_contract", "early_failure_rate", "policy_blocks",
           "ramp_target"]
