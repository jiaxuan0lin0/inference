from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from manipulation.tasks.functional_grasping.core.rl.episode_metrics import MetricTable
from manipulation.tensor_checks import require

from .target_sampling_kernel import OrderedRowReach

"""Progress-prioritized target sampling with a legacy recent-success fallback, and the in-episode ladder's sampler
(LadderTargetSampler, AdjustOnTable's plan B)."""


TARGET_SAMPLING_UNIFORM_MIX = 0.20


TARGET_SAMPLING_PROGRESS_SCALE = 2.0


TARGET_SAMPLING_CURRICULUM_FAILURE_SCALE = 0.25


TARGET_SAMPLING_MASTERED_BUDGET_CAP = 0.20


TARGET_SUCCESS_EMA_ALPHA = 0.30


TARGET_SUCCESS_EMA_EPISODES = 1024


class FailureWeightedTargetSampler:
    """Prioritize less advanced targets when curriculum statistics are supplied.

    Curriculum success rates must describe completed cohorts at the current
    difficulty epoch. Missing rates use the neutral prior 0.5, never the legacy
    EMA. Progress supplies the main weight; failure can increase it by at most
    25%. The uniform mixture keeps every selected target represented.

    With controller-certified mastery, the mastered group's review budget is
    its fraction of selected targets, capped at 20%, and shared uniformly.
    Unfinished targets receive the remainder, retaining progress weights and
    uniform coverage within that group. A sole group receives 100%.
    The controller, rather than this sampler, certifies final-difficulty cohort
    evidence and removes mastery when performance degrades.

    Without curriculum inputs, preserve recent-failure sampling for Contact and
    old callers/checkpoints. The EMA starts at 0.5. Its per-outcome decay gives
    alpha=0.30 after 1024 outcomes of *that target*, independent of
    environment/reset batch size.
    Updates are vectorized over episodes, with only a loop over target slots.

    Probabilities govern episode resets, not the share of collected time steps:
    targets with longer episodes can occupy more environments and rollout steps.
    """

    def __init__(self, target_ids: tuple[int, ...], device: str | torch.device):
        if not target_ids or len(set(target_ids)) != len(target_ids):
            raise ValueError("Target IDs must be non-empty and unique.")
        self.target_ids = target_ids
        self.success_ema = torch.full(
            (len(target_ids),), 0.5, dtype=torch.float64, device=device
        )
        self.outcomes = torch.zeros(
            len(target_ids), dtype=torch.long, device=device
        )

    def probabilities(
        self,
        curriculum_levels: torch.Tensor | None = None,
        curriculum_success_rates: torch.Tensor | None = None,
        curriculum_mastered: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return reset probabilities in selected-target order.

        Curriculum vectors must be on-device floating tensors of shape ``(N,)``
        containing finite values in [0, 1]. Rates require curriculum levels;
        omitted rates are treated as unknown (0.5) for every target.
        A mastery mask must be an on-device boolean ``(N,)`` tensor and requires
        both levels and rates. Without a mask, preserve the ungrouped behavior.
        """
        return self._sampling_statistics(
            curriculum_levels, curriculum_success_rates, curriculum_mastered
        )[0]

    def _curriculum_vector(self, value: torch.Tensor, name: str) -> torch.Tensor:
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != self.success_ema.shape
            or not value.is_floating_point()
            or value.device != self.success_ema.device
        ):
            raise ValueError(
                f"{name} must be an on-device floating tensor of shape "
                f"({len(self.target_ids)},)."
            )
        require(torch.isfinite(value) & (value >= 0.0) & (value <= 1.0), ValueError, f"{name} must contain finite values in [0, 1].")
        return value.to(dtype=self.success_ema.dtype)

    def _sampling_statistics(
        self,
        curriculum_levels: torch.Tensor | None,
        curriculum_success_rates: torch.Tensor | None,
        curriculum_mastered: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if curriculum_mastered is not None:
            if curriculum_levels is None or curriculum_success_rates is None:
                raise ValueError("Curriculum mastery requires both curriculum levels and success rates.")
            if (
                not isinstance(curriculum_mastered, torch.Tensor)
                or curriculum_mastered.shape != self.success_ema.shape
                or curriculum_mastered.dtype != torch.bool
                or curriculum_mastered.device != self.success_ema.device
            ):
                raise ValueError(
                    "Curriculum mastery must be an on-device boolean tensor "
                    f"of shape ({len(self.target_ids)},)."
                )
        if curriculum_levels is None:
            if curriculum_success_rates is not None:
                raise ValueError("Curriculum success rates require curriculum levels.")
            levels, rates = None, None
            weights = (1.0 - self.success_ema).clamp_min(1.0e-6)
        else:
            levels = self._curriculum_vector(curriculum_levels, "Curriculum levels")
            rates = (
                torch.full_like(self.success_ema, 0.5)
                if curriculum_success_rates is None
                else self._curriculum_vector(
                    curriculum_success_rates, "Curriculum success rates"
                )
            )
            weights = (1.0 + TARGET_SAMPLING_PROGRESS_SCALE * (1.0 - levels)) * (
                1.0 + TARGET_SAMPLING_CURRICULUM_FAILURE_SCALE * (1.0 - rates)
            )
        probabilities = (
            TARGET_SAMPLING_UNIFORM_MIX / len(self.target_ids)
            + (1.0 - TARGET_SAMPLING_UNIFORM_MIX) * weights / weights.sum()
        )
        if curriculum_mastered is not None:
            mastered_count = int(curriculum_mastered.sum().item())
            unfinished_count = len(self.target_ids) - mastered_count
            if not unfinished_count:
                probabilities = torch.full_like(weights, 1.0 / mastered_count)
            elif mastered_count:
                mastered_budget = min(
                    mastered_count / len(self.target_ids), TARGET_SAMPLING_MASTERED_BUDGET_CAP
                )
                unfinished_weights = weights[~curriculum_mastered]
                probabilities[curriculum_mastered] = mastered_budget / mastered_count
                probabilities[~curriculum_mastered] = (1.0 - mastered_budget) * (
                    TARGET_SAMPLING_UNIFORM_MIX / unfinished_count
                    + (1.0 - TARGET_SAMPLING_UNIFORM_MIX)
                    * unfinished_weights / unfinished_weights.sum()
                )
        return probabilities, levels, rates, curriculum_mastered

    def update(self, target_slots: torch.Tensor, success: torch.Tensor) -> None:
        if (
            target_slots.ndim != 1
            or target_slots.dtype != torch.long
            or success.shape != target_slots.shape
            or success.dtype != torch.bool
            or target_slots.device != self.success_ema.device
            or success.device != self.success_ema.device
        ):
            raise ValueError("Expected matching on-device target slots and boolean outcomes.")
        require(~((target_slots < 0) | (target_slots >= len(self.target_ids))), ValueError,
                "Outcome target slot is outside the selected target set.")
        if not target_slots.numel():
            return
        log_decay = math.log1p(-TARGET_SUCCESS_EMA_ALPHA) / TARGET_SUCCESS_EMA_EPISODES
        # Stable grouping preserves the original order of outcomes for each
        # target.  A per-target Python loop synchronizes thousands of times
        # per reset when training across a large object/rest-pose selection.
        order = torch.argsort(target_slots, stable=True)
        sorted_slots = target_slots[order]
        # bincount on CUDA reads the largest slot on the host; the same integer counts by index_add_.
        counts = torch.zeros(len(self.target_ids), dtype=torch.long, device=target_slots.device).index_add_(
            0, target_slots, torch.ones(target_slots.shape, dtype=torch.long, device=target_slots.device))
        group_start = torch.cumsum(counts, dim=0) - counts
        position = torch.arange(len(sorted_slots), device=target_slots.device) - group_start[sorted_slots]
        age = (counts[sorted_slots] - 1 - position).to(self.success_ema.dtype)
        weighted = torch.exp(age * log_decay) * success[order].to(self.success_ema.dtype)
        totals = torch.zeros_like(self.success_ema).scatter_add_(0, sorted_slots, weighted)
        self.success_ema.copy_((torch.exp(counts.to(self.success_ema.dtype) * log_decay) * self.success_ema
                                - math.expm1(log_decay) * totals).clamp(0.0, 1.0))
        self.outcomes.add_(counts)

    @staticmethod
    def _configuration() -> dict:
        return {
            "uniform_mix": TARGET_SAMPLING_UNIFORM_MIX,
            "ema_alpha": TARGET_SUCCESS_EMA_ALPHA,
            "ema_episodes": TARGET_SUCCESS_EMA_EPISODES,
        }

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "target_ids": list(self.target_ids),
            "configuration": self._configuration(),
            "success_ema": self.success_ema.cpu().tolist(),
            "outcomes": self.outcomes.cpu().tolist(),
        }

    def validate_state_dict(self, state: dict) -> None:
        if (
            not isinstance(state, dict)
            or type(state.get("version")) is not int
            or state["version"] != 1
            or state.get("target_ids") != list(self.target_ids)
            or state.get("configuration") != self._configuration()
        ):
            raise ValueError("Target sampling checkpoint configuration does not match.")
        rates, counts = state.get("success_ema"), state.get("outcomes")
        if (
            not isinstance(rates, list)
            or not isinstance(counts, list)
            or len(rates) != len(self.target_ids)
            or len(counts) != len(self.target_ids)
        ):
            raise ValueError("Target sampling checkpoint has invalid vector sizes.")
        for rate, count in zip(rates, counts, strict=True):
            if (
                type(rate) not in (int, float)
                or not math.isfinite(rate)
                or not 0.0 <= rate <= 1.0
                or type(count) is not int
                or not 0 <= count <= torch.iinfo(torch.long).max
                or (count == 0 and rate != 0.5)
            ):
                raise ValueError("Target sampling checkpoint has invalid success statistics.")

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.success_ema.copy_(self.success_ema.new_tensor(state["success_ema"]))
        self.outcomes.copy_(self.outcomes.new_tensor(state["outcomes"]))

    def metrics(
        self,
        curriculum_levels: torch.Tensor | None = None,
        curriculum_success_rates: torch.Tensor | None = None,
        curriculum_mastered: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Per target the success EMA, the reset probability (``probabilities``, the table a stage draws from, else this
        sampler's own) and the outcome count, plus the curriculum inputs: one device-to-host copy."""
        computed, levels, rates, mastered = self._sampling_statistics(
            curriculum_levels, curriculum_success_rates, curriculum_mastered
        )
        probabilities = computed if probabilities is None else probabilities.to(computed)
        names = ["success_ema", "probability", "outcomes"]
        tensors = [self.success_ema, probabilities, self.outcomes.to(torch.float64)]
        if levels is not None:
            assert rates is not None
            names.extend(("curriculum_level", "curriculum_success_rate"))
            tensors.extend((levels, rates))
        if mastered is not None:
            names.extend(("mastered", "target_group_budget"))
            tensors.extend((mastered.to(torch.float64), torch.where(
                mastered, probabilities[mastered].sum(), probabilities[~mastered].sum()
            )))
        values = torch.stack(tensors).cpu().tolist()
        return {
            f"Curriculum/target_sampling/{target_id}/{name}": values[index][slot]
            for slot, target_id in enumerate(self.target_ids)
            for index, name in enumerate(names)
        }



LADDER_START_SOURCE_NATIVE_HOVER = 0
"""``tracker.ladder.start_source`` / ``ended_source`` of a native hover start (``ladder.py``
START_SOURCE_NATIVE_HOVER; near starts are 1, continuation-pool restores 2)."""

LADDER_START_SOURCE_NATIVE_NEAR = 1
"""``tracker.ladder.start_source`` / ``ended_source`` of a native near start (``ladder.py`` START_SOURCE_NATIVE_NEAR)."""

LADDER_REACH_EPISODES = 16
"""The row-reach EMA's weight is ``max(1 / LADDER_REACH_EPISODES, 1 / n)`` at a target's n-th sample: the running
mean of its first 16 samples, then an EMA of weight 1/16 (half-life 10.7 samples)."""

LADDER_MASTERED_FINAL_REACH = 0.9
"""A target is mastered while its final reach ``s = r_K`` is at least this (and it has LADDER_MASTERED_SAMPLES)."""

LADDER_MASTERED_SAMPLES = LADDER_REACH_EPISODES
"""The counted episodes a target needs before it can be mastered: the EMA's 16-sample warm-up (and rule C's old
16-episode window), so one lucky first episode (s = 1 at n = 1) does not count as mastered (the metrics and the easy
cohort; the probabilities have no mastered share)."""

LADDER_PRIORITY_EXPONENT = 2
"""Rule Q (user 12-18, logs/analysis/hotswap_sampler_20261218/DESIGN.md 3.2): a grasp's failure priority is
``x_g = (1 - s_g) ** LADDER_PRIORITY_EXPONENT``."""

LADDER_PRIORITY_FLOOR = 0.55
"""Rule Q: no grasp of a rank below this times the rank's uniform share (the review of solved grasps)."""

LADDER_NEAR_PRIORITY_FLOOR = 0.2
"""The unified start pool (user 12-21): a near item's weight at x = 0 (a solved near start), its x = 1 weight the shared
map's - so every item unsolved still draws near and hover alike - in place of rule Q's floor (hover items keep
LADDER_PRIORITY_FLOOR)."""

LADDER_NEAR_WARMUP_SAMPLES = 16
"""The unified start pool: a near item takes its own final reach once its grasp has this many counted near endings (the
row-reach EMA's 16-sample warm-up, LADDER_REACH_EPISODES); before, it has its grasp's hover item's weight."""

LADDER_PRIORITY_CAP = 5.0
"""Rule Q: no grasp of a rank above this times the rank's uniform share."""

LADDER_EASY_COHORT_GRASPS = 32
"""The easy cohort's size per sampler (a rank's): the first grasps to be mastered join it and stay for good - the
forgetting watch (user 12-18), a fixed set once full."""

LADDER_EASY_COHORT_SEED = 20261218
"""The seed of the easy cohort's order among grasps mastered at the same update (a hash of the seed and the global
grasp id: the same key on whichever rank holds the grasp)."""

LADDER_OUTCOME_COLUMNS = ("step", "rank", "env", "slot", "h", "near")
"""The columns of the ladder sampler's outcome events (int64, one row per counted ended episode): the control step it
ended at (``common_step_counter``), the rank and environment it ran in, its target slot in this rank's sampler (-1: an
uncounted ending), its confirmed rows ``h`` (0 .. K, the ladder snapshot's ``ended_h``) and its start type (0 a native
hover start, 1 a native near start). The canonical order of the events is (step, rank, env)."""

LADDER_SAMPLER_KIND = "ladder_row_reach"
# 2 (11-26): the state keyed by the parent grasp (its target rows pooled), the slots' grasps recorded; version 1 (per
# target row) is refused.
# 3 (Newton port, user 12-18): rule Q over the sampler's grasps (no progress term, no mastered share, normalized over
# the rank, not per object) and the easy cohort in the state; version 2 is refused.
# 4 (user 12-21): the unified start pool - rule Q over (grasp, start type) items, the near items' final-reach EMA in the
# state; a version 3 state loads only through the start_pool resume amendment (load_state_dict(from_version_3=True):
# the near EMAs start empty).
LADDER_SAMPLER_VERSION = 4
# LadderTargetSampler.merge_metric_parts' per-target and per-grasp tables (their keys in the metrics).
LADDER_TARGET_TABLE = "Curriculum/target_sampling/ladder_sampler"
LADDER_GRASP_TABLE = "Curriculum/grasp_sampling/ladder_sampler"



class LadderTargetSampler:
    """AdjustOnTable's target sampler for the in-episode ladder (plan B A8, logs/analysis/fr3_ladder_20261125/
    PLAN_B_DESIGN.md; K-generic since plan C, PLAN_C_v2.md 4.5: the ladder layout's K rows), keyed by the PARENT GRASP
    (user 11-26, "失败率还是按照不同的物体和target对，不按照他们的摆放位置": a target row is a grasp in one rest mode, its
    placement a random initialisation).

    The ladder's rows k = 1 .. K are the task's layout (``row_labels``: its rows' log labels in row order,
    ladder.LadderLayout.labels() "01_0", "10_8.1", ..., given by the task at construction; B 13, A 22 rows). Each target
    slot ``t`` (this sampler's selected-target order) belongs to one grasp ``g(t)`` (``grasp_of_target``: per slot its
    parent grasp's id, TargetSet.grasp_ids; a grasp's rows share one object, so a rank-local sampler holds whole
    grasps). State per grasp ``g`` (``grasp_ids``: ascending id): ``row_reach[g, k-1] = r_{g,k}`` (G, K) float64, the
    EMA of ``[h >= k]`` over the counted episodes of all of the grasp's rows (``h``: the confirmed rows at the episode's
    end, the unpaid start-block and restored rows included - so a start block's chained confirmations raise the reach of
    the rows below its top), and ``outcomes[g] = n_g`` (G,) int64, its counted episodes. Prior 0; the n-th sample has
    weight ``max(1/16, 1/n)``, so the first sample replaces the prior. ``progress p_g = mean_k r_{g,k}`` and ``final
    reach s_g = r_{g,K}``.

    ``apply(events)`` takes a batch of ended episodes (rows of LADDER_OUTCOME_COLUMNS, their target slots, in any order),
    maps each slot to its grasp (a (T,) device lookup) and applies them per grasp in the canonical order (end step, rank,
    env) - per grasp the recursion ``n += 1; r += w ([h >= k] - r)`` in that order, one Warp thread per grasp
    (target_sampling_kernel.py, no atomics) - and publishes the new reset probabilities. A sampler over a subset of the
    objects (a rank's) applied the events of its grasps gets those grasps' state bit for bit.

    Probabilities, rule Q (user 12-18: more practice for the grasps that fail, a floor so solved ones keep being
    reviewed; logs/analysis/hotswap_sampler_20261218/DESIGN.md 3.2): over the sampler's G grasps (a rank's, not per
    object) ``x_g = (1 - s_g)^2``, ``mu = mean_g x_g`` and ``G P_g = 1 + (x_g - mu) / max(mu / (1 - 0.55),
    (1 - mu) / (5 - 1))`` - a centred linear map of the squared failure, so every grasp gets at least 0.55 and at most 5
    times the uniform share 1 / G, and equal final reaches (all solved, all unseen) give the uniform draw. No progress
    term and no mastered share: a grasp's priority falls only as its own final reach rises. ``grasp_probability`` (G,)
    float64 is P (it sums to 1 over the rank); an object's share is the sum of its grasps'. ``probability`` (T,) is a
    row's share, its grasp's probability over the grasp's rows (the hover draw over the rank's table: the grasp by its
    probability, then one of its rows uniformly; core/mdp/reset.py builds the near draw from it). They change only in
    ``apply`` and ``load_state_dict`` (one batched pass, _publish): a reset reads them without a host synchronization.

    The easy cohort (the forgetting watch, user 12-18): ``easy_cohort`` (G,) bool, the first LADDER_EASY_COHORT_GRASPS
    grasps of the sampler to be mastered (``s_g >= 0.9 and n_g >= 16``; grasps mastered at the same publication in the
    order of a seeded hash of their global id), kept for good - a fixed set once full, so a member that regresses stays
    in it (a moving mastered band would drop it). The metrics report its members' final reach and the success of its
    counted episodes per update (``easy_cohort_events``, ``easy_cohort_successes``: the cohort before that update's
    joins).

    The unified start pool (version 4, user 12-21): rule Q over (grasp, start type) ITEMS. Every grasp has a hover
    item; a grasp with a near-capable row in some physics bin (``set_near_items``, the reset's arm start table) also has
    a near item. A hover item's final reach is ``s_g`` above (native hover endings); a near item's is ``near_reach[g]``,
    the same EMA of the final row's confirmation over its grasp's native NEAR endings (the events' ``near`` column, the
    same ordered recursion), with ``near_outcomes[g]`` counted endings. Before LADDER_NEAR_WARMUP_SAMPLES of them a near
    item takes its grasp's hover item's weight (rule 甲's 50/50). The centred map above runs over the rank's items
    (``x = (1 - s)^2`` each, their mean, floor 0.55 and cap 5): ``w(x)``; a warm near item's weight is remapped to its own
    floor, ``f + (w - w(0)) (w(1) - f) / (w(1) - w(0))`` (f = LADDER_NEAR_PRIORITY_FLOOR: x = 0 -> f, x = 1 keeps w(1));
    the weights are then renormalized over the rank's items. The draw is the item draw in two steps: the grasp by its
    items' share ``grasp_probability`` (one of its rows uniformly, as before), then the near coin ``near_coin`` = its
    near item's share of the grasp's (core/mdp/reset.py, after the hover row; a near coin without a near-capable row in
    the environment's bin starts hover there).

    The full-table checkpoint and metrics suit the 1000-grasp runs, not 30M targets.
    """

    def __init__(self, target_ids: tuple[int, ...], target_object: torch.Tensor, object_count: int,
                 device: str | torch.device, *, row_labels: tuple[str, ...], grasp_of_target: tuple[int, ...],
                 near_share: float, reports: bool = True) -> None:
        """``target_object``: (T,) int64, each slot's object index in [0, object_count); ``row_labels``: the ladder
        layout's row labels in row order (K = their count, the checkpoint's and the metrics' rows);
        ``grasp_of_target``: (T,) each slot's parent grasp id (a grasp's slots on one object); ``near_share``: rule 甲's
        near share (core/mdp/settled_wrap.WRAP_START_SHARE), the coin without statistics (playback); ``reports``:
        whether ``metrics`` returns the table through the reset's extras - one process; a rank-local run's ranks send
        their parts (metric_part) to rank 0 instead (stages/adjustontable/rank_local.py)."""
        if not target_ids or len(set(target_ids)) != len(target_ids):
            raise ValueError("Target IDs must be non-empty and unique.")
        row_labels = tuple(row_labels)
        if (not row_labels or any(not isinstance(label, str) or not label for label in row_labels)
                or len(set(row_labels)) != len(row_labels)):
            raise ValueError("The ladder sampler needs the layout's row labels: non-empty, unique strings.")
        grasps = np.asarray(grasp_of_target, dtype=np.int64)
        if grasps.shape != (len(target_ids),):
            raise ValueError("The ladder sampler needs each target slot's parent grasp id.")
        device = torch.device(device)
        if (not isinstance(target_object, torch.Tensor) or target_object.shape != (len(target_ids),)
                or target_object.dtype != torch.long or isinstance(object_count, bool) or object_count < 1):
            raise ValueError("The ladder sampler needs each target slot's object index, (T,) int64.")
        target_object = target_object.to(device)
        require((target_object >= 0) & (target_object < object_count), ValueError,
                "A target slot's object index is outside the scene's objects.")
        self.target_ids = tuple(target_ids)
        self.grasp_of_target = tuple(grasps.tolist())
        unique, index = np.unique(grasps, return_inverse=True)
        self.grasp_ids = tuple(unique.tolist())
        """The sampler's grasps in ascending id (its state rows)."""
        self.target_grasp = torch.from_numpy(index.reshape(-1)).to(device=device, dtype=torch.long)
        """(T,) each slot's grasp index into ``grasp_ids`` (the events' slot -> grasp lookup)."""
        grasps = len(self.grasp_ids)
        self.grasp_object = torch.zeros(grasps, dtype=torch.long, device=device).scatter_(0, self.target_grasp,
                                                                                          target_object)
        require(self.grasp_object[self.target_grasp] == target_object, ValueError,
                "A grasp's target rows must share one object.")
        self.grasp_rows = torch.zeros(grasps, dtype=torch.long, device=device).index_add_(
            0, self.target_grasp, torch.ones_like(self.target_grasp))
        """(G,) each grasp's target rows (its rest modes)."""
        self.row_labels = row_labels
        self.rows = len(row_labels)
        """K, the layout's row count: an episode's confirmed rows ``h`` run from 0 to K."""
        self.target_object = target_object
        self.reports = bool(reports)
        self.row_reach = torch.zeros(grasps, self.rows, dtype=torch.float64, device=device)
        self.outcomes = torch.zeros(grasps, dtype=torch.long, device=device)
        self.grasp_probability = torch.empty(grasps, dtype=torch.float64, device=device)
        self.probability = torch.empty(len(target_ids), dtype=torch.float64, device=device)
        self.revision = 0
        """Bumped at every publication of ``probability`` (_publish): a reset's cumulative tables follow it."""
        self.applied_events = torch.zeros((), dtype=torch.long, device=device)
        """The number of counted events the last ``apply`` took (a device count, read with the log's transfer)."""
        require(torch.zeros(object_count, dtype=torch.long, device=device).index_add_(
            0, self.grasp_object, torch.ones_like(self.grasp_object)) > 0, ValueError,
                "Every object needs at least one selected grasp.")
        self._row_count = self.grasp_rows[self.target_grasp].to(torch.float64)
        self.uniform_probability = 1.0 / (grasps * self._row_count)
        """(T,) the probabilities without statistics (playback): rule Q at equal final reaches - every grasp of the
        sampler alike, then its rows alike."""
        self.easy_cohort = torch.zeros(grasps, dtype=torch.bool, device=device)
        """(G,) bool: the easy cohort's members (the first grasps to be mastered, kept for good; _publish)."""
        self.easy_cohort_events = torch.zeros((), dtype=torch.long, device=device)
        self.easy_cohort_successes = torch.zeros((), dtype=torch.long, device=device)
        """The last ``apply``'s counted episodes of the easy cohort's grasps and those that confirmed the final row
        (device counts, read with the log's transfer)."""
        # The cohort's join order: a splitmix64 hash of the seed and each global grasp id (wrapping uint64 array
        # arithmetic), ascending - the same key for a grasp on whichever rank holds it.
        key = (np.asarray(self.grasp_ids, dtype=np.uint64)
               + np.uint64(LADDER_EASY_COHORT_SEED * 0x9E3779B97F4A7C15 % 2 ** 64))
        key = (key ^ (key >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        key = (key ^ (key >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        key = key ^ (key >> np.uint64(31))
        self._cohort_order = torch.from_numpy(np.argsort(key, kind="stable").astype(np.int64)).to(device)
        self._update = OrderedRowReach(device, 1.0 / LADDER_REACH_EPISODES)
        # The unified start pool: the near items (set_near_items; none until the reset names them), their final-reach
        # EMA and counts, the published item weights' shares and the per-slot near coin.
        self.near_share = float(near_share)
        self.near_item = torch.zeros(grasps, dtype=torch.bool, device=device)
        self.near_reach = torch.zeros(grasps, 1, dtype=torch.float64, device=device)
        self.near_outcomes = torch.zeros(grasps, dtype=torch.long, device=device)
        self.hover_probability = torch.empty(grasps, dtype=torch.float64, device=device)
        self.near_probability = torch.empty(grasps, dtype=torch.float64, device=device)
        self.near_coin = torch.empty(len(target_ids), dtype=torch.float64, device=device)
        """(T,) each slot's near coin: its grasp's near item's share of the grasp's items (0 without a near item)."""
        self.applied_near_events = torch.zeros((), dtype=torch.long, device=device)
        # The start draws' (near coins, near starts) since the last apply, and the last update's (record_starts).
        self.start_counts = torch.zeros(2, dtype=torch.long, device=device)
        self.last_start_counts = torch.zeros(2, dtype=torch.long, device=device)
        self._update_near = OrderedRowReach(device, 1.0 / LADDER_REACH_EPISODES)
        self._publish()

    def set_near_items(self, slot_near_capable: torch.Tensor) -> None:
        """The near items: the grasps with a near-capable slot (``slot_near_capable`` (T,) bool, a row near-capable in
        some physics bin); publishes the probabilities."""
        if slot_near_capable.shape != (len(self.target_ids),) or slot_near_capable.dtype != torch.bool:
            raise ValueError("The near items need one bool per target slot.")
        self.near_item.copy_(torch.zeros_like(self.outcomes).index_add_(
            0, self.target_grasp, slot_near_capable.to(self.target_grasp.device).long()) > 0)
        self._publish()

    def record_starts(self, coin: torch.Tensor, near: torch.Tensor) -> None:
        """A start draw's near coins and near starts (the reset's, (n,) bool each; a coin without a near-capable row
        in the bin starts hover): counted until the next apply (the fallback rate). No host synchronization."""
        self.start_counts.add_(torch.stack((coin.sum(), near.sum())))

    @property
    def progress(self) -> torch.Tensor:
        """(G,) ``p_g = mean_k r_{g,k}``."""
        return self.row_reach.mean(1)

    @property
    def final_reach(self) -> torch.Tensor:
        """(G,) ``s_g = r_{g,K}``."""
        return self.row_reach[:, -1]

    @property
    def mastered(self) -> torch.Tensor:
        """(G,) bool: ``s_g >= LADDER_MASTERED_FINAL_REACH`` with at least LADDER_MASTERED_SAMPLES counted episodes of
        the grasp (all its rows)."""
        return (self.row_reach[:, -1] >= LADDER_MASTERED_FINAL_REACH) & (self.outcomes >= LADDER_MASTERED_SAMPLES)

    def apply(self, events: torch.Tensor) -> None:
        """Apply ended episodes (``(M, 6)`` int64 rows of LADDER_OUTCOME_COLUMNS, any order, on the sampler's device) to
        their slots' grasps in their canonical order and publish the new probabilities. A row with target slot -1 is
        an uncounted ending (the reset's packet keeps it instead of selecting the counted rows on the host) and changes
        nothing; so does an empty batch. No host synchronization."""
        device = self.row_reach.device
        if (not isinstance(events, torch.Tensor) or events.ndim != 2 or events.shape[1] != len(LADDER_OUTCOME_COLUMNS)
                or events.dtype != torch.long or events.device != device):
            raise ValueError("Ladder outcome events must be on-device int64 rows of "
                             f"{LADDER_OUTCOME_COLUMNS}.")
        # The start draws' counts since the last apply become the last update's.
        self.last_start_counts.copy_(self.start_counts)
        self.start_counts.zero_()
        if not events.shape[0]:
            self.applied_events = torch.zeros((), dtype=torch.long, device=device)
            self.applied_near_events = torch.zeros((), dtype=torch.long, device=device)
            self.easy_cohort_events = torch.zeros((), dtype=torch.long, device=device)
            self.easy_cohort_successes = torch.zeros((), dtype=torch.long, device=device)
            return
        slots, rows, near = events[:, 3], events[:, 4], events[:, 5]
        counted = slots >= 0
        require((slots >= -1) & (slots < len(self.target_ids)), ValueError,
                "Outcome target slot is outside the selected target set.")
        require(~counted | (rows >= 0) & (rows <= self.rows) & ((near == 0) | (near == 1)), ValueError,
                f"An episode's confirmed rows must lie in [0, {self.rows}] and its start type be 0 or 1.")
        hover, near = counted & (near == 0), counted & (near == 1)
        self.applied_events, self.applied_near_events = hover.sum(), near.sum()
        # Each counted slot's grasp (the (T,) lookup); an uncounted ending stays -1 - per start type.
        grasp = self.target_grasp.index_select(0, slots.clamp_min(0))
        hover_grasps = torch.where(hover, grasp, -1)
        near_grasps = torch.where(near, grasp, -1)
        # The easy cohort's counted (hover) episodes and those that confirmed the final row (its members before this
        # update's joins).
        member = hover & self.easy_cohort.index_select(0, grasp)
        self.easy_cohort_events = member.sum()
        self.easy_cohort_successes = (member & (rows >= self.rows)).sum()
        # Stable sorts, least significant key first: the canonical (step, rank, env) order - the order of the sequential
        # recursion, whatever order the endings were queued in -, then per start type by grasp.
        order = torch.argsort(events[:, 2], stable=True)
        for column in (1, 0):
            order = order.index_select(0, torch.argsort(events.index_select(0, order)[:, column], stable=True))
        self._apply_runs(self._update, order, hover_grasps, rows, self.applied_events, self.row_reach, self.outcomes)
        # A near item's reach: the final row's confirmation (h >= K as the one row of a K = 1 recursion).
        self._apply_runs(self._update_near, order, near_grasps, (rows >= self.rows).long(), self.applied_near_events,
                         self.near_reach, self.near_outcomes)
        self._publish()

    def _apply_runs(self, update, order, grasps, rows, counted, reach, outcomes) -> None:
        """One ordered recursion over the events of ``grasps`` (-1: not this recursion's) in the canonical ``order``."""
        order = order.index_select(0, torch.argsort(grasps.index_select(0, order), stable=True))
        grasps, rows = grasps.index_select(0, order), rows.index_select(0, order)
        # Integer counts (exact in any order); bincount on CUDA would read the largest index on the host. The uncounted
        # rows (-1) sort first: every grasp's run starts after them.
        counts = torch.zeros(len(self.grasp_ids), dtype=torch.long, device=grasps.device).index_add_(
            0, grasps.clamp_min(0), (grasps >= 0).long())
        starts = torch.cumsum(counts, 0) - counts + (len(grasps) - counted)
        update(starts, counts, rows.contiguous(), reach, outcomes)

    def _publish(self) -> None:
        """Rule Q's probabilities and the easy cohort's joins from the current state: one batched pass over the
        sampler's grasps (float64; no host synchronization)."""
        self.revision += 1
        grasps = len(self.grasp_ids)
        # The items: every grasp's hover item, the near items of the grasps that have one. x = (1 - s)^2 per item (a near
        # item before its warm-up: its grasp's hover x), their mean over the rank's items and the centred map's scale:
        # the larger of the floor's (mu / (1 - floor): the weight of x = 0 is exactly the floor when it binds) and the
        # cap's ((1 - mu) / (cap - 1): the weight of x = 1 is exactly the cap when it binds); the scale is at least
        # 0.2247 (where the two meet), so no division by zero, and equal x give weight 1 everywhere.
        failure = (1.0 - self.row_reach[:, -1]).pow(LADDER_PRIORITY_EXPONENT)
        warm = self.near_item & (self.near_outcomes >= LADDER_NEAR_WARMUP_SAMPLES)
        near_failure = torch.where(warm, (1.0 - self.near_reach[:, 0]).pow(LADDER_PRIORITY_EXPONENT), failure)
        items = (grasps + self.near_item.sum()).to(torch.float64)
        mean = (failure.sum() + torch.where(self.near_item, near_failure, 0.0).sum()) / items
        scale = torch.maximum(mean / (1.0 - LADDER_PRIORITY_FLOOR), (1.0 - mean) / (LADDER_PRIORITY_CAP - 1.0))
        hover = 1.0 + (failure - mean) / scale
        shared = 1.0 + (near_failure - mean) / scale
        # A warm near item's own floor: w(0) -> LADDER_NEAR_PRIORITY_FLOOR, w(1) kept, linear in between.
        low, high = 1.0 - mean / scale, 1.0 + (1.0 - mean) / scale
        remapped = (LADDER_NEAR_PRIORITY_FLOOR
                    + (shared - low) * (high - LADDER_NEAR_PRIORITY_FLOOR) / (high - low))
        near = torch.where(warm, remapped, torch.where(self.near_item, shared, 0.0))
        # The shared map's weights sum to the item count (the deviations sum to 0); the remap moves the warm near items'
        # by (remapped - shared): the renormalization's sum, exact without warm near items.
        total = items + torch.where(warm, remapped - shared, 0.0).sum()
        torch.div(hover, total, out=self.hover_probability)
        torch.div(near, total, out=self.near_probability)
        # A grasp's share: its items' (it sums to 1 over the rank up to rounding); its near coin: the near item's part.
        torch.div(hover + near, total, out=self.grasp_probability)
        self.near_coin.copy_((near / (hover + near)).index_select(0, self.target_grasp))
        # A row's share: its grasp's probability over the grasp's rows (the rest modes alike).
        self.probability.copy_(self.grasp_probability.index_select(0, self.target_grasp) / self._row_count)
        # The easy cohort: the mastered grasps outside it, in the seeded order, join while there is room (a cumulative
        # count against the room; the members stay).
        candidate = (self.mastered & ~self.easy_cohort).index_select(0, self._cohort_order)
        room = LADDER_EASY_COHORT_GRASPS - self.easy_cohort.sum()
        joins = torch.zeros_like(self.easy_cohort).index_copy_(
            0, self._cohort_order, candidate & (torch.cumsum(candidate, 0) <= room))
        self.easy_cohort.logical_or_(joins)

    def _configuration_version_3(self) -> dict:
        """The version 3 sampler's configuration (rule Q over the grasps): what a version 3 state records."""
        return {"rows": list(self.row_labels), "reach_episodes": LADDER_REACH_EPISODES, "prior": 0.0,
                "rule": "q_centred_linear_map_of_the_squared_final_failure_over_the_samplers_grasps",
                "priority_exponent": LADDER_PRIORITY_EXPONENT, "priority_floor": LADDER_PRIORITY_FLOOR,
                "priority_cap": LADDER_PRIORITY_CAP,
                "mastered_final_reach": LADDER_MASTERED_FINAL_REACH, "mastered_samples": LADDER_MASTERED_SAMPLES,
                "easy_cohort_grasps": LADDER_EASY_COHORT_GRASPS, "easy_cohort_seed": LADDER_EASY_COHORT_SEED,
                "easy_cohort": "first_mastered_grasps_kept_for_good_ties_by_a_seeded_hash_of_the_grasp_id",
                "cohort": "every_sapg_blocks_training_lanes_native_hover_starts", "update": "ordered_per_ppo_update",
                "keyed_by": "parent_grasp_its_rows_pooled", "row_share": "grasp_probability_over_its_rows"}

    def _configuration(self) -> dict:
        return {**self._configuration_version_3(),
                "rule": "q_centred_linear_map_of_the_squared_final_failure_over_the_samplers_grasp_start_type_items",
                "items": "a_hover_item_per_grasp_a_near_item_per_grasp_with_a_near_capable_row",
                "near_cohort": "every_sapg_blocks_training_lanes_native_near_starts_final_row_reach",
                "near_priority_floor": LADDER_NEAR_PRIORITY_FLOOR, "near_warmup_samples": LADDER_NEAR_WARMUP_SAMPLES,
                "near_before_warmup": "the_grasps_hover_item_weight",
                "near_floor_map": "f_plus_w_minus_w0_times_w1_minus_f_over_w1_minus_w0_then_renormalized_over_items",
                "draw": "the_grasp_by_its_items_share_then_the_near_coin_its_near_items_share",
                "near_share_without_statistics": self.near_share}

    def state_dict(self) -> dict:
        return {"kind": LADDER_SAMPLER_KIND, "version": LADDER_SAMPLER_VERSION, "target_ids": list(self.target_ids),
                "grasp_of_target": list(self.grasp_of_target), "configuration": self._configuration(),
                "row_reach": self.row_reach.cpu().tolist(), "outcomes": self.outcomes.cpu().tolist(),
                "easy_cohort": self.easy_cohort.cpu().tolist(), "near_reach": self.near_reach[:, 0].cpu().tolist(),
                "near_outcomes": self.near_outcomes.cpu().tolist()}

    def validate_state_dict(self, state: dict, *, from_version_3: bool = False) -> None:
        """A version 4 state; ``from_version_3`` (the start_pool resume amendment only): a version 3 state instead
        (rule Q over the grasps, no near EMAs)."""
        version, configuration = ((3, self._configuration_version_3()) if from_version_3
                                  else (LADDER_SAMPLER_VERSION, self._configuration()))
        if (not isinstance(state, dict) or state.get("kind") != LADDER_SAMPLER_KIND
                or type(state.get("version")) is not int or state["version"] != version
                or state.get("target_ids") != list(self.target_ids)
                or state.get("grasp_of_target") != list(self.grasp_of_target)
                or state.get("configuration") != configuration):
            raise ValueError("Ladder target sampling checkpoint configuration does not match.")
        if not from_version_3:
            near, near_counts = state.get("near_reach"), state.get("near_outcomes")
            if (not isinstance(near, list) or not isinstance(near_counts, list) or len(near) != len(self.grasp_ids)
                    or len(near_counts) != len(self.grasp_ids) or not set(map(type, near)) <= {int, float}
                    or not set(map(type, near_counts)) <= {int}):
                raise ValueError("Ladder target sampling checkpoint has invalid near-item statistics.")
            values, counts = np.asarray(near, dtype=np.float64), np.asarray(near_counts, dtype=np.int64)
            if (not np.isfinite(values).all() or not ((values >= 0.0) & (values <= 1.0)).all()
                    or (counts < 0).any() or (values[counts == 0] != 0.0).any()):
                raise ValueError("Ladder target sampling checkpoint has invalid near-item statistics.")
        reach, counts = state.get("row_reach"), state.get("outcomes")
        if (not isinstance(reach, list) or not isinstance(counts, list) or len(reach) != len(self.grasp_ids)
                or len(counts) != len(self.grasp_ids)):
            raise ValueError("Ladder target sampling checkpoint has invalid table sizes.")
        # Per grasp a list of K plain numbers (int or float, no bool) and a plain int count (the builtins' C loops for
        # the types; the arrays for the values): every value finite in [0, 1], every count in [0, int64 max], and a
        # grasp without counted episodes all zeros.
        invalid = ValueError("Ladder target sampling checkpoint has invalid row-reach statistics.")
        if (not all(map(isinstance, reach, itertools.repeat(list))) or set(map(len, reach)) != {self.rows}
                or not set(map(type, counts)) <= {int} or not set(map(type, itertools.chain.from_iterable(reach))) <= {int, float}
                or not 0 <= min(counts) or not max(counts) <= torch.iinfo(torch.long).max):
            raise invalid
        values, outcomes = np.asarray(reach, dtype=np.float64), np.asarray(counts, dtype=np.int64)
        if (not np.isfinite(values).all() or not ((values >= 0.0) & (values <= 1.0)).all()
                or (values[outcomes == 0] != 0.0).any()):
            raise invalid
        # Per grasp a plain bool; at most LADDER_EASY_COHORT_GRASPS members, each with the samples mastery needs (a
        # member joined mastered, and its count never falls).
        cohort = state.get("easy_cohort")
        if (not isinstance(cohort, list) or len(cohort) != len(self.grasp_ids) or not set(map(type, cohort)) <= {bool}
                or sum(cohort) > LADDER_EASY_COHORT_GRASPS
                or (outcomes[np.asarray(cohort, dtype=bool)] < LADDER_MASTERED_SAMPLES).any()):
            raise ValueError("Ladder target sampling checkpoint has an invalid easy cohort.")

    def load_state_dict(self, state: dict, *, from_version_3: bool = False) -> None:
        """``from_version_3`` (the start_pool resume amendment): a version 3 state's hover statistics and easy cohort,
        the near items' EMAs empty (each near item at its grasp's hover weight until its warm-up)."""
        self.validate_state_dict(state, from_version_3=from_version_3)
        self.row_reach.copy_(self.row_reach.new_tensor(state["row_reach"]))
        self.outcomes.copy_(self.outcomes.new_tensor(state["outcomes"]))
        self.easy_cohort.copy_(self.easy_cohort.new_tensor(state["easy_cohort"]))
        if from_version_3:
            self.near_reach.zero_()
            self.near_outcomes.zero_()
            print(f"[INFO] Ladder target sampler: loaded a version 3 state of {len(self.grasp_ids)} grasps (start_pool "
                  "amendment); the near items' final-reach EMAs start empty (each at its grasp's hover weight until "
                  f"{LADDER_NEAR_WARMUP_SAMPLES} near endings).", flush=True)
        else:
            self.near_reach.copy_(self.near_reach.new_tensor(state["near_reach"]).unsqueeze(1))
            self.near_outcomes.copy_(self.near_outcomes.new_tensor(state["near_outcomes"]))
        self._publish()

    def metric_part(self, padded: int | None = None, padded_grasps: int | None = None) -> dict:
        """This sampler's part of the metrics (fixed shapes for the run: the rank-local log's per-target block):
        ``targets`` (P,) int64 its target ids in slot order, -1 beyond them (P = ``padded``, the run's largest local
        target count; default its own count), ``table`` (P, K + 5) per target row its grasp's r_{g,1..K}, n_g, p_g,
        s_g, probability (its share in this sampler's draw) and mastered flag (broadcast); ``grasps`` (Q,) int64 its
        grasp ids, -1 beyond them (Q = ``padded_grasps``, the run's largest local grasp count), ``grasp_table``
        (Q, K + 11) the same columns per grasp, its row count, its easy-cohort flag, its hover and near items' shares,
        its near item's final reach and counted near endings; ``events`` the last update's applied hover events,
        ``easy_cohort`` its easy cohort's (counted episodes, successes), ``near_events`` its applied near events and
        ``starts`` its start draws' (near coins, near starts). One host transfer (metric_device_part: a caller with
        more parts moves them together)."""
        values, finish = self.metric_device_part(padded, padded_grasps)
        return finish(values.cpu().numpy())

    def metric_device_part(self, padded: int | None = None, padded_grasps: int | None = None):
        """metric_part as (one float64 device vector, its host decoder): no host synchronization here."""
        padded = len(self.target_ids) if padded is None else int(padded)
        padded_grasps = len(self.grasp_ids) if padded_grasps is None else int(padded_grasps)
        reach = self.row_reach
        grasp_table = torch.cat((reach, self.outcomes.unsqueeze(1).to(reach.dtype), reach.mean(1, keepdim=True),
                                 reach[:, -1:], self.grasp_probability.unsqueeze(1),
                                 self.mastered.unsqueeze(1).to(reach.dtype),
                                 self.grasp_rows.unsqueeze(1).to(reach.dtype),
                                 self.easy_cohort.unsqueeze(1).to(reach.dtype),
                                 # The unified start pool: the items' shares, the near item's reach and its endings.
                                 self.hover_probability.unsqueeze(1), self.near_probability.unsqueeze(1),
                                 self.near_reach, self.near_outcomes.unsqueeze(1).to(reach.dtype)), 1)
        width = self.rows + 5
        padded_table = grasp_table.new_zeros(padded, width)
        padded_table[:len(self.target_ids)] = grasp_table[:, :width].index_select(0, self.target_grasp)
        padded_grasp_table = grasp_table.new_zeros(padded_grasps, grasp_table.shape[1])
        padded_grasp_table[:len(self.grasp_ids)] = grasp_table
        values = torch.cat((padded_table.flatten(), padded_grasp_table.flatten(),
                            torch.cat((torch.stack((self.applied_events, self.easy_cohort_events,
                                                    self.easy_cohort_successes, self.applied_near_events)),
                                       self.last_start_counts)).to(reach.dtype)))
        shapes, split = (tuple(padded_table.shape), tuple(padded_grasp_table.shape)), padded * width
        target_ids, grasp_ids = self.target_ids, self.grasp_ids

        def finish(host):
            targets = np.full(padded, -1, dtype=np.int64)
            targets[:len(target_ids)] = target_ids
            grasps = np.full(padded_grasps, -1, dtype=np.int64)
            grasps[:len(grasp_ids)] = grasp_ids
            return dict(targets=targets, table=host[:split].reshape(shapes[0]), grasps=grasps,
                        grasp_table=host[split:-6].reshape(shapes[1]), events=float(host[-6]),
                        easy_cohort=(float(host[-5]), float(host[-4])), near_events=float(host[-3]),
                        starts=(float(host[-2]), float(host[-1])))

        return values, finish

    @staticmethod
    def merge_metric_parts(parts: list[dict], row_labels: tuple[str, ...]) -> dict[str, float | MetricTable]:
        """The metrics of the run's samplers from every rank's part (metric_part; each grasp and its rows on one rank):
        per target row (tags naming the target id: a run above the per-target TensorBoard limit writes them to its
        target_metrics files) ``Curriculum/target_sampling/<id>/*``: ``row_reach_<label>`` (r_{g,k}), ``samples`` (n_g),
        ``progress`` (p_g), ``final_reach`` (s_g) and ``probability`` - its grasp's, broadcast - in ascending target id
        order, one MetricTable (LADDER_TARGET_TABLE); per grasp ``Curriculum/grasp_sampling/grasp_<id>/*`` (the same
        columns and its ``rows``; a ``grasp_<id>`` part is per target for the log) in ascending grasp id order, one
        MetricTable (LADDER_GRASP_TABLE); the constant-size summaries ``Curriculum/ladder_sampler/*``
        over the target rows (per row the number of rows with r >= 0.5 and >= 0.9, the mean p and s, the mastered and
        the unseen rows; ``samples`` the counted episodes, ``events`` those of the last update),
        ``Curriculum/ladder_sampler/grasps/*`` over the grasps (their count, mean p and s, mastered and unseen) and
        ``Curriculum/ladder_sampler/easy_cohort/*`` over every rank's easy cohort (one reduction over the merged grasp
        table: ``grasps`` its members, ``mastered`` those still mastered, ``below_half`` those with s < 0.5,
        ``mean_final_reach`` their mean s - dropped without members; ``episodes`` the last update's counted episodes of
        the members and ``success_rate`` their final-row share - dropped without episodes). One process logs the merge
        of its own part, so one and N ranks log the same values, except ``probability`` (a share in its rank's draw)
        and the cohorts (one per rank)."""
        def merged(ids_name, table_name):
            ids = np.concatenate([part[ids_name] for part in parts])
            table = np.concatenate([part[table_name] for part in parts])
            present = ids >= 0
            order = np.argsort(ids[present], kind="stable")
            return ids[present][order], table[present][order]

        ids, table = merged("targets", "table")
        grasp_ids, grasp_table = merged("grasps", "grasp_table")
        rows = len(row_labels)
        names = tuple(f"row_reach_{label}" for label in row_labels) + ("samples", "progress", "final_reach", "probability")
        # The grasp table's columns past the target table's: rows, then (after the easy-cohort flag) the unified start
        # pool's hover and near item shares, the near item's final reach and its counted near endings.
        grasp_names = names + ("rows", "w_hover", "w_near", "s_near", "near_samples")
        values = {
            LADDER_TARGET_TABLE: MetricTable(rows=ids.astype(np.str_), heads=("Curriculum/target_sampling",) * len(names),
                                             tails=names, values=np.ascontiguousarray(table[:, :len(names)])),
            LADDER_GRASP_TABLE: MetricTable(rows=np.strings.add("grasp_", grasp_ids.astype(np.str_)),
                                            heads=("Curriculum/grasp_sampling",) * len(grasp_names), tails=grasp_names,
                                            values=grasp_table[:, list(range(len(names))) + [rows + 5] + list(
                                                range(rows + 7, rows + 11))])}
        reach, samples = table[:, :rows], table[:, rows]
        for threshold, label in ((0.5, "0.5"), (0.9, "0.9")):
            for row_label, count in zip(row_labels, (reach >= reach.dtype.type(threshold)).sum(0).tolist()):
                values[f"Curriculum/ladder_sampler/row_{row_label}/targets_reach_ge_{label}"] = float(count)
        grasp_samples = grasp_table[:, rows]
        values.update({"Curriculum/ladder_sampler/mean_progress": float(table[:, rows + 1].mean()),
                       "Curriculum/ladder_sampler/mean_final_reach": float(table[:, rows + 2].mean()),
                       "Curriculum/ladder_sampler/targets_mastered": float(table[:, rows + 4].sum()),
                       "Curriculum/ladder_sampler/targets_unseen": float((samples == 0).sum()),
                       "Curriculum/ladder_sampler/samples": float(grasp_samples.sum()),
                       "Curriculum/ladder_sampler/events": float(sum(part["events"] for part in parts)),
                       "Curriculum/ladder_sampler/grasps/count": float(len(grasp_ids)),
                       "Curriculum/ladder_sampler/grasps/mean_progress": float(grasp_table[:, rows + 1].mean()),
                       "Curriculum/ladder_sampler/grasps/mean_final_reach": float(grasp_table[:, rows + 2].mean()),
                       "Curriculum/ladder_sampler/grasps/mastered": float(grasp_table[:, rows + 4].sum()),
                       "Curriculum/ladder_sampler/grasps/unseen": float((grasp_samples == 0).sum())})
        cohort = grasp_table[:, rows + 6] > 0
        final = grasp_table[cohort, rows + 2]
        episodes, successes = (sum(part["easy_cohort"][k] for part in parts) for k in range(2))
        values.update({"Curriculum/ladder_sampler/easy_cohort/grasps": float(cohort.sum()),
                       "Curriculum/ladder_sampler/easy_cohort/mastered": float(grasp_table[cohort, rows + 4].sum()),
                       "Curriculum/ladder_sampler/easy_cohort/below_half": float((final < 0.5).sum()),
                       "Curriculum/ladder_sampler/easy_cohort/episodes": float(episodes)})
        if len(final):
            values["Curriculum/ladder_sampler/easy_cohort/mean_final_reach"] = float(final.mean())
        if episodes:
            values["Curriculum/ladder_sampler/easy_cohort/success_rate"] = float(successes / episodes)
        # The unified start pool over every rank (each rank's items sum to 1): the planned near share of fresh starts
        # (the near items' share, the ranks alike), the realized one (the last update's counted native endings) and the
        # fallback rate (near coins that found no near-capable row in their bin, of the last update's start draws).
        hover_share, near_share = grasp_table[:, rows + 7], grasp_table[:, rows + 8]
        hover_events, near_events = float(sum(part["events"] for part in parts)), float(
            sum(part["near_events"] for part in parts))
        coins, nears = (sum(part["starts"][k] for part in parts) for k in range(2))
        values.update({"Curriculum/ladder_sampler/start_pool/planned_near_share": float(
                           near_share.sum() / (hover_share.sum() + near_share.sum())),
                       "Curriculum/ladder_sampler/start_pool/near_items": float((near_share > 0).sum()),
                       "Curriculum/ladder_sampler/start_pool/near_items_warm": float(
                           ((near_share > 0) & (grasp_table[:, rows + 10] >= LADDER_NEAR_WARMUP_SAMPLES)).sum()),
                       "Curriculum/ladder_sampler/start_pool/near_events": near_events})
        if hover_events + near_events:
            values["Curriculum/ladder_sampler/start_pool/realized_near_share"] = near_events / (hover_events + near_events)
        if coins:
            values["Curriculum/ladder_sampler/start_pool/fallback_rate"] = float((coins - nears) / coins)
        return values

    def metrics(self) -> dict[str, float]:
        """This sampler's metrics (merge_metric_parts of its own part); empty unless it ``reports``."""
        if not self.reports:
            return {}
        return self.merge_metric_parts([self.metric_part()], self.row_labels)
