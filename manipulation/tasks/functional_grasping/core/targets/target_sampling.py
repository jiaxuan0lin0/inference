from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from manipulation.tasks.functional_grasping.core.rl.episode_metrics import MetricTable
from manipulation.tensor_checks import require

from .target_sampling_kernel import ObjectSegmentSums, OrderedRowReach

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

LADDER_REACH_EPISODES = 16
"""The row-reach EMA's weight is ``max(1 / LADDER_REACH_EPISODES, 1 / n)`` at a target's n-th sample: the running
mean of its first 16 samples, then an EMA of weight 1/16 (half-life 10.7 samples)."""

LADDER_MASTERED_FINAL_REACH = 0.9
"""A target is mastered while its final reach ``s = r_K`` is at least this (and it has LADDER_MASTERED_SAMPLES)."""

LADDER_MASTERED_SAMPLES = LADDER_REACH_EPISODES
"""The counted episodes a target needs before it can be mastered: the EMA's 16-sample warm-up (and rule C's old
16-episode window), so one lucky first episode (s = 1 at n = 1) does not move it into the mastered share."""

LADDER_MASTERED_MASS = 0.20
"""An object's mastered targets share this reset probability when it also has unfinished ones (all of it when it has
no unfinished target, none without a mastered one)."""

LADDER_OUTCOME_COLUMNS = ("step", "rank", "env", "slot", "h")
"""The columns of the ladder sampler's outcome events (int64, one row per counted ended episode): the control step it
ended at (``common_step_counter``), the rank and environment it ran in, its target slot in this rank's sampler (-1: an
uncounted ending) and its confirmed rows ``h`` (0 .. K, the ladder snapshot's ``ended_h``). The canonical order of the
events is (step, rank, env)."""

LADDER_SAMPLER_KIND = "ladder_row_reach"
# 2 (11-26): the state keyed by the parent grasp (its target rows pooled), the slots' grasps recorded; version 1 (per
# target row) is refused.
LADDER_SAMPLER_VERSION = 2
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

    Probabilities: ``grasp_probability`` (G,) float64 is normalized within each object over its grasps: mastered =
    ``s_g >= 0.9 and n_g >= 16``; an object's mastered grasps share 0 / 1 / 0.2 (no mastered / no unfinished / both
    kinds); each unfinished grasp gets ``(1 - mass) (0.2 / n_u + 0.8 w_g / sum_u w)`` with ``w = (1 + 2 (1 - p))
    (1 + 0.25 (1 - s))`` - per object one Warp thread over its grasps in ascending grasp id (ObjectSegmentSums), so an
    object's sums are the same whichever other grasps a sampler holds. ``probability`` (T,) is a row's share, its
    grasp's probability over the grasp's rows (the hover draw: the grasp by its probability, then one of its rows
    uniformly; core/mdp/reset.py builds the near draw from it). They change only in ``apply`` and ``load_state_dict``:
    a reset reads them without a host synchronization.

    The full-table checkpoint and metrics suit the 1000-grasp runs, not 30M targets.
    """

    def __init__(self, target_ids: tuple[int, ...], target_object: torch.Tensor, object_count: int,
                 device: str | torch.device, *, row_labels: tuple[str, ...], grasp_of_target: tuple[int, ...],
                 reports: bool = True) -> None:
        """``target_object``: (T,) int64, each slot's object index in [0, object_count); ``row_labels``: the ladder
        layout's row labels in row order (K = their count, the checkpoint's and the metrics' rows);
        ``grasp_of_target``: (T,) each slot's parent grasp id (a grasp's slots on one object); ``reports``: whether
        ``metrics`` returns the table through the reset's extras - one process; a rank-local run's ranks send their
        parts (metric_part) to rank 0 instead (stages/adjustontable/rank_local.py)."""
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
        # Per object its grasps in ascending grasp id (one Warp thread per object sums them in that order, _publish).
        self._object_sums = ObjectSegmentSums(self.grasp_object, self.grasp_ids, object_count)
        require(self._object_sums.object_slot_count > 0, ValueError,
                "Every object needs at least one selected grasp.")
        self._unfinished_weight = torch.zeros(object_count, dtype=torch.float64, device=device)
        self._mastered_count = torch.zeros(object_count, dtype=torch.long, device=device)
        self._row_count = self.grasp_rows[self.target_grasp].to(torch.float64)
        self.uniform_probability = 1.0 / (
            self._object_sums.object_slot_count[self.grasp_object[self.target_grasp]].to(torch.float64)
            * self._row_count)
        """(T,) the probabilities without statistics (playback): within an object every grasp alike, then its rows
        alike."""
        self._update = OrderedRowReach(device, 1.0 / LADDER_REACH_EPISODES)
        self._publish()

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
        """Apply ended episodes (``(M, 5)`` int64 rows of LADDER_OUTCOME_COLUMNS, any order, on the sampler's device) to
        their slots' grasps in their canonical order and publish the new probabilities. A row with target slot -1 is
        an uncounted ending (the reset's packet keeps it instead of selecting the counted rows on the host) and changes
        nothing; so does an empty batch. No host synchronization."""
        device = self.row_reach.device
        if (not isinstance(events, torch.Tensor) or events.ndim != 2 or events.shape[1] != len(LADDER_OUTCOME_COLUMNS)
                or events.dtype != torch.long or events.device != device):
            raise ValueError("Ladder outcome events must be on-device int64 rows of "
                             f"{LADDER_OUTCOME_COLUMNS}.")
        if not events.shape[0]:
            self.applied_events = torch.zeros((), dtype=torch.long, device=device)
            return
        slots, rows = events[:, 3], events[:, 4]
        counted = slots >= 0
        require((slots >= -1) & (slots < len(self.target_ids)), ValueError,
                "Outcome target slot is outside the selected target set.")
        require(~counted | (rows >= 0) & (rows <= self.rows), ValueError,
                f"An episode's confirmed rows must lie in [0, {self.rows}].")
        self.applied_events = counted.sum()
        # Each counted slot's grasp (the (T,) lookup); an uncounted ending stays -1.
        grasps = torch.where(counted, self.target_grasp.index_select(0, slots.clamp_min(0)), slots)
        # Stable sorts, least significant key first: by grasp, and within a grasp in the canonical (step, rank, env)
        # order - the order of the sequential recursion, whatever order the endings were queued in.
        order = torch.argsort(events[:, 2], stable=True)
        for column in (1, 0):
            order = order.index_select(0, torch.argsort(events.index_select(0, order)[:, column], stable=True))
        order = order.index_select(0, torch.argsort(grasps.index_select(0, order), stable=True))
        grasps, rows = grasps.index_select(0, order), rows.index_select(0, order)
        # Integer counts (exact in any order); bincount on CUDA would read the largest index on the host. The uncounted
        # rows (-1) sort first: every grasp's run starts after them.
        counts = torch.zeros(len(self.grasp_ids), dtype=torch.long, device=device).index_add_(
            0, grasps.clamp_min(0), (grasps >= 0).long())
        starts = torch.cumsum(counts, 0) - counts + (len(grasps) - self.applied_events)
        self._update(starts, counts, rows.contiguous(), self.row_reach, self.outcomes)
        self._publish()

    def _publish(self) -> None:
        self.revision += 1
        reach = self.row_reach
        progress, final = reach.mean(1), reach[:, -1]
        mastered = self.mastered
        weight = ((1.0 + TARGET_SAMPLING_PROGRESS_SCALE * (1.0 - progress))
                  * (1.0 + TARGET_SAMPLING_CURRICULUM_FAILURE_SCALE * (1.0 - final)))
        # Per object (ObjectSegmentSums: one Warp thread per object over its grasps in ascending grasp id - no dense
        # mask, no atomics, the same sums for an object whichever other grasps the sampler holds): the mastered count,
        # the unfinished count and the unfinished grasps' weight sum. Every operand float64 (a Python number with an
        # integer tensor would compute in float32).
        mastered_count, unfinished_weight = self._mastered_count, self._unfinished_weight
        self._object_sums(weight, mastered, unfinished_weight, mastered_count)
        unfinished_count = self._object_sums.object_slot_count - mastered_count
        mass = torch.where(unfinished_count == 0, 1.0, torch.full_like(unfinished_weight, LADDER_MASTERED_MASS))
        mass = torch.where(mastered_count == 0, 0.0, mass)
        own = self.grasp_object
        mass = mass[own]
        # The clamps only touch the branch a grasp does not take (an unfinished grasp's object has n_u >= 1 and a
        # weight sum >= 1, every w being >= 1).
        self.grasp_probability.copy_(torch.where(
            mastered,
            mass / mastered_count[own].clamp_min(1).to(reach.dtype),
            (1.0 - mass) * (TARGET_SAMPLING_UNIFORM_MIX / unfinished_count[own].clamp_min(1).to(reach.dtype)
                            + (1.0 - TARGET_SAMPLING_UNIFORM_MIX) * weight / unfinished_weight[own].clamp_min(1.0)),
        ))
        # A row's share: its grasp's probability over the grasp's rows (the rest modes alike).
        self.probability.copy_(self.grasp_probability.index_select(0, self.target_grasp) / self._row_count)

    def _configuration(self) -> dict:
        return {"rows": list(self.row_labels), "reach_episodes": LADDER_REACH_EPISODES, "prior": 0.0,
                "mastered_final_reach": LADDER_MASTERED_FINAL_REACH, "mastered_samples": LADDER_MASTERED_SAMPLES,
                "mastered_mass": LADDER_MASTERED_MASS,
                "uniform_mix": TARGET_SAMPLING_UNIFORM_MIX, "progress_scale": TARGET_SAMPLING_PROGRESS_SCALE,
                "final_reach_scale": TARGET_SAMPLING_CURRICULUM_FAILURE_SCALE,
                "cohort": "every_sapg_blocks_training_lanes_native_hover_starts", "update": "ordered_per_ppo_update",
                "keyed_by": "parent_grasp_its_rows_pooled", "row_share": "grasp_probability_over_its_rows"}

    def state_dict(self) -> dict:
        return {"kind": LADDER_SAMPLER_KIND, "version": LADDER_SAMPLER_VERSION, "target_ids": list(self.target_ids),
                "grasp_of_target": list(self.grasp_of_target), "configuration": self._configuration(),
                "row_reach": self.row_reach.cpu().tolist(), "outcomes": self.outcomes.cpu().tolist()}

    def validate_state_dict(self, state: dict) -> None:
        if (not isinstance(state, dict) or state.get("kind") != LADDER_SAMPLER_KIND
                or type(state.get("version")) is not int or state["version"] != LADDER_SAMPLER_VERSION
                or state.get("target_ids") != list(self.target_ids)
                or state.get("grasp_of_target") != list(self.grasp_of_target)
                or state.get("configuration") != self._configuration()):
            raise ValueError("Ladder target sampling checkpoint configuration does not match.")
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

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.row_reach.copy_(self.row_reach.new_tensor(state["row_reach"]))
        self.outcomes.copy_(self.outcomes.new_tensor(state["outcomes"]))
        self._publish()

    def metric_part(self, padded: int | None = None, padded_grasps: int | None = None) -> dict:
        """This sampler's part of the metrics (fixed shapes for the run: the rank-local log's per-target block):
        ``targets`` (P,) int64 its target ids in slot order, -1 beyond them (P = ``padded``, the run's largest local
        target count; default its own count), ``table`` (P, K + 5) per target row its grasp's r_{g,1..K}, n_g, p_g,
        s_g, probability and mastered flag (broadcast); ``grasps`` (Q,) int64 its grasp ids, -1 beyond them (Q =
        ``padded_grasps``, the run's largest local grasp count), ``grasp_table`` (Q, K + 6) the same columns per grasp
        and its row count; and ``events`` the last update's applied events. One host transfer (metric_device_part: a
        caller with more parts moves them together)."""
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
                                 self.grasp_rows.unsqueeze(1).to(reach.dtype)), 1)
        width = grasp_table.shape[1] - 1
        padded_table = grasp_table.new_zeros(padded, width)
        padded_table[:len(self.target_ids)] = grasp_table[:, :width].index_select(0, self.target_grasp)
        padded_grasp_table = grasp_table.new_zeros(padded_grasps, grasp_table.shape[1])
        padded_grasp_table[:len(self.grasp_ids)] = grasp_table
        values = torch.cat((padded_table.flatten(), padded_grasp_table.flatten(),
                            self.applied_events.to(reach.dtype).view(1)))
        shapes, split = (tuple(padded_table.shape), tuple(padded_grasp_table.shape)), padded * width
        target_ids, grasp_ids = self.target_ids, self.grasp_ids

        def finish(host):
            targets = np.full(padded, -1, dtype=np.int64)
            targets[:len(target_ids)] = target_ids
            grasps = np.full(padded_grasps, -1, dtype=np.int64)
            grasps[:len(grasp_ids)] = grasp_ids
            return dict(targets=targets, table=host[:split].reshape(shapes[0]), grasps=grasps,
                        grasp_table=host[split:-1].reshape(shapes[1]), events=float(host[-1]))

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
        the unseen rows; ``samples`` the counted episodes, ``events`` those of the last update) and
        ``Curriculum/ladder_sampler/grasps/*`` over the grasps (their count, mean p and s, mastered and unseen). One
        process logs the merge of its own part, so one and N ranks log the same values."""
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
        grasp_names = names + ("rows",)
        values = {
            LADDER_TARGET_TABLE: MetricTable(rows=ids.astype(np.str_), heads=("Curriculum/target_sampling",) * len(names),
                                             tails=names, values=np.ascontiguousarray(table[:, :len(names)])),
            LADDER_GRASP_TABLE: MetricTable(rows=np.strings.add("grasp_", grasp_ids.astype(np.str_)),
                                            heads=("Curriculum/grasp_sampling",) * len(grasp_names), tails=grasp_names,
                                            values=grasp_table[:, list(range(len(names))) + [rows + 5]])}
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
        return values

    def metrics(self) -> dict[str, float]:
        """This sampler's metrics (merge_metric_parts of its own part); empty unless it ``reports``."""
        if not self.reports:
            return {}
        return self.merge_metric_parts([self.metric_part()], self.row_labels)
