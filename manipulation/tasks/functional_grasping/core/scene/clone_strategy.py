"""The object-balanced clone strategy (the user 11-25): which dataset-object variant each environment of a rank spawns.

A rank spawns the catalog slots of its objects (core/targets/object_sharding.partition_objects: every mode of an object
on one rank). Each slot c of the rank weighs ``w_c = 1 / (n_objects * modes(c))`` (n_objects the rank's distinct
physical objects, modes(c) the rank's slots of c's object), so every local object gets an equal share of the rank's
environments, split evenly over its rest modes. Each slot gets exactly the floor or the ceiling of its share of the
rank's environments (largest remainder; 11-26, with one slot per object every object floor or ceil of n_envs /
n_objects), the left-over environments going first to one slot of every object whose slots' floors are all zero while
there are at least as many environments as objects (Codex r13: newton_table_collision's 385 slots of 100 objects left
49 objects without an environment at 128), and environment i takes the slot whose quota range holds the rank of its
golden-ratio point frac((i + 0.5) phi) (phi the golden-ratio conjugate): deterministic, the same for the same slots
on every process and every resume, and every contiguous environment range (SAPG blocks, training lanes, smoothness
lanes) gets a near-proportional mix instead of runs of one slot. Build time only.

Isaac Lab's InteractiveScene builds its CloneCfg itself (with the random strategy); ``object_balanced_cloning`` sets
this strategy on the scene's cloner cfg while the environment is constructed (core/env.py) - no Isaac Lab change.
"""

from __future__ import annotations

import hashlib
import heapq
import math
from collections.abc import Sequence
from contextlib import contextmanager

import numpy as np
import torch

STRATEGY = "object_balanced_exact_quotas_every_object_first_golden_ratio_order_training_lane_per_object_v5"
GOLDEN_RATIO_CONJUGATE = (math.sqrt(5.0) - 1.0) / 2.0


def object_identity(target_object) -> str:
    """The physical object of a TargetSet object (a catalog slot): its rest-mode parent's key where the TargetSet holds
    one slot per rest mode (scene_profile.parent_object_key), else its own key."""
    profile = getattr(target_object, "scene_profile", None) or {}
    return str(profile.get("parent_object_key", target_object.object_key))


def slot_weights(objects: Sequence[str]) -> np.ndarray:
    """(V,) float64 the weights of a rank's V slots whose physical objects are ``objects`` (in slot order)."""
    if not len(objects):
        raise ValueError("The clone strategy needs at least one object slot.")
    keys = sorted(set(objects))
    index = np.array([keys.index(key) for key in objects], dtype=np.int64)
    modes = np.bincount(index)[index]
    return 1.0 / (len(keys) * modes.astype(np.float64))


def apportion_lanes(weights: Sequence[float], num_clones: int) -> np.ndarray:
    """(V,) int64 environment counts for V slots with nonnegative ``weights`` (an offline tool's demand per slot, e.g.
    the near-hold check's candidates per object), every slot at least one: the smallest-divisors (Adams) apportionment,
    each further environment to the slot of the largest weight per environment, which minimises the largest
    weight / count (the rounds a slot's demand takes). Ties by slot order; deterministic."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not len(weights) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Lane weights must be a nonempty 1-D array of finite nonnegative values.")
    if type(num_clones) is not int or num_clones < len(weights):
        raise ValueError(f"{num_clones!r} environments cannot hold {len(weights)} slots one each.")
    counts = np.ones(len(weights), dtype=np.int64)
    heap = [(-w, slot) for slot, w in enumerate(weights)]
    heapq.heapify(heap)
    for _ in range(num_clones - len(weights)):
        _, slot = heapq.heappop(heap)
        counts[slot] += 1
        heapq.heappush(heap, (-weights[slot] / counts[slot], slot))
    return counts


def assign(objects: Sequence[str], num_clones: int, *, reserve: tuple[int, int] | None = None,
           quotas: Sequence[int] | None = None) -> np.ndarray:
    """(num_clones,) int64 the slot of each environment for the slots whose physical objects are ``objects`` (their
    weights slot_weights): exact quotas - each slot gets the floor or the ceiling of num_clones * w / sum(w), the
    left-over environments by largest remainder (ties by slot order; uniform weights: every object floor or ceil of
    n_envs / n_objects, the user's "每张卡上按物体均分" literally), except that with at least as many environments as
    objects every object whose slots' floors are all zero first takes one of them, on its slot of the largest remainder
    (an object's share n_envs / n_objects >= 1 is then all remainder, so the left-over environments suffice; where the
    plain order already gives every object one the quotas are the plain ones) - and the environments interleaved by the
    rank of their golden-ratio point frac((i + 0.5) phi): environment i takes the slot whose quota range holds that
    rank, so every contiguous range of environments (SAPG blocks, training and smoothness lanes) mixes the slots near
    their shares. float64; deterministic.

    ``reserve`` (start, stop): the PPO training lanes (clone_training_lanes; the lanes the target sampler counts, every
    SAPG block's since 12-07, the SAPG leader's before). When they number at least the objects, every object gets at
    least one of them (Codex r11: at 8 x 64 the plain order left two objects of some ranks outside the then reserved
    leader lanes, their targets never counted): a missing object's lane outside the range swaps slots with a lane inside
    it of an object holding several there - the quotas stay exact. Fewer training lanes than objects: the exact quotas
    alone.

    ``quotas`` (V,): explicit environment counts per slot (summing to num_clones; an offline tool's layout, e.g.
    apportion_lanes of its demand) in place of the weights' quotas; the interleaving and the reservation as above."""
    if type(num_clones) is not int or num_clones < 1:
        raise ValueError(f"num_clones must be a positive integer, got {num_clones!r}")
    if quotas is not None:
        quota = np.asarray(quotas, dtype=np.int64)
        if quota.shape != (len(objects),) or np.any(quota < 0) or int(quota.sum()) != num_clones:
            raise ValueError(f"Explicit quotas must give each of the {len(objects)} slots a nonnegative count, "
                             f"{num_clones} in all; got {quota.tolist()}")
    else:
        weights = slot_weights(objects)
        keys = sorted(set(objects))
        owner = np.array([keys.index(key) for key in objects], dtype=np.int64)
        share = num_clones * weights / weights.sum()
        quota = np.floor(share).astype(np.int64)
        left = num_clones - int(quota.sum())
        order = np.argsort(-(share - quota), kind="stable")
        if num_clones >= len(keys):
            # Each object's first slot in the remainder order, for the objects without a floor: they take the first
            # left-over environments, the rest follow in the remainder order.
            first = order[np.unique(owner[order], return_index=True)[1]]
            first = first[np.bincount(owner, weights=quota, minlength=len(keys)) == 0]
            order = np.concatenate((first, order[~np.isin(order, first)]))
        quota[order[:left]] += 1
    points = np.modf((np.arange(num_clones, dtype=np.float64) + 0.5) * GOLDEN_RATIO_CONJUGATE)[0]
    rank = np.empty(num_clones, dtype=np.int64)
    rank[np.argsort(points, kind="stable")] = np.arange(num_clones)
    slots = np.searchsorted(np.cumsum(quota), rank, side="right").astype(np.int64)
    if reserve is not None:
        slots = _cover_reserved(slots, objects, reserve)
    return slots


def _cover_reserved(slots: np.ndarray, objects: Sequence[str], reserve: tuple[int, int]) -> np.ndarray:
    """``slots`` with every physical object on at least one lane of ``reserve`` (assign), when the range has a lane per
    object; deterministic swaps (the missing objects in key order, each taking its lowest lane outside the range, the
    donor the inside lane of the object holding the most there - its last lane - ties by key)."""
    start, stop = (int(v) for v in reserve)
    if objects is None or not 0 <= start <= stop <= len(slots):
        raise ValueError(f"A lane reservation needs the slots' objects and a range within the environments, got "
                         f"{reserve} of {len(slots)}")
    keys = sorted(set(objects))
    if stop - start < len(keys):
        return slots
    slots = slots.copy()
    owner = np.array([keys.index(key) for key in objects], dtype=np.int64)
    inside = np.zeros(len(slots), dtype=bool)
    inside[start:stop] = True
    for missing in range(len(keys)):
        if (owner[slots[inside]] == missing).any():
            continue
        candidates = np.flatnonzero(~inside & (owner[slots] == missing))
        if not len(candidates):
            raise ValueError(f"Object {keys[missing]!r} has no environment to place in the reserved lanes")
        counts = np.bincount(owner[slots[start:stop]], minlength=len(keys))
        donor_object = int(np.argmax(counts))
        donor = start + int(np.flatnonzero(owner[slots[start:stop]] == donor_object)[-1])
        lane = int(candidates[0])
        slots[donor], slots[lane] = slots[lane], slots[donor]
    return slots


def clone_training_lanes(num_envs: int, smoothness_lanes: int) -> tuple[int, int]:
    """The PPO training lanes 0 .. num_envs - S (S = smoothness_lane_count(smoothness_lanes, num_envs): the smoothness
    lanes are the last S environments, core/rl/smoothness_lanes.py)."""
    from ..rl.smoothness_lanes import smoothness_lane_count

    return 0, num_envs - smoothness_lane_count(smoothness_lanes, num_envs)


def scene_training_lanes(cfg) -> tuple[int, int]:
    """The training lanes an environment configuration's scene reserves (clone_training_lanes of its num_envs and
    smoothness_lanes: the agent's, bound by bind_smoothness_lanes)."""
    return clone_training_lanes(int(cfg.scene.num_envs), int(cfg.smoothness_lanes))


def bind_smoothness_lanes(env_cfg, agent_cfg) -> None:
    """The environment configuration takes its agent's hand-command smoothness lanes before the scene is built, so the
    clone reserves the training lanes the runner trains."""
    from ..rl.hand_command_smoothness import HandCommandSmoothnessLossConfig

    env_cfg.smoothness_lanes = HandCommandSmoothnessLossConfig(**agent_cfg.hand_command_smoothness).lanes


def weights_sha256(objects: Sequence[str]) -> str:
    """The digest of a rank's slot weights (their float64 bytes) and its slot -> object map."""
    digest = hashlib.sha256(slot_weights(objects).tobytes())
    digest.update("\n".join(objects).encode())
    return digest.hexdigest()


class ObjectBalancedClone:
    """CloneCfg.clone_strategy for a rank whose object group spawns the slots with physical objects ``objects``:
    ``(combinations, num_clones, device) -> (num_clones, num_groups)`` prototype indices. Refuses a scene whose
    prototype combinations vary in any group but the dataset object's."""

    def __init__(self, objects: Sequence[str], reserve: tuple[int, int] | None = None,
                 quotas: Sequence[int] | None = None) -> None:
        """``reserve``: the training lanes (clone_training_lanes), every object at least one of them (assign);
        ``quotas``: explicit environment counts per slot (assign; None: the object-balanced quotas)."""
        self.objects = tuple(objects)
        self.reserve = reserve
        self.quotas = None if quotas is None else tuple(int(q) for q in quotas)

    def __call__(self, combinations: torch.Tensor, num_clones: int, device) -> torch.Tensor:
        varying = [group for group in range(combinations.shape[1]) if int(combinations[:, group].max()) > 0]
        slots = len(self.objects)
        if len(varying) != 1 or len(combinations) != slots or int(combinations[:, varying[0]].max()) != slots - 1:
            raise ValueError(f"The object-balanced clone strategy assigns one group of {slots} dataset-object variants; "
                             f"the scene's {len(combinations)} combinations vary in groups {varying}.")
        column = varying[0]
        rows = torch.as_tensor(assign(self.objects, int(num_clones), reserve=self.reserve, quotas=self.quotas),
                               dtype=torch.long, device=combinations.device)
        chosen = combinations[rows]
        if not torch.equal(chosen[:, column], rows):
            raise ValueError("The scene's combinations do not enumerate the object variants in order.")
        return chosen.to(device)


def clone_contract(object_shards: Sequence[Sequence[int]], object_keys: Sequence[str]) -> dict:
    """The strategy, the object partition and each rank's weights digest (a resume reproduces the mapping)."""
    shards = [list(shard) for shard in object_shards]
    return {"kind": STRATEGY, "weights": "one_over_objects_times_modes_of_the_rank",
            "assignment": ("largest_remainder_quotas_ties_by_slot_order_with_at_least_as_many_environments_as_objects_"
                           "every_object_without_a_floor_first_one_on_its_largest_remainder_slot_by_rank_of_frac_i_"
                           "plus_half_times_golden_ratio_conjugate_float64"),
            "training_lanes": ("every_physical_object_on_a_training_lane_when_they_number_at_least_the_objects_by_"
                               "quota_preserving_swaps_else_the_quotas_alone"),
            "object_slots_by_rank": shards,
            "weights_sha256_by_rank": [weights_sha256([object_keys[slot] for slot in shard]) for shard in shards]}


def cloning_contract(cfg) -> dict | None:
    """The run's cloning contract, or None for a single-slot catalog. Decided from the GLOBAL catalog
    (``cfg.object_keys``, the same on every rank), never from the local rank's slots: a rank holding one slot must still
    record the entry, or the ranks' contracts differ and a resume's equality check fails on one rank only."""
    keys = tuple(getattr(cfg, "object_keys", ()))
    if len(keys) <= 1:
        return None
    shards = cfg.object_shards if len(cfg.object_shards) else (tuple(range(len(keys))),)
    return clone_contract(shards, keys)


@contextmanager
def object_balanced_cloning(strategy: ObjectBalancedClone | None):
    """While the environment is constructed, the scene's cloner cfg takes ``strategy`` (None: Isaac Lab's default)."""
    if strategy is None:
        yield
        return
    from isaaclab.scene import InteractiveScene

    original = InteractiveScene._build_clone_plan_from_cfg

    def build(scene):
        scene.cloner_cfg.clone_strategy = strategy
        return original(scene)

    InteractiveScene._build_clone_plan_from_cfg = build
    try:
        yield
    finally:
        InteractiveScene._build_clone_plan_from_cfg = original


__all__ = ["GOLDEN_RATIO_CONJUGATE", "ObjectBalancedClone", "STRATEGY", "apportion_lanes", "assign",
           "bind_smoothness_lanes", "clone_contract", "clone_training_lanes", "cloning_contract", "scene_training_lanes",
           "object_balanced_cloning", "object_identity", "slot_weights", "weights_sha256"]
