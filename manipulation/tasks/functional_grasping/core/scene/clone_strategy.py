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
on every process and every resume, and every contiguous environment range (the SAPG blocks) gets a near-proportional
mix instead of runs of one slot. Build time only.

The environment (core/env.py) sets it as the scene's ``clone_cfg.clone_strategy`` for its construction. Isaac Lab 3.1
replicates each contiguous run of one world prototype (here: one object variant) in one ``ModelBuilder.replicate``
call, whose cost grows with the builder, so the strategy hands Isaac Lab the layout's variants in sorted order (one run
per variant, the same quotas; 8192 single-world runs took 300 s). Every world's own variant is then selected when the
solver exists, before anything reads it (core/env.py): Newton's body variants hold the layout.
"""

from __future__ import annotations

import hashlib
import heapq
import math
from collections.abc import Sequence

import numpy as np

STRATEGY = "object_balanced_exact_quotas_every_object_first_golden_ratio_order_v6"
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


def assign(objects: Sequence[str], num_clones: int, *, quotas: Sequence[int] | None = None) -> np.ndarray:
    """(num_clones,) int64 the slot of each environment for the slots whose physical objects are ``objects`` (their
    weights slot_weights): exact quotas - each slot gets the floor or the ceiling of num_clones * w / sum(w), the
    left-over environments by largest remainder (ties by slot order; uniform weights: every object floor or ceil of
    n_envs / n_objects, the user's "每张卡上按物体均分" literally), except that with at least as many environments as
    objects every object whose slots' floors are all zero first takes one of them, on its slot of the largest remainder
    (an object's share n_envs / n_objects >= 1 is then all remainder, so the left-over environments suffice; where the
    plain order already gives every object one the quotas are the plain ones) - and the environments interleaved by the
    rank of their golden-ratio point frac((i + 0.5) phi): environment i takes the slot whose quota range holds that
    rank, so every contiguous range of environments (the SAPG blocks) mixes the slots near their shares. float64;
    deterministic. Every environment is a PPO training lane, so with at least as many environments as objects every
    object is on one.

    ``quotas`` (V,): explicit environment counts per slot (summing to num_clones; an offline tool's layout, e.g.
    apportion_lanes of its demand) in place of the weights' quotas; the interleaving as above."""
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
    return np.searchsorted(np.cumsum(quota), rank, side="right").astype(np.int64)


def weights_sha256(objects: Sequence[str]) -> str:
    """The digest of a rank's slot weights (their float64 bytes) and its slot -> object map."""
    digest = hashlib.sha256(slot_weights(objects).tobytes())
    digest.update("\n".join(objects).encode())
    return digest.hexdigest()


class ObjectBalancedClone:
    """``CloneCfg.clone_strategy`` (Isaac Lab 3.1: ``(weights, num_worlds) -> (num_worlds,)`` world-prototype indices)
    for a rank whose object spawns the slots with physical objects ``objects``. The scene's world prototypes are the
    product of its assets' variants and only the dataset object has several, so prototype k is object variant k;
    refuses any other prototype count. A pure function of its fields (the scene deep-copies its clone cfg).
    ``layout`` is every world's object variant; the call gives Isaac Lab the build order, the same variants sorted
    (one replicate run per variant), and the environment selects ``layout`` when the solver exists (core/env.py)."""

    def __init__(self, objects: Sequence[str], quotas: Sequence[int] | None = None) -> None:
        """``quotas``: explicit environment counts per slot (assign; None: the object-balanced quotas)."""
        self.objects = tuple(objects)
        self.quotas = None if quotas is None else tuple(int(q) for q in quotas)

    def layout(self, num_worlds: int) -> np.ndarray:
        """Every world's object variant (num_worlds,)."""
        return assign(self.objects, int(num_worlds), quotas=self.quotas)

    def __call__(self, weights: np.ndarray, num_worlds: int) -> np.ndarray:
        if len(weights) != len(self.objects):
            raise ValueError(f"The object-balanced clone strategy assigns one group of {len(self.objects)} dataset-object "
                             f"variants; the scene has {len(weights)} world prototypes.")
        return np.sort(self.layout(num_worlds), kind="stable")


def clone_contract(object_shards: Sequence[Sequence[int]], object_keys: Sequence[str]) -> dict:
    """The strategy, the object partition and each rank's weights digest (a resume reproduces the mapping)."""
    shards = [list(shard) for shard in object_shards]
    return {"kind": STRATEGY, "weights": "one_over_objects_times_modes_of_the_rank",
            "assignment": ("largest_remainder_quotas_ties_by_slot_order_with_at_least_as_many_environments_as_objects_"
                           "every_object_without_a_floor_first_one_on_its_largest_remainder_slot_by_rank_of_frac_i_"
                           "plus_half_times_golden_ratio_conjugate_float64"),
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


__all__ = ["GOLDEN_RATIO_CONJUGATE", "ObjectBalancedClone", "STRATEGY", "apportion_lanes", "assign", "clone_contract",
           "cloning_contract", "object_identity", "slot_weights", "weights_sha256"]
