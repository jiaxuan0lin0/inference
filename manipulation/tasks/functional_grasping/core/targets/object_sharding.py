"""Deterministic object ownership over the ranks. A stage with rank-local targets (env_cfg.RANK_LOCAL_TARGETS,
AdjustOnTable) runs on each rank the targets of the objects it owns; every other stage keeps the whole selection on every
rank. Target ids are global everywhere."""
from __future__ import annotations

import math


def partition_objects(target_counts: tuple[int, ...], objects: tuple[str, ...],
                      world_size: int) -> tuple[tuple[int, ...], ...]:
    """Each rank's catalog slots: every slot (rest mode) of a physical object on one rank (``objects`` the slots' object
    keys, core/scene/clone_strategy.object_identity), the objects split as evenly as possible by count - each rank gets
    the floor or the ceiling of n_objects / world_size (the user 11-25: by object, "尽量分平衡点就行") - the target
    counts balancing the ranks among equal object counts; deterministic. Fewer objects than ranks: every rank holds every
    slot."""
    if type(world_size) is not int or world_size < 1 or not target_counts:
        raise ValueError("Object partition needs objects and a positive world size")
    if any(type(count) is not int or count < 1 for count in target_counts):
        raise ValueError("Every object must have at least one selected target")
    if len(objects) != len(target_counts):
        raise ValueError("Object partition needs one object key per catalog slot")
    keys = list(dict.fromkeys(objects))
    slots_of = {key: [slot for slot, owner in enumerate(objects) if owner == key] for key in keys}
    # Small smoke tests and single-object historical jobs retain replicated scenes.
    if len(keys) < world_size:
        return (tuple(range(len(target_counts))),) * world_size
    groups = [[] for _ in range(world_size)]
    loads = [0] * world_size
    load_of = {key: sum(target_counts[slot] for slot in slots_of[key]) for key in keys}
    for key in sorted(keys, key=lambda key: (-load_of[key], slots_of[key][0])):
        rank = min(range(world_size), key=lambda r: (len(groups[r]), loads[r], r))
        groups[rank].append(key)
        loads[rank] += load_of[key]
    return tuple(tuple(sorted(slot for key in group for slot in slots_of[key])) for group in groups)


def sharding_contract(cfg, target_draw: str):
    """The object partition the checkpoint records (None for one rank or replicated scenes): a resume needs the same
    world size and ownership map - with rank-local targets every rank's course, sampler and pool rows belong to the
    targets of its own objects. ``target_draw``: how the stage's reset draws a target within the environment's object
    (its reset term's TARGET_DRAW: the ladder reset's one uniform searched in that object's cumulative row weights,
    the others' multinomial over the object's targets)."""
    shards = tuple(getattr(cfg, "object_shards", ()))
    if len(shards) < 2 or len(set(shards)) < 2:
        return None
    return {"kind": "balanced_object_count_every_mode_on_one_rank_v3",
            "object_slots_by_rank": [list(shard) for shard in shards],
            "point_normalization": "synchronized_batch_norm",
            "targets": ("rank_local_owner_objects_ascending_global_ids" if getattr(cfg, "RANK_LOCAL_TARGETS", False)
                        else "global_selection_on_every_rank"),
            "target_sampling": target_draw}
