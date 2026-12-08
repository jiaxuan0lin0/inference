"""The ladder sampler's ordered row-reach update as one Warp kernel, and its per-object segment sums as another
(core/targets/target_sampling.py).

One thread per state row (the sampler's parent grasps) walks that row's events in their canonical order and applies the
recursion of ``LadderTargetSampler`` literally: ``n += 1``, ``w = max(1 / LADDER_REACH_EPISODES, 1 / n)``, then per
ladder row ``k = 1 .. K`` (the table's columns) ``r_k += w * ([h >= k] - r_k)``. A state row's events are read from one
contiguous run of the row-sorted event arrays (``group_start``, ``group_count``), so no two threads write the same row
and no atomic is used: the result is the sequential recursion's, bit for bit, on every device and rank that runs the
same events (no contraction, ``fuse_fp=False``). The same kernel runs on CPU (the tests) and on CUDA (cached launch on
PyTorch's stream).
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

wp.init()


wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _ordered_row_reach(
    group_start: wp.array(dtype=wp.int64),
    group_count: wp.array(dtype=wp.int64),
    rows: wp.array(dtype=wp.int64),
    min_weight: wp.float64,
    reach: wp.array2d(dtype=wp.float64),
    outcomes: wp.array(dtype=wp.int64),
):
    slot = wp.tid()
    count = int(group_count[slot])
    first = int(group_start[slot])
    samples = outcomes[slot]
    one = wp.float64(1.0)
    zero = wp.float64(0.0)
    for event in range(count):
        samples = samples + wp.int64(1)
        weight = wp.max(min_weight, one / wp.float64(samples))
        confirmed = rows[first + event]
        for k in range(reach.shape[1]):
            reached = zero
            if confirmed >= wp.int64(k + 1):
                reached = one
            value = reach[slot, k]
            # The recursion stays in [0, 1] up to rounding; the clamp keeps the stored rates valid exactly.
            reach[slot, k] = wp.min(one, wp.max(zero, value + weight * (reached - value)))
    outcomes[slot] = samples


@wp.kernel
def _object_segment_sums(
    offsets: wp.array(dtype=wp.int64),
    order: wp.array(dtype=wp.int64),
    weight: wp.array(dtype=wp.float64),
    mastered: wp.array(dtype=wp.bool),
    unfinished_weight: wp.array(dtype=wp.float64),
    mastered_count: wp.array(dtype=wp.int64),
):
    """One thread per object: its slots ``order[offsets[o]:offsets[o + 1]]`` (ascending id) summed in that order - the
    unfinished slots' weights and the mastered count."""
    obj = wp.tid()
    total = wp.float64(0.0)
    count = wp.int64(0)
    for position in range(int(offsets[obj]), int(offsets[obj + 1])):
        slot = order[position]
        if mastered[slot]:
            count = count + wp.int64(1)
        else:
            total = total + weight[slot]
    unfinished_weight[obj] = total
    mastered_count[obj] = count


class ObjectSegmentSums:
    """``sums(weight, mastered, unfinished_weight, mastered_count)``: per object the sum of its unfinished slots'
    ``weight`` (S,) float64 and the count of its ``mastered`` (S,) bool slots, into (objects,) float64 / int64 in place
    - the slots are the ladder sampler's state rows, its parent grasps (``slot_object`` (S,) their objects, ``slot_ids``
    their global grasp ids). Each object's slots are summed sequentially in ascending id (``order``, ``offsets``: the
    slots sorted by (object, id), and each object's run in it), so an object's sums are the same bit for bit whatever
    other objects' grasps a sampler holds (one process over every grasp and a rank over its own objects) - unlike a
    dense (objects, grasps) reduction, whose width follows the grasp count, or atomics."""

    def __init__(self, slot_object: torch.Tensor, slot_ids: tuple[int, ...], object_count: int) -> None:
        self.device = slot_object.device
        ids = torch.tensor(slot_ids, dtype=torch.int64, device=self.device)
        order = torch.argsort(ids, stable=True)
        self.order = order.index_select(0, torch.argsort(slot_object.index_select(0, order), stable=True))
        counts = torch.bincount(slot_object, minlength=object_count)
        self.object_slot_count = counts
        """(objects,) int64: each object's slots."""
        self.offsets = torch.cat((counts.new_zeros(1), torch.cumsum(counts, 0)))
        self._launch = CachedLaunch(_object_segment_sums, self.device) if self.device.type == "cuda" else None

    def __call__(self, weight: torch.Tensor, mastered: torch.Tensor, unfinished_weight: torch.Tensor,
                 mastered_count: torch.Tensor) -> None:
        args = (self.offsets, self.order, weight.contiguous(), mastered.contiguous(), unfinished_weight, mastered_count)
        if self._launch is not None:
            self._launch(len(unfinished_weight), args)
            return
        wp.launch(_object_segment_sums, dim=len(unfinished_weight), inputs=[wp.from_torch(arg) for arg in args],
                  device="cpu")


class OrderedRowReach:
    """``update(group_start, group_count, rows, reach, outcomes)``: the kernel over every state row (the sampler's
    grasps), in place on ``reach`` (G, K) float64 and ``outcomes`` (G,) int64; ``rows`` (M,) int64 are the events'
    confirmed rows ``h`` sorted by state row and, within one, in canonical order; ``group_start`` / ``group_count``
    (G,) int64 the state rows' runs in it."""

    def __init__(self, device: torch.device | str, min_weight: float) -> None:
        self.device = torch.device(device)
        self.min_weight = float(min_weight)
        self._launch = CachedLaunch(_ordered_row_reach, self.device) if self.device.type == "cuda" else None

    def __call__(self, group_start: torch.Tensor, group_count: torch.Tensor, rows: torch.Tensor,
                 reach: torch.Tensor, outcomes: torch.Tensor) -> None:
        args = (group_start, group_count, rows, self.min_weight, reach, outcomes)
        if self._launch is not None:
            self._launch(len(group_count), args)
            return
        wp.launch(_ordered_row_reach, dim=len(group_count),
                  inputs=[wp.from_torch(arg) if isinstance(arg, torch.Tensor) else arg for arg in args],
                  device="cpu")


__all__ = ["ObjectSegmentSums", "OrderedRowReach"]
