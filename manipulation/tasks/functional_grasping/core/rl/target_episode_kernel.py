"""TargetEpisodeMetrics.add in one Warp launch, for a reset's metric rows already on the device (2026-12-18).

``add`` stacks the columns, searches the target slots, scatters the counts and the sums, divides the whole (targets,
columns) table by the counts and adds it (about fifteen launches and a full-table pass per reset). Here one thread per
ended episode: its target slot (a binary search of the sorted labels, as torch.searchsorted), the number of this
reset's episodes of the same target (k), and per column an atomic float64 add of value / k into the running sums; the
target's first episode of the reset adds 1 to its count. Only the episodes ``counted`` take part (an episode the solver
fault ended is no statistic: neither its values nor k nor the count). The same mean of per-reset target means; the
float64 sums are added in another order (atomics, as index_add_'s), so they agree to float64 rounding. Every ending
episode of a target adds 1 to its ``ended``, one not counted (the caller's ``counted`` is exactly "not ended by the
solver fault") also to its ``faults`` (TargetEpisodeMetrics.count_ended's torch path).
"""

from __future__ import annotations

import torch
import warp as wp

from ..kernels.launch import CachedLaunch


@wp.kernel
def _add_target_rows(
    goal_index: wp.array(dtype=wp.int64), ids: wp.array(dtype=wp.int64), counted: wp.array(dtype=wp.bool),
    rows: wp.array2d(dtype=wp.float32), columns: wp.array(dtype=wp.int32), labels: wp.array(dtype=wp.int64),
    sums: wp.array2d(dtype=wp.float64), counts: wp.array(dtype=wp.float64), ended: wp.array(dtype=wp.float64),
    faults: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    label = goal_index[ids[i]]
    if label < wp.int64(0):
        return
    # torch.searchsorted(labels, label) (left), clamped to the last slot.
    size = labels.shape[0]
    if size == 0:
        return
    low = int(0)
    high = size
    while low < high:
        middle = (low + high) // 2
        if labels[middle] < label:
            low = middle + 1
        else:
            high = middle
    slot = wp.min(low, size - 1)
    if labels[slot] != label:
        return
    wp.atomic_add(ended, slot, wp.float64(1.0))
    if not counted[i]:
        wp.atomic_add(faults, slot, wp.float64(1.0))
        return
    same = int(0)
    first = bool(True)
    for j in range(ids.shape[0]):
        if counted[j] and goal_index[ids[j]] == label:
            same += 1
            if j < i:
                first = False
    k = wp.float64(same)
    for c in range(columns.shape[0]):
        wp.atomic_add(sums, slot, c, wp.float64(rows[i, columns[c]]) / k)
    if first:
        wp.atomic_add(counts, slot, wp.float64(1.0))


class TargetRowsLaunch:
    """``(goal_index, ids, counted, rows, columns)`` -> ``metrics.add`` of ``rows[counted][:, columns]`` with labels
    ``goal_index[ids[counted]]`` (``metrics``: a TargetEpisodeMetrics whose names are set)."""

    def __init__(self, device) -> None:
        self._launch = CachedLaunch(_add_target_rows, device)

    def __call__(self, metrics, goal_index: torch.Tensor, ids: torch.Tensor, counted: torch.Tensor, rows: torch.Tensor,
                 columns: torch.Tensor) -> None:
        self._launch(ids.shape[0], (goal_index, ids, counted, rows, columns, metrics.labels, metrics.sums,
                                    metrics.counts, metrics.ended, metrics.faults))


__all__ = ["TargetRowsLaunch"]
