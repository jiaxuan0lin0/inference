"""Pure-PyTorch furthest-point sampling, a drop-in for ``pointnet2_ops`` ``furthest_point_sample``.

``pointnet2_ops`` is a CUDA extension that must be compiled for every GPU architecture and PyTorch build. This
function follows its kernel, including the tie breaking: sampling starts at point 0, ignores points within
``sqrt(1e-3)`` of the origin, and resolves equal distances in the order of the kernel's per-thread scan and
shared-memory reduction. The kernel contracts the distance into fused multiply-adds, so two distances about one
float32 rounding step apart can rank the other way: on the 5,694 shape-pretraining clouds (unit radius, 512 samples)
16 objects take such a near-tie differently; 15 of them end with the same 512 points in another order, one with a
different, equally valid furthest-point set.

Sampling copied unchanged in behaviour from functional_grasping_newton bd8abce
(manipulation/tasks/contact_pipeline/model/pointnet2_torch.py). The shape encoder groups every in-radius point
(``set_abstraction``), so the capped ball query and the grouping modules of that file are not part of this copy.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

_TOTAL_THREADS = 512
_MIN_SAMPLING_MAGNITUDE_SQ = 1.0e-3


def _block_size(work_size: int) -> int:
    """Thread count chosen by the CUDA extension for ``work_size`` items."""
    power = int(math.log(float(work_size)) / math.log(2.0))
    return max(min(1 << power, _TOTAL_THREADS), 1)


def _tie_break_rank(num_points: int, device: torch.device) -> Tensor:
    """Rank of each point when the CUDA reduction resolves equal distances.

    Thread ``t`` scans points ``t, t + B, t + 2B, ...`` keeping the first
    maximum. The shared-memory tree then merges partners ``s`` apart for
    ``s = B/2, ..., 1``; the lower thread wins ties at each merge, which makes
    the preferred thread the one with the smallest bit-reversed index.
    """
    block = _block_size(num_points)
    bits = block.bit_length() - 1
    index = torch.arange(num_points, device=device)
    thread = index % block
    reversed_thread = torch.zeros_like(thread)
    for bit in range(bits):
        reversed_thread |= ((thread >> bit) & 1) << (bits - 1 - bit)
    stride_count = (num_points + block - 1) // block
    return reversed_thread * stride_count + index // block


@torch.no_grad()
def furthest_point_sample(xyz: Tensor, npoint: int) -> Tensor:
    """Select ``npoint`` indices from ``[B, N, 3]`` points, like the CUDA kernel."""
    batch, num_points, _ = xyz.shape
    device = xyz.device
    valid = xyz.square().sum(dim=-1) > _MIN_SAMPLING_MAGNITUDE_SQ
    rank = _tie_break_rank(num_points, device).expand(batch, num_points)
    worst_rank = num_points * num_points
    temp = torch.full((batch, num_points), 1.0e10, device=device, dtype=xyz.dtype)
    indices = torch.zeros((batch, npoint), device=device, dtype=torch.long)
    old = torch.zeros(batch, device=device, dtype=torch.long)
    batch_ids = torch.arange(batch, device=device)
    for step in range(1, npoint):
        anchor = xyz[batch_ids, old].unsqueeze(1)
        distance = (xyz - anchor).square().sum(dim=-1)
        temp = torch.where(valid, torch.minimum(distance, temp), temp)
        candidate = torch.where(valid, temp, torch.full_like(temp, -1.0))
        best = candidate.amax(dim=1, keepdim=True)
        tied = candidate == best
        old = torch.where(tied, rank, torch.full_like(rank, worst_rank)).argmin(dim=1)
        indices[:, step] = old
    return indices


__all__ = ["furthest_point_sample"]
