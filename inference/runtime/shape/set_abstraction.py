"""PointNet++ set abstraction that groups every point inside each ball (no neighbour cap).

The ``pointnet2_ops`` layers take the first ``nsample`` in-radius points of each centre in index order and pad short
balls with the first one. Unit-radius object clouds of 2048 points differ in point density by their normalized surface
area (1.3 to 27 over the pretraining objects), so a fixed cap truncates dense objects - up to two thirds of the
in-ball points of a screwdriver at 32 / 64 neighbours - and which points survive depends on the point order. Here every
(centre, point) pair closer than the radius is kept in one flat list, mapped by the shared MLP and max-pooled per
centre: no truncation, no padding, and a result that depends on the point order only through the sampling start.
The mean pair count is close to the capped layout (30.6 / 73 per ball against 32 / 64 over the pretraining objects),
so the cost is similar on average and varies with the batch.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from . import pointnet2_torch

FPS_BACKENDS = ("auto", "cuda", "torch")


def resolve_fps_backend(backend: str) -> str:
    """``cuda`` = furthest-point sampling of the pointnet2_ops extension, ``torch`` = its pure-PyTorch port.

    ``auto`` prefers the extension when it is installed and CUDA is available. Both start at point 0 and pick the same
    points up to float32 near-ties (see ``pointnet2_torch``).
    """
    if backend not in FPS_BACKENDS:
        raise ValueError(f"fps_backend must be one of {FPS_BACKENDS}; got {backend!r}.")
    if backend != "auto":
        return backend
    try:
        import pointnet2_ops.pointnet2_utils  # noqa: F401
    except ImportError:
        return "torch"
    return "cuda" if torch.cuda.is_available() else "torch"


def furthest_point_sample(xyz: Tensor, npoint: int, backend: str) -> Tensor:
    """Indices, shape (B, npoint), of furthest-point samples of clouds of shape (B, N, 3), starting at point 0."""
    if backend == "cuda":
        from pointnet2_ops.pointnet2_utils import furthest_point_sample as cuda_furthest_point_sample

        return cuda_furthest_point_sample(xyz.contiguous(), npoint).long()
    return pointnet2_torch.furthest_point_sample(xyz, npoint)


@torch.no_grad()
def ball_pairs(centres: Tensor, points: Tensor, radius: float) -> tuple[Tensor, Tensor]:
    """Every (centre, point) pair whose squared distance is below ``radius ** 2``, without any count limit.

    Args:
        centres: Ball centres, shape (B, S, 3).
        points: Points, shape (B, N, 3).
        radius: Ball radius.

    Returns:
        Flat centre indices into ``B * S`` and flat point indices into ``B * N``, both shape (P,), ordered by centre.
    """
    count = centres.shape[1]
    size = points.shape[1]
    inside = (centres[:, :, None] - points[:, None]).square().sum(-1) < radius * radius
    batch, centre, point = inside.nonzero(as_tuple=True)
    return batch * count + centre, batch * size + point


def shared_mlp(widths: Sequence[int]) -> nn.Sequential:
    """Pointwise MLP: Linear (no bias) + BatchNorm + ReLU per layer, the 1x1 convolutions of ``pointnet2_ops``."""
    layers: list[nn.Module] = []
    for width_in, width_out in zip(widths[:-1], widths[1:]):
        layers += [nn.Linear(width_in, width_out, bias=False), nn.BatchNorm1d(width_out), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class SetAbstraction(nn.Module):
    """Furthest-point centres, every point within ``radius`` of each centre, shared MLP, max-pool per centre.

    The MLP input of a pair is the point's offset from the centre followed by the point's feature.
    """

    def __init__(self, *, npoint: int, radius: float, in_channels: int, widths: Sequence[int], fps_backend: str):
        super().__init__()
        if npoint <= 0 or radius <= 0.0 or not widths:
            raise ValueError("A set abstraction needs npoint > 0, radius > 0 and at least one MLP layer.")
        self.npoint = int(npoint)
        self.radius = float(radius)
        self.fps_backend = resolve_fps_backend(fps_backend)
        self.mlp = shared_mlp([in_channels + 3, *widths])

    def forward(self, xyz: Tensor, features: Tensor | None) -> tuple[Tensor, Tensor]:
        """Centres (B, npoint, 3) and pooled features (B, npoint, widths[-1]) of points (B, N, 3) with features
        (B, N, in_channels), or ``None`` when ``in_channels`` is 0."""
        batch, size, _ = xyz.shape
        index = furthest_point_sample(xyz, self.npoint, self.fps_backend)
        centres = xyz.gather(1, index[..., None].expand(-1, -1, 3))
        pair_centre, pair_point = ball_pairs(centres, xyz, self.radius)
        inputs = xyz.reshape(-1, 3)[pair_point] - centres.reshape(-1, 3)[pair_centre]
        if features is not None:
            inputs = torch.cat((inputs, features.reshape(batch * size, -1)[pair_point]), dim=1)
        hidden = self.mlp(inputs)
        # Every centre is one of the points, so each centre has at least its own pair and no pooled row stays empty.
        pooled = hidden.new_zeros(batch * self.npoint, hidden.shape[1]).scatter_reduce(
            0, pair_centre[:, None].expand_as(hidden), hidden, reduce="amax", include_self=False)
        return centres, pooled.view(batch, self.npoint, -1)


class GlobalSetAbstraction(nn.Module):
    """Shared MLP on [xyz, feature] of every point and a max-pool over all points (the group-all layer)."""

    def __init__(self, *, in_channels: int, widths: Sequence[int]):
        super().__init__()
        self.mlp = shared_mlp([in_channels + 3, *widths])

    def forward(self, xyz: Tensor, features: Tensor) -> Tensor:
        """Global features (B, widths[-1]) of points (B, S, 3) with features (B, S, in_channels)."""
        batch, size, _ = xyz.shape
        hidden = self.mlp(torch.cat((xyz, features), dim=-1).reshape(batch * size, -1))
        return hidden.view(batch, size, -1).amax(dim=1)


__all__ = [
    "FPS_BACKENDS",
    "GlobalSetAbstraction",
    "SetAbstraction",
    "ball_pairs",
    "furthest_point_sample",
    "resolve_fps_backend",
    "shared_mlp",
]
