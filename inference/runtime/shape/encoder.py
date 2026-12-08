"""The frozen shape encoder's network: PointNet++ SSG on unit-radius clouds.

``ShapeEncoder`` of exp/hr-shape-20261109 (460870906) ``shape/model.py``, unchanged; the local field and the decoders of
that file are pretraining parts the policy's global ``object_shape`` input does not use."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .set_abstraction import GlobalSetAbstraction, SetAbstraction, resolve_fps_backend

SHAPE_LATENT_DIM = 128
"""Width of the shape latent."""

SHAPE_BALL_RADII = (0.14, 0.40)
"""SA1 / SA2 ball radii in units of the object radius: the current metric 1.4 cm / 4 cm balls on the 9.8 cm-radius
training mug (scale 0.11), now the same relative resolution at every object size."""

SHAPE_TOKEN_DIM = 256
"""Width of the second set-abstraction level's features (the local tokens)."""


class ShapeEncoder(nn.Module):
    """PointNet++ SSG encoder of a unit-radius object cloud into a shape latent.

    Three set-abstraction levels with the policy encoder's centre counts and MLP widths: 512 furthest-point centres
    over the cloud, 128 over those, then all 128 pooled into 1024 features. Each ball groups every point within its
    radius (no neighbour cap, see ``set_abstraction``); the radii are relative to the object radius and the head has
    no per-sample normalization. ``fps_backend`` only selects the furthest-point sampling implementation; the
    parameters are the same for both. :meth:`encode` also returns the 128 second-level centres and their features,
    the tokens of the local shape field.
    """

    def __init__(self, *, latent_dim: int = SHAPE_LATENT_DIM, ball_radii: tuple[float, float] = SHAPE_BALL_RADII,
                 fps_backend: str = "auto"):
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        self.fps_backend = resolve_fps_backend(fps_backend)
        self.latent_dim = int(latent_dim)
        self.ball_radii = tuple(float(r) for r in ball_radii)
        self.sa1 = SetAbstraction(npoint=512, radius=self.ball_radii[0], in_channels=0, widths=(64, 64, 128),
                                  fps_backend=self.fps_backend)
        self.sa2 = SetAbstraction(npoint=128, radius=self.ball_radii[1], in_channels=128,
                                  widths=(128, 128, SHAPE_TOKEN_DIM), fps_backend=self.fps_backend)
        self.sa3 = GlobalSetAbstraction(in_channels=SHAPE_TOKEN_DIM, widths=(256, 512, 1024))
        self.head = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Linear(512, self.latent_dim))

    def encode(self, points: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Latent (B, D), second-level centres (B, 128, 3) and their features (B, 128, 256) of float32 clouds of shape
        (B, N, 3), N >= 512, unit radius about the object-frame origin."""
        if points.ndim != 3 or points.shape[-1] != 3 or points.shape[1] < 512:
            raise ValueError(f"ShapeEncoder expects (B, N >= 512, 3) clouds; got {tuple(points.shape)}.")
        if points.dtype != torch.float32 or (self.fps_backend == "cuda" and not points.is_cuda):
            raise ValueError("ShapeEncoder needs float32 clouds (on CUDA for the pointnet2_ops sampling).")
        xyz, features = self.sa1(points, None)
        centres, tokens = self.sa2(xyz, features)
        return self.head(self.sa3(centres, tokens)), centres, tokens

    def forward(self, points: Tensor) -> Tensor:
        """The latent (B, D) alone, see :meth:`encode`."""
        return self.encode(points)[0]


__all__ = ["SHAPE_BALL_RADII", "SHAPE_LATENT_DIM", "SHAPE_TOKEN_DIM", "ShapeEncoder"]
