
from __future__ import annotations

import math

import numpy as np
import torch
from rsl_rl.modules import GaussianDistribution
from torch.autograd.function import once_differentiable
from torch.distributions import Normal

from .action_mapping import (
    ACTION_DISTRIBUTION_ID,
    ACTION_LAYOUTS,
    action_group_sizes,
    action_layout_of_width,
    log_abs_det_jacobian,
    transform_actions,
)


def normal_sample(distribution: Normal) -> torch.Tensor:
    """``distribution.sample()`` without its host synchronization: ``torch.normal(loc, scale)`` checks ``scale >= 0`` with
    ``scale.min().item()`` before drawing ``normal_(0, 1)`` of the sample's shape and forming ``z * scale + loc``;
    ``rsample`` draws the same standard normals (one ``normal_`` of that shape from the same generator) and forms
    ``loc + z * scale`` - the same product and sum - so the samples and the generator state are bit for bit the same."""
    with torch.no_grad():
        return distribution.rsample()


class _ExpectedLogSquaredNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, mean, std, nodes, weights, chunk_size):
        variance = std.square()
        mean_square = mean.square()
        log_scale = (mean_square + variance).sum(dim=-1).log1p()
        half_width = (28.0 + log_scale) * 0.5
        center = (-20.0 - log_scale) * 0.5
        result = torch.zeros_like(log_scale)
        needs_gradient = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        if needs_gradient:
            mean_derivative = torch.zeros_like(mean)
            std_derivative = torch.zeros_like(std)
        for start in range(0, nodes.numel(), chunk_size):
            x = center.unsqueeze(-1) + half_width.unsqueeze(-1) * nodes[start : start + chunk_size]
            t = x.exp()
            weighted_decay = half_width.unsqueeze(-1) * weights[start : start + chunk_size] * (-t).exp()
            t_dim = t.unsqueeze(-2)
            variance_term = 2.0 * t_dim * variance.unsqueeze(-1)
            inverse_q = (1.0 + variance_term).reciprocal()
            scaled_t = t_dim * inverse_q
            log_laplace = (-0.5 * variance_term.log1p() - scaled_t * mean_square.unsqueeze(-1)).sum(dim=-2)
            result += (weighted_decay * (-log_laplace.expm1())).sum(dim=-1)
            if needs_gradient:
                common = (weighted_decay * log_laplace.exp()).unsqueeze(-2)
                mean_derivative += (common * 2.0 * scaled_t * mean.unsqueeze(-1)).sum(dim=-1)
                std_derivative += (
                    common * 2.0 * scaled_t * std.unsqueeze(-1)
                    * (1.0 - 2.0 * scaled_t * mean_square.unsqueeze(-1))
                ).sum(dim=-1)
        if needs_gradient:
            ctx.save_for_backward(mean_derivative, std_derivative)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, output_gradient):
        mean_derivative, std_derivative = ctx.saved_tensors
        gradient = output_gradient.unsqueeze(-1)
        return gradient * mean_derivative, gradient * std_derivative, None, None, None


class SqrtGaussianDistribution(GaussianDistribution):
    """The task actors' Gaussian over the latent action (the class keeps its name; since 12-11 its one-dimensional groups
    are clipped, action_mapping.clip_command): PPO's likelihood and entropy are the latent Gaussian's on every clipped
    group, with the sqrt-map correction on the floating palm's two 3-D balls only."""

    CONTRACT_ID = ACTION_DISTRIBUTION_ID
    ENTROPY_CONTRACT = "plain_latent_gaussian_entropy_of_the_clipped_latents_sqrt_ball_entropy_of_a_floating_palm"

    def __init__(
        self,
        output_dim: int,
        init_std: float = 0.35,
        entropy_quadrature_points: int = 128,
        entropy_quadrature_chunk_size: int = 8,
    ) -> None:
        if output_dim not in [layout.action_dim for layout in ACTION_LAYOUTS]:
            raise ValueError(f"SqrtGaussianDistribution requires a known action layout's width "
                             f"({[layout.action_dim for layout in ACTION_LAYOUTS]}); got {output_dim}.")
        if not math.isfinite(init_std) or init_std <= 0:
            raise ValueError("init_std must be finite and positive.")
        if isinstance(entropy_quadrature_points, bool) or not isinstance(entropy_quadrature_points, int) or entropy_quadrature_points < 32:
            raise ValueError("entropy_quadrature_points must be an integer of at least 32.")
        if isinstance(entropy_quadrature_chunk_size, bool) or not isinstance(entropy_quadrature_chunk_size, int) or entropy_quadrature_chunk_size < 1:
            raise ValueError("entropy_quadrature_chunk_size must be a positive integer.")
        # Every latent dimension, the feed-forward increments included, starts at init_std: the shared KL target sums
        # over dimensions, so a smaller feed-forward std would throttle the adaptive learning rate of all of them.
        super().__init__(output_dim, init_std=init_std, std_type="log")
        self.entropy_quadrature_points = entropy_quadrature_points
        self.entropy_quadrature_chunk_size = entropy_quadrature_chunk_size
        # Required persistent contract of the action groups (strict loading rejects other layouts); old sqrt-mapped
        # checkpoints are refused by the checkpoint schema (166).
        self.register_buffer("action_group_sizes", torch.tensor(action_group_sizes(output_dim), dtype=torch.int64))
        nodes, weights = np.polynomial.legendre.leggauss(entropy_quadrature_points)
        self.register_buffer("_entropy_nodes", torch.from_numpy(nodes), persistent=False)
        self.register_buffer("_entropy_weights", torch.from_numpy(weights), persistent=False)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
    ):
        key = prefix + "action_group_sizes"
        groups = state_dict.get(key)
        expected = torch.tensor(action_group_sizes(self.output_dim), dtype=torch.int64)
        valid = (
            isinstance(groups, torch.Tensor)
            and groups.dtype == expected.dtype
            and groups.shape == expected.shape
            and torch.equal(groups.detach().cpu(), expected)
        )
        if not valid:
            error_msgs.append(
                f"{key}: checkpoint must contain the exact action group contract "
                f"{list(expected.tolist())}; old or differently mapped policies cannot be loaded."
            )
            return
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def transform_actions(self, latent_actions: torch.Tensor) -> torch.Tensor:
        return transform_actions(latent_actions)

    def log_abs_det_jacobian(self, latent_actions: torch.Tensor) -> torch.Tensor:
        return log_abs_det_jacobian(latent_actions)

    def update(self, mlp_output: torch.Tensor, *, conditional_log_std: torch.Tensor | None = None) -> None:
        if conditional_log_std is None:
            return super().update(mlp_output)
        if conditional_log_std.shape != mlp_output.shape:
            raise ValueError("Conditional log std must have the same shape as the mean")
        self._distribution = Normal(mlp_output, conditional_log_std.exp())

    def sample(self) -> torch.Tensor:
        return normal_sample(self._distribution)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return mlp_output

    def deterministic_action(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return transform_actions(mlp_output)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        # The latent's own Gaussian density; the clipped one-dimensional groups add no map term (PPO scores the unclipped
        # latent), the floating palm's sqrt balls their log|det|.
        if not action_layout_of_width(outputs.shape[-1]).vector_groups:
            return super().log_prob(outputs)
        return super().log_prob(outputs) - log_abs_det_jacobian(outputs).sum(dim=-1)

    @property
    def entropy_per_group(self) -> torch.Tensor:
        return self.entropy_per_group_of(self.mean, self.std)

    def entropy_per_group_of(self, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """The entropy per action group for this latent mean and std: the plain latent Gaussian entropy of every clipped
        one-dimensional group (no map term; it does not depend on the mean), the mapped entropy of the floating palm's
        two 3-D sqrt balls."""
        shape = mean.shape[:-1]
        # The leading 3-D ball groups (the floating palm's two), then one-dimensional groups.
        groups = action_layout_of_width(mean.shape[-1]).vector_groups
        split = 3 * groups
        gaussian = Normal(mean, std).entropy()
        scalars = gaussian[..., split:]
        if not groups:
            return scalars
        nodes = self._entropy_nodes.to(mean)
        weights = self._entropy_weights.to(mean)
        vector_correction = _ExpectedLogSquaredNorm.apply(
            mean[..., :split].reshape(*shape, groups, 3),
            std[..., :split].reshape(*shape, groups, 3),
            nodes, weights, self.entropy_quadrature_chunk_size,
        )
        vectors = gaussian[..., :split].reshape(*shape, groups, 3).sum(dim=-1) - 2.5 * vector_correction
        return torch.cat([vectors, scalars], dim=-1)

    @property
    def entropy(self) -> torch.Tensor:
        return self.entropy_per_group.sum(dim=-1)

    def entropy_of(self, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return self.entropy_per_group_of(mean, std).sum(dim=-1)


__all__ = ["SqrtGaussianDistribution"]
