from __future__ import annotations

from dataclasses import dataclass

import torch

ACTION_DISTRIBUTION_ID = "clipped_scalar_gaussian"
HAND_POSITION_DIM = 22
HAND_FEEDFORWARD_DIM = 22


@dataclass(frozen=True)
class ActionLayout:
    """One robot's latent action: the base commands' groups (the floating palm's two 3-D sqrt balls or the FR3 arm's seven
    one-dimensional joint-speed requests), then the hand's 22 joint-target and 22 feed-forward increments (one-dimensional
    groups). Every one-dimensional group is clipped (clip_command)."""

    name: str
    base_groups: tuple[int, ...]

    @property
    def base_dim(self) -> int:
        return sum(self.base_groups)

    @property
    def position_dim(self) -> int:
        """The base commands plus the hand's joint-target increments (the sampled latents of a D2 actor)."""
        return self.base_dim + HAND_POSITION_DIM

    @property
    def action_dim(self) -> int:
        return self.position_dim + HAND_FEEDFORWARD_DIM

    @property
    def group_sizes(self) -> tuple[int, ...]:
        return self.base_groups + (1,) * (HAND_POSITION_DIM + HAND_FEEDFORWARD_DIM)

    @property
    def vector_groups(self) -> int:
        """The leading 3-D ball groups (the floating palm's translation and rotation)."""
        return sum(1 for size in self.base_groups if size == 3)


# The floating hand: palm translation and rotation as two 3-D balls. The FR3-mounted hand: seven joint increments.
FLOATING_ACTION_LAYOUT = ActionLayout("floating_palm_delta_pose", (3, 3))
ARM_ACTION_LAYOUT = ActionLayout("fr3_joint_delta", (1,) * 7)
ACTION_LAYOUTS = (FLOATING_ACTION_LAYOUT, ARM_ACTION_LAYOUT)
# The floating hand's widths (its stages' constants).
ACTION_DIM = FLOATING_ACTION_LAYOUT.position_dim
FEEDFORWARD_ACTION_DIM = FLOATING_ACTION_LAYOUT.action_dim
ACTION_GROUP_SIZES = FLOATING_ACTION_LAYOUT.group_sizes


def action_layout(action_dim: int) -> ActionLayout:
    """The layout of a full latent action of this width (50: floating hand, 51: FR3 arm)."""
    for layout in ACTION_LAYOUTS:
        if layout.action_dim == action_dim:
            return layout
    raise ValueError(f"No action layout has {action_dim} latent dimensions (known: "
                     f"{[layout.action_dim for layout in ACTION_LAYOUTS]}).")


def action_layout_of_width(width: int) -> ActionLayout:
    """The layout of a full action (50 / 51) or of a D2 actor's sampled latents (28 / 29)."""
    for layout in ACTION_LAYOUTS:
        if width in (layout.action_dim, layout.position_dim):
            return layout
    raise ValueError(f"No action layout has a {width}-wide action or sampled latent.")


def action_group_sizes(action_dim: int) -> tuple[int, ...]:
    return action_layout(action_dim).group_sizes


def sqrt_normalize(vector: torch.Tensor) -> torch.Tensor:
    scale = vector.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    scaled = vector / scale
    denominator = (scale.reciprocal().square() + scaled.square().sum(dim=-1, keepdim=True)).sqrt()
    return scaled / denominator


def clip_command(latent: torch.Tensor) -> torch.Tensor:
    """The one-dimensional action map (12-11, replacing the sqrt map x / sqrt(1 + x^2)): a channel's unit command is its
    latent clipped to [-1, 1], one full increment per step (the hand's angle s or torque Kp s, the arm's v_max dt) at
    |x| >= 1. The one-dimensional channels are the hand's joint-target and feed-forward increments (a D2 actor's net
    drive) and the FR3 arm's joint-speed requests; PPO scores the unclipped latent (rl_games). The floating palm's two
    3-D groups keep the sqrt ball map (sqrt_normalize)."""
    return latent.clamp(-1.0, 1.0)


def _log_one_plus_squared_norm(vector: torch.Tensor) -> torch.Tensor:
    scale = vector.abs().amax(dim=-1).clamp_min(1.0)
    scaled = vector / scale.unsqueeze(-1)
    return 2.0 * scale.log() + (scale.reciprocal().square() + scaled.square().sum(dim=-1)).log()


def transform_actions(latent_actions: torch.Tensor) -> torch.Tensor:
    # Inline literal checks: the map must stay TorchScript-exportable.
    width = latent_actions.shape[-1]
    if width == 50:
        translation = sqrt_normalize(latent_actions[..., :3])
        rotation = sqrt_normalize(latent_actions[..., 3:6])
        return torch.cat((translation, rotation, clip_command(latent_actions[..., 6:])), dim=-1)
    if width == 51:
        return clip_command(latent_actions)
    raise ValueError("The grasp action map requires 50 (floating hand) or 51 (FR3 arm) latent dimensions.")


def log_abs_det_jacobian(latent_actions: torch.Tensor) -> torch.Tensor:
    """log|det| of the action map per action group: the floating palm's two 3-D sqrt balls; zero for the clipped
    one-dimensional groups (their latent is scored unclipped)."""
    width = latent_actions.shape[-1]
    if width == 50:
        translation = -2.5 * _log_one_plus_squared_norm(latent_actions[..., :3])
        rotation = -2.5 * _log_one_plus_squared_norm(latent_actions[..., 3:6])
        scalars = torch.zeros_like(latent_actions[..., 6:])
        return torch.cat((translation.unsqueeze(-1), rotation.unsqueeze(-1), scalars), dim=-1)
    if width == 51:
        return torch.zeros_like(latent_actions)
    raise ValueError("The grasp action map requires 50 (floating hand) or 51 (FR3 arm) latent dimensions.")


__all__ = [
    "ACTION_LAYOUTS",
    "ARM_ACTION_LAYOUT",
    "ActionLayout",
    "FLOATING_ACTION_LAYOUT",
    "HAND_POSITION_DIM",
    "action_layout",
    "action_layout_of_width",
    "ACTION_DIM",
    "ACTION_DISTRIBUTION_ID",
    "ACTION_GROUP_SIZES",
    "FEEDFORWARD_ACTION_DIM",
    "HAND_FEEDFORWARD_DIM",
    "action_group_sizes",
    "clip_command",
    "log_abs_det_jacobian",
    "sqrt_normalize",
    "transform_actions",
]
