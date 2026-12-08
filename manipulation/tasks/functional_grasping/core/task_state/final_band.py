"""Shared task_state final_band."""

from __future__ import annotations
import math
from collections.abc import Sequence
import torch
from isaaclab.utils.math import subtract_frame_transforms
from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    quaternion_geodesic_error_rad,
)


class FinalBandReference:
    def __init__(
        self,
        num_envs: int,
        device,
        *,
        position_epsilon_m: float,
        rotation_epsilon_rad: float,
        hand_rms_epsilon_rad: float,
        hand_joint_epsilon_rad: Sequence[float],
        dtype=torch.float32,
        palm_position_error=None,
    ) -> None:
        """``palm_position_error``: a callable returning the (N,) palm position error [m] the caller already computed
        when its palm metric is not the origin's distance (AdjustOnTable's six-point arm: the target metrics' cached m6,
        palm_points.py; both the current error and the episode's start denominator then read it, nothing recomputed);
        None the distance."""
        for name, value in (
            ("position_epsilon_m", position_epsilon_m),
            ("rotation_epsilon_rad", rotation_epsilon_rad),
            ("hand_rms_epsilon_rad", hand_rms_epsilon_rad),
            *(
                (f"hand_joint_epsilon_rad[{index}]", joint)
                for index, joint in enumerate(hand_joint_epsilon_rad)
            ),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"Contact critic {name} must be finite and positive.")
        if not len(hand_joint_epsilon_rad):
            raise ValueError(
                "Contact critic hand_joint_epsilon_rad needs one tolerance per hand joint."
            )
        self.position_epsilon_m = float(position_epsilon_m)
        self.rotation_epsilon_rad = float(rotation_epsilon_rad)
        self.hand_rms_epsilon_rad = float(hand_rms_epsilon_rad)
        self.hand_joint_epsilon_rad = torch.tensor(
            hand_joint_epsilon_rad, dtype=dtype, device=device
        )
        self.reset_position_error_m = torch.zeros(num_envs, dtype=dtype, device=device)
        self.reset_rotation_error_rad = torch.zeros_like(self.reset_position_error_m)
        self.reset_hand_rms_error_rad = torch.zeros_like(self.reset_position_error_m)
        self.reset_hand_joint_error_rad = torch.zeros(
            num_envs, len(hand_joint_epsilon_rad), dtype=dtype, device=device
        )
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.palm_position_error = palm_position_error

    def reset(self, env_ids=None) -> None:
        fill_rows(self.pending, row_index(env_ids), True)

    def errors(
        self,
        object_pose_w: torch.Tensor,
        palm_pose_w: torch.Tensor,
        hand_q: torch.Tensor,
        target_palm_position_object: torch.Tensor,
        target_palm_quaternion_object: torch.Tensor,
        target_hand_q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        palm_position, palm_quaternion = subtract_frame_transforms(
            object_pose_w[:, :3],
            object_pose_w[:, 3:7],
            palm_pose_w[:, :3],
            palm_pose_w[:, 3:7],
        )
        if self.palm_position_error is None:
            position = torch.linalg.vector_norm(
                palm_position - target_palm_position_object, dim=-1
            )
        else:
            position = self.palm_position_error().to(palm_position.dtype)
        rotation = quaternion_geodesic_error_rad(
            palm_quaternion,
            target_palm_quaternion_object,
            validate_quaternion_values=False,
        )
        joint = torch.abs(hand_q - target_hand_q)
        return (
            position,
            rotation,
            torch.sqrt(torch.mean(torch.square(joint), dim=-1)),
            joint,
        )

    def observe(
        self,
        position: torch.Tensor,
        rotation: torch.Tensor,
        hand_rms: torch.Tensor,
        hand_joint: torch.Tensor,
    ) -> torch.Tensor:
        ready = (
            self.pending
            & torch.isfinite(position)
            & torch.isfinite(rotation)
            & torch.isfinite(hand_rms)
        )
        ready &= torch.isfinite(hand_joint).all(dim=-1)
        for buffer, value in (
            (self.reset_position_error_m, position),
            (self.reset_rotation_error_rad, rotation),
            (self.reset_hand_rms_error_rad, hand_rms),
        ):
            buffer.copy_(torch.where(ready, value.to(buffer.dtype), buffer))
        self.reset_hand_joint_error_rad.copy_(
            torch.where(
                ready.unsqueeze(-1),
                hand_joint.to(self.reset_hand_joint_error_rad.dtype),
                self.reset_hand_joint_error_rad,
            )
        )
        self.pending &= ~ready
        return ~self.pending


__all__ = ["FinalBandReference"]
