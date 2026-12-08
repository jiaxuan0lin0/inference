"""Final-band pose and hand progress for the certificate stages."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
from manipulation.tasks.functional_grasping.core.task_state.certificate_window import (
    final_band_errors,
)
import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from manipulation.tasks.functional_grasping.core.mdp.observations import (
    stage_progress_from_error,
)
from manipulation.tasks.functional_grasping.core.mdp.observations import (
    hand_stage_progress_from_error,
)

POSE_PROGRESS_DIM = 2
FINAL_BAND_POSE_PROGRESS_KEY = "final_band_pose_progress"
FINAL_BAND_HAND_PROGRESS_DIM = 2
FINAL_BAND_HAND_PROGRESS_KEY = "final_band_hand_progress"
__all__ = [
    "FINAL_BAND_HAND_PROGRESS_DIM",
    "FINAL_BAND_HAND_PROGRESS_KEY",
    "FINAL_BAND_POSE_PROGRESS_KEY",
    "FinalBandHandProgress",
    "FinalBandHandProgressCfg",
    "FinalBandPoseProgress",
    "FinalBandPoseProgressCfg",
    "POSE_PROGRESS_DIM",
    "final_band_progress",
]


def final_band_progress(tracker) -> torch.Tensor:
    position, rotation, hand_rms, hand_joint, live = final_band_errors(tracker)
    reference = tracker.final_band_reference
    joint_epsilon = reference.hand_joint_epsilon_rad.expand_as(hand_joint)
    columns = torch.stack(
        (
            stage_progress_from_error(
                position,
                reference.position_epsilon_m,
                (
                    reference.reset_position_error_m - reference.position_epsilon_m
                ).clamp_min(0.0),
            ),
            stage_progress_from_error(
                rotation,
                reference.rotation_epsilon_rad,
                (
                    reference.reset_rotation_error_rad - reference.rotation_epsilon_rad
                ).clamp_min(0.0),
            ),
            hand_stage_progress_from_error(
                hand_rms,
                torch.full_like(hand_rms, reference.hand_rms_epsilon_rad),
                (
                    reference.reset_hand_rms_error_rad - reference.hand_rms_epsilon_rad
                ).clamp_min(0.0),
            ),
            hand_stage_progress_from_error(
                hand_joint,
                joint_epsilon,
                (reference.reset_hand_joint_error_rad - joint_epsilon).clamp_min(0.0),
            ).amin(dim=-1),
        ),
        dim=-1,
    )
    return torch.where(live.unsqueeze(-1), columns, torch.zeros_like(columns))


class FinalBandPoseProgress(ManagerTermBase):
    COLUMNS = ("position", "rotation")
    "Contact critic's palm position and rotation progress against the final band (the pose columns of Grasp's\n    critic layout)."
    feature_dim = POSE_PROGRESS_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        del env
        return final_band_progress(self._tracker)[:, :POSE_PROGRESS_DIM]


class FinalBandHandProgress(ManagerTermBase):
    COLUMNS = ("hand_rms", "hand_worst_joint")
    "Contact critic's hand RMS and worst-joint progress against the final band (Grasp's hand columns without the\n    gate flag)."
    feature_dim = FINAL_BAND_HAND_PROGRESS_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        del env
        return final_band_progress(self._tracker)[:, POSE_PROGRESS_DIM:]


@configclass
class FinalBandPoseProgressCfg(ObsGroup):
    progress = ObsTerm(func=FinalBandPoseProgress)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class FinalBandHandProgressCfg(ObsGroup):
    progress = ObsTerm(func=FinalBandHandProgress)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True
