"""PPO configuration for the Grasp course and continuation pool."""

from __future__ import annotations
from dataclasses import asdict
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.rl.runner_cfg import RunnerCfg, configure_true_state_critic
from .continuation_pool.core import ContinuationPoolConfig


@configclass
class GraspRunnerCfg(RunnerCfg):
    experiment_name = "grasp"
    obs_groups = {
        "actor": ["policy", "object_shape"],
        "critic": [
            "policy",
            "course_pose_progress",
            "course_hand_progress",
            "grasp_critic_context",
            "object_shape",
        ],
    }
    continuation_pool: dict = asdict(ContinuationPoolConfig())

    def __post_init__(self) -> None:
        configure_true_state_critic(self)
