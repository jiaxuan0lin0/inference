"""PPO defaults for the pose-search recipe."""
from dataclasses import asdict
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.rl.runner_cfg import RunnerCfg
from .advantage_scale import ConditionalAdvantageScaleConfig

@configclass
class PoseSearchRunnerCfg(RunnerCfg):
    experiment_name = "pose_search"
    obs_groups = {"actor":["policy","search_context","object_shape","episode_noise_scale"],
                  "critic":["policy","final_band_pose_progress","final_band_hand_progress",
                            "search_context","object_shape","episode_noise_scale"]}
    conditional_advantage_scale: dict = asdict(ConditionalAdvantageScaleConfig())

    def __post_init__(self) -> None:
        self.actor.zero_goal_progress_inputs = True
        self.critic.zero_goal_progress_inputs = True
        self.actor.exploration_scale_group = "episode_noise_scale"
        self.critic.exploration_scale_group = "episode_noise_scale"
