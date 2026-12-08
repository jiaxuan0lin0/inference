"""PPO configuration for Contact with SAPG leader-follower blocks."""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.rl.runner_cfg import (
    RunnerCfg,
    configure_d2_runner_cfg,
    configure_recurrent_runner_cfg,
    configure_true_state_critic,
)
from manipulation.tasks.functional_grasping.core.rl.sapg import configure_runner_cfg

# The convergence budget: training stops earlier once every target holds the stop rule
# (core/rl/convergence_stop.ContactSapgStop).
MAX_UPDATES = 2000


@configclass
class ContactSapgRunnerCfg(RunnerCfg):
    """The main recipe's Contact (group HR, 11-09): SAPG blocks (core/rl/sapg.RECIPE), the recurrent actor and critic,
    the D2 actor (net drives + learned load estimate + analytic ownership split), 16-step rollouts and 2 PPO epochs.
    Training stops once every target holds the stop rule or after MAX_UPDATES (user 11-09 "先按照b吧": no minimum
    iteration by default; HR itself trained a fixed 304 updates and met the rule at 238)."""
    experiment_name = "contact_sapg"
    max_iterations = MAX_UPDATES
    num_steps_per_env = 16
    # The stop rule fires no earlier than this iteration (core/rl/convergence_stop.ContactSapgStop; 0 = the plain
    # rule); fixed-budget comparisons set it to their budget.
    contact_stop_min_iteration: int = 0
    obs_groups = {  # noqa: RUF012 - configclass copies instance defaults
        "actor": ["policy", "object_shape"],
        "critic": ["policy", "final_band_pose_progress", "final_band_hand_progress", "contact_critic_context",
                   "object_shape"]}

    def __post_init__(self) -> None:
        self.actor.zero_goal_progress_inputs = True
        self.critic.zero_goal_progress_inputs = True
        configure_true_state_critic(self)
        configure_runner_cfg(self)
        configure_recurrent_runner_cfg(self)
        configure_d2_runner_cfg(self)
        self.algorithm.num_learning_epochs = 2


__all__ = ["ContactSapgRunnerCfg"]
