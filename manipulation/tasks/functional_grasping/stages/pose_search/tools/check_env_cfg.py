"""Pose-search geometry and closure tool environment."""
from __future__ import annotations
import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm, RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.control.actions import ActionsCfg
from ..env_cfg import PoseSearchEnvCfg
from ..observations import PoseSearchObservationsCfg
from ..rewards import PoseSearchRewardsCfg, ClosenessBonus
from ..terminations import PoseSearchTerminationsCfg
from .check_task_state import PoseSearchCheckTaskStateCfg

CHECK_CLOSENESS_WEIGHT = 2.0

@configclass
class PoseSearchCheckObservationsCfg(PoseSearchObservationsCfg):
    episode_noise_scale = None

@configclass
class PoseSearchCheckRewardsCfg(PoseSearchRewardsCfg):
    closeness_bonus = RewTerm(func=ClosenessBonus, weight=CHECK_CLOSENESS_WEIGHT)
    stop_load_cost = None
    motor_against_stop_cost = None
    verification_failed = None

@configclass
class PoseSearchCheckTerminationsCfg(PoseSearchTerminationsCfg):
    search_time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    verification_failed = None

@configclass
class PoseSearchCheckEnvCfg(PoseSearchEnvCfg):
    actions: ActionsCfg = ActionsCfg(task_state=PoseSearchCheckTaskStateCfg())
    observations: PoseSearchCheckObservationsCfg = PoseSearchCheckObservationsCfg()
    rewards: PoseSearchCheckRewardsCfg = PoseSearchCheckRewardsCfg()
    terminations: PoseSearchCheckTerminationsCfg = PoseSearchCheckTerminationsCfg()
    episode_length_s: float = 10.0
