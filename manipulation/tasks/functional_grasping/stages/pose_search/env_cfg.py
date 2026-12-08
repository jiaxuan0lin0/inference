"""The pose-search environment with flat stage-owned managers."""
from __future__ import annotations
from ...core.targets.defaults import DEFAULT_SEARCH_TARGET_SET
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.constants import (
    OBJECT_XY_OFFSET_M, HAND_XY_OFFSET_M, HAND_HEIGHT_RANGE_M, HAND_TILT_LIMIT_RAD,
    HAND_TABLE_SUSTAINED_LIMIT_N, HAND_TABLE_INSTANT_LIMIT_N, TABLE_CONTACT_EXCESS_FORCE_COST_RATE)
from manipulation.tasks.functional_grasping.core.env_cfg import TabletopHandEnvCfg, configure_targets
from manipulation.tasks.functional_grasping.core.control.actions import ActionsCfg
from .task_state import PoseSearchTaskStateCfg
from .reset import PoseSearchEventsCfg
from .observations import PoseSearchObservationsCfg
from .rewards import PoseSearchRewardsCfg
from .terminations import PoseSearchTerminationsCfg

FAILURE_ENDINGS = ("hand_table_overload", "hand_object_overload", "contact_lost", "object_out_of_bounds")
FINGER_LOSS_TOLERANCE_S = 1.0
CLOSURE_RAMP_DEPTH_M = 0.01
STOP_LOAD_LIMIT = 0.1
STOP_LOAD_COST_RATE = 4.0
MOTOR_AGAINST_STOP_COST_RATE = 4.0
VERIFICATION_HOLD_S = 1.0
CLOSENESS_BONUS_WEIGHT = 15.0
CLOSENESS_DISTANCE_SCALE = 20.0

@configclass
class PoseSearchEnvCfg(TabletopHandEnvCfg):
    actions: ActionsCfg = ActionsCfg(task_state=PoseSearchTaskStateCfg())
    observations: PoseSearchObservationsCfg = PoseSearchObservationsCfg()
    events: PoseSearchEventsCfg = PoseSearchEventsCfg()
    rewards: PoseSearchRewardsCfg = PoseSearchRewardsCfg()
    terminations: PoseSearchTerminationsCfg = PoseSearchTerminationsCfg()
    episode_length_s: float = 10.0 + VERIFICATION_HOLD_S
    target_set: str = DEFAULT_SEARCH_TARGET_SET
    requires_dataset_objects: bool = True
    target_artifacts: dict[str, str] = {"start_table_path": "derived_input/search_start_table"}

    def __post_init__(self) -> None:
        configure_targets(self)
        self.scene.num_envs = 16384
        self.scene.object.spawn.rigid_props = self.scene.object.spawn.rigid_props.replace(
            kinematic_enabled=True, disable_gravity=True)
        state = self.actions.task_state
        state.object_table_press_cost_rate = TABLE_CONTACT_EXCESS_FORCE_COST_RATE
        state.hand_object_sustained_limit_n = HAND_TABLE_SUSTAINED_LIMIT_N
        state.hand_object_instant_limit_n = HAND_TABLE_INSTANT_LIMIT_N
        self.events.reset_scene.params.update(object_xy_offset_m=OBJECT_XY_OFFSET_M,
            hand_xy_offset_m=HAND_XY_OFFSET_M, hand_height_range_m=HAND_HEIGHT_RANGE_M,
            hand_tilt_limit_rad=HAND_TILT_LIMIT_RAD, failure_weighted_target_sampling=True)
