"""Flat fifteen-second Grasp recipe."""

from __future__ import annotations
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.env_cfg import (
    TabletopHandEnvCfg,
    configure_targets,
)
from manipulation.tasks.functional_grasping.core.control.actions import ActionsCfg
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import (
    configure_training_sensors,
    disable_object_outages,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_EXCESS_FORCE_COST_RATE,
    HAND_OBJECT_SUSTAINED_LIMIT_N,
    HAND_OBJECT_INSTANT_LIMIT_N,
)
from .course.term import ToleranceCourseTerm
from .task_state import GraspTaskStateCfg
from .observations import GraspObservationsCfg
from .reset import GraspEventsCfg
from .rewards import GraspRewardsCfg
from .terminations import GraspTerminationsCfg


@configclass
class GraspCurriculumCfg:
    course = CurrTerm(func=ToleranceCourseTerm, params={"initial_level": 0.0})


@configclass
class GraspEnvCfg(TabletopHandEnvCfg):
    actions: ActionsCfg = ActionsCfg(
        task_state=GraspTaskStateCfg(
            asset_name="object",
            hand_object_sustained_limit_n=HAND_OBJECT_SUSTAINED_LIMIT_N,
            hand_object_instant_limit_n=HAND_OBJECT_INSTANT_LIMIT_N,
            object_table_press_cost_rate=TABLE_CONTACT_EXCESS_FORCE_COST_RATE,
            target_pose_cost_rate=0.0,
        )
    )
    observations: GraspObservationsCfg = GraspObservationsCfg()
    events: GraspEventsCfg = GraspEventsCfg()
    rewards: GraspRewardsCfg = GraspRewardsCfg()
    terminations: GraspTerminationsCfg = GraspTerminationsCfg()
    curriculum: GraspCurriculumCfg = GraspCurriculumCfg()
    episode_length_s: float = 15.0

    def __post_init__(self) -> None:
        configure_targets(self)
        # The real loop's sensing (core/sensing/sensor_model.py; on in every run, user 11-19). The tracking outages are
        # gated on the episode's Contact certificate, which Grasp's task state does not have: none here.
        configure_training_sensors(self)
        disable_object_outages(self)
