"""Flat Contact environment configuration."""

from __future__ import annotations
from ...core.targets.defaults import DEFAULT_TARGET_SET

from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.constants import (
    HAND_OBJECT_INSTANT_LIMIT_N,
    HAND_OBJECT_SUSTAINED_LIMIT_N,
    HAND_TILT_LIMIT_RAD,
    OBJECT_XY_OFFSET_M,
    TABLE_CONTACT_EXCESS_FORCE_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.control.actions import ActionsCfg
from manipulation.tasks.functional_grasping.core.rl.sapg import RECIPE
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import configure_training_sensors
from manipulation.tasks.functional_grasping.core.env_cfg import (
    TabletopHandEnvCfg,
    configure_targets,
)

from .observations import ContactSapgObservationsCfg
from .reset import ContactEventsCfg
from .rewards import ContactRewardsCfg
from .task_state import ContactTaskStateCfg
from .terminations import ContactTerminationsCfg

DATASET_REST_POSE_SHARE = 0.10
HAND_OBJECT_CLEARANCE_M = 0.06
HAND_XY_OFFSET_M = 0.02


@configclass
class ContactSapgEnvCfg(TabletopHandEnvCfg):
    """Contact (two-finger possession from validated tabletop wrap starts) with the SAPG policy block observation."""

    actions: ActionsCfg = ActionsCfg(task_state=ContactTaskStateCfg())
    observations: ContactSapgObservationsCfg = ContactSapgObservationsCfg()
    events: ContactEventsCfg = ContactEventsCfg()
    rewards: ContactRewardsCfg = ContactRewardsCfg()
    terminations: ContactTerminationsCfg = ContactTerminationsCfg()
    episode_length_s: float = 10.0
    target_set: str = DEFAULT_TARGET_SET
    # The stage runner's SAPG blocks (its configure_runner_cfg: core/rl/sapg.RECIPE); train.py binds the agent's.
    sapg_blocks: int = RECIPE.blocks
    requires_dataset_objects: bool = True
    target_artifacts: dict[str, str] = {
        "settled_pose_bank_path": "derived_input/settled_pose_bank",
        "wrap_start_table_path": "derived_input/wrap_start_table",
    }

    def __post_init__(self) -> None:
        configure_targets(self)
        # The real loop's sensing (core/sensing/sensor_model.py; on in every run, user 11-19).
        configure_training_sensors(self)
        self.scene.num_envs = 16384
        state = self.actions.task_state
        # The main recipe (group HR, 11-09) trains without the feed-forward fight price, with room for the contact
        # patches of 8192 environments per GPU.
        state.feedforward_fight_cost_rate = 0.0
        self.sim.physics.gpu_max_rigid_patch_count = 524288
        state.object_table_press_cost_rate = TABLE_CONTACT_EXCESS_FORCE_COST_RATE
        state.hand_object_sustained_limit_n = HAND_OBJECT_SUSTAINED_LIMIT_N
        state.hand_object_instant_limit_n = HAND_OBJECT_INSTANT_LIMIT_N
        self.events.reset_scene.params.update(
            object_xy_offset_m=OBJECT_XY_OFFSET_M, hand_tilt_limit_rad=HAND_TILT_LIMIT_RAD,
            dataset_rest_pose_share=DATASET_REST_POSE_SHARE,
            hand_object_clearance_m=HAND_OBJECT_CLEARANCE_M, hand_xy_offset_m=HAND_XY_OFFSET_M,
            hand_height_range_m=(0.0, 0.0),
        )


__all__ = ["ContactSapgEnvCfg"]
