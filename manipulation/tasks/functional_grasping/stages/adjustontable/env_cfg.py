"""Flat fifteen-second AdjustOnTable recipe with the in-episode row ladder of layout T (ladder.py; the user 11-30, ladder
A restored 12-07): every episode runs ladder A - A0 (the thumb pad and another finger's pad loaded 0.2 s), the depth
rows A1 .. A9 and the switch A10 (the reference reachable held 0.2 s) on the effective reference depth - or, reachable
from its start, ladder B from the highest B row its pose meets; ladder B's rows B0 (contact), B1 .. B9 (palm and the
five distal pads' bands with the hand loaded) and the final hold B10 (the on-table final grasp with reference S2), the
lift rows 11 ... 11.8 and the strict row 12, paying 7.5 per table row, 50 for the final hold, 15 per lift row and 100 for
12, once each - spread over the row's 12 hold steps best-so-far (12-07), the rest at its confirmation; the best-so-far guidance's arm is env.actions.task_state.shaping_arm ("T": the palm to the reference, the
live depth and the approach excess in both ladders, A0's pad reach, the finger part in ladder B from the switch's
confirmation, on the region-guidance arm's rules: the support rule, the table region level, no claw-back), the palm
metric palm_points; no curriculum term."""

from __future__ import annotations
from typing import ClassVar
from ...core.targets.defaults import ADJUSTONTABLE_TARGET_SET
from isaaclab.utils.configclass import configclass
from isaaclab.envs import ViewerCfg
from manipulation.tasks.functional_grasping.core.env_cfg import (
    TabletopHandEnvCfg,
    arm_tabletop_scene,
    configure_targets,
)
from manipulation.tasks.functional_grasping.core.control.arm_actions import ArmActionsCfg
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ArmTabletopSceneCfg
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import (
    configure_training_sensors,
    disable_object_outages,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_EXCESS_FORCE_COST_RATE,
    TABLE_CONTACT_MAXIMUM_COST_RATE,
    TABLE_FORCE_EMA_LIMIT_N,
    HAND_OBJECT_SUSTAINED_LIMIT_N,
    HAND_OBJECT_INSTANT_LIMIT_N,
)
from .task_state import AdjustOnTableTaskStateCfg
from .observations import AdjustOnTableObservationsCfg
from .reset import AdjustOnTableEventsCfg
from .rewards import AdjustOnTableRewardsCfg
from .terminations import AdjustOnTableTerminationsCfg


@configclass
class AdjustOnTableEnvCfg(TabletopHandEnvCfg):
    """The FR3-mounted Sharpa hand (manipulation/robots/fr3_sharpa_cfg.py) at the box table."""

    # B2 (11-26): with several ranks every rank runs only the targets of the objects it owns (one owner per physical
    # object; stages/adjustontable/rank_local.py).
    RANK_LOCAL_TARGETS: ClassVar[bool] = True
    viewer: ViewerCfg = ViewerCfg(eye=(1.2, -1.4, 1.0), lookat=(-0.10, 0.0, 0.2), origin_type="env", env_index=0)
    scene: ArmTabletopSceneCfg = arm_tabletop_scene()
    actions: ArmActionsCfg = ArmActionsCfg(
        # The plain FR3 arm and Sharpa hand terms (the force unloading of 12-04 / 12-07 removed by the user 12-11).
        task_state=AdjustOnTableTaskStateCfg(
            asset_name="object",
            hand_object_sustained_limit_n=HAND_OBJECT_SUSTAINED_LIMIT_N,
            hand_object_instant_limit_n=HAND_OBJECT_INSTANT_LIMIT_N,
            # PLAN_D addendum B (a), decided by the user 11-26: the object pressed onto the table pays the hand-table soft
            # cost's excess-force rate 0.05 / s per N above weight + 5 N (object_table_press_allowance_n), at most 3 / s,
            # no duration term.
            object_table_press_cost_rate=TABLE_CONTACT_EXCESS_FORCE_COST_RATE,
            object_table_press_max_cost_rate=TABLE_CONTACT_MAXIMUM_COST_RATE,
            # The table force cost (the user 12-01, with the arm's implicit joint PD): the measured table force's excess
            # above 20 N at the most-pressing hand or arm / bracket body pays (rewards.table_force_excess_cost,
            # table_force_cost.py), so the hand/arm-table soft cost stays off, and one backstop ends an episode - the
            # total table force's per-tick EMA (alpha 0.1, SimToolReal) at or above 100 N (as the hand/object
            # backstop, object_safety.py; since the table clamp probe exp/fr3-table-clamp-20261127) - in place of the
            # per-body 25 N / 45 N rules.
            hand_table_duration_cost_rate=0.0,
            hand_table_excess_force_cost_rate=0.0,
            table_force_ema_limit_n=TABLE_FORCE_EMA_LIMIT_N,
            target_pose_cost_rate=0.0,
            # The main recipe (group HR, 11-09) trains without the feed-forward fight price.
            feedforward_fight_cost_rate=0.0,
        )
    )
    observations: AdjustOnTableObservationsCfg = AdjustOnTableObservationsCfg()
    events: AdjustOnTableEventsCfg = AdjustOnTableEventsCfg()
    rewards: AdjustOnTableRewardsCfg = AdjustOnTableRewardsCfg()
    terminations: AdjustOnTableTerminationsCfg = AdjustOnTableTerminationsCfg()
    episode_length_s: float = 15.0
    target_set: str = ADJUSTONTABLE_TARGET_SET
    requires_dataset_objects: bool = True
    target_artifacts: dict[str, str] = {
        "settled_pose_bank_path": "derived_input/settled_pose_bank",
        # The FR3 arm's starts (core/mdp/arm_starts.py, v6): composite near cells and hover cells per row; no wrap table.
        "arm_start_table_path": "derived_input/arm_start_table",
        # The grasp heights of the lift command (core/mdp/arm_grasp_heights.py): link8 above the base per target and
        # resting orientation at the reference grasp.
        "arm_grasp_height_table_path": "derived_input/arm_grasp_height_table",
    }

    def __post_init__(self) -> None:
        configure_targets(self)
        # The real loop's sensing (core/sensing/sensor_model.py; on in every run, user 11-19).
        configure_training_sensors(self)
        # No tracking loss (the user 11-30, "把中断给我拿掉吧"): the 30 Hz frames, their 2.5 % dropout and the episode's
        # bias stay.
        disable_object_outages(self)
        # Room for the contact patches of 8192 environments per GPU (the main recipe, group HR).
        self.sim.physics.gpu_max_rigid_patch_count = 524288
        self.scene.palm_object_contact.max_contact_data_count_per_prim = 64
