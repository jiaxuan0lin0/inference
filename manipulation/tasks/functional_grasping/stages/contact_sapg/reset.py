"""The independent tabletop Contact pretraining stage used before AdjustOnTable."""
from ...core.targets.defaults import DEFAULT_TARGET_SET
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.scene.friction import friction_event
from manipulation.tasks.functional_grasping.core.scene.object_density import object_density_event
from ...core.mdp.reset import OBJECT_YAW_RANGE_RAD
from ...core.mdp.settled_wrap import WRAP_START_RESET_KIND, WRAP_START_SHARE, SettledWrapReset, SettledWrapStart
from ...core.targets.target_set import load as load_target_set

ContactResetStart = SettledWrapStart

class ContactReset(SettledWrapReset):
    """AdjustOnTable's start distribution (core/mdp/settled_wrap.py): with probability WRAP_START_SHARE one of the
    target's wrap rows, the object resting in that row's pose; else (and always without a row) an independent resting
    pose with the hover start."""


@configclass
class ContactEventsCfg:
    reset_scene = EventTermCfg(
        func=ContactReset, mode="reset",
        params={"object_yaw_range_rad": OBJECT_YAW_RANGE_RAD, "target_set_path": str(load_target_set(DEFAULT_TARGET_SET).path),
                "selected_target_ids": (0,), "update_statistics": True,
                "failure_weighted_target_sampling": False, "object_xy_offset_m": 0.0, "hand_xy_offset_m": 0.0,
                "hand_height_range_m": (0.0, 0.0), "hand_tilt_limit_rad": 0.0, "dataset_rest_pose_share": 0.0,
                "settled_pose_bank_path": None, "hand_object_clearance_m": None, "wrap_start_table_path": None},
    )
    # Domain randomization at startup (user 11-19: on in every run): one object mass per environment, log-uniform in its
    # object's range (core/scene/object_density.py, user 11-20); hand pad / shell, object and table friction levels per
    # environment (core/scene/friction.py).
    object_density = object_density_event()
    friction = friction_event()


__all__ = ["WRAP_START_RESET_KIND", "WRAP_START_SHARE", "ContactEventsCfg", "ContactReset", "ContactResetStart"]
