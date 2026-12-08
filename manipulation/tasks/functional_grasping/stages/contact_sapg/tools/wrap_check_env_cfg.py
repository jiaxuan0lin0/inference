"""Wrap-start validation on the Contact classes, with the historical tool's values.

The check reads only terminations, contact forces and the object shift under zero actions: the SAPG policy block and
D2 split observation groups and the zero feed-forward fight price of ContactSapgEnvCfg do not change its outcome (the
generator scripts set the training runs' PhysX patch buffer themselves)."""

from __future__ import annotations

import math

from isaaclab.utils.configclass import configclass

from ..env_cfg import ContactSapgEnvCfg


@configclass
class WrapCheckEnvCfg(ContactSapgEnvCfg):
    episode_length_s: float = 15.0

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 4096
        state = self.actions.task_state
        state.final_rotation_tolerance_rad = math.radians(10.0)
        state.final_hand_joint_tolerance_rad = (math.radians(10.0),) * 22
        self.rewards.success.weight = 7.5


__all__ = ["WrapCheckEnvCfg"]
