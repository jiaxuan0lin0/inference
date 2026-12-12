"""The command chain's state for the PPO bounds loss (12-11): the ``command_chain`` observation group - never an actor or
critic input - stores, per rollout step, what the FR3 arm and hand terms read when they execute that step's action and
the D2 split state does not carry (core/control/command_chain.py COMMAND_CHAIN_COLUMNS): the hand's command-filter
states, the arm's reading (the actor's delayed proprioception the kernel reads), held target, executed velocity and
command-filter state, and the simulated arm joints (the pressing-at-bound diagnostic). Nothing changes between this observation and the next step's process_actions, so
the stored state is the one the step executes from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.control.actions import SharpaMITAction
from manipulation.tasks.functional_grasping.core.control.arm_actions import FR3JointDeltaAction
from manipulation.tasks.functional_grasping.core.control.command_chain import COMMAND_CHAIN_COLUMNS, COMMAND_CHAIN_DIM
from manipulation.tasks.functional_grasping.core.control.joint_index import select_joints

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class CommandChainObservation(ManagerTermBase):
    """(N, COMMAND_CHAIN_DIM): the command chain's state of the FR3 arm and the hand (COMMAND_CHAIN_COLUMNS)."""

    feature_dim = COMMAND_CHAIN_DIM
    COLUMNS = tuple(f"{name}_{index}" for name, width in COMMAND_CHAIN_COLUMNS for index in range(width))

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        hand = env.action_manager.get_term("hand")
        arm = env.action_manager.get_term("arm")
        if not isinstance(hand, SharpaMITAction) or not isinstance(arm, FR3JointDeltaAction):
            raise TypeError("The command chain observation needs the FR3 arm and the Sharpa hand action terms.")
        self._hand, self._arm = hand, arm
        from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model

        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        hand, arm = self._hand, self._arm
        reading = select_joints(self._sensors.robot_state(True).joint_pos, arm, "_joint_ids")
        joints = select_joints(arm._asset.data.joint_pos.torch, arm, "_joint_ids")
        return torch.cat((hand.command_filter.position, hand.command_filter.feedforward, reading, arm.held_target,
                          arm.velocity, arm.command_filter.speed, joints), dim=-1)


@configclass
class CommandChainObservationCfg(ObsGroup):
    state = ObsTerm(func=CommandChainObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


__all__ = ["CommandChainObservation", "CommandChainObservationCfg"]
