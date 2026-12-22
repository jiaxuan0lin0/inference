"""Inputs of the actor's null-space split head and the label of its ownership teacher (D2, 2026-11-07).

Design: logs/analysis/fight_20261105/c15_root/DESIGN_null_space_split_head.md (main checkout). Per hand joint the
actor's task head chooses the net drive and a private split head chooses how the PD offset and the held feed-forward
share it (u_q = m_v + m_n, u_f = m_v - m_n); the head is trained only by a supervised ownership target.

* ``hand_split`` (actor, real-readable): ``SharpaMITAction.split_state()`` - the PD offset p, the held feed-forward f, the
  PD offsets of the command bounds and the feed-forward bound, in full increments; the joint reading [rad] (the command
  filter's two states left with the filter, 2026-12-18). The analytic split reads the first five, the force heads f,
  the bound and the reading
  (core/rl/model/d2.py), the split head's network only p and f (core/rl/split_head.HEAD_FEATURES, the user 12-08); it
  is not fused into the trunk.
* ``split_teacher`` (simulation truth, never an actor or critic input): per joint the summed Object + Table normal force
  [N] on the bodies distal to that joint (the links the joint moves; core/sensing/joint_contact_load.py);
  NO_LABEL_N on a tick with a contact fault (no label). Only the teacher loss reads it, as the load label (masked where
  negative).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.control.actions import SharpaMITAction
from manipulation.tasks.functional_grasping.core.control.joint_index import select_joints
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES
from manipulation.tasks.functional_grasping.core.sensing.joint_contact_load import (
    JOINT_DISTAL_BODIES,
    joint_distal_incidence,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

HAND_SPLIT_KEY = "hand_split"
SPLIT_TEACHER_KEY = "split_teacher"
HAND_SPLIT_FEATURES = ("p_increments", "f_increments", "p_lo_increments", "p_hi_increments", "f_max_increments",
                       "joint_reading_rad")
HAND_SPLIT_DIM = len(HAND_SPLIT_FEATURES) * len(SHARPA_JOINT_NAMES)
SPLIT_TEACHER_DIM = len(SHARPA_JOINT_NAMES)
NO_LABEL_N = -1.0
"""The split teacher's label on a tick with a contact fault: no label (a load is never negative)."""


class HandSplitObservation(ManagerTermBase):
    """(N, 6 x 22): ``SharpaMITAction.split_state()`` flattened feature-major (all joints' p, then f, p_lo, p_hi, f_max,
    the joint reading)."""

    feature_dim = HAND_SPLIT_DIM
    COLUMNS = tuple(f"{feature}_{joint}" for feature in HAND_SPLIT_FEATURES for joint in SHARPA_JOINT_NAMES)
    NORMALIZATION = "none_the_split_head_bounds_its_two_features_itself"

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        hand = env.action_manager.get_term("hand")
        if not isinstance(hand, SharpaMITAction):
            raise TypeError(f"The split observation requires SharpaMITAction; got {type(hand).__name__}.")
        if tuple(hand._joint_names) != tuple(SHARPA_JOINT_NAMES):
            raise ValueError("The split observation expects the canonical Sharpa joint order.")
        self._hand = hand
        from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model

        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        # The actor's delayed joint reading (core/sensing/sensor_model.py); the held target and feed-forward are the
        # host's own.
        if not self._sensors.records:
            return self._hand.split_state().flatten(1)
        joint_pos = select_joints(self._sensors.robot_state(True).joint_pos, self._hand, "_joint_ids")
        return self._hand.split_state(joint_pos).flatten(1)


class SplitTeacherObservation(ManagerTermBase):
    """(N, 22): the Object + Table normal force [N] summed over the sensed bodies distal to each joint."""

    feature_dim = SPLIT_TEACHER_DIM
    COLUMNS = tuple(f"distal_object_table_force_n_{joint}" for joint in SHARPA_JOINT_NAMES)

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        from manipulation.tasks.functional_grasping.core.task_state.tracker import TASK_STATE_ACTION_TERM_NAME

        super().__init__(cfg, env)
        self._sensors = tuple(HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES)
        self._tracker = env.action_manager.get_term(TASK_STATE_ACTION_TERM_NAME)
        if tuple(self._tracker.cfg.hand_contact_sensor_names) != self._sensors:
            raise ValueError("The split teacher's rows must be the task state's hand contact rows.")
        self._incidence = joint_distal_incidence(self._sensors).to(env.device)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        # The distal loads (joint_contact_load.py) of the task state's contact rows (core/sensing/contact_sensing.py: per
        # row the magnitude of the summed Object / Table normal force) of the latest physics tick. A tick whose contacts
        # are incomplete or invalid (contact_fault) has no label: NO_LABEL_N (negative; the rollout's NaN guard reads
        # every group), masked by the teacher (core/rl/split_teacher.py).
        self._tracker.sync_latest()
        sensing = self._tracker.contact_sensing
        load = sensing.hand_force_n.sum(dim=-1) @ self._incidence.T
        return torch.where(sensing.contact_fault.any(dim=1, keepdim=True), NO_LABEL_N, load)


@configclass
class HandSplitObservationCfg(ObsGroup):
    split = ObsTerm(func=HandSplitObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class SplitTeacherObservationCfg(ObsGroup):
    load = ObsTerm(func=SplitTeacherObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


__all__ = [
    "HAND_SPLIT_DIM",
    "HAND_SPLIT_FEATURES",
    "HAND_SPLIT_KEY",
    "JOINT_DISTAL_BODIES",
    "SPLIT_TEACHER_DIM",
    "SPLIT_TEACHER_KEY",
    "HandSplitObservation",
    "HandSplitObservationCfg",
    "SplitTeacherObservation",
    "SplitTeacherObservationCfg",
    "joint_distal_incidence",
]
