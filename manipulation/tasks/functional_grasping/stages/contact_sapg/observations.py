from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.mdp.object_shape import ObjectShapeObservationCfg
from manipulation.tasks.functional_grasping.core.mdp.split_observations import (
    HandSplitObservationCfg,
    SplitTeacherObservationCfg,
)
from manipulation.tasks.functional_grasping.core.mdp.final_band_progress import (
    FinalBandHandProgressCfg,
    FinalBandPoseProgressCfg,
)
from manipulation.tasks.functional_grasping.core.mdp.observations import (
    FeedforwardCommandObservationCfg,
    PolicyBlockObservationCfg,
    PolicyObservationCfg,
    true_policy_group,
)
from manipulation.tasks.functional_grasping.core.scene.physics_context import PhysicsContextCfg
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import SensorContextObservationCfg
from manipulation.tasks.functional_grasping.core.task_state.certificate_window import (
    certificate_window_fraction,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)

"""Policy observations for the standalone floating Sharpa lift task."""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


CONTACT_CRITIC_CONTEXT_DIM = 5


CONTACT_CRITIC_CONTEXT_KEY = "contact_critic_context"


class ContactCriticContextObservation(ManagerTermBase):
    """Contact critic's remaining-time fraction (T - t) / T, 1 after the reset and 0 at the time-out, the progress of
    the window that completes Contact (its acquisition certificate's window), and the potential's state the actor does
    not see: the possession follower z and the gates G_A and G_T (mdp/contact_potential.py)."""

    feature_dim = CONTACT_CRITIC_CONTEXT_DIM
    COLUMNS = ("remaining_time_fraction", "certificate_window_fraction", "possession_follower", "table_load_gate", "airborne_gate")

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        tracker = self._tracker
        tracker.sync_latest()
        window = certificate_window_fraction(tracker)
        length = float(env.max_episode_length)
        remaining = (length - env.episode_length_buf.to(window.dtype)) / length
        return torch.stack((remaining, window, tracker.possession_follower.to(window.dtype),
                            tracker.table_load_gate.to(window.dtype), tracker.airborne_gate.to(window.dtype)),
                           dim=-1)


@configclass
class ContactCriticContextObservationCfg(ObsGroup):
    context = ObsTerm(func=ContactCriticContextObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ContactSapgObservationsCfg:
    """Contact's critic reads four global progress columns against the final band (Grasp's without the gate flag), then
    the remaining-time and completion-window fractions (DESIGN_mp_il_rl.md 3.2); the actor reads none of them. Both
    read the SAPG policy block (core/rl/sapg.py), a constant policy selector."""

    policy: PolicyObservationCfg = PolicyObservationCfg()
    feedforward_command: FeedforwardCommandObservationCfg = FeedforwardCommandObservationCfg()
    final_band_pose_progress: FinalBandPoseProgressCfg = FinalBandPoseProgressCfg()
    final_band_hand_progress: FinalBandHandProgressCfg = FinalBandHandProgressCfg()
    contact_critic_context: ContactCriticContextObservationCfg = ContactCriticContextObservationCfg()
    # The frozen object shape (core/mdp/object_shape.py), actor and critic.
    object_shape: ObjectShapeObservationCfg = ObjectShapeObservationCfg()
    # D2 (core/mdp/split_observations.py): the split head's real-readable state and its teacher's simulated label.
    hand_split: HandSplitObservationCfg = HandSplitObservationCfg()
    split_teacher: SplitTeacherObservationCfg = SplitTeacherObservationCfg()
    policy_block: PolicyBlockObservationCfg = PolicyBlockObservationCfg()
    # The critic's simulated-state copy of the policy group, the episode's sensing draws and the environment's
    # randomized physics (core/sensing/sensor_model.py, core/scene/physics_context.py).
    policy_true: PolicyObservationCfg = PolicyObservationCfg()
    sensor_context: SensorContextObservationCfg = SensorContextObservationCfg()
    physics_context: PhysicsContextCfg = PhysicsContextCfg()

    def __post_init__(self) -> None:
        self.policy_true = true_policy_group(self.policy)

