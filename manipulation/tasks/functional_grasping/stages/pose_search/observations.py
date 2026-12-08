from __future__ import annotations
import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

class SearchContextObservation(ManagerTermBase):
    NORMALIZATION = "fixed_scales"
    COLUMNS = (
        "thumb_qualified_object_force_over_1n", "index_qualified_object_force_over_1n",
        "middle_qualified_object_force_over_1n", "ring_qualified_object_force_over_1n",
        "pinky_qualified_object_force_over_1n", "palm_object_force_over_1n",
        "rest_clearance_cooked_hulls_softsign_2cm", "possession_reached", "contact_loss_ticks_over_12",
        "possession_acquire_time_left", "remaining_time_fraction", "certificate_window_fraction",
        "hold_progress_record", "rest_deficit_potential_baseline", "hand_object_body_max_force_over_25n",
        "hand_object_sustained_ticks_over_5",
        *(f"closure_residual_{axis}_{sign}_clipped_0_1" for axis in ("fx","fy","fz","tx","ty","tz")
          for sign in ("pos","neg")),
        "closure_margin_over_0p005_clipped_m1_2", "closure_certified_at_0p005",
        "verification_active", "verification_elapsed_fraction")
    """The place search's privileged context (mdp/contact_place.PLACE_CONTEXT_COLUMNS, 30 columns), read by the actor and
    the critic alike (user 10-14: the actor is only a harvesting tool, "actor 可以用任何信息"): the qualified per-finger
    and the palm's object forces F / (F + 1 N), the rest clearance h_rest as h / sqrt(h^2 + (2 cm)^2), the two-finger
    rule (S2 reached, the missing-S2 clock / 12, the share of the 0.25 s left to reach S2), the remaining time, the
    certificate window, the hold record, the potential's baseline, the largest single-body hand/object force
    F / (F + 25 N), the sustained hand/object overload counter / 5 and the force closure of the latest tick (the 12
    axis residuals in [0, 1], q_FC / PLACE_CLOSURE_MIN in [-1, 2], whether it reaches the floor)."""

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        if self._tracker.search_state is None:
            raise ValueError('The place context needs the place search (contact_place_enabled).')

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return self._tracker.search_context()

class EpisodeNoiseScaleObservation(ManagerTermBase):
    """The episode's noise scale b (mdp/episode_noise.py), (N, 1): drawn at the reset, held for the episode. A copy each
    call, so a stored observation (the likelihood's b at the update) never aliases the live scales the next reset redraws."""

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        if self._tracker.episode_noise is None:
            raise ValueError("The episode noise scale observation needs the task state's episode_noise_enabled.")

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return self._tracker.episode_noise.scales.clone().unsqueeze(-1)

@configclass
class SearchContextObservationCfg(ObsGroup):
    context = ObsTerm(func=SearchContextObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True

@configclass
class EpisodeNoiseScaleObservationCfg(ObsGroup):
    """The episode noise scale: its own group, last, never normalized (model/model.py: the actor's std multiplier, the
    critic's log-scale projection; never part of the fused observation)."""
    scale = ObsTerm(func=EpisodeNoiseScaleObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True

from typing import TYPE_CHECKING
from manipulation.tasks.functional_grasping.core.mdp.observations import PolicyObservationCfg, FeedforwardCommandObservationCfg
from manipulation.tasks.functional_grasping.core.mdp.object_shape import ObjectShapeObservationCfg
from manipulation.tasks.functional_grasping.core.mdp.final_band_progress import FinalBandPoseProgressCfg, FinalBandHandProgressCfg
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

@configclass
class PoseSearchObservationsCfg:
    policy: PolicyObservationCfg = PolicyObservationCfg()
    feedforward_command: FeedforwardCommandObservationCfg = FeedforwardCommandObservationCfg()
    final_band_pose_progress: FinalBandPoseProgressCfg = FinalBandPoseProgressCfg()
    final_band_hand_progress: FinalBandHandProgressCfg = FinalBandHandProgressCfg()
    search_context: SearchContextObservationCfg = SearchContextObservationCfg()
    # The frozen object shape (core/mdp/object_shape.py), actor and critic.
    object_shape: ObjectShapeObservationCfg = ObjectShapeObservationCfg()
    episode_noise_scale: EpisodeNoiseScaleObservationCfg = EpisodeNoiseScaleObservationCfg()
