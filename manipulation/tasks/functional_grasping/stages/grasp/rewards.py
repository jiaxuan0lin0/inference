"""Ordered Grasp reward records, potential columns and terminal bonuses."""

from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from manipulation.tasks.functional_grasping.core.mdp.potential import (
    failure_terminations,
    settle_progress_credit,
)
from manipulation.tasks.functional_grasping.core.mdp.rewards import (
    transition_value_to_rate,
    termination_event_reward,
    any_termination_event_reward,
    TableContactCost,
    HAND_JOINT_LOAD_COST_WEIGHT_PER_S,
    HandJointLoadCost,
    FeedforwardFightCost,
    hand_command_over_limit_cost,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


class ApproachRecordReward(ManagerTermBase):
    """Pay each physics-rate improvement of the best pose-approach quality exactly once."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_gain = torch.zeros(
            env.num_envs,
            dtype=torch.float32,
            device=env.device,
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_gain[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        cumulative_gain = tracker.lifecycle.cumulative_pose_approach_gain
        if cumulative_gain.shape != self._previous_gain.shape:
            raise ValueError(
                "Cumulative approach gain shape does not match reward state."
            )
        increment = torch.clamp_min(cumulative_gain - self._previous_gain, 0.0)
        self._previous_gain.copy_(cumulative_gain)
        return transition_value_to_rate(env, increment)


class PreliftHandBandCost(ManagerTermBase):
    """Consume the physics-integrated post-contact reference-band cost."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_cost = torch.zeros(
            env.num_envs,
            dtype=torch.float32,
            device=env.device,
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_cost[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        cumulative_cost = tracker.lifecycle.cumulative_pose_reference_cost
        if cumulative_cost.shape != self._previous_cost.shape:
            raise ValueError(
                "Cumulative reference-pose cost shape does not match reward state."
            )
        increment = torch.clamp_min(cumulative_cost - self._previous_cost, 0.0)
        self._previous_cost.copy_(cumulative_cost)
        return transition_value_to_rate(env, increment)


_QUALITY_RECORD_STATE_NAMES = {
    "thumb": "best_thumb_contact_quality",
    "other_fingers": "best_other_finger_contact_quality",
    "grasp_confirmation": "best_grasp_confirmation_quality",
    "grasp_stable": "best_grasp_stable_quality",
    "success_hold": "best_success_hold_fraction",
}


def quality_record_increment(
    current_best: torch.Tensor,
    previous_best: torch.Tensor,
) -> torch.Tensor:
    """Return only newly achieved quality from a monotonic record."""

    if current_best.shape != previous_best.shape:
        raise ValueError("Current and previous quality records must match.")
    if not current_best.dtype.is_floating_point:
        raise ValueError("Quality records must be floating tensors.")
    return torch.clamp_min(current_best - previous_best, 0.0)


class ContactRecordReward(ManagerTermBase):
    """Pay increments of one physics-rate contact reward record.

    Curriculum records multiply physical progress by pose quality; final
    Approach records use physical progress alone. Timed milestones contain
    their real uninterrupted-contact or retention fraction, so progress toward
    36/72 physics ticks is visible without making pose alter any clock.
    """

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        milestone = cfg.params["milestone"]
        if milestone not in _QUALITY_RECORD_STATE_NAMES:
            raise ValueError(
                f"Unknown contact milestone {milestone!r}; expected one of "
                f"{tuple(_QUALITY_RECORD_STATE_NAMES)}."
            )
        self._previous_best = torch.zeros(
            env.num_envs, dtype=torch.float32, device=env.device
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_best[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        milestone: str,
    ) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        state_name = _QUALITY_RECORD_STATE_NAMES[milestone]
        current_best = getattr(tracker.lifecycle, state_name)
        increment = quality_record_increment(current_best, self._previous_best)
        self._previous_best.copy_(current_best)
        return transition_value_to_rate(env, increment)


class PreliftHeightRecord(ManagerTermBase):
    """Pay only newly achieved maxima of height times pose quality."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_best = torch.zeros(
            env.num_envs, dtype=torch.float32, device=env.device
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_best[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        current_best = tracker.lifecycle.best_lift_quality
        increment = quality_record_increment(current_best, self._previous_best)
        self._previous_best.copy_(current_best)
        return transition_value_to_rate(env, increment)


class _PreliftRecordReward(ManagerTermBase):
    """Consume each physics-rate prelift record once per episode."""

    _progress_field: str

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_best = torch.zeros(
            env.num_envs, dtype=torch.float32, device=env.device
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_best[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        current_best = getattr(tracker.lifecycle, self._progress_field).to(
            torch.float32
        )
        increment = quality_record_increment(current_best, self._previous_best)
        self._previous_best.copy_(current_best)
        return transition_value_to_rate(env, increment)


class PreliftHoldRecord(_PreliftRecordReward):
    """Pay new best fractions of the exact supported prelift hold clock."""

    _progress_field = "best_prelift_hold_fraction"


class PreliftCompletion(_PreliftRecordReward):
    """Pay once when the formal prelift latch hands off to the final target."""

    _progress_field = "prelift_latched"


class PosePotentialReward(ManagerTermBase):
    """Consume the post-lift credit's pose column, or without a credit the episode potential."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_gain = torch.zeros(
            env.num_envs,
            dtype=torch.float32,
            device=env.device,
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_gain[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        credit = tracker.lifecycle.potential_credit
        increment = settle_progress_credit(env, credit)[:, 0]
        return transition_value_to_rate(env, increment)


class PostLiftTableReturnCost(ManagerTermBase):
    """Consume blended pose-target and post-activation clearance costs."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_cost = torch.zeros(
            env.num_envs,
            dtype=torch.float32,
            device=env.device,
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_cost[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        cumulative_cost = tracker.lifecycle.cumulative_target_cost
        increment = torch.clamp_min(cumulative_cost - self._previous_cost, 0.0)
        self._previous_cost.copy_(cumulative_cost)
        return transition_value_to_rate(env, increment)


class HandPotentialReward(PosePotentialReward):
    """Consume the hand column of the shared progress credit."""

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        credit = tracker.lifecycle.potential_credit
        increment = settle_progress_credit(env, credit)[:, 1]
        return transition_value_to_rate(env, increment)


def success_margin_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Post-lift: the success endpoint's margin ``m`` in [0, 1] (R2).

    With weight 7.5 next to a 7.5 ``stage_success`` term, a success pays
    ``7.5 + 7.5 m``. The endpoint is the pre-reset state of the control step on
    which the success termination fires; its tolerances were frozen at reset.
    """
    success = env.termination_manager.get_term("success")
    tracker = get_task_state(env)
    tracker.sync_latest()
    margin, _, _ = tracker.promotion_margin()
    return transition_value_to_rate(
        env, torch.where(success, margin, torch.zeros_like(margin))
    )


def next_tick_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Post-lift next-tick bonus: 1 on a legal success whose endpoint already meets the next tick.

    Legal = stage success without a failure termination on the same step (failure first, as the curriculum
    counts it). The criterion is C2's geometric pass against the frozen next tick; at the final tick every
    legal success counts, and below it an episode without a frozen next tick never does (the no-next sentinel
    pass is not a pass). A continuation restart whose restored start already met the criterion is ineligible
    for the whole episode. Paying episodes, and successes the exemption withheld, are latched for the replay outcome
    counters.
    """
    success = env.termination_manager.get_term("success")
    tracker = get_task_state(env)
    tracker.sync_latest()
    met = (
        success
        & ~failure_terminations(env)
        & tracker.next_tick_bonus_met(endpoint=True)
    )
    paid = met & tracker.next_tick_bonus_eligible
    tracker.next_tick_bonus_paid |= paid
    # Audit only: a legal success meeting the criterion that the restart exemption withheld.
    tracker.next_tick_bonus_blocked |= met & ~tracker.next_tick_bonus_eligible
    return transition_value_to_rate(env, paid.to(torch.float32))


@configclass
class GraspRewardsCfg:
    approach_record: RewTerm | None = RewTerm(
        func=ApproachRecordReward,
        weight=2.0,
    )
    thumb_contact_record: RewTerm | None = RewTerm(
        func=ContactRecordReward,
        weight=0.05,
        params={"milestone": "thumb"},
    )
    finger_contact_record: RewTerm | None = RewTerm(
        func=ContactRecordReward,
        weight=0.05,
        params={"milestone": "other_fingers"},
    )
    grasp_confirmation_record: RewTerm | None = RewTerm(
        func=ContactRecordReward,
        weight=0.40,
        params={"milestone": "grasp_confirmation"},
    )
    prelift_height_record: RewTerm | None = RewTerm(
        func=PreliftHeightRecord,
        weight=1.0,
    )
    prelift_hand_band_cost: RewTerm | None = RewTerm(
        func=PreliftHandBandCost,
        weight=-1.0,
    )
    pose_potential: RewTerm | None = RewTerm(
        func=PosePotentialReward,
        weight=4.0,
    )
    post_lift_table_return_cost: RewTerm | None = RewTerm(
        func=PostLiftTableReturnCost,
        weight=-1.0,
    )
    success_hold_record: RewTerm | None = RewTerm(
        func=ContactRecordReward,
        weight=2.0,
        params={"milestone": "success_hold"},
    )
    hand_potential: RewTerm | None = RewTerm(
        func=HandPotentialReward,
        weight=4.0,
    )
    table_contact_cost: RewTerm | None = RewTerm(
        func=TableContactCost,
        weight=-1.0,
    )
    hand_joint_load_cost: RewTerm | None = RewTerm(
        func=HandJointLoadCost, weight=HAND_JOINT_LOAD_COST_WEIGHT_PER_S
    )
    hand_command_over_limit_cost: RewTerm | None = RewTerm(
        func=hand_command_over_limit_cost, weight=-0.15
    )
    object_dropped: RewTerm | None = RewTerm(
        func=termination_event_reward,
        weight=-5.0,
        params={"term_name": "object_dropped"},
    )
    overload: RewTerm | None = RewTerm(
        func=any_termination_event_reward,
        weight=-5.0,
        params={
            "term_names": (
                "hand_table_overload",
                "hand_object_overload",
            )
        },
    )
    success: RewTerm | None = RewTerm(
        func=termination_event_reward,
        weight=7.5,
        params={"term_name": "success"},
    )
    time_out: RewTerm | None = RewTerm(
        func=termination_event_reward,
        weight=-5.0,
        params={"term_name": "time_out"},
    )
    grasp_stability_record: RewTerm | None = RewTerm(
        func=ContactRecordReward,
        weight=1.0,
        params={"milestone": "grasp_stable"},
    )
    feedforward_fight_cost: RewTerm | None = RewTerm(
        func=FeedforwardFightCost, weight=-1.0
    )
    prelift_hold_record: RewTerm = RewTerm(func=PreliftHoldRecord, weight=1.0)
    prelift_completion: RewTerm = RewTerm(func=PreliftCompletion, weight=2.0)
    success_margin_bonus: RewTerm | None = RewTerm(
        func=success_margin_bonus, weight=7.5
    )
    next_tick_bonus: RewTerm | None = RewTerm(func=next_tick_bonus, weight=7.5)


__all__ = [
    "ApproachRecordReward", "PreliftHandBandCost", "ContactRecordReward", "quality_record_increment",
    "PreliftHeightRecord", "PreliftHoldRecord", "PreliftCompletion", "PosePotentialReward",
    "PostLiftTableReturnCost", "HandPotentialReward", "success_margin_bonus", "next_tick_bonus",
    "failure_terminations", "settle_progress_credit", "GraspRewardsCfg",
]
