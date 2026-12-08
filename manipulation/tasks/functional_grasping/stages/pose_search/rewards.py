from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.managers import ManagerTermBase

from isaaclab.managers import RewardTermCfg

from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

from manipulation.tasks.functional_grasping.core.mdp.rewards import transition_value_to_rate

from manipulation.tasks.functional_grasping.core.mdp.potential import settle_progress_credit

class SearchPotentialReward(ManagerTermBase):
    """The place search's placement potential (mdp/contact_place.py), sampled at the end of each policy transition and
    settled by the tracker's credit: ``gamma P' - P`` from ``P = 0`` at the reset, kept at a success and at a time-out
    and zero at a failure (the severe hand/table collision, the hand/object overload, the contact loss, leaving the
    workspace)."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        if self._tracker.search_credit is None:
            raise ValueError("The placement potential needs the place search (contact_place_enabled).")

    def __call__(self, env):
        self._tracker.sync_latest()
        self._tracker.sample_search_potential()
        increment = settle_progress_credit(env, self._tracker.search_credit)[:, 0]
        return transition_value_to_rate(env, increment)

class ClosenessBonus(ManagerTermBase):
    """The place search's success preference for the nearer grasp: kappa = 1 / (1 + C) of the end grasp against the
    reference (mdp/contact_place.py) on the transition whose stage_success fires (the success's 15 is the stage_success
    term) - or, with the task state's contact_place_closeness_utility_scale, the bounded utility
    U = 1 / (1 + C / scale) (mdp/contact_place.closeness_utility); the tracker also records the endpoint (and kappa)
    for the harvest."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        if self._tracker.search_state is None:
            raise ValueError("The closeness reward needs the place search (contact_place_enabled).")
        self._utility_scale = self._tracker.cfg.closeness_distance_scale

    def __call__(self, env):
        from manipulation.tasks.functional_grasping.stages.pose_search.search import closeness_utility

        self._tracker.sync_latest()
        success = env.termination_manager.get_term("success").to(torch.bool)
        kappa = self._tracker.score_search_success(success)
        value = kappa if self._utility_scale is None else closeness_utility(kappa, self._utility_scale)
        return transition_value_to_rate(env, value)

class StopLoadCost(ManagerTermBase):
    """The place search's stop-support cost (the stop-support rule, mdp/contact_place_state.PLACE_STOP_TOLERANCE_RAD's
    comment; user 10-19, gpt-6-astra round 31): the task state's ``contact_place_stop_support_cost`` times the physics-
    rate mean over the control step of sum_j (sqrt(1 + x_j^2) - 1), x_j the share of a hand joint's effort limit beyond
    the rule's limit with which its mechanical stop carries the external load. A rate (weight -1): immediate feedback
    to unload a stop, where the certificate's "stop_free" only withholds the success."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        place = self._tracker.search_state
        if place is None or place.stop_support_limit is None:
            raise ValueError("The stop-support cost needs the place search's stop-support rule "
                             "(contact_place_stop_support_limit).")

    def __call__(self, env):
        self._tracker.sync_latest()
        coefficient = float(self._tracker.cfg.stop_load_cost_rate)
        return coefficient * self._tracker.search_state.take_stop_cost()

class MotorAgainstStopCost(StopLoadCost):
    """The place search's motor-opposition cost (mdp/contact_place_state.PLACE_STOP_TOLERANCE_RAD's comment; gpt-6-astra
    round 32): the task state's ``contact_place_stop_opposition_cost`` times the physics-rate mean over the control step
    of sum_j (sqrt(1 + x_j^2) - 1), x_j the share of a hand joint's effort limit beyond the stop-support limit with which
    its actuator presses the joint into its own mechanical stop (the effort the stop cancels). A rate (weight -1)."""

    def __call__(self, env):
        self._tracker.sync_latest()
        coefficient = float(self._tracker.cfg.motor_against_stop_cost_rate)
        return coefficient * self._tracker.search_state.take_opposition_cost()

def time_out_if_no_other_ending_reward(env) -> torch.Tensor:
    """One unit on a time-out transition that no other termination ends (the place search's event priority: a failure,
    then a success, then a time-out; one ending event per episode)."""
    manager = env.termination_manager
    other = torch.zeros_like(manager.dones)
    for name in manager.active_terms:
        if name != "search_time_out":
            other |= manager.get_term(name).to(torch.bool)
    return transition_value_to_rate(env, (manager.get_term("search_time_out").to(torch.bool) & ~other).to(torch.float32))

class CertificateHoldRecord(ManagerTermBase):
    """The acquisition's hold-progress record (the place search): each new best fraction of the certificate's hold
    window (0.2 s for a success) pays its increment once per episode."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        if self._tracker.certificate is None:
            raise ValueError("The hold-progress record needs a certificate window.")
        self._paid = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._paid[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env):
        self._tracker.sync_latest()
        record = self._tracker.certificate.hold_record.to(self._paid.dtype)
        increment = (record - self._paid).clamp_min(0.0)
        self._paid.copy_(torch.maximum(self._paid, record))
        return transition_value_to_rate(env, increment)


from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.mdp.rewards import (
    HAND_JOINT_LOAD_COST_WEIGHT_PER_S, TableContactCost, HandJointLoadCost, FeedforwardFightCost,
    any_termination_event_reward, termination_event_reward, hand_command_over_limit_cost)

@configclass
class PoseSearchRewardsCfg:
    table_contact_cost = RewTerm(func=TableContactCost, weight=-1.0)
    hand_joint_load_cost = RewTerm(func=HandJointLoadCost, weight=HAND_JOINT_LOAD_COST_WEIGHT_PER_S)
    hand_command_over_limit_cost = RewTerm(func=hand_command_over_limit_cost, weight=-0.15)
    failure = RewTerm(func=any_termination_event_reward, weight=-5.0,
        params={"term_names": ("hand_table_overload", "hand_object_overload", "contact_lost", "object_out_of_bounds")})
    success = RewTerm(func=termination_event_reward, weight=15.0, params={"term_name": "success"})
    search_time_out = RewTerm(func=time_out_if_no_other_ending_reward, weight=-5.0)
    feedforward_fight_cost = RewTerm(func=FeedforwardFightCost, weight=-1.0)
    certificate_hold_record = RewTerm(func=CertificateHoldRecord, weight=2.0)
    search_potential = RewTerm(func=SearchPotentialReward, weight=8.0)
    closeness_bonus = RewTerm(func=ClosenessBonus, weight=15.0)
    stop_load_cost = RewTerm(func=StopLoadCost, weight=-1.0)
    motor_against_stop_cost = RewTerm(func=MotorAgainstStopCost, weight=-1.0)
    verification_failed = RewTerm(func=termination_event_reward, weight=-5.0,
                                 params={"term_name": "verification_failed"})

__all__ = ["CertificateHoldRecord", "ClosenessBonus", "SearchPotentialReward", "time_out_if_no_other_ending_reward", "StopLoadCost", "MotorAgainstStopCost", "PoseSearchRewardsCfg"]
