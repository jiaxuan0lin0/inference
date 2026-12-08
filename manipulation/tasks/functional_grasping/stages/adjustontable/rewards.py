"""Ordered AdjustOnTable reward records, the best-so-far progress terms (best_progress.py), the ladder's milestone and the
endings."""

from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg as RewTerm
from manipulation.tensor_rows import fill_rows, row_index
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.mdp.balanced_failure import BalancedFailureTail
from manipulation.tasks.functional_grasping.core.constants import TABLE_FORCE_EXCESS_COST_RATE
from manipulation.tasks.functional_grasping.stages.adjustontable.best_progress import BestProgressReward
from manipulation.tasks.functional_grasping.stages.adjustontable.ladder import ROW_PAYMENT
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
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
        ids = row_index(env_ids)
        fill_rows(self._previous_best, ids, 0.0)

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
        # A failure step pays no increment (the out-of-bounds drop, an overload: the user 11-30; Codex round 4 on the
        # sibling line, #2); the record still advances.
        increment = torch.where(tracker.ladder.step_failed, torch.zeros_like(increment), increment)
        self._previous_best.copy_(current_best)
        return transition_value_to_rate(env, increment)


# The ladder's milestone (plan B, user 11-25: "如果只给一次里程碑奖励那就得是15"; plan C: every paid row; layout R, the
# user 11-29: every confirmed row its flat units - a table row 7.5, the final hold 50, every lift row 15 -, row 12 100
# spread): 15 per payment unit (ladder_milestone's weight; ladder.ROW_PAYMENT, the contract's value).
LADDER_MILESTONE_WEIGHT = ROW_PAYMENT


def ladder_milestone(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The payment units u of this control boundary (task_state.ladder_step's event, formed in the success termination;
    ladder.LadderState.step_payment: a hold-row completion pays the units of every row it confirms (LadderRow.units: a
    table row 0.5, the final hold 50 / 15), every lift row (11 ... 11.8) 1, row 12 100 / 15 in all spread over its hold
    window best-so-far
    (LadderState.pay_strict_hold, the user 11-27: 100 / 12 per new hold step) - the confirmations by the rows' own counts or windows, not the rows a start
    passed unpaid nor a restore's donor rows), as the rate the reward manager multiplies by the control step - with
    the weight 15 a table row pays 7.5 (a weight times 1 / dt would pay 7.5 / 60; Codex round 1). A failure step pays none, a time-out step pays what it confirmed (and takes the
    time-out cost). Paid rows stay paid on every ending (a clawback would put the whole climb at risk on every attempt;
    the failure keeps its own price: -5 and the balanced tail). The event happens whatever this term's weight (it is
    no reward state)."""
    ladder = get_task_state(env).ladder
    if ladder.last_step != int(env.common_step_counter):
        # The event belongs to the termination phase: it binds the new row before any reward reads it.
        raise RuntimeError("ladder_milestone reads the ladder's event of this step, formed by the success termination.")
    return transition_value_to_rate(env, ladder.step_payment)


def table_force_excess_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The table force cost (the user 12-01; table_force_cost.py): the control step's mean over its physics ticks of the
    measured table force's excess above the cap at the most-pressing watched body (the hand and the arm / bracket
    bodies) [N], as a rate (weight -TABLE_FORCE_EXCESS_COST_RATE per N s)."""
    tracker = get_task_state(env)
    tracker.sync_latest()
    return tracker.table_force_excess.step_excess


class HandObjectForceCost(ManagerTermBase):
    """The hand/object soft cost of the control step (object_safety.py: per physics tick min(0.05 / s per N above 25 N
    summed over the hand bodies, 3 / s) x dt, accumulated in the safety), as a rate (weight -1)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_cost = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        fill_rows(self._previous_cost, row_index(env_ids), 0.0)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        cost = tracker.safety.cumulative_object_force_cost
        step = torch.clamp_min(cost - self._previous_cost, 0.0)
        self._previous_cost.copy_(cost)
        return transition_value_to_rate(env, step)


# The fall claw-back (arm B; best_progress.ARMS "fall_clawback"): the endings' own price terms (the claw-back's fixed
# price replaces their sum on a claw-back ending), and the terms whose rewards S does not count - those prices, the
# failure settlement and the claw-back itself (the last term).
FALL_CLAWBACK_TERM = "fall_clawback"
FALL_CLAWBACK_PRICES = ("time_out", "overload", "object_out_of_bounds")
FALL_CLAWBACK_UNCOUNTED = FALL_CLAWBACK_PRICES + ("balanced_failure_tail", FALL_CLAWBACK_TERM)


class FallClawback(ManagerTermBase):
    """Arm B's claw-back (the user 11-30: "掉到地面下，然后直接给所有奖励清空倒扣", "总之出界总的得是负的让他知道这个动作是不好的";
    B3's failure refund, 2a03b80b core/mdp/potential.py; agreed with Codex, logs/analysis/fall_clawback_20261130).
    Per environment the balance S: the weighted reward of every COUNTED term (every term but FALL_CLAWBACK_UNCOUNTED:
    the rows, every best-so-far term with the lift level, the contact records and the *_cost terms, net) since the
    episode's start or its continuation-pool restore, this step's included. On a claw-back ending (ARMS
    "fall_clawback_endings": the out-of-bounds ending and both overloads, in every phase) the term takes back
    max(S, 0) - a fall never adds money when the costs dominate - and sets the step's fixed charge to the arm's
    ``fall_price`` whatever ending prices fired (FALL_CLAWBACK_PRICES: an out-of-bounds ending on the time limit's step,
    or with an overload, pays one price): the episode nets min(S, 0) - fall_price (+ the balanced tail, <= 0). A
    time-out alone, a success or a put-back never claws back. S is also the critic's signed balance
    (tracker.fall_clawback_balance, the fall_clawback_context group). The last reward term (it reads the earlier terms'
    values of this step), weight 1, returns the step's value / dt. In an arm without the claw-back it returns 0 and keeps
    nothing. Batched over the environments, no host synchronisation."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        from manipulation.tasks.functional_grasping.stages.adjustontable.best_progress import ARMS

        if float(cfg.weight) != 1.0:
            raise ValueError("fall_clawback must have weight 1 (the term returns the step's value / dt).")
        self._tracker = get_task_state(env)
        arm = ARMS[self._tracker.cfg.shaping_arm]
        self.active = bool(arm["fall_clawback"])
        self.price = float(arm.get("fall_price", 0.0))
        self.ending_names = tuple(arm.get("fall_clawback_endings", ()))
        self.dt = float(env.step_dt)
        self.earned = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._fixed_zeros = torch.zeros_like(self.earned)
        self._fixed_counted = None
        self._fixed_prices = None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        fill_rows(self.earned, row_index(env_ids), 0.0)

    def _bind(self, env: ManagerBasedRLEnv) -> None:
        names = list(env.reward_manager.active_terms)
        if names[-1] != FALL_CLAWBACK_TERM:
            raise ValueError("fall_clawback must be the last reward term: it reads every earlier term of the step.")
        device = self.earned.device
        # Device indices: a Python list index uploads (and synchronises) at every step.
        self._fixed_counted = torch.tensor([i for i, name in enumerate(names) if name not in FALL_CLAWBACK_UNCOUNTED],
                                           dtype=torch.long, device=device)
        self._fixed_prices = torch.tensor([i for i, name in enumerate(names) if name in FALL_CLAWBACK_PRICES],
                                          dtype=torch.long, device=device)
        endings = env.termination_manager.active_terms
        missing = [name for name in self.ending_names if name not in endings]
        if missing or not self.ending_names:
            raise ValueError(f"The claw-back endings {self.ending_names} must be active terminations; missing {missing}.")
        if any(env.termination_manager.get_term_cfg(name).time_out for name in self.ending_names):
            raise ValueError("A time-out never claws back.")

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        if not self.active:
            return self._fixed_zeros
        if self._fixed_counted is None:
            self._bind(env)
        step = env.reward_manager._step_reward
        self.earned += step.index_select(1, self._fixed_counted).sum(-1) * self.dt
        self._tracker.fall_clawback_balance.copy_(self.earned)
        terminations = env.termination_manager
        ending = torch.zeros_like(terminations.dones)
        for name in self.ending_names:
            ending |= terminations.get_term(name)
        # The ending prices already charged this step (>= 0), topped up (or refunded) to the one fixed price.
        charged = -step.index_select(1, self._fixed_prices).sum(-1) * self.dt
        charge = torch.where(ending, self.earned.clamp_min(0.0) + self.price - charged, self._fixed_zeros)
        return -charge / self.dt


@configclass
class AdjustOnTableRewardsCfg:
    thumb_contact_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=0.05, params={'milestone': 'thumb'})
    finger_contact_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=0.05, params={'milestone': 'other_fingers'})
    grasp_confirmation_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=0.4, params={'milestone': 'grasp_confirmation'})
    success_hold_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=2.0, params={'milestone': 'success_hold'})
    table_contact_cost: RewTerm | None = RewTerm(func=TableContactCost, weight=-1.0)
    table_force_excess_cost: RewTerm | None = RewTerm(func=table_force_excess_cost, weight=-TABLE_FORCE_EXCESS_COST_RATE)
    hand_joint_load_cost: RewTerm | None = RewTerm(func=HandJointLoadCost, weight=HAND_JOINT_LOAD_COST_WEIGHT_PER_S)
    hand_command_over_limit_cost: RewTerm | None = RewTerm(func=hand_command_over_limit_cost, weight=-0.15)
    overload: RewTerm | None = RewTerm(func=any_termination_event_reward, weight=-5.0, params={'term_names': ('hand_table_overload', 'hand_object_overload')})
    # The per-body hand/object soft cost (object_safety.py; the user 11-27).
    hand_object_force_cost: RewTerm = RewTerm(func=HandObjectForceCost, weight=-1.0)
    # The ladder's milestone: 15 per payment unit (every confirmed row its flat units; ladder.py).
    ladder_milestone: RewTerm = RewTerm(func=ladder_milestone, weight=LADDER_MILESTONE_WEIGHT)
    time_out: RewTerm | None = RewTerm(func=termination_event_reward, weight=-5.0, params={'term_name': 'time_out'})
    grasp_stability_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=1.0, params={'milestone': 'grasp_stable'})
    feedforward_fight_cost: RewTerm | None = RewTerm(func=FeedforwardFightCost, weight=-1.0)
    object_out_of_bounds: RewTerm = RewTerm(func=termination_event_reward, weight=-5.0,
                                         params={"term_name": "object_out_of_bounds"})
    # The best-so-far progress (best_progress.py; the user 11-27, in place of every potential): per raw quantity its
    # episode best, linear new-best payments, no refund, no claw-back, no terminal settlement; each term the sum of its
    # quantities' payments at weight 1 (the quantities carry their rates).
    palm_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "palm_progress"})
    # The object-directed reach (the user 11-29; object_reach.py; layout T's arm pays nothing here since 11-30).
    object_reach_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0,
                                             params={"term": "object_reach_progress"})
    reference_recall_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0,
                                                 params={"term": "reference_recall_progress"})
    finger_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "finger_progress"})
    seated_depth_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0,
                                             params={"term": "seated_depth_progress"})
    approach_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "approach_progress"})
    contact_hold_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0,
                                             params={"term": "contact_hold_progress"})
    # The reachability duration (the user 11-30): the run of intervals with D_s <= 0 and the object supported, on the
    # table, before 8.1 is confirmed.
    reach_duration_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0,
                                               params={"term": "reach_duration_progress"})
    # The reference hold duration (the user 11-29): the run of intervals that qualify row 8.1, before it is confirmed.
    reference_hold_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0,
                                               params={"term": "reference_hold_progress"})
    # The lift (the user 11-30, experiment 2's height guidance normalised; best_progress.py): the best-so-far height
    # error |z - T| / dH at 15 per full rise from C through rows 11 .. 12 (cleared by a 2.5 cm regress or a put-back),
    # and the first C's certificate (7.5 once). No table-return cost (the user 11-30: "主流工作都没有这一项").
    height_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "height_progress"})
    lift_certificate: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "lift_certificate"})
    kept_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "kept_progress"})
    # The table region level (the user 11-30; best_progress.TABLE_REGION_RATE at the region's centre): the object kept
    # in the table's working region during the table phase.
    table_region_level: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "table_region_level"})
    # Until 11-28 also the table unloading's best-so-far term and the after-C load record (weight 3), removed by the
    # user (LIFT_SUPPORT.md: both paid for leaving the table entirely).
    # The balanced failure settlement (core/mdp/balanced_failure.py) instead of arm D's fixed 2/s tail (user 11-06:
    # "adjustontable也可以带上平衡版奖励，然后之前那个提前失败结束扣的那项应该就没了吧"); last, after every *_cost term.
    balanced_failure_tail: RewTerm = RewTerm(func=BalancedFailureTail, weight=1.0,
                                            params={"update_steps": 16, "initial_g": 0.0, "initial_cost_rate": 1.6})
    # Arm B's claw-back (FallClawback; 0 in the other arms): the last term.
    fall_clawback: RewTerm = RewTerm(func=FallClawback, weight=1.0)
