"""Ordered AdjustOnTable reward records, the best-so-far progress terms (best_progress.py), the ladder's milestone and the
endings."""

from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg as RewTerm
from manipulation.tensor_rows import fill_rows, row_index
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.mdp.balanced_failure import BalancedFailureTail, early_failure_rate
from manipulation.tasks.functional_grasping.core.newton.solver_health import (SOLVER_FAULT_REWARD,
                                                                              zero_reward_on_solver_fault)
from manipulation.tasks.functional_grasping.core.constants import (DECIMATION, DISCOUNT, PHYSICS_FREQUENCY_HZ,
                                                                    TABLE_FORCE_EXCESS_COST_RATE)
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
    HandJointLoadCost,
    FeedforwardFightCost,
    hand_command_over_limit_cost,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


# AdjustOnTable's weight of HandJointLoadCost [1/s] (the user 12-02: "0.22改成0.01吧"; the other stages keep
# core/mdp/rewards.HAND_JOINT_LOAD_COST_WEIGHT_PER_S, -0.22). The cost charges every hand joint's (tau / tau_limit)^2,
# the load of holding the object included, against the user's rule that the support force is never penalized; the
# lift-gap analysis of T5_nt (logs/analysis/t5nt_lift_gap_20261202) found the losses after B10 mostly contact losses:
# reference S2 lost in 78 % of the failed C0 windows and 33-40 % of the broken B10 holds, and 38 % of the scripted
# straight lifts from B10 slipping out of the hand.
ADJUSTONTABLE_HAND_JOINT_LOAD_COST_WEIGHT_PER_S = -0.01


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
    table row 0.5, the final hold 50 / 15), every lift row (11 ... 11.8) 1, row 12 100 / 15 - each spread over its
    row's hold steps best-so-far (LadderState.pay_holds; row 12's since 11-27, 100 / 12 per new hold step, every paid
    row's since 12-07: a table row 7.5 / 12, the final hold 50 / 12, a lift row 15 / 12 per new hold step, the
    confirmation the rest; a lift row's steps its cumulative count of qualifying intervals since 12-11) - the rows' own
    counts and their confirmations, not the rows a start passed
    unpaid, a restore's donor rows, B0 implied by a deeper B row nor A0 held from the start), as the rate the reward
    manager multiplies by the control step - with the weight 15 a table row pays 7.5 (a weight times 1 / dt would pay 7.5 / 60; Codex round 1). A failure step pays none, a time-out step pays what it confirmed (and takes the
    time-out cost). Paid rows stay paid on every ending (a clawback would put the whole climb at risk on every attempt;
    the failure keeps its own price: -5 and the balanced tail). The event happens whatever this term's weight (it is
    no reward state)."""
    ladder = get_task_state(env).ladder
    if ladder.last_step != int(env.common_step_counter):
        # The event belongs to the termination phase: it binds the new row before any reward reads it.
        raise RuntimeError("ladder_milestone reads the ladder's event of this step, formed by the success termination.")
    return transition_value_to_rate(env, ladder.step_payment)


def table_success_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The table adjustment's bonus (experiment, the user 12-13: "桌面调整成功的，可以有一笔比较大的"): 1 on the step the ladder
    confirms and pays the final-hold row B10 - the confirmed rows cross it upward at this boundary (LadderState.h and
    step_h_delta), it is paid (paid_mask) and the boundary paid a row for the first time (step_fresh_paid; a start or
    a restore beyond B10 never crosses it, a failure step pays no row) - as the rate the reward manager multiplies by
    the control step: the weight is the bonus. Stateless (the ladder's own event), batched, no host synchronisation."""
    ladder = get_task_state(env).ladder
    row = ladder.layout.final_hold_row
    paid = ((ladder.paid_mask >> (row - 1)) & 1) > 0
    event = paid & (ladder.step_fresh_paid > 0) & (ladder.h >= row) & (ladder.h - ladder.step_h_delta < row)
    return transition_value_to_rate(env, event.to(torch.float32))


def table_force_excess_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The table force cost (the user 12-01; table_force_cost.py): the control step's mean over its physics ticks of the
    measured table force's excess above the cap at the most-pressing watched body (the hand and the arm / bracket
    bodies) [N], as a rate (weight -TABLE_FORCE_EXCESS_COST_RATE per N s)."""
    tracker = get_task_state(env)
    tracker.sync_latest()
    return tracker.table_force_excess.step_excess


def lift_return_drop_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The return / drop charge of the control step (lift.py; the user 12-07): 1 per charged RETURN (the lifted object
    back on the table for 50 ms) and 1 per DROP (the lifted object off the table without robot contact for 50 ms, once
    per lift), in either phase, as the rate the reward manager multiplies by the control step (weight -1: 1 money per
    event)."""
    tracker = get_task_state(env)
    tracker.sync_latest()
    return transition_value_to_rate(env, tracker.lift.step_charge)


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
# failure settlement, the claw-back itself (the last term before the solver fault's zeroing) and that zeroing.
FALL_CLAWBACK_TERM = "fall_clawback"
FALL_CLAWBACK_PRICES = ("time_out", "overload", "object_out_of_bounds")
FALL_CLAWBACK_UNCOUNTED = FALL_CLAWBACK_PRICES + ("balanced_failure_tail", FALL_CLAWBACK_TERM, SOLVER_FAULT_REWARD)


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
    time-out alone or a success never claws back. S is also the critic's signed balance
    (tracker.fall_clawback_balance, the fall_clawback_context group). The last reward term before the solver fault's
    zeroing (it reads the earlier terms' values of this step), weight 1, returns the step's value / dt. In an arm
    without the claw-back it returns 0 and keeps nothing. Batched over the environments, no host synchronisation."""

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
        if [name for name in names if name != SOLVER_FAULT_REWARD][-1] != FALL_CLAWBACK_TERM:
            raise ValueError("fall_clawback must be the last reward term (before the solver fault's zeroing): it reads "
                             "every earlier term of the step.")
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



# The waiting cost rate [1/s] the clip map removed from the balanced failure's c_hat (user 12-11, option C).
CLIP_MAP_WAITING_COST_OFFSET = 0.111

@configclass
class AdjustOnTableRewardsCfg:
    thumb_contact_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=0.05, params={'milestone': 'thumb'})
    finger_contact_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=0.05, params={'milestone': 'other_fingers'})
    grasp_confirmation_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=0.4, params={'milestone': 'grasp_confirmation'})
    success_hold_record: RewTerm | None = RewTerm(func=ContactRecordReward, weight=2.0, params={'milestone': 'success_hold'})
    table_contact_cost: RewTerm | None = RewTerm(func=TableContactCost, weight=-1.0)
    table_force_excess_cost: RewTerm | None = RewTerm(func=table_force_excess_cost, weight=-TABLE_FORCE_EXCESS_COST_RATE)
    hand_joint_load_cost: RewTerm | None = RewTerm(func=HandJointLoadCost,
                                                   weight=ADJUSTONTABLE_HAND_JOINT_LOAD_COST_WEIGHT_PER_S)
    hand_command_over_limit_cost: RewTerm | None = RewTerm(func=hand_command_over_limit_cost, weight=-0.15)
    overload: RewTerm | None = RewTerm(func=any_termination_event_reward, weight=-5.0, params={'term_names': ('hand_table_overload', 'hand_object_overload')})
    # The per-body hand/object soft cost (object_safety.py; the user 11-27).
    hand_object_force_cost: RewTerm = RewTerm(func=HandObjectForceCost, weight=-1.0)
    # The return / drop charge (lift.py; the user 12-07): 1 per RETURN after a lift and 1 per DROP, both phases.
    lift_return_drop_cost: RewTerm = RewTerm(func=lift_return_drop_cost, weight=-1.0)
    # The ladder's milestone: 15 per payment unit (every confirmed row its flat units; ladder.py).
    ladder_milestone: RewTerm = RewTerm(func=ladder_milestone, weight=LADDER_MILESTONE_WEIGHT)
    time_out: RewTerm | None = RewTerm(func=termination_event_reward, weight=-5.0, params={'term_name': 'time_out'})
    # The success bonus (experiment, the user 12-13: "比如说我有一个成功了，我直接给1000"; SimToolReal pays its goal 1000
    # beside per-step shaping): once, on the step of the final success, which ends the episode. Weight 0 pays nothing.
    success_bonus: RewTerm = RewTerm(func=termination_event_reward, weight=0.0, params={'term_name': 'success'})
    # The table adjustment's bonus (experiment, the user 12-13): once, on the step B10 is first paid. Weight 0 pays nothing.
    table_success_bonus: RewTerm = RewTerm(func=table_success_bonus, weight=0.0)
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
    # The approach excess beyond 90 deg, a two-way level at 20 / rad like the contact hold (the user 12-02).
    approach_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "approach_progress"})
    # The reference hand's live depth below the table top, a two-way level at 80 / m, open off the table (the user 12-03).
    depth_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "depth_progress"})
    contact_hold_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0,
                                             params={"term": "contact_hold_progress"})
    # Until 12-02 also the reachability guidance (the seated depth, the reachability duration and the switch hold),
    # removed with the depth rows and the switch by the user.
    # The lift (the user 11-30, experiment 2's height guidance normalised; best_progress.py): the best-so-far height
    # error |z - T| / dH at 15 per full rise from B10's confirmation through rows 11 .. 12 (cleared by a 2.5 cm regress;
    # until 12-11 also by a put-back with any regress). No table-return cost (the user 11-30: "主流工作都没有这一项"). Until 12-02 also the first C's
    # certificate (7.5 once), removed with C by the user.
    height_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "height_progress"})
    kept_progress: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "kept_progress"})
    # The table region level (the user 11-30; best_progress.TABLE_REGION_RATE at the region's centre): the object kept
    # in the table's working region during the table phase.
    table_region_level: RewTerm = RewTerm(func=BestProgressReward, weight=1.0, params={"term": "table_region_level"})
    # Until 11-28 also the table unloading's best-so-far term and the after-C load record (weight 3), removed by the
    # user (LIFT_SUPPORT.md: both paid for leaving the table entirely).
    # The balanced failure settlement (core/mdp/balanced_failure.py) instead of arm D's fixed 2/s tail (user 11-06:
    # "adjustontable也可以带上平衡版奖励，然后之前那个提前失败结束扣的那项应该就没了吧"); last, after every *_cost term.
    # delta: the break-even waiting rate 5 (1 - gamma) / (dt gamma) less the 0.111/s of waiting cost the clip map removed
    # (user 12-11, option C: 0.49/s at gamma 0.998, break-even 0.6012/s; user 12-15: the threshold follows gamma - 2.92/s
    # at 0.99, above the waiting rate of about 0.5/s, so the surcharge stayed 0; 12-16 gamma 0.998 again: 0.4902/s).
    balanced_failure_tail: RewTerm = RewTerm(func=BalancedFailureTail, weight=1.0,
                                            params={"update_steps": 16, "initial_g": 0.0, "initial_cost_rate": 1.6,
                                                    "delta": early_failure_rate(DISCOUNT, DECIMATION / PHYSICS_FREQUENCY_HZ)
                                                    - CLIP_MAP_WAITING_COST_OFFSET})
    # Arm B's claw-back (FallClawback; 0 in the other arms): the last term before the solver fault's zeroing.
    fall_clawback: RewTerm = RewTerm(func=FallClawback, weight=1.0)
    # The solver-faulted environments' rewards of the step zeroed (core/newton/solver_health.py): after every other
    # term, before the reward manager sums the step and the episode.
    zero_reward_on_solver_fault: RewTerm = RewTerm(func=zero_reward_on_solver_fault, weight=1.0)
