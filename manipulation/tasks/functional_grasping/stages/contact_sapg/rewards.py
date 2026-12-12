from __future__ import annotations

from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.mdp.reference_contact import ReferenceContactGuidance
from manipulation.tasks.functional_grasping.core.constants import DECIMATION, DISCOUNT, PHYSICS_FREQUENCY_HZ
from manipulation.tasks.functional_grasping.core.mdp.balanced_failure import BalancedFailureTail, early_failure_rate

from manipulation.tasks.functional_grasping.core.mdp.potential import (
    settle_progress_credit,
)
from manipulation.tasks.functional_grasping.core.mdp.rewards import (
    HAND_JOINT_LOAD_COST_WEIGHT_PER_S,
    FeedforwardFightCost,
    HandJointLoadCost,
    TableContactCost,
    any_termination_event_reward,
    hand_command_over_limit_cost,
    termination_event_reward,
    transition_value_to_rate,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from manipulation.tasks.functional_grasping.stages.contact_sapg.potential import (
    POTENTIAL_COLUMNS,
)


class _ContactPotentialReward(ManagerTermBase):
    """One component of the table-top Contact potential, settled once per policy transition by the tracker's shared
    credit: ``gamma P' - P`` from ``P = 0`` at the reset, the terminal potential at a success and at a time-out (v27),
    and zero at any failure. ``params["component"]`` names the component (a key of ``POTENTIAL_COLUMNS``)."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        if self._tracker.contact_potential_credit is None:
            raise ValueError("The Contact potential needs the table-top acquisition (contact_acquisition_enabled, "
                             "not the place search).")
        self._column = POTENTIAL_COLUMNS.index(self.COMPONENT)

    def __call__(self, env):
        self._tracker.sync_latest()
        increment = settle_progress_credit(env, self._tracker.contact_potential_credit)[:, self._column]
        return transition_value_to_rate(env, increment)


class PosePotentialReward(_ContactPotentialReward):
    COMPONENT = "pose_potential"


class PossessionHoldPotentialReward(_ContactPotentialReward):
    COMPONENT = "possession_hold_potential"


@configclass
class ContactRewardsCfg:
    table_contact_cost = RewTerm(func=TableContactCost, weight=-1.0)
    hand_joint_load_cost = RewTerm(func=HandJointLoadCost, weight=HAND_JOINT_LOAD_COST_WEIGHT_PER_S)
    hand_command_over_limit_cost = RewTerm(func=hand_command_over_limit_cost, weight=-0.15)
    overload = RewTerm(func=any_termination_event_reward, weight=-5.0,
                       params={"term_names": ("hand_table_overload", "hand_object_overload")})
    success = RewTerm(func=termination_event_reward, weight=30.0, params={"term_name": "success"})
    time_out = RewTerm(func=termination_event_reward, weight=-5.0, params={"term_name": "time_out"})
    feedforward_fight_cost = RewTerm(func=FeedforwardFightCost, weight=-1.0)
    object_out_of_bounds = RewTerm(func=termination_event_reward, weight=-5.0,
                                  params={"term_name": "object_out_of_bounds"})
    pose_potential = RewTerm(func=PosePotentialReward, weight=4.0)
    possession_hold_potential = RewTerm(func=PossessionHoldPotentialReward, weight=2.0)
    # Reference-contact guidance over the whole Contact episode (user 11-06 "如果400步还不行你试着加上"), now together with
    # the balanced failure settlement below (user 11-06 "可以试一下"): A = 2 Q, l the final palm position tolerance
    # (core/mdp/reference_contact.py).
    reference_contact_auxiliary = RewTerm(func=ReferenceContactGuidance, weight=1.0, params={"scope": "episode"})
    # Balanced failure settlement (pilot, user 11-06 "调整下奖励让他和超时大致处于一致水平"; core/mdp/balanced_failure.py):
    # last, after every *_cost term; update_steps = the PPO rollout length.
    balanced_failure_tail = RewTerm(func=BalancedFailureTail, weight=1.0,
                                    params={"update_steps": 16, "initial_g": 0.0, "initial_cost_rate": 1.6,
                                            "delta": early_failure_rate(DISCOUNT, DECIMATION / PHYSICS_FREQUENCY_HZ)})

