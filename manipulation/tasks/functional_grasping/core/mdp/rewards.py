"""Shared mdp rewards."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg
import torch
from collections.abc import Sequence
from isaaclab.managers import ManagerTermBase
from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    joint_effort_limits,
)
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    select_joints,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    pseudo_huber_cost,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)


# The weight of HandJointLoadCost, a cost rate [1/s]: 0.011 per 20 Hz control step (x 20 steps/s) until the 60 Hz line
# (2026-11-15).
HAND_JOINT_LOAD_COST_WEIGHT_PER_S = -0.22


def transition_value_to_rate(
    env: ManagerBasedRLEnv, value: torch.Tensor
) -> torch.Tensor:
    """A once-per-transition value (an event, a settled potential, a record or a cost integral increment) as the rate
    the reward manager multiplies by the control step: it pays the value itself at any control rate."""
    return value / env.step_dt


def termination_event_reward(env: ManagerBasedRLEnv, term_name: str) -> torch.Tensor:
    event = env.termination_manager.get_term(term_name)
    return transition_value_to_rate(env, event.to(dtype=torch.float32))


def any_termination_event_reward(
    env: ManagerBasedRLEnv, term_names: tuple[str, ...]
) -> torch.Tensor:
    if not term_names:
        raise ValueError("At least one termination term name is required.")
    events = torch.stack(
        [env.termination_manager.get_term(name).to(torch.bool) for name in term_names],
        dim=1,
    ).any(dim=1)
    return transition_value_to_rate(env, events.to(dtype=torch.float32))


class TableContactCost(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_cost = torch.zeros(
            env.num_envs, dtype=torch.float32, device=env.device
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = row_index(env_ids)
        fill_rows(self._previous_cost, ids, 0.0)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        tracker.sync_latest()
        cumulative_cost = tracker.safety.cumulative_table_cost
        if cumulative_cost.shape != self._previous_cost.shape:
            raise ValueError(
                "Cumulative table cost shape does not match the reward state."
            )
        transition_cost = torch.clamp_min(cumulative_cost - self._previous_cost, 0.0)
        self._previous_cost.copy_(cumulative_cost)
        return transition_value_to_rate(env, transition_cost)


class HandJointLoadCost(ManagerTermBase):
    """The squared effort-limit share of every hand joint's projected joint force, summed over the joints and sampled at
    the end of the control step, as a cost rate per second (the reward manager integrates it over the step). A rate
    since the 60 Hz line (2026-11-15): the term returned it per transition before, so the stages' weight -0.011 per 20 Hz
    step is -0.22 per second now, the same physical cost at any control rate."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._hand = env.action_manager.get_term("hand")
        scale = select_joints(
            joint_effort_limits(self._hand._asset), self._hand, "_joint_ids"
        )
        if not bool(torch.isfinite(scale).all()) or bool((scale <= 0.0).any()):
            raise ValueError(
                "HandJointLoadCost needs a finite positive actuator effort limit for every hand joint."
            )
        self._fixed_scale = scale

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        forces = self._hand._asset.root_view.get_dof_projected_joint_forces()
        if not isinstance(forces, torch.Tensor):
            import warp as wp

            forces = (
                wp.to_torch(forces)
                if isinstance(forces, wp.array)
                else torch.as_tensor(forces)
            )
        forces = forces.reshape(self._fixed_scale.shape[0], -1).to(self._fixed_scale)
        load = select_joints(forces, self._hand, "_joint_ids") / self._fixed_scale
        return torch.square(load).sum(dim=-1)


class FeedforwardFightCost(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._cost = float(env.cfg.actions.task_state.feedforward_fight_cost_rate)
        if cfg.weight != -1.0:
            raise ValueError(
                "hand_feedforward_fight keeps weight -1: its per-second coefficient is env.actions.task_state.feedforward_fight_cost_rate (recorded in the contract)."
            )

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tracker = get_task_state(env)
        meter = tracker.hand_feedforward_fight_meter
        if meter is None:
            return torch.zeros(env.num_envs, device=env.device)
        tracker.sync_latest()
        tracker.sample_hand_feedforward_fight()
        return self._cost * meter.step_cost


def hand_command_over_limit_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    from manipulation.tasks.functional_grasping.core.task_state.tracker import (
        get_task_state,
    )

    tracker = get_task_state(env)
    meter = tracker.hand_over_limit_meter
    if meter is None:
        raise RuntimeError(
            "hand_command_over_limit_cost is a Contact and Grasp reward: only those stages meter the hand over-limit."
        )
    tracker.sync_latest()
    return meter.step_cost


__all__ = [
    "FeedforwardFightCost",
    "HAND_JOINT_LOAD_COST_WEIGHT_PER_S",
    "HandJointLoadCost",
    "TableContactCost",
    "any_termination_event_reward",
    "hand_command_over_limit_cost",
    "termination_event_reward",
    "transition_value_to_rate",
]
