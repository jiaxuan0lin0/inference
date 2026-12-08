"""Contact's live schema-1 stage and training contracts."""

from __future__ import annotations

import copy

from isaaclab.managers import RewardTermCfg

from manipulation.tasks.functional_grasping.core.checkpoint.shared_contract import (
    Built,
)
from manipulation.tasks.functional_grasping.core.task_state.certificate_window import (
    CERTIFICATE_SUCCESS,
)
from ...core.checkpoint.start_contract import settled_wrap_start

from .potential import (
    CONTACT_POTENTIAL_POSITION_SCALE_M,
    CONTACT_POTENTIAL_ROTATION_SCALE_RAD,
    POSSESSION_FOLLOWER_TIME_S,
    POTENTIAL_WEIGHTS,
)
from .reset import WRAP_START_RESET_KIND, WRAP_START_SHARE
from ...core.task_state.tracker import POSSESSION_SEMANTICS

ON_TABLE_CERTIFICATE = "possession_within_hand_table_allowance"
CONTACT_ON_TABLE_POTENTIAL_CONTRACT = {
    "kind": "gated_pose_and_possession_hold_potential",
    "pose": {"position_scale_m": CONTACT_POTENTIAL_POSITION_SCALE_M,
             "rotation_scale_rad": CONTACT_POTENTIAL_ROTATION_SCALE_RAD, "quality": "inverse_one_plus_pseudo_huber"},
    "possession_hold": {"follower_time_s": POSSESSION_FOLLOWER_TIME_S,
                        "terminal": "follower_times_current_possession"},
    "gates": "any_hand_table_detection_object_table_weight_plus_margin_lift_object_table_contact_no_failure",
    "settlement": "absolute_from_zero_kept_at_success_and_time_out_zero_at_failure",
}


def reset_randomization(params) -> dict:
    return settled_wrap_start(params, kind=WRAP_START_RESET_KIND, wrap_share=WRAP_START_SHARE)


def certificate_contract(state) -> dict:
    return {"kind": ON_TABLE_CERTIFICATE, "success": CERTIFICATE_SUCCESS,
            "window_s": float(state.certificate.window_s),
            "object": {"table_collision": True, "gravity": True, "kinematic": False}}


def build_stage_contract(runner) -> Built:
    cfg = runner.task_env.cfg
    configured = {name: None if getattr(cfg.rewards, name) is None else getattr(cfg.rewards, name).weight
                  for name in POTENTIAL_WEIGHTS}
    if configured != POTENTIAL_WEIGHTS:
        raise ValueError(f"The on-table Contact pays the potential terms {POTENTIAL_WEIGHTS}, the rewards carry {configured}.")
    weights = {name: term.weight for name, term in vars(cfg.rewards).items() if isinstance(term, RewardTermCfg)}
    value = {"recipe": {"name": "tabletop_contact_before_adjustontable",
                         "source_commit": "0a8aeea", "source_run": "C_ontable_s42",
                         "goal_gate": "S2_0p2s_hand_table_le5N_no_lift_or_final_pose_requirement"},
             "certificate": certificate_contract(cfg.actions.task_state),
             "possession": POSSESSION_SEMANTICS,
             "potential": copy.deepcopy(CONTACT_ON_TABLE_POTENTIAL_CONTRACT),
             "start": reset_randomization(cfg.events.reset_scene.params), "reward": {"weights": weights}}
    sources = {
        "certificate.window_s": "env.actions.task_state.certificate.window_s",
        "start": "env.events.reset_scene.params",
        "potential": "stages.contact_sapg.potential; stages.contact_sapg.contract.CONTACT_ON_TABLE_POTENTIAL_CONTRACT",
        **{f"reward.weights.{name}": f"env.rewards.{name}.weight" for name in weights},
    }
    return Built(value, sources)


def build_training_contract(runner) -> Built:
    return Built({"lanes": "every_environment_but_the_smoothness_lanes_is_a_ppo_training_lane",
                  "hand_command_smoothness": runner.alg.hand_command_smoothness.contract()},
                 {"lanes": "core.rl.runner", "hand_command_smoothness": "agent.hand_command_smoothness"})


__all__ = [
    "CONTACT_ON_TABLE_POTENTIAL_CONTRACT",
    "ON_TABLE_CERTIFICATE",
    "build_stage_contract",
    "build_training_contract",
    "certificate_contract",
    "reset_randomization",
]
