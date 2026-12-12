"""Live Grasp environment, training and observation-encoding contracts."""

from __future__ import annotations
import copy
import math
from dataclasses import asdict
from isaaclab.managers import RewardTermCfg
from manipulation.tasks.functional_grasping.core.constants import DISCOUNT
from manipulation.tasks.functional_grasping.core.checkpoint.shared_contract import (
    Built,
    random_open_hand_start,
    shared_goal_input_encodings,
    hand_feedforward_contract,
)
from .potential import POSTLIFT_POTENTIAL_SCALES, validated_endpoint_margin_rate
from .observations import ReferenceProgressObservation
from .task_state import FINAL_CERTIFICATE_HOLD_S, SUCCESS_HOLD_S


OBJECT_TABLE_CLEARANCE_CONFIGURATION = {
    "prelift_clearance_m": 0.02,
    "post_lift_clearance_m": 0.01,
    "object_table_contact_force_n": 0.1,
    "object_table_contact_sensor_name": "table_object_contact",
    "cube_half_extents_m": (0.03, 0.03, 0.03),
    "table_surface_height_m": 0.0,
    "prelift_hold_s": 0.05,
    "post_lift_clearance_cost_rate": 1.0,
    "post_lift_object_table_contact_cost_rate": 1.0,
}
PRELIFT_REWARD_WEIGHTS = {
    "prelift_height_record": 1.0,
    "prelift_hold_record": 1.0,
    "prelift_completion": 2.0,
}
SUCCESS_WEIGHT_NAMES = ("success", "success_margin_bonus")
# The complete batches count the stochastic original-start episodes; promotion has no training-success floor.
PROMOTION_RULE = "per_target_stochastic_complete_batches_forward_only_success_ema_endpoint_margin"
# Every environment but the smoothness lanes (core/rl/smoothness_lanes.py) is a PPO training lane: the promotion
# batches and the stage-8 hand calibration read the training lanes' stochastic original-start episodes; the hand
# mean high-pass replays the smoothness lanes only.
COURSE_EVIDENCE = {
    "lanes": "every_environment_but_the_smoothness_lanes_is_a_ppo_training_lane",
    "promotion": "stochastic_original_start_episodes_outcome_ready_not_continuation_restores",
    "stage8_hand_calibration": "success_holds_of_the_promotion_episodes_256_certificates",
}
REFERENCE_ANCHOR = "reset_pose_no_prelift_refreeze"
REWARD_CONTRACT = {
    "kind": "absolute_log_potential_graded_success",
    "potential": "clip_ln_scale_over_max_error_eps_over_ln_scale_over_eps",
    "scales": {
        "position_m": [0.2, 0.01],
        "rotation_rad": [3.141592653589793, 0.17453292519943295],
        "hand_rms_rad": [1.0, 0.1],
        "hand_max_rad": [2.0, 0.2],
    },
    "combination": "4_mean_position_rotation_plus_4_mean_hand_rms_max",
    "gate": "prelift_airborne_table_clear_without_contact",
    "terminal": "kept_at_success_and_time_out_zero_at_failures",
    "success": "7p5_plus_7p5_min_next_tick_margin_hand_by_frozen_reference_valid",
}
POST_CERTIFICATION_TABLE_CONTACT_RULE = {
    "kind": "post_lift_table_contact_terminal",
    "boundary": "prelift_latched",
    "trigger": "object_or_hand_table_contact",
    "grace": "none",
    "terminal": "drop_latched",
}
POST_CERTIFICATION_TABLE_CONTACT_THRESHOLDS = (
    "object_table_contact_force_n",
    "hand_table_allowance_n",
)
NEXT_TICK_BONUS_KIND = "legal_success_endpoint_meets_frozen_next_tick"
REWARD_CONTRACT["scales"] = {
    name: list(value) for name, value in POSTLIFT_POTENTIAL_SCALES.items()
}


def _positive_weight(name, weight) -> float:
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight <= 0
    ):
        raise ValueError(f"Post-lift requires a positive finite {name} reward weight")
    return float(weight)


def success_weights(rewards) -> dict:
    """The configured success and success-margin reward weights (a term set to None has none)."""
    return {
        name: _positive_weight(
            name,
            None if getattr(rewards, name) is None else getattr(rewards, name).weight,
        )
        for name in SUCCESS_WEIGHT_NAMES
    }


def validate_prelift_reward_configuration(task_env) -> None:
    """Certify the 1+1+2 prelift budget and the functions that earn it."""
    from .rewards import PreliftHeightRecord, PreliftHoldRecord, PreliftCompletion

    functions = dict(
        zip(
            PRELIFT_REWARD_WEIGHTS,
            (PreliftHeightRecord, PreliftHoldRecord, PreliftCompletion),
        )
    )
    for name, weight in PRELIFT_REWARD_WEIGHTS.items():
        term = getattr(task_env.cfg.rewards, name)
        if term is None or term.weight != weight:
            raise ValueError(f"Grasp requires {name} reward weight={weight}")
        if term.func is not functions[name] and not isinstance(
            term.func, functions[name]
        ):
            raise ValueError(f"Grasp requires the {name} reward function")
    if (
        sum(
            getattr(task_env.cfg.rewards, name).weight
            for name in PRELIFT_REWARD_WEIGHTS
        )
        != 4.0
    ):
        raise ValueError("Grasp requires the total prelift reward budget=4")


def validate_object_table_clearance_configuration(state) -> None:
    """Bind the physical acceptance rule to the current schema-1 contract."""
    for name, expected in OBJECT_TABLE_CLEARANCE_CONFIGURATION.items():
        actual = getattr(state, name)
        if actual != expected or (
            isinstance(expected, bool) and type(actual) is not bool
        ):
            raise ValueError(f"Grasp requires {name}={expected!r}; got {actual!r}")


def validate_radial_position_delta(value) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(
            "goal_position_smoothing_m must be finite and positive (metres)"
        )


def validate_rotation_direction_delta(value) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(
            "goal_rotation_smoothing_rad must be finite and positive (radians)"
        )


def post_lift_table_contact_contract(state) -> dict:
    return copy.deepcopy(POST_CERTIFICATION_TABLE_CONTACT_RULE)


def next_tick_bonus_contract(rewards) -> dict | None:
    term = rewards.next_tick_bonus if rewards is not None else None
    weight = 0.0 if term is None else term.weight
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight < 0.0
    ):
        raise ValueError(
            "The next_tick_bonus reward weight must be finite and not negative"
        )
    if weight == 0.0:
        return None
    return {
        "kind": NEXT_TICK_BONUS_KIND,
        "legal_success": "success_without_a_failure_termination_on_the_same_step",
        "criterion": "endpoint_margin_pass_of_the_frozen_next_tick_below_the_final_tick_every_legal_success_at_it",
        "restart": "ineligible_when_the_restored_start_meets_the_criterion",
    }


def reward_contract(state, rewards=None) -> dict:
    validated_endpoint_margin_rate(state.promotion_margin_rate)
    if rewards is not None:
        success_weights(rewards)
    return copy.deepcopy(REWARD_CONTRACT)


def reset_randomization(params) -> dict:
    return random_open_hand_start(params).value


def validate_grasp_success_hold_configuration(state) -> None:
    if state.final_certificate_hold_s != FINAL_CERTIFICATE_HOLD_S:
        raise ValueError(
            f"Grasp requires final_certificate_hold_s={FINAL_CERTIFICATE_HOLD_S!r}"
        )
    if state.success_hold_s != SUCCESS_HOLD_S:
        raise ValueError(f"Grasp requires success_hold_s={SUCCESS_HOLD_S!r}")


def validate_grasp_observation_configuration(state) -> None:
    validate_rotation_direction_delta(state.goal_rotation_smoothing_rad)
    validate_radial_position_delta(state.goal_position_smoothing_m)


def validate_grasp_training_configuration(train_cfg, task_env) -> None:
    state = task_env.cfg.actions.task_state
    validate_grasp_observation_configuration(state)
    if "obs_groups" in train_cfg:
        feedforward = (
            ["feedforward_command"]
            if hand_feedforward_contract(state) is not None
            else []
        )
        expected = (
            ["policy_true"]
            + feedforward
            + ["goal_progress", "course_pose_progress", "course_hand_progress", "grasp_critic_context", "object_shape",
               "sensor_context", "physics_context"]
        )
        if train_cfg["obs_groups"].get("critic") != expected:
            raise ValueError(
                f"Critic observation groups differ from the hand-progress contract: {train_cfg['obs_groups'].get('critic')} != {expected}"
            )
        if train_cfg["obs_groups"].get("actor") != ["policy"] + feedforward + ["object_shape"]:
            raise ValueError(
                "Grasp actor observation groups differ from the policy contract"
            )
    if (
        state.potential_discount != DISCOUNT
        or train_cfg.get("algorithm", {}).get("gamma", DISCOUNT) != DISCOUNT
    ):
        raise ValueError(f"Grasp requires PPO/potential gamma={DISCOUNT}")
    if state.target_pose_cost_rate != 0.0:
        raise ValueError("Post-lift Grasp requires target_pose_cost_rate=0.0")
    from .rewards import GraspRewardsCfg

    fixed = GraspRewardsCfg()
    for name in ("pose_potential", "hand_potential"):
        term = getattr(task_env.cfg.rewards, name)
        if term is None or term.weight != getattr(fixed, name).weight:
            raise ValueError(
                f"Post-lift Grasp requires {name} reward weight={getattr(fixed, name).weight}"
            )
    success_weights(task_env.cfg.rewards)
    validate_object_table_clearance_configuration(state)
    validate_prelift_reward_configuration(task_env)
    validate_grasp_success_hold_configuration(state)


def build_stage_contract(runner) -> Built:
    cfg = runner.task_env.cfg
    state = cfg.actions.task_state
    validate_grasp_observation_configuration(state)
    potential = reward_contract(state, cfg.rewards)
    weights = {
        name: term.weight
        for name, term in vars(cfg.rewards).items()
        if isinstance(term, RewardTermCfg)
    }
    value = {
        "start": reset_randomization(cfg.events.reset_scene.params),
        "reward": {
            "weights": weights,
            "potential": potential,
            "target_pose_cost_rate": float(state.target_pose_cost_rate),
            "prelift": "prelift_height_hold_completion_1_1_2",
            "next_tick_bonus": next_tick_bonus_contract(cfg.rewards),
        },
        "success_holds": {
            "course_hold_s": float(state.success_hold_s),
            "final_certificate_hold_s": float(state.final_certificate_hold_s),
            "schedule": "episode_level_lt1_hold02s_exact_stage10_hold02s_fixed_final02s",
            "final_certificate": "fixed_final_pose_supported_hold",
        },
        "prelift": {
            "clearance_m": float(state.prelift_clearance_m),
            "hold_s": float(state.prelift_hold_s),
            "handoff": "object_collision_clearance2cm_no_table_force_hold50ms_immediate_final_target",
            "height_record": "historical_best_table_clear_collision_clearance_saturates_at_entry2cm",
            "hand_band_exit": "permanent_after_prelift",
        },
        "post_lift_table_rules": {
            "clearance_m": float(state.post_lift_clearance_m),
            "support": "permanent_latch_clearance1cm_no_object_table_force_all_acceptance_and_potential",
            "recovery": "clearance_deficit_and_table_force_cost_without_contact_target_reentry",
            "clearance_cost": "postlift_rate1_per_s_clamp_1_minus_clearance_over_keep_0to1",
            "clearance_cost_rate": float(state.post_lift_clearance_cost_rate),
            "object_table_force_cost": "postlift_rate1_per_s_indicator_F_gt_threshold_times_2_minus_threshold_over_F",
            "object_table_contact_cost_rate": float(
                state.post_lift_object_table_contact_cost_rate
            ),
            "contact_ending": post_lift_table_contact_contract(state),
        },
        "course": {
            "promotion": PROMOTION_RULE,
            "tolerances": "frozen_liftoff_reference_relative_continuous",
            "hand": "stage8_fixed_rms95_shared_max22_joint95_first_tick_margin_linear_to_final",
            "target_sampling": "mastered_count_fraction_capped20_progress_primary",
            "endpoint_margin_rate": validated_endpoint_margin_rate(
                state.promotion_margin_rate
            ),
        },
        "reference_anchor": REFERENCE_ANCHOR,
    }
    sources = {
        "start": "env.events.reset_scene.params",
        **{f"reward.weights.{name}": f"env.rewards.{name}.weight" for name in weights},
        "reward.target_pose_cost_rate": "env.actions.task_state.target_pose_cost_rate",
        "course.endpoint_margin_rate": "env.actions.task_state.promotion_margin_rate",
    }
    for key, attribute in {
        "success_holds.course_hold_s": "success_hold_s",
        "success_holds.final_certificate_hold_s": "final_certificate_hold_s",
        "prelift.clearance_m": "prelift_clearance_m",
        "prelift.hold_s": "prelift_hold_s",
        "post_lift_table_rules.clearance_m": "post_lift_clearance_m",
        "post_lift_table_rules.clearance_cost_rate": "post_lift_clearance_cost_rate",
        "post_lift_table_rules.object_table_contact_cost_rate": "post_lift_object_table_contact_cost_rate",
    }.items():
        sources[key] = "env.actions.task_state." + attribute
    return Built(value, sources)


def build_training_contract(runner) -> Built:
    return Built(
        {
            "course_evidence": dict(COURSE_EVIDENCE),
            "continuation_pool": asdict(runner._continuation_pool.cfg),
            "hand_command_smoothness": runner.alg.hand_command_smoothness.contract(),
        },
        {
            "course_evidence": "stages.grasp.contract.COURSE_EVIDENCE; stages.grasp.course.term",
            "continuation_pool": "agent.continuation_pool",
            "hand_command_smoothness": "agent.hand_command_smoothness",
        },
    )


def build_model_input_contract(runner) -> Built:
    common = shared_goal_input_encodings(runner)
    encodings = {
        **common.value,
        "goal_progress": {
            "kind": "reference_progress",
            "encoding": "linear_01_tanh_tails_fixed_0p2m_pi_zero_before_prelift",
            "reference_position_m": ReferenceProgressObservation.REFERENCE_POSITION_M,
            "reference_rotation_rad": ReferenceProgressObservation.REFERENCE_ROTATION_RAD,
            "minimum_position_span_m": ReferenceProgressObservation.MINIMUM_POSITION_SPAN_M,
            "minimum_rotation_span_rad": ReferenceProgressObservation.MINIMUM_ROTATION_SPAN_RAD,
            "actor": "none",
            "critic": "goal_progress_group_simulated_state_running_mean_std_own_columns",
        },
        "stage_progress": {
            "pose": "actual_episode_stage_progress_linear_01_tanh_tails_zero_width_one",
            "hand": "episode_gate_rms_worst_joint_linear_01_tanh_tails_zero_width_relative_margin",
            "hand_inactive": [0.0, 0.0, 0.0],
        },
        "critic_context": "fraction_and_force_over_force_plus_scale",
    }
    return Built(
        {"encodings": encodings},
        {"encodings": "env.observations; stages.grasp.observations"},
    )
