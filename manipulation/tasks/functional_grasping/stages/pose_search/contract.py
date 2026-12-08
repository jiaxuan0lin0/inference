from __future__ import annotations

import copy

import math

from isaaclab.managers import RewardTermCfg

from manipulation.tasks.functional_grasping.core.checkpoint.shared_contract import Built, checkpoint_sha256

from manipulation.tasks.functional_grasping.core.task_state.certificate_window import CERTIFICATE_SUCCESS

from .search import (POTENTIAL_LEDGER_DIVISOR, PLACE_DEFICIT_SCALE_M, PLACE_DEFICIT_EPSILON_M,
    PLACE_CONTACT_FINGERS_FULL, CLOSURE_MARGIN_FLOOR, PLACE_PAD_SCALE_M, PLACE_PALM_NORMAL_SCALE_RAD,
    CLOSENESS_UTILITY_KIND, POSSESSION_ACQUIRE_S, OBJECT_HOVER_HEIGHT_M)

from .prospective_closure import PROSPECTIVE_GUIDANCE_CONTRACT

from .search_state import stop_support_contract, range_legality_contract

from .object_axis_load import OBJECT_SUPPORT_FLOOR

from .verification import place_verification_contract

from .episode_noise import episode_noise_contract

from manipulation.tasks.functional_grasping.stages.pose_search.closure_contacts import CONTACT_DISTANCE_PALM_NORMAL_MIN

from manipulation.tasks.functional_grasping.stages.pose_search.closure_contacts import SLOT_DIRECTIONS

from manipulation.tasks.functional_grasping.stages.pose_search.search import CLOSURE_MARGIN_FLOOR

from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_EDGES

from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_ITERATIONS

from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_MATCH_M

from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_MAX_CORNERS

from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_MU

from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_REGULARIZATION

from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_TOLERANCE

"""Live schema-1 contracts for the pose-search recipe."""

START_RESET_KIND = "fixed_object_reference_grasp_with_preload"

CONTACT_PLACE_CERTIFICATE = "fixed_object_possession_force_closure_rest_clearance"

FINGER_LOSS_RULE = "one_finger_after_possession"

CONTACT_PLACE_POTENTIAL_CONTRACT = {
    "kind": "rest_depth_finger_count_closure",
    "ledger": {"divisor": POTENTIAL_LEDGER_DIVISOR, "clip": [0.0, 1.0]},
    "rest_depth": {"scale_m": PLACE_DEFICIT_SCALE_M, "epsilon_m": PLACE_DEFICIT_EPSILON_M,
                   "shape": "log_full_at_rest_plane"},
    "fingers": {"full": PLACE_CONTACT_FINGERS_FULL, "rule": "possession_qualified_inner_side"},
    "height_term": "hand_minimum", "sampling": "end_of_control_step", "gates": "no_failure",
    "settlement": "absolute_from_zero_kept_at_success_and_time_out_zero_at_failure"}

PLACE_FORCE_CLOSURE_CONTRACT = {'model': 'hard_point_contacts_unit_normal_force_friction_pyramid', 'mu': FC_MU, 'edges': FC_EDGES, 'tolerance': FC_TOLERANCE, 'solver': 'fista_l1_regularized_nonnegative_least_squares', 'regularization': FC_REGULARIZATION, 'iterations': FC_ITERATIONS, 'protocol': 'solve_at_control_step_end_verify_every_tick', 'frame': 'object_centre_of_mass_root_orientation', 'torque_scale': 'object_bounding_radius_about_com', 'contacts': {'surfaces': 'palmar_inner_side_and_palm_grasping_side', 'palm_normal_min': CONTACT_DISTANCE_PALM_NORMAL_MIN, 'finger_floor_n': 0.1, 'poses': 'captured_before_the_physics_step', 'full_buffer': 'no_contact'}, 'corners': {'directions': [[round(float(value), 6) for value in direction] for direction in SLOT_DIRECTIONS], 'ties': 'tie_position_then_tie_normal_then_coordinates', 'max_corners': FC_MAX_CORNERS, 'budget': 'bodies_take_turns_in_direction_order', 'warm_match_m': FC_MATCH_M}, 'floor': CLOSURE_MARGIN_FLOOR, 'guidance': 'half_axis_residual_score_half_margin_over_floor'}

def reset_randomization(params) -> dict:
    digest = params.get("start_table_sha256")
    return {"kind": START_RESET_KIND,
        "object_yaw_range_rad": [float(value) for value in params["object_yaw_range_rad"]],
        "object_xy_offset_m": float(params["object_xy_offset_m"]),
        "start_table_sha256": checkpoint_sha256(params["start_table_path"]) if digest is None else digest,
        "object_hover_height_m": OBJECT_HOVER_HEIGHT_M,
        "hand": "exact_reference_grasp_at_rest_preload_command_feedforward_zero"}

def _closure_activation_record(gate_m) -> dict:
    return {"kind": "every_height"} if gate_m is None else {"kind": "rest_plane_ramp", "ramp_depth_m": float(gate_m)}

def _two_finger_rule_record(state) -> dict:
    return {"kind": FINGER_LOSS_RULE, "possession_acquire_s": POSSESSION_ACQUIRE_S,
            "tolerance_ticks": int(state.finger_loss_tolerance_ticks)}

def _place_verification_entry(state, rewards) -> dict | None:
    if state.verification_hold_s <= 0.0:
        return None
    term = rewards.verification_failed if rewards is not None else None
    weight = None if term is None else term.weight
    if (weight is None or isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight)
            or weight >= 0.0):
        raise ValueError("The verification needs a verification_failed reward term with a negative weight.")
    record = place_verification_contract(state.verification_hold_s, state.certificate.window_s, weight)
    record.pop("rejection_reward")
    return record

def certificate_contract(state) -> dict:
    return {"kind": CONTACT_PLACE_CERTIFICATE, "success": CERTIFICATE_SUCCESS,
        "window_s": float(state.certificate.window_s),
        "object": {"table_collision": True, "gravity": False, "kinematic": True},
        "rest_minimum_m": 0.0, "rest_geometry": "cooked_physx_hand_hulls",
        "closure_min": CLOSURE_MARGIN_FLOOR, "latch": "window_at_control_step_end"}

def build_stage_contract(runner) -> Built:
    cfg = runner.task_env.cfg
    state = cfg.actions.task_state
    weights = {name: term.weight for name,term in vars(cfg.rewards).items() if isinstance(term,RewardTermCfg)}
    potential = copy.deepcopy(CONTACT_PLACE_POTENTIAL_CONTRACT)
    potential["closure_activation"] = _closure_activation_record(state.closure_ramp_depth_m)
    closeness = {"pad_scale_m": PLACE_PAD_SCALE_M, "palm_normal_scale_rad": PLACE_PALM_NORMAL_SCALE_RAD,
                 "pads": "elastomer_urdf_collision_vertex_centroids"}
    if state.closeness_distance_scale is not None:
        closeness["utility"] = {"kind": CLOSENESS_UTILITY_KIND, "distance_scale": float(state.closeness_distance_scale)}
    value = {"certificate": certificate_contract(state), "potential": potential,
        "force_closure": copy.deepcopy(PLACE_FORCE_CLOSURE_CONTRACT),
        "closure_guidance": copy.deepcopy(PROSPECTIVE_GUIDANCE_CONTRACT),
        "closeness": closeness, "finger_loss": _two_finger_rule_record(state)}
    if state.stop_load_limit is not None:
        stop = stop_support_contract(state.stop_load_limit,state.stop_load_cost_rate,state.motor_against_stop_cost_rate)
        stop["cost_rate"] = stop.pop("cost_per_s")
        if "opposition_cost_per_s" in stop:
            stop["motor_against_stop_cost_rate"] = stop.pop("opposition_cost_per_s")
            stop["motor_against_stop_measure"] = stop.pop("opposition_measure")
        value["stop_load"] = stop
    if state.free_joint_range_tolerance_rad is not None:
        value["free_joint_range"] = range_legality_contract(state.free_joint_range_tolerance_rad,
                                                           OBJECT_SUPPORT_FLOOR, staged=True)
    verification = _place_verification_entry(state,cfg.rewards)
    if verification is not None:
        value["verification"] = verification
    value.update(endings="one_failure_or_success_or_exclusive_time_out",
                 start=reset_randomization(cfg.events.reset_scene.params), reward={"weights":weights})
    sources = {"certificate.window_s":"env.actions.task_state.certificate.window_s",
        "potential.closure_activation":"env.actions.task_state.closure_ramp_depth_m",
        "finger_loss.tolerance_ticks":"env.actions.task_state.finger_loss_tolerance_ticks",
        "closeness.utility.distance_scale":"env.actions.task_state.closeness_distance_scale",
        "stop_load":"env.actions.task_state.stop_load_limit; stop_load_cost_rate; motor_against_stop_cost_rate",
        "free_joint_range":"env.actions.task_state.free_joint_range_tolerance_rad",
        "verification":"env.actions.task_state.verification_hold_s; certificate.window_s",
        "start":"env.events.reset_scene.params",
        **{f"reward.weights.{name}":f"env.rewards.{name}.weight" for name in weights}}
    return Built(value,sources)

def build_training_contract(runner) -> Built:
    value = {"lanes":"every_environment_but_the_smoothness_lanes_is_a_ppo_training_lane", "episode_noise":episode_noise_contract(),
        "hand_command_smoothness":runner.alg.hand_command_smoothness.contract()}
    if runner.alg.advantage_weighting is not None:
        value["advantage_weighting"] = runner.alg.advantage_weighting.contract()
    return Built(value,{"lanes":"core.rl.runner", "episode_noise":"stages.pose_search.episode_noise",
        "advantage_weighting":"agent.conditional_advantage_scale",
        "hand_command_smoothness":"agent.hand_command_smoothness"})
