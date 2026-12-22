from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .schema import IncompatibleCheckpoint, json_compatible

ACTION_DISTRIBUTION_CLASS = "manipulation.tasks.functional_grasping.core.rl.model.action_distribution:SqrtGaussianDistribution"
D2_ACTION_DISTRIBUTION_CLASS = "manipulation.tasks.functional_grasping.core.rl.model.d2:D2NetSqrtGaussianDistribution"
D2_ACTOR_CLASS = "manipulation.tasks.functional_grasping.core.rl.model.d2:D2RecurrentPointNetModel"

@dataclass(frozen=True)
class Built:
    value: dict
    sources: dict[str, str]

HAND_OBJECT_ENDING_KIND = "one_body_sustained_force_over_table_window_or_instant_force"


def hand_object_ending_contract(state) -> dict:
    sustained, instant = state.hand_object_sustained_limit_n, state.hand_object_instant_limit_n
    for value in (sustained, instant):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Grasp ends a hand/object force like a hand/table one: object_sustained_force_n and "
                             "object_overload_force_n must be positive")
    if sustained >= instant:
        raise ValueError("object_sustained_force_n must stay below object_overload_force_n")
    return {"kind": HAND_OBJECT_ENDING_KIND, "sustained_force_n": float(sustained), "instant_force_n": float(instant)}


HAND_OVER_LIMIT_COST_KIND = "hand_command_beyond_range_and_effort_limit_unit_pseudo_huber"


def hand_over_limit_cost_contract(rewards) -> dict | None:
    from ..sensing.hand_command_over_limit import HAND_STATE_COST_UNIT_RAD, RANGE_SCALE

    term = rewards.hand_command_over_limit_cost if rewards is not None else None
    weight = 0.0 if term is None else term.weight
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight > 0.0:
        raise ValueError("The hand_over_limit_cost reward weight must be finite and not positive: the term returns a cost")
    if weight == 0.0:
        return None
    return {"kind": HAND_OVER_LIMIT_COST_KIND,
            "range_part": "c = ([r - upper]+ + [lower - r]+) / s per control step; r = controller reference + executed "
                          "increment",
            "feedforward_range_part": "d = |f_req - clip(f_req, -E, E)| / (Kp s) per control step; f_req = held "
                                      "feed-forward + executed increment, E = explicit actuator effort limit",
            "torque_part": "u = [|unclipped PD + feed-forward effort| - effort_limit]+ / (Kp s0) per physics tick",
            "bias_part": "b = (min([q - u]+, [v - u]+) + min([l - q]+, [l - v]+) + I(q >= h_u - 1e-4) [v - max(q, h_u)]+ "
                         "+ I(q <= h_l + 1e-4) [min(q, h_l) - v]+) / s0 per physics tick; [l, u] soft range at the "
                         "measured joints, v = Pi_[l,u](held target) + held feed-forward / Kp, [h_l, h_u] hard stops",
            "bias_support": "the excursion part (own feed-forward cancelling the boundary pull-back) is always charged; "
                            "the drive a hard stop blocks is exempt for a finger with a strictly positive raw Object/Table "
                            "point load on any of its bodies at the previous step's last tick or any tick of this step, or "
                            "unknown data (unstepped sensor, full buffer, bad slice, non-finite load, first step after a "
                            "reset)",
            "increment": "s = configured full position increment (joint velocity limit x control dt)",
            "state_cost_unit": "s0 = state_cost_unit_rad, fixed", "state_cost_unit_rad": HAND_STATE_COST_UNIT_RAD,
            "kernel": "unit_pseudo_huber_per_joint_unbounded",
            "aggregation": "sum_joints mean_ticks H(u) + range_scale sum_fingers mean_ticks sum_joints H(b)",
            "metered_not_charged": ["range_part", "feedforward_range_part"], "integration": "control_dt",
            "coverage": "all_steps_of_the_stage", "weight": float(weight), "range_scale": RANGE_SCALE}


HAND_FEEDFORWARD_FIGHT_KIND = "projected_position_feedforward_opposition"


def hand_feedforward_fight_contract(state) -> dict | None:
    from ..sensing.hand_command_over_limit import HAND_STATE_COST_UNIT_RAD

    cost = state.feedforward_fight_cost_rate
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0.0:
        raise ValueError("hand_feedforward_fight_cost must be finite and not negative")
    if cost == 0.0:
        return None
    return {"kind": HAND_FEEDFORWARD_FIGHT_KIND, "term": "feedforward_fight_cost", "per_second": float(cost),
            "position_term": "stiffness_x_held_target_minus_nearest_command_range_position", "damping": "excluded",
            "feedforward_term": "held_feedforward_torque", "overlap": "min_magnitude_where_signs_oppose",
            "unit": "stiffness_x_state_cost_unit_rad", "state_cost_unit_rad": HAND_STATE_COST_UNIT_RAD,
            "kernel": "pseudo_huber_sqrt_1_plus_w2_minus_1", "aggregation": "sum_joints",
            "sample": "end_of_every_executed_control_step", "coverage": "all_steps_of_the_stage"}


HAND_STOPS_KIND = "project_soft_commands_hard_stops"


def hand_stops_contract(state, *, coupled_side_soft_limits: bool = False) -> dict:
    """The hand's limit tables; with the coupled side soft limits (``SharpaMITActionCfg.coupled_side_soft_limits``)
    also their firmware tables under the coupled profile, so checkpoints of the two kinds never load into each other."""
    from manipulation.sharpa_coupled_limits import SHARPA_COUPLED_JOINT_LIMIT_PROFILE, sharpa_coupled_limits_contract
    from manipulation.sharpa_hand import SHARPA_JOINT_NAMES
    from manipulation.sharpa_joint_limits import (
        SHARPA_FIRMWARE_LIMITS_SOURCE,
        SHARPA_FIRMWARE_RELEASE,
        SHARPA_JOINT_LIMIT_PROFILE,
        sharpa_joint_limits_rad,
    )

    entry = {"kind": HAND_STOPS_KIND, "source": SHARPA_FIRMWARE_LIMITS_SOURCE,
             "firmware_release": SHARPA_FIRMWARE_RELEASE,
             "profile": SHARPA_COUPLED_JOINT_LIMIT_PROFILE if coupled_side_soft_limits else SHARPA_JOINT_LIMIT_PROFILE,
             "joint_names": list(SHARPA_JOINT_NAMES),
             "soft_limits_rad": [list(pair) for pair in sharpa_joint_limits_rad(kind="soft")],
             "hard_limits_rad": [list(pair) for pair in sharpa_joint_limits_rad(kind="hard")]}
    if coupled_side_soft_limits:
        entry["coupled_soft_limits"] = sharpa_coupled_limits_contract()
    return entry


HAND_FEEDFORWARD_INCREMENT_KIND = "mit_policy_feedforward_torque_increment"


# The task actors' entropy (core/rl/model/action_distribution.py; 12-11: the clipped one-dimensional groups).
FEEDFORWARD_ENTROPY_CONTRACT = "plain_latent_gaussian_entropy_of_the_clipped_latents_sqrt_ball_entropy_of_a_floating_palm"


def hand_feedforward_contract(state) -> dict | None:
    from ..mdp.observations import FEEDFORWARD_COMMAND_KEY

    return {"kind": HAND_FEEDFORWARD_INCREMENT_KIND, "fraction": 1.0, "action_dims": 22, "mode": "increment",
            "latent_gain": 1.0,
            "increment": "explicit_actuator_stiffness_x_joint_target_increment",
            "accumulator": "previous_held_command_plus_increment_clipped_to_explicit_actuator_effort_limit",
            "discard": "metered_as_hand_command_over_limit_feedforward_range_part_priced_by_the_ppo_bounds_loss_state_term",
            "reset": "zero_or_preload_within_effort_limit_or_held_up_near_start_scale_x_reference_squeeze_torque_clamped_"
                     "per_joint_to_effort_limit_constant_from_the_first_tick",
            "continuation_snapshots": "held_feedforward_kept_within_effort_limit", "observation": FEEDFORWARD_COMMAND_KEY,
            "observation_scale": "explicit_actuator_effort_limit"}


def apply_hand_feedforward_observation_groups(train_cfg: dict, state) -> None:
    from ..mdp.observations import FEEDFORWARD_COMMAND_KEY

    hand_feedforward_contract(state)
    groups = train_cfg.get("obs_groups")
    if not isinstance(groups, dict):
        raise ValueError("Hand feed-forward torques need explicit actor/critic observation groups")
    for role in ("actor", "critic"):
        names = [name for name in groups.get(role, []) if name != FEEDFORWARD_COMMAND_KEY]
        if not names or names[0] not in ("policy", "policy_true"):
            raise ValueError(f"The {role} observation groups must start with the policy group; got {names}")
        names.insert(1, FEEDFORWARD_COMMAND_KEY)
        groups[role] = names


# The rest pose is each target's (TargetSet schema 4; the targets entry's content digests carry it), not the object's.
DATASET_OBJECTS_KIND = "dataset_objects_target_rest_pose_yaw_spawn_clearance_hull_clearance_rest_up_twist"


def dataset_objects_contract(state) -> dict | None:
    from ..scene.object_catalog import object_catalog_contract

    specs = tuple(state.object_catalog or ())
    scale = float(state.target_position_input_scale_m)
    if not specs and scale == 0.10:
        return None
    return {"kind": DATASET_OBJECTS_KIND, "objects": object_catalog_contract(specs),
            "target_position_input_scale_m": scale}


def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()




_RESET_RANDOMIZATION_RANGES = ("object_xy_offset_m", "hand_xy_offset_m", "hand_tilt_limit_rad")


BASE_ACTUATION_KIND = "virtual_base_delta_pose_ik_pd"


ARM_ACTUATION_KIND = "fr3_l_bracket_joint_delta_held_target_implicit_joint_pd"


def arm_actuation_contract(env_cfg) -> dict:
    """The FR3-mounted hand: the robot (FR3 joint frames and limits, the hand mount), the arm drive and its
    randomization, the joint-delta command, the reset starts, and the cell (box table, out-of-bounds)."""
    from manipulation.robots import fr3_sharpa_geometry as geometry
    from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M, FR3_HOME_JOINT_POS_RAD
    from manipulation.robots.sharpa_floating_cfg import SHARPA_HAND_CONTACT
    from ..mdp import arm_reset
    from ..mdp.arm_reset import ARM_HOME_NOISE_RAD, ARM_START_KIND
    from ..mdp.arm_grasp_heights import ARM_GRASP_HEIGHT_KIND
    from ..mdp.arm_starts import ARM_START_COLUMNS_KIND, generation_parameters
    from ..scene.scene_cfg import ARM_TABLE_THICKNESS_M, ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M
    from ..targets.derived_inputs import read_bound
    from ..targets.target_set import load as load_target_set

    params = env_cfg.events.reset_scene.params
    target_set = load_target_set(params["target_set_path"]).digest
    arm = env_cfg.actions.arm
    actuator = env_cfg.scene.robot.actuators["fr3_arm"]
    rotation, translation = geometry.mount_transform()
    per_joint = lambda values: [float(values[name]) for name in geometry.FR3_JOINT_NAMES]  # noqa: E731
    bounds = env_cfg.terminations.object_out_of_bounds.params
    usd = geometry.HAND_MOUNT.usd
    mount = {"name": geometry.HAND_MOUNT.name, "rotation": rotation.round(9).tolist(),
             "translation_m": translation.round(9).tolist()}
    if geometry.HAND_MOUNT.adapter is not None:
        # The machined adapter's colliders and mass properties (the composed USD is built from them).
        mount["adapter"] = {"file": geometry.HAND_MOUNT.adapter,
                            "sha256": checkpoint_sha256(geometry.PROJECT_ROOT / geometry.HAND_MOUNT.adapter),
                            "mass_kg": round(geometry.bracket_mass_properties()[0], 9)}
    return {
        "kind": ARM_ACTUATION_KIND,
        "robot": {"arm": "franka_fr3", "usd": usd, "usd_sha256": checkpoint_sha256(geometry.PROJECT_ROOT / usd),
                  # The hand's colliders and contact materials (the composed USD references the hand's layers).
                  "hand_contact": dict(SHARPA_HAND_CONTACT),
                  "joint_limits_rad": [list(limit) for limit in geometry.FR3_JOINT_LIMITS_RAD],
                  "joint_parent_position_m": [list(p) for p in geometry.FR3_JOINT_PARENT_POSITION_M],
                  "joint_parent_rot_wxyz": [list(q) for q in geometry.FR3_JOINT_PARENT_ROT_WXYZ],
                  "base_position_m": list(FR3_BASE_POSITION_M), "mount": mount},
        "drive": {"mode": "newton_mjwarp_implicit_joint_pd",
                  "stiffness_nm_rad": per_joint(actuator.stiffness), "damping_nm_s_rad": per_joint(actuator.damping),
                  "effort_limit_nm": per_joint(actuator.joint_effort_limit),
                  "targets": "position_the_controllers_ramp_velocity_its_rate_zero_after_the_ramp",
                  "joint_effort": "gravity_compensation_of_the_arm_joints_as_joint_force_outside_the_effort_limit",
                  "torque": "K_x_position_error_plus_D_x_velocity_error_within_the_effort_limit_plus_the_joint_effort_"
                            "no_budget_no_rate_limit",
                  "armature_kg_m2": per_joint(actuator.armature), "friction_nm": per_joint(actuator.friction),
                  # MuJoCo Warp does not enforce joint velocity limits (measured: a 44 rad/s DIP stays above its
                  # 14.7 rad/s limit); the command ramp bounds the arm's speed.
                  "configured_velocity_limit_rad_s_not_enforced": per_joint(actuator.joint_velocity_limit),
                  # The plant's K / D and joint friction: the startup draws of the pd_gains and arm_friction entries;
                  # the controller side stays nominal.
                  "randomization": {"gains": "pd_gains", "joint_friction": "arm_friction"}},
        "command": {"max_joint_speed_rad_s": list(arm.max_joint_speed_rad_s),
                    "max_joint_acceleration_rad_s2": float(arm.max_joint_acceleration_rad_s2),
                    "joint_limit_margin_rad": float(arm.joint_limit_margin_rad),
                    "windup_torque_nm": list(arm.windup_torque_nm),
                    "command_reads": "the_actors_measured_arm_joints_simulated_state_only_at_a_reset",
                    "sent": "held_target_on_the_control_steps_first_tick_through_the_arm_command_delay_sensor_model",
                    "tick_target": "controller_linear_ramp_from_its_position_toward_each_arrived_target_over_one_"
                                   "control_step_rate_within_the_libfranka_0_15_velocity_envelope_at_both_ends_as_"
                                   "velocity_target_then_hold",
                    "velocity_limit_rad_s": list(arm.velocity_limit_rad_s),
                    "velocity_envelope": {"offset_rad_s": list(arm.velocity_envelope_offset_rad_s),
                                          "gain_rad_s2": list(arm.velocity_envelope_gain_rad_s2),
                                          "upper_rad": list(arm.velocity_envelope_upper_rad),
                                          "lower_rad": list(arm.velocity_envelope_lower_rad),
                                          "tolerance_rad_s": float(arm.velocity_envelope_tolerance_rad_s)},
                    "anti_windup": "held_target_within_windup_torque_over_nominal_stiffness_plus_max_speed_times_the_"
                                   "largest_arm_command_and_proprioception_delays_of_the_measured_arm_joints"},
        "starts": {"kind": ARM_START_KIND, "home_rad": list(FR3_HOME_JOINT_POS_RAD),
                   "home_noise_rad": list(ARM_HOME_NOISE_RAD), "cells": generation_parameters(),
                   "hover": {"palm_x_m": list(arm_reset.ARM_HOVER_PALM_X_M),
                             "palm_y_m": list(arm_reset.ARM_HOVER_PALM_Y_M),
                             "palm_height_m": list(arm_reset.ARM_HOVER_PALM_HEIGHT_M),
                             "tilt_rad": arm_reset.ARM_HOVER_TILT_RAD, "yaw_rad": arm_reset.ARM_HOVER_YAW_RAD,
                             "table_clearance_m": arm_reset.ARM_HOVER_TABLE_CLEARANCE_M,
                             "candidates": arm_reset.ARM_HOVER_CANDIDATES,
                             "rule": "palm_pose_above_the_table_open_hand_clears_table_and_object_top_reset_ik_nearest_"
                                     "the_ready_pose_else_the_home_start"},
                   # The tables' file sha256s, from their headers (bound to the run's target set; the digest checked
                   # offline): the arm start table and the lift goal's grasp heights (core/mdp/arm_grasp_heights.py;
                   # bound to this arm start table and the settled-pose bank at load, Codex r11).
                   "arm_start_table_sha256": read_bound(params["arm_start_table_path"], ARM_START_COLUMNS_KIND,
                                                        target_set=target_set).digest,
                   "arm_grasp_height_table_sha256": read_bound(params["arm_grasp_height_table_path"],
                                                               ARM_GRASP_HEIGHT_KIND, target_set=target_set).digest},
        "cell": {"table_box_x_m": list(ARM_TABLE_X_BOUNDS_M), "table_box_y_m": list(ARM_TABLE_Y_BOUNDS_M),
                 "table_height_shift_m": {"uniform_half_range": float(
                                              env_cfg.events.reset_scene.params["table_height_dr_m"]), "per": "episode",
                                          "by": "fr3_base_root_moved_by_minus_dh", "playback": 0.0},
                 "table_box_thickness_m": float(ARM_TABLE_THICKNESS_M),
                 "out_of_bounds_x_m": list(bounds["workspace_x_bounds_m"]),
                 "out_of_bounds_y_m": list(bounds["workspace_y_bounds_m"]),
                 "out_of_bounds_minimum_center_z_m": float(bounds["minimum_center_z_m"])},
    }


def base_actuation_contract(env_cfg) -> dict:
    from ..mdp.random_open_hand import VIRTUAL_ROTATION_LIMIT_RAD

    if hasattr(env_cfg.actions, "arm"):
        return arm_actuation_contract(env_cfg)
    controller = env_cfg.actions.base.controller

    def drive(name: str) -> dict:
        actuator = env_cfg.scene.robot.actuators[name]
        return {"stiffness": float(actuator.stiffness), "damping": float(actuator.damping),
                "velocity_limit": float(actuator.joint_velocity_limit), "effort_limit": float(actuator.joint_effort_limit),
                "armature": float(actuator.armature)}

    # The speed limits; the per-step limits are the speeds times the configured control step, which the base action
    # term requires to be the environment's (BaseDeltaPoseAction).
    translation_speed = controller.max_translational_velocity_m_s * controller.translational_limit_fraction
    rotation_speed = controller.max_rotational_velocity_rad_s * controller.rotational_limit_fraction
    contract = {"kind": BASE_ACTUATION_KIND,
                "control_dt_s": float(controller.control_dt),
                "translation_speed_m_s": float(translation_speed), "rotation_speed_rad_s": float(rotation_speed),
                "translation_step_m": float(translation_speed * controller.control_dt),
                "rotation_step_rad": float(rotation_speed * controller.control_dt),
                "rotation_joint_limit_rad": VIRTUAL_ROTATION_LIMIT_RAD,
                "translation": drive("floating_translation"), "rotation": drive("floating_rotation")}
    return contract


CONTROL_RATE_KIND = "decimated_physics_ticks_gamma_per_control_step"


def control_rate_contract(runner) -> dict:
    """The control timing every per-step quantity converts with (60 Hz line, 2026-11-15): the physics tick, the
    decimation, the control step and its rate, and PPO's gamma per control step (the potentials' discount equals it,
    ``potential_discount``). A checkpoint of another rate or gamma differs here."""
    env = runner.task_env
    physics_dt, step_dt = float(env.physics_dt), float(env.step_dt)
    return {"kind": CONTROL_RATE_KIND, "physics_dt_s": physics_dt, "decimation": int(env.cfg.decimation),
            "control_dt_s": step_dt, "policy_frequency_hz": round(1.0 / step_dt, 9),
            "gamma": float(runner.alg.gamma)}


HAND_FEEDFORWARD_SCALES_KEY = "hand_feedforward_scales"


def hand_feedforward_scales_contract(task_env) -> dict:
    hand = task_env.action_manager.get_term("hand")
    increment = hand.feedforward_increment
    effort = hand._fixed_feedforward_scale
    if not bool((increment == increment[:1]).all()) or not bool((effort == effort[:1]).all()):
        raise ValueError("The incremental feed-forward scales must be the same in every environment")
    return {"joints": list(hand._joint_names),
            "position_increment_rad": [float(value) for value in hand.controller.action_scale_rad.tolist()],
            "increment_nm": [float(value) for value in increment[0].tolist()],
            "effort_nm": [float(value) for value in effort[0].tolist()], "control_dt_s": float(task_env.step_dt)}


def validate_hand_feedforward_discard_term(task_env) -> None:
    """The bounded feed-forward accumulator charges its discarded requests through hand_command_over_limit_cost."""
    from ..mdp.rewards import hand_command_over_limit_cost

    manager = task_env.reward_manager
    if "hand_command_over_limit_cost" not in manager.active_terms:
        raise ValueError("The bounded incremental feed-forward torque needs the reward term hand_command_over_limit_cost "
                         "(it charges the discarded feed-forward request)")
    term = manager.get_term_cfg("hand_command_over_limit_cost")
    if term.func is not hand_command_over_limit_cost or not term.weight < 0.0:
        raise ValueError("hand_command_over_limit_cost must be the over-limit cost with a negative weight")


def validate_hand_feedforward_fight_term(task_env) -> None:
    state = task_env.cfg.actions.task_state
    if state.feedforward_fight_cost_rate == 0.0:
        return
    from ..mdp.rewards import FeedforwardFightCost

    manager = task_env.reward_manager
    if "feedforward_fight_cost" not in manager.active_terms:
        raise ValueError("A positive feedforward_fight_cost_rate needs the reward term feedforward_fight_cost")
    term = manager.get_term_cfg("feedforward_fight_cost")
    if not isinstance(term.func, FeedforwardFightCost) or term.weight != -1.0:
        raise ValueError("feedforward_fight_cost must be FeedforwardFightCost with weight -1")


def hand_control_cost_entries(state, rewards) -> dict:
    entries = {}
    over_limit = hand_over_limit_cost_contract(rewards)
    if over_limit is not None:
        entries["over_limit"] = over_limit
    fight = hand_feedforward_fight_contract(state)
    if fight is not None:
        entries["feedforward_fight"] = fight
    return entries


def validate_action_configuration(train_cfg: dict, env=None) -> None:

    actor_cfg = train_cfg.get("actor")
    distribution_cfg = (
        actor_cfg.get("distribution_cfg") if isinstance(actor_cfg, dict) else None
    )
    distribution_class = distribution_cfg.get("class_name") if isinstance(distribution_cfg, dict) else None
    # The D2 distribution only with the D2 actor (its stored action needs the actor's env_actions conversion).
    d2 = distribution_class == D2_ACTION_DISTRIBUTION_CLASS and actor_cfg.get("class_name") == D2_ACTOR_CLASS
    if (
        not isinstance(distribution_cfg, dict)
        or (distribution_class != ACTION_DISTRIBUTION_CLASS and not d2)
        or "clip_actions" not in train_cfg
        or train_cfg["clip_actions"] is not None
        or getattr(env, "clip_actions", None) is not None
    ):
        raise ValueError(
            "Functional grasping requires SqrtGaussianDistribution and clip_actions=None; "
            "the environment consumes unmodified latent actions."
        )


def validate_actor_distribution(actor) -> None:

    from ..rl.model.action_distribution import SqrtGaussianDistribution

    distribution = actor.distribution
    if not isinstance(distribution, SqrtGaussianDistribution):
        raise TypeError("Functional grasping actor must use SqrtGaussianDistribution.")


def random_open_hand_start(params: Mapping) -> Built:
    from ..mdp.random_open_hand import RANDOM_OPEN_HAND_RESET_KIND

    value = {"kind": RANDOM_OPEN_HAND_RESET_KIND,
             "object_yaw_range_rad": [float(value) for value in params["object_yaw_range_rad"]],
             **{name: float(params[name]) for name in ("object_xy_offset_m", "hand_xy_offset_m", "hand_tilt_limit_rad")},
             "hand_joints": "home_at_rest", "hand_orientation": "palm_down_uniform_heading_pitch_roll"}
    clearance = params.get("hand_object_clearance_m")
    if clearance is None:
        value.update({"hand_height_range_m": [float(item) for item in params["hand_height_range_m"]],
                      "hand_xy_center": "table_center", "hand_height": "palm_above_table_top"})
    else:
        value.update({"hand_object_clearance_m": float(clearance), "hand_xy_center": "object",
                      "hand_height": "lowest_open_hand_point_above_object_top"})
    return Built(value, {name: "env.events.reset_scene.params." + name for name in value})


def latent_layout(model, groups: list[str], columns: Mapping[str, tuple[str, ...]]) -> list[dict]:
    """The fused input columns of ``groups`` in the model's fused order (model.fused_blocks: the policy-role group, the
    normalized selections, the normalized columns, the raw columns, the attention's outputs; a group split between the
    normalized and the raw columns gives two blocks): the first layer's (feed-forward) or the recurrence's (with
    head_layout). ``columns``: each group's names of the columns the model reads (its selection or the whole group)."""
    recurrent = bool(getattr(model, "is_recurrent", False))
    selections = getattr(model, "column_selections", {})
    labels = {"policy": "running_goal_error_aware", "selection": "running_goal_error_aware_own_segment",
              "plain": "running_mean_std_own_columns"}
    layout = []
    for spec in model.fused_blocks:
        group = spec.group
        if group not in groups:
            continue
        block = {"block": group, "width": spec.end - spec.start}
        if spec.normalization == "attention":
            # The attention module's outputs in the group's place; its snapshot columns are the module's input.
            block["columns"] = [f"attention_{index:03d}" for index in range(spec.end - spec.start)]
            block["encoder"] = model.hand_object_attention_config["kind"]
            block["encoder_config"] = dict(model.hand_object_attention_config)
            block["encoder_input_columns"] = len(columns[group])
        elif spec.normalization == "policy":
            block["normalization"] = labels["policy"]
        elif group == "feedforward_command":
            block["normalization"] = labels.get(spec.normalization, "fixed_effort_limit_unclipped")
        else:
            selection = selections.get(group)
            read = selection if selection is not None else ((0, len(columns[group])),)
            if selection is not None or tuple(spec.ranges) != tuple(read):
                block["selected_columns"] = [list(columns_range) for columns_range in spec.ranges]
            position = {column: index for index, column in
                        enumerate(column for start, end in read for column in range(start, end))}
            names = [columns[group][position[column]] for start, end in spec.ranges for column in range(start, end)]
            if len(names) != spec.end - spec.start:
                raise ValueError(f"Observation columns for {group!r} differ from the model width")
            block["columns"] = names
            if spec.normalization in labels:
                block["normalization"] = labels[spec.normalization]
        layout.append(block)
    # The SAPG block embedding follows the fused features in a feed-forward model's first layer; a recurrent model
    # appends it after its recurrence (head_layout).
    if getattr(model, "policy_block_group", None) is not None and not recurrent:
        layout.append(_policy_block_embedding(model))
    return layout


def _policy_block_embedding(model) -> dict:
    return {"block": "policy_block_embedding", "width": model.policy_block_embedding_dim,
            "encoder": f"learned_table_{model.policy_blocks}_blocks"}


def head_layout(model, columns: Mapping[str, tuple[str, ...]]) -> list[dict]:
    """A recurrent model's head input columns: the recurrent output, the bypass groups, the policy block embedding."""
    layout = [{"block": "recurrent_output", "width": model.recurrent_hidden_size,
               "encoder": "lstm_h_t" if model.recurrent_output_norm is None else "layer_norm(lstm_h_t)"}]
    for group in model.recurrent_bypass_groups:
        layout.append({"block": group, "width": len(columns[group]), "columns": list(columns[group])})
    if getattr(model, "policy_block_group", None) is not None:
        layout.append(_policy_block_embedding(model))
    # A D2 actor's split state is not a head input (only its split head reads it; training.split_head records it).
    return layout


def shared_goal_input_encodings(runner) -> Built:
    from ..mdp.observations import (
        POS_MAGNITUDE_FINE_SCALE_M,
        POS_MAGNITUDE_REFERENCE_SCALE_M,
        ROT_MAGNITUDE_FINE_SCALE_RAD,
    )
    from ..sensing.sensor_model import OBJECT_POSE_AGE_MAX_S

    cfg = runner.task_env.cfg
    state = cfg.actions.task_state
    magnitude = cfg.observations.policy.goal_error_magnitude
    scale = magnitude.params.get("pos_reference_scale_m", POS_MAGNITUDE_REFERENCE_SCALE_M)
    value = {
        "goal_error": {"block": "final_target_palm_radial_direction_rotation_direction_hand_per_range_whole_episode",
                       "rotation": "error_rotation_first_two_columns_minus_identity",
                       "position_smoothing_m": float(state.goal_position_smoothing_m),
                       "rotation_smoothing_rad": float(state.goal_rotation_smoothing_rad)},
        "goal_error_magnitude": {"kind": "absolute_final_pose_asinh", "position_fine_scale_m": POS_MAGNITUDE_FINE_SCALE_M,
                                 "position_reference_scale_m": float(scale), "rotation_fine_scale_rad": ROT_MAGNITUDE_FINE_SCALE_RAD,
                                 "rotation_reference_scale_rad": math.pi},
        # The user 12-08: the delivered object pose's age is a critic input only (sensor_context), not an actor input.
        "object_pose_age": {"kind": "policy_time_minus_the_delivered_object_poses_exposure_time_s",
                            "clip_s": [0.0, OBJECT_POSE_AGE_MAX_S], "actor": "none",
                            "critic": "sensor_context_column_object_pose_age_s_once"},
    }
    return Built(value, {"goal_error.position_smoothing_m": "env.actions.task_state.goal_position_smoothing_m",
                         "goal_error.rotation_smoothing_rad": "env.actions.task_state.goal_rotation_smoothing_rad",
                         "goal_error_magnitude.position_reference_scale_m": "env.observations.policy.goal_error_magnitude.params.pos_reference_scale_m",
                         "object_pose_age": "core.sensing.sensor_model.SENSOR_CONTEXT_COLUMNS; core.sensing.sensor_model.OBJECT_POSE_AGE_MAX_S"})


def final_band_model_input_encodings(runner) -> Built:
    common = shared_goal_input_encodings(runner)
    return Built({**common.value,
                  "stage_progress": {"pose": "final_band_from_frozen_reset_error_linear_01_tanh_tails_every_target",
                                     "errors": "actual_palm_object_frame_distance_geodesic_hand_q_rms_and_worst_joint"}},
                 {**common.sources, "stage_progress": "env.observations"})


def _observation_columns(task_env, groups, selections=None) -> dict:
    """Every group's column names; a group read in part (``selections``: group -> column ranges) names its selected
    columns, ``<term>_<k>`` for a term without named columns."""
    manager = task_env.observation_manager
    selections = selections or {}
    result = {}
    for group in groups:
        names = []
        if group in selections:
            for name, term, dims in zip(manager._group_obs_term_names[group], manager._group_obs_term_cfgs[group],
                                        manager._group_obs_term_dim[group]):
                columns = getattr(term.func, "COLUMNS", None)
                names.extend(columns if columns is not None else (f"{name}_{k}" for k in range(dims[-1])))
            names = [names[k] for start, end in selections[group] for k in range(start, end)]
        else:
            for term in manager._group_obs_term_cfgs[group]:
                names.extend(term.func.COLUMNS)
        result[group] = tuple(names)
    return result


def _observation_normalizations(task_env, groups) -> dict:
    """Optional fixed-encoding metadata must describe every term in its group."""
    manager = task_env.observation_manager
    result = {}
    for group in groups:
        values = [getattr(term.func, "NORMALIZATION", None)
                  for term in manager._group_obs_term_cfgs[group]]
        if all(value is None for value in values):
            continue
        if (any(not isinstance(value, str) or not value for value in values)
                or len(set(values)) != 1):
            raise ValueError(f"Observation normalization metadata for {group!r} is inconsistent")
        result[group] = values[0]
    return result


def shared_contract(runner) -> Built:
    from ..scene.friction import friction_contract
    from ..scene.object_density import object_density_contract
    from ..sensing.sensor_model import sensor_model_contract
    from ..mdp.absorbing_failure import absorbing_failure_contract
    from ..mdp.balanced_failure import balanced_failure_contract
    from ..mdp.reference_contact import reference_contact_contract
    from ..mdp.hand_object_geometry import hand_object_geometry_contract
    from ..mdp.object_shape import object_shape_contract
    from ..rl.model.model import STD_CONTRACT
    from ..scene.pd_gains import pd_gain_contract
    from ..scene.arm_friction import arm_friction_contract
    from ..scene.pad_stiffness import pad_stiffness_contract
    from ..sensing.palmar_contract import PALMAR_SURFACE_CONTRACT
    from ..sensing.possession import POSSESSION_RULE

    env = runner.task_env
    state = env.cfg.actions.task_state
    stage_runner = runner._stage_runner if hasattr(runner, "_stage_runner") else type(runner)
    built = stage_runner.build_model_input_contract(runner)
    extension = copy.deepcopy(built.value)
    if "encodings" not in extension or not isinstance(extension["encodings"], dict):
        raise ValueError("The stage model-input contract must provide encodings")
    roles = {}
    sources = {}
    for role in ("actor", "critic"):
        model = getattr(runner.alg, role)
        groups = list(runner.cfg["obs_groups"][role])
        bypass = [group for group in groups if group not in (model.policy_group, "feedforward_command",
                                                            model.exploration_scale_group,
                                                            getattr(model, "policy_block_group", None))]
        columns = _observation_columns(env, bypass, getattr(model, "column_selections", {}))
        roles[role] = {"groups": groups, "latent": latent_layout(model, groups, columns)}
        if getattr(model, "is_recurrent", False):
            roles[role].update(head=head_layout(model, columns), recurrent=model.recurrent_contract())
        normalizations = _observation_normalizations(env, bypass)
        # A term's fixed encoding names a block the model reads raw; a block the model normalizes keeps the model's.
        for block in roles[role]["latent"] + roles[role].get("head", []):
            if block["block"] in normalizations:
                block.setdefault("normalization", normalizations[block["block"]])
        extra = extension.get(role, {})
        if not isinstance(extra, dict) or set(extra) & {"groups", "latent", "head", "recurrent"}:
            raise ValueError("The stage model-input contract cannot override groups, latent, head or recurrent")
        roles[role].update(extra)
        sources[f"model_inputs.{role}.groups"] = f"agent.obs_groups.{role}"
        sources[f"model_inputs.{role}.latent"] = f"env.observations; agent.{role}"
    if set(extension) - {"actor", "critic", "encodings"}:
        raise ValueError("Unknown model-input contract extension keys")
    roles["encodings"] = extension["encodings"]
    sources.update({f"model_inputs.{name}": value for name, value in built.sources.items()})
    table_fields = ("hand_table_allowance_n", "hand_table_sustained_limit_n", "sustained_limit_window_s",
                    "hand_table_instant_limit_n", "hand_table_duration_cost_rate", "hand_table_excess_force_cost_rate",
                    "hand_table_max_cost_rate", "object_table_press_allowance_n", "object_table_press_cost_rate",
                    "object_table_contact_force_n", "table_surface_height_m")
    table = {name: float(getattr(state, name)) for name in table_fields}
    # The object press charge's cap per second (PLAN_D addendum B (a); None: no cap, the stages that leave it at inf).
    # The table backstop (core/sensing/safety.py; None: the per-body sustained / instant rules).
    ema_limit = state.table_force_ema_limit_n
    table["table_force_ema_limit_n"] = None if ema_limit is None else float(ema_limit)
    table["table_force_ema_alpha"] = float(state.table_force_ema_alpha)
    press_cap = float(state.object_table_press_max_cost_rate)
    table["object_table_press_max_cost_rate"] = press_cap if math.isfinite(press_cap) else None
    ending = hand_object_ending_contract(state)
    table.update(hand_object_ending=ending["kind"], hand_object_sustained_limit_n=ending["sustained_force_n"],
                 hand_object_instant_limit_n=ending["instant_force_n"])
    costs = hand_control_cost_entries(state, env.cfg.rewards)
    from ..targets.target_set import load as load_target_set
    target_set = load_target_set(env.cfg.events.reset_scene.params["target_set_path"])
    # The run's whole selection in its requested order (every rank's, also with rank-local targets).
    selection = target_set.select(env.cfg.global_target_ids)
    from ..rl.model.action_mapping import ACTION_DISTRIBUTION_ID

    distribution = getattr(getattr(runner.alg, "actor", None), "distribution", None)
    value = {"control": control_rate_contract(runner),
             "action": {"distribution": getattr(distribution, "CONTRACT_ID", ACTION_DISTRIBUTION_ID),
                        "clip_actions": runner.cfg["clip_actions"],
                        "entropy": getattr(distribution, "ENTROPY_CONTRACT", FEEDFORWARD_ENTROPY_CONTRACT)},
             # The std's kind and cap, and its configured initial values (every block; an init donor's are not taken).
             "exploration": {**copy.deepcopy(STD_CONTRACT), "initial_std": {
                 name: float(value) for name, value in (runner.cfg["actor"].get("distribution_cfg") or {}).items()
                 if name in ("init_std", "net_init_std")}},
             "hand_actuation": {"stops": hand_stops_contract(
                                    state, coupled_side_soft_limits=env.cfg.actions.hand.coupled_side_soft_limits),
                                "feedforward": hand_feedforward_contract(state),
                                "feedforward_scales": hand_feedforward_scales_contract(env)},
             "base_actuation": base_actuation_contract(env.cfg),
             "sensor_model": sensor_model_contract(env.cfg.actions.sensors, env.physics_dt),
             "object_mass": object_density_contract(env.cfg),
             "friction": friction_contract(env.cfg),
             "pd_gains": pd_gain_contract(env.cfg),
             "arm_friction": arm_friction_contract(env.cfg),
             "pad_stiffness": pad_stiffness_contract(env.cfg),
             "hand_control_costs": costs,
             "contact_surfaces": {**copy.deepcopy(PALMAR_SURFACE_CONTRACT), "possession_rule": POSSESSION_RULE},
             "table_rules": table, "objects": dataset_objects_contract(state),
             # The objects' geometry inputs (2026-11-18, in place of the trainable PointNet++ point cloud): the frozen
             # object-shape table (actor and critic) and the actor's per-step hand-object geometry (None without it).
             "object_shape": object_shape_contract(env),
             "hand_object_geometry": hand_object_geometry_contract(env),
             "targets": {"target_set": target_set.digest, "ids": list(selection.target_ids),
                         "content_digests": [target_set.target_digest(slot) for slot in selection.slots]},
             "model_inputs": roles, "potential_discount": float(state.potential_discount),
             "episode_endings": {"failure_settlement": absorbing_failure_contract(env),
                                 "balanced_failure_settlement": balanced_failure_contract(env),
                                 "reference_contact_guidance": reference_contact_contract(env)}}
    sources.update({"control": "env.sim.dt; env.decimation; agent.algorithm.gamma",
                    "action": "agent.actor.distribution_cfg; agent.clip_actions",
                    "exploration": "agent.actor.distribution_cfg",
                    "hand_actuation.stops": "env.actions.hand",
                    "hand_actuation.feedforward": "env.actions.hand (bounded feed-forward accumulator)",
                    "hand_actuation.feedforward_scales": "env.actions.hand.controller; env.scene.robot.actuators",
                    "base_actuation": "env.actions.base / env.actions.arm; env.scene.robot; "
                                      "env.terminations.object_out_of_bounds",
                    "sensor_model": "env.actions.sensors",
                    "object_mass": "env.events.object_density; TargetSet volume_m3 and authored mass properties",
                    "friction": "env.events.friction",
                    "pd_gains": "env.events.pd_gains",
                    "arm_friction": "env.events.arm_friction",
                    "pad_stiffness": "env.events.pad_stiffness",
                    "hand_control_costs.over_limit": "env.rewards.hand_command_over_limit_cost.weight",
                    "hand_control_costs.feedforward_fight": "env.actions.task_state.feedforward_fight_cost_rate",
                    "objects": "env.actions.task_state.object_catalog; env.actions.task_state.target_position_input_scale_m",
                    "object_shape": "env.shape_table_path; env.actions.task_state.object_catalog",
                    "hand_object_geometry": "env.hand_keypoints_path; env.point_token_table_path; env.observations",
                    "targets.ids": "env.targets (env.global_target_ids)",
                    "targets.target_set": "env.target_set",
                    "targets.content_digests": "env.target_set; env.targets",
                    "potential_discount": "env.actions.task_state.potential_discount",
                    "episode_endings.failure_settlement": "env.rewards.absorbing_failure_tail",
                    "episode_endings.balanced_failure_settlement": "env.rewards.balanced_failure_tail",
                    "episode_endings.reference_contact_guidance": "env.rewards.reference_contact_auxiliary"})
    sources.update({f"table_rules.{name}": f"env.actions.task_state.{name}" for name in table})
    if not json_compatible(value):
        raise IncompatibleCheckpoint("Shared contract contains a non-JSON value")
    return Built(value, sources)


# The shared contract's entries that list the configured object catalog in its order: "objects" one identity entry per
# object (object_catalog_contract), "object_shape" and "hand_object_geometry" the object's row name in their tables, at
# the same position; the rest of each entry is global. A playback compares them per object key (playback_catalog_diff).
CATALOG_ENTRIES = ("objects", "object_shape", "hand_object_geometry")
# A catalog entry's digests over its table's rows of the selected objects in their order (PointTokenTable.points_sha256
# / normals_sha256): a resume compares them with the whole contract; a playback, which may play any subset in any order,
# binds the same rows by the table file's digest (table_sha256, global) and each played object's row name (P3 12-20: a
# subset or a reorder was refused on these).
SELECTION_DIGESTS = {"hand_object_geometry": ("points_sha256", "normals_sha256")}


def catalog_by_object(shared: Mapping) -> tuple[dict, dict]:
    """A shared contract's catalog entries as (their global parts, object_key -> {entry: the object's part}): the
    "objects" identity entry and the two tables' row names of each object; the selection digests (SELECTION_DIGESTS)
    belong to neither. Refuses a catalog that repeats an object key or a table whose list is not the catalog's
    length."""
    objects = shared["objects"]
    entries = [] if objects is None else list(objects["objects"])
    keys = [entry["object_key"] for entry in entries]
    if len(set(keys)) != len(keys):
        raise IncompatibleCheckpoint(f"The contract's object catalog repeats object keys: {sorted(keys)}")
    per_object = {key: {"objects": entry} for key, entry in zip(keys, entries)}
    global_parts = {}
    for name in CATALOG_ENTRIES:
        value = shared[name]
        global_parts[name] = None if value is None else {
            key: item for key, item in value.items() if key != "objects" and key not in SELECTION_DIGESTS.get(name, ())}
        if value is None or name == "objects":
            continue
        rows = list(value["objects"])
        if len(rows) != len(keys):
            raise IncompatibleCheckpoint(f"The contract's {name} lists {len(rows)} objects, its catalog {len(keys)}")
        for key, row in zip(keys, rows):
            per_object[key][name] = row
    return global_parts, per_object


def playback_catalog_diff(saved: Mapping, live: Mapping) -> tuple[list[str], list[str]]:
    """A playback's object catalog against its checkpoint's (shared contracts): (the table differences, the "objects"
    entry's differences). Each catalog entry's global part must be equal (the shape and token tables' file digests, the
    input layouts, the position input scale), and every played object must be in the training catalog with the same
    identity entry (asset, geometry and mass digests and values) and the same table rows - looked up by object key, so a
    playback may play any subset of the training objects in any order. Nothing the policy reads depends on an object's
    catalog position: the model drops the policy group's object index column (model._compact_observations), and the
    shape rows and point / normal token tables are the live environment's, built by object name and scale from the
    digest-bound files (the hand-object snapshot's slot indexes that live token table)."""
    saved_global, saved_objects = catalog_by_object(saved)
    live_global, live_objects = catalog_by_object(live)
    tables, objects = [], []
    for name in CATALOG_ENTRIES:
        (objects if name == "objects" else tables).extend(
            contract_diff({name: saved_global[name]}, {name: live_global[name]}, {}))
    absent = sorted(set(live_objects) - set(saved_objects))
    if absent:
        tables.append(f"contract.objects: played objects absent from the training catalog: {absent}")
    for key in sorted(set(live_objects) & set(saved_objects)):
        trained, played = saved_objects[key], live_objects[key]
        for name in CATALOG_ENTRIES:
            if trained.get(name) != played.get(name):
                (objects if name == "objects" else tables).append(
                    f"contract.{name}[{key}]: saved {trained.get(name)!r}, live {played.get(name)!r}")
    return tables, objects


def contract_diff(saved: dict, live: dict, sources: Mapping[str, str], *, skip: Iterable[str] = ()) -> list[str]:
    missing = object()
    skipped = tuple(skip)
    result = []

    def visit(a, b, path):
        if any(path == key or path.startswith(key + ".") for key in skipped):
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                visit(a.get(key, missing), b.get(key, missing), f"{path}.{key}" if path else key)
            return
        if a is not missing and b is not missing and a == b:
            return
        label = path if path.startswith("contract.") else "contract." + path
        hint = max((key for key in sources if path == key or path.startswith(key + ".")), key=len, default=None)
        left = "<missing>" if a is missing else repr(a)
        right = "<missing>" if b is missing else repr(b)
        result.append(f"{label}: saved {left}, live {right}" + (f" (cfg {sources[hint]})" if hint is not None else ""))

    visit(saved, live, "")
    return result


__all__ = ['ARM_ACTUATION_KIND', 'arm_actuation_contract', 'ACTION_DISTRIBUTION_CLASS', 'Built', 'CATALOG_ENTRIES',
           'catalog_by_object', 'playback_catalog_diff', 'SELECTION_DIGESTS', 'CONTROL_RATE_KIND','apply_hand_feedforward_observation_groups', 'base_actuation_contract', 'checkpoint_sha256', 'contract_diff', 'control_rate_contract', 'dataset_objects_contract', 'final_band_model_input_encodings', 'hand_control_cost_entries', 'hand_feedforward_contract', 'hand_feedforward_scales_contract', 'hand_object_ending_contract', 'hand_stops_contract', 'head_layout', 'latent_layout', 'random_open_hand_start', 'shared_contract', 'shared_goal_input_encodings', 'validate_action_configuration', 'validate_actor_distribution', 'validate_hand_feedforward_discard_term', 'validate_hand_feedforward_fight_term']
