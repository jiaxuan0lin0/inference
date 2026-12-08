"""Live AdjustOnTable environment, training and observation-encoding contracts."""

from __future__ import annotations
import math
from dataclasses import asdict
from isaaclab.managers import RewardTermCfg
from manipulation.tasks.functional_grasping.core.checkpoint.shared_contract import (
    Built,
    shared_goal_input_encodings,
    hand_feedforward_contract,
)
from .best_progress import ARMS, CRITIC_COLUMNS as BEST_PROGRESS_COLUMNS, best_progress_contract, gate_record
from .object_safety import SAFETY_CONTRACT
from ...core.checkpoint.start_contract import settled_wrap_start
from ...core.mdp.arm_grasp_heights import generation_parameters as arm_grasp_height_parameters
from ...core.mdp.settled_wrap import WRAP_START_SHARE
from .observations import ReferenceProgressObservation
from .contact_memory import CONTRACT as CONTACT_MEMORY_CONTRACT
from .ladder import (AIRBORNE_LOOSE_HEIGHT_M, AIRBORNE_LOOSE_POSITION_M, AIRBORNE_LOOSE_ROTATION_RAD, COUNTING_POLICY,
                     FINAL_STAGE_TICK, FINAL_STRICT_TICK, LIFT_TARGET_HEIGHT_RANGE_M, LIFT_ROW_ALPHAS, LIFT_ROW_NAMES,
                     START_SOURCE_NAMES, STRICT_ROW_TOTAL, ladder_layout)
from .rewards import LADDER_MILESTONE_WEIGHT
from .course.tolerances import (COURSE_REFERENCE_POSITION_M, COURSE_REFERENCE_ROTATION_RAD, PAD_ANGLE_BAND_RULE,
                                PALM_FINAL_POSITION_M, PALM_FINAL_ROTATION_RAD, LIFT_FULL_RISE_M)
from .observations import ladder_context_columns
from .palm_points import PALM_POINT_NAMES, PALM_POINTS_M, PALM_POINTS_RULE
from .lift import (LIFT_CARRY_WINDOW_S, LIFT_HEIGHT_BAND_M, LIFT_HOLD_RADIUS_M, LIFT_VERIFICATION_WINDOW_S,
                   PUT_BACK_HAND_FORCE_N, PUT_BACK_WINDOW_S, REMAINING_HEIGHT_RANGE)
from manipulation.robots.fr3_sharpa_geometry import FR3_BASE_BODY_NAME, FR3_FLANGE_BODY_NAME
from .preparation import PreparationBounds
from .task_state import course_tolerance_bounds
from ...core.targets.reference_contacts import read_reference_table
from ...core.sensing.reference_direction import DIRECTION_CONTRACT, SAME_SIDE_CONTRACT, SIDE_WITNESS_CONTRACT
from .task_state import FINAL_CERTIFICATE_HOLD_S, POSSESSION_SEMANTICS, SUCCESS_HOLD_S
from .task_state import SIDE_WITNESS_LEVELS
from manipulation.tasks.functional_grasping.core.constants import DISCOUNT
from manipulation.tasks.functional_grasping.core.rl.sapg import POLICY_BLOCK_GROUP
from .hand_nodes import hand_node_contract
from .reference_guidance import contract_record as reference_guidance_contract
from .reference_depth import reference_depth_contract


# The critic's lift context (lift.LiftState.observation; since 11-25 the band is the ladder_context thermometer).
LIFT_CONTEXT_ENCODING = ("episode_rise_dH_over_full_C_the_object_centres_remaining_height_target_minus_z_obj_over_"
                         "full_clipped_minus_1_2_carried_share_object_off_table_hold_window_and_strict_window_runs_over_"
                         "hold_steps_clipped_to_1_P_verification_progress_metric_dH_and_"
                         "remaining_height_running_mean_std_normalized_the_flags_shares_runs_and_records_unnormalized")
# Every environment but the smoothness lanes (core/rl/smoothness_lanes.py) is a PPO training lane; the target sampler and
# the balanced tail read the SAPG leader block's stochastic native hover-start episodes (ladder.START_SOURCE_*); the hand
# mean high-pass replays the smoothness lanes only.
LADDER_EVIDENCE = {
    "lanes": "every_environment_but_the_smoothness_lanes_is_a_ppo_training_lane",
    "sampler_and_tail": "sapg_leader_stochastic_native_hover_start_episodes_from_the_ladders_end_of_step_snapshot",
}
# The in-episode row ladder (ladder.py; PLAN_D 11-26 with its addendum B on plan C's PLAN_C_v2.md); the arm's rows,
# flags, numbers and segments are recorded by content (ladder.LadderLayout.record) next to these rules.
LADDER_RULES = {
    "rows": ("layout_t_two_ladders_a0_contact_the_thumb_pad_and_another_fingers_pad_loaded_every_tick_of_12_full_"
             "control_intervals_sequential_"
             "a1_to_a9_the_effective_reference_depth_d_star_live_depth_where_the_palm_is_within_band_8_else_max_live_"
             "seated_minus_1mm_within_band_j_of_5mm_from_0p2m_a10_the_switch_d_star_le_5mm_or_the_final_grasp_f_"
             "parallel_nested_b0_contact_reference_S2_every_tick_counted_with_the_b_rows_implied_unpaid_by_any_"
             "confirmed_b_row_skipped_after_"
             "ladder_a_b1_to_b9_palm_band_j_and_the_five_pads_"
             "worst_way_angle_band_j_the_hand_loaded_no_reach_recheck_b10_the_final_hold_final_bands_reference_"
             "S2_every_tick_parallel_nested_only_b10_promotes_to_the_lift_rows_every_hold_interval_valid_no_overload_"
             "the_hand_arm_bracket_table_contact_gates_no_row_hold_latch_no_lift_off_row_lift_rows_11_11p2_11p4_11p6_"
             "11p8_after_C_decided_at_row_11_the_0p2s_hold_window_hand_off_the_table_the_object_may_rest_on_it_object_"
             "centre_within_"
             "the_rows_height_tolerance_5p0_4p3_3p6_2p9_2p2cm_of_T_at_b3s_airborne_palm_band_alpha_0_0p2_0p4_0p6_0p8_"
             "pads_final_strict_row_the_same_window_within_1p5cm_at_the_final_band_strictly_sequential_each_its_own_"
             "window_a_put_back_returns_to_row_11_C_re_earned_the_paid_rows_kept_a_redone_row_unpaid"),
    "hold": ("per_row_counters_c_k_of_the_counting_set_from_the_interval_maxima_nan_propagating_validity_per_enabled_"
             "error_and_the_tick_conjunctions_accumulated_in_the_physics_tick_parallel_nested_segments_contact_rows_and_"
             "window_rows_sequential_the_switch_counted_only_in_ladder_a_after_a0_a_completing_"
             "interval_never_counts_for_a_new_segment_zero_at_every_episode_start"),
    "state": ("h_confirmed_rows_0_to_K_current_row_min_h_plus_1_K_counts_N_by_K_confirmed_paid_bit_masks_start_row_h0_"
              "a0s_start_window"),
    "counting": COUNTING_POLICY,
    "event": ("once_per_control_step_in_the_success_termination_after_time_out_overloads_out_of_bounds_failure_step_"
              "freezes_h_c_masks_windows_pays_0_snapshot_fresh_interval_the_deepest_counting_row_at_12_confirms_then_its_"
              "anchor_a0_the_depth_rows_its_interval_meets_the_switch_b0_and_the_b_rows_by_geometry_unpaid_counts_up_to_"
              "it_restart_deeper_rows_keep_theirs_the_lift_rows_and_12_on_the_step_start_windows_one_per_step_a_rows_"
              "run_restarts_on_entering_it_a_time_out_step_pays_a_completed_confirmation"),
    "milestone": ("15_per_unit_every_row_a_hold_completion_confirms_from_h_plus_1_its_flat_units_table_rows_0p5_the_"
                  "a0_held_from_the_start_nothing_anchored_and_start_scanned_rows_nothing_the_final_hold_"
                  "50_over_15_each_lift_row_1_row_12_100_spread_over_its_12_hold_steps_best_so_far_kept_on_every_"
                  "ending"),
    "start": ("native_h_h0_the_start_scan_of_the_start_pose_forward_kinematics_no_contact_no_hold_unpaid_reachable_d_"
              "star_le_5mm_supported_geometric_t0_the_highest_b_row_by_palm_pad_bands_else_the_switch_otherwise_a0_"
              "its_depth_rows_anchored_at_its_confirmation_a0s_start_window_open_a0_held_from_the_first_interval_"
              "passed_unpaid_restore_h_"
              "h0_donor_h_of_the_frame_le_the_final_hold_rows_passed_unpaid_window_closed_every_count_0"),
    "clocks": "the_success_hold_restarts_on_entering_row_11_only_whole_episode_best_records_kept",
    "switch": ("no_shaping_settlement_the_best_so_far_gates_read_the_new_row_in_the_same_steps_reward_phase_the_"
               "guidance_window_the_step_start_row_the_switch_installs_ladder_bs_quantities_unpaid"),
    "episode": "15s_ends_at_the_strict_row_time_out_overloads_out_of_bounds_time_out_minus_5_every_raw_horizon_bit",
    "critic": ("h_over_K_d_over_K_c_d_over_12_d_the_deepest_hold_row_this_interval_met_target_row_min_d_plus_1_K_stage_"
               "progress_palm_position_rotation_where_palm_gated_pad_gate_pad_way_angle_d_star_where_depth_gated_raw_"
               "the_d_star_closeness_the_switch_flag_actor_reads_no_row_counts_of_rows_h_plus_1_to_d_minus_1_not_"
               "shown"),
    "hold_attempts": ("logged_per_training_lane_and_hold_row_start_0_to_1_completion_where_paid_at_the_boundary_"
                      "break_other_contact_geometry_censored_time_out_failure_break_rate_broken_over_broken_plus_"
                      "completed"),
    "success_hold_record": ("accrues_with_reference_possession_on_the_rows_with_a_contact_gate_hand_load_or_S2_and_"
                            "from_the_final_hold_row"),
    "reference_hold": ("the_clock_of_control_intervals_qualifying_the_switch_while_it_counts_in_ladder_a_supported_"
                       "geometric_saturating_at_0p2s_a_two_way_level"),
    "reach_duration": ("the_clock_of_control_intervals_with_d_star_le_5mm_or_the_final_grasp_supported_geometric_and_"
                       "clear_extended_only_resting_clearance_le_1cm_every_tick_else_paused_reset_by_a_failing_interval_"
                       "through_the_guidance_window_saturating_at_1s_a_two_way_level"),
    "sources": list(START_SOURCE_NAMES),
}
# main0 (11-14): the lift contract below on main's course, whose first stage is the Contact entry (stage 0, 0afeee8);
# its revision names the port, so no checkpoint of either line resumes on it.
# main0v3 (11-14): the reference rows are the TargetSet's v3 table (a448410, user 11-10 "直接换成v3，统一用v3"): the direction
# condition, R and Q_new read it, and the block records its sha256.
# newsapg_main0v3 (11-14): the same lift contract on exp/main0-newsapg-v3ref-20261114 (main0 + the new SAPG structure,
# checkpoint schema 10, 8e24031's hover-start ramp, the base's port of a448410); its revision names the port.
# The stage >= 11 contract revision (N8, 11-11: C0 -> C -> P, the direction condition, R, Q_new, H; SPEC
# n8_design_20261111; T: the preparation bands; H10, 11-12: the ten airborne-hold levels, G_EXPLORATION_SPEC items 4-8;
# H10N11, 11-12: H10 plus N11n v2's guidance - from the frozen stage 11 on (the airborne levels 12.0-12.9 included) the
# recall auxiliary is replaced by the kept-endpoint hand-patch guidance K, live until C and held from C -
# core/mdp/reference_contact.py). A checkpoint or pool record of another revision does not resume.
# h10n11_side_hz60_baseline (11-17): that contract (with the side package, exp/side-lift-20261115) merged into the 60 Hz
# one-run baseline: P, the lift-off, the carried share and H as 50 ms of physics ticks, no evaluation lanes.
# h10n11_side_hz60_unified_c (11-17, UNIFIED_PAYMENT_SPEC / PORT_77D_SPEC): the same with C paying 7.5 + 7.5 m_C instead
# of a flat 22.5 (LIFT_MILESTONES); a checkpoint of the baseline revision does not resume.
# h10n11_side_hz60_unified_c_height_levels (11-19, "直接去掉12.0，把12.1变成11.1 11.2 ... 12.0作为终点"): stage 11's P is
# the lift-off, then the nine height levels 11.1 ... 11.9 and the final 12.0, every one holding at the episode's height
# at the old 12.0 ... 12.9 bands and the final band; every height level's endpoint is its next level's hold (course v51).
# h10n11_side_hz60_unified_c_height_levels_rise_from_liftoff (11-20, "比如要抬起5cm，这个5肯定从一开始输入吧，不可能中途切换的啊",
# "高度我们选取手的高度你要桌面要物体啥的是干嘛，不过我们更应该选取机械臂末端的高度可能可以泛化到不同的上面好一点", "还是用能固定在机械臂上的
# 好", "从stage0就可以开始做随机初始化了"): every episode of every stage draws its rise H, the actor reads it from the first
# step with the virtual FR3 link8's height; the rise is that height over its height at the episode's first lift-off
# (lift.py).
# h10n11_side_hz60_unified_c_height_levels_rise_from_liftoff_fr3_link8 (11-20, the FR3-mounted hand): the end effector is
# the real fr3_link8 over fr3_link0 (the actor's from the delayed proprioception), H ~ U[5, 15] cm.
# h10n11_side_hz60_unified_c_height_levels_absolute_fr3_link8_height_over_the_grasp_height (11-20, "相对于抓好时候的末端上方
# 1-15cm，比如我这个物体抓好了的时候已经末端高度是10，那我给输入就给11-25这样"): the command is the absolute link8 height above the
# base H_abs = z_grasp + U[1, 15] cm (z_grasp: the reference grasp at the settled orientation and dh, precomputed), the
# actor reads H_abs / 1 m; the holds need |z_ee - H_abs| within the band; no lift-off height reference.
# early_lift_final_stage_11 (11-22, "把高度这个引导从最开始就纳入，这样可能还反而省掉从stage11到stage13", "stage12直接改名11了",
# "现在我们是允许掉落之后重新调整"): the ladder ends at the final stage 11 (the old 12.0: C -> P -> the canonical-final-band
# airborne hold at H_abs; no stage 11.0, no height levels); the two-sided height potential carried / (1 + |z_ee - H_abs| /
# 1 cm) at every stage ("还有你越抬越高给奖励干嘛，我们要的是恰好那个高度给的最多然后往两边一定容差下降啊"); every success ends its
# episode at its moment (a same-day 2 s post-success window was removed: "成功后别给时间接着弄"), a success with a failure on
# its step is a failure; no drop ending and no table-return cost at any stage.
# (Until 11-23: LIFT_REVISION = "early_lift_final_stage_11_two_sided_height_potential_every_stage_legal_success_no_drop_20261122".)
# exp/fr3-nodes-20261123 (user 11-23): the 10-stage course (stages 1-10 geometric bands shared by the palm and every
# finger node, S2 only at stage 10) before the final stage 11, whose C0 / C / P / airborne hold are unchanged.
# (Until 11-24: LIFT_REVISION = "ten_stage_geometric_palm_and_node_bands_s2_at_10_final_stage_11_no_reference_contact_20261123".)
# The final-stage split (SPEC_final_split of feat/fr3-next-20261123, b0938ebe / fcec8076, ported 11-24; "最终阶段拆成两步，先在
# 任意高度用最终抓姿保持住，再要求 H ±1 cm"): stage 11 = the canonical final grasp held off the table for 0.2 s at any height,
# stage 12 = the same at H_abs +- 1 cm; P pays 0, no carried-weight record, the final stage's height through a best-so-far
# progress after C (no height potential there).
# The ladder (plan B, 11-25): bands 11 and 12 are the split's stages 11 and 12 inside every episode; C is band 11's unpaid
# gate (no m_C); the band pays 15 (ladder.py).
# Plan C (11-25): rows 11 / 12 carry B3's K again (reference_guidance.py, live from row 11 until C, held from C) and a
# restore may start at row 11 (a final-hold donor).
# (Until PLAN_D: LIFT_REVISION = "plan_c_rows_11_12_any_height_hold_then_at_the_height_C_unpaid_gate_height_kept_at_row11_
# shared_progress_record_K_at_11_12_restore_at_row_11_20261125".)
# PLAN_D (11-26, with addendum B): P its own row (7.5); after C B3's load record (weight 3); the height on the object's
# centre - one potential on every row, one-sided up to start + dH before C, re-anchored to z_obj(C) + dH and two-sided
# after it, row 12's band and the actor's command on the same target; no table-return cost; a restore may start at P.
# BSF (11-27, best_progress.py): the height shaping is the best-so-far object height error |z_obj - T| on every row
# (two-sided from the start; its best rebased at C's re-anchor), no potential.
# (Until 11-27: LIFT_REVISION = "plan_d_P_row_load_record_object_centre_height_one_sided_before_C_reanchored_two_sided_
# after_actor_object_target_command_no_return_cost_restore_at_P_20261126", then "bsf_P_row_load_record_object_centre_
# height_error_best_so_far_rebased_at_C_reanchor_actor_object_target_command_no_return_cost_restore_at_P_20261127".)
# BSF clamp (11-27, the user): no lift-off row P; C at row 11; B3's airborne lift rows 11 ... 11.8 (palm band alpha 0
# ... 0.8, height tolerance 5.0 ... 1.8 cm, the object and the hand off the table, each its own 0.2 s window) before row
# 12 (1 cm, the final band; 100 spread over its hold); no dense height term (the best-so-far height progress only).
# Lift v2 (11-28, the user's decisions on LIFT_SUPPORT.md): the exact target T = z_obj(C) + dH stored once at C from the
# true centre height, the actor reads T minus its own noisy height; height tolerances 5.0 / 4.3 / 3.6 / 2.9 / 2.2 / 1.5
# cm; dH ~ U(10, 30 cm); no load record and no table-unloading term; table support in every lift row; no drop ending,
# a put-back (the object on the table, no hand force, 50 ms) returns the episode to row 11 (C re-earned, T, the height
# record and the paid rows kept, a redone row unpaid); since 11-30 the linear height level from C, the success time
# bonus and the first C's certificate (best_progress.py; until then
# "..._object_centre_height_error_best_so_far_from_C_while_held_restore_at_row_11_20261128").
# (Until 11-28: LIFT_REVISION = "bsf_clamp_no_P_C_at_row_11_b3_airborne_lift_rows_11_to_11p8_alpha_bands_height_5_to_
# 1p8cm_object_and_hand_off_table_sequential_row_12_1cm_final_band_100_spread_no_dense_height_load_record_object_centre_
# height_error_best_so_far_rebased_at_C_restore_at_row_11_20261127".)
LIFT_REVISION = ("lift_v2_no_P_C_at_row_11_exact_target_T_stored_at_C_true_centre_actor_T_minus_its_measured_height_"
                 "b3_airborne_lift_rows_11_to_11p8_alpha_bands_height_5p0_to_2p2cm_table_support_hand_off_table_"
                 "sequential_row_12_1p5cm_final_band_100_spread_T_base_plus_H_25_to_35cm_from_the_start_no_load_"
                 "record_no_table_unloading_"
                 "no_drop_ending_put_back_to_row_11_redo_unpaid_height_best_so_far_15_per_full_rise_T_minus_z_C_"
                 "from_the_first_"
                 "C_while_held_with_its_funded_claw_back_no_support_rule_in_the_lift_phase_a_centre_5mm_below_the_top_ends_the_episode_guidance_"
                 "while_held_first_C_certificate_7p5_restore_at_row_11_twoladder_20261130e")
# Plan C 5.4 (the user 11-25: "先照抄"): B3's K side_aware_v1 at rows 11 / 12, l 2 cm (the user 11-25: B3's 1 cm is
# within the noise), live to the episode's end - no lock at C (the user 11-25, b2: small in-air adjustments are fine,
# only large ones are to be avoided).
LIFT_CONTACT_GUIDANCE = "b3_K_side_aware_v1_rows_11_12_l_2cm_live_every_control_step_no_C_lock_best_so_far_score"
# The final stage's hold windows (lift.LiftState.judge_windows, the split): the last 48 physics ticks at a control boundary.
LIFT_HOLD_TICK = ("last_48_physics_ticks_at_a_control_boundary_from_the_tick_after_C_physical_S2_table_support_allowed_"
                  "hand_side_off_the_table_le_the_5n_allowance_the_object_centre_within_the_rows_height_tolerance_of_"
                  "its_target_the_grasp_at_the_rows_palm_band_lift_rows_airborne_alpha_band_row_12_final_band_palm_"
                  "within_the_hold_radius_of_the_windows_first_frame_every_tick")
# C0, C and P (lift.py, preparation.py).
LIFT_PREPARATION = ("final_stage_preparation_band_pose_hand_reference_possession_direction_condition_same_side_rule_"
                    "before_C_every_physics_tick_for_the_certificate_hold_on_the_table_or_in_the_air_hand_side_table_"
                    "contact_no_condition")
LIFT_TRIGGER = "C_at_the_first_control_boundary_whose_current_uninterrupted_C0_window_qualifies"
LIFT_VERIFICATION = ("every_physics_tick_of_one_entire_verification_window_of_whole_control_steps_after_the_boundary_"
                     "publishing_C_grasp_held_with_direction_object_off_the_table_first_window_from_the_step_"
                     "beginning_at_that_boundary_a_failing_tick_restarts_it_at_the_next_step_start_decided_at_its_last_"
                     "boundary_no_rolling_window")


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


def validate_adjustontable_success_hold_configuration(state) -> None:
    if state.final_certificate_hold_s != FINAL_CERTIFICATE_HOLD_S:
        raise ValueError(
            f"AdjustOnTable requires final_certificate_hold_s={FINAL_CERTIFICATE_HOLD_S!r}"
        )
    if state.success_hold_s != SUCCESS_HOLD_S:
        raise ValueError(f"AdjustOnTable requires success_hold_s={SUCCESS_HOLD_S!r}")


def validate_adjustontable_observation_configuration(state) -> None:
    validate_rotation_direction_delta(state.goal_rotation_smoothing_rad)
    validate_radial_position_delta(state.goal_position_smoothing_m)


def build_training_contract(runner) -> Built:
    return Built(
        {
            "ladder_evidence": dict(LADDER_EVIDENCE),
            "continuation_pool": asdict(runner._continuation_pool.cfg),
            "continuation_pool_memory": runner._continuation_pool.memory_contract(),
            "hand_command_smoothness": runner.alg.hand_command_smoothness.contract(),
            "advantage_scale": runner._advantage_scale.contract(),
            "gamma": runner.alg.gamma,
            "lambda": runner.alg.lam,
            # Rank-local (stages/adjustontable/rank_local.py): the world size and the per-rank target and grasp counts
            # fix the rank shards and the log's per-target block (padded to max_local_targets, its per-grasp table to
            # max_local_grasps); a resume needs the same, a playback (one process, any layout) does not read it.
            "rank_local": {**runner.rank_layout,
                           "sampler_pool_and_rows": "per_rank_shard_and_rows_file_per_save_point_in_rank_shards",
                           "log": "one_gather_object_per_update_pickled_status_times_extras_and_padded_per_target_parts"},
        },
        {
            "ladder_evidence": "stages.adjustontable.contract.LADDER_EVIDENCE; stages.adjustontable.ladder",
            "continuation_pool": "agent.continuation_pool",
            "continuation_pool_memory": "stages.adjustontable.continuation_pool.burn_in; agent.continuation_pool",
            "hand_command_smoothness": "agent.hand_command_smoothness",
            "advantage_scale": "agent.advantage_scale; stages.adjustontable.advantage_scale",
            "gamma": "agent.algorithm.gamma", "lambda": "agent.algorithm.lam",
            "rank_local": "env.object_shards; env.global_target_ids",
        },
    )


def build_model_input_contract(runner) -> Built:
    common = shared_goal_input_encodings(runner)
    encodings = {
        **common.value,
        "goal_progress": {
            "kind": "reference_progress",
            "encoding": "linear_01_tanh_tails_fixed_0p2m_pi_reference_from_reset",
            "minimum_position_span_m": ReferenceProgressObservation.MINIMUM_POSITION_SPAN_M,
            "minimum_rotation_span_rad": ReferenceProgressObservation.MINIMUM_ROTATION_SPAN_RAD,
        },
        "goal_progress_statistics": True,
        "stage_progress": {
            "final_band_hand": ("worst_gate_node_way_and_angle_against_the_final_node_band_from_their_values_at_the_"
                                "first_valid_tick"),
        },
        "critic_context": "fraction_of_the_environment_horizon_and_force_over_force_plus_scale",
        "contact_stage_context": "success_hold_fraction_the_clock_restarts_on_entering_row_11_unnormalized",
        "ladder_context": {"columns": list(ladder_context_columns(_layout_of(runner))),
                           "encoding": ("h_over_K_d_over_K_c_d_over_12_and_the_target_row_min_d_plus_1_K_b3_stage_"
                                        "progress_of_palm_position_rotation_pad_gate_pad_way_angle_width_previous_rows_"
                                        "limit_minus_this_rows_row_0_the_s0_to_band_1_step_a_contact_row_after_row_0_"
                                        "its_predecessors_width_rows_after_the_final_hold_zero_width_constant_1_pad_"
                                        "columns_zero_without_the_pad_gate_unnormalized")},
        "contact_memory_context": "physical_S2_qualified_hold_fraction_grace_fraction_unnormalized",
        "fall_clawback_context": "signed_claw_back_balance_S_over_100_post_lstm_zero_without_the_claw_back_unnormalized",
        "best_progress_gap": {"columns": list(BEST_PROGRESS_COLUMNS),
                              "encoding": ("per_quantity_the_regress_behind_the_episode_best_q_minus_B_lower_better_B_"
                                           "minus_q_higher_better_0_pending_gate_closed_or_nonfinite_a_frozen_"
                                           "quantitys_current_value_then_per_quantity_B_0_pending_then_the_scalar_"
                                           "quantities_set_bits_one_per_finger_family_then_the_seated_exposures_"
                                           "x_f_x_p_0_nonfinite_raw_unnormalized")},
        "lift_command": ("T_minus_the_objects_centre_height_over_0p3m_clamped_minus_1_2_T_the_robot_base_plus_H_"
                         "fixed_for_the_episode_the_actor_its_measured_height_the_critic_copy_the_simulated_one_column_"
                         "running_mean_std_normalized_actor_and_both_critic_copies"),
        "lift_context": LIFT_CONTEXT_ENCODING,
        "hand_joint_reading": ("critic_only_measured_hand_joint_rad_unclamped_the_hand_object_forward_kinematics_input_"
                               "running_mean_std_normalized"),
        "hand_object_geometry_true": ("critic_only_hand_object_token_snapshot_of_the_simulated_state_read_by_the_"
                                      "critics_own_hand_object_attention"),
    }
    return Built(
        {"encodings": encodings},
        {"encodings": "env.observations; stages.adjustontable.observations"},
    )


A_REFERENCE = {
    "source_commit": "989385e75ea884bff0438d843c3a9de33c54d9d7",
    "recipe": "rbp_contact_guidance_20261027/A",
    "closure_guidance": "disabled", "closure_required": False,
}


def table_ending_contract(state) -> str:
    """The hand/table ending (core/sensing/safety.py): core's per-body rule, or with table_force_ema_limit_n the total
    hand-and-arm table force's per-tick EMA at or above it (its limit and weight in the table rules)."""
    if state.table_force_ema_limit_n is None:
        return SAFETY_CONTRACT["hand_table"]
    return "ema_alpha_of_the_total_hand_and_arm_table_force_ge_the_limit_or_a_nonfinite_sample"


def validate_tabletop_goal_configuration(state):
    # Table support is allowed. This validates the on-table physical acceptance rule.
    expected = {"hand_table_allowance_n": 5.0, "object_table_press_allowance_n": 5.0,
                "final_position_tolerance_m": PALM_FINAL_POSITION_M,
                "final_rotation_tolerance_rad": PALM_FINAL_ROTATION_RAD,
                "final_hand_rms_tolerance_rad": .1,
                "final_hand_joint_tolerance_rad": (math.radians(10.),) * 22}
    for name, value in expected.items():
        if getattr(state, name) != value:
            raise ValueError(f"AdjustOnTable requires {name}={value!r}")


# Parameters that seed a continued run's schedule instead of defining a reward: a resume passes the balanced failure
# settlement's logged g / c_hat (core/mdp/balanced_failure.py, not checkpointed), so they may differ from the recipe.
SCHEDULE_SEED_PARAMS = {"balanced_failure_tail": ("initial_g", "initial_cost_rate")}
# Parameters that select a recorded variant of a term (exp/side-lift-20261115; none since the reference-contact term
# was removed, 11-23).
VARIANT_PARAMS = {}


def validate_reward_configuration(env):
    from .rewards import AdjustOnTableRewardsCfg
    expected = AdjustOnTableRewardsCfg()
    actual = {k: v for k, v in vars(env.cfg.rewards).items() if isinstance(v, RewardTermCfg)}
    reference = {k: v for k, v in vars(expected).items() if isinstance(v, RewardTermCfg)}
    if list(actual) != list(reference):
        raise ValueError("AdjustOnTable reward order differs from A")
    for name, term in reference.items():
        live = actual[name]
        function_matches = live.func is term.func or (
            isinstance(term.func, type) and isinstance(live.func, term.func)
        )
        seeds = SCHEDULE_SEED_PARAMS.get(name, ()) + VARIANT_PARAMS.get(name, ())
        live_params = {key: value for key, value in live.params.items() if key not in seeds}
        recipe_params = {key: value for key, value in term.params.items() if key not in seeds}
        if live.weight != term.weight or live_params != recipe_params or not function_matches:
            raise ValueError(f"AdjustOnTable reward differs from A: {name}")


def validate_adjustontable_training_configuration(train_cfg, task_env):
    from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

    state = task_env.cfg.actions.task_state
    # PLAN_D D3 (every selected target with two validated reference fingers) is checked per rank inside the runner's
    # _build_runtime (AdjustOnTableRunner.after_smoothness), so a rank's failure meets the others at the setup
    # agreement (stage 2: a rank holds its own objects' targets only).
    validate_adjustontable_observation_configuration(state)
    validate_adjustontable_success_hold_configuration(state)
    validate_tabletop_goal_configuration(state)
    validate_reward_configuration(task_env)
    if state.potential_discount != DISCOUNT or train_cfg.get("algorithm", {}).get("gamma") != DISCOUNT:
        raise ValueError(f"AdjustOnTable requires the PPO gamma (and the task state's discount) {DISCOUNT}")
    if state.target_pose_cost_rate != 0.0:
        raise ValueError("AdjustOnTable requires target_pose_cost_rate=0")
    if "obs_groups" in train_cfg:
        feedforward = ["feedforward_command"] if hand_feedforward_contract(state) is not None else []
        actor = ["policy"] + feedforward + ["lift_command", "object_shape", "hand_object_geometry"]
        # The critic reads the simulated-state copies of the actor's measured groups, the sensing draws and the
        # randomized physics (core/rl/runner_cfg.configure_true_state_critic), and the actor's sensing-dependent
        # columns of the measured groups as the actor reads them (configure_measured_critic); the frozen object shape
        # and, through its own attention readout, the hand-object snapshot of the simulated state (never the actor's
        # measured snapshot).
        critic = (["policy_true"] + feedforward
                  + ["lift_command_true", "grasp_critic_context", "contact_stage_context", "ladder_context",
                     "contact_memory_context", "fall_clawback_context", "best_progress_gap", "lift_context",
                     "final_band_pose_progress",
                     "final_band_hand_progress", "object_shape", "policy", "lift_command",
                     "hand_joint_reading", "sensor_context", "physics_context", "hand_object_geometry_true"])
        block = [POLICY_BLOCK_GROUP] if train_cfg.get("sapg") is not None else []
        # The D2 actor also reads its split head's state (outside its trunk; core/rl/model/d2.py).
        from ...core.checkpoint.shared_contract import D2_ACTOR_CLASS
        from ...core.rl.model.d2 import SPLIT_GROUP
        split = [SPLIT_GROUP] if train_cfg.get("actor", {}).get("class_name") == D2_ACTOR_CLASS else []
        if train_cfg["obs_groups"] != {"actor": actor + split + block, "critic": critic + block}:
            raise ValueError("AdjustOnTable observation groups differ from A")


def _layout_of(runner):
    """The run's ladder layout (ladder.ladder_layout) from its task-state configuration: the arm and its rows by
    content, so a checkpoint of another arm (of the same width or not) is refused."""
    state = runner.task_env.cfg.actions.task_state
    return ladder_layout(state.ladder_layout, course_tolerance_bounds(state))


# The FR3 starts (rule 甲, user 11-27: "每个物体的每个grasp都有百分之50"; core/mdp/reset.py _sample_start_type_and_slots,
# core/mdp/arm_reset.py): per reset the grasp first, among all of the object's grasps by the sampler's probabilities
# (per (object, grasp), user 11-26), then the start-type coin independent of the grasp - near with the wrap share,
# hover otherwise and always for a grasp without a near-capable row - then the placement as a random initialisation
# from the v6 arm start table (core/mdp/arm_starts.py): near - one of the grasp's near-capable rows uniformly (user
# 11-26: not by their pair counts), then one of that row's (orientation, level) pairs of both kinds uniformly, then one
# of its cells; the composite placed there and the arm solved at its palm, jittered else the cell centre else a hover
# cell of the row - or hover - one of the grasp's rows uniformly, then one of its hover cells.
FR3_START_KIND = "fr3_v6_arm_start_table_the_grasp_then_its_near_coin_then_a_near_mode_pair_and_cell_or_a_hover_mode_cell"
START_TYPE_RULE = ("per_reset_the_grasp_by_the_sampler_among_all_the_objects_grasps_then_an_independent_coin_near_with_"
                   "wrap_share_on_a_grasp_with_a_near_capable_row_else_hover")
NEAR_DRAW_RULE = ("uniform_over_the_grasps_near_capable_rows_then_uniform_over_the_rows_orientation_level_pairs_"
                  "both_kinds_then_uniform_over_the_pairs_cells_composite_at_rest_height_plus_spawn_plus_lift_arm_ik_"
                  "at_its_palm_jittered_else_centre_else_a_hover_cell_of_the_row")
HOVER_DRAW_RULE = ("uniform_over_the_grasps_rows_then_uniform_over_the_rows_hover_cells_stable_orientations_on_the_table_"
                   "jittered_in_the_cell")


def _fr3_start(params) -> dict:
    """The FR3 start record: the settled-pose bank and hover parameters (settled_wrap_start; no wrap table), the start
    type and the v6 arm start table's draws (the table's sha256 and cell rule: the arm actuation contract's starts)."""
    from ...core.mdp.arm_starts import ARM_START_TABLE_VERSION

    start = settled_wrap_start(params, kind=FR3_START_KIND, wrap_share=WRAP_START_SHARE)
    start.update({"kind": FR3_START_KIND, "near_share": float(WRAP_START_SHARE), "start_type": START_TYPE_RULE,
                  "arm_start_table_version": ARM_START_TABLE_VERSION, "near_draw": NEAR_DRAW_RULE,
                  "hover_draw": HOVER_DRAW_RULE})
    return start


def build_stage_contract(runner):
    cfg = runner.task_env.cfg
    state = cfg.actions.task_state
    start = _fr3_start(cfg.events.reset_scene.params)
    weights = {name: term.weight for name, term in vars(cfg.rewards).items() if isinstance(term, RewardTermCfg)}
    # The gates' possession (task_state.POSSESSION_SEMANTICS_VALUES), recorded from the value itself (side-realized gates
    # at bands 11 and 12 by default; the identity gates v2 the plain rules); a side-realized semantics also records its
    # levels and the side test (exp/side-lift-20261115).
    witnesses = {}
    if state.possession_semantics != POSSESSION_SEMANTICS:
        witnesses = {"possession_witnesses": {"levels": SIDE_WITNESS_LEVELS[state.possession_semantics],
                                              "side_test": dict(SIDE_WITNESS_CONTRACT),
                                              "pool": "stored_side_realized_bits_at_the_restored_rows_witnesses"}}
    return Built({
        "reference": A_REFERENCE,
        "possession": state.possession_semantics,
        **witnesses,
        "start": start,
        "success_holds": {"band_10_and_C0_hold_s": state.success_hold_s,
                          "final_certificate_hold_s": state.final_certificate_hold_s,
                          "band_11": LIFT_PREPARATION,
                          "early_final": "same_final_pose_hand_S2_0p2s_at_every_band",
                          "episode_timeout_s": cfg.episode_length_s},
        # The best-so-far shaping (best_progress.py, the user 11-27): every quantity, its rate, gate and coupling, the
        # arm rows and the rules; the node files and the rope value by content (hand_nodes.hand_node_contract); K's
        # score (reference_guidance.contract_record).
        "reward": {"weights": weights, "shaping": best_progress_contract(runner.task_env),
                   "shaping_arm": {"name": state.shaping_arm, "gates": gate_record(_layout_of(runner), state.shaping_arm)},
                   "hand_nodes": hand_node_contract(state),
                   # The table force cost (table_force_cost.py, the user 12-01).
                   "table_force_excess": {"cap_n": float(state.table_force_excess_cap_n),
                                          "bodies": "hand_and_arm_bracket_table_force_sensors",
                                          "rule": "per_physics_tick_max_over_bodies_of_the_measured_table_force_minus_"
                                                  "the_cap_positive_part_mean_over_the_control_steps_ticks"},
                   "contact_memory": CONTACT_MEMORY_CONTRACT,
                   "replay": ("restore_continues_the_donor_at_its_frames_donor_h_rows_passed_unpaid_then_installs_the_"
                              "best_so_far_ledger_at_the_restored_state_unpaid"),
                   "kept_score": reference_guidance_contract(runner.task_env)},
        # The lift (lift.py; 11-10 / N8 11-11 / 11-22 / the ladder 11-25): the height potential at bands 1-10, bands 11 /
        # 12's C0 -> C -> hold windows; no handover to a Grasp stage.
        "lift": {"revision": LIFT_REVISION,
                 "reference": ("the object centre's target T = the robot base's height + H, H ~ U(range), bound at "
                               "every start and fixed for the episode, world z; the first C stores T - z_obj(C) (the "
                               "height record's normaliser). The actor reads (T - its measured z_obj) / full rise, the critic's copy the "
                               "simulated z_obj. Diagnostic: z_grasp = max(z_ref, z_legal), link8's reference-grasp "
                               "height, and rise = link8 - z_grasp"),
                 "command": {"actor": "T_minus_the_estimators_object_height_over_the_full_rise_clamped_minus_1_2",
                             "critic_true_copy": (
                                 "T_minus_the_simulated_object_height_over_the_full_rise_clamped_minus_1_2"),
                             "full_rise_m": LIFT_FULL_RISE_M, "clamp": list(REMAINING_HEIGHT_RANGE)},
                 "grasp_height": arm_grasp_height_parameters(),
                 "height_rule": ("row_12_hold_abs(z_obj_centre - (z_obj_centre(C) + dH)) <= band_every_tick; "
                                 "rise = link8_height - z_grasp_diagnostic"),
                 "end_effector": {"body": FR3_FLANGE_BODY_NAME, "height_over": FR3_BASE_BODY_NAME,
                                  "rules": "simulated", "actor": "delayed_proprioception"},
                 "final_stage_tick": FINAL_STAGE_TICK,
                 "target_height_above_base_range_m": list(LIFT_TARGET_HEIGHT_RANGE_M),
                 "final_strict_tick": FINAL_STRICT_TICK,
                 "bands": ("rows_below_11_no_height_condition_row_11_C0_C_then_each_lift_row_its_window_at_its_height_"
                           "tolerance_and_airborne_palm_band_row_12_the_window_within_1p5cm_at_the_final_band"),
                 "height_tolerances_m": [row.window_height_m for row in _layout_of(runner).rows
                                         if row.kind in ("lift", "strict")],
                 "lift_rows": {"names": list(LIFT_ROW_NAMES), "alphas": list(LIFT_ROW_ALPHAS),
                               "airborne_loose": [AIRBORNE_LOOSE_POSITION_M, AIRBORNE_LOOSE_ROTATION_RAD,
                                                  AIRBORNE_LOOSE_HEIGHT_M],
                               "rule": "limit_final_plus_1_minus_alpha_times_loose_minus_final_pads_final",
                               "payment": "15_each_once", "strict_total": STRICT_ROW_TOTAL},
                 "rise": "every_native_episode_draws_the_height_uniformly_once_a_restore_keeps_the_stored",
                 "episode": "ends_at_band_12",
                 "preparation": LIFT_PREPARATION,
                 "direction": dict(DIRECTION_CONTRACT),
                 "same_side": dict(SAME_SIDE_CONTRACT),
                 "reference_table_sha256": read_reference_table(cfg.events.reset_scene.params["target_set_path"])[1],
                 "verification": LIFT_VERIFICATION,
                 "verification_window_s": LIFT_VERIFICATION_WINDOW_S,
                 "preparation_bands": PreparationBounds.from_final(course_tolerance_bounds(state)).contract(),
                 "off_table": {"object_table_normal_magnitude_le_n": state.object_table_contact_force_n,
                               "hand_table": "the_lift_windows_need_the_hand_side_off_the_table_le_the_allowance",
                               "object_must_touch_the_table_before_C": False},
                 "tick": LIFT_HOLD_TICK,
                 "hold_radius_m": LIFT_HOLD_RADIUS_M,
                 "height_band_m": LIFT_HEIGHT_BAND_M,
                 "carry": "object_off_the_table_and_physical_S2_any_fingers_through_the_carry_window_every_stage_no_C",
                 "lift_off": "the_episodes_first_carry_latched_gates_the_pool_only",
                 "carry_window_s": LIFT_CARRY_WINDOW_S,
                 "trigger": LIFT_TRIGGER,
                 "milestones": ("C_the_gate_of_the_lift_windows_its_first_one_7p5_once_the_lift_certificate_term_"
                                "each_lift_row_15_once_row_12_100_spread_over_its_hold_window_best_so_far_ladder_"
                                "milestone_no_lift_off_row"),
                 "carried_weight_record": "none_since_20261128_the_carried_share_is_a_critic_column_only",
                 "table_unloading": "none_since_20261128",
                 "window_support": ("no_support_rule_the_object_may_rest_on_the_table_in_every_lift_row_a_centre_5mm_below_"
                                    "the_top_ends_the_episode"),
                 "height": ("best_so_far_15_per_unit_of_abs_z_obj_centre_minus_T_over_dH_paid_above_its_C_origin_"
                            "rows_11_to_12_once_T_stored_T_fixed_at_the_first_C_frozen_while_not_held_armed_by_paid_"
                            "progress_cleared_at_a_2p5cm_regress_or_a_put_back_with_a_regress_one_lump_of_its_funded_"
                            "level_above_the_value_unpaid_advances_never_charged"),
                 "drop": "none_no_drop_ending_a_broken_hold_restarts_its_rows_window",
                 "put_back": {"rule": ("after_C_at_a_lift_row_the_object_table_reaction_above_the_contact_threshold_"
                                       "and_every_hand_bodys_object_force_le_the_limit_on_every_tick_of_the_window_"
                                       "the_next_boundary_returns_to_row_11_C_revoked_and_re_earned_T_the_height_"
                                       "record_and_the_paid_rows_kept_a_redone_row_pays_nothing"),
                              "hand_force_n": PUT_BACK_HAND_FORCE_N, "window_s": PUT_BACK_WINDOW_S,
                              "endings": "out_of_bounds_overloads_time_out_only"},
                 "table_return": "none_the_table_stays_usable_for_re_adjustment_PLAN_D_addendum_B_1",
                 "pool": "no_frame_from_C_or_the_first_lift_off_on",
                 "restore": ("C0_C_P_holds_cleared_qualify_from_fresh_physics_a_final_hold_donor_restores_at_row_11_the_"
                             "stored_start_height_and_dH_kept"),
                 "contact_guidance": LIFT_CONTACT_GUIDANCE},
        "ladder": {**LADDER_RULES, "layout": _layout_of(runner).record(),
                   # The layout's record states its support rule; an arm without it (best_progress.ARMS, arm B) reads
                   # the object supported at every tick and start (Codex round 2, logs/analysis/fall_clawback_20261130).
                   "support_rule_active": bool(ARMS[state.shaping_arm]["support_rule"]),
                   # The reference hand's depths (reference_depth.py): the live D of the reachability condition, the
                   # seated D_s of the guidance.
                   "reference_depth": reference_depth_contract(),
                   "milestone_weight": LADDER_MILESTONE_WEIGHT, "final_stage_tick": FINAL_STAGE_TICK,
                   "final_strict_tick": FINAL_STRICT_TICK,
                   "reference_errors": [COURSE_REFERENCE_POSITION_M, COURSE_REFERENCE_ROTATION_RAD],
                   "bands_rule": ("band_s_final_times_max_ref_final_over_final_to_the_1_minus_s_over_10_float32_palm_"
                                  "and_pad_way_from_their_finals_the_pad_angle_" + PAD_ANGLE_BAND_RULE),
                   "node_final_bands": [course_tolerance_bounds(state).final_node_position_m,
                                        course_tolerance_bounds(state).final_node_rotation_rad],
                   "palm_metric": {"palm_points": state.palm_points, "rule": PALM_POINTS_RULE,
                                   "points": dict(zip(PALM_POINT_NAMES, [[0.0, 0.0, 0.0], *map(list, PALM_POINTS_M)])),
                                   "rotation": "the_wrists_geodesic_angle"} if state.palm_points == "six"
                   else {"palm_points": "wrist", "rule": "the_palm_origins_distance"},
                   "completion_contact": "reference_possession_through_the_success_hold_from_the_final_hold_row"},
        "support": ("release_and_regrasp_allowed_on_the_table_and_in_the_air_the_hand_may_rest_on_the_table_the_arm_"
                    "controller_clamps_its_push_into_the_table_at_20N_the_clamped_excess_pays_no_realized_hand_arm_"
                    "table_soft_cost_backstop_total_table_force_ema_ge_100N_lift_at_any_stage_order_free"),
        # The hand/object safety (object_safety.py, the user 11-27): the backstop ending, the per-body soft cost, the
        # diagnostics' old limits.
        # The hand/table rule (exp/fr3-pland-bsf-clamp-20261127): the total hand-and-arm table force's EMA backstop in
        # place of core's per-body rule where the configuration sets its limit (core/sensing/safety.py).
        "hand_object_safety": {**SAFETY_CONTRACT, "hand_table": table_ending_contract(state),
                               "backstop_force_n": state.hand_object_backstop_force_n,
                               "backstop_ema_alpha": state.hand_object_backstop_ema_alpha,
                               "soft_force_n": state.hand_object_soft_force_n,
                               "soft_cost_rate": state.hand_object_soft_cost_rate,
                               "soft_max_cost_rate": state.hand_object_soft_max_cost_rate,
                               "diagnostic_instant_n": state.hand_object_instant_limit_n,
                               "diagnostic_sustained_n": state.hand_object_sustained_limit_n,
                               "diagnostic_window_s": state.sustained_limit_window_s},
    }, {"reference": "stages.adjustontable.contract.A_REFERENCE",
        "possession": "env.actions.task_state.possession_semantics",
        "start": "env.events.reset_scene.params",
        "success_holds": "env.actions.task_state", "reward": "env.rewards; stages.adjustontable.best_progress",
        "ladder": "stages.adjustontable.ladder; env.actions.task_state"})
