"""The lift state's physics tick (task_state._update_lift and lift.LiftState.update) as two CUDA kernels.

Two launches over the tracker's buffers replace the torch steps: ``_lift_tick_begin`` (the episode course snapshot, the
clock, the table support, the carry count, the carried share, C at a boundary with the base orientation and the exact
height target stored at the first one, the put-back's run and latch) and ``_lift_tick_finish`` (the tilt record, the
carry, the lift-off, link8's rise over the grasp height, P, the hold windows - each with the object's height within its
row's tolerance of the target -, the height error and the success time). The task state's inputs
(running, the certificate latch, the final-band grasp, the end-effector height, the object's height and weight) are
evaluated inside them. Two reductions stay in torch with the expressions LiftState.update uses:
the hold radius test's ``(position - anchor).norm(dim=-1)`` (before the first launch: no anchor moves before the hold)
and the tilt ``2 acos(|<q_ref, q>| clamped)`` (between the launches: it reads the reference C has just taken).

Every other value is computed by the same IEEE single-precision operations as the torch steps: no floating-point
contraction or fast math, Python numbers rounded to float32 as PyTorch converts them (a division by a Python number is
the multiplication by its float32 reciprocal, warp_math.reciprocal_f32), maximum / minimum / clamp with CUDA's
NaN and signed-zero rules (warp_math).
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    f32,
    reciprocal_f32,
    torch_clamp_max_t,
    torch_clamp_min_t,
    torch_clamp_t,
    torch_maximum_t,
)

from .course.tolerances import LIFT_FULL_RISE_M
from .lift import LIFT_HEIGHT_BAND_M, PUT_BACK_HAND_FORCE_N, REMAINING_HEIGHT_RANGE

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _lift_tick_begin(
    drop_latched: wp.array(dtype=wp.bool),
    severe_table_collision: wp.array(dtype=wp.bool),
    excessive_object_contact: wp.array(dtype=wp.bool),
    grasp_stable_latched: wp.array(dtype=wp.bool),
    terminal_pose_eligible: wp.array(dtype=wp.bool),
    target_pose_eligible: wp.array(dtype=wp.bool),
    success_hold_steps: wp.array(dtype=wp.int64),
    success_hold_threshold: wp.array(dtype=wp.int64),
    reference_possession: wp.array(dtype=wp.bool),
    completion_contact: wp.array(dtype=wp.bool),
    possession: wp.array(dtype=wp.bool),
    object_table_contacting: wp.array(dtype=wp.bool),
    table_force: wp.array(dtype=float),
    body_mass: wp.array2d(dtype=float),
    gravity: float,
    body_pose: wp.array3d(dtype=float),
    palm: int,
    env_origins: wp.array2d(dtype=float),
    boundary: int,
    physics_dt: float,
    active: wp.array(dtype=wp.bool),
    step_rise: wp.array(dtype=float),
    episode_active: wp.array(dtype=wp.bool),
    episode_step_rise: wp.array(dtype=float),
    time_s: wp.array(dtype=float),
    object_off_table: wp.array(dtype=wp.bool),
    off_table_steps: wp.array(dtype=wp.int64),
    carried_share: wp.array(dtype=float),
    object_height: wp.array(dtype=float),
    height_target: wp.array(dtype=float),
    c_rise: wp.array(dtype=float),
    certified: wp.array(dtype=wp.bool),
    reference_quat: wp.array2d(dtype=float),
    certificate_time_s: wp.array(dtype=float),
    target_stored: wp.array(dtype=wp.bool),
    hand_object_force: wp.array(dtype=float),
    put_back_force: float,
    put_back_window: wp.int64,
    put_back_ticks: wp.array(dtype=wp.int64),
    put_back: wp.array(dtype=wp.bool),
):
    n = wp.tid()
    drop = drop_latched[n]
    overload = severe_table_collision[n] or excessive_object_contact[n]
    running = not (drop or overload)
    # The certificate: terminations._success_latch with current_success_eligible and _success_support (the hand side
    # may touch the table: the user 11-26).
    hold = success_hold_steps[n] >= success_hold_threshold[n]
    support = reference_possession[n] or (not completion_contact[n])
    eligible = hold and target_pose_eligible[n] and support and (not drop) and (not overload)
    certificate = grasp_stable_latched[n] and terminal_pose_eligible[n] and (not drop) and eligible and hold and (
        not overload)
    # LiftState.update until C's reference.
    episode_active[n] = active[n]
    episode_step_rise[n] = step_rise[n]
    t = time_s[n] + physics_dt
    time_s[n] = t
    held = possession[n]
    off_table = not object_table_contacting[n]
    object_off_table[n] = off_table
    steps = wp.int64(0)
    if off_table and held and running:
        steps = off_table_steps[n] + wp.int64(1)
    off_table_steps[n] = steps
    weight = body_mass[n, 0] * gravity
    share = torch_clamp_t(1.0 - table_force[n] / torch_clamp_min_t(weight, 1.0e-6), 0.0, 1.0)
    if not (held and running):
        share = 0.0
    carried_share[n] = share
    was_certified = certified[n]
    newly = active[n] and running and certificate and (not was_certified) and boundary != 0
    if newly:
        for k in range(4):
            reference_quat[n, k] = body_pose[n, palm, 3 + k]
        # The episode's first C stores the rise T - z_obj(C) at the object centre's true height; a re-earned C keeps it.
        if not target_stored[n]:
            c_rise[n] = height_target[n] - object_height[n]
        target_stored[n] = True
        certificate_time_s[n] = t
    now_certified = was_certified or newly
    certified[n] = now_certified
    # The put-back's run (every row) and its latch after C at a lift row (LiftState.update).
    resting = object_table_contacting[n] and hand_object_force[n] <= put_back_force
    run = wp.int64(0)
    if resting:
        run = put_back_ticks[n] + wp.int64(1)
    put_back_ticks[n] = run
    if now_certified and active[n] and running and run >= put_back_window:
        put_back[n] = True


@wp.kernel
def _lift_tick_finish(
    drop_latched: wp.array(dtype=wp.bool),
    severe_table_collision: wp.array(dtype=wp.bool),
    excessive_object_contact: wp.array(dtype=wp.bool),
    success_hold_steps: wp.array(dtype=wp.int64),
    final_pose_eligible: wp.array(dtype=wp.bool),
    reference_valid: wp.array(dtype=wp.bool),
    direction_possession: wp.array(dtype=wp.bool),
    body_pose: wp.array3d(dtype=float),
    palm: int,
    end_effector: int,
    base_pose: wp.array2d(dtype=float),
    turn: wp.array(dtype=float),
    possession: wp.array(dtype=wp.bool),
    palm_slot: int,
    boundary: int,
    height_band: float,
    verification_ticks: wp.int64,
    carry_ticks: wp.int64,
    active: wp.array(dtype=wp.bool),
    grasp_height: wp.array(dtype=float),
    object_height: wp.array(dtype=float),
    height_target: wp.array(dtype=float),
    certified: wp.array(dtype=wp.bool),
    time_s: wp.array(dtype=float),
    object_off_table: wp.array(dtype=wp.bool),
    off_table_steps: wp.array(dtype=wp.int64),
    prepared_visible: wp.array(dtype=wp.bool),
    max_tilt_rad: wp.array(dtype=float),
    rise_out: wp.array(dtype=float),
    verify_ticks: wp.array(dtype=wp.int64),
    verify_interval_ok: wp.array(dtype=wp.bool),
    verify_final_ok: wp.array(dtype=wp.bool),
    verified: wp.array(dtype=wp.bool),
    verified_final: wp.array(dtype=wp.bool),
    verified_time_s: wp.array(dtype=float),
    window_run: wp.array(dtype=wp.int64),
    strict_run: wp.array(dtype=wp.int64),
    palm_window: wp.array3d(dtype=float),
    lifted_off: wp.array(dtype=wp.bool),
    best_rise: wp.array(dtype=float),
    height_error: wp.array(dtype=float),
    course_level: wp.array(dtype=wp.int64),
    window_position: wp.array(dtype=float),
    window_rotation: wp.array(dtype=float),
    window_height: wp.array(dtype=float),
    metrics_valid: wp.array(dtype=wp.bool),
    position_error: wp.array(dtype=float),
    rotation_error: wp.array(dtype=float),
    node_way: wp.array(dtype=float),
    node_angle: wp.array(dtype=float),
    final_node_position: float,
    final_node_rotation: float,
    hand_table_contacting: wp.array(dtype=wp.bool),
):
    n = wp.tid()
    running = not (drop_latched[n] or severe_table_collision[n] or excessive_object_contact[n])
    if certified[n] and running:
        max_tilt_rad[n] = torch_maximum_t(max_tilt_rad[n], turn[n])
    # The carry (the held object off the table through the carry window, every row), the lift-off latch and the rise
    # of the end effector's height above the base over the episode's grasp height (LiftState.update).
    carried_step = off_table_steps[n] >= carry_ticks
    # The end-effector height: fr3_link8 over the robot base fr3_link0 (task_state.end_effector_height_m).
    height = body_pose[n, end_effector, 2] - base_pose[n, 2]
    lifted_off[n] = lifted_off[n] or carried_step
    grasp = grasp_height[n]
    rise = height - grasp
    rise_out[n] = rise
    # The grasp after C's boundary: P's grasp (the success hold's candidate; its final-band log at the canonical final
    # bands, task_state.final_grasp_now) with the object off the table, and the hold windows' (the object may rest on
    # the table: LIFT_SUPPORT.md 0.4).
    after_c = prepared_visible[n] and running
    trigger = after_c and object_off_table[n]
    is_held = trigger and (success_hold_steps[n] > wp.int64(0))
    final_grasp = final_pose_eligible[n] and reference_valid[n] and direction_possession[n]
    held_p_final = trigger and final_grasp
    held_final = after_c and final_grasp
    # The current lift row's airborne palm band (task_state.lift_window_grasp_now; the pads at their final band).
    row = wp.min(wp.max(int(course_level[n]) - 1, 0), window_position.shape[0] - 1)
    held_window = after_c and (metrics_valid[n] and position_error[n] <= window_position[row]
                               and rotation_error[n] <= window_rotation[row]
                               and node_way[n] <= final_node_position and node_angle[n] <= final_node_rotation
                               and direction_possession[n])
    ticks = verify_ticks[n] + wp.int64(1)
    verify_ticks[n] = ticks
    interval_ok = verify_interval_ok[n] and is_held
    verify_interval_ok[n] = interval_ok
    final_ok = verify_final_ok[n] and held_p_final
    verify_final_ok[n] = final_ok
    was_verified = verified[n]
    newly_verified = interval_ok and ticks == verification_ticks and (not was_verified) and boundary != 0
    now_verified = was_verified or newly_verified
    verified[n] = now_verified
    verified_final[n] = verified_final[n] or (newly_verified and final_ok)
    t = time_s[n]
    if newly_verified:
        verified_time_s[n] = t
    # The hold windows (LiftState.update): after C's boundary with physical S2 and the hand side off the table (the object
    # may rest on it) - the lift rows' run within the row's height tolerance of the target (after this tick's store) at
    # the row's airborne palm band, row 12's within its band (LIFT_HEIGHT_BAND_M) at the canonical final band; the
    # height error; the palm's position into the ring (the boundary's judge is LiftState.judge_windows).
    gap = height_target[n] - object_height[n]
    error = wp.abs(gap)
    height_error[n] = error
    airborne = possession[n] and not hand_table_contacting[n]
    in_window = airborne and error <= window_height[row]
    in_band = airborne and error <= height_band
    run = wp.int64(0)
    if held_window and in_window:
        run = window_run[n] + wp.int64(1)
    window_run[n] = run
    strict = wp.int64(0)
    if held_final and in_band:
        strict = strict_run[n] + wp.int64(1)
    strict_run[n] = strict
    palm_window[n, palm_slot, 0] = body_pose[n, palm, 0]
    palm_window[n, palm_slot, 1] = body_pose[n, palm, 1]
    palm_window[n, palm_slot, 2] = body_pose[n, palm, 2]
    # The best carried rise.
    lifted_rise = float(0.0)
    if carried_step:
        lifted_rise = rise
    best_rise[n] = torch_maximum_t(best_rise[n], lifted_rise)


@wp.kernel
def _lift_command(
    target_height: wp.array(dtype=float),
    object_height: wp.array(dtype=float),
    inverse_height_scale: float,
    low: float,
    high: float,
    out: wp.array2d(dtype=float),
):
    """lift.remaining_height_column: (T - z_obj) over LIFT_FULL_RISE_M clamped to REMAINING_HEIGHT_RANGE, 0 where not
    finite (the torch expression: a difference, a division by a Python number, isfinite and clamp)."""
    n = wp.tid()
    remaining = (target_height[n] - object_height[n]) * inverse_height_scale
    value = float(0.0)
    if wp.isfinite(remaining):
        value = torch_clamp_t(remaining, low, high)
    out[n, 0] = value


class LiftCommandKernel:
    """observations.LiftCommand's column in one launch into a buffer the observation manager copies."""

    def __init__(self, device, count: int) -> None:
        self._launch = CachedLaunch(_lift_command, device)
        self._out = torch.empty(count, 1, device=device)
        low, high = REMAINING_HEIGHT_RANGE
        self._constants = (reciprocal_f32(LIFT_FULL_RISE_M), f32(low), f32(high))

    def __call__(self, target_height: torch.Tensor, object_height: torch.Tensor) -> torch.Tensor:
        """``target_height`` the target T, ``object_height`` the object's height the copy reads (N,) world z [m]."""
        self._launch(self._out.shape[0], (target_height, object_height, *self._constants, self._out))
        return self._out


class LiftTickKernel:
    """``AdjustOnTableTaskState._update_lift`` on CUDA (two launches and the two torch reductions). ``applies`` names
    the layouts it reads; anything else takes the torch steps."""

    def __init__(self, tracker) -> None:
        self._tracker = tracker
        lift = tracker.lift
        self.device = lift.certified.device
        self._begin = CachedLaunch(_lift_tick_begin, self.device)
        self._finish = CachedLaunch(_lift_tick_finish, self.device)
        self._gravity = f32(abs(tracker._env.cfg.sim.gravity[2]))
        self._physics_dt = f32(lift.physics_dt)
        self._finish_constants = (f32(LIFT_HEIGHT_BAND_M), int(lift.verification_ticks), int(lift.carry_ticks))
        self._put_back_constants = (f32(PUT_BACK_HAND_FORCE_N), int(lift.put_back_window))
        bounds = tracker._course_tolerance_bounds
        self._final_pads = (f32(bounds.final_node_position_m), f32(bounds.final_node_rotation_rad))

    def applies(self, possession, reference_possession) -> bool:
        t = self._tracker
        lift, lifecycle, safety = t.lift, t.lifecycle, t.safety
        count = lift.certified.shape[0]

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == (count, *shape))

        flags = (lifecycle.drop_latched, safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
                 lifecycle.grasp_stable_latched, lifecycle.terminal_pose_eligible, lifecycle.target_pose_eligible,
                 t.episode_completion_contact, possession, t.object_table_contacting,
                 t.final_pose_eligible, t._reference_valid, t.current_direction_possession, lift.active,
                 lift.certified, lift.episode_active, lift.object_off_table, lift.prepared_visible,
                 lift.verify_interval_ok, lift.verify_final_ok, lift.verified, lift.verified_final, lift.lifted_off,
                 lift.strict, lift.window_ok, lift.strict_ok, t.target_metrics_valid,
                 safety.current_table_contacting, lift.target_stored, lift.put_back)
        floats = (t.object_table_contact_force_n, t.lift_object_height_m, lift.step_rise, lift.episode_step_rise,
                  lift.time_s, lift.carried_share, lift.height_target, lift.c_rise, lift.grasp_height,
                  lift.certificate_time_s, lift.max_tilt_rad, lift.rise, lift.height_error, lift.verified_time_s,
                  lift.success_time_s, lift.best_rise, t.target_position_error_m,
                  t.target_rotation_error_rad, t.target_node_way_max_m, t.target_node_angle_max_rad,
                  safety.hand_object_peak_n)
        counts = (lifecycle.success_hold_steps_count, lifecycle.success_hold_steps_by_env, lift.off_table_steps,
                  lift.verify_ticks, lift.window_run, lift.strict_run, t.episode_course_level, lift.put_back_ticks)
        body_pose = t._robot.data.body_link_pose_w.torch
        base_pose = t._robot.data.root_link_pose_w.torch
        mass = t._asset.data.body_mass.torch
        origins = t._env.scene.env_origins
        return (all(ok(value, torch.bool) for value in flags) and all(ok(value, torch.float32) for value in floats)
                and all(ok(value, torch.int64) for value in counts)
                and ok(lift.palm_window, torch.float32, lift.hold_steps, 3)
                and ok(lift.reference_quat, torch.float32, 4)
                and isinstance(body_pose, torch.Tensor) and body_pose.dtype == torch.float32 and body_pose.ndim == 3
                and body_pose.shape[0] == count and body_pose.shape[2] == 7 and body_pose.device == self.device
                and isinstance(mass, torch.Tensor) and mass.dtype == torch.float32 and mass.ndim == 2
                and mass.shape[0] == count and mass.device == self.device
                and ok(origins, torch.float32, 3) and ok(base_pose, torch.float32, 7)
                and ok(reference_possession, torch.bool))

    def __call__(self, possession, reference_possession, *, boundary: bool) -> None:
        t = self._tracker
        lift, lifecycle, safety = t.lift, t.lifecycle, t.safety
        body_pose = t._robot.data.body_link_pose_w.torch
        origins = t._env.scene.env_origins
        palm = int(t._grasp_palm_body_id)
        count = lift.certified.shape[0]
        object_height = t.lift_object_height_m
        self._begin(count, (
            lifecycle.drop_latched, safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
            lifecycle.grasp_stable_latched, lifecycle.terminal_pose_eligible, lifecycle.target_pose_eligible,
            lifecycle.success_hold_steps_count, lifecycle.success_hold_steps_by_env,
            reference_possession, t.episode_completion_contact, possession, t.object_table_contacting,
            t.object_table_contact_force_n, t._asset.data.body_mass.torch, self._gravity, body_pose, palm, origins,
            int(bool(boundary)), self._physics_dt, lift.active, lift.step_rise,
            lift.episode_active, lift.episode_step_rise, lift.time_s, lift.object_off_table,
            lift.off_table_steps, lift.carried_share,
            object_height, lift.height_target, lift.c_rise, lift.certified, lift.reference_quat,
            lift.certificate_time_s,
            lift.target_stored, safety.hand_object_peak_n, *self._put_back_constants, lift.put_back_ticks, lift.put_back))
        # The tilt from C's reference (LiftState.update's expression, after this tick's reference).
        base_quat = body_pose[:, palm, 3:7]
        turn = 2.0 * torch.acos((lift.reference_quat * base_quat.to(lift.reference_quat.dtype)).sum(-1).abs().clamp(max=1.0))
        self._finish(count, (
            lifecycle.drop_latched, safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
            lifecycle.success_hold_steps_count, t.final_pose_eligible,
            t._reference_valid, t.current_direction_possession, body_pose, palm, int(t._end_effector_body_id),
            t._robot.data.root_link_pose_w.torch, turn, possession, lift._palm_slot, int(bool(boundary)),
            *self._finish_constants,
            lift.active, lift.grasp_height, object_height, lift.height_target, lift.certified,
            lift.time_s, lift.object_off_table, lift.off_table_steps, lift.prepared_visible, lift.max_tilt_rad,
            lift.rise, lift.verify_ticks, lift.verify_interval_ok, lift.verify_final_ok, lift.verified,
            lift.verified_final, lift.verified_time_s, lift.window_run, lift.strict_run, lift.palm_window,
            lift.lifted_off, lift.best_rise, lift.height_error, t.episode_course_level,
            t._ladder_table.window_position_m, t._ladder_table.window_rotation_rad, t._ladder_table.window_height_m,
            t.target_metrics_valid,
            t.target_position_error_m, t.target_rotation_error_rad, t.target_node_way_max_m, t.target_node_angle_max_rad,
            *self._final_pads, safety.current_table_contacting))
        lift._palm_slot = (lift._palm_slot + 1) % lift.hold_steps
        if boundary:
            lift.judge_windows()


__all__ = ["LiftCommandKernel", "LiftTickKernel"]
