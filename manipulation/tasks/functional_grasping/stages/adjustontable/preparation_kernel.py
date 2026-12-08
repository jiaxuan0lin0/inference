"""The final stage's preparation log's physics tick (task_state._record_preparation) as one CUDA kernel.

One thread per environment evaluates what ``_record_preparation`` builds with torch - the running mask, C0's base and its canonical-final-band condition, the two ``_grasp_failures`` matrices (the canonical final bands - the
aggregate and the hold's band - and P's preparation bands) - and applies ``PreparationLog.record_tick`` to the log's accumulators
and attempt state in place. Every value is the same as the torch steps': the conditions are comparisons and boolean
algebra (a comparison of a float32 tensor with a Python number compares with the number rounded to float32, as
PyTorch converts it), the accumulators add 1.0 or +0.0 in float32 (``value.add_(mask)``: a -0.0 accumulator becomes
+0.0 either way), the sets copy float32 values (bool and int64 converted as ``.float()`` converts them). The kernel
module compiles without floating-point contraction or fast math.
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import f32

from .preparation import _TICK_FIELDS, FINGER_NAMES, POST_C_BOUNDS

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

_COLUMN = {name: index for index, name in enumerate(_TICK_FIELDS)}
COL_BASE_TICKS = wp.constant(_COLUMN["base_ticks"])
COL_DIRECTION_FAIL_TICKS = wp.constant(_COLUMN["direction_fail_ticks"])
COL_SAME_SIDE_FAIL_TICKS = wp.constant(_COLUMN["same_side_fail_ticks"])
COL_JOINT_FAIL_TICKS = wp.constant(_COLUMN["joint_fail_ticks"])
COL_SAME_SIDE_FALLBACK_TICKS = wp.constant(_COLUMN["same_side_fallback_ticks"])
COL_ATTEMPTS = wp.constant(_COLUMN["attempts"])
COL_ATTEMPT_DIRECTION_FAILURES = wp.constant(_COLUMN["attempt_direction_failures"])
COL_ATTEMPT_SAME_SIDE_FAILURES = wp.constant(_COLUMN["attempt_same_side_failures"])
COL_ATTEMPT_JOINT_FAILURES = wp.constant(_COLUMN["attempt_joint_failures"])
COL_FIRST_ATTEMPT_TIME_S = wp.constant(_COLUMN["first_attempt_time_s"])
COL_LIFT_OFF_BEFORE_C = wp.constant(_COLUMN["lift_off_before_c"])
COL_DIRECTION_FALLBACK = wp.constant(_COLUMN["direction_fallback"])
COL_V_AT_C = wp.constant(_COLUMN[f"v_{FINGER_NAMES[0]}_at_c"])
COL_THUMB_SCORE_AT_C = wp.constant(_COLUMN["thumb_score_at_c"])
COL_THUMB_LOADED_AT_C = wp.constant(_COLUMN["thumb_loaded_at_c"])
COL_TABLE_FORCE_AT_C_N = wp.constant(_COLUMN["table_force_at_c_n"])
COL_C_FINAL_WINDOW_TICKS = wp.constant(_COLUMN["c_final_window_ticks"])
COL_C_FINAL_BAND = wp.constant(_COLUMN["c_final_band"])
COL_POSTC_TICKS = wp.constant(_COLUMN["postc_ticks"])
COL_POSTC_FAIL = wp.constant(_COLUMN[f"postc_fail_{POST_C_BOUNDS[0]}_ticks"])
COL_POSTC_P_ATTEMPT_TICKS = wp.constant(_COLUMN["postc_p_attempt_ticks"])
COL_POSTC_P_FAIL = wp.constant(_COLUMN[f"postc_p_fail_{POST_C_BOUNDS[0]}_ticks"])
COL_POSTC_HOLD_ATTEMPT_TICKS = wp.constant(_COLUMN["postc_hold_attempt_ticks"])
COL_POSTC_HOLD_FAIL = wp.constant(_COLUMN[f"postc_hold_fail_{POST_C_BOUNDS[0]}_ticks"])
# The kernel walks the fingers' and the bounds' columns as consecutive runs.
for _offset, _name in enumerate(FINGER_NAMES):
    assert _COLUMN[f"v_{_name}_at_c"] == _COLUMN[f"v_{FINGER_NAMES[0]}_at_c"] + _offset
for _prefix in ("postc_fail_", "postc_p_fail_", "postc_hold_fail_"):
    for _offset, _name in enumerate(POST_C_BOUNDS):
        assert _COLUMN[f"{_prefix}{_name}_ticks"] == _COLUMN[f"{_prefix}{POST_C_BOUNDS[0]}_ticks"] + _offset
assert POST_C_BOUNDS == ("position", "rotation", "node_way", "node_angle", "contact", "object_table")


@wp.func
def _count(value: float, mask: bool):
    """``value.add_(mask)``: the float32 sum with 1.0 or +0.0."""
    amount = float(0.0)
    if mask:
        amount = 1.0
    return value + amount


@wp.func
def _failure(column: int, position: float, rotation: float, way: float, angle: float, position_bound: float,
             rotation_bound: float, way_bound: float, angle_bound: float, direction: bool, object_table: bool):
    """Column ``column`` of _grasp_failures (POST_C_BOUNDS order; the node columns against the node band; a NaN error
    fails its column, as the gates do)."""
    if column == 0:
        return not (position <= position_bound)
    if column == 1:
        return not (rotation <= rotation_bound)
    if column == 2:
        return not (way <= way_bound)
    if column == 3:
        return not (angle <= angle_bound)
    if column == 4:
        return not direction
    return object_table


@wp.kernel
def _record_preparation_kernel(
    drop_latched: wp.array(dtype=wp.bool),
    severe_table_collision: wp.array(dtype=wp.bool),
    excessive_object_contact: wp.array(dtype=wp.bool),
    terminal_pose_eligible: wp.array(dtype=wp.bool),
    identity_possession: wp.array(dtype=wp.bool),
    final_pose_eligible: wp.array(dtype=wp.bool),
    reference_valid: wp.array(dtype=wp.bool),
    direction: wp.array(dtype=wp.bool),
    covered: wp.array(dtype=wp.bool),
    loaded: wp.array2d(dtype=wp.bool),
    same_side_active: wp.array(dtype=wp.bool),
    same_side_passed: wp.array(dtype=wp.bool),
    position_error: wp.array(dtype=float),
    rotation_error: wp.array(dtype=float),
    node_way_max: wp.array(dtype=float),
    node_angle_max: wp.array(dtype=float),
    episode_position_tolerance: wp.array(dtype=float),
    episode_rotation_tolerance: wp.array(dtype=float),
    episode_node_position_tolerance: wp.array(dtype=float),
    episode_node_rotation_tolerance: wp.array(dtype=float),
    preparation_position: float,
    preparation_rotation: float,
    preparation_node_position: float,
    preparation_node_rotation: float,
    object_table_contacting: wp.array(dtype=wp.bool),
    lift_active: wp.array(dtype=wp.bool),
    lift_certified: wp.array(dtype=wp.bool),
    off_table_steps: wp.array(dtype=wp.int64),
    carry_ticks: wp.int64,
    time_s: wp.array(dtype=float),
    certified_before: wp.array(dtype=wp.bool),
    verified_before: wp.array(dtype=wp.bool),
    scores: wp.array2d(dtype=float),
    table_force: wp.array(dtype=float),
    finger_contacts: wp.array2d(dtype=wp.bool),
    hold_steps: wp.int64,
    values: wp.array2d(dtype=float),
    in_attempt: wp.array(dtype=wp.bool),
    attempt_direction: wp.array(dtype=wp.bool),
    attempt_same_side: wp.array(dtype=wp.bool),
    loaded_once: wp.array(dtype=wp.bool),
    attempted: wp.array(dtype=wp.bool),
    final_run: wp.array(dtype=wp.int64),
):
    n = wp.tid()
    # _record_preparation: the tick's mask, C0's base and its canonical-final-band condition.
    running = not (drop_latched[n] or severe_table_collision[n] or excessive_object_contact[n])
    base_in = terminal_pose_eligible[n] and identity_possession[n] and running
    direction_ok = direction[n]
    active = same_side_active[n]
    same_side_ok = (not active) or same_side_passed[n]
    final_c0 = final_pose_eligible[n] and reference_valid[n] and (direction_ok and same_side_ok) and running
    stage = lift_active[n] and running
    certified_pre = certified_before[n]
    newly_certified = lift_certified[n] and (not certified_pre)
    lifted_off_now = off_table_steps[n] >= carry_ticks
    any_loaded = bool(False)
    for finger in range(5):
        if finger_contacts[n, finger]:
            any_loaded = True
    # The two _grasp_failures: the palm against each band's palm limits, the worst gate node against its node limits.
    position = position_error[n]
    rotation = rotation_error[n]
    way = node_way_max[n]
    angle = node_angle_max[n]
    object_table = object_table_contacting[n]
    # PreparationLog.record_tick.
    loaded_once[n] = loaded_once[n] or any_loaded
    run = wp.int64(0)
    if final_c0 and stage:
        run = final_run[n] + wp.int64(1)
    final_run[n] = run
    if newly_certified:
        values[n, COL_C_FINAL_WINDOW_TICKS] = float(run)
        band = float(0.0)
        if run >= hold_steps:
            band = 1.0
        values[n, COL_C_FINAL_BAND] = band
    pre = stage and (not certified_pre)
    base = pre and base_in
    direction_fail = base and (not direction_ok)
    same_side_fail = base and (not same_side_ok)
    values[n, COL_BASE_TICKS] = _count(values[n, COL_BASE_TICKS], base)
    values[n, COL_DIRECTION_FAIL_TICKS] = _count(values[n, COL_DIRECTION_FAIL_TICKS], direction_fail)
    values[n, COL_SAME_SIDE_FAIL_TICKS] = _count(values[n, COL_SAME_SIDE_FAIL_TICKS], same_side_fail)
    values[n, COL_JOINT_FAIL_TICKS] = _count(values[n, COL_JOINT_FAIL_TICKS], direction_fail and same_side_fail)
    values[n, COL_SAME_SIDE_FALLBACK_TICKS] = _count(values[n, COL_SAME_SIDE_FALLBACK_TICKS],
                                                     base and covered[n] and (not active))
    starting = base and (not in_attempt[n])
    was_attempted = attempted[n]
    if starting and (not was_attempted):
        values[n, COL_FIRST_ATTEMPT_TIME_S] = time_s[n]
    attempted[n] = was_attempted or starting
    values[n, COL_ATTEMPTS] = _count(values[n, COL_ATTEMPTS], starting)
    attempt_d = attempt_direction[n] and (not starting)
    attempt_s = attempt_same_side[n] and (not starting)
    first_direction = direction_fail and (not attempt_d)
    first_same_side = same_side_fail and (not attempt_s)
    both_before = attempt_d and attempt_s
    attempt_d = attempt_d or direction_fail
    attempt_s = attempt_s or same_side_fail
    attempt_direction[n] = attempt_d
    attempt_same_side[n] = attempt_s
    values[n, COL_ATTEMPT_DIRECTION_FAILURES] = _count(values[n, COL_ATTEMPT_DIRECTION_FAILURES], first_direction)
    values[n, COL_ATTEMPT_SAME_SIDE_FAILURES] = _count(values[n, COL_ATTEMPT_SAME_SIDE_FAILURES], first_same_side)
    values[n, COL_ATTEMPT_JOINT_FAILURES] = _count(values[n, COL_ATTEMPT_JOINT_FAILURES],
                                                   attempt_d and attempt_s and (not both_before))
    in_attempt[n] = base
    if pre and lifted_off_now:
        values[n, COL_LIFT_OFF_BEFORE_C] = 1.0
    if stage and (not covered[n]):
        values[n, COL_DIRECTION_FALLBACK] = 1.0
    if newly_certified:
        for finger in range(5):
            value = float(0.0)
            if loaded[n, finger]:
                value = 1.0
            values[n, COL_V_AT_C + finger] = value
        thumb_loaded = loaded[n, 0]
        score = float(0.0)
        thumb = float(0.0)
        if thumb_loaded:
            score = scores[n, 0]
            thumb = 1.0
        values[n, COL_THUMB_SCORE_AT_C] = score
        values[n, COL_THUMB_LOADED_AT_C] = thumb
        values[n, COL_TABLE_FORCE_AT_C_N] = table_force[n]
    post = stage and certified_pre
    p_attempt = post and (not verified_before[n])
    hold_attempt = post and verified_before[n]
    values[n, COL_POSTC_TICKS] = _count(values[n, COL_POSTC_TICKS], post)
    values[n, COL_POSTC_P_ATTEMPT_TICKS] = _count(values[n, COL_POSTC_P_ATTEMPT_TICKS], p_attempt)
    values[n, COL_POSTC_HOLD_ATTEMPT_TICKS] = _count(values[n, COL_POSTC_HOLD_ATTEMPT_TICKS], hold_attempt)
    for column in range(6):
        final_failure = _failure(column, position, rotation, way, angle, episode_position_tolerance[n],
                                 episode_rotation_tolerance[n], episode_node_position_tolerance[n],
                                 episode_node_rotation_tolerance[n], direction_ok, object_table)
        p_failure = _failure(column, position, rotation, way, angle, preparation_position, preparation_rotation,
                             preparation_node_position, preparation_node_rotation, direction_ok, object_table)
        values[n, COL_POSTC_FAIL + column] = _count(values[n, COL_POSTC_FAIL + column], post and final_failure)
        values[n, COL_POSTC_P_FAIL + column] = _count(values[n, COL_POSTC_P_FAIL + column], p_attempt and p_failure)
        values[n, COL_POSTC_HOLD_FAIL + column] = _count(values[n, COL_POSTC_HOLD_FAIL + column],
                                                         hold_attempt and final_failure)


class PreparationRecordKernel:
    """``AdjustOnTableTaskState._record_preparation`` on CUDA: one launch over the tracker's buffers, the log in place.
    ``applies`` names the inputs it reads (float32 / bool / int64 buffers of the tracker's shape on its device); any
    other layout takes the torch steps."""

    def __init__(self, tracker) -> None:
        self._tracker = tracker
        self.device = tracker.preparation_log.in_attempt.device
        self._launch = CachedLaunch(_record_preparation_kernel, self.device)
        preparation = tracker._preparation_bounds
        self._constants = (f32(preparation.position_m), f32(preparation.rotation_rad), f32(preparation.node_position_m),
                           f32(preparation.node_rotation_rad))

    def applies(self, contact, identity_possession, certified_before, verified_before, sample) -> bool:
        t = self._tracker
        count = t.preparation_log.in_attempt.shape[0]
        lift = t.lift

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == (count, *shape))

        flags = (t.lifecycle.drop_latched, t.safety.severe_table_collision_latched,
                 t.safety.excessive_object_contact_latched,
                 t.lifecycle.terminal_pose_eligible, identity_possession, t.final_pose_eligible, t._reference_valid,
                 contact.direction, contact.covered, contact.same_side_active, contact.same_side_passed,
                 t.object_table_contacting, lift.active, lift.certified, certified_before, verified_before)
        floats = (t.target_position_error_m, t.target_rotation_error_rad, t.target_node_way_max_m,
                  t.target_node_angle_max_rad, t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad,
                  t.episode_node_position_tolerance_m, t.episode_node_rotation_tolerance_rad, lift.time_s,
                  t.object_table_contact_force_n)
        return (all(ok(value, torch.bool) for value in flags) and all(ok(value, torch.float32) for value in floats)
                and ok(contact.loaded, torch.bool, 5) and ok(sample.finger_contacts, torch.bool, 5)
                and ok(t.current_direction_score, torch.float32, 5)
                and ok(lift.off_table_steps, torch.int64)
                and ok(t.preparation_log._table, torch.float32, len(_TICK_FIELDS))
                and ok(t.preparation_log.final_run, torch.int64))

    def __call__(self, contact, identity_possession, certified_before, verified_before, sample) -> None:
        t = self._tracker
        lift, log, safety = t.lift, t.preparation_log, t.safety
        preparation_position, preparation_rotation, node_position, node_rotation = self._constants
        self._launch(log.in_attempt.shape[0], (
            t.lifecycle.drop_latched, safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
            t.lifecycle.terminal_pose_eligible, identity_possession,
            t.final_pose_eligible, t._reference_valid, contact.direction, contact.covered, contact.loaded,
            contact.same_side_active, contact.same_side_passed, t.target_position_error_m, t.target_rotation_error_rad,
            t.target_node_way_max_m, t.target_node_angle_max_rad, t.episode_position_tolerance_m,
            t.episode_rotation_tolerance_rad, t.episode_node_position_tolerance_m,
            t.episode_node_rotation_tolerance_rad, preparation_position, preparation_rotation, node_position,
            node_rotation, t.object_table_contacting,
            lift.active, lift.certified, lift.off_table_steps, int(lift.carry_ticks), lift.time_s, certified_before,
            verified_before,
            t.current_direction_score, t.object_table_contact_force_n, sample.finger_contacts, int(lift.hold_steps),
            log._table, log.in_attempt, log.attempt_direction, log.attempt_same_side, log.loaded_once, log.attempted,
            log.final_run))


__all__ = ["PreparationRecordKernel"]
