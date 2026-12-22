"""AdjustOnTable's contact readers of one physics tick in one Warp launch (TickSample fusion, group 2).

Per environment, in the order the separate readers ran, from the contact sensing's hand rows (``hand_force_n``, a
faulted partner's rows read +inf: ContactSensing.safety_forces_n, written here for the tick sample), the arm / bracket
bodies' table forces and summed object force, and the object's pose and masses:

* core's table part of the contact safety (core/sensing/safety.ContactSafetyState.update: the hand and arm / bracket
  bodies' sanitized table forces - NaN and -Inf 0, +Inf the instant limit - their sum, peak, cost, duration, events,
  the sustained count and the table latch (the per-tick EMA backstop, or without an EMA limit the per-body rules));
* the stage's hand/object part (object_safety.object_safety_step);
* the table force cost (table_force_cost.table_force_excess_step);
* the start window (start_window.start_window_step) on the raw samples, after the safety's latches;
* the first measured contact (a finite hand body object force at or above the touch force, or the safety's table
  contact with every table sample finite).

Each part reads the same values as before in the same body order (hand bodies, then the arm / bracket bodies; the arm's
object columns are zero), so the per-body maxima, counts, latches and the start window's and the object part's sums are
the separate readers' exactly. Two differences are rounding only: core's table sum was a torch row reduction (its own
summation order; here in body order) and its EMA a torch ``lerp`` (contracted to a fused multiply-add by the compiler;
here a multiply and an add), both within a few float32 ulps (tests/functional_grasping/adjustontable/
test_safety_tick.py).

One launch per sampled tick (in place of about 75 torch and Warp launches), no host synchronisation; the launch is
packed once on CUDA (reference_guidance.KernelLaunch: core/kernels/launch.CachedLaunch).
"""

from __future__ import annotations

import torch
import warp as wp

from ...core.sensing.contact_sensing import OBJECT, TABLE
from .object_safety import object_safety_step
from .reference_guidance import KernelLaunch
from .start_window import _force, start_window_step
from .table_force_cost import table_force_excess_step

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def _sanitized(value: float, positive_infinity: float):
    # torch.clamp_min(torch.nan_to_num(value, nan=0, posinf=positive_infinity, neginf=0), 0) (core's sanitisation).
    if not wp.isfinite(value):
        if value > 0.0:
            return positive_infinity
        return float(0.0)
    return wp.max(value, 0.0)


@wp.kernel
def safety_tick_kernel(
    hand_force: wp.array3d(dtype=float), fault: wp.array2d(dtype=wp.bool), arm_table: wp.array2d(dtype=float),
    arm_object: wp.array(dtype=float), pose: wp.array2d(dtype=float), body_mass: wp.array2d(dtype=float),
    # core's table part
    table_instant_n: float, object_instant_n: float, allowance_n: float, duration_rate: float, excess_rate: float,
    max_rate: float, dt: float, table_sustained_n: float, window: wp.int64, ema_backstop: int, ema_limit_n: float,
    ema_alpha: float,
    cumulative_cost: wp.array(dtype=float), duration_s: wp.array(dtype=float), excess_impulse: wp.array(dtype=float),
    table_peak_force: wp.array(dtype=float), object_peak_force: wp.array(dtype=float), table_ema: wp.array(dtype=float),
    step_table_max: wp.array(dtype=float), step_object_max: wp.array(dtype=float),
    events: wp.array(dtype=wp.int64), table_steps: wp.array(dtype=wp.int64), was_contacting: wp.array(dtype=wp.bool),
    severe: wp.array(dtype=wp.bool),
    # the stage's hand/object part
    backstop_alpha: float, backstop_n: float, soft_n: float, soft_rate: float, soft_cap: float,
    object_sustained_n: float,
    table_seen: wp.array(dtype=wp.bool), object_ema: wp.array(dtype=float), excessive: wp.array(dtype=wp.bool),
    object_cost: wp.array(dtype=float), object_steps: wp.array(dtype=wp.int64), old_seen: wp.array(dtype=wp.bool),
    object_counts: wp.array(dtype=wp.float64), object_bodies: wp.array(dtype=wp.float64),
    table_counts: wp.array(dtype=wp.float64), table_bodies: wp.array(dtype=wp.float64),
    hand_object_peak: wp.array(dtype=float),
    # the table force cost
    cap_n: float, weight: float, first: int, step_excess: wp.array(dtype=float),
    excess_log: wp.array2d(dtype=wp.float64),
    # the start window
    gravity: float, start_ticks: int, table_limit: float, free_limit: float, support_excess: float, fall_m: float,
    fall_rad: float, ticks: wp.array(dtype=wp.int32), kind: wp.array(dtype=wp.int32), base: wp.array2d(dtype=float),
    peaks: wp.array2d(dtype=float), totals: wp.array2d(dtype=wp.float64),
    object_table: wp.array(dtype=float), check_tick: int, run_ticks: int, support_fraction: float, drop_m: float,
    held: wp.array2d(dtype=wp.int32), held_totals: wp.array3d(dtype=wp.float64),
    # the first contact
    touch_n: float, first_contact: wp.array(dtype=wp.bool),
    # the tick sample's hand rows
    safety_force: wp.array3d(dtype=float),
):
    n = wp.tid()
    hand = hand_force.shape[1]
    object_fault = fault[n, OBJECT]
    table_fault = fault[n, TABLE]
    # Loop-carried flags as ints (Warp mutates typed locals in a dynamic loop).
    invalid_table = int(0)
    invalid_object = int(0)
    touched = int(0)
    # core's table part: the sanitized sum and peak, the first largest body (the object part's table trigger body)
    table_total = float(0.0)
    table_peak = float(0.0)
    table_arg = int(0)
    table_largest = float(-1.0)
    object_peak = float(0.0)
    # the object part's hand reductions
    hand_total = float(0.0)
    hand_excess = float(0.0)
    hand_peak = float(0.0)
    hand_arg = int(0)
    # the start window's raw-sample reductions
    window_table_sum = float(0.0)
    window_table_peak = float(0.0)
    window_object_sum = float(0.0)
    window_object_peak = float(0.0)
    window_fault = float(0.0)
    for b in range(hand + arm_table.shape[1]):
        raw_table = float(0.0)
        raw_object = float(0.0)
        if b < hand:
            raw_table = hand_force[n, b, TABLE]
            raw_object = hand_force[n, b, OBJECT]
            if table_fault:
                raw_table = wp.inf
            if object_fault:
                raw_object = wp.inf
            safety_force[n, b, TABLE] = raw_table
            safety_force[n, b, OBJECT] = raw_object
        else:
            raw_table = arm_table[n, b - hand]
        table_ok = wp.isfinite(raw_table)
        object_ok = wp.isfinite(raw_object)
        if not table_ok:
            invalid_table = 1
        if not object_ok:
            invalid_object = 1
        table = _sanitized(raw_table, table_instant_n)
        obj = _sanitized(raw_object, object_instant_n)
        table_total = table_total + table
        table_peak = wp.max(table_peak, table)
        if table > table_largest:
            table_largest = table
            table_arg = b
        object_peak = wp.max(object_peak, obj)
        if b < hand:
            hand_total = hand_total + obj
            if obj > soft_n:
                hand_excess = hand_excess + (obj - soft_n)
            if obj > hand_peak:
                hand_peak = obj
                hand_arg = b
            if object_ok and raw_object >= touch_n:
                touched = 1
        if not (table_ok and object_ok):
            window_fault = 1.0
        window_table = _force(raw_table)
        window_object = _force(raw_object)
        window_table_sum = window_table_sum + window_table
        window_table_peak = wp.max(window_table_peak, window_table)
        window_object_sum = window_object_sum + window_object
        window_object_peak = wp.max(window_object_peak, window_object)

    # core's table part (ContactSafetyState.update and table_contact_cost_rate).
    contacting = table_total > allowance_n
    excess_force = wp.max(table_total - allowance_n, 0.0)
    contact_flag = float(0.0)
    if contacting:
        contact_flag = 1.0
    cost_rate = wp.clamp(duration_rate * contact_flag + excess_rate * excess_force, 0.0, max_rate)
    cumulative_cost[n] = cumulative_cost[n] + cost_rate * dt
    duration_s[n] = duration_s[n] + contact_flag * dt
    excess_impulse[n] = excess_impulse[n] + excess_force * dt
    table_peak_force[n] = wp.max(table_peak_force[n], table_peak)
    step_table_max[n] = wp.max(step_table_max[n], table_peak)
    step_object_max[n] = wp.max(step_object_max[n], object_peak)
    object_peak_force[n] = wp.max(object_peak_force[n], object_peak)
    if contacting and not was_contacting[n]:
        events[n] = events[n] + wp.int64(1)
    was_contacting[n] = contacting
    steps = wp.int64(0)
    if table_peak >= table_sustained_n:
        steps = table_steps[n] + wp.int64(1)
    table_steps[n] = steps
    if ema_backstop != 0:
        # torch.lerp: start + w (end - start) for w < 0.5, else end - (end - start) (1 - w).
        start = table_ema[n]
        smoothed = float(0.0)
        if ema_alpha < 0.5:
            smoothed = start + ema_alpha * (table_total - start)
        else:
            smoothed = table_total - (table_total - start) * (1.0 - ema_alpha)
        table_ema[n] = smoothed
        if invalid_table != 0 or smoothed >= ema_limit_n:
            severe[n] = True
    elif invalid_table != 0 or table_peak >= table_instant_n or steps >= window:
        severe[n] = True

    object_safety_step(n, hand_total, hand_excess, hand_peak, hand_arg, invalid_object != 0, arm_object[n], table_arg,
                       table_peak, backstop_alpha, backstop_n, soft_n, soft_rate, soft_cap, dt, object_instant_n,
                       object_sustained_n, window, table_instant_n, severe, table_seen, object_ema, excessive,
                       object_cost, object_steps, old_seen, object_counts, object_bodies, table_counts, table_bodies,
                       hand_object_peak)
    table_force_excess_step(n, table_peak, cap_n, weight, first, step_excess, excess_log)
    robot_contact = touched != 0 or (wp.isfinite(arm_object[n]) and arm_object[n] >= touch_n)
    start_window_step(n, window_table_sum, window_table_peak, window_object_sum, window_object_peak, window_fault,
                      pose, body_mass, gravity, severe[n] or excessive[n], start_ticks, table_limit, free_limit,
                      support_excess, fall_m, fall_rad, ticks, kind, base, peaks, totals, object_table[n],
                      robot_contact, check_tick, run_ticks, support_fraction, drop_m, held, held_totals)
    if touched != 0 or (contacting and invalid_table == 0):
        first_contact[n] = True


class SafetyTick:
    """The fused launch over the stage's readers (module docstring): ``sensing`` the contact sensing, ``safety`` the
    stage's AdjustOnTableContactSafety, ``excess`` its TableForceExcess, ``start_window`` its StartWindowLog,
    ``first_contact`` the tracker's first_contact_latched and ``touch_n`` its touch force. ``__call__`` returns the tick
    sample's (table, object) hand rows."""

    def __init__(self, sensing, safety, excess, start_window, first_contact: torch.Tensor, touch_n: float) -> None:
        if excess.nonfinite_force_n != safety.hand_table_instant_limit_n:
            raise ValueError("The table force cost reads a non-finite table force as the safety's instant limit.")
        if excess.step_excess.dtype != torch.float32 or safety.cumulative_table_cost.dtype != torch.float32:
            raise ValueError("The fused safety tick runs in float32.")
        self.sensing = sensing
        self.safety = safety
        self.excess = excess
        self.start_window = start_window
        self.first_contact = first_contact
        s = safety
        ema = s.table_force_ema_limit_n is not None
        self._table_constants = (
            float(s.hand_table_instant_limit_n), float(s.hand_object_instant_limit_n), float(s.hand_table_allowance_n),
            float(s.hand_table_duration_cost_rate), float(s.hand_table_excess_force_cost_rate),
            float(s.hand_table_max_cost_rate), float(s.physics_dt), float(s.hand_table_sustained_limit_n),
            int(s.sustained_limit_window_steps), int(ema), float(s.table_force_ema_limit_n) if ema else 0.0,
            float(s.table_force_ema_alpha))
        self._object_constants = (s.backstop_ema_alpha, s.backstop_force_n, s.soft_force_n, s.soft_cost_rate,
                                  s.soft_max_cost_rate, float(s.hand_object_sustained_limit_n))
        self._window_constants = (start_window.gravity, start_window.window_ticks, *start_window._limits)
        self.touch_n = float(touch_n)
        self._launch = KernelLaunch(safety_tick_kernel, sensing.hand_force_n.device)

    def __call__(self, object_pose_w: torch.Tensor, body_mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sensing, s, excess, window = self.sensing, self.safety, self.excess, self.start_window
        forces = sensing._safety_force_n
        self._launch(forces.shape[0], (
            sensing.hand_force_n, sensing.contact_fault, sensing.arm_table_n, sensing.arm_object_total_n,
            object_pose_w, body_mass, *self._table_constants,
            s.cumulative_table_cost, s.table_contact_duration_s, s.table_excess_impulse_n_s, s.table_peak_force_n,
            s.object_peak_force_n, s.table_force_ema_n, s.step_table_force_max_n, s.step_object_force_max_n,
            s.table_contact_events, s.table_sustained_force_steps, s._table_was_contacting,
            s.severe_table_collision_latched, *self._object_constants,
            s.table_trigger_seen, s.object_force_ema_n, s.excessive_object_contact_latched,
            s.cumulative_object_force_cost, s.object_sustained_force_steps, s.old_object_trigger_seen,
            s.object_trigger_counts, s.object_trigger_bodies, s.table_trigger_counts, s.table_trigger_bodies,
            s.hand_object_peak_n,
            excess.cap_n, excess._weight, excess._first, excess.step_excess, excess._log,
            *self._window_constants, window.ticks, window.kind, window.base, window.peaks, window.totals,
            sensing.object_table_force_n, *window._held_constants, window.held, window.held_totals,
            self.touch_n, self.first_contact, forces))
        excess._first = 0
        excess.log_ticks += 1
        s._ticks += 1
        return forces[..., TABLE], forces[..., OBJECT]


__all__ = ["SafetyTick", "safety_tick_kernel"]
