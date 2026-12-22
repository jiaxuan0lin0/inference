"""AdjustOnTable's hand/object safety (the user 11-27): no per-body hand/object overload ending any more, one physics
backstop, a per-body soft cost and the overloads' trigger diagnostics.

* Backstop (the only hand/object ending, ``hand_object_overload``): the smoothed total contact force of the hand and the
  FR3 arm / bracket on the object, F_ema <- F_ema + alpha (F_total - F_ema) every physics tick (alpha
  ``hand_object_backstop_ema_alpha`` 0.1, F_total the sum of the per-body normal-force magnitudes of every hand body and
  every arm / bracket body against the object, 0 at every reset and restore), latches at F_ema >= ``hand_object_backstop
  _force_n`` (100 N); a non-finite hand force sample latches too (a physics fault). Until 11-27 one hand body at 45 N
  at once or at 25 N for 5 ticks ended the episode.
* Soft cost (core's table-cost accumulator form; reward ``hand_object_force_cost``, weight -1): per physics tick
  min(rate x sum over the hand bodies of max(0, F_b - threshold), cap) x dt, one uniform threshold for every hand body,
  thumb and palm included (``hand_object_soft_force_n`` 25 N, ``hand_object_soft_cost_rate`` 0.05 / s per N,
  ``hand_object_soft_max_cost_rate`` 3 / s).
* Diagnostics (log only, device counters, one host transfer per logger update): the old hand/object rule's would-be
  triggers (one hand body >= the instant force, or >= the sustained force for the sustained window; the episode's
  first only) and the hand/table overload latch's triggers (the table part is unchanged), each split into instant and
  sustained (the instant rule wins a tie; a non-finite hand/object sample counts as instant) with the trigger tick's
  argmax body as a per-body histogram.

Per physics tick object_safety_step after core's table part, inside the stage's fused safety tick (safety_tick.py;
the standalone kernel _object_safety_tick and its torch reference object_safety_reference agree bit for bit on the
CPU), no host synchronisation.
"""

from __future__ import annotations

import torch
import warp as wp

from ...core.kernels.warp_math import f32
from ...core.sensing.safety import ContactSafetyState
from .reference_guidance import KernelLaunch

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def object_safety_step(
    n: int, hand_total: float, excess: float, peak: float, arg: int, invalid: bool, arm_object_n: float,
    table_arg: int, table_peak_n: float,
    alpha: float, backstop_n: float, soft_n: float, soft_rate: float, soft_cap: float, dt: float,
    instant_n: float, sustained_n: float, window: wp.int64, table_instant_n: float,
    table_latched: wp.array(dtype=wp.bool), table_seen: wp.array(dtype=wp.bool),
    ema: wp.array(dtype=float), latched: wp.array(dtype=wp.bool), cost: wp.array(dtype=float),
    old_steps: wp.array(dtype=wp.int64), old_seen: wp.array(dtype=wp.bool),
    object_counts: wp.array(dtype=wp.float64), object_bodies: wp.array(dtype=wp.float64),
    table_counts: wp.array(dtype=wp.float64), table_bodies: wp.array(dtype=wp.float64),
    peak_out: wp.array(dtype=float)):
    """object_safety_reference for environment ``n`` from its hand reductions (in body order: the summed hand force, the
    soft excess, the strictly largest force from 0 and its first body), its invalid_object, arm_object and table_peak
    rows and the first largest body of its table forces: the body of _object_safety_tick and of the fused safety tick
    (safety_tick.py)."""
    peak_out[n] = peak
    total = hand_total + arm_object_n
    smoothed = ema[n] + alpha * (total - ema[n])
    ema[n] = smoothed
    if invalid or smoothed >= backstop_n:
        latched[n] = True
    cost[n] = cost[n] + wp.min(soft_rate * excess, soft_cap) * dt
    # The old per-body rule's would-be trigger (the episode's first).
    steps = wp.int64(0)
    if peak >= sustained_n:
        steps = old_steps[n] + wp.int64(1)
    old_steps[n] = steps
    instant = invalid or peak >= instant_n
    if not old_seen[n] and (instant or steps >= window):
        old_seen[n] = True
        if instant:
            wp.atomic_add(object_counts, 0, wp.float64(1.0))
        else:
            wp.atomic_add(object_counts, 1, wp.float64(1.0))
        wp.atomic_add(object_bodies, arg, wp.float64(1.0))
    # The hand/table latch's trigger (core's table part ran before).
    if table_latched[n] and not table_seen[n]:
        table_seen[n] = True
        if table_peak_n >= table_instant_n:
            wp.atomic_add(table_counts, 0, wp.float64(1.0))
        else:
            wp.atomic_add(table_counts, 1, wp.float64(1.0))
        wp.atomic_add(table_bodies, table_arg, wp.float64(1.0))


@wp.kernel
def _object_safety_tick(
    hand_object: wp.array2d(dtype=float), invalid_object: wp.array(dtype=wp.bool),
    arm_object: wp.array(dtype=float), table_forces: wp.array2d(dtype=float), table_peak: wp.array(dtype=float),
    alpha: float, backstop_n: float, soft_n: float, soft_rate: float, soft_cap: float, dt: float,
    instant_n: float, sustained_n: float, window: wp.int64, table_instant_n: float,
    table_latched: wp.array(dtype=wp.bool), table_seen: wp.array(dtype=wp.bool),
    ema: wp.array(dtype=float), latched: wp.array(dtype=wp.bool), cost: wp.array(dtype=float),
    old_steps: wp.array(dtype=wp.int64), old_seen: wp.array(dtype=wp.bool),
    object_counts: wp.array(dtype=wp.float64), object_bodies: wp.array(dtype=wp.float64),
    table_counts: wp.array(dtype=wp.float64), table_bodies: wp.array(dtype=wp.float64),
    peak_out: wp.array(dtype=float)):
    """object_safety_reference per environment (its docstring): the hand reductions in body order (total, soft excess,
    the strictly largest force from 0 and its first body) and the table's first largest body."""
    n = wp.tid()
    total = float(0.0)
    excess = float(0.0)
    peak = float(0.0)
    arg = int(0)
    for b in range(hand_object.shape[1]):
        f = hand_object[n, b]
        total = total + f
        if f > soft_n:
            excess = excess + (f - soft_n)
        if f > peak:
            peak = f
            arg = b
    table_arg = int(0)
    largest = float(-1.0)
    for b in range(table_forces.shape[1]):
        if table_forces[n, b] > largest:
            largest = table_forces[n, b]
            table_arg = b
    object_safety_step(n, total, excess, peak, arg, invalid_object[n], arm_object[n], table_arg, table_peak[n], alpha,
                       backstop_n, soft_n, soft_rate, soft_cap, dt, instant_n, sustained_n, window, table_instant_n,
                       table_latched, table_seen, ema, latched, cost, old_steps, old_seen, object_counts, object_bodies,
                       table_counts, table_bodies, peak_out)


def object_safety_reference(hand_object, invalid_object, arm_object, table_forces, table_peak, alpha: float,
                            backstop_n: float, soft_n: float, soft_rate: float, soft_cap: float, dt: float,
                            instant_n: float, sustained_n: float, window: int, table_instant_n: float, table_latched,
                            table_seen, ema, latched, cost, old_steps, old_seen, object_counts, object_bodies,
                            table_counts, table_bodies, peak_out) -> None:
    """One physics tick, in place - the torch reference of _object_safety_tick (its arguments, in its order; float32,
    sums in body order).

    ``hand_object`` (N, H) the sanitized per-body hand/object forces, ``arm_object`` (N,) the arm / bracket bodies'
    summed object force: total = their sum (hand bodies in order, then the arm), ``ema`` += ``alpha`` (total - ``ema``),
    ``latched`` |= ``invalid_object`` | (``ema`` >= ``backstop_n``); ``cost`` += min(``soft_rate`` * sum_b max(0, F_b -
    ``soft_n``), ``soft_cap``) * ``dt``. The old rule: ``old_steps`` = ``old_steps`` + 1 where the hand peak >=
    ``sustained_n`` else 0; a first trigger (not ``old_seen``; instant = invalid or peak >= ``instant_n``, else steps >=
    ``window``) counts in ``object_counts`` [instant, sustained] and in ``object_bodies`` at the first largest hand body.
    The table: where ``table_latched`` and not ``table_seen``, [instant (peak >= ``table_instant_n``), sustained] and
    the first largest body of ``table_forces`` (N, B, sanitized: a non-finite sample reads 0 or the instant force).
    ``peak_out`` (N,) the tick's largest hand body force, at least 0 (lift.LiftState's put-back)."""
    total = torch.zeros_like(ema)
    excess = torch.zeros_like(ema)
    for b in range(hand_object.shape[1]):
        f = hand_object[:, b]
        total = total + f
        excess = torch.where(f > soft_n, excess + (f - soft_n), excess)
    peak, arg = hand_object.max(dim=1)
    peak = peak.clamp_min(0.0)
    arg = torch.where(hand_object.amax(dim=1) > 0.0, arg, 0)
    peak_out.copy_(peak)
    total = total + arm_object
    ema.copy_(ema + alpha * (total - ema))
    latched |= invalid_object | (ema >= backstop_n)
    cost.copy_(cost + torch.clamp_max(soft_rate * excess, soft_cap) * dt)
    old_steps.copy_(torch.where(peak >= sustained_n, old_steps + 1, 0))
    instant = invalid_object | (peak >= instant_n)
    first = ~old_seen & (instant | (old_steps >= window))
    old_seen |= first
    object_counts += torch.stack(((first & instant).sum(), (first & ~instant).sum())).to(object_counts.dtype)
    object_bodies += torch.bincount(arg[first], minlength=object_bodies.shape[0]).to(object_bodies.dtype)
    table_first = table_latched & ~table_seen
    table_seen |= table_first
    _, table_arg = table_forces.max(dim=1)
    table_instant = table_peak >= table_instant_n
    table_counts += torch.stack(((table_first & table_instant).sum(),
                                 (table_first & ~table_instant).sum())).to(table_counts.dtype)
    table_bodies += torch.bincount(table_arg[table_first], minlength=table_bodies.shape[0]).to(table_bodies.dtype)


class AdjustOnTableContactSafety(ContactSafetyState):
    """core/sensing/safety.ContactSafetyState with this stage's hand/object part (module docstring). The table part is
    core's. ``hand_body_names`` / ``table_body_names``: the columns of the hand's object forces and of the table forces
    (hand, then arm / bracket) the safety receives; ``arm_object_total`` (N,) the arm monitor's summed arm / bracket
    object force of the tick (arm_contacts.ArmContactMonitor, sampled before the update)."""

    def __init__(self, *, hand_body_names, table_body_names, arm_object_total: torch.Tensor,
                 backstop_force_n: float, backstop_ema_alpha: float, soft_force_n: float, soft_cost_rate: float,
                 soft_max_cost_rate: float, **kwargs) -> None:
        super().__init__(**kwargs)
        if not 0.0 < backstop_ema_alpha <= 1.0 or not backstop_force_n > 0.0:
            raise ValueError("The hand/object backstop needs 0 < alpha <= 1 and a positive force.")
        if not soft_force_n >= 0.0 or not soft_cost_rate >= 0.0 or not soft_max_cost_rate > 0.0:
            raise ValueError("The hand/object soft cost needs a non-negative threshold and rate and a positive cap.")
        if self.hand_object_sustained_limit_n is None:
            raise ValueError("The old rule's diagnostics need hand_object_sustained_limit_n.")
        n = self.cumulative_table_cost.shape[0]
        device = self.cumulative_table_cost.device
        self.hand_body_names = tuple(hand_body_names)
        self.table_body_names = tuple(table_body_names)
        self.arm_object_total = arm_object_total
        self.backstop_force_n = float(backstop_force_n)
        self.backstop_ema_alpha = float(backstop_ema_alpha)
        self.soft_force_n = float(soft_force_n)
        self.soft_cost_rate = float(soft_cost_rate)
        self.soft_max_cost_rate = float(soft_max_cost_rate)
        self.object_force_ema_n = torch.zeros(n, device=device)
        self.cumulative_object_force_cost = torch.zeros(n, device=device)
        self.old_object_trigger_seen = torch.zeros(n, dtype=torch.bool, device=device)
        self.table_trigger_seen = torch.zeros(n, dtype=torch.bool, device=device)
        # The latest tick's largest hand body object force [N] (the lift's put-back: no hand force on the object).
        self.hand_object_peak_n = torch.zeros(n, device=device)
        # [instant, sustained] triggers and the trigger bodies (float64 device sums since the last drain).
        self.object_trigger_counts = torch.zeros(2, dtype=torch.float64, device=device)
        self.object_trigger_bodies = torch.zeros(len(self.hand_body_names), dtype=torch.float64, device=device)
        self.table_trigger_counts = torch.zeros(2, dtype=torch.float64, device=device)
        self.table_trigger_bodies = torch.zeros(len(self.table_body_names), dtype=torch.float64, device=device)
        self._ticks = 0
        self._launch = KernelLaunch(_object_safety_tick, device)
        self._constants = (f32(self.backstop_ema_alpha), f32(self.backstop_force_n), f32(self.soft_force_n),
                           f32(self.soft_cost_rate), f32(self.soft_max_cost_rate), f32(self.physics_dt),
                           f32(self.hand_object_instant_limit_n), f32(self.hand_object_sustained_limit_n),
                           int(self.sustained_limit_window_steps), f32(self.hand_table_instant_limit_n))

    def reset_rows(self) -> list:
        return [*super().reset_rows(), *((value, 0) for value in (
            self.object_force_ema_n, self.cumulative_object_force_cost, self.old_object_trigger_seen,
            self.table_trigger_seen))]

    def arguments(self, object_forces_n, invalid_object, table_forces_n, table_peak_n) -> tuple:
        """_object_safety_tick's (and object_safety_reference's) arguments: the hand bodies' columns of the object
        forces (the arm's object columns are zero, its total comes from the arm monitor)."""
        hand = object_forces_n[:, :len(self.hand_body_names)]
        return (hand, invalid_object, self.arm_object_total, table_forces_n, table_peak_n, *self._constants,
                self.severe_table_collision_latched, self.table_trigger_seen, self.object_force_ema_n,
                self.excessive_object_contact_latched, self.cumulative_object_force_cost,
                self.object_sustained_force_steps, self.old_object_trigger_seen, self.object_trigger_counts,
                self.object_trigger_bodies, self.table_trigger_counts, self.table_trigger_bodies,
                self.hand_object_peak_n)

    def _update_object(self, object_forces_n, object_peak_n, invalid_object, table_forces_n, table_peak_n) -> None:
        del object_peak_n
        self._launch(object_forces_n.shape[0], self.arguments(object_forces_n.contiguous(), invalid_object,
                                                              table_forces_n.contiguous(), table_peak_n))
        self._ticks += 1

    def clear(self) -> None:
        for value in (self.object_trigger_counts, self.object_trigger_bodies, self.table_trigger_counts,
                      self.table_trigger_bodies):
            value.zero_()
        self._ticks = 0

    def drain(self) -> dict[str, list[float]]:
        """{tag: [sum, count]} since the last drain, one host transfer: the trigger rates per environment tick
        (SafetyDiag/{object,table}_{instant,sustained}_rate) and each body's share of the triggers
        (SafetyDiag/{object,table}_trigger_body/<body>); the logger pools them over the ranks."""
        values = torch.cat((self.object_trigger_counts, self.object_trigger_bodies, self.table_trigger_counts,
                            self.table_trigger_bodies)).cpu().tolist()
        samples = float(self._ticks * self.cumulative_table_cost.shape[0])
        self.clear()
        h, t = len(self.hand_body_names), len(self.table_body_names)
        obj, obj_bodies = values[:2], values[2:2 + h]
        table, table_bodies = values[2 + h:4 + h], values[4 + h:4 + h + t]
        out = {"SafetyDiag/object_instant_rate": [obj[0], samples],
               "SafetyDiag/object_sustained_rate": [obj[1], samples],
               "SafetyDiag/table_instant_rate": [table[0], samples],
               "SafetyDiag/table_sustained_rate": [table[1], samples]}
        out.update({f"SafetyDiag/object_trigger_body/{name}": [count, obj[0] + obj[1]]
                    for name, count in zip(self.hand_body_names, obj_bodies, strict=True)})
        out.update({f"SafetyDiag/table_trigger_body/{name}": [count, table[0] + table[1]]
                    for name, count in zip(self.table_body_names, table_bodies, strict=True)})
        return out


SAFETY_CONTRACT = {
    "hand_object_ending": "ema_alpha_of_the_total_hand_and_arm_object_force_ge_the_backstop_or_a_nonfinite_hand_sample",
    "hand_object_soft_cost": "min(rate*sum_hand_bodies(max(0,F_b-threshold)),cap)_per_s_uniform_threshold_every_hand_body",
    "hand_table": "unchanged_core_rule",
    "diagnostics": "old_hand_object_rule_and_hand_table_triggers_instant_sustained_argmax_body_log_only",
}


__all__ = ["AdjustOnTableContactSafety", "SAFETY_CONTRACT", "object_safety_reference"]
