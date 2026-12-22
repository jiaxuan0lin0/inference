"""The first 0.5 s of each native episode, per start kind (the reset term's ``start_kind``, written at every reset:
core/mdp/arm_starts.KIND_SELF_STABLE / KIND_HAND_SUPPORTED / KIND_HOVER).

Per episode the window keeps the maxima of the physics ticks' contact samples that the table safety judges (the hand's
and the arm/bracket bodies' per-body table forces, the hand bodies' object forces; safety_tick.py)
and of the object's motion from its reset pose. When the window closes - after START_WINDOW_S or at an earlier ending -
it counts the episode for its start kind: the window's summed table force above the soft-cost allowance (the summed
table force the safety's cost starts at, 5 N); its summed hand/object force above OBJECT_FREE_FORCE_N (self-stable and
hover starts) or above the object's weight + SUPPORT_EXCESS_FORCE_N (hand-supported starts); the object moved more
than FALL_POSITION_M or turned more than FALL_ROTATION_RAD (it fell); an overload latch of the safety
(severe_table_collision_latched / excessive_object_contact_latched); any of these; the window ended early; and the
window's largest per-body table and object forces (their means over the windows without a contact fault). A
non-finite contact sample (a contact fault: core/sensing/contact_sensing.py; it latches the safety) is no measurement:
it is left out of the window's forces, and the window counts as faulted (``contact_fault_rate``) instead of entering the
force means. Continuation-pool restores are not counted.

Held-up starts (start choice v8, logs/analysis/start_choice_design_20261218/DESIGN.md §2.7; monitoring only): per
physics bin of the environment (the reset term's ``native_start_bin``, core/mdp/start_bins.py) and SAPG block, the
counted native episodes, those of them that started held up (a written near start with lift > 0: the reset term's
``start_held_up``), the held-up ones not held at their check tick (NOT_HELD_CHECK_S: the object-table normal force at
least NOT_HELD_SUPPORT_FRACTION of the object's weight on every one of the last NOT_HELD_RUN_S of ticks, or no robot
contact - no hand row and not the arm/bracket at the touch force - on every one of them with the object more than
NOT_HELD_DROP_M below its written height) and those that ended before it. Fixed tags every update (``held_up/``).

Per physics tick start_window_step inside the stage's fused safety tick (safety_tick.py), one Warp launch per reset
over its rows; the counts stay on the device and ``drain`` reads them once per logger update as [sum, count] pairs
(pooled over the ranks by the logger).
"""

from __future__ import annotations

import math

import torch
import warp as wp
from warp._src.types import is_array

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HAND_SUPPORTED, KIND_HOVER, KIND_SELF_STABLE

# No contracted multiply-adds: the stage's fused safety tick (safety_tick.py) compiles this module's funcs the same way.
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

START_WINDOW_S = 0.5
# Indexed by the start kind (the arm start table's kinds 0 .. 2).
_KIND_NAMES = {KIND_SELF_STABLE: "self_stable", KIND_HAND_SUPPORTED: "hand_supported", KIND_HOVER: "hover"}
START_KIND_NAMES = tuple(_KIND_NAMES[kind] for kind in range(len(_KIND_NAMES)))
_HAND_SUPPORTED = wp.constant(KIND_HAND_SUPPORTED)
_KINDS = wp.constant(len(START_KIND_NAMES))
OBJECT_FREE_FORCE_N = 1.0
SUPPORT_EXCESS_FORCE_N = 5.0
FALL_POSITION_M = 0.010
FALL_ROTATION_RAD = math.radians(10.0)
# The per-kind columns: episodes, table, object, fell, latch, any, ended early, faulted, then over the unfaulted
# windows: their count, the sums of their per-body table and object peaks.
COLUMNS = 11
# The per-environment window maxima: summed table force, per-body table force, summed object force, per-body object
# force, object displacement, object rotation, a contact fault (1).
PEAKS = 7
_PEAKS = wp.constant(PEAKS)
# Over the kind's episodes (columns 1 .. 7), then over its unfaulted windows (columns 9, 10 over 8).
RATE_TAGS = ("table_over_5N_rate", "object_force_rate", "object_fell_rate", "overload_latch_rate", "bad_rate",
             "ended_in_window_rate", "contact_fault_rate")
PEAK_TAGS = ("table_body_peak_N", "object_body_peak_N")
# The held-up starts' short window (module docstring; DESIGN.md §2.7: tick 24 and the last 12 ticks at 240 Hz).
NOT_HELD_CHECK_S = 0.1
NOT_HELD_RUN_S = 0.05
NOT_HELD_SUPPORT_FRACTION = 0.2
NOT_HELD_DROP_M = 0.010
# Per (bin, block): counted native episodes, held-up ones, held-up ones not held at the check, held-up ones that ended
# before it. The per-environment state: bin (-1: not a counted held-up episode), block, the run of ticks with table
# support, the run of ticks without robot contact.
HELD_COLUMNS = 4
_HELD_COLUMNS = wp.constant(HELD_COLUMNS)


@wp.func
def _weight(n: int, body_mass: wp.array2d(dtype=wp.float32), gravity: float):
    weight = float(0.0)
    for b in range(body_mass.shape[1]):
        weight = weight + body_mass[n, b] * gravity
    return weight


@wp.func
def _record(n: int, ended: float, kind: wp.array(dtype=wp.int32), peaks: wp.array2d(dtype=wp.float32),
            body_mass: wp.array2d(dtype=wp.float32), gravity: float, latched: bool, table_limit: float,
            free_limit: float, support_excess: float, fall_m: float, fall_rad: float,
            totals: wp.array2d(dtype=wp.float64)):
    k = kind[n]
    weight = _weight(n, body_mass, gravity)
    table_bad = peaks[n, 0] > table_limit
    object_limit = free_limit
    if k == _HAND_SUPPORTED:
        object_limit = weight + support_excess
    object_bad = peaks[n, 2] > object_limit
    fell = peaks[n, 4] > fall_m or peaks[n, 5] > fall_rad
    bad = table_bad or object_bad or fell or latched
    wp.atomic_add(totals, k, 0, wp.float64(1.0))
    if table_bad:
        wp.atomic_add(totals, k, 1, wp.float64(1.0))
    if object_bad:
        wp.atomic_add(totals, k, 2, wp.float64(1.0))
    if fell:
        wp.atomic_add(totals, k, 3, wp.float64(1.0))
    if latched:
        wp.atomic_add(totals, k, 4, wp.float64(1.0))
    if bad:
        wp.atomic_add(totals, k, 5, wp.float64(1.0))
    wp.atomic_add(totals, k, 6, wp.float64(ended))
    if peaks[n, 6] > 0.0:
        wp.atomic_add(totals, k, 7, wp.float64(1.0))
    else:
        wp.atomic_add(totals, k, 8, wp.float64(1.0))
        wp.atomic_add(totals, k, 9, wp.float64(peaks[n, 1]))
        wp.atomic_add(totals, k, 10, wp.float64(peaks[n, 3]))


@wp.func
def _force(value: float):
    # A non-finite sample is no measurement (the safety latches it itself; the window counts it as a fault).
    if not wp.isfinite(value):
        return float(0.0)
    return wp.max(value, 0.0)


@wp.func
def start_window_step(
    n: int, table_sum: float, table_peak: float, object_sum: float, object_peak: float, fault: float,
    pose: wp.array2d(dtype=wp.float32), body_mass: wp.array2d(dtype=wp.float32), gravity: float, latched: bool,
    window: int, table_limit: float, free_limit: float, support_excess: float, fall_m: float, fall_rad: float,
    ticks: wp.array(dtype=wp.int32), kind: wp.array(dtype=wp.int32), base: wp.array2d(dtype=wp.float32),
    peaks: wp.array2d(dtype=wp.float32), totals: wp.array2d(dtype=wp.float64),
    object_table: float, robot_contact: bool, check_tick: int, run_ticks: int, support_fraction: float, drop_m: float,
    held: wp.array2d(dtype=wp.int32), held_totals: wp.array3d(dtype=wp.float64),
):
    """Environment ``n``'s tick from its body reductions (start_window_tick_kernel: the summed and largest ``_force`` of
    the table and object samples in body order, ``fault`` 1 where a sample is non-finite), ``latched`` (an overload
    latch of the safety after this tick's update), the object-table normal force ``object_table`` and whether a robot
    row touches the object ``robot_contact``: the body of start_window_tick_kernel and of the fused safety tick
    (safety_tick.py)."""
    t = ticks[n]
    if t >= window:
        return
    # A held-up start's short window (module docstring), up to its check tick.
    b = held[n, 0]
    if b >= 0 and t < check_tick:
        supported = held[n, 2] + 1
        if _force(object_table) < support_fraction * _weight(n, body_mass, gravity):
            supported = 0
        held[n, 2] = supported
        free = held[n, 3] + 1
        if robot_contact:
            free = 0
        held[n, 3] = free
        if t + 1 == check_tick:
            dropped = base[n, 2] - pose[n, 2] > drop_m
            if supported >= run_ticks or (free >= run_ticks and dropped):
                wp.atomic_add(held_totals, b, held[n, 1], 2, wp.float64(1.0))
    shift = wp.vec3(pose[n, 0] - base[n, 0], pose[n, 1] - base[n, 1], pose[n, 2] - base[n, 2])
    moved = wp.length(shift)
    q = wp.vec4(pose[n, 3], pose[n, 4], pose[n, 5], pose[n, 6])
    q0 = wp.vec4(base[n, 3], base[n, 4], base[n, 5], base[n, 6])
    cosine = wp.abs(wp.dot(q, q0)) / (wp.length(q) * wp.length(q0))
    turned = 2.0 * wp.acos(wp.min(cosine, 1.0))
    # A non-finite pose counts as a fall.
    if not (moved <= 1.0e30):
        moved = 1.0e30
    if not (turned <= 1.0e30):
        turned = 1.0e30
    peaks[n, 0] = wp.max(peaks[n, 0], table_sum)
    peaks[n, 1] = wp.max(peaks[n, 1], table_peak)
    peaks[n, 2] = wp.max(peaks[n, 2], object_sum)
    peaks[n, 3] = wp.max(peaks[n, 3], object_peak)
    peaks[n, 4] = wp.max(peaks[n, 4], moved)
    peaks[n, 5] = wp.max(peaks[n, 5], turned)
    peaks[n, 6] = wp.max(peaks[n, 6], fault)
    t = t + 1
    ticks[n] = t
    if t == window:
        _record(n, 0.0, kind, peaks, body_mass, gravity, latched, table_limit, free_limit, support_excess, fall_m,
                fall_rad, totals)


@wp.kernel
def start_window_tick_kernel(
    table_forces: wp.array2d(dtype=wp.float32), object_forces: wp.array2d(dtype=wp.float32),
    pose: wp.array2d(dtype=wp.float32), body_mass: wp.array2d(dtype=wp.float32), gravity: float,
    severe: wp.array(dtype=wp.bool), excessive: wp.array(dtype=wp.bool), window: int, table_limit: float,
    free_limit: float, support_excess: float, fall_m: float, fall_rad: float,
    ticks: wp.array(dtype=wp.int32), kind: wp.array(dtype=wp.int32), base: wp.array2d(dtype=wp.float32),
    peaks: wp.array2d(dtype=wp.float32), totals: wp.array2d(dtype=wp.float64),
    object_table: wp.array(dtype=wp.float32), arm_object: wp.array(dtype=wp.float32), touch_n: float, check_tick: int,
    run_ticks: int, support_fraction: float, drop_m: float, held: wp.array2d(dtype=wp.int32),
    held_totals: wp.array3d(dtype=wp.float64),
):
    n = wp.tid()
    table_sum = float(0.0)
    table_peak = float(0.0)
    object_sum = float(0.0)
    object_peak = float(0.0)
    fault = float(0.0)
    touched = int(0)  # a loop-carried flag as an int (safety_tick.py)
    for b in range(table_forces.shape[1]):
        if not (wp.isfinite(table_forces[n, b]) and wp.isfinite(object_forces[n, b])):
            fault = 1.0
        if wp.isfinite(object_forces[n, b]) and object_forces[n, b] >= touch_n:
            touched = 1
        table = _force(table_forces[n, b])
        obj = _force(object_forces[n, b])
        table_sum = table_sum + table
        table_peak = wp.max(table_peak, table)
        object_sum = object_sum + obj
        object_peak = wp.max(object_peak, obj)
    robot = touched != 0 or (wp.isfinite(arm_object[n]) and arm_object[n] >= touch_n)
    start_window_step(n, table_sum, table_peak, object_sum, object_peak, fault, pose, body_mass, gravity,
                      severe[n] or excessive[n], window, table_limit, free_limit, support_excess, fall_m, fall_rad,
                      ticks, kind, base, peaks, totals, object_table[n], robot, check_tick, run_ticks,
                      support_fraction, drop_m, held, held_totals)


@wp.kernel
def start_window_reset_kernel(
    ids: wp.array(dtype=wp.int64), start_kind: wp.array(dtype=wp.int64), pool_kind: wp.array(dtype=wp.int64),
    pose: wp.array2d(dtype=wp.float32), body_mass: wp.array2d(dtype=wp.float32), gravity: float,
    severe: wp.array(dtype=wp.bool), excessive: wp.array(dtype=wp.bool), window: int, table_limit: float,
    free_limit: float, support_excess: float, fall_m: float, fall_rad: float,
    ticks: wp.array(dtype=wp.int32), kind: wp.array(dtype=wp.int32), base: wp.array2d(dtype=wp.float32),
    peaks: wp.array2d(dtype=wp.float32), totals: wp.array2d(dtype=wp.float64),
    held_up: wp.array(dtype=wp.bool), bins: wp.array(dtype=wp.int64), blocks: wp.array(dtype=wp.int64),
    check_tick: int, held: wp.array2d(dtype=wp.int32), held_totals: wp.array3d(dtype=wp.float64),
):
    i = wp.tid()
    n = int(ids[i])
    t = ticks[n]
    # The ending episode's open window (it ended before START_WINDOW_S), before the safety's reset.
    if t > 0 and t < window:
        _record(n, 1.0, kind, peaks, body_mass, gravity, severe[n] or excessive[n], table_limit, free_limit,
                support_excess, fall_m, fall_rad, totals)
    # A held-up episode that ended before its check tick.
    if held[n, 0] >= 0 and t < check_tick:
        wp.atomic_add(held_totals, held[n, 0], held[n, 1], 3, wp.float64(1.0))
    k = int(start_kind[n])
    counted = pool_kind[n] == wp.int64(0) and k >= 0 and k < _KINDS
    held[n, 0] = -1
    held[n, 2] = 0
    held[n, 3] = 0
    if counted:
        kind[n] = k
        ticks[n] = 0
        b = int(bins[n])
        block = int(blocks[n])
        wp.atomic_add(held_totals, b, block, 0, wp.float64(1.0))
        if held_up[n]:
            held[n, 0] = b
            held[n, 1] = block
            wp.atomic_add(held_totals, b, block, 1, wp.float64(1.0))
    else:
        kind[n] = -1
        ticks[n] = window
    for j in range(7):
        base[n, j] = pose[n, j]
    for j in range(_PEAKS):
        peaks[n, j] = 0.0


def _launcher(kernel, device: torch.device):
    """CachedLaunch on CUDA; a plain wp.launch on the CPU (the unit test)."""
    if device.type == "cuda":
        return CachedLaunch(kernel, device)
    dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in kernel.adj.args]

    def launch(dim, args):
        if dim > 0:
            wp.launch(kernel, dim=dim, device="cpu", inputs=[
                value if dtype is None else wp.from_torch(value, dtype=dtype) for value, dtype in zip(args, dtypes)])
    return launch


class StartWindowLog:
    """The per-start-kind window counts (module docstring): ``tick`` after every physics tick's safety update,
    ``reset`` at every reset before the safety's, ``drain`` / ``clear`` at the logger update."""

    def __init__(self, num_envs: int, device, *, window_ticks: int, table_limit_n: float, gravity: float,
                 check_ticks: int, run_ticks: int, bins: int, blocks: int) -> None:
        """``check_ticks`` / ``run_ticks``: NOT_HELD_CHECK_S / NOT_HELD_RUN_S in physics ticks; ``bins``: the physics
        bins (start_bins.START_BINS), ``blocks``: the SAPG blocks (balanced_failure.policy_blocks)."""
        if window_ticks <= 0:
            raise ValueError("The start window needs at least one physics tick.")
        if not 0 < run_ticks <= check_ticks < window_ticks:
            raise ValueError("The held-up check needs 0 < run ticks <= check tick < the window's ticks.")
        self.device = torch.device(device)
        self.window_ticks = int(window_ticks)
        self.gravity = abs(float(gravity))
        self._limits = (float(table_limit_n), OBJECT_FREE_FORCE_N, SUPPORT_EXCESS_FORCE_N, FALL_POSITION_M,
                        FALL_ROTATION_RAD)
        self.check_ticks = int(check_ticks)
        self._held_constants = (self.check_ticks, int(run_ticks), NOT_HELD_SUPPORT_FRACTION, NOT_HELD_DROP_M)
        self.held = torch.zeros(num_envs, 4, dtype=torch.int32, device=self.device)
        self.held[:, 0] = -1
        self.held_totals = torch.zeros(int(bins), int(blocks), HELD_COLUMNS, dtype=torch.float64, device=self.device)
        # Closed until the first reset opens a window.
        self.ticks = torch.full((num_envs,), self.window_ticks, dtype=torch.int32, device=self.device)
        self.kind = torch.full((num_envs,), -1, dtype=torch.int32, device=self.device)
        self.base = torch.zeros(num_envs, 7, dtype=torch.float32, device=self.device)
        self.peaks = torch.zeros(num_envs, PEAKS, dtype=torch.float32, device=self.device)
        self.totals = torch.zeros(len(START_KIND_NAMES), COLUMNS, dtype=torch.float64, device=self.device)
        self._all_ids = torch.arange(num_envs, dtype=torch.int64, device=self.device)
        self._native = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self._tick = _launcher(start_window_tick_kernel, self.device)
        self._reset = _launcher(start_window_reset_kernel, self.device)

    def tick(self, table_forces_n, object_forces_n, object_pose_w, body_mass, severe, excessive, object_table_n,
             arm_object_n, touch_n: float) -> None:
        """One physics tick: the safety's per-body (table, object) forces (N, B) of this tick, the object's root pose
        (N, 7), its body masses (N, M), the safety latches after this tick's update, the object-table normal force (N,),
        the arm/bracket-object force (N,) and the touch force of a robot contact."""
        self._tick(self.ticks.shape[0], (
            table_forces_n, object_forces_n, object_pose_w, body_mass, self.gravity, severe, excessive,
            self.window_ticks, *self._limits, self.ticks, self.kind, self.base, self.peaks, self.totals,
            object_table_n, arm_object_n, float(touch_n), *self._held_constants, self.held, self.held_totals))

    def reset(self, ids, start_kind, pool_kind, object_pose_w, body_mass, severe, excessive, held_up, bins,
              blocks) -> None:
        """The reset of the rows ``ids`` (an int64 index tensor or a slice of every row), before the safety's: the
        ended episodes' open windows are counted, then the new episodes' windows open with their ``start_kind`` (N,)
        and reset pose - a continuation-pool restore (``pool_kind`` (N,) != 0, None without a pool) is not counted -,
        each counted one in its physics bin ``bins`` (N,) and SAPG block ``blocks`` (N,), held up where ``held_up``
        (N,)."""
        if isinstance(ids, slice):
            ids = self._all_ids[ids]
        self._reset(ids.shape[0], (
            ids, start_kind, self._native if pool_kind is None else pool_kind, object_pose_w, body_mass,
            self.gravity, severe, excessive, self.window_ticks, *self._limits, self.ticks, self.kind, self.base,
            self.peaks, self.totals, held_up, bins, blocks, self.check_ticks, self.held, self.held_totals))

    def clear(self) -> None:
        self.totals.zero_()
        self.held_totals.zero_()

    def drain(self) -> dict[str, list[float]]:
        bins, blocks = self.held_totals.shape[:2]
        values = torch.cat((self.totals.reshape(-1), self.held_totals.reshape(-1))).cpu()
        self.clear()
        rows = values[:self.totals.numel()].reshape(self.totals.shape).tolist()
        held = values[self.totals.numel():].reshape(bins, blocks, HELD_COLUMNS)
        result = self._held_metrics(held.sum(1), "bin") | self._held_metrics(held.sum(0), "block")
        episodes = sum(row[0] for row in rows)
        for name, row in zip(START_KIND_NAMES, rows):
            prefix = f"Reset/start_window/{name}/"
            count, unfaulted = row[0], row[8]
            if episodes > 0:
                result[prefix + "episode_share"] = [count, episodes]
            if count > 0:
                result.update({prefix + tag: [value, count] for tag, value in zip(RATE_TAGS, row[1:8])})
            if unfaulted > 0:
                result.update({prefix + tag: [value, unfaulted] for tag, value in zip(PEAK_TAGS, row[9:11])})
        return result

    @staticmethod
    def _held_metrics(held: torch.Tensor, axis: str) -> dict[str, list[float]]:
        """The held-up counts (K, HELD_COLUMNS) per bin or block as fixed [sum, count] tags: the held-up share of the
        counted native episodes, then over the held-up episodes the not-held and the ended-before-check rates."""
        result = {}
        for index, (native, held_up, not_held, ended) in enumerate(held.tolist()):
            prefix = f"Reset/start_window/held_up/{axis}{index}/"
            result[prefix + "share"] = [held_up, native]
            result[prefix + "not_held_rate"] = [not_held, held_up]
            result[prefix + "ended_before_check_rate"] = [ended, held_up]
        return result


__all__ = ["HELD_COLUMNS", "NOT_HELD_CHECK_S", "NOT_HELD_RUN_S", "START_KIND_NAMES", "START_WINDOW_S",
           "StartWindowLog", "start_window_reset_kernel", "start_window_tick_kernel"]
