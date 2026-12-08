"""The first 0.5 s of each native episode, per start kind (the reset term's ``start_kind``, written at every reset:
core/mdp/arm_starts.KIND_SELF_STABLE / KIND_HAND_SUPPORTED / KIND_HOVER).

Per episode the window keeps the maxima of the physics ticks' contact samples that the table safety judges (the hand's
and the arm/bracket bodies' per-body table forces, the hand bodies' object forces; task_state._safety_partner_forces)
and of the object's motion from its reset pose. When the window closes - after START_WINDOW_S or at an earlier ending -
it counts the episode for its start kind: the window's summed table force above the soft-cost allowance (the summed
table force the safety's cost starts at, 5 N); its summed hand/object force above OBJECT_FREE_FORCE_N (self-stable and
hover starts) or above the object's weight + SUPPORT_EXCESS_FORCE_N (hand-supported starts); the object moved more
than FALL_POSITION_M or turned more than FALL_ROTATION_RAD (it fell); an overload latch of the safety
(severe_table_collision_latched / excessive_object_contact_latched); any of these; the window ended early; and the
window's largest per-body table and object forces (their episode means). Continuation-pool restores and smoothness
lanes are not counted.

One Warp launch per physics tick over the environments and one per reset over its rows; the counts stay on the device
and ``drain`` reads them once per logger update as [sum, count] pairs (pooled over the ranks by the logger, the same
tags on every rank).
"""

from __future__ import annotations

import math

import torch
import warp as wp
from warp._src.types import is_array

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HAND_SUPPORTED, KIND_HOVER, KIND_SELF_STABLE

wp.set_module_options({"enable_backward": False})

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
# The per-kind columns: episodes, table, object, fell, latch, any, ended early, sum of the per-body table peaks, sum of
# the per-body object peaks.
COLUMNS = 9
# The per-environment window maxima: summed table force, per-body table force, summed object force, per-body object
# force, object displacement, object rotation.
PEAKS = 6
TAGS = ("table_over_5N_rate", "object_force_rate", "object_fell_rate", "overload_latch_rate", "bad_rate",
        "ended_in_window_rate", "table_body_peak_N", "object_body_peak_N")


@wp.func
def _record(n: int, ended: float, kind: wp.array(dtype=wp.int32), peaks: wp.array2d(dtype=wp.float32),
            body_mass: wp.array2d(dtype=wp.float32), gravity: float, latched: bool, table_limit: float,
            free_limit: float, support_excess: float, fall_m: float, fall_rad: float,
            totals: wp.array2d(dtype=wp.float64)):
    k = kind[n]
    weight = float(0.0)
    for b in range(body_mass.shape[1]):
        weight = weight + body_mass[n, b] * gravity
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
    wp.atomic_add(totals, k, 7, wp.float64(peaks[n, 1]))
    wp.atomic_add(totals, k, 8, wp.float64(peaks[n, 3]))


@wp.func
def _force(value: float):
    # A NaN sample counts as no force (the safety latches a non-finite sample itself).
    if wp.isnan(value):
        return float(0.0)
    return wp.max(value, 0.0)


@wp.kernel
def start_window_tick_kernel(
    table_forces: wp.array2d(dtype=wp.float32), object_forces: wp.array2d(dtype=wp.float32),
    pose: wp.array2d(dtype=wp.float32), body_mass: wp.array2d(dtype=wp.float32), gravity: float,
    severe: wp.array(dtype=wp.bool), excessive: wp.array(dtype=wp.bool), window: int, table_limit: float,
    free_limit: float, support_excess: float, fall_m: float, fall_rad: float,
    ticks: wp.array(dtype=wp.int32), kind: wp.array(dtype=wp.int32), base: wp.array2d(dtype=wp.float32),
    peaks: wp.array2d(dtype=wp.float32), totals: wp.array2d(dtype=wp.float64),
):
    n = wp.tid()
    t = ticks[n]
    if t >= window:
        return
    table_sum = float(0.0)
    table_peak = float(0.0)
    object_sum = float(0.0)
    object_peak = float(0.0)
    for b in range(table_forces.shape[1]):
        table = _force(table_forces[n, b])
        obj = _force(object_forces[n, b])
        table_sum = table_sum + table
        table_peak = wp.max(table_peak, table)
        object_sum = object_sum + obj
        object_peak = wp.max(object_peak, obj)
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
    t = t + 1
    ticks[n] = t
    if t == window:
        _record(n, 0.0, kind, peaks, body_mass, gravity, severe[n] or excessive[n], table_limit, free_limit,
                support_excess, fall_m, fall_rad, totals)


@wp.kernel
def start_window_reset_kernel(
    ids: wp.array(dtype=wp.int64), start_kind: wp.array(dtype=wp.int64), pool_kind: wp.array(dtype=wp.int64),
    training: int, pose: wp.array2d(dtype=wp.float32), body_mass: wp.array2d(dtype=wp.float32), gravity: float,
    severe: wp.array(dtype=wp.bool), excessive: wp.array(dtype=wp.bool), window: int, table_limit: float,
    free_limit: float, support_excess: float, fall_m: float, fall_rad: float,
    ticks: wp.array(dtype=wp.int32), kind: wp.array(dtype=wp.int32), base: wp.array2d(dtype=wp.float32),
    peaks: wp.array2d(dtype=wp.float32), totals: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    n = int(ids[i])
    t = ticks[n]
    # The ending episode's open window (it ended before START_WINDOW_S), before the safety's reset.
    if t > 0 and t < window:
        _record(n, 1.0, kind, peaks, body_mass, gravity, severe[n] or excessive[n], table_limit, free_limit,
                support_excess, fall_m, fall_rad, totals)
    k = int(start_kind[n])
    counted = n < training and pool_kind[n] == wp.int64(0) and k >= 0 and k < _KINDS
    if counted:
        kind[n] = k
        ticks[n] = 0
    else:
        kind[n] = -1
        ticks[n] = window
    for j in range(7):
        base[n, j] = pose[n, j]
    for j in range(6):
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

    def __init__(self, num_envs: int, device, *, window_ticks: int, table_limit_n: float, gravity: float) -> None:
        if window_ticks <= 0:
            raise ValueError("The start window needs at least one physics tick.")
        self.device = torch.device(device)
        self.window_ticks = int(window_ticks)
        self.gravity = abs(float(gravity))
        self._limits = (float(table_limit_n), OBJECT_FREE_FORCE_N, SUPPORT_EXCESS_FORCE_N, FALL_POSITION_M,
                        FALL_ROTATION_RAD)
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

    def tick(self, table_forces_n, object_forces_n, object_pose_w, body_mass, severe, excessive) -> None:
        """One physics tick: the safety's per-body (table, object) forces (N, B) of this tick, the object's root pose
        (N, 7), its body masses (N, M) and the safety latches after this tick's update."""
        self._tick(self.ticks.shape[0], (
            table_forces_n, object_forces_n, object_pose_w, body_mass, self.gravity, severe, excessive,
            self.window_ticks, *self._limits, self.ticks, self.kind, self.base, self.peaks, self.totals))

    def reset(self, ids, start_kind, pool_kind, training: int, object_pose_w, body_mass, severe, excessive) -> None:
        """The reset of the rows ``ids`` (an int64 index tensor or a slice of every row), before the safety's: the
        ended episodes' open windows are counted, then the new episodes' windows open with their ``start_kind`` (N,)
        and reset pose - a continuation-pool restore (``pool_kind`` (N,) != 0, None without a pool) or a row at or
        above ``training`` (the smoothness lanes) is not counted."""
        if isinstance(ids, slice):
            ids = self._all_ids[ids]
        self._reset(ids.shape[0], (
            ids, start_kind, self._native if pool_kind is None else pool_kind, int(training), object_pose_w, body_mass,
            self.gravity, severe, excessive, self.window_ticks, *self._limits, self.ticks, self.kind, self.base,
            self.peaks, self.totals))

    def clear(self) -> None:
        self.totals.zero_()

    def drain(self) -> dict[str, list[float]]:
        rows = self.totals.cpu().tolist()
        self.totals.zero_()
        episodes = sum(row[0] for row in rows)
        result = {}
        for name, (count, *values) in zip(START_KIND_NAMES, rows):
            prefix = f"Reset/start_window/{name}/"
            if episodes > 0:
                result[prefix + "episode_share"] = [count, episodes]
            if count > 0:
                result.update({prefix + tag: [value, count] for tag, value in zip(TAGS, values)})
        return result


__all__ = ["START_KIND_NAMES", "START_WINDOW_S", "StartWindowLog", "start_window_reset_kernel",
           "start_window_tick_kernel"]
