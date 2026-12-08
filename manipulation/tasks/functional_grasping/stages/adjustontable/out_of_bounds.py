"""AdjustOnTable's out-of-bounds ending and its causes (the user 11-27).

The ending (``object_out_of_bounds``, a failure, reward -5): the object's centre below the table top by more than
MINIMUM_CENTER_Z_M (the fall rule) at any physics tick of the control step (ladder.LadderState.interval_above carries the
ticks; the user 11-30: "一旦触发就锁住到回合结束，那直接锁住结束掉回合不就行了" - 5 mm, the support's tolerance; until 11-30 2 cm
at the control step), or outside the table's footprint expanded by OUT_OF_BOUNDS_MARGIN_M on every side
(OUT_OF_BOUNDS_X_M / OUT_OF_BOUNDS_Y_M: x -0.45 .. 0.50, y -0.55 .. 0.55; until 11-27 the footprint itself): a held
object near or over the edge does not end the episode (logs/analysis/fr3_ladder_20261125/SURVEY_OUT_OF_BOUNDS.md: of
the mainstream setups only DEXTRAH fails an object held in the air beyond a table-sized box). The table itself keeps
its size (scene_cfg).

Every ending is classified (CAUSES), in this order:

    physics_anomaly    a non-finite object pose or velocity, or a speed above ANOMALY_SPEED_M_S
    dropped_from_hand  below the table top, the hand on the object within the last HAND_CONTACT_WINDOW_S
    fell_from_table    below the table top, no hand contact in that window
    outside_held       outside the box, the hand on the object at the ending
    outside_free       outside the box, no hand contact at the ending

"Hand contact" is the control step's largest hand / arm body force on the object (core/sensing/safety.py,
``step_object_force_max_n``) above POSSESSION_FINGER_FORCE_N. A non-finite pose compares false and does not end the
episode by this term (the rollout's NaN check stops such a run); a non-finite velocity at an ending is an anomaly.

One Warp launch per control step (_out_of_bounds_step: the ending, the steps since the last hand contact, the cause
counters on the device; its torch reference out_of_bounds_reference, bit for bit on the CPU); the counters cross to the
host once per update (OutOfBoundsLog.drain, Metrics/out_of_bounds/*: each cause's share of the endings). No host
synchronisation in the step.
"""

from __future__ import annotations

import math

import torch
import warp as wp
from isaaclab.managers import ManagerTermBase, TerminationTermCfg

from manipulation.tensor_rows import fill_rows, row_index

from ...core.constants import POSSESSION_FINGER_FORCE_N
from ...core.kernels.warp_math import f32
from ...core.scene.scene_cfg import ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M
from ...core.task_state.tracker import get_task_state
from .reference_guidance import KernelLaunch

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

# The fall rule: the object's centre this far below the table top (z = 0) at any tick (table_support.SUPPORT_BELOW_TOP_M).
MINIMUM_CENTER_Z_M = -0.005
# The box: the table's footprint expanded on every side (the user 11-27).
OUT_OF_BOUNDS_MARGIN_M = 0.20
OUT_OF_BOUNDS_X_M = (round(ARM_TABLE_X_BOUNDS_M[0] - OUT_OF_BOUNDS_MARGIN_M, 6),
                     round(ARM_TABLE_X_BOUNDS_M[1] + OUT_OF_BOUNDS_MARGIN_M, 6))
OUT_OF_BOUNDS_Y_M = (round(ARM_TABLE_Y_BOUNDS_M[0] - OUT_OF_BOUNDS_MARGIN_M, 6),
                     round(ARM_TABLE_Y_BOUNDS_M[1] + OUT_OF_BOUNDS_MARGIN_M, 6))
# The classification's windows and bounds.
HAND_CONTACT_WINDOW_S = 0.2
ANOMALY_SPEED_M_S = 20.0
CAUSES = ("fell_from_table", "dropped_from_hand", "outside_held", "outside_free", "physics_anomaly")
_FELL, _DROPPED, _HELD, _FREE, _ANOMALY = (wp.constant(k) for k in range(len(CAUSES)))


@wp.kernel
def _out_of_bounds_step(
    objects: wp.array2d(dtype=float), velocity: wp.array2d(dtype=float), origins: wp.array2d(dtype=float),
    above: wp.array(dtype=wp.bool), hand_force: wp.array(dtype=float), contact_force: float, window: int, minimum_z: float, x_low: float,
    x_high: float, y_low: float, y_high: float, anomaly_speed: float, since: wp.array(dtype=int),
    ended: wp.array(dtype=wp.bool), counts: wp.array(dtype=wp.float64)):
    """out_of_bounds_reference per environment (its docstring)."""
    n = wp.tid()
    contact = hand_force[n] > contact_force
    steps = since[n]
    if contact:
        steps = 0
    elif steps < window:
        steps = steps + 1
    since[n] = steps
    x = objects[n, 0] - origins[n, 0]
    y = objects[n, 1] - origins[n, 1]
    z = objects[n, 2] - origins[n, 2]
    below = z < minimum_z or not above[n]
    outside = x < x_low or x > x_high or y < y_low or y > y_high
    out = below or outside
    ended[n] = out
    if out:
        finite = bool(True)
        for j in range(7):
            if not wp.isfinite(objects[n, j]):
                finite = False
        for j in range(6):
            if not wp.isfinite(velocity[n, j]):
                finite = False
        speed = wp.sqrt(velocity[n, 0] * velocity[n, 0] + velocity[n, 1] * velocity[n, 1]
                        + velocity[n, 2] * velocity[n, 2])
        cause = _FREE
        if not finite or speed > anomaly_speed:
            cause = _ANOMALY
        elif below:
            cause = _FELL
            if steps < window:
                cause = _DROPPED
        elif contact:
            cause = _HELD
        wp.atomic_add(counts, cause, wp.float64(1.0))


def out_of_bounds_reference(objects, velocity, origins, above, hand_force, contact_force: float, window: int,
                            minimum_z: float, x_low: float, x_high: float, y_low: float, y_high: float,
                            anomaly_speed: float, since, ended, counts) -> None:
    """One control step, in place - the torch reference of _out_of_bounds_step (its arguments, in its order).

    ``since`` (N,) int32 the control steps since the last hand contact, capped at ``window`` (the steps of
    HAND_CONTACT_WINDOW_S; 0 at a step with ``hand_force`` above ``contact_force``); ``ended`` (N,) the object's centre
    relative to its environment's origin ``origins`` below ``minimum_z`` - now, or at a tick of the step: ``above``
    False (ladder.LadderState.interval_above) - or outside [x_low, x_high] x [y_low, y_high] (a NaN coordinate compares
    false); ``counts`` (len(CAUSES),) float64 += the endings per cause (module docstring:
    an anomaly for a non-finite pose or ``velocity`` or a linear speed above ``anomaly_speed``, then below the top -
    dropped where since < window, else fell - then outside - held with contact at this step, else free)."""
    contact = hand_force > contact_force
    steps = torch.where(contact, torch.zeros_like(since), torch.where(since < window, since + 1, since))
    since.copy_(steps)
    position = objects[:, :3] - origins
    below = (position[:, 2] < minimum_z) | ~above
    outside = ((position[:, 0] < x_low) | (position[:, 0] > x_high) | (position[:, 1] < y_low)
               | (position[:, 1] > y_high))
    out = below | outside
    ended.copy_(out)
    finite = torch.isfinite(objects).all(-1) & torch.isfinite(velocity).all(-1)
    linear = velocity[:, :3]
    speed = torch.sqrt(linear[:, 0] * linear[:, 0] + linear[:, 1] * linear[:, 1] + linear[:, 2] * linear[:, 2])
    anomaly = ~finite | (speed > anomaly_speed)
    cause = torch.full_like(steps, CAUSES.index("outside_free"))
    cause = torch.where(contact, torch.full_like(cause, CAUSES.index("outside_held")), cause)
    fallen = torch.where(steps < window, torch.full_like(cause, CAUSES.index("dropped_from_hand")),
                         torch.full_like(cause, CAUSES.index("fell_from_table")))
    cause = torch.where(below, fallen, cause)
    cause = torch.where(anomaly, torch.full_like(cause, CAUSES.index("physics_anomaly")), cause)
    counts += torch.bincount(cause[out].long(), minlength=len(CAUSES)).to(counts.dtype)


class ObjectOutOfBounds(ManagerTermBase):
    """The out-of-bounds termination (module docstring) with its cause counters (params: ``minimum_center_z_m``,
    ``workspace_x_bounds_m``, ``workspace_y_bounds_m`` - the fall rule and the box). Per environment the control steps
    since the hand last touched the object (reset to "none in the window" at every episode start)."""

    def __init__(self, cfg: TerminationTermCfg, env) -> None:
        super().__init__(cfg, env)
        n, device = env.num_envs, env.device
        self.window = max(1, int(round(HAND_CONTACT_WINDOW_S / float(env.step_dt))))
        self.since = torch.full((n,), self.window, dtype=torch.int32, device=device)
        self.ended = torch.zeros(n, dtype=torch.bool, device=device)
        self.counts = torch.zeros(len(CAUSES), dtype=torch.float64, device=device)
        self._launch = KernelLaunch(_out_of_bounds_step, device)

    def reset(self, env_ids=None) -> None:
        fill_rows(self.since, row_index(env_ids), self.window)

    def arguments(self, env, minimum_center_z_m, workspace_x_bounds_m, workspace_y_bounds_m) -> tuple:
        tracker = get_task_state(env)
        data = tracker._asset.data
        return (data.root_link_pose_w.torch, data.root_link_vel_w.torch, env.scene.env_origins,
                tracker.ladder.interval_above, tracker.safety.step_object_force_max_n, f32(POSSESSION_FINGER_FORCE_N), self.window,
                f32(minimum_center_z_m), f32(workspace_x_bounds_m[0]), f32(workspace_x_bounds_m[1]),
                f32(workspace_y_bounds_m[0]), f32(workspace_y_bounds_m[1]), f32(ANOMALY_SPEED_M_S), self.since,
                self.ended, self.counts)

    def __call__(self, env, minimum_center_z_m: float, workspace_x_bounds_m: tuple[float, float],
                 workspace_y_bounds_m: tuple[float, float]) -> torch.Tensor:
        get_task_state(env).sync_latest()
        self._launch(env.num_envs, self.arguments(env, minimum_center_z_m, workspace_x_bounds_m,
                                                  workspace_y_bounds_m))
        return self.ended

    def drain(self) -> list[float]:
        """The counters since the last drain (one device-to-host copy), zeroed."""
        values = self.counts.tolist()
        self.counts.zero_()
        return values


class OutOfBoundsLog:
    """The out-of-bounds causes per update (ObjectOutOfBounds' counters, pooled over the ranks): each cause's share of
    the endings as a [count, endings] pair (Metrics/out_of_bounds/<cause>; every cause every update)."""

    def __init__(self, env) -> None:
        self._term = env.termination_manager.get_term_cfg("object_out_of_bounds").func
        if not isinstance(self._term, ObjectOutOfBounds):
            raise ValueError("The out-of-bounds log needs the ObjectOutOfBounds termination.")

    def clear(self) -> None:
        self._term.drain()

    def drain(self) -> dict[str, list[float]]:
        counts = self._term.drain()
        total = float(sum(counts))
        return {f"Metrics/out_of_bounds/{cause}": [float(count), total] for cause, count in zip(CAUSES, counts)}


def console_line(metrics) -> str | None:
    """The console's out-of-bounds line (each cause's share of the update's endings), None without the entries."""
    keys = [f"Metrics/out_of_bounds/{cause}" for cause in CAUSES]
    if not all(key in metrics for key in keys):
        return None
    shares = [float(metrics[key]) for key in keys]
    if not all(math.isfinite(share) for share in shares):
        return None
    labels = ("fell from table", "dropped from hand", "outside held", "outside free", "anomaly")
    return "Out of bounds causes | " + " | ".join(f"{label} {100 * share:.0f}%" for label, share in zip(labels, shares))


__all__ = ["ANOMALY_SPEED_M_S", "CAUSES", "HAND_CONTACT_WINDOW_S", "MINIMUM_CENTER_Z_M", "OUT_OF_BOUNDS_MARGIN_M",
           "OUT_OF_BOUNDS_X_M", "OUT_OF_BOUNDS_Y_M", "ObjectOutOfBounds", "OutOfBoundsLog", "console_line",
           "out_of_bounds_reference"]
