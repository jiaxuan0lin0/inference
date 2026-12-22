"""Near-start force filter (user 11-26): the training hold of stored near starts in the real AdjustOnTable env.

Each candidate - a stored near start of the v6 arm start table, (target id, orientation index within the target,
level index into START_LEVELS, cell index within the orientation) - is pinned on a lane of its object through the
reset's filter hook (core/mdp/arm_reset.py ``pin_starts``: the slot, the stored cell, jitter 0 - the cell centre the
table stores - and dh 0), and the env's real reset runs: the composite placement, the reset IK (a start whose IK falls
back to a hover cell reads KIND_HOVER in ``start_kind``: an IK reject, not a physics one), the writes, the action
terms' reset (the FR3 held target = ramp = the written joints, the hand target = the measured joints, tau_ff 0), the
sensor model's restart, the task state. Then zero actions under the FR3 joint PD (PhysX's implicit drive) with gravity
compensation from the first tick for HOLD_S (0.5 s: HOLD_S / step_dt control steps, their physics ticks) - the
verdict's window: the motion, the force statistics and the failure terminations are frozen at its end, before the
hand-over step that forces the next reset (its ticks and terminations count for nothing; review 12-01: until then the
window ran one control step long, 124 ticks). Twice ("both passes"): the same start again on the same lane, a new
episode - the lane's startup draws of the domain randomization (the arm joints' K / D and friction, the material
friction factors, the object density: startup events) are the same in both passes, the per-episode ones (the reset's
draws - here pinned: jitter 0, dh 0 -, the sensor model's and the delays' episode draws) are drawn again; not two
independent plant draws. Resets are the step's own auto-resets (a time-out forced on every lane), the path training's
resets take.

Per lane and pass: the first failure termination - the env's own terms, whatever the training's rules are
(stages/adjustontable/terminations.py, core/sensing/safety.py: on the FR3 line since the table clamp of 11-27
hand_table_overload is the total table force's per-tick EMA at or above the task state's table_force_ema_limit_n (the
arm a plain joint PD since 12-01); hand_object_overload; object_out_of_bounds, the object's centre below
the top) - and per physics tick (a wrapper on the safety update that only reads its inputs) the per-body peaks
(hand-table, arm/bracket-table, hand-object), the sums over bodies, the sustained levels (``*_sustained_max``: the
largest force the per-tick peak over the bodies - the table side over the hand and the arm / bracket bodies, the
object side over the hand bodies - stayed at or above for SUSTAIN_TICKS consecutive ticks: the measure of the
historical safety counter, core/sensing/safety.py table_sustained_force_steps, whose peak's body may change from tick
to tick; not one body's own run), the safety's own counters, peaks and table-force EMA, the object-table force minus
the weight, the object's shift and rotation after HOLD_S and its end speed (linear and angular, the mean over the
window's last END_WINDOW_S), and the written start (object position, arm joints, start kind). A candidate is rejected
when a pass started from the hover fallback (``ik_fallback``), else when either pass ends with a failure termination,
else when the object moved (fell) in either pass: beyond its kind's FALL_LIMITS_BY_KIND (shift, rotation, end speed).
The 11-26 per-body force rule (force_rule_1126) is applied on top by the merge.

Scheduling (12-01, HoldStream): a pass that rejects a candidate is its last - its verdict cannot change, so pass 2
holds pass 1's survivors only (``held`` records the passes held; the rule above is unchanged). Every episode each
lane takes the next queued hold of a candidate of its object, whatever group (work unit) and pass it belongs to, so
the episodes stay full when the env's lanes per object follow the holds per object (the script's lane quotas,
clone_strategy.apportion_lanes) instead of the training's equal share per object. A candidate's later passes run on
the lane of its first (queued ahead of new holds there), as before: the lane's startup draws stay the candidate's, a
pass redraws the per-episode ones.

Siblings (review 12-01, sibling_cells): the filter holds one representative cell per (target, orientation, level)
group and a failure drops the group. For a target that would lose every near cell that way (hover-only after the
fold), up to SIBLINGS_PER_GROUP further cells of each of its dropped groups are held the same way; a sibling that is
accepted and passes force_rule_1126 is kept by itself (fold_arm_start_rejects.py --keep), the rest of its group stays
dropped.

Offline tool: host reads once per control step are fine here.
"""

from __future__ import annotations

import collections
import math
import time
import warnings

import numpy as np
import torch

HOLD_S = 0.5
# The training's non-time-out endings in its termination order; a start whose physics turns non-finite (solver_fault,
# the Newton port) is rejected like a failure.
FAILURE_TERMS = ("hand_table_overload", "hand_object_overload", "object_out_of_bounds", "solver_fault")
# The reject causes: the failure terms' indices, then the fall (the object moved), the IK fallback, and a candidate the
# table no longer stores (an earlier fold - the posture rule - cleared it; not held); -1 accepted.
REJECT_CAUSES = FAILURE_TERMS + ("object_moved", "ik_fallback", "not_stored")
END_WINDOW_S = 0.1
# The fall limits per start kind (shift mm, rotation deg, end speed mm/s, end angular speed deg/s; 11-26, from the
# preview's hold): a self-stable start may not move; a hand-supported one may settle into the hand but not fall - more
# than 50 mm or 30 deg, or still moving at the end (3x the self-stable resting jitter of 4 mm/s and 4.3 deg/s, floored).
FALL_LIMITS_BY_KIND = {0: (10.0, 10.0, math.inf, math.inf), 1: (50.0, 30.0, 20.0, 12.8)}
SUSTAIN_TICKS = 5
PASSES = 2
# The 11-26 per-body force rule (the training's per-body endings until 11-27; force_rule_1126): the instant force of one
# body and the sustained level (the per-tick peak over the bodies for SUSTAIN_TICKS consecutive ticks) [N].
FORCE_RULE_1126_INSTANT_N = 45.0
FORCE_RULE_1126_SUSTAINED_N = 25.0
# Sibling cells held per dropped group of a target that would end hover-only (sibling_cells; the user 12-01: N = 4).
SIBLINGS_PER_GROUP = 4
# The groups of a would-be hover-only target, closest to passing first, whose every free sibling is held (review 12-01
# round 2: the review's retest held every sibling of each target's two closest groups and found its 6 passing cells
# there; a budgeted spread of 4 missed them).
SIBLINGS_EXHAUSTIVE_GROUPS = 2
MOTION = ("shift_mm", "rotation_deg", "end_speed_mm_s", "end_angular_speed_deg_s")
STATS = ("hand_table_body_max", "arm_table_body_max", "table_sum_max", "hand_table_sum_max", "hand_object_body_max",
         "hand_object_sum_max", "table_sustained_max", "object_sustained_max", "object_table_minus_weight_max",
         "object_table_minus_weight_min", "table_sum_tick1", "hand_object_sum_tick1", "arm_table_tick1",
         "object_table_minus_weight_tick1", "object_table_minus_weight_last", "hand_object_sum_last",
         "table_counter_max", "object_counter_max", "safety_table_peak", "safety_object_peak", "table_force_ema_max",
         "object_weight_n")


class TickRecorder:
    """Per-tick force statistics of the lanes in their hold window (a wrapper that only reads the safety inputs; the
    caller closes ``window`` where a lane's verdict is frozen). ``history`` keeps the last SUSTAIN_TICKS per-tick peaks
    over the bodies (table: every table column; object: the hand columns), so its minimum is the level the peak held
    for SUSTAIN_TICKS consecutive ticks (the safety counter's measure; the peak's body may change)."""

    def __init__(self, env, arm_columns: int) -> None:
        from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

        self.env = env
        self.tracker = get_task_state(env)
        self.arm_columns = arm_columns
        n, device = env.num_envs, env.device
        self.window = torch.zeros(n, dtype=torch.bool, device=device)
        self.ticks = torch.zeros(n, dtype=torch.long, device=device)
        self.values = {name: torch.zeros(n, device=device) for name in STATS}
        self.history = torch.zeros(SUSTAIN_TICKS, 2, n, device=device)
        safety = self.tracker.safety
        self._update = safety.update
        safety.update = self._wrapped

    def begin(self, lanes_mask: torch.Tensor) -> None:
        self.window.copy_(lanes_mask)
        self.ticks.zero_()
        for name, value in self.values.items():
            value.fill_(math.inf if name.endswith("_min") else 0.0)
        self.history.zero_()

    def _wrapped(self, table_forces, object_forces):
        self._update(table_forces, object_forces)
        t = torch.nan_to_num(table_forces.float(), nan=1e9, posinf=1e9).clamp_min(0.0)
        o = torch.nan_to_num(object_forces.float(), nan=1e9, posinf=1e9).clamp_min(0.0)
        hand = t.shape[1] - self.arm_columns
        weight = self.tracker._object_weight_n().float()
        excess = self.tracker.object_table_contact_force_n.float() - weight
        row = {"hand_table_body_max": t[:, :hand].amax(1), "arm_table_body_max": t[:, hand:].amax(1),
               "table_sum_max": t.sum(1), "hand_table_sum_max": t[:, :hand].sum(1),
               "hand_object_body_max": o[:, :hand].amax(1), "hand_object_sum_max": o[:, :hand].sum(1),
               "object_table_minus_weight_max": excess, "object_table_minus_weight_min": excess,
               "object_weight_n": weight}
        self.history = torch.roll(self.history, 1, 0)
        self.history[0, 0] = t.amax(1)
        self.history[0, 1] = o[:, :hand].amax(1)
        sustained = self.history.amin(0)
        row["table_sustained_max"], row["object_sustained_max"] = sustained[0], sustained[1]
        safety = self.tracker.safety
        row["table_counter_max"] = safety.table_sustained_force_steps.float()
        row["object_counter_max"] = safety.object_sustained_force_steps.float()
        row["safety_table_peak"] = safety.table_peak_force_n.float()
        row["safety_object_peak"] = safety.object_peak_force_n.float()
        row["table_force_ema_max"] = safety.table_force_ema_n.float()
        w = self.window
        for name, value in row.items():
            reduce = torch.minimum if name.endswith("_min") else torch.maximum
            self.values[name] = torch.where(w, reduce(self.values[name], value), self.values[name])
        first = w & (self.ticks == 0)
        for name, value in (("table_sum_tick1", row["table_sum_max"]), ("hand_object_sum_tick1",
                            row["hand_object_sum_max"]), ("arm_table_tick1", t[:, hand:].sum(1)),
                            ("object_table_minus_weight_tick1", excess)):
            self.values[name] = torch.where(first, value, self.values[name])
        for name, value in (("object_table_minus_weight_last", excess), ("hand_object_sum_last",
                            row["hand_object_sum_max"])):
            self.values[name] = torch.where(w, value, self.values[name])
        self.ticks += w.long()


def _rotation_angle_deg(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    dot = (q0 * q1).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(dot))


def _empty_holds(passes: int, count: int, hand_joints: int) -> dict:
    """Per-pass arrays of ``count`` candidates before any hold: ``held`` False, the indices -1, the values nan."""
    return {"held": np.zeros((passes, count), dtype=bool), "cause": np.full((passes, count), -1),
            "step": np.full((passes, count), -1), "start_kind": np.full((passes, count), -1),
            "start_object_position": np.full((passes, count, 3), np.nan),
            "start_object_quaternion_xyzw": np.full((passes, count, 4), np.nan),
            "start_arm_q": np.full((passes, count, 7), np.nan),
            "start_hand_q": np.full((passes, count, hand_joints), np.nan),
            **{name: np.full((passes, count), np.nan) for name in MOTION + STATS}}


def fall_limits_of(kind: np.ndarray, fall_limits: dict | None = None) -> np.ndarray:
    """(4, C) the fall limits (shift mm, rotation deg, speed mm/s, angular speed deg/s) of start kinds ``kind`` (C,):
    FALL_LIMITS_BY_KIND updated by ``fall_limits``, a kind without an entry the self-stable one."""
    limits_by_kind = FALL_LIMITS_BY_KIND | (fall_limits or {})
    kind = np.asarray(kind)
    limits = np.tile(np.asarray(limits_by_kind[0], dtype=float)[:, None], (1, len(kind)))
    for k, value in limits_by_kind.items():
        limits[:, kind == k] = np.asarray(value, dtype=float)[:, None]
    return limits


def _moved(motion: dict, limits: np.ndarray) -> np.ndarray:
    """Whether a hold moved the object beyond ``limits`` (4, C): ``motion`` the MOTION arrays (..., C), nan none."""
    with np.errstate(invalid="ignore"):
        return ((np.nan_to_num(motion["shift_mm"]) > limits[0]) | (np.nan_to_num(motion["rotation_deg"]) > limits[1])
                | (np.nan_to_num(motion["end_speed_mm_s"]) > limits[2])
                | (np.nan_to_num(motion["end_angular_speed_deg_s"]) > limits[3]))


def pass_rejects(out: dict, fall_limits: dict | None = None) -> np.ndarray:
    """(passes, C) whether each held pass rejects its candidate by itself: its start the hover fallback, a failure
    termination, or the object moved beyond the fall limits of the FIRST pass's start kind (the verdict's limits)."""
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER

    limits = fall_limits_of(out["start_kind"][0], fall_limits)
    return out["held"] & ((out["start_kind"] == KIND_HOVER) | (out["cause"] >= 0) | _moved(out, limits))


def verdict(out: dict, fall_limits: dict | None = None) -> dict:
    """``out`` (the per-pass arrays; a pass not held: indices -1, values nan) with the reject rule applied: ``reject``
    (C,) the index into REJECT_CAUSES or -1 - not_stored where no pass was held (the table no longer stores the
    candidate), else ik_fallback where a pass started from the hover fallback, else the first failing pass's failure
    term, else object_moved where a pass moved the object beyond the fall limits of the first pass's start kind -
    ``accepted`` (C,), ``reject_causes`` and ``fall_limits`` (4, C). A candidate whose pass k rejects it is not held
    in later passes (HoldStream): no later pass can turn a reject into an accept."""
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER

    count = out["cause"].shape[1]
    failed = out["cause"] >= 0
    first = np.where(failed.any(0), out["cause"][failed.argmax(0), np.arange(count)], -1)
    limits = fall_limits_of(out["start_kind"][0], fall_limits)
    moved = _moved(out, limits).any(0)
    fallback = (out["start_kind"] == KIND_HOVER).any(0)
    held = out["held"][0]
    out["reject"] = np.where(~held, REJECT_CAUSES.index("not_stored"), np.where(
        fallback, REJECT_CAUSES.index("ik_fallback"),
        np.where(first >= 0, first, np.where(moved, REJECT_CAUSES.index("object_moved"), -1))))
    out["accepted"] = out["reject"] < 0
    out["reject_causes"] = np.array(REJECT_CAUSES)
    out["fall_limits"] = limits
    return out


def force_rule_1126(out: dict) -> np.ndarray:
    """(C,) whether a candidate's held passes (``out``: STATS (passes, C), nan where not held) meet the 11-26 per-body
    force rule (the training's per-body endings until 11-27; applied on top of the verdict by the merge): one body at
    FORCE_RULE_1126_INSTANT_N or more - a hand body against the object, a hand body or an arm / bracket body against
    the table - or a sustained level (TickRecorder: the per-tick peak over the bodies at FORCE_RULE_1126_SUSTAINED_N or
    more for SUSTAIN_TICKS consecutive ticks, the historical safety counter's meaning; the peak's body may change) on
    the table side (hand and arm / bracket bodies) or the object side (the hand bodies: the arm / bracket's object
    contacts are allowed, arm_contacts.py; the training sums them into its EMA backstop only)."""
    peak = lambda name: np.nan_to_num(out[name], nan=0.0).max(0)  # noqa: E731
    instant, sustained = FORCE_RULE_1126_INSTANT_N, FORCE_RULE_1126_SUSTAINED_N
    return ((peak("hand_object_body_max") >= instant) | (peak("object_sustained_max") >= sustained)
            | (peak("hand_table_body_max") >= instant) | (peak("arm_table_body_max") >= instant)
            | (peak("table_sustained_max") >= sustained))


def closeness(out: dict) -> np.ndarray:
    """(C,) how far a held candidate was from passing (lower is closer): the largest ratio of its passes' motion to its
    fall limits and of its forces to force_rule_1126's limits, plus 100 for a failure termination or an IK fallback
    (review 12-01's order of the representatives)."""
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER

    limits = out["fall_limits"]
    ratios = [np.nan_to_num(out[name], nan=0.0).max(0) / limits[k] for k, name in enumerate(MOTION)]
    for name in ("hand_object_body_max", "hand_table_body_max", "arm_table_body_max"):
        ratios.append(np.nan_to_num(out[name], nan=0.0).max(0) / FORCE_RULE_1126_INSTANT_N)
    for name in ("object_sustained_max", "table_sustained_max"):
        ratios.append(np.nan_to_num(out[name], nan=0.0).max(0) / FORCE_RULE_1126_SUSTAINED_N)
    failed = (out["cause"] >= 0).any(0) | (out["start_kind"] == KIND_HOVER).any(0)
    return 100.0 * failed + np.max(ratios, axis=0)


def hover_only_targets(near: dict[int, np.ndarray], whole: dict, cells: dict) -> list[int]:
    """The targets that keep near cells in ``near`` ({target: (O, L, C) bool}, the table before the fold) but none after
    clearing the whole (orientation, level) groups ``whole`` (target_id, orientation, level arrays) and the cells
    ``cells`` (target_id, orientation, level, cell arrays) - fold_arm_start_rejects.py's rule."""
    result = []
    for target, mask in near.items():
        if not mask.any():
            continue
        left = mask.copy()
        mine = whole["target_id"] == target
        left[whole["orientation"][mine], whole["level"][mine]] = False
        mine = cells["target_id"] == target
        left[cells["orientation"][mine], cells["level"][mine], cells["cell"][mine]] = False
        if not left.any():
            result.append(int(target))
    return result


def sibling_cells(near: dict[int, np.ndarray], representatives: dict, whole: dict, cells: dict, grid_shape,
                  per_group: int = SIBLINGS_PER_GROUP, exhaustive_groups: int = SIBLINGS_EXHAUSTIVE_GROUPS) -> dict:
    """The sibling cells to hold (review 12-01): for every target that the fold would leave without a near cell
    (hover_only_targets), every one of its groups the whole-group rejects ``whole`` drop - of the ``exhaustive_groups``
    closest to passing every other near cell, of the rest up to ``per_group`` of them - of the group's other near cells
    (not the representative, not a cell ``cells`` rejects by itself), spread over the group:
    farthest-point order from the representative in (yaw bin, x bin, y bin) units (the yaw bins circular), ties to the
    lower cell index. A failed representative is the group's only evidence and the cells next to it share its
    placement, so the siblings are the cells least like it and least like each other. ``representatives``: the held
    pairs, target_id / orientation / level / cell and ``closeness`` (C,) (the groups of a target in that order, closest
    to passing first); ``grid_shape`` (yaw bins, x bins, y bins) with cell = (yaw x X + x) x Y + y. Returns int64
    arrays target_id, orientation, level, cell and ``representative`` (the group's held cell), groups in order."""
    yaw_bins, x_bins, y_bins = grid_shape
    out = {key: [] for key in ("target_id", "orientation", "level", "cell", "representative")}
    for target in hover_only_targets(near, whole, cells):
        mask = near[target]
        rejected = np.zeros_like(mask)
        mine = cells["target_id"] == target
        rejected[cells["orientation"][mine], cells["level"][mine], cells["cell"][mine]] = True
        dropped = whole["target_id"] == target
        groups = sorted({(int(o), int(l)) for o, l in zip(whole["orientation"][dropped], whole["level"][dropped])})
        held = representatives["target_id"] == target
        rep = {(int(o), int(l)): (int(c), float(s)) for o, l, c, s in zip(
            representatives["orientation"][held], representatives["level"][held], representatives["cell"][held],
            representatives["closeness"][held])}
        if any(group not in rep for group in groups):
            raise ValueError(f"target {target}: a dropped group without a held representative")
        for index, (o, l) in enumerate(sorted(groups, key=lambda group: (rep[group][1], group))):
            first = rep[(o, l)][0]
            free = np.flatnonzero(mask[o, l] & ~rejected[o, l])
            free = free[free != first]
            chosen = _spread(free, first, yaw_bins, x_bins, y_bins,
                             len(free) if index < exhaustive_groups else per_group)
            for key, value in (("target_id", target), ("orientation", o), ("level", l), ("representative", first)):
                out[key].extend([value] * len(chosen))
            out["cell"].extend(chosen)
    return {key: np.asarray(value, dtype=np.int64) for key, value in out.items()}


def _spread(free: np.ndarray, first: int, yaw_bins: int, x_bins: int, y_bins: int, count: int) -> list[int]:
    """Farthest-point order over the cells ``free`` from the cell ``first`` (sibling_cells' metric), ``count`` of them."""
    def coordinates(cell):
        cell = np.asarray(cell)
        return cell // (x_bins * y_bins), (cell // y_bins) % x_bins, cell % y_bins

    yaw, x, y = coordinates(free)
    chosen, nearest = [], np.full(len(free), np.inf)
    anchor = first
    for _ in range(min(count, len(free))):
        a_yaw, a_x, a_y = coordinates(anchor)
        turn = np.abs(yaw - a_yaw)
        distance = np.minimum(turn, yaw_bins - turn) ** 2 + (x - a_x) ** 2 + (y - a_y) ** 2
        nearest = np.minimum(nearest, distance)
        nearest[np.isin(free, chosen)] = -1.0
        anchor = int(free[int(np.argmax(nearest))])  # argmax: the first (lowest) cell among ties
        chosen.append(anchor)
    return chosen


class HoldStream:
    """The holds of pinned candidates, streamed over the env's lanes (12-01, the lane-balanced filter).

    Candidates come in groups (``add``: a work unit). Every episode each lane of an object takes the next queued hold
    of a candidate of that object - pass k + 1 of a candidate its pass k on this very lane did not reject
    (pass_rejects; first), else pass 1 of a new candidate - pinned through the reset's filter hook, and holds it as
    the module docstring says. A
    group is finished (``finish(key, out)``, the verdict applied) when its candidates' holds are all done; ``feed()``
    adds groups whenever an object's lanes would otherwise idle in the next episode. So the rounds stay full for any
    lane layout whose per-object lanes follow the per-object holds (the script's lane quotas), and a pass-1 reject is
    never held again (its verdict cannot change). The next episode's pins are set before the step that ends the
    current one (its auto-reset starts them); a pass's survivors therefore queue for the episode after next."""

    def __init__(self, env, passes: int = PASSES, fall_limits: dict | None = None, log=print) -> None:
        from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_CONTACT_SENSOR_NAMES

        self.env, self.passes, self.fall_limits, self.log = env, int(passes), fall_limits, log
        self.device, self.n = env.device, env.num_envs
        self.term = term = env.event_manager.get_term_cfg("reset_scene").func
        # One recorder per env (it wraps the safety update; a later stream reuses it).
        recorder = getattr(env, "_near_hold_recorder", None)
        if recorder is None:
            recorder = env._near_hold_recorder = TickRecorder(env, len(ARM_CONTACT_SENSOR_NAMES))
        self.recorder = recorder
        self.robot, self.object = env.scene["robot"], env.scene["object"]
        self.arm_columns, self.hand_columns = term._fixed_base_joint_columns, term._fixed_hand_joint_columns
        self.slot_of_target = {int(t): s for s, t in enumerate(term._target_ids.tolist())}
        self.slot_object = term._target_slot_object.cpu().numpy()
        env_object = term._object_catalog.env_object_index.cpu().numpy()
        self.lanes = [np.flatnonzero(env_object == o) for o in range(term._object_catalog.count)]
        self.lane_count = np.array([len(lanes) for lanes in self.lanes], dtype=np.int64)
        # Per object its queued first passes: chunks (group, candidate indices in the group, pass index 0); per lane
        # its candidates' later passes (group, candidate index, pass index).
        self.queues = [collections.deque() for _ in self.lanes]
        self.lane_queues = collections.defaultdict(collections.deque)
        self.env_object = env_object
        self.queued = np.zeros(len(self.lanes), dtype=np.int64)
        self.demand = np.zeros(len(self.lanes), dtype=np.int64)
        self.groups, self._next_group, self._ready = {}, 0, []
        self.zero = torch.zeros(self.n, env.action_manager.total_action_dim, device=self.device)
        names = list(env.termination_manager.active_terms)
        self.failure = [name for name in FAILURE_TERMS if name in names]
        unknown = [name for name in names if name not in FAILURE_TERMS + ("time_out", "success")]
        if unknown:
            raise ValueError(f"Terminations this tool does not classify: {unknown}")
        self.hold_steps = round(HOLD_S / env.step_dt)
        self.end_steps = max(1, round(END_WINDOW_S / env.step_dt))
        self.episodes = self.lane_holds = 0

    def _long(self, values) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values), dtype=torch.long, device=self.device)

    def add(self, key, candidates: dict) -> None:
        """Queue a group: ``candidates`` dict of int arrays (C,) target_id, orientation, level, cell (stored near
        starts); ``key`` names it in ``finish``. A candidate the table no longer stores is not held (not_stored)."""
        count = len(candidates["target_id"])
        unknown = sorted({int(t) for t in candidates["target_id"]} - set(self.slot_of_target))
        if unknown:
            raise ValueError(f"Targets not in the env's target set: {unknown[:10]}")
        slots = np.array([self.slot_of_target[int(t)] for t in candidates["target_id"]], dtype=np.int64)
        stored = self.term._arm_starts.stored_index(
            self._long(slots), self._long(candidates["orientation"]), self._long(candidates["level"]),
            self._long(candidates["cell"])).cpu().numpy()
        objects = self.slot_object[slots]
        held = np.flatnonzero(stored >= 0)
        missing = sorted({int(o) for o in objects[held] if not self.lane_count[o]})
        if missing:
            raise ValueError(f"No environment holds the objects {missing}: more environments or fewer objects.")
        g = self._next_group
        self._next_group += 1
        self.groups[g] = {"key": key, "slots": slots, "stored": stored, "objects": objects, "outstanding": len(held),
                          "out": _empty_holds(self.passes, count, len(self.hand_columns))}
        self._queue(g, held)
        if not len(held):
            self._ready.append(g)

    def _flush(self, finish) -> None:
        """Finish the groups without holds left (no candidate the table still stores)."""
        while self._ready:
            group = self.groups.pop(self._ready.pop(0))
            finish(group["key"], verdict(group["out"], self.fall_limits))

    def _queue(self, g: int, local: np.ndarray) -> None:
        """Queue the first passes of a group's candidates ``local``, per object."""
        if not len(local):
            return
        objects = self.groups[g]["objects"][local]
        order = np.argsort(objects, kind="stable")
        local, objects = local[order], objects[order]
        for chunk in np.split(local, np.flatnonzero(np.diff(objects)) + 1):
            o = int(self.groups[g]["objects"][chunk[0]])
            self.queues[o].append((g, chunk, 0))
            self.queued[o] += len(chunk)
            self.demand[o] += len(chunk)

    def short(self) -> bool:
        """Whether the next episode would leave lanes idle: nothing queued, or an object with holds so far short of
        its lanes (an object no group has holds for does not ask for more groups)."""
        return not self.queued.any() or bool(np.any((self.demand > 0) & (self.queued < self.lane_count)))

    def _take(self):
        lane_group, lane_local, lane_pass = (np.full(self.n, -1, dtype=np.int64) for _ in range(3))
        # A lane's own later passes first (one per episode), then the object's first passes on its free lanes.
        for lane in [lane for lane, queue in self.lane_queues.items() if queue]:
            g, local, p = self.lane_queues[lane].popleft()
            lane_group[lane], lane_local[lane], lane_pass[lane] = g, local, p
            self.queued[self.env_object[lane]] -= 1
        for o, queue in enumerate(self.queues):
            lanes = self.lanes[o]
            lanes, position = lanes[lane_group[lanes] < 0], 0
            while position < len(lanes) and queue:
                g, local, p = queue[0]
                k = min(len(lanes) - position, len(local))
                block = lanes[position:position + k]
                lane_group[block], lane_local[block], lane_pass[block] = g, local[:k], p
                if k == len(local):
                    queue.popleft()
                else:
                    queue[0] = (g, local[k:], p)
                position += k
                self.queued[o] -= k
        return None if (lane_group < 0).all() else (lane_group, lane_local, lane_pass)

    def _pin(self, assignment) -> torch.Tensor:
        lane_group, lane_local, _ = assignment
        used = np.flatnonzero(lane_group >= 0)
        slots, stored = np.empty(len(used), dtype=np.int64), np.empty(len(used), dtype=np.int64)
        for g in np.unique(lane_group[used]):
            select = lane_group[used] == g
            local = lane_local[used[select]]
            slots[select], stored[select] = self.groups[g]["slots"][local], self.groups[g]["stored"][local]
        self.term.unpin_starts()
        self.term.pin_starts(self._long(used), self._long(slots), self._long(stored), True,
                             jitter=torch.zeros(len(used), 3, device=self.device),
                             table_shift_m=torch.zeros(len(used), device=self.device))
        mask = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        mask[self._long(used)] = True
        return mask

    def _force_reset(self) -> None:
        # A time-out on every lane: this step's auto-reset (the training reset path) starts the next episode.
        self.env.episode_length_buf[:] = self.env.max_episode_length - 1

    def _refill(self, feed, finish) -> None:
        while self.short() and feed():
            pass
        self._flush(finish)

    def _record(self, assignment, values: dict, finish) -> None:
        lane_group, lane_local, lane_pass = assignment
        used = np.flatnonzero(lane_group >= 0)
        for g in np.unique(lane_group[used]):
            group = self.groups[g]
            lanes = used[lane_group[used] == g]
            local, p = lane_local[lanes], lane_pass[lanes]
            out = group["out"]
            for name, value in values.items():
                out[name][p, local] = value[lanes]
            out["held"][p, local] = True
            group["outstanding"] -= len(lanes)
            later = p + 1 < self.passes
            if later.any():
                local, p, lanes = local[later], p[later], lanes[later]
                survived = ~pass_rejects({name: out[name][:, local] for name in ("held", "start_kind", "cause")
                                          + MOTION}, self.fall_limits)[p, np.arange(len(local))]
                for lane, c, q in zip(lanes[survived].tolist(), local[survived].tolist(), p[survived].tolist()):
                    self.lane_queues[lane].append((g, c, q + 1))
                np.add.at(self.queued, self.env_object[lanes[survived]], 1)
                np.add.at(self.demand, self.env_object[lanes[survived]], 1)
                group["outstanding"] += int(survived.sum())
            if group["outstanding"] == 0:
                del self.groups[g]
                finish(group["key"], verdict(out, self.fall_limits))

    def run(self, feed=lambda: False, finish=lambda key, out: None) -> None:
        """Hold until every queued hold is done and ``feed()`` (adds groups; returns False when it has none left)
        has nothing more; ``finish(key, out)`` for every finished group (verdict applied)."""
        from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER

        env, recorder, obj, robot, n = self.env, self.recorder, self.object, self.robot, self.n
        self._flush(finish)
        env.reset()
        assignment = None
        try:
            while True:
                if assignment is None:
                    self._refill(feed, finish)
                    assignment = self._take()
                    if assignment is None:
                        break
                    mask = self._pin(assignment)
                    self._force_reset()
                    env.step(self.zero)
                t0 = time.perf_counter()
                recorder.begin(mask)
                start_pose = obj.data.root_link_pose_w.torch.clone()
                start_kind = self.term.start_kind.clone()
                start_arm = robot.data.joint_pos.torch[:, self.arm_columns].clone()
                start_hand = robot.data.joint_pos.torch[:, self.hand_columns].clone()
                alive = mask.clone()
                cause = torch.full((n,), -1, dtype=torch.long, device=self.device)
                step = torch.full((n,), -1, dtype=torch.long, device=self.device)
                speed = torch.zeros(n, device=self.device)
                angular = torch.zeros(n, device=self.device)
                following, following_mask = None, None
                for k in range(1, self.hold_steps + 2):
                    if k == self.hold_steps + 1:
                        # HOLD_S is over: the verdict's values are frozen here - the motion now, the force window
                        # closed - so the hand-over step below (its ticks and its terminations) counts for nothing.
                        recorder.window.zero_()
                        pose = obj.data.root_link_pose_w.torch
                        shift = torch.where(alive, 1e3 * (pose[:, :3] - start_pose[:, :3]).norm(dim=-1), math.nan)
                        rotation = torch.where(alive, _rotation_angle_deg(pose[:, 3:7], start_pose[:, 3:7]), math.nan)
                        # The next episode's pins, before the step whose auto-reset starts it.
                        self._refill(feed, finish)
                        following = self._take()
                        if following is not None:
                            following_mask = self._pin(following)
                        else:
                            self.term.unpin_starts()
                        self._force_reset()
                        env.step(self.zero)
                        break
                    env.step(self.zero)
                    for name in self.failure:
                        first = alive & env.termination_manager.get_term(name) & (cause < 0)
                        cause = torch.where(first, FAILURE_TERMS.index(name), cause)
                        step = torch.where(first, k, step)
                    ended = alive & (cause >= 0)
                    recorder.window &= ~ended
                    alive &= ~ended
                    if self.hold_steps - self.end_steps < k <= self.hold_steps:
                        velocity = obj.data.root_link_vel_w.torch
                        speed += 1e3 * velocity[:, :3].norm(dim=-1) / self.end_steps
                        angular += torch.rad2deg(velocity[:, 3:6].norm(dim=-1)) / self.end_steps
                speed = torch.where(torch.isfinite(shift), speed, math.nan)
                angular = torch.where(torch.isfinite(shift), angular, math.nan)
                values = {name: value.cpu().numpy() for name, value in (
                    ("cause", cause), ("step", step), ("shift_mm", shift), ("rotation_deg", rotation),
                    ("end_speed_mm_s", speed), ("end_angular_speed_deg_s", angular), ("start_kind", start_kind),
                    ("start_object_position", start_pose[:, :3] - env.scene.env_origins),
                    ("start_object_quaternion_xyzw", start_pose[:, 3:7]), ("start_arm_q", start_arm),
                    ("start_hand_q", start_hand), *recorder.values.items())}
                lane_group, _, lane_pass = assignment
                used = lane_group >= 0
                self.episodes += 1
                self.lane_holds += int(used.sum())
                self._record(assignment, values, finish)
                self.log(f"[HOLD] episode {self.episodes}: {int(used.sum())}/{n} lanes ("
                         + ", ".join(f"pass {p + 1} {int((lane_pass == p).sum())}" for p in range(self.passes))
                         + f"), {int((values['cause'][used] >= 0).sum())} failure terminations, "
                         f"{int((values['start_kind'][used] == KIND_HOVER).sum())} IK fallbacks, "
                         f"{time.perf_counter() - t0:.1f} s; {int(self.queued.sum())} queued, {len(self.groups)} "
                         f"groups open")
                assignment, mask = following, following_mask
        finally:
            self.term.unpin_starts()


def run_hold_check(env, candidates: dict, log=print, fall_limits: dict | None = None, passes: int = PASSES) -> dict:
    """Hold every candidate (dict of int arrays (C,): target_id, orientation, level, cell - a stored near start) through
    the pinned real reset, pass 1 on every candidate and pass k + 1 on those pass k did not reject (HoldStream); returns
    per-candidate arrays (verdict): ``held`` (PASSES, C) whether the pass was held, ``cause`` (PASSES, C) the first
    failure term index into FAILURE_TERMS or -1, ``step`` (PASSES, C) its control step, every STATS value (PASSES, C),
    ``shift_mm`` / ``rotation_deg`` (PASSES, C) after HOLD_S and ``end_speed_mm_s`` / ``end_angular_speed_deg_s``
    (PASSES, C) the mean over the last END_WINDOW_S (nan for a lane that ended earlier or a pass not held),
    ``start_kind`` (PASSES, C), the written ``start_object_position`` (PASSES, C, 3, environment frame),
    ``start_object_quaternion_xyzw`` (PASSES, C, 4), ``start_arm_q`` (PASSES, C, 7) and ``start_hand_q`` (PASSES, C,
    22), ``reject`` (C,) the index into REJECT_CAUSES or -1, ``accepted`` (C,). ``fall_limits``: kind -> (shift mm,
    rotation deg, speed mm/s, angular speed deg/s), default FALL_LIMITS_BY_KIND. ``passes``: the holds per candidate
    (PASSES; 1 for a faster screen without the second episode - same lane and startup draws, the per-episode draws
    drawn again)."""
    stream = HoldStream(env, passes, fall_limits, log)
    stream.add(None, candidates)
    result = {}
    stream.run(finish=lambda key, out: result.update(out))
    return result


def summary(out: dict, groups: dict[str, np.ndarray] | None = None) -> dict:
    """Reject counts by cause (any pass, the first one) and force / motion percentiles (over the held passes), overall
    and per group (name -> boolean mask over the candidates). Per pass (verdict's out): ``pass1_rejects`` the
    candidates pass 1 rejects by itself (any cause; final - later passes do not hold them), ``pass<k>_held`` and
    ``pass<k>_rejects`` the later passes' holds (pass k - 1's survivors) and the rejects they add, ``pass2_only`` pass
    2's failure terminations of candidates without one in pass 1 (12-01: pass 2 holds pass 1's survivors only, so
    the old ``pass1_only`` - pass-1 failures pass 2 did not repeat - has no counterpart)."""
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER

    def block(sel):
        cause = out["cause"][:, sel]
        reject = out["reject"][sel]
        result = {"candidates": int(sel.sum()), "accepted": int(out["accepted"][sel].sum()),
                  "rejected_by_cause": {name: int((reject == k).sum()) for k, name in enumerate(REJECT_CAUSES)}}
        # (Units of before 12-01 held every pass of every candidate and record no ``held``.)
        held = out["held"][:, sel] if "held" in out else np.ones(cause.shape, dtype=bool)
        rejects = held & ((out["start_kind"][:, sel] == KIND_HOVER) | (cause >= 0)
                          | _moved({name: out[name][:, sel] for name in MOTION}, out["fall_limits"][:, sel]))
        result["pass1_rejects"] = int(rejects[0].sum())
        for p in range(1, len(cause)):
            result[f"pass{p + 1}_held"] = int(held[p].sum())
            result[f"pass{p + 1}_rejects"] = int(rejects[p].sum())
        if len(cause) >= 2:
            result["pass2_only"] = int((held[1] & (cause[0] < 0) & (cause[1] >= 0)).sum())
        survived = out["cause"][:, sel].max(0) < 0
        for name in STATS + MOTION:
            values = out[name][:, sel][:, survived] if name in MOTION else out[name][:, sel]
            if not values.size:
                continue
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-nan columns: no pass held a value
                v = np.nanmin(values, 0) if name.endswith("_min") else np.nanmax(values, 0)
            v = v[np.isfinite(v)]
            if len(v):
                result[name] = {q: round(float(np.percentile(v, p)), 3) for q, p in
                                (("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))}
        return result

    report = {"all": block(np.ones(out["accepted"].shape, dtype=bool))}
    for name, mask in (groups or {}).items():
        if mask.any():
            report[name] = block(mask)
    return report


__all__ = ["END_WINDOW_S", "FAILURE_TERMS", "FALL_LIMITS_BY_KIND", "FORCE_RULE_1126_INSTANT_N",
           "FORCE_RULE_1126_SUSTAINED_N", "HOLD_S", "HoldStream", "MOTION", "PASSES", "REJECT_CAUSES",
           "SIBLINGS_EXHAUSTIVE_GROUPS", "SIBLINGS_PER_GROUP", "STATS", "TickRecorder", "closeness", "fall_limits_of",
           "force_rule_1126",
           "hover_only_targets", "pass_rejects", "run_hold_check", "sibling_cells", "summary", "verdict"]
