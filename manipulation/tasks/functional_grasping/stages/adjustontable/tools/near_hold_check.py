"""Near-start force filter (user 11-26): the training hold of stored near starts in the real AdjustOnTable env.

Each candidate - a stored near start of the v6 arm start table, (target id, orientation index within the target,
level index into START_LEVELS, cell index within the orientation) - is pinned on a lane of its object through the
reset's filter hook (core/mdp/arm_reset.py ``pin_starts``: the slot, the stored cell, jitter 0 - the cell centre the
table stores - and dh 0), and the env's real reset runs: the composite placement, the reset IK (a start whose IK falls
back to a hover cell reads KIND_HOVER in ``start_kind``: an IK reject, not a physics one), the writes, the action
terms' reset (the FR3 held target = ramp = the written joints, the hand target = the measured joints, tau_ff 0), the
sensor model's restart, the task state. Then zero actions under the FR3 joint PD (PhysX's implicit drive) with gravity
compensation from the first tick, HOLD_S (0.5 s) of control steps plus the step that forces the next reset, twice
("both passes": the same start again, a second domain-randomization draw). Resets are the step's own auto-resets (a
time-out forced on every lane), the path training's resets take.

Per lane and pass: the first failure termination - the env's own terms, whatever the training's rules are
(stages/adjustontable/terminations.py, core/sensing/safety.py: on the FR3 line since the table clamp of 11-27
hand_table_overload is the total table force's per-tick EMA at or above the task state's table_force_ema_limit_n (the
arm a plain joint PD since 12-01); hand_object_overload; object_out_of_bounds, the object's centre below
the top) - and per physics tick (a wrapper on the safety update that only reads its inputs) the per-body peaks
(hand-table, arm/bracket-table, hand-object), the sums over bodies, the 5-tick sustained levels, the safety's own
counters, peaks and table-force EMA, the object-table force minus the weight, the object's shift and rotation after
0.5 s and its end speed (linear and angular, the mean over the window's last END_WINDOW_S), and the written start
(object position, arm joints, start kind). A candidate is rejected
when a pass started from the hover fallback (``ik_fallback``), else when either pass ends with a failure termination,
else when the object moved (fell) in either pass: beyond its kind's FALL_LIMITS_BY_KIND (shift, rotation, end speed).

Offline tool: host reads once per control step are fine here.
"""

from __future__ import annotations

import math

import numpy as np
import torch

HOLD_S = 0.5
FAILURE_TERMS = ("hand_table_overload", "hand_object_overload", "object_out_of_bounds")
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
STATS = ("hand_table_body_max", "arm_table_body_max", "table_sum_max", "hand_table_sum_max", "hand_object_body_max",
         "hand_object_sum_max", "table_sustained_max", "object_sustained_max", "object_table_minus_weight_max",
         "object_table_minus_weight_min", "table_sum_tick1", "hand_object_sum_tick1", "arm_table_tick1",
         "object_table_minus_weight_tick1", "object_table_minus_weight_last", "hand_object_sum_last",
         "table_counter_max", "object_counter_max", "safety_table_peak", "safety_object_peak", "table_force_ema_max",
         "object_weight_n")


class TickRecorder:
    """Per-tick force statistics of the lanes in their hold window (a wrapper that only reads the safety inputs)."""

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


def run_hold_check(env, candidates: dict, log=print, fall_limits: dict | None = None, passes: int = PASSES) -> dict:
    """Hold every candidate (dict of int arrays (C,): target_id, orientation, level, cell - a stored near start) through
    the pinned real reset; returns per-candidate arrays: ``cause`` (PASSES, C) the first failure term index into
    FAILURE_TERMS or -1, ``step`` (PASSES, C) its control step, every STATS value (PASSES, C), ``shift_mm`` /
    ``rotation_deg`` (PASSES, C) after HOLD_S and ``end_speed_mm_s`` / ``end_angular_speed_deg_s`` (PASSES, C) the
    mean over the last END_WINDOW_S (nan for a lane that ended earlier), ``start_kind`` (PASSES, C), the written
    ``start_object_position`` (PASSES, C, 3, environment frame), ``start_object_quaternion_xyzw`` (PASSES, C, 4),
    ``start_arm_q`` (PASSES, C, 7) and ``start_hand_q`` (PASSES, C, 22), ``reject`` (C,) the
    index into REJECT_CAUSES or -1, ``accepted`` (C,). ``fall_limits``: kind -> (shift mm, rotation deg, speed mm/s,
    angular speed deg/s), default FALL_LIMITS_BY_KIND. ``passes``: the holds per candidate (PASSES; 1 for a faster
    screen without the second domain-randomization draw)."""
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER
    from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_CONTACT_SENSOR_NAMES

    limits_by_kind = FALL_LIMITS_BY_KIND | (fall_limits or {})
    device, n = env.device, env.num_envs
    term = env.event_manager.get_term_cfg("reset_scene").func
    # One recorder per env (it wraps the safety update; a later call reuses it).
    recorder = getattr(env, "_near_hold_recorder", None)
    if recorder is None:
        recorder = env._near_hold_recorder = TickRecorder(env, len(ARM_CONTACT_SENSOR_NAMES))
    robot, obj = env.scene["robot"], env.scene["object"]
    arm_columns, hand_columns = term._fixed_base_joint_columns, term._fixed_hand_joint_columns
    slot_of_target = {int(t): s for s, t in enumerate(term._target_ids.tolist())}
    unknown = sorted({int(t) for t in candidates["target_id"]} - set(slot_of_target))
    if unknown:
        raise ValueError(f"Targets not in the env's target set: {unknown[:10]}")
    count = len(candidates["target_id"])
    as_long = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=device)  # noqa: E731
    slots = np.array([slot_of_target[int(t)] for t in candidates["target_id"]])
    stored = term._arm_starts.stored_index(as_long(slots), as_long(candidates["orientation"]),
                                           as_long(candidates["level"]), as_long(candidates["cell"])).cpu().numpy()
    held = stored >= 0
    objects = term._target_slot_object.cpu().numpy()[slots]
    env_object = term._object_catalog.env_object_index.cpu().numpy()
    # Lanes: per object its environments; its candidates in rounds.
    queues = {int(o): np.flatnonzero((objects == o) & held) for o in np.unique(objects[held])}
    lanes = {o: np.flatnonzero(env_object == o) for o in queues}
    missing = [o for o in queues if not len(lanes[o])]
    if missing:
        raise ValueError(f"No environment holds the objects {missing}: more environments or fewer objects.")
    rounds = max((math.ceil(len(q) / len(lanes[o])) for o, q in queues.items()), default=0)
    out = {"cause": np.full((passes, count), -1), "step": np.full((passes, count), -1),
           "start_kind": np.full((passes, count), -1),
           "start_object_position": np.full((passes, count, 3), np.nan),
           "start_object_quaternion_xyzw": np.full((passes, count, 4), np.nan),
           "start_arm_q": np.full((passes, count, 7), np.nan),
           "start_hand_q": np.full((passes, count, len(hand_columns)), np.nan),
           **{name: np.full((passes, count), np.nan) for name in ("shift_mm", "rotation_deg", "end_speed_mm_s",
                                                                  "end_angular_speed_deg_s") + STATS}}
    zero = torch.zeros(n, env.action_manager.total_action_dim, device=device)
    names = list(env.termination_manager.active_terms)
    failure = [name for name in FAILURE_TERMS if name in names]
    unknown = [name for name in names if name not in FAILURE_TERMS + ("time_out", "success")]
    if unknown:
        raise ValueError(f"Terminations this tool does not classify: {unknown}")

    def assign(r):
        lane_candidate = np.full(n, -1)
        for o, queue in queues.items():
            block = queue[r * len(lanes[o]):(r + 1) * len(lanes[o])]
            lane_candidate[lanes[o][:len(block)]] = block
        used = np.flatnonzero(lane_candidate >= 0)
        term.unpin_starts()
        index = lane_candidate[used]
        term.pin_starts(as_long(used), as_long(slots[index]), as_long(stored[index]), True,
                        jitter=torch.zeros(len(used), 3, device=device),
                        table_shift_m=torch.zeros(len(used), device=device))
        mask = torch.zeros(n, dtype=torch.bool, device=device)
        mask[as_long(used)] = True
        return lane_candidate, mask

    def force_reset():
        # A time-out on every lane: this step's auto-reset (the training reset path) starts the next episode.
        env.episode_length_buf[:] = env.max_episode_length - 1

    hold_steps = round(HOLD_S / env.step_dt)
    end_steps = max(1, round(END_WINDOW_S / env.step_dt))
    episodes = [(r, p) for r in range(rounds) for p in range(passes)]
    env.reset()
    if episodes:
        lane_candidate, mask = assign(0)
        force_reset()
        env.step(zero)
    try:
        for e, (r, p) in enumerate(episodes):
            recorder.begin(mask)
            start_pose = obj.data.root_link_pose_w.torch.clone()
            start_kind = term.start_kind.clone()
            start_arm = robot.data.joint_pos.torch[:, arm_columns].clone()
            start_hand = robot.data.joint_pos.torch[:, hand_columns].clone()
            alive = mask.clone()
            cause = torch.full((n,), -1, dtype=torch.long, device=device)
            step = torch.full((n,), -1, dtype=torch.long, device=device)
            speed = torch.zeros(n, device=device)
            angular = torch.zeros(n, device=device)
            current = lane_candidate
            for k in range(1, hold_steps + 2):
                if k == hold_steps + 1:
                    pose = obj.data.root_link_pose_w.torch
                    shift = torch.where(alive, 1e3 * (pose[:, :3] - start_pose[:, :3]).norm(dim=-1), math.nan)
                    rotation = torch.where(alive, _rotation_angle_deg(pose[:, 3:7], start_pose[:, 3:7]), math.nan)
                    if e + 1 < len(episodes):
                        if episodes[e + 1][0] != r:
                            lane_candidate, mask = assign(episodes[e + 1][0])
                        force_reset()
                env.step(zero)
                for name in failure:
                    first = alive & env.termination_manager.get_term(name) & (cause < 0)
                    cause = torch.where(first, FAILURE_TERMS.index(name), cause)
                    step = torch.where(first, k, step)
                ended = alive & (cause >= 0)
                recorder.window &= ~ended
                alive &= ~ended
                if hold_steps - end_steps < k <= hold_steps:
                    velocity = obj.data.root_link_vel_w.torch
                    speed += 1e3 * velocity[:, :3].norm(dim=-1) / end_steps
                    angular += torch.rad2deg(velocity[:, 3:6].norm(dim=-1)) / end_steps
            speed = torch.where(torch.isfinite(shift), speed, math.nan)
            angular = torch.where(torch.isfinite(shift), angular, math.nan)
            rows = np.flatnonzero(current >= 0)
            target = current[rows]
            start_position = start_pose[:, :3] - env.scene.env_origins
            for name, value in (("cause", cause), ("step", step), ("shift_mm", shift), ("rotation_deg", rotation),
                                ("end_speed_mm_s", speed), ("end_angular_speed_deg_s", angular),
                                ("start_kind", start_kind), ("start_object_position", start_position),
                                ("start_object_quaternion_xyzw", start_pose[:, 3:7]), ("start_arm_q", start_arm),
                                ("start_hand_q", start_hand), *recorder.values.items()):
                out[name][p, target] = value.cpu().numpy()[rows]
            log(f"[HOLD] round {r + 1}/{rounds} pass {p + 1}: {len(rows)} lanes, "
                f"{int((out['cause'][p, target] >= 0).sum())} failure terminations, "
                f"{int((out['start_kind'][p, target] == KIND_HOVER).sum())} IK fallbacks")
    finally:
        term.unpin_starts()
    failed = out["cause"] >= 0
    first = np.where(failed.any(0), out["cause"][failed.argmax(0), np.arange(count)], -1)
    kind = out["start_kind"][0]
    limits = np.array([limits_by_kind.get(int(k), limits_by_kind[0]) for k in kind], dtype=float).T
    with np.errstate(invalid="ignore"):
        moved = ((np.nan_to_num(out["shift_mm"]) > limits[0]) | (np.nan_to_num(out["rotation_deg"]) > limits[1])
                 | (np.nan_to_num(out["end_speed_mm_s"]) > limits[2])
                 | (np.nan_to_num(out["end_angular_speed_deg_s"]) > limits[3])).any(0)
    fallback = (out["start_kind"] == KIND_HOVER).any(0)
    out["reject"] = np.where(~held, REJECT_CAUSES.index("not_stored"), np.where(
        fallback, REJECT_CAUSES.index("ik_fallback"),
        np.where(first >= 0, first, np.where(moved, REJECT_CAUSES.index("object_moved"), -1))))
    out["accepted"] = out["reject"] < 0
    out["reject_causes"] = np.array(REJECT_CAUSES)
    out["fall_limits"] = limits
    return out


def summary(out: dict, groups: dict[str, np.ndarray] | None = None) -> dict:
    """Reject counts by cause (either pass, the first one) and force / motion percentiles, overall and per group
    (name -> boolean mask over the candidates)."""
    def block(sel):
        cause = out["cause"][:, sel]
        reject = out["reject"][sel]
        result = {"candidates": int(sel.sum()), "accepted": int(out["accepted"][sel].sum()),
                  "rejected_by_cause": {name: int((reject == k).sum()) for k, name in enumerate(REJECT_CAUSES)}}
        if len(cause) >= 2:
            result["pass1_only"] = int(((cause[0] >= 0) & (cause[1] < 0)).sum())
            result["pass2_only"] = int(((cause[0] < 0) & (cause[1] >= 0)).sum())
        survived = out["cause"][:, sel].max(0) < 0
        motion = ("shift_mm", "rotation_deg", "end_speed_mm_s", "end_angular_speed_deg_s")
        for name in STATS + motion:
            values = out[name][:, sel][:, survived] if name in motion else out[name][:, sel]
            if not values.size:
                continue
            with np.errstate(all="ignore"):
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


__all__ = ["END_WINDOW_S", "FAILURE_TERMS", "FALL_LIMITS_BY_KIND", "HOLD_S", "PASSES", "REJECT_CAUSES", "STATS",
           "TickRecorder", "run_hold_check", "summary"]
