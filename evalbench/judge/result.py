"""Episode results of the judge: the funnel's first times, tau* of the two precision curves, the accuracy in the best
window and the concurrent flags (FINAL_PLAN sections 2.3 and 3), read from a machine's task state at every tick.

tau* (section 3): over every qualifying 48-tick consecutive window that ends at a control boundary, per tick the palm
position / 2 cm, the palm angle / 10 deg, the worst distal pad's way / 2 cm and angle / 25 deg (the final thresholds),
the largest over the window's ticks and the four parts; tau* is the smallest over the windows, +inf without one; every
episode enters the denominator. The grasp-precision curve's windows need at every tick reference possession (the
machine's reference S2 with the side witnesses), the direction condition and valid target metrics; the lift-endpoint
curve's also C (visible: the tick after C's boundary), |z_obj - T| <= 1.5 cm (the root origin's height, the machine's
T), the hand side off the table (<= 5 N) and the palm within 1 cm of the window's first frame. Both from the machine the
scorer reads (the endpoint machine for the formal results).

Accuracy (section 3): in the best window of each curve, the maxima over its ticks of the palm position / angle, each
distal pad's way / angle, each of the 22 joints' error, the height error, and per finger the share of ticks with a
side-realized reference contact (its accepted, side-matched load >= 0.1 N).

Funnel (section 2.3): the first times [s] of a hand load on the object (some hand / arm body >= 0.1 N), physical S2
(two fingers), C, the held object within the final height band after C, and the success. Flags: put-backs, the
out-of-bounds cause, an overload event of each partner seen, the time-out, a reference finger's wrong-side load (the
palmar walk's side test) seen at some tick. (Layouts R and T have no wrong-side check W: the repository computes no
whole-chain excess since then.) The overload record (evaluation protocol v2: recorded, not terminal; machine.py
OverloadRecord) and ``overload_free``.

Relaxed record (observational, the user 12-04; no machine decision reads it): per tick tau*'s pose ratio r (+inf with
invalid metrics), the lift over the object's height at the episode's first tick, |z_obj - T|, held (physical S2
and the hand side off the table) and ref (the grasp curve's condition). Over every full 48-tick window ending at a
control boundary with held at every tick and the palm within 1 cm of the window's first frame (the lift curve's steady
rule), no C: ``max_lift_held_m`` the largest window-min lift (None without a window); per height rule (RELAXED_RULES:
the window-max |z_obj - T| within 1.5 / 5 cm, the window-min lift at least 5 / 10 cm) the smallest window-max r among
its windows with ref at every tick (``best_ratio_ref``) or without it (``best_ratio_any``), whether any window met the
rule (``held``) and the end time of the first (``first_time_s``); ``end`` the episode's last tick.

Side record (observational, the user 12-04; no machine decision reads it): per gate-set node (the five distal pads, in
finger order) at every tick its straight distance d = |x - c| to its place c (the way table's centre, HandNodeWay.centre
of the node's field; x the node kernel's object-frame position, its chain buffer point) and its free-way excess
E = W - d (W the machine's target_node_way_m; both NaN with a non-finite W). Wrong side at a tick: d < SIDE_NEAR_M and
E > SIDE_EXCESS_M (the pad behind a wall near its place). Per finger: d, E and the wrong flag at the episode's first
tick (``start``), its last tick (``end``) and the tick of its smallest W (``closest``), the time wrong-side; whether it
is a reference finger (the reference-contact table's finger mask of a covered target); while loaded (a reference
finger's possession contact bit with a valid direction score - reference_direction.direction_possession's loaded set)
its direction score c_f: the smallest, the last tick's (None unless loaded there) and the time with c_f < 0. Episode
flags over the reference fingers: ``wrong_side_end``, ``wrong_side_ever``, ``push_reversed_ever``.
"""
from __future__ import annotations

import math

import torch

from manipulation.tasks.functional_grasping.stages.adjustontable.hand_nodes import FINGERS
from manipulation.tasks.functional_grasping.stages.adjustontable.hand_rope import CHAIN_POINTS
from manipulation.tasks.functional_grasping.stages.adjustontable.ladder import STRICT_HEIGHT_BAND_M
from manipulation.tasks.functional_grasping.stages.adjustontable.out_of_bounds import CAUSES

from evalbench.core.types import JudgeResult

WINDOW_TICKS = 48
# The lift curve's steady rule (module docstring): the palm within 1 cm of the window's first frame, the benchmark's own
# value (the training's lift rows read no steadiness since 436c133bc).
LIFT_CURVE_PALM_RADIUS_M = 0.01
FUNNEL = ("contact", "two_finger_hold", "C", "height_band", "final")
CURVES = ("grasp", "lift")
LOAD_N = 0.1
RELAXED_RULES = ("band_1p5cm", "band_5cm", "lift_5cm", "lift_10cm")
RELAXED_BAND_M = 0.05
RELAXED_LIFT_M = (0.05, 0.10)
RELAXED_END = ("lift_m", "z_obj_minus_t_m", "held", "ref", "hand_table_contact", "palm_position_m", "palm_rotation_rad",
               "pad_way_m", "pad_angle_rad", "ratio")
SIDE_NEAR_M = 0.03
SIDE_EXCESS_M = 0.01
SIDE_POINTS = ("start", "end", "closest")


class EpisodeScorer:
    """Streaming episode results of one machine over ``num_lanes`` lanes (module docstring)."""

    def __init__(self, tracker, num_lanes: int, physics_dt: float, device="cpu") -> None:
        self.tracker = tracker
        self.dt = float(physics_dt)
        device = torch.device(device)
        n, w = int(num_lanes), WINDOW_TICKS
        bounds = tracker._course_tolerance_bounds
        self.limits = torch.tensor((bounds.final_position_m, bounds.final_rotation_rad, bounds.final_node_position_m,
                                    bounds.final_node_rotation_rad), device=device)
        # The gate set's node indices (the distal pads; in_gate is the 0 / 1 mask over the hand nodes).
        self.term = tracker.hand_node_way()
        gate = self.term.in_gate.nonzero().flatten()
        self.gate = gate.to(device)
        width = 2 + 2 * len(gate) + 22 + 2 + 1 + 5      # palm 2, pads 2 x 5, joints, joint L2 / mean, height, contacts
        self.width = width
        self.ring = torch.zeros(n, w, width, device=device)
        self.ratio = torch.full((n, w), math.inf, device=device)
        self.ok = {c: torch.zeros(n, w, dtype=torch.bool, device=device) for c in CURVES}
        self.palm = torch.zeros(n, w, 3, device=device)
        self.slot = 0
        self.tau = {c: torch.full((n,), math.inf, device=device) for c in CURVES}
        self.best = {c: torch.full((n, width), math.nan, device=device) for c in CURVES}
        self.first = {name: torch.full((n,), math.inf, device=device) for name in FUNNEL}
        self.time = torch.zeros(n, device=device)
        self.put_backs = torch.zeros(n, dtype=torch.long, device=device)
        self.wrong_side_contact = torch.zeros(n, dtype=torch.bool, device=device)
        self.filled = torch.zeros(n, dtype=torch.long, device=device)
        # The relaxed record (module docstring): the rings of the lift and held, the object's height at the episode's
        # first tick, per rule the best ratios / held / first time, and the latest tick's snapshot (RELAXED_END).
        self.height_column = 26 + 2 * len(gate)
        self.rise = torch.zeros(n, w, device=device)
        self.held = torch.zeros(n, w, dtype=torch.bool, device=device)
        self.start_height = torch.zeros(n, device=device)
        self.max_lift = torch.full((n,), -math.inf, device=device)
        k = len(RELAXED_RULES)
        self.relaxed_ref = torch.full((n, k), math.inf, device=device)
        self.relaxed_any = torch.full((n, k), math.inf, device=device)
        self.relaxed_held = torch.zeros(n, k, dtype=torch.bool, device=device)
        self.relaxed_first = torch.full((n, k), math.inf, device=device)
        self.end = torch.full((n, len(RELAXED_END)), math.nan, device=device)
        # The side record (module docstring): the gate nodes' points in the chain buffers (chain x CHAIN_POINTS +
        # point), per lane their places and reference flags (set at reset), d / E at SIDE_POINTS, the smallest W, the
        # wrong-side time; the push score's minimum, last value and reversed time.
        term = self.term
        self.side_point = (term.node_chain[gate].long() * CHAIN_POINTS + term.node_point[gate].long()).to(device)
        f = len(gate)
        self.side_centre = torch.full((n, f, 3), math.nan, device=device)
        self.side_reference = torch.zeros(n, f, dtype=torch.bool, device=device)
        self.side = torch.full((n, len(SIDE_POINTS), 2, f), math.nan, device=device)
        self.side_way = torch.full((n, f), math.inf, device=device)
        self.side_time = torch.zeros(n, f, device=device)
        self.push_min = torch.full((n, f), math.inf, device=device)
        self.push_end = torch.full((n, f), math.nan, device=device)
        self.push_time = torch.zeros(n, f, device=device)

    def reset(self, lanes) -> None:
        ids = torch.as_tensor(lanes, dtype=torch.long, device=self.time.device)
        for value in (self.side, self.push_end):
            value[ids] = math.nan
        for value in (self.side_way, self.push_min):
            value[ids] = math.inf
        for value in (self.side_time, self.push_time):
            value[ids] = 0.0
        # The new episodes' node places (their target rows' way-table centres) and reference fingers.
        term, goal = self.term, self.tracker.episode_goal_index[ids]
        row = torch.searchsorted(term.targets, goal).clamp(max=len(term.targets) - 1)
        field = term.field[row][:, self.gate].long()
        known = (term.targets[row] == goal)[:, None] & (field >= 0)
        self.side_centre[ids] = torch.where(known[..., None], term.centre[field.clamp_min(0)], math.nan)
        table = self.tracker.reference_table()
        rows, covered = table.slots(goal)
        self.side_reference[ids] = table.finger_mask[rows] & covered[:, None]
        for value in (self.ring, self.palm, self.rise):
            value[ids] = 0.0
        self.held[ids] = False
        self.max_lift[ids] = -math.inf
        for value in (self.relaxed_ref, self.relaxed_any, self.relaxed_first):
            value[ids] = math.inf
        self.relaxed_held[ids] = False
        self.end[ids] = math.nan
        self.ratio[ids] = math.inf
        for c in CURVES:
            self.ok[c][ids] = False
            self.tau[c][ids] = math.inf
            self.best[c][ids] = math.nan
        for value in self.first.values():
            value[ids] = math.inf
        self.time[ids] = 0.0
        self.put_backs[ids] = 0
        self.wrong_side_contact[ids] = False
        self.filled[ids] = 0

    def tick(self) -> None:
        """After every sampled physics tick (the machine's state of that tick)."""
        t = self.tracker
        self.time += self.dt
        way, angle = t.target_node_way_m[:, self.gate], t.target_node_angle_rad[:, self.gate]
        errors = torch.stack((t.target_position_error_m, t.target_rotation_error_rad, way.amax(-1), angle.amax(-1)), -1)
        ratio = (errors / self.limits).amax(-1)
        valid = t.target_metrics_valid & torch.isfinite(ratio)
        grasp = valid & t.current_reference_possession & t.current_direction_possession
        lift = t.lift
        height = (lift.height_target - t.lift_object_height_m).abs()
        lifted = (grasp & lift.prepared_visible & lift.certified & (height <= STRICT_HEIGHT_BAND_M)
                  & ~t.safety.current_table_contacting)
        palm = t._robot.data.body_link_pose_w.torch[:, t._grasp_palm_body_id, :3]
        joints = t.target_hand_abs_error_rad
        row = torch.cat((errors[:, :2], way, angle, joints, joints.norm(dim=-1, keepdim=True),
                         joints.mean(-1, keepdim=True), height[:, None], t.current_side_realized.float()), -1)
        s = self.slot
        self.ring[:, s] = row
        self.ratio[:, s] = torch.where(valid, ratio, torch.full_like(ratio, math.inf))
        self.ok["grasp"][:, s], self.ok["lift"][:, s] = grasp, lifted
        self.palm[:, s] = palm
        # The relaxed record: the lift over the episode's first tick; held = physical S2, the hand side off the table.
        z, table = t.lift_object_height_m, t.safety.current_table_contacting
        self.start_height.copy_(torch.where(self.filled == 0, z, self.start_height))
        rise = z - self.start_height
        held = t.current_possession & ~table
        self.rise[:, s], self.held[:, s] = rise, held
        state = torch.stack((rise, z - lift.height_target, held.float(), grasp.float(), table.float()), -1)
        self.end.copy_(torch.cat((state, errors, self.ratio[:, s, None]), -1))
        # The side record: the gate nodes' straight distance d and free-way excess E = W - d (NaN with W non-finite).
        x = self.term.rope.buffers["points"].view(len(way), -1, 3)[:, self.side_point]
        d = torch.where(torch.isfinite(way), (x - self.side_centre).norm(dim=-1), way)
        side = torch.stack((d, way - d), 1)
        self.side[:, 0] = torch.where((self.filled == 0)[:, None, None], side, self.side[:, 0])
        self.side[:, 1] = side
        closer = way < self.side_way
        self.side_way.copy_(torch.where(closer, way, self.side_way))
        self.side[:, 2] = torch.where(closer[:, None], side, self.side[:, 2])
        self.side_time += ((d < SIDE_NEAR_M) & (side[:, 1] > SIDE_EXCESS_M)) * self.dt
        # The push direction score c_f of the loaded reference fingers (direction_possession's loaded set, valid c_f).
        score = t.current_direction_score
        pushed = t.current_contact_signature.bool() & t.current_direction_valid & self.side_reference
        self.push_min.copy_(torch.where(pushed, torch.minimum(self.push_min, score), self.push_min))
        self.push_end.copy_(torch.where(pushed, score, math.nan))
        self.push_time += (pushed & (score < 0.0)) * self.dt
        self.slot = (s + 1) % WINDOW_TICKS
        self.filled += 1
        loaded = t.safety.hand_object_peak_n >= LOAD_N
        # The palmar walk's wrong-side load on a reference finger (its side test, reference_direction.py).
        _, wrong = t.current_reference_side_loads
        self.wrong_side_contact |= wrong.any(-1)
        for name, now in (("contact", loaded | (t.arm_contacts.object_total >= LOAD_N)),
                          ("two_finger_hold", t.current_possession), ("C", lift.certified),
                          ("height_band", lift.certified & t.current_possession & (height <= STRICT_HEIGHT_BAND_M))):
            first = self.first[name]
            first.copy_(torch.where(now & ~torch.isfinite(first), self.time, first))

    def boundary(self, decisions) -> None:
        """At a control boundary (after the machine's event): the windows ending here and the step's events."""
        full = self.filled >= WINDOW_TICKS
        score = self.ratio.amax(-1)
        oldest = self.palm[:, self.slot]
        steady = (self.palm - oldest[:, None]).norm(dim=-1).amax(-1) <= LIFT_CURVE_PALM_RADIUS_M
        window = self.ring.amax(1)
        window[:, -5:] = self.ring[:, :, -5:].mean(1)
        for c in CURVES:
            qualifies = full & self.ok[c].all(-1) & torch.isfinite(score) & (steady if c == "lift" else True)
            better = qualifies & (score < self.tau[c])
            self.tau[c].copy_(torch.where(better, score, self.tau[c]))
            self.best[c].copy_(torch.where(better[:, None], window, self.best[c]))
        # The relaxed record: full windows held at every tick with a steady palm (no C), per height rule.
        held = full & self.held.all(-1) & steady
        rise = self.rise.amin(-1)
        self.max_lift.copy_(torch.where(held, torch.maximum(self.max_lift, rise), self.max_lift))
        height = window[:, self.height_column]
        meets = held[:, None] & torch.stack((height <= STRICT_HEIGHT_BAND_M, height <= RELAXED_BAND_M,
                                             rise >= RELAXED_LIFT_M[0], rise >= RELAXED_LIFT_M[1]), -1)
        ratio = score[:, None]
        self.relaxed_any.copy_(torch.where(meets, torch.minimum(self.relaxed_any, ratio), self.relaxed_any))
        meets_ref = meets & self.ok["grasp"].all(-1, keepdim=True)
        self.relaxed_ref.copy_(torch.where(meets_ref, torch.minimum(self.relaxed_ref, ratio), self.relaxed_ref))
        self.relaxed_first.copy_(torch.where(meets & ~self.relaxed_held, self.time[:, None], self.relaxed_first))
        self.relaxed_held |= meets
        final = self.first["final"]
        final.copy_(torch.where(decisions.success & ~torch.isfinite(final), self.time, final))
        self.put_backs += decisions.put_back.long()

    def result(self, lane: int, decisions, success_endpoint: bool | None, success_native: bool) -> JudgeResult:
        """The JudgeResult of ``lane``'s episode at its end (``decisions``: the ending step's StepDecisions of the
        scored machine)."""
        i = int(lane)
        reason = "running"
        for name in ("success", "out_of_bounds", "time_out"):
            if bool(getattr(decisions, name)[i]):
                reason = name
                break
        gate = len(self.gate)

        def accuracy(c):
            row = self.best[c][i].tolist()
            j = 24 + 2 * gate
            palm, rotation, l2, mean = row[0], row[1], row[j], row[j + 1]
            return {"palm_position_m": palm, "palm_rotation_rad": rotation, "pad_way_m": row[2:2 + gate],
                    "pad_angle_rad": row[2 + gate:2 + 2 * gate], "joint_rad": row[2 + 2 * gate:j],
                    "joint_l2_rad": l2, "joint_mean_rad": mean, "height_m": row[j + 2],
                    "reference_contact_share": row[j + 3:],
                    # FINAL_PLAN section 3's appendix criteria on the window's worst tick (22-joint variants).
                    "dexfunc_pass": bool(palm <= 0.01 and rotation <= 0.1 and l2 <= 0.2),
                    "pavlichenko_pass": bool(palm <= 0.01 and rotation <= 0.15 and mean <= 0.1)}

        cause = int(decisions.out_of_bounds_cause[i]) if decisions.out_of_bounds_cause is not None else -1
        flags = {"put_backs": int(self.put_backs[i]), "wrong_side_contact": bool(self.wrong_side_contact[i]),
                 "time_out": bool(decisions.time_out[i]), "hand_table_overload": bool(decisions.hand_table_overload[i]),
                 "hand_object_overload": bool(decisions.hand_object_overload[i]),
                 "out_of_bounds_cause": CAUSES[cause] if cause >= 0 else None}
        overload = self.tracker.overloads.lane(i)
        return JudgeResult(success_native=bool(success_native), success_endpoint=success_endpoint, done_reason=reason,
                           done_time_s=float(self.time[i]),
                           funnel_times_s={name: float(value[i]) for name, value in self.first.items()},
                           tau_star_grasp=float(self.tau["grasp"][i]), tau_star_lift=float(self.tau["lift"][i]),
                           accuracy={c: accuracy(c) for c in CURVES}, flags=flags, native_rows={},
                           overload_free=not math.isfinite(overload["first_overload_s"]), overload=overload,
                           relaxed=self.relaxed(i), side=self.side_record(i))

    def relaxed(self, lane: int) -> dict:
        """``lane``'s relaxed record (module docstring), read in one transfer."""
        i, k = int(lane), len(RELAXED_RULES)
        values = torch.cat((self.max_lift[i:i + 1], self.relaxed_ref[i], self.relaxed_any[i],
                            self.relaxed_held[i].float(), self.relaxed_first[i], self.end[i])).tolist()
        best, rules = values[0], [dict(zip(RELAXED_RULES, values[1 + j * k:1 + (j + 1) * k])) for j in range(4)]
        end = dict(zip(RELAXED_END, values[1 + 4 * k:]))
        for name in ("held", "ref", "hand_table_contact"):
            end[name] = end[name] == 1.0
        return {"max_lift_held_m": best if math.isfinite(best) else None, "best_ratio_ref": rules[0],
                "best_ratio_any": rules[1], "held": {name: v == 1.0 for name, v in rules[2].items()},
                "first_time_s": rules[3], "end": end}

    def side_record(self, lane: int) -> dict:
        """``lane``'s side record (module docstring), read in one transfer; unrecorded values None."""
        i = int(lane)
        values = torch.cat((self.side[i].flatten(), self.side_time[i], self.side_reference[i].float(), self.push_min[i],
                            self.push_end[i], self.push_time[i])).view(-1, len(self.gate)).tolist()
        points, (time, reference, push_min, push_end, push_time) = values[:2 * len(SIDE_POINTS)], values[-5:]
        value = lambda v: v if math.isfinite(v) else None  # noqa: E731
        fingers = {}
        for k, name in enumerate(FINGERS):
            entry = {"reference": reference[k] == 1.0}
            for p, point in enumerate(SIDE_POINTS):
                d, e = points[2 * p][k], points[2 * p + 1][k]
                entry[point] = {"d_m": value(d), "excess_m": value(e), "wrong": d < SIDE_NEAR_M and e > SIDE_EXCESS_M}
            entry.update(wrong_time_s=time[k], push_min=value(push_min[k]), push_end=value(push_end[k]),
                         push_reversed_time_s=push_time[k])
            fingers[name] = entry
        referenced = [entry for entry in fingers.values() if entry["reference"]]
        return {"fingers": fingers, "wrong_side_end": any(entry["end"]["wrong"] for entry in referenced),
                "wrong_side_ever": any(entry["wrong_time_s"] > 0.0 for entry in referenced),
                "push_reversed_ever": any(entry["push_min"] is not None and entry["push_min"] < 0.0
                                          for entry in referenced)}


__all__ = ["CURVES", "EpisodeScorer", "FUNNEL", "RELAXED_END", "RELAXED_RULES", "SIDE_POINTS", "WINDOW_TICKS"]
