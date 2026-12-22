"""The in-episode row ladder of AdjustOnTable: layout T, the two ladders (the user 11-30;
logs/analysis/two_ladder_20261130/CLAUDE_ANALYSIS.md section 5, agreed with Codex, and the user's revision of 11-30: a
contact stage 0 on each ladder, the switch anchored at the current pose; on PLAN_D's ladder machinery). Ladder A's
depth rows and the switch were removed on 12-02 (the reach redesign) and restored on 12-07 (the user: T5's rows, the
finger guidance from the switch's confirmation; no seated-depth progress, switch-hold or reachability-duration terms).

Every episode climbs the K = 28 rows of layout T, k = 1 .. K inside the code, the row names ("A0", "A1", "A10", "B0",
"B3", "B10", "11", "11.2", ..., "12") only in logs and contracts:

* ladder A - make the reference reachable: A0, the contact row (the thumb's distal pad and at least one other finger's
  distal pad - the elastomer pads - each carrying the possession threshold of accepted object load at every tick, clear;
  a sequential gate; the user 11-30: adjusting the object needs a thumb-opposed contact, "应该要求指腹吧"), then the depth
  rows A1 .. A9 and the
  switch A10 (``reach_hold``), one parallel nested segment. Their quantity is the effective reference depth D* of every
  tick (INTERVAL_COLUMNS[4], reference_depth.effective_depth): the live depth D of the reference hand at the object's
  current pose where the real palm is within palm band 8 (the hand holds the object AT the reference, the user's case B: a
  plate lying on the reference fingers), else max(D, D_s - 1 mm) with the seated depth D_s (a lift by a non-reference
  grasp buys nothing; the 1 mm is the resting contact's allowance). Row A_j holds D* <= band(j) of DEPTH_FINAL_M 5 mm
  from the course's 0.20 m reference (13.8, 9.6, 6.6, 4.6, 3.2, 2.2, 1.5, 1.05, 0.72 cm) through 12 counted intervals; A10
  holds the reachability certificate - D* <= REFERENCE_REACH_MARGIN_M (5 mm) or the interval qualifying the final hold
  (F: the final palm and pad bands with reference S2; a grasp already formed proves its reference reachable). Confirming
  A10 latches ladder B for good (h >= the switch row);
* ladder B - form the reference grasp: B0, the contact row (reference S2 - at least two of the target's validated
  reference fingers loaded - at every tick; under ladder B's guidance; counted with the B rows and implied, unpaid, by
  any of them confirmed: "B0是給没有做过A0的", "要是我直接满足B6了你去B0干嘛呢"), then B1 .. B9 the palm band j AND the five
  distal pads' worst way / angle at band j (experiment 2's layout B) with the hand loaded at every tick - no
  reachability re-check once the switch is latched (the user 11-30: "两阶梯过了参考可达的门槛后不要再在每个晋级挡设置参考可达的
  门槛了，反正有引导") -, and the final hold B10 (the final bands with reference S2 at every tick), one parallel nested
  segment; only B10 promotes to the lift rows. Contact is never required twice: a switch from ladder A passes B0;
* the lift rows ("11", "11.2", "11.4", "11.6", "11.8"; B3's airborne holds): from B10's confirmation (lift.py; until
  12-02 after C, decided at row 11) the
  object centre within the row's height tolerance of its exact target T (5.0, 4.3, 3.6, 2.9, 2.2 cm), the hand off the
  table and the grasp held at the row's palm band and pad band - each final + (1 - alpha) (AIRBORNE_LOOSE_* - final),
  alpha = 0, 0.2, ..., 0.8 (palm 5.0 ... 2.6 cm / 30 ... 14 deg, pads 3.0 ... 2.2 cm / 50 ... 30 deg since 12-02) and
  the object centre steady (lift.py) at every tick of a control interval; the strict row ("12"): the same at the
  canonical final bands and 1.5 cm. The user 12-11 (the cumulative lift hold): each lift row counts its qualifying
  intervals over the episode (lift.LiftState.interval_hold; c of the row) - a break keeps the count, one row is credited
  per interval -, 12 pass it (the hold's 0.2 s in intervals; 12's pass is the final success) and each pays its total /
  12 (LadderState.pay_holds). Until 12-11 12 consecutive intervals, a break restarting them, and a put-back returning
  the episode to row 11.

Which ladder (the user 11-30: "要是我直接满足B6了你去B0干嘛呢 / B0是給没有做过A0的", "近处起点也有锚不到的你懂吧，比如说手指达不到，
那就给他锚定到A对应挡位 / A只有手掌没有手指"): a native start is scanned at its start pose (start_top; layout R's start scan -
the simulator's forward kinematics, no contact report exists before the first tick, no hold, unpaid). Reachable (D* <=
5 mm, the object supported) it stands in ladder B at the highest of B1 .. B9 its palm and pad bands meet (the switch, B0
and the A rows passed), at the switch where it meets none (B0 next: the hand forms contact under ladder B's guidance);
otherwise at A0 (the user 11-30: "什么鬼开局不是悬空吗" - a hover start has no contact: A0's pad guidance and contact hold
from the first step, the depth rows its confirming interval meets passed unpaid then, the anchor below). A0 held from
the first interval on (``contact_window``: the start state's own contact) is passed unpaid. The switch counts only in
ladder A after A0.

Anchors (passed unpaid, like a start; the user 11-30 "我们希望他能调整物体调着调着来切换"): A0's confirmation passes the depth
rows its interval meets (the consecutive prefix of A1 .. A9: the object's depth at the contact is no progress of the
policy); the switch's confirmation passes B0 (its contact was formed in A0) and the highest B row its interval meets
- the consecutive prefix of B1 .. B9 by each row's palm and pad bands with the hand loaded at every tick (the user
11-30: "要是我直接满足B6了你去B0干嘛呢"). Re-approaching the reference after the switch is ladder B's paid work.

No row judges the hand side's table contact (the user 11-26): the hand-table soft cost and the overload ending handle it.
Every table-phase hold row needs the object SUPPORTED at every tick (table_support.object_supported, purely geometric on
its centre since 11-30: over the table top's footprint minus the 1 cm edge band and not more than 5 mm below the top;
the user: "直接看桌面高度和物体高度不就行了？", "现在应该也是物体中心吧").

The limits (finite numbers; a row's flag 0 = the quantity is not judged there): band(s) = final * (ref / final) **
(1 - s / 10) (course/tolerances.band_size) for the palm (ref 0.20 m / pi; finals 2 cm / 10 deg), the pads' way (final
2 cm) and angle (final 25 deg, ref pi) and D* (final 5 mm, ref 0.20 m), in float32.

Segments: A0 is sequential; the depth rows with the switch, and B0 with the phase-B rows and the final hold, are the two
parallel segments (every deeper row judges at least the gates of a shallower one at limits no wider - the switch's F
alternative aside, and B0's reference S2, which a confirmed B row implies instead: the user 11-30; the event does not
rely on nesting); the window rows (11 ... 11.8, 12) are sequential. The counting set A(h) of the current row b = min(h +
1, K): the rows of b's segment above h where b is in a segment, {b} at A0, none at a window row.

State (LadderState): ``h`` in 0 .. K is the number of confirmed rows, the current row b = min(h + 1, K). ``c`` (N, K)
counts each row's hold; ``h0`` the row id the episode started at; two int64 bit masks record the confirmed rows (the
prefix 1 .. h) and the paid rows; ``d`` / ``c_d`` the critic's deepest row met by the latest interval and its count;
``contact_window`` A0's start window.

The event (advance_reference; once per control step at its boundary; ladder_kernel.py fuses it on CUDA):

0. a failure step (overloads, out of bounds) freezes h, c, the windows and the masks and pays nothing;
1. counting: each row k of A(h) counts c_k <- c_k + 1 where its interval qualified, else 0;
2. the deepest completed row k* confirms h <- k*, then its anchor (A0: the depth rows; the switch: B0 and the B rows):
   every count k <= the new h restarts; a completing interval never counts for a new segment;
3. the lift rows on the step-start h, one per step, strictly in order, with no support rule (the user 11-30:
   "两组都去掉以后统统去掉！"; a centre more than 5 mm below the table top ends the episode at that tick: out_of_bounds.py):
   a qualifying interval adds one to the current lift row's episode count (a break keeps it; the user 12-11), the 12th
   confirms the row;
4. the payment u: a hold completion pays the units of the rows from h + 1 to k* (flat; passed together or the deepest),
   except A0 held from the start (none) and B0 passed by a deeper B row (none: implied); anchored rows pay nothing.
   Every A row 0.5 (7.5), every B row 1 (15), the final hold 100 / 15, every lift row 1 (once), row 12
   STRICT_ROW_TOTAL. Since 12-07 (the user: "每个门槛处都可以这样做") every such total is spread over its row's hold steps
   best-so-far (LadderState.pay_holds): each boundary at which a row's own count (a lift row's or 12's cumulative
   count) reaches a new episode best pays total / hold steps per new step, the confirmation pays the rest; the record
   (step 4's units) keeps the confirmation payments for the logs; the reward ``ladder_milestone`` pays 15 u;
5. entering row 11 restarts the success-hold clock. Until 12-11 entering a lift row restarted its window's run and a
   put-back (lift.py) returned the episode to row 11; h now never decreases within an episode.

Starts (task_state.start_ladder): a native start has h = h0 = its scanned row (start_top, above) with A0's start
window open; a continuation-pool restore has h = h0 = the frame's donor h - the donor's continuation (appendix R2 (3)) -
with the window closed. Every count 0 either way, d = h0.

Nothing here touches the simulator; task_state.py binds the per-environment row tensors, ladder_kernel.py fuses the event
on CUDA (the torch steps below are its reference and the CPU path).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch

from manipulation.tasks.functional_grasping.core.targets.target_sampling import LADDER_START_SOURCE_NATIVE_HOVER
from manipulation.tensor_rows import fill_rows, row_index

# The level grid of the old course (the regime level LadderRow.level is on it): the final stage 11 at FINAL_STAGE_TICK /
# TICKS_PER_LEVEL, 12 at FINAL_STRICT_TICK / TICKS_PER_LEVEL. Only course/tolerances.final_stage_mask (the lift and
# strict rows' masks and the side witnesses) reads a row's level.
TICKS_PER_LEVEL = 9 * 1024
FINAL_STAGE_TICK = 10 * 1024
FINAL_STRICT_TICK = 11 * 1024
# The episode's lift command H [m]: the height target T's height above the robot base (lift.py: T = base z + H, the
# base moved by the table-height draw), drawn once at every native episode start: U(25, 35 cm) (the user 11-30: T above
# the highest valid near start, 20.5 cm, so T - z > 0 when the lift starts; first U(20, 35 cm): "用基座高度这样相对固定",
# "为什么不 T = 基座 + U(20, 35) cm"); until then the rise dH above the object's height at C, U(10, 30 cm) since 11-28,
# 1-15 cm until then.
LIFT_TARGET_HEIGHT_RANGE_M = (0.25, 0.35)

# Layout T (the user 11-30, the two ladders): A0 (contact), A1 .. A9, A10 (the switch), B0 (contact), B1 .. B9, B10 (the
# final hold), the lift rows and 12 (28 rows); until 11-30 layout R (0, 1 .. 8, 8.1, 8.2 .. 9.8, 10.0, the lift rows and
# 12).
LADDER_LAYOUT_NAMES = ("T",)
# The row kinds, in ladder order (A0, the depth rows, the switch, B0, the phase-B geometric-hold rows, one final hold,
# the lift rows and the strict row).
ROW_KINDS = ("contact_hold", "depth_hold", "reach_hold", "geometric_hold", "final_hold", "lift", "strict")
# The hold rows: counted over 12 full control intervals of their interval qualification. The two contact rows are
# sequential; the others count in parallel inside their segment - phase A (the depth rows and the switch) and phase B
# (the geometric rows and the final hold).
HOLD_KINDS = ("contact_hold", "depth_hold", "reach_hold", "geometric_hold", "final_hold")
SEQUENTIAL_HOLD_KINDS = ("contact_hold",)
PARALLEL_KINDS = ("depth_hold", "reach_hold", "geometric_hold", "final_hold")
# The two segments' row kinds (LadderLayout.segments): phase A, then phase B.
PHASE_A_KINDS = ("depth_hold", "reach_hold")
PHASE_B_KINDS = ("geometric_hold", "final_hold")
# The window rows: sequential, confirmed on their own windows from the step-start h (11 ... 11.8, 12).
WINDOW_KINDS = ("lift", "strict")
# The lift rows (B3's airborne holds 11.0 ... 11.8 at 0.2 steps; the user 11-27): their names and the palm band's alpha
# (airborne_band: final + (1 - alpha) (AIRBORNE_LOOSE_* - final)); the strict row 12 holds the final band (alpha 1).
LIFT_ROW_NAMES = ("11", "11.2", "11.4", "11.6", "11.8")
LIFT_ROW_ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8)
# The loose end of the airborne-hold palm bands: B3's 50 mm (2a03b80b course/tolerances.py AIRBORNE_LOOSE_*) and 30 deg
# (the user 12-02; B3's 20 deg until then): rows 11 ... 11.8 5.0, 4.4, 3.8, 3.2, 2.6 cm and 30, 26, 22, 18, 14 deg, row
# 12 the final 2 cm / 10 deg.
AIRBORNE_LOOSE_POSITION_M = 0.05
AIRBORNE_LOOSE_ROTATION_RAD = math.radians(30.0)
# The loose end of the lift rows' pad bands, the five distal pads' worst way / angle (the user 12-02, as B3 loosened the
# palm and the fingertips alike; until 12-02 the pads kept their final band at every lift row): the palm's formula from
# the pads' final 2 cm / 25 deg - rows 11 ... 11.8 3.0, 2.8, 2.6, 2.4, 2.2 cm and 50, 45, 40, 35, 30 deg, row 12 the
# final band (airborne_pad_band; the mechanism of c07cfc7d2 on exp/fr3-lift-pad-relax-20261202 with these numbers).
AIRBORNE_LOOSE_PAD_WAY_M = 0.03
AIRBORNE_LOOSE_PAD_ANGLE_RAD = math.radians(50.0)
# The lift windows' height tolerance |z_obj - T| tightens with the band (the user 11-27): row 12's STRICT_HEIGHT_BAND_M
# (1.5 cm; lift.LIFT_HEIGHT_BAND_M), the loose end AIRBORNE_LOOSE_HEIGHT_M (5 cm) at row 11, linear in alpha: 5.0, 4.3,
# 3.6, 2.9, 2.2, 1.5 cm (the user 11-28; until then row 12 1 cm: 5.0, 4.2, 3.4, 2.6, 1.8, 1.0 cm). No per-row minimum
# rise (the user 11-28).
STRICT_HEIGHT_BAND_M = 0.015
AIRBORNE_LOOSE_HEIGHT_M = 0.05
# The counting policy the contract and the continuation pool's identity record (PLAN_D 2.13; v4 11-26: no row judges
# the hand side's table contact - a pool row admitted under v3 held its rows off the table; v5 11-28: a put-back returns
# to row 11, a redone row pays nothing; v6 11-29: the user's decision - row 0 and the finger rows before the final
# hold gate on the hand's load, not reference S2; v7 11-29, layout R: the reachability row 8.1 (band 8, D_s <= 0, held
# 1 s), per-row payments, every hold and window on the object's support, no W; v8 11-29: every confirmed row its
# flat units, no margin factor on the deepest; v9 11-30: 8.1 held 0.2 s, one success hold like every row; v10 11-30:
# the reachability condition on the LIVE reference depth D <= 0, the start scan crediting 8.1 by the same condition, a
# near start counting as supported; v11 11-30: its margin 5 mm; v12 11-30, layout T: the two ladders - the depth rows
# and the switch on the effective depth D* (or the final grasp F), the phase-B rows with the reachability certificate,
# the switch credit of a native start's phase-B rows, the contact certificate in place of row 0; v13 11-30: A0 on the
# thumb pad and another finger's pad, B0 on reference S2; v14 11-30: B1 .. B9 without the reachability re-check, the
# native start scanned at its start pose: reachable the highest B row met or the switch, else the highest depth row
# met or A0, unpaid; the switch counted only in ladder A after A0; B0 counted with the B rows, implied unpaid by any
# of them confirmed; 11-30 later: a non-reachable start at A0, its depth rows anchored at A0's confirmation; v15 12-02:
# no depth rows and no switch; v16 12-07: v14 restored; v17 12-11: the lift rows count their qualifying intervals
# cumulatively - 12 pass a row, a break keeps the count, one row per interval -, no put-back).
COUNTING_POLICY = ("two_ladders_layout_t_parallel_nested_segments_pay_at_once_flat_row_units_hand_table_free_"
                   "lift_rows_cumulative_12_qualifying_intervals_break_keeps_count_one_row_per_interval_no_put_back_"
                   "depth_rows_effective_depth_switch_d_star_5mm_or_final_grasp_"
                   "phase_b_rows_palm_pads_loaded_no_reach_recheck_start_scan_reachable_highest_b_row_or_switch_"
                   "else_a0_unpaid_switch_counted_after_a0_b0_counted_with_the_b_rows_implied_"
                   "unpaid_a0_thumb_and_finger_pads_b0_reference_s2_v17")
# The milestone of one payment unit (rewards.ladder_milestone's weight; one place for the recorded value).
ROW_PAYMENT = 15.0
# The payment units: every row a hold completion confirms pays its own units (LadderRow.units; the user 11-29: flat,
# the deepest row too - until then its units times (1 + m) / 2, m B3's endpoint margin), every lift row its unit, row 12
# STRICT_ROW_TOTAL.
# Row 12 (the strict row; the user 11-27): STRICT_ROW_TOTAL (100 in reward units) in all instead of one row payment,
# spread over its 12 hold intervals: since 12-11 each qualifying interval of its cumulative count pays 100 / 12 and the
# 12th, the confirmation, completes the 100 (until 12-11 best-so-far on the current consecutive window); advance_reference
# pays the strict row no unit. Since 12-07 (the user: "每个门槛处都可以这
# 样做") every paid row is spread that way (LadderState.pay_holds: its total / its hold steps x max(0, s_k - S_k), then
# S_k <- max(S_k, s_k); s_k the row's own count, its hold steps once paid): the per-episode total of a row is unchanged
# (a row passed together with a deeper one gets its remainder at that confirmation), a row passed unpaid pays nothing.
# B0 is paid at its confirmation only (a deeper B row confirmed first passes it unpaid: implied), A0 only with its start
# window closed (A0 held from the start is unpaid).
STRICT_ROW_TOTAL = 100.0

# Where an episode started (LadderState.start_source): a native hover start, a native near (wrap) start, a
# continuation-pool restore.
START_SOURCE_NATIVE_HOVER = LADDER_START_SOURCE_NATIVE_HOVER
START_SOURCE_NATIVE_NEAR = 1
START_SOURCE_POOL = 2
START_SOURCE_NAMES = ("native_hover", "native_near", "pool")

# The per-episode metric fields (task_state._stage_episode_metrics, aggregated per target by the per-target episode
# metrics, from the end-of-step snapshot): the start row h0, the confirmed rows h (0 .. K), the paid rows, the final
# success (the strict row confirmed without a failure), the start source, and whether the episode ended at h = 0 (row 0
# never confirmed).
EPISODE_METRIC_FIELDS = ("ladder_start_h0", "ladder_highest_row", "ladder_paid_rows", "ladder_final_success",
                         "ladder_start_source", "ladder_ended_at_zero")

# The hold attempts per (environment, hold row) (LadderState.attempts, one row per ladder row; window rows stay 0;
# PLAN_D 2.13): an attempt starts where the row's count goes 0 -> 1, completes where the row is paid (as the deepest row
# or passed with a deeper one), breaks where an interval resets a count >= 1 - an invalid or overloaded tick, else a
# tick without the row's contact gate (the hand's load at a ``loaded`` row, reference S2 at a ``contact`` row, the
# thumb pad and another pad at a ``thumb_pads`` row), else
# the geometry out of the row's limits - and is censored where
# its episode ends with the count running (a time-out step, a failure step).
ATTEMPT_FIELDS = ("started", "completed", "broken_other", "broken_contact", "broken_geometry", "censored_time_out",
                  "censored_failure")
# The lift rows' counting per row (LadderState.lift_holds, the rows 11 ... 11.8 and 12; the user 12-11): the boundaries
# that judged the row's interval (the lift active, no failure), the qualifying ones (the count's gains), the passes and
# the passes whose 12 qualifying intervals were not consecutive (a break in between).
LIFT_HOLD_FIELDS = ("intervals", "qualified", "passed", "passed_with_break")
# The contact memory's coupling log per boundary on the coupled rows (LadderState.coupling; plan C 5.2): the q
# gains and losses since the previous boundary and the rows paid at the gain and the loss boundaries (until 11-27 also
# the potential columns' factor jumps; the best-so-far payments take the factor at pay time, best_progress.py).
COUPLING_FIELDS = ("gains", "losses", "gain_paid_rows", "loss_paid_rows")
# B3's K at the lift and strict rows: its guidance length l [m] - 2 cm (the user 11-25: B3's 1 cm is within the noise;
# until then 1 cm as B3 ran it, PLAN_C_v2 appendix R2 (4)).
KEPT_LENGTH_M = 0.02
# The reachability certificate's margin (reach_criterion; the user 11-30): the effective reference depth D* at every
# tick of the interval at most 5 mm - the switch A10 and every phase-B row (or the interval qualifying the final hold).
# The margin (the user 11-30: 5 mm, not 0): the reference was generated without a table with its pads about 2-3 mm
# inside the object, so where it touches the object's bottom edge its finger links sit a few mm below the object - in
# exp2 15 % of the completed final grasps had the live reference below the table (finger links, median 4 mm, p90 7 mm),
# 2.4 % by more than 5 mm (logs/analysis/reachability_20261130/results/live_def_e2.txt); a plate flat on the table with
# the reference fingers under it stays out (2.34 cm).
REFERENCE_REACH_MARGIN_M = 0.005
# The switch's own start window (the user 11-30): a native start whose switch qualifies from its first interval on
# confirms the switch at h = 0 after 0.2 s and enters ladder B (B0 next, its contact under ladder B's guidance); once a
# boundary at h = 0 fails the switch, the switch counts only after A0 (ladder A). A0 held from the first interval on
# is the start state's own contact: passed unpaid.
# The effective reference depth D* (reference_depth.effective_depth; the user 11-30 with Codex,
# logs/analysis/two_ladder_20261130): the live depth D where the palm is within the holding band (HOLDING_PALM_BAND: the
# hand holds the object at the reference - the user's case B, a plate on the reference fingers, live D ~ 0 with D_s 2.3
# cm), else max(D, D_s - RESTING_ALLOWANCE_M): a lift by a non-reference grasp buys at most the allowance (plain live D
# let 2.4 - 4.1 % of the R7 replays' switches be carried fakes and 1455 / 3434 blocked rest poses switch by a pure 5 cm
# lift; D* 0 fakes, 18 / 3434), the 1 mm the resting contact's clearance (without it 64 / 2132 timely exp2 switches fewer).
HOLDING_PALM_BAND = 8.0
RESTING_ALLOWANCE_M = 0.001
# The depth rows' bands: band(s) of DEPTH_FINAL_M (the reach margin) from the course's constant reference (0.20 m;
# course/tolerances.COURSE_REFERENCE_POSITION_M) at s = 1 .. 9 (13.8, 9.6, 6.6, 4.6, 3.2, 2.2, 1.5, 1.05, 0.72 cm), the
# switch the margin itself.
DEPTH_FINAL_M = REFERENCE_REACH_MARGIN_M
DEPTH_ROWS = 9
# The guidance window (LadderLayout.guidance_window_end_row; the user 11-28, restoring 11-27's whole on-table phase):
# the live depth and the approach excess guide from the episode start through the final-hold row, judged at the
# step-start row - until the first lift row is reached, the confirming boundary included.
# The payments per row in units of ROW_PAYMENT (15; the user 11-29 / 11-30): the A rows 7.5 each (A0 .. A10), the B rows
# 15 each (B0 .. B9), the final hold 100, the lift rows 15 each (11 ... 11.8); the strict row 12 its spread
# STRICT_ROW_TOTAL (no unit). 12-21 (the user): the table B phase doubled - B0 .. B9 7.5 -> 15, the final hold
# 50 -> 100 - with the B-phase guidance rates (best_progress.QUANTITIES); until then every table row 7.5.
A_ROW_UNITS = 0.5
B_ROW_UNITS = 1.0
FINAL_HOLD_UNITS = 100.0 / 15.0
LIFT_ROW_UNITS = 1.0
# The switch's hold: one success hold of 0.2 s like every other row (the user 11-30: "参考可达也要有0.2s").
REACH_HOLD_MULTIPLE = 1
# The control interval's maxima (LadderState.interval_max, in this order): the palm position and rotation, the worst pad
# way and angle (all five pads) and the effective reference depth D* (the depth rows', the switch's and the phase-B
# rows' column; until 11-30 the live depth D).
INTERVAL_COLUMNS = ("palm_position", "palm_rotation", "pad_way", "pad_angle", "effective_reference_depth")

@dataclass(frozen=True)
class LadderRow:
    """One ladder row (immutable, the contract records it).

    Attributes:
        name: The display name ("A0", ..., "A10", "B0", ..., "B10", "11", "11.2", ..., "12"); logs and contracts only.
        kind: ROW_KINDS: "contact_hold", "depth_hold", "reach_hold", "geometric_hold", "final_hold", "lift" or
            "strict".
        palm_gate: The palm position / rotation is judged (a hold row's interval maxima; the windows read the bound
            limits too).
        pad_gate: The five distal pads' worst way / angle is judged.
        depth_gate: The effective reference depth D* is judged (the interval maximum within ``depth_m``): the depth rows
            and the switch.
        loaded: A hold row's interval needs the hand loaded at every tick (interval_loaded: some hand body, the palm or
            any finger link, presses the object at the possession threshold - one body is enough): the phase-B rows
            before the final hold (the user's 11-29 / 11-30 decisions).
        reachable: A hold row's interval needs the reachability certificate (reach_criterion: D* <= 5 mm at every tick)
            or else qualifies by the final grasp alone (the interval qualifying the final hold, F): the switch and the
            phase-B rows B1 .. B9 (the user 11-30).
        contact: A hold row's interval needs reference S2 at every tick (interval_contact): B0 and the final-hold row.
        thumb_pads: A hold row's interval needs the thumb's distal pad and at least one other finger's distal pad loaded
            at every tick (interval_pads: each elastomer pad's accepted object load at the possession threshold,
            core/sensing/contact_sensing.ContactSensing.pad_contacts): A0 (the user 11-30).
        node: A finger row: the best-so-far finger quantities open here on the layout's finger rows (best_progress.py).
        shape: The same finger part (the layout sets it with node).
        coupled: The palm and finger payments carry the contact memory's factor 0.1 + 0.9 q (best_progress.py).
        recall: B3's direction-aware recall pays here (best_progress.py).
        kept: B3's K (side_aware_v1) is on (the lift and strict rows).
        completion_contact: The success hold needs reference-finger possession (the final-hold row and later).
        contact_required: The final stage's contact shaping and the success hold's reference possession (the lift and
            strict rows).
        lift_active: The lift has started and its qualification applies (lift.LiftState.active; the lift and strict
            rows; their counts are c's columns).
        lift_strict: The qualification at the final bands and the height (lift.LiftState.strict; the strict row).
        palm_position_m: The palm position limit [m].
        palm_rotation_rad: The palm rotation limit [rad].
        pad_way_m: The pads' worst way limit [m].
        pad_angle_rad: The pads' worst link angle limit [rad].
        depth_m: The D* limit [m] (the s = 0 reference 0.20 m where the row does not judge it).
        units: The row's payment in units of ROW_PAYMENT (A_ROW_UNITS, B_ROW_UNITS, FINAL_HOLD_UNITS, LIFT_ROW_UNITS;
            0 at the strict row, paid by its spread).
        hold_multiple: The row's hold in success holds (0.2 s each; REACH_HOLD_MULTIPLE at the switch, else 1).
        window_position_m / window_rotation_rad / window_height_m: The lift window's palm band [m, rad] and height
            tolerance |z_obj - T| [m] (airborne_band of the lift row's alpha; the final band and STRICT_HEIGHT_BAND_M at
            the strict row and every row below the lift rows, where no window counts).
        window_pad_way_m / window_pad_angle_rad: The lift window's pad band [m, rad], the pads' worst way / angle
            (airborne_pad_band of the lift row's alpha; the pads' final band at the strict row and every row below the
            lift rows).
        recall_length_m: The guidance length l [m] of the recall (the row's palm position number, the phase-A rows the
            reference 0.20 m) or of K (KEPT_LENGTH_M, 2 cm; B3 ran 1 cm).
        level: The regime level on the old course grid ((s - 1) / 9 of the row's palm band s, clamped to >= 0; 1 at the
            final hold; FINAL_STAGE_TICK / TICKS_PER_LEVEL at the lift rows, FINAL_STRICT_TICK /
            TICKS_PER_LEVEL at the strict row): only final_stage_mask and the side witnesses read it.
    """

    name: str
    kind: str
    palm_gate: bool
    pad_gate: bool
    depth_gate: bool
    loaded: bool
    reachable: bool
    contact: bool
    thumb_pads: bool
    node: bool
    shape: bool
    coupled: bool
    recall: bool
    kept: bool
    completion_contact: bool
    contact_required: bool
    lift_active: bool
    lift_strict: bool
    palm_position_m: float
    palm_rotation_rad: float
    pad_way_m: float
    pad_angle_rad: float
    depth_m: float
    recall_length_m: float
    level: float
    window_position_m: float
    window_rotation_rad: float
    window_height_m: float
    window_pad_way_m: float
    window_pad_angle_rad: float
    units: float
    hold_multiple: int

    FLAGS = ("palm_gate", "pad_gate", "depth_gate", "loaded", "reachable", "contact", "thumb_pads", "node", "shape",
             "coupled", "recall", "kept", "completion_contact", "contact_required", "lift_active", "lift_strict")
    NUMBERS = ("palm_position_m", "palm_rotation_rad", "pad_way_m", "pad_angle_rad", "depth_m", "recall_length_m",
               "level", "window_position_m", "window_rotation_rad", "window_height_m", "window_pad_way_m",
               "window_pad_angle_rad")

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"A ladder row needs a display name, got {self.name!r}")
        if self.kind not in ROW_KINDS:
            raise ValueError(f"A ladder row's kind must be one of {ROW_KINDS}, got {self.kind!r}")
        for name in self.FLAGS:
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"LadderRow.{name} must be a bool, got {getattr(self, name)!r}")
        for name in self.NUMBERS:
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or (name != "level" and value <= 0.0):
                raise ValueError(f"LadderRow.{name} must be a finite positive float, got {value!r}")
        if type(self.units) is not float or not math.isfinite(self.units) or self.units < 0.0:
            raise ValueError(f"LadderRow.units must be a finite float >= 0, got {self.units!r}")
        if type(self.hold_multiple) is not int or self.hold_multiple < 1:
            raise ValueError(f"LadderRow.hold_multiple must be a positive int, got {self.hold_multiple!r}")
        gates = int(self.loaded) + int(self.contact) + int(self.thumb_pads)
        if gates > 1:
            raise ValueError("A hold row judges one contact condition: the hand's load, reference S2 or the thumb pads.")
        if self.kind == "contact_hold" and (gates != 1 or self.palm_gate or self.pad_gate or self.depth_gate
                                            or self.reachable):
            raise ValueError("A contact row judges its contact condition alone.")
        if self.thumb_pads and self.kind != "contact_hold":
            raise ValueError("Only a contact row judges the thumb pads.")
        phase_a = self.kind in PHASE_A_KINDS
        if phase_a and (not self.depth_gate or self.palm_gate or self.pad_gate or self.loaded or self.contact
                        or self.reachable != (self.kind == "reach_hold")):
            raise ValueError("A depth row judges D* alone; the switch D* with the reachability certificate.")
        if self.depth_gate and not phase_a:
            raise ValueError("Only the phase-A rows judge D*.")
        if self.kind == "geometric_hold" and (not (self.palm_gate and self.pad_gate and self.loaded) or self.reachable):
            raise ValueError("A phase-B row judges the palm, the pads and the hand's load (no reachability re-check).")
        if self.kind == "final_hold" and not (self.palm_gate and self.pad_gate and self.contact) or (
                self.kind == "final_hold" and self.reachable):
            raise ValueError("The final-hold row judges the palm, the pads and reference S2 (it is the final grasp F).")
        if self.kind in WINDOW_KINDS and (self.loaded or self.reachable or self.contact or self.depth_gate
                                          or self.hold_multiple != 1):
            raise ValueError("A window row has no interval contact or depth gate (it is confirmed on its own window).")
        if self.recall and self.kept:
            raise ValueError("A row carries the recall or K, not both.")

    @property
    def hold(self) -> bool:
        """A hold row (contact, depth, reach, geometric or final hold): counted over 12 full control intervals."""
        return self.kind in HOLD_KINDS

    @property
    def parallel(self) -> bool:
        """A row of a parallel segment (every hold row but the two sequential contact rows)."""
        return self.kind in PARALLEL_KINDS

    def record(self) -> dict:
        """The row as a json-compatible dict (the contract; every number finite)."""
        return {"name": self.name, "kind": self.kind, "units": self.units, "hold_multiple": self.hold_multiple,
                **{name: getattr(self, name) for name in self.FLAGS},
                **{name: getattr(self, name) for name in self.NUMBERS}}


def _nested(upper: LadderRow, lower: LadderRow) -> bool:
    """Whether ``lower`` judges every gate ``upper`` judges at limits no wider (the palm, the pads and D* where
    ``upper`` judges them; the hand-load gate counts as judged by reference S2 - the final hold - and the reachability
    certificate by the final hold, which is the final grasp F itself). The event does not rely on nesting."""
    def judged(row: LadderRow, gate: str) -> bool:
        return (getattr(row, gate) or (gate == "loaded" and row.contact)
                or (gate == "reachable" and row.kind == "final_hold"))

    if any(getattr(upper, gate) and not judged(lower, gate)
           for gate in ("palm_gate", "pad_gate", "depth_gate", "loaded", "contact", "thumb_pads", "reachable")):
        return False
    if upper.palm_gate and (lower.palm_position_m > upper.palm_position_m
                            or lower.palm_rotation_rad > upper.palm_rotation_rad):
        return False
    if upper.depth_gate and lower.depth_m > upper.depth_m:
        return False
    return not upper.pad_gate or (lower.pad_way_m <= upper.pad_way_m and lower.pad_angle_rad <= upper.pad_angle_rad)


@dataclass(frozen=True)
class LadderLayout:
    """The layout's rows (``ladder_layout``; immutable). Row ids k = 1 .. K are 1-based positions in ``rows``.

    Attributes:
        name: The layout, "T" (LADDER_LAYOUT_NAMES).
        rows: The K rows in ladder order.
        guidance_window_end_row: The name of the row whose confirmation ends the guidance window (best_progress.py's
            gate rule guidance_window: open through this row; a row before the first lift row); None (the default):
            the final-hold row - the whole table phase.
    """

    name: str
    rows: tuple[LadderRow, ...]
    guidance_window_end_row: str | None = None

    def __post_init__(self) -> None:
        if self.name not in LADDER_LAYOUT_NAMES:
            raise ValueError(f"A ladder layout's name must be one of {LADDER_LAYOUT_NAMES}, got {self.name!r}")
        rows = tuple(self.rows)
        if not rows or not all(isinstance(row, LadderRow) for row in rows):
            raise TypeError("A ladder layout's rows must be LadderRow instances.")
        object.__setattr__(self, "rows", rows)
        kinds = [row.kind for row in rows]
        if len(rows) > 62:
            raise ValueError("The row bit masks are int64: at most 62 rows.")
        lifts = len(LIFT_ROW_NAMES)
        depth = kinds.count("depth_hold")
        geometric = kinds.count("geometric_hold")
        if kinds != (["contact_hold"] + ["depth_hold"] * depth + ["reach_hold"] + ["contact_hold"]
                     + ["geometric_hold"] * geometric + ["final_hold"] + ["lift"] * lifts + ["strict"]
                     ) or not depth or not geometric:
            raise ValueError("A layout runs A0, the depth rows, the switch, B0, the phase-B rows, one final-hold row, the "
                             f"{lifts} lift rows and one strict row.")
        windows = [(row.window_position_m, row.window_rotation_rad, row.window_height_m, row.window_pad_way_m,
                    row.window_pad_angle_rad) for row in rows[-(lifts + 1):]]
        if any(any(later > earlier for earlier, later in zip(a, b)) for a, b in zip(windows, windows[1:])):
            raise ValueError("The lift windows' palm and pad bands and height tolerances must not widen from row 11 to "
                             "row 12.")
        if len({row.name for row in rows}) != len(rows):
            raise ValueError("A layout's row names must be distinct.")
        names = [row.name for row in rows]
        end = self.guidance_window_end_row
        if end is not None and (end not in names or names.index(end) >= kinds.index("lift")):
            raise ValueError(f"Layout {self.name}: the guidance window's end row {self.guidance_window_end_row!r} must "
                             "name a row before the first lift row.")
        # The two parallel segments are nested in every gate (a deeper row's qualified interval qualifies every
        # shallower one, the F alternative of the switch aside; B0's reference S2 is implied by a confirmed B row
        # instead, the user 11-30; the event does not rely on it).
        for segment in self.segments:
            for upper, lower in zip(segment, segment[1:]):
                if upper != self.b0_row and not _nested(rows[upper - 1], rows[lower - 1]):
                    raise ValueError(f"Layout {self.name}: segment row {rows[lower - 1].name} is not nested in "
                                     f"{rows[upper - 1].name}.")

    @property
    def K(self) -> int:  # noqa: N802 - the spec's symbol
        """The row count (28)."""
        return len(self.rows)

    def ids(self, kind: str | tuple[str, ...]) -> tuple[int, ...]:
        """The 1-based row ids of the rows of ``kind`` (one kind or several)."""
        kinds = (kind,) if isinstance(kind, str) else kind
        return tuple(k for k, row in enumerate(self.rows, start=1) if row.kind in kinds)

    @property
    def contact_rows(self) -> tuple[int, ...]:
        """The two contact rows A0 (1, sequential) and B0 (12, counted with the B rows)."""
        return self.ids("contact_hold")

    @property
    def a0_row(self) -> int:
        """Ladder A's contact row A0 (1)."""
        return self.contact_rows[0]

    @property
    def depth_rows(self) -> tuple[int, ...]:
        """The depth rows A1 .. A9 (2 .. 10)."""
        return self.ids("depth_hold")

    @property
    def geometric_rows(self) -> tuple[int, ...]:
        """The phase-B rows B1 .. B9 (13 .. 21)."""
        return self.ids("geometric_hold")

    @property
    def reach_row(self) -> int:
        """The switch A10 (11): confirming it latches phase B."""
        return self.ids("reach_hold")[0]

    @property
    def b0_row(self) -> int:
        """Ladder B's contact row B0 (12), right after the switch."""
        return self.reach_row + 1

    @property
    def guidance_window_end(self) -> int:
        """The guidance window's end row id k (1-based; guidance_window_end_row, None: the final-hold row): the window is
        rows 1 .. k."""
        if self.guidance_window_end_row is None:
            return self.final_hold_row
        return [row.name for row in self.rows].index(self.guidance_window_end_row) + 1

    @property
    def hold_rows(self) -> tuple[int, ...]:
        """The contact, depth, reach, geometric- and final-hold rows (counted over 12 full control intervals)."""
        return self.ids(HOLD_KINDS)

    @property
    def segments(self) -> tuple[tuple[int, ...], ...]:
        """The two parallel segments: phase A (A1 .. A10) and phase B (B0 .. B10; B0 implied by any B row confirmed)."""
        return (self.ids(PHASE_A_KINDS), (self.b0_row, *self.ids(PHASE_B_KINDS)))

    @property
    def final_hold_row(self) -> int:
        """The final-hold row B10 (22)."""
        return self.ids("final_hold")[0]

    @property
    def lift_row(self) -> int:
        """The first lift row, 11 (K - 5; bound at B10's confirmation)."""
        return self.ids("lift")[0]

    @property
    def lift_rows(self) -> tuple[int, ...]:
        """The lift rows 11 ... 11.8 (K - 5 .. K - 1), confirmed one after the other on their own windows."""
        return self.ids("lift")

    @property
    def strict_row(self) -> int:
        """The strict row (K)."""
        return self.K

    @property
    def strict_from_h(self) -> int:
        """The step-start h at which the strict window confirms the strict row: the last lift row (11.8) confirmed first,
        then the strict row on its own window (the user 11-25, U12)."""
        return self.strict_row - 1

    def labels(self) -> tuple[str, ...]:
        """Per row the log label f"{k:02d}_{name}" ("01_A0", "11_A10", "22_B10", "23_11"): sortable and named."""
        return tuple(f"{k:02d}_{row.name}" for k, row in enumerate(self.rows, start=1))

    def record(self) -> dict:
        """The layout as a json-compatible dict (the contract: name, K, the rows in order with their flags and numbers,
        the row classes and segments, the counting and payment policy)."""
        return {"name": self.name, "K": self.K, "rows": [row.record() for row in self.rows],
                "contact_rows": list(self.contact_rows), "a0_row": self.a0_row, "depth_rows": list(self.depth_rows),
                "geometric_rows": list(self.geometric_rows), "b0_row": self.b0_row,
                "reach_row": self.reach_row, "reach_margin_m": REFERENCE_REACH_MARGIN_M,
                "effective_depth": {"holding_palm_band": HOLDING_PALM_BAND, "resting_allowance_m": RESTING_ALLOWANCE_M,
                                    "rule": "live_depth_where_the_palm_is_within_the_holding_band_else_max_of_the_live_"
                                            "and_the_seated_depth_minus_the_allowance_per_tick"},
                "reach_rule": ("the_effective_depth_at_most_the_margin_every_tick_or_the_interval_qualifying_the_final_"
                               "hold_the_switch_only_no_phase_b_row_rechecks_it"),
                "starts": ("native_scanned_at_the_start_pose_unpaid_reachable_the_highest_b_row_its_palm_and_pad_bands_"
                           "meet_or_the_switch_else_a0_its_contact_unpaid_"
                           "where_held_from_the_first_interval_a_restore_its_donor_h"),
                "anchors": ("a0_confirmed_passes_the_depth_rows_prefix_its_interval_meets_unpaid_the_switch_from_ladder_"
                            "a_passes_b0_and_the_b_rows_prefix_its_interval_meets_with_the_hand_loaded_unpaid_b0_counted_"
                            "with_the_b_rows_implied_unpaid_by_a_confirmed_b_row"),
                "support": ("every_table_phase_hold_row_the_object_supported_every_tick_table_support_object_supported_"
                            "geometric_on_the_centre_the_lift_rows_11_to_12_none_a_centre_5mm_below_the_top_ends_the_"
                            "episode"),
                "guidance_window_end_row": self.guidance_window_end_row,
                "guidance_window_end": self.guidance_window_end,
                "segments": [list(segment) for segment in self.segments],
                "final_hold_row": self.final_hold_row, "lift_rows": list(self.lift_rows),
                "lift_row_alphas": list(LIFT_ROW_ALPHAS),
                "airborne_loose": [AIRBORNE_LOOSE_POSITION_M, AIRBORNE_LOOSE_ROTATION_RAD, AIRBORNE_LOOSE_HEIGHT_M],
                "airborne_loose_pads": [AIRBORNE_LOOSE_PAD_WAY_M, AIRBORNE_LOOSE_PAD_ANGLE_RAD],
                "strict_height_band_m": STRICT_HEIGHT_BAND_M,
                "strict_row": self.strict_row, "strict_from_h": self.strict_from_h,
                "counting": COUNTING_POLICY,
                "hold_intervals": "success_hold_s_in_control_steps",
                "row_payment": ROW_PAYMENT,
                "payment_units": {"passed_with_a_deeper_row": "the_rows_units", "deepest": "the_rows_units",
                                  "anchored_or_held_from_the_start": 0.0, "a_row": A_ROW_UNITS, "b_row": B_ROW_UNITS,
                                  "final_hold": FINAL_HOLD_UNITS,
                                  "lift": LIFT_ROW_UNITS, "strict": 0.0,
                                  "strict_spread": {"total": STRICT_ROW_TOTAL, "over": "the_hold_intervals",
                                                    "rule": ("total_over_hold_intervals_per_qualifying_interval_of_"
                                                             "the_rows_cumulative_episode_count_a_break_keeps_the_"
                                                             "count_the_12th_confirms")}}}

    def table(self, device) -> LadderTable:
        """The rows as device tensors (LadderTable)."""
        return LadderTable.of(self, device)


def _band(final: float, reference: float, s: float) -> float:
    """band(s) = final * (max(ref, final) / final) ** (1 - s / 10) in float32 (course/tolerances.band_size), as a float."""
    from .course.tolerances import band_size

    exponent = torch.tensor(1.0 - s / 10.0, dtype=torch.float32)
    return float(band_size(final, reference, exponent).to(torch.float32))


def airborne_band(alpha: float, final_position_m: float, final_rotation_rad: float) -> tuple[float, float, float]:
    """B3's airborne-hold palm band at ``alpha`` (2a03b80b course/tolerances.py airborne_hold_bands) and the height
    tolerance the same way (the user 11-27): each limit final + (1 - alpha) (AIRBORNE_LOOSE_* - final) - the loose end
    at alpha 0, the final band and STRICT_HEIGHT_BAND_M at alpha 1. The palm band with 1 - alpha in float32 as B3's
    tensor; the height in double precision, so the tolerances are the decided numbers (5.0, 4.3, 3.6, 2.9, 2.2 cm at
    LIFT_ROW_ALPHAS; the float32 table holds each as float32 of that number)."""
    if AIRBORNE_LOOSE_POSITION_M < final_position_m or AIRBORNE_LOOSE_ROTATION_RAD < final_rotation_rad:
        raise ValueError("The airborne-hold loose palm band must not be tighter than the final band.")
    keep = 1.0 - torch.tensor(alpha, dtype=torch.float32)
    position = final_position_m + keep * (AIRBORNE_LOOSE_POSITION_M - final_position_m)
    rotation = final_rotation_rad + keep * (AIRBORNE_LOOSE_ROTATION_RAD - final_rotation_rad)
    height = STRICT_HEIGHT_BAND_M + (1.0 - float(alpha)) * (AIRBORNE_LOOSE_HEIGHT_M - STRICT_HEIGHT_BAND_M)
    return float(position), float(rotation), float(height)


def airborne_pad_band(alpha: float, final_way_m: float, final_angle_rad: float) -> tuple[float, float]:
    """The lift rows' pad band at ``alpha`` (the user 12-02): the pads' worst way / angle limits final + (1 - alpha)
    (AIRBORNE_LOOSE_PAD_* - final) with 1 - alpha in float32 as the palm's airborne_band - the loose end at alpha 0, the
    pads' final band at alpha 1."""
    if AIRBORNE_LOOSE_PAD_WAY_M < final_way_m or AIRBORNE_LOOSE_PAD_ANGLE_RAD < final_angle_rad:
        raise ValueError("The airborne-hold loose pad band must not be tighter than the pads' final band.")
    keep = 1.0 - torch.tensor(alpha, dtype=torch.float32)
    way = final_way_m + keep * (AIRBORNE_LOOSE_PAD_WAY_M - final_way_m)
    angle = final_angle_rad + keep * (AIRBORNE_LOOSE_PAD_ANGLE_RAD - final_angle_rad)
    return float(way), float(angle)


def holding_palm_band(bounds) -> tuple[float, float]:
    """The holding band of the effective depth D* (HOLDING_PALM_BAND's palm position / rotation limits [m, rad]) from the
    task state's final bounds (task_state.course_tolerance_bounds)."""
    from .course.tolerances import COURSE_REFERENCE_POSITION_M, COURSE_REFERENCE_ROTATION_RAD

    return (_band(bounds.final_position_m, COURSE_REFERENCE_POSITION_M, HOLDING_PALM_BAND),
            _band(bounds.final_rotation_rad, COURSE_REFERENCE_ROTATION_RAD, HOLDING_PALM_BAND))


def ladder_layout(name: str, bounds) -> LadderLayout:
    """Layout ``name`` ("T", the user 11-30) from the task state's final bounds (task_state.course_tolerance_bounds of
    its configuration: the palm's 2 cm / 10 deg, the pads' 2 cm / 25 deg).

    A quantity a row does not judge carries the reference band s = 0 (0.20 m / pi; finite, never compared); the recall
    length is the row's palm position number (the phase-A rows and the contact rows: the reference 0.20 m), K's
    KEPT_LENGTH_M. A0 the hand's load; A1 .. A9 the depth bands band(j) of DEPTH_FINAL_M, the switch A10 the margin with
    the reachability certificate; B0 the hand's load (the finger part open: ladder B's guidance forms the contact); B1 ..
    B9 the palm and the pads at band j with the hand's load and the reachability certificate (coupled, the recall, the
    finger part); the final hold B10 the final bands with S2; then the lift rows 11 ... 11.8 (LIFT_ROW_NAMES, their
    airborne palm bands) and the strict row 12."""
    from .course.tolerances import (COURSE_REFERENCE_POSITION_M, COURSE_REFERENCE_ROTATION_RAD, CourseToleranceBounds,
                                    PAD_FINAL_ROTATION_RAD)

    if not isinstance(bounds, CourseToleranceBounds):
        raise TypeError("bounds must be a CourseToleranceBounds instance")
    if name not in LADDER_LAYOUT_NAMES:
        raise ValueError(f"ladder_layout must be one of {LADDER_LAYOUT_NAMES}, got {name!r}")
    ref_p, ref_r = COURSE_REFERENCE_POSITION_M, COURSE_REFERENCE_ROTATION_RAD

    def palm(s):
        return _band(bounds.final_position_m, ref_p, s), _band(bounds.final_rotation_rad, ref_r, s)

    def pads(s):
        return _band(bounds.final_node_position_m, ref_p, s), _band(PAD_FINAL_ROTATION_RAD, ref_r, s)

    free_palm, free_pads, free_depth = palm(0.0), pads(0.0), _band(DEPTH_FINAL_M, ref_p, 0.0)
    off = dict(completion_contact=False, contact_required=False, lift_active=False, lift_strict=False, kept=False)

    def row(name_, kind, palm_s, pad_s, depth, *, units, loaded=False, contact=False, thumb_pads=False, reachable=False,
            fingers=False, coupled=False, recall=False, hold_multiple=1):
        position, rotation = free_palm if palm_s is None else palm(palm_s)
        way, angle = free_pads if pad_s is None else pads(pad_s)
        level = max((palm_s if palm_s is not None else 1.0) - 1.0, 0.0) / 9.0
        return LadderRow(name=name_, kind=kind, palm_gate=palm_s is not None, pad_gate=pad_s is not None,
                         depth_gate=depth is not None, loaded=loaded, reachable=reachable, contact=contact,
                         thumb_pads=thumb_pads, node=fingers, shape=fingers, coupled=coupled, recall=recall, palm_position_m=position,
                         palm_rotation_rad=rotation, pad_way_m=way, pad_angle_rad=angle,
                         depth_m=free_depth if depth is None else depth,
                         recall_length_m=free_palm[0] if palm_s is None else position,
                         level=float(level), window_position_m=final_palm[0],
                         window_rotation_rad=final_palm[1], window_height_m=STRICT_HEIGHT_BAND_M,
                         window_pad_way_m=final_pads[0], window_pad_angle_rad=final_pads[1],
                         units=units, hold_multiple=hold_multiple, **off)

    final_palm, final_pads = palm(10.0), pads(10.0)

    def final_row(name_, kind, level, alpha=1.0):
        # The final hold counts like the phase-B rows (coupled, recall) with the S2 gate; the lift rows and 12 are the
        # lift's windows (the contact shaping, lift active, K) at their airborne palm and pad bands.
        hold = kind == "final_hold"
        window = (airborne_band(alpha, bounds.final_position_m, bounds.final_rotation_rad) if kind == "lift"
                  else (*final_palm, STRICT_HEIGHT_BAND_M))
        pad_window = airborne_pad_band(alpha, *final_pads) if kind == "lift" else final_pads
        units = FINAL_HOLD_UNITS if hold else LIFT_ROW_UNITS if kind == "lift" else 0.0
        return LadderRow(name=name_, kind=kind, palm_gate=True, pad_gate=True, depth_gate=False, loaded=False,
                         reachable=False, contact=hold, thumb_pads=False, node=True, shape=True, coupled=hold,
                         recall=hold,
                         kept=kind in ("lift", "strict"), completion_contact=True,
                         contact_required=not hold, lift_active=not hold, lift_strict=kind == "strict",
                         palm_position_m=final_palm[0], palm_rotation_rad=final_palm[1], pad_way_m=final_pads[0],
                         pad_angle_rad=final_pads[1], depth_m=free_depth,
                         recall_length_m=final_palm[0] if hold else KEPT_LENGTH_M,
                         level=float(level), window_position_m=window[0], window_rotation_rad=window[1],
                         window_height_m=window[2], window_pad_way_m=pad_window[0],
                         window_pad_angle_rad=pad_window[1], units=units, hold_multiple=1)

    a, b = A_ROW_UNITS, B_ROW_UNITS
    rows = [row("A0", "contact_hold", None, None, None, units=a, thumb_pads=True)]
    rows += [row(f"A{j}", "depth_hold", None, None, _band(DEPTH_FINAL_M, ref_p, float(j)), units=a)
             for j in range(1, DEPTH_ROWS + 1)]
    rows.append(row(f"A{DEPTH_ROWS + 1}", "reach_hold", None, None, REFERENCE_REACH_MARGIN_M, units=a, reachable=True,
                    hold_multiple=REACH_HOLD_MULTIPLE))
    rows.append(row("B0", "contact_hold", None, None, None, units=b, contact=True, fingers=True, recall=True))
    rows += [row(f"B{j}", "geometric_hold", float(j), float(j), None, units=b, loaded=True, fingers=True,
                 coupled=True, recall=True) for j in range(1, 10)]
    rows.append(final_row("B10", "final_hold", 1.0))
    rows += [final_row(lift_name, "lift", FINAL_STAGE_TICK / TICKS_PER_LEVEL, alpha)
             for lift_name, alpha in zip(LIFT_ROW_NAMES, LIFT_ROW_ALPHAS, strict=True)]
    rows.append(final_row("12", "strict", FINAL_STRICT_TICK / TICKS_PER_LEVEL))
    return LadderLayout(name=name, rows=tuple(rows))


@dataclass(frozen=True)
class LadderTable:
    """A layout's rows as device tensors (index k - 1 for row k, K rows, on one device): what a row binds per environment.

    Attributes:
        K: The row count.
        contact_rows / depth_rows / geometric_rows / a0_row / reach_row / b0_row / final_hold_row / lift_row /
            strict_row: The layout's row ids (Python ints; lift_row the first lift row 11).
        strict_from_h: LadderLayout.strict_from_h.
        hold / geometric / reach / contact_hold / sequential: (K,) bool, the hold rows, the phase-B geometric rows, the
            switch, the contact rows and the sequential hold rows (the contact rows).
        units: (K,) float32 LadderRow.units; units_cum (K + 1,) float32 their prefix sums (float64 sums, then float32:
            the rows passed together pay units_cum[k* - 1] - units_cum[h]).
        hold_multiple: (K,) int64 LadderRow.hold_multiple (a row's hold is hold_steps times it).
        segment: (K,) int64, the parallel segment index of each row (LadderLayout.segments), -1 for a window row.
        palm_gate ... lift_strict: (K,) bool, LadderRow's flags.
        contact_gate: (K,) bool, the rows with a contact gate of any kind (loaded, contact or thumb_pads): the lifecycle's old
            success hold record reads identity S2 and needs reference possession there (task_state.bind_row).
        guidance_window_end: LadderLayout.guidance_window_end.
        position_m, rotation_rad, node_position_m, node_rotation_rad, depth_m, recall_length_m, level,
            window_position_m, window_rotation_rad, window_height_m, window_pad_way_m, window_pad_angle_rad: (K,)
            float32 numbers.
        progress_limits / progress_pad_gate / progress_width: (K, 4) float32, (K,) bool, (K, 4) float32 the limits, the
            pad gate and the widths the critic's target-row progress reads per row (progress_tables; observations.
            LadderContext): the row's own limits and pad gate, the widths the previous row's limit minus this row's.
        depth_width: (K,) float32 the critic's D* progress width per row: the previous depth row's limit (A1: the s = 0
            reference 0.20 m) minus this row's; 0 where the row does not judge D*.
        depth_index / geometric_index: int64 the depth rows' and the geometric rows' indices k - 1.
    """

    K: int
    contact_rows: tuple[int, ...]
    depth_rows: tuple[int, ...]
    geometric_rows: tuple[int, ...]
    a0_row: int
    reach_row: int
    b0_row: int
    final_hold_row: int
    lift_row: int
    strict_row: int
    strict_from_h: int
    guidance_window_end: int
    hold: torch.Tensor
    geometric: torch.Tensor
    reach: torch.Tensor
    contact_hold: torch.Tensor
    sequential: torch.Tensor
    segment: torch.Tensor
    palm_gate: torch.Tensor
    pad_gate: torch.Tensor
    depth_gate: torch.Tensor
    loaded: torch.Tensor
    reachable: torch.Tensor
    contact: torch.Tensor
    thumb_pads: torch.Tensor
    node: torch.Tensor
    shape: torch.Tensor
    coupled: torch.Tensor
    recall: torch.Tensor
    kept: torch.Tensor
    completion_contact: torch.Tensor
    contact_required: torch.Tensor
    lift_active: torch.Tensor
    lift_strict: torch.Tensor
    contact_gate: torch.Tensor
    position_m: torch.Tensor
    rotation_rad: torch.Tensor
    node_position_m: torch.Tensor
    node_rotation_rad: torch.Tensor
    depth_m: torch.Tensor
    recall_length_m: torch.Tensor
    level: torch.Tensor
    window_position_m: torch.Tensor
    window_rotation_rad: torch.Tensor
    window_height_m: torch.Tensor
    window_pad_way_m: torch.Tensor
    window_pad_angle_rad: torch.Tensor
    depth_index: torch.Tensor
    geometric_index: torch.Tensor
    progress_limits: torch.Tensor
    progress_pad_gate: torch.Tensor
    progress_width: torch.Tensor
    depth_width: torch.Tensor
    units: torch.Tensor
    units_cum: torch.Tensor
    hold_multiple: torch.Tensor

    @classmethod
    def of(cls, layout: LadderLayout, device) -> LadderTable:
        rows = layout.rows

        def flags(name):
            return torch.tensor([getattr(row, name) for row in rows], dtype=torch.bool, device=device)

        def numbers(name):
            return torch.tensor([getattr(row, name) for row in rows], dtype=torch.float32, device=device)

        segment = [-1] * layout.K
        for index, members in enumerate(layout.segments):
            for k in members:
                segment[k - 1] = index
        return cls(
            K=layout.K, contact_rows=layout.contact_rows, depth_rows=layout.depth_rows,
            geometric_rows=layout.geometric_rows, a0_row=layout.a0_row, reach_row=layout.reach_row,
            b0_row=layout.b0_row,
            final_hold_row=layout.final_hold_row, lift_row=layout.lift_row,
            strict_row=layout.strict_row, strict_from_h=layout.strict_from_h,
            guidance_window_end=layout.guidance_window_end,
            hold=torch.tensor([row.hold for row in rows], dtype=torch.bool, device=device),
            geometric=torch.tensor([row.kind == "geometric_hold" for row in rows], dtype=torch.bool, device=device),
            reach=torch.tensor([row.kind == "reach_hold" for row in rows], dtype=torch.bool, device=device),
            contact_hold=torch.tensor([row.kind == "contact_hold" for row in rows], dtype=torch.bool, device=device),
            sequential=torch.tensor([row.kind in SEQUENTIAL_HOLD_KINDS and k != layout.b0_row
                                     for k, row in enumerate(rows, start=1)], dtype=torch.bool, device=device),
            segment=torch.tensor(segment, dtype=torch.long, device=device),
            **{name: flags(name) for name in LadderRow.FLAGS},
            contact_gate=flags("loaded") | flags("contact") | flags("thumb_pads"),
            position_m=numbers("palm_position_m"), rotation_rad=numbers("palm_rotation_rad"),
            node_position_m=numbers("pad_way_m"), node_rotation_rad=numbers("pad_angle_rad"),
            depth_m=numbers("depth_m"), recall_length_m=numbers("recall_length_m"), level=numbers("level"),
            window_position_m=numbers("window_position_m"), window_rotation_rad=numbers("window_rotation_rad"),
            window_height_m=numbers("window_height_m"), window_pad_way_m=numbers("window_pad_way_m"),
            window_pad_angle_rad=numbers("window_pad_angle_rad"),
            depth_index=torch.tensor([k - 1 for k in layout.depth_rows], dtype=torch.long, device=device),
            geometric_index=torch.tensor([k - 1 for k in layout.geometric_rows], dtype=torch.long, device=device),
            **dict(zip(("progress_limits", "progress_pad_gate", "progress_width"), progress_tables(layout, device))),
            depth_width=depth_widths(layout, device),
            units=numbers("units"),
            units_cum=torch.tensor([0.0, *itertools.accumulate(row.units for row in rows)], dtype=torch.float64,
                                   device=device).to(torch.float32),
            hold_multiple=torch.tensor([row.hold_multiple for row in rows], dtype=torch.long, device=device))

    @property
    def limits(self) -> torch.Tensor:
        """(K, 4) the four limits per row: palm position, palm rotation, pad way, pad angle."""
        return torch.stack((self.position_m, self.rotation_rad, self.node_position_m, self.node_rotation_rad), -1)


def row_bits(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """The int64 bit mask of the rows lo < k <= hi (bit k - 1 = row k; empty where hi <= lo)."""
    one = torch.ones_like(hi)
    return torch.where(hi > lo, (one << hi) - (one << lo), torch.zeros_like(hi))


def popcount(mask: torch.Tensor) -> torch.Tensor:
    """The number of set bits of an int64 mask below bit 62 (elementwise)."""
    count = torch.zeros_like(mask)
    for bit in range(62):
        count += (mask >> bit) & 1
    return count


def within_row(errors: torch.Tensor, rows: torch.Tensor, table: LadderTable) -> torch.Tensor:
    """(N,) whether ``errors`` (N, >= 4) - palm position [m], palm rotation [rad], worst pad way [m], worst pad angle
    [rad] - meet the palm and pad limits the rows ``rows`` (N,) int64 ids k gate (a NaN error fails a gated comparison by
    itself)."""
    r = rows - 1
    limits = table.limits[r].to(errors.dtype)
    palm = (errors[:, 0] <= limits[:, 0]) & (errors[:, 1] <= limits[:, 1])
    pads = (errors[:, 2] <= limits[:, 2]) & (errors[:, 3] <= limits[:, 3])
    return (~table.palm_gate[r] | palm) & (~table.pad_gate[r] | pads)


def within_rows(errors: torch.Tensor, table: LadderTable) -> torch.Tensor:
    """(N, K) whether ``errors`` (N, >= 5; INTERVAL_COLUMNS order) meet each row's gated palm, pad and D* limits."""
    limits = table.limits.to(errors.dtype)
    palm = (errors[:, None, 0] <= limits[None, :, 0]) & (errors[:, None, 1] <= limits[None, :, 1])
    pads = (errors[:, None, 2] <= limits[None, :, 2]) & (errors[:, None, 3] <= limits[None, :, 3])
    depth = errors[:, None, 4] <= table.depth_m.to(errors.dtype)[None]
    return (~table.palm_gate[None] | palm) & (~table.pad_gate[None] | pads) & (~table.depth_gate[None] | depth)


def progress_widths(layout: LadderLayout, device) -> torch.Tensor:
    """(K, 4) float32 LadderTable.progress_width of ``layout``'s rows: each row's previous row's limit minus its own
    (float32 differences of the float32 limits; the first row from the s = 0 reference, the phase-A rows' unjudged
    palm and pad limits are that reference: width 0)."""
    rows = layout.rows
    limits = torch.tensor([[row.palm_position_m, row.palm_rotation_rad, row.pad_way_m, row.pad_angle_rad] for row in rows],
                          dtype=torch.float32, device=device)
    return torch.cat((limits[:1] - limits[:1], limits[:-1] - limits[1:]))


def depth_widths(layout: LadderLayout, device) -> torch.Tensor:
    """(K,) float32 LadderTable.depth_width: per depth-judging row the previous one's D* limit (A1: the s = 0 reference)
    minus its own, 0 elsewhere."""
    rows = layout.rows
    depth = torch.tensor([row.depth_m for row in rows], dtype=torch.float32, device=device)
    gate = torch.tensor([row.depth_gate for row in rows], dtype=torch.bool, device=device)
    from .course.tolerances import COURSE_REFERENCE_POSITION_M

    previous = torch.cat((torch.tensor([_band(DEPTH_FINAL_M, COURSE_REFERENCE_POSITION_M, 0.0)], dtype=torch.float32,
                                       device=device), depth[:-1]))
    return torch.where(gate, previous - depth, torch.zeros_like(depth))


def progress_tables(layout: LadderLayout, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LadderTable.progress_limits (K, 4) float32, progress_pad_gate (K,) bool and progress_width (K, 4) float32 of
    ``layout``: each row's own limits, pad gate and progress_widths' width."""
    rows = layout.rows
    limits = torch.tensor([[row.palm_position_m, row.palm_rotation_rad, row.pad_way_m, row.pad_angle_rad] for row in rows],
                          dtype=torch.float32, device=device)
    gate = torch.tensor([row.pad_gate for row in rows], dtype=torch.bool, device=device)
    return limits, gate, progress_widths(layout, device)


@dataclass(frozen=True)
class LadderStepInputs:
    """One control boundary's inputs of the event (every tensor (N,) on the state's device unless shaped).

    Attributes:
        interval_max: (N, INTERVAL_COLUMNS) the control interval's per-tick maxima of the palm position [m], palm rotation
            [rad], worst pad way [m], worst pad angle [rad] and the live reference depth D [m] (the reachability
            condition's) (LadderState.interval_max; NaN once a tick's value was NaN, so a row
            that judges that column fails and a row that does not is unaffected - appendix R2 (2)).
        interval_clear: Every tick of the interval had valid target metrics (the state and sensing validity) and no
            overload; the errors' finiteness is judged per enabled error through interval_max.
        interval_loaded: Every tick of the interval had the hand loaded (some hand body's object force at the
            possession threshold; the ``loaded`` rows, the user 11-29).
        interval_loaded_any: Some tick of the interval had the hand loaded (the zero-milestone funnel).
        interval_supported: Every tick of the interval had the object supported (table_support.object_supported; the
            user 11-29: no hold row counts and no window confirms without it).
        interval_contact: Every tick of the interval had reference-finger possession (S2; the ``contact`` rows, B0
            and the final hold).
        interval_pads: Every tick of the interval had the thumb's distal pad and another finger's distal pad loaded
            (the ``thumb_pads`` row, A0).
        interval_hold: Every physics tick of the interval qualified the current lift row (lift.LiftState.interval_hold;
            the lift rows and 12).
        lift_active: The lift was active through the step (lift.LiftState.active before the event: the lift and strict
            rows).
        failed: A failure termination on this step (overloads, out of bounds).
        timeout: The time-out on this step.
        s2_qualified_seen: The contact memory's episode latch (contact_memory.ContactMemory.ever_qualified): physical S2
            held 48 consecutive physics ticks (0.2 s) at some tick of the episode so far (the diagnostics, LadderDiag/).
        s2_full: The contact memory's S2 run covers the last 48 ticks (s2_run >= hold_ticks) at this boundary.
        possession: Physical S2 at this boundary's last tick (tracker.current_possession).
    """

    interval_max: torch.Tensor
    interval_clear: torch.Tensor
    interval_loaded: torch.Tensor
    interval_loaded_any: torch.Tensor
    interval_supported: torch.Tensor
    interval_contact: torch.Tensor
    interval_pads: torch.Tensor
    interval_hold: torch.Tensor
    lift_active: torch.Tensor
    failed: torch.Tensor
    timeout: torch.Tensor
    s2_qualified_seen: torch.Tensor
    s2_full: torch.Tensor
    possession: torch.Tensor


@dataclass(frozen=True)
class LadderEvent:
    """One boundary's new ladder state (advance_reference).

    Attributes:
        h: (N,) int64 the confirmed rows after the event.
        c: (N, K) int64 the hold counts after the event.
        confirmed_mask / paid_mask: (N,) int64 the masks after the event.
        counting: (N, K) bool the step-start counting set A(h).
        qualified: (N, K) bool the hold rows whose interval qualified (no failure; every hold row, counted or not).
        deepest: (N,) int64 the deepest completed hold row k* (0 where none).
        payment: (N,) float32 the payment units u (ladder_milestone pays 15 u).
        delta_paid: (N,) int64 the rows confirmed at this boundary (its confirmations, the anchors included).
        new_bits: (N,) int64 the bit mask of the rows paid at this boundary.
        d / c_d: (N,) int64 the critic's deepest row met by this interval (at least h) and its count where it counts.
        contact_window: (N,) bool A0's start window after the event.
        a0_run: (N,) int64 A0's count at this boundary before a confirmation restarts it (the contact hold's A0
            valuation, best_progress.py; 0 where A0 does not count; a failure step keeps the old count).
        lift_counted: (N,) bool the boundary judged a lift row's interval (the step-start current row a lift row or 12,
            the lift active, no failure).
        lift_credit: (N,) bool that interval qualified: the row's count gained one.
        lift_pass: (N,) bool the row's count reached hold_steps: the row confirmed.
        lift_contiguous: (N,) bool a pass whose hold_steps qualifying intervals were consecutive (the old contiguous
            judge; a pass with a break otherwise).
        lift_streak: (N,) int64 the current lift row's consecutive qualifying intervals after the event (0 after a
            break and on entering a row).
    """

    h: torch.Tensor
    c: torch.Tensor
    confirmed_mask: torch.Tensor
    paid_mask: torch.Tensor
    counting: torch.Tensor
    qualified: torch.Tensor
    deepest: torch.Tensor
    payment: torch.Tensor
    delta_paid: torch.Tensor
    new_bits: torch.Tensor
    d: torch.Tensor
    c_d: torch.Tensor
    contact_window: torch.Tensor
    a0_run: torch.Tensor
    lift_counted: torch.Tensor
    lift_credit: torch.Tensor
    lift_pass: torch.Tensor
    lift_contiguous: torch.Tensor
    lift_streak: torch.Tensor


def final_qualified(inputs: LadderStepInputs, table: LadderTable) -> torch.Tensor:
    """(N,) bool F, the final grasp over the boundary's interval: the final-hold row's palm and pad limits by the interval
    maxima and reference S2 at every tick, clear, the object supported, no failure (the final-hold row's own
    qualification; it also certifies the reachability of the switch and the phase-B rows)."""
    final = torch.full_like(inputs.failed, table.final_hold_row, dtype=torch.long)
    return (within_row(inputs.interval_max, final, table) & inputs.interval_contact & inputs.interval_clear
            & inputs.interval_supported & ~inputs.failed)


def interval_qualifies(inputs: LadderStepInputs, table: LadderTable) -> torch.Tensor:
    """(N, K) whether the boundary's interval qualifies each hold row: clear, no failure and the object supported at
    every tick; the gated palm, pad and D* limits met by the interval maxima; the hand loaded at every tick where the row
    has the load gate (``loaded``: B1 .. B9), reference S2 at every tick where it has the S2 gate (``contact``: B0 and the
    final hold), the thumb pad and another pad at every tick where it has the pad-pair gate (``thumb_pads``: A0) and
    the reachability certificate (reach_criterion on the interval maxima) where it has the reach gate (``reachable``:
    the switch) - or, at the switch, the interval qualifying the final hold (F) by itself (a grasp already formed: the
    user 11-30 with Codex). False at the window rows. No row judges the hand side's table contact (the user 11-26)."""
    within = within_rows(inputs.interval_max, table)
    base = (inputs.interval_clear & inputs.interval_supported & ~inputs.failed)[:, None]
    own = (within & (~table.loaded[None] | inputs.interval_loaded[:, None])
           & (~table.contact[None] | inputs.interval_contact[:, None])
           & (~table.thumb_pads[None] | inputs.interval_pads[:, None])
           & (~table.reachable[None] | reach_criterion(inputs.interval_max)[:, None]))
    final = final_qualified(inputs, table)[:, None]
    return table.hold[None] & base & (own | (table.reachable[None] & final))


def reach_criterion(values: torch.Tensor) -> torch.Tensor:
    """(N,) bool the reachability criterion on INTERVAL_COLUMNS-ordered values (N, 5) - the one place that defines it
    (the fused ladder event's Warp copy): the effective reference depth D* <= REFERENCE_REACH_MARGIN_M
    (reference_depth.effective_depth; the user 11-30; a NaN fails)."""
    return values[:, 4] <= REFERENCE_REACH_MARGIN_M


def counting_set(h: torch.Tensor, table: LadderTable) -> torch.Tensor:
    """(N, K) the counting set A(h): with the current row b = min(h + 1, K) in a parallel segment the rows of that
    segment above h, at a contact row {b}, at a window row (or h = K) none."""
    K = table.K
    current = (h + 1).clamp_max(K)
    r = current - 1
    rows = torch.arange(1, K + 1, dtype=h.dtype, device=h.device)
    segment = table.segment[r]
    in_segment = (segment[:, None] >= 0) & (table.segment[None] == segment[:, None]) & (rows[None] > h[:, None])
    contact = (table.sequential[r] & (h < K))[:, None] & (rows[None] == current[:, None])
    return in_segment | contact


def _prefix_row(meets: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """(N,) int64 the row id of the last row of the consecutive prefix of ``meets`` (N, M) over the rows ``index``
    (M,) k - 1, 0 where the first is not met."""
    prefix = meets.long().cumprod(-1).sum(-1)
    ids = torch.cat((torch.zeros(1, dtype=torch.long, device=index.device), index + 1))
    return ids[prefix]


def anchors(h: torch.Tensor, inputs: LadderStepInputs, table: LadderTable,
            qualified: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(A0's anchor, the switch's anchor), (N,) int64 row ids: the depth rows A1 .. A9 the interval qualifies (a
    consecutive prefix; 0 none), and the highest of B1 .. B9 the interval meets (the consecutive prefix by palm and pad
    bands with the hand loaded at every tick, clear), else B0 (the switch confirms in ladder A, after A0's contact)."""
    a_anchor = _prefix_row(qualified[:, table.depth_index], table.depth_index)
    clear = inputs.interval_clear & ~inputs.failed
    met = clear & inputs.interval_loaded
    geometric = within_rows(inputs.interval_max, table)[:, table.geometric_index] & met[:, None]
    b_rows = _prefix_row(geometric, table.geometric_index)
    b_anchor = torch.where(b_rows > 0, b_rows, torch.full_like(b_rows, table.b0_row))
    return a_anchor, b_anchor


def start_top(errors: torch.Tensor, valid: torch.Tensor, supported: torch.Tensor, table: LadderTable) -> torch.Tensor:
    """(M,) int64 a native start's scanned row h0 (the user 11-30; layout R's start scan: the start pose by forward
    kinematics, no contact - no contact report exists before the first tick, and the reset's could be the previous
    episode's: U10 -, no hold, unpaid): ``errors`` (M, >= 5) the start's INTERVAL_COLUMNS-ordered values
    (task_state.start_errors), ``valid`` the live-state validity, ``supported`` the object supported at t = 0 (resting on
    the top or a near start; task_state.start_ladder). Reachable (reach_criterion: D* <= REFERENCE_REACH_MARGIN_M) the
    highest of B1 .. B9 whose palm and pad bands the pose meets (the consecutive prefix), else the switch; otherwise 0
    (A0: a start without contact forms it first - the user 11-30, "什么鬼开局不是悬空吗"; A0's confirmation passes the depth
    rows its interval meets, unpaid). Valid and supported throughout."""
    within = within_rows(errors[:, :len(INTERVAL_COLUMNS)], table)
    ok = valid & supported
    b_rows = _prefix_row(within[:, table.geometric_index] & ok[:, None], table.geometric_index)
    reachable = ok & reach_criterion(errors)
    ladder_b = torch.where(b_rows > 0, b_rows, torch.full_like(b_rows, table.reach_row))
    return torch.where(reachable, ladder_b, torch.zeros_like(ladder_b))


def advance_reference(h: torch.Tensor, c: torch.Tensor, confirmed_mask: torch.Tensor, paid_mask: torch.Tensor,
                      inputs: LadderStepInputs, table: LadderTable, hold_steps: int,
                      contact_window: torch.Tensor, lift_streak: torch.Tensor) -> LadderEvent:
    """The ladder state after one control boundary (ladder_kernel.py fuses it):

    * a failure step: nothing changes, nothing is paid;
    * counting: every row of A(h) counts c_k + 1 where its interval qualified, else 0; the other rows stay 0; at h = 0
      A0's start window ``contact_window`` closes where the interval fails A0;
    * the deepest row with c_k = ``hold_steps`` (k*) confirms h <- k*, then its anchor (anchors: A0 the depth rows, the
      switch B0 and the B rows); every count k <= the new h restarts, the deeper rows keep theirs; it pays the units of
      the rows h + 1 .. k* - A0 with its start window still open nothing (the start state's contact), B0 passed by a
      deeper B row nothing (implied); anchored rows nothing;
    * the lift rows on the step-start h (the current row b = h + 1 a lift row or 12, the lift active, no support rule;
      the user 12-11): ``interval_hold`` adds one to b's count c_b (its episode count, kept through a break; the other
      lift rows' counts stay), and c_b = ``hold_steps`` confirms b - a lift row (11 ... 11.8) with its unit, 12 with
      none here (LadderState.pay_holds spreads every lift row's total over its count); ``lift_streak`` (N,) int64, the
      consecutive qualifying intervals of b, tells a contiguous pass from one with a break;
    * the critic's d: the deepest hold row above the new h whose interval qualified (at least h'), c_d its count where it
      is in the new counting set A(h'), else 0; on the lift rows (h' at the final hold or above) d = h' and c_d the
      current row's count (its row b' = min(h' + 1, K), the target row of the critic's progress columns).
    ``paid_mask`` gains the paid rows."""
    K = table.K
    failed = inputs.failed
    rows = torch.arange(1, K + 1, dtype=h.dtype, device=h.device)
    counting = counting_set(h, table)
    qualified = interval_qualifies(inputs, table)
    at_start = (h == 0) & ~failed
    new_contact_window = torch.where(at_start, contact_window & qualified[:, table.contact_rows[0] - 1],
                                     contact_window & (h == 0))
    # The lift rows' counts (the user 12-11): the current row's gains a qualifying interval; every other lift row's
    # count stays.
    current = (h + 1).clamp_max(K)
    lift_counted = (h >= table.lift_row - 1) & (h < K) & inputs.lift_active & ~failed
    credit = lift_counted & inputs.interval_hold
    at_current = rows[None] == current[:, None]
    counted = torch.where(counting & qualified, c + 1, torch.zeros_like(c))
    counted = torch.where(table.lift_active[None], c + (at_current & credit[:, None]).to(c.dtype), counted)
    lift_count = counted.gather(1, (current - 1)[:, None])[:, 0]
    lift_pass = credit & (lift_count >= hold_steps)
    streak = torch.where(credit, lift_streak + 1, torch.zeros_like(lift_streak))
    lift_contiguous = lift_pass & (streak >= hold_steps)
    deepest = torch.where(counting & (counted >= hold_steps * table.hold_multiple[None]), rows[None],
                          torch.zeros_like(counted)).amax(-1)
    held = (deepest > 0) & ~failed
    a_anchor, b_anchor = anchors(h, inputs, table, qualified)
    held_top = torch.where(deepest == table.contact_rows[0], torch.maximum(deepest, a_anchor), deepest)
    held_top = torch.where(deepest == table.reach_row, torch.maximum(deepest, b_anchor), held_top)
    # The lift rows on their counts, no support rule (the user 11-30).
    window = lift_pass & (h < table.strict_from_h)
    strict = lift_pass & (h >= table.strict_from_h)
    confirmed = torch.where(held, held_top, h)
    confirmed = torch.where(window, h + 1, confirmed)
    confirmed = torch.where(strict, torch.full_like(h, table.strict_row), confirmed)
    confirmed = torch.where(failed, h, confirmed)
    new_c = torch.where(rows[None] <= torch.where(held, held_top, torch.zeros_like(h))[:, None], torch.zeros_like(counted),
                        counted)
    new_c = torch.where(failed[:, None], c, new_c)
    # Every confirmed row pays its units: the rows passed together, then the deepest row's (the user 11-29: flat); the
    # A0 held from the start none, anchored rows none.
    r = (deepest - 1).clamp_min(0)
    passed = table.units_cum[r] - table.units_cum[h.clamp(0, K)]
    payment = torch.where(held, passed + table.units[r], torch.zeros_like(passed))
    # B0 passed by a deeper B row: implied, unpaid (the user 11-30).
    implied = held & (h < table.b0_row) & (deepest > table.b0_row)
    payment = torch.where(implied, payment - table.units[table.b0_row - 1], payment)
    from_start = held & (deepest == table.contact_rows[0]) & new_contact_window
    payment = torch.where(from_start, torch.zeros_like(payment), payment)
    payment = torch.where(window, table.units[h.clamp(0, K - 1)], payment)
    payment = torch.where(strict, torch.zeros_like(payment), payment)
    payment = torch.where(failed, torch.zeros_like(payment), payment)
    one = torch.ones_like(confirmed)
    paid_top = torch.where(held, deepest, confirmed)
    new_bits = row_bits(h, paid_top)
    new_bits = torch.where(implied, new_bits - (one << (table.b0_row - 1)), new_bits)
    new_bits = torch.where(from_start | failed, torch.zeros_like(new_bits), new_bits)
    paid = paid_mask | new_bits
    # The critic's d (decision 9: the deepest row this interval met, not only the counted ones) and c_d.
    met = torch.where(qualified & (rows[None] > confirmed[:, None]), rows[None], torch.zeros_like(new_c)).amax(-1)
    d = torch.maximum(confirmed, met)
    open_rows = counting_set(confirmed, table)
    at_d = (d - 1).clamp(0, K - 1)[:, None]
    c_d = torch.where((d > confirmed) & open_rows.gather(1, at_d)[:, 0], new_c.gather(1, at_d)[:, 0],
                      torch.zeros_like(d))
    # On the lift rows the current row's count (the row after d = h', the critic's target row).
    after = (confirmed + 1).clamp_max(K)
    c_d = torch.where(confirmed >= table.lift_row - 1, new_c.gather(1, (after - 1)[:, None])[:, 0], c_d)
    # The streak: kept on a failure step and off the lift rows, restarted by a pass (the next row's first interval).
    streak = torch.where(lift_counted, torch.where(lift_pass, torch.zeros_like(streak), streak), lift_streak)
    return LadderEvent(h=confirmed, c=new_c, confirmed_mask=(one << confirmed) - 1, paid_mask=paid, counting=counting,
                       qualified=qualified, deepest=torch.where(failed, torch.zeros_like(deepest), deepest),
                       payment=payment, delta_paid=confirmed - h, new_bits=new_bits, d=d, c_d=c_d,
                       contact_window=torch.where(failed, contact_window, new_contact_window),
                       a0_run=torch.where(failed, c[:, table.contact_rows[0] - 1],
                                          counted[:, table.contact_rows[0] - 1]),
                       lift_counted=lift_counted, lift_credit=credit, lift_pass=lift_pass,
                       lift_contiguous=lift_contiguous, lift_streak=streak)


def hold_attempts(h: torch.Tensor, c: torch.Tensor, event: LadderEvent, inputs: LadderStepInputs, table: LadderTable,
                  hold_steps: int) -> torch.Tensor:
    """(K, len(ATTEMPT_FIELDS)) float64, this boundary's hold attempts per hold row over every environment
    (ATTEMPT_FIELDS): ``h`` / ``c`` the step-start state, ``event`` advance_reference's result. An attempt completes
    where its row is paid at this boundary."""
    K = table.K
    rows = torch.arange(1, K + 1, dtype=h.dtype, device=h.device)
    failed, timeout = inputs.failed[:, None], inputs.timeout[:, None]
    counting, qualified = event.counting, event.qualified
    completed = (((event.new_bits[:, None] >> (rows[None] - 1)) & 1) > 0) & (event.deepest > 0)[:, None]
    # B0 passed by a deeper B row completes its attempt unpaid (implied; Codex round 7, #5).
    implied = (event.deepest > table.b0_row) & (h < table.b0_row)
    completed = completed | (implied[:, None] & (rows[None] == table.b0_row))
    running = counting & ~failed
    # A row paid with a deeper one completes its attempt even where its own interval failed (a non-nested table only).
    broken = running & (c >= 1) & ~qualified & ~completed
    clear = (inputs.interval_clear & inputs.interval_supported)[:, None]
    contact_miss = ((table.contact[None] & ~inputs.interval_contact[:, None])
                    | (table.loaded[None] & ~inputs.interval_loaded[:, None])
                    | (table.thumb_pads[None] & ~inputs.interval_pads[:, None]))
    steps = hold_steps * table.hold_multiple[None]
    fields = (running & (c == 0) & qualified, completed & table.hold[None], broken & ~clear,
              broken & clear & contact_miss, broken & clear & ~contact_miss,
              running & timeout & (event.c >= 1) & (event.c < steps),
              counting & failed & (c >= 1) & (c < steps))
    return torch.stack([field.sum(0) for field in fields], -1).to(torch.float64)


class LadderState:
    """Per-environment ladder state (device tensors; PLAN_D 2.1 / 2.3 on plan C's IMPL_PLAN_C.md).

    Attributes:
        layout: The arm's LadderLayout; K its row count.
        hold_steps: The full control intervals a hold row is held for (the 0.2 s success hold in control steps: 12 at
            60 Hz).
        h: (N,) int64, the confirmed rows 0 .. K (current row b = min(h + 1, K)); it never decreases within an episode.
        h_max: (N,) int64, the episode's highest h (the snapshot's ended_h: the rows reached).
        c: (N, K) int64, each hold row's count 0 .. hold_steps - 1 between boundaries (non-zero only in the counting
            set A(h)); each lift row's (11 ... 12) episode count of qualifying intervals 0 .. hold_steps (hold_steps once
            passed; the user 12-11); 0 at a start.
        lift_streak: (N,) int64, the current lift row's consecutive qualifying intervals (the contiguous diagnostic).
        d / c_d: (N,) int64, the critic's deepest hold row met by the latest interval (at least h; h0 at a start) and its
            count where it is in A(h) (else 0).
        h0: (N,) int64, the confirmed rows at the start, the row the episode started at (a native start's scanned row, a
            restore's donor_h; the per-episode metric ladder_start_h0).
        start_source: (N,) int64, START_SOURCE_*.
        contact_window: (N,) bool, A0's start window (open from a native start until a boundary at h = 0 fails A0;
            closed at a restore): A0 confirmed with it open is passed unpaid.
        confirmed_mask / paid_mask: (N,) int64 bit masks (bit k - 1 = row k): the confirmed rows (the prefix 1 .. h)
            and the rows the episode paid.
        paid_count: (N,) int64, popcount(paid_mask).
        hold_best: (N, K) int64, the episode's best hold steps S_k of every row (pay_holds; 0 at a start, a paid row
            its hold steps).
        step_delta_paid: (N,) int64, the rows confirmed at the latest boundary (paid_count adds only the rows paid for
            the first time).
        step_payment: (N,) float32, the payment units u of the latest boundary (ladder_milestone pays 15 u).
        step_deepest: (N,) int64, the latest boundary's deepest completed hold row k* (0 where none).
        step_final: (N,) bool, the strict row confirmed there without a failure (the success termination).
        step_final_contiguous: (N,) bool, step_final with row 12's 12 qualifying intervals consecutive (the old
            contiguous judge, a diagnostic; the user 12-11).
        step_failed: (N,) bool, a failure termination on that step.
        step_timeout: (N,) bool, the time-out on that step.
        reach_step: (N, K) int64, the episode step (episode_length_buf) at which each row was paid, -1 where it was not
            reached or not paid (a row the start passed, a restored row).
        interval_max: (N, INTERVAL_COLUMNS) float32, the current control interval's per-tick maxima of the four errors
            and the effective reference depth D* (NaN-propagating: a NaN tick makes its column NaN; -inf before the
            first tick).
        interval_clear: (N,) bool, every tick of the current interval with valid target metrics and no overload.
        interval_loaded: (N,) bool, the hand loaded at every tick of the current interval (the user 11-29).
        interval_loaded_any: (N,) bool, the hand loaded at some tick of the current interval (the funnel).
        interval_contact: (N,) bool, reference S2 at every tick of the current interval (B0, the final hold).
        interval_pads: (N,) bool, the thumb's distal pad and another finger's distal pad loaded at every tick of the
            current interval (A0; the user 11-30).
        interval_above: (N,) bool, the object's centre not more than 5 mm below the table top at every tick of the
            current interval (out_of_bounds.py's fall rule reads it: the episode ends at such a tick).
        loaded_seen: (N,) bool, the hand loaded at some tick of the episode (the funnel, R1; until 11-29 reference S2).
        contact_run / contact_run_max: (N,) int64, the current and the longest run of consecutive clear supported
            intervals meeting A0's condition - the thumb pad and another pad at every tick (the funnel; until 11-30 the
            hand loaded, until 11-29 reference S2).
        geometry_ready: (N,) bool, some boundary at h = 0 whose interval met the first geometric row's palm and pad
            bands (the funnel: no contact although the hand was at B1).
        first_paid_finger / first_paid_s2: (N,) bool, the episode's first paid row (row h + 1 of its boundary) is a
            finger row (LadderRow.node: B0 on) / and its contact memory had qualified (48 consecutive
            physical-S2 ticks) at some tick up to that payment's boundary (the user 11-25, b1 diagnostic).
        ended_*: the end-of-step snapshot of the latest control boundary for every environment (the reset path reads
            the ended episode from it before the reset event rebinds the environment): ended_target (int64 target id),
            ended_h (= h_max: the highest row reached), ended_h0, ended_paid (= paid_count), ended_confirmed_mask,
            ended_paid_mask, ended_final, ended_final_contiguous,
            ended_failed, ended_timeout, ended_source, ended_reach_step (N, K), ended_loaded_seen,
            ended_contact_run_max, ended_geometry_ready, ended_first_paid_finger, ended_first_paid_s2, and the
            boundary's physical S2 at its last tick (ended_last_s2) and whether the memory's S2 run covered the last
            48 ticks (ended_last_s2_full; the b3 diagnostic).
        attempts: (K, len(ATTEMPT_FIELDS)) float64, the hold attempts of every environment since the last drain.
        lift_holds: (lift rows, len(LIFT_HOLD_FIELDS)) float64, the lift rows' judged intervals, qualifying intervals,
            passes and passes with a break since the last drain.
        delta_counts: (K,) float64, the boundaries that paid 1 .. K rows, since the last drain.
        coupling: (N, len(COUPLING_FIELDS)) float64, each training lane's memory coupling log since the last drain
            (task_state's ladder step adds to it after the row switch's endpoints; the drain sums the environments).
    """

    def __init__(self, num_envs: int, device, hold_steps: int, layout: LadderLayout) -> None:
        if type(hold_steps) is not int or hold_steps < 1:
            raise ValueError(f"hold_steps must be a positive integer, got {hold_steps!r}")
        if not isinstance(layout, LadderLayout):
            raise TypeError("layout must be a LadderLayout")
        self.layout = layout
        self.K = layout.K
        self.hold_steps = hold_steps
        longs = torch.zeros(num_envs, dtype=torch.long, device=device)
        flags = torch.zeros(num_envs, dtype=torch.bool, device=device)
        for name in ("h", "h_max", "lift_streak", "d", "c_d", "h0", "start_source", "confirmed_mask", "paid_mask",
                     "paid_count",
                     "step_delta_paid", "step_deepest", "contact_run", "contact_run_max",
                     "ended_h", "ended_h0", "ended_paid", "ended_confirmed_mask", "ended_paid_mask",
                     "ended_source", "ended_contact_run_max"):
            setattr(self, name, longs.clone())
        for name in ("step_final", "step_final_contiguous", "step_failed", "step_timeout", "interval_loaded_any",
                     "loaded_seen", "geometry_ready", "ended_final", "ended_final_contiguous", "ended_failed",
                     "ended_timeout",
                     "ended_loaded_seen", "ended_geometry_ready", "first_paid_finger", "first_paid_s2",
                     "ended_first_paid_finger", "ended_first_paid_s2", "ended_last_s2", "ended_last_s2_full",
                     "step_supported", "step_new_high", "contact_window"):
            setattr(self, name, flags.clone())
        self.c = torch.zeros(num_envs, self.K, dtype=torch.long, device=device)
        # The per-step hold payment (pay_holds; the user 12-07): every row's hold steps n_k, its total spread per hold
        # step (payment units; row 12 STRICT_ROW_TOTAL) and the rows its own count pays (not B0: implied unpaid by a
        # deeper B row).
        self.hold_best = torch.zeros_like(self.c)
        self._row_index = torch.arange(self.K, dtype=torch.long, device=device)
        self.hold_length = torch.tensor([hold_steps * row.hold_multiple for row in layout.rows], dtype=torch.long,
                                        device=device)
        totals = [STRICT_ROW_TOTAL / ROW_PAYMENT if row.kind == "strict" else row.units for row in layout.rows]
        self.hold_spread = torch.tensor(totals, dtype=torch.float32, device=device) / self.hold_length
        self.count_pays = self._row_index != layout.b0_row - 1
        # A0's count at the latest boundary before a confirmation restarts it (the contact hold's A0 valuation).
        self.a0_run = torch.zeros(num_envs, dtype=torch.long, device=device)
        # The latest boundary's rows paid for the first time (the coupling log) and its change of h, h after minus h
        # before (best_progress.py's step-start row; Codex round 5).
        self.step_fresh_paid = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.step_h_delta = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.step_payment = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.interval_clear = torch.ones_like(flags)
        self.interval_loaded = torch.ones_like(flags)
        self.interval_supported = torch.ones_like(flags)
        self.interval_contact = torch.ones_like(flags)
        self.interval_pads = torch.ones_like(flags)
        self.interval_above = torch.ones_like(flags)
        self.interval_max = torch.full((num_envs, len(INTERVAL_COLUMNS)), -torch.inf, dtype=torch.float32, device=device)
        # The ended control step's interval maxima, kept by task_state.ladder_step before the event restarts them (the
        # best-so-far frontier's first entry into the final tolerance, best_progress.py; read after the termination
        # phase).
        self.step_interval_max = self.interval_max.clone()
        self.reach_step = torch.full((num_envs, self.K), -1, dtype=torch.long, device=device)
        self.ended_reach_step = self.reach_step.clone()
        self.ended_target = torch.full_like(longs, -1)
        self.attempts = torch.zeros(self.K, len(ATTEMPT_FIELDS), dtype=torch.float64, device=device)
        self.lift_holds = torch.zeros(len(layout.lift_rows) + 1, len(LIFT_HOLD_FIELDS), dtype=torch.float64,
                                      device=device)
        self.delta_counts = torch.zeros(self.K, dtype=torch.float64, device=device)
        self.coupling = torch.zeros(num_envs, len(COUPLING_FIELDS), dtype=torch.float64, device=device)
        # The control step (env.common_step_counter) whose event was formed: once per step whatever reads it.
        self.last_step: int | None = None

    @property
    def band(self) -> torch.Tensor:
        """(N,) int64, the current row b = min(h + 1, K)."""
        return (self.h + 1).clamp_max(self.K)

    def start(self, env_ids, h0: torch.Tensor, source) -> None:
        """A new episode at ``env_ids``: ``h0`` (M,) int64 confirmed rows (a native start's scanned row, a restore's
        donor h; the
        prefix 1 .. h0 confirmed, nothing paid), ``source`` (M,) or a scalar START_SOURCE_*; every count 0 (a restore
        inherits none of its donor's), d = h0, A0's start window open at a native start and closed at a restore, the
        episode's funnel trackers cleared and an empty interval. The step and snapshot fields stay (the snapshot is the
        ENDED episode's until the next event)."""
        ids = row_index(env_ids)
        h0 = h0.to(self.h.dtype)
        self.h[ids] = h0
        self.h0[ids] = h0
        self.h_max[ids] = h0
        self.d[ids] = h0
        self.confirmed_mask[ids] = (torch.ones_like(h0) << h0) - 1
        if isinstance(source, torch.Tensor):
            self.start_source[ids] = source.to(self.start_source.dtype)
        else:
            fill_rows(self.start_source, ids, int(source))
        native = self.start_source[ids] != START_SOURCE_POOL
        self.contact_window[ids] = native
        fill_rows(self.a0_run, ids, 0)
        fill_rows(self.step_fresh_paid, ids, 0)
        fill_rows(self.step_h_delta, ids, 0)
        for name in ("c", "c_d", "paid_mask", "paid_count", "contact_run", "contact_run_max", "hold_best", "lift_streak"):
            fill_rows(getattr(self, name), ids, 0)
        for name in ("loaded_seen", "geometry_ready", "interval_loaded_any", "first_paid_finger", "first_paid_s2"):
            fill_rows(getattr(self, name), ids, False)
        fill_rows(self.reach_step, ids, -1)
        fill_rows(self.interval_max, ids, -torch.inf)
        fill_rows(self.interval_clear, ids, True)
        fill_rows(self.interval_loaded, ids, True)
        fill_rows(self.interval_supported, ids, True)
        fill_rows(self.interval_contact, ids, True)
        fill_rows(self.interval_pads, ids, True)
        fill_rows(self.interval_above, ids, True)

    def accumulate(self, errors: torch.Tensor, valid: torch.Tensor, overload: torch.Tensor, loaded: torch.Tensor,
                   contact: torch.Tensor, supported: torch.Tensor, pads: torch.Tensor, above: torch.Tensor) -> None:
        """One physics tick of the current control interval (task_state._tick; the fused tick kernel writes the same):
        ``errors`` (N, INTERVAL_COLUMNS) the tick's four target errors and the effective depth D*, ``valid`` the target
        metrics' validity, ``supported`` the tick's object support (table_support.object_supported_reference),
        ``overload`` a latched overload, ``loaded`` the tick's hand load (some hand body's object force at the
        possession threshold; the user 11-29), ``contact`` the tick's reference-finger possession, ``pads`` the tick's
        thumb pad and another finger's pad loaded (A0), ``above`` its centre not more than SUPPORT_BELOW_TOP_M below
        the top (the out-of-bounds ending's fall rule at every tick). The maxima propagate NaN (torch.maximum): a row
        judges only the errors it enables (appendix R2 (2)), a NaN of an enabled error fails its comparison."""
        self.interval_max.copy_(torch.maximum(self.interval_max, errors))
        self.interval_clear &= valid & ~overload
        self.interval_loaded &= loaded
        self.interval_loaded_any |= loaded
        self.interval_supported &= supported
        self.interval_contact &= contact
        self.interval_pads &= pads
        self.interval_above &= above

    def record(self, event: LadderEvent, inputs: LadderStepInputs, table: LadderTable, target: torch.Tensor,
               episode_step: torch.Tensor) -> None:
        """Commit one boundary's event (advance_reference's ``event``; the kernel writes the same): ``target`` (N,) the
        episodes' target ids, ``episode_step`` (N,) their step counter. Writes the state, the attempt and payment-size
        logs, the step fields, the first payments, the funnel trackers and the end-of-step snapshot of every
        environment, then opens the next control interval. The lift rows' counting log (lift_holds) counts the judged
        lift intervals by the step-start row. The payment-size log and the first-payment times count the rows paid for
        the first time."""
        delta_paid = event.delta_paid
        self.attempts += hold_attempts(self.h, self.c, event, inputs, table, self.hold_steps)
        rows = torch.arange(1, self.K + 1, dtype=torch.long, device=self.h.device)
        lift_rows = self.lift_holds.shape[0]
        lift_index = (self.h - (table.lift_row - 1)).clamp(0, lift_rows - 1)
        lift_values = torch.stack((event.lift_counted, event.lift_credit, event.lift_pass,
                                   event.lift_pass & ~event.lift_contiguous), -1)
        self.lift_holds.index_add_(0, lift_index, lift_values.to(torch.float64))
        # The rows paid for the first time.
        fresh = (((event.new_bits & ~self.paid_mask)[:, None] >> (rows[None] - 1)) & 1) > 0
        fresh_count = fresh.sum(-1)
        self.delta_counts.index_add_(0, (fresh_count - 1).clamp(0, self.K - 1),
                                     (fresh_count > 0).to(torch.float64))
        self.reach_step.copy_(torch.where(fresh, episode_step.to(self.reach_step.dtype)[:, None], self.reach_step))
        running = ~inputs.failed
        # The funnel (R1): the hand loaded at some tick, the run of clear supported intervals meeting A0's condition
        # (the thumb pad and another pad), the first row after A0 met at h 0.
        self.loaded_seen |= inputs.interval_loaded_any & running
        run = torch.where(inputs.interval_pads & inputs.interval_supported & inputs.interval_clear,
                          self.contact_run + 1, torch.zeros_like(self.contact_run))
        self.contact_run.copy_(torch.where(running, run, self.contact_run))
        self.contact_run_max.copy_(torch.maximum(self.contact_run_max, self.contact_run))
        first_geometric = torch.full_like(self.h, table.geometric_rows[0])
        ready = (self.h == 0) & running & inputs.interval_clear & within_row(inputs.interval_max, first_geometric, table)
        self.geometry_ready |= ready
        # The b1 diagnostic: the episode's first payment (its lowest row h + 1) on a finger row, and whether the memory
        # had qualified by then.
        first = (self.paid_count == 0) & (delta_paid > 0)
        finger = first & table.node[self.h.clamp_max(self.K - 1)]
        self.first_paid_finger |= finger
        self.first_paid_s2 |= finger & inputs.s2_qualified_seen
        h = event.h
        # The boundary's change of h: the ledger's step-start row.
        self.step_h_delta.copy_(h - self.h)
        # A new episode high (the user 11-29: the best-so-far records reset to their best inside its hold window).
        self.step_new_high.copy_((event.h > self.h_max) & running)
        self.step_supported.copy_(inputs.interval_supported)
        self.h_max.copy_(torch.maximum(self.h_max, event.h))
        self.h.copy_(h)
        self.c.copy_(event.c)
        self.contact_window.copy_(event.contact_window)
        self.a0_run.copy_(event.a0_run)
        self.lift_streak.copy_(event.lift_streak)
        self.d.copy_(event.d)
        self.c_d.copy_(event.c_d)
        self.confirmed_mask.copy_((torch.ones_like(h) << h) - 1)
        self.paid_mask.copy_(event.paid_mask)
        self.paid_count.copy_(self.paid_count + fresh_count)
        self.step_delta_paid.copy_(delta_paid)
        self.step_fresh_paid.copy_(fresh_count)
        self.step_payment.copy_(event.payment)
        self.step_deepest.copy_(event.deepest)
        self.step_failed.copy_(inputs.failed)
        self.step_timeout.copy_(inputs.timeout)
        self.step_final.copy_((h == self.K) & (delta_paid > 0) & ~inputs.failed)
        self.step_final_contiguous.copy_(self.step_final & event.lift_contiguous)
        self.snapshot(target)
        self.ended_last_s2.copy_(inputs.possession)
        self.ended_last_s2_full.copy_(inputs.s2_full)
        self.interval_max.fill_(-torch.inf)
        self.interval_clear.fill_(True)
        self.interval_loaded.fill_(True)
        self.interval_loaded_any.fill_(False)
        self.interval_supported.fill_(True)
        self.interval_contact.fill_(True)
        self.interval_pads.fill_(True)
        self.interval_above.fill_(True)

    def pay_holds(self, failed: torch.Tensor) -> None:
        """The latest boundary's payment, every row's total spread over its hold steps best-so-far (after record; the
        user 11-27 for row 12, 12-07 for every paid row): s_k = n_k where row k is paid (paid_mask: confirmed and paid,
        the remainder of a row passed together with a deeper one included), else its own count c_k (a lift row's
        cumulative count since 12-11: each qualifying interval pays total / 12), 0 for B0 (implied unpaid by a deeper B
        row: paid at its confirmation only), for A0 with its start window open (A0 held from the start is unpaid) and on
        a failure step (``failed``); step_payment <- sum_k spread_k x max(0, s_k - S_k), then S_k <- max(S_k, s_k). Per
        episode a row pays its total at most - all of it once paid -, a row passed unpaid nothing; a break keeps what
        was paid, a re-entry pays only beyond the best. It replaces the record's confirmation payment (step 4's units:
        the logs')."""
        rows = self._row_index[None]
        counts = self.c * (self.count_pays[None] & ~((rows == 0) & self.contact_window[:, None]) & ~failed[:, None])
        paid = ((self.paid_mask[:, None] >> rows) & 1).bool()
        steps = torch.where(paid, self.hold_length[None], counts)
        gain = (steps - self.hold_best).clamp_min(0)
        self.step_payment.copy_((gain.to(self.hold_spread.dtype) * self.hold_spread).sum(-1))
        self.hold_best.copy_(torch.maximum(self.hold_best, steps))

    def snapshot(self, target: torch.Tensor) -> None:
        """The end-of-step snapshot of every environment (record calls it)."""
        self.ended_target.copy_(target)
        self.ended_h.copy_(self.h_max)
        for name in ("h0", "confirmed_mask", "paid_mask", "reach_step", "loaded_seen", "contact_run_max",
                     "geometry_ready", "first_paid_finger", "first_paid_s2"):
            getattr(self, f"ended_{name}").copy_(getattr(self, name))
        self.ended_paid.copy_(self.paid_count)
        self.ended_final.copy_(self.step_final)
        self.ended_final_contiguous.copy_(self.step_final_contiguous)
        self.ended_failed.copy_(self.step_failed)
        self.ended_timeout.copy_(self.step_timeout)
        self.ended_source.copy_(self.start_source)

    def lift_count(self) -> torch.Tensor:
        """(N,) int64 the current lift row's episode count of qualifying intervals (c of row b = min(h + 1, K) where h is
        at the final hold or above: the lift rows and 12, hold_steps once 12 passed; 0 elsewhere): the critic's lift
        context."""
        q = self.c.gather(1, (self.band - 1)[:, None])[:, 0]
        return torch.where(self.h >= self.layout.lift_row - 1, q, torch.zeros_like(q))

    def episode_metrics(self, ids) -> dict[str, torch.Tensor]:
        """The ended episodes' EPISODE_METRIC_FIELDS (float32, from the snapshot) of the environments ``ids``."""
        values = (self.ended_h0[ids], self.ended_h[ids], self.ended_paid[ids], self.ended_final[ids],
                  self.ended_source[ids], self.ended_h[ids] == 0)
        return {name: value.to(torch.float32) for name, value in zip(EPISODE_METRIC_FIELDS, values, strict=True)}


class LadderEpisodeLog:
    """The ladder's TensorBoard summaries over the ended episodes of the training lanes (a constant number of tags per layout,
    whatever the target count; the per-target reach rates are the target sampler's tables). Per row (label
    LadderLayout.labels: "01_A0", "11_A10", ...): the share of episodes that confirmed it (h >= k), the share that paid
    it and the mean first-payment time [s] of those; the means of the start row h0, the confirmed rows and the paid
    rows, the final success rate and the share ending at h = 0; per start source its share, confirmed rows, paid rows and
    final success; the milestones (Ladder/milestone/{contact_entry, reach, final_hold, lift, final}: rows A0 (passed,
    ladder B's switch at h = 0 included), the switch A10, B10, 11 and 12 confirmed); the zero-milestone funnel (R1) per
    start source: the hand loaded at some tick, the longest run of A0's condition [s], h >= 1, no row although the
    geometry met B1, the time-outs and failures, and the final success among the episodes with h >= 1; the hold attempts
    per hold row (break rate broken /
    (broken + completed), the shares of the breaks without the row's contact gate (the hand's load or S2) and out of the
    geometry (the rest: an invalid, overloaded or unsupported tick), the censored share of the ended attempts, attempts
    per ended episode); the share of each payment size (1 .. K rows); the contact memory's coupling log (LadderMemory/: q gains and losses per episode and the rows paid at those boundaries); two diagnostics per arm and start source (LadderDiag/{arm}/
    {source}/, the user 11-25, log only): b1 - the share of the ended episodes whose first paid row is a finger row and,
    among those, the share whose contact memory had qualified (physical S2 over 48 consecutive physics ticks, 0.2 s) at
    some tick up to that payment; b3 - the share of safe time-outs (a time-out without a failure) ending on a coupled row
    (the row bound after the ending event) and, among those, the shares with physical S2 at the last tick but a memory
    S2 run shorter than 48 ticks, and with no S2 at the last tick. The lift rows' cumulative counting (LadderLift/, the
    user 12-11): the final success rate and the old contiguous judge's (row 12's 12 qualifying intervals consecutive;
    a diagnostic) over the ended episodes, and per lift row the qualifying share of its judged intervals, its passes per
    ended episode and the share of the passes with a break (LadderState.lift_holds).
    Device sums and counts, one host transfer per logger update (drain: [sum, count] pairs, pooled over the ranks exactly
    by the distributed logger)."""

    HOLD_TAGS = ("break_rate", "contact_break_share", "geometry_break_share", "censored_share", "attempts_per_episode")
    MILESTONES = ("contact_entry", "reach", "final_hold", "lift", "final")
    FUNNEL_TAGS = ("episode_count", "loaded_seen_rate", "longest_contact_s", "row0_rate", "geometry_without_row0_rate",
                   "time_out_rate", "failure_rate", "final_given_row0_rate")
    DIAGNOSTIC_TAGS = ("first_paid_finger_share", "s2_before_first_finger_share", "coupled_timeout_share",
                       "coupled_timeout_s2_broken_share", "coupled_timeout_no_s2_share")
    LIFT_TAGS = ("qualified_share", "passes_per_episode", "break_pass_share")

    def __init__(self, state: LadderState, step_dt: float) -> None:
        self.state = state
        self.step_dt = float(step_dt)
        layout = state.layout
        device = state.h.device
        labels = layout.labels()
        self._milestone_rows = torch.tensor((1, layout.reach_row, layout.final_hold_row, layout.lift_row,
                                             layout.strict_row), dtype=torch.long, device=device)
        self._hold_index = torch.tensor([k - 1 for k in layout.hold_rows], dtype=torch.long, device=device)
        self._coupled = torch.tensor([row.coupled for row in layout.rows], dtype=torch.bool, device=device)
        tags = []
        for label in labels:
            tags += [f"Ladder/row_{label}/reached_rate", f"Ladder/row_{label}/paid_rate",
                     f"Ladder/row_{label}/first_paid_s"]
        tags += ["Ladder/start_h0", "Ladder/highest_row", "Ladder/paid_rows", "Ladder/final_success_rate",
                 "Ladder/ended_at_zero_rate"]
        for name in START_SOURCE_NAMES:
            tags += [f"Ladder/{name}/episode_share", f"Ladder/{name}/highest_row", f"Ladder/{name}/paid_rows",
                     f"Ladder/{name}/final_success_rate"]
        tags += [f"Ladder/milestone/{name}_rate" for name in self.MILESTONES]
        for name in START_SOURCE_NAMES:
            tags += [f"LadderFunnel/{name}/{tag}" for tag in self.FUNNEL_TAGS]
        for name in START_SOURCE_NAMES:
            tags += [f"LadderDiag/{layout.name}/{name}/{tag}" for tag in self.DIAGNOSTIC_TAGS]
        tags += ["LadderLift/final_cumulative_rate", "LadderLift/final_contiguous_rate"]
        self._episodes = tags.index("Ladder/final_success_rate")
        self.sums = torch.zeros(len(tags), dtype=torch.float64, device=device)
        self.counts = torch.zeros_like(self.sums)
        for k in layout.hold_rows:
            tags += [f"LadderHold/row_{labels[k - 1]}/{name}" for name in self.HOLD_TAGS]
        tags += [f"LadderHold/paid_{n}_rows_share" for n in range(1, layout.K + 1)]
        for k in (*layout.lift_rows, layout.strict_row):
            tags += [f"LadderLift/row_{labels[k - 1]}/{name}" for name in self.LIFT_TAGS]
        tags += ["LadderMemory/gains_per_episode", "LadderMemory/losses_per_episode", "LadderMemory/gain_paid_rows",
                 "LadderMemory/loss_paid_rows"]
        self.tags = tuple(tags)

    def add(self, ids: torch.Tensor, weight: torch.Tensor | None = None) -> None:
        """The ended episodes of the environments ``ids`` (the state's snapshot); ``weight`` (len(ids),) float64 1 for a
        counted episode, 0 for one the solver fault ended (None: all counted) - it weights every sum and count, and a
        call without a counted episode adds nothing; no host synchronization."""
        state = self.state
        K = state.K
        h, h0 = state.ended_h[ids], state.ended_h0[ids]
        episodes = (torch.ones(len(h), dtype=torch.float64, device=h.device) if weight is None
                    else weight.to(device=h.device, dtype=torch.float64))
        w = episodes[:, None]
        paid_mask, paid = state.ended_paid_mask[ids], state.ended_paid[ids].to(torch.float64) * episodes
        final = state.ended_final[ids].to(torch.float64) * episodes
        source = state.ended_source[ids]
        rows = torch.arange(1, K + 1, dtype=h.dtype, device=h.device)
        reached = (h[:, None] >= rows[None]).to(torch.float64) * w
        earned = (((paid_mask[:, None] >> (rows[None] - 1)) & 1) > 0)
        time_s = torch.where(earned, state.ended_reach_step[ids].to(torch.float64) * self.step_dt, 0.0) * w
        earned_count = (earned.to(torch.float64) * w).sum(0)
        total = episodes.sum()
        per_row = torch.stack((reached.sum(0), earned_count, time_s.sum(0)), -1).flatten()
        row_counts = torch.stack((total.expand(K), total.expand(K), earned_count), -1).flatten()
        zero = (h == 0).to(torch.float64) * episodes
        means = torch.stack(((h0.to(torch.float64) * episodes).sum(), (h.to(torch.float64) * episodes).sum(),
                             paid.sum(), final.sum(), zero.sum()))
        kinds = torch.arange(len(START_SOURCE_NAMES), dtype=source.dtype, device=source.device)
        of_source = (source[:, None] == kinds[None]).to(torch.float64) * w
        per_source = torch.stack((of_source.sum(0), (of_source * h.to(torch.float64)[:, None]).sum(0),
                                  (of_source * paid[:, None]).sum(0), (of_source * final[:, None]).sum(0)),
                                 -1).flatten()
        source_counts = torch.stack((total.expand(len(kinds)), of_source.sum(0), of_source.sum(0), of_source.sum(0)),
                                    -1).flatten()
        milestones = ((h[:, None] >= self._milestone_rows[None]).to(torch.float64) * w).sum(0)
        row0 = (h >= 1).to(torch.float64)
        seen = state.ended_loaded_seen[ids].to(torch.float64)
        longest = state.ended_contact_run_max[ids].to(torch.float64) * self.step_dt
        ready = (state.ended_geometry_ready[ids] & (h == 0)).to(torch.float64)
        timeout = (state.ended_timeout[ids] & ~state.ended_failed[ids]).to(torch.float64)
        failed = state.ended_failed[ids].to(torch.float64)
        values = torch.stack((episodes, seen, longest, row0, ready, timeout, failed, final * row0), -1)
        funnel = (of_source[:, :, None] * values[:, None, :]).sum(0)
        counts = of_source.sum(0)[:, None].expand(-1, len(self.FUNNEL_TAGS)).clone()
        counts[:, 0] = (total > 0).to(torch.float64)
        counts[:, -1] = (of_source * row0[:, None]).sum(0)
        # The diagnostics (b1, b3): per source [sum, count] of each share.
        finger = state.ended_first_paid_finger[ids]
        coupled_timeout = (state.ended_timeout[ids] & ~state.ended_failed[ids]
                           & self._coupled[(h + 1).clamp_max(K) - 1])
        last = state.ended_last_s2[ids]
        shares = torch.stack((finger, finger & state.ended_first_paid_s2[ids], coupled_timeout,
                              coupled_timeout & last & ~state.ended_last_s2_full[ids], coupled_timeout & ~last),
                             -1).to(torch.float64)
        bases = torch.stack((episodes, finger.to(torch.float64), episodes, coupled_timeout.to(torch.float64),
                             coupled_timeout.to(torch.float64)), -1)
        diagnostic = (of_source[:, :, None] * shares[:, None, :]).sum(0)
        diagnostic_counts = (of_source[:, :, None] * bases[:, None, :]).sum(0)
        finals = torch.stack((final.sum(), (state.ended_final_contiguous[ids].to(torch.float64) * episodes).sum()))
        self.sums += torch.cat((per_row, means, per_source, milestones, funnel.flatten(), diagnostic.flatten(), finals))
        self.counts += torch.cat((row_counts, total.expand(len(means)), source_counts, total.expand(len(milestones)),
                                  counts.flatten(), diagnostic_counts.flatten(), total.expand(len(finals))))

    def clear(self) -> None:
        """Drop the accumulated episodes and attempts (a logger update that writes nothing: core/rl/task_logger.py)."""
        self.sums.zero_()
        self.counts.zero_()
        self.state.attempts.zero_()
        self.state.lift_holds.zero_()
        self.state.delta_counts.zero_()
        self.state.coupling.zero_()

    def _hold_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The hold tags' (sums, counts) from the state's attempt and payment counts."""
        attempts = self.state.attempts[self._hold_index]
        started, completed, other, contact, geometry, time_out, failure = attempts.unbind(-1)
        broken = other + contact + geometry
        censored = time_out + failure
        episodes = self.counts[self._episodes].expand(len(self._hold_index))
        sums = torch.stack((broken, contact, geometry, censored, started), -1).flatten()
        counts = torch.stack((broken + completed, broken, broken, broken + completed + censored, episodes),
                             -1).flatten()
        delta = self.state.delta_counts
        episodes = self.counts[self._episodes:self._episodes + 1]
        coupling = self.state.coupling.sum(0)
        gains, losses = coupling[0:1], coupling[1:2]
        coupling_counts = torch.cat((episodes, episodes, gains, losses))
        intervals, qualified, passed, broken = self.state.lift_holds.unbind(-1)
        lift_sums = torch.stack((qualified, passed, broken), -1).flatten()
        lift_counts = torch.stack((intervals, episodes.expand(len(passed)), passed), -1).flatten()
        return (torch.cat((sums, delta, lift_sums, coupling)),
                torch.cat((counts, delta.sum().expand(self.state.K), lift_counts, coupling_counts)))

    def drain(self) -> dict[str, list[float]]:
        """{tag: [sum, count]} of this rank since the last drain, one host transfer. The layout is fixed: every tag every
        update, an empty pair included - a rank's sum over a zero local count (e.g. coupling gains in an update where
        none of its episodes ended) still pools with the other ranks' counts; the pooling (the distributed logger, the
        single-rank episode_means) drops a tag whose pooled count is 0 (Codex PLAN_D code review 1, item 5)."""
        hold_sums, hold_counts = self._hold_pairs()
        sums, counts = torch.stack((torch.cat((self.sums, hold_sums)), torch.cat((self.counts, hold_counts)))).cpu().tolist()
        self.clear()
        return {tag: [total, count] for tag, total, count in zip(self.tags, sums, counts, strict=True)}


__all__ = [
    "ATTEMPT_FIELDS", "COUNTING_POLICY", "COUPLING_FIELDS", "LIFT_HOLD_FIELDS",
    "EPISODE_METRIC_FIELDS", "FINAL_HOLD_UNITS", "FINAL_STAGE_TICK", "FINAL_STRICT_TICK", "HOLD_KINDS",
    "AIRBORNE_LOOSE_POSITION_M", "AIRBORNE_LOOSE_ROTATION_RAD", "AIRBORNE_LOOSE_PAD_WAY_M",
    "AIRBORNE_LOOSE_PAD_ANGLE_RAD", "airborne_pad_band", "LADDER_LAYOUT_NAMES", "LIFT_ROW_ALPHAS",
    "LIFT_ROW_NAMES", "LIFT_ROW_UNITS", "LIFT_TARGET_HEIGHT_RANGE_M", "STRICT_HEIGHT_BAND_M", "STRICT_ROW_TOTAL",
    "airborne_band", "INTERVAL_COLUMNS", "AIRBORNE_LOOSE_HEIGHT_M", "LadderEpisodeLog", "LadderEvent", "LadderLayout",
    "LadderRow", "LadderState", "LadderStepInputs", "LadderTable", "PARALLEL_KINDS",
    "REACH_HOLD_MULTIPLE", "REFERENCE_REACH_MARGIN_M",
    "DEPTH_FINAL_M", "DEPTH_ROWS", "HOLDING_PALM_BAND", "PHASE_A_KINDS", "PHASE_B_KINDS", "RESTING_ALLOWANCE_M",
    "SEQUENTIAL_HOLD_KINDS", "ROW_KINDS",
    "A_ROW_UNITS", "B_ROW_UNITS", "ROW_PAYMENT", "START_SOURCE_NAMES", "START_SOURCE_NATIVE_HOVER",
    "START_SOURCE_NATIVE_NEAR", "START_SOURCE_POOL",
    "TICKS_PER_LEVEL", "WINDOW_KINDS", "advance_reference", "anchors", "counting_set", "start_top",
    "depth_widths", "final_qualified", "hold_attempts", "holding_palm_band", "interval_qualifies", "ladder_layout",
    "popcount", "progress_tables", "progress_widths", "reach_criterion",
    "row_bits", "within_row", "within_rows",
]
