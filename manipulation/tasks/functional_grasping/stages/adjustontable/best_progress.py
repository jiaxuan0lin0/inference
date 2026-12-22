"""Best-so-far progress of AdjustOnTable: the stage's only shaping (the user 11-27, in place of every potential-based term:
"你就算回退，最好的这个他也不发，你只有进步才发，某种程度上也是在惩罚回退，但是他却能鼓励中间这些探索的好的步骤"; the mainstream form of
SimToolReal / DexPBT / DextrAH-G: "参考他们不会错").

Per environment and per raw physical quantity q (QUANTITIES; metres, radians or a unitless share), one episode best B_q:

    lower is better:   r_q = k_q max(0, B_q - q_t),   B_q <- min(B_q, q_t)
    higher is better:  r_q = k_q max(0, q_t - B_q),   B_q <- max(B_q, q_t)

linear in the raw quantity, no shaping function, no tolerance or row scale, nothing paid back on a regress, no claw-back at
a failure, no terminal settlement, no discount. Each quantity pays on its own (one regressing does not hold back another
one's new best). Evaluated once per control step, after its last physics tick and after the termination phase's ladder
event bound the current row (the rewards are per control step).

B_q is pending (NaN) after every reset; the first finite value of the episode becomes B_q unpaid - a native start's
first control boundary s_1 (the start state's quantities are not all measured at the reset: the table window, the contact
loads) - and a continuation restore installs the restored state's values unpaid (BestProgress.install; A0's pad reach
its tracker.pad_reach_best). A quantity's gate opens its PAYMENT only: while closed, B_q keeps following the episode's best unpaid (the user 11-27: a regress made
while closed must not be paid back after the opening), so an opening (also a reopening) pays only beyond the episode's
best. K (defined on the kept rows only) is pending while its own gate (the kept rows, its patch score active) is
closed instead; closed by a support loss alone it follows its best unpaid like the others (Codex review of 7e296ca9,
#7: a pending K would pay the same rise again once the support returns).

Layout T (the user 11-30; logs/analysis/two_ladder_20261130, agreed with Codex; 12-02 without the reachability rows and
guidance, the rows back on 12-07): every quantity has one rate per phase of its gate's row (Quantity.rates; PHASES;
guidance_rows' ``rates`` table) - ladder A (A0, A1 .. A9 and the switch A10, before it is confirmed) and ladder B (B0
on) -, and a phase at rate 0 closes the quantity's gate
there. Both ladders: the palm toward the reference 37.5 / m and its rotation 4 / rad (the user 11-30, from the R8 runs:
arm R-noobj's palm guidance to the reference from row 0 lifted and succeeded far better than arm R's object-surface
reach - "A档是不带手指的好一点，别用直线"); no object-directed reach but A0's pad reach and no finger term in ladder A. Both
ladders within the guidance window (through the final hold; the user 11-28): the contact hold 4 - a TWO-WAY level (B3's,
``two_way``): each step pays 4 (Phi - L) and sets L = Phi, L the level paid (B), a rise paid, a fall charged back at the
same rate, no record reset, the episode's net 4 times its last settled Phi; closed (the lift rows) or unsupported it
neither pays nor charges and keeps L, the first open supported step settles at once; an install sets L = Phi unpaid.
The live depth D = max(0, -h) (the user 12-03: "既然有倒扣那我们完全可以用实际侵入深度了"; reference_depth.live_depth, h the
reference hand's lowest point above the table top at the object's current pose) and the approach excess e = max(0,
theta - 100 deg) (reference_depth.py: the reference hand's approach angle theta on the object's live orientation) are
T5's seated depth and approach excess again (the user 12-07, "接近角也和T5nt对齐"; main 9822fc597): best-so-far records,
lower better, at 80 / m and 20 / rad, in the guidance window, each paying only beyond its episode's record (never
charged), FROZEN while the object is off the table (``frozen_off_table``: its clearance above 1 cm,
table_support.object_on_table - neither B nor a payment moves, pending stays pending, so what changed in the air pays
once at the touchdown against the pre-lift record and a lift / set-down cycle pays nothing), uncoupled, every target,
separate terms. The live depth is never reset (``resets=False``: one monotone record per episode); the approach excess
rebases at every new high (T5's) and is open only while the live depth's record before the step is above 0
(``while_live_depth``: T5's condition on the seated depth's record - the best on-table depth so far, which the live
depth's frozen record now is; pending: closed): the step that brings the depth to 0 still pays its approach, after it
the approach is closed for good (B follows the best unpaid). 12-03 .. 12-07 both were two-way levels (the live depth
open off the table, the approach closed off it and without the depth condition); the live depth's two-way charge of
early pinching held the hover starts' first contact back (RR-line runs).
Ladder B adds the chains 2.4 / m per finger and 24 / m the worst, the pads' angles 0.48 / rad and 2.4 / rad, the joints
0.1, the direction-aware recall 4 (B3's, on the rows with the recall flag) - installed at their current values at the
boundary that confirms the switch A10 (the user 12-07, as T5; 12-02 .. 12-07 A0's: unpaid, the finger families' start
values latched there; no rebase at that boundary; the palm's records continue and rebase at that new high). Until 12-02 also the
seated depth 80 / m, the reachability duration 4 and the switch hold 2 (the user 12-02: removed with the depth rows), and
the approach excess was a best-so-far record beyond a 100 deg cone, rebased at every new high, gated by the seated depth
and frozen off the table (the seated depth stays removed; the live depth's level above is its own quantity since 12-03). No guidance pays while the object is unsupported in an arm with the support rule
(ladder.LadderState.step_supported, geometric on the object's centre since 11-30; layout T's arm has it) - on the
table-phase gate rows only (``support_rows``). The lift phase
carries no support rule (the user 11-30: "两组都去掉以后统统去掉！"; a centre more than 5 mm below the top ends the episode:
out_of_bounds.py) and the lift-row guidance but the height pays only while the object is held (physical S2; the user
11-30: "可以"). A
new episode-high row (ladder.LadderState.step_new_high) resets the B of every
quantity with ``resets`` - all but the contact hold, A0's pad reach and the height - to its best over that row's hold
window - the values of its last hold intervals, kept in a ring (``history``; the height's values while not held are no
samples, stored NaN), on or off the table, after the step's own payment is settled; the money each reset reopens - the
rate times |B before - B after| - is logged per term and ended episode (``reset_slack``, ResetSlackLog: LadderReset/).
The rebase is settled (the user 12-02, "可以"): where it moves a finite record to a worse finite value, the quantity's
own term is charged the rate times the coupling factor times |B before - B after| on the same step, at the rate and
factor a re-earning improvement would be paid at on that step - the row now entered (the bound row, also for the
step-start quantities, whose next step starts there), its gate open, the coupling factor of the step - so walking
back to the old record refunds the charge (until 12-02 the slack was only logged and the walk back was paid again).
Every resetting quantity keeps a shadow record (``shadow``) updated on the same samples, gates, freezes and installs but
never rebased, and the term's actual payment (net of the charge) minus the shadow's is ``reset_repaid`` (log only; the
user 11-29). The lift (the user 11-30, "可以": experiment 2's height guidance,
51c00153c; the same swap as exp/fr3-liftbsf-20261130, normalised there by d4a30f14e): the best-so-far object height
error |z_obj - T| / (T - z_obj(B10)) (lift.c_rise, the rise left at B10's confirmation; "这里应该高度归一化"; T = the
robot base's height + H since 11-30) at HEIGHT_PROGRESS_TOTAL (15 per full lift from the B10 height to T, whatever the
rise; the value capped at 1, the B10 height), lower better, on the lift rows 11 .. 12 (``from_lift_row``) from the
boundary that confirms B10 (``lift_started``: lift.LiftState.active, a lift row bound - h at or beyond the final-hold
row; until 12-02 the first C, lift.LiftState.target_stored), pending until then and wherever its own gate is closed
(its first open value - at B10's confirmation boundary - becomes B unpaid: the B10 height pays nothing),
frozen while the object is not held (physical S2; B and the payment stay, so a set-down - no hand force - keeps the
record and a re-lift pays only beyond it), never reset (not at a new high, the switch or a lift row's entry; the user:
"注意最好高度刷新问题") but by its clear (the hold-break claw-back, the user 11-30: armed by a paid new best, the first
regress of HEIGHT_CLEAR_M (2.5 cm) from the record - the only trigger since 12-11, when the user removed the put-back's
"any regress" one - returns in one lump what the record paid above the value, B = the value, re-armed by fresh paid progress; never more than it paid since
B10); a restore installs it pending (a restore starts before B10's confirmation: the pool records no frame from it on).
Until 12-02 the episode's first C paid a certificate (7.5, its own term; removed with C by the user). Until 11-30
(dcd131fc3 .. 30fc4868a) a per-step level 0.05 max(0, 1 - |z - T| / dH) with a success time bonus; before that the
level 0.015 (f - b) / (1 - b); before 11-29 this same best-so-far. The table region (an arm with
``table_region``: layout T's, the region-guidance arm's rule) is a per-step level of the object's position on the table
top: TABLE_REGION_RATE / (1 + (x / a_x)^6 + (y / a_y)^6) of the object's root origin (x, y) relative to the environment origin, a_x / a_y TABLE_REGION_HALF_AXES_M, in the guidance window while the object
is supported, no record (its own term). A non-finite value pays nothing and leaves B_q; a halted episode (a drop or
overload latch) pays nothing.

The guidance window is judged at the step-start row (h before this boundary's confirmations, GATE_START_RULES): the
boundary that confirms the end row still pays. Until 12-02 the seated depth and the approach excess were frozen while
the object was off the table; only the height freezes now (while the object is not held), and the two-way approach
excess's gate closes off the table (it keeps L, its first open on-table step settles).

The finger part (arm 3, 11-27, logs/analysis/seated_depth_20261127/REF_ROW_RULES_v2.md 8.3; in place of the chains'
and the pads' mean / largest): two families (FAMILIES: the five finger chains' rope values D_f, the five distal pads'
link angles a_f), each five per-finger START-RELATIVE progresses P_f = D_f,0 - D_f and one worst-finger record
R = max_f D_f,0 - max_f (D_f,0 - P_f), higher better. D_f,0 is the family's first all-finite value of the episode (a
seed's start state, a restore's restored state, else the first such step; ``start``), unpaid: P_f = R = 0 there, so B
starts at 0. No exposure weight (layout R, the user 11-29; until then w_f = 0.1 + 0.9 x_f x_p of the reference hand's
seated exposure, seated_exposure.py, which the critic still reads).

The contact memory's coupling (the user 11-27, decided): on the layout's coupled rows (B 1-10, A 8.2-10.0) the palm and
finger quantities' payments are multiplied by BACKGROUND + (1 - BACKGROUND) q_mem at pay time (contact_memory.py); B_q
updates in full.

The critic reads the per-quantity regress behind the best (``gap``: q_t - B_q lower-better, B_q - q_t higher-better,
>= 0; 0 where B_q is pending or the gate is closed; a frozen quantity's slot shows its current value), B_q, the
set bits (one per finger family), the reference hand's seated exposures x_f, x_p and the height clear's state
(observations.BestProgressGap, CRITIC_COLUMNS; the current D* and the clearance are the ladder context's). The actor
reads nothing of it.

The frontier's first entry (the user 12-07): at the frontier (B9 -> B10, the step-start row the final hold) the finger
quantities are best-so-far records until the episode's first step there inside the final tolerance - every physics
tick of the step within the final hold's palm and pad limits (B10: palm 2 cm / 10 deg, worst pad way 2 cm / angle 25
deg; the ladder's per-tick interval maxima, ladder.LadderState.step_interval_max) -, then two-way levels from the
record at that entry on (``frontier_entered``, a per-episode latch, cleared at a reset; a restore starts it cleared):
inside and outside the tolerance alike, so a leave-and-return cycle nets 0. The palm stays a record; the lift rows
keep their rules. Nothing freezes inside the tolerance (the user 12-07 removed the freeze of the same day: the
guidance must not saturate at B10's gate, detour grasps pass its 2 cm / 25 deg). The critic reads the latch
(``frontier_entered``); "inside" itself is the final-band context's (observations).

One Warp launch per control step evaluates the exposure and every quantity, gate, payment, record reset and the table
region level of every environment (_best_progress_step; its torch reference best_progress_reference, bit for bit on the CPU and CUDA:
tests/functional_grasping/adjustontable/test_best_progress.py), plus K's patch traversal and score
(reference_guidance.ReferenceKeptScore, two launches, masked to the kept rows). No host synchronisation. Until 11-28
also the table unloading H = 1 / (1 + mean table force / weight) of a complete 50 ms window (3 per unit, from row 11
after C; removed with lift.py's load record by the user's 11-28 decision, LIFT_SUPPORT.md item 6: both paid for
leaving the table entirely).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import warp as wp
from isaaclab.managers import ManagerTermBase, RewardTermCfg

from manipulation.tensor_rows import fill_rows, row_index

from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

from ...core.kernels.warp_math import f32, reciprocal_f32
from ...core.mdp.reference_contact_warp import target_slot
from ...core.task_state.tracker import get_task_state, reference_finger_table
from .contact_memory import BACKGROUND
from .reference_depth import APPROACH_CONE_RAD, live_depth, live_depth_reference
from .seated_exposure import FINGERS, exposure_contract, seated_exposure, seated_exposure_reference
from .table_support import ON_TABLE_CLEARANCE_F32, TABLE_SUPPORT_RULE, object_on_table
from .reference_guidance import (DISTAL_NODE_COLUMNS, RECALL_LENGTH_M, KernelLaunch, ReferenceRecall,
                                 recall_contract_record)

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@dataclass(frozen=True)
class Quantity:
    """One best-so-far quantity: its name, whether lower is better, its phase rates (``rates``), its reward term, its
    gate (a GATE_RULES row rule), whether its payment takes the memory coupling, its unit and its finger family
    (FAMILIES; "" for a scalar quantity: a family's members share their start values and one set bit in the critic)."""

    name: str
    lower: bool
    rates: dict
    term: str
    gate: str
    coupled: bool
    unit: str
    family: str = ""
    # Whether a new episode-high row's record reset rebases B (the module docstring); False keeps the record: a
    # once-per-episode quantity (the loophole review 11-29).
    resets: bool = True
    # A two-way level (the user 11-29: the contact hold, B3-style) instead of a best-so-far record: B is the level L
    # paid, an open step pays rate x (value - L) of either sign and sets L = value, a closed one keeps L (no following);
    # the critic's gap column shows the unsettled value - L.
    two_way: bool = False
    # A two-way level at the frontier only (the user 12-03, "可以把手指做成双向量，手掌是配合他的就不做了"): where the step-start
    # row is the final hold (h before the boundary at B9: B10's counting intervals) the quantity settles as a two-way
    # level - uncoupled (a coupling factor that differs between the paid rise and the charged fall would let a cycle
    # earn), outside the shadow ledger -, a best-so-far record everywhere else. B9's confirmation is the last
    # best-so-far step (its settled record reset sets L), B10's the last two-way one (its record reset hands B back).
    frontier_two_way: bool = False
    # ``rates`` (the one rate table, the user 11-29): per shaping arm (ARMS; "*" every arm not named) the rates of the
    # two PHASES (ladder A, ladder B) [reward per unit]; a phase at rate 0 closes the quantity's gate there
    # (guidance_rows).
    # ``object_reach``: an object-directed reach quantity (object_reach.py; its distances evaluated only for an arm that
    # pays one).
    object_reach: bool = False
    # Frozen while the object is off the table (T5's, table_support.object_on_table): B and the payment stay, pending
    # too (the module docstring).
    frozen_off_table: bool = False
    # Open only while the live depth's record before the step is above 0 (T5's while_seated_depth; pending: closed).
    while_live_depth: bool = False


# The guidance phases of a row (the user 11-30, layout T), by the gate's row: ladder A - A0, the depth rows A1 .. A9 and
# the switch A10, before it is confirmed (12-02 .. 12-07 A0 only) - and ladder B - B0 on (phase_of_row).
PHASES = ("A_to_the_object_contact", "B_to_the_reference")


def every_arm(a: float, b: float) -> dict:
    """Quantity.rates of a quantity whose phase rates are those of every arm."""
    return {"*": (a, b)}

# The height record's payment for a full lift from the B10 height to T [reward per unit of |z_obj - T| / dH] (the user
# 11-30: "整段应该给多少，我认为15是一个不错的选择"; experiment 2's 40 / m paid a 10-30 cm lift 4-12; normalised, every lift pays 15;
# d4a30f14e of exp/fr3-liftbsf-20261130).
HEIGHT_PROGRESS_TOTAL = 15.0
# The height clear's regress from the record [m] (the hold-break claw-back, the user 11-30 with Codex round 6: 2.5 cm,
# about the row-11 window's half band; logs/analysis/two_ladder_20261130/codex6).
HEIGHT_CLEAR_M = 0.025



# The quantities, their rates and gates (the user 11-27 / 11-30; a typical full progress of each is worth about the old
# term's weight, the whole guidance of an episode about 15 % of the row payments). In this order the kernel evaluates
# them. Ladder A (the user 11-30): the palm toward the reference (arm R-noobj's guidance: "A档是不带手指的好一点，别用直线"),
# A0's pad reach, the palm, the reachability guidance below and the contact hold - no finger term (the user 12-07: as
# T5); ladder B: the finger part from B0 on (the switch A10's confirmation installs it at its current values,
# best_progress_reference; 12-02 .. 12-07 A0's), the palm and the contact hold continuing through the table phase.
# The reachability guidance: the two-way approach excess (12-02) and the two-way live depth (12-03) - until 12-02 the
# seated depth, the reachability duration and the switch hold, removed with the depth rows and the switch.
QUANTITIES = (
    # The palm toward the reference: the configured palm metric's straight error (palm_points: the wrist's distance, or
    # m6) - no finger detour mixed in (the user 11-27; 11-30: the straight one exactly as before) - and its rotation, in
    # both ladders (the user 11-30, as arm R-noobj's P0 / P1 on layout R).
    Quantity("palm_position_error", True, every_arm(37.5, 75.0), "palm_progress", "every_row", True, "m"),
    Quantity("palm_rotation_error", True, every_arm(4.0, 8.0), "palm_progress", "every_row", True, "rad"),
    # A0's pad reach (the user 11-30, "A0 的专门引导 没问题"; Codex round 4): while A0 is the step-start row, the thumb's
    # distal pad and the nearest other distal pad toward the object - each pad's palmar surface point to the object's
    # hull (object_reach.py; 0 once that pad carries the possession threshold) - 7.5 / m each of a new low, the first
    # value unpaid, never reset, closed once A0 is confirmed (or passed by a reachable start); a restore installs the
    # donor's records (tracker.pad_reach_best). 7.5 / m, not 15: at 15 / m 694 of 1407 exp2 episodes without an A0 hold
    # would have earned more than A0's own 7.5 from the approach alone (6 at 7.5 / m). The palm's and the fingertips'
    # straight-line object reach (layout R's arm R) is gone (the user 11-30: arm R-noobj's guidance did far better).
    Quantity("thumb_pad_object_distance", True, every_arm(7.5, 0.0), "object_reach_progress", "a0_row", False, "m",
             object_reach=True, resets=False),
    Quantity("other_pad_object_distance", True, every_arm(7.5, 0.0), "object_reach_progress", "a0_row", False, "m",
             object_reach=True, resets=False),
    # B3's direction-aware reference recall (2a03b80b core/mdp/reference_contact.py; the user 11-27): Q = mean_F (0.5
    # + 0.25 L_f (1 + c_f)) l / (l + D_f); l = 1 cm, F the target's distinct validated reference fingers
    # (reference_guidance.ReferenceRecall), A = 4 Q on the recall rows (B1 .. B10).
    Quantity("reference_recall_direction", False, every_arm(0.0, 8.0), "reference_recall_progress", "recall_rows",
             False, "1"),
    # The finger part in ladder B (REF_ROW_RULES_v2.md 8.3): per finger f the START-RELATIVE progress P_f = D_f,0 - D_f
    # of the finger chain's rope value D_f (hand_rope.py: v3, the sum over its points), D_f,0 its value at A10's confirmation
    # (latched unpaid there; a restore's restored state), at 2.4 / m per finger and the worst-finger record R = max_f
    # D_f,0 - max_f (D_f,0 - P_f) at 24 / m; the five distal pads' link angles the same way at 0.48 / rad per finger and
    # 2.4 / rad; the 22 hand joints' error (RMS and largest) at 0.1. On the finger rows (B0 .. B10, the lift rows).
    # At the frontier (B9 -> B10) every finger quantity is a two-way level (frontier_two_way; the palm stays a record).
    *(Quantity(f"chain_progress_{finger}", False, every_arm(0.0, 4.8), "finger_progress", "finger_rows", True,
               "m", family="chain", frontier_two_way=True) for finger in FINGERS),
    Quantity("chain_progress_worst", False, every_arm(0.0, 48.0), "finger_progress", "finger_rows", True, "m",
             family="chain", frontier_two_way=True),
    *(Quantity(f"pad_angle_progress_{finger}", False, every_arm(0.0, 0.96), "finger_progress", "finger_rows",
               True, "rad", family="pad_angle", frontier_two_way=True) for finger in FINGERS),
    Quantity("pad_angle_progress_worst", False, every_arm(0.0, 4.8), "finger_progress", "finger_rows", True,
             "rad", family="pad_angle", frontier_two_way=True),
    Quantity("joint_error_rms", True, every_arm(0.0, 0.2), "finger_progress", "finger_rows", True, "rad",
             frontier_two_way=True),
    Quantity("joint_error_max", True, every_arm(0.0, 0.2), "finger_progress", "finger_rows", True, "rad",
             frontier_two_way=True),
    # The reference hand's live depth below the table top (the user 12-03: "既然有倒扣那我们完全可以用实际侵入深度了"): D =
    # max(0, -h) (reference_depth.live_depth; h the reference hand's lowest point above the table top at the object's
    # current pose, the node launch's per-tick term). T5's seated depth semantics (the user 12-07): a best-so-far record
    # at 80 / m in the guidance window at the step-start row, frozen off the table, never reset; uncoupled; every target;
    # a separate term from the approach excess. 12-03 .. 12-07 a two-way level open off the table.
    Quantity("live_depth", True, every_arm(80.0, 160.0), "depth_progress", "guidance_window", False, "m",
             frozen_off_table=True, resets=False),
    # The reference hand's approach beyond 100 deg (the user 12-07, T5's cone; 12-02 .. 12-07 90 deg; the user 12-02, "改成引导到90度…把它变成类似接触保持的一个量…不管深度了就只管
    # 接近角朝向"): e = max(0, theta - APPROACH_CONE_RAD), theta the reference hand's approach direction (FR3 link8 +z)
    # from straight down on the object's live orientation (reference_depth.py, its own 100 deg constant). T5's semantics
    # again (the user 12-07, "接近角也和T5nt对齐"): a best-so-far record at 20 / rad in the guidance window at the
    # step-start row, frozen off the table, rebased at every new high, open only while the live depth's record before
    # the step is above 0 (T5's seated depth's); uncoupled; every target. 12-02 .. 12-07 a two-way level closed off the
    # table, without the depth condition.
    Quantity("approach_excess", True, every_arm(20.0, 40.0), "approach_progress", "guidance_window", False, "rad",
             frozen_off_table=True, while_live_depth=True),
    # The contact hold: Phi = G_A times the contact memory's value (q ? 1 - its 1 s grace included - : the S2 run's
    # share of 0.2 s; 0 once the grace expired), a two-way level at 4 (the user 11-29, B3-style) through the on-table
    # phase: the guidance window, judged at the step-start row; no record reset. While A0 is the step-start row its value
    # is A0's own run instead (the user 11-30 with Codex round 4): G_A times A0's count / 12 (the thumb pad and another
    # pad held; a break clears it), 1 at the boundary that confirms A0; B0 and later keep the contact memory.
    Quantity("contact_hold", False, every_arm(4.0, 8.0), "contact_hold_progress", "guidance_window", False, "1",
             resets=False, two_way=True),
    # The object centre's height error |z_obj - T| / dH (two-sided; lift.py's target T, the true centre height, over
    # the rise dH = T - z_obj(B10) left at B10's confirmation; d4a30f14e) at HEIGHT_PROGRESS_TOTAL on the lift rows
    # (phase B) from B10's confirmation, frozen while not held, never reset (experiment 2's height guidance, 51c00153c,
    # normalised; the module docstring). Its value is capped at 1 - the B10 height -, so nothing below it counts; its clear (the user
    # 11-30, the hold-break claw-back: "你举高之后突然退步也只在那一步扣分回来"): armed by a paid new best, at the first regress of
    # HEIGHT_CLEAR_M (in metres: (v - B) dH) from the record (the only trigger since 12-11) - one lump of the rate x (v -
    # B) (all the record paid
    # above the value, never more than it paid since B10), B = v, disarmed until fresh paid progress; also unheld or
    # unsupported, never on a failure step.
    Quantity("object_height_error", True, every_arm(0.0, HEIGHT_PROGRESS_TOTAL), "height_progress", "from_lift_row",
             False, "1", resets=False),
    # K's side-aware patch score h in [0, 1] at rows 11 / 12 (reference_guidance.ReferenceKeptScore), worth at most 4.
    Quantity("reference_kept", False, every_arm(4.0, 4.0), "kept_progress", "kept_rows", False, "1"),
)
QUANTITY_NAMES = tuple(q.name for q in QUANTITIES)
# The table region level (the user 11-30; logs/analysis/workspace_region_20261130: CLAUDE_ANALYSIS.md, the Codex rounds),
# its own term: TABLE_REGION_RATE Q per control step, Q = 1 / (1 + (x / a_x)^6 + (y / a_y)^6) of the object's root origin
# (x, y) relative to the environment origin (the start region's centre: the FR3's reach over the table peaks at x
# -0.10 .. -0.05 m and falls with x; the support and out-of-bounds rules' point), (a_x, a_y) TABLE_REGION_HALF_AXES_M.
# Q >= 0.95 over |x| <= 11.9 cm, |y| <= 17.8 cm (every native start: x +-10, y +-15 cm), Q = 0.5 at x +-19.5 cm (5.5 cm
# from the near edge, 10.5 cm from the far edge, where the reach is lowest) and y +-29 cm (6 cm from the sides); the
# steepest pull (~7.5 / m) 4 - 9 cm inside the near edge, where the R5 policy's falls start (the centre within 8 cm of an
# edge, the hull overhanging). In the guidance window (the step-start row; rows 0 .. 10.0), supported, running, no
# failure; not in the lift rows: row 12's last installment (8.33) costs 0.0167 per step of delay, which the lift level
# (0.015) and this level together would exceed. No record, no baseline.
TABLE_REGION_RATE = 0.015
TABLE_REGION_HALF_AXES_M = (0.195, 0.29)
TABLE_REGION_TERM = "table_region_level"
# The reward terms (AdjustOnTableRewardsCfg), each the sum of its quantities' payments (the region level its own; until
# 12-02 also the lift certificate's, 7.5 once at the first C, removed with C by the user).
TERMS = tuple(dict.fromkeys(q.term for q in QUANTITIES)) + (TABLE_REGION_TERM,)
HEIGHT_QUANTITY = QUANTITY_NAMES.index("object_height_error")
_HOLD_QUANTITY = QUANTITY_NAMES.index("contact_hold")
APPROACH_QUANTITY = QUANTITY_NAMES.index("approach_excess")
DEPTH_QUANTITY = QUANTITY_NAMES.index("live_depth")
_DIRECTION_QUANTITY = QUANTITY_NAMES.index("reference_recall_direction")
_KEPT_QUANTITY = QUANTITY_NAMES.index("reference_kept")
THUMB_PAD_QUANTITY = QUANTITY_NAMES.index("thumb_pad_object_distance")
OTHER_PAD_QUANTITY = QUANTITY_NAMES.index("other_pad_object_distance")
# The finger families (arm 3): per family five per-finger quantities, then its worst-finger record, contiguous in
# QUANTITIES (chains at CHAIN_QUANTITY, the pads' angles at PAD_QUANTITY); their start values (N, 2 x 5).
FAMILIES = ("chain", "pad_angle")
CHAIN_QUANTITY = QUANTITY_NAMES.index("chain_progress_thumb")
PAD_QUANTITY = QUANTITY_NAMES.index("pad_angle_progress_thumb")
if (any([q.name for q in QUANTITIES if q.family == family] != list(QUANTITY_NAMES[first:first + 6])
        for family, first in zip(FAMILIES, (CHAIN_QUANTITY, PAD_QUANTITY)))
        or {q.family for q in QUANTITIES} != {"", *FAMILIES}):
    raise RuntimeError("Each finger family is five per-finger quantities and its worst record, contiguous.")
# The critic's columns (observations.BestProgressGap): per quantity its gap, then per quantity B (0 pending), then the
# set bit of each scalar quantity and one per family (its members are set together), then the six exposures x_f, x_p,
# then the height clear's three columns (until 11-29 also the finger mask's five reference-finger bits; until 12-02 also
# the reachability level's origin).
SCALAR_QUANTITIES = tuple(q.name for q in QUANTITIES if not q.family)
CRITIC_COLUMNS = (tuple(f"gap_{name}" for name in QUANTITY_NAMES) + tuple(f"best_{name}" for name in QUANTITY_NAMES)
                  + tuple(f"set_{name}" for name in SCALAR_QUANTITIES)
                  + tuple(f"set_{family}_family" for family in FAMILIES)
                  + tuple(f"exposure_{finger}" for finger in FINGERS) + ("exposure_palm",)
                  + ("claw_origin_object_height_error", "claw_armed_object_height_error",
                     "claw_funded_object_height_error")
                  + ("frontier_entered",))
EXPOSURE_COLUMN = CRITIC_COLUMNS.index("exposure_thumb")
# The height clear's state (the hold-break claw-back, f1b9b3e87 of exp/fr3-liftbsf-20261130): the height's origin (0
# pending), its armed bit and its funded level (the paid part of its level, Codex round 2 on f1b9b3e87) - what the reward
# pays above and what a regress is charged, which B and the gap alone do not tell.
CLAW_COLUMN = CRITIC_COLUMNS.index("claw_origin_object_height_error")
# The frontier's latch (the user 12-07): the episode entered the final tolerance at the frontier (the finger quantities
# two-way from then on). "Inside" itself has no column: the final-band context shows the latest tick's.
ENTERED_COLUMN = CRITIC_COLUMNS.index("frontier_entered")
# The gates' row rules (the one place; the user 11-27, "clean row 0"): every_row; recall_rows the layout's recall rows
# (8.2 .. 10.0; the direction-aware recall); finger_rows the arm's finger rows (ARMS); guidance_window the layout's
# guidance window, row 0 through its guidance_window_end_row (ladder.py: the final-hold row, the whole table phase, the
# user 11-28); kept_rows the layout's kept flag (11 ... 12); from_lift_row the lift rows 11 ... 11.8 and 12 (the
# height error, which also needs the stored T: experiment 2's rule); a0_row the contact row A0 (the pad reach, judged
# at the step-start row: the boundary confirming A0 still pays). The phase rates close a gate further (guidance_rows).
GATE_RULES = ("every_row", "recall_rows", "finger_rows", "guidance_window", "kept_rows", "from_lift_row", "a0_row")
# The rules judged at the step-start row (h before the boundary's confirmations; the user 11-27: the window's end
# includes its confirming boundary, h_before < the end row).
GATE_START_RULES = ("guidance_window", "a0_row")
# The arms (env.actions.task_state.shaping_arm): the ladder layout each needs, its finger rows ("layout_node_rows": the
# layout's node flag), whether the coupled quantities' payments take the contact-memory coupling on the layout's coupled
# rows (decided) and whether the object-directed reach pays.
# Layout T's arm (the user 11-30, "以后在区域引导基础上"): "T" the two ladders' guidance on the region-guidance arm's
# rules (aot_fr3_R8_A_noobj's arm R-noobj on 30fc4868a) - "support_rule": True (every hold, window and guidance step
# waits on table_support.object_supported: resting on the table top or held by the hand), "table_region": the table
# region level over the guidance window (A0 .. B10), "fall_clawback": False (rewards.FallClawback pays nothing and the
# critic's balance column reads 0; the endings keep their own prices). Until 11-30 layout R's arms R, R-noobj and B
# (their frozen trees).
ARMS = {
    "T": {"layout": "T", "finger_rows": "layout_node_rows", "coupled_payment": True, "support_rule": True,
          "fall_clawback": False, "table_region": True},
}
SHAPING_ARMS = tuple(ARMS)


def rates_of(quantity: Quantity, shaping_arm: str) -> tuple[float, float]:
    """The quantity's rates of the two PHASES for ``shaping_arm`` (its own entry, else the every-arm one)."""
    return quantity.rates[shaping_arm] if shaping_arm in quantity.rates else quantity.rates["*"]


def phase_of_row(k: int, layout) -> int:
    """The guidance phase (PHASES index) of row id ``k`` (1-based) of ``layout``: 0 through the switch A10 (ladder A),
    1 from B0 on (ladder B; the user 12-07, as T5; 12-02 .. 12-07 ladder A was A0 alone)."""
    return 0 if k <= layout.reach_row else 1


def pays_object_reach(shaping_arm: str) -> bool:
    """Whether the arm pays any object-directed reach (its distances are evaluated only then)."""
    return any(max(rates_of(q, shaping_arm)) > 0.0 for q in QUANTITIES if q.object_reach)


for _q in QUANTITIES:
    if not (set(_q.rates) <= {"*", *SHAPING_ARMS} and ("*" in _q.rates or set(SHAPING_ARMS) <= set(_q.rates))
            and all(len(phase) == len(PHASES) and min(phase) >= 0.0 for phase in _q.rates.values())):
        raise RuntimeError(f"The rates of {_q.name} must give every arm one non-negative rate per phase {PHASES}.")
del _q
_FINGERS = wp.constant(len(DISTAL_NODE_COLUMNS))
_Q = wp.constant(len(QUANTITIES))
_T = wp.constant(len(TERMS))
_DIRECTION = wp.constant(_DIRECTION_QUANTITY)
_PALM = wp.constant(QUANTITY_NAMES.index("palm_position_error"))
_ROTATION = wp.constant(QUANTITY_NAMES.index("palm_rotation_error"))
_CHAIN = wp.constant(CHAIN_QUANTITY)
_PAD = wp.constant(PAD_QUANTITY)
_SET = wp.constant(2 * len(QUANTITIES) + len(SCALAR_QUANTITIES))
_EXPOSURE = wp.constant(EXPOSURE_COLUMN)
_CLAW = wp.constant(CLAW_COLUMN)
_ENTERED = wp.constant(ENTERED_COLUMN)
_JOINT_RMS = wp.constant(QUANTITY_NAMES.index("joint_error_rms"))
_JOINT_MAX = wp.constant(QUANTITY_NAMES.index("joint_error_max"))
_KEPT = wp.constant(_KEPT_QUANTITY)
_HOLD = wp.constant(_HOLD_QUANTITY)
_APPROACH = wp.constant(APPROACH_QUANTITY)
_DEPTH = wp.constant(DEPTH_QUANTITY)
_THUMB_PAD = wp.constant(THUMB_PAD_QUANTITY)
_OTHER_PAD = wp.constant(OTHER_PAD_QUANTITY)
_HEIGHT = wp.constant(HEIGHT_QUANTITY)
_REGION = wp.constant(TERMS.index(TABLE_REGION_TERM))
_vecq = wp.types.vector(length=len(QUANTITIES), dtype=wp.float32)
_vect = wp.types.vector(length=len(TERMS), dtype=wp.float32)
_vec5 = wp.types.vector(length=5, dtype=wp.float32)


@wp.kernel
def _best_progress_step(
    install: int, include: wp.array(dtype=wp.bool), level: wp.array(dtype=wp.int64),
    confirmed: wp.array(dtype=wp.int64), delta_h: wp.array(dtype=wp.int64),
    row_gates: wp.array2d(dtype=wp.bool), coupled_rows: wp.array(dtype=wp.bool),
    drop: wp.array(dtype=wp.bool), severe: wp.array(dtype=wp.bool), excessive: wp.array(dtype=wp.bool),
    failed: wp.array(dtype=wp.bool), valid: wp.array(dtype=wp.bool), palm_position: wp.array(dtype=float),
    palm_rotation: wp.array(dtype=float),
    goals: wp.array(dtype=wp.int64), target_ids: wp.array(dtype=wp.int64), covered: wp.array(dtype=wp.bool),
    recall_active: wp.array(dtype=int), recall_distance: wp.array2d(dtype=float),
    recall_normal_distance: wp.array2d(dtype=float), row_fingers: wp.array2d(dtype=int),
    row_valid: wp.array2d(dtype=wp.bool), signature: wp.array2d(dtype=wp.bool),
    direction_score: wp.array2d(dtype=float), direction_valid: wp.array2d(dtype=wp.bool), recall_length: float,
    node_angle: wp.array2d(dtype=float),
    distal: wp.array(dtype=int), chain_value: wp.array2d(dtype=float), start: wp.array2d(dtype=float),
    joint_rms: wp.array(dtype=float), joint_max: wp.array(dtype=float), clearance: wp.array(dtype=float),
    on_table_limit: float, approach_angle: wp.array(dtype=float), cone: float,
    reference_height: wp.array(dtype=float), height_target: wp.array(dtype=float), rise: wp.array(dtype=float),
    object_pose: wp.array2d(dtype=float),
    origins: wp.array2d(dtype=float),
    table_height: float, exposure_targets: wp.array(dtype=wp.int64), reference_palm_position: wp.array(dtype=wp.vec3),
    reference_palm_quaternion: wp.array(dtype=wp.quat), exposure_palm: wp.array(dtype=wp.vec3),
    exposure_palm_weights: wp.array(dtype=int), exposure_fingers: wp.array(dtype=wp.vec3),
    exposure_finger_weights: wp.array(dtype=int), slot_grasp: wp.array(dtype=int), per_finger: int,
    object_distance: wp.array2d(dtype=float), lift_started: wp.array(dtype=wp.bool), held: wp.array(dtype=wp.bool),
    qualified: wp.array(dtype=wp.bool), s2_run: wp.array(dtype=wp.int64),
    inverse_hold_ticks: float, pad_best: wp.array2d(dtype=float),
    height_armed: wp.array(dtype=wp.bool), height_clear: float, height_origin: wp.array(dtype=float),
    height_funded: wp.array(dtype=float), a0_run: wp.array(dtype=wp.int64), a0_row: int, a0_hold: wp.int64, inverse_a0_hold: float,
    table_force: wp.array(dtype=float), body_mass: wp.array2d(dtype=float),
    gravity: float, press_allowance: float, kept_value: wp.array(dtype=float),
    kept_active: wp.array(dtype=int), rates: wp.array2d(dtype=float), lower: wp.array(dtype=wp.bool),
    terms: wp.array(dtype=int), coupled_q: wp.array(dtype=wp.bool), frozen_q: wp.array(dtype=wp.bool),
    while_depth_q: wp.array(dtype=wp.bool),
    resets_q: wp.array(dtype=wp.bool), two_way_q: wp.array(dtype=wp.bool), frontier_q: wp.array(dtype=wp.bool),
    frontier_row: int, frontier_entered: wp.array(dtype=wp.bool), interval_max: wp.array2d(dtype=float),
    final_position: float, final_rotation: float, final_way: float, final_angle: float, start_q: wp.array(dtype=wp.bool),
    family_q: wp.array(dtype=int),
    switch_row: int, switch_q: wp.array(dtype=wp.bool),
    supported: wp.array(dtype=wp.bool), new_high: wp.array(dtype=wp.bool),
    row_hold: wp.array(dtype=wp.int64),
    history: wp.array3d(dtype=float), history_count: wp.array(dtype=wp.int64),
    region_rows: wp.array(dtype=wp.bool), support_rows: wp.array(dtype=wp.bool), region_rate: float,
    inverse_region_x: float, inverse_region_y: float,
    set_column: wp.array(dtype=int), background: float, inverse_dt: float, best: wp.array2d(dtype=float),
    gap: wp.array2d(dtype=float),
    rate: wp.array2d(dtype=float), episode: wp.array2d(dtype=float), slack: wp.array2d(dtype=float),
    shadow: wp.array2d(dtype=float), repaid: wp.array2d(dtype=float), critic: wp.array2d(dtype=float)):
    """best_progress_reference per environment (its docstring)."""
    n = wp.tid()
    if install != 0:
        if not include[n]:
            return
    row = int(level[n]) - 1
    # The step-start row (h before this boundary's confirmations; an install: the start row) of the start_q gates.
    start_row = row
    # The switch to ladder B (best_progress_reference): this boundary confirmed A0 from below it, no failure.
    switching = bool(False)
    if install == 0:
        start_row = wp.min(int(confirmed[n] - delta_h[n]), row_gates.shape[0] - 1)
        switching = (int(confirmed[n] - delta_h[n]) < switch_row and int(confirmed[n]) >= switch_row
                     and (not failed[n]))
    # Inside the final tolerance: every tick of the step within the final hold's palm and pad limits (a NaN maximum is
    # not); the frontier's latch at its first inside step.
    inside = bool(False)
    if install == 0:
        inside = (interval_max[n, 0] <= final_position and interval_max[n, 1] <= final_rotation
                  and interval_max[n, 2] <= final_way and interval_max[n, 3] <= final_angle)
    entered_now = frontier_entered[n]
    if inside and start_row == frontier_row:
        entered_now = True
    # The table support (the off-table freeze) and the approach excess's condition: the live depth's record before this
    # step above 0 (pending: closed; the shadow gate on its own record, which for the never-reset depth is B).
    on_table = object_on_table(clearance[n], on_table_limit)
    deep_before = best[n, _DEPTH] > 0.0
    shadow_deep_before = shadow[n, _DEPTH] > 0.0
    nan = float(wp.nan)
    values = _vecq()
    # B3's direction-aware recall (reference_guidance.ReferenceRecall's rows, evaluated this step where recall_active):
    # per distinct validated reference finger the smallest D over its rows, then Q in finger order; NaN without rows, a
    # non-finite row (either distance) of a present finger, or an uncovered target; 0 below two fingers.
    direction = nan
    slot = target_slot(target_ids, goals[n])
    if slot >= 0 and recall_active[n] != 0:
        if covered[slot]:
            n_min = _vec5(float(wp.inf), float(wp.inf), float(wp.inf), float(wp.inf), float(wp.inf))
            present = _vec5()
            bad = bool(False)
            for j in range(row_valid.shape[1]):
                if row_valid[slot, j]:
                    f = row_fingers[slot, j]
                    if f >= 0 and f < 5:
                        present[f] = 1.0
                        d = recall_distance[n, j]
                        e = recall_normal_distance[n, j]
                        if wp.isnan(d) or wp.isnan(e):
                            bad = True
                        else:
                            n_min[f] = wp.min(n_min[f], e)
            count = int(0)
            direction_total = float(0.0)
            for f in range(5):
                if present[f] > 0.0:
                    count = count + 1
                    agreement = float(0.0)
                    if signature[n, f] and direction_valid[n, f] and wp.isfinite(direction_score[n, f]):
                        agreement = (1.0 + direction_score[n, f]) / 2.0
                    direction_total = direction_total + (0.5 + 0.5 * agreement) * (
                        recall_length / (recall_length + n_min[f]))
            if not bad:
                direction = float(0.0)
                if count >= 2:
                    direction = direction_total / float(count)
    # The seated exposure of the reference hand (seated_exposure.py; x_thumb .. x_pinky, x_p; once per control step,
    # at an install the start state's), then the two finger families - the chains D_f and the distal pads' angles a_f:
    # their start values (an install: the state's where the family is finite and running; a step: latched where still
    # pending and the family is finite and running), per finger P_f = start_f - current_f (no exposure weight, layout
    # R), and the worst-finger record max_f start_f - max_f (start_f - P_f); NaN without a start, with a non-finite
    # member, or halted.
    running = not (drop[n] or severe[n] or excessive[n])
    op = wp.vec3(object_pose[n, 0], object_pose[n, 1], object_pose[n, 2])
    oq = wp.quat(object_pose[n, 3], object_pose[n, 4], object_pose[n, 5], object_pose[n, 6])
    exposure = seated_exposure(target_slot(exposure_targets, goals[n]), op, oq, origins[n, 2] + table_height,
                               clearance[n], reference_palm_position, reference_palm_quaternion, exposure_palm,
                               exposure_palm_weights, exposure_fingers, exposure_finger_weights, slot_grasp,
                               per_finger)
    for family in range(2):
        first = _CHAIN
        if family == 1:
            first = _PAD
        column = family * 5
        current = _vec5()
        ok = running
        for f in range(5):
            value = chain_value[n, f]
            if family == 1:
                value = node_angle[n, distal[f]]
            current[f] = value
            if not wp.isfinite(value):
                ok = False
        if install != 0 or switching:
            for f in range(5):
                latched = nan
                if ok:
                    latched = current[f]
                start[n, column + f] = latched
        elif ok and wp.isnan(start[n, column]):
            for f in range(5):
                start[n, column + f] = current[f]
        defined = ok and wp.isfinite(start[n, column])
        worst_start = float(0.0)
        worst_left = float(0.0)
        for f in range(5):
            progress_f = nan
            if defined:
                origin = start[n, column + f]
                progress_f = origin - current[f]
                left = origin - progress_f
                if f == 0:
                    worst_start = origin
                    worst_left = left
                else:
                    worst_start = wp.max(worst_start, origin)
                    worst_left = wp.max(worst_left, left)
            values[first + f] = progress_f
        record = nan
        if defined:
            record = worst_start - worst_left
        values[first + 5] = record
    # The contact hold: G_A (the object pressed at most its weight + the margin) times the memory's value - while A0 is
    # the step-start row A0's own run (the ladder's count before the confirmation's restart) over its hold instead; NaN
    # for a non-finite force or weight (a fault is no value).
    hold = float(0.0)
    allowed = body_mass[n, 0] * gravity + press_allowance
    if not (wp.isfinite(table_force[n]) and wp.isfinite(allowed)):
        hold = nan
    elif table_force[n] <= allowed:
        hold = float(1.0)
        if start_row == a0_row:
            hold = float(wp.min(a0_run[n], a0_hold)) * inverse_a0_hold
        elif not qualified[n]:
            hold = float(s2_run[n]) * inverse_hold_ticks
    # The palm and joint errors only of a valid state (the target metrics' validity).
    metric = nan
    if valid[n]:
        metric = float(0.0)
    values[_PALM] = palm_position[n] + metric
    values[_ROTATION] = palm_rotation[n] + metric
    values[_DIRECTION] = direction
    values[_JOINT_RMS] = joint_rms[n] + metric
    values[_JOINT_MAX] = joint_max[n] + metric
    values[_HOLD] = hold
    # The approach excess: only the part beyond the cone (NaN for an unknown angle).
    excess = nan
    if wp.isfinite(approach_angle[n]):
        excess = wp.max(approach_angle[n] - cone, 0.0)
    values[_APPROACH] = excess
    # The live depth D = max(0, -h) of the node launch's h (NaN for a non-finite h).
    values[_DEPTH] = live_depth(reference_height[n])
    values[_KEPT] = kept_value[n]
    # The height error over the episode's rise dH (NaN for dH <= 0 or non-finite: no payment), not above its origin -
    # the value its record registered at, the B10 value (36d195caf: the paid level above the origin, u = max(0, origin -
    # v); nothing below the B10 height counts, a fall below it and the climb back pay nothing).
    # Codex round 7, #4: a non-finite error is NaN (never capped into a finite value) and an install registers the
    # uncapped value (its own origin).
    height_error = nan
    if wp.isfinite(rise[n]) and rise[n] > 0.0:
        raw_error = wp.abs(height_target[n] - object_pose[n, 2]) / rise[n]
        if wp.isfinite(raw_error):
            height_error = raw_error
            if install == 0 and wp.isfinite(height_origin[n]) and raw_error > height_origin[n]:
                height_error = height_origin[n]
    values[_HEIGHT] = height_error
    # A0's pad reach (object_reach.py): the thumb pad's hull distance and the nearest other pad's (NaN-propagating); an
    # install takes the stored records where known (tracker.pad_reach_best: a restore's donor's, -1 pending).
    thumb_pad = object_distance[n, 0]
    other_pad = object_distance[n, 1]
    for f in range(2, 5):
        pad = object_distance[n, f]
        if wp.isnan(other_pad) or wp.isnan(pad):
            other_pad = nan
        else:
            other_pad = wp.min(other_pad, pad)
    if install != 0:
        if pad_best[n, 0] >= 0.0:
            thumb_pad = pad_best[n, 0]
        if pad_best[n, 1] >= 0.0:
            other_pad = pad_best[n, 1]
    values[_THUMB_PAD] = thumb_pad
    values[_OTHER_PAD] = other_pad
    # The record reset of a new episode high (layout R, the user 11-29): every B to its best of the confirmed row's hold
    # window (the last row_hold intervals' values, this one included), unpaid; the values' ring buffer.
    slots = history.shape[1]
    slot = int(history_count[n] % wp.int64(slots))
    reset = install == 0 and new_high[n]
    window = int(0)
    if reset:
        window = int(wp.min(wp.min(row_hold[wp.max(int(confirmed[n]) - 1, 0)], history_count[n] + wp.int64(1)),
                            wp.int64(slots)))
    factor = float(1.0)
    if coupled_rows[row] and not qualified[n]:
        factor = background
    if install == 0 and failed[n]:
        factor = float(0.0)
    sums = _vect()
    slacks = _vect()
    repaids = _vect()
    # The height clear's arming (a paid new best since B10; the hold-break claw-back).
    armed = height_armed[n] and install == 0
    # The height's funded level F (Codex round 2 on f1b9b3e87): the paid part of its level u = origin - B since the
    # last clear - a paid new best adds its progress, an unpaid advance of B (held but unsupported, a failure step)
    # leaves it; 0 at an install (nothing paid in this episode).
    funded = height_funded[n]
    if install != 0:
        funded = float(0.0)
    chain_set = float(1.0)
    pad_set = float(1.0)
    for q in range(_Q):
        # The gate and the phase rate of the bound row, of the step-start row for the start_q quantities.
        rate_row = row
        if start_q[q]:
            rate_row = start_row
        is_open = row_gates[rate_row, q]
        # Two-way: the quantity's own flag, or a frontier quantity where the step-start row is the final hold once the
        # episode entered the final tolerance there (records until then).
        tw = two_way_q[q] or (install == 0 and frontier_q[q] and start_row == frontier_row and entered_now)
        if q == _KEPT:
            is_open = is_open and kept_active[n] != 0
        elif q == _HEIGHT:
            is_open = is_open and lift_started[n]
        # The shadow record's gate: the same, with its own live-depth record.
        shadow_open = is_open
        if while_depth_q[q]:
            is_open = is_open and deep_before
            shadow_open = shadow_open and shadow_deep_before
        # K's and the height's values are defined where their own gates are open (whatever the support).
        defined = is_open
        # No guidance while the object is unsupported (layout R; ladder.step_supported) - in the table phase only (the
        # quantity's gate row before the lift rows; the user 11-30: "两组都去掉以后统统去掉！").
        if install == 0 and (not supported[n]) and support_rows[rate_row]:
            is_open = False
            shadow_open = False
        # The lift-row guidance pays only while the object is held (physical S2; the user 11-30: "可以") - closed, B
        # follows unpaid; the height is frozen while not held instead (its own rule).
        if install == 0 and (not support_rows[rate_row]) and (not held[n]) and q != _HEIGHT:
            is_open = False
            shadow_open = False
        v = values[q]
        if not running:
            v = nan
        # Off the table a frozen quantity's B and payment stay (pending too); the height's while the object is not held.
        frozen = (frozen_q[q] and not on_table) or (q == _HEIGHT and not held[n])
        # The ring's sample, NaN where it is ineligible (a frozen quantity).
        if install == 0:
            sample = v
            if frozen:
                sample = nan
            history[n, slot, q] = sample
        b = best[n, q]
        g = float(0.0)
        pay = float(0.0)
        gain = float(0.0)
        # K is pending where its own gate is closed; the height until B10's confirmation, never again after it
        # (whatever closes its gate, its record follows its best unpaid: it is set once per episode); every other
        # quantity, and K closed by the support alone, follows its best unpaid.
        tracked = q != _KEPT or defined
        if q == _HEIGHT:
            tracked = lift_started[n]
        # The height's clear (the hold-break claw-back): armed, the lift started, a regress of height_clear from the record -
        # before the freezes (unheld or unsupported too); none at all on a failure step (Codex round 3 on d070e7bcd, #2).
        clear = (q == _HEIGHT and install == 0 and armed and lift_started[n] and (not failed[n]) and wp.isfinite(v)
                 and wp.isfinite(b) and (v - b) * rise[n] >= height_clear)
        if install != 0:
            b = nan
            if (is_open or tracked) and wp.isfinite(v):
                b = v
        elif clear:
            # One lump: the funded part above the value's level u(v) = origin - v; B = v, disarmed, F not above u(v).
            u_now = height_origin[n] - v
            if not wp.isfinite(u_now):
                u_now = float(0.0)
            pay = -(rates[rate_row, q] * wp.max(funded - u_now, 0.0))
            funded = wp.min(funded, u_now)
            b = v
            armed = False
        elif frozen:
            g = float(0.0)
        elif not is_open:
            # A closed two-way level keeps L (no following): its first open step settles.
            if not tw:
                if not tracked:
                    b = nan
                elif wp.isfinite(v):
                    if wp.isnan(b):
                        b = v
                    elif lower[q]:
                        b = wp.min(b, v)
                    else:
                        b = wp.max(b, v)
        elif wp.isfinite(v):
            if wp.isnan(b):
                b = v
            else:
                progress = v - b
                if lower[q]:
                    progress = b - v
                if tw:
                    pay = rates[rate_row, q] * progress
                    b = v
                elif progress > 0.0:
                    pay = rates[rate_row, q] * progress
                    b = v
                    gain = progress
                elif progress < 0.0:
                    g = -progress
                if coupled_q[q] and not tw:
                    pay = pay * factor
                # A failure step pays nothing, coupled payments included (81d5d2346 of the sibling line).
                if install == 0 and failed[n]:
                    pay = float(0.0)
        # The record reset of a new episode high (layout R, the user 11-29; settled since 12-02): B to its best of the
        # row's hold window, after the step's own payment; the slack it opens logged at the gate row's rate, and where
        # it moves a finite record to a worse finite value the charge a re-earning improvement would be paid back at on
        # this step - the row now entered (its rate, its gate open), the step's coupling factor; none on a failure step
        # (the failure step pays nothing, and the episode ends there: no walk back to refund).
        if reset and resets_q[q] and not (switching and switch_q[q]):
            reset_best = nan
            for j in range(window):
                x = history[n, (slot - j + slots) % slots, q]
                if wp.isfinite(x):
                    if wp.isnan(reset_best):
                        reset_best = x
                    elif lower[q]:
                        reset_best = wp.min(reset_best, x)
                    else:
                        reset_best = wp.max(reset_best, x)
            rebased = nan
            if is_open or tracked:
                rebased = reset_best
            if wp.isfinite(b) and wp.isfinite(rebased):
                tq = terms[q]
                slacks[tq] = slacks[tq] + rates[rate_row, q] * wp.abs(b - rebased)
                worse = rebased < b
                if lower[q]:
                    worse = rebased > b
                if worse and row_gates[row, q] and (q != _KEPT or kept_active[n] != 0) and not (install == 0 and failed[n]):
                    charge = rates[row, q] * wp.abs(b - rebased)
                    if coupled_q[q]:
                        charge = charge * factor
                    pay = pay - charge
            b = rebased
            g = float(0.0)
        # A paid new best of the height arms its clear.
        if q == _HEIGHT and pay > 0.0:
            armed = True
            funded = funded + gain
        # The switch A10's confirmation installs ladder B's quantities at their current values, unpaid (no rebase; the shadow the
        # same).
        installed = switching and switch_q[q]
        if installed:
            b = nan
            if wp.isfinite(v):
                b = v
            g = float(0.0)
            pay = float(0.0)
        # The shadow record of a resetting quantity (log only): the same update, never rebased; the payment minus the
        # shadow's is the reset-dependent payment.
        if resets_q[q] and not installed and not tw:
            sb = shadow[n, q]
            shadow_pay = float(0.0)
            if install != 0:
                sb = b
            elif not frozen:
                if not shadow_open:
                    if not tracked:
                        sb = nan
                    elif wp.isfinite(v):
                        if wp.isnan(sb):
                            sb = v
                        elif lower[q]:
                            sb = wp.min(sb, v)
                        else:
                            sb = wp.max(sb, v)
                elif wp.isfinite(v):
                    if wp.isnan(sb):
                        sb = v
                    else:
                        shadow_progress = v - sb
                        if lower[q]:
                            shadow_progress = sb - v
                        if shadow_progress > 0.0:
                            shadow_pay = rates[rate_row, q] * shadow_progress
                            sb = v
                        if coupled_q[q]:
                            shadow_pay = shadow_pay * factor
                        if failed[n]:
                            shadow_pay = float(0.0)
            shadow[n, q] = sb
            tq = terms[q]
            repaids[tq] = repaids[tq] + (pay - shadow_pay)
        # A two-way level's gap: its unsettled value - L (0 once settled; either sign).
        if tw and install == 0:
            g = float(0.0)
            if wp.isfinite(v) and wp.isfinite(b):
                g = v - b
                if lower[q]:
                    g = b - v
        best[n, q] = b
        gap[n, q] = g
        # A quantity that never resets is its own shadow (an installed one too).
        if (not resets_q[q]) or installed or tw:
            shadow[n, q] = b
        # The critic's columns per quantity: the gap (a frozen quantity's current value; 0 where not finite), B
        # (0 when pending) and whether B is set (a family's one bit: all its members set).
        shown = g
        if frozen and install == 0:
            shown = float(0.0)
            if wp.isfinite(v):
                shown = v
        initialized = float(0.0)
        known = float(0.0)
        if wp.isfinite(b):
            initialized = float(1.0)
            known = b
        critic[n, q] = shown
        critic[n, _Q + q] = known
        # A0's pad reach records mirrored into their continuation-pool column (-1 when pending).
        if q == _THUMB_PAD or q == _OTHER_PAD:
            mirrored = float(-1.0)
            if wp.isfinite(b):
                mirrored = b
            pad_best[n, q - _THUMB_PAD] = mirrored
        if family_q[q] < 0:
            critic[n, set_column[q]] = initialized
        elif family_q[q] == 0:
            chain_set = wp.min(chain_set, initialized)
        else:
            pad_set = wp.min(pad_set, initialized)
        t = terms[q]
        sums[t] = sums[t] + pay
    height_armed[n] = armed
    height_funded[n] = funded
    # The height's origin: the value its record registered at (the first from B10, an install's), NaN while pending.
    origin_now = height_origin[n]
    if install != 0:
        origin_now = nan
    hb = best[n, _HEIGHT]
    if wp.isnan(origin_now) and wp.isfinite(hb):
        origin_now = hb
    height_origin[n] = origin_now
    critic[n, _SET] = chain_set
    critic[n, _SET + 1] = pad_set
    # The exposures x_f, x_p (0 where not finite).
    for j in range(6):
        shown_x = float(0.0)
        if wp.isfinite(exposure[j]):
            shown_x = exposure[j]
        critic[n, _EXPOSURE + j] = shown_x
    # The height clear's state: its origin (0 pending), its armed bit and its funded level.
    shown_origin = float(0.0)
    if wp.isfinite(origin_now):
        shown_origin = origin_now
    critic[n, _CLAW] = shown_origin
    armed_bit = float(0.0)
    if armed:
        armed_bit = float(1.0)
    critic[n, _CLAW + 1] = armed_bit
    critic[n, _CLAW + 2] = funded
    if install == 0:
        frontier_entered[n] = entered_now
    entered_bit = float(0.0)
    if entered_now:
        entered_bit = float(1.0)
    critic[n, _ENTERED] = entered_bit
    if install == 0:
        # The table region level (TABLE_REGION_RATE / (1 + (x / a_x)^6 + (y / a_y)^6) per control step) in the arm's
        # region rows at the step-start row, supported, running, no failure; nothing for a non-finite position.
        if region_rows[start_row] and supported[n] and running and (not failed[n]):
            u = (object_pose[n, 0] - origins[n, 0]) * inverse_region_x
            w = (object_pose[n, 1] - origins[n, 1]) * inverse_region_y
            u2 = u * u
            w2 = w * w
            cost = u2 * u2 * u2 + w2 * w2 * w2
            if wp.isfinite(cost):
                sums[_REGION] = sums[_REGION] + region_rate / (1.0 + cost)
        history_count[n] = history_count[n] + wp.int64(1)
        for t in range(_T):
            rate[n, t] = sums[t] * inverse_dt
            episode[n, t] = episode[n, t] + sums[t]
            slack[n, t] = slack[n, t] + slacks[t]
            repaid[n, t] = repaid[n, t] + repaids[t]
    else:
        history_count[n] = wp.int64(0)


def best_progress_reference(install: int, include, level, confirmed, delta_h, row_gates, coupled_rows, drop, severe,
                            excessive, failed,
                            valid, palm_position, palm_rotation, goals, target_ids,
                            covered, recall_active, recall_distance, recall_normal_distance,
                            row_fingers, row_valid, signature, direction_score, direction_valid, recall_length: float,
                            node_angle, distal, chain_value, start, joint_rms, joint_max,
                            clearance, on_table_limit: float, approach_angle, cone: float, reference_height,
                            height_target, rise,
                            object_pose, origins,
                            table_height: float, exposure_targets, reference_palm_position, reference_palm_quaternion,
                            exposure_palm, exposure_palm_weights, exposure_fingers, exposure_finger_weights,
                            slot_grasp, per_finger: int, object_distance, lift_started, held, qualified, s2_run,
                            inverse_hold_ticks: float, pad_best, height_armed,
                            height_clear: float, height_origin, height_funded,
                            a0_run, a0_row: int, a0_hold: int, inverse_a0_hold: float, table_force, body_mass, gravity: float, press_allowance: float, kept_value,
                            kept_active, rates, lower, terms, coupled_q, frozen_q, while_depth_q, resets_q,
                            two_way_q, frontier_q,
                            frontier_row: int, frontier_entered, interval_max, final_position: float,
                            final_rotation: float, final_way: float, final_angle: float, start_q, family_q,
                            switch_row: int, switch_q,
                            supported, new_high, row_hold, history,
                            history_count,
                            region_rows, support_rows, region_rate: float, inverse_region_x: float,
                            inverse_region_y: float,
                            set_column, background: float, inverse_dt: float, best, gap, rate, episode, slack,
                            shadow, repaid, critic) -> None:
    """One control step (``install`` 0) or an install (``install`` 1: a restore, or the episode start's seed) of every
    environment, in place - the torch reference of _best_progress_step (its arguments, in its order; float32, the same
    operations in the same order).

    Values (N, Q), QUANTITIES' order, at the latest physics tick: the palm errors (NaN where not ``valid``); A0's pad
    reach from ``object_distance`` (N, 5: each pad's hull distance, object_reach.py) - the thumb's, and the
    NaN-propagating smallest of the other four (an install: ``pad_best`` (N, 2), the stored records, where >= 0); B3's direction-aware recall Q of the ``recall_active`` environments of a
    covered target (NaN otherwise): per finger f with a ``row_valid`` row of ``row_fingers`` f the smallest
    ``recall_normal_distance`` D_f over its rows (NaN if any of its ``recall_distance`` or D is NaN), a_f = (1 + c_f) / 2
    where ``signature`` loaded with a ``direction_valid`` finite ``direction_score`` c_f (else 0), Q = sum_f (0.5 + 0.5
    a_f) (l / (l + D_f)) / |F| in finger order (l = ``recall_length``; 0 below two fingers); the two finger families
    - the chains ``chain_value`` and the distal pads' angles ``node_angle`` at ``distal`` - with their ``start`` values
    (N, 10; an install sets them to the current family where it is finite and running, else NaN; a step latches a
    pending family where it is finite and running): per finger P_f = start_f - current_f and the worst-finger record
    max_f start_f - max_f (start_f - P_f) (NaN without a start, a non-finite member, or halted); the joint errors (NaN
    where not ``valid``); the hold G_A (q ? 1 : s2_run / hold; where the step-start row is ``a0_row``: min(``a0_run``,
    ``a0_hold``) x ``inverse_a0_hold``; NaN for a non-finite force or weight); the approach excess max(0,
    ``approach_angle`` - ``cone``) (NaN for a non-finite angle); the live depth max(0, -``reference_height``) (NaN for a
    non-finite h; reference_depth.live_depth); K's ``kept_value``; the height error |``height_target`` -
    ``object_pose`` z| / ``rise`` (NaN unless ``rise`` is finite and positive) not above ``height_origin`` (the value
    its record registered at, kept here; an install re-registers). The height's clear: where ``height_armed``, the lift
    started and finite v, B with (v - B) ``rise`` >= ``height_clear`` [m]: return the gate row's
    rate x max(0, F - (origin - v)) of the funded level F ``height_funded`` (the paid part of its level since the last
    clear - an unpaid advance of B is never charged; Codex round 2 on f1b9b3e87; none on a failure step), F = min(F,
    origin - v),
    v) (a lump), B = v, disarmed, before the freezes; a paid height step arms it (an install disarms). A halted environment's values
    are NaN. The reference hand's seated exposure (seated_exposure.seated_exposure at the object pose over the table top
    origins_z + ``table_height`` with the ``clearance``, the target's row in ``exposure_targets``) only for the critic.
    Gates: ``row_gates`` (K, Q) at the bound row ``level - 1`` (the ``start_q`` quantities at the step-start row
    min(``confirmed`` - ``delta_h``, K - 1), ``delta_h`` the boundary's change of h
    (ladder.LadderState.step_h_delta): this boundary's confirmations do not close them yet; an install at the
    bound row; a zero phase rate is a closed gate already, guidance_rows), K also ``kept_active``, the height also
    ``lift_started`` (B10 confirmed: a lift row bound), the ``while_depth_q`` quantities also the live depth's B before
    the step above 0 (their shadow on the depth's shadow), every quantity also the object's support (``supported``; a step) where its gate row is a
    table-phase row (``support_rows``) and, on a lift row, but the height, ``held``. Per quantity: a closed gate pays
    nothing and gives gap 0; there B follows the episode's best unpaid (pending takes a finite value, then the better of
    B and the value; a non-finite value leaves B), except K and the height where their own gates (``row_gates`` and
    ``kept_active`` / ``lift_started``) are closed: pending there, and a
    ``two_way_q`` level, which keeps B (its paid level L); an install sets B to the value (NaN if not finite, and NaN for
    a closed pending one), unpaid; else (open) a finite value: B pending takes it unpaid, otherwise progress = (B - v if
    ``lower`` else v - B), pay = ``rates`` (K, Q) at the gate's row times progress and B = v where progress > 0 (a
    ``two_way_q`` level: of either sign, its gap the unsettled v - B after the step), gap = -progress where progress < 0, and the payment times the coupling factor (``background`` without the memory's q on
    the bound row's ``coupled_rows``; 0 on a ``failed`` step) for the ``coupled_q`` quantities, 0 for the others on a
    ``failed`` step. A step leaves the B of a ``frozen_q`` quantity unchanged, pays it nothing and gives it gap 0 where
    the object is not on the table (``clearance`` above ``on_table_limit``; table_support.object_on_table), and the
    height's where the object is not ``held``, whatever their gates. A step writes the values into the ring ``history``
    (N, H, Q) at ``history_count`` mod H (NaN, ineligible, for a frozen quantity); where ``new_high`` (ladder.LadderState.step_new_high) every ``resets_q``
    quantity then takes as B its best finite value of the ring's last min(``row_hold`` of the confirmed row,
    ``history_count`` + 1) entries (NaN without one; NaN where closed and not tracked), on or off the table, after this
    step's own payment, gap 0; ``slack`` (N, T) adds per term the sum over its quantities (in order) of the gate row's
    ``rates`` x |B before - B after| of those rebased with both finite (log only); where both are finite, the rebase is
    worse and the quantity's ``row_gates`` at the bound row is open (K also ``kept_active``), its payment is charged
    ``rates`` at the bound row x |B before - B after| (times the coupling factor for the ``coupled_q`` quantities; none
    on a ``failed`` step).
    ``shadow`` (N, Q): every ``resets_q`` quantity's record updated as B on the same values, gates, freezes and installs,
    never rebased; ``repaid`` (N, T) adds per term the sum over its quantities of the payment (net of the charge) minus
    the shadow's (the same rates and factors; log only); a quantity that never resets is its own shadow.
    The frontier's first entry (a step): inside where every ``interval_max`` (N, 4) column is at most its final limit
    (``final_position`` / ``final_rotation`` / ``final_way`` / ``final_angle``); ``frontier_entered`` latches where
    inside with the step-start row at ``frontier_row``; the ``frontier_q`` quantities are two-way there only once it is
    set, this step included (records before).
    ``critic`` (N, CRITIC_COLUMNS): the gaps (a frozen quantity's current value, 0 where not finite), B (0 when
    pending), the set bits of the scalar quantities (at ``set_column``), one per family (``family_q`` 0 / 1: every
    member set), the exposures (0 where not finite), the height clear's origin (0 pending), armed bit and funded
    level and the frontier latch. Step only: ``rate`` (N, T) = the sum
    over each term's quantities (in order) of their payments; the table region's term ``region_rate`` / (1 + u^6 + w^6), u = (x - origin x) x
    ``inverse_region_x``, w = (y - origin y) x ``inverse_region_y`` of the object's root (u^6 as (u u)(u u)(u u)), where
    ``region_rows`` (K,) at the step-start row, supported, running, no failure and a finite u^6 + w^6 - times
    ``inverse_dt``, ``episode`` (N, T) += that sum and ``history_count`` + 1. The switch to ladder B (a step whose
    boundary confirmed A0, the row ``switch_row``: step-start h below it, the confirmed rows at or beyond it, no
    failure; the user 11-30 with Codex, "S 边界无偿建立参考 best 及每指起点", 12-02 at A0): the finger families' start
    values latch at the current family (as an
    install), and every ``switch_q`` quantity (closed in ladder A, open in ladder B) takes its current value as B unpaid
    (NaN if not finite), gap 0, no payment, no rebase, its shadow the same. Install: only the ``include`` environments
    change (``start`` too, ``history_count`` 0), ``rate`` and ``episode`` stay."""
    nan = torch.full_like(palm_position, float("nan"))
    row = level.long() - 1
    raw = torch.searchsorted(target_ids, goals)
    slots = raw.clamp(max=len(target_ids) - 1)
    known = (raw < len(target_ids)) & (target_ids[slots] == goals)
    gates = row_gates[row]
    row_rates = rates[row]
    if not install:
        start_row = (confirmed.long() - delta_h.long()).clamp_max(row_gates.shape[0] - 1)
        gates = torch.where(start_q[None, :], row_gates[start_row], gates)
        row_rates = torch.where(start_q[None, :], rates[start_row], row_rates)
        switching = ((confirmed.long() - delta_h.long()) < switch_row) & (confirmed.long() >= switch_row) & ~failed
    else:
        switching = torch.zeros_like(failed)
    # Inside the final tolerance (every tick of the step) and the frontier's latch at its first inside step (the
    # kernel's).
    if not install:
        inside = ((interval_max[:, 0] <= final_position) & (interval_max[:, 1] <= final_rotation)
                  & (interval_max[:, 2] <= final_way) & (interval_max[:, 3] <= final_angle))
        entered_now = frontier_entered | (inside & (start_row == frontier_row))
    else:
        entered_now = frontier_entered.clone()
    # B3's direction-aware recall (reference_guidance.ReferenceRecall's rows).
    fingers = row_fingers[slots].long()
    rows_ok = row_valid[slots] & (fingers >= 0) & (fingers < 5)
    bad = (rows_ok & (torch.isnan(recall_distance) | torch.isnan(recall_normal_distance))).any(-1)
    direction_total = torch.zeros_like(palm_position)
    count = torch.zeros_like(slots)
    for f in range(5):
        own = rows_ok & (fingers == f)
        present = own.any(-1)
        e_f = torch.where(own, recall_normal_distance, float("inf")).amin(-1)
        measured = signature[:, f] & direction_valid[:, f] & torch.isfinite(direction_score[:, f])
        agreement = torch.where(measured, (1.0 + direction_score[:, f]) / 2.0, 0.0)
        # l / (l + D) as a tensor division (a Python number over a tensor is a reciprocal times the number in torch).
        length = torch.full_like(e_f, recall_length)
        direction_f = (0.5 + 0.5 * agreement) * (length / (length + e_f))
        direction_total = torch.where(present, direction_total + direction_f, direction_total)
        count = count + present.to(count.dtype)
    two = count >= 2
    share = count.clamp_min(1).to(palm_position.dtype)
    evaluated = known & covered[slots] & (recall_active != 0) & ~bad
    direction = torch.where(evaluated, torch.where(two, direction_total / share, 0.0), nan)
    # The seated exposure and the two finger families (the kernel's block).
    running = ~(drop | severe | excessive)
    if len(exposure_targets):
        raw_e = torch.searchsorted(exposure_targets, goals)
        clamped = raw_e.clamp(max=len(exposure_targets) - 1)
        exposure_slot = torch.where((raw_e < len(exposure_targets)) & (exposure_targets[clamped] == goals), clamped, -1)
    else:
        exposure_slot = torch.full_like(goals, -1)
    exposure = seated_exposure_reference(exposure_slot, object_pose, origins[:, 2] + table_height, clearance,
                                         reference_palm_position, reference_palm_quaternion, exposure_palm,
                                         exposure_palm_weights, exposure_fingers, exposure_finger_weights, slot_grasp,
                                         per_finger)
    new_start = start.clone()
    family_values = []
    for family, current in enumerate((chain_value, node_angle.index_select(1, distal.long()))):
        columns = slice(5 * family, 5 * family + 5)
        ok = running & torch.isfinite(current).all(-1)
        if install:
            latched = torch.where(ok[:, None], current, float("nan"))
        else:
            latched = torch.where((ok & torch.isnan(start[:, 5 * family]))[:, None], current, start[:, columns])
            latched = torch.where(switching[:, None], torch.where(ok[:, None], current, float("nan")), latched)
        new_start[:, columns] = latched
        defined = ok & torch.isfinite(latched[:, 0])
        progress_f = latched - current
        left = latched - progress_f
        record = latched.amax(-1) - left.amax(-1)
        family_values.append(torch.where(defined[:, None], torch.cat((progress_f, record[:, None]), -1),
                                         float("nan")))
    allowed = body_mass[:, 0] * gravity + press_allowance
    memory = torch.where(qualified, 1.0, s2_run.to(torch.float32) * inverse_hold_ticks)
    hold_row = start_row if not install else row
    a0 = a0_run.clamp_max(a0_hold).to(torch.float32) * inverse_a0_hold
    hold = torch.where(table_force <= allowed, torch.where(hold_row == a0_row, a0, memory), 0.0)
    hold = torch.where(torch.isfinite(table_force) & torch.isfinite(allowed), hold, nan)
    raw_error = (height_target - object_pose[:, 2]).abs() / rise
    height_error = torch.where(torch.isfinite(rise) & (rise > 0.0) & torch.isfinite(raw_error), raw_error, nan)
    if not install:
        height_error = torch.where(torch.isfinite(height_origin) & (height_error > height_origin), height_origin,
                                   height_error)
    # A0's pad reach: the thumb's distance, the other four's NaN-propagating smallest; an install the stored records.
    thumb_pad = object_distance[:, 0]
    others = object_distance[:, 1:5]
    other_pad = torch.where(torch.isnan(others).any(-1), float("nan"), others.amin(-1))
    if install:
        thumb_pad = torch.where(pad_best[:, 0] >= 0.0, pad_best[:, 0], thumb_pad)
        other_pad = torch.where(pad_best[:, 1] >= 0.0, pad_best[:, 1], other_pad)
    metric = torch.where(valid, 0.0, nan)
    # The approach excess beyond the cone (NaN for an unknown angle).
    excess = torch.where(torch.isfinite(approach_angle), (approach_angle - cone).clamp_min(0.0), nan)
    columns = [None] * len(QUANTITIES)
    columns[DEPTH_QUANTITY] = live_depth_reference(reference_height)
    for index, value in ((QUANTITY_NAMES.index("palm_position_error"), palm_position + metric),
                         (QUANTITY_NAMES.index("palm_rotation_error"), palm_rotation + metric),
                         (_DIRECTION_QUANTITY, direction),
                         (QUANTITY_NAMES.index("joint_error_rms"), joint_rms + metric),
                         (QUANTITY_NAMES.index("joint_error_max"), joint_max + metric), (_HOLD_QUANTITY, hold),
                         (APPROACH_QUANTITY, excess), (_KEPT_QUANTITY, kept_value), (HEIGHT_QUANTITY, height_error),
                         (THUMB_PAD_QUANTITY, thumb_pad), (OTHER_PAD_QUANTITY, other_pad)):
        columns[index] = value
    for first, value in zip((CHAIN_QUANTITY, PAD_QUANTITY), family_values):
        columns[first:first + 6] = value.unbind(-1)
    values = torch.stack(columns, -1)
    values = torch.where(running[:, None], values, float("nan"))
    opens = gates.clone()
    opens[:, _KEPT_QUANTITY] = gates[:, _KEPT_QUANTITY] & (kept_active != 0)
    opens[:, HEIGHT_QUANTITY] = gates[:, HEIGHT_QUANTITY] & lift_started
    # The approach excess's condition: the live depth's record before the step above 0 (the shadow gate on the shadow's).
    shadow_opens = opens & ~(while_depth_q[None, :] & ~(shadow[:, DEPTH_QUANTITY] > 0.0)[:, None])
    opens = opens & ~(while_depth_q[None, :] & ~(best[:, DEPTH_QUANTITY] > 0.0)[:, None])
    # K's and the height's values are defined where their own gates are open (whatever the support).
    defined = opens.clone()
    if not install:
        # The support closes the gates on the table-phase gate rows only (the lift phase carries no support rule, the
        # user 11-30).
        table_row = torch.where(start_q[None, :], support_rows[start_row][:, None], support_rows[row][:, None])
        held_open = supported[:, None] | ~table_row
        opens = opens & held_open
        shadow_opens = shadow_opens & held_open
        # The lift-row guidance pays only while held (the kernel's block); the height freezes instead.
        unheld = ~table_row & ~held[:, None]
        unheld[:, HEIGHT_QUANTITY] = False
        opens = opens & ~unheld
        shadow_opens = shadow_opens & ~unheld
    # Off the table a frozen_q quantity's B and payment stay (a non-finite clearance counts as on it); the height's while
    # the object is not held.
    frozen = frozen_q[None, :] & (clearance > on_table_limit)[:, None]
    frozen[:, HEIGHT_QUANTITY] = frozen[:, HEIGHT_QUANTITY] | ~held
    frozen = frozen & (not install)
    lost = failed if not install else torch.zeros_like(failed)
    factor = torch.where(coupled_rows[row] & ~qualified, background, 1.0)
    factor = torch.where(lost, 0.0, factor)
    finite_v = torch.isfinite(values)
    pending = torch.isnan(best)
    progress = torch.where(lower[None, :], best - values, values - best)
    step = opens & ~frozen & finite_v & ~pending & (not install)
    two_way = two_way_q[None, :]
    if not install:
        # The frontier's two-way quantities where the step-start row is the final hold, once entered (the kernel's tw).
        two_way = two_way | (frontier_q[None, :] & ((start_row == frontier_row) & entered_now)[:, None])
    pay = torch.where(step & ((progress > 0.0) | two_way), row_rates * progress, 0.0)
    pay = torch.where(lost[:, None], 0.0, torch.where(coupled_q[None, :] & ~two_way, pay * factor[:, None], pay))
    # K is pending where its own gate is closed; the height until B10's confirmation, never again after it; every
    # other quantity, and K closed by the support alone, follows its best unpaid.
    tracked = torch.ones_like(opens)
    tracked[:, _KEPT_QUANTITY] = defined[:, _KEPT_QUANTITY]
    tracked[:, HEIGHT_QUANTITY] = lift_started
    if install:
        new_best = torch.where((opens | tracked) & finite_v, values, float("nan"))
    else:
        new_best = torch.where(step & ((progress > 0.0) | two_way), values, best)
        new_best = torch.where(opens & finite_v & pending, values, new_best)
        follow = torch.where(pending, values,
                             torch.where(lower[None, :], torch.minimum(best, values), torch.maximum(best, values)))
        new_best = torch.where(~opens & tracked & finite_v & ~two_way, follow, new_best)
        new_best = torch.where(~opens & ~tracked, float("nan"), new_best)
        # Off the table a frozen quantity's B stays (pending too).
        new_best = torch.where(frozen, best, new_best)
    new_gap = torch.where(step & (progress < 0.0), -progress, 0.0)
    # The height's clear (the kernel's branch; before the freezes; none on a failure step): one
    # lump of its funded part back to the value, B = v, disarmed; a paid new best arms it.
    h_v, h_b = values[:, HEIGHT_QUANTITY], best[:, HEIGHT_QUANTITY]
    clear = ((not install) & height_armed & lift_started & ~failed & torch.isfinite(h_v) & torch.isfinite(h_b)
             & ((h_v - h_b) * rise >= height_clear))
    u_now = height_origin - h_v
    u_now = torch.where(torch.isfinite(u_now), u_now, 0.0)
    returned = (height_funded - u_now).clamp_min(0.0)
    pay[:, HEIGHT_QUANTITY] = torch.where(clear, -(row_rates[:, HEIGHT_QUANTITY] * returned), pay[:, HEIGHT_QUANTITY])
    new_best[:, HEIGHT_QUANTITY] = torch.where(clear, h_v, new_best[:, HEIGHT_QUANTITY])
    new_gap[:, HEIGHT_QUANTITY] = torch.where(clear, 0.0, new_gap[:, HEIGHT_QUANTITY])
    if install:
        height_armed.copy_(torch.where(include, False, height_armed))
        height_funded.copy_(torch.where(include, 0.0, height_funded))
    else:
        gained = pay[:, HEIGHT_QUANTITY] > 0.0
        height_funded.copy_(torch.where(clear, torch.minimum(height_funded, u_now),
                                        torch.where(gained, height_funded + progress[:, HEIGHT_QUANTITY], height_funded)))
        height_armed.copy_((height_armed & ~clear) | gained)
    # The switch A10's confirmation installs ladder B's quantities at their current values, unpaid.
    installed = switching[:, None] & switch_q[None, :]
    new_best = torch.where(installed, torch.where(finite_v, values, float("nan")), new_best)
    new_gap = torch.where(installed, 0.0, new_gap)
    pay = torch.where(installed, 0.0, pay)
    # The record reset of a new episode high (the kernel's block): the values' ring buffer and the window's best.
    slots = history.shape[1]
    if not install:
        slot = history_count % slots
        history[torch.arange(history.shape[0], device=history.device), slot] = torch.where(frozen, float("nan"), values)
        length = row_hold[(confirmed.long() - 1).clamp_min(0)]
        window = torch.minimum(torch.minimum(length, history_count + 1), torch.full_like(length, slots))
        age = (slot[:, None] - torch.arange(slots, device=history.device)[None, :]) % slots
        kept_rows = ((age < window[:, None])[:, :, None] & torch.isfinite(history))
        low = torch.where(kept_rows, history, torch.inf).amin(1)
        high = torch.where(kept_rows, history, -torch.inf).amax(1)
        reset_best = torch.where(kept_rows.any(1), torch.where(lower[None, :], low, high), float("nan"))
        reset = new_high[:, None] & resets_q[None, :] & ~installed
        rebased = torch.where(opens | tracked, reset_best, float("nan"))
        both = reset & torch.isfinite(new_best) & torch.isfinite(rebased)
        created = torch.where(both, row_rates * (new_best - rebased).abs(), 0.0)
        # The settled rebase (the kernel's block): the charge at the bound row's rate and gate, the step's factor; none on
        # a failure step.
        entered = row_gates[row].clone()
        entered[:, _KEPT_QUANTITY] = entered[:, _KEPT_QUANTITY] & (kept_active != 0)
        worse = torch.where(lower[None, :], rebased > new_best, rebased < new_best)
        charge = rates[row] * (new_best - rebased).abs()
        charge = torch.where(coupled_q[None, :], charge * factor[:, None], charge)
        pay = pay - torch.where(both & worse & entered & ~lost[:, None], charge, 0.0)
        new_best = torch.where(reset, rebased, new_best)
        new_gap = torch.where(reset, 0.0, new_gap)
        history_count.copy_(history_count + 1)
    else:
        history_count.copy_(torch.where(include, torch.zeros_like(history_count), history_count))
    if not install:
        # A two-way level's gap: its unsettled value - L (either sign; 0 where either is not finite).
        unsettled = torch.where(lower[None, :], new_best - values, values - new_best)
        new_gap = torch.where(two_way, torch.where(finite_v & torch.isfinite(new_best), unsettled, 0.0), new_gap)
    # The shadow records (log only): the same update without the rebase; a quantity that never resets is its own shadow.
    resetting = resets_q[None, :] & ~two_way
    if install:
        new_shadow = new_best
    else:
        shadow_pending = torch.isnan(shadow)
        shadow_progress = torch.where(lower[None, :], shadow - values, values - shadow)
        shadow_step = shadow_opens & ~frozen & finite_v & ~shadow_pending
        shadow_pay = torch.where(shadow_step & (shadow_progress > 0.0), row_rates * shadow_progress, 0.0)
        shadow_pay = torch.where(lost[:, None], 0.0,
                                 torch.where(coupled_q[None, :], shadow_pay * factor[:, None], shadow_pay))
        new_shadow = torch.where(shadow_step & (shadow_progress > 0.0), values, shadow)
        new_shadow = torch.where(shadow_opens & finite_v & shadow_pending, values, new_shadow)
        shadow_follow = torch.where(shadow_pending, values, torch.where(lower[None, :], torch.minimum(shadow, values),
                                                                        torch.maximum(shadow, values)))
        new_shadow = torch.where(~shadow_opens & tracked & finite_v, shadow_follow, new_shadow)
        new_shadow = torch.where(~shadow_opens & ~tracked, float("nan"), new_shadow)
        new_shadow = torch.where(frozen, shadow, new_shadow)
        new_shadow = torch.where(resetting & ~installed, new_shadow, new_best)
        dependent = torch.where(resetting & ~installed, pay - shadow_pay, 0.0)
    set_bit = torch.isfinite(new_best)
    shown = torch.where(frozen, torch.where(finite_v, values, 0.0), new_gap)
    bits = set_bit.to(new_gap.dtype)
    scalar = (family_q < 0).nonzero()[:, 0]
    family_bits = [bits[:, family_q == family].amin(-1, keepdim=True) for family in range(len(FAMILIES))]
    new_critic = torch.cat((shown, torch.where(set_bit, new_best, 0.0), bits[:, scalar], *family_bits,
                            torch.where(torch.isfinite(exposure), exposure, 0.0)), -1)
    rows = include[:, None] if install else torch.ones_like(opens[:, :1])
    start.copy_(torch.where(rows, new_start, start))
    best.copy_(torch.where(rows, new_best, best))
    shadow.copy_(torch.where(rows, new_shadow, shadow))
    gap.copy_(torch.where(rows, new_gap, gap))
    critic[:, :CLAW_COLUMN] = torch.where(rows, new_critic, critic[:, :CLAW_COLUMN])
    # The height's origin (the value its record registered at; an install re-registers).
    origin = torch.where(include, float("nan"), height_origin) if install else height_origin
    origin = torch.where(torch.isnan(origin) & torch.isfinite(new_best[:, HEIGHT_QUANTITY]),
                         new_best[:, HEIGHT_QUANTITY], origin)
    height_origin.copy_(torch.where(rows[:, 0], origin, height_origin))
    # The height clear's critic columns (the kernel's).
    claw = torch.stack((torch.where(torch.isfinite(height_origin), height_origin, 0.0), height_armed.to(critic.dtype),
                        height_funded), -1)
    critic[:, CLAW_COLUMN:CLAW_COLUMN + 3] = torch.where(rows, claw, critic[:, CLAW_COLUMN:CLAW_COLUMN + 3])
    # The frontier's latch.
    if not install:
        frontier_entered.copy_(entered_now)
    critic[:, ENTERED_COLUMN] = torch.where(rows[:, 0], entered_now.to(critic.dtype), critic[:, ENTERED_COLUMN])
    # A0's pad reach records (-1 when pending).
    pads = new_best[:, THUMB_PAD_QUANTITY:OTHER_PAD_QUANTITY + 1]
    pad_best.copy_(torch.where(rows, torch.where(torch.isfinite(pads), pads, -1.0), pad_best))
    if not install:
        # The table region level (the kernel's block; a tensor division, as the kernel's).
        u = (object_pose[:, 0] - origins[:, 0]) * inverse_region_x
        w = (object_pose[:, 1] - origins[:, 1]) * inverse_region_y
        u2 = u * u
        w2 = w * w
        cost = u2 * u2 * u2 + w2 * w2 * w2
        placed = region_rows[start_row] & supported & running & ~failed & torch.isfinite(cost)
        region = torch.where(placed, torch.full_like(cost, region_rate) / (1.0 + cost), 0.0)
        sums = []
        for t in range(rate.shape[1]):
            acc = torch.zeros_like(palm_position)
            for q in range(len(QUANTITIES)):
                if int(terms[q]) == t:
                    acc = acc + pay[:, q]
            if t == TERMS.index(TABLE_REGION_TERM):
                acc = acc + region
            sums.append(acc)
        sums = torch.stack(sums, -1)
        rate.copy_(sums * inverse_dt)
        episode.copy_(episode + sums)
        opened = []
        for t in range(slack.shape[1]):
            acc = torch.zeros_like(palm_position)
            for q in range(len(QUANTITIES)):
                if int(terms[q]) == t:
                    acc = acc + created[:, q]
            opened.append(acc)
        slack.copy_(slack + torch.stack(opened, -1))
        reset_dependent = []
        for t in range(repaid.shape[1]):
            acc = torch.zeros_like(palm_position)
            for q in range(len(QUANTITIES)):
                if int(terms[q]) == t:
                    acc = acc + dependent[:, q]
            reset_dependent.append(acc)
        repaid.copy_(repaid + torch.stack(reset_dependent, -1))


def _rule_rows(rule: str, layout, arm: dict) -> list[bool]:
    """Per row of ``layout`` whether a GATE_RULES ``rule`` opens it for ``arm`` (ARMS)."""
    rows = layout.rows
    if rule == "every_row":
        return [True] * len(rows)
    if rule == "recall_rows":
        return [row.recall for row in rows]
    if rule == "finger_rows":
        if arm["finger_rows"] == "every_row":
            return [True] * len(rows)
        if arm["finger_rows"] == "layout_node_rows":
            return [row.node for row in rows]
        raise ValueError(f"Unknown finger rows {arm['finger_rows']!r}.")
    if rule == "guidance_window":
        end = layout.guidance_window_end              # its row id k (1-based): rows 1 .. end, closed once it confirms
        return [k < end for k in range(len(rows))]
    if rule == "kept_rows":
        return [row.kept for row in rows]
    if rule == "a0_row":
        return [k == layout.a0_row - 1 for k in range(len(rows))]   # A0 (ladder A's contact row)
    if rule == "from_lift_row":
        start = [row.kind for row in rows].index("lift")          # the first lift row 11, through row 12
        return [k >= start for k in range(len(rows))]
    raise ValueError(f"Unknown gate rule {rule!r}; expected one of {GATE_RULES}.")


def guidance_rows(layout, shaping_arm: str, device) -> dict[str, torch.Tensor]:
    """The arm's per-row tables from its layout and ARMS: ``row_gates`` (K, Q) bool (each quantity's gate rule),
    ``coupled_rows`` (K,) bool (the layout's coupled flag where the arm couples the payments) and ``recall_rows`` (K,)
    bool where B3's recall rows are evaluated (a recall quantity's gate open at that row or a later one: its closed-gate
    tracking until the last opening; ReferenceRecall), ``start_gates`` (Q,) bool the quantities whose gate is judged
    at the step-start row (GATE_START_RULES), ``rates`` (K, Q) float32 the phase rates (rates_of the arm at each
    row's phase_of_row; a zero rate closes the row's gate), ``switch_q`` (Q,) bool the quantities the switch's confirmation installs
    (rate 0 in ladder A, positive in ladder B) and ``region_rows`` (K,) bool the rows whose step-start row pays the
    table region level (the guidance window where the arm has ``table_region``), ``support_rows`` (K,) bool the rows on
    which the object's support gates the quantities (the table phase, every row before the first lift row; the user
    11-30: no support rule in the lift phase)."""
    if shaping_arm not in ARMS:
        raise ValueError(f"shaping_arm must be one of {SHAPING_ARMS}, got {shaping_arm!r}.")
    arm = ARMS[shaping_arm]
    if arm["layout"] != layout.name:
        raise ValueError(f"The shaping arm {shaping_arm} needs the ladder layout {arm['layout']}, not {layout.name}.")
    rows = layout.rows
    # The phase rates (K, Q): each row's phase (ladder A at A0, ladder B from B0 on), the arm's rate there. A zero-rate
    # gate is closed.
    rates = [[rates_of(q, shaping_arm)[phase_of_row(k + 1, layout)] for q in QUANTITIES] for k in range(len(rows))]
    gates = [[open_ and rates[k][i] > 0.0 for k, open_ in enumerate(_rule_rows(q.gate, layout, arm))]
             for i, q in enumerate(QUANTITIES)]
    # The quantities the switch A10's confirmation installs: closed in ladder A, open on a table row of ladder B (B0 .. B10: the
    # finger part and the recall). Not the height, whose gate opens only on the lift rows once T is stored (never
    # refreshed by the switch to ladder B; the user 11-30, "注意最好高度刷新问题").
    table_b = range(layout.b0_row - 1, layout.final_hold_row)
    switch = [rates_of(q, shaping_arm)[0] == 0.0 and rates_of(q, shaping_arm)[1] > 0.0
              and any(gates[i][k] for k in table_b) for i, q in enumerate(QUANTITIES)]
    direction = [any(gates[_DIRECTION_QUANTITY][k:]) for k in range(len(rows))]
    return {
        "row_gates": torch.tensor(list(zip(*gates)), dtype=torch.bool, device=device).contiguous(),
        "recall_rows": torch.tensor(direction, dtype=torch.bool, device=device),
        "coupled_rows": torch.tensor([row.coupled and arm["coupled_payment"] for row in rows], dtype=torch.bool,
                                     device=device),
        "start_gates": torch.tensor([q.gate in GATE_START_RULES for q in QUANTITIES], dtype=torch.bool, device=device),
        "rates": torch.tensor(rates, dtype=torch.float32, device=device).contiguous(),
        "switch_q": torch.tensor(switch, dtype=torch.bool, device=device),
        "support_rows": torch.tensor([k < layout.lift_row for k in range(1, layout.K + 1)], dtype=torch.bool,
                                     device=device),
        "region_rows": torch.tensor([open_ and arm["table_region"] for open_ in _rule_rows("guidance_window", layout, arm)],
                                    dtype=torch.bool, device=device),
    }


def gate_record(layout, shaping_arm: str) -> dict:
    """Per quantity the row labels its gate opens (the stage contract's record of the arm's gates)."""
    tables = guidance_rows(layout, shaping_arm, "cpu")
    labels = layout.labels()
    gates = tables["row_gates"].tolist()
    return {q.name: [labels[k] for k in range(len(labels)) if gates[k][i]] for i, q in enumerate(QUANTITIES)}


class BestProgress:
    """The best-so-far ledger of every environment (a plain object on the tracker, ``tracker.best_progress``; never a
    continuation-pool column: a reset makes it pending, the episode start seeds it, a restore installs it).

    Attributes:
        best: (N, Q) float32 B_q (NaN pending).
        gap: (N, Q) float32 the regress behind the best of the latest step.
        start: (N, 10) float32 the finger families' start values (the chains D_f,0, then the pads' angles; NaN pending).
        critic: (N, CRITIC_COLUMNS) float32 the critic's columns (the gaps - a frozen quantity's current value -, B with
            0 for pending, the set bits, the exposures).
        rate: (N, T) float32 each reward term's payment of the latest control step / dt.
        episode: (N, T) float32 each reward term's payments since the episode start (the per-target episode metrics).
        seed_pending: (N,) bool episodes reset since the last seed (the episode start's install at s_0).
    """

    def __init__(self, tracker, layout, shaping_arm: str) -> None:
        env = tracker._env
        n, device = env.num_envs, env.device
        self.tracker = tracker
        self.layout_name = layout.name
        self.shaping_arm = shaping_arm
        self.best = torch.full((n, len(QUANTITIES)), float("nan"), device=device)
        self.gap = torch.zeros(n, len(QUANTITIES), device=device)
        self.critic = torch.zeros(n, len(CRITIC_COLUMNS), device=device)
        self.start = torch.full((n, 5 * len(FAMILIES)), float("nan"), device=device)
        self.rate = torch.zeros(n, len(TERMS), device=device)
        self.episode = torch.zeros(n, len(TERMS), device=device)
        self.include = torch.zeros(n, dtype=torch.bool, device=device)
        self.seed_pending = torch.zeros(n, dtype=torch.bool, device=device)
        self.rows = guidance_rows(layout, shaping_arm, device)
        # The switch to ladder B: A10 (ladder B's quantities install at its confirmation, best_progress_reference; the
        # user 12-07, as T5; 12-02 .. 12-07 A0).
        self._switch_row = int(layout.reach_row)
        # The recall's target rows (the reference table: the targets and whether each is covered).
        table, _ = reference_finger_table(tracker)
        self.target_ids = table.target_ids.contiguous()
        self.covered = table.covered.contiguous()
        self.distal = torch.tensor(DISTAL_NODE_COLUMNS, dtype=torch.int32, device=device)
        # The record reset's ring buffer of the values (layout R; its depth the rows' hold) and each row's hold in
        # control intervals (one success hold for every row).
        ladder = tracker.ladder
        self.row_hold = torch.full((layout.K,), ladder.hold_steps, dtype=torch.long, device=device)
        self.history = torch.full((n, ladder.hold_steps, len(QUANTITIES)), float("nan"), device=device)
        self.history_count = torch.zeros(n, dtype=torch.long, device=device)
        # The height clear's arming (a paid new best since B10's confirmation; the hold-break claw-back) and its
        # regress [m].
        self.height_armed = torch.zeros(n, dtype=torch.bool, device=device)
        self._height_clear = f32(HEIGHT_CLEAR_M)
        # The height's origin (the value its record registered at; NaN while pending).
        self.height_origin = torch.full((n,), float("nan"), device=device)
        # The height's funded level (the paid part of its level since the last clear; Codex round 2 on f1b9b3e87).
        self.height_funded = torch.zeros(n, device=device)
        self._region = (f32(TABLE_REGION_RATE), reciprocal_f32(TABLE_REGION_HALF_AXES_M[0]),
                        reciprocal_f32(TABLE_REGION_HALF_AXES_M[1]))
        # A0's pad reach distances (object_reach.py; NaN for an arm without them) and A0's run for the contact hold
        # (the ladder's A0 count of the boundary, ladder.LadderState.a0_run; its row and its hold).
        self.object_reach = None
        self.object_distance = torch.full((n, 5), float("nan"), device=device)
        self._a0 = (int(layout.a0_row) - 1, int(ladder.hold_steps), reciprocal_f32(int(ladder.hold_steps)))
        self.lower = torch.tensor([q.lower for q in QUANTITIES], dtype=torch.bool, device=device)
        self.terms = torch.tensor([TERMS.index(q.term) for q in QUANTITIES], dtype=torch.int32, device=device)
        self.coupled = torch.tensor([q.coupled for q in QUANTITIES], dtype=torch.bool, device=device)
        self.frozen = torch.tensor([q.frozen_off_table for q in QUANTITIES], dtype=torch.bool, device=device)
        self.while_depth = torch.tensor([q.while_live_depth for q in QUANTITIES], dtype=torch.bool, device=device)
        self.resets = torch.tensor([q.resets for q in QUANTITIES], dtype=torch.bool, device=device)
        self.two_way = torch.tensor([q.two_way for q in QUANTITIES], dtype=torch.bool, device=device)
        # The frontier two-way quantities and the frontier's step-start row index (B10's: h before at B9).
        self.frontier = torch.tensor([q.frontier_two_way for q in QUANTITIES], dtype=torch.bool, device=device)
        self._frontier_row = int(layout.final_hold_row) - 1
        # The frontier's first entry (the user 12-07): the episode's latch and the final hold's palm and pad limits
        # (B10's row).
        self.frontier_entered = torch.zeros(n, dtype=torch.bool, device=device)
        final = layout.rows[int(layout.final_hold_row) - 1]
        self._final = (f32(final.palm_position_m), f32(final.palm_rotation_rad), f32(final.pad_way_m),
                       f32(final.pad_angle_rad))
        # Per reward term the money the episode's record resets reopened (log only; ResetSlackLog, bound by the runner).
        self.reset_slack = torch.zeros(n, len(TERMS), device=device)
        # The shadow records that never rebase and per term the episode's reset-dependent payment (log only).
        self.shadow = torch.full((n, len(QUANTITIES)), float("nan"), device=device)
        self.reset_repaid = torch.zeros(n, len(TERMS), device=device)
        self.slack_log = None
        self._no_kept = torch.full((n,), float("nan"), device=device)
        self._no_kept_active = torch.zeros(n, dtype=torch.int32, device=device)
        self._no_failure = torch.zeros(n, dtype=torch.bool, device=device)
        cfg = tracker.cfg
        self._constants = (reciprocal_f32(tracker.contact_memory.hold_ticks),
                           f32(abs(env.cfg.sim.gravity[2])), f32(cfg.object_table_press_allowance_n))
        self._scalars = (f32(BACKGROUND), reciprocal_f32(float(env.step_dt)))
        self.family = torch.tensor([FAMILIES.index(q.family) if q.family else -1 for q in QUANTITIES],
                                   dtype=torch.int32, device=device)
        scalar = [q.name for q in QUANTITIES if not q.family]
        self.set_column = torch.tensor([2 * len(QUANTITIES) + scalar.index(q.name) if not q.family else -1
                                        for q in QUANTITIES], dtype=torch.int32, device=device)
        self._table_height = f32(tracker.cfg.table_surface_height_m)
        # The approach excess's cone and the on-the-table limit of its gate, float32 kernel scalars.
        self._cone = f32(APPROACH_CONE_RAD)
        self._on_table = ON_TABLE_CLEARANCE_F32
        # The seated exposure's tables (the node term's, hand_nodes.HandNodeWay.exposure_tables), on first use.
        self._exposure = None
        self._recall_length = f32(RECALL_LENGTH_M)
        # B3's recall rows (one masked launch per step, at a seed and at a restore's install).
        self.recall = ReferenceRecall(env, tracker, self.rows["recall_rows"])
        self._launch = KernelLaunch(_best_progress_step, device)
        self.kept = None
        self.last_step: int | None = None
        # Host flags (no device read): episodes reset since the last seed, and the target cache refreshed since then
        # (the observation pass after the reset: refresh_target_cache).
        self._seed_requested = False
        self._cache_refreshed = False

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset (the tracker's reset writes them in one launch, then restart)."""
        nan = float("nan")
        return [(self.best, nan), (self.start, nan), (self.gap, 0.0), (self.critic, 0.0), (self.episode, 0.0),
                (self.reset_slack, 0.0), (self.shadow, nan), (self.reset_repaid, 0.0), (self.seed_pending, True),
                (self.height_armed, False), (self.height_origin, nan), (self.height_funded, 0.0),
                (self.frontier_entered, False)]

    def restart(self) -> None:
        """A reset's ledger flags: the reset rows are seeded at the next refresh."""
        self._seed_requested = True
        self._cache_refreshed = False

    def reset(self, env_ids=None) -> None:
        ids = row_index(env_ids)
        for buffer, value in self.reset_rows():
            fill_rows(buffer, ids, value)
        self.restart()

    def cache_refreshed(self) -> None:
        """The tracker's target cache holds the current state (task_state.refresh_target_cache)."""
        self._cache_refreshed = True

    def episode_values(self, env_ids) -> dict[str, torch.Tensor]:
        """The ended episodes' payments per reward term (``<term>_paid``) of ``env_ids``, read before their reset."""
        ids = row_index(env_ids)
        return {f"{term}_paid": self.episode[ids, column] for column, term in enumerate(TERMS)}

    def arguments(self, install: int) -> tuple:
        """_best_progress_step's (and best_progress_reference's) arguments of every environment (``install`` 1: K and
        a failure are read only where the caller evaluated them). The object's clearance is the tracker's: the latest
        tick's, or at a seed / restore the start pose's (task_state publishes a native start's at the reset,
        refresh_seated a restore's)."""
        t, r = self.tracker, self.rows
        lift, memory, safety = t.lift, t.contact_memory, t.safety
        kept = self.kept
        recall = self.recall
        return (install, self.include, t.episode_course_level, t.ladder.h, t.ladder.step_h_delta, r["row_gates"],
                r["coupled_rows"],
                t.lifecycle.drop_latched, safety.severe_table_collision_latched,
                safety.excessive_object_contact_latched, self._no_failure if install else t.ladder.step_failed,
                t.target_metrics_valid, t.target_position_error_m, t.target_rotation_error_rad,
                t.episode_goal_index, self.target_ids, self.covered, recall.active,
                recall.distance, recall.normal_distance, recall.row_fingers, recall.row_valid,
                t.current_contact_signature, t.current_direction_score, t.current_direction_valid,
                self._recall_length, t.target_node_angle_rad, self.distal, t.target_chain_value_m, self.start,
                t.target_hand_rms_error_rad, t.target_hand_max_error_rad, t.object_clearance_m, self._on_table,
                t.target_approach_angle_rad, self._cone, t.target_reference_height_m, lift.height_target,
                lift.c_rise, t._asset.data.root_link_pose_w.torch,
                t._env.scene.env_origins,
                self._table_height, *self.exposure_tables(), self.object_distances(), lift.active,
                t.current_possession,
                memory.qualified, memory.s2_run, self._constants[0], t.pad_reach_best, self.height_armed,
                self._height_clear, self.height_origin, self.height_funded, t.ladder.a0_run, *self._a0,
                t.object_table_contact_force_n,
                t._asset.data.body_mass.torch, self._constants[1], self._constants[2],
                self._no_kept if kept is None else kept.value,
                self._no_kept_active if kept is None else kept.active, r["rates"], self.lower, self.terms,
                self.coupled, self.frozen, self.while_depth, self.resets, self.two_way, self.frontier, self._frontier_row, self.frontier_entered,
                t.ladder.step_interval_max, *self._final, r["start_gates"], self.family,
                self._switch_row, r["switch_q"], t.ladder.step_supported, t.ladder.step_new_high,
                self.row_hold, self.history,
                self.history_count, r["region_rows"], r["support_rows"],
                *self._region, self.set_column,
                *self._scalars, self.best, self.gap, self.rate, self.episode, self.reset_slack, self.shadow,
                self.reset_repaid, self.critic)

    def object_distances(self) -> torch.Tensor:
        """(N, 5) this step's pad hull distances (object_reach.py; one launch; 0 for a pad carrying the threshold at the
        latest tick, the palmar walk's pad_contacts), NaN for an arm without the pad reach."""
        if not pays_object_reach(self.shaping_arm):
            return self.object_distance
        if self.object_reach is None:
            from .object_reach import ObjectReach

            self.object_reach = ObjectReach(self.tracker)
        t = self.tracker
        return self.object_reach(t._robot.data.body_link_pose_w.torch, t._asset.data.root_link_pose_w.torch,
                                 t.contact_sensing.pad_contacts, t.ladder.h, t.ladder.step_h_delta)

    def exposure_tables(self) -> tuple:
        """The seated exposure's tables of the node term (hand_nodes.HandNodeWay.exposure_tables), on this ledger's
        device, read once: the targets, the reference palm pose per target row, the palm / tool and finger points, each
        row's grasp and the points per finger (none where the node term failed to build: every exposure NaN - the
        failure is raised at the setup agreement, task_state.hand_node_way)."""
        if self._exposure is None:
            term = self.tracker._node_term()
            device = self.best.device
            if term is None:
                empty = torch.zeros(0, 3, device=device)
                none = torch.zeros(0, dtype=torch.int32, device=device)
                tables = (torch.zeros(0, dtype=torch.int64, device=device), empty, torch.zeros(0, 4, device=device),
                          empty, none, empty, none, none, 1)
            else:
                tables = term.exposure_tables()
            self._exposure = tuple(value.to(device).contiguous() if isinstance(value, torch.Tensor) else value
                                   for value in tables)
        return self._exposure

    def settle(self, step: int) -> torch.Tensor:
        """The control step's payments (once per step; a repeated call returns the same ``rate``)."""
        if self.last_step == step:
            return self.rate
        if self.last_step is not None and step < self.last_step:
            raise ValueError("The best-so-far ledger's control step moved backwards.")
        self.tracker.sync_latest()
        if self.kept is not None:
            self.kept.evaluate()
        self.recall.evaluate()
        self._launch(self.best.shape[0], self.arguments(0))
        self.last_step = int(step)
        return self.rate

    def seed(self) -> None:
        """The episode start's bests (Codex round 1, item 3: a first action must not enlarge its own budget): at the
        first control step's beginning, before any physics tick, the episodes reset since the last seed take their
        start state's values as the bests where a gate is open, unpaid - the kernel's install mode over them, the
        target cache as the observation pass after the reset refreshed it (s_0); K is no start row's. Without a refresh
        since the reset the bests stay pending (the first boundary's values). One launch on steps with resets; no host
        read."""
        if not self._seed_requested:
            return
        self._seed_requested = False
        if not self._cache_refreshed:
            self.seed_pending.zero_()
            return
        self.include.copy_(self.seed_pending)
        self.seed_pending.zero_()
        self.recall.evaluate(self.include)
        self._launch(self.best.shape[0], self.arguments(1))

    def install(self, env_ids, supported: torch.Tensor | None = None) -> None:
        """A continuation restore (after its ladder start, physics forward and target-metrics refresh): the restored
        state's values as the bests of ``env_ids`` where ``supported`` (bool, per id; None: all), unpaid (the kernel's
        install mode; no episode-start seed for them); the others stay pending. No host read."""
        ids = row_index(env_ids)
        self.include.zero_()
        if supported is None:
            self.include[ids] = True
        else:
            self.include[ids] = supported.to(torch.bool)
        fill_rows(self.seed_pending, ids, False)
        if self.kept is not None:
            self.kept.evaluate(self.include)
        self.recall.evaluate(self.include)
        self._launch(self.best.shape[0], self.arguments(1))


class ResetSlackLog:
    """LadderReset/ (the loophole review 11-29; log only): per ended training episode and per reward term with a
    resetting quantity, the money its record resets reopened - the sum over the episode's new-high resets of the gate
    row's rate times |B before - B after| of the term's quantities (BestProgress.reset_slack, written by the ledger
    launch; slack_per_episode) - and the payment that depended on the resets, the term's actual payment minus its
    shadow records' (BestProgress.reset_repaid; repaid_per_episode). Device sums of the ended episodes, [sum, count] pairs with the same tags every update, one host transfer per
    drain (pooled over the ranks by the logger)."""

    def __init__(self, ledger: BestProgress) -> None:
        self.ledger = ledger
        device = ledger.best.device
        terms = [term for term in TERMS if any(q.resets and q.term == term for q in QUANTITIES)]
        self._columns = torch.tensor([TERMS.index(term) for term in terms], dtype=torch.long, device=device)
        self.tags = (tuple(f"LadderReset/{term}/slack_per_episode" for term in terms)
                     + tuple(f"LadderReset/{term}/repaid_per_episode" for term in terms))
        self.sums = torch.zeros(2 * len(terms), dtype=torch.float64, device=device)
        self.count = torch.zeros(1, dtype=torch.float64, device=device)

    def add(self, ids: torch.Tensor, weight: torch.Tensor | None = None) -> None:
        """The ended episodes of ``ids``, before their reset; ``weight`` (len(ids),) float64 1 for a counted episode, 0
        for one the solver fault ended (None: all counted)."""
        ledger = self.ledger
        values = torch.cat((ledger.reset_slack[ids].index_select(1, self._columns),
                            ledger.reset_repaid[ids].index_select(1, self._columns)), -1).to(torch.float64)
        counted = values.new_ones(values.shape[0]) if weight is None else weight
        self.sums += (values * counted[:, None]).sum(0)
        self.count += counted.sum()

    def clear(self) -> None:
        self.sums.zero_()
        self.count.zero_()

    def drain(self) -> dict[str, list[float]]:
        """{tag: [sum, count]} since the last drain (one host transfer)."""
        *sums, count = torch.cat((self.sums, self.count)).cpu().tolist()
        self.clear()
        return {tag: [total, count] for tag, total in zip(self.tags, sums, strict=True)}


def best_progress_of(env) -> BestProgress:
    """The tracker's ledger, built on first use (the reward terms' constructors), with K's score when the stage has kept
    rows."""
    tracker = get_task_state(env)
    ledger = getattr(tracker, "best_progress", None)
    if ledger is None:
        from .reference_guidance import ReferenceKeptScore

        ledger = BestProgress(tracker, tracker._ladder_layout, tracker.cfg.shaping_arm)
        if bool(tracker._ladder_table.kept.any()):
            ledger.kept = ReferenceKeptScore(env, tracker)
        tracker.best_progress = ledger
    return ledger


class BestProgressReward(ManagerTermBase):
    """Reward term (weight 1, params {"term": a TERMS name}): its quantities' best-so-far payments of this control step
    / dt (BestProgress.settle, once per step for every term)."""

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        term = cfg.params.get("term")
        if term not in TERMS:
            raise ValueError(f"Unknown best-so-far term {term!r}; expected one of {TERMS}.")
        if float(cfg.weight) != 1.0:
            raise ValueError(f"The best-so-far term {term} must have weight 1 (its quantities carry their rates).")
        self.ledger = best_progress_of(env)
        self.column = TERMS.index(term)

    def __call__(self, env, term: str) -> torch.Tensor:
        return self.ledger.settle(int(env.common_step_counter))[:, self.column]


def best_progress_contract(env) -> dict:
    """The best-so-far shaping as the stage contract records it: every quantity's direction, rate, term, gate, coupling
    and unit, the per-arm rows and the rules."""
    rewards = env.cfg.rewards
    for name in TERMS:
        term = getattr(rewards, name, None)
        if term is None or term.func is not BestProgressReward or float(term.weight) != 1.0 \
                or term.params.get("term") != name:
            raise ValueError(f"The stage needs the best-so-far term {name} (BestProgressReward at weight 1).")
    return {"kind": ("best_so_far_linear_raw_quantities_v12_layout_t_a0_then_ladder_b_phase_rates_a0_confirmation_"
                     "install_settled_record_reset_t5s_approach_excess_and_live_depth_records_frozen_off_the_table_height_best_so_far_"
                     "from_b10_finger_quantities_two_way_uncoupled_at_the_b9_to_b10_frontier_"
                     "and_region_level"),
            "quantities": [{"name": q.name, "lower_is_better": q.lower,
                            "rates": {arm: list(rates_of(q, arm)) for arm in SHAPING_ARMS}, "term": q.term,
                            "gate": q.gate, "memory_coupled_payment": q.coupled, "unit": q.unit,
                            "resets": q.resets, "two_way": q.two_way, "frontier_two_way": q.frontier_two_way,
                            "frozen_off_table": q.frozen_off_table, "while_live_depth": q.while_live_depth,
                            "family": q.family, "object_reach": q.object_reach}
                           for q in QUANTITIES],
            "finger_families": {"families": list(FAMILIES),
                                "progress": ("per_finger_P_f_start_f_minus_current_f_higher_better_start_"
                                             "the_familys_first_all_finite_running_value_of_the_episode_unpaid_seed_"
                                             "restore_install_the_state"),
                                "worst": "max_f_start_f_minus_max_f_start_f_minus_P_f",
                                "weight": "none_layout_r_the_exposure_only_a_critic_column",
                                "exposure": exposure_contract()},
            "phases": list(PHASES),
            "phase_rule": ("ladder_a_at_a0_ladder_b_from_b0_at_the_gates_row_the_bound_row_or_the_step_start_row_"
                           "for_the_start_rules_a_zero_rate_gate_closed_ladder_b_installed_unpaid_at_a0s_confirmation"),
            "object_reach": {"quantities": [q.name for q in QUANTITIES if q.object_reach]},
            "record_reset": ("a_new_episode_high_row_resets_every_B_to_its_best_of_the_rows_hold_window_values_"
                             "after_the_steps_own_payment_the_heights_unheld_values_"
                             "ineligible_only_the_resets_quantities_a_worse_finite_rebase_charged_rate_times_factor_"
                             "times_the_drop_at_the_bound_rows_rate_and_open_gate_the_steps_coupling_factor"),
            "support": ("no_guidance_while_the_object_is_unsupported_ladder_step_supported_arms_with_the_support_rule_"
                        "the_others_read_supported_on_the_table_phase_gate_rows_only_the_lift_"
                        "phase_11_to_12_none_a_centre_5mm_below_the_top_ends_the_episode_the_lift_row_guidance_but_the_"
                        "height_only_while_held"),
            "height": {"quantity": "object_height_error", "full_lift_payment": HEIGHT_PROGRESS_TOTAL,
                       "clear_m": HEIGHT_CLEAR_M,
                       "rule": ("best_so_far_abs_z_obj_centre_minus_t_over_t_minus_z_b10_lower_better_lift_rows_11_"
                                "to_12_open_from_b10s_confirmation_pending_until_then_frozen_while_not_held_physical_"
                                "s2_no_record_"
                                "reset_no_support_rule_funded_clear_"
                                "none_on_a_failure_step")},
            "approach": {"quantity": "approach_excess", "cone_rad": APPROACH_CONE_RAD,
                         "on_table": dict(TABLE_SUPPORT_RULE),
                         "rule": ("best_so_far_max_0_theta_minus_cone_of_the_reference_hands_approach_angle_on_the_"
                                  "live_object_orientation_lower_better_guidance_window_at_the_step_start_row_frozen_"
                                  "off_the_table_open_only_while_the_live_depths_record_before_the_step_gt_0_rebased_"
                                  "at_every_new_high_uncoupled_every_target_an_install_sets_B_unpaid")},
            "depth": {"quantity": "live_depth",
                      "rule": ("best_so_far_live_depth_max_0_minus_h_of_the_reference_hands_lowest_point_over_the_"
                               "table_top_at_the_live_object_pose_lower_better_guidance_window_at_the_step_start_row_"
                               "frozen_off_the_table_no_record_reset_uncoupled_every_target_separate_from_the_approach_"
                               "excess_an_install_sets_B_unpaid")},
            "table_region_level": {"rate_per_step": TABLE_REGION_RATE, "half_axes_m": list(TABLE_REGION_HALF_AXES_M),
                                   "rule": ("rate_over_1_plus_x_over_ax_pow6_plus_y_over_ay_pow6_object_root_minus_env_"
                                            "origin_guidance_window_at_the_step_start_row_supported_running_no_failure_"
                                            "no_record")},
            "arms": {name: {"layout": arm["layout"], "finger_rows": arm["finger_rows"],
                            "coupled_payment": arm["coupled_payment"], "object_reach": pays_object_reach(name),
                            "support_rule": arm["support_rule"], "fall_clawback": arm["fall_clawback"],
                            "fall_clawback_endings": list(arm.get("fall_clawback_endings", ())),
                            "fall_price": float(arm.get("fall_price", 0.0)), "table_region": arm["table_region"]}
                     for name, arm in ARMS.items()},
            "fall_clawback": ("arms_with_fall_clawback_take_back_max_0_S_S_every_reward_term_but_the_ending_prices_the_"
                              "balanced_tail_and_itself_since_the_start_or_restore_on_the_listed_endings_in_every_phase_"
                              "the_steps_ending_prices_set_to_one_fall_price_never_on_a_time_out_alone_or_a_success_"
                              "the_critic_reads_signed_S_over_100_post_lstm"),
            "recall": recall_contract_record(),
            "gate_rules": list(GATE_RULES),
            "payment": "k*max(0,B-q)_lower_or_k*max(0,q-B)_higher_then_B_the_new_best; per_control_step; no_discount",
            "pending": ("B_NaN_after_every_reset_seeded_unpaid_at_the_first_control_step_from_the_start_state_s0_"
                        "restore_installs_the_restored_values_unpaid"),
            "gates": ("closed_gate_B_follows_the_best_unpaid_K_pending_where_its_own_gate_is_closed_an_opening_pays_"
                      "only_beyond_the_best_a_zero_phase_rate_closed"),
            "guidance_window": ("row_0_through_the_layouts_guidance_window_end_row_at_the_step_start_row_h_before_lt_"
                                "the_end_row"),
            "gate_start_rules": list(GATE_START_RULES),
            "reachability_guidance": "t5s_approach_excess_and_depth_records_on_the_live_depth_12_07",
            "validity": ("palm_and_joint_values_only_of_valid_target_metrics_hold_NaN_for_a_nonfinite_force_a_failure_"
                         "step_pays_no_shaping"),
            "coupling": "payment_times_BACKGROUND_without_the_memory_q_on_the_coupled_rows",
            "background": BACKGROUND, "endings": "no_refund_no_clawback_no_terminal_settlement",
            "halted": "drop_or_overload_latch_no_payment",
            "critic": ("per_quantity_regress_behind_the_best_the_frozen_heights_current_value_B_0_pending_the_scalar_"
                       "quantities_set_bits_one_per_finger_family_the_seated_exposures_raw_the_height_clear_state"),
            "critic_columns": list(CRITIC_COLUMNS)}


__all__ = ["ARMS", "BestProgress", "CHAIN_QUANTITY", "CRITIC_COLUMNS", "EXPOSURE_COLUMN", "FAMILIES", "GATE_RULES",
           "APPROACH_QUANTITY", "DEPTH_QUANTITY", "GATE_START_RULES", "HEIGHT_CLEAR_M", "HEIGHT_PROGRESS_TOTAL", "HEIGHT_QUANTITY",
           "OTHER_PAD_QUANTITY",
           "CLAW_COLUMN",
           "TABLE_REGION_HALF_AXES_M", "TABLE_REGION_RATE", "TABLE_REGION_TERM",
           "THUMB_PAD_QUANTITY", "PAD_QUANTITY", "PHASES", "every_arm", "phase_of_row",
           "pays_object_reach", "rates_of", "SCALAR_QUANTITIES", "SHAPING_ARMS",
           "ResetSlackLog",
           "BestProgressReward", "QUANTITIES", "QUANTITY_NAMES", "Quantity", "TERMS",
           "best_progress_contract", "best_progress_of", "best_progress_reference", "gate_record",
           "guidance_rows"]
