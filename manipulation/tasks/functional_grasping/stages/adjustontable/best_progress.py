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
loads) - and a continuation restore installs the restored state's values unpaid (BestProgress.install; the two duration
quantities - two-way levels on their clocks since the hold-break claw-back - the restored clocks, tracker.reference_hold_run
starting at 0 and tracker.reach_duration_run a pool column; A0's pad reach its tracker.pad_reach_best). A quantity's
gate
opens its PAYMENT only: while closed, B_q keeps following the episode's best unpaid (the user 11-27: a regress made
while closed must not be paid back after the opening), so an opening (also a reopening) pays only beyond the episode's
best. K (defined on the kept rows only) is pending while its own gate (the kept rows, its patch score active) is
closed instead; closed by a support loss alone it follows its best unpaid like the others (Codex review of 7e296ca9,
#7: a pending K would pay the same rise again once the support returns).

Layout T (the user 11-30; logs/analysis/two_ladder_20261130, agreed with Codex): every quantity has one rate per phase
of its gate's row (Quantity.rates; PHASES; guidance_rows' ``rates`` table) - ladder A (the rows through the switch,
before it is confirmed) and ladder B (B0 on) -, and a phase at rate 0 closes the quantity's gate there. Both ladders:
the palm toward the reference 37.5 / m and its rotation 4 / rad (the user 11-30, from the R8 runs: arm R-noobj's palm
guidance to the reference from row 0 lifted and succeeded far better than arm R's object-surface reach - "A档是不带手指
的好一点，别用直线"); no object-directed reach in either ladder (its seven quantities at rate 0, their distances not
evaluated) and no finger term in ladder A. Both ladders within the guidance window (through the final hold, frozen off
the table; the user 11-28): the seated depth 80 / m (never reset)
and the approach excess 20 / rad (rebased at every new high, the user 11-30), the contact hold 4 - a TWO-WAY level (B3's,
``two_way``): each step pays 4 (Phi - L) and sets L = Phi, L the level paid (B), a rise paid, a fall charged back at the
same rate, no record reset, the episode's net 4 times its last settled Phi; closed (the lift rows) or unsupported it
neither pays nor charges and keeps L, the first open supported step settles at once; an install sets L = Phi unpaid -,
and the reachability duration 4 (1 s of consecutive on-table intervals with the reachability certificate); until the
switch the switch hold 2 (0.2 s). Ladder B adds the chains 2.4 / m per finger and 24 / m the worst, the pads' angles
0.48 / rad and 2.4 / rad, the joints 0.1, the direction-aware recall 4 (B3's, on the rows with the recall flag) -
installed at their current values when the switch confirms (unpaid, the finger families' start values latched there;
no rebase at that boundary; the palm's records continue and rebase at that new high). No guidance pays while the
object is unsupported in an arm with the support rule (ladder.LadderState.step_supported, geometric on the object's
centre since 11-30; layout T's arm has it) - on the table-phase gate rows only (``support_rows``) and never for the two
duration levels, whose clocks need the support to grow (a break settles at once; Codex round 7, #1). The lift phase
carries no support rule (the user 11-30: "两组都去掉以后统统去掉！"; a centre more than 5 mm below the top ends the episode:
out_of_bounds.py) and the lift-row guidance but the height pays only while the object is held (physical S2; the user
11-30: "可以"). A
new episode-high row (ladder.LadderState.step_new_high; not a re-confirmation after a put-back) resets the B of every
quantity with ``resets`` - all but the contact hold, the two duration quantities, the seven object-reach quantities,
the seated depth and the height - to its best over that row's hold window - the values of its last hold intervals, kept in a ring
(``history``; a frozen quantity's values off the table are no samples, stored NaN), on or off the table, unpaid, after
the step's own payment is settled; the money each reset reopens - the rate times |B before - B after| - is logged per
term and ended episode (``reset_slack``, ResetSlackLog: LadderReset/), and with it the reset-dependent payment: every
resetting quantity keeps a shadow record (``shadow``) updated on the same samples, gates, freezes and installs but never
rebased (its own seated-depth gate for the approach), and the term's actual payment minus the shadow's is
``reset_repaid`` (log only; the user 11-29). The lift (the user 11-30, "可以": experiment 2's height guidance,
51c00153c; the same swap as exp/fr3-liftbsf-20261130, normalised there by d4a30f14e): the best-so-far object height
error |z_obj - T| / (T - z_obj(C)) (lift.c_rise, the rise left at the first C; "这里应该高度归一化"; T = the robot
base's height + H since 11-30) at HEIGHT_PROGRESS_TOTAL (15 per full lift from the C height
to T, whatever the rise; the value capped at 1, the C height), lower better, on the lift rows 11 .. 12 (``from_lift_row``) once T is
stored (lift.LiftState.target_stored: the episode's first C; T never changes after it, a re-earned C keeps it), pending
until then and wherever its own gate is closed (its first open value becomes B unpaid: the C height pays nothing),
frozen while the object is not held (physical S2; B and the payment stay, so a put-back - no hand force, back to row 11
- keeps the record and a re-lift pays only beyond it), never reset (not at a new high, the switch or a lift row's
entry; the user: "注意最好高度刷新问题") but by its clear (the hold-break claw-back, the user 11-30: armed by a paid new
best, the first regress of HEIGHT_CLEAR_M (2.5 cm) from the record - or a put-back with a regress - returns in one lump
what the record paid above the value, B = the value, re-armed by fresh paid progress; never more than it paid since
C); a restore installs it pending (a restore starts below the lift rows, its C from fresh physics). The episode's first C pays LIFT_CERTIFICATE_PAYMENT once (its own
term). Until 11-30 (dcd131fc3 .. 30fc4868a) a per-step level 0.05 max(0, 1 - |z - T| / dH) with a success time bonus;
before that the level 0.015 (f - b) / (1 - b); before 11-29 this same best-so-far. The table region (an arm with
``table_region``: layout T's, the region-guidance arm's rule) is a per-step level of the object's position on the table
top: TABLE_REGION_RATE / (1 + (x / a_x)^6 + (y / a_y)^6) of the object's root origin (x, y) relative to the environment origin, a_x / a_y TABLE_REGION_HALF_AXES_M, in the guidance window while the object
is supported, no record (its own term). A non-finite value pays nothing and leaves B_q; a halted episode (a drop or
overload latch) pays nothing.

The table phase's two guidance quantities (the user 11-27) pay only while the object is ON THE TABLE (table_support.py:
its clearance at most 1 cm) and are FROZEN off it (``frozen_off_table``): neither B_q nor a payment moves while the
object is off the table - pending stays pending - so an improvement made in the air is paid once at the touchdown
against the pre-lift best, and a lift / set-down cycle pays nothing extra. This is distinct from a closed gate (which
keeps following the best unpaid). The seated depth D_s = max(0, gap - h) (reference_depth.seated_depth: the reference
hand's depth below the table were the object set down as it is now; lift-invariant) replaces the live depth D, which a
lift lowers and so paid for height. The approach excess also needs D_s > 0 (``while_seated_depth``), judged on the
seated depth's best before this step (the best on-table D_s so far; an install's value at a seed / restore), so the
step that lands - or turns - to D_s = 0 still pays its closing increment, and once D_s has reached 0 it never reopens
(B follows the best unpaid). Their window is judged at the step-start row (h before this boundary's confirmations,
GATE_START_RULES): the boundary that confirms the end row still pays.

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
>= 0; 0 where B_q is pending or the gate is closed; a frozen quantity's slot shows its current value, the pending
touchdown credit being B_q minus it), B_q, the set bits (one per finger family) and the reference hand's seated
exposures x_f, x_p (observations.BestProgressGap, CRITIC_COLUMNS; the current D_s and the clearance are the ladder context's). The actor
reads nothing of it.

One Warp launch per control step evaluates the exposure and every quantity, gate, payment, record reset, the lift
certificate and the table region level of every environment (_best_progress_step; its torch reference best_progress_reference, bit for bit on the CPU and CUDA:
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
from .reference_depth import APPROACH_CONE_RAD, seated_depth, seated_depth_reference
from .seated_exposure import FINGERS, exposure_contract, seated_exposure, seated_exposure_reference
from .reference_guidance import (DISTAL_NODE_COLUMNS, RECALL_LENGTH_M, KernelLaunch, ReferenceRecall,
                                 recall_contract_record)
from .table_support import ON_TABLE_CLEARANCE_F32, TABLE_SUPPORT_RULE, object_on_table

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@dataclass(frozen=True)
class Quantity:
    """One best-so-far quantity: its name, whether lower is better, its phase rates (``rates``), its reward term, its
    gate (a GATE_RULES row rule), whether its payment takes the memory coupling, its unit; whether it is frozen while
    the object is off the table (table_support.py: B_q and the payment stay), whether it pays only while the previous
    on-table seated depth is above 0 (the module docstring) and its finger family (FAMILIES; "" for a scalar quantity:
    a family's members share their start values and one set bit in the critic)."""

    name: str
    lower: bool
    rates: dict
    term: str
    gate: str
    coupled: bool
    unit: str
    frozen_off_table: bool = False
    while_seated_depth: bool = False
    family: str = ""
    # Whether a new episode-high row's record reset rebases B (the module docstring); False keeps the record: a
    # once-per-episode quantity (the loophole review 11-29).
    resets: bool = True
    # A two-way level (the user 11-29: the contact hold, B3-style) instead of a best-so-far record: B is the level L
    # paid, an open step pays rate x (value - L) of either sign and sets L = value, a closed one keeps L (no following);
    # the critic's gap column shows the unsettled value - L.
    two_way: bool = False
    # ``rates`` (the one rate table, the user 11-29): per shaping arm (ARMS; "*" every arm not named) the rates of the
    # two PHASES (ladder A, ladder B) [reward per unit]; a phase at rate 0 closes the quantity's gate there
    # (guidance_rows).
    # ``object_reach``: an object-directed reach quantity (object_reach.py; its distances evaluated only for an arm that
    # pays one).
    object_reach: bool = False


# The guidance phases of a row (the user 11-30, layout T), by the gate's row: ladder A - the rows A0 .. A10, before the
# switch is confirmed - and ladder B - B0 on (phase_of_row).
PHASES = ("A_to_the_object_and_reachability", "B_to_the_reference")


def every_arm(a: float, b: float) -> dict:
    """Quantity.rates of a quantity whose phase rates are those of every arm."""
    return {"*": (a, b)}

# The height record's payment for a full lift from the C height to T [reward per unit of |z_obj - T| / dH] (the user
# 11-30: "整段应该给多少，我认为15是一个不错的选择"; experiment 2's 40 / m paid a 10-30 cm lift 4-12; normalised, every lift pays 15;
# d4a30f14e of exp/fr3-liftbsf-20261130).
HEIGHT_PROGRESS_TOTAL = 15.0
# The height clear's regress from the record [m] (the hold-break claw-back, the user 11-30 with Codex round 6: 2.5 cm,
# about the row-11 window's half band; logs/analysis/two_ladder_20261130/codex6).
HEIGHT_CLEAR_M = 0.025



# The quantities, their rates and gates (the user 11-27 / 11-30; a typical full progress of each is worth about the old
# term's weight, the whole guidance of an episode about 15 % of the row payments). In this order the kernel evaluates
# them. Ladder A (the user 11-30): the palm toward the reference (arm R-noobj's guidance: "A档是不带手指的好一点，别用直线"),
# the object toward reachability (the seated depth and the approach excess), the contact hold and the two durations - no
# finger term, no object-directed reach; ladder B: the finger part from B0 on (the switch installs it at its current
# values, best_progress_reference), the palm, the seated depth, the approach, the contact hold and the reachability
# duration continuing through the table phase.
QUANTITIES = (
    # The palm toward the reference: the configured palm metric's straight error (palm_points: the wrist's distance, or
    # m6) - no finger detour mixed in (the user 11-27; 11-30: the straight one exactly as before) - and its rotation, in
    # both ladders (the user 11-30, as arm R-noobj's P0 / P1 on layout R).
    Quantity("palm_position_error", True, every_arm(37.5, 37.5), "palm_progress", "every_row", True, "m"),
    Quantity("palm_rotation_error", True, every_arm(4.0, 4.0), "palm_progress", "every_row", True, "rad"),
    # A0's pad reach (the user 11-30, "A0 的专门引导 没问题"; Codex round 4): while A0 is the step-start row, the thumb's
    # distal pad and the nearest other distal pad toward the object - each pad's palmar surface point to the object's
    # hull (object_reach.py; 0 once that pad carries the possession threshold) - 7.5 / m each of a new low, the first
    # value unpaid, never reset, closed once A0 is confirmed (or the start switch confirms); a restore installs the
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
    Quantity("reference_recall_direction", False, every_arm(0.0, 4.0), "reference_recall_progress", "recall_rows",
             False, "1"),
    # The finger part in ladder B (REF_ROW_RULES_v2.md 8.3): per finger f the START-RELATIVE progress P_f = D_f,0 - D_f
    # of the finger chain's rope value D_f (hand_rope.py: v3, the sum over its points), D_f,0 its value at the switch
    # (latched unpaid there; a restore's restored state), at 2.4 / m per finger and the worst-finger record R = max_f
    # D_f,0 - max_f (D_f,0 - P_f) at 24 / m; the five distal pads' link angles the same way at 0.48 / rad per finger and
    # 2.4 / rad; the 22 hand joints' error (RMS and largest) at 0.1. On the finger rows (B0 .. B10, the lift rows).
    *(Quantity(f"chain_progress_{finger}", False, every_arm(0.0, 2.4), "finger_progress", "finger_rows", True,
               "m", family="chain") for finger in FINGERS),
    Quantity("chain_progress_worst", False, every_arm(0.0, 24.0), "finger_progress", "finger_rows", True, "m",
             family="chain"),
    *(Quantity(f"pad_angle_progress_{finger}", False, every_arm(0.0, 0.48), "finger_progress", "finger_rows",
               True, "rad", family="pad_angle") for finger in FINGERS),
    Quantity("pad_angle_progress_worst", False, every_arm(0.0, 2.4), "finger_progress", "finger_rows", True,
             "rad", family="pad_angle"),
    Quantity("joint_error_rms", True, every_arm(0.0, 0.1), "finger_progress", "finger_rows", True, "rad"),
    Quantity("joint_error_max", True, every_arm(0.0, 0.1), "finger_progress", "finger_rows", True, "rad"),
    # The reference hand's seated depth D_s = max(0, gap - h) (reference_depth.seated_depth: its depth below the table
    # were the object set down as it is now; lift-invariant; on the table D_s = D; 5 cm is worth 4), in the guidance
    # window, only on the table and frozen off it (the user 11-27). Never reset: one monotone record per episode (the
    # depth rows already pay its levels; a rebase re-paid 10.5 in the B2 replay, Codex round 1).
    Quantity("seated_depth", True, every_arm(80.0, 80.0), "seated_depth_progress", "guidance_window", False, "m",
             frozen_off_table=True, resets=False),
    # The reference hand's approach outside the cone: max(0, angle - APPROACH_CONE_RAD) of its approach direction (FR3
    # link8 +z) from straight down on the object's live orientation (reference_depth.py; only the part above 100 deg
    # pays). Its own term, never combined with D_s; uncoupled; in the guidance window, only on the table (frozen off it)
    # and only while the previous on-table D_s is above 0 (the user 11-27). Rebased at every new high (the user 11-30:
    # "接触角这一块得刷新" - ladder A's dense reorientation guidance keeps pulling after each depth row; measured re-pay
    # 0.08 - 0.22 per episode, at most 16.7 - 20).
    Quantity("approach_excess", True, every_arm(20.0, 20.0), "approach_progress", "guidance_window", False,
             "rad", frozen_off_table=True, while_seated_depth=True),
    # The contact hold: Phi = G_A times the contact memory's value (q ? 1 - its 1 s grace included - : the S2 run's
    # share of 0.2 s; 0 once the grace expired), a two-way level at 4 (the user 11-29, B3-style) through the on-table
    # phase: the guidance window, judged at the step-start row; no record reset. While A0 is the step-start row its value
    # is A0's own run instead (the user 11-30 with Codex round 4): G_A times A0's count / 12 (the thumb pad and another
    # pad held; a break clears it), 1 at the boundary that confirms A0; B0 and later keep the contact memory.
    Quantity("contact_hold", False, every_arm(4.0, 4.0), "contact_hold_progress", "guidance_window", False, "1",
             resets=False, two_way=True),
    # The reachability duration (the user 11-30: "一个是参考深度满足要求的持续时间的奖励"): q = min(tau_D, 1 s) / 1 s of the run
    # tau_D of consecutive control intervals with the reachability certificate (ladder.reachable_interval: D* <= 5 mm or
    # the final grasp) and the object on the table at the boundary (an off-table interval breaks the run; Codex round
    # 2; tracker.reach_duration_run, advanced by the ladder event), worth 4 for a full 1 s - once per episode at most
    # (best-so-far). Through the table phase (guidance_window: confirming the switch forfeits none of it); uncoupled.
    # Since the hold-break claw-back (the user 11-30, "就0.2保持记录清空的那一步扣回去" / "清空的时候记得把相应的最好记录reset"): a
    # TWO-WAY level on its clock - each qualifying on-table interval pays 4 / 60, off the table the clock pauses (no
    # earning, no clear), and the interval that loses the certificate, the support or its validity clears the clock:
    # that step returns in one lump what the clock earned (at most 4) and the level restarts at 0 (re-formed, it pays
    # again: a break / re-form cycle nets 0). A restore installs the restored clock's level unpaid.
    Quantity("reach_duration", False, every_arm(4.0, 4.0), "reach_duration_progress", "guidance_window",
             False, "1", resets=False, two_way=True),
    # The switch hold duration (the user 11-29 / 11-30): q = min(tau, 0.2 s) / 0.2 s of the run tau of control
    # intervals that qualify the switch (ladder.duration_run; tracker.reference_hold_run, advanced by the ladder event
    # while the switch counts), worth 2 for a full 0.2 s - once per episode at most (best-so-far). Until the switch
    # (reference_hold_window, at the step-start row); the object resting or carried alike; uncoupled. Its best is a
    # continuation-pool column (tracker.reference_hold_best). Neither duration's record resets at a new high. Since the
    # hold-break claw-back (the user 11-30) a TWO-WAY level on its clock: a broken attempt returns its partial earnings
    # and restarts at 0, completing the switch banks the 2 (the gate closes with L kept); a restore starts the clock at
    # 0 with the ladder's counts.
    Quantity("reference_hold", False, every_arm(2.0, 0.0), "reference_hold_progress", "reference_hold_window",
             False, "1", resets=False, two_way=True),
    # The object centre's height error |z_obj - T| / dH (two-sided; lift.py's exact target T stored at the first C, the
    # true centre height, over the episode's rise dH; d4a30f14e) at HEIGHT_PROGRESS_TOTAL on the lift rows (phase B)
    # once T is stored, frozen while not held, never reset (experiment 2's height guidance, 51c00153c, normalised; the
    # module docstring). Its value is capped at 1 - the C height (T = z(C) + dH) -, so nothing below the C height
    # counts; its clear (the user
    # 11-30, the hold-break claw-back: "你举高之后突然退步也只在那一步扣分回来"): armed by a paid new best, at the first regress of
    # HEIGHT_CLEAR_M (in metres: (v - B) dH) from the record - or a put-back with a regress - one lump of the rate x (v -
    # B) (all the record paid
    # above the value, never more than it paid since C), B = v, disarmed until fresh paid progress; also unheld or
    # unsupported, never on a failure step.
    Quantity("object_height_error", True, every_arm(0.0, HEIGHT_PROGRESS_TOTAL), "height_progress", "from_lift_row",
             False, "1", resets=False),
    # K's side-aware patch score h in [0, 1] at rows 11 / 12 (reference_guidance.ReferenceKeptScore), worth at most 4.
    Quantity("reference_kept", False, every_arm(4.0, 4.0), "kept_progress", "kept_rows", False, "1"),
)
QUANTITY_NAMES = tuple(q.name for q in QUANTITIES)
# The lift certificate C, its own term (the user 11-30: "试举满足条件C的那个要不还是按照B3给7.5奖励吧刚好能把趋势先带起来"): 7.5
# once per episode at the first C, read from the sticky lift.target_stored (the boundary that stores T) and not from
# the live C, which a put-back latched on C's own boundary revokes before the ledger runs (Codex review 3 #1); a
# re-earned C after a put-back pays nothing; an install marks it paid where T is stored already; nothing on a failure
# step or halted.
LIFT_CERTIFICATE_PAYMENT = 7.5
LIFT_CERTIFICATE_TERM = "lift_certificate"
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
# The reward terms (AdjustOnTableRewardsCfg), each the sum of its quantities' payments (the certificate and the region
# level their own).
TERMS = tuple(dict.fromkeys(q.term for q in QUANTITIES)) + (LIFT_CERTIFICATE_TERM, TABLE_REGION_TERM)
HEIGHT_QUANTITY = QUANTITY_NAMES.index("object_height_error")
_APPROACH_QUANTITY = QUANTITY_NAMES.index("approach_excess")
_HOLD_QUANTITY = QUANTITY_NAMES.index("contact_hold")
REFERENCE_HOLD_QUANTITY = QUANTITY_NAMES.index("reference_hold")
REACH_DURATION_QUANTITY = QUANTITY_NAMES.index("reach_duration")
_DIRECTION_QUANTITY = QUANTITY_NAMES.index("reference_recall_direction")
_KEPT_QUANTITY = QUANTITY_NAMES.index("reference_kept")
_SEATED_QUANTITY = QUANTITY_NAMES.index("seated_depth")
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
# set bit of each scalar quantity and one per family (its members are set together), then the six exposures x_f, x_p
# (until 11-29 also the finger mask's five reference-finger bits).
SCALAR_QUANTITIES = tuple(q.name for q in QUANTITIES if not q.family)
CRITIC_COLUMNS = (tuple(f"gap_{name}" for name in QUANTITY_NAMES) + tuple(f"best_{name}" for name in QUANTITY_NAMES)
                  + tuple(f"set_{name}" for name in SCALAR_QUANTITIES)
                  + tuple(f"set_{family}_family" for family in FAMILIES)
                  + tuple(f"exposure_{finger}" for finger in FINGERS) + ("exposure_palm",)
                  + ("claw_origin_reach_duration", "claw_origin_object_height_error",
                     "claw_armed_object_height_error", "claw_funded_object_height_error"))
EXPOSURE_COLUMN = CRITIC_COLUMNS.index("exposure_thumb")
# The hold-break claw-back's state (f1b9b3e87 of exp/fr3-liftbsf-20261130): the reachability level's origin (its
# installed floor; the switch hold's is always 0), the height's origin (0 pending), its armed bit and its funded level
# (the paid part of its level, Codex round 2 on f1b9b3e87) - what the reward pays above and what a regress is charged,
# which B and the gap alone do not tell.
CLAW_COLUMN = CRITIC_COLUMNS.index("claw_origin_reach_duration")
# The gates' row rules (the one place; the user 11-27, "clean row 0"): every_row; recall_rows the layout's recall rows
# (8.2 .. 10.0; the direction-aware recall); finger_rows the arm's finger rows (ARMS); guidance_window the layout's
# guidance window, row 0 through its guidance_window_end_row (ladder.py: the final-hold row, the whole table phase, the
# user 11-28); kept_rows the layout's kept flag (11 ... 12); reference_hold_window the rows until row 8.1 is confirmed
# (the reference hold, layout R, the user 11-29 / 11-30 - ladder.duration_run counts its run in the same window; the
# reachability duration's is the guidance window since 11-30); from_lift_row the lift rows 11 ... 11.8 and 12 (the
# height error, which also needs the stored T: experiment 2's rule); a0_row the contact row A0 (the pad reach, judged
# at the step-start row: the boundary confirming A0 still pays). The phase rates close a gate further (guidance_rows).
GATE_RULES = ("every_row", "recall_rows", "finger_rows", "guidance_window", "kept_rows", "reference_hold_window",
              "from_lift_row", "a0_row")
# The rules judged at the step-start row (h before the boundary's confirmations; the user 11-27: the window's end
# includes its confirming boundary, h_before < the end row).
GATE_START_RULES = ("guidance_window", "reference_hold_window", "a0_row")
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
    """The guidance phase (PHASES index) of row id ``k`` (1-based) of ``layout``: 0 through the switch (ladder A), 1
    after it (ladder B)."""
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
_JOINT_RMS = wp.constant(QUANTITY_NAMES.index("joint_error_rms"))
_JOINT_MAX = wp.constant(QUANTITY_NAMES.index("joint_error_max"))
_KEPT = wp.constant(_KEPT_QUANTITY)
_APPROACH = wp.constant(_APPROACH_QUANTITY)
_HOLD = wp.constant(_HOLD_QUANTITY)
_REFERENCE_HOLD = wp.constant(REFERENCE_HOLD_QUANTITY)
_REACH_DURATION = wp.constant(REACH_DURATION_QUANTITY)
_SEATED = wp.constant(_SEATED_QUANTITY)
_THUMB_PAD = wp.constant(THUMB_PAD_QUANTITY)
_OTHER_PAD = wp.constant(OTHER_PAD_QUANTITY)
_HEIGHT = wp.constant(HEIGHT_QUANTITY)
_CERTIFICATE = wp.constant(TERMS.index(LIFT_CERTIFICATE_TERM))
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
    reference_height: wp.array(dtype=float), on_table_limit: float, approach_angle: wp.array(dtype=float), cone: float,
    height_target: wp.array(dtype=float), rise: wp.array(dtype=float), object_pose: wp.array2d(dtype=float),
    origins: wp.array2d(dtype=float),
    table_height: float, exposure_targets: wp.array(dtype=wp.int64), reference_palm_position: wp.array(dtype=wp.vec3),
    reference_palm_quaternion: wp.array(dtype=wp.quat), exposure_palm: wp.array(dtype=wp.vec3),
    exposure_palm_weights: wp.array(dtype=int), exposure_fingers: wp.array(dtype=wp.vec3),
    exposure_finger_weights: wp.array(dtype=int), slot_grasp: wp.array(dtype=int), per_finger: int,
    object_distance: wp.array2d(dtype=float), target_stored: wp.array(dtype=wp.bool), held: wp.array(dtype=wp.bool),
    qualified: wp.array(dtype=wp.bool), s2_run: wp.array(dtype=wp.int64),
    inverse_hold_ticks: float, hold_run: wp.array(dtype=wp.int64), hold_full: wp.int64, inverse_hold_full: float,
    reach_run: wp.array(dtype=wp.int64), reach_full: wp.int64, inverse_reach_full: float,
    reach_floor: wp.array(dtype=float), pad_best: wp.array2d(dtype=float), put_back: wp.array(dtype=wp.bool),
    height_armed: wp.array(dtype=wp.bool), height_clear: float, height_origin: wp.array(dtype=float),
    height_funded: wp.array(dtype=float), a0_run: wp.array(dtype=wp.int64), a0_row: int, a0_hold: wp.int64, inverse_a0_hold: float,
    table_force: wp.array(dtype=float), body_mass: wp.array2d(dtype=float),
    gravity: float, press_allowance: float, kept_value: wp.array(dtype=float),
    kept_active: wp.array(dtype=int), rates: wp.array2d(dtype=float), lower: wp.array(dtype=wp.bool),
    terms: wp.array(dtype=int), coupled_q: wp.array(dtype=wp.bool), frozen_q: wp.array(dtype=wp.bool),
    resets_q: wp.array(dtype=wp.bool), two_way_q: wp.array(dtype=wp.bool), seated_q: wp.array(dtype=wp.bool), start_q: wp.array(dtype=wp.bool), family_q: wp.array(dtype=int),
    switch_row: int, switch_q: wp.array(dtype=wp.bool),
    supported: wp.array(dtype=wp.bool), new_high: wp.array(dtype=wp.bool),
    row_hold: wp.array(dtype=wp.int64),
    history: wp.array3d(dtype=float), history_count: wp.array(dtype=wp.int64), certificate: float,
    certificate_paid: wp.array(dtype=wp.bool),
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
    # The switch (best_progress_reference): this boundary confirmed the switch row from below it, no failure.
    switching = bool(False)
    if install == 0:
        start_row = wp.min(int(confirmed[n] - delta_h[n]), row_gates.shape[0] - 1)
        switching = (int(confirmed[n] - delta_h[n]) < switch_row and int(confirmed[n]) >= switch_row
                     and (not failed[n]))
    nan = float(wp.nan)
    values = _vecq()
    # The seated depth D_s of the latest tick's clearance and reference-hand height (the tick's own seated_depth), the
    # table support, and the approach excess's condition: the best on-table D_s so far above 0 (pending: closed).
    seated = seated_depth(clearance[n], reference_height[n])
    on_table = object_on_table(clearance[n], on_table_limit)
    deep_before = best[n, _SEATED] > 0.0
    shadow_deep_before = shadow[n, _SEATED] > 0.0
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
    values[_SEATED] = seated
    # The approach excess: only the part beyond the cone (NaN for an unknown angle).
    excess = nan
    if wp.isfinite(approach_angle[n]):
        excess = wp.max(approach_angle[n] - cone, 0.0)
    values[_APPROACH] = excess
    values[_HOLD] = hold
    # The duration quantities q = min(tau, full) / full of their clocks (ladder.duration_run, ladder.reach_run; an
    # install: the restored clocks); the reachability level not below its installed floor (a restore's clock: only
    # progress above it is priced, an inherited clock broken and rebuilt earns and loses nothing).
    values[_REFERENCE_HOLD] = float(wp.min(hold_run[n], hold_full)) * inverse_hold_full
    reach_level = float(wp.min(reach_run[n], reach_full)) * inverse_reach_full
    if install != 0:
        reach_floor[n] = reach_level
    values[_REACH_DURATION] = wp.max(reach_level, reach_floor[n])
    values[_KEPT] = kept_value[n]
    # The height error over the episode's rise dH (NaN for dH <= 0 or non-finite: no payment), not above its origin -
    # the value its record registered at, the C value (36d195caf: the paid level above the origin, u = max(0, origin -
    # v); nothing below the C height counts, a fall below it and the climb back pay nothing).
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
    # The height clear's arming (a paid new best since C; the hold-break claw-back).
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
        if q == _KEPT:
            is_open = is_open and kept_active[n] != 0
        elif q == _HEIGHT:
            is_open = is_open and target_stored[n]
        # The shadow record's gate: the same, with its own seated-depth best.
        shadow_open = is_open
        if seated_q[q]:
            is_open = is_open and deep_before
            shadow_open = shadow_open and shadow_deep_before
        # K's and the height's values are defined where their own gates are open (whatever the support).
        defined = is_open
        # No guidance while the object is unsupported (layout R; ladder.step_supported) - in the table phase only (the
        # quantity's gate row before the lift rows; the user 11-30: "两组都去掉以后统统去掉！") and never the two duration
        # levels' (their clocks need the support to grow: a break settles at its boundary; Codex round 7, #1).
        if (install == 0 and (not supported[n]) and support_rows[rate_row] and q != _REACH_DURATION
                and q != _REFERENCE_HOLD):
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
        # The ring's sample, NaN where it is ineligible (a frozen quantity off the table).
        if install == 0:
            sample = v
            if frozen:
                sample = nan
            history[n, slot, q] = sample
        b = best[n, q]
        g = float(0.0)
        pay = float(0.0)
        gain = float(0.0)
        # K is pending where its own gate is closed; the height until T is stored (the first C), never again after it
        # (whatever closes its gate, its record follows its best unpaid: it is set once per episode); every other
        # quantity, and K closed by the support alone, follows its best unpaid.
        tracked = q != _KEPT or defined
        if q == _HEIGHT:
            tracked = target_stored[n]
        # The height's clear (the hold-break claw-back): armed, T stored, a regress of height_clear from the record or
        # a put-back with a regress - before the freezes (unheld or unsupported too); none at all on a failure step or
        # (Codex round 3 on d070e7bcd, #2).
        clear = (q == _HEIGHT and install == 0 and armed and target_stored[n] and (not failed[n]) and wp.isfinite(v) and wp.isfinite(b) and ((v - b) * rise[n] >= height_clear or (put_back[n] and v > b)))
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
            if not two_way_q[q]:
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
                if two_way_q[q]:
                    pay = rates[rate_row, q] * progress
                    b = v
                elif progress > 0.0:
                    pay = rates[rate_row, q] * progress
                    b = v
                    gain = progress
                elif progress < 0.0:
                    g = -progress
                if coupled_q[q]:
                    pay = pay * factor
                # A failure step pays nothing, coupled payments included (81d5d2346 of the sibling line).
                if install == 0 and failed[n]:
                    pay = float(0.0)
        # A paid new best of the height arms its clear.
        if q == _HEIGHT and pay > 0.0:
            armed = True
            funded = funded + gain
        # The switch installs ladder B's quantities at their current values, unpaid (no rebase; the shadow the same).
        installed = switching and switch_q[q]
        if installed:
            b = nan
            if wp.isfinite(v):
                b = v
            g = float(0.0)
            pay = float(0.0)
        # The shadow record of a resetting quantity (log only): the same update, never rebased; the payment minus the
        # shadow's is the reset-dependent payment.
        if resets_q[q] and not installed:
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
        if reset and resets_q[q] and not installed:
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
            # The step's own payment stays (settled before the rebase); the slack the rebase opens (log only).
            rebased = nan
            if is_open or tracked:
                rebased = reset_best
            if wp.isfinite(b) and wp.isfinite(rebased):
                tq = terms[q]
                slacks[tq] = slacks[tq] + rates[rate_row, q] * wp.abs(b - rebased)
            b = rebased
            g = float(0.0)
        # A two-way level's gap: its unsettled value - L (0 once settled; either sign).
        if two_way_q[q] and install == 0:
            g = float(0.0)
            if wp.isfinite(v) and wp.isfinite(b):
                g = v - b
                if lower[q]:
                    g = b - v
        best[n, q] = b
        gap[n, q] = g
        # A quantity that never resets is its own shadow (an installed one too).
        if (not resets_q[q]) or installed:
            shadow[n, q] = b
        # The critic's columns per quantity: the gap (a frozen quantity's current value instead: the pending touchdown
        # credit is B minus it; 0 where not finite), B (0 when pending) and whether B is set (a family's one bit: all
        # its members set).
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
    # The height's origin: the value its record registered at (the first after C, an install's), NaN while pending.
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
    # The claw-back's state: the reachability level's origin, the height's origin (0 pending) and its armed bit.
    critic[n, _CLAW] = reach_floor[n]
    shown_origin = float(0.0)
    if wp.isfinite(origin_now):
        shown_origin = origin_now
    critic[n, _CLAW + 1] = shown_origin
    armed_bit = float(0.0)
    if armed:
        armed_bit = float(1.0)
    critic[n, _CLAW + 2] = armed_bit
    critic[n, _CLAW + 3] = funded
    if install == 0:
        # The first C's certificate.
        if target_stored[n] and (not certificate_paid[n]) and running and (not failed[n]):
            sums[_CERTIFICATE] = sums[_CERTIFICATE] + certificate
            certificate_paid[n] = True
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
        certificate_paid[n] = target_stored[n]


def best_progress_reference(install: int, include, level, confirmed, delta_h, row_gates, coupled_rows, drop, severe,
                            excessive, failed,
                            valid, palm_position, palm_rotation, goals, target_ids,
                            covered, recall_active, recall_distance, recall_normal_distance,
                            row_fingers, row_valid, signature, direction_score, direction_valid, recall_length: float,
                            node_angle, distal, chain_value, start, joint_rms, joint_max,
                            clearance, reference_height,
                            on_table_limit: float, approach_angle, cone: float, height_target, rise, object_pose,
                            origins,
                            table_height: float, exposure_targets, reference_palm_position, reference_palm_quaternion,
                            exposure_palm, exposure_palm_weights, exposure_fingers, exposure_finger_weights,
                            slot_grasp, per_finger: int, object_distance, target_stored, held, qualified, s2_run,
                            inverse_hold_ticks: float,
                            hold_run, hold_full: int, inverse_hold_full: float,
                            reach_run, reach_full: int, inverse_reach_full: float, reach_floor, pad_best, put_back,
                            height_armed,
                            height_clear: float, height_origin, height_funded,
                            a0_run, a0_row: int, a0_hold: int, inverse_a0_hold: float, table_force, body_mass, gravity: float, press_allowance: float, kept_value,
                            kept_active, rates, lower, terms, coupled_q, frozen_q, resets_q, two_way_q, seated_q,
                            start_q,
                            family_q, switch_row: int, switch_q,
                            supported, new_high, row_hold, history,
                            history_count, certificate: float, certificate_paid,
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
    where not ``valid``); the seated depth D_s = seated_depth(``clearance``, ``reference_height``) (NaN unless both are
    finite); the approach excess max(0, ``approach_angle`` - ``cone``) (NaN for a non-finite angle); the hold G_A (q ? 1
    : s2_run / hold; where the step-start row is ``a0_row``: min(``a0_run``, ``a0_hold``) x ``inverse_a0_hold``; NaN
    for a non-finite force or weight); the reachability duration min(``reach_run``, ``reach_full``) x
    ``inverse_reach_full``, not below ``reach_floor`` (an install sets it to the restored level), and the reference
    hold min(``hold_run``, ``hold_full``) x ``inverse_hold_full`` (two-way levels on their clocks; an install the
    restored clocks); K's ``kept_value``; the height error |``height_target`` -
    ``object_pose`` z| / ``rise`` (NaN unless ``rise`` is finite and positive) not above ``height_origin`` (the value
    its record registered at, kept here; an install re-registers). The height's clear: where ``height_armed``, T
    stored and finite v, B with (v - B) ``rise`` >= ``height_clear`` [m] or ``put_back`` with v > B: return the gate row's
    rate x max(0, F - (origin - v)) of the funded level F ``height_funded`` (the paid part of its level since the last
    clear - an unpaid advance of B is never charged; Codex round 2 on f1b9b3e87; none on a failure step), F = min(F,
    origin - v),
    v) (a lump), B = v, disarmed, before the freezes; a paid height step arms it (an install disarms). A halted environment's values
    are NaN. The reference hand's seated exposure (seated_exposure.seated_exposure at the object pose over the table top
    origins_z + ``table_height`` with the ``clearance``, the target's row in ``exposure_targets``) only for the critic.
    Gates: ``row_gates`` (K, Q) at the bound row ``level - 1`` (the ``start_q`` quantities at the step-start row
    min(``confirmed`` - ``delta_h``, K - 1), ``delta_h`` the boundary's actual change of h (a put-back included;
    ladder.LadderState.step_h_delta): this boundary's confirmations do not close them yet; an install at the
    bound row; a zero phase rate is a closed gate already, guidance_rows), K also ``kept_active``, the height also
    ``target_stored``, the ``seated_q`` quantities also the seated depth's B above 0 (the best on-table D_s so far;
    pending closed), every quantity but the two durations also the object's support (``supported``; a step) where its
    gate row is a table-phase row (``support_rows``) and, on a lift row, but the height, ``held``. Per quantity: a closed gate pays
    nothing and gives gap 0; there B follows the episode's best unpaid (pending takes a finite value, then the better of
    B and the value; a non-finite value leaves B), except K and the height where their own gates (``row_gates`` and
    ``kept_active`` / ``target_stored``) are closed: pending there, and a
    ``two_way_q`` level, which keeps B (its paid level L); an install sets B to the value (NaN if not finite, and NaN for
    a closed pending one), unpaid; else (open) a finite value: B pending takes it unpaid, otherwise progress = (B - v if
    ``lower`` else v - B), pay = ``rates`` (K, Q) at the gate's row times progress and B = v where progress > 0 (a
    ``two_way_q`` level: of either sign, its gap the unsettled v - B after the step), gap = -progress where progress < 0, and the payment times the coupling factor (``background`` without the memory's q on
    the bound row's ``coupled_rows``; 0 on a ``failed`` step) for the ``coupled_q`` quantities, 0 for the others on a
    ``failed`` step. A step leaves the B of a ``frozen_q`` quantity unchanged, pays it nothing and gives it gap 0 where
    the object is not on the table (``clearance`` above ``on_table_limit``; table_support.object_on_table), and of the
    height where the object is not ``held``, whatever its gate. A step writes the values into the ring ``history`` (N, H, Q) at ``history_count`` mod H (NaN, ineligible,
    for a frozen quantity off the table); where ``new_high`` (ladder.LadderState.step_new_high) every ``resets_q``
    quantity then takes as B its best finite value of the ring's last min(``row_hold`` of the confirmed row,
    ``history_count`` + 1) entries (NaN without one; NaN where closed and not tracked), on or off the table, unpaid
    beyond this step's own payment, gap 0; ``slack`` (N, T) adds per term the sum over its quantities (in order) of the
    gate row's ``rates`` x |B before - B after| of those rebased with both finite (log only). ``shadow`` (N, Q): every
    ``resets_q`` quantity's record updated as B on the same values, gates (the seated gate on its own seated-depth
    record), freezes and installs, never rebased; ``repaid`` (N, T) adds per term the sum over its quantities of the
    payment minus the shadow's (the same rates and factors; log only); a quantity that never resets is its own shadow. ``critic`` (N, CRITIC_COLUMNS): the gaps (a frozen quantity's current value instead, 0
    where not finite), B (0 when pending), the set bits of the scalar quantities (at ``set_column``), one per family
    (``family_q`` 0 / 1: every member set) and the exposures (0 where not finite). Step only: ``rate`` (N, T) = the sum
    over each term's quantities (in order) of their payments - the certificate's term ``certificate`` where ``target_stored``
    (the first C's sticky flag), not ``certificate_paid``, running and no failure (then ``certificate_paid`` set; an install sets
    it to ``target_stored`` for the ``include`` environments); the table region's term ``region_rate`` / (1 + u^6 + w^6), u = (x - origin x) x
    ``inverse_region_x``, w = (y - origin y) x ``inverse_region_y`` of the object's root (u^6 as (u u)(u u)(u u)), where
    ``region_rows`` (K,) at the step-start row, supported, running, no failure and a finite u^6 + w^6 - times
    ``inverse_dt``, ``episode`` (N, T) += that sum and ``history_count`` + 1. The switch (a step whose boundary confirmed
    the switch row ``switch_row``: step-start h below it, the confirmed rows at or beyond it, no failure; the user 11-30
    with Codex, "S 边界无偿建立参考 best 及每指起点"): the finger families' start values latch at the current family (as an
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
    reference_hold = hold_run.clamp_max(hold_full).to(torch.float32) * inverse_hold_full
    reach_level = reach_run.clamp_max(reach_full).to(torch.float32) * inverse_reach_full
    if install:
        reach_floor.copy_(torch.where(include, reach_level, reach_floor))
    reach_duration = torch.maximum(reach_level, reach_floor)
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
    excess = torch.where(torch.isfinite(approach_angle), (approach_angle - cone).clamp_min(0.0), nan)
    seated = seated_depth_reference(clearance, reference_height)
    on_table = ~(clearance > on_table_limit)
    columns = [None] * len(QUANTITIES)
    for index, value in ((QUANTITY_NAMES.index("palm_position_error"), palm_position + metric),
                         (QUANTITY_NAMES.index("palm_rotation_error"), palm_rotation + metric),
                         (_DIRECTION_QUANTITY, direction),
                         (QUANTITY_NAMES.index("joint_error_rms"), joint_rms + metric),
                         (QUANTITY_NAMES.index("joint_error_max"), joint_max + metric), (_SEATED_QUANTITY, seated),
                         (_APPROACH_QUANTITY, excess), (_HOLD_QUANTITY, hold), (REFERENCE_HOLD_QUANTITY, reference_hold),
                         (REACH_DURATION_QUANTITY, reach_duration),
                         (_KEPT_QUANTITY, kept_value), (HEIGHT_QUANTITY, height_error),
                         (THUMB_PAD_QUANTITY, thumb_pad), (OTHER_PAD_QUANTITY, other_pad)):
        columns[index] = value
    for first, value in zip((CHAIN_QUANTITY, PAD_QUANTITY), family_values):
        columns[first:first + 6] = value.unbind(-1)
    values = torch.stack(columns, -1)
    values = torch.where(running[:, None], values, float("nan"))
    opens = gates.clone()
    opens[:, _KEPT_QUANTITY] = gates[:, _KEPT_QUANTITY] & (kept_active != 0)
    opens[:, HEIGHT_QUANTITY] = gates[:, HEIGHT_QUANTITY] & target_stored
    # The shadow record's gate: the same, with its own seated-depth best.
    shadow_opens = opens & ~(seated_q[None, :] & ~(shadow[:, _SEATED_QUANTITY] > 0.0)[:, None])
    opens = opens & ~(seated_q[None, :] & ~(best[:, _SEATED_QUANTITY] > 0.0)[:, None])
    # K's and the height's values are defined where their own gates are open (whatever the support).
    defined = opens.clone()
    if not install:
        # The support closes the gates on the table-phase gate rows only (the lift phase carries no support rule, the
        # user 11-30) and never the two duration levels' (their clocks need the support to grow; Codex round 7, #1).
        table_row = torch.where(start_q[None, :], support_rows[start_row][:, None], support_rows[row][:, None])
        durations = torch.zeros(len(QUANTITIES), dtype=torch.bool, device=opens.device)
        durations[REACH_DURATION_QUANTITY] = True
        durations[REFERENCE_HOLD_QUANTITY] = True
        held_open = supported[:, None] | ~table_row | durations[None, :]
        opens = opens & held_open
        shadow_opens = shadow_opens & held_open
        # The lift-row guidance pays only while held (the kernel's block); the height freezes instead.
        unheld = ~table_row & ~held[:, None]
        unheld[:, HEIGHT_QUANTITY] = False
        opens = opens & ~unheld
        shadow_opens = shadow_opens & ~unheld
    frozen = frozen_q[None, :] & ~on_table[:, None]
    # The height's B and payment stay while the object is not held.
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
    pay = torch.where(step & ((progress > 0.0) | two_way), row_rates * progress, 0.0)
    pay = torch.where(lost[:, None], 0.0, torch.where(coupled_q[None, :], pay * factor[:, None], pay))
    # K is pending where its own gate is closed; the height until T is stored, never again after it; every other
    # quantity, and K closed by the support alone, follows its best unpaid.
    tracked = torch.ones_like(opens)
    tracked[:, _KEPT_QUANTITY] = defined[:, _KEPT_QUANTITY]
    tracked[:, HEIGHT_QUANTITY] = target_stored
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
    clear = ((not install) & height_armed & target_stored & ~failed & torch.isfinite(h_v) & torch.isfinite(h_b) & (((h_v - h_b) * rise >= height_clear) | (put_back & (h_v > h_b))))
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
    # The switch installs ladder B's quantities at their current values, unpaid.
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
        created = torch.where(reset & torch.isfinite(new_best) & torch.isfinite(rebased),
                              row_rates * (new_best - rebased).abs(), 0.0)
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
    resetting = resets_q[None, :]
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
    # The duration quantities' bests mirrored into their continuation-pool columns (0 when pending).
    # The height's origin (the value its record registered at; an install re-registers).
    origin = torch.where(include, float("nan"), height_origin) if install else height_origin
    origin = torch.where(torch.isnan(origin) & torch.isfinite(new_best[:, HEIGHT_QUANTITY]),
                         new_best[:, HEIGHT_QUANTITY], origin)
    height_origin.copy_(torch.where(rows[:, 0], origin, height_origin))
    # The claw-back's critic columns (the kernel's).
    claw = torch.stack((reach_floor, torch.where(torch.isfinite(height_origin), height_origin, 0.0),
                        height_armed.to(critic.dtype), height_funded), -1)
    critic[:, CLAW_COLUMN:CLAW_COLUMN + 4] = torch.where(rows, claw, critic[:, CLAW_COLUMN:CLAW_COLUMN + 4])
    # A0's pad reach records (-1 when pending).
    pads = new_best[:, THUMB_PAD_QUANTITY:OTHER_PAD_QUANTITY + 1]
    pad_best.copy_(torch.where(rows, torch.where(torch.isfinite(pads), pads, -1.0), pad_best))
    if not install:
        # The first C's certificate (the kernel's block).
        certified = target_stored & ~certificate_paid & running & ~failed
        certificate_pay = torch.where(certified, torch.full_like(palm_position, certificate), 0.0)
        certificate_paid.copy_(certificate_paid | certified)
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
            if t == TERMS.index(LIFT_CERTIFICATE_TERM):
                acc = acc + certificate_pay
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
    else:
        certificate_paid.copy_(torch.where(include, target_stored, certificate_paid))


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
    if rule == "reference_hold_window":
        return [k < layout.reach_row for k in range(len(rows))]   # until the switch (ladder.duration_run)
    if rule == "a0_row":
        return [k == layout.contact_rows[0] - 1 for k in range(len(rows))]   # A0 (ladder A's contact row)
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
    row's phase_of_row; a zero rate closes the row's gate), ``switch_q`` (Q,) bool the quantities the switch installs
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
    # The phase rates (K, Q): each row's phase (ladder A through the switch, ladder B after it), the arm's rate there. A
    # zero-rate gate is closed.
    rates = [[rates_of(q, shaping_arm)[phase_of_row(k + 1, layout)] for q in QUANTITIES] for k in range(len(rows))]
    gates = [[open_ and rates[k][i] > 0.0 for k, open_ in enumerate(_rule_rows(q.gate, layout, arm))]
             for i, q in enumerate(QUANTITIES)]
    # The quantities the switch installs: closed in ladder A, open on a table row of ladder B (B0 .. B10: the finger part
    # and the recall). Not the height, whose gate opens only on the lift rows once T is stored (never refreshed by the
    # switch; the user 11-30, "注意最好高度刷新问题").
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
        # The switch row (ladder B's quantities install at its confirmation, best_progress_reference).
        self._switch_row = int(layout.reach_row)
        # The recall's target rows (the reference table: the targets and whether each is covered).
        table, _ = reference_finger_table(tracker)
        self.target_ids = table.target_ids.contiguous()
        self.covered = table.covered.contiguous()
        self.distal = torch.tensor(DISTAL_NODE_COLUMNS, dtype=torch.int32, device=device)
        # The record reset's ring buffer of the values (layout R; its depth the longest row hold) and each row's hold
        # in control intervals.
        ladder = tracker.ladder
        self.row_hold = (ladder.hold_steps * layout.table(device).hold_multiple).contiguous()
        self.history = torch.full((n, int(self.row_hold.max()), len(QUANTITIES)), float("nan"), device=device)
        self.history_count = torch.zeros(n, dtype=torch.long, device=device)
        # The lift certificate and its once-per-episode flag (reset unpaid; an install marks it paid where T is stored).
        self._certificate = f32(LIFT_CERTIFICATE_PAYMENT)
        self.certificate_paid = torch.zeros(n, dtype=torch.bool, device=device)
        # The height clear's arming (a paid new best since C; the hold-break claw-back) and its regress [m].
        self.height_armed = torch.zeros(n, dtype=torch.bool, device=device)
        self._height_clear = f32(HEIGHT_CLEAR_M)
        # The reachability level's installed floor (a restore's restored clock; 0 for a native episode) and the
        # height's origin (the value its record registered at; NaN while pending).
        self.reach_floor = torch.zeros(n, device=device)
        self.height_origin = torch.full((n,), float("nan"), device=device)
        # The height's funded level (the paid part of its level since the last clear; Codex round 2 on f1b9b3e87).
        self.height_funded = torch.zeros(n, device=device)
        self._region = (f32(TABLE_REGION_RATE), reciprocal_f32(TABLE_REGION_HALF_AXES_M[0]),
                        reciprocal_f32(TABLE_REGION_HALF_AXES_M[1]))
        # A0's pad reach distances (object_reach.py; NaN for an arm without them) and A0's run for the contact hold
        # (the ladder's A0 count of the boundary, ladder.LadderState.a0_run; its row and its hold).
        self.object_reach = None
        self.object_distance = torch.full((n, 5), float("nan"), device=device)
        self._a0 = (int(layout.contact_rows[0]) - 1, int(ladder.hold_steps), reciprocal_f32(int(ladder.hold_steps)))
        self.lower = torch.tensor([q.lower for q in QUANTITIES], dtype=torch.bool, device=device)
        self.terms = torch.tensor([TERMS.index(q.term) for q in QUANTITIES], dtype=torch.int32, device=device)
        self.coupled = torch.tensor([q.coupled for q in QUANTITIES], dtype=torch.bool, device=device)
        self.frozen = torch.tensor([q.frozen_off_table for q in QUANTITIES], dtype=torch.bool, device=device)
        self.resets = torch.tensor([q.resets for q in QUANTITIES], dtype=torch.bool, device=device)
        self.two_way = torch.tensor([q.two_way for q in QUANTITIES], dtype=torch.bool, device=device)
        # Per reward term the money the episode's record resets reopened (log only; ResetSlackLog, bound by the runner).
        self.reset_slack = torch.zeros(n, len(TERMS), device=device)
        # The shadow records that never rebase and per term the episode's reset-dependent payment (log only).
        self.shadow = torch.full((n, len(QUANTITIES)), float("nan"), device=device)
        self.reset_repaid = torch.zeros(n, len(TERMS), device=device)
        self.slack_log = None
        self.while_seated = torch.tensor([q.while_seated_depth for q in QUANTITIES], dtype=torch.bool, device=device)
        self._no_kept = torch.full((n,), float("nan"), device=device)
        self._no_kept_active = torch.zeros(n, dtype=torch.int32, device=device)
        self._no_failure = torch.zeros(n, dtype=torch.bool, device=device)
        cfg = tracker.cfg
        self._constants = (reciprocal_f32(tracker.contact_memory.hold_ticks),
                           f32(abs(env.cfg.sim.gravity[2])), f32(cfg.object_table_press_allowance_n))
        self._scalars = (f32(BACKGROUND), reciprocal_f32(float(env.step_dt)))
        # The duration quantities' 1 / full (their saturations in control intervals; ladder.REFERENCE_HOLD_FULL_S,
        # REACH_DURATION_FULL_S).
        self._hold_full_inverse = reciprocal_f32(tracker.reference_hold_full_steps)
        self._reach_full_inverse = reciprocal_f32(tracker.reach_duration_full_steps)
        self.family = torch.tensor([FAMILIES.index(q.family) if q.family else -1 for q in QUANTITIES],
                                   dtype=torch.int32, device=device)
        scalar = [q.name for q in QUANTITIES if not q.family]
        self.set_column = torch.tensor([2 * len(QUANTITIES) + scalar.index(q.name) if not q.family else -1
                                        for q in QUANTITIES], dtype=torch.int32, device=device)
        self._table_height = f32(tracker.cfg.table_surface_height_m)
        # The seated exposure's tables (the node term's, hand_nodes.HandNodeWay.exposure_tables), on first use.
        self._exposure = None
        self._cone = f32(APPROACH_CONE_RAD)
        self._on_table = ON_TABLE_CLEARANCE_F32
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

    def reset(self, env_ids=None) -> None:
        ids = row_index(env_ids)
        fill_rows(self.best, ids, float("nan"))
        fill_rows(self.start, ids, float("nan"))
        fill_rows(self.gap, ids, 0.0)
        fill_rows(self.critic, ids, 0.0)
        fill_rows(self.episode, ids, 0.0)
        fill_rows(self.reset_slack, ids, 0.0)
        fill_rows(self.shadow, ids, float("nan"))
        fill_rows(self.reset_repaid, ids, 0.0)
        fill_rows(self.seed_pending, ids, True)
        fill_rows(self.certificate_paid, ids, False)
        fill_rows(self.height_armed, ids, False)
        fill_rows(self.reach_floor, ids, 0.0)
        fill_rows(self.height_origin, ids, float("nan"))
        fill_rows(self.height_funded, ids, 0.0)
        # The two duration levels start at their clocks' 0, never pending (Codex round 7, #3: a pending level would
        # register its first value unpaid and return it at a break).
        self.best[ids, REACH_DURATION_QUANTITY] = 0.0
        self.best[ids, REFERENCE_HOLD_QUANTITY] = 0.0
        self._seed_requested = True
        self._cache_refreshed = False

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
                t.target_hand_rms_error_rad, t.target_hand_max_error_rad, t.object_clearance_m, t.target_reference_height_m, self._on_table, t.target_approach_angle_rad,
                self._cone, lift.height_target, lift.c_rise, t._asset.data.root_link_pose_w.torch,
                t._env.scene.env_origins,
                self._table_height, *self.exposure_tables(), self.object_distances(), lift.target_stored,
                t.current_possession,
                memory.qualified, memory.s2_run, self._constants[0], t.reference_hold_run, t.reference_hold_full_steps,
                self._hold_full_inverse, t.reach_duration_run, t.reach_duration_full_steps,
                self._reach_full_inverse, self.reach_floor, t.pad_reach_best, t.ladder.step_put_back,
                self.height_armed,
                self._height_clear, self.height_origin, self.height_funded, t.ladder.a0_run, *self._a0,
                t.object_table_contact_force_n,
                t._asset.data.body_mass.torch, self._constants[1], self._constants[2],
                self._no_kept if kept is None else kept.value,
                self._no_kept_active if kept is None else kept.active, r["rates"], self.lower, self.terms,
                self.coupled, self.frozen, self.resets, self.two_way, self.while_seated, r["start_gates"], self.family,
                self._switch_row, r["switch_q"], t.ladder.step_supported, t.ladder.step_new_high,
                self.row_hold, self.history,
                self.history_count, self._certificate, self.certificate_paid, r["region_rows"], r["support_rows"],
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
                                 t._get_palmar_contact_tracker().pad_contacts, t.ladder.h, t.ladder.step_h_delta)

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
        # Every selected restore, included or not, installs its two duration levels from the restored clocks and the
        # reachability level's floor (the kernel's install values; Codex round 7, #3: a lane left pending would register
        # the inherited clock unpaid and return it at a break).
        t = self.tracker
        reach = duration_level(t.reach_duration_run[ids], t.reach_duration_full_steps, self._reach_full_inverse)
        self.best[ids, REACH_DURATION_QUANTITY] = reach
        self.reach_floor[ids] = reach
        hold = duration_level(t.reference_hold_run[ids], t.reference_hold_full_steps, self._hold_full_inverse)
        self.best[ids, REFERENCE_HOLD_QUANTITY] = hold
        # Their critic columns too - the first observation of a lane the kernel's install skipped (Codex round 8, #5):
        # gap 0, B, the set bit, the reachability level's origin.
        for q, level in ((REACH_DURATION_QUANTITY, reach), (REFERENCE_HOLD_QUANTITY, hold)):
            self.critic[ids, q] = 0.0
            self.critic[ids, len(QUANTITIES) + q] = level
            self.critic[ids, 2 * len(QUANTITIES) + SCALAR_QUANTITIES.index(QUANTITY_NAMES[q])] = 1.0
        self.critic[ids, CLAW_COLUMN] = reach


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

    def add(self, ids: torch.Tensor) -> None:
        """The ended episodes of ``ids`` (the training lanes': ladder.LadderState.training_lanes), before their reset."""
        lanes = (ids < self.ledger.tracker.ladder.training_lanes).to(torch.float64)
        ledger = self.ledger
        values = torch.cat((ledger.reset_slack[ids].index_select(1, self._columns),
                            ledger.reset_repaid[ids].index_select(1, self._columns)), -1).to(torch.float64)
        self.sums += (values * lanes[:, None]).sum(0)
        self.count += lanes.sum()

    def clear(self) -> None:
        self.sums.zero_()
        self.count.zero_()

    def drain(self) -> dict[str, list[float]]:
        """{tag: [sum, count]} since the last drain (one host transfer)."""
        *sums, count = torch.cat((self.sums, self.count)).cpu().tolist()
        self.clear()
        return {tag: [total, count] for tag, total in zip(self.tags, sums, strict=True)}


def duration_level(run: torch.Tensor, full: int, inverse: float) -> torch.Tensor:
    """(M,) float32 a duration quantity's level min(run, full) / full of its clock ``run`` (M,) int64 - the kernel's
    float(min(run, full)) * ``inverse`` (the float32 reciprocal of ``full``), bit for bit."""
    return run.clamp_max(full).to(torch.float32) * inverse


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
    return {"kind": ("best_so_far_linear_raw_quantities_v9_layout_t_two_ladder_phase_rates_switch_install_record_"
                     "reset_two_durations_height_best_so_far_certificate_and_region_level"),
            "quantities": [{"name": q.name, "lower_is_better": q.lower,
                            "rates": {arm: list(rates_of(q, arm)) for arm in SHAPING_ARMS}, "term": q.term,
                            "gate": q.gate, "memory_coupled_payment": q.coupled, "unit": q.unit,
                            "frozen_off_table": q.frozen_off_table, "while_seated_depth": q.while_seated_depth,
                            "resets": q.resets, "two_way": q.two_way,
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
            "phase_rule": ("p0_row_0_p1_rows_1_to_8p1_p2_from_8p2_at_the_gates_row_the_bound_row_or_the_step_start_row_"
                           "for_the_start_rules_a_zero_rate_gate_closed"),
            "object_reach": {"quantities": [q.name for q in QUANTITIES if q.object_reach]},
            "record_reset": ("a_new_episode_high_row_resets_every_B_to_its_best_of_the_rows_hold_window_values_"
                             "unpaid_after_the_steps_own_payment_not_after_a_put_back_a_frozen_quantitys_off_table_"
                             "values_ineligible_only_the_resets_quantities_the_two_holds_keep_their_records"),
            "support": ("no_guidance_while_the_object_is_unsupported_ladder_step_supported_arms_with_the_support_rule_"
                        "the_others_read_supported_on_the_table_phase_gate_rows_only_never_the_two_durations_the_lift_"
                        "phase_11_to_12_none_a_centre_5mm_below_the_top_ends_the_episode_the_lift_row_guidance_but_the_"
                        "height_only_while_held"),
            "height": {"quantity": "object_height_error", "full_lift_payment": HEIGHT_PROGRESS_TOTAL,
                       "clear_m": HEIGHT_CLEAR_M,
                       "rule": ("best_so_far_abs_z_obj_centre_minus_t_over_t_minus_z_c_lower_better_lift_rows_11_to_12_"
                                "open_once_t_stored_pending_until_then_frozen_while_not_held_physical_s2_no_record_"
                                "reset_no_support_rule_funded_clear_"
                                "none_on_a_failure_step")},
            "lift_certificate": {"payment": LIFT_CERTIFICATE_PAYMENT,
                                 "rule": ("once_per_episode_on_the_sticky_t_stored_of_the_first_c_a_re_earned_c_"
                                          "after_a_put_back_pays_nothing_an_install_marks_it_paid_where_t_is_stored_"
                                          "running_no_failure")},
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
                              "the_steps_ending_prices_set_to_one_fall_price_never_on_a_time_out_alone_a_success_or_a_"
                              "put_back_the_critic_reads_signed_S_over_100_post_lstm"),
            "recall": recall_contract_record(),
            "gate_rules": list(GATE_RULES),
            "payment": "k*max(0,B-q)_lower_or_k*max(0,q-B)_higher_then_B_the_new_best; per_control_step; no_discount",
            "pending": ("B_NaN_after_every_reset_but_the_two_duration_levels_0_seeded_unpaid_at_the_first_control_"
                        "step_from_the_start_state_s0_restore_installs_the_restored_values_unpaid_every_selected_"
                        "restore_its_clocks_duration_levels_and_the_reach_floor"),
            "gates": ("closed_gate_B_follows_the_best_unpaid_K_pending_where_its_own_gate_is_closed_an_opening_pays_"
                      "only_beyond_the_best_a_zero_phase_rate_closed"),
            "table": {**TABLE_SUPPORT_RULE,
                      "frozen": ("off_the_table_B_and_the_payment_stay_pending_too_an_improvement_in_the_air_paid_once_"
                                 "at_the_touchdown_against_the_pre_lift_best"),
                      "seated_depth": "max_0_gap_minus_h_the_reference_hands_depth_were_the_object_set_down_now",
                      "while_seated_depth": ("open_only_while_the_seated_depths_best_before_the_step_gt_0_never_"
                                             "reopens_after_D_s_0_closed_B_follows_the_best_unpaid")},
            "guidance_window": ("row_0_through_the_layouts_guidance_window_end_row_at_the_step_start_row_h_before_lt_"
                                "the_end_row"),
            "gate_start_rules": list(GATE_START_RULES),
            "reach_duration": ("two_way_level_q_min_tau_1s_over_1s_rate_4_tau_the_clock_of_reachable_intervals_d_star_"
                               "le_5mm_or_f_supported_clear_extended_only_resting_on_the_table_every_tick_else_paused_"
                               "reset_by_a_failing_interval_in_the_air_too_through_the_guidance_window_not_below_its_"
                               "installed_floor_the_clock_a_continuation_pool_column"),
            "reference_hold": ("two_way_level_q_min_tau_0p2s_over_0p2s_rate_2_tau_the_run_of_control_intervals_"
                               "qualifying_the_switch_while_it_counts_in_ladder_a_reset_by_a_non_qualifying_interval_0_"
                               "at_a_restore"),
            "validity": ("palm_and_joint_values_only_of_valid_target_metrics_hold_NaN_for_a_nonfinite_force_a_failure_"
                         "step_pays_no_shaping"),
            "coupling": "payment_times_BACKGROUND_without_the_memory_q_on_the_coupled_rows",
            "background": BACKGROUND, "endings": "no_refund_no_clawback_no_terminal_settlement",
            "halted": "drop_or_overload_latch_no_payment",
            "critic": ("per_quantity_regress_behind_the_best_a_frozen_quantitys_current_value_B_0_pending_the_scalar_"
                       "quantities_set_bits_one_per_finger_family_the_seated_exposures_raw"),
            "critic_columns": list(CRITIC_COLUMNS)}


__all__ = ["ARMS", "BestProgress", "CHAIN_QUANTITY", "CRITIC_COLUMNS", "EXPOSURE_COLUMN", "FAMILIES", "GATE_RULES",
           "GATE_START_RULES", "HEIGHT_CLEAR_M", "HEIGHT_PROGRESS_TOTAL", "HEIGHT_QUANTITY", "LIFT_CERTIFICATE_PAYMENT",
           "LIFT_CERTIFICATE_TERM", "OTHER_PAD_QUANTITY", "REACH_DURATION_QUANTITY",
           "CLAW_COLUMN", "REFERENCE_HOLD_QUANTITY",
           "TABLE_REGION_HALF_AXES_M", "TABLE_REGION_RATE", "TABLE_REGION_TERM",
           "THUMB_PAD_QUANTITY", "PAD_QUANTITY", "PHASES", "every_arm", "phase_of_row",
           "pays_object_reach", "rates_of", "SCALAR_QUANTITIES", "SHAPING_ARMS",
           "ResetSlackLog",
           "BestProgressReward", "QUANTITIES", "QUANTITY_NAMES", "Quantity", "TERMS",
           "best_progress_contract", "best_progress_of", "best_progress_reference", "duration_level", "gate_record",
           "guidance_rows"]
