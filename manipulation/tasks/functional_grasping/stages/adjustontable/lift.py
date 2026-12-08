"""The lift of AdjustOnTable: the object's height target, its height error on every row, the lift rows 11 ... 11.8
and 12 of the ladder (ladder.py) and the put-back that returns an episode to row 11.

The rules (2026-11-22, user: "把高度这个引导从最开始就纳入，这样可能还反而省掉从stage11到stage13"; "也就是我们在前期有高度势函数的引导，但是我们
不把高度举到什么位置作为门槛要求。stage12才做硬性要求"; "问题是有可能他举起的时候不对在空中调整对了，我们之前是假设只能在桌面调整"; since 11-28
the final lift rule set, logs/analysis/flip_review_20261128/LIFT_SUPPORT.md section 0: "lift 的成功只看抓取把物体中心举到目标
高度并保持住；桌面可以托着物体，掉回桌面不结束回合，重新举就行"):

* The object's height z_obj: its root's simulated world z (task_state.lift_object_height_m, the one place that defines
  it; PLAN_D addendum B, user 11-26: the centre, not the lowest point).
* The lift command H (``step_rise``) ~ U(ladder.LIFT_TARGET_HEIGHT_RANGE_M, 25-35 cm), the target's height above the
  robot base, drawn once at every native episode start (draw_rise; user 11-20: "比如要抬起5cm，这个5肯定从一开始输入吧，不可能
  中途切换的啊"); a restore keeps the stored episode's, a row switch never redraws it.
* The target T (``height_target``, world z [m]; the rules', the critic's and the actor's): the episode's robot base z
  (the table-height draw's shifted base, task_state.robot_base_height_m) + H, bound at every start (bind_targets; the
  user 11-30: "用基座高度这样相对固定", "为什么不 T = 基座 + U(20, 35) cm") and fixed for the episode; the first C latches
  ``target_stored`` and stores the rise T - z_obj(C) of the object centre's TRUE height (``c_rise``, the height
  record's normaliser; a C re-earned after a put-back keeps it). Until 11-30 T = z_obj(C) + dH, a rise dH ~ U(10, 30 cm)
  above the object's height at C (the start height + dH before C). The actor reads T minus its own noisy object height
  (observations.LiftCommand), the critic's copy T minus the simulated one; the windows and the height record judge the
  true centre height against the same T. Until 11-28 the actor's command was re-anchored once after C on its own noisy
  object height (a second target ``command_height``).
* The height error |z_obj - T| (``height_error``, every tick, NaN propagating): the best-so-far quantity
  ``object_height_error`` |z - T| / (T - z(C)) at best_progress.HEIGHT_PROGRESS_TOTAL (15 per full rise) on the lift
  rows
  once T is stored, frozen while not held, with its hold-break claw-back (best_progress.py; experiment 2's height
  guidance, normalised, the single-variable control of 11-30; dcd131fc3 .. 30fc4868a a
  per-step level 0.05 max(0, 1 - |z - T| / dH) with a success time bonus, before 11-30 the level 0.015 (f - b) / (1 -
  b), before 11-29 this best-so-far, until 11-27 the height potential 6 q_w(d) on every row), with the first C's
  certificate 7.5, reads the object centre's height against T. link8's rise over z_grasp (``grasp_height``, link8's height at the reference grasp on the table;
  ``rise``, ``best_rise``) is a diagnostic.
* Carried (every row): the object off the table - the existing contact-report threshold, Object/Table normal reaction
  <= 0.1 N (no literal zero contact) - and held by the hand (physical S2: any two fingers) through the carry window
  LIFT_CARRY_WINDOW_S. The hand side's (hand, arm, bracket) table contact is no condition of the carry or C0 (the user
  11-26: the hand may rest on the table); the lift windows require the hand side off the table (its summed table force
  at most the 5 N allowance; B3's airborne holds, the user 11-27). ``lifted_off`` latches the episode's first carry
  (the continuation pool records no frame after it). The carried share clamp(1 - F / W, 0, 1) of every tick (physical
  S2 and running; else 0) is the critic's column; until 11-28 its after-C record paid (the load record, weight 3).
* No drop ending and no table-return cost (user 11-22; the drop ending of 11-27 - (b) slip over 3 cm, (c) no reference
  finger for 50 ms, -5 - removed 11-28, LIFT_SUPPORT.md 0.5): a carried object falling back is legal, the policy may
  regrasp; a broken hold restarts its row's window. The put-back (``put_back_ticks``, ``put_back``): after C at a lift
  row, the object on the table (its reaction above 0.1 N) with no hand body pressing it (every hand body's object force
  at most PUT_BACK_HAND_FORCE_N) on every tick of PUT_BACK_WINDOW_S latches ``put_back``; the next control boundary
  (the ladder event, ladder_kernel / LadderState.record) returns the episode to row 11 and revokes C (re-earned with
  C0's own 0.2 s); T, the height best-so-far and the paid rows are kept, a redone row pays nothing again. Only the
  object out of bounds (off the table), the overloads and the 15 s time-out end an episode.

The lift rows (``active``: 11 ... 11.8 and 12 - the user 11-27: B3's airborne holds, no lift-off row P since; ``strict``
at row 12; bound by task_state.bind_row, rebound where the row changes):

* C0, the preparation (0.2 s, every physics tick): the preparation bands (the final bands themselves since 11-25:
  palm 2 cm / 10 deg, pads 2 cm / 25 deg; preparation.PreparationBounds), reference-finger possession, the contact
  direction agreeing with the reference and, before C, the same-side rule R. Its window is the
  lifecycle's success hold, whose clock restarts when the episode enters row 11 (task_state.ladder_step; a put-back
  too). C0 met in the air is a C0.
* C (``certified``): the first control boundary whose current, uninterrupted C0 window qualifies. Unpaid, latched
  until a put-back revokes it; the first one stores the exact target T, every one latches the base orientation (the
  tilt log).
* P (``verified``): one entire verification window (LIFT_VERIFICATION_WINDOW_S, 50 ms) strictly after C's boundary with
  the grasp held and the object off the table - a metric since 11-27 (the user: the lift-off row and its 15 for any
  height were removed; row 11 requires the height); its logic is unchanged.
* The hold windows (``window_run``, ``strict_run``, judge_windows; B3's airborne holds, the user 11-27): from the
  physics tick after C's boundary, at each control boundary the last hold_steps physics ticks (0.2 s) - every one with
  physical S2, the hand side off the table, z_obj within the row's height tolerance of T and the grasp at the row's
  palm band (the lift rows 11 ... 11.8: 5.0, 4.3, 3.6, 2.9, 2.2 cm and the row's airborne palm band in the object frame,
  task_state.lift_window_grasp_now; row 12: LIFT_HEIGHT_BAND_M, 1.5 cm, and the canonical final band, final_grasp_now;
  the user 11-28, until then 5.0 ... 1.8 and 1 cm) - and the palm's largest 3-D distance from the window's first frame
  at most LIFT_HOLD_RADIUS_M (``window_ok``: the current lift row's pass, ``strict_ok``: row 12's, the final success).
  The object may rest on the table with its other end in every one of them (the user 11-28, LIFT_SUPPORT.md 0.4; until
  then its table reaction at most 0.1 N); no carried-weight share is required. The rows pass one after the other (U12,
  the user 11-25): entering a row restarts its run (task_state.ladder_step), so every row needs its own 0.2 s window
  after its predecessor's; the palm ring and C are kept.

The state lives in this object: it is reset at every reset and restore and is not a continuation-pool column (the pool
records no frame from C or the first lift-off on), so C, P and every window start from fresh physics after a restore.
The exceptions belong to the episode start, which runs before the tracker's reset: H and z_grasp (a restore keeps the
stored episode's: continuation_pool/state_codec.py restore_lift_command, user 11-20) and the target bound from H and
the episode's base height (bind_targets).
"""

from __future__ import annotations

import torch

from manipulation.tensor_rows import fill_rows, row_index

from .ladder import LIFT_TARGET_HEIGHT_RANGE_M, STRICT_HEIGHT_BAND_M
from .course.tolerances import LIFT_FULL_RISE_M

# Lift critic context columns (observations.LiftContext; raw but the H and remaining-height columns, runner_cfg): H /
# LIFT_FULL_RISE_M (the column name kept from the rise dH of 11-28 .. 11-30); C; "object_remaining_over_full":
# remaining_height_column, (T - z_obj) / LIFT_FULL_RISE_M of the
# simulated height clamped to [-1, 2] (0 where non-finite); the carried weight share; object off the table;
# "window_run_fraction" / "strict_run_fraction": the hold windows' runs over hold_steps, clipped to 1 (the lift rows /
# 12 pay on them, which the row and C alone do not tell the critic); "verify_progress": 1 once P is verified, else P's
# running window's ticks over its length while it qualifies, else 0 (P is a metric since 11-27); "put_back_fraction":
# the put-back run over its window, clipped to 1; "slip_over_scale": the object's slip in the palm frame since the
# current C over SLIP_SCALE_M, clipped to [0, 2] (0 without C; task_state.lift_slip_m). The rows themselves (the current
# one and the highest reached) are the critic's ladder_context. Until 11-28 also the load record and its ring's minimum.
CRITIC_COLUMNS = ("episode_rise_over_full", "certified", "object_remaining_over_full", "carried_weight_share",
                  "object_off_table", "window_run_fraction", "strict_run_fraction", "verify_progress",
                  "put_back_fraction", "slip_over_scale")
# The remaining height's clamp (in units of LIFT_FULL_RISE_M): the actor's command and the critic's columns.
REMAINING_HEIGHT_RANGE = (-1.0, 2.0)
# The put-back (the user 11-28, LIFT_SUPPORT.md 0.5): the object on the table (its reaction above the contact
# threshold, 0.1 N) and every hand body's object force at most this [N] on every tick of the window [s].
PUT_BACK_HAND_FORCE_N = 0.1
PUT_BACK_WINDOW_S = 0.05
# The slip column's scale [m] (the drop rule (b)'s 3 cm was a termination until 11-28; the slip is a critic input now).
SLIP_SCALE_M = 0.03
# The final stage's hold: the base (palm link) stays within this distance [m] of where the hold window started,
# through the hold time - lift to a height, then hold it there (user 11-10: "它可以举到不同高度然后保持0.2s"; 11-11 the
# +-1 cm position hold in place of a 0.02 m/s speed bound).
LIFT_HOLD_RADIUS_M = 0.01
# Row 12's band [m] around the object centre's height target (user 11-10: stop at the height, not "at least"; 1.5 cm
# since 11-28).
LIFT_HEIGHT_BAND_M = STRICT_HEIGHT_BAND_M
# A carry [s]: the held object off the table for this long - a contact hop of a few ticks is no carry. One 20 Hz control
# step (12 physics ticks) until the 60 Hz line (2026-11-15), which made it a duration: at 60 Hz a control step is 4
# ticks.
LIFT_CARRY_WINDOW_S = 0.05
# P's verification window [s] (N8 SPEC: "one full later control interval of 50 ms (12 physics ticks)"): whole control
# steps from a control-step start after C's boundary, decided at the boundary of its last tick. One 20 Hz control step
# until the merge with the 60 Hz line (2026-11-17), which made it the physical duration: three 60 Hz steps.
LIFT_VERIFICATION_WINDOW_S = 0.05
# The tensors that belong to the episode start (task_state.start_ladder, the reset's grasp height, the restore's lift
# command), which runs before the tracker's reset: LiftState.reset keeps them.
_START_FIELDS = ("active", "strict", "step_rise", "grasp_height", "height_target")


def remaining_height_column(target: torch.Tensor, object_height: torch.Tensor) -> torch.Tensor:
    """(T - z_obj) / LIFT_FULL_RISE_M clamped to REMAINING_HEIGHT_RANGE, 0 where not finite: the actor's lift command
    (its noisy z_obj; observations.LiftCommand) and the critic's columns (the simulated z_obj). ``target`` and
    ``object_height`` (N,) world z [m]; the torch reference of lift_kernel._lift_command."""
    remaining = (target - object_height.to(target.dtype)) / LIFT_FULL_RISE_M
    low, high = REMAINING_HEIGHT_RANGE
    return torch.where(torch.isfinite(remaining), remaining.clamp(low, high), torch.zeros_like(remaining))


class LiftState:
    def __init__(self, num_envs: int, device, physics_dt: float, hold_steps: int, carry_ticks: int,
                 verification_ticks: int, control_ticks: int, put_back_window: int | None = None) -> None:
        put_back_window = carry_ticks if put_back_window is None else put_back_window
        if (hold_steps <= 0 or carry_ticks <= 0 or verification_ticks <= 0 or control_ticks <= 0
                or put_back_window <= 0):
            raise ValueError("The lift hold, carry window, P's window, the put-back window and the control step need "
                             "positive physics-step counts.")
        if verification_ticks % control_ticks:
            # P is decided at a control boundary: a window that ends inside a control step could never be decided.
            raise ValueError(f"P's verification window ({verification_ticks} physics ticks) must be a whole number of "
                             f"control steps ({control_ticks} ticks each).")
        self.physics_dt = float(physics_dt)
        self.hold_steps = int(hold_steps)
        # Physics ticks of the carry window (LIFT_CARRY_WINDOW_S): the carry and the lift-off latch.
        self.carry_ticks = int(carry_ticks)
        # Physics ticks of P's verification window (LIFT_VERIFICATION_WINDOW_S: 12 at 240 Hz, three 60 Hz steps).
        self.verification_ticks = int(verification_ticks)
        # Physics ticks per control step (row 12's hold steps, strict_hold_steps).
        self.control_ticks = int(control_ticks)
        # Physics ticks of the put-back window (PUT_BACK_WINDOW_S).
        self.put_back_window = int(put_back_window)
        zeros = torch.zeros(num_envs, device=device)
        flags = torch.zeros(num_envs, dtype=torch.bool, device=device)
        counts = torch.zeros(num_envs, dtype=torch.long, device=device)
        # The current row's flags (task_state.bind_row): the lift rows 11 ... 11.8 and 12 (C, P and the hold windows
        # apply), row 12 (its window at the final band). The episode's lift command H [m] (draw_rise: T's height above
        # the robot base) and link8's grasp height z_grasp above the base [m] (the reset's, reset.AdjustOnTableReset;
        # the rise diagnostics).
        self.active = flags.clone()
        self.strict = flags.clone()
        self.step_rise = zeros.clone()
        self.grasp_height = zeros.clone()
        # The target T (world z [m]; bind_targets: the base + H): the rules', the critic's and the actor's; the first
        # C's
        # rise T - z_obj(C) [m] (the height record's normaliser; 0 before it).
        self.height_target = zeros.clone()
        self.c_rise = zeros.clone()
        # |z_obj - T| [m] of the latest tick (after C's store; NaN propagates): the ended episode's metric.
        self.height_error = zeros.clone()
        # C (the prepared latch; the lift windows' gate; a put-back revokes it) and whether the episode's exact target T
        # is stored (its first C; kept through a put-back).
        self.certified = flags.clone()
        self.target_stored = flags.clone()
        # The put-back: the current run of ticks with the object on the table and no hand force on it (every row), and
        # the latch the next control boundary consumes (after C at a lift row; ladder_kernel / LadderState.record).
        self.put_back_ticks = counts.clone()
        self.put_back = flags.clone()
        # The slip's reference (task_state.lift_slip_m): the object's position in the palm frame at the observation
        # after the current C, and whether it is taken.
        self.slip_reference = torch.zeros(num_envs, 3, device=device)
        self.slip_referenced = flags.clone()
        # The base orientation at C and the largest turn away from it since (recorded only: user 11-10, no orientation
        # limit during the lift; a palm-up carry would show here).
        self.reference_quat = torch.zeros(num_envs, 4, device=device)
        self.max_tilt_rad = zeros.clone()
        # link8's rise over z_grasp of the latest tick and its best carried value (diagnostics).
        self.rise = zeros.clone()
        self.best_rise = zeros.clone()
        # P: C published at an earlier boundary, the current verification window's tick count and whether every one of
        # its ticks qualified so far, and the latch.
        self.prepared_visible = flags.clone()
        self.verify_ticks = counts.clone()
        self.verify_interval_ok = flags.clone()
        self.verified = flags.clone()
        # T: whether P's interval also held at the canonical final bands (P itself qualifies at the preparation bands;
        # a relaxed P is never logged as a final-band one).
        self.verify_final_ok = flags.clone()
        self.verified_final = flags.clone()
        # The final stage's hold windows (SPEC_final_split 1): the runs of consecutive qualifying ticks - row 11's (the
        # canonical final grasp held off the table) and row 12's (the same with z_obj within LIFT_HEIGHT_BAND_M of the
        # target) -, the palm positions of the last hold_steps ticks (a ring; the window's first frame is the oldest)
        # and the latest control boundary's verdicts on the last hold_steps ticks.
        self.window_run = counts.clone()
        self.strict_run = counts.clone()
        self.palm_window = torch.zeros(num_envs, self.hold_steps, 3, device=device)
        self._palm_slot = 0
        self.window_ok = flags.clone()
        self.strict_ok = flags.clone()
        # Table support of every episode (the carry; the critic's context and the metrics).
        self.object_off_table = flags.clone()
        self.off_table_steps = counts.clone()
        self.carried_share = zeros.clone()
        # The episode's first carry (every row; the pool records no frame after it).
        self.lifted_off = flags.clone()
        # Episode bookkeeping for the metrics [s].
        self.certificate_time_s = zeros.clone()
        self.verified_time_s = zeros.clone()
        self.success_time_s = zeros.clone()
        self.time_s = zeros.clone()
        # The active flag and the rise as of the last physics tick (the fused tick's copies; the ended episode's row is
        # the ladder's snapshot).
        self.episode_active = flags.clone()
        self.episode_step_rise = zeros.clone()

    def reset(self, env_ids=None) -> None:
        ids = row_index(env_ids)
        for name, value in vars(self).items():
            # The start's tensors (_START_FIELDS) were written by the episode start before this reset.
            if isinstance(value, torch.Tensor) and name not in _START_FIELDS:
                fill_rows(value, ids, 0)

    def draw_rise(self, env_ids) -> None:
        """Draw the episodes' lift command H uniformly from LIFT_TARGET_HEIGHT_RANGE_M [m], once at each native episode
        start (a restore keeps the stored episode's; row switches never redraw it)."""
        rise = self.step_rise[env_ids]
        low, high = LIFT_TARGET_HEIGHT_RANGE_M
        self.step_rise[env_ids] = low + (high - low) * torch.rand(rise.shape, device=rise.device, dtype=rise.dtype)

    def bind_targets(self, env_ids, base_height: torch.Tensor) -> None:
        """Every episode start (native and restored): the target T = the robot base's world height ``base_height`` [m],
        (len(env_ids),) (task_state.robot_base_height_m: the table-height draw's shifted base) + H, fixed for the
        episode."""
        self.height_target[env_ids] = base_height.to(self.height_target.dtype) + self.step_rise[env_ids]

    def begin_control_step(self) -> None:
        """A control step starts: a C published at the boundary before it is visible from here on (the actor has read
        that boundary's observation; this step is the first P window's first step). P's window goes on where it is
        running unbroken and short of its length; everywhere else a new one starts here for the episodes past C - a
        window broken by a failing tick restarts at this step start, never mid-step."""
        self.prepared_visible |= self.certified & self.active
        going_on = self.verify_interval_ok & (self.verify_ticks > 0) & (self.verify_ticks < self.verification_ticks)
        self.verify_ticks.copy_(torch.where(going_on, self.verify_ticks, torch.zeros_like(self.verify_ticks)))
        self.verify_interval_ok.copy_(torch.where(going_on, self.verify_interval_ok, self.prepared_visible))
        self.verify_final_ok.copy_(torch.where(going_on, self.verify_final_ok, self.prepared_visible))

    def update(self, *, certificate: torch.Tensor, grasp_held: torch.Tensor, final_grasp_held: torch.Tensor,
               window_grasp_held: torch.Tensor, window_height_band: torch.Tensor, hand_off_table: torch.Tensor,
               possession: torch.Tensor, running: torch.Tensor, base_height: torch.Tensor,
               object_height: torch.Tensor, base_quat: torch.Tensor, base_position: torch.Tensor,
               object_table_contact: torch.Tensor, table_force_n: torch.Tensor, weight_n: torch.Tensor,
               hand_object_force_n: torch.Tensor, boundary: bool) -> None:
        """One physics tick.

        Args:
            certificate: C0's window currently qualifies (terminations._success_latch: the success hold over its 0.2 s
                window, with the direction and same-side conditions at the lift rows), (N,) bool.
            grasp_held: The success hold's candidate of this tick (C0 / P's grasp at the lift rows: the preparation
                bands (T), reference possession with the direction condition), (N,) bool.
            final_grasp_held: The same grasp at the canonical final bands (row 12's window and P's final-band log; T: a
                widened predicate never reaches the hold), (N,) bool.
            window_grasp_held: The same grasp at the current lift row's airborne palm band (task_state
                .lift_window_grasp_now: the lift rows 11 ... 11.8), (N,) bool.
            window_height_band: The current lift row's height tolerance |z_obj - T| [m] (ladder.LadderRow.window_height_m:
                5.0 ... 2.2 cm at 11 ... 11.8), (N,).
            hand_off_table: The hand side (hand, arm, bracket) off the table (its summed table force at most the
                table allowance), (N,) bool.
            possession: Physical S2 now (the carry and the carried share), (N,) bool.
            running: No drop or overload latch, (N,) bool.
            base_height: The end effector's height above the robot base [m] (fr3_link8 over fr3_link0, simulated:
                task_state.end_effector_height_m; the rise diagnostics), (N,).
            object_height: The object's simulated world height z_obj [m] (task_state.lift_object_height_m: C's exact
                target, the height error and the windows' height tolerances), (N,).
            base_quat: The base's (palm link's) orientation, (N, 4).
            base_position: The base's (palm link's) position [m] in any fixed frame, (N, 3).
            object_table_contact: The object's table reaction above its contact threshold, (N,) bool.
            table_force_n: The object's table reaction [N] (the carried share), (N,).
            weight_n: The object's weight [N], (N,).
            hand_object_force_n: The largest hand body's object force of this tick [N] (object_safety: the put-back's
                no-hand-force condition), (N,).
            boundary: This is the control step's last physics tick (C and P are decided there).
        """
        self.episode_active.copy_(self.active)
        self.episode_step_rise.copy_(self.step_rise)
        self.time_s += self.physics_dt
        # Table support and the carry, every episode: the object off the table (the hand side may touch it).
        off_table = ~object_table_contact
        self.object_off_table.copy_(off_table)
        carried = off_table & possession & running
        self.off_table_steps.copy_(torch.where(carried, self.off_table_steps + 1, torch.zeros_like(self.off_table_steps)))
        share = (1.0 - table_force_n / weight_n.clamp_min(1.0e-6)).clamp(0.0, 1.0).to(self.carried_share.dtype)
        share = torch.where(possession & running, share, torch.zeros_like(share))
        self.carried_share.copy_(share)
        # C, at a control boundary whose current C0 window qualifies (the lift rows): the base orientation then for the
        # tilt log; the episode's first C stores the rise T - z_obj(C) (the object centre's true height then; the
        # height record's normaliser), a C re-earned after a put-back keeps it.
        active = self.active & running
        newly = active & certificate & ~self.certified & bool(boundary)
        height = object_height.to(self.height_target.dtype)
        self.reference_quat.copy_(torch.where(newly[:, None], base_quat.to(self.reference_quat.dtype), self.reference_quat))
        self.c_rise.copy_(torch.where(newly & ~self.target_stored, self.height_target - height, self.c_rise))
        self.target_stored |= newly
        self.certified |= newly
        self.certificate_time_s.copy_(torch.where(newly, self.time_s, self.certificate_time_s))
        # The put-back's run (every row) and its latch after C at a lift row (consumed at the next control boundary).
        resting = object_table_contact & (hand_object_force_n <= PUT_BACK_HAND_FORCE_N)
        self.put_back_ticks.copy_(torch.where(resting, self.put_back_ticks + 1, torch.zeros_like(self.put_back_ticks)))
        self.put_back |= self.certified & active & (self.put_back_ticks >= self.put_back_window)
        certified = self.certified & running
        turn = 2.0 * torch.acos((self.reference_quat * base_quat.to(self.reference_quat.dtype)).sum(-1).abs().clamp(max=1.0))
        self.max_tilt_rad.copy_(torch.where(certified, torch.maximum(self.max_tilt_rad, turn), self.max_tilt_rad))
        # Carried through the carry window (0.05 s), at every row. A contact hop of a few ticks on a resting object is
        # no carry: with a one-tick rule the 11-10 check (logs/coupled_20261107/lift_20261110/check/
        # c1_lift1cm.chatter.txt) latched a lift-off in 20 % of the certificates whose object never left the table.
        carried_step = self.off_table_steps >= self.carry_ticks
        self.lifted_off |= carried_step
        rise = base_height.to(self.rise.dtype) - self.grasp_height
        self.rise.copy_(rise)
        # After the boundary that published C: P's grasp held with the object off the table (at the preparation bands;
        # its final-band log at the canonical final bands); the hold windows' grasp, the object's table support allowed.
        after_c = self.prepared_visible & running
        trigger = after_c & off_table
        held = trigger & grasp_held
        held_p_final = trigger & final_grasp_held
        held_final = after_c & final_grasp_held
        held_window = after_c & window_grasp_held
        # P (a metric since 11-27, no row): every tick of one entire verification window after that boundary
        # (begin_control_step starts the windows at control-step starts; the window's last tick is a boundary because
        # it is whole control steps long).
        self.verify_ticks += 1
        self.verify_interval_ok &= held
        self.verify_final_ok &= held_p_final
        newly_verified = (self.verify_interval_ok & (self.verify_ticks == self.verification_ticks) & ~self.verified
                          & bool(boundary))
        self.verified |= newly_verified
        self.verified_final |= newly_verified & self.verify_final_ok
        self.verified_time_s.copy_(torch.where(newly_verified, self.time_s, self.verified_time_s))
        # The hold windows (B3's airborne holds, the user 11-27): every tick after the boundary that published C with
        # physical S2 and the hand side off the table (the object may rest on the table: 11-28) - the lift rows' with
        # z_obj within the row's height tolerance of T at the row's airborne palm band (window_run), row 12's within
        # LIFT_HEIGHT_BAND_M (1.5 cm) at the canonical final band (strict_run). A breaking tick restarts a run (a return
        # to the table and a regrasp are allowed); entering a row restarts its run (task_state.ladder_step). The palm's
        # position of every tick goes into the ring of the last hold_steps ticks; the boundary judges the window.
        gap = self.height_target - height
        self.height_error.copy_(gap.abs())
        airborne = possession & hand_off_table
        in_window = airborne & (gap.abs() <= window_height_band)
        in_band = airborne & (gap.abs() <= LIFT_HEIGHT_BAND_M)
        self.window_run.copy_(torch.where(held_window & in_window, self.window_run + 1,
                                          torch.zeros_like(self.window_run)))
        self.strict_run.copy_(torch.where(held_final & in_band, self.strict_run + 1,
                                          torch.zeros_like(self.strict_run)))
        self.palm_window[:, self._palm_slot] = base_position.to(self.palm_window.dtype)
        self._palm_slot = (self._palm_slot + 1) % self.hold_steps
        if boundary:
            self.judge_windows()
        # link8's best carried rise.
        self.best_rise.copy_(torch.maximum(self.best_rise, torch.where(carried_step, rise, torch.zeros_like(rise))))

    def apply_put_back(self, applied: torch.Tensor) -> None:
        """The control boundary's put-back (the torch steps of ladder_kernel's; ``applied`` (N,) bool: the ladder
        returned these episodes to row 11): C and its publication revoked (C0 re-earns it with its own 0.2 s), the
        slip's reference released; T, the height best-so-far and the paid rows stay. Every latch is consumed."""
        self.certified &= ~applied
        self.prepared_visible &= ~applied
        self.slip_referenced &= ~applied
        self.put_back.zero_()

    def slip(self, object_in_palm: torch.Tensor) -> torch.Tensor:
        """(N,) the object's slip [m] in the palm frame since the current C (``object_in_palm`` (N, 3) its position in
        the palm frame now): the first call after C takes the reference, 0 without C (the critic's column; the drop
        rule (b) until 11-28). Once per observation, after the control boundary."""
        lifting = self.certified & self.active
        position = object_in_palm.to(self.slip_reference.dtype)
        newly = lifting & ~self.slip_referenced
        self.slip_reference.copy_(torch.where(newly[:, None], position, self.slip_reference))
        self.slip_referenced.copy_(lifting)
        distance = (position - self.slip_reference).norm(dim=-1)
        return torch.where(lifting, distance, torch.zeros_like(distance))

    def judge_windows(self) -> None:
        """At a control boundary (after its tick): the verdicts on the last hold_steps physics ticks (0.2 s) - row 11's
        window when every one of them qualified (window_run) and the palm's largest 3-D distance from the window's
        first frame is at most LIFT_HOLD_RADIUS_M, row 12's when they also held the height (strict_run) - and the first
        success's time. The torch reduction both lift-tick paths share (lift_kernel.LiftTickKernel calls it)."""
        oldest = self.palm_window[:, self._palm_slot]
        steady = (self.palm_window - oldest[:, None]).norm(dim=-1).amax(dim=-1) <= LIFT_HOLD_RADIUS_M
        self.window_ok.copy_((self.window_run >= self.hold_steps) & steady)
        self.strict_ok.copy_((self.strict_run >= self.hold_steps) & steady)
        first_success = self.success_now & (self.success_time_s <= 0.0)
        self.success_time_s.copy_(torch.where(first_success, self.time_s, self.success_time_s))

    def strict_hold_steps(self, cap: int) -> torch.Tensor:
        """(N,) int64 row 12's hold progress at this control boundary (ladder.LadderState.pay_strict_hold): the whole
        control steps of the current strict run (``strict_run`` // control_ticks, at most ``cap``) where the palm stayed
        within LIFT_HOLD_RADIUS_M of the run's first frame on every tick of the run (of its last hold_steps ticks once
        longer: judge_windows' steadiness), else 0. A run of hold_steps steady ticks is the window strict_ok judges."""
        span = self.strict_run.clamp(0, self.hold_steps)
        slots = torch.arange(self.hold_steps, device=span.device)
        age = (self._palm_slot - 1 - slots) % self.hold_steps
        first = self.palm_window.gather(1, ((self._palm_slot - span) % self.hold_steps)[:, None, None].expand(-1, 1, 3))
        drift = torch.where(age[None] < span[:, None], (self.palm_window - first).norm(dim=-1), 0.0).amax(dim=-1)
        steps = (self.strict_run // self.control_ticks).clamp_max(cap)
        return torch.where((span > 0) & (drift <= LIFT_HOLD_RADIUS_M), steps, torch.zeros_like(steps))

    @property
    def success_now(self) -> torch.Tensor:
        """The active row's hold window at the latest control boundary (judge_windows; ``success_time_s`` logs its first
        pass): row 11's window at rows P and 11, row 12's at row 12. The ladder acknowledges the rows from window_ok /
        strict_ok themselves (ladder.advance_reference); this is a diagnostic."""
        return self.active & torch.where(self.strict, self.strict_ok, self.window_ok)

    def observation(self, object_height: torch.Tensor, slip_m: torch.Tensor) -> torch.Tensor:
        """The critic's lift context (CRITIC_COLUMNS), (N, 10), at the object's simulated world height ``object_height``
        [m], (N,) (task_state.lift_object_height_m) and the slip ``slip_m`` [m], (N,) (slip); every column finite for
        finite physics."""
        dtype = self.height_target.dtype
        remaining = remaining_height_column(self.height_target, object_height)
        verify = torch.where(self.verify_interval_ok, self.verify_ticks.to(dtype) / self.verification_ticks,
                             torch.zeros_like(remaining))
        verify = torch.where(self.verified, torch.ones_like(verify), verify)
        slip = (slip_m.to(dtype) / SLIP_SCALE_M).clamp(0.0, 2.0)
        columns = (self.step_rise / LIFT_FULL_RISE_M, self.certified, remaining, self.carried_share,
                   self.object_off_table, (self.window_run.to(dtype) / self.hold_steps).clamp(max=1.0),
                   (self.strict_run.to(dtype) / self.hold_steps).clamp(max=1.0), verify,
                   (self.put_back_ticks.to(dtype) / self.put_back_window).clamp(max=1.0),
                   torch.where(torch.isfinite(slip), slip, torch.zeros_like(slip)))
        return torch.stack([column.to(dtype) for column in columns], dim=-1)


__all__ = ["CRITIC_COLUMNS", "LIFT_CARRY_WINDOW_S", "LIFT_HEIGHT_BAND_M", "LIFT_HOLD_RADIUS_M",
           "LIFT_VERIFICATION_WINDOW_S", "PUT_BACK_HAND_FORCE_N", "PUT_BACK_WINDOW_S", "REMAINING_HEIGHT_RANGE",
           "SLIP_SCALE_M", "LiftState", "remaining_height_column"]
