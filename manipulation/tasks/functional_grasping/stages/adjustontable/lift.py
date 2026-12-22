"""The lift of AdjustOnTable: the object's height target, its height error on every row, the per-tick qualification of
the lift rows 11 ... 11.8 and 12 of the ladder (ladder.py; their cumulative counts are the ladder's) and the set-down edge
that releases the slip's reference.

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
  user 11-30: "用基座高度这样相对固定", "为什么不 T = 基座 + U(20, 35) cm") and fixed for the episode. The control boundary
  that confirms B10 (the final hold; the ladder event, ladder_kernel / task_state._ladder_step_reference: h reaches the
  final-hold row from below, no failure) starts the lift (start_lift): the rise T - z_obj of the object centre's TRUE
  height then (``c_rise``, the height record's normaliser) and the palm orientation then (the tilt log's reference),
  kept for the episode. Until 12-02 the lift permission C - the first control boundary whose C0 window (0.2 s at the
  final bands with reference possession, the direction condition and the same-side rule R) qualified at row 11 -
  stored them and paid a certificate (7.5); the user 12-02 removed C, C0, P and the certificate ("看看还有没有哪里有C0、
  方向条件、同侧规则，有的话都给我删掉"). Until 11-30 T = z_obj(C) + dH. The actor reads T minus its own noisy object height
  (observations.LiftCommand), the critic's copy T minus the simulated one; the windows and the height record judge the
  true centre height against the same T.
* The height error |z_obj - T| (``height_error``, every tick, NaN propagating): the best-so-far quantity
  ``object_height_error`` |z - T| / (T - z(B10)) at best_progress.HEIGHT_PROGRESS_TOTAL (15 per full rise) from B10's
  confirmation (its first value there unpaid), frozen while not held, with its hold-break claw-back (best_progress.py;
  experiment 2's height guidance, normalised). link8's rise over z_grasp (``grasp_height``, link8's height at the
  reference grasp on the table; ``rise``, ``best_rise``) is a diagnostic.
* Carried (every row): the object off the table - the existing contact-report threshold, Object/Table normal reaction
  <= 0.1 N (no literal zero contact) - and held by the hand (physical S2: any two fingers) through the carry window
  LIFT_CARRY_WINDOW_S. The hand side's (hand, arm, bracket) table contact is no condition of the carry (the user 11-26:
  the hand may rest on the table); the lift windows require the hand side off the table (its summed table force at
  most the 5 N allowance; B3's airborne holds, the user 11-27). ``lifted_off`` latches the episode's first carry (the
  continuation pool records no frame after it). The carried share clamp(1 - F / W, 0, 1) of every tick (physical S2
  and running; else 0) is the critic's column.
* No drop ending (user 11-22; the drop ending of 11-27 removed 11-28, LIFT_SUPPORT.md 0.5): a carried object falling
  back is legal, the policy may regrasp; a lift row's count is kept through it (below). The set-down edge (the user
  12-11; the put-back's detector, whose return to row 11 the user removed): after B10's confirmation (at a lift row,
  running), the object on the table (its reaction above 0.1 N) with no hand body pressing it (every hand body's object
  force at most SET_DOWN_HAND_FORCE_N) on SET_DOWN_WINDOW_S of consecutive ticks (``rest_ticks``, saturating there)
  releases the slip's reference once per uninterrupted rest - the next observation at a lift row takes it again
  (slip). Nothing else happens on that edge: no row change, no charge. Only the object out of bounds (off the table),
  the overloads and the 15 s time-out end an episode.

The lift rows (``active``: 11 ... 11.8 and 12 - B10 confirmed; ``strict`` at row 12; bound by task_state.bind_row,
rebound where the row changes):

* The per-tick qualification (the user 12-11, the cumulative lift hold; B3's airborne holds, the user 11-27): a physics
  tick from the one after B10's confirmation boundary qualifies the current row with the lift running, the hand side
  off the table, z_obj within the row's height tolerance of T and the grasp at the row's palm and pad bands (the lift
  rows 11 ... 11.8: 5.0, 4.3, 3.6, 2.9, 2.2 cm and the row's airborne palm and pad bands in the object frame,
  task_state.lift_window_grasp_now; row 12: LIFT_HEIGHT_BAND_M, 1.5 cm, and the canonical final bands,
  final_grasp_now). No steadiness condition (the user 12-11 night: "都保持在里面了我想不到她还能怎么骗分" - within the
  tolerances is the hold, as in SimToolReal; until then the object centre (until 12-11 the palm) within 1 cm of the run's
  first frame over at most 0.2 s, which vetoed every in-band tick still rising toward T and every small in-hand
  adjustment: the same actor passed row 11.2 3-4x less often than under the palm's rule).
  ``hold_ticks`` counts the consecutive qualifying ticks; ``interval_hold`` - every tick of the control step qualified
  (hold_ticks >= control_ticks) - is what the ladder reads at the boundary: a qualifying interval adds one to the
  current row's episode count, which is never reset by a break; the 12th passes the row (row 12: the final success;
  ladder.advance_reference, LadderState.pay_holds). No contact condition (the user 12-02: until then physical S2 and
  reference S2 with the direction condition at every tick); the pads' bands keep the hand on the grasp. The object may
  rest on the table with its other end (the user 11-28, LIFT_SUPPORT.md 0.4); no carried-weight share and no
  set-down veto. The rows pass one after the other (U12, the user 11-25), one row credited per interval.

The return / drop charge (the user 12-06 / 12-07: lifting is fine, a drop after a lift is not; table and lift phase alike),
judged every physics tick: "on the table" is the object's table reaction above 0.1 N (OBJECT_TABLE_CONTACT_FORCE_N, the
carry's contact), "robot contact" a hand body's object force (the safety's tick peak) or the summed arm / bracket object
force above ROBOT_CONTACT_FORCE_N (0.1 N).

* LIFTED (``lifted``) latches after LIFT_EVENT_WINDOW_S (50 ms, 12 ticks) of consecutive ticks off the table with robot
  contact (``lift_ticks``).
* RETURN: while LIFTED, 50 ms of consecutive ticks on the table (``return_ticks``; held or not) charge 1 and clear
  LIFTED (and the drop bit).
* DROP: while LIFTED, 50 ms of consecutive ticks off the table without robot contact (``drop_ticks``) charge 1 at that
  tick - not at the landing -, once per LIFTED period (``drop_charged``, cleared with LIFTED).

A run restarts when its condition breaks; only a charged RETURN clears LIFTED; a reset or restore clears everything. A
drop onto the table nets -2 (DROP, then RETURN), a fall off the table edge -1 with the out-of-bounds ending's own price.
The charges of the control step (``step_charge``, money: the reward term lift_return_drop_cost pays it at weight -1)
and per episode the RETURNs and DROPs by phase (``events``: table returns, lift returns, table drops, lift drops; the
lift phase is a lift row bound, ``active``). The lift rows' counts and the height claw-back are unchanged by it; this
charge is on top. The critic reads LIFTED (CRITIC_COLUMNS ``lifted``); the continuation pool records no frame while it is set.

The state lives in this object: it is reset at every reset and restore and is not a continuation-pool column (the pool
records no frame from B10's confirmation, the first lift-off on or while LIFTED), so every count and the object
ring start from fresh physics after a restore. The exceptions belong to the episode start, which runs before the tracker's reset: H and z_grasp (a restore
keeps the stored episode's: continuation_pool/state_codec.py restore_lift_command, user 11-20) and the target bound
from H and the episode's base height (bind_targets).
"""

from __future__ import annotations

import torch

from manipulation.tensor_rows import fill_rows, row_index

from .ladder import LIFT_TARGET_HEIGHT_RANGE_M, STRICT_HEIGHT_BAND_M
from .course.tolerances import LIFT_FULL_RISE_M

# Lift critic context columns (observations.LiftContext; raw but the H and remaining-height columns, runner_cfg): H /
# LIFT_FULL_RISE_M (the column name kept from the rise dH of 11-28 .. 11-30); "object_remaining_over_full":
# remaining_height_column, (T - z_obj) / LIFT_FULL_RISE_M of the
# simulated height clamped to [-1, 2] (0 where non-finite); the carried weight share; object off the table;
# "lift_row_count_fraction": the current ordinary lift row's (11 ... 11.8) episode count over its 12 intervals (0
# elsewhere), "strict_row_count_fraction": row 12's (0 elsewhere) - the counts pay, which the row alone does not tell the
# critic (the user 12-11; until then the consecutive window runs and the put-back's run); "slip_over_scale": the
# object's slip in the palm frame since the lift started over SLIP_SCALE_M, clipped to [0, 2] (0 before it;
# task_state.lift_slip_m). The rows themselves (the current one and the highest reached) are the critic's
# ladder_context. Until 12-02 also C and P's verification progress (removed with them); until 11-28 the load record and
# its ring's minimum. "lifted": the return / drop charge's LIFTED latch (12-07; no run columns: object_off_table, the
# critic context's hand/object force and the contact memory's possession show the live state).
CRITIC_COLUMNS = ("episode_rise_over_full", "object_remaining_over_full", "carried_weight_share",
                  "object_off_table", "lift_row_count_fraction", "strict_row_count_fraction", "slip_over_scale",
                  "lifted")
# The remaining height's clamp (in units of LIFT_FULL_RISE_M): the actor's command and the critic's columns.
REMAINING_HEIGHT_RANGE = (-1.0, 2.0)
# The set-down edge (the user 12-11; the put-back's detector of 11-28, LIFT_SUPPORT.md 0.5): after B10's confirmation the
# object on the table (its reaction above the contact threshold, 0.1 N) and every hand body's object force at most this
# [N] on every tick of the window [s].
SET_DOWN_HAND_FORCE_N = 0.1
SET_DOWN_WINDOW_S = 0.05
# The slip column's scale [m] (the drop rule (b)'s 3 cm was a termination until 11-28; the slip is a critic input now).
SLIP_SCALE_M = 0.03
# Row 12's band [m] around the object centre's height target (user 11-10: stop at the height, not "at least"; 1.5 cm
# since 11-28).
LIFT_HEIGHT_BAND_M = STRICT_HEIGHT_BAND_M
# The return / drop charge (12-07): its runs' window [s] (12 ticks at 240 Hz) and the robot contact's force [N] (a hand
# body's object force or the summed arm / bracket object force above it).
LIFT_EVENT_WINDOW_S = 0.05
ROBOT_CONTACT_FORCE_N = 0.1
# The episode's charged events by phase (LiftState.events' columns).
EVENT_COLUMNS = ("returns_table", "returns_lift", "drops_table", "drops_lift")
# A carry [s]: the held object off the table for this long - a contact hop of a few ticks is no carry. One 20 Hz control
# step (12 physics ticks) until the 60 Hz line (2026-11-15), which made it a duration: at 60 Hz a control step is 4
# ticks.
LIFT_CARRY_WINDOW_S = 0.05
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
                 control_ticks: int, set_down_window: int | None = None, event_ticks: int | None = None) -> None:
        set_down_window = carry_ticks if set_down_window is None else set_down_window
        event_ticks = carry_ticks if event_ticks is None else event_ticks
        if hold_steps <= 0 or carry_ticks <= 0 or control_ticks <= 0 or set_down_window <= 0 or event_ticks <= 0:
            raise ValueError("The lift hold, carry window, the set-down window, the return / drop window and the "
                             "control step need positive physics-step counts.")
        self.physics_dt = float(physics_dt)
        # Physics ticks of the hold (0.2 s), and the hold's control intervals (a lift row's
        # count passes it there; the critic's count columns' scale).
        self.hold_steps = int(hold_steps)
        self.hold_intervals = self.hold_steps // int(control_ticks)
        # Physics ticks of the carry window (LIFT_CARRY_WINDOW_S): the carry and the lift-off latch.
        self.carry_ticks = int(carry_ticks)
        # Physics ticks per control step (a qualifying interval: every one of them qualified).
        self.control_ticks = int(control_ticks)
        # Physics ticks of the set-down window (SET_DOWN_WINDOW_S).
        self.set_down_window = int(set_down_window)
        # Physics ticks of the return / drop runs (LIFT_EVENT_WINDOW_S), and whether the next tick is its control step's
        # first (begin_control_step; the step's charge restarts there).
        self.event_ticks = int(event_ticks)
        self._step_first = True
        zeros = torch.zeros(num_envs, device=device)
        flags = torch.zeros(num_envs, dtype=torch.bool, device=device)
        counts = torch.zeros(num_envs, dtype=torch.long, device=device)
        # The current row's flags (task_state.bind_row): the lift rows 11 ... 11.8 and 12 (B10 confirmed: the
        # qualification and the set-down edge apply), row 12 (at the final bands). The episode's lift command H [m]
        # (draw_rise: T's height above the robot base) and link8's grasp height z_grasp above the base [m] (the reset's,
        # reset.AdjustOnTableReset; the rise diagnostics).
        self.active = flags.clone()
        self.strict = flags.clone()
        self.step_rise = zeros.clone()
        self.grasp_height = zeros.clone()
        # The target T (world z [m]; bind_targets: the base + H): the rules', the critic's and the actor's; the rise
        # T - z_obj(B10) [m] at B10's confirmation (start_lift; the height record's normaliser; 0 before it).
        self.height_target = zeros.clone()
        self.c_rise = zeros.clone()
        # |z_obj - T| [m] of the latest tick (NaN propagates): the ended episode's metric.
        self.height_error = zeros.clone()
        # The set-down edge's run: consecutive ticks at a lift row (running) with the object on the table and no hand
        # force on it, saturating at set_down_window (the edge: the tick it reaches it).
        self.rest_ticks = counts.clone()
        # The slip's reference (task_state.lift_slip_m): the object's position in the palm frame at the first
        # observation of the lift (after a set-down edge: the next one), and whether it is taken.
        self.slip_reference = torch.zeros(num_envs, 3, device=device)
        self.slip_referenced = flags.clone()
        # The base orientation at B10's confirmation (start_lift) and the largest turn away from it since (recorded
        # only: user 11-10, no orientation limit during the lift; a palm-up carry would show here).
        self.reference_quat = torch.zeros(num_envs, 4, device=device)
        self.max_tilt_rad = zeros.clone()
        # link8's rise over z_grasp of the latest tick and its best carried value (diagnostics).
        self.rise = zeros.clone()
        self.best_rise = zeros.clone()
        # The qualification (the module docstring): the consecutive qualifying ticks of the current row and whether the
        # last control_ticks of them - the control step - qualified (the ladder reads it at the boundary).
        self.hold_ticks = counts.clone()
        self.interval_hold = flags.clone()
        # Table support of every episode (the carry; the critic's context and the metrics).
        self.object_off_table = flags.clone()
        self.off_table_steps = counts.clone()
        self.carried_share = zeros.clone()
        # The episode's first carry (every row; the pool records no frame after it).
        self.lifted_off = flags.clone()
        # The return / drop charge (the module docstring): LIFTED, the drop charged in its period, the runs (off the table
        # with robot contact; on the table while LIFTED; off the table without robot contact while LIFTED), the episode's
        # charged events by phase (EVENT_COLUMNS) and the control step's charge (money).
        self.lifted = flags.clone()
        self.drop_charged = flags.clone()
        self.lift_ticks = counts.clone()
        self.return_ticks = counts.clone()
        self.drop_ticks = counts.clone()
        self.events = torch.zeros(num_envs, len(EVENT_COLUMNS), device=device)
        self.step_charge = zeros.clone()
        # Episode bookkeeping for the metrics [s]: the clock and B10's confirmation (start_lift).
        self.start_time_s = zeros.clone()
        self.time_s = zeros.clone()
        # The active flag and the rise as of the last physics tick (the fused tick's copies; the ended episode's row is
        # the ladder's snapshot).
        self.episode_active = flags.clone()
        self.episode_step_rise = zeros.clone()

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset (the tracker's reset writes them in one launch): every tensor
        but the start's (_START_FIELDS, written by the episode start before this reset)."""
        return [(value, 0) for name, value in vars(self).items()
                if isinstance(value, torch.Tensor) and name not in _START_FIELDS]

    def reset(self, env_ids=None) -> None:
        ids = row_index(env_ids)
        for buffer, value in self.reset_rows():
            fill_rows(buffer, ids, value)

    def begin_control_step(self) -> None:
        """The control step's start (task_state._on_control_step_begin): its first tick restarts ``step_charge``."""
        self._step_first = True

    def return_drop_tick(self, object_table_contact: torch.Tensor, hand_object_force_n: torch.Tensor,
                         arm_object_force_n: torch.Tensor) -> None:
        """The return / drop charge's physics tick (the module docstring; lift_kernel._lift_tick the same in its launch):
        ``object_table_contact`` (N,) bool the object's table reaction above 0.1 N, ``hand_object_force_n`` (N,) the
        largest hand body's object force and ``arm_object_force_n`` (N,) the summed arm / bracket object force [N]; the
        phase is the row bound at this tick (``active``: a lift row)."""
        on_table = object_table_contact
        contact = (hand_object_force_n > ROBOT_CONTACT_FORCE_N) | (arm_object_force_n > ROBOT_CONTACT_FORCE_N)
        lifted = self.lifted
        zero = torch.zeros_like(self.return_ticks)
        self.return_ticks.copy_(torch.where(lifted & on_table, self.return_ticks + 1, zero))
        self.drop_ticks.copy_(torch.where(lifted & ~on_table & ~contact, self.drop_ticks + 1, zero))
        dropped = lifted & ~self.drop_charged & (self.drop_ticks >= self.event_ticks)
        returned = lifted & (self.return_ticks >= self.event_ticks)
        lift_phase = self.active
        phase = torch.stack((returned & ~lift_phase, returned & lift_phase, dropped & ~lift_phase,
                             dropped & lift_phase), -1)
        self.events += phase.to(self.events.dtype)
        charge = returned.to(self.step_charge.dtype) + dropped.to(self.step_charge.dtype)
        self.step_charge.copy_(charge if self._step_first else self.step_charge + charge)
        self._step_first = False
        self.drop_charged.copy_((self.drop_charged | dropped) & ~returned)
        self.return_ticks.copy_(torch.where(returned, zero, self.return_ticks))
        self.drop_ticks.copy_(torch.where(returned, zero, self.drop_ticks))
        # The latch's run (every tick) and the latch, cleared by a charged RETURN.
        self.lift_ticks.copy_(torch.where(~on_table & contact, self.lift_ticks + 1, zero))
        self.lifted.copy_((lifted & ~returned) | (self.lift_ticks >= self.event_ticks))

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

    def start_lift(self, started: torch.Tensor, object_height: torch.Tensor, base_quat: torch.Tensor) -> None:
        """The control boundary that confirms B10 (``started`` (N,) bool: h reached the final-hold row from below at this
        boundary without a failure; the ladder event's torch steps, ladder_kernel the same in its launch): the rise
        T - z_obj of the object centre's true height ``object_height`` (N,) [m] (the height record's normaliser; its
        first value there is B, unpaid: best_progress.py), the palm orientation ``base_quat`` (N, 4) (the tilt log's
        reference) and the time, kept for the episode."""
        height = object_height.to(self.height_target.dtype)
        self.c_rise.copy_(torch.where(started, self.height_target - height, self.c_rise))
        self.reference_quat.copy_(torch.where(started[:, None], base_quat.to(self.reference_quat.dtype),
                                              self.reference_quat))
        self.start_time_s.copy_(torch.where(started, self.time_s, self.start_time_s))

    def update(self, *, final_grasp_held: torch.Tensor, window_grasp_held: torch.Tensor,
               window_height_band: torch.Tensor, hand_off_table: torch.Tensor, possession: torch.Tensor,
               running: torch.Tensor, base_height: torch.Tensor, object_height: torch.Tensor, base_quat: torch.Tensor,
               object_table_contact: torch.Tensor, table_force_n: torch.Tensor,
               weight_n: torch.Tensor, hand_object_force_n: torch.Tensor, arm_object_force_n: torch.Tensor) -> None:
        """One physics tick.

        Args:
            final_grasp_held: The grasp at the canonical final bands (row 12's qualification: task_state
                .final_grasp_now), (N,) bool.
            window_grasp_held: The grasp at the current lift row's airborne palm and pad bands (task_state
                .lift_window_grasp_now: the lift rows 11 ... 11.8), (N,) bool.
            window_height_band: The current lift row's height tolerance |z_obj - T| [m] (ladder.LadderRow.window_height_m:
                5.0 ... 2.2 cm at 11 ... 11.8), (N,).
            hand_off_table: The hand side (hand, arm, bracket) off the table (its summed table force at most the
                table allowance), (N,) bool.
            possession: Physical S2 now (the carry and the carried share), (N,) bool.
            running: No drop or overload latch, (N,) bool.
            base_height: The end effector's height above the robot base [m] (fr3_link8 over fr3_link0, simulated:
                task_state.end_effector_height_m; the rise diagnostics), (N,).
            object_height: The object's simulated world height z_obj [m] (task_state.lift_object_height_m: the height
                error and the rows' height tolerances), (N,).
            base_quat: The base's (palm link's) orientation, (N, 4).
            object_table_contact: The object's table reaction above its contact threshold, (N,) bool.
            table_force_n: The object's table reaction [N] (the carried share), (N,).
            weight_n: The object's weight [N], (N,).
            hand_object_force_n: The largest hand body's object force of this tick [N] (object_safety: the set-down's
                no-hand-force condition, the return / drop charge's robot contact), (N,).
            arm_object_force_n: The summed arm / bracket object force of this tick [N] (arm_contacts.object_total: the
                return / drop charge's robot contact), (N,).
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
        # The lift (B10 confirmed: a lift row bound) of a running episode.
        lifting = self.active & running
        height = object_height.to(self.height_target.dtype)
        # The set-down edge: the run at a lift row, saturating at its window; the tick it reaches the window releases the
        # slip's reference (once per uninterrupted rest).
        resting = lifting & object_table_contact & (hand_object_force_n <= SET_DOWN_HAND_FORCE_N)
        rest = torch.where(resting, (self.rest_ticks + 1).clamp_max(self.set_down_window),
                           torch.zeros_like(self.rest_ticks))
        edge = (rest >= self.set_down_window) & (self.rest_ticks < self.set_down_window)
        self.slip_referenced &= ~edge
        self.rest_ticks.copy_(rest)
        turn = 2.0 * torch.acos((self.reference_quat * base_quat.to(self.reference_quat.dtype)).sum(-1).abs().clamp(max=1.0))
        self.max_tilt_rad.copy_(torch.where(lifting, torch.maximum(self.max_tilt_rad, turn), self.max_tilt_rad))
        # Carried through the carry window (0.05 s), at every row. A contact hop of a few ticks on a resting object is
        # no carry: with a one-tick rule the 11-10 check (logs/coupled_20261107/lift_20261110/check/
        # c1_lift1cm.chatter.txt) latched a lift-off in 20 % of the certificates whose object never left the table.
        carried_step = self.off_table_steps >= self.carry_ticks
        self.lifted_off |= carried_step
        rise = base_height.to(self.rise.dtype) - self.grasp_height
        self.rise.copy_(rise)
        # The qualification (the module docstring): the current lift row's bands and height tolerance (row 12's the
        # canonical final bands and LIFT_HEIGHT_BAND_M) and the hand side off the table; no steadiness (the user 12-11).
        gap = self.height_target - height
        self.height_error.copy_(gap.abs())
        band = torch.where(self.strict, LIFT_HEIGHT_BAND_M, window_height_band)
        grasp = torch.where(self.strict, final_grasp_held, window_grasp_held)
        qualified = lifting & hand_off_table & grasp & (gap.abs() <= band)
        self.hold_ticks.copy_(torch.where(qualified, self.hold_ticks + 1, torch.zeros_like(self.hold_ticks)))
        self.interval_hold.copy_(self.hold_ticks >= self.control_ticks)
        # link8's best carried rise.
        self.best_rise.copy_(torch.maximum(self.best_rise, torch.where(carried_step, rise, torch.zeros_like(rise))))
        # The return / drop charge.
        self.return_drop_tick(object_table_contact, hand_object_force_n, arm_object_force_n)

    def slip(self, object_in_palm: torch.Tensor) -> torch.Tensor:
        """(N,) the object's slip [m] in the palm frame since the lift started (``object_in_palm`` (N, 3) its position
        in the palm frame now): the first call at a lift row (after B10's confirmation, after a set-down edge) takes the
        reference, 0 before (the critic's column; the drop rule (b) until 11-28). Once per observation, after the
        control boundary."""
        lifting = self.active
        position = object_in_palm.to(self.slip_reference.dtype)
        newly = lifting & ~self.slip_referenced
        self.slip_reference.copy_(torch.where(newly[:, None], position, self.slip_reference))
        self.slip_referenced.copy_(lifting)
        distance = (position - self.slip_reference).norm(dim=-1)
        return torch.where(lifting, distance, torch.zeros_like(distance))

    def observation(self, object_height: torch.Tensor, slip_m: torch.Tensor, row_count: torch.Tensor) -> torch.Tensor:
        """The critic's lift context (CRITIC_COLUMNS), (N, 8), at the object's simulated world height ``object_height``
        [m], (N,) (task_state.lift_object_height_m), the slip ``slip_m`` [m], (N,) (slip) and the current lift row's
        episode count ``row_count`` (N,) int64 (ladder.LadderState.lift_count; 0 off the lift rows); every column finite
        for finite physics."""
        dtype = self.height_target.dtype
        remaining = remaining_height_column(self.height_target, object_height)
        slip = (slip_m.to(dtype) / SLIP_SCALE_M).clamp(0.0, 2.0)
        count = row_count.to(dtype) / self.hold_intervals
        zero = torch.zeros_like(count)
        columns = (self.step_rise / LIFT_FULL_RISE_M, remaining, self.carried_share, self.object_off_table,
                   torch.where(self.active & ~self.strict, count, zero), torch.where(self.strict, count, zero),
                   torch.where(torch.isfinite(slip), slip, torch.zeros_like(slip)), self.lifted)
        return torch.stack([column.to(dtype) for column in columns], dim=-1)


class LiftEventLog:
    """Metrics/lift_events/ (the user 12-07, log only): per ended training episode, the mean count of its charged RETURNs
    and DROPs by phase (LiftState.events: returns_table, returns_lift, drops_table, drops_lift) and the share of the
    episodes with at least one DROP (drop_episode_share). Device sums of the ended episodes, [sum, count] pairs with the
    same tags every update, one host transfer per drain (pooled over the ranks by the logger)."""

    TAGS = tuple(f"Metrics/lift_events/{name}" for name in EVENT_COLUMNS) + ("Metrics/lift_events/drop_episode_share",)

    def __init__(self, lift: LiftState) -> None:
        self.lift = lift
        # The tags' sums, then the episode count.
        self.sums = torch.zeros(len(self.TAGS) + 1, dtype=torch.float64, device=lift.events.device)

    def add(self, ids: torch.Tensor, weight: torch.Tensor | None = None) -> None:
        """The ended episodes of ``ids``, before the lift's reset; ``weight`` (len(ids),) float64 1 for a counted
        episode, 0 for one the solver fault ended (None: all counted); no host synchronization."""
        events = self.lift.events[ids]
        dropped = events[:, 2:].sum(-1, keepdim=True) > 0
        counted = torch.ones(ids.shape[0], dtype=torch.float64, device=events.device) if weight is None else weight
        values = torch.cat((events.to(torch.float64), dropped.to(torch.float64), torch.ones_like(counted)[:, None]), -1)
        self.sums += (values * counted[:, None]).sum(0)

    def clear(self) -> None:
        self.sums.zero_()

    def drain(self) -> dict[str, list[float]]:
        """{tag: [sum, count]} since the last drain (one host transfer)."""
        *sums, count = self.sums.cpu().tolist()
        self.clear()
        return {tag: [total, count] for tag, total in zip(self.TAGS, sums, strict=True)}


__all__ = ["CRITIC_COLUMNS", "EVENT_COLUMNS", "LIFT_CARRY_WINDOW_S", "LIFT_EVENT_WINDOW_S", "LIFT_HEIGHT_BAND_M",
           "REMAINING_HEIGHT_RANGE", "ROBOT_CONTACT_FORCE_N", "SET_DOWN_HAND_FORCE_N",
           "SET_DOWN_WINDOW_S", "SLIP_SCALE_M", "LiftEventLog", "LiftState", "remaining_height_column"]
