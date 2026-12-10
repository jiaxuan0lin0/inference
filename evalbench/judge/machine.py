"""The judge's state machines: the repository's AdjustOnTable task state, run on the judge's shim environment.

Two machines judge the same state stream (FINAL_PLAN sections 2.1 / 2.2; the user 2026-11-29: the endpoint judge is the
formal success, the native ladder a diagnostic and the training's own rule):

* ``native`` - the checkpoint's ladder exactly as training ran it (``AdjustOnTableTaskState`` with the checkpoint's
  shaping arm - arm T for a method without a checkpoint -, layout T since schema 144: ladder A - A0 the thumb's and
  another finger's distal pads loaded 0.2 s, A1-A9 the effective reference depth D* (the live depth with the palm in
  band 8, else max(live, seated - 1 mm)) within band j, the switch A10 (D* <= 5 mm held, or the final grasp) - and
  ladder B - B0 reference S2 (a start already reachable), B1-B9 palm band j and the five pads, B10 the final hold
  (reference S2) -, then the lift rows 11 ... 11.8 with C at row 11 and the strict row 12; the table phase with the
  geometric support rule, the lift phase without one (a centre 5 mm below the top at any tick ends the episode: the
  out-of-bounds fall rule); the lift state machine, put-back, out of bounds and the 15 s time-out). Its success is the
  training's: the strict row 12 confirmed on a step without a failure (task_state.ladder_step,
  ladder.LadderState.step_final);
* ``endpoint`` - one fixed rule for every method (arm T's task state, core.types.ENDPOINT_JUDGE_ARM) with the
  intermediate rows removed: the episode sits at row 11 from its start, so
  C0 (the final palm / pad bands, reference possession with the direction condition and, before C, the same-side rule,
  0.2 s) can be met at any time, and the strict row 12 window (48 ticks: physical S2, reference possession and
  direction, the final bands, the hand side off the table, |z_obj - T| <= 1.5 cm, palm drift <= 1 cm) confirms the
  success directly - without the lift rows 11.2 ... 11.8. T = the robot base's height + H, the episode's (EpisodeSpec.
  lift_height_m), bound at the start and fixed for the episode (lift.LiftState.bind_targets; until schema 149 z_obj(C)
  + dH). Put-back (back to C0), the overloads, out of bounds and the time-out are the native ones. Two changes to the
  native machine make it, both through the repository's own code paths: the ladder starts at h0 = the final-hold row
  (row 11 current) and the row table's ``strict_from_h`` is the row before row 11, so ``ladder.advance_reference``
  confirms the strict row from row 11 on ``strict_ok`` and never a lift row (its window branch is empty).

Overloads (evaluation protocol v2, the user 2026-11-30): in both machines an overload is a measured event, not a
termination - the episode goes on. ``OverloadRecord`` measures, per physics tick, the hand-table force (the largest
hand / arm / bracket body's normal force on the table) and the hand-object force (the largest hand body's on the
object) against the training's former per-body limits (core/constants.py: 25 N sustained over 1/48 s, i.e. 5 ticks at
240 Hz, or 45 N at once; a non-finite sample counts as an instant event) and keeps per episode the peaks, the time at or
above 25 N, the sustained and instant event counts per partner, the first event's time and ``overload_free``. The
task state's own overload latches (its contact safety) are cleared on every tick right after the safety's update, so
no decision of either machine sees an overload; the soft costs and the safety's other state run unchanged.

Every tick runs the task state's torch reference steps (``_fused_tick_kernels`` off: the CPU path; the same on CUDA,
whose fused kernels the repository checks bit for bit against these steps). What the judge's subclass changes is only
the IsaacLab plumbing: the hand contact view and the arm monitor read the judge's contact streams, the reward-side
meters and the episode metrics are off, the lift command H is the episode specification's instead of a draw, and the
overloads are recorded instead of latched (the reward-only table force cost, stages/adjustontable/table_force_cost.py,
samples the judged table forces unchanged and feeds nothing the judge reads).
"""
from __future__ import annotations

import dataclasses
import math

import torch

from manipulation.tasks.functional_grasping.core.constants import (
    HAND_OBJECT_INSTANT_LIMIT_N,
    HAND_OBJECT_SUSTAINED_LIMIT_N,
    HAND_TABLE_INSTANT_LIMIT_N,
    HAND_TABLE_SUSTAINED_LIMIT_N,
    SUSTAINED_LIMIT_WINDOW_S,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import duration_to_physics_steps
from manipulation.tasks.functional_grasping.stages.adjustontable.task_state import AdjustOnTableTaskState
from manipulation.tensor_rows import fill_rows, row_index

from evalbench.core.types import ENDPOINT_JUDGE_ARM

from .shim import ArmContacts

MACHINE_KINDS = ("endpoint", "native")
PARTNERS = ("table", "object")


class OverloadRecord:
    """The episode's overload events per lane (module docstring), from the per-body forces the contact safety judged
    on a tick: ``table`` (N, B) every hand / arm / bracket body's table force, ``object`` (N, B) every body's object
    force (the arm / bracket columns zero). Per partner p: ``peak_n[p]`` the largest force, ``above_s[p]`` the time at
    or above the sustained force, ``sustained[p]`` / ``instant[p]`` the event counts (a sustained event: a run of
    ``window`` consecutive ticks at or above the sustained force, counted once per run when it reaches the window; an
    instant event: a tick at or above the instant force - or non-finite - after one below it); ``first_s`` the end time
    of the tick of the episode's first event (+inf without one). Tensor steps only, no host synchronisation."""

    LIMITS = {"table": (HAND_TABLE_SUSTAINED_LIMIT_N, HAND_TABLE_INSTANT_LIMIT_N),
              "object": (HAND_OBJECT_SUSTAINED_LIMIT_N, HAND_OBJECT_INSTANT_LIMIT_N)}

    def __init__(self, num_envs: int, device, physics_dt: float) -> None:
        self.dt = float(physics_dt)
        self.window = duration_to_physics_steps(SUSTAINED_LIMIT_WINDOW_S, self.dt)
        f = lambda dtype, value=0: torch.full((num_envs,), value, dtype=dtype, device=device)  # noqa: E731
        self.peak_n = {p: f(torch.float32) for p in PARTNERS}
        self.above_s = {p: f(torch.float32) for p in PARTNERS}
        self.sustained = {p: f(torch.long) for p in PARTNERS}
        self.instant = {p: f(torch.long) for p in PARTNERS}
        self.run = {p: f(torch.long) for p in PARTNERS}
        self.instant_now = {p: f(torch.bool, False) for p in PARTNERS}
        self.ticks = f(torch.long)
        self.first_s = f(torch.float32, math.inf)

    def reset(self, ids) -> None:
        for p in PARTNERS:
            for values in (self.peak_n, self.above_s, self.sustained, self.instant, self.run, self.instant_now):
                fill_rows(values[p], ids, 0)
        fill_rows(self.ticks, ids, 0)
        fill_rows(self.first_s, ids, math.inf)

    def tick(self, table: torch.Tensor, obj: torch.Tensor) -> None:
        self.ticks += 1
        event = torch.zeros_like(self.instant_now["table"])
        for p, forces in zip(PARTNERS, (table, obj)):
            sustained_n, instant_n = self.LIMITS[p]
            invalid = ~torch.isfinite(forces).all(dim=1)
            peak = torch.nan_to_num(forces, nan=0.0, posinf=instant_n, neginf=0.0).clamp_min(0.0).amax(dim=1)
            above = peak >= sustained_n
            self.peak_n[p].copy_(torch.maximum(self.peak_n[p], peak.to(self.peak_n[p].dtype)))
            self.above_s[p] += above.to(self.above_s[p].dtype) * self.dt
            run = torch.where(above, self.run[p] + 1, 0)
            self.run[p].copy_(run)
            instant = invalid | (peak >= instant_n)
            sustained_event, instant_event = run == self.window, instant & ~self.instant_now[p]
            self.instant_now[p].copy_(instant)
            self.sustained[p] += sustained_event
            self.instant[p] += instant_event
            event |= sustained_event | instant_event
        self.first_s.copy_(torch.where(event & torch.isinf(self.first_s), self.ticks * self.dt, self.first_s))

    def seen(self, partner: str) -> torch.Tensor:
        """(N,) an event of ``partner`` in the episode so far."""
        return (self.sustained[partner] + self.instant[partner]) > 0

    def lane(self, lane: int) -> dict:
        """The episode record of ``lane`` (host values: read once at the episode's end)."""
        out = {"first_overload_s": float(self.first_s[lane])}
        for p in PARTNERS:
            out.update({f"{p}_peak_n": float(self.peak_n[p][lane]),
                        f"{p}_above_sustained_s": float(self.above_s[p][lane]),
                        f"{p}_sustained_events": int(self.sustained[p][lane]),
                        f"{p}_instant_events": int(self.instant[p][lane])})
        return out


class JudgeTaskState(AdjustOnTableTaskState):
    """AdjustOnTableTaskState on the judge's shim environment (module docstring).

    No decision reads the rope value (hand_rope.py: the chain values D_f and Xc feed only the best-so-far shaping and
    the logs; layout T has no wrong-side check W), and its chain query's reference forward is ~90 % of a CPU tick: off
    CUDA the judge runs the node kernel alone and leaves the chain values NaN (no value); on CUDA the repository's
    fused node term runs whole."""

    # The torch reference steps (the repository's CPU path) on any device.
    _fused_tick_kernels = False

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        # The reward-side meters read the hand action term (none here) and feed only rewards and metrics.
        self._hand_over_limit = None
        self._hand_feedforward_fight = None

    def _init_stage(self, env, dtype) -> None:
        super()._init_stage(env, dtype)
        # The arm / bracket monitor on the judge's contact streams (before the safety binds its object total).
        cfg = self.cfg
        self.arm_contacts = ArmContacts(env.num_envs, env.device, object_column=cfg.object_partner_column,
                                        table_column=cfg.table_partner_column)
        self.arm_contacts.bind(env.judge_arm_force)
        self.overloads = OverloadRecord(env.num_envs, env.device, env.physics_dt)

    def _after_partner_forces(self, object_body_forces_n) -> None:
        """Right after the contact safety's update: the tick's overload events recorded from the forces it judged, its
        overload latches cleared (module docstring), then the stage's own step."""
        self.overloads.tick(*self._tick_safety_forces)
        self.safety.severe_table_collision_latched.zero_()
        self.safety.excessive_object_contact_latched.zero_()
        super()._after_partner_forces(object_body_forces_n)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        self.overloads.reset(row_index(env_ids))

    def _get_hand_contact_view(self):
        return self._env.judge_hand_view

    def _record_episode_metrics(self, ids) -> None:
        """No training logs: the judge's results are its own (evalbench/judge/result.py)."""

    def _refresh_hand_nodes(self) -> None:
        term = self._node_term()
        if term is None or term.rope.fused is not None:
            return super()._refresh_hand_nodes()
        # hand_nodes.HandNodeWay.__call__ without the rope value (class docstring).
        outputs = (self.target_node_way_m, self.target_node_angle_rad, self.target_node_way_max_m,
                   self.target_node_angle_max_rad, self.target_approach_angle_rad, self.target_reference_height_m)
        count = outputs[0].shape[0]
        term.run(term.arguments(self.episode_goal_index, self._robot.data.body_link_pose_w.torch,
                                self._asset.data.root_link_pose_w.torch, self._env.scene.env_origins,
                                self.cfg.table_surface_height_m, outputs, term.rope.bind(count)), count, cached=True)
        self.target_chain_value_m.fill_(float("nan"))
        self.target_node_excess_max_m.fill_(float("nan"))

    def set_lift_height(self, env_ids, height_m: torch.Tensor) -> None:
        """The episodes' lift command H [m] from their specification (after start_ladder's draw): the target T = the
        robot base's height + H rebound (lift.LiftState.bind_targets, robot_base_height_m)."""
        ids = row_index(env_ids)
        self.lift.step_rise[ids] = height_m.to(self.lift.step_rise)
        self.lift.bind_targets(ids, self.robot_base_height_m(ids))


class EndpointTaskState(JudgeTaskState):
    """The endpoint machine (module docstring): row 11 from every start, the strict row's window right after C."""

    def _init_stage(self, env, dtype) -> None:
        super()._init_stage(env, dtype)
        table = self._ladder_table
        self._ladder_table = dataclasses.replace(table, strict_from_h=table.lift_row - 1)

    def start_ladder(self, env_ids, source, donor_h=None) -> None:
        if donor_h is not None:
            raise ValueError("The endpoint judge starts native episodes only.")
        super().start_ladder(env_ids, source)
        ids = row_index(env_ids)
        table = self._ladder_table
        h0 = torch.full((len(ids),), table.final_hold_row, dtype=torch.long, device=self.ladder.h.device)
        self.ladder.start(ids, h0, source)
        self.bind_row(ids)


def build_machine(kind: str, cfg, env, native_arm: str) -> JudgeTaskState:
    """The machine ``kind`` on the task-state configuration ``cfg``: the native one with the shaping arm ``native_arm``
    (the evaluated checkpoint's), the endpoint one with ENDPOINT_JUDGE_ARM whatever the method."""
    if kind == "native":
        return JudgeTaskState(cfg.replace(shaping_arm=native_arm), env)
    if kind == "endpoint":
        return EndpointTaskState(cfg.replace(shaping_arm=ENDPOINT_JUDGE_ARM), env)
    raise ValueError(f"A judge machine is one of {MACHINE_KINDS}, got {kind!r}.")


__all__ = ["EndpointTaskState", "JudgeTaskState", "MACHINE_KINDS", "build_machine"]
