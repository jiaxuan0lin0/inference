"""The episode loop (ARCHITECTURE.md), one implementation for every method and condition.

Order per control step k (60 Hz, 4 physics ticks of 240 Hz, 3600 steps = the 60 s horizon):
``obs = sensing.observe(k)`` (+ the condition's lift command) -> ``method.act(obs)`` -> ``robot.deliver(cmd)`` ->
4 x (``robot.control(state)``, ``engine.step()``, every judge's ``tick``, ``sensing.tick``) -> the primary judge's
``boundary()``; the episode ends when it says done (or at the horizon). Secondary judges see the same state stream;
when the primary ends first they are recorded as truncated.

The runner's own ends (evaluation protocol v2): a method whose ``done()`` names a reason is not called again, its last
command is held for METHOD_DONE_GRACE_S, then the episode ends (``method_done``); a method with a think + act budget
(``Budget.think_act_s``) ends when its charged call wall time plus the elapsed robot time reaches it
(``think_act_budget``; a method reporting ``CHARGED_NOTE`` - the interactive agent - is charged that, the rest of its
calls' wall recorded: ``ComputeAccount.add``). Every judge still running then reads that end as its done reason (a
decided failure, not a truncation). The two components are recorded per episode (``compute.notes`` ``think_s`` and
``robot_s``).

Clocks (``Condition.clock``):
- capability: physics is paused while ``act`` computes; the call is charged to the method's ComputeRecord and checked
  against its Budget (per call, per episode, model calls) - beyond it the method's control ends and the runner holds
  its last command (``budget_exhausted``); a wait on a provider's rate limit (``BACKOFF_NOTE``) is not charged.
- real time: physics advances by the measured compute time - the call made at tick t takes effect at tick
  t + ceil(wall / dt) with the previous command held meanwhile; the next observation is the first control boundary at
  or after that tick (control steps in between are missed: ``overruns``).

Overhead: the runner's own time per control step (everything but the components' and the method's calls) is
measured separately (``EpisodeResult.compute.notes['loop_overhead_s_per_step']``).
"""
from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field

import numpy as np

from evalbench.core.types import (ClockMode, ComputeRecord, EpisodeResult, EpisodeSpec, JudgeKind, JudgeResult,
                                  LiftCommandSource, RobotCommand)
from evalbench.methods.api import CHARGED_NOTE, METHOD_DONE_GRACE_S, Budget, Method, public_spec, task_info

from .interfaces import CONTROL_HZ, TICK_HZ, TICKS_PER_STEP, Condition, Stack, hold_command

# A method's wait on a provider's rate limit inside a call (the agents' ``api_backoff_s`` note): not its compute.
BACKOFF_NOTE = "api_backoff_s"
# The wall of a method's failed or retried requests inside a call (the agents' note): not charged with CHARGED_NOTE.
FAILED_NOTE = "failed_request_s"


@dataclass
class ComputeAccount:
    """The method's compute over one episode."""

    budget: Budget
    calls: int = 0
    wall: list = field(default_factory=list)
    record: ComputeRecord = field(default_factory=ComputeRecord)
    first_action_s: float | None = None
    exhausted: str | None = None
    overruns: int = 0

    def add(self, wall_s: float, reported: ComputeRecord) -> None:
        """One call: ``wall_s`` measured, less the provider rate-limit backoff the method waited (its ``api_backoff_s``
        note: not the method's compute) for the record and the budget. A method that reports its charge
        (``CHARGED_NOTE``: the interactive agent's successful model calls) is charged that instead; the rest of the
        measured wall is recorded, not charged: ``measured_wall_s`` (the calls' wall), its failed requests and backoff
        (the method's notes) and ``tool_wall_s`` (everything else: tool execution, rendering, IK, planning, its own
        work)."""
        r = self.record
        if CHARGED_NOTE in reported.notes:
            charged = float(reported.notes[CHARGED_NOTE])
            waited = float(reported.notes.get(BACKOFF_NOTE, 0.0)) + float(reported.notes.get(FAILED_NOTE, 0.0))
            r.notes["measured_wall_s"] = r.notes.get("measured_wall_s", 0.0) + wall_s
            r.notes["tool_wall_s"] = r.notes.get("tool_wall_s", 0.0) + max(0.0, wall_s - charged - waited)
            wall_s = charged
        else:
            wall_s = max(0.0, wall_s - float(reported.notes.get(BACKOFF_NOTE, 0.0)))
        self.calls += 1
        self.wall.append(wall_s)
        r.wall_s += wall_s
        r.model_calls += reported.model_calls
        r.input_tokens += reported.input_tokens
        r.output_tokens += reported.output_tokens
        r.cost_usd += reported.cost_usd
        r.tool_calls += reported.tool_calls
        for key, value in reported.notes.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                r.notes[key] = r.notes.get(key, 0.0) + value       # counts and times add up
            else:
                r.notes[key] = value                                # flags and messages: the latest
        b = self.budget
        if self.exhausted is None:
            if b.per_call_s is not None and wall_s > b.per_call_s:
                self.exhausted = "per_call"
            elif b.per_episode_s is not None and r.wall_s > b.per_episode_s:
                self.exhausted = "per_episode"
            elif b.max_calls is not None and r.model_calls > b.max_calls:
                self.exhausted = "max_calls"

    def summary(self) -> ComputeRecord:
        w = np.asarray(self.wall) if self.wall else np.zeros(1)
        self.record.notes.update({"act_calls": self.calls, "act_p50_s": float(np.percentile(w, 50)),
                                  "act_p95_s": float(np.percentile(w, 95)), "act_p99_s": float(np.percentile(w, 99)),
                                  "act_max_s": float(w.max()), "first_action_s": self.first_action_s,
                                  "budget_exhausted": self.exhausted, "overruns": self.overruns})
        return self.record


@dataclass
class Hooks:
    """Per-episode observers (trace, video): ``on_reset(spec, stack)``, ``on_tick(tick, state, stack)``,
    ``on_step(step, obs, command, stack)``, ``on_end(result, stack) -> dict`` (paths added to the result)."""

    items: list = field(default_factory=list)

    def call(self, name: str, *args):
        out = {}
        for hook in self.items:
            fn = getattr(hook, name, None)
            if fn is not None:
                value = fn(*args)
                if isinstance(value, dict):
                    out.update(value)
        return out


def _merge_judges(condition: Condition, results: dict, done: dict, end_reason: str | None = None) -> JudgeResult:
    """One JudgeResult: the primary's fields, both success readings and their robot times, the secondaries' truncation
    flags. ``end_reason``: the runner ended the episode itself (module docstring) - every judge still running reads it
    as its done reason and is not truncated."""
    if end_reason is not None:
        results = {k: r if done[k] else dataclasses.replace(r, done_reason=end_reason) for k, r in results.items()}
        done = {k: True for k in done}
    primary = results[condition.primary_judge]
    flags = dict(primary.flags)
    for kind in condition.secondary_judges:
        flags[f"{kind.value}_truncated"] = not done[kind]
        flags[f"{kind.value}_done_reason"] = results[kind].done_reason
    native = results.get(JudgeKind.NATIVE)
    endpoint = results.get(JudgeKind.ENDPOINT)
    final = lambda r: float(r.funnel_times_s.get("final", math.inf)) if r is not None else math.inf  # noqa: E731
    return JudgeResult(
        success_native=bool(native.success_native) if native is not None else False,
        success_endpoint=(bool(endpoint.success_endpoint) if endpoint is not None else None),
        done_reason=primary.done_reason, done_time_s=primary.done_time_s, funnel_times_s=primary.funnel_times_s,
        tau_star_grasp=primary.tau_star_grasp, tau_star_lift=primary.tau_star_lift, accuracy=primary.accuracy,
        flags=flags, native_rows=native.native_rows if native is not None else {},
        success_time_endpoint_s=final(endpoint), success_time_native_s=final(native),
        overload_free=primary.overload_free, overload=dict(primary.overload), relaxed=dict(primary.relaxed),
        side=dict(primary.side))


def run_episode(spec: EpisodeSpec, stack: Stack, method: Method, condition: Condition,
                hooks: Hooks | None = None) -> EpisodeResult:
    hooks = hooks or Hooks()
    started = time.perf_counter()
    component_s = 0.0
    access, budget = method.access, method.budget
    draw = stack.physics.draw(spec)
    stack.engine.reset(spec, draw)
    state = stack.engine.state()
    stack.robot.reset(spec, draw, state)
    kinds = (condition.primary_judge, *condition.secondary_judges)
    judges = {kind: stack.judges[kind] for kind in kinds}
    for judge in judges.values():
        judge.reset(spec, spec.target, stack.contract, state)
    stack.sensing.reset(spec, access, state)
    if stack.lift is not None:
        stack.lift.reset(spec)
    services = {}
    if access.camera_frames and stack.views is not None:
        services["views"] = stack.views()
    if access.nominal_model and stack.nominal is not None:
        # The factory: the method builds its model with its own options (runner.interfaces.Stack.nominal).
        services["nominal"] = stack.nominal
    public = stack.task_data(spec) if stack.task_data is not None else {}
    task = task_info(spec, access, budget, clock=condition.clock.value, control_hz=CONTROL_HZ,
                     horizon_s=condition.horizon_s, services=services, **public)
    method.reset(public_spec(spec, access), task)
    hooks.call("on_reset", spec, stack)
    loop_started = time.perf_counter()
    account = ComputeAccount(budget)
    dt = 1.0 / TICK_HZ
    horizon_ticks = int(round(condition.horizon_s * TICK_HZ))
    real_time = condition.clock == ClockMode.REAL_TIME
    done = {kind: False for kind in kinds}
    command: RobotCommand | None = None
    pending: tuple[int, RobotCommand] | None = None
    next_observation_tick = 0
    tick = 0
    steps = 0
    method_s = 0.0
    end_reason: str | None = None
    method_done_tick: int | None = None
    think_act = budget.think_act_s

    def over_think_act() -> bool:
        return think_act is not None and tick * dt + account.record.wall_s >= think_act

    while tick < horizon_ticks:
        if tick % TICKS_PER_STEP == 0:
            if over_think_act():
                end_reason = "think_act_budget"
                break
            step = tick // TICKS_PER_STEP
            if pending is not None and tick >= pending[0]:
                # A real-time command that lands on this boundary takes effect before the new observation's call
                # replaces ``pending`` (else it would be dropped unseen).
                t0 = time.perf_counter()
                stack.robot.deliver(pending[1])
                component_s += time.perf_counter() - t0
                command, pending = pending[1], None
            if tick >= next_observation_tick:
                t0 = time.perf_counter()
                obs = stack.sensing.observe(step)
                if condition.lift_command == LiftCommandSource.NATIVE_TRUE_T:
                    # The diagnostic condition: T read from the native judge, which must run in this condition.
                    obs.lift_target_m = judges[JudgeKind.NATIVE].lift_target_m()
                elif stack.lift is not None:
                    obs.lift_target_m = stack.lift.update(obs)
                t1 = time.perf_counter()
                component_s += t1 - t0
                if account.exhausted is None and method_done_tick is None:
                    new, reported = method.act(obs)
                    wall = time.perf_counter() - t1
                    method_s += wall
                    account.add(wall, reported)
                    if account.first_action_s is None:
                        account.first_action_s = tick * dt + (wall if real_time else 0.0)
                    reason = method.done()
                    if reason is not None:
                        # Its last command is held through the grace, then the episode ends (module docstring).
                        method_done_tick = tick + int(round(METHOD_DONE_GRACE_S * TICK_HZ))
                        account.record.notes.update(method_done=str(reason), method_done_s=tick * dt)
                    if over_think_act():
                        end_reason = "think_act_budget"
                        break
                else:
                    new, wall = hold_command(command, obs), 0.0
                hooks.call("on_step", step, obs, new, stack)
                steps += 1
                if real_time:
                    delay = int(math.ceil(wall / dt - 1.0e-12))
                    pending = (tick + delay, new)
                    next_observation_tick = tick + max(delay, 1)
                    late = (min(next_observation_tick, horizon_ticks) - tick - 1) // TICKS_PER_STEP
                    account.overruns += max(0, late)
                else:
                    pending = (tick, new)
        if pending is not None and tick >= pending[0]:
            t0 = time.perf_counter()
            stack.robot.deliver(pending[1])
            component_s += time.perf_counter() - t0
            command, pending = pending[1], None
        t0 = time.perf_counter()
        stack.robot.control(state)
        stack.engine.step()
        state = stack.engine.state()
        for kind, judge in judges.items():
            if not done[kind]:
                judge.tick(state)
        stack.sensing.tick(state)
        component_s += time.perf_counter() - t0
        hooks.call("on_tick", tick, state, stack)
        tick += 1
        if tick % TICKS_PER_STEP == 0:
            t0 = time.perf_counter()
            for kind, judge in judges.items():
                if not done[kind] and judge.boundary().done:
                    done[kind] = True
            component_s += time.perf_counter() - t0
            if done[condition.primary_judge]:
                break
            if method_done_tick is not None and tick >= method_done_tick:
                end_reason = "method_done"
                break
    results = {kind: judge.result() for kind, judge in judges.items()}
    compute = account.summary()
    wall_total = time.perf_counter() - started
    loop_wall = time.perf_counter() - loop_started
    compute.notes["setup_s"] = loop_started - started
    compute.notes["loop_overhead_s_per_step"] = (loop_wall - component_s - method_s) / max(steps, 1)
    compute.notes["component_s"] = component_s
    compute.notes["steps"] = steps
    compute.notes["sim_time_s"] = tick * dt
    # The think + act components: the charged call wall time and the elapsed robot time.
    compute.notes["think_s"] = compute.wall_s
    compute.notes["robot_s"] = tick * dt
    if think_act is not None:
        compute.notes["think_act_s"] = compute.wall_s + tick * dt
        compute.notes["think_act_budget_s"] = think_act
    # The information condition of the method rides with the evaluation condition: a privileged method (the lane's true
    # state, Access.simulator_state) is marked on every row.
    result = EpisodeResult(spec_id=spec.episode_id, method=method.name,
                           condition={**condition.as_dict(), "privileged": bool(access.simulator_state)},
                           judge=_merge_judges(condition, results, done, end_reason), compute=compute,
                           wall_s=wall_total)
    paths = hooks.call("on_end", result, stack)
    result.trace_path = paths.get("trace_path")
    result.video_paths = list(paths.get("video_paths", []))
    return result
