"""Multiprocess CPU lanes: one process per lane, each with its own stack (A's engine + robot, B's sensing / judges) and
its own method instance, episodes assigned round-robin in manifest order; each lane appends its EpisodeResult rows to
``results.lane<k>.jsonl`` (resumable: finished ids are skipped), the run merges them into ``results.jsonl``.

Factories are named ``"module:function"`` (picklable across the spawn start method): the stack factory takes the
Condition (+ ``stack_kwargs``), the method factory ``method_kwargs`` (``evalbench.methods.api.REGISTRY`` names work).

With more than one lane every lane is its own process, watched by the parent: a lane process that dies (a C-level
abort, a Python error) during an episode has that episode recorded as failed (done_reason ``lane_crashed``, its exit
code and the lane's stderr tail - ``lane<k>.log`` - in the flags) and is restarted on the rest; the run ends with an
error only when a lane keeps dying in its setup. One lane runs in the calling process.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from evalbench.core.types import ComputeRecord, EpisodeResult, EpisodeSpec, JudgeResult
from evalbench.methods.api import build_method

from . import results as R
from .interfaces import Condition
from .loop import Hooks, run_episode
from .media import TraceHook, VideoHook


def resolve(path: str):
    module, _, attribute = path.partition(":")
    return getattr(importlib.import_module(module), attribute)


@dataclass
class RunPlan:
    out: str
    stack_factory: str
    method: str
    condition: Condition = field(default_factory=Condition)
    stack_kwargs: dict = field(default_factory=dict)
    method_kwargs: dict = field(default_factory=dict)
    trace_ids: list | None = None          # None: no traces; ["*"]: every episode
    video_ids: list | None = None
    threads_per_lane: int = 1


def _hooks(plan: RunPlan) -> Hooks:
    items = []
    out = Path(plan.out)
    if plan.trace_ids:
        items.append(TraceHook(out / "traces", None if plan.trace_ids == ["*"] else set(plan.trace_ids)))
    if plan.video_ids:
        items.append(VideoHook(out / "videos", None if plan.video_ids == ["*"] else set(plan.video_ids)))
    return Hooks(items)


def run_lane(lane: int, specs: list[EpisodeSpec], plan: RunPlan) -> dict:
    """One lane: build once, run its episodes, append results; returns its timing summary."""
    os.environ.setdefault("OMP_NUM_THREADS", str(plan.threads_per_lane))
    import torch

    torch.set_num_threads(plan.threads_per_lane)
    started = time.time()
    stack = resolve(plan.stack_factory)(plan.condition, **plan.stack_kwargs)
    method = build_method(plan.method, **plan.method_kwargs)
    hooks = _hooks(plan)
    path = Path(plan.out) / f"results.lane{lane:03d}.jsonl"
    done = {row["spec_id"] for row in R.read(path)}
    count = 0
    try:
        pending = [s for s in specs if s.episode_id not in done]
        if hasattr(stack, "prepare") and pending:
            # A real per-episode stack builds the run's judges once (stack/episode.py): the native one on the method's
            # shaping arm.
            stack.prepare(pending, native_arm=method.native_arm, hand_mode=method.hand_mode)
        if hasattr(stack, "run_episodes"):
            # A batched stack (evalbench/stack/batched.py) runs the lane's episodes on its own lanes in lockstep.
            count = stack.run_episodes(pending, method, plan.condition, hooks, path)
        else:
            for spec in pending:
                # The episode in flight (a crashed lane process is attributed to it, ``_run_processes``).
                (Path(plan.out) / f"lane{lane:03d}.current").write_text(spec.episode_id)
                R.append(path, run_episode(spec, stack, method, plan.condition, hooks))
                count += 1
    finally:
        method.close()
        if stack.close is not None:
            stack.close()
    return {"lane": lane, "episodes": count, "wall_s": time.time() - started, "native_arm": method.native_arm,
            "access": dataclasses.asdict(method.access)}


# A lane process that dies before an episode is in flight (its setup) this many times in a row is not restarted.
MAX_SETUP_CRASHES = 2
STDERR_TAIL_BYTES = 4000


def _lane_process(lane: int, specs: list[EpisodeSpec], plan: RunPlan) -> None:
    """A lane's process: its stderr (C-level aborts included) appended to ``lane<k>.log`` in the run directory, its
    summary written to ``lane<k>.summary.json`` at the end."""
    out = Path(plan.out)
    log = os.open(out / f"lane{lane:03d}.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log, 2)
    summary = run_lane(lane, specs, plan)
    (out / f"lane{lane:03d}.summary.json").write_text(json.dumps(summary) + "\n")


def crash_result(spec: EpisodeSpec, plan: RunPlan, exit_code: int, stderr_tail: str) -> EpisodeResult:
    """The row of the episode a lane process died in: failed, done_reason ``lane_crashed``, the exit code and the
    lane's stderr tail in the flags."""
    import math

    from evalbench.judge.result import FUNNEL

    judge = JudgeResult(success_native=False, success_endpoint=False, done_reason="lane_crashed", done_time_s=math.nan,
                        funnel_times_s={k: math.inf for k in FUNNEL}, tau_star_grasp=math.inf, tau_star_lift=math.inf,
                        accuracy={}, flags={"lane_exit_code": int(exit_code), "lane_stderr_tail": stderr_tail},
                        native_rows={})
    return EpisodeResult(spec.episode_id, plan.method, plan.condition.as_dict(), judge, ComputeRecord(), 0.0)


def _run_processes(shards: list[list[EpisodeSpec]], plan: RunPlan) -> tuple[list[dict], list[str]]:
    """Every lane in its own process. A lane process that exits abnormally while an episode is in flight
    (``lane<k>.current``) gets that episode recorded as ``lane_crashed`` (exit code, stderr tail) and is restarted on
    the rest of its episodes; one that dies in its setup is restarted up to MAX_SETUP_CRASHES times in a row, then given
    up. The other lanes run on. Returns the lanes' summaries and the lanes given up."""
    from multiprocessing.connection import wait

    out = Path(plan.out)
    context = mp.get_context("spawn")
    running, summaries, given_up = {}, {}, []
    setup_crashes = {k: 0 for k in range(len(shards))}
    restarts = {k: 0 for k in range(len(shards))}

    def start(k: int, specs: list[EpisodeSpec]) -> None:
        (out / f"lane{k:03d}.current").unlink(missing_ok=True)
        log = out / f"lane{k:03d}.log"
        offset = log.stat().st_size if log.exists() else 0
        process = context.Process(target=_lane_process, args=(k, specs, plan), name=f"lane{k:03d}")
        process.start()
        running[k] = (process, specs, offset)

    for k, shard in enumerate(shards):
        start(k, shard)
    while running:
        wait([process.sentinel for process, _, _ in running.values()])
        for k in [k for k, (process, _, _) in running.items() if process.exitcode is not None]:
            process, specs, offset = running.pop(k)
            if process.exitcode == 0:
                summaries[k] = {**json.loads((out / f"lane{k:03d}.summary.json").read_text()), "restarts": restarts[k]}
                continue
            path = out / f"results.lane{k:03d}.jsonl"
            done = {row["spec_id"] for row in R.read(path)}
            left = [s for s in specs if s.episode_id not in done]
            marker = out / f"lane{k:03d}.current"
            current = marker.read_text().strip() if marker.exists() else None
            in_flight = next((s for s in left if s.episode_id == current), None)
            restarts[k] += 1
            if in_flight is None:
                setup_crashes[k] += 1
                if setup_crashes[k] >= MAX_SETUP_CRASHES:
                    given_up.append(f"lane {k}: exit code {process.exitcode} before an episode, {len(left)} left")
                elif left:
                    start(k, left)
                continue
            setup_crashes[k] = 0
            with (out / f"lane{k:03d}.log").open("rb") as handle:
                handle.seek(offset)
                tail = handle.read()[-STDERR_TAIL_BYTES:].decode("utf-8", "replace")
            R.append(path, crash_result(in_flight, plan, process.exitcode, tail))
            rest = [s for s in left if s is not in_flight]
            if rest:
                start(k, rest)
            else:
                summaries[k] = {"lane": k, "episodes": len(specs) - len(left), "restarts": restarts[k]}
    return [summaries[k] for k in sorted(summaries)], given_up


def run(specs: list[EpisodeSpec], plan: RunPlan, lanes: int = 1) -> dict:
    """Run ``specs`` on ``lanes`` processes (1: in this process; more: crash-tolerant, ``_run_processes``) and merge the
    results; a lane given up raises after the merge (the run ends with an error, the others' rows kept)."""
    out = Path(plan.out)
    out.mkdir(parents=True, exist_ok=True)
    run_record = {"stack_factory": plan.stack_factory, "method": plan.method, "condition": plan.condition.as_dict(),
                  "lanes": lanes, "episodes": len(specs), "method_kwargs": repr(plan.method_kwargs),
                  "stack_kwargs": repr(plan.stack_kwargs)}
    (out / "run.json").write_text(json.dumps(run_record, indent=1) + "\n")
    finished = R.done_ids(out)
    todo = [s for s in specs if s.episode_id not in finished]
    shards = [todo[k::lanes] for k in range(lanes)]
    started = time.time()
    given_up = []
    if lanes == 1:
        summaries = [run_lane(0, shards[0], plan)]
    else:
        summaries, given_up = _run_processes(shards, plan)
    # The shaping arm the native judge ran (the method's: a checkpoint's own, else arm T; every lane the same method).
    run_record["native_judge_arm"] = next((s["native_arm"] for s in summaries if "native_arm" in s), None)
    # The method's information condition; ``privileged``: it read the lane's true state (Access.simulator_state).
    run_record["access"] = next((s["access"] for s in summaries if "access" in s), None)
    run_record["privileged"] = None if run_record["access"] is None else bool(run_record["access"]["simulator_state"])
    (out / "run.json").write_text(json.dumps(run_record, indent=1) + "\n")
    merged = R.merge(out)
    if given_up:
        raise RuntimeError(f"lanes given up after repeated setup crashes: {given_up} (logs: {out}/lane*.log)")
    return {"results": str(merged), "lanes": summaries, "wall_s": time.time() - started, "episodes": len(todo)}
