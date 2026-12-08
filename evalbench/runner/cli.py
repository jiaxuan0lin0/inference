"""Run a frozen manifest with one method under one condition.

    python -m evalbench.runner.cli --manifest <frozen dir>/G0.jsonl --method rl \
        --method-kwargs '{"checkpoint": "<model.pt>"}' --stack evalbench.engine.stack:make_stack \
        --out <run dir> --lanes 16 [--perception gt] [--lift deployable] [--clock capability] \
        [--judge endpoint] [--secondary native] [--ids <frozen dir>/panel_600.ids.jsonl] [--trace 20] [--video 20] \
        [--horizon 60]

Defaults (user 2026-11-29): endpoint judge formal, native ladder secondary; deployable lift command T-hat. The horizon
(evaluation protocol v2, the user 2026-11-30): 60 s of robot time, for a method with a think + act budget (the agent,
methods/api.Budget.think_act_s) that budget.
``--trace`` / ``--video`` N record the first N episodes of the (subset) list ("all" for every one).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evalbench.core.types import ClockMode, JudgeKind, LiftCommandSource, Perception
from evalbench.protocol.manifest import load_ids, load_manifest

from .interfaces import HORIZON_S, Condition
from .lanes import RunPlan, run


def default_horizon(method: str) -> float:
    """HORIZON_S, or the think + act budget a method's class declares (its ``budget``)."""
    from evalbench.methods.api import resolve

    budget = getattr(resolve(method), "budget", None)
    think_act = getattr(budget, "think_act_s", None)
    return float(think_act) if think_act else HORIZON_S


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True, nargs="+")
    p.add_argument("--method", required=True)
    p.add_argument("--method-kwargs", default="{}")
    p.add_argument("--stack", required=True)
    p.add_argument("--stack-kwargs", default="{}")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--perception", default=Perception.GT.value, choices=[v.value for v in Perception])
    p.add_argument("--lift", default=LiftCommandSource.DEPLOYABLE.value, choices=[v.value for v in LiftCommandSource])
    p.add_argument("--clock", default=ClockMode.CAPABILITY.value, choices=[v.value for v in ClockMode])
    p.add_argument("--judge", default=JudgeKind.ENDPOINT.value, choices=[v.value for v in JudgeKind])
    p.add_argument("--secondary", default=JudgeKind.NATIVE.value, help="comma list, '' for none")
    p.add_argument("--physics", default="A")
    p.add_argument("--no-dr", action="store_true")
    p.add_argument("--ids", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--trace", default="0")
    p.add_argument("--video", default="0")
    p.add_argument("--horizon", type=float, help="robot-time horizon [s] (default: module docstring)")
    args = p.parse_args()
    specs = [s for path in args.manifest for s in load_manifest(path)]
    if args.ids is not None:
        index = {s.episode_id: s for s in specs}
        specs = [index[row["episode_id"]] for row in load_ids(args.ids) if row["episode_id"] in index]
    if args.limit:
        specs = specs[:args.limit]
    condition = Condition(perception=Perception(args.perception), lift_command=LiftCommandSource(args.lift),
                          clock=ClockMode(args.clock), primary_judge=JudgeKind(args.judge),
                          secondary_judges=tuple(JudgeKind(k) for k in args.secondary.split(",") if k),
                          physics_set=args.physics, domain_randomization=not args.no_dr,
                          horizon_s=args.horizon if args.horizon is not None else default_horizon(args.method))

    def pick(value):
        if value == "all":
            return ["*"]
        n = int(value)
        return [s.episode_id for s in specs[:n]] if n else None

    plan = RunPlan(out=str(args.out), stack_factory=args.stack, method=args.method, condition=condition,
                   stack_kwargs=json.loads(args.stack_kwargs), method_kwargs=json.loads(args.method_kwargs),
                   trace_ids=pick(args.trace), video_ids=pick(args.video))
    print(json.dumps(run(specs, plan, lanes=args.lanes), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
