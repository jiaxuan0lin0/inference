"""The SAPG Contact stage's convergence stop.

Moved from stages/contact_sapg/runner.py at the 11-09 main merge (then also used by the single-policy Contact control,
removed 2026-11-09); the rule and its contract are unchanged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

# Stop once every target's leader success EMA (the target sampler, fed by the hover-start episodes of the leader's
# training lanes only; user 11-10 "晋级和停止用的成功率只算悬停起点", core/mdp/settled_wrap.py _sampler_counts) holds
# STOP_TARGET_MIN on STOP_UPDATES consecutive updates in which every target finished new hover-start episodes.
STOP_TARGET_MIN = 0.99
STOP_UPDATES = 20


class ContactSapgStop:
    """Every target's leader hover-start success EMA >= STOP_TARGET_MIN on STOP_UPDATES consecutive updates with fresh
    (hover-start) outcomes.

    ``min_iteration`` (11-08 long-Contact test of the user's hypothesis that arm A's Contact data mattered: A's Contact ran
    on 4 x 8192 envs, so its stop at 570 holds ~1140 updates' worth of 2 x 8192 samples): the stop fires no earlier than
    this iteration; the streak is counted as before. 0 = the plain rule (and the unchanged contract)."""

    def __init__(self, min_iteration: int = 0) -> None:
        if type(min_iteration) is not int or min_iteration < 0:
            raise ValueError("contact_stop_min_iteration must be a nonnegative integer")
        self.min_iteration = min_iteration
        self.streak = 0
        self.previous: list[float] | None = None

    def update(self, rates: list[float], outcomes: list[float], iteration: int = 0) -> bool:
        fresh = self.previous is not None and all(now > before for now, before in zip(outcomes, self.previous,
                                                                                      strict=True))
        self.previous = list(outcomes)
        qualified = fresh and bool(rates) and all(math.isfinite(rate) and rate >= STOP_TARGET_MIN for rate in rates)
        self.streak = self.streak + 1 if qualified else 0
        return self.streak >= STOP_UPDATES and iteration >= self.min_iteration

    @staticmethod
    def contract(min_iteration: int = 0) -> dict:
        # 11-10: the sampler counts hover-start episodes only; a new kind, so checkpoints of the all-starts rule
        # ("every_target_leader_sampler_ema_with_fresh_outcomes") are refused.
        value = {"kind": "every_target_leader_hover_start_sampler_ema_with_fresh_outcomes",
                 "target_min": STOP_TARGET_MIN, "consecutive_updates": STOP_UPDATES}
        if min_iteration:
            value["min_iteration"] = min_iteration
        return value


class _Converged(Exception):
    pass


def learn_until_converged(runner, learn, num_learning_iterations: int, init_at_random_ep_len: bool = False,
                          min_iteration: int = 0) -> None:
    """``learn`` until every target's sampler success EMA holds ContactSapgStop (then save that iteration) or the
    budget ends. The sampler is fed by the hover-start episodes of the leader's training lanes under SAPG, of every
    training lane otherwise.
    ``min_iteration``: the stop fires no earlier (ContactSapgStop)."""
    gate = ContactSapgStop(min_iteration)
    original_log = runner.logger.log
    decision: dict = {}

    def log(*args, **kwargs):
        sampler = runner._reset_sampler._target_sampler
        rates = sampler.success_ema.detach().cpu().tolist()
        outcomes = sampler.outcomes.detach().cpu().tolist()
        stop = torch.tensor(int(gate.update(rates, outcomes, kwargs["it"])), device=runner.device)
        if runner.is_distributed:
            # Every rank stops on the same iteration.
            torch.distributed.all_reduce(stop, op=torch.distributed.ReduceOp.MIN)
        original_log(*args, **kwargs)
        if not runner.is_distributed or runner.gpu_global_rank == 0:
            print(f"[CONTACT STOP] iteration={kwargs['it']} streak={gate.streak}/{STOP_UPDATES} "
                  f"leader_target_ema={[round(rate, 4) for rate in rates]}", flush=True)
        if stop.item():
            decision.update(iteration=kwargs["it"], target_ids=list(runner._target_ids),
                            leader_target_success_ema=rates, **ContactSapgStop.contract(min_iteration))
            raise _Converged

    runner.logger.log = log
    try:
        learn(num_learning_iterations, init_at_random_ep_len)
    except _Converged:
        path = Path(runner.logger.log_dir) / f"model_{decision['iteration']}.pt"
        runner.save(str(path), infos={"contact_stop": decision})
        if not runner.is_distributed or runner.gpu_global_rank == 0:
            (path.parent / "contact_stop.json").write_text(
                json.dumps({**decision, "checkpoint": str(path)}, indent=2) + "\n")
            runner.logger.stop_logging_writer()
            print(f"[CONTACT STOP] Converged; checkpoint saved: {path}", flush=True)
    finally:
        runner.logger.log = original_log


__all__ = ["STOP_TARGET_MIN", "STOP_UPDATES", "ContactSapgStop", "learn_until_converged"]
