from __future__ import annotations

import pickle

import torch

from .task_logger import TaskLogger
from .episode_metrics import local_episode_totals, pool_episode_totals


class DistributedLogger(TaskLogger):
    """Every rank's log values reach rank 0 in ONE gather_object per log call (on the process group: one all_gather of
    the byte lengths, one gather of the bytes - the same calls on every rank). Each rank's payload is built and pickled
    under a guard, so the gather only ever sends bytes (a payload that fails to build or pickle sends its failure's
    status instead): ``status`` (None, or its failure's message), ``times`` (its collection and learning times: rank 0 takes the
    maxima), ``extras`` (the episode totals - [sum, count] pairs pooled by key, per-target PairTables pooled by target
    id, episode_metrics.pool_episode_totals - and the reward histories) and ``part``
    (a stage's rank-local per-target block, ``rank_part_provider``: fixed shapes for the run, e.g. AdjustOnTable's
    sampler and pool parts padded to the largest local target count; None without). Rank 0 pools, merges the parts
    (``rank_part_merger(parts)`` -> (extras values, loss values)) and writes.

    A failure - a rank's payload or rank 0's merge and write - goes to ``failure_sink`` when the stage installs one
    (AdjustOnTable: raised on every rank together at the next fail-together reduction, the PPO boundary or the
    checkpoint's status); without one it raises on the rank that sees it."""

    rank_part_provider = None
    rank_part_merger = None
    failure_sink = None

    def _snapshot(self) -> dict:
        totals = local_episode_totals(self)
        self._flush_episode_history()
        snapshot = {"extras": totals, "rewbuffer": list(self.rewbuffer), "lenbuffer": list(self.lenbuffer)}
        if self.cfg["algorithm"]["rnd_cfg"]:
            snapshot["erewbuffer"] = list(self.erewbuffer)
            snapshot["irewbuffer"] = list(self.irewbuffer)
        return snapshot

    def _fail(self, error: BaseException) -> None:
        if self.failure_sink is None:
            raise error
        self.failure_sink(error)

    def log(self, *args, **kwargs) -> None:
        # OnPolicyRunner calls with named arguments on every rank, even when
        # the current rank has no writer or no completed episodes.
        from .guarded_collectives import describe

        times = (float(kwargs["collect_time"]), float(kwargs["learn_time"]))
        failure = None
        try:
            payload = {"status": None, "times": times, "extras": self._snapshot(), "part": None}
            if self.rank_part_provider is not None:
                payload["part"] = self.rank_part_provider()
            blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as error:
            # Still enter the gather (rank 0 sees the status); the failure is handled after it.
            failure = error
            blob = pickle.dumps({"status": f"rank {torch.distributed.get_rank()}: {describe(error)}", "times": times,
                                 "extras": None, "part": None}, protocol=pickle.HIGHEST_PROTOCOL)
        gathered = [None] * self.gpu_world_size if not self.disable_logs else None
        torch.distributed.gather_object(blob, gathered, dst=0)
        self.ep_extras.clear()
        if self.disable_logs:
            if failure is not None:
                self._fail(failure)
            return
        try:
            self._write_pooled([pickle.loads(item) for item in gathered], args, kwargs)
        except Exception as error:
            self._fail(error)

    def _write_pooled(self, gathered, args, kwargs) -> None:
        """Rank 0: every rank's payload (rank order) pooled, merged and written (TaskLogger.log)."""
        failed = [payload["status"] for payload in gathered if payload["status"] is not None]
        if failed:
            raise RuntimeError(f"The log's payload failed on {failed[0]}")
        kwargs["collect_time"], kwargs["learn_time"] = (max(payload["times"][k] for payload in gathered)
                                                        for k in range(2))
        # The pairs by key (the non-target summaries' fixed layouts), the per-target PairTables by target id: a tag or
        # cell dropped only where its pooled count is 0.
        means = pool_episode_totals([payload["extras"]["extras"] for payload in gathered])
        if self.rank_part_merger is not None:
            extras, losses = self.rank_part_merger([payload["part"] for payload in gathered])
            means.update(extras)
            kwargs["loss_dict"] = {**kwargs["loss_dict"], **losses}
        # Keep each rank's own rolling history independent. Feeding the global
        # history back into rank zero's buffer would count it again next time.
        buffer_names = ["rewbuffer", "lenbuffer"]
        if self.cfg["algorithm"]["rnd_cfg"]:
            buffer_names += ["erewbuffer", "irewbuffer"]
        originals = {name: getattr(self, name) for name in buffer_names}
        for name in buffer_names:
            setattr(self, name, [value for payload in gathered for value in payload["extras"][name]])
        try:
            # The pooled means go to the writer as they are (no second totals pass).
            self.submit_report(means, *args, **kwargs)
        finally:
            for name, value in originals.items():
                setattr(self, name, value)
            self.ep_extras.clear()


__all__ = ["DistributedLogger"]
