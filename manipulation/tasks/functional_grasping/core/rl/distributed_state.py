from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Protocol

import torch
import torch.distributed as dist

from ..targets.target_sampling import LadderTargetSampler


def _stamped(batches: list[tuple], device) -> torch.Tensor:
    parts = [torch.stack([torch.full(columns[0].shape, step, dtype=torch.long, device=columns[0].device),
                          *(column.long() for column in columns)], 1).to(device) for step, *columns in batches]
    return torch.cat(parts) if parts else torch.zeros((0, 1), dtype=torch.long, device=device)


class DistributedPart(Protocol):
    EVENT_STREAMS: tuple[str, ...]
    def local_events(self, device) -> dict[str, torch.Tensor]: ...
    def order(self, packets: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor | None]: ...
    def merge_events(self, ordered: dict[str, torch.Tensor | None]) -> None: ...
    def snapshot(self) -> dict: ...
    def rebase(self, snapshot: dict) -> None: ...
    def replica_summaries(self) -> list: ...
    def after_synchronize(self) -> None: ...


# A rank-local resume's status words (exchange_load_status): the rank's error flag, then the words its ranks compare.
LOAD_STATUS_WORDS = 14


def exchange_load_status(device, status: torch.Tensor) -> tuple[list[int], list[list[int]]]:
    """Every rank's load status after it read, validated and installed its checkpoint part (or failed to): one fixed
    all_gather of int64[LOAD_STATUS_WORDS] = [failed, *words] (``status``, a host tensor built by the caller under its
    guard) through the reserved buffers (guarded_collectives.control: copied in, gathered into views - no allocation
    before the collective), so no rank proceeds or raises alone. Returns the failed ranks and every rank's words (rank
    order), the same on every rank."""
    from .guarded_collectives import control

    words = control(device)
    mine = words.reserve("load_status", (LOAD_STATUS_WORDS,))
    rows = words.reserve("load_statuses", (words.world_size, LOAD_STATUS_WORDS))
    mine.copy_(status)
    dist.all_gather(list(rows.unbind(0)), mine)
    statuses = rows.tolist()
    return [rank for rank, row in enumerate(statuses) if row[0]], [row[1:] for row in statuses]


class DistributedTaskState:
    """The ranks' replicated task state (the reset term's target sampler and the stage's parts), synchronized once
    per PPO update (``synchronize``, the algorithm's before-update callback) and rebased from rank 0 at the start and
    at a load (``rebase``).

    The target sampler is the success-EMA / curriculum sampler (FailureWeightedTargetSampler): the stamped (step, slot,
    success) outcomes of every rank are merged in step order, then rank 0's tables are broadcast (rank 0's arithmetic is
    authoritative). The ladder sampler (LadderTargetSampler, AdjustOnTable) is rank-local - every rank's sampler holds
    its own objects' targets - and synchronizes in stages/adjustontable/rank_local.LocalLadderTaskState instead
    (exp/fr3-b2-merge-20261126 stage 2; until then replicated here by gathered event packets).
    """

    def __init__(self, reset_sampler, parts: Sequence[DistributedPart], device) -> None:
        self.reset_sampler = reset_sampler
        self.parts = tuple(parts)
        self.device = torch.device(device)
        self._initialized = False
        if reset_sampler is not None and isinstance(reset_sampler._target_sampler, LadderTargetSampler):
            raise ValueError("The ladder target sampler is rank-local (stages/adjustontable/rank_local.py), not "
                             "replicated by the distributed task state")
        self._event_streams = tuple(name for part in self.parts for name in part.EVENT_STREAMS) + ("targets",)
        if len(set(self._event_streams)) != len(self._event_streams):
            raise ValueError("Distributed parts must have unique event stream names")

    def initialize(self) -> None:
        if not dist.is_initialized() or dist.get_world_size() < 2:
            raise RuntimeError("Distributed task state requires a multi-rank process group.")
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self._initialized = True
        self.rebase()


    def agree_learn(self, start: int, end: int) -> None:
        """The replicated state needs no agreement on learn()'s range (a rank-local state's: rank_local.py)."""

    def agree_end(self, pending: BaseException | None) -> None:
        """learn()'s end: this rank's failure recorded after its last fail-together point raises here."""
        if pending is not None:
            raise pending

    def agree_setup(self, setup_failure: BaseException | None) -> None:
        """The runner built its parts (StageRunner._build_and_agree): a replicated stage raises this rank's setup
        failure as before (its rebase came at initialize)."""
        if setup_failure is not None:
            raise setup_failure

    def _broadcast_from_main(self, operation: Callable):
        # Propagate a rank-zero merge/write error to every waiting rank instead
        # of leaving workers blocked in a broadcast until the process timeout.
        envelope = [None]
        if self.rank == 0:
            try:
                envelope[0] = {"result": operation(), "error": None}
            except Exception as error:
                envelope[0] = {
                    "result": None,
                    "error": f"{type(error).__name__}: {error}",
                }
        dist.broadcast_object_list(envelope, src=0, device=self.device)
        if envelope[0]["error"] is not None:
            raise RuntimeError(f"Distributed task synchronization failed: {envelope[0]['error']}")
        return envelope[0]["result"]


    def _snapshot(self) -> dict:
        term = self.reset_sampler
        return {"parts": [part.snapshot() for part in self.parts],
                "target": term._target_sampler.state_dict() if term is not None else None}

    def rebase(self) -> None:
        if not self._initialized:
            raise RuntimeError("Initialize distributed task state before rebasing.")
        snapshot = self._broadcast_from_main(self._snapshot)
        if len(snapshot["parts"]) != len(self.parts):
            raise RuntimeError("Distributed snapshot part count differs")
        for part, state in zip(self.parts, snapshot["parts"]):
            part.rebase(state)
        term = self.reset_sampler
        if term is not None:
            term._distributed_state_enabled = True
            term._target_sampler.load_state_dict(snapshot["target"])
            term._distributed_target_outcomes.clear()

    def _local_events(self) -> dict[str, torch.Tensor]:
        events = {}
        for part in self.parts:
            local = part.local_events(self.device)
            if set(local) != set(part.EVENT_STREAMS):
                raise ValueError("Distributed part event streams differ from its declaration")
            events.update(local)
        term = self.reset_sampler
        events["targets"] = _stamped(term._distributed_target_outcomes if term is not None else [], self.device)
        return events

    def _all_gather(self, events: dict[str, torch.Tensor] | None) -> list[dict[str, torch.Tensor]] | None:
        tensors = None if events is None else [events[name] for name in self._event_streams]
        sizes = [0] * 2 * len(self._event_streams) if tensors is None else [
            size for tensor in tensors for size in tensor.shape]
        shapes = torch.tensor([tensors is None, *sizes], dtype=torch.long, device=self.device)
        rank_shapes = [torch.empty_like(shapes) for _ in range(self.world_size)]
        dist.all_gather(rank_shapes, shapes)
        rank_shapes = torch.stack(rank_shapes).cpu()
        if rank_shapes[:, 0].any():
            return None
        rank_shapes = [shape[1:].view(-1, 2).tolist() for shape in rank_shapes]
        length = max(1, max(sum(rows * columns for rows, columns in shape) for shape in rank_shapes))
        # Float64 hand errors travel bit for bit as int64 words.
        payload = torch.cat([tensor.contiguous().view(torch.long).reshape(-1) for tensor in tensors])
        padded = payload.new_zeros(length)
        padded[:len(payload)] = payload
        gathered = [torch.empty_like(padded) for _ in range(self.world_size)]
        dist.all_gather(gathered, padded)
        result = []
        for words, shape in zip(torch.stack(gathered).cpu(), rank_shapes):
            offset, packet = 0, {}
            for name, tensor, (rows, columns) in zip(self._event_streams, tensors, shape):
                packet[name] = words[offset:offset + rows * columns].view(tensor.dtype).reshape(rows, columns)
                offset += rows * columns
            result.append(packet)
        return result


    def _ordered(self, packets) -> dict:
        result = {}
        for part in self.parts:
            result.update(part.order(packets))
        parts = [packet["targets"] for packet in packets]
        rows = torch.cat([part for part in parts if len(part)]) if any(len(part) for part in parts) else None
        result["targets"] = None if rows is None else rows[torch.sort(rows[:, 0], stable=True).indices, 1:]
        return result

    def _merge_events(self, events) -> None:
        for part in self.parts:
            part.merge_events(events)
        term = self.reset_sampler
        if term is not None and events["targets"] is not None:
            sampler = term._target_sampler
            device = sampler.success_ema.device
            sampler.update(events["targets"][:, 0].to(device), events["targets"][:, 1].bool().to(device))

    def _replica_digest(self) -> int:
        summaries = [summary for part in self.parts for summary in part.replica_summaries()]
        digest = hashlib.blake2b(repr(summaries).encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little", signed=True)

    def synchronize(self) -> None:
        if not self._initialized:
            raise RuntimeError("Initialize distributed task state before synchronizing.")
        failure, digest = None, 0
        try:
            events = self._local_events()
        except Exception as error:
            # Still enter the collectives below, so that no rank waits for this one.
            failure, events = f"{type(error).__name__}: {error}", None
        packets = self._all_gather(events)
        if packets is not None:
            try:
                self._merge_events(self._ordered(packets))
                digest = self._replica_digest()
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
        status = torch.tensor([failure is not None, digest], dtype=torch.long, device=self.device)
        statuses = [torch.empty_like(status) for _ in range(self.world_size)]
        dist.all_gather(statuses, status)
        statuses = torch.stack(statuses).cpu().tolist()
        failed = [rank for rank, (error, _) in enumerate(statuses) if error]
        if failed:
            raise RuntimeError(f"Distributed task synchronization failed: "
                               f"{failure if failure is not None else f'on rank {failed[0]}'}")
        if len({value for _, value in statuses}) != 1:
            raise RuntimeError("Distributed task synchronization failed: the curriculum replicas diverged.")
        term = self.reset_sampler
        if term is not None:
            # Rank zero's tensor arithmetic is authoritative, as for a checkpoint.
            for tensor in (term._target_sampler.success_ema, term._target_sampler.outcomes):
                staged = tensor.to(self.device)
                dist.broadcast(staged, src=0)
                tensor.copy_(staged)
            term._distributed_target_outcomes.clear()
        for part in self.parts:
            part.after_synchronize()


__all__ = ["DistributedPart", "DistributedTaskState", "LOAD_STATUS_WORDS", "exchange_load_status"]
