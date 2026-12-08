"""Collectives of Python objects and results that fail on every rank together (B2, Codex r8 / r9).

torch.distributed's gather_object / broadcast_object_list pickle and stage their argument on the calling rank before any
communication: an object that does not pickle, or a memory failure while pickling or staging it, raises on that rank
alone while its peers wait in the collective until the process group's timeout. These helpers encode under a guard,
agree on every rank's status with small fixed collectives, move the agreed byte buffers and decode under a guard again:
either every rank returns, or every rank raises CollectiveFailure.

Their control words are reserved once per process group and device (control(): the task states reserve them when
they initialize) and reused, so no protocol allocates before its first agreement; a failure sets its numeric flag in
the handler, and its message is rendered only after the flag was agreed (_describe never raises)."""

from __future__ import annotations

import pickle
from collections.abc import Callable

import torch
import torch.distributed as dist


class CollectiveFailure(RuntimeError):
    """A guarded collective failed on some rank; raised on every rank together."""


class ControlWords:
    """The reserved control buffers of one process group on one device: ``flags`` int64[world size] (agree: every
    rank's failure flag in its own slot, summed), ``lengths`` int64[world size] (every rank's byte length), ``word``
    int64[1] (rank 0's published code or length) and ``status`` int64[world size + 2] (rank 0's checkpoint status:
    failed, rows per round, every rank's row count); further fixed buffers by name (reserve)."""

    def __init__(self, device) -> None:
        self.device = torch.device(device)
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self.flags = torch.zeros(self.world_size, dtype=torch.long, device=self.device)
        self.lengths = torch.zeros(self.world_size, dtype=torch.long, device=self.device)
        self.word = torch.zeros(1, dtype=torch.long, device=self.device)
        self.status = torch.zeros(self.world_size + 2, dtype=torch.long, device=self.device)
        self._named = {}

    def reserve(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        """The fixed int64 buffer ``name`` of ``shape`` (allocated at its first call - a task state's initialization)."""
        buffer = self._named.get(name)
        if buffer is None or tuple(buffer.shape) != tuple(shape):
            buffer = self._named[name] = torch.zeros(shape, dtype=torch.long, device=self.device)
        return buffer

    def agree(self, failed: bool) -> list[int]:
        """Every rank's failure flag (one all_reduce of ``flags``): the failing ranks, the same list on every rank."""
        self.flags.zero_()
        self.flags[self.rank] = 1 if failed else 0
        dist.all_reduce(self.flags)
        return [rank for rank, value in enumerate(self.flags.tolist()) if value]

    def publish(self, failed: bool) -> bool:
        """Rank 0's failure code (``failed`` on rank 0) on every rank (one broadcast of ``word``)."""
        self.word.fill_(1 if failed and self.rank == 0 else 0)
        dist.broadcast(self.word, src=0)
        return bool(self.word.item())


_CONTROL: dict[tuple, ControlWords] = {}


def control(device) -> ControlWords:
    """The process group's control words on ``device`` (reserved at the first call: every rank's task state calls it
    when it initializes)."""
    key = (torch.device(device), dist.get_rank(), dist.get_world_size())
    words = _CONTROL.get(key)
    if words is None:
        words = _CONTROL[key] = ControlWords(device)
    return words


def describe(error: BaseException) -> str:
    """``error``'s one-line diagnostic "Type: message" (never raises: an exception whose __str__ fails is named
    alone)."""
    try:
        return f"{type(error).__name__}: {error}"
    except Exception:
        try:
            return f"{type(error).__name__} (unprintable)"
        except Exception:
            return "an unprintable error"


def _raise_agreed(failed: list[int], error: BaseException | None, rank: int, what: str, stage: str) -> None:
    if failed:
        raise CollectiveFailure(f"The {what} could not be {stage} on rank(s) {failed}"
                                + (f" (rank {rank}: {describe(error)})" if error is not None else ""))


def gather_to_root(build: Callable[[], object], device, *, what: str) -> list | None:
    """Collective: every rank's ``build()`` to rank 0 (a list in rank order there, None elsewhere). Each rank builds
    and pickles under a guard; one all_reduce of the reserved lengths carries every rank's byte length (-1: failed);
    the send buffer (and rank 0's receive buffers, one per rank) of the longest length are allocated under a guard and
    agreed; one dist.gather moves them; rank 0 decodes under a guard, agreed once more. A failure at any step raises
    CollectiveFailure on every rank."""
    words = control(device)
    rank, world_size = words.rank, words.world_size
    error, data = None, b""
    try:
        data = pickle.dumps(build(), protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as caught:
        error = caught
    words.lengths.zero_()
    words.lengths[rank] = -1 if error is not None else len(data)
    dist.all_reduce(words.lengths)
    sizes = words.lengths.tolist()
    _raise_agreed([r for r, size in enumerate(sizes) if size < 0], error, rank, what, "encoded")
    longest = max(sizes)
    send, received = None, None
    try:
        send = torch.zeros(longest, dtype=torch.uint8, device=device)
        send[:len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
        del data
        if rank == 0:
            received = [torch.empty(longest, dtype=torch.uint8, device=device) for _ in range(world_size)]
    except Exception as caught:
        error = caught
    _raise_agreed(words.agree(error is not None), error, rank, what, "staged")
    dist.gather(send, received, dst=0)
    del send
    objects = None
    if rank == 0:
        try:
            objects = [pickle.loads(buffer[:size].cpu().numpy().tobytes()) for buffer, size in zip(received, sizes)]
        except Exception as caught:
            error = caught
        del received
    _raise_agreed(words.agree(error is not None), error, rank, what, "decoded")
    return objects


def broadcast_from_root(build: Callable[[], object], device, *, what: str):
    """Collective: rank 0's ``build()`` on every rank. Rank 0 builds and pickles under a guard and broadcasts its byte
    length (-1: failed) in the reserved word; every rank allocates the buffer under a guard (agreed); one
    dist.broadcast moves it; every rank decodes under a guard, agreed once more. A failure at any step raises
    CollectiveFailure on every rank."""
    words = control(device)
    rank = words.rank
    error, data = None, b""
    if rank == 0:
        try:
            data = pickle.dumps(build(), protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as caught:
            error = caught
    words.word.fill_(-1 if error is not None else len(data))
    dist.broadcast(words.word, src=0)
    size = int(words.word.item())
    _raise_agreed([0] if size < 0 else [], error, rank, what, "encoded")
    buffer = None
    try:
        if rank == 0:
            buffer = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
        else:
            buffer = torch.empty(size, dtype=torch.uint8, device=device)
        del data
    except Exception as caught:
        error = caught
    _raise_agreed(words.agree(error is not None), error, rank, what, "staged")
    dist.broadcast(buffer, src=0)
    value = None
    try:
        value = pickle.loads(buffer.cpu().numpy().tobytes())
    except Exception as caught:
        error = caught
    del buffer
    _raise_agreed(words.agree(error is not None), error, rank, what, "decoded")
    return value


def root_result(error: BaseException | None, device, *, what: str) -> str | None:
    """Collective, after rank 0's own work (``error``: its failure; None on success and on every other rank): rank 0's
    failure code is published in the reserved word before any diagnostic is rendered; on a failure its diagnostic
    (describe) follows in a guarded broadcast. Returns None on success, else the diagnostic - the same on every rank
    ("unavailable" if it could not be sent), so every rank raises together."""
    if not control(device).publish(error is not None):
        return None
    return root_diagnostic(error, device, what=what)


def root_diagnostic(error: BaseException | None, device, *, what: str) -> str:
    """Collective, after every rank learned that rank 0 failed: rank 0's diagnostic (describe(error)) on every rank in a
    guarded broadcast - "(its diagnostic is unavailable)" on every rank if it cannot be sent."""
    try:
        return broadcast_from_root(lambda: describe(error), device, what=f"{what} diagnostic")
    except CollectiveFailure:
        return "(its diagnostic is unavailable)"


__all__ = ["CollectiveFailure", "ControlWords", "broadcast_from_root", "control", "describe", "gather_to_root",
           "root_diagnostic", "root_result"]
