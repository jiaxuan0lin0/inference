"""Read, write and construct current-format checkpoints without changing live state."""
from __future__ import annotations

import copy
import hashlib
import os

import torch

from .schema import (
    CHECKPOINT_SCHEMA_VERSION,
    INFOS_KEY,
    CheckpointHeader,
    IncompatibleCheckpoint,
    read_header,
)


def read(path, map_location="cpu") -> tuple[dict, CheckpointHeader]:
    loaded = torch.load(path, weights_only=True, map_location=map_location)
    return loaded, read_header(loaded)


# Bytes per write() of a checkpoint file: one page. Linux's buffered write path (iomap: xfs, kernel 6.6+) sizes each new
# page-cache folio by the write, so torch.save to a path - one write() per storage - asks for 2 MiB folios, and on a node
# with fragmented free memory every failed high-order attempt goes through direct compaction before it falls back: rank
# 0 of aot_s8_B (anode03, 11-19) wrote its 2 GB checkpoints CPU-bound in the kernel at ~16 MB/s, 60-450 s each. A
# page-sized write takes single pages.
WRITE_BYTES = os.sysconf("SC_PAGE_SIZE")


class _PageWrites:
    """The file object torch.save writes through: every write reaches the file in WRITE_BYTES pieces. The writes are
    sequential (no seek), so ``digest`` hashes the file's bytes as written."""

    def __init__(self, fd: int):
        self._fd = fd
        self.digest = hashlib.sha256()

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        self.digest.update(view)
        for start in range(0, len(view), WRITE_BYTES):
            piece = view[start:start + WRITE_BYTES]
            while len(piece):
                piece = piece[os.write(self._fd, piece):]
        return len(view)

    def flush(self) -> None:
        pass


def write(payload: dict, path) -> str:
    """``torch.save(payload, path)`` in page-sized writes (_PageWrites): torch.load reads back the same objects. Returns
    the written file's sha256 (hex).

    The file at ``path`` is replaced atomically: the payload goes to a sibling temporary file, which is flushed to disk
    and then renamed over ``path`` (the directory entry flushed after). An interrupted or failed save leaves an existing
    ``path`` untouched and removes its temporary file; a reader never sees a partial checkpoint."""
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    temporary = os.path.join(directory, f".{os.path.basename(path)}.{os.getpid()}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
    try:
        try:
            writes = _PageWrites(fd)
            torch.save(payload, writes)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return writes.digest.hexdigest()


def load_hashed(path, map_location="cpu"):
    """A file ``write`` wrote: (its objects, the file's sha256 hex). One open file is hashed, then read back from its
    start, so the digest is of the bytes torch.load reads even if the path is replaced meanwhile."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        stream.seek(0)
        return torch.load(stream, weights_only=True, map_location=map_location), digest.hexdigest()


def payload(alg_payload: dict, iteration: int, stage: str, contract: dict, state: dict, provenance: list,
            infos: dict | None) -> dict:
    information = copy.deepcopy(infos) if infos is not None else {}
    if not isinstance(information, dict):
        raise IncompatibleCheckpoint("Checkpoint infos must be a dictionary or None")
    information[INFOS_KEY] = {"schema_version": CHECKPOINT_SCHEMA_VERSION, "stage": stage,
                            "contract": copy.deepcopy(contract), "state": state,
                            "provenance": copy.deepcopy(provenance)}
    result = {**alg_payload, "iter": iteration, "infos": information}
    read_header(result)
    return result


def require_stage(header, stage_id: str) -> None:
    """A stage loads only its own checkpoints (no stage initializes from another's)."""
    if header.stage != stage_id:
        raise IncompatibleCheckpoint(f"Checkpoint stage {header.stage!r} differs from {stage_id!r}")


def require_equal(saved: dict, live: dict, sources: dict, *, what: str, skip=()) -> None:
    from .shared_contract import contract_diff

    differences = contract_diff(saved, live, sources, skip=skip)
    if differences:
        raise IncompatibleCheckpoint(what + " differs:\n" + "\n".join(differences))
