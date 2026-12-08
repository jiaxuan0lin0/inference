"""Native rollout-start checkpoint evidence, independent of periodic model saves.

The immutable bytes identify the policy/training state before the first action.
Observation normalizers continue updating during collection; this snapshot does
not assert exact replay of a later action or of the simulator state.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile

import torch

from manipulation.tasks.functional_grasping.core.checkpoint import store
from manipulation.tasks.functional_grasping.core.checkpoint.schema import INFOS_KEY

BOUNDARY = "before_first_rollout_action"
PROOF_KEYS = {"sha256", "iteration", "rollout_iteration", "boundary", "rank", "path"}


@dataclass(frozen=True)
class CapturedCheckpoint:
    data: bytes
    sha256: str
    iteration: int


def capture(runner) -> CapturedCheckpoint:
    """Validate and immediately serialize rank-local state without a logger upload."""
    information = runner._checkpoint_information()
    native = information[INFOS_KEY]
    payload = store.payload(runner.alg.save(), runner.current_learning_iteration,
                            runner.STAGE_ID, native["contract"], native["state"],
                            native["provenance"], None)
    stream = io.BytesIO()
    torch.save(payload, stream)
    data = stream.getvalue()
    return CapturedCheckpoint(data, hashlib.sha256(data).hexdigest(), payload["iter"])


def checkpoint_relative_path(rank, rollout_iteration, digest):
    return f"pose_pool/source_checkpoints/rank{rank}_rollout{rollout_iteration:05d}_{digest}.pt"


def persist(snapshot: CapturedCheckpoint, directory, *, rank: int, rollout_iteration: int):
    """Publish immutable bytes atomically, refusing a conflicting existing file."""
    if type(rank) is not int or rank < 0 or type(rollout_iteration) is not int or rollout_iteration < 0:
        raise ValueError("Invalid rank or rollout iteration")
    relative = checkpoint_relative_path(rank, rollout_iteration, snapshot.sha256)
    path = Path(directory) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".capture-", suffix=".tmp", dir=path.parent)
    created = False
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(snapshot.data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
            created = True
        except FileExistsError:
            if path.read_bytes() != snapshot.data:
                raise ValueError("Immutable source checkpoint already exists with different bytes")
    finally:
        Path(temporary).unlink(missing_ok=True)
    proof = {"sha256": snapshot.sha256, "iteration": snapshot.iteration,
             "rollout_iteration": rollout_iteration, "boundary": BOUNDARY,
             "rank": rank, "path": relative}
    return proof, path, created


def from_provenance(header, *, required=False):
    proofs = [event["inputs"]["source_checkpoint"] for event in header.provenance
              if isinstance(event.get("inputs"), dict) and "source_checkpoint" in event["inputs"]]
    if not proofs and not required:
        return None
    if len(proofs) != 1:
        raise ValueError("Raw discovery requires exactly one source checkpoint proof")
    return copy.deepcopy(proofs[0])


def validate(proof, raw_path, header, identities):
    """Require exact source bytes, native schema and the producing rank/selection."""
    if not isinstance(proof, dict) or set(proof) != PROOF_KEYS:
        raise ValueError("Invalid source checkpoint proof fields")
    digest = proof["sha256"]
    if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None:
        raise ValueError("Invalid source checkpoint SHA256")
    for key in ("iteration", "rollout_iteration", "rank"):
        if type(proof[key]) is not int or proof[key] < 0:
            raise ValueError("Invalid source checkpoint " + key)
    if proof["boundary"] != BOUNDARY or proof["rollout_iteration"] - proof["iteration"] not in (0, 1):
        raise ValueError("Source checkpoint is not a rollout-start snapshot")
    relative = checkpoint_relative_path(proof["rank"], proof["rollout_iteration"], digest)
    if proof["path"] != relative:
        raise ValueError("Source checkpoint path differs from its exact rank/iteration/SHA identity")
    raw_path = Path(raw_path)
    if (raw_path.parent.name != "raw" or raw_path.parent.parent.name != "pose_pool"
            or raw_path.name != f'rank{proof["rank"]}_iteration{proof["rollout_iteration"]:05d}.pt'):
        raise ValueError("Raw discovery filename differs from its source checkpoint proof")
    producers = [event for event in header.provenance
                 if isinstance(event.get("inputs"), dict) and "source_checkpoint" in event["inputs"]]
    if len(producers) != 1 or producers[0].get("parameters") != {
            "rank": proof["rank"], "iteration": proof["rollout_iteration"]}:
        raise ValueError("Raw producer rank/iteration differs from source checkpoint proof")
    path = raw_path.parents[2] / relative
    # Read once: digest validation and native parsing operate on the same bytes.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Source checkpoint SHA256 does not match its bytes")
    payload, native = store.read(io.BytesIO(data))
    store.require_stage(native, "pose_search")
    if payload["iter"] != proof["iteration"]:
        raise ValueError("Source checkpoint iteration differs from its native saved iteration")
    targets = native.contract["shared"].get("targets")
    if not isinstance(targets, dict) or set(targets) != {"target_set", "ids", "content_digests"}:
        raise ValueError("Source checkpoint has no native target identity contract")
    if targets["target_set"] != identities.target_set:
        raise ValueError("Source checkpoint TargetSet differs from the raw artifact")
    if (not isinstance(targets["ids"], list) or not targets["ids"]
            or any(type(label) is not int or label <= 0 for label in targets["ids"])
            or len(set(targets["ids"])) != len(targets["ids"])
            or not isinstance(targets["content_digests"], list)
            or len(targets["ids"]) != len(targets["content_digests"])):
        raise ValueError("Source checkpoint target selection is malformed")
    selected = dict(zip(targets["ids"], targets["content_digests"], strict=True))
    recorded = producers[0]["inputs"].get("targets")
    if not isinstance(recorded, dict) or recorded != {str(k): v for k, v in selected.items()}:
        raise ValueError("Source checkpoint ordered selection differs from raw target identities")
    for label, digest in identities.targets.items():
        if label in selected and selected[label] != digest:
            raise ValueError("Source checkpoint target content differs from validation selection")
    return copy.deepcopy(proof)
