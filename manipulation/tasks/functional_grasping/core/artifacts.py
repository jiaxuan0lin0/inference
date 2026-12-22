"""Deterministic payload digests and explicit artifact headers."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

ARTIFACT_SCHEMA_VERSION = 1
HEADER_KEY = "header"
SIDECAR_SUFFIX = ".header.json"


@dataclass(frozen=True)
class ArtifactHeader:
    kind: str
    digest: str
    target_set: str | None = None
    provenance: tuple[dict, ...] = ()
    schema_version: int = ARTIFACT_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {"kind": self.kind, "schema_version": self.schema_version, "digest": self.digest,
                "target_set": self.target_set, "provenance": list(self.provenance)}

    @classmethod
    def from_dict(cls, data: dict) -> ArtifactHeader:
        if not isinstance(data, dict):
            raise ValueError("Artifact header must be a dictionary")  # noqa: TRY004 - malformed serialized format
        for key in ("kind", "schema_version", "digest", "target_set", "provenance"):
            if key not in data:
                raise ValueError(f"Artifact header is missing {key}")
        if type(data["schema_version"]) is not int or data["schema_version"] != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported artifact schema_version {data['schema_version']!r}")
        if not isinstance(data["kind"], str) or not isinstance(data["digest"], str):
            raise ValueError("Artifact kind and digest must be strings")  # noqa: TRY004 - malformed serialized format
        if data["target_set"] is not None and not isinstance(data["target_set"], str):
            raise ValueError("Artifact target_set must be a string or None")
        if not isinstance(data["provenance"], list) or not all(isinstance(event, dict) for event in data["provenance"]):
            raise ValueError("Artifact provenance must be a list of dictionaries")
        return cls(data["kind"], data["digest"], data["target_set"], tuple(data["provenance"]), data["schema_version"])


def content_digest(payload: Any) -> str:
    digest = hashlib.sha256()

    def feed(tag, content):
        digest.update(tag)
        digest.update(str(len(content)).encode())
        digest.update(b":")
        digest.update(content)

    def visit(value, top=False):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            feed(b"dtype", str(tensor.dtype).encode())
            feed(b"shape", repr(tuple(tensor.shape)).encode())
            feed(b"tensor", tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, Mapping):
            keys = sorted(key for key in value if not (top and key == HEADER_KEY))
            feed(b"mapping", str(len(keys)).encode())
            for key in keys:
                visit(key)
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            feed(b"sequence", str(len(value)).encode())
            for item in value:
                visit(item)
        elif value is None or isinstance(value, (str, bool, int, float, bytes)):
            feed(type(value).__name__.encode(), repr(value).encode())
        else:
            raise TypeError(f"Unsupported artifact payload type: {type(value).__name__}")

    visit(payload, True)
    return digest.hexdigest()


def write_artifact(path: str | Path, payload: dict, header: ArtifactHeader) -> Path:
    if header.digest != content_digest(payload):
        raise ValueError("Artifact header digest differs from the payload")
    require_kind(header, header.kind)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**payload, HEADER_KEY: header.to_dict()}, path)
    return path


def write_sidecar(stem: str | Path, header: ArtifactHeader) -> Path:
    require_kind(header, header.kind)
    path = Path(str(stem) + SIDECAR_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(header.to_dict(), indent=2, allow_nan=False) + "\n")
    return path


def read_artifact(path: str | Path, kind: str, *, target_set: str | None = None) -> tuple[ArtifactHeader, dict]:
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(loaded, dict) or HEADER_KEY not in loaded:
        raise ValueError("Artifact is missing its header")
    header = ArtifactHeader.from_dict(loaded[HEADER_KEY])
    payload = {key: value for key, value in loaded.items() if key != HEADER_KEY}
    if header.digest != content_digest(payload):
        raise ValueError("Artifact digest differs from the payload")
    require_kind(header, kind, target_set=target_set)
    return header, payload


def read_sidecar(stem: str | Path, kind: str, payload: Any, *, target_set: str | None = None) -> ArtifactHeader:
    header = ArtifactHeader.from_dict(json.loads(Path(str(stem) + SIDECAR_SUFFIX).read_text()))
    if header.digest != content_digest(payload):
        raise ValueError("Artifact digest differs from the payload")
    require_kind(header, kind, target_set=target_set)
    return header


def read_bound_sidecar(stem: str | Path, kind: str, *, target_set: str | None = None) -> ArtifactHeader:
    """``stem``'s sidecar header, refused unless it is of ``kind`` (and bound to ``target_set``): the binding alone, the
    payload unread - its digest is the offline check's (read_sidecar)."""
    header = ArtifactHeader.from_dict(json.loads(Path(str(stem) + SIDECAR_SUFFIX).read_text()))
    require_kind(header, kind, target_set=target_set)
    return header


def require_kind(header: ArtifactHeader, kind: str, *, target_set: str | None = None) -> None:
    if type(header.schema_version) is not int or header.schema_version != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(f"Artifact schema {header.schema_version!r} differs from {ARTIFACT_SCHEMA_VERSION}")
    if header.kind != kind:
        raise ValueError(f"Artifact kind {header.kind!r} differs from {kind!r}")
    if target_set is not None and header.target_set != target_set:
        raise ValueError(f"Artifact target_set {header.target_set!r} differs from {target_set!r}")


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "HEADER_KEY",
    "SIDECAR_SUFFIX",
    "ArtifactHeader",
    "content_digest",
    "read_artifact",
    "read_bound_sidecar",
    "read_sidecar",
    "require_kind",
    "write_artifact",
    "write_sidecar",
]
