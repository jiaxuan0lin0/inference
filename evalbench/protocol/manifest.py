"""Manifests as JSON lines: one EpisodeSpec per line, a header next to it, frozen before any run.

``<dir>/<name>.jsonl`` holds the episodes in run order; ``<dir>/<name>.header.json`` the generation record (sources,
seeds, frozen thresholds, counts); ``<dir>/FROZEN.json`` - written once by ``freeze`` - the sha256 of every manifest
file. ``load_manifest`` refuses a manifest whose bytes changed after the freeze, so every method runs the identical,
pre-registered list.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np

from evalbench.core.types import Disturbance, EpisodeSpec, Split, TargetSpec

FROZEN_FILE = "FROZEN.json"
_TARGET_ARRAYS = ("palm_position_object", "palm_quaternion_object", "hand_q_grasp", "hand_q_pregrasp",
                  "reference_fingers")
_SPEC_ARRAYS = ("rest_quaternion", "object_xy", "start_arm_q", "start_hand_q", "object_start_pose")


def to_jsonable(value):
    """Plain JSON values: numpy arrays / scalars to lists / numbers, enums to their values, dataclasses to dicts,
    non-finite floats to strings (``"inf"``, ``"-inf"``, ``"nan"``)."""
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def _float(value):
    return float(value) if not isinstance(value, str) else float(value)


def spec_to_json(spec: EpisodeSpec) -> dict:
    return to_jsonable(spec)


def spec_from_json(row: dict) -> EpisodeSpec:
    target = dict(row["target"])
    for key in _TARGET_ARRAYS:
        target[key] = np.asarray(target[key], dtype=bool if key == "reference_fingers" else np.float64)
    fields = dict(row)
    fields["split"] = Split(row["split"])
    fields["target"] = TargetSpec(**target)
    for key in _SPEC_ARRAYS:
        if fields.get(key) is not None:
            fields[key] = np.asarray(fields[key], dtype=np.float64)
    for key in ("rest_height_m", "object_yaw_rad", "lift_height_m", "table_blocked_mm", "table_height_shift_m"):
        fields[key] = _float(fields[key])
    if fields.get("object_mass_range") is not None:
        fields["object_mass_range"] = tuple(float(v) for v in fields["object_mass_range"])
    if fields.get("disturbance") is not None:
        fields["disturbance"] = Disturbance(**fields["disturbance"])
    known = {f.name for f in dataclasses.fields(EpisodeSpec)}
    return EpisodeSpec(**{k: v for k, v in fields.items() if k in known})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(directory: str | Path, name: str, specs: list[EpisodeSpec], header: dict) -> Path:
    """Write ``<name>.jsonl`` and ``<name>.header.json`` (refused once the directory is frozen)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / FROZEN_FILE).exists():
        raise FileExistsError(f"{directory} is frozen; build new manifests in a new directory.")
    ids = [spec.episode_id for spec in specs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Manifest {name} repeats episode ids.")
    path = directory / f"{name}.jsonl"
    with path.open("w") as handle:
        for spec in specs:
            handle.write(json.dumps(spec_to_json(spec), separators=(",", ":")) + "\n")
    (directory / f"{name}.header.json").write_text(json.dumps(to_jsonable({**header, "name": name,
                                                                           "episodes": len(specs)}), indent=1) + "\n")
    return path


def write_id_list(directory: str | Path, name: str, rows: list[dict], header: dict) -> Path:
    """A subset of other manifests by episode id (e.g. the expensive methods' panel), with per-row weights."""
    directory = Path(directory)
    path = directory / f"{name}.ids.jsonl"
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(to_jsonable(row), separators=(",", ":")) + "\n")
    (directory / f"{name}.header.json").write_text(json.dumps(to_jsonable({**header, "name": name,
                                                                           "episodes": len(rows)}), indent=1) + "\n")
    return path


def freeze(directory: str | Path, note: str = "") -> dict:
    """Freeze every manifest file of ``directory`` (once)."""
    directory = Path(directory)
    target = directory / FROZEN_FILE
    if target.exists():
        raise FileExistsError(f"{directory} is already frozen.")
    files = sorted(p for p in directory.iterdir() if p.suffix in (".jsonl", ".json") and p.name != FROZEN_FILE)
    record = {"frozen_at": datetime.now().isoformat(timespec="seconds"), "note": note,
              "files": {p.name: _sha256(p) for p in files}}
    target.write_text(json.dumps(record, indent=1) + "\n")
    return record


def _check_frozen(path: Path) -> None:
    record_path = path.parent / FROZEN_FILE
    if not record_path.exists():
        raise ValueError(f"{path.parent} is not frozen (evalbench.protocol.manifest.freeze) - a benchmark run reads only "
                         "frozen manifests.")
    expected = json.loads(record_path.read_text())["files"].get(path.name)
    if expected != _sha256(path):
        raise ValueError(f"{path} changed after the freeze.")


def load_manifest(path: str | Path, *, require_frozen: bool = True) -> list[EpisodeSpec]:
    path = Path(path)
    if require_frozen:
        _check_frozen(path)
    with path.open() as handle:
        return [spec_from_json(json.loads(line)) for line in handle if line.strip()]


def load_ids(path: str | Path, *, require_frozen: bool = True) -> list[dict]:
    path = Path(path)
    if require_frozen:
        _check_frozen(path)
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select(manifests: dict[str, list[EpisodeSpec]], ids: list[str]) -> list[EpisodeSpec]:
    """The specs of ``ids`` (in that order) from several loaded manifests."""
    index = {spec.episode_id: spec for specs in manifests.values() for spec in specs}
    return [index[i] for i in ids]
