"""EpisodeResult rows on disk: JSON lines (one result per line, append-only per lane, merged per run), read back as
dicts or a flat pandas table (``judge.*``, ``compute.*``, ``condition.*`` columns) joined with the manifest's labels.
Parquet is written next to the jsonl when pyarrow is importable (not in env_mujoco4 today)."""
from __future__ import annotations

import json
from pathlib import Path

from evalbench.core.types import EpisodeResult
from evalbench.protocol.manifest import to_jsonable


def result_row(result: EpisodeResult) -> dict:
    return to_jsonable(result)


def append(path: str | Path, result: EpisodeResult) -> None:
    with Path(path).open("a") as handle:
        handle.write(json.dumps(result_row(result), separators=(",", ":")) + "\n")
        handle.flush()


def read(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def done_ids(directory: str | Path) -> set[str]:
    """Episode ids already written by any lane of a run directory (resume)."""
    return {row["spec_id"] for path in Path(directory).glob("results*.jsonl") for row in read(path)}


def merge(directory: str | Path) -> Path:
    """Merge the lanes' files into ``results.jsonl`` (one row per episode id, the first written)."""
    directory = Path(directory)
    seen, rows = set(), []
    for path in sorted(directory.glob("results.lane*.jsonl")):
        for row in read(path):
            if row["spec_id"] not in seen:
                seen.add(row["spec_id"])
                rows.append(row)
    out = directory / "results.jsonl"
    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return out
    frame(rows).to_parquet(directory / "results.parquet")
    return out


def _value(v):
    if isinstance(v, str) and v in ("inf", "-inf", "nan"):
        return float(v)
    return v


def frame(rows: list[dict], specs=None):
    """A flat table of result rows; with ``specs`` (EpisodeSpec list) the manifest's split, ids and labels joined in
    (``label.<name>`` columns)."""
    import pandas as pd

    flat = pd.json_normalize(rows, sep=".")
    flat = flat.map(_value) if hasattr(flat, "map") else flat.applymap(_value)
    if specs is not None:
        meta = pd.DataFrame([{"spec_id": s.episode_id, "split": s.split.value, "object_key": s.target.object_key,
                              "grasp_id": s.target.grasp_id, "target_id": s.target.target_id, "rest_mode": s.rest_mode,
                              **{f"label.{k}": v for k, v in s.labels.items()
                                 if isinstance(v, (bool, int, float, str)) or v is None}} for s in specs])
        flat = flat.merge(meta, on="spec_id", how="left")
    return flat
