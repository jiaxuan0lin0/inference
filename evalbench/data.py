"""Where a run's data files are: the data root, the directory the environment variable ``EVALBENCH_DATA`` names.

The asset index of a manifest split is ``<data root>/index/<split>.json`` (``read_index``; ``TargetSpec.target_set`` is
the split's key). The index and the scene exports (assets/static.py) name their files by path: an absolute path is used
as written, a relative one is relative to the data root (``data_path``). A TargetSet's own asset locations are relative
to its directory (core/targets/target_set.py). On the cluster the root is the target-asset directory
(assets/targets ``ASSET_ROOT``), its indexes naming absolute paths; the relocatable bundle (README, ``mujoco_test`` of the
checkpoint repository) names every file relative to its root.
"""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path

DATA_ROOT_VARIABLE = "EVALBENCH_DATA"


def data_root() -> Path:
    root = os.environ.get(DATA_ROOT_VARIABLE)
    if not root:
        raise RuntimeError(f"Set {DATA_ROOT_VARIABLE} to the benchmark's data root (evalbench/data.py).")
    return Path(root)


def data_path(path: str | Path) -> Path:
    """``path`` as written when absolute, else under the data root."""
    path = Path(path)
    return path if path.is_absolute() else data_root() / path


@functools.lru_cache(maxsize=None)
def read_index(key: str) -> dict:
    """The asset index of manifest split ``key`` (assets/targets/index.py builds it); target ids are its string keys."""
    return json.loads((data_root() / "index" / f"{key}.json").read_text())


__all__ = ["DATA_ROOT_VARIABLE", "data_path", "data_root", "read_index"]
