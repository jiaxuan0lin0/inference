"""The frozen v2 object-shape table's global inputs (object_shape_v2_local, ported from exp/ctx-dr-pilot100-20261110
``shape/policy_table.py``: the global part only - no local field, no decoder, no v3 structure context).

Per object (30 columns):

* the frozen encoder's whitened global feature of the object's recorded 2048-point cloud at unit radius (26 kept
  directions in the shipped file, ``feature``);
* the standardized metric size ``(scale x [radius, x, y, z extents]_unit - mean) / std`` with the frozen file's size
  statistics (``size_mean`` / ``size_std``).

The table file covers the dataset's 5,694 source objects; it was built offline from the frozen encoder file whose digest
its provenance records (``frozen_sha256``). An object missing from the table is an error here: encoding a new object is
the offline builder's job (exp/hr-shape-20261109), never the training environment's.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

POLICY_SHAPE_TABLE_SCHEMA = "functional_grasping.policy_shape_table/v1"
POLICY_SHAPE_TABLE_PATH = Path(
    "/home/scc/pb24261876/ws/datasets/sharpa_object_shape_v2_local_policy/policy_shape_table.pt")
SIZE_COLUMNS = ("size_radius", "size_x_extent", "size_y_extent", "size_z_extent")

_DIGESTS: dict[tuple[str, int, int], str] = {}
_TABLES: dict[tuple[str, int, int], dict] = {}


def _file_key(path: str | Path) -> tuple[str, int, int]:
    path = Path(path)
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def load_table(path: str | Path) -> dict:
    """The table file's content (CPU tensors), read once per process for an unchanged file; treat it as read-only."""
    key = _file_key(path)
    if key not in _TABLES:
        _TABLES.clear()
        _TABLES[key] = torch.load(path, map_location="cpu", weights_only=False)
    return _TABLES[key]


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, computed once per process for an unchanged file (path, size, mtime)."""
    key = _file_key(path)
    if key not in _DIGESTS:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        _DIGESTS[key] = digest.hexdigest()
    return _DIGESTS[key]


class PolicyShapeTable:
    """The global shape inputs (objects, feature + 4) of a fixed list of scene objects (``names`` with ``scales``)."""

    def __init__(self, path: str | Path, names: Sequence[str], scales: Sequence[float],
                 device: str | torch.device = "cpu") -> None:
        table = load_table(path)
        if table.get("schema") != POLICY_SHAPE_TABLE_SCHEMA:
            raise ValueError(f"{path} is not a {POLICY_SHAPE_TABLE_SCHEMA} file (got {table.get('schema')!r}).")
        if len(names) != len(scales) or not len(names):
            raise ValueError("Every scene object needs one name and one scale.")
        row_of = {name: row for row, name in enumerate(table["names"])}
        missing = [name for name in names if name not in row_of]
        if missing:
            raise ValueError(f"Objects {missing} are not in the frozen object-shape table {path}; encode them offline "
                             "with the table builder (exp/hr-shape-20261109 shape/policy_table.py) first.")
        scales = np.asarray(scales, dtype=np.float64)
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("Object scales must be positive and finite.")
        rows = torch.as_tensor([row_of[name] for name in names])
        self.path = str(path)
        self.names = list(names)
        self.feature_width = int(table["feature"].shape[1])
        provenance = table.get("provenance", {})
        self.frozen_sha256 = str(provenance.get("frozen_sha256", ""))
        self.frozen_schema = str(provenance.get("frozen_schema", ""))
        if not self.frozen_sha256:
            raise ValueError(f"{path} does not record its frozen encoder file's digest.")
        size_unit = torch.cat((table["radius_unit"][rows, None], table["extents_unit"][rows]), dim=1)
        size = (torch.as_tensor(scales)[:, None] * size_unit - table["size_mean"]) / table["size_std"]
        self.global_inputs = torch.cat((table["feature"][rows].double(), size), dim=1).float().to(device)
        if not bool(torch.isfinite(self.global_inputs).all()):
            raise ValueError(f"{path} gives non-finite shape inputs.")
        self.radius_m = (torch.as_tensor(scales) * table["radius_unit"][rows]).float().to(device)

    @property
    def global_input_dim(self) -> int:
        return int(self.global_inputs.shape[1])

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(f"shape_feature_{j:02d}" for j in range(self.feature_width)) + SIZE_COLUMNS


__all__ = ["POLICY_SHAPE_TABLE_PATH", "POLICY_SHAPE_TABLE_SCHEMA", "PolicyShapeTable", "SIZE_COLUMNS", "file_sha256"]
