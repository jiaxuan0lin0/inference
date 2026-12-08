"""The authored-mass object assets a TargetSet object refers to: the (object, scale) USDs of the dataset
sharpa_functional_grasp_v3_mass (scripts/functional_grasping/targets/build_authored_mass_dataset.py) and, for the
repository's 6 cm DexCube, its own USD (authored mass, PhysX's exact cube centre and inertia)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..scene.object_mass_properties import nominal_mass_properties
from .target_set import sha256_file

DEFAULT_AUTHORED_MASS_DATASET = Path("/home/scc/pb24261876/ws/datasets/sharpa_functional_grasp_v3_mass")
# The asset-root name of the dataset in a TargetSet's asset locations.
AUTHORED_MASS_ROOT = "v3_mass"


def read_authored_pairs(root: str | Path) -> dict[tuple[str, float], dict]:
    """The dataset manifest's rows by (object name, float32 dataset-scale token)."""
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    return {(row["object_name"], float(np.float32(row["scale"]))): row for row in manifest["pairs"]}


def authored_object_fields(root: str | Path, row: dict) -> dict:
    """A TargetSet object's ``usd`` (in the ``AUTHORED_MASS_ROOT`` root) and authored mass properties from its
    manifest row; the USD's bytes must be the manifest's."""
    path = Path(root) / row["usd"]
    digest = sha256_file(path)
    if digest != row["sha256"]:
        raise ValueError(f"{path} differs from its manifest entry.")
    return {"usd": {"root": AUTHORED_MASS_ROOT, "path": row["usd"], "sha256": digest},
            "mass_kg": float(row["mass_kg"]), "center_of_mass_m": [float(v) for v in row["center_of_mass_m"]],
            "inertia_kg_m2": [[float(v) for v in line] for line in row["inertia_kg_m2"]]}


def cube_mass_fields(edge_m: float) -> dict:
    """The uniform cube of edge ``edge_m`` centred on its origin (the repository DexCube) under the authored-mass rule:
    mass min(450 kg/m^3 a^3, 0.5 kg), centre 0, inertia m a^2 / 6 (its USD authors the mass; PhysX's box is exact)."""
    edge = float(edge_m)
    mass, centre, inertia = nominal_mass_properties(edge ** 3, np.zeros(3), edge ** 5 / 6.0 * np.eye(3), 1.0)
    return {"mass_kg": mass, "center_of_mass_m": centre.tolist(), "inertia_kg_m2": inertia.tolist()}


__all__ = ["AUTHORED_MASS_ROOT", "DEFAULT_AUTHORED_MASS_DATASET", "authored_object_fields", "cube_mass_fields",
           "read_authored_pairs"]
