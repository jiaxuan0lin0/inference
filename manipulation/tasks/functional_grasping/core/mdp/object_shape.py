"""The frozen object-shape input ``object_shape`` (30): the actor's and the critic's object geometry in place of the
trainable PointNet++ (removed 2026-11-18, exp/hand-object-geometry-20261118).

Per environment, constant over the run: the frozen v2 encoder's whitened global code of the environment's object (26)
and its standardized metric size (4), one row of the precomputed table (shape/policy_table.py) gathered by the
environment's catalog slot. The values enter the models raw (their tail after the normalized policy columns): the table
is already whitened and standardized, so no running statistics are kept for them.

Ported from exp/ctx-dr-pilot100-20261110 ``core/mdp/shape_observations.py`` (``ObjectShapeObservation`` and the table
loader only).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.scene.object_catalog import object_catalog
from manipulation.tasks.functional_grasping.shape.policy_table import (
    POLICY_SHAPE_TABLE_SCHEMA,
    SIZE_COLUMNS,
    PolicyShapeTable,
    file_sha256,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

OBJECT_SHAPE_KEY = "object_shape"
# The input's width: the shipped frozen file's 26 kept directions and the 4 standardized sizes (checked against the table).
OBJECT_SHAPE_FEATURE_WIDTH = 26
OBJECT_SHAPE_COLUMNS = tuple(f"shape_feature_{j:02d}" for j in range(OBJECT_SHAPE_FEATURE_WIDTH)) + SIZE_COLUMNS
OBJECT_SHAPE_NORMALIZATION = "fixed_frozen_whitened_feature_and_standardized_size"
SHAPE_TABLE_ATTRIBUTE = "_policy_shape_table"
# Scene USD stems whose shape-table name differs: the repository's 6 cm DexCube is the table's dex_cube.
SHAPE_NAME_ALIASES = {"dex_cube_6cm": "dex_cube"}
# A scene object's collision-geometry radius (catalog surface points) against the table's scale x radius: they come
# from different samplings of the same surface, so they agree to a few per cent when name and scale are right.
RADIUS_AGREEMENT = 0.05


def shape_object_name(usd_path: str) -> str:
    stem = Path(usd_path).stem
    return SHAPE_NAME_ALIASES.get(stem, stem)


def policy_shape_table(env: ManagerBasedEnv) -> PolicyShapeTable:
    """The scene objects' shape table (every configured catalog object, in configured order - a rank-local catalog's
    configured_specs: the same table on every rank; rows read by the configured slot), built once per environment."""
    table = getattr(env, SHAPE_TABLE_ATTRIBUTE, None)
    if table is not None:
        return table
    catalog = object_catalog(env)
    if catalog is None:
        raise ValueError("The frozen object shape needs a dataset-object scene (a TargetSet object catalog).")
    specs = catalog.configured_specs
    names = [shape_object_name(spec.usd_path) for spec in specs]
    path = env.cfg.shape_table_path
    table = PolicyShapeTable(path, names, [spec.scale for spec in specs], device=env.device)
    # The catalog's objects against their configured rows.
    radius = torch.linalg.vector_norm(catalog.surface_points_m.to(table.radius_m), dim=-1).amax(-1)
    ratio = radius / table.radius_m[list(catalog.global_slots)]
    if not bool(((ratio - 1).abs() <= RADIUS_AGREEMENT).all()):
        raise ValueError(f"Scene object radii differ from the shape table's: "
                         f"{dict(zip((names[k] for k in catalog.global_slots), ratio.tolist()))}.")
    table.sha256 = file_sha256(path)
    setattr(env, SHAPE_TABLE_ATTRIBUTE, table)
    return table


class ObjectShapeObservation(ManagerTermBase):
    """The frozen global code and standardized size of every environment's current object (the catalog's live index:
    a reset's object swap changes it)."""

    NORMALIZATION = OBJECT_SHAPE_NORMALIZATION
    COLUMNS = OBJECT_SHAPE_COLUMNS

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        table = policy_shape_table(env)
        if table.columns != OBJECT_SHAPE_COLUMNS:
            raise ValueError(f"The shape table {env.cfg.shape_table_path} gives {table.global_input_dim} columns; the "
                             f"object_shape input has {len(OBJECT_SHAPE_COLUMNS)}.")
        # Each environment's object's row by its configured slot, gathered at every call into one buffer (one launch).
        self._table = table.global_inputs
        self._slots = object_catalog(env).global_env_object_index
        if self._slots.device != self._table.device:
            raise ValueError("The shape table and the object catalog must be on one device.")
        self._inputs = self._table.index_select(0, self._slots)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return torch.index_select(self._table, 0, self._slots, out=self._inputs)


@configclass
class ObjectShapeObservationCfg(ObsGroup):
    shape = ObsTerm(func=ObjectShapeObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def object_shape_contract(env: ManagerBasedEnv) -> dict | None:
    """Checkpoint record of the frozen object-shape input (None when the environment has no such group): the table file
    and the frozen encoder file it was built from, by digest, and the input layout. A resume or playback must read the
    same values."""
    if getattr(getattr(env.cfg, "observations", None), OBJECT_SHAPE_KEY, None) is None:
        return None
    table = policy_shape_table(env)
    return {"group": OBJECT_SHAPE_KEY, "table_schema": POLICY_SHAPE_TABLE_SCHEMA, "table_sha256": table.sha256,
            "frozen_encoder_sha256": table.frozen_sha256, "frozen_encoder_schema": table.frozen_schema,
            "feature_width": table.feature_width, "width": table.global_input_dim, "size_columns": list(SIZE_COLUMNS),
            "objects": list(table.names), "source": "precomputed_table_lookup_missing_object_is_an_error",
            "normalization": OBJECT_SHAPE_NORMALIZATION, "roles": ["actor", "critic"]}


__all__ = [
    "OBJECT_SHAPE_COLUMNS",
    "OBJECT_SHAPE_FEATURE_WIDTH",
    "OBJECT_SHAPE_KEY",
    "OBJECT_SHAPE_NORMALIZATION",
    "ObjectShapeObservation",
    "ObjectShapeObservationCfg",
    "object_shape_contract",
    "policy_shape_table",
    "shape_object_name",
]
