"""The runtime's single-object encoding reproduces a training object's table rows from that object's cloud and mesh.

For dataset objects of the AdjustOnTable target set: ``ObjectEncoder.rows`` on the object's recorded unit cloud (the
point-token table's points row), its unit visual mesh and its scale gives the token table's row bit for bit, the shape
table's size columns exactly and its whitened feature within the CPU / CUDA difference of the frozen encoder (all 100
objects of the set: at most 3.2e-4, the feature's scale about 1).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from manipulation.tasks.functional_grasping.core.mdp.object_shape import shape_object_name
from manipulation.tasks.functional_grasping.core.targets.target_set import load
from manipulation.tasks.functional_grasping.shape.point_tokens import POINT_TOKEN_TABLE_PATH, PointTokenTable
from manipulation.tasks.functional_grasping.shape.policy_table import POLICY_SHAPE_TABLE_PATH, PolicyShapeTable

from inference.runtime.objects import ObjectEncoder
from inference.tools.compare_isaaclab import training_shape_encoder

TARGET_SET = "newton_pilot100x10_restmodes"
FEATURE_TOLERANCE = 1e-3


@pytest.fixture(scope="module")
def encoder():
    return ObjectEncoder(training_shape_encoder())


def _objects(count: int):
    target_set = load(TARGET_SET)
    entries = {}
    for entry in target_set.select(target_set.target_ids).objects:
        entries.setdefault(shape_object_name(entry.usd_path), entry)
    # Different scales first: the registered scale enters the size columns and the token row.
    ordered = sorted(entries.items(), key=lambda item: -abs(float(item[1].scale) - 0.11))
    return [pytest.param(name, entry, id=name) for name, entry in ordered[:count]]


@pytest.mark.parametrize("name, entry", _objects(4))
def test_rows_equal_the_training_tables(encoder, name, entry):
    scale = float(entry.scale)
    tokens = PointTokenTable(POINT_TOKEN_TABLE_PATH, [name], [scale])
    shape = PolicyShapeTable(POLICY_SHAPE_TABLE_PATH, [name], [scale])
    with np.load(entry.geometry_path) as geometry:
        vertices = np.asarray(geometry["visual_points"], dtype=np.float64)
        faces = np.asarray(geometry["visual_faces"], dtype=np.int32)
    rows = encoder.rows(tokens.points[0].numpy(), vertices, faces, scale, name)
    for key in ("points", "normals", "order", "lower", "upper", "scales"):
        assert torch.equal(getattr(rows, key), getattr(tokens, key)), key
    feature = shape.feature_width
    assert torch.equal(rows.shape_inputs[:, feature:], shape.global_inputs[:, feature:])
    assert (rows.shape_inputs[:, :feature] - shape.global_inputs[:, :feature]).abs().max() < FEATURE_TOLERANCE
