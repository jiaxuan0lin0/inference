"""The operator's grasp candidates: one per initial template, the templates with the most grasps (all when fewer than
ten), each template's medoid grasp."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from inference.grasp_target import candidates


def _grasps(counts: dict[str, int], rng: np.random.Generator):
    grasp_type, position, quaternion = [], [], []
    for template, count in counts.items():
        centre = rng.normal(size=3) * 0.1
        grasp_type += [template] * count
        position.append(centre + rng.normal(size=(count, 3)) * 0.01)
        quaternion.append(Rotation.random(count, random_state=rng).as_quat())
    return np.array(grasp_type), np.concatenate(position), np.concatenate(quaternion)


def test_one_medoid_from_each_of_the_ten_largest_templates():
    rng = np.random.default_rng(0)
    counts = {f"{index}_template": 3 + index for index in range(14)}
    grasp_type, position, quaternion = _grasps(counts, rng)
    rows = candidates.select(grasp_type, position, quaternion, 0.1)
    assert [str(grasp_type[row]) for row in rows] == [f"{index}_template" for index in range(13, 3, -1)]
    # A template whose grasps are one tight pose and one far outlier: the medoid is in the tight group.
    grasp_type = np.array(["a"] * 4)
    position = np.array([[0.0, 0.0, 0.1], [0.001, 0.0, 0.1], [0.0, 0.001, 0.1], [0.0, 0.0, -0.1]])
    quaternion = np.tile([0.0, 0.0, 0.0, 1.0], (4, 1))
    assert candidates.select(grasp_type, position, quaternion, 0.1)[0] in (0, 1, 2)
    np.testing.assert_allclose(candidates.palm_normals(Rotation.from_euler("z", 90, degrees=True).as_quat()),
                               [0.0, 1.0, 0.0], atol=1e-12)


def test_fewer_templates_are_all_shown():
    rng = np.random.default_rng(1)
    grasp_type, position, quaternion = _grasps({"x": 2, "y": 5, "z": 1}, rng)
    rows = candidates.select(grasp_type, position, quaternion, 0.1)
    assert [str(grasp_type[row]) for row in rows] == ["y", "x", "z"]


def test_exact_preview_fills_from_distinct_grasps_when_templates_are_few():
    grasp_type, position, quaternion = _grasps({"x": 5, "y": 9}, np.random.default_rng(2))
    rows = candidates.select(grasp_type, position, quaternion, 0.1, fill=True)
    assert len(set(rows)) == 10
    assert list(grasp_type[rows[:2]]) == ["y", "x"]

    for count in (1, 4, 14, 15):
        resized = candidates.select(grasp_type, position, quaternion, 0.1, fill=True, count=count)
        assert len(set(resized)) == min(count, len(grasp_type))
        common = min(count, len(rows))
        assert resized[:common] == rows[:common]


def test_a_grasp_moves_with_the_object_pose():
    rng = np.random.default_rng(2)
    object_rotation = Rotation.random(random_state=rng)
    object_pose = np.array([*rng.normal(size=3), *object_rotation.as_quat()])
    palm_rotation = Rotation.random(4, random_state=rng)
    palm_position = rng.normal(size=(4, 3))
    position, quaternion = candidates.in_base(object_pose, palm_position, palm_rotation.as_quat())
    np.testing.assert_allclose(position, object_pose[:3] + object_rotation.apply(palm_position), atol=1e-12)
    expected = (object_rotation * palm_rotation).as_matrix()
    np.testing.assert_allclose(Rotation.from_quat(quaternion).as_matrix(), expected, atol=1e-12)
