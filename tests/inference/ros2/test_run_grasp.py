"""The RunGrasp client sends the picked candidate's row: the targets' mesh, its palm pose in the object frame, its
measured contact joints as hand_q_target, and the lift height."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("bringup")
pytest.importorskip("inference_msgs")

from bringup.run_grasp import goal  # noqa: E402


def test_the_goal_carries_the_picked_candidates_row(tmp_path):
    rng = np.random.default_rng(0)
    rows = 5
    quaternion = rng.normal(size=(rows, 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    targets = {"mesh_path": np.asarray("/objects/mug/object.obj"), "palm_position_object_m": rng.normal(size=(rows, 3)),
               "palm_quaternion_object_xyzw": quaternion, "hand_qpos_grasp_rad": rng.normal(size=(rows, 22)),
               "hand_qpos_pregrasp_rad": rng.normal(size=(rows, 22))}
    np.savez(tmp_path / "targets.npz", **targets)
    shown = [{"label": 0, "template": "a", "row": 4}, {"label": 1, "template": "b", "row": 2}]
    (tmp_path / "candidates.json").write_text(json.dumps({"candidates": shown}))

    message = goal(tmp_path / "targets.npz", 1, 0.32)
    assert message.mesh_path == "/objects/mug/object.obj" and message.lift_height_m == pytest.approx(0.32)
    position, q = message.palm_position_object, message.palm_quaternion_object
    np.testing.assert_allclose([position.x, position.y, position.z], targets["palm_position_object_m"][2])
    np.testing.assert_allclose([q.x, q.y, q.z, q.w], quaternion[2])
    np.testing.assert_allclose(message.hand_q_target, targets["hand_qpos_grasp_rad"][2])
