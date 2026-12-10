import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from inference.zmq_io.run_grasp import pick_preview
from real_world import run_session


@pytest.mark.parametrize("label", [None, 4])
def test_operator_selection_controls_what_is_sent(tmp_path, monkeypatch, label):
    targets = tmp_path / "targets.npz"
    np.savez(targets, mesh_path="object.obj", palm_position_object_m=np.arange(30).reshape(10, 3),
             palm_quaternion_object_xyzw=np.tile([0, 0, 0, 1], (10, 1)), hand_qpos_grasp_rad=np.zeros((10, 22)))
    manifest = tmp_path / "candidates.json"
    manifest.write_text(json.dumps({"candidates": [{"label": index, "row": 9 - index} for index in range(10)]}))
    pose = np.array([0.5, 0, 0.05, 0, 0, 0, 1])
    wait = Mock(return_value=pose)
    monkeypatch.setattr(run_session, "wait_for_pose", wait)
    monkeypatch.setattr(run_session, "show_preview", Mock(return_value=manifest))

    operator = Mock()
    operator.run_grasp.return_value = {"ok": True}
    operator.wait.return_value = {"end_reason": "episode_length"}

    def choose(path):
        assert path == manifest
        operator.run_grasp.assert_not_called()
        return label

    monkeypatch.setattr(run_session, "choose_grasp", choose)
    args = SimpleNamespace(ready_timeout=1, output=tmp_path, lift_height_m=0.3)
    run_session.run_grasp(args, {}, targets, Mock(), operator, {})
    if label is None:
        operator.run_grasp.assert_not_called()
    else:
        operator.run_grasp.assert_called_once()
        assert wait.call_args.kwargs["require_hardware"]
        np.testing.assert_array_equal(operator.run_grasp.call_args.kwargs["palm_position_object"], [15, 16, 17])


def test_external_preview_only_prints_pick_command(tmp_path, monkeypatch, capsys):
    pose = np.array([0.5, 0, 0.05, 0, 0, 0, 1])
    manifest = tmp_path / "preview-01" / "candidates.json"
    preview = Mock(return_value=manifest)
    monkeypatch.setattr(run_session, "show_preview", preview)
    monkeypatch.setattr(run_session, "wait_for_pose", Mock(return_value=pose))
    monkeypatch.setattr(run_session.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    client = Mock()
    args = SimpleNamespace(ready_timeout=1, output=tmp_path, lift_height_m=0.3)

    with pytest.raises(KeyboardInterrupt):
        run_session.publish_previews(args, {}, tmp_path / "targets.npz", client, {}, "live-session", 4567)

    assert preview.call_args.kwargs["preview_session"] == "live-session"
    assert f"--port 4567 pick --preview {manifest} --label 3" in capsys.readouterr().out
    client.run_grasp.assert_not_called()


@pytest.mark.parametrize("session,moved", [("old", False), ("live", True), ("live", False)])
def test_pick_by_preview_matches_label_session_and_pose(tmp_path, session, moved):
    targets = tmp_path / "targets.npz"
    np.savez(targets, mesh_path="object.obj", palm_position_object_m=[[1, 2, 3], [4, 5, 6]],
             palm_quaternion_object_xyzw=np.tile([0, 0, 0, 1], (2, 1)), hand_qpos_grasp_rad=np.zeros((2, 22)))
    manifest = tmp_path / "preview.json"
    pose = [0.5, 0, 0.05, 0, 0, 0, 1]
    manifest.write_text(json.dumps({"targets": str(targets), "preview_session": "live", "object_pose_base": pose,
                                    "candidates": [{"label": 3, "row": 1}]}))
    current = pose.copy()
    if moved:
        current[0] += 0.03
    client = Mock()
    client.status.return_value = {"preview_session": session, "hardware_enabled": True,
                                  "object_pose": {"stamp": 1.0, "pose": current}}
    if session == "old" or moved:
        with pytest.raises(ValueError, match="does not belong|object moved"):
            pick_preview(client, manifest, 3, 0.3)
        client.run_grasp.assert_not_called()
    else:
        pick_preview(client, manifest, 3, 0.3)
        client.run_grasp.assert_called_once()
        sent = client.run_grasp.call_args.kwargs
        assert sent["preview_session"] == "live"
        np.testing.assert_array_equal(sent["palm_position_object"], [4, 5, 6])
