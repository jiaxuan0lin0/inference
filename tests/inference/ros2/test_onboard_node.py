"""onboard_node with stand-in services and a stand-in grasp-target generator (onboard_stand_ins.py) on a synthetic
L515 view of a box on the table: after the accepted alignment the generator runs on the aligned mesh with the
configured interpreters and tools and without the ROS Python path; its targets end the action, a failed or empty
generation aborts it with a message (the alignment's fields still filled in)."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("perception_nodes")

import trimesh  # noqa: E402
import yaml  # noqa: E402
from action_msgs.msg import GoalStatus  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from inference_msgs.action import OnboardObject  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Header  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402

from perception_nodes import topics  # noqa: E402
from perception_nodes.messages import image_message, matrix_pose  # noqa: E402
from tests.inference import synthetic_l515  # noqa: E402

from .onboard_stand_ins import GENERATOR  # noqa: E402

REPOSITORY = str(Path(__file__).resolve().parents[3])
BASE = "fr3_link0"
SETTINGS = {"isaaclab_python": "/opt/isaaclab/bin/python", "dexonomy": "/opt/dexonomy", "coacd": "/opt/coacd",
            "acvd": "/opt/acvd", "gpu": 1, "workers": 12, "cells": 256}


def _render_boxes(boxes: list[tuple[np.ndarray, np.ndarray]], objects: int, T_base_camera: np.ndarray, K: np.ndarray):
    """Depth [m] and the mask of the first ``objects`` boxes of axis-aligned boxes (lower, upper corners in the base
    frame), slab ray casting."""
    v, u = np.mgrid[0 : synthetic_l515.HEIGHT, 0 : synthetic_l515.WIDTH]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], axis=-1)
    directions = rays @ T_base_camera[:3, :3].T
    origin = T_base_camera[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        hits = []
        for lower, upper in boxes:
            near, far = (lower - origin) / directions, (upper - origin) / directions
            entry = np.minimum(near, far).max(axis=-1)
            leave = np.maximum(near, far).min(axis=-1)
            hits.append(np.where((entry <= leave) & (entry > 0), entry, np.inf))
    hits = np.stack(hits)
    depth = hits.min(axis=0)  # the ray parameter along (x/z, y/z, 1): the camera-frame depth
    return np.where(np.isfinite(depth), depth, 0.0).astype(np.float32), np.isfinite(depth) & (hits.argmin(0) < objects)


def test_onboarding_generates_the_grasp_targets_of_the_aligned_mesh(ros, processes, tmp_path):
    # The scene: an L of two boxes on the table seen by one camera; the reconstruction is the L in its own frame
    # (bounding-box centre at the origin), placed at pose_base.
    parts = [(np.array([-0.05, -0.03, -0.05]), np.array([0.05, 0.03, -0.01])),
             (np.array([0.02, -0.03, -0.01]), np.array([0.05, 0.03, 0.05]))]
    trimesh.util.concatenate([trimesh.creation.box(bounds=bounds) for bounds in parts]).export(
        tmp_path / "reconstruction.obj")
    pose_base = np.array([0.5, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0])
    K = synthetic_l515.intrinsics()
    T_base_camera = synthetic_l515.look_at((0.15, -0.3, 0.45), (0.5, 0.0, 0.05))
    boxes = [(lower + pose_base[:3], upper + pose_base[:3]) for lower, upper in parts]
    table = (np.array([-0.5, -1.0, -0.05]), np.array([1.5, 1.0, 0.0]))
    depth, mask = _render_boxes(boxes + [table], len(boxes), T_base_camera, K)
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    rgb[mask] = (200, 40, 40)

    generator = tmp_path / "fake_python"
    mode = tmp_path / "mode"
    generator.write_text(GENERATOR.format(python=sys.executable, mode=mode))
    generator.chmod(generator.stat().st_mode | stat.S_IXUSR)
    parameters = {
        "camera_ids": [0], "base_frame": BASE, "output_directory": str(tmp_path / "objects"),
        "recognizer": "tests.inference.ros2.onboard_stand_ins:Recognizer",
        "recognizer_arguments": json.dumps({"name": "box"}),
        "reconstructor": "tests.inference.ros2.onboard_stand_ins:Reconstructor",
        "reconstructor_arguments": json.dumps({"mesh_path": str(tmp_path / "reconstruction.obj"),
                                               "pose_base": pose_base.tolist()}),
        "grasp_targets.dexonomy_python": str(generator),
        **{f"grasp_targets.{name}": value for name, value in SETTINGS.items()},
    }
    params_file = tmp_path / "onboard.yaml"
    params_file.write_text(yaml.safe_dump({"onboard": {"ros__parameters": parameters}}))
    processes(["ros2", "run", "perception_nodes", "onboard_node", "--ros-args", "--params-file", str(params_file)],
              cwd=REPOSITORY)

    node = ros.node
    transform = TransformStamped()
    transform.header.frame_id, transform.child_frame_id = BASE, topics.camera_frame(0)
    pose = matrix_pose(T_base_camera)
    transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = pose[:3]
    rotation = transform.transform.rotation
    rotation.x, rotation.y, rotation.z, rotation.w = pose[3:]
    broadcaster = StaticTransformBroadcaster(node)
    broadcaster.sendTransform(transform)
    camera = [
        node.create_publisher(kind, topics.camera_topic(0, name), 10)
        for name, kind in ((topics.COLOR_IMAGE, Image), (topics.COLOR_INFO, CameraInfo), (topics.DEPTH_IMAGE, Image))
    ]

    def publish_frame() -> None:
        header = Header(stamp=node.get_clock().now().to_msg(), frame_id=topics.camera_frame(0))
        camera[0].publish(image_message(rgb, "rgb8", header))
        camera[1].publish(CameraInfo(header=header, width=rgb.shape[1], height=rgb.shape[0], k=K.ravel().tolist()))
        camera[2].publish(image_message(depth, "32FC1", header))

    node.create_timer(0.1, publish_frame)
    client = ActionClient(node, OnboardObject, topics.ONBOARD_OBJECT)
    ros.spin_until(lambda: client.server_is_ready(), 30.0, "the onboarding server")
    ros.spin_until(lambda: node.count_subscribers("/tf_static") > 0, 10.0, "the node's transform listener")
    ros.spin_for(2.0)  # the static camera transform and the first frames reach the node

    def onboard(generation: str):
        mode.write_text(generation)
        stages = []
        sent = client.send_goal_async(OnboardObject.Goal(name="box"), feedback_callback=lambda f: stages.append(
            f.feedback.stage))
        ros.spin_until(sent.done, 5.0, "the goal's acceptance")
        finished = sent.result().get_result_async()
        ros.spin_until(finished.done, 120.0, "the onboarding")
        return finished.result().status, finished.result().result, stages

    # The generation succeeds: its targets file and count end the action.
    status, result, stages = onboard("ok")
    assert status == GoalStatus.STATUS_SUCCEEDED, result.message
    assert result.accepted and result.name == "box"
    assert stages[-2:] == [OnboardObject.Feedback.STAGE_ALIGN, OnboardObject.Feedback.STAGE_GRASP_TARGETS]
    output = Path(result.mesh_path).parent / "grasp_targets"
    assert result.targets_path == str(output / "targets.npz") and result.target_count == 3
    call = json.loads((output / "call.json").read_text())
    arguments = call["arguments"]
    options = dict(zip(arguments[2::2], arguments[3::2]))
    assert arguments[:2] == ["-m", "inference.grasp_target.generate_targets"]
    assert options["--mesh"] == result.mesh_path and options["--output"] == str(output) and options["--name"] == "box"
    assert options["--dexonomy-python"] == str(generator)
    for name, value in SETTINGS.items():
        assert options[f"--{name.replace('_', '-')}"] == str(value)
    assert call["pythonpath"] == REPOSITORY  # not the ROS workspace's Python path
    # The measured pose is kept next to the mesh for the candidate drawing.
    measured = json.loads((Path(result.mesh_path).parent / "object_pose.json").read_text())
    pose = result.pose.pose
    assert measured["frame_id"] == BASE
    np.testing.assert_allclose(measured["position_m"], [pose.position.x, pose.position.y, pose.position.z])
    np.testing.assert_allclose(measured["quaternion_xyzw"],
                               [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])
    np.testing.assert_allclose(measured["position_m"], pose_base[:3], atol=0.01)

    # No grasp, then a failed generation: aborted with the reason, the alignment still reported.
    for generation, reason in (("empty", "found no grasp"), ("fail", "failed (exit 3)")):
        status, result, _ = onboard(generation)
        assert status == GoalStatus.STATUS_ABORTED
        assert reason in result.message and result.accepted and os.path.isfile(result.mesh_path)
        assert result.targets_path == "" and result.target_count == 0
