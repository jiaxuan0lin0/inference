"""The launch files parse and expand to one node set per configured camera (one or two); the FoundationPose nodes get
Isaac ROS 4.x's plugins, namespaces and parameters."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("bringup")

import yaml  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from launch import LaunchContext  # noqa: E402
from launch.actions import DeclareLaunchArgument, OpaqueFunction  # noqa: E402
from launch.launch_description_sources import get_launch_description_from_python_launch_file  # noqa: E402
from launch.utilities import perform_substitutions  # noqa: E402
from launch_ros.actions import ComposableNodeContainer, Node  # noqa: E402
from launch_ros.utilities import evaluate_parameters  # noqa: E402

from perception_nodes.foundationpose import foundationpose_nodes  # noqa: E402

MESH = "/objects/mug/object.obj"


def _expanded(package: str, launch_file: str, arguments: dict) -> list:
    """The actions the launch file's opaque function returns for the given launch arguments."""
    description = get_launch_description_from_python_launch_file(
        os.path.join(get_package_share_directory(package), "launch", launch_file)
    )
    context = LaunchContext()
    context.launch_configurations.update(arguments)
    actions = []
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)  # its default where the argument is not given
        elif isinstance(entity, OpaqueFunction):
            actions += entity.execute(context)
    return actions


def _config(tmp_path, cameras: int) -> tuple[str, dict]:
    with open(os.path.join(get_package_share_directory("bringup"), "config", "inference.yaml")) as stream:
        config = yaml.safe_load(stream)
    camera = config["cameras"][0]
    config["cameras"] = [{**camera, "id": index, "serial": f"{index:012d}"} for index in range(cameras)]
    path = tmp_path / f"inference_{cameras}.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path), config


def _nodes(actions: list) -> list[tuple[str, str]]:
    return sorted(
        (action.node_package, action.node_executable)
        for action in actions
        if isinstance(action, Node) and not isinstance(action, ComposableNodeContainer)
    )


def _containers(actions: list) -> int:
    return sum(isinstance(action, ComposableNodeContainer) for action in actions)


@pytest.mark.parametrize("cameras", [1, 2])
def test_the_launch_files_expand_per_camera(tmp_path, cameras):
    config, _ = _config(tmp_path, cameras)
    per_object = {"config": config, "mesh_file_path": MESH, "object_name": "mug"}
    camera_nodes = [("l515_camera", "camera_node")] * cameras
    services = [("perception_nodes", "onboard_node"), ("perception_nodes", "segmentation_node")]
    tracking = [("perception_nodes", "foundationpose_selector_node")] * cameras + [("perception_nodes", "fusion_node")]
    policy = [("policy_node", "policy_node")]

    assert _nodes(_expanded("bringup", "cameras.launch.py", {"config": config})) == sorted(camera_nodes + services)
    assert _nodes(_expanded("bringup", "policy.launch.py", {"config": config})) == policy
    actions = _expanded("bringup", "tracking.launch.py", per_object)
    assert _nodes(actions) == sorted(tracking) and _containers(actions) == cameras
    actions = _expanded("bringup", "all.launch.py", per_object)
    assert _nodes(actions) == sorted(camera_nodes + services + tracking + policy) and _containers(actions) == cameras
    arguments = {"camera_id": "1", "mesh_file_path": MESH, "symmetry_axes": "z_180"}
    assert _containers(_expanded("perception_nodes", "foundationpose.launch.py", arguments)) == 1


def test_the_foundationpose_nodes_are_isaac_ros_4(tmp_path):
    _, config = _config(tmp_path, 2)
    context = LaunchContext()
    for camera in (0, 1):
        settings = {**config["foundationpose"], "symmetry_axes": ["z_180"]}
        estimation, tracking = foundationpose_nodes(camera, MESH, settings)
        assert [perform_substitutions(context, node.node_plugin) for node in (estimation, tracking)] == [
            "nvidia::isaac_ros::foundationpose::FoundationPoseNode",
            "nvidia::isaac_ros::foundationpose::FoundationPoseTrackingNode",
        ]
        for node in (estimation, tracking):
            assert perform_substitutions(context, node.node_namespace) == f"/camera_{camera}/foundationpose"
            parameters = evaluate_parameters(context, node.parameters)[0]
            assert parameters["mesh_file_path"] == MESH
            assert parameters["tf_frame_name"] == f"fp_object_camera_{camera}"
            assert list(parameters["refine_input_binding_names"]) == ["input1", "input2"]
        parameters = evaluate_parameters(context, estimation.parameters)[0]
        assert list(parameters["score_output_tensor_names"]) == ["output_tensor"]
        assert list(parameters["symmetry_axes"]) == ["z_180"]
