"""The launch actions of the real-robot inference, built from one YAML configuration (config/inference.yaml).

The launch files group them by lifetime:

* cameras.launch.py: the L515 nodes, the segmentation service and the onboarding action server with its grasp-target
  generation (object independent);
* tracking.launch.py: per camera the FoundationPose container and its selector, and the pose fusion (per object: a new
  object's mesh restarts it);
* policy.launch.py: the policy node;
* all.launch.py: the three.

The nodes import the repository's ``inference`` package: the repository root must be on ``PYTHONPATH``.
"""

from __future__ import annotations

import json

import yaml
from launch_ros.actions import Node

from perception_nodes import topics
from perception_nodes.foundationpose import foundationpose_container


def load(path: str) -> dict:
    with open(path) as stream:
        return yaml.safe_load(stream)


def camera_ids(config: dict) -> list[int]:
    return [int(camera["id"]) for camera in config["cameras"]]


def camera_nodes(config: dict) -> list[Node]:
    """One L515 node per configured camera, in the camera's namespace."""
    return [
        Node(
            package="l515_camera",
            executable="camera_node",
            name="l515",
            namespace=topics.camera_namespace(int(camera["id"])),
            parameters=[
                {
                    "serial": str(camera["serial"]),
                    "frame_id": topics.camera_frame(int(camera["id"])),
                    "base_frame": config["base_frame"],
                    "calibration_file": camera["calibration_file"],
                    **config["camera"],
                }
            ],
            output="screen",
        )
        for camera in config["cameras"]
    ]


def perception_service_nodes(config: dict) -> list[Node]:
    """The segmentation service and the onboarding action server."""
    onboarding = config["onboarding"]
    return [
        Node(
            package="perception_nodes",
            executable="segmentation_node",
            name="segmentation",
            parameters=[config["segmentation"]],
            output="screen",
        ),
        Node(
            package="perception_nodes",
            executable="onboard_node",
            name="onboard",
            parameters=[
                {
                    "camera_ids": camera_ids(config),
                    "base_frame": config["base_frame"],
                    "recognizer": onboarding["recognizer"],
                    "recognizer_arguments": json.dumps(onboarding["recognizer_arguments"]),
                    "reconstructor": onboarding["reconstructor"],
                    "reconstructor_arguments": json.dumps(onboarding["reconstructor_arguments"]),
                    "output_directory": onboarding["output_directory"],
                    "capture_timeout_s": float(onboarding["capture_timeout_s"]),
                    **{f"grasp_targets.{name}": value for name, value in config["grasp_targets"].items()},
                }
            ],
            output="screen",
        ),
    ]


def tracking_actions(config: dict, mesh_file_path: str, object_name: str) -> list:
    """Per camera the FoundationPose container and its selector, and the pose fusion, for one object."""
    foundationpose = config["foundationpose"]
    actions = []
    for camera in camera_ids(config):
        actions.append(foundationpose_container(camera, mesh_file_path, foundationpose))
        actions.append(
            Node(
                package="perception_nodes",
                executable="foundationpose_selector_node",
                name="foundationpose_selector",
                namespace=topics.camera_namespace(camera),
                parameters=[
                    {
                        "camera_id": camera,
                        "object_name": object_name,
                        "mesh_file_path": mesh_file_path,
                        "base_frame": config["base_frame"],
                        "registration_timeout_s": float(foundationpose["registration_timeout_s"]),
                    }
                ],
                output="screen",
            )
        )
    actions.append(
        Node(
            package="perception_nodes",
            executable="fusion_node",
            name="pose_fusion",
            parameters=[
                {
                    "camera_ids": camera_ids(config),
                    "position_noise_m": [float(camera["position_noise_m"]) for camera in config["cameras"]],
                    "rotation_noise_deg": [float(camera["rotation_noise_deg"]) for camera in config["cameras"]],
                    "base_frame": config["base_frame"],
                    **config["pose_fusion"],
                }
            ],
            output="screen",
        )
    )
    return actions


def policy_nodes(config: dict) -> list[Node]:
    """The policy node."""
    return [
        Node(
            package="policy_node",
            executable="policy_node",
            name="policy",
            parameters=[{**config["robot"], **config["policy"], "object_pose_topic": topics.OBJECT_POSE}],
            output="screen",
        )
    ]
