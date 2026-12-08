"""Everything for an object that is already onboarded: cameras, services, FoundationPose, pose fusion and the policy.

    ros2 launch bringup all.launch.py config:=/path/inference.yaml mesh_file_path:=... object_name:=...
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from bringup.launch_description import camera_nodes, load, perception_service_nodes, policy_nodes, tracking_actions


def launch_setup(context):
    config = load(LaunchConfiguration("config").perform(context))
    return (
        camera_nodes(config)
        + perception_service_nodes(config)
        + tracking_actions(
            config,
            LaunchConfiguration("mesh_file_path").perform(context),
            LaunchConfiguration("object_name").perform(context),
        )
        + policy_nodes(config)
    )


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", description="the inference YAML"),
            DeclareLaunchArgument("mesh_file_path", description="the aligned mesh (OnboardObject's mesh_path)"),
            DeclareLaunchArgument("object_name", description="the object's name (OnboardObject's name)"),
            OpaqueFunction(function=launch_setup),
        ]
    )
