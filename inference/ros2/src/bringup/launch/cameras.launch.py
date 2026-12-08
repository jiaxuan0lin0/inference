"""The cameras, the segmentation service and the onboarding action server.

    ros2 launch bringup cameras.launch.py config:=/path/inference.yaml
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from bringup.launch_description import camera_nodes, load, perception_service_nodes


def launch_setup(context):
    config = load(LaunchConfiguration("config").perform(context))
    return camera_nodes(config) + perception_service_nodes(config)


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument("config", description="the inference YAML"), OpaqueFunction(function=launch_setup)]
    )
