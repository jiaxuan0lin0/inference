"""The policy node (the RunGrasp action server).

    ros2 launch bringup policy.launch.py config:=/path/inference.yaml
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from bringup.launch_description import load, policy_nodes


def launch_setup(context):
    return policy_nodes(load(LaunchConfiguration("config").perform(context)))


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument("config", description="the inference YAML"), OpaqueFunction(function=launch_setup)]
    )
