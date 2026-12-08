"""One camera's Isaac ROS FoundationPose nodes (perception_nodes.foundationpose), standalone.

    ros2 launch perception_nodes foundationpose.launch.py camera_id:=0 mesh_file_path:=/path/object.obj \
        refine_engine_file_path:=... score_engine_file_path:=...
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from perception_nodes.foundationpose import foundationpose_container

ARGUMENTS = {
    "camera_id": "0",
    "mesh_file_path": "",
    "refine_model_file_path": "/tmp/refine_model.onnx",
    "refine_engine_file_path": "/tmp/refine_trt_engine.plan",
    "score_model_file_path": "/tmp/score_model.onnx",
    "score_engine_file_path": "/tmp/score_trt_engine.plan",
    "min_depth": "0.1",
    "max_depth": "2.0",
    "refine_iterations": "1",
    "symmetry_axes": "",
}


def launch_setup(context):
    value = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    settings = {**value, "symmetry_axes": [axis for axis in value["symmetry_axes"].split(",") if axis]}
    return [foundationpose_container(int(value["camera_id"]), value["mesh_file_path"], settings)]


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default) for name, default in ARGUMENTS.items()]
        + [OpaqueFunction(function=launch_setup)]
    )
