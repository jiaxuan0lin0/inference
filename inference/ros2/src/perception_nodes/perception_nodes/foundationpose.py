"""The Isaac ROS FoundationPose 4.x nodes of one camera, as a launch action.

One component container per camera, in the namespace ``/camera_i/foundationpose``, with the estimation node
(``FoundationPoseNode``: registers on a segmented frame, refine + score models) and the tracking node
(``FoundationPoseTrackingNode``: refines from the previous pose, refine model). Their topics keep FoundationPose's own
names inside that namespace (perception_nodes.topics); the camera's foundationpose_selector_node feeds them. Inputs:
rectified rgb8 color, 32FC1 depth [m] aligned to it, its camera_info, a mono8 mask (non-zero: the object) for the
estimation and the previous pose matrix (isaac_ros_tensor_list_interfaces/TensorList) for the tracking. Outputs:
``*/output`` (vision_msgs/Detection3DArray: the pose of the object frame in the camera's optical frame, stamped with the
input image's stamp) and ``*/pose_matrix_output`` (TensorList).

The mesh is ``mesh_file_path`` (the aligned OBJ; its MTL names the texture; 4.x has no separate texture parameter),
loaded at start: a new object restarts the container. The model and binding names are those of Isaac ROS's
``isaac_ros_foundationpose_core.launch.py`` for the NGC ``foundationpose`` 1.0.1 ONNX models; the TensorRT engines are
built once with trtexec (the package's quickstart). Each camera's node broadcasts its own TF child frame
``fp_object_camera_i``.
"""

from __future__ import annotations

from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

from . import topics

PLUGIN = "nvidia::isaac_ros::foundationpose::"

REFINE_BINDINGS = {
    "refine_input_tensor_names": ["input_tensor1", "input_tensor2"],
    "refine_input_binding_names": ["input1", "input2"],
    "refine_output_tensor_names": ["output_tensor1", "output_tensor2"],
    "refine_output_binding_names": ["output1", "output2"],
}
SCORE_BINDINGS = {
    "score_input_tensor_names": ["input_tensor1", "input_tensor2"],
    "score_input_binding_names": ["input1", "input2"],
    "score_output_tensor_names": ["output_tensor"],
    "score_output_binding_names": ["output1"],
}


def foundationpose_nodes(camera_id: int, mesh_file_path: str, settings: dict) -> list[ComposableNode]:
    """The camera's FoundationPose estimation and tracking nodes.

    Args:
        camera_id: The camera.
        mesh_file_path: The object's aligned mesh.
        settings: ``refine_model_file_path``, ``refine_engine_file_path``, ``score_model_file_path``,
            ``score_engine_file_path``, ``min_depth``, ``max_depth`` [m], ``refine_iterations`` and ``symmetry_axes``
            (FoundationPose's ``axis_angle`` strings, e.g. ``z_180``; empty for none).
    """
    namespace = topics.foundationpose_namespace(camera_id)
    common = {
        "mesh_file_path": mesh_file_path,
        "min_depth": float(settings["min_depth"]),
        "max_depth": float(settings["max_depth"]),
        "refine_model_file_path": settings["refine_model_file_path"],
        "refine_engine_file_path": settings["refine_engine_file_path"],
        "tf_frame_name": f"fp_object_camera_{camera_id}",
        **REFINE_BINDINGS,
    }
    estimation = {
        **common,
        "score_model_file_path": settings["score_model_file_path"],
        "score_engine_file_path": settings["score_engine_file_path"],
        "refine_iterations": int(settings["refine_iterations"]),
        **SCORE_BINDINGS,
    }
    if settings["symmetry_axes"]:
        estimation["symmetry_axes"] = list(settings["symmetry_axes"])
    return [
        ComposableNode(
            package="isaac_ros_foundationpose",
            plugin=PLUGIN + "FoundationPoseNode",
            name="foundationpose_estimation",
            namespace=namespace,
            parameters=[estimation],
        ),
        ComposableNode(
            package="isaac_ros_foundationpose",
            plugin=PLUGIN + "FoundationPoseTrackingNode",
            name="foundationpose_tracking",
            namespace=namespace,
            parameters=[common],
        ),
    ]


def foundationpose_container(camera_id: int, mesh_file_path: str, settings: dict) -> ComposableNodeContainer:
    """The camera's component container with :func:`foundationpose_nodes`."""
    return ComposableNodeContainer(
        name="foundationpose_container",
        namespace=topics.foundationpose_namespace(camera_id),
        package="rclcpp_components",
        executable="component_container_mt",
        composable_node_descriptions=foundationpose_nodes(camera_id, mesh_file_path, settings),
        output="screen",
    )
