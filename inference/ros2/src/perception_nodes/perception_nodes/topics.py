"""Names shared by the inference nodes and launch files: topics, services, actions and frames.

Per camera ``i`` (the camera's namespace ``/camera_i``):

* ``color/image`` (rgb8), ``color/camera_info``, ``aligned_depth/image`` (32FC1 [m], aligned to the color image):
  published by l515_camera, rectified, with the capture time as the stamp.
* ``foundationpose/pose_estimation/*`` and ``foundationpose/tracking/*``: Isaac ROS FoundationPose's own topics (the
  estimation and tracking nodes run in the namespace ``/camera_i/foundationpose``), fed by the camera's
  foundationpose_selector_node.
"""

COLOR_IMAGE = "color/image"
COLOR_INFO = "color/camera_info"
DEPTH_IMAGE = "aligned_depth/image"

# Isaac ROS FoundationPose 4.x topic names (relative to its nodes' namespace).
ESTIMATION_IMAGE = "pose_estimation/image"
ESTIMATION_DEPTH = "pose_estimation/depth_image"
ESTIMATION_SEGMENTATION = "pose_estimation/segmentation"
ESTIMATION_INFO = "pose_estimation/camera_info"
ESTIMATION_OUTPUT = "pose_estimation/output"
ESTIMATION_POSE_MATRIX = "pose_estimation/pose_matrix_output"
TRACKING_IMAGE = "tracking/image"
TRACKING_DEPTH = "tracking/depth_image"
TRACKING_INFO = "tracking/camera_info"
TRACKING_POSE_INPUT = "tracking/pose_input"
TRACKING_OUTPUT = "tracking/output"
TRACKING_POSE_MATRIX = "tracking/pose_matrix_output"

OBJECT_POSE = "/perception/object_pose"
"""inference_msgs/ObjectPoseEstimate: the fused object pose stream."""

REREGISTER = "/perception/reregister"
"""std_msgs/Int32: a camera the pose fusion asks to register again."""

SEGMENT = "/perception/segment"
"""inference_msgs/srv/Segment."""

ONBOARD_OBJECT = "/perception/onboard_object"
"""inference_msgs/action/OnboardObject."""


def camera_namespace(camera_id: int) -> str:
    return f"/camera_{camera_id}"


def camera_topic(camera_id: int, name: str) -> str:
    return f"{camera_namespace(camera_id)}/{name}"


def foundationpose_namespace(camera_id: int) -> str:
    return f"{camera_namespace(camera_id)}/foundationpose"


def foundationpose_topic(camera_id: int, name: str) -> str:
    return f"{foundationpose_namespace(camera_id)}/{name}"


def camera_frame(camera_id: int) -> str:
    """The camera's color optical frame (OpenCV axes: x right, y down, z forward)."""
    return f"camera_{camera_id}_color_optical_frame"
