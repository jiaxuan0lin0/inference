"""Feeds one camera's Isaac ROS FoundationPose: a segmented frame to the estimation node when a registration is due,
every other frame with the last pose to the tracking node.

It takes the place of Isaac ROS's FoundationPose Selector, which returns to estimation only on its ``reset_period``
timer and needs a mask for every frame (its four inputs are synchronized exactly). Here a registration is due at the
start, when the pose fusion asks this camera (``/perception/reregister``), and when an estimation has not answered
within ``registration_timeout_s``. The frame to register is segmented by the segmentation service: by the object's name
within the image box of the last delivered pose (the object's mesh bounds projected into the camera), by the name
alone before the stream has a pose and after a box that no detection overlapped. Like Isaac's Selector, frames that
arrive while a registration is being segmented or estimated are dropped, and tracking forwards each frame with the
latest pose matrix (the estimation's after a registration, then the tracking's own).
"""

from __future__ import annotations

import enum
import time

import numpy as np
import rclpy
import trimesh
from inference_msgs.msg import ObjectPoseEstimate
from inference_msgs.srv import Segment
from isaac_ros_tensor_list_interfaces.msg import TensorList
from message_filters import Subscriber, TimeSynchronizer
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int32
from tf2_ros import Buffer, TransformException, TransformListener

from . import topics
from .messages import camera_matrix, image_array, pose_array, pose_matrix, transform_matrix


class State(enum.Enum):
    REGISTER = enum.auto()
    """A registration is due: the next frame is segmented."""
    SEGMENTING = enum.auto()
    ESTIMATING = enum.auto()
    TRACKING = enum.auto()


class FoundationPoseSelector(Node):
    """Parameters: ``camera_id``, ``object_name`` (the segmentation's text prompt), ``mesh_file_path`` (the aligned
    mesh FoundationPose runs on), ``base_frame``, ``registration_timeout_s``."""

    def __init__(self):
        super().__init__("foundationpose_selector")
        self.camera_id = self.declare_parameter("camera_id", 0).value
        self.object_name = self.declare_parameter("object_name", "").value
        mesh_file_path = self.declare_parameter("mesh_file_path", "").value
        self.base_frame = self.declare_parameter("base_frame", "fr3_link0").value
        self.registration_timeout_s = self.declare_parameter("registration_timeout_s", 5.0).value
        bounds = trimesh.load(mesh_file_path, force="mesh").bounds
        self.corners = np.array([[x, y, z, 1.0] for x in bounds[:, 0] for y in bounds[:, 1] for z in bounds[:, 2]])
        self.state = State.REGISTER
        self.box_prompt = True
        self.estimation_deadline = 0.0
        self.pose_matrix: TensorList | None = None
        self.object_pose: ObjectPoseEstimate | None = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        camera = self.camera_id
        self.estimation = {
            name: self.create_publisher(kind, topics.foundationpose_topic(camera, name), 10)
            for name, kind in (
                (topics.ESTIMATION_IMAGE, Image),
                (topics.ESTIMATION_INFO, CameraInfo),
                (topics.ESTIMATION_DEPTH, Image),
                (topics.ESTIMATION_SEGMENTATION, Image),
            )
        }
        self.tracking = {
            name: self.create_publisher(kind, topics.foundationpose_topic(camera, name), 10)
            for name, kind in (
                (topics.TRACKING_IMAGE, Image),
                (topics.TRACKING_INFO, CameraInfo),
                (topics.TRACKING_DEPTH, Image),
                (topics.TRACKING_POSE_INPUT, TensorList),
            )
        }
        self.frames = TimeSynchronizer(
            [
                Subscriber(self, Image, topics.camera_topic(camera, topics.COLOR_IMAGE)),
                Subscriber(self, CameraInfo, topics.camera_topic(camera, topics.COLOR_INFO)),
                Subscriber(self, Image, topics.camera_topic(camera, topics.DEPTH_IMAGE)),
            ],
            queue_size=10,
        )
        self.frames.registerCallback(self.on_frame)
        self.create_subscription(
            TensorList, topics.foundationpose_topic(camera, topics.ESTIMATION_POSE_MATRIX), self.on_registered, 1
        )
        self.create_subscription(
            TensorList, topics.foundationpose_topic(camera, topics.TRACKING_POSE_MATRIX), self.on_tracked, 1
        )
        self.create_subscription(ObjectPoseEstimate, topics.OBJECT_POSE, self.on_object_pose, 1)
        self.create_subscription(Int32, topics.REREGISTER, self.on_reregister, 10)
        self.segment = self.create_client(Segment, topics.SEGMENT)

    def on_frame(self, image: Image, info: CameraInfo, depth: Image) -> None:
        if self.state is State.ESTIMATING and time.monotonic() > self.estimation_deadline:
            self.get_logger().warning("the estimation did not answer: registering again")
            self.state = State.REGISTER
        if self.state is State.REGISTER:
            request = Segment.Request(image=image, text=self.object_name)
            box = self.box(info) if self.box_prompt else None
            if box is not None:
                request.box_xyxy = box.tolist()
            self.state = State.SEGMENTING
            future = self.segment.call_async(request)
            future.add_done_callback(lambda done: self.on_segmented(done.result().mask, image, info, depth, box))
        elif self.state is State.TRACKING:
            self.tracking[topics.TRACKING_IMAGE].publish(image)
            self.tracking[topics.TRACKING_INFO].publish(info)
            self.tracking[topics.TRACKING_DEPTH].publish(depth)
            self.tracking[topics.TRACKING_POSE_INPUT].publish(self.pose_matrix)

    def on_segmented(self, mask: Image, image: Image, info: CameraInfo, depth: Image, box: np.ndarray | None) -> None:
        if not image_array(mask).any():
            where = " in the box of the last pose" if box is not None else ""
            self.get_logger().warning(f"no '{self.object_name}' found{where}")
            self.box_prompt = False
            self.state = State.REGISTER
            return
        mask.header = image.header
        self.box_prompt = True
        self.estimation_deadline = time.monotonic() + self.registration_timeout_s
        self.state = State.ESTIMATING
        self.estimation[topics.ESTIMATION_IMAGE].publish(image)
        self.estimation[topics.ESTIMATION_INFO].publish(info)
        self.estimation[topics.ESTIMATION_DEPTH].publish(depth)
        self.estimation[topics.ESTIMATION_SEGMENTATION].publish(mask)

    def on_registered(self, pose: TensorList) -> None:
        if self.state is State.ESTIMATING:
            self.pose_matrix = pose
            self.state = State.TRACKING

    def on_tracked(self, pose: TensorList) -> None:
        if self.state is State.TRACKING:
            self.pose_matrix = pose

    def on_object_pose(self, pose: ObjectPoseEstimate) -> None:
        self.object_pose = pose

    def on_reregister(self, camera: Int32) -> None:
        if camera.data == self.camera_id and self.state is State.TRACKING:
            self.state = State.REGISTER

    def box(self, info: CameraInfo) -> np.ndarray | None:
        """The image box (x_min, y_min, x_max, y_max) of the mesh bounds at the last delivered pose (None without)."""
        if self.object_pose is None:
            return None
        try:
            camera_pose = self.tf_buffer.lookup_transform(info.header.frame_id, self.base_frame, Time())
        except TransformException:
            return None
        T_camera_object = transform_matrix(camera_pose.transform) @ pose_matrix(pose_array(self.object_pose.pose))
        points = (T_camera_object @ self.corners.T)[:3]
        if (points[2] <= 0.0).any():
            return None
        pixels = (camera_matrix(info) @ (points / points[2]))[:2]
        lower = np.clip(pixels.min(axis=1), 0.0, [info.width - 1, info.height - 1])
        upper = np.clip(pixels.max(axis=1), 0.0, [info.width - 1, info.height - 1])
        return np.concatenate([lower, upper])


def main(args=None):
    rclpy.init(args=args)
    node = FoundationPoseSelector()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
