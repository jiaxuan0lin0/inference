"""Every camera's FoundationPose outputs -> :class:`inference.perception.pose_fusion.PoseFusion` -> the object pose
stream (``/perception/object_pose``) and re-registration requests (``/perception/reregister``).

An estimate is the first detection of a FoundationPose output (Detection3DArray: the pose of the object frame in the
camera's optical frame, stamped with the capture time of the image it comes from): the estimation node's outputs are
registrations, the tracking node's are tracking estimates. The camera's pose in the base frame comes from TF (the
camera calibration, static). Every accepted estimate publishes the delivered pose (the filter's posterior at the newest
fused capture time, stamped with it).
"""

from __future__ import annotations

import dataclasses
import math

import rclpy
from inference_msgs.msg import ObjectPoseEstimate
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Int32
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray

from inference.perception.pose_fusion import CameraNoise, PoseEstimate, PoseFusion, PoseFusionConfig

from . import topics
from .messages import matrix_pose, pose_array, pose_matrix, pose_message, seconds, stamp, transform_matrix

_MODES = {"register": ObjectPoseEstimate.MODE_REGISTER, "track": ObjectPoseEstimate.MODE_TRACK}


class FusionNode(Node):
    """Parameters: ``camera_ids``, the per-camera noise ``position_noise_m`` / ``rotation_noise_deg`` (one value per
    camera), ``base_frame`` and every scalar field of :class:`PoseFusionConfig` by its name."""

    def __init__(self):
        super().__init__("pose_fusion")
        camera_ids = list(self.declare_parameter("camera_ids", [0]).value)
        position_noise = self.declare_parameter("position_noise_m", [CameraNoise.position_m] * len(camera_ids)).value
        rotation_noise = self.declare_parameter(
            "rotation_noise_deg", [math.degrees(CameraNoise.rotation_rad)] * len(camera_ids)
        ).value
        self.base_frame = self.declare_parameter("base_frame", "fr3_link0").value
        scalars = {
            field.name: self.declare_parameter(field.name, field.default).value
            for field in dataclasses.fields(PoseFusionConfig)
            if field.name not in ("cameras", "symmetry_transforms")
        }
        cameras = {
            camera: CameraNoise(position, math.radians(rotation))
            for camera, position, rotation in zip(camera_ids, position_noise, rotation_noise, strict=True)
        }
        self.fusion = PoseFusion(PoseFusionConfig(cameras=cameras, **scalars))
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pose_publisher = self.create_publisher(ObjectPoseEstimate, topics.OBJECT_POSE, 10)
        self.reregister_publisher = self.create_publisher(Int32, topics.REREGISTER, 10)
        for camera in camera_ids:
            for name, mode in ((topics.ESTIMATION_OUTPUT, "register"), (topics.TRACKING_OUTPUT, "track")):
                self.create_subscription(
                    Detection3DArray,
                    topics.foundationpose_topic(camera, name),
                    lambda message, camera=camera, mode=mode: self.on_output(message, camera, mode),
                    10,
                )
        self.create_service(Trigger, "~/reset", self.on_reset)

    def on_output(self, message: Detection3DArray, camera: int, mode: str) -> None:
        if not message.detections:
            return
        detection = message.detections[0]
        try:
            camera_pose = self.tf_buffer.lookup_transform(self.base_frame, message.header.frame_id, Time())
        except TransformException as error:
            self.get_logger().warning(
                f"camera {camera}: no calibration transform yet ({error})", throttle_duration_sec=2.0
            )
            return
        T_base_object = transform_matrix(camera_pose.transform) @ pose_matrix(pose_array(detection.bbox.center))
        score = detection.results[0].hypothesis.score if detection.results else 0.0
        estimate = PoseEstimate(camera, seconds(message.header.stamp), matrix_pose(T_base_object), score, mode)
        update = self.fusion.add(estimate)
        if update.accepted:
            delivered = update.delivered
            pose = ObjectPoseEstimate(
                pose=pose_message(delivered.pose_base),
                camera_id=delivered.camera_id,
                mode=_MODES[delivered.mode],
                score=float(delivered.score),
            )
            pose.header.stamp = stamp(delivered.stamp_s)
            pose.header.frame_id = self.base_frame
            self.pose_publisher.publish(pose)
        if update.reregister_camera is not None:
            self.get_logger().info(f"asking camera {update.reregister_camera} to register again")
            self.reregister_publisher.publish(Int32(data=update.reregister_camera))

    def on_reset(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        self.fusion.reset()
        response.success = True
        return response


def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
