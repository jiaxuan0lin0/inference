"""One Intel RealSense L515: rectified color (rgb8), depth aligned to it (32FC1 [m], 0 = no return), their camera_info
and the static TF of the calibrated camera, in the formats Isaac ROS FoundationPose and inference.perception consume.

Topics, relative to the node's namespace (``/camera_i``): ``color/image``, ``color/camera_info``,
``aligned_depth/image``; all three share the frame's stamp and ``frame_id`` (the color optical frame).

Images: ``inference.core.Rectifier`` undistorts the color image and draws each depth return into it with the factory
calibration between the two lenses (no depth is interpolated across an edge). The depth is measured along the color
camera's axis, the frame ``T_base_camera`` is calibrated for. The published camera_info is the pinhole K with zero
distortion.

Time: the stamp is the color frame's capture time on the host clock, which ROS time uses (the system clock).
librealsense's global time (``rs.option.global_time_enabled``) maps the camera's hardware clock to the host clock by a
running linear fit, so the stamp carries no USB transfer or driver latency. The node requires the global-time domain
and does not start otherwise: a host-arrival stamp would make the policy's object age too small by the transfer
latency. The stamp is the frame's hardware timestamp, not the middle of its exposure (an offset of a few milliseconds
within the training's delay range). The depth is the frameset's depth frame (its own exposure within a frame of the
color's).

Calibration (``calibration_file``, YAML): ``T_base_camera``, the color optical frame (OpenCV axes: x right, y down,
z forward) in the base frame, a 4x4 row-major matrix [m]; published as the static TF ``base_frame`` -> ``frame_id``.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

from inference.core import Rectifier


class CameraNode(Node):
    """Parameters: ``serial``, ``frame_id``, ``base_frame``, ``calibration_file``, ``color_width`` /
    ``color_height``, ``depth_width`` / ``depth_height``, ``fps``."""

    def __init__(self):
        super().__init__("l515")
        serial = self.declare_parameter("serial", "").value
        self.frame_id = self.declare_parameter("frame_id", "camera_color_optical_frame").value
        base_frame = self.declare_parameter("base_frame", "fr3_link0").value
        calibration_file = self.declare_parameter("calibration_file", "").value
        color_size = (
            self.declare_parameter("color_width", 960).value,
            self.declare_parameter("color_height", 540).value,
        )
        depth_size = (
            self.declare_parameter("depth_width", 640).value,
            self.declare_parameter("depth_height", 480).value,
        )
        fps = self.declare_parameter("fps", 30).value

        with open(calibration_file) as stream:
            T_base_camera = np.array(yaml.safe_load(stream)["T_base_camera"], dtype=float)
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = base_frame
        transform.child_frame_id = self.frame_id
        t, q = T_base_camera[:3, 3], Rotation.from_matrix(T_base_camera[:3, :3]).as_quat()
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = t
        rotation = transform.transform.rotation
        rotation.x, rotation.y, rotation.z, rotation.w = q
        self.tf_broadcaster = StaticTransformBroadcaster(self)
        self.tf_broadcaster.sendTransform(transform)

        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, *color_size, rs.format.rgb8, fps)
        config.enable_stream(rs.stream.depth, *depth_size, rs.format.z16, fps)
        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)
        for sensor in profile.get_device().query_sensors():
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)
        domain = self.pipeline.wait_for_frames().get_color_frame().get_frame_timestamp_domain()
        if domain != rs.timestamp_domain.global_time:
            raise RuntimeError(
                f"camera {serial}: color frames stamped in {domain}, not global time (README: the RSUSB backend)"
            )
        # The L515 color model is Brown-Conrady, whose coefficients are OpenCV's (k1, k2, p1, p2, k3).
        color_stream, depth_stream = (profile.get_stream(kind).as_video_stream_profile()
                                      for kind in (rs.stream.color, rs.stream.depth))
        intrinsics, lens = color_stream.get_intrinsics(), depth_stream.get_intrinsics()
        if any(lens.coeffs):
            raise RuntimeError(f"camera {serial}: the depth stream has lens distortion {lens.coeffs}")
        between = depth_stream.get_extrinsics_to(color_stream)  # the rotation is stored by columns
        self.K = np.array([[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]])
        self.rectify = Rectifier(
            depth_size=(lens.width, lens.height),
            size=color_size,
            depth_K=(lens.fx, lens.fy, lens.ppx, lens.ppy),
            rotation=np.reshape(between.rotation, (3, 3)).T,
            translation=between.translation,
            K=self.K,
            maps=cv2.initUndistortRectifyMap(
                self.K, np.array(intrinsics.coeffs), None, self.K, color_size, cv2.CV_32FC1
            ),
            depth_unit=profile.get_device().first_depth_sensor().get_depth_scale(),
        )
        self.info = CameraInfo(
            width=color_size[0],
            height=color_size[1],
            distortion_model="plumb_bob",
            d=[0.0] * 5,
            k=self.K.ravel().tolist(),
            r=np.eye(3).ravel().tolist(),
            p=np.hstack([self.K, np.zeros((3, 1))]).ravel().tolist(),
        )
        self.color_publisher = self.create_publisher(Image, "color/image", 10)
        self.info_publisher = self.create_publisher(CameraInfo, "color/camera_info", 10)
        self.depth_publisher = self.create_publisher(Image, "aligned_depth/image", 10)
        self.running = True
        self.thread = threading.Thread(target=self.stream, daemon=True)
        self.thread.start()

    def stream(self) -> None:
        while self.running and rclpy.ok():
            frames = self.pipeline.wait_for_frames()
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            nanoseconds = round(color.get_timestamp() * 1e6)
            stamp = rclpy.time.Time(nanoseconds=nanoseconds).to_msg()
            rgb, depth_m = self.rectify(np.asanyarray(color.get_data()), np.asanyarray(depth.get_data()))
            self.publish(stamp, rgb, depth_m)

    def publish(self, stamp, rgb: np.ndarray, depth_m: np.ndarray) -> None:
        header = self.info.header
        header.stamp, header.frame_id = stamp, self.frame_id
        for publisher, array, encoding in (
            (self.color_publisher, rgb, "rgb8"),
            (self.depth_publisher, depth_m, "32FC1"),
        ):
            publisher.publish(
                Image(
                    header=header,
                    height=array.shape[0],
                    width=array.shape[1],
                    encoding=encoding,
                    step=array.strides[0],
                    data=array.tobytes(),
                )
            )
        self.info_publisher.publish(self.info)

    def destroy_node(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.pipeline.stop()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
