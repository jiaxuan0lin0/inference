"""Conversions between ROS messages and the numpy conventions of :mod:`inference.perception` (poses: position [m] +
quaternion (x, y, z, w); 4x4 transforms)."""

from __future__ import annotations

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, Transform
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header

_ENCODINGS = {"rgb8": (np.uint8, 3), "mono8": (np.uint8, 1), "32FC1": (np.float32, 1)}


def image_array(message: Image) -> np.ndarray:
    """(H, W, 3) for rgb8, (H, W) for mono8 and 32FC1."""
    dtype, channels = _ENCODINGS[message.encoding]
    row_bytes = message.width * channels * np.dtype(dtype).itemsize
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)[:, :row_bytes]
    array = np.ascontiguousarray(rows).view(dtype).reshape(message.height, message.width, channels)
    return array[..., 0] if channels == 1 else array


def image_message(array: np.ndarray, encoding: str, header: Header) -> Image:
    dtype, _ = _ENCODINGS[encoding]
    array = np.ascontiguousarray(array, dtype=dtype)
    return Image(
        header=header,
        height=array.shape[0],
        width=array.shape[1],
        encoding=encoding,
        is_bigendian=0,
        step=array.strides[0],
        data=array.tobytes(),
    )


def camera_matrix(info: CameraInfo) -> np.ndarray:
    return np.array(info.k, dtype=float).reshape(3, 3)


def seconds(stamp: Time) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def stamp(time_s: float) -> Time:
    nanoseconds = round(time_s * 1e9)
    return Time(sec=nanoseconds // 1_000_000_000, nanosec=nanoseconds % 1_000_000_000)


def pose_array(pose: Pose) -> np.ndarray:
    p, q = pose.position, pose.orientation
    return np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w])


def pose_message(pose: np.ndarray) -> Pose:
    message = Pose()
    message.position.x, message.position.y, message.position.z = (float(v) for v in pose[:3])
    q = message.orientation
    q.x, q.y, q.z, q.w = (float(v) for v in pose[3:])
    return message


def pose_matrix(pose: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def matrix_pose(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()])


def transform_matrix(transform: Transform) -> np.ndarray:
    t, q = transform.translation, transform.rotation
    return pose_matrix(np.array([t.x, t.y, t.z, q.x, q.y, q.z, q.w]))
