"""fusion_node end to end on synthetic FoundationPose outputs (one and two cameras): the registrations start the
stream, every camera's tracking estimates are fused at their capture stamps into the base frame, and a camera whose
estimates jump away is asked to register again."""

from __future__ import annotations

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("perception_nodes")

from geometry_msgs.msg import TransformStamped  # noqa: E402
from inference_msgs.msg import ObjectPoseEstimate  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from std_msgs.msg import Int32  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose  # noqa: E402

from perception_nodes import topics  # noqa: E402
from perception_nodes.messages import matrix_pose, pose_array, pose_matrix, pose_message, seconds, stamp  # noqa: E402

BASE = "fr3_link0"
OBJECT = pose_matrix(np.array([0.55, 0.05, 0.06, *Rotation.from_euler("z", 30, degrees=True).as_quat()]))


def _camera(camera: int) -> np.ndarray:
    """The camera's optical frame in the base frame: 0.6 m from the object, 0.45 m up, looking at it."""
    azimuth = np.radians([-60.0, 60.0][camera])
    eye = OBJECT[:3, 3] + np.array([0.6 * np.cos(azimuth), 0.6 * np.sin(azimuth), 0.45])
    forward = (OBJECT[:3, 3] - eye) / np.linalg.norm(OBJECT[:3, 3] - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    T[:3, 3] = eye
    return T


def _output(camera: int, stamp_s: float, T_base_object: np.ndarray) -> Detection3DArray:
    """A FoundationPose output: the object's pose in the camera's optical frame, stamped with the capture time."""
    pose = pose_message(matrix_pose(np.linalg.inv(_camera(camera)) @ T_base_object))
    detection = Detection3D(results=[ObjectHypothesisWithPose()])
    detection.results[0].hypothesis.score = 0.9
    detection.results[0].pose.pose = pose
    detection.bbox.center = pose
    output = Detection3DArray(detections=[detection])
    output.header.stamp = stamp(stamp_s)
    output.header.frame_id = topics.camera_frame(camera)
    detection.header = output.header
    return output


@pytest.mark.parametrize("cameras", [1, 2])
def test_the_fusion_node_fuses_every_cameras_estimates_in_the_base_frame(ros, processes, cameras):
    ids = list(range(cameras))
    processes(["ros2", "run", "perception_nodes", "fusion_node", "--ros-args", "-p", f"camera_ids:={ids}"])
    calibration = []
    for camera in ids:
        transform = TransformStamped()
        transform.header.frame_id, transform.child_frame_id = BASE, topics.camera_frame(camera)
        p, q = _camera(camera)[:3, 3], Rotation.from_matrix(_camera(camera)[:3, :3]).as_quat()
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = p
        r = transform.transform.rotation
        r.x, r.y, r.z, r.w = q
        calibration.append(transform)
    node = ros.node
    broadcaster = StaticTransformBroadcaster(node)
    broadcaster.sendTransform(calibration)
    delivered: list[ObjectPoseEstimate] = []
    requests: list[int] = []
    node.create_subscription(ObjectPoseEstimate, topics.OBJECT_POSE, delivered.append, 100)
    node.create_subscription(Int32, topics.REREGISTER, lambda message: requests.append(message.data), 10)
    publishers = {
        (camera, mode): node.create_publisher(Detection3DArray, topics.foundationpose_topic(camera, name), 100)
        for camera in ids
        for mode, name in (("register", topics.ESTIMATION_OUTPUT), ("track", topics.TRACKING_OUTPUT))
    }
    ros.spin_until(lambda: all(p.get_subscription_count() for p in publishers.values()), 20.0, "the fusion node")
    ros.spin_until(lambda: node.count_publishers(topics.OBJECT_POSE) > 0, 10.0, "the fusion node's output")
    ros.spin_for(1.0)  # the static calibration reaches the node's TF listener after discovery

    rng = np.random.default_rng(0)
    t0 = seconds(node.get_clock().now().to_msg())
    for camera in ids:
        publishers[camera, "register"].publish(_output(camera, t0 + 0.01 * camera, OBJECT))
    ros.spin_until(lambda: len(delivered) == 1, 5.0, "the stream's start")
    stamps = []
    for k in range(30):
        for camera in ids:
            stamps.append(t0 + 0.1 + k / 30.0 + camera / (30.0 * cameras))
            noisy = OBJECT.copy()
            noisy[:3, 3] += rng.normal(0.0, 0.001, 3)
            noisy[:3, :3] = Rotation.from_rotvec(rng.normal(0.0, np.radians(0.5), 3)).as_matrix() @ OBJECT[:3, :3]
            publishers[camera, "track"].publish(_output(camera, stamps[-1], noisy))
            ros.spin_for(0.005)
    ros.spin_until(lambda: len(delivered) == 1 + len(stamps), 5.0, "every tracking estimate fused")

    assert all(message.header.frame_id == BASE for message in delivered)
    delivered_stamps = [seconds(message.header.stamp) for message in delivered[1:]]
    np.testing.assert_allclose(delivered_stamps, stamps, atol=1e-6)
    poses = np.array([pose_array(message.pose) for message in delivered[1:]])
    assert np.abs(poses[:, :3] - OBJECT[:3, 3]).max() < 0.004
    assert np.linalg.norm(poses[:, :3].mean(axis=0) - OBJECT[:3, 3]) < 0.001
    rotation_error = Rotation.from_quat(poses[:, 3:]) * Rotation.from_matrix(OBJECT[:3, :3]).inv()
    assert np.degrees(rotation_error.magnitude()).max() < 2.0
    assert {message.camera_id for message in delivered[1:]} == set(ids)

    # Camera 0 loses the object: its estimates 30 cm away are rejected and it is asked to register again.
    count = len(delivered)
    for k in range(3):
        lost = OBJECT.copy()
        lost[0, 3] += 0.3
        publishers[0, "track"].publish(_output(0, stamps[-1] + (k + 1) / 30.0, lost))
    ros.spin_until(lambda: 0 in requests, 5.0, "the re-registration request")
    assert len(delivered) == count
