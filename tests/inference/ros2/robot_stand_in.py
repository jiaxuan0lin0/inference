"""A test-only stand-in for the low-level PC and the perception: the arm and hand JointStates at 1 kHz / 500 Hz (in
their own joint orders) and an ObjectPoseEstimate at 30 Hz stamped ``OBJECT_DELAY_S`` before its publication.

    python -m tests.inference.ros2.robot_stand_in
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from inference_msgs.msg import ObjectPoseEstimate
from rclpy.time import Time
from sensor_msgs.msg import JointState

ARM = [f"fr3_joint{i}" for i in range(1, 8)]
HAND = [f"hand_joint_{i}" for i in range(22)]
ARM_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])  # the FR3 ready pose
HAND_Q = 0.01 * np.arange(22)
OBJECT_DELAY_S = 0.05


def _state(names: list[str], positions: np.ndarray) -> JointState:
    order = np.random.default_rng(len(names)).permutation(len(names))
    return JointState(
        name=[names[i] for i in order], position=positions[order].tolist(), velocity=np.zeros(len(names)).tolist()
    )


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("robot_stand_in")
    pose = ObjectPoseEstimate()
    pose.pose.position.x, pose.pose.position.z, pose.pose.orientation.w = 0.55, 0.05, 1.0
    streams = [
        (node.create_publisher(JointState, "/fr3/joint_states", 10), _state(ARM, ARM_Q), 1, 0.0),
        (node.create_publisher(JointState, "/sharpa/joint_states", 10), _state(HAND, HAND_Q), 2, 0.0),
        (node.create_publisher(ObjectPoseEstimate, "/perception/object_pose", 10), pose, 33, OBJECT_DELAY_S),
    ]
    start, tick = time.monotonic(), 0
    try:
        while rclpy.ok():
            now = node.get_clock().now().nanoseconds
            for publisher, message, period, delay_s in streams:
                if tick % period == 0:
                    message.header.stamp = Time(nanoseconds=now - round(delay_s * 1e9)).to_msg()
                    publisher.publish(message)
            tick += 1
            time.sleep(max(0.0, start + tick * 1e-3 - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
