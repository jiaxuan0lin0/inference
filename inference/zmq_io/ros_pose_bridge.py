"""Forwards the perception's fused object pose (ROS 2 ``/perception/object_pose``, ObjectPoseEstimate) to the policy
server's state port as ``object_pose`` messages (protocol.py). Runs on the perception PC, in the ROS 2 environment with
``inference_msgs`` built and this repository on PYTHONPATH:

    python -m inference.zmq_io.ros_pose_bridge --policy-host <policy PC>

Every message is forwarded at once from the subscription callback (30 Hz per camera: no rate concern); the capture
stamp (header.stamp, ROS time = Unix time) is passed through unchanged.
"""

from __future__ import annotations

import argparse

import zmq

from . import protocol as p


def main() -> None:
    import rclpy
    from inference_msgs.msg import ObjectPoseEstimate
    from rclpy.node import Node

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--policy-host", required=True)
    parser.add_argument("--state-port", type=int, default=p.STATE_PORT)
    parser.add_argument("--topic", default="/perception/object_pose")
    args, ros_args = parser.parse_known_args()

    socket = zmq.Context.instance().socket(zmq.PUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(f"tcp://{args.policy_host}:{args.state_port}")

    rclpy.init(args=ros_args)
    node = Node("object_pose_zmq_bridge")

    def forward(estimate: ObjectPoseEstimate) -> None:
        position, orientation = estimate.pose.position, estimate.pose.orientation
        stamp = estimate.header.stamp.sec + estimate.header.stamp.nanosec * 1e-9
        socket.send_multipart(p.message(p.OBJECT_POSE, {
            "stamp": stamp,
            "pose": [position.x, position.y, position.z, orientation.x, orientation.y, orientation.z, orientation.w],
            "camera_id": int(estimate.camera_id), "score": float(estimate.score)}))

    node.create_subscription(ObjectPoseEstimate, args.topic, forward, 10)
    node.get_logger().info(f"{args.topic} -> tcp://{args.policy_host}:{args.state_port} ({p.OBJECT_POSE})")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        socket.close(linger=0)


if __name__ == "__main__":
    main()
