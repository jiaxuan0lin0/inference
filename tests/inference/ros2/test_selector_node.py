"""foundationpose_selector_node on synthetic camera frames with a stand-in segmentation service: the first frame is
segmented by the object's name and sent to the estimation with its mask, frames are dropped while it estimates, then
every frame goes to the tracking with the latest pose matrix; a re-registration request and an estimation that does
not answer register again."""

from __future__ import annotations

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("perception_nodes")

from inference_msgs.srv import Segment  # noqa: E402
from isaac_ros_tensor_list_interfaces.msg import Tensor, TensorList  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Header, Int32  # noqa: E402

from perception_nodes import topics  # noqa: E402
from perception_nodes.messages import image_array, image_message, stamp  # noqa: E402

WIDTH, HEIGHT = 64, 48


def _pose_matrix(name: str) -> TensorList:
    return TensorList(tensors=[Tensor(name=name, data=[1, 2, 3, 4])])


def test_the_selector_registers_tracks_and_registers_again(ros, processes, tmp_path):
    mesh = tmp_path / "object.obj"
    corners = [(x, y, z) for x in (-0.05, 0.05) for y in (-0.04, 0.04) for z in (-0.03, 0.03)]
    mesh.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in corners) + "f 1 2 3\n")
    processes([
        "ros2", "run", "perception_nodes", "foundationpose_selector_node", "--ros-args", "-p", "camera_id:=0",
        "-p", "object_name:=mug", "-p", f"mesh_file_path:={mesh}", "-p", "registration_timeout_s:=1.0",
    ])
    node = ros.node
    requests: list[Segment.Request] = []

    def segment(request: Segment.Request, response: Segment.Response) -> Segment.Response:
        requests.append(request)
        mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        mask[10:20, 30:40] = 255 if request.text == "mug" else 0
        response.mask = image_message(mask, "mono8", Header())
        return response

    node.create_service(Segment, topics.SEGMENT, segment)
    received: dict[str, list] = {name: [] for name in ("image", "segmentation", "track_image", "pose_input")}
    for name, topic, kind in (
        ("image", topics.ESTIMATION_IMAGE, Image),
        ("segmentation", topics.ESTIMATION_SEGMENTATION, Image),
        ("track_image", topics.TRACKING_IMAGE, Image),
        ("pose_input", topics.TRACKING_POSE_INPUT, TensorList),
    ):
        node.create_subscription(kind, topics.foundationpose_topic(0, topic), received[name].append, 10)
    camera = [
        node.create_publisher(kind, topics.camera_topic(0, name), 10)
        for name, kind in ((topics.COLOR_IMAGE, Image), (topics.COLOR_INFO, CameraInfo), (topics.DEPTH_IMAGE, Image))
    ]
    registered = node.create_publisher(TensorList, topics.foundationpose_topic(0, topics.ESTIMATION_POSE_MATRIX), 10)
    tracked = node.create_publisher(TensorList, topics.foundationpose_topic(0, topics.TRACKING_POSE_MATRIX), 10)
    reregister = node.create_publisher(Int32, topics.REREGISTER, 10)
    publishers = camera + [registered, tracked, reregister]
    ros.spin_until(lambda: all(p.get_subscription_count() for p in publishers), 20.0, "the selector")
    tracking_image = topics.foundationpose_topic(0, topics.TRACKING_IMAGE)
    ros.spin_until(lambda: node.count_publishers(tracking_image) > 0, 10.0, "the selector's publishers")
    ros.spin_for(0.5)

    frames = iter(range(1, 100))

    def frame() -> float:
        """Publishes the next synchronized color / camera_info / depth set; its capture time."""
        time_s = 1000.0 + next(frames) / 30.0
        header = Header(stamp=stamp(time_s), frame_id=topics.camera_frame(0))
        camera[0].publish(image_message(np.full((HEIGHT, WIDTH, 3), 128, np.uint8), "rgb8", header))
        camera[1].publish(
            CameraInfo(header=header, width=WIDTH, height=HEIGHT, k=[50.0, 0.0, 32.0, 0.0, 50.0, 24.0, 0.0, 0.0, 1.0])
        )
        camera[2].publish(image_message(np.full((HEIGHT, WIDTH), 0.6, np.float32), "32FC1", header))
        ros.spin_for(0.2)
        return time_s

    def stamp_s(message) -> float:
        return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9

    # Registration: the first frame, segmented by the name alone (no pose yet), goes to the estimation with its mask.
    first = frame()
    ros.spin_until(lambda: received["segmentation"], 5.0, "the registration")
    assert len(requests) == 1 and requests[0].text == "mug" and len(requests[0].box_xyxy) == 0
    assert [stamp_s(received[name][0]) for name in ("image", "segmentation")] == pytest.approx([first, first])
    assert image_array(received["segmentation"][0])[15, 35] == 255
    frame()
    assert len(received["image"]) == 1 and not received["track_image"]  # dropped while estimating

    # Tracking: every frame with the latest pose matrix (the estimation's, then the tracking's).
    registered.publish(_pose_matrix("registered"))
    ros.spin_for(0.2)
    frame()
    ros.spin_until(lambda: received["pose_input"], 5.0, "the tracking")
    assert received["pose_input"][-1].tensors[0].name == "registered"
    tracked.publish(_pose_matrix("tracked"))
    ros.spin_for(0.2)
    frame()
    ros.spin_until(lambda: len(received["pose_input"]) == 2, 5.0, "the second tracking frame")
    assert received["pose_input"][-1].tensors[0].name == "tracked"

    # A re-registration request: the next frame is segmented and estimated again.
    reregister.publish(Int32(data=0))
    ros.spin_for(0.2)
    frame()
    ros.spin_until(lambda: len(received["segmentation"]) == 2, 5.0, "the re-registration")
    assert len(requests) == 2

    # The estimation does not answer within registration_timeout_s: registered again.
    ros.spin_for(1.2)
    frame()
    ros.spin_until(lambda: len(received["segmentation"]) == 3, 5.0, "the registration after the timeout")
    assert len(received["track_image"]) == 2
