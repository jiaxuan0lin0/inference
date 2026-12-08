"""The segmentation service (``/perception/segment``) over :class:`inference.perception.segmentation.Segmenter`
(SAM 3, loaded once)."""

from __future__ import annotations

import numpy as np
import rclpy
from inference_msgs.srv import Segment
from rclpy.node import Node

from inference.perception.segmentation import Segmenter

from . import topics
from .messages import image_array, image_message


class SegmentationNode(Node):
    """Parameters: ``checkpoint_dir`` (the SAM 3 checkpoint), ``device``."""

    def __init__(self):
        super().__init__("segmentation")
        self.segmenter = Segmenter(
            self.declare_parameter("checkpoint_dir", "").value, self.declare_parameter("device", "cuda").value
        )
        self.create_service(Segment, topics.SEGMENT, self.on_request)

    def on_request(self, request: Segment.Request, response: Segment.Response) -> Segment.Response:
        mask = self.segmenter.segment(
            image_array(request.image),
            box_xyxy=np.array(request.box_xyxy) if len(request.box_xyxy) else None,
            text=request.text or None,
        )
        response.mask = image_message(mask.astype(np.uint8) * 255, "mono8", request.image.header)
        return response


def main(args=None):
    rclpy.init(args=args)
    node = SegmentationNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
