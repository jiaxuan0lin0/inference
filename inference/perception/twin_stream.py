"""Latest-frame RGB and matching FoundationPose estimates for the local digital twin."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import zmq

from inference.zmq_io import protocol as p


@dataclass(frozen=True)
class TwinFrame:
    stamp: float
    image: Image.Image
    intrinsics: np.ndarray
    object_pose: np.ndarray | None


@contextmanager
def publish_frames(endpoint: str):
    with zmq.Context.instance().socket(zmq.PUB) as socket:
        socket.linger = 0
        socket.sndhwm = 1
        socket.bind(endpoint)

        def publish(frame, K, object_pose):
            bgr = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
            ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                # One message lets the subscriber keep only the latest complete frame and its pose.
                socket.send(p.pack({
                    "stamp": frame.stamp, "jpeg": jpeg.tobytes(), "pose": object_pose,
                    "intrinsics": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                }), flags=zmq.NOBLOCK)

        yield publish


@contextmanager
def subscribe_frames(endpoint: str):
    with zmq.Context.instance().socket(zmq.SUB) as socket:
        socket.linger = 0
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.subscribe(b"")
        socket.connect(endpoint)

        def newest():
            try:
                packet = p.unpack(socket.recv(zmq.NOBLOCK))
            except zmq.Again:
                return None
            stamp = p.number(packet, "stamp")
            pose = None
            if packet["pose"] is not None:
                pose = p.ObjectPose.decode(packet).pose
            with Image.open(BytesIO(packet["jpeg"])) as decoded:
                image = decoded.convert("RGB")
            return TwinFrame(stamp, image, p.vector(packet, "intrinsics", 4), pose)

        yield newest
