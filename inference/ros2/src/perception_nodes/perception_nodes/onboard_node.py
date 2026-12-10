"""The onboarding action server (``/perception/onboard_object``): one RGB-D set of every camera -> the lab's object
recognizer -> masks -> the lab's SAM 3D reconstructor -> :func:`inference.perception.mesh_alignment.align_mesh`.

The recognizer and the reconstructor are the lab's implementations of the
:mod:`inference.perception.services` protocols, loaded from ``'module:Class'`` paths and constructed with keyword
arguments given as a JSON object. The object is the recognizer's detection named as the goal asks (the
highest-scoring detection's name when the goal names none), in each view its highest-scoring detection of that name;
a view without one is left out. A detection's own mask is used, else the segmentation service's mask of its box. The
aligned mesh's directory also gets ``object_pose.json``: the result's pose (the object frame in the base frame at the
capture).

After an accepted alignment the object's candidate grasp targets are generated from the aligned mesh
(:mod:`inference.grasp_target.generate_targets`, a subprocess with the configured interpreters and tools; a few minutes,
on the GPU tracking takes over after the onboarding) into ``<object directory>/grasp_targets/targets.npz``; a failed or
empty generation aborts the action with its message (the alignment's fields still filled in).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from inference_msgs.action import OnboardObject
from inference_msgs.srv import Segment
from message_filters import Subscriber, TimeSynchronizer
from rclpy.action import ActionServer, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from inference.grasp_target import generate_targets
from inference.perception.mesh_alignment import align_mesh
from inference.perception.services import Detection, RGBDView

from . import topics
from .messages import camera_matrix, image_array, pose_message, seconds, transform_matrix


def instance(class_path: str, arguments_json: str):
    """The object of class ``'module:Class'`` constructed with the JSON object's keyword arguments."""
    module, name = class_path.split(":")
    return getattr(importlib.import_module(module), name)(**json.loads(arguments_json or "{}"))


class OnboardNode(Node):
    """Parameters: ``camera_ids``, ``base_frame``, ``recognizer`` / ``reconstructor`` (``'module:Class'``) and their
    ``recognizer_arguments`` / ``reconstructor_arguments`` (JSON objects), ``output_directory`` (aligned meshes go to
    ``<output_directory>/<name>_<capture time>/object.obj``), ``capture_timeout_s`` and the grasp-target generation's
    ``grasp_targets.<setting>`` (:data:`inference.grasp_target.generate_targets.SETTINGS`)."""

    def __init__(self):
        super().__init__("onboard")
        self.camera_ids = list(self.declare_parameter("camera_ids", [0]).value)
        self.base_frame = self.declare_parameter("base_frame", "fr3_link0").value
        self.recognizer = instance(
            self.declare_parameter("recognizer", "").value, self.declare_parameter("recognizer_arguments", "").value
        )
        self.reconstructor = instance(
            self.declare_parameter("reconstructor", "").value,
            self.declare_parameter("reconstructor_arguments", "").value,
        )
        self.output_directory = Path(self.declare_parameter("output_directory", "").value)
        self.capture_timeout_s = self.declare_parameter("capture_timeout_s", 2.0).value
        self.grasp_targets = {
            name: self.declare_parameter(f"grasp_targets.{name}", 0 if name in ("gpu", "workers", "cells") else "").value
            for name in generate_targets.SETTINGS
        }
        group = ReentrantCallbackGroup()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest: dict[int, tuple[Image, CameraInfo, Image]] = {}
        self.synchronizers = []
        for camera in self.camera_ids:
            synchronizer = TimeSynchronizer(
                [
                    Subscriber(self, Image, topics.camera_topic(camera, topics.COLOR_IMAGE), callback_group=group),
                    Subscriber(self, CameraInfo, topics.camera_topic(camera, topics.COLOR_INFO), callback_group=group),
                    Subscriber(self, Image, topics.camera_topic(camera, topics.DEPTH_IMAGE), callback_group=group),
                ],
                queue_size=10,
            )
            synchronizer.registerCallback(lambda *frame, camera=camera: self.on_frame(camera, *frame))
            self.synchronizers.append(synchronizer)
        self.segment = self.create_client(Segment, topics.SEGMENT, callback_group=group)
        self.server = ActionServer(
            self,
            OnboardObject,
            topics.ONBOARD_OBJECT,
            self.execute,
            goal_callback=lambda goal: GoalResponse.ACCEPT,
            callback_group=group,
        )

    def on_frame(self, camera: int, image: Image, info: CameraInfo, depth: Image) -> None:
        self.latest[camera] = (image, info, depth)

    def execute(self, goal_handle) -> OnboardObject.Result:
        result = OnboardObject.Result()
        try:
            return self.onboard(goal_handle, result)
        except Exception as exc:
            goal_handle.abort()
            result.message = f"Onboarding failed: {exc}"
            self.get_logger().error(result.message)
            return result

    def onboard(self, goal_handle, result: OnboardObject.Result) -> OnboardObject.Result:
        def stage(value: int) -> None:
            goal_handle.publish_feedback(OnboardObject.Feedback(stage=value))

        stage(OnboardObject.Feedback.STAGE_CAPTURE)
        frames = self.capture(seconds(self.get_clock().now().to_msg()))
        if frames is None:
            goal_handle.abort()
            result.message = "no RGB-D set from every camera"
            return result
        views = {camera: self.view(camera, *frame) for camera, frame in frames.items()}

        stage(OnboardObject.Feedback.STAGE_RECOGNIZE)
        detections = {camera: self.recognizer.recognize(view.rgb) for camera, view in views.items()}
        candidates = [detection for found in detections.values() for detection in found]
        if goal_handle.request.name:
            candidates = [detection for detection in candidates if detection.name == goal_handle.request.name]
        if not candidates:
            goal_handle.abort()
            result.message = f"no '{goal_handle.request.name or 'object'}' recognized"
            return result
        name = max(candidates, key=lambda detection: detection.score).name
        chosen = {
            camera: max((d for d in found if d.name == name), key=lambda detection: detection.score)
            for camera, found in detections.items()
            if any(d.name == name for d in found)
        }

        stage(OnboardObject.Feedback.STAGE_SEGMENT)
        views = [
            dataclasses.replace(views[camera], mask=self.mask(detection, frames[camera][0]))
            for camera, detection in chosen.items()
        ]

        stage(OnboardObject.Feedback.STAGE_RECONSTRUCT)
        reconstruction = self.reconstructor.reconstruct(views)

        stage(OnboardObject.Feedback.STAGE_ALIGN)
        capture = frames[views[0].camera_id][0].header.stamp
        label = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
        directory = self.output_directory / f"{label}_{capture.sec}_{capture.nanosec:09d}"
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            directory = Path(tempfile.mkdtemp(prefix=f"{directory.name}_", dir=self.output_directory))
        aligned = align_mesh(
            reconstruction.mesh_path, views, str(directory / "object.obj"), initial_pose_base=reconstruction.pose_base
        )
        result.accepted = aligned.accepted
        result.name = name
        result.mesh_path = aligned.mesh_path
        result.texture_path = aligned.texture_path or ""
        result.pose = PoseStamped(pose=pose_message(aligned.pose_base))
        result.pose.header.stamp = capture
        result.pose.header.frame_id = self.base_frame
        result.scale = aligned.scale
        result.fitness = aligned.fitness
        result.inlier_rmse_m = aligned.inlier_rmse_m
        # The measured pose next to the mesh: the RunGrasp client draws the candidates where the object stands.
        (directory / "object_pose.json").write_text(json.dumps({
            "frame_id": self.base_frame, "stamp": [capture.sec, capture.nanosec],
            "position_m": [float(v) for v in aligned.pose_base[:3]],
            "quaternion_xyzw": [float(v) for v in aligned.pose_base[3:]]}))
        if aligned.accepted:
            stage(OnboardObject.Feedback.STAGE_GRASP_TARGETS)
            message = self.generate_targets(Path(aligned.mesh_path), label, directory / "grasp_targets", result)
            if message:
                goal_handle.abort()
                result.message = message
                return result
        goal_handle.succeed()
        return result

    def generate_targets(self, mesh: Path, name: str, output: Path, result: OnboardObject.Result) -> str:
        """Runs the grasp-target generation; fills the result's targets, or returns why it failed."""
        output.mkdir(parents=True, exist_ok=True)
        log = output / "generate_targets.log"
        command = generate_targets.command(mesh, name, output, self.grasp_targets)
        environment = generate_targets.foreign_environment([generate_targets.REPOSITORY])
        with log.open("w") as stream:
            returncode = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT).returncode
        targets = output / "targets.npz"
        if returncode != 0 or not targets.is_file():
            return f"grasp-target generation failed (exit {returncode}); see {log}"
        with np.load(targets) as data:
            count = len(data["hand_qpos_grasp_rad"])
        if count == 0:
            return f"grasp-target generation found no grasp; see {log}"
        result.targets_path = str(targets)
        result.target_count = count
        return ""

    def capture(self, after_s: float) -> dict[int, tuple[Image, CameraInfo, Image]] | None:
        """Every camera's first synchronized set captured after the given time, None after ``capture_timeout_s``."""
        deadline = time.monotonic() + self.capture_timeout_s
        while time.monotonic() < deadline:
            frames = dict(self.latest)
            if len(frames) == len(self.camera_ids) and all(
                seconds(frame[0].header.stamp) >= after_s for frame in frames.values()
            ):
                return frames
            time.sleep(0.01)
        return None

    def view(self, camera: int, image: Image, info: CameraInfo, depth: Image) -> RGBDView:
        transform = self.tf_buffer.lookup_transform(self.base_frame, image.header.frame_id, Time())
        rgb = image_array(image)
        return RGBDView(
            rgb=rgb,
            depth_m=image_array(depth),
            K=camera_matrix(info),
            T_base_camera=transform_matrix(transform.transform),
            mask=np.zeros(rgb.shape[:2], dtype=bool),
            camera_id=camera,
        )

    def mask(self, detection: Detection, image: Image) -> np.ndarray:
        """The detection's own mask, else the segmentation service's mask of its box."""
        if detection.mask is not None:
            return detection.mask
        if not self.segment.wait_for_service(timeout_sec=self.capture_timeout_s):
            raise RuntimeError("The local segmentation service is unavailable")
        response = self.segment.call(Segment.Request(image=image, box_xyxy=[float(v) for v in detection.box_xyxy]))
        return image_array(response.mask) > 0


def main(args=None):
    rclpy.init(args=args)
    node = OnboardNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
