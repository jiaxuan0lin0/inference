"""Run the existing FoundationPose tracker on color and depth from one MuJoCo camera."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .fp_live import Frame
from .fp_viewer import register
from .mujoco_camera import RGBD_CAMERA, rgbd_scene_option


class SimCameraTracker:
    def __init__(self, model, data, mesh, camera_transform, *, color, display, output):
        cv2.setNumThreads(1)
        self.camera_transform = camera_transform
        self.display = display
        self.output = output
        self.renderer = mujoco.Renderer(model, width=color.width, height=color.height)
        self.view = rgbd_scene_option()
        self.K = color.K
        self.frame_index = 0
        self.next_frame = 1 / 30
        self.errors = []
        self.image = None
        self.pose_base = None
        try:
            initial = self.frame(data)
            self.renderer.enable_segmentation_rendering()
            segments = self.renderer.render()
            self.renderer.disable_segmentation_rendering()
            mask = (segments[..., 0] == model.geom("tracked_object").id) & (
                segments[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
            )
            args = SimpleNamespace(mesh=mesh, save_mesh=None, track_refine_iter=2)
            self.session, _ = register(initial, self.K, None, mask, args)
        except Exception:
            self.renderer.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.renderer.close()
        if self.display and self.image is not None:
            cv2.destroyWindow("FoundationPose | MuJoCo RGB-D")

    def frame(self, data) -> Frame:
        self.renderer.update_scene(data, camera=RGBD_CAMERA, scene_option=self.view)
        color = self.renderer.render()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render()
        self.renderer.disable_depth_rendering()
        return Frame(color, depth, data.time, self.frame_index)

    def step(self, data):
        self.frame_index += 1
        self.next_frame = (self.frame_index + 1) / 30
        frame = self.frame(data)
        overlay, _, support = self.session.step(frame)
        if overlay is None:
            self.pose_base = None
            self.image = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
            status = f"Track rejected | {self.session.reason}"
        else:
            self.image = overlay
            estimate = self.session.filter.latest()
            base_position = self.camera_transform[:3, :3] @ estimate.pose_base[:3] + self.camera_transform[:3, 3]
            camera_rotation = Rotation.from_matrix(self.camera_transform[:3, :3])
            self.pose_base = np.r_[base_position, (camera_rotation * Rotation.from_quat(estimate.pose_base[3:])).as_quat()]
            self.errors.append(np.linalg.norm(base_position - data.body("object").xpos))
            status = f"Tracking | depth fit {support:.0%}"
        cv2.putText(self.image, status, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (245, 245, 245), 2, cv2.LINE_AA)
        if self.display:
            cv2.imshow("FoundationPose | MuJoCo RGB-D", self.image)
            cv2.waitKey(1)

    def report(self):
        if self.output and self.image is not None:
            if not cv2.imwrite(str(self.output), self.image):
                raise OSError(f"Could not write {self.output}")
        print(f"FoundationPose accepted {len(self.errors)}/{self.frame_index} single-camera frames", flush=True)
        if self.errors:
            print(f"Position error vs. simulation | median {np.median(self.errors) * 1000:.1f} mm | "
                  f"p95 {np.percentile(self.errors, 95) * 1000:.1f} mm", flush=True)
