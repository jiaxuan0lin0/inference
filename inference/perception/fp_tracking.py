"""Validate, filter and display single-camera FoundationPose measurements."""

from __future__ import annotations

import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .fp_live import Frame, matrix_to_pose
from .fp_mesh_view import draw_axes, draw_bounds
from .fp_motion import MotionReference
from .pose_fusion import CameraNoise, PoseEstimate, PoseFusion, PoseFusionConfig


def pose_matrix(pose: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def depth_match(
    samples: np.ndarray, pose: np.ndarray, depth: np.ndarray, K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the near mesh surface to a coarse grid and test it against RGB-D."""
    camera = samples @ pose[:3, :3].T + pose[:3, 3]
    camera = camera[camera[:, 2] > 0.1]
    z = camera[:, 2]
    # A coarse z-buffer keeps the nearest surface, even for a hollow mug or its handle.
    stride = 4
    u, v = np.rint((camera @ K[:2].T) / z[:, None] / stride).astype(np.intp).T
    observed = depth[::stride, ::stride]
    height, width = observed.shape
    inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    nearest = np.full(height * width, np.inf)
    np.minimum.at(nearest, v[inside] * width + u[inside], z[inside])
    model_depth = nearest.reshape(observed.shape)
    silhouette = np.isfinite(model_depth)
    matched = silhouette & (observed > 0) & (np.abs(model_depth - observed) <= 0.035)
    return silhouette, matched


def _support(silhouette: np.ndarray, matched: np.ndarray) -> float:
    visible = np.count_nonzero(silhouette)
    if visible < 12:
        return 0.0
    return float(np.count_nonzero(matched) / visible)


def depth_support(samples: np.ndarray, pose: np.ndarray, depth: np.ndarray, K: np.ndarray) -> float:
    """Fraction of the projected mesh silhouette supported by the measured depth."""
    return _support(*depth_match(samples, pose, depth, K))


def _gray(frame: Frame) -> np.ndarray:
    height, width = frame.depth.shape
    gray = cv2.cvtColor(frame.color, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (width // 2, height // 2), interpolation=cv2.INTER_AREA)


class TrackingSession:
    """Owns the native tracker, its last trusted seed, and the displayed Kalman pose."""

    def __init__(self, wrapper, mesh: trimesh.Trimesh, mesh_label: str = "Object mesh"):
        self.wrapper = wrapper
        self.bounds = mesh.bounds
        self.diameter = max(0.001, float(np.linalg.norm(mesh.extents)))
        self.mesh_label = mesh_label
        self.samples, _ = trimesh.sample.sample_surface(mesh, 6000, seed=0)
        self.filter = PoseFusion(PoseFusionConfig(cameras={0: CameraNoise()}))
        self.rejected = 0
        self.reason = ""
        self.reference: MotionReference | None = None
        self.center_depth_offset = 0.0

    @property
    def model(self):
        return self.wrapper.est["target"]

    @property
    def lost(self) -> bool:
        return self.rejected >= self.filter.config.rejections_to_reregister

    def anchor(self, frame: Frame, pose: np.ndarray) -> None:
        if not np.isfinite(pose).all():
            raise ValueError("Registration returned an invalid pose")
        silhouette, matched = depth_match(self.samples, pose, frame.depth, self.wrapper.camera_intrinsics)
        support = _support(silhouette, matched)
        if support < 0.18:
            raise ValueError(f"Registration agrees with only {support:.0%} of the mesh depth")
        self.minimum_support = max(0.18, 0.50 * support)
        self.filter.reset()
        self.filter.add(PoseEstimate(0, frame.stamp, matrix_to_pose(pose), support, "register"))
        self.reference = None
        self._remember(frame, pose, _gray(frame), matched)
        print(f"Registration depth agreement {support:.0%}; tracking threshold {self.minimum_support:.0%}", flush=True)

    def _remember(self, frame: Frame, pose: np.ndarray, gray: np.ndarray, matched: np.ndarray) -> None:
        self.seed = self.model.tracking_pose.clone()
        reference = MotionReference.capture(
            gray, frame.depth, matched, self.wrapper.camera_intrinsics, pose, frame.stamp,
        )
        if reference is not None:
            self.reference = reference
        center = pose[:3, 3] + pose[:3, :3] @ self.model.model_center
        self.center_depth_offset = float(center[2] - np.median(frame.depth[::4, ::4][matched]))
        self.rejected = 0
        self.reason = ""

    def _refine(self, frame: Frame, origin_pose: np.ndarray | None) -> np.ndarray:
        if origin_pose is not None:
            centered = origin_pose.copy()
            # FoundationPose seeds on the centered mesh, while the filter uses the original mesh.
            centered[:3, 3] += centered[:3, :3] @ self.model.model_center
            self.model.tracking_pose = self.seed.new_tensor(centered)
        return self.wrapper.step_scene(frame.color, frame.depth)["target"]

    def quick_reacquire(self, frame: Frame, mask: np.ndarray) -> bool:
        """Refine from the last trusted orientation and the newly segmented object's depth."""
        center = self.model.guess_translation(frame.depth, mask, self.wrapper.camera_intrinsics)
        if center[2] <= 0.1:
            return False
        z = center[2] + np.clip(self.center_depth_offset, -0.08, 0.08)
        if z <= 0.1:
            return False
        seed = self.seed.clone()
        seed[..., :3, 3] = seed.new_tensor(center * (z / center[2]))
        self.model.tracking_pose = seed
        pose = self._refine(frame, None)
        if np.isfinite(pose).all():
            silhouette, matched = depth_match(self.samples, pose, frame.depth, self.wrapper.camera_intrinsics)
            support = _support(silhouette, matched)
            observed_mask = mask[::4, ::4]
            union = np.count_nonzero(observed_mask | silhouette)
            overlap = np.count_nonzero(observed_mask & silhouette) / max(1, union)
            if support >= max(0.55, self.minimum_support) and overlap >= 0.50:
                self.anchor(frame, pose)
                return True
        self.model.tracking_pose = self.seed.clone()
        return False

    def local_reacquire(self, frame: Frame) -> bool:
        """Recover from a short loss using the last reliable RGB-D correspondences."""
        if self.reference is None:
            return False
        K = self.wrapper.camera_intrinsics
        seed = self.reference.predict(_gray(frame), frame.depth, K, frame.stamp, recovering=True)
        if seed is None or depth_support(self.samples, seed, frame.depth, K) < self.minimum_support:
            return False
        pose = self._refine(frame, seed)
        if np.isfinite(pose).all():
            support = depth_support(self.samples, pose, frame.depth, K)
            if support >= max(0.65, self.minimum_support):
                angle = Rotation.from_matrix(seed[:3, :3].T @ pose[:3, :3]).magnitude()
                if angle < np.deg2rad(20) and np.linalg.norm(pose[:3, 3] - seed[:3, 3]) < 0.03:
                    self.anchor(frame, pose)
                    return True
        self.model.tracking_pose = self.seed.clone()
        return False

    def step(self, frame: Frame) -> tuple[np.ndarray | None, float, float]:
        started = time.perf_counter()
        K = self.wrapper.camera_intrinsics
        gray = _gray(frame)
        motion = None if self.reference is None else self.reference.predict(gray, frame.depth, K, frame.stamp)
        prediction = self.filter.predict_at(frame.stamp)
        prior = None if prediction is None else pose_matrix(prediction)
        seeds = [(motion, True), (prior, False)] if motion is not None else [(prior, False)]
        support = 0.0
        for seed, from_motion in seeds:
            pose = self._refine(frame, seed)
            if not np.isfinite(pose).all():
                continue
            silhouette, matched = depth_match(self.samples, pose, frame.depth, K)
            support = _support(silhouette, matched)
            if support < self.minimum_support:
                self.reason = f"low depth agreement ({support:.0%})"
                continue
            estimate = PoseEstimate(0, frame.stamp, matrix_to_pose(pose), support, "track")
            update = self.filter.add(estimate)
            if not update.accepted and from_motion and support >= max(0.6, self.minimum_support):
                # Strong RGB-D correspondences can corroborate a real jump that exceeds the motion prior.
                correction = Rotation.from_matrix(seed[:3, :3].T @ pose[:3, :3]).magnitude()
                if correction < np.deg2rad(20) and np.linalg.norm(pose[:3, 3] - seed[:3, 3]) < 0.03:
                    estimate.mode = "register"
                    update = self.filter.add(estimate)
            if not update.accepted:
                self.reason = "Kalman pose gate rejected a jump"
                continue
            self._remember(frame, pose, gray, matched)
            track_ms = (time.perf_counter() - started) * 1000
            pose = pose_matrix(update.delivered.pose_base)
            image = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
            draw_bounds(image, self.bounds, pose, K)
            draw_axes(image, pose, K, self.diameter * 0.40)
            return image, track_ms, support

        # FoundationPose advances its seed even when the returned pose is wrong.
        self.model.tracking_pose = self.seed.clone()
        if not self.reason:
            self.reason = "FoundationPose returned an invalid pose"
        self.rejected += 1
        return None, (time.perf_counter() - started) * 1000, support
