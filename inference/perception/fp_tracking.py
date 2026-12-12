"""Validate, filter and display single-camera FoundationPose measurements.

Occlusion: the depth check compares the mesh at a pose with the measured depth on a coarse grid. A cell with a measured
surface in front of the mesh, or with the robot in front of it (:class:`RobotView`), is hidden: it says nothing about
the pose and is left out. A cell that sees through the mesh to something behind it contradicts the pose. A pose with
less than ``MIN_VISIBLE_FRACTION`` of its cells visible cannot be verified: it is not delivered, and it does not count
towards a lost track. With the robot's view of a frame, the pixels that show the robot are blanked in the depth the
refiner reads, and a frame whose poses near the last trusted one are all contradicted is retried with that pose moved
along with the hand (the object held in the grasp).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .fp_live import Frame, matrix_to_pose
from .fp_mesh_view import draw_axes, draw_bounds
from .fp_motion import MotionReference
from .pose_fusion import CameraNoise, PoseEstimate, PoseFusion, PoseFusionConfig
from .robot_view import RobotView

STRIDE = 4
"""The depth check's grid cell [pixels]."""
DEPTH_TOLERANCE_M = 0.035
MIN_VISIBLE_FRACTION = 0.25
"""A pose is verified on at least this fraction of the mesh silhouette's cells."""
ROBOT_MARGIN_CELLS = 2
"""The robot is widened by this many cells: the camera calibration, the joint stamps and the point spacing."""
ROBOT_DEPTH_BAND_M = (-0.015, 0.02)
"""A pixel shows the robot when its depth is within this band of the robot's surface (nearer, farther)."""
HAND_MOTION_MIN = (0.003, np.deg2rad(1.0))
"""The hand's motion [m, rad] since the last trusted pose from which the pose moved with the hand is tried."""


def pose_matrix(pose: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def nearest_depth(points: np.ndarray, K: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The nearest depth of camera-frame points in each cell of a ``shape`` grid of ``STRIDE`` pixels (inf: none)."""
    points = points[points[:, 2] > 0.1]
    z = points[:, 2]
    u, v = np.rint((points @ K[:2].T) / z[:, None] / STRIDE).astype(np.intp).T
    height, width = shape
    inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    nearest = np.full(height * width, np.inf)
    np.minimum.at(nearest, v[inside] * width + u[inside], z[inside])
    return nearest.reshape(shape)


def robot_depth(view: RobotView, K: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """The robot's nearest depth per grid cell of the image ``depth``, widened by ``ROBOT_MARGIN_CELLS`` (inf: none)."""
    nearest = nearest_depth(view.points, K, depth[::STRIDE, ::STRIDE].shape)
    size = 2 * ROBOT_MARGIN_CELLS + 1
    return cv2.erode(nearest, np.ones((size, size), dtype=np.uint8))


def depth_without_robot(depth: np.ndarray, robot: np.ndarray) -> np.ndarray:
    """``depth`` with the pixels that show the robot set to zero (FoundationPose's missing depth)."""
    present = np.isfinite(robot)
    rows, columns = np.flatnonzero(present.any(axis=1)), np.flatnonzero(present.any(axis=0))
    if not len(rows):
        return depth
    # Only the image region the robot is in is compared, at full resolution.
    cells = np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    pixels = np.s_[rows[0] * STRIDE:(rows[-1] + 1) * STRIDE, columns[0] * STRIDE:(columns[-1] + 1) * STRIDE]
    region = depth[pixels]
    surface = cv2.resize(robot[cells].astype(np.float32), None, fx=STRIDE, fy=STRIDE, interpolation=cv2.INTER_NEAREST)
    shows_robot = cv2.inRange(region - surface[:region.shape[0], :region.shape[1]], *ROBOT_DEPTH_BAND_M)
    blanked = depth.copy()
    blanked[pixels][shows_robot > 0] = 0
    return blanked


@dataclass(frozen=True)
class DepthMatch:
    """The mesh at a pose against the measured depth, per grid cell."""

    silhouette: np.ndarray
    """The cells the mesh projects to."""
    hidden: np.ndarray
    """Silhouette cells behind a nearer measured surface or behind the robot."""
    matched: np.ndarray
    """Visible silhouette cells whose measured depth agrees with the mesh."""

    @property
    def visible_fraction(self) -> float:
        cells = np.count_nonzero(self.silhouette)
        return 1.0 - np.count_nonzero(self.hidden) / cells if cells else 0.0

    @property
    def verifiable(self) -> bool:
        cells = np.count_nonzero(self.silhouette)
        return cells - np.count_nonzero(self.hidden) >= max(12, MIN_VISIBLE_FRACTION * cells)

    @property
    def support(self) -> float:
        """Fraction of the visible silhouette supported by the measured depth (0: too little of it is visible)."""
        if not self.verifiable:
            return 0.0
        return float(np.count_nonzero(self.matched) / np.count_nonzero(self.silhouette & ~self.hidden))


def depth_match(
    samples: np.ndarray, pose: np.ndarray, depth: np.ndarray, K: np.ndarray, robot: np.ndarray | None = None,
) -> DepthMatch:
    """Project the near mesh surface to a coarse grid and test it against RGB-D.

    Args:
        samples: (N, 3) points on the mesh surface, in the mesh frame.
        pose: (4, 4) mesh pose in the camera frame.
        depth: The measured depth image [m], zero where missing.
        K: The camera intrinsics.
        robot: :func:`robot_depth` of the frame, when the robot's joints at its capture time are known.
    """
    observed = depth[::STRIDE, ::STRIDE]
    # A coarse z-buffer keeps the nearest surface, even for a hollow mug or its handle.
    model_depth = nearest_depth(samples @ pose[:3, :3].T + pose[:3, 3], K, observed.shape)
    silhouette = np.isfinite(model_depth)
    measured = observed > 0
    hidden = measured & (observed < model_depth - DEPTH_TOLERANCE_M)
    if robot is not None:
        hidden |= robot <= model_depth
    hidden &= silhouette
    matched = silhouette & ~hidden & measured & (np.abs(model_depth - observed) <= DEPTH_TOLERANCE_M)
    return DepthMatch(silhouette, hidden, matched)


def depth_support(
    samples: np.ndarray, pose: np.ndarray, depth: np.ndarray, K: np.ndarray, robot: np.ndarray | None = None,
) -> float:
    """Fraction of the projected mesh silhouette's visible part supported by the measured depth."""
    return depth_match(samples, pose, depth, K, robot).support


def _gray(frame: Frame) -> np.ndarray:
    height, width = frame.depth.shape
    gray = cv2.cvtColor(frame.color, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (width // 2, height // 2), interpolation=cv2.INTER_AREA)


class TrackingSession:
    """Owns the native tracker, its last trusted seed, and the displayed Kalman pose."""

    def __init__(self, wrapper, mesh: trimesh.Trimesh, mesh_label: str = "Object mesh",
                 robot: Callable[[float], RobotView | None] | None = None):
        """
        Args:
            wrapper: The FoundationPose wrapper with the registered mesh.
            mesh: The object mesh.
            mesh_label: The mesh's name in the viewer.
            robot: The robot's view at a capture time (``RobotObserver``); None where no robot is in the scene.
        """
        self.wrapper = wrapper
        self.robot = robot
        self.hand_anchor: tuple[np.ndarray, np.ndarray] | None = None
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
        view, robot, _ = self._scene(frame)
        match = depth_match(self.samples, pose, frame.depth, self.wrapper.camera_intrinsics, robot)
        support = match.support
        if support < 0.18:
            raise ValueError(f"Registration agrees with only {support:.0%} of the mesh depth")
        self.minimum_support = max(0.18, 0.50 * support)
        self.filter.reset()
        self.filter.add(PoseEstimate(0, frame.stamp, matrix_to_pose(pose), support, "register"))
        self.reference = None
        self._remember(frame, pose, _gray(frame), match.matched, view)
        print(f"Registration depth agreement {support:.0%}; tracking threshold {self.minimum_support:.0%}", flush=True)

    def _scene(self, frame: Frame) -> tuple[RobotView | None, np.ndarray | None, np.ndarray]:
        """The robot's view of the frame, its depth per grid cell, and the frame's depth for the refiner."""
        view = None if self.robot is None else self.robot(frame.stamp)
        if view is None:
            return None, None, frame.depth
        robot = robot_depth(view, self.wrapper.camera_intrinsics, frame.depth)
        return view, robot, depth_without_robot(frame.depth, robot)

    def _remember(
        self, frame: Frame, pose: np.ndarray, gray: np.ndarray, matched: np.ndarray, view: RobotView | None,
    ) -> None:
        self.seed = self.model.tracking_pose.clone()
        self.hand_anchor = None if view is None else (view.hand, pose.copy())
        reference = MotionReference.capture(
            gray, frame.depth, matched, self.wrapper.camera_intrinsics, pose, frame.stamp,
        )
        if reference is not None:
            self.reference = reference
        center = pose[:3, 3] + pose[:3, :3] @ self.model.model_center
        self.center_depth_offset = float(center[2] - np.median(frame.depth[::STRIDE, ::STRIDE][matched]))
        self.rejected = 0
        self.reason = ""

    def _refine(self, frame: Frame, depth: np.ndarray, origin_pose: np.ndarray | None) -> np.ndarray:
        if origin_pose is not None:
            centered = origin_pose.copy()
            # FoundationPose seeds on the centered mesh, while the filter uses the original mesh.
            centered[:3, 3] += centered[:3, :3] @ self.model.model_center
            self.model.tracking_pose = self.seed.new_tensor(centered)
        return self.wrapper.step_scene(frame.color, depth)["target"]

    def _moved_with_hand(self, view: RobotView | None) -> np.ndarray | None:
        """The last trusted pose moved along with the hand since then: the object's pose if the grasp holds it."""
        if view is None or self.hand_anchor is None:
            return None
        hand, pose = self.hand_anchor
        motion = view.hand @ np.linalg.inv(hand)
        moved = motion @ pose
        if (np.linalg.norm(moved[:3, 3] - pose[:3, 3]) < HAND_MOTION_MIN[0]
                and Rotation.from_matrix(motion[:3, :3]).magnitude() < HAND_MOTION_MIN[1]):
            return None
        return moved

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
        _, robot, depth = self._scene(frame)
        pose = self._refine(frame, depth, None)
        if np.isfinite(pose).all():
            match = depth_match(self.samples, pose, frame.depth, self.wrapper.camera_intrinsics, robot)
            observed_mask = mask[::STRIDE, ::STRIDE]
            union = np.count_nonzero(observed_mask | match.silhouette)
            overlap = np.count_nonzero(observed_mask & match.silhouette) / max(1, union)
            if match.support >= max(0.55, self.minimum_support) and overlap >= 0.50:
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
        _, robot, depth = self._scene(frame)
        if seed is None or depth_support(self.samples, seed, frame.depth, K, robot) < self.minimum_support:
            return False
        pose = self._refine(frame, depth, seed)
        if np.isfinite(pose).all():
            support = depth_support(self.samples, pose, frame.depth, K, robot)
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
        view, robot, depth = self._scene(frame)
        motion = None if self.reference is None else self.reference.predict(gray, frame.depth, K, frame.stamp)
        prediction = self.filter.predict_at(frame.stamp)
        prior = None if prediction is None else pose_matrix(prediction)
        seeds = [(motion, True), (prior, False)] if motion is not None else [(prior, False)]
        moved = self._moved_with_hand(view)
        support = 0.0
        self.reason = ""
        unverifiable = False
        contradicted = True
        while seeds:
            seed, from_motion = seeds.pop(0)
            pose = self._refine(frame, depth, seed)
            if np.isfinite(pose).all():
                match = depth_match(self.samples, pose, frame.depth, K, robot)
                support = match.support
                if not match.verifiable:
                    unverifiable = True
                    self.reason = f"occluded ({match.visible_fraction:.0%} of the object visible)"
                elif support < self.minimum_support:
                    self.reason = f"low depth agreement ({support:.0%})"
                else:
                    contradicted = False
                    estimate = PoseEstimate(0, frame.stamp, matrix_to_pose(pose), support, "track")
                    update = self.filter.add(estimate)
                    if not update.accepted and from_motion and support >= max(0.6, self.minimum_support):
                        # Strong RGB-D correspondences can corroborate a real jump that exceeds the motion prior.
                        correction = Rotation.from_matrix(seed[:3, :3].T @ pose[:3, :3]).magnitude()
                        if correction < np.deg2rad(20) and np.linalg.norm(pose[:3, 3] - seed[:3, 3]) < 0.03:
                            estimate.mode = "register"
                            update = self.filter.add(estimate)
                    if update.accepted:
                        self._remember(frame, pose, gray, match.matched, view)
                        track_ms = (time.perf_counter() - started) * 1000
                        pose = pose_matrix(update.delivered.pose_base)
                        image = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
                        draw_bounds(image, self.bounds, pose, K)
                        draw_axes(image, pose, K, self.diameter * 0.40)
                        return image, track_ms, support
                    self.reason = "Kalman pose gate rejected a jump"
            if not seeds and moved is not None and contradicted and not unverifiable:
                # The depth contradicts every pose near the last trusted one, and none of them was hidden: the object
                # left that place. Try it moved with the hand.
                seeds.append((moved, False))
                moved = None

        # FoundationPose advances its seed even when the returned pose is wrong.
        self.model.tracking_pose = self.seed.clone()
        if not self.reason:
            self.reason = "FoundationPose returned an invalid pose"
        # A hidden object is not a lost one: the track waits for it to show again.
        self.rejected += not unverifiable
        return None, (time.perf_counter() - started) * 1000, support
