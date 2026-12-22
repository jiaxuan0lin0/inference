"""Estimate short-term rigid motion from depth-backed image tracks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def _fit_rigid(old: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    old_center = old.mean(axis=-2)
    new_center = new.mean(axis=-2)
    covariance = (old - old_center[..., None, :]).swapaxes(-1, -2) @ (new - new_center[..., None, :])
    u, _, vh = np.linalg.svd(covariance)
    v = vh.swapaxes(-1, -2)
    sign = np.linalg.det(v @ u.swapaxes(-1, -2))
    v[..., :, -1] *= sign[..., None]
    rotation = v @ u.swapaxes(-1, -2)
    translation = new_center - (rotation @ old_center[..., None])[..., 0]
    return rotation, translation


def rigid_motion(
    old: np.ndarray, new: np.ndarray, *, min_inliers: int = 6, min_fraction: float = 0.5,
) -> np.ndarray | None:
    """Fit a rigid transform robustly, including points on a single visible surface."""
    if len(old) < min_inliers:
        return None
    triplets = np.random.default_rng(0).integers(len(old), size=(64, 3))
    points = old[triplets]
    area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    triplets = triplets[area > 1e-5]
    if not len(triplets):
        return None
    rotations, translations = _fit_rigid(old[triplets], new[triplets])
    predicted = old @ rotations.swapaxes(-1, -2) + translations[:, None, :]
    inliers = np.linalg.norm(predicted - new, axis=-1) < 0.015
    best = inliers[np.argmax(inliers.sum(axis=1))]
    if best.sum() < max(min_inliers, min_fraction * len(old)):
        return None
    rotation, translation = _fit_rigid(old[best], new[best])
    if np.linalg.norm(translation) > 0.35 or np.trace(rotation) < 1.7:
        return None
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, translation
    return pose


def _backproject(points: np.ndarray, depth: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Points were tracked at half resolution. Sample depth in the original image.
    pixels = points.reshape(-1, 2) * 2
    u, v = np.rint(pixels).astype(np.intp).T
    height, width = depth.shape
    inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    z = depth[np.clip(v, 0, height - 1), np.clip(u, 0, width - 1)]
    valid = inside & np.isfinite(z) & (z >= 0.1)
    xyz = np.c_[(pixels[:, 0] - K[0, 2]) * z / K[0, 0], (pixels[:, 1] - K[1, 2]) * z / K[1, 1], z]
    return xyz, valid


@dataclass
class MotionReference:
    gray: np.ndarray
    points: np.ndarray
    xyz: np.ndarray
    pose: np.ndarray
    stamp: float

    @classmethod
    def capture(
        cls, gray: np.ndarray, depth: np.ndarray, support: np.ndarray, K: np.ndarray, pose: np.ndarray, stamp: float,
    ) -> MotionReference | None:
        mask = cv2.resize(support.astype(np.uint8), gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        x, y, width, height = cv2.boundingRect(mask)
        # The corners of the masked part need only the image around it (the detector reads 3 pixels to each side).
        left, top = max(0, x - 8), max(0, y - 8)
        region = np.s_[top:y + height + 8, left:x + width + 8]
        points = cv2.goodFeaturesToTrack(gray[region], maxCorners=80, qualityLevel=0.01, minDistance=4, mask=mask[region])
        if points is None:
            return None
        points += np.float32([left, top])
        xyz, valid = _backproject(points, depth, K)
        if np.count_nonzero(valid) < 6:
            return None
        return cls(gray, points[valid], xyz[valid], pose.copy(), stamp)

    def predict(
        self, gray: np.ndarray, depth: np.ndarray, K: np.ndarray, stamp: float, *, recovering: bool = False,
    ) -> np.ndarray | None:
        if not 0.0 < stamp - self.stamp <= (3.0 if recovering else 0.2):
            return None
        options = {"winSize": (21, 21), "maxLevel": 3}
        current, forward, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **options)
        if current is None:
            return None
        previous, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, current, None, **options)
        if previous is None:
            return None
        matches = (forward.ravel() != 0) & (backward.ravel() != 0)
        matches &= np.linalg.norm((previous - self.points).reshape(-1, 2), axis=1) < 1.5
        xyz, valid = _backproject(current, depth, K)
        valid &= matches
        transform = rigid_motion(
            self.xyz[valid], xyz[valid], min_inliers=8 if recovering else 6, min_fraction=0.65 if recovering else 0.5,
        )
        return None if transform is None else transform @ self.pose
