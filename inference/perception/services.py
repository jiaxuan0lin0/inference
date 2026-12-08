"""Interfaces of the lab's self-hosted object recognition and SAM 3D reconstruction services.

The lab connects its own services to these protocols; this package ships no client. The docstrings state everything the
rest of the pipeline relies on, so an adapter only has to meet them:

* Images: ``rgb`` (H, W, 3) uint8 in RGB channel order; ``depth_m`` (H, W) float [m], aligned to ``rgb`` pixel by pixel,
  0 where the camera has no reading; ``K`` (3, 3) the intrinsics [px] of the ``rgb`` image (pinhole, no distortion).
* Masks: (H, W) bool, True on the pixels where the object itself is visible (occluders such as the hand excluded),
  same size as the image they belong to.
* Camera frame: OpenCV's (x right, y down, z forward [m]) at the optical centre of the image.
* Base frame: the FR3 base frame; each camera's calibrated pose in it is ``T_base_camera``.
* Poses: (7,) position [m] + unit quaternion (x, y, z, w); a pose of frame A in frame B maps A's coordinates into B's
  (p_B = R p_A + t).

A trial has one or more L515 cameras. After recognition, the local SAM 3 segmenter (:mod:`.segmentation`) refines or
replaces the service's mask in every view, the reconstruction service builds a metric mesh from the views, and
:func:`.mesh_alignment.align_mesh` refines that mesh's pose (and a small scale correction) against the masked depth of
all views.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class RGBDView:
    """One camera's synchronized view of the object."""

    rgb: np.ndarray
    """Image (H, W, 3) uint8, RGB."""

    depth_m: np.ndarray
    """Depth [m] (H, W) float aligned to :attr:`rgb`, 0 where invalid."""

    K: np.ndarray
    """Intrinsics [px] of :attr:`rgb` (and the aligned depth), shape (3, 3)."""

    T_base_camera: np.ndarray
    """Camera pose in the base frame (4, 4), OpenCV camera axes [m]."""

    mask: np.ndarray
    """Object mask (H, W) bool, True on the object's visible pixels."""

    camera_id: int
    """The camera."""


@dataclass
class Detection:
    """One object the recognition service found in an image."""

    name: str
    """Object name (free text); the local SAM 3 segmenter takes it as its text prompt at re-registration."""

    box_xyxy: np.ndarray
    """Box (x_min, y_min, x_max, y_max) [px] in the image the service received, shape (4,), float."""

    score: float
    """Detection confidence in [0, 1]; ranks detections of the same object."""

    mask: np.ndarray | None
    """Visible-pixel mask (H, W) bool of the same image, or None when the service gives none (the local SAM 3
    segmenter then derives it from :attr:`box_xyxy`)."""


@dataclass
class Reconstruction:
    """The textured mesh the SAM 3D service built from the views."""

    mesh_path: str
    """Textured mesh file as the service returns it (GLB with an embedded texture, or OBJ whose MTL references its
    texture image). Vertices in metres: the service reconstructs from RGB-D, so the scale is metric up to a few percent;
    :func:`.mesh_alignment.align_mesh` corrects a residual scale error within its bounds (+-10 %) and reports it. The
    mesh's own frame is arbitrary (any origin and axes); the alignment output fixes the object frame."""

    texture_path: str | None
    """Texture image of :attr:`mesh_path`'s material when it is a separate file (the image an OBJ's MTL references),
    None when the texture is embedded (GLB) or the mesh is untextured. FoundationPose needs a textured mesh."""

    pose_base: np.ndarray | None
    """Pose (7,) of the mesh file's own frame in the base frame, or None when the service does not predict one. Used
    only as the alignment's initial guess (an extra hypothesis next to its own search); a wrong pose costs nothing but
    that hypothesis."""


class ObjectRecognizer(Protocol):
    """The recognition service: names and boxes of the objects in an image."""

    def recognize(self, rgb: np.ndarray) -> list[Detection]:
        """Detects the objects in one image.

        Args:
            rgb: Image (H, W, 3) uint8, RGB.

        Returns:
            Every detected object (empty when none), boxes and masks in ``rgb``'s pixels.
        """
        ...


class MeshReconstructor(Protocol):
    """The SAM 3D reconstruction service: a metric textured mesh of one object from one or more RGB-D views."""

    def reconstruct(self, views: list[RGBDView]) -> Reconstruction:
        """Reconstructs the masked object.

        The service may reconstruct from one view (the official SAM 3D Objects is single-image) or fuse all of them;
        the alignment afterwards always checks the mesh against every view's depth.

        Args:
            views: The trial's views (one or more), each with its mask and calibrated camera pose.

        Returns:
            The mesh in metres; its pose in the base frame when the service predicts one.
        """
        ...
