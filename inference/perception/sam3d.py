"""SAM3D Objects and optional FoundationPose registration over the lab's HTTP API."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import tempfile
from threading import Lock

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from ._http import encode_bytes, encode_rgb, post_json
from .services import RGBDView, Reconstruction

_PYTORCH3D_TO_OPENCV = np.diag([-1., -1., 1.])
_GLB_TO_LAYOUT = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
# The simplifier uses global native buffers and the registration server may keep state.
_SIMPLIFICATION_LOCK = Lock()
_REGISTRATION_LOCK = Lock()


def validate_transform(transform: np.ndarray, name: str) -> None:
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
    ):
        raise ValueError(f"{name} must be a rigid transform")


def sam3d_inputs(depth_m: np.ndarray, K: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return measured depth, its valid object mask and SAM3D's dense point map."""
    depth = np.asarray(depth_m, dtype="<f4").copy()
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError("Depth and mask must have the same HxW shape")
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("K must contain valid camera intrinsics")
    valid = np.isfinite(depth) & (depth > 0)
    depth[~valid] = 0
    trimmed = ((mask > 0) & valid).astype(np.uint8)
    if not trimmed.any():
        raise ValueError("Object mask has no valid depth measurements")
    # Fill gaps for global focal recovery. Keep the measured depth and mask for registration.
    filled = depth
    if not valid.all():
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled = depth[tuple(nearest)]
    v, u = np.indices(filled.shape, dtype=np.float32)
    x = (K[0, 2] - u) * filled / K[0, 0]
    y = (K[1, 2] - v) * filled / K[1, 1]
    return depth, trimmed, np.stack([x, y, filled], axis=-1).astype("<f4")


def decode_mesh(encoded: str, layout_scale: np.ndarray, target_faces: int = 0) -> trimesh.Trimesh:
    """Apply SAM3D's layout scale to the GLB mesh in its own Y-up frame."""
    scene = trimesh.load_scene(BytesIO(base64.b64decode(encoded, validate=True)), file_type="glb", process=False)
    mesh = scene.to_mesh()
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or mesh.area <= 0:
        raise ValueError("SAM3D returned an invalid or empty triangle mesh")
    scale = np.asarray(layout_scale, dtype=np.float64).reshape(-1)
    if scale.size not in (1, 3) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f"SAM3D returned invalid scale: {scale}")
    mesh.apply_scale(float(scale[0]) if scale.size == 1 else scale[[0, 2, 1]])
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("SAM3D returned nonfinite metric vertices")
    if target_faces > 0 and len(mesh.faces) > target_faces:
        try:
            with _SIMPLIFICATION_LOCK:
                simplified = mesh.simplify_quadric_decimation(face_count=target_faces)
        except ImportError as exc:
            raise RuntimeError("Mesh decimation requires fast-simplification") from exc
        if not len(simplified.faces):
            raise ValueError("SAM3D mesh decimation produced no faces")
        if mesh.visual.kind in ("texture", "vertex"):
            _, vertices = cKDTree(mesh.vertices).query(simplified.vertices)
            if mesh.visual.kind == "texture" and mesh.visual.uv is not None:
                simplified.visual = trimesh.visual.TextureVisuals(
                    uv=mesh.visual.uv[vertices], material=mesh.visual.material,
                )
            elif mesh.visual.kind == "vertex":
                simplified.visual = trimesh.visual.ColorVisuals(
                    simplified, vertex_colors=mesh.visual.vertex_colors[vertices],
                )
        mesh = simplified
    return mesh


def sam3d_camera_pose(metadata: dict) -> np.ndarray:
    """Map the metric GLB mesh to the OpenCV camera frame."""
    quat = np.asarray(metadata.get("quat"), dtype=np.float64).reshape(-1)
    translation = np.asarray(metadata.get("translation"), dtype=np.float64).reshape(-1)
    if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        raise ValueError("SAM3D quaternion must contain four finite WXYZ values with nonzero norm")
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("SAM3D translation must contain three finite values")
    # PyTorch3D uses row vectors. Transpose its WXYZ rotation before composing column-vector transforms.
    row_rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    pose = np.eye(4)
    pose[:3, :3] = _PYTORCH3D_TO_OPENCV @ row_rotation.T @ _GLB_TO_LAYOUT
    pose[:3, 3] = _PYTORCH3D_TO_OPENCV @ translation
    validate_transform(pose, "SAM3D object-to-camera pose")
    return pose


def request_foundationpose(
    glb: bytes, rgb_encoded: str, depth: np.ndarray, K: np.ndarray, mask: np.ndarray, *, url: str, timeout: float,
) -> np.ndarray:
    """Get an OpenCV camera-frame seed from the lab's FoundationPose service."""
    with _REGISTRATION_LOCK:
        result = post_json(url, {
            "mesh_file": encode_bytes(glb),
            "intrinsics": np.asarray(K).tolist(),
            "rgb_image": rgb_encoded,
            "depth": encode_bytes(np.asarray(depth, dtype="<f4").tobytes()),
            "mask": encode_bytes(np.asarray(mask, dtype=np.uint8).tobytes()),
        }, timeout)
    pose = np.asarray(result["pose"], dtype=np.float64).reshape(4, 4)
    validate_transform(pose, "FoundationPose object-to-camera pose")
    return pose


class SAM3DReconstructor:
    """Use the camera with the most valid masked depth pixels to seed multi-view alignment."""

    def __init__(
        self, url: str, output_directory: str | Path, *, timeout: float = 300,
        target_faces: int = 0, foundationpose_url: str | None = None,
    ):
        if not url.strip() or not np.isfinite(timeout) or timeout <= 0 or target_faces < 0:
            raise ValueError("SAM3D needs a URL, a positive timeout and a nonnegative face target")
        self.url = url
        self.output_directory = Path(output_directory)
        self.timeout = timeout
        self.target_faces = target_faces
        self.foundationpose_url = foundationpose_url

    def reconstruct(self, views: list[RGBDView]) -> Reconstruction:
        if not views:
            raise ValueError("SAM3D requires at least one RGB-D view")
        view = max(views, key=lambda v: np.count_nonzero((v.mask > 0) & (v.depth_m > 0) & np.isfinite(v.depth_m)))
        if view.rgb.shape[:2] != view.depth_m.shape:
            raise ValueError("RGB and depth must be aligned at the same resolution")
        validate_transform(view.T_base_camera, "T_base_camera")
        depth, mask, points = sam3d_inputs(view.depth_m, view.K, view.mask)
        rgb = encode_rgb(view.rgb)
        result = post_json(self.url, {
            "rgb_image": rgb,
            "mask": encode_bytes(mask.tobytes()),
            "point_map": encode_bytes(points.tobytes()),
        }, self.timeout)
        mesh = decode_mesh(result["glb"], result["scale"], self.target_faces)
        glb = mesh.export(file_type="glb")
        camera_pose = None
        if self.foundationpose_url:
            camera_pose = request_foundationpose(
                glb, rgb, depth, view.K, mask, url=self.foundationpose_url, timeout=self.timeout,
            )
        elif result.get("quat") is not None and result.get("translation") is not None:
            camera_pose = sam3d_camera_pose(result)
        pose_base = None
        if camera_pose is not None:
            transform = view.T_base_camera @ camera_pose
            pose_base = np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]

        self.output_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.output_directory, prefix="sam3d_", suffix=".glb", delete=False,
        ) as stream:
            path = Path(stream.name)
            try:
                stream.write(glb)
                stream.flush()
            except OSError:
                path.unlink(missing_ok=True)
                raise
        return Reconstruction(str(path.resolve()), None, pose_base)
