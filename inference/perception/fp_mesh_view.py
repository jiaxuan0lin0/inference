"""Compare a reconstructed mesh and the camera's measured points in the object frame."""

from __future__ import annotations

import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

PREVIEW_WIDTH = 464
AXES = (("X", (75, 90, 250)), ("Y", (100, 232, 100)), ("Z", (255, 150, 65)))


def _project(points: np.ndarray, pose: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    visible = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0.001)
    pixels = np.zeros((len(points), 2), dtype=np.int32)
    projected = (camera[visible] @ K[:2].T) / camera[visible, 2:3]
    pixels[visible] = np.clip(np.rint(projected), -100_000, 100_000).astype(np.int32)
    return pixels, visible


def draw_axes(image: np.ndarray, pose: np.ndarray, K: np.ndarray, length: float) -> None:
    """Draw the mesh origin and positive X, Y and Z directions in the given camera."""
    pixels, visible = _project(np.vstack([np.zeros(3), np.eye(3) * length]), pose, K)
    if not visible[0]:
        return
    origin = tuple(pixels[0])
    for index, (label, color) in enumerate(AXES, 1):
        if visible[index]:
            endpoint = tuple(pixels[index])
            cv2.arrowedLine(image, origin, endpoint, color, 2, cv2.LINE_AA, tipLength=0.13)
            cv2.putText(image, label, (endpoint[0] + 4, endpoint[1] - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, color, 1, cv2.LINE_AA)
    cv2.circle(image, origin, 3, (240, 240, 240), -1, cv2.LINE_AA)


def draw_bounds(image: np.ndarray, bounds: np.ndarray, pose: np.ndarray, K: np.ndarray) -> None:
    corners = np.array([[bounds[i, 0], bounds[j, 1], bounds[k, 2]]
                        for i in range(2) for j in range(2) for k in range(2)])
    pixels, visible = _project(corners, pose, K)
    for index in range(8):
        for axis in (1, 2, 4):
            if index & axis == 0 and visible[index] and visible[index | axis]:
                cv2.line(image, tuple(pixels[index]), tuple(pixels[index | axis]), (190, 215, 192), 1, cv2.LINE_AA)


def object_cloud(
    rgb: np.ndarray, depth_m: np.ndarray, K: np.ndarray, pose: np.ndarray, bounds: np.ndarray, margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project measured L515 depth and keep points near the mesh bounds."""
    stride = 3
    depth = depth_m[::stride, ::stride]
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    camera = np.column_stack(((stride * u - K[0, 2]) * z / K[0, 0],
                              (stride * v - K[1, 2]) * z / K[1, 1], z))
    points = (camera - pose[:3, 3]) @ pose[:3, :3]
    keep = ((points >= bounds[0] - margin) & (points <= bounds[1] + margin)).all(axis=1)
    return points[keep], rgb[stride * v[keep], stride * u[keep], ::-1].copy()


def render_cloud(
    points: np.ndarray, colors: np.ndarray, size: int, pose: np.ndarray, K: np.ndarray,
) -> np.ndarray:
    """Depth-test the colored points, using small splats to keep the samples visible."""
    resolution = (size + 1) // 2
    image = np.full((resolution, resolution, 3), (36, 40, 44), dtype=np.uint8)
    intrinsics = np.asarray(K, dtype=np.float64).copy()
    intrinsics[:2] *= resolution / size
    pixels, visible = _project(points, pose, intrinsics)
    visible &= ((pixels >= 0) & (pixels < resolution)).all(axis=1)
    pixels = pixels[visible]
    depth = points[visible] @ pose[2, :3] + pose[2, 3]
    cells = pixels[:, 1] * resolution + pixels[:, 0]
    near_to_far = np.argsort(depth)
    _, first = np.unique(cells[near_to_far], return_index=True)
    nearest = near_to_far[first]
    image[pixels[nearest, 1], pixels[nearest, 0]] = colors[visible][nearest]
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)


class MeshPreview:
    """Share an orbit and scale between the SAM3D mesh and the measured RGB-D crop."""

    def __init__(self):
        self.session = None
        self.follow = True
        self.drag = None
        self.rotation = np.eye(3)
        self.rendered_rotation = None
        self.preview = None
        self.context = None
        self.next_frame = 0.0
        self.failure = None
        self.cloud = None
        self.cloud_image = None
        self.cloud_dirty = False
        self.cloud_at = 0.0

    def set_session(self, session) -> None:
        if self.session is session:
            return
        self.session = session
        self.follow = True
        self.drag = None
        self.preview = self.rendered_rotation = self.failure = None
        self.cloud = self.cloud_image = None
        self.cloud_dirty = False
        self.cloud_at = 0.0
        self.next_frame = 0.0

    def observe(self, frame, K: np.ndarray, pose: np.ndarray) -> None:
        """Use an accepted pose and its corresponding RGB-D frame together."""
        if self.session is None:
            return
        now = time.monotonic()
        if now < self.cloud_at:
            return
        cloud = object_cloud(
            frame.color, frame.depth, K, pose, self.session.bounds, max(0.015, self.session.diameter * 0.10),
        )
        if len(cloud[0]) and (self.cloud is None or not len(self.cloud[0])):
            print(f"L515 point cloud preview: {len(cloud[0]):,} measured points in the object crop", flush=True)
        self.cloud = cloud
        self.cloud_dirty = True
        self.cloud_at = now + 0.1

    def mouse(self, event: int, x: int, y: int) -> None:
        if self.session is None:
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            self.follow = True
            self.drag = None
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.follow = False
            self.drag = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            old_x, old_y = self.drag
            orbit = Rotation.from_rotvec([(y - old_y) * 0.01, (x - old_x) * 0.01, 0]).as_matrix()
            self.rotation = orbit @ self.rotation
            self.drag = (x, y)

    def _camera(self, size: int, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        diameter = self.session.diameter
        distance = max(0.18, 2.1 * diameter)
        focal = 0.90 * size * distance / diameter
        K = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
        centered = np.eye(4)
        centered[:3, :3] = rotation
        centered[2, 3] = distance
        # FoundationPose rasterizes a centered copy. The points and axes use the original mesh frame.
        original = centered.copy()
        original[:3, 3] -= rotation @ self.session.model.model_center
        return K, centered, original

    def _render(self, size: int, K: np.ndarray, centered: np.ndarray, original: np.ndarray) -> np.ndarray:
        import nvdiffrast.torch as dr
        import torch
        from foundationpose_tensorrt.postprocessor import nvdiffrast_render

        model = self.session.model
        if self.context is None:
            self.context = dr.RasterizeCudaContext()
        with torch.inference_mode():
            rgb, depth, _ = nvdiffrast_render(
                K=K, H=size, W=size, glctx=self.context, mesh_tensors=model.mesh_tensor,
                ob_in_cams=model.mesh_tensor["pos"].new_tensor(centered[None]),
                use_light=True, extra={},
            )
            image = (rgb[0].flip(-1) * 255).to(torch.uint8).cpu().numpy()
            image[depth[0].cpu().numpy() <= 0] = (36, 40, 44)
        draw_axes(image, original, K, self.session.diameter * 0.40)
        return image

    def panes(self, height: int, *, tracking: bool, busy: bool) -> np.ndarray:
        mesh_pane = np.full((height, PREVIEW_WIDTH, 3), (31, 35, 39), dtype=np.uint8)
        cv2.line(mesh_pane, (0, 0), (0, height), (57, 64, 68), 1)
        cloud_pane = mesh_pane.copy()
        self._label(mesh_pane, self.session.mesh_label if self.session else "SAM3D mesh", 30, 0.63)
        self._label(cloud_pane, "L515 point cloud", 30, 0.63)
        if self.session is None:
            self._label(mesh_pane, "Waiting for a mesh", max(54, height // 2))
            self._label(cloud_pane, "Waiting for a tracked object", max(54, height // 2))
            return np.hstack((mesh_pane, cloud_pane))

        estimate = self.session.filter.latest()
        if self.follow and tracking and not busy and estimate is not None:
            self.rotation = Rotation.from_quat(estimate.pose_base[3:]).as_matrix()
        size = min(PREVIEW_WIDTH - 34, height - 86)
        now = time.monotonic()
        if size >= 32 and not busy and now >= self.next_frame:
            changed = self.rendered_rotation is None or np.linalg.norm(self.rotation - self.rendered_rotation) > 0.025
            mesh_dirty = self.preview is None or self.preview.shape[0] != size or changed
            cloud_dirty = self.cloud_dirty or changed or self.cloud_image is None or self.cloud_image.shape[0] != size
            if mesh_dirty or cloud_dirty:
                # Match the mesh's cached orientation if only a new depth frame arrived.
                rotation = self.rotation if mesh_dirty else self.rendered_rotation
                K, centered, original = self._camera(size, rotation)
                if mesh_dirty and self.failure is None:
                    try:
                        self.preview = self._render(size, K, centered, original)
                    except (RuntimeError, ValueError, ImportError, cv2.error) as exc:
                        self.failure = str(exc)
                        print(f"Mesh preview unavailable: {exc}", flush=True)
                if cloud_dirty and self.cloud is not None:
                    self.cloud_image = render_cloud(*self.cloud, size, original, K)
                    draw_axes(self.cloud_image, original, K, self.session.diameter * 0.40)
                    self.cloud_dirty = False
                self.rendered_rotation = rotation.copy()
                self.next_frame = now + 0.1
        for pane, rendered in ((mesh_pane, self.preview), (cloud_pane, self.cloud_image)):
            if rendered is not None and size > 0:
                if rendered.shape[0] != size:
                    rendered = cv2.resize(rendered, (size, size), interpolation=cv2.INTER_AREA)
                x, y = (PREVIEW_WIDTH - size) // 2, (height - size) // 2
                pane[y:y + size, x:x + size] = rendered
        if self.failure:
            self._label(mesh_pane, "Mesh preview unavailable. See terminal log.", max(54, height // 2))
        if self.cloud is None:
            self._label(cloud_pane, "Waiting for measured object depth", max(54, height // 2))
        else:
            label = "Live object crop" if tracking else "Last tracked depth"
            self._label(cloud_pane, f"{label}  |  {len(self.cloud[0]):,} measured points", height - 16)
        self._label(mesh_pane, "Drag either pane: orbit  |  Right-click: follow pose", height - 16)
        return np.hstack((mesh_pane, cloud_pane))

    @staticmethod
    def _label(image: np.ndarray, label: str, y: int, scale: float = 0.45) -> None:
        cv2.putText(image, label, (17, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (220, 230, 232), 1, cv2.LINE_AA)
