"""FoundationPose's tracking step with its image work in one GPU kernel per refinement.

One refinement compares two 160 x 160 images around the object: the mesh rendered at the current pose, and the camera
image cropped to the same window (color and object-centered points each). The network answers with the translation and
rotation between them. FoundationPose-TensorRT builds the two images from many small PyTorch operations, creates a new
rasterizer for every refinement and empties PyTorch's memory cache after every frame. Here :func:`network_inputs`
writes both images: a ray cast against the mesh replaces the rasterizer, and the depth filter runs only at the pixels
the crop reads. :func:`move_pose` applies the network's answer on the GPU, so a frame has one upload and one readback.

The images follow FoundationPose-TensorRT 60da93f with kornia 0.7.2 (tests/inference/test_refiner.py), including the
half-pixel shift of kornia's crop, which the network was trained with. Registration stays FoundationPose-TensorRT's.
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp
from foundationpose_tensorrt import FoundationPoseWrapper

SIZE = 160
"""The network's image size [pixels]."""
CROP_RATIO = 1.2
"""The crop window's width over the object's diameter."""
ROTATION_SCALE = 0.3490658503988659
"""The largest rotation of one refinement per axis [rad]."""


@wp.struct
class Model:
    mesh: wp.uint64
    faces: wp.array2d(dtype=wp.int32)
    normals: wp.array(dtype=wp.vec3)
    colors: wp.array(dtype=wp.vec3)
    """Vertex colors 0 .. 1, or none with a texture."""
    uv_faces: wp.array2d(dtype=wp.int32)
    uv: wp.array(dtype=wp.vec2)
    texture: wp.array2d(dtype=wp.vec3)
    diameter: wp.float32


@wp.struct
class Camera:
    fx: wp.float32
    fy: wp.float32
    cx: wp.float32
    cy: wp.float32
    width: wp.int32
    height: wp.int32


@wp.func
def texel(texture: wp.array2d(dtype=wp.vec3), row: wp.int32, column: wp.int32) -> wp.vec3:
    height, width = texture.shape[0], texture.shape[1]
    return texture[(row % height + height) % height, (column % width + width) % width]


@wp.func
def textured(texture: wp.array2d(dtype=wp.vec3), uv: wp.vec2) -> wp.vec3:
    """The texture at ``uv``: bilinear, repeating."""
    x = uv[0] * wp.float32(texture.shape[1]) - 0.5
    y = uv[1] * wp.float32(texture.shape[0]) - 0.5
    column, row = wp.int32(wp.floor(x)), wp.int32(wp.floor(y))
    a, b = x - wp.floor(x), y - wp.floor(y)
    return ((texel(texture, row, column) * (1.0 - a) + texel(texture, row, column + 1) * a) * (1.0 - b)
            + (texel(texture, row + 1, column) * (1.0 - a) + texel(texture, row + 1, column + 1) * a) * b)


@wp.func
def camera_color(color: wp.array3d(dtype=wp.uint8), row: wp.int32, column: wp.int32) -> wp.vec3:
    """A pixel's color 0 .. 1, black outside the image."""
    if row < 0 or column < 0 or row >= color.shape[0] or column >= color.shape[1]:
        return wp.vec3(0.0, 0.0, 0.0)
    return wp.vec3(wp.float32(color[row, column, 0]), wp.float32(color[row, column, 1]),
                   wp.float32(color[row, column, 2])) / 255.0


@wp.func
def filtered_depth(depth: wp.array2d(dtype=wp.float32), row: wp.int32, column: wp.int32) -> wp.float32:
    """The depth image's bilateral filter (radius 2) at one pixel."""
    top, bottom = wp.max(row - 2, 0), wp.min(row + 3, depth.shape[0])
    left, right = wp.max(column - 2, 0), wp.min(column + 3, depth.shape[1])
    total, count = wp.float32(0.0), wp.int32(0)
    for u in range(left, right):
        for v in range(top, bottom):
            z = depth[v, u]
            if z >= 0.1 and z < 100.0:
                total += z
                count += 1
    if count == 0:
        return 0.0
    mean = total / wp.float32(count)
    center = depth[row, column]
    weights, weighted = wp.float32(0.0), wp.float32(0.0)
    for u in range(left, right):
        for v in range(top, bottom):
            z = depth[v, u]
            if z >= 0.1 and z < 100.0 and wp.abs(z - mean) < 0.01:
                distance = wp.float32((u - column) * (u - column) + (v - row) * (v - row))
                weight = wp.exp(-distance / 8.0 - (center - z) * (center - z) / 2.0e10)
                weights += weight
                weighted += weight * z
    if weights > 0.0:
        return weighted / weights
    return 0.0


@wp.func
def object_point(point: wp.vec3, center: wp.vec3, radius: wp.float32) -> wp.vec3:
    """A camera-frame point relative to the object's center in units of its radius; 0 where there is none."""
    if point[2] < 0.1:
        return wp.vec3(0.0, 0.0, 0.0)
    p = (point - center) / radius
    return wp.vec3(wp.where(wp.abs(p[0]) >= 2.0, 0.0, p[0]), wp.where(wp.abs(p[1]) >= 2.0, 0.0, p[1]),
                   wp.where(wp.abs(p[2]) >= 2.0, 0.0, p[2]))


@wp.func
def write(image: wp.array4d(dtype=wp.float32), i: wp.int32, row: wp.int32, column: wp.int32, color: wp.vec3,
          point: wp.vec3):
    for c in range(3):
        image[i, row, column, c] = color[c]
        image[i, row, column, 3 + c] = point[c]


@wp.kernel(enable_backward=False)
def network_inputs(rotations: wp.array(dtype=wp.mat33), centers: wp.array(dtype=wp.vec3), model: Model, camera: Camera,
                   color: wp.array3d(dtype=wp.uint8), depth: wp.array2d(dtype=wp.float32),
                   rendered: wp.array4d(dtype=wp.float32), observed: wp.array4d(dtype=wp.float32)):
    """One pixel of the rendered and the observed image of the pose ``i``."""
    i, row, column = wp.tid()
    rotation, center = rotations[i], centers[i]
    radius = 0.5 * model.diameter
    # The square window around the projected center, on whole pixels.
    u0 = (camera.fx * center[0] + camera.cx * center[2]) / center[2]
    v0 = (camera.fy * center[1] + camera.cy * center[2]) / center[2]
    half = wp.max(camera.fx, camera.fy) * radius * 1.2 / center[2]
    left, right, top, bottom = wp.rint(u0 - half), wp.rint(u0 + half), wp.rint(v0 - half), wp.rint(v0 + half)
    step_u, step_v = (right - left) / 160.0, (bottom - top) / 160.0

    # The mesh under a directional light from the camera. The window's last pixel is the crop's pixel 159.
    u = left + (wp.float32(column) + 0.5) / 160.0 * 159.0 * step_u
    v = top + (wp.float32(row) + 0.5) / 160.0 * 159.0 * step_v
    ray = wp.normalize(wp.vec3((u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, 1.0))
    inverse = wp.transpose(rotation)
    hit = wp.mesh_query_ray(model.mesh, inverse @ (-center), inverse @ ray, 100.0)
    shaded, point = wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)
    if hit.result:
        a, b, c = model.faces[hit.face, 0], model.faces[hit.face, 1], model.faces[hit.face, 2]
        w = 1.0 - hit.u - hit.v
        surface = wp.vec3(0.0, 0.0, 0.0)
        if model.texture.shape[0] > 0:
            ua, ub, uc = model.uv_faces[hit.face, 0], model.uv_faces[hit.face, 1], model.uv_faces[hit.face, 2]
            surface = textured(model.texture, model.uv[ua] * hit.u + model.uv[ub] * hit.v + model.uv[uc] * w)
        else:
            surface = model.colors[a] * hit.u + model.colors[b] * hit.v + model.colors[c] * w
        light = (wp.clamp(-wp.normalize(rotation @ model.normals[a])[2], 0.0, 1.0) * hit.u
                 + wp.clamp(-wp.normalize(rotation @ model.normals[b])[2], 0.0, 1.0) * hit.v
                 + wp.clamp(-wp.normalize(rotation @ model.normals[c])[2], 0.0, 1.0) * w)
        shaded = surface * (0.8 + 0.5 * light)
        shaded = wp.vec3(wp.clamp(shaded[0], 0.0, 1.0), wp.clamp(shaded[1], 0.0, 1.0), wp.clamp(shaded[2], 0.0, 1.0))
        point = object_point(ray * hit.t, center, radius)
    write(rendered, i, row, column, shaded, point)

    # The camera image in the window: color bilinear, depth at the nearest pixel.
    width, height = wp.float32(camera.width), wp.float32(camera.height)
    x = (left + wp.float32(column) * step_u) * width / (width - 1.0) - 0.5
    y = (top + wp.float32(row) * step_v) * height / (height - 1.0) - 0.5
    x0, y0 = wp.int32(wp.floor(x)), wp.int32(wp.floor(y))
    s, t = x - wp.floor(x), y - wp.floor(y)
    seen = ((camera_color(color, y0, x0) * (1.0 - s) + camera_color(color, y0, x0 + 1) * s) * (1.0 - t)
            + (camera_color(color, y0 + 1, x0) * (1.0 - s) + camera_color(color, y0 + 1, x0 + 1) * s) * t)
    near_u, near_v = wp.int32(wp.rint(x)), wp.int32(wp.rint(y))
    measured = wp.vec3(0.0, 0.0, 0.0)
    if near_u >= 0 and near_v >= 0 and near_u < camera.width and near_v < camera.height:
        z = filtered_depth(depth, near_v, near_u)
        measured = object_point(wp.vec3((wp.float32(near_u) - camera.cx) * z / camera.fx,
                                        (wp.float32(near_v) - camera.cy) * z / camera.fy, z), center, radius)
    write(observed, i, row, column, seen, measured)


@wp.kernel(enable_backward=False)
def move_pose(translations: wp.array2d(dtype=wp.float32), turns: wp.array2d(dtype=wp.float32), radius: wp.float32,
              scale: wp.float32, rotations: wp.array(dtype=wp.mat33), centers: wp.array(dtype=wp.vec3)):
    """Apply the network's answer: the translation in object radii, the rotation vector before its tanh bound."""
    i = wp.tid()
    centers[i] = centers[i] + wp.vec3(translations[i, 0], translations[i, 1], translations[i, 2]) * radius
    r = wp.vec3(wp.tanh(turns[i, 0]), wp.tanh(turns[i, 1]), wp.tanh(turns[i, 2])) * scale
    angle = wp.sqrt(wp.max(wp.dot(r, r), 1.0e-4))
    k = wp.skew(r)
    turn = (wp.identity(n=3, dtype=wp.float32) + k * (wp.sin(angle) / angle)
            + (k @ k) * ((1.0 - wp.cos(angle)) / (angle * angle)))
    rotations[i] = wp.transpose(turn) @ rotations[i]


class TrackingRefiner:
    """The refinement of one tracked object: ``model`` its registered ``FoundationposeModel``, ``K`` the camera matrix,
    ``shape`` the image's (height, width)."""

    def __init__(self, model, K: np.ndarray, shape: tuple[int, int], network=None) -> None:
        device = "cuda:0"
        tensors = model.mesh_tensor
        self.network = model.refiner_engine.forward if network is None else network
        self.stream = wp.stream_from_torch(torch.cuda.current_stream())
        as_warp = lambda value, dtype: wp.from_torch(value.contiguous(), dtype=dtype)  # noqa: E731
        with wp.ScopedStream(self.stream):
            faces = tensors["faces"].int()
            # The rays read the mesh through its own bounding volumes, built here once.
            self.mesh = wp.Mesh(as_warp(tensors["pos"].float(), wp.vec3), as_warp(faces.reshape(-1), wp.int32))
            self.model = Model()
            self.model.mesh = self.mesh.id
            self.model.faces = as_warp(faces, wp.int32)
            self.model.normals = as_warp(tensors["vnormals"].float(), wp.vec3)
            self.model.diameter = float(model.diameter)
            if "tex" in tensors:
                self.model.texture = as_warp(tensors["tex"][0].float(), wp.vec3)
                self.model.uv = as_warp(tensors["uv"].float(), wp.vec2)
                self.model.uv_faces = as_warp(tensors["uv_idx"].int(), wp.int32)
            else:
                self.model.colors = as_warp(tensors["vertex_color"].float(), wp.vec3)
            camera = Camera()
            camera.fx, camera.fy, camera.cx, camera.cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            camera.height, camera.width = shape
        self.color_host = torch.empty((*shape, 3), dtype=torch.uint8, device="cpu", pin_memory=True)
        self.depth_host = torch.empty(shape, dtype=torch.float32, device="cpu", pin_memory=True)
        self.color, self.depth = (host.to(device) for host in (self.color_host, self.depth_host))
        self.pose_host = torch.empty((1, 12), dtype=torch.float32, device="cpu", pin_memory=True)
        self.rotation = torch.empty((1, 3, 3), dtype=torch.float32, device=device)
        self.center = torch.empty((1, 3), dtype=torch.float32, device=device)
        self.images = [torch.empty((1, SIZE, SIZE, 6), dtype=torch.float32, device=device) for _ in range(2)]
        self.answer = [torch.empty((1, 3), dtype=torch.float32, device=device) for _ in range(2)]
        rotation, center = wp.from_torch(self.rotation, dtype=wp.mat33), wp.from_torch(self.center, dtype=wp.vec3)
        self.draw = wp.launch(network_inputs, dim=(1, SIZE, SIZE), device=device, record_cmd=True, inputs=[
            rotation, center, self.model, camera, wp.from_torch(self.color), wp.from_torch(self.depth),
            *(wp.from_torch(image) for image in self.images)])
        self.move = wp.launch(move_pose, dim=1, device=device, record_cmd=True, inputs=[
            *(wp.from_torch(value) for value in self.answer), 0.5 * float(model.diameter), ROTATION_SCALE, rotation, center])

    @torch.inference_mode()
    def __call__(self, color: np.ndarray, depth: np.ndarray, pose: torch.Tensor, iterations: int) -> np.ndarray:
        """The (4, 4) camera pose of the centered mesh after ``iterations`` refinements of ``pose``."""
        self.color_host.numpy()[:] = color
        self.depth_host.numpy()[:] = depth
        self.color.copy_(self.color_host, non_blocking=True)
        self.depth.copy_(self.depth_host, non_blocking=True)
        pose = torch.as_tensor(pose, dtype=torch.float32).reshape(1, 4, 4)
        self.rotation.copy_(pose[:, :3, :3])
        self.center.copy_(pose[:, :3, 3])
        for _ in range(iterations):
            self.draw.launch(stream=self.stream)
            for target, value in zip(self.answer, self.network(*self.images)):
                target.copy_(value)
            self.move.launch(stream=self.stream)
        self.pose_host.copy_(torch.cat((self.rotation.reshape(1, 9), self.center), dim=1))
        result = np.eye(4, dtype=np.float32)
        result[:3, :3], result[:3, 3] = self.pose_host[0, :9].reshape(3, 3).numpy(), self.pose_host[0, 9:].numpy()
        return result


class Tracker(FoundationPoseWrapper):
    """``FoundationPoseWrapper`` with :class:`TrackingRefiner` as its tracking step."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.refiners: dict[str, TrackingRefiner] = {}

    def reset_scene(self, color: np.ndarray, depth: np.ndarray) -> None:
        super().reset_scene(color, depth)
        self.refiners = {}

    def step_scene(self, color: np.ndarray, depth: np.ndarray) -> dict[str, np.ndarray]:
        self._downsample(color, depth)
        poses = {}
        for name, model in self.est.items():
            if name not in self.refiners:
                self.refiners[name] = TrackingRefiner(model, model.K, self.depth.shape)
            centered = self.refiners[name](self.color, self.depth, model.tracking_pose, self.cfg.track_refine_iter)
            model.tracking_pose = torch.from_numpy(centered.copy()).cuda(non_blocking=True).reshape(1, 4, 4)
            pose = centered.copy()
            pose[:3, 3] -= pose[:3, :3] @ np.asarray(model.model_center, dtype=np.float32)
            poses[name] = pose
            self.poses[name] = torch.from_numpy(pose)
        return poses


__all__ = ["Tracker", "TrackingRefiner"]
