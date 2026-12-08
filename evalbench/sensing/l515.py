"""A simulated Intel RealSense L515 (RGB-D, depth aligned to colour) rendered by MuJoCo: the old platform's
sim2sim/perception/l515.py sensor model (11-10), rendered on a lane's render model (engine.Engine.render_model).

Datasheet-based (no measured noise, the user 11-10): colour 16:9 with 70 deg horizontal FoV (43 deg vertical), depth
aligned to colour, 30 fps, minimum range 0.25 m, depth accuracy ~5 mm at 1 m (95 % reflectivity). Modelled depth effects:
range-proportional Gaussian error, LiDAR mixed ("flying") pixels at depth discontinuities, invalid pixels below the
minimum range / at grazing incidence / random dropout, 0.25 mm depth unit. Colour: additive sensor noise. A per-episode
extrinsic calibration error makes the believed camera pose differ from the true one. 640 x 360: FoundationPose crops
and resizes the object to 160 x 160 anyway, and its registration builds an xyz map per hypothesis at the input
resolution (720p: ~7 GB peak per process).

The rendered groups are the render model's visible ones (0 the table and ground, 1 the robot's render meshes, 2 the
object's visual mesh; the collision hulls are group 3, hidden); the segmentation is the renderer's geom ids.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class L515Config:
    width: int = 640
    height: int = 360
    vertical_fov_deg: float = 43.0
    min_range_m: float = 0.25
    max_range_m: float = 9.0
    depth_sigma_per_m: float = 0.005      # ~5 mm at 1 m
    depth_unit_m: float = 0.00025
    edge_threshold_m: float = 0.01        # a depth jump that creates mixed pixels
    edge_mixed_probability: float = 0.5   # edge pixels with an interpolated (flying) depth; the rest at edges invalid
    edge_invalid_probability: float = 0.3
    dropout_probability: float = 0.01
    grazing_cos_min: float = 0.12
    color_sigma: float = 3.0              # 8-bit counts
    extrinsic_translation_sigma_m: float = 0.002
    extrinsic_rotation_sigma_deg: float = 0.3


def intrinsics(cfg: L515Config) -> np.ndarray:
    f = 0.5 * cfg.height / math.tan(math.radians(cfg.vertical_fov_deg) / 2)
    return np.array([[f, 0.0, cfg.width / 2.0], [0.0, f, cfg.height / 2.0], [0.0, 0.0, 1.0]])


def look_at_pose(position, target) -> np.ndarray:
    """4x4 camera-to-world, OpenCV convention (x right, y down, z forward)."""
    z = np.asarray(target, float) - np.asarray(position, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, position
    return pose


def orbit_pose(look_at, distance_m: float, elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """The camera-to-world pose of a camera at ``distance_m`` from ``look_at``, its position ``elevation_deg`` above the
    horizontal and ``azimuth_deg`` from +x toward +y, looking at the point."""
    e, a = math.radians(elevation_deg), math.radians(azimuth_deg)
    position = np.asarray(look_at, float) + distance_m * np.array([math.cos(e) * math.cos(a),
                                                                  math.cos(e) * math.sin(a), math.sin(e)])
    return look_at_pose(position, look_at)


def small_rotation(rng, sigma_rad) -> np.ndarray:
    v = rng.normal(0.0, sigma_rad, 3)
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


class L515:
    """One fixed camera (``camera_to_world``, the true pose): ``render`` -> (rgb uint8, depth m, segmentation) with the
    caller's renderer of the model (``cfg``'s size), ``corrupt`` -> the sensor's noisy (rgb, depth) with the caller's
    generator, ``extrinsic_error`` -> an episode's calibration error (believed camera_to_world = true @ error)."""

    def __init__(self, cfg: L515Config, camera_to_world: np.ndarray) -> None:
        self.cfg = cfg
        self.K = intrinsics(cfg)
        self.T_wc = np.asarray(camera_to_world, dtype=np.float64)
        forward = self.T_wc[:3, 2]
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._camera.lookat[:] = self.T_wc[:3, 3] + forward * 0.5
        self._camera.distance = 0.5
        self._camera.azimuth = math.degrees(math.atan2(forward[1], forward[0]))
        self._camera.elevation = math.degrees(math.asin(np.clip(forward[2], -1, 1)))

    def render(self, r: mujoco.Renderer, model, data, segmentation: bool):
        """The clean frame of the render model's current state; ``segmentation``: also the (H, W, 2) geom ids."""
        fovy = model.vis.global_.fovy
        model.vis.global_.fovy = self.cfg.vertical_fov_deg   # a free camera renders with the global FoV
        try:
            r.update_scene(data, camera=self._camera)
            rgb = r.render().copy()
            r.enable_depth_rendering()
            r.update_scene(data, camera=self._camera)
            depth = r.render().astype(np.float32)
            r.disable_depth_rendering()
            seg = None
            if segmentation:
                r.enable_segmentation_rendering()
                r.update_scene(data, camera=self._camera)
                seg = r.render().copy()
                r.disable_segmentation_rendering()
        finally:
            model.vis.global_.fovy = fovy
        return rgb, depth, seg

    def corrupt(self, rgb: np.ndarray, depth: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        d = depth.copy()
        valid = (d > cfg.min_range_m) & (d < cfg.max_range_m)
        # Grazing incidence from the depth gradient (surface normal vs viewing ray).
        fx = self.K[0, 0]
        gy, gx = np.gradient(d)
        slope = np.sqrt((gx * fx / np.maximum(d, 1e-3)) ** 2 + (gy * fx / np.maximum(d, 1e-3)) ** 2)
        cos_incidence = 1.0 / np.sqrt(1.0 + slope ** 2)
        valid &= cos_incidence > cfg.grazing_cos_min
        noisy = d + rng.normal(0.0, 1.0, d.shape).astype(np.float32) * (cfg.depth_sigma_per_m * d)
        # Mixed pixels: a large neighbour depth difference.
        pad = np.pad(d, 1, mode="edge")
        neighbours = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
        jump = np.abs(neighbours - d[None]).max(0) > cfg.edge_threshold_m
        u = rng.random(d.shape)
        mixed = jump & (u < cfg.edge_mixed_probability)
        far = neighbours.max(0)
        near = neighbours.min(0)
        noisy = np.where(mixed, near + rng.random(d.shape).astype(np.float32) * (far - near), noisy)
        invalid_edge = (jump & (u >= cfg.edge_mixed_probability)
                        & (u < cfg.edge_mixed_probability + cfg.edge_invalid_probability))
        valid &= ~invalid_edge & (rng.random(d.shape) > cfg.dropout_probability)
        noisy = np.round(noisy / cfg.depth_unit_m) * cfg.depth_unit_m
        noisy = np.where(valid, noisy, 0.0).astype(np.float32)
        color = np.clip(rgb.astype(np.float32) + rng.normal(0.0, cfg.color_sigma, rgb.shape), 0, 255).astype(np.uint8)
        return color, noisy

    def extrinsic_error(self, rng: np.random.Generator) -> np.ndarray:
        """An episode's calibration error E (believed camera_to_world = true @ E)."""
        error = np.eye(4)
        error[:3, :3] = small_rotation(rng, math.radians(self.cfg.extrinsic_rotation_sigma_deg))
        error[:3, 3] = rng.normal(0.0, self.cfg.extrinsic_translation_sigma_m, 3)
        return error


__all__ = ["L515", "L515Config", "intrinsics", "look_at_pose", "orbit_pose"]
