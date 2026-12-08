"""Synthetic L515 depth of an object on a table, ray cast, for the perception tests.

The noise follows the evaluation platform's simulated L515 (functional_grasping_eval_platform_20261129,
sim2sim/perception/l515.py: datasheet-based, no measured noise yet): 640 x 360 with a 43 deg vertical FoV, Gaussian
depth error of 0.5 % of the range, mixed ("flying") pixels at depth discontinuities, invalid pixels at grazing incidence
and random dropout, 0.25 mm depth quantization.
"""

from __future__ import annotations

import math

import numpy as np
import trimesh

WIDTH = 640
HEIGHT = 360
VERTICAL_FOV_DEG = 43.0
MIN_RANGE_M = 0.25
DEPTH_SIGMA_PER_M = 0.005
DEPTH_UNIT_M = 0.00025
EDGE_THRESHOLD_M = 0.01
EDGE_MIXED_PROBABILITY = 0.5
EDGE_INVALID_PROBABILITY = 0.3
DROPOUT_PROBABILITY = 0.01
GRAZING_COS_MIN = 0.12


def intrinsics() -> np.ndarray:
    fy = 0.5 * HEIGHT / math.tan(math.radians(VERTICAL_FOV_DEG) / 2.0)
    return np.array([[fy, 0.0, WIDTH / 2.0], [0.0, fy, HEIGHT / 2.0], [0.0, 0.0, 1.0]])


def look_at(position, target) -> np.ndarray:
    """Camera pose in the base frame (4, 4), OpenCV axes (x right, y down, z forward), base z up."""
    z = np.asarray(target, float) - np.asarray(position, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, position
    return T


def render(object_mesh: trimesh.Trimesh, T_base_camera: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free depth [m] and object mask of a base-frame object mesh standing on a table whose top is z = 0."""
    table = trimesh.creation.box(extents=(2.0, 2.0, 0.05))
    table.apply_translation((0.5, 0.0, -0.025))
    scene = trimesh.util.concatenate([object_mesh, table])
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    rays = np.stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(u.size)], axis=1)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    directions = rays @ T_base_camera[:3, :3].T
    origins = np.repeat(T_base_camera[:3, 3][None], len(directions), axis=0)
    locations, ray_index, triangle_index = scene.ray.intersects_location(origins, directions, multiple_hits=False)
    depth = np.zeros(u.size)
    depth[ray_index] = np.linalg.norm(locations - origins[ray_index], axis=1) * rays[ray_index, 2]
    mask = np.zeros(u.size, dtype=bool)
    mask[ray_index[triangle_index < len(object_mesh.faces)]] = True
    return depth.reshape(HEIGHT, WIDTH), mask.reshape(HEIGHT, WIDTH)


def corrupt(depth: np.ndarray, K: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The L515 noise model on a noise-free depth image (0 = invalid)."""
    valid = depth > MIN_RANGE_M
    gy, gx = np.gradient(depth)
    safe = np.maximum(depth, 1e-3)
    slope = np.sqrt((gx * K[0, 0] / safe) ** 2 + (gy * K[0, 0] / safe) ** 2)
    valid &= 1.0 / np.sqrt(1.0 + slope**2) > GRAZING_COS_MIN
    noisy = depth + rng.normal(0.0, 1.0, depth.shape) * DEPTH_SIGMA_PER_M * depth
    pad = np.pad(depth, 1, mode="edge")
    neighbours = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
    jump = np.abs(neighbours - depth[None]).max(0) > EDGE_THRESHOLD_M
    draw = rng.random(depth.shape)
    mixed = jump & (draw < EDGE_MIXED_PROBABILITY)
    near, far = neighbours.min(0), neighbours.max(0)
    noisy = np.where(mixed, near + rng.random(depth.shape) * (far - near), noisy)
    invalid_edge = jump & (draw >= EDGE_MIXED_PROBABILITY) & (draw < EDGE_MIXED_PROBABILITY + EDGE_INVALID_PROBABILITY)
    valid &= ~invalid_edge & (rng.random(depth.shape) > DROPOUT_PROBABILITY)
    noisy = np.round(noisy / DEPTH_UNIT_M) * DEPTH_UNIT_M
    return np.where(valid, noisy, 0.0)
