"""The reconstructed object's metric mesh and its pose in the FR3 base frame, from the cameras' masked depth.

The SAM 3D service (:mod:`.services`) builds a metric textured mesh from the RGB-D views (possibly from one of
them); its scale can be off by a few percent and its frame is arbitrary. :func:`align_mesh` refines the mesh's pose and
a small scale correction against the masked depth of all views (one or more L515s) and writes the mesh in the object
frame. With one camera the refinement sees only the side the reconstruction saw: the pose is still constrained, the
scale check is weaker (the unseen far side can grow or shrink with little evidence against it).

Object frame (shared with the grasp-target and runtime modules): the origin is the centre of the output mesh's
axis-aligned bounding box, the axes are the reconstruction's own axes (the mesh file's frame as trimesh loads it, glTF
node transforms applied), units metres after the scale correction; no further canonicalisation. The output mesh's
vertices are in this frame (``scale * (v - c)`` for an input vertex ``v`` and the input's bounding-box centre ``c``) and
:attr:`AlignedMesh.pose_base` maps it into the FR3 base frame (p_base = R p_object + t). FoundationPose (the original
and Isaac ROS) centres a mesh on its bounding box internally, so with this mesh its returned pose is this frame's.

Method:

1. Observed points: each view's mask is eroded, pixels next to a depth discontinuity (the L515's mixed "flying" pixels)
   are dropped and the rest is back-projected into the base frame; the views are merged on a voxel grid and isolated
   points removed. The support plane (the table) is fitted around the masks and masked points on it are removed (a
   mask leaking onto the table would otherwise inflate the scale).
2. Hypotheses: the service's pose when given, plus a uniform set of orientations (super-Fibonacci), each placed so the
   part of the mesh facing the cameras sits on the observed points; the scale starts at 1.
3. Refinement: point-to-plane ICP over rotation, translation and the scale (about the object centre, clipped to
   :attr:`AlignmentConfig.scale_bounds`) with Geman-McClure weights of an annealed width (mask errors, table pixels and
   noise are down-weighted, not fitted). Every hypothesis gets a short refinement, the best few a long one.
4. Score: fitness = (fraction of the observed points within :attr:`AlignmentConfig.inlier_distance_m` of the surface) x
   (1 - fraction of the surface samples the cameras see through: measured depth behind the surface by more than
   :attr:`AlignmentConfig.free_space_margin_m`). The first factor penalizes observed points off the mesh (too small,
   wrong pose), the second a mesh that sticks out where a camera sees free space (wrong orientation, too large). The
   best hypothesis is returned with its fitness and inlier RMSE; it is accepted when the fitness reaches
   :attr:`AlignmentConfig.min_fitness` and the scale stays inside its bounds (a scale on a bound means the
   reconstruction's size is off by more than the bounds allow).

Accuracy on synthetic L515 depth (tests/inference/test_mesh_alignment.py, four dataset objects, mask errors): rotation
<= 0.5 deg, translation <= 1.9 mm; the scale comes out low under the datasheet depth noise (closest-point fits of noisy
points near edges): -0.0 to -1.1 % with two cameras, -0.2 to -2.6 % with one, noise-free -0.1 to -0.2 %.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import binary_dilation, binary_erosion, maximum_filter, minimum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .services import RGBDView


@dataclass
class AlignedMesh:
    """The written object mesh and its pose."""

    mesh_path: str
    """OBJ file in the object frame [m] (its MTL and texture next to it)."""

    texture_path: str | None
    """Texture image the OBJ's material references, None for an untextured mesh."""

    scale: float
    """Scale correction applied to the reconstruction's metric mesh."""

    pose_base: np.ndarray
    """Pose (7,) of the object frame in the FR3 base frame: position [m] + quaternion (x, y, z, w)."""

    fitness: float
    """Fraction of the observed points on the surface x (1 - fraction of the surface the cameras see through)."""

    inlier_rmse_m: float
    """RMS distance [m] of the inlier observed points to the surface."""

    accepted: bool
    """Whether the fitness reaches the threshold and the scale stays inside its bounds."""


@dataclass(frozen=True)
class AlignmentConfig:
    """Parameters of :func:`align_mesh`."""

    mask_erosion_px: int = 1
    """Mask erosion [px]: drops mask boundary errors and the silhouette's mixed pixels."""

    edge_threshold_m: float = 0.03
    """A pixel whose 3 x 3 neighbourhood spans more depth than this [m] is a discontinuity (flying) pixel; above the
    L515's noise span (a 3 x 3 range of ~3 sigma, 1 cm at 0.65 m), so oblique faces are kept."""

    support_ring_px: int = 25
    """Width [px] of the ring around each mask where the support surface (table) is fitted."""

    support_inlier_m: float = 0.005
    """Distance [m] of a support-plane inlier."""

    support_min_inliers: float = 0.5
    """Fraction of the ring's points the plane must explain to count as the support."""

    support_margin_m: float = 0.006
    """Masked points closer [m] to the support plane (or below it) are removed: the table leaking into a mask."""

    voxel_m: float = 0.003
    """Voxel edge [m] for merging the views (equalizes their densities)."""

    neighbour_radius_m: float = 0.01
    """Radius [m] of the isolated-point test."""

    min_neighbours: int = 8
    """A point with fewer other points within :attr:`neighbour_radius_m` is removed."""

    normal_neighbours: int = 16
    """Neighbours of an observed point's normal (local plane fit)."""

    normal_compatibility_deg: float = 45.0
    """A correspondence whose observed and mesh normals differ by more [deg] is not used (near convex edges, noisy
    points inside the surface are closest to the adjacent face; using them shrinks the fit)."""

    max_points: int = 5000
    """Observed points kept for the long refinement (random subset beyond)."""

    coarse_points: int = 1500
    """Observed points of the short refinement of every hypothesis."""

    surface_samples: int = 5000
    """Mesh surface samples (correspondences and the free-space test)."""

    orientations: int = 72
    """Uniform orientation hypotheses (super-Fibonacci)."""

    coarse_iterations: int = 12
    """ICP iterations of every hypothesis."""

    refined_hypotheses: int = 4
    """Best hypotheses after the short refinement that get the long one."""

    fine_iterations: int = 40
    """ICP iterations of the long refinement."""

    initial_width_m: float = 0.03
    """Geman-McClure width [m] at the first iteration of the short refinement."""

    final_width_m: float = 0.004
    """Geman-McClure width [m] at the end of the long refinement."""

    scale_bounds: tuple[float, float] = (0.9, 1.1)
    """Allowed scale correction of the reconstruction's metric mesh."""

    inlier_distance_m: float = 0.008
    """Distance [m] of an inlier observed point to the surface."""

    free_space_margin_m: float = 0.015
    """Measured depth this far [m] behind a surface sample means the camera sees through it."""

    min_fitness: float = 0.7
    """Fitness needed to accept the alignment."""

    seed: int = 0
    """Seed of the surface sampling and the point subsets."""


@dataclass
class _Pose:
    """Mesh point m -> base frame x = scale * R (m - centre) + t."""

    R: np.ndarray
    t: np.ndarray
    scale: float


def align_mesh(
    mesh_path: str,
    views: list[RGBDView],
    out_path: str,
    *,
    initial_pose_base: np.ndarray | None = None,
    config: AlignmentConfig | None = None,
) -> AlignedMesh:
    """Aligns the reconstruction's metric mesh to the observed depth and writes it in the object frame.

    Args:
        mesh_path: The reconstruction's textured mesh [m], arbitrary frame (:attr:`.services.Reconstruction.mesh_path`).
        views: The cameras' views (one or more); the depth, masks, intrinsics and extrinsics are used.
        out_path: OBJ file to write (its MTL ``<stem>.mtl`` and texture ``<stem>.<ext>`` go next to it).
        initial_pose_base: Pose (7,) of the mesh file's own frame in the base frame, an extra initial hypothesis (the
            service's :attr:`.services.Reconstruction.pose_base`).
        config: Parameters; the defaults when None.

    Returns:
        The written mesh, its scale correction, pose, fitness and inlier RMSE, and whether it is accepted.
    """
    config = config or AlignmentConfig()
    rng = np.random.default_rng(config.seed)
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    centre = mesh.bounds.mean(axis=0)
    samples, face_index = trimesh.sample.sample_surface(mesh, config.surface_samples, seed=config.seed)
    normals = np.asarray(mesh.face_normals)[face_index]
    tree = cKDTree(samples)

    points = observed_points(views, config)
    if len(points) < 3:
        raise ValueError("Too few valid masked depth points for mesh alignment")
    point_normals = _normals(points, config.normal_neighbours)
    if len(points) > config.max_points:
        kept = rng.choice(len(points), config.max_points, replace=False)
        points, point_normals = points[kept], point_normals[kept]
    kept = rng.choice(len(points), min(len(points), config.coarse_points), replace=False)
    coarse, coarse_normals = points[kept], point_normals[kept]
    camera_positions = np.stack([view.T_base_camera[:3, 3] for view in views])

    hypotheses = [
        _placed(R, samples, normals, centre, coarse, camera_positions) for R in uniform_rotations(config.orientations)
    ]
    if initial_pose_base is not None:
        R = Rotation.from_quat(initial_pose_base[3:]).as_matrix()
        hypotheses.append(_Pose(R, R @ centre + initial_pose_base[:3], 1.0))

    coarse_widths = np.geomspace(config.initial_width_m, 2.0 * config.final_width_m, config.coarse_iterations)
    fine_widths = np.geomspace(2.0 * config.final_width_m, config.final_width_m, config.fine_iterations)
    refined = [
        _refine(coarse, coarse_normals, tree, samples, normals, centre, pose, coarse_widths, config)
        for pose in hypotheses
    ]
    coarse_fitness = [_score(coarse, tree, samples, centre, pose, views, config)[0] for pose in refined]
    best = np.argsort(coarse_fitness)[::-1][: config.refined_hypotheses]
    candidates = [
        _refine(points, point_normals, tree, samples, normals, centre, refined[i], fine_widths, config) for i in best
    ]
    scores = [_score(points, tree, samples, centre, pose, views, config) for pose in candidates]
    winner = int(np.argmax([fitness for fitness, _ in scores]))
    pose, (fitness, rmse) = candidates[winner], scores[winner]

    low, high = config.scale_bounds
    accepted = bool(fitness >= config.min_fitness and low < pose.scale < high)
    texture_path = _write_object_mesh(mesh, centre, pose.scale, Path(out_path))
    pose_base = np.concatenate([pose.t, Rotation.from_matrix(pose.R).as_quat()])
    return AlignedMesh(out_path, texture_path, float(pose.scale), pose_base, float(fitness), float(rmse), accepted)


def observed_points(views: list[RGBDView], config: AlignmentConfig) -> np.ndarray:
    """The object's observed surface points [m] in the base frame, the views merged and filtered, shape (N, 3)."""
    clouds = []
    surroundings = []
    for view in views:
        depth = np.asarray(view.depth_m, dtype=np.float64)
        valid = np.isfinite(depth) & (depth > 0.0)
        high = maximum_filter(np.where(valid, depth, 0.0), size=3)
        span = high - minimum_filter(np.where(valid, depth, np.inf), size=3)
        # binary_erosion repeats until nothing changes for iterations < 1.
        erosion = config.mask_erosion_px
        eroded = binary_erosion(view.mask, iterations=erosion) if erosion > 0 else view.mask
        smooth = valid & (span <= config.edge_threshold_m)
        ring = binary_dilation(view.mask, iterations=config.support_ring_px) & ~binary_dilation(view.mask, iterations=3)
        clouds.append(_back_projected(view, depth, eroded & smooth))
        surroundings.append(_back_projected(view, depth, ring & smooth))
    points = np.concatenate(clouds)
    plane = _support_plane(np.concatenate(surroundings), config)
    if plane is not None:
        normal, offset = plane
        height = points @ normal + offset
        if np.median(height) < 0.0:
            height = -height
        points = points[height > config.support_margin_m]
    keys = np.floor(points / config.voxel_m).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    merged = np.stack([np.bincount(inverse, weights=points[:, k]) for k in range(3)], axis=1) / counts[:, None]
    neighbours = cKDTree(merged).query_ball_point(merged, config.neighbour_radius_m, return_length=True)
    return merged[neighbours > config.min_neighbours]


def _back_projected(view: RGBDView, depth: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """The selected pixels' points [m] in the base frame, shape (N, 3)."""
    v, u = np.nonzero(selected)
    z = depth[v, u]
    K = view.K
    camera = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
    return camera @ view.T_base_camera[:3, :3].T + view.T_base_camera[:3, 3]


def _support_plane(points: np.ndarray, config: AlignmentConfig) -> tuple[np.ndarray, float] | None:
    """The dominant plane (unit normal, offset: n . x + offset = 0) of the points around the masks (RANSAC, then a
    least-squares fit to its inliers); None when no plane explains enough of them."""
    if len(points) < 3:
        return None
    rng = np.random.default_rng(config.seed)
    triples = points[rng.integers(0, len(points), (200, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 1e-9
    if not usable.any():
        return None
    normals = normals[usable] / lengths[usable, None]
    offsets = -np.einsum("ij,ij->i", normals, triples[usable, 0])
    inliers = np.abs(points @ normals.T + offsets) < config.support_inlier_m
    best = inliers[:, int(np.argmax(inliers.sum(axis=0)))]
    if best.mean() < config.support_min_inliers:
        return None
    centroid = points[best].mean(axis=0)
    normal = np.linalg.svd(points[best] - centroid, full_matrices=False)[2][2]
    return normal, float(-normal @ centroid)


def uniform_rotations(count: int) -> np.ndarray:
    """``count`` rotations spread uniformly over SO(3) (super-Fibonacci spiral, Alexa 2022), shape (count, 3, 3)."""
    s = np.arange(count) + 0.5
    r = np.sqrt(s / count)
    big_r = np.sqrt(1.0 - s / count)
    alpha = 2.0 * np.pi * s / np.sqrt(2.0)
    beta = 2.0 * np.pi * s / 1.533751168755204288118041
    quaternions = np.stack([r * np.sin(alpha), r * np.cos(alpha), big_r * np.sin(beta), big_r * np.cos(beta)], axis=1)
    return Rotation.from_quat(quaternions).as_matrix()


def _placed(R, samples, normals, centre, points, camera_positions) -> _Pose:
    """Orientation R at scale 1, translated so the mesh part facing the cameras has the observed points' centroid."""
    centroid = points.mean(axis=0)
    relative = (samples - centre) @ R.T
    facing = ((normals @ R.T) @ (camera_positions - centroid).T > 0.0).any(axis=1)
    return _Pose(R, centroid - relative[facing].mean(axis=0), 1.0)


def _normals(points: np.ndarray, neighbours: int) -> np.ndarray:
    """Unit normals (unsigned) of a point cloud from a plane fit to each point's neighbours, shape (N, 3)."""
    _, index = cKDTree(points).query(points, k=min(neighbours, len(points)))
    local = points[index] - points[index].mean(axis=1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))[1][:, :, 0]


def _refine(points, point_normals, tree, samples, normals, centre, pose: _Pose, widths, config) -> _Pose:
    """Robust point-to-plane ICP over rotation, translation and scale (about the object centre)."""
    R, t, scale = pose.R, pose.t, pose.scale
    low, high = config.scale_bounds
    compatible = np.cos(np.radians(config.normal_compatibility_deg))
    for width in widths:
        distance, index = tree.query((points - t) @ R / scale + centre)
        model = scale * (samples[index] - centre) @ R.T + t
        n = normals[index] @ R.T
        arm = model - t
        residual = np.einsum("ij,ij->i", points - model, n)
        weight = 1.0 / (1.0 + (scale * distance / width) ** 2) ** 2
        weight *= np.abs(np.einsum("ij,ij->i", point_normals, n)) >= compatible
        jacobian = np.concatenate([np.cross(arm, n), n, np.einsum("ij,ij->i", n, arm)[:, None]], axis=1)
        weighted = jacobian * weight[:, None]
        hessian = weighted.T @ jacobian
        hessian += 1e-3 * np.diag(np.diag(hessian)) + 1e-12 * np.eye(7)
        step = np.linalg.solve(hessian, weighted.T @ residual)
        R = Rotation.from_rotvec(step[:3]).as_matrix() @ R
        t = t + step[3:6]
        scale = float(np.clip(scale * (1.0 + step[6]), low, high))
    return _Pose(R, t, scale)


def _score(points, tree, samples, centre, pose: _Pose, views: list[RGBDView], config: AlignmentConfig):
    """(fitness, inlier RMSE [m]) of a pose; see the module docstring."""
    distance = pose.scale * tree.query((points - pose.t) @ pose.R / pose.scale + centre)[0]
    inlier = distance < config.inlier_distance_m
    rmse = float(np.sqrt(np.mean(distance[inlier] ** 2))) if inlier.any() else float("inf")
    surface = pose.scale * (samples - centre) @ pose.R.T + pose.t
    checked = 0
    through = 0
    for view in views:
        T_camera_base = np.linalg.inv(view.T_base_camera)
        camera = surface @ T_camera_base[:3, :3].T + T_camera_base[:3, 3]
        z = camera[:, 2]
        front = z > 1e-3
        u = np.round(view.K[0, 0] * camera[front, 0] / z[front] + view.K[0, 2]).astype(np.int64)
        v = np.round(view.K[1, 1] * camera[front, 1] / z[front] + view.K[1, 2]).astype(np.int64)
        height, width = view.depth_m.shape
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        measured = view.depth_m[v[inside], u[inside]]
        valid = measured > 0.0
        checked += int(valid.sum())
        through += int((measured[valid] > z[front][inside][valid] + config.free_space_margin_m).sum())
    free_space = 1.0 - through / max(checked, 1)
    return float(inlier.mean()) * free_space, rmse


def _write_object_mesh(mesh: trimesh.Trimesh, centre: np.ndarray, scale: float, out_path: Path) -> str | None:
    """Writes the mesh in the object frame (``scale * (v - centre)``) as OBJ + MTL + texture; the texture's path."""
    transform = np.eye(4)
    transform[:3, :3] *= scale
    transform[:3, 3] = -scale * centre
    mesh = mesh.copy()
    mesh.apply_transform(transform)
    material = getattr(mesh.visual, "material", None)
    if material is not None:
        material.name = out_path.stem
    text, files = trimesh.exchange.obj.export_obj(
        mesh, include_texture=True, return_texture=True, mtl_name=f"{out_path.stem}.mtl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    texture_path = None
    for name, data in files.items():
        (out_path.parent / name).write_bytes(data)
        if not name.endswith(".mtl"):
            texture_path = str(out_path.parent / name)
    return texture_path
