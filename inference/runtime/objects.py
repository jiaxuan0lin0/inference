"""An object's encoding from its mesh, computed once when the object is set: the surface cloud and normals the actor's
hand-object attention reads, and the ``object_shape`` row.

* The cloud: 32768 area-uniform surface samples from a generator seeded by the shape dataset's seed and the mesh file's
  stem, reduced to the 2048 farthest points from a start index of the same generator. The attention's coarser levels
  are its first 256 and 32 points. Each point's normal is its nearest triangle's.
* The shape row (30): the frozen v2 encoder's latent of the cloud over its radius, whitened (26), and the standardized
  radius and axis extents (4), with the frozen file's statistics.

The mesh is the object's frame: its vertices in metres in the frame whose pose the perception reports. It must be closed
and consistently wound. The training objects' frame origin is their axis-aligned bounding-box centre, the point the lift
target raises; a new mesh should follow it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from inference.core import farthest_points, surface_normals

from .shape.encoder import ShapeEncoder
from .shape.geometry import axis_extents, normalize_shape, sample_surface, unit_radius

CLOUD_POINTS = 2048


@dataclass(frozen=True)
class ObjectRows:
    """One object's encoding, float32: ``shape`` (30,), ``points`` (2048, 3) [m] and ``normals`` (2048, 3) in the
    object's frame."""

    shape: np.ndarray
    points: np.ndarray
    normals: np.ndarray

    def arrays(self) -> dict[str, np.ndarray]:
        """The core's object arrays (inference/core/core.h)."""
        x, y, z = self.points.T
        return {"cloud_x": x, "cloud_y": y, "cloud_z": z, "normals": self.normals, "shape": self.shape}


def check_mesh(vertices: np.ndarray, faces: np.ndarray, name: str) -> None:
    """Refuses a mesh that is not closed, consistently wound and of positive volume."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    direction = np.bincount(inverse.ravel(), weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    a, b, c = vertices[faces].transpose(1, 0, 2)
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    if not (np.all(counts == 2) and np.all(direction == 0) and volume > 0):
        raise ValueError(f"{name}: the visual mesh is not closed, consistently wound and positive.")


def load_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (V, 3) float64 [m], faces (F, 3) int32) of a mesh file, vertices at equal positions merged (a file's
    texture seams split them). Remove coincident back-to-back triangles attached to a non-manifold edge before
    sampling a reconstructed mesh. Split distinct surface fans welded at the same edge."""
    import trimesh

    loaded = trimesh.load(Path(path), force="mesh")
    mesh = trimesh.Trimesh(vertices=np.asarray(loaded.vertices), faces=np.asarray(loaded.faces), process=True)
    pairs = trimesh.grouping.group_rows(np.sort(mesh.faces, axis=1), require_count=2)
    if len(pairs) and not mesh.is_watertight:
        # A decimated SAM3D surface can retain a zero-volume flap: the same triangle in both directions.
        # Dropping only one copy leaves a boundary. Preserve the order and coordinates of the solid surface.
        left, right = pairs.T
        opposed = np.einsum("ij,ij->i", mesh.face_normals[left], mesh.face_normals[right]) < 0
        if opposed.any():
            keep = np.ones(len(mesh.faces), dtype=bool)
            keep[pairs[opposed]] = False
            mesh.update_faces(keep)
            mesh.remove_unreferenced_vertices()
    # A reconstruction can also have two closed sheets touching along an edge. Texture-seam welding
    # gives both sheets the same vertex indices. Separate their fans without moving any triangle.
    overused = np.bincount(mesh.edges_unique_inverse) > 2
    if overused.any():
        faces = mesh.faces.copy()
        extra_vertices = []
        for vertex in np.unique(mesh.edges_unique[overused]):
            incident = np.flatnonzero(np.any(mesh.faces == vertex, axis=1))
            neighbors = mesh.face_adjacency[np.any(mesh.face_adjacency_edges == vertex, axis=1)]
            fans = trimesh.graph.connected_components(neighbors, nodes=incident, min_len=1)
            for fan in fans[1:]:
                rows, cols = np.where(mesh.faces[fan] == vertex)
                faces[fan[rows], cols] = len(mesh.vertices) + len(extra_vertices)
                extra_vertices.append(mesh.vertices[vertex])
        if extra_vertices:
            mesh = trimesh.Trimesh(np.vstack([mesh.vertices, extra_vertices]), faces, process=False)
    if len(pairs) or overused.any():
        check_mesh(mesh.vertices, mesh.faces, Path(path).stem)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def mesh_cloud(vertices: np.ndarray, faces: np.ndarray, name: str, *, seed: int, pool: int) -> np.ndarray:
    """(2048, 3) float32 surface cloud of a mesh in farthest-point order (module docstring; the generator is
    ``default_rng([seed, first 8 bytes of sha256(name)])``)."""
    rng = np.random.default_rng([seed, int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")])
    samples = sample_surface(vertices, faces, pool, rng).astype(np.float32)
    return samples[farthest_points(samples, CLOUD_POINTS, int(rng.integers(pool)))]


class ObjectEncoder:
    """The frozen v2 shape encoder file's network and statistics, on the CPU."""

    def __init__(self, frozen_path: str | Path) -> None:
        frozen = torch.load(Path(frozen_path), map_location="cpu", weights_only=False)
        model = frozen["model"]
        self.encoder = ShapeEncoder(latent_dim=int(model["latent_dim"]), ball_radii=tuple(model["ball_radii"]))
        self.encoder.load_state_dict(frozen["encoder"])
        self.encoder.eval()
        array = lambda value: np.asarray(value, dtype=np.float64)  # noqa: E731
        self.mean, self.projection = array(frozen["whitening"]["mean"]), array(frozen["whitening"]["projection"])
        self.size_mean, self.size_std = array(frozen["size"]["mean"]), array(frozen["size"]["std"])
        config = frozen["dataset"]["config"]
        self.seed, self.pool = int(config["seed"]), int(config["resample_pool"])

    @torch.inference_mode()
    def shape_row(self, cloud: np.ndarray) -> np.ndarray:
        """(30,) the ``object_shape`` row of a metric cloud (2048, 3)."""
        radius = unit_radius(cloud)
        canonical = torch.from_numpy(normalize_shape(cloud, radius).astype(np.float32))[None]
        latent = self.encoder(canonical)[0].double().numpy()
        size = (np.concatenate(([radius], axis_extents(cloud))) - self.size_mean) / self.size_std
        return np.concatenate(((latent - self.mean) @ self.projection, size)).astype(np.float32)

    def rows(self, cloud: np.ndarray, vertices: np.ndarray, faces: np.ndarray, name: str) -> ObjectRows:
        """An object's rows from its metric cloud and mesh."""
        check_mesh(vertices, faces, name)
        return ObjectRows(self.shape_row(cloud), cloud, surface_normals(cloud, vertices, faces))

    def mesh_rows(self, path: str | Path) -> ObjectRows:
        """The rows of the metric mesh file ``path``."""
        name = Path(path).stem
        vertices, faces = load_mesh(path)
        return self.rows(mesh_cloud(vertices, faces, name, seed=self.seed, pool=self.pool), vertices, faces, name)


__all__ = ["ObjectEncoder", "ObjectRows", "check_mesh", "load_mesh", "mesh_cloud"]
