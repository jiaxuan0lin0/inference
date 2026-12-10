"""The object's encoding rows from one mesh: the ``object_shape`` row and the point-token row of the hand-object
geometry, computed once when the object is set (no catalog, no cache).

Training reads both from tables built offline per dataset object, from the dataset's recorded 2048-point FPS-ordered
cloud at unit scale and the object's visual mesh: the shape table by the frozen v2 encoder (exp/hr-shape-20261109
``shape/export.py`` + ``shape/policy_table.py``; this package's ``shape/``), the point-token table by
scripts/functional_grasping/build_point_token_table.py. :meth:`ObjectEncoder.rows` runs those builders' steps on ONE
cloud and mesh:

* shape (30): radius = the cloud's largest distance from the frame origin, canonical = cloud / radius (float32), the
  encoder's latent z (eval mode), the whitened feature ``(z - mean) @ projection`` (26) and the standardized metric size
  ``(scale [radius, x, y, z extents] - size_mean) / size_std`` (4), with the frozen file's statistics;
* point tokens: the unit cloud itself, each point's nearest visual triangle's winding normal (the builder's
  ``unit_normals``, after its ``check_mesh``: the mesh must be closed, consistently wound, of positive volume) and the
  three prefix trees (``point_tokens.build_trees``), registered at ``scale``.

A new object has no recorded cloud: :func:`mesh_cloud` draws one from its mesh by the shape dataset's resampling rule
(exp/hr-shape-20261109 ``shape/dataset.py``: 32768 area-uniform surface samples from the generator seeded by the
dataset seed and the object's name, a start index from the same generator, 2048 farthest points, kept in float32). A
dataset object's recorded cloud came from its upstream pipeline instead, so a mesh-drawn cloud is another sample of the
same surface (tests/inference/test_object_encoding.py: the recorded cloud reproduces the training rows;
inference/tools/compare_isaaclab.py reports the mesh-drawn cloud's deviation). The whitened shape feature (scale ~1)
moves with the draw: on six training objects a mesh-drawn cloud's feature is within 0.10-0.28 of the recorded cloud's,
the spread of eight differently seeded draws 0.11-0.30 per object (2026-12-08).

The mesh is the object's frame: its vertices in metres in the frame whose pose the perception reports (the object pose
of every reading). The training objects' frame origin is their axis-aligned bounding-box centre (100 of the training
targets: median 0.1 mm, max 4.7 mm off), the point the lift target raises; a new mesh should follow it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from manipulation.tasks.functional_grasping.shape.point_tokens import CLOUD_POINTS, build_trees

from .shape.encoder import ShapeEncoder
from .shape.geometry import axis_extents, farthest_point_sample, normalize_shape, sample_surface, unit_radius


@dataclass(frozen=True)
class ObjectRows:
    """Encoding rows of registered objects (one row per object slot): ``shape_inputs`` (objects, 30) the actor's
    ``object_shape`` rows; the point-token rows the snapshot kernel and the actor's attention read - ``points`` /
    ``normals`` (objects, 2048, 3) unit scale, ``order`` (objects, 2336) int16, ``lower`` / ``upper`` (objects, 581,
    3), ``scales`` (objects,)."""

    shape_inputs: torch.Tensor
    points: torch.Tensor
    normals: torch.Tensor
    order: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    scales: torch.Tensor

    def to(self, device: torch.device) -> ObjectRows:
        return ObjectRows(*(getattr(self, f.name).to(device).contiguous() for f in fields(self)))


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
        from scripts.functional_grasping.build_point_token_table import check_mesh

        check_mesh(mesh.vertices, mesh.faces, Path(path).stem)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def mesh_cloud(vertices: np.ndarray, faces: np.ndarray, name: str, *, seed: int, pool: int) -> np.ndarray:
    """(2048, 3) float32 FPS-ordered surface cloud of a mesh by the shape dataset's resampling rule (module docstring;
    its generator ``default_rng([seed, first 8 bytes of sha256(name)])``)."""
    rng = np.random.default_rng([seed, int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")])
    samples = sample_surface(vertices, faces, pool, rng)
    start = int(rng.integers(pool))
    index = farthest_point_sample(torch.as_tensor(samples[None], dtype=torch.float32), CLOUD_POINTS,
                                  torch.as_tensor([start]))[0].numpy()
    return samples[index].astype(np.float32)


class ObjectEncoder:
    """The frozen v2 shape encoder file's network and statistics (the file the training's shape table was built with,
    its provenance's ``frozen_file``), on the CPU (its pure-PyTorch furthest-point
    sampling; the table was exported on CUDA with ``pointnet2_ops``, which picks the same points up to float32
    near-ties)."""

    def __init__(self, frozen_path: str | Path) -> None:
        frozen = torch.load(Path(frozen_path), map_location="cpu", weights_only=False)
        model = frozen["model"]
        self.encoder = ShapeEncoder(latent_dim=int(model["latent_dim"]), ball_radii=tuple(model["ball_radii"]),
                                    fps_backend="torch")
        self.encoder.load_state_dict(frozen["encoder"])
        self.encoder.eval()
        self.mean = torch.as_tensor(frozen["whitening"]["mean"], dtype=torch.float64)
        self.projection = torch.as_tensor(frozen["whitening"]["projection"], dtype=torch.float64)
        self.size_mean = torch.as_tensor(frozen["size"]["mean"], dtype=torch.float64)
        self.size_std = torch.as_tensor(frozen["size"]["std"], dtype=torch.float64)
        config = frozen["dataset"]["config"]
        self.seed, self.pool = int(config["seed"]), int(config["resample_pool"])

    @torch.no_grad()
    def shape_inputs(self, cloud: np.ndarray, scale: float) -> torch.Tensor:
        """(1, 30) the ``object_shape`` row of a unit-scale cloud (2048, 3) registered at ``scale``."""
        radius = unit_radius(cloud)
        canonical = torch.as_tensor(normalize_shape(cloud, radius).astype(np.float32))[None]
        latent = self.encoder(canonical).double()
        feature = (latent - self.mean) @ self.projection
        size_unit = torch.as_tensor(np.concatenate(([radius], axis_extents(cloud))), dtype=torch.float64)[None]
        size = (torch.as_tensor([float(scale)], dtype=torch.float64)[:, None] * size_unit - self.size_mean) \
            / self.size_std
        return torch.cat((feature.float().double(), size), dim=1).float()

    def rows(self, cloud: np.ndarray, vertices: np.ndarray, faces: np.ndarray, scale: float, name: str) -> ObjectRows:
        """One object's rows from its unit-scale cloud (2048, 3) float32 and visual mesh (unit scale), registered at
        ``scale`` (the metric object is unit x scale)."""
        from scripts.functional_grasping.build_point_token_table import check_mesh, unit_normals

        cloud = np.asarray(cloud, dtype=np.float32)
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)
        check_mesh(vertices, faces, name)
        normals, _ = unit_normals(cloud, vertices.astype(np.float32), faces)
        order, lower, upper = build_trees(cloud)
        return ObjectRows(
            shape_inputs=self.shape_inputs(cloud, scale),
            points=torch.as_tensor(cloud)[None].contiguous(),
            normals=torch.as_tensor(normals.astype(np.float32))[None].contiguous(),
            order=torch.as_tensor(order.astype(np.int16))[None].contiguous(),
            lower=torch.as_tensor(lower, dtype=torch.float32)[None].contiguous(),
            upper=torch.as_tensor(upper, dtype=torch.float32)[None].contiguous(),
            scales=torch.as_tensor([float(scale)], dtype=torch.float32))

    def mesh_rows(self, path: str | Path) -> ObjectRows:
        """The rows of the metric mesh file ``path`` (scale 1): its cloud drawn by :func:`mesh_cloud`, named by the
        file's stem."""
        name = Path(path).stem
        vertices, faces = load_mesh(path)
        cloud = mesh_cloud(vertices, faces, name, seed=self.seed, pool=self.pool)
        return self.rows(cloud, vertices, faces, 1.0, name)


__all__ = ["ObjectEncoder", "ObjectRows", "load_mesh", "mesh_cloud"]
