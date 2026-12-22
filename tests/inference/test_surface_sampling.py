"""The native surface sampling of a new object against the definitions, computed directly."""

import numpy as np
import trimesh

from inference.core import farthest_points, surface_normals


def test_each_point_is_the_farthest_from_those_before_it():
    points = np.random.default_rng(0).normal(size=(500, 3)).astype(np.float32)
    order = farthest_points(points, 60, 7)
    assert order[0] == 7
    distance = np.full(len(points), np.inf)
    for before, chosen in zip(order, order[1:]):
        distance = np.minimum(distance, np.linalg.norm(points - points[before], axis=1))
        assert distance[chosen] >= distance.max() - 1e-6


def test_normals_are_the_nearest_triangles():
    mesh = trimesh.creation.torus(0.05, 0.02, major_sections=24, minor_sections=12)
    points, faces = trimesh.sample.sample_surface(mesh, 400, seed=0)
    inside = trimesh.triangles.points_to_barycentric(mesh.triangles[faces], points).min(axis=1) > 0.01
    normals = surface_normals(points, mesh.vertices, mesh.faces)
    np.testing.assert_allclose(normals[inside], mesh.face_normals[faces][inside], atol=1e-4)
