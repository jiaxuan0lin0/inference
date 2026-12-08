"""Mesh alignment on synthetic L515 depth (one or two cameras) of dataset objects with a fake SAM 3D reconstruction.

The fake reconstruction is the true metric mesh with a few-percent scale error in a random frame (and a texture), the
fake service pose the true pose perturbed by 2 cm and 12 deg. The masks carry errors: view 0's is dilated (table and
silhouette pixels), view 1's eroded with a block of table pixels added. With one camera, view 0 alone.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial.transform import Rotation

from inference.perception.mesh_alignment import align_mesh
from inference.perception.services import RGBDView
from tests.inference import synthetic_l515

GEOMETRY = Path(
    os.environ.get("FG_V2_GEOMETRY", "/home/scc/pb24261876/ws/datasets/sharpa_functional_grasp_v2/geometry")
)
# Dataset objects (v2 visual meshes) and the metric size [m] of their largest extent.
OBJECTS = {
    "core_mug_1038e4eac0e18dcce02ae6d2a21d494a": 0.12,
    "core_camera_17a010f0ade4d1fd83a3e53900c6cbba": 0.13,
    "sem_Stapler_1324cdd76d94a6cec7a3afc566c84174": 0.15,
    "core_pistol_1374e4af8a3ed46ea6766282ea8c438f": 0.17,
}


def _scene(key: str, seed: int, scale_error: float, cameras: int, tmp_path: Path):
    """Views of the object on the table, the reconstruction file and the ground truth (R, t, scale, centre)."""
    rng = np.random.default_rng(seed)
    with np.load(GEOMETRY / f"{key}.npz") as geometry:
        vertices, faces = geometry["visual_points"].astype(np.float64), geometry["visual_faces"]
    vertices *= OBJECTS[key] / np.ptp(vertices, axis=0).max()
    R_gt = Rotation.random(random_state=rng).as_matrix()
    placed = vertices @ R_gt.T
    t_gt = np.array([0.5 + rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), -placed[:, 2].min()])
    true_mesh = trimesh.Trimesh(placed + t_gt, faces, process=False)

    K = synthetic_l515.intrinsics()
    target = true_mesh.bounds.mean(axis=0)
    views = []
    for index, azimuth in enumerate(np.radians([-50.0, 60.0])[:cameras] + rng.uniform(-0.2, 0.2)):
        elevation = 0.7
        direction = np.array([-math.cos(azimuth), math.sin(azimuth), math.tan(elevation)]) * math.cos(elevation)
        position = target + 0.65 * direction
        T_base_camera = synthetic_l515.look_at(position, target)
        depth, mask = synthetic_l515.render(true_mesh, T_base_camera, K)
        depth = synthetic_l515.corrupt(depth, K, rng)
        if index == 0:
            mask = binary_dilation(mask, iterations=3)
        else:
            mask = binary_erosion(mask, iterations=1)
            v, u = np.nonzero(mask)
            mask[v.max() : v.max() + 12, u.min() : u.min() + 12] = True
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
        views.append(RGBDView(rgb, depth, K, T_base_camera, mask, index))

    # The reconstruction: the object at 1 / scale_error of its size in a random frame, textured.
    R_a = Rotation.random(random_state=rng).as_matrix()
    p_a = rng.uniform(-0.2, 0.2, 3)
    reconstructed = (vertices - p_a) @ R_a / scale_error
    texture = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    visual = trimesh.visual.TextureVisuals(uv=rng.random((len(vertices), 2)), image=texture)
    reconstruction = trimesh.Trimesh(reconstructed, faces, visual=visual, process=False)
    mesh_path = tmp_path / "reconstruction.obj"
    reconstruction.export(mesh_path)
    loaded = trimesh.load(mesh_path, force="mesh", process=False)
    centre = loaded.bounds.mean(axis=0)
    # x_base = scale * R (r - centre) + t for a reconstruction vertex r.
    R_true = R_gt @ R_a
    t_true = scale_error * R_true @ centre + R_gt @ p_a + t_gt
    return views, mesh_path, loaded, (R_true, t_true, scale_error, centre), rng


@pytest.mark.parametrize("cameras", [1, 2])
@pytest.mark.parametrize("with_service_pose", [True, False])
@pytest.mark.parametrize("key", list(OBJECTS))
def test_alignment_recovers_scale_and_pose(key, with_service_pose, cameras, tmp_path):
    seed = list(OBJECTS).index(key)
    scale_error = 1.0 + (-0.04, 0.03, 0.05, -0.02)[seed]
    scene = _scene(key, seed, scale_error, cameras, tmp_path)
    views, mesh_path, loaded, (R_true, t_true, scale_true, centre), rng = scene
    initial_pose_base = None
    if with_service_pose:
        # The service's pose of the mesh file frame (scale 1), off by 2 cm and 12 deg.
        R_service = Rotation.from_rotvec(math.radians(12.0) * _unit(rng)).as_matrix() @ R_true
        origin = t_true - R_service @ centre + 0.02 * _unit(rng)
        initial_pose_base = np.concatenate([origin, Rotation.from_matrix(R_service).as_quat()])

    aligned = align_mesh(str(mesh_path), views, str(tmp_path / "object.obj"), initial_pose_base=initial_pose_base)

    R = Rotation.from_quat(aligned.pose_base[3:]).as_matrix()
    t = aligned.pose_base[:3]
    rotation_error_deg = math.degrees(Rotation.from_matrix(R @ R_true.T).magnitude())
    translation_error_mm = 1000.0 * np.linalg.norm(t - t_true)
    scale_error_pct = 100.0 * (aligned.scale / scale_true - 1.0)
    relative = loaded.vertices - centre
    estimated = aligned.scale * relative @ R.T + t
    add_mm = 1000.0 * np.linalg.norm(estimated - (scale_true * relative @ R_true.T + t_true), axis=1).mean()
    print(
        f"\n{key} cameras={cameras} service_pose={with_service_pose}: scale {scale_true:.3f} -> {aligned.scale:.4f}"
        f" ({scale_error_pct:+.2f} %), rotation {rotation_error_deg:.2f} deg, translation"
        f" {translation_error_mm:.2f} mm, ADD {add_mm:.2f} mm, fitness {aligned.fitness:.3f},"
        f" inlier RMSE {1000 * aligned.inlier_rmse_m:.2f} mm"
    )
    assert aligned.accepted
    # One camera sees one side: its scale evidence is the silhouette alone, and depth noise biases the fit low.
    assert abs(scale_error_pct) < (1.5 if cameras == 2 else 4.0)
    assert rotation_error_deg < 2.0
    assert translation_error_mm < (3.0 if cameras == 2 else 5.0)

    # The written mesh is in the object frame: the reconstruction scaled about its bounding-box centre, textured.
    written = trimesh.load(aligned.mesh_path, force="mesh", process=False)
    np.testing.assert_allclose(written.bounds.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(written.vertices, aligned.scale * relative, atol=1e-6)
    assert aligned.texture_path is not None and Path(aligned.texture_path).is_file()
    assert written.visual.kind == "texture"


@pytest.mark.parametrize("cameras", [1, 2])
def test_alignment_rejects_a_reconstruction_outside_the_scale_bounds(cameras, tmp_path):
    key = "core_mug_1038e4eac0e18dcce02ae6d2a21d494a"
    views, mesh_path, *_ = _scene(key, 7, 1.25, cameras, tmp_path)
    aligned = align_mesh(str(mesh_path), views, str(tmp_path / "object.obj"))
    print(f"\ncameras={cameras} scale error 25 %: scale {aligned.scale:.3f}, fitness {aligned.fitness:.3f}")
    assert not aligned.accepted


def _unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)
