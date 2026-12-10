"""Prepare the metric SAM3D mesh for the laptop's Python CoACD and Sharpa Dexonomy stages."""
import argparse
import json
import os
from pathlib import Path

import coacd
import mujoco
import numpy as np
import trimesh

from .mesh_prep import _export_mjcf, _export_urdf, object_frame, scale_directory


def prepare(work: Path, mesh_path: Path):
    name = "object"
    processed = work / "dexonomy/processed_data" / name
    mesh_dir = processed / "mesh"
    parts = processed / "urdf/meshes"
    info_path = processed / "info/simplified.json"
    scene_dir = work / "dexonomy/scene_cfg" / name / "floating"
    for directory in (mesh_dir, parts, info_path.parent, scene_dir):
        directory.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    centre, length = object_frame(mesh.vertices)
    mesh.vertices = (mesh.vertices - centre) / length
    if len(mesh.faces) > 12000:
        mesh = mesh.simplify_quadric_decimation(face_count=12000)
    mesh.remove_unreferenced_vertices()
    visual = mesh_dir / "simplified.obj"
    mesh.export(visual)
    coacd.set_log_level("warn")
    hulls = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.055, max_convex_hull=24,
                            resolution=1800, mcts_nodes=12, mcts_iterations=55, seed=12)
    if not hulls:
        raise ValueError("CoACD produced no collision geometry")
    volume = 0.0
    for index, (vertices, faces) in enumerate(hulls):
        part = trimesh.Trimesh(vertices, faces, process=False)
        filename = f"convex_piece_{index:02d}.obj"
        part.export(parts / filename)
        volume += part.volume
    urdf = processed / "urdf/coacd.urdf"
    xml = urdf.with_suffix(".xml")
    _export_urdf(parts, urdf)
    _export_mjcf(parts, xml, mujoco)
    info_path.write_text(json.dumps(dict(gravity_center=mesh.center_mass.tolist(),
                                         obb=mesh.bounding_box_oriented.primitive.extents.tolist(),
                                         scale=1.0, density=1.0, mass=volume)))
    scale = scale_directory(length)
    scene = scene_dir / f"{scale}.npy"
    entry = {key: os.path.relpath(path, scene_dir) for key, path in
             (("file_path", visual), ("xml_path", xml), ("urdf_path", urdf), ("info_path", info_path))}
    entry.update(type="rigid_object", scale=np.full(3, length), pose=np.array([0., 0., 0., 1., 0., 0., 0.]))
    np.save(scene, dict(scene={name: entry}, scene_id=f"{name}/floating/{scale}",
                        task={"type": "force_closure", "obj_name": name}))
    (work / "object-frame.json").write_text(json.dumps(dict(mesh=str(mesh_path), centre=centre.tolist(),
                                                           length_m=length, scene=str(scene))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("mesh", type=Path)
    args = parser.parse_args()
    prepare(args.work.resolve(), args.mesh.resolve())
