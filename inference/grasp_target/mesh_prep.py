"""A new object's metric mesh -> Dexonomy's object inputs and a training-style object USD.

Object frame: the input mesh's own frame with the origin at its axis-aligned bounding-box centre ``c``, scale 1
(metres). Every output below is in this frame.

Dexonomy's inputs follow MeshProcess (github.com/JYChen18/MeshProcess, ``task=official`` plus ``task=scene_cfg``'s
floating scene; Dexonomy's DGN_5k objects were made this way: their CoACD pieces carry no vertex cap):

1. ``mesh_change_format`` -> ``mesh/raw.obj``; ``mesh_normalize`` -> ``mesh/normalized.obj`` = (v - c) / L, with L the
   half bounding-box diagonal (MeshProcess's normalisation);
2. ``mesh_convex_decomp``: the CoACD fork, ``-mv 1e-10`` -> ``urdf/meshes/convex_piece_*.obj`` and ``mesh/coacd.obj``;
   ``export_urdf`` / ``export_mjcf`` -> ``urdf/coacd.urdf`` / ``urdf/coacd.xml``;
3. ``mesh_manifold``: the CoACD fork's OpenVDB remesh of ``coacd.obj`` (``-pm on --dualmc-threshold 0.1``); then
   ``mesh_simplify``: ACVD to 2000 vertices, gradation 1.5 -> ``mesh/simplified.obj`` (Dexonomy's query mesh);
4. ``get_basic_info`` -> ``info/simplified.json``; ``export_floating_scene_cfg`` at the single scale L, so the scene
   (normalised mesh x L, identity pose) is the object in our frame -> ``scene_cfg/<name>/floating/scaleXXX.npy``.

The object USD has the training objects' layout (the dataset's v2 USDs as the v3_mass build authors them,
scripts/functional_grasping/targets/build_authored_mass_dataset.py): a rigid body ``/Object`` with the authored mass,
centre of mass and inertia of the printed solid (core/scene/object_mass_properties.py: m = min(450 kg/m^3 V, 0.5 kg));
``/Object/visual`` the watertight ``simplified.obj`` (the v2 visual mesh is Dexonomy's ``simplified.obj``) and
``/Object/collisions/piece_*`` convex pieces (``convexHull``, guide purpose, friction 0.6), all at unit scale with
``xformOp:scale`` (L, L, L) like the v3 USDs, spawned at scale 1. The v2 pieces' generator is not recorded (convex
pieces near the visual surface, at most 64 vertices each; neither Dexonomy's pieces, nor the CoACD fork / pip CoACD /
V-HACD on the visual mesh reproduce them). The pieces here are Dexonomy's own CoACD pieces (the geometry the grasps are
synthesised and evaluated on), each authored as its convex hull; PhysX's cooking applies the GPU vertex limit (64). On
the port check this reproduced the dataset's contact joints closest among the candidates measured (CoACD with a
64-vertex cap on the visual mesh, CoACD without a cap, these pieces).

    python -m inference.grasp_target.mesh_prep --mesh MESH --name NAME --output DIR --coacd COACD --acvd ACVD

writes ``DIR/dexonomy/{processed_data,scene_cfg}/NAME/...``, ``DIR/object.usd`` and ``DIR/object_frame.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from manipulation.tasks.functional_grasping.core.scene.object_mass_properties import (
    OBJECT_MASS_MAX_KG,
    PRINT_DENSITY_KG_M3,
    nominal_mass_properties,
    principal_axes,
    solid_mass_properties,
)

# MeshProcess task=official (src/config/task/official.yaml).
COACD_ARGS = ("-mv", "1e-10")
MANIFOLD_LEVEL_SET = 0.1
SIMPLIFIED_VERTICES = 2000
SIMPLIFY_GRADATION = 1.5
FRICTION = 0.6
DISPLAY_COLOR = (0.85, 0.55, 0.25)


def object_frame(points: np.ndarray) -> tuple[np.ndarray, float]:
    """The object frame's origin (the bounding-box centre, (3,)) and MeshProcess's normalisation length L (the half
    bounding-box diagonal) of the mesh points (V, 3)."""

    lower, upper = points.min(axis=0), points.max(axis=0)
    return 0.5 * (lower + upper), float(0.5 * np.linalg.norm(upper - lower))


def scale_directory(scale: float) -> str:
    """MeshProcess's scene-config name of a scale (export_floating_scene_cfg)."""

    return f"scale{str(int(scale * 100)).zfill(3)}"


def _run(command: list[str], log: Path, cwd: Path | None = None) -> None:
    with log.open("a") as stream:
        stream.write(" ".join(command) + "\n")
        stream.flush()
        subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def prepare_dexonomy_object(mesh_path: Path, name: str, root: Path, coacd: Path, acvd: Path) -> dict:
    """MeshProcess's processing of one metric mesh into ``root/processed_data/name`` and its floating scene config
    ``root/scene_cfg/name/floating``; returns the frame (centre, L) and the paths."""

    import mujoco
    import trimesh

    processed = root / "processed_data" / name
    mesh_dir, part_dir = processed / "mesh", processed / "urdf" / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)
    (processed / "info").mkdir(exist_ok=True)
    log = processed / "process.log"

    # mesh_change_format (keep_material) and mesh_normalize.
    trimesh.load(mesh_path, force="mesh").export(mesh_dir / "raw.obj")
    raw = trimesh.load(mesh_dir / "raw.obj", force="mesh")
    centre, length = object_frame(np.asarray(raw.vertices))
    raw.vertices = (np.asarray(raw.vertices) - centre[None]) / length
    raw.export(mesh_dir / "normalized.obj")
    (mesh_dir / "raw.obj").unlink()

    # mesh_convex_decomp, export_urdf, export_mjcf.
    _run([str(coacd), "-i", str(mesh_dir / "normalized.obj"), "-o", str(mesh_dir / "coacd.obj"), "-pf", str(part_dir),
          "-pn", "convex_piece", *COACD_ARGS], log)
    _export_urdf(part_dir, processed / "urdf" / "coacd.urdf")
    _export_mjcf(part_dir, processed / "urdf" / "coacd.xml", mujoco)

    # mesh_manifold, mesh_simplify (ACVD writes simplified.ply and smooth_simplified.ply), mesh_change_format.
    _run([str(coacd), "-i", str(mesh_dir / "coacd.obj"), "-ro", str(mesh_dir / "manifold.obj"), "-pm", "on",
          "--dualmc-threshold", str(MANIFOLD_LEVEL_SET)], log)
    (mesh_dir / "coacd.obj").unlink()
    # ACVD keeps file names in fixed-size buffers: run it in the mesh directory with relative names.
    _run([str(acvd), "manifold.obj", str(SIMPLIFIED_VERTICES), str(SIMPLIFY_GRADATION), "-o", "./", "-of",
          "simplified.ply", "-m", "1"], log, cwd=mesh_dir)
    (mesh_dir / "manifold.obj").unlink()
    (mesh_dir / "smooth_simplified.ply").unlink(missing_ok=True)
    simplified = trimesh.load(mesh_dir / "simplified.ply", force="mesh")
    simplified.visual = trimesh.visual.ColorVisuals()
    simplified.export(mesh_dir / "simplified.obj")
    (mesh_dir / "simplified.ply").unlink()

    # get_basic_info.
    simplified = trimesh.load(mesh_dir / "simplified.obj", force="mesh")
    info = {"gravity_center": simplified.center_mass.tolist(),
            "obb": simplified.bounding_box_oriented.primitive.extents.tolist(), "scale": 1.0,
            "density": simplified.density, "mass": simplified.mass}
    (processed / "info" / "simplified.json").write_text(json.dumps(info, indent=1))

    # export_floating_scene_cfg at the scale L: paths relative to the scene config's directory.
    scene_dir = root / "scene_cfg" / name / "floating"
    scene_dir.mkdir(parents=True, exist_ok=True)
    scene_path = scene_dir / f"{scale_directory(length)}.npy"

    def relative(path: Path) -> str:
        return os.path.relpath(path, scene_dir)

    scene_cfg = {
        "scene": {name: {"type": "rigid_object", "file_path": relative(mesh_dir / "simplified.obj"),
                         "xml_path": relative(processed / "urdf" / "coacd.xml"),
                         "urdf_path": relative(processed / "urdf" / "coacd.urdf"),
                         "info_path": relative(processed / "info" / "simplified.json"),
                         "scale": np.array([length, length, length]),
                         "pose": np.array([0.0, 0, 0, 1, 0, 0, 0])}},
        "scene_id": f"{name}/floating/{scale_directory(length)}",
        "task": {"type": "force_closure", "obj_name": name},
    }
    np.save(scene_path, scene_cfg)
    return {"centre": centre, "length": length, "scene_cfg": scene_path, "simplified": mesh_dir / "simplified.obj",
            "parts": part_dir}


def _export_urdf(part_dir: Path, output: Path) -> None:
    """MeshProcess's export_urdf: one link per piece, chained by fixed joints."""

    import lxml.etree as et

    root = et.Element("robot", name="root")
    previous = None
    for piece in sorted(p.name for p in part_dir.iterdir()):
        filename = f"meshes/{piece}"
        link_name = f"link_{piece}"
        link = et.SubElement(root, "link", name=link_name)
        inertial = et.SubElement(link, "inertial")
        et.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
        for kind in ("visual", "collision"):
            element = et.SubElement(link, kind)
            et.SubElement(element, "origin", xyz="0 0 0", rpy="0 0 0")
            geometry = et.SubElement(element, "geometry")
            et.SubElement(geometry, "mesh", filename=filename, scale="1.0 1.0 1.0")
        if previous is not None:
            joint = et.SubElement(root, "joint", name=f"{link_name}_joint", type="fixed")
            et.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
            et.SubElement(joint, "parent", link=previous)
            et.SubElement(joint, "child", link=link_name)
        previous = link_name
    et.ElementTree(root).write(str(output), pretty_print=True)


def _export_mjcf(part_dir: Path, output: Path, mujoco) -> None:
    """MeshProcess's export_mjcf: a visual and a collision geom per piece in one body ``object`` (the layout of
    Dexonomy's DGN_5k xmls), mesh paths relative to the xml."""

    common = os.path.commonprefix([str(part_dir), str(output)])
    spec = mujoco.MjSpec()
    spec.meshdir = common
    body = spec.worldbody.add_body(name="object")
    for index, piece in enumerate(sorted(p.name for p in part_dir.iterdir())):
        spec.add_mesh(name=piece, file=str(part_dir / piece).removeprefix(common))
        body.add_geom(name=f"object_visual_{index}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=piece, density=0,
                      contype=0, conaffinity=0)
        body.add_geom(name=f"object_collision_{index}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=piece)
    spec.compile()
    output.write_text(spec.to_xml().replace(common, "."))


def collider_pieces(part_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Dexonomy's CoACD pieces (``urdf/meshes``, unit scale) as convex hulls (points, triangles)."""

    import trimesh

    pieces = []
    for path in sorted(part_dir.glob("*.obj")):
        hull = trimesh.load(path, force="mesh").convex_hull
        pieces.append((np.asarray(hull.vertices, dtype=np.float64), np.asarray(hull.faces, dtype=np.int64)))
    return pieces


def write_object_usd(path: Path, name: str, visual_points: np.ndarray, visual_faces: np.ndarray,
                     pieces: list[tuple[np.ndarray, np.ndarray]], scale: float) -> dict:
    """The training-style object USD (module docstring); geometry at unit scale, ``scale`` on every mesh. Returns the
    authored mass properties."""

    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    volume, centre, per_density = solid_mass_properties(visual_points, visual_faces)
    mass, com, inertia = nominal_mass_properties(volume, centre, per_density, scale)
    moments, axes = principal_axes(inertia)

    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    body = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(body)
    UsdPhysics.RigidBodyAPI.Apply(body)
    mass_api = UsdPhysics.MassAPI.Apply(body)
    mass_api.CreateMassAttr().Set(float(mass))
    mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*(float(v) for v in com)))
    mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(float(v) for v in moments)))
    x, y, z, w = (float(v) for v in axes)
    mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))

    material = UsdShade.Material.Define(stage, "/Object/PhysicsMaterial")
    material_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    material_api.CreateStaticFrictionAttr().Set(FRICTION)
    material_api.CreateDynamicFrictionAttr().Set(FRICTION)
    material_api.CreateRestitutionAttr().Set(0.0)

    def mesh(prim_path: str, points: np.ndarray, faces: np.ndarray) -> UsdGeom.Mesh:
        geometry = UsdGeom.Mesh.Define(stage, prim_path)
        geometry.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))
        geometry.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
        geometry.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(faces, dtype=np.int32).reshape(-1).tolist()))
        geometry.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        geometry.AddScaleOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(scale, scale, scale))
        return geometry

    visual = mesh("/Object/visual", visual_points, visual_faces)
    visual.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*DISPLAY_COLOR)]))
    UsdGeom.Scope.Define(stage, "/Object/collisions")
    for index, (points, faces) in enumerate(pieces):
        piece = mesh(f"/Object/collisions/piece_{index:03d}", points, faces)
        piece.CreatePurposeAttr(UsdGeom.Tokens.guide)
        prim = piece.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().customLayerData = {"inference_grasp_target": {
        "object_name": name, "scale": float(scale),
        "mass_rule": f"m = min({PRINT_DENSITY_KG_M3:g} kg/m^3 x V, {OBJECT_MASS_MAX_KG:g} kg) of the visual mesh"}}
    stage.GetRootLayer().Save()
    return {"mass_kg": mass, "center_of_mass_m": com.tolist(), "diagonal_inertia_kg_m2": moments.tolist(),
            "principal_axes_xyzw": axes.tolist(), "pieces": len(pieces),
            "piece_vertices": [len(points) for points, _ in pieces]}


def prepare_object(mesh_path: Path, name: str, output: Path, coacd: Path, acvd: Path) -> dict:
    """Dexonomy's inputs and the object USD of one metric mesh (module docstring); returns the frame and timings."""

    import trimesh

    timings = {}
    started = time.perf_counter()
    prepared = prepare_dexonomy_object(mesh_path, name, output / "dexonomy", coacd, acvd)
    timings["meshprocess_s"] = time.perf_counter() - started
    started = time.perf_counter()
    simplified = trimesh.load(prepared["simplified"], force="mesh", process=False)
    pieces = collider_pieces(prepared["parts"])
    usd = write_object_usd(output / "object.usd", name, np.asarray(simplified.vertices),
                           np.asarray(simplified.faces), pieces, prepared["length"])
    timings["usd_s"] = time.perf_counter() - started
    frame = {"object_name": name, "mesh": str(mesh_path),
             "bounding_box_centre_in_mesh_frame_m": prepared["centre"].tolist(),
             "normalisation_length_m": prepared["length"], "scene_cfg": str(prepared["scene_cfg"]),
             "object_usd": str(output / "object.usd"), "usd": usd, "timings_s": timings}
    (output / "object_frame.json").write_text(json.dumps(frame, indent=1))
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Dexonomy inputs and a training-style USD of one metric mesh.")
    parser.add_argument("--mesh", type=Path, required=True, help="The object's metric mesh (any format trimesh reads).")
    parser.add_argument("--name", required=True, help="Object id (directory names).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coacd", type=Path, required=True, help="The CoACD fork's binary (JYChen18/CoACD build/main).")
    parser.add_argument("--acvd", type=Path, required=True, help="ACVD's binary (valette/ACVD bin/ACVD).")
    args = parser.parse_args()
    frame = prepare_object(args.mesh.resolve(), args.name, args.output.resolve(), args.coacd.resolve(),
                           args.acvd.resolve())
    print(json.dumps({key: frame[key] for key in ("normalisation_length_m", "timings_s")}), flush=True)
    print(f"[mesh_prep] {frame['usd']['pieces']} collider pieces, mass {frame['usd']['mass_kg']:.4f} kg", flush=True)


if __name__ == "__main__":
    main()
