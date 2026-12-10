"""One labelled image of the operator's grasp candidates (:mod:`.candidates`), for picking one by eye, on the table.

Each candidate is drawn where it would be executed: the object mesh the targets were generated from (``mesh_path``) at
the pose measured at its onboarding (``object_pose.json`` next to the mesh: the object frame in the FR3 base frame),
Dexonomy's Sharpa hand model (``assets/hand/sharpa/right.xml``, the menagerie meshes; its root body is the palm frame
right_hand_C_MC) at the grasp's palm pose with the measured joints ``hand_qpos_grasp_rad``, the table top at z = 0 of
the base frame (flush with the FR3 base mount, inference/ROBOT_SETTINGS.md 3.4; translucent, so a hand below it shows)
and a red arrow on the table pointing from the object towards the FR3 base. Up is the base's +z. MuJoCo renders
offscreen (EGL) two views per candidate: from the robot's side (the base behind the camera, 20 deg above the table) and
from above at the side (90 deg around, 55 deg above). Run with Dexonomy's environment:

    python -m inference.grasp_target.render_candidates --targets DIR/targets.npz --dexonomy DEXONOMY_ROOT

writes ``DIR/candidates.png`` (panels labelled ``<label>: <template>``) and ``DIR/candidates.json`` (per label the
template and the row of targets.npz).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

from . import candidates

VIEW_PX = 360
COLUMNS = 5
LABEL_PX = 34
OBJECT_RGBA = (0.85, 0.55, 0.25, 1.0)
TABLE_RGBA = (0.55, 0.6, 0.65, 0.55)
ARROW_RGBA = (0.9, 0.1, 0.1, 1.0)
TABLE_HALF_SIZE_M = 0.25
ARROW_LENGTH_M = 0.12
VIEWS = (("robot side", 0.0, 20.0), ("above side", 90.0, 55.0))  # (caption, azimuth from the base [deg], elevation)


def scene_model(dexonomy: Path, vertices: np.ndarray, faces: np.ndarray, object_pose_base: np.ndarray):
    """The hand on a free joint (qpos[:7]: palm position, quaternion w x y z in the base frame), the object mesh at its
    pose, the table top around it and the arrow towards the FR3 base; all visual only."""
    import mujoco

    xml = dexonomy / "assets" / "hand" / "sharpa" / "right.xml"
    hand = mujoco.MjSpec.from_file(str(xml))
    for mesh in hand.meshes:
        mesh.file = os.path.join(os.path.dirname(xml), hand.meshdir, mesh.file)
    spec = mujoco.MjSpec()
    spec.worldbody.add_frame().attach_body(hand.body("right_hand_C_MC"), "", "").add_freejoint(name="palm")
    spec.add_mesh(name="object", uservert=vertices.astype(np.float32).ravel().tolist(),
                  userface=faces.astype(np.int32).ravel().tolist())
    x, y, z, w = object_pose_base[3:]
    visual = {"contype": 0, "conaffinity": 0}
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="object", pos=list(object_pose_base[:3]),
                            quat=[w, x, y, z], rgba=list(OBJECT_RGBA), **visual)
    centre = np.array([object_pose_base[0], object_pose_base[1], -0.002])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(centre),
                            size=[TABLE_HALF_SIZE_M, TABLE_HALF_SIZE_M, 0.002], rgba=list(TABLE_RGBA), **visual)
    object_points = object_pose_base[:3] + candidates.rotate(object_pose_base[3:], vertices)
    for start, end in arrow_segments(object_pose_base[:3], footprint_radius(object_points, object_pose_base[:3])):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*start, *end], size=[0.004, 0, 0],
                                rgba=list(ARROW_RGBA), **visual)
    model = spec.compile()
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    return model


def footprint_radius(points_base: np.ndarray, object_position_base: np.ndarray) -> float:
    """The object's largest horizontal extent [m] from its origin, base frame."""
    return float(np.linalg.norm(points_base[:, :2] - object_position_base[:2], axis=1).max())


def base_direction(object_position_base: np.ndarray) -> np.ndarray:
    """Unit vector on the table from the object towards the FR3 base (its origin)."""
    towards = -np.asarray(object_position_base[:2], dtype=float)
    return np.array([*(towards / np.linalg.norm(towards)), 0.0])


def arrow_segments(object_position_base: np.ndarray, radius: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shaft and head of the arrow on the table, from beside the object towards the base."""
    direction = base_direction(object_position_base)
    side = np.array([-direction[1], direction[0], 0.0])
    start = np.array([*object_position_base[:2], 0.003]) + (radius + 0.03) * direction
    tip = start + ARROW_LENGTH_M * direction
    head = tip - 0.035 * direction
    return [(start, tip), (tip, head + 0.02 * side), (tip, head - 0.02 * side)]


def view_direction(object_position_base: np.ndarray, azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """From the object towards the camera: the base direction turned by the azimuth about +z, raised by the
    elevation."""
    towards = base_direction(object_position_base)
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    turned = np.array([towards[0] * math.cos(a) - towards[1] * math.sin(a),
                       towards[0] * math.sin(a) + towards[1] * math.cos(a), 0.0])
    return math.cos(e) * turned + np.array([0.0, 0.0, math.sin(e)])


def render(targets: Path, dexonomy: Path, *, selected_rows: list[int] | None = None,
           pose_file: Path | None = None, output: Path | None = None, exact_count: bool = False) -> tuple[Path, list[dict]]:
    os.environ["MUJOCO_GL"] = "egl"
    import mujoco
    import trimesh
    from PIL import Image, ImageDraw, ImageFont

    with np.load(targets) as data:
        rows = {key: data[key] for key in ("grasp_type", "palm_position_object_m", "palm_quaternion_object_xyzw",
                                           "hand_qpos_grasp_rad", "normalisation_length_m", "mesh_path")}
    measured = json.loads((pose_file or Path(str(rows["mesh_path"])).parent / "object_pose.json").read_text())
    object_pose = np.array([*measured["position_m"], *measured["quaternion_xyzw"]], dtype=float)
    chosen = selected_rows
    if chosen is None:
        chosen = candidates.select(rows["grasp_type"], rows["palm_position_object_m"],
                                   rows["palm_quaternion_object_xyzw"], float(rows["normalisation_length_m"]),
                                   fill=exact_count)
    if exact_count and len(chosen) != candidates.COUNT:
        raise ValueError(f"need {candidates.COUNT} grasp candidates, found {len(chosen)}")
    mesh = trimesh.load(str(rows["mesh_path"]), force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    model = scene_model(dexonomy, vertices, np.asarray(mesh.faces), object_pose)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, VIEW_PX, VIEW_PX)
    joint_address = [model.joint(name).qposadr[0] for name in SHARPA_JOINT_NAMES]
    font = ImageFont.load_default(size=22)
    caption_font = ImageFont.load_default(size=16)
    object_points = object_pose[:3] + candidates.rotate(object_pose[3:], vertices)
    arrow_points = np.concatenate(arrow_segments(object_pose[:3], footprint_radius(object_points, object_pose[:3])))
    tiles, table = [], []
    for label, row in enumerate(chosen):
        position, (x, y, z, w) = candidates.in_base(object_pose, rows["palm_position_object_m"][row],
                                                    rows["palm_quaternion_object_xyzw"][row])
        data.qpos[:7] = [*position, w, x, y, z]
        data.qpos[joint_address] = rows["hand_qpos_grasp_rad"][row]
        mujoco.mj_kinematics(model, data)
        points = np.concatenate([object_points, data.xpos[1:], arrow_points])
        centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
        radius = np.linalg.norm(points - centre, axis=1).max() + 0.03
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = centre
        camera.distance = radius / math.sin(math.radians(model.vis.global_.fovy) / 2.0)
        views = []
        for caption, azimuth, elevation in VIEWS:
            direction = view_direction(object_pose[:3], azimuth, elevation)
            camera.azimuth = math.degrees(math.atan2(-direction[1], -direction[0]))
            camera.elevation = math.degrees(math.asin(-direction[2]))
            renderer.update_scene(data, camera)
            view = Image.fromarray(renderer.render())
            ImageDraw.Draw(view).text((6, VIEW_PX - 22), caption, fill="white", font=caption_font)
            views.append(view)
        template = str(rows["grasp_type"][row])
        tile = Image.new("RGB", (2 * VIEW_PX, VIEW_PX + LABEL_PX), "white")
        tile.paste(views[0], (0, LABEL_PX))
        tile.paste(views[1], (VIEW_PX, LABEL_PX))
        ImageDraw.Draw(tile).text((8, 4), f"{label}: {template}", fill="black", font=font)
        tiles.append(tile)
        table.append({"label": label, "template": template, "row": row})
    columns = min(COLUMNS, len(tiles))
    grid = Image.new("RGB", (columns * 2 * VIEW_PX + (columns - 1) * 6,
                             math.ceil(len(tiles) / columns) * (VIEW_PX + LABEL_PX + 6) - 6), "gray")
    for index, tile in enumerate(tiles):
        grid.paste(tile, ((index % columns) * (2 * VIEW_PX + 6), (index // columns) * (VIEW_PX + LABEL_PX + 6)))
    output = output or targets.parent
    image = output / "candidates.png"
    grid.save(image)
    (output / "candidates.json").write_text(json.dumps(
        {"targets": str(targets), "image": str(image), "object_pose_base": object_pose.tolist(), "candidates": table},
        indent=1))
    return image, table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--dexonomy", type=Path, required=True)
    parser.add_argument("--pose-file", type=Path, help="object pose JSON in the robot base frame")
    parser.add_argument("--output", type=Path, help="directory for candidates.png and candidates.json")
    parser.add_argument("--exact-count", action="store_true", help="select ten distinct rows or fail")
    args = parser.parse_args()
    image, table = render(args.targets.resolve(), args.dexonomy.resolve(), pose_file=args.pose_file,
                          output=args.output, exact_count=args.exact_count)
    print(json.dumps({"image": str(image), "candidates": table}), flush=True)


if __name__ == "__main__":
    main()
