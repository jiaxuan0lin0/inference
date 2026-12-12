"""Build the composed FR3 + bracket + Sharpa Wave (right) URDF, one per hand adapter.

    python -m inference.tools.build_fr3_sharpa_urdf [--franka-description DIR]

Writes assets/fr3_sharpa/urdf/fr3_sharpa_<adapter>.urdf (adapters: manipulation.robots.fr3_sharpa_geometry
S2_ADAPTER_MOUNTS - ``v3_axialnut`` the deployed checkpoint's and the real robot's, ``notie`` the earlier runs') and
every mesh they use under assets/fr3_sharpa/urdf/meshes: the directory is self-contained (mesh paths relative to the
URDF file), copy it as is.

- FR3: frankarobotics/franka_description @7aeeddc (Apache-2.0): kinematics, inertials, meshes. Link and joint names,
  joint limits, velocity and effort limits: the training's (fr3_sharpa_geometry: the pre-5.9 system image limits).
- Bracket ``sharpa_bracket``: fixed to fr3_link8 with the identity; its mesh the adapter's convex pieces, its mass
  properties the adapter file's (assets/fr3_sharpa/fr3_w01_pla_p4_*_adapter.npz, without fasteners).
- Hand: assets/sharpa_wave/wave_01/right_sharpa_wave/right_sharpa_wave.urdf, its root ``right_hand_C_MC`` fixed to the
  bracket at the mount transform (link8 -> C_MC), as the composed USD (assets/fr3_sharpa/fr3_sharpa_arm*.usda).

Check against the composed USD: tests/inference/test_fr3_sharpa_urdf.py.
"""

from __future__ import annotations

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
import yaml

from manipulation.robots import fr3_sharpa_geometry as geometry

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "fr3_sharpa" / "urdf"
HAND_DIR = ROOT / "assets" / "sharpa_wave" / "wave_01" / "right_sharpa_wave"
FRANKA_DESCRIPTION = ROOT / "third_party" / "franka_description"
FRANKA_COMMIT = "7aeeddc"


def fmt(values) -> str:
    return " ".join(f"{float(v):.10g}" for v in values)


def rpy_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """URDF rpy (fixed-axis X, Y, Z: R = Rz(yaw) Ry(pitch) Rx(roll))."""
    pitch = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        roll, yaw = math.atan2(m[2, 1], m[2, 2]), math.atan2(m[1, 0], m[0, 0])
    else:
        roll, yaw = math.atan2(-m[1, 2], m[1, 1]), 0.0
    return roll, pitch, yaw


def inertial(parent: ET.Element, mass: float, com, inertia: np.ndarray) -> None:
    element = ET.SubElement(parent, "inertial")
    ET.SubElement(element, "origin", xyz=fmt(com), rpy="0 0 0")
    ET.SubElement(element, "mass", value=f"{mass:.10g}")
    i = inertia
    ET.SubElement(element, "inertia", ixx=f"{i[0, 0]:.10g}", ixy=f"{i[0, 1]:.10g}", ixz=f"{i[0, 2]:.10g}",
                  iyy=f"{i[1, 1]:.10g}", iyz=f"{i[1, 2]:.10g}", izz=f"{i[2, 2]:.10g}")


def mesh_link(robot: ET.Element, name: str, visual: str | None, collision: str | None) -> ET.Element:
    link = ET.SubElement(robot, "link", name=name)
    for tag, filename in (("visual", visual), ("collision", collision)):
        if filename:
            ET.SubElement(ET.SubElement(ET.SubElement(link, tag), "geometry"), "mesh", filename=filename)
    return link


def joint(robot: ET.Element, name: str, kind: str, parent: str, child: str, xyz, rpy) -> ET.Element:
    element = ET.SubElement(robot, "joint", name=name, type=kind)
    ET.SubElement(element, "origin", xyz=fmt(xyz), rpy=fmt(rpy))
    ET.SubElement(element, "parent", link=parent)
    ET.SubElement(element, "child", link=child)
    return element


def add_fr3(robot: ET.Element, franka: Path) -> None:
    kinematics = yaml.safe_load((franka / "robots/fr3/kinematics.yaml").read_text())
    inertials = yaml.safe_load((franka / "robots/fr3/inertials.yaml").read_text())
    for index in range(8):
        name = f"link{index}"
        link = mesh_link(robot, f"fr3_{name}", f"meshes/fr3/visual/{name}.dae", f"meshes/fr3/collision/{name}.stl")
        spec = inertials[name]
        i = spec["inertia"]
        inertia = np.array([[i["xx"], i["xy"], i["xz"]], [i["xy"], i["yy"], i["yz"]], [i["xz"], i["yz"], i["zz"]]])
        inertial(link, float(spec["mass"]), [float(v) for v in str(spec["origin"]["xyz"]).split()], inertia)
    ET.SubElement(robot, "link", name="fr3_link8")
    for index in range(1, 9):
        k = kinematics[f"joint{index}"]["kinematic"]
        xyz, rpy = (k["x"], k["y"], k["z"]), (k["roll"], k["pitch"], k["yaw"])
        if index == 8:
            joint(robot, "fr3_joint8", "fixed", "fr3_link7", "fr3_link8", xyz, rpy)
            continue
        element = joint(robot, f"fr3_joint{index}", "revolute", f"fr3_link{index - 1}", f"fr3_link{index}", xyz, rpy)
        ET.SubElement(element, "axis", xyz="0 0 1")
        low, high = geometry.FR3_JOINT_LIMITS_RAD[index - 1]
        ET.SubElement(element, "limit", lower=f"{low:.10g}", upper=f"{high:.10g}",
                      effort=f"{geometry.FR3_EFFORT_LIMITS_NM[index - 1]:.10g}",
                      velocity=f"{geometry.FR3_VELOCITY_LIMITS_RAD_S[index - 1]:.10g}")


def add_bracket(robot: ET.Element, mount: geometry.HandMount, mesh_dir: Path, adapter: str) -> None:
    data = np.load(ROOT / mount.adapter)
    pieces = [trimesh.Trimesh(data[f"{p}_vertices_link8_m"], data[f"{p}_triangles"], process=False)
              for p in data["pieces"]]
    mesh_file = f"meshes/bracket/{adapter}.stl"
    trimesh.util.concatenate(pieces).export(mesh_dir.parent / mesh_file)
    link = mesh_link(robot, geometry.BRACKET_BODY_NAME, mesh_file, mesh_file)
    inertial(link, float(data["mass_kg"]), data["com_link8_m"], data["inertia_about_com_link8_kg_m2"])
    joint(robot, "sharpa_bracket_joint", "fixed", "fr3_link8", geometry.BRACKET_BODY_NAME, (0, 0, 0), (0, 0, 0))
    joint(robot, "sharpa_mount_joint", "fixed", geometry.BRACKET_BODY_NAME, "right_hand_C_MC",
          mount.translation, rpy_from_matrix(mount.rotation))


def add_hand(robot: ET.Element, mesh_dir: Path) -> None:
    hand = ET.parse(HAND_DIR / "right_sharpa_wave.urdf").getroot()
    prefix = "package://right_sharpa_wave/meshes/"
    for element in hand:
        if element.tag not in ("link", "joint"):
            continue
        for mesh in element.iter("mesh"):
            name = mesh.get("filename").removeprefix(prefix)
            shutil.copy(HAND_DIR / "meshes" / name, mesh_dir / "sharpa_wave" / name)
            mesh.set("filename", f"meshes/sharpa_wave/{name}")
        robot.append(element)


def build(adapter: str, franka: Path) -> Path:
    mount = geometry.S2_ADAPTER_MOUNTS[adapter]
    robot = ET.Element("robot", name=f"fr3_sharpa_{adapter}")
    robot.append(ET.Comment(
        f" Generated by inference/tools/build_fr3_sharpa_urdf.py: FR3 (franka_description @{FRANKA_COMMIT}, training "
        f"joint limits) + bracket {mount.name} + right Sharpa Wave. Do not edit. "))
    add_fr3(robot, franka)
    add_bracket(robot, mount, OUT / "meshes", adapter)
    add_hand(robot, OUT / "meshes")
    ET.indent(robot, "  ")
    path = OUT / f"fr3_sharpa_{adapter}.urdf"
    path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(robot, encoding="unicode") + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--franka-description", type=Path, default=FRANKA_DESCRIPTION,
                        help=f"a frankarobotics/franka_description checkout at {FRANKA_COMMIT}")
    args = parser.parse_args()
    franka = args.franka_description
    shutil.rmtree(OUT / "meshes", ignore_errors=True)
    for kind in ("visual", "collision"):
        shutil.copytree(franka / "meshes" / "robots" / "fr3" / kind, OUT / "meshes" / "fr3" / kind)
    for name in ("LICENSE", "NOTICE"):
        shutil.copy(franka / name, OUT / "meshes" / "fr3" / name)
    (OUT / "meshes" / "sharpa_wave").mkdir()
    for name in ("LICENSE.txt", "NOTICE.txt"):
        shutil.copy(HAND_DIR.parents[1] / name, OUT / "meshes" / "sharpa_wave" / name)
    (OUT / "meshes" / "bracket").mkdir()
    for adapter in geometry.S2_ADAPTER_MOUNTS:
        print(build(adapter, franka).relative_to(ROOT))


if __name__ == "__main__":
    main()
