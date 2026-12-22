"""The composed URDFs (inference/tools/build_fr3_sharpa_urdf.py) against the composed USDs the policy trained with:
every body's pose in fr3_link0 at random joint values, the bracket's mass, every mesh file present."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdPhysics  # noqa: E402

from manipulation.robots import fr3_sharpa_geometry as geometry  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
URDF_DIR = ROOT / "assets" / "fr3_sharpa" / "urdf"


def transform(rotation: np.ndarray, translation) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    return matrix


def axis_angle(axis, angle: float) -> np.ndarray:
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    c, s, t = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return axis_angle((0, 0, 1), yaw) @ axis_angle((0, 1, 0), pitch) @ axis_angle((1, 0, 0), roll)


def urdf_poses(path: Path, q: dict[str, float]) -> dict[str, np.ndarray]:
    robot = ET.parse(path).getroot()
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    poses: dict[str, np.ndarray] = {}

    def pose(link: str) -> np.ndarray:
        if link not in poses:
            if link not in joints:
                poses[link] = np.eye(4)
            else:
                j = joints[link]
                origin = j.find("origin")
                local = transform(rpy(*map(float, origin.get("rpy").split())), list(map(float, origin.get("xyz").split())))
                if j.get("type") == "revolute":
                    local = local @ transform(axis_angle(list(map(float, j.find("axis").get("xyz").split())),
                                                         q[j.get("name")]), (0, 0, 0))
                poses[link] = pose(j.find("parent").get("link")) @ local
        return poses[link]

    for link in robot.findall("link"):
        pose(link.get("name"))
    return poses


def usd_poses(path: Path, q: dict[str, float]) -> dict[str, np.ndarray]:
    stage = Usd.Stage.Open(str(path))
    joints = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        body0, body1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if body0 and body1:
            joints[body1[0].name] = prim

    def frame(prim, side: int) -> np.ndarray:
        j = UsdPhysics.Joint(prim)
        position = (j.GetLocalPos0Attr() if side == 0 else j.GetLocalPos1Attr()).Get()
        rotation = (j.GetLocalRot0Attr() if side == 0 else j.GetLocalRot1Attr()).Get()
        wxyz = (rotation.GetReal(), *rotation.GetImaginary())
        return transform(geometry.quat_wxyz_to_matrix(wxyz), tuple(position))

    poses: dict[str, np.ndarray] = {}

    def pose(body: str) -> np.ndarray:
        if body not in poses:
            if body not in joints:
                poses[body] = np.eye(4)
            else:
                prim = joints[body]
                motion = np.eye(4)
                if prim.IsA(UsdPhysics.RevoluteJoint):
                    axis = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[
                        UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()]
                    motion = transform(axis_angle(axis, q[prim.GetName()]), (0, 0, 0))
                parent = UsdPhysics.Joint(prim).GetBody0Rel().GetTargets()[0].name
                poses[body] = pose(parent) @ frame(prim, 0) @ motion @ np.linalg.inv(frame(prim, 1))
        return poses[body]

    for body in list(joints):
        pose(body)
    return poses


@pytest.mark.parametrize("adapter", sorted(geometry.S2_ADAPTER_MOUNTS))
def test_urdf_matches_usd(adapter: str) -> None:
    mount = geometry.S2_ADAPTER_MOUNTS[adapter]
    urdf = URDF_DIR / f"fr3_sharpa_{adapter}.urdf"
    robot = ET.parse(urdf).getroot()
    revolute = {j.get("name"): j.find("limit") for j in robot.findall("joint") if j.get("type") == "revolute"}
    assert len(revolute) == 7 + 22
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = {name: rng.uniform(float(limit.get("lower")), float(limit.get("upper"))) for name, limit in revolute.items()}
        expected, actual = usd_poses(ROOT / mount.usd, q), urdf_poses(urdf, q)
        common = sorted(set(expected) & set(actual))
        # The arm, the bracket, the palm and the hand's moving links (the USD merges the fixed pads into them).
        assert len(common) >= 8 + 1 + 24, common
        for body in common:
            np.testing.assert_allclose(actual[body][:3, 3], expected[body][:3, 3], atol=1e-5, err_msg=body)
            np.testing.assert_allclose(actual[body][:3, :3], expected[body][:3, :3], atol=1e-5, err_msg=body)

    bracket = robot.find(f"link[@name='{geometry.BRACKET_BODY_NAME}']/inertial/mass")
    assert float(bracket.get("value")) == pytest.approx(float(np.load(ROOT / mount.adapter)["mass_kg"]))
    for mesh in robot.iter("mesh"):
        assert (urdf.parent / mesh.get("filename")).is_file(), mesh.get("filename")
