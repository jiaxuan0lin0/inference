"""FR3 kinematics, the 90-degree L-bracket that carries the Sharpa hand, and the arm's joint/drive constants.

Pure Python (no Isaac Lab import) so the USD builder (scripts/functional_grasping/build_fr3_sharpa_asset.py), the reset
IK kernel and the robot configuration share one source.

Frames:
- FR3 joint frames are the USD's (assets/franka3/payloads/Physics/physics.usda): joint i connects link i-1 to link i
  at ``localPos0 / localRot0`` in link i-1; every child side is ``localPos1 = 0, localRot1 = FR3_CHILD_ROT_WXYZ``
  (Ry(-90 deg): the joint's X axis is link i's z axis). link8 (the flange face) is 0.107 m along link7's z.
- The bracket body is rigidly fixed to link8 with the identity transform; the palm ``right_hand_C_MC`` is fixed to the
  bracket at ``HAND_MOUNT`` (link8 -> C_MC, one parameterized transform plus the bracket's colliders; switching the
  constant to ``COAXIAL_MOUNT`` and rebuilding the USD gives the user's earlier coaxial mount). The default is the
  PLA bracket P4 S2 with its V3 AxialNut adapter (since 12-07; the no-tie-ears one before); the environment variable
  ``FR3_ADAPTER`` (train.py --fr3-adapter) selects another adapter of the same mount (``S2_ADAPTER_MOUNTS``; user
  12-02). The S2 transform (user 12-01, frozen): ``sweep_v2.mount(tilt_deg=90, tilt_dir="dorsal", standoff=0.045,
  lateral=-0.04405, palm_offset=0.0315)`` (logs/analysis/arm_reachability_20261119/sweep_v2.py): roll Rz(135 deg) about
  the flange axis; the hand's wrist interface 45 mm above the flange face and 44.05 mm off the flange axis toward the
  fingers; the palm normal (C_MC +x) along the flange axis (outward), the back of the hand toward the flange; C_MC
  31.5 mm along the hand axis from the interface. In the rolled frame F' (link8 rotated by Rz(135 deg)) the hand axis
  (C_MC +z, fingers) is -x'; C_MC sits at (-75.55, 0, 45) mm of F', 84.05 mm further along the hand axis than on the
  earlier L-bracket (lateral 0.04).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

FR3_JOINT_NAMES: tuple[str, ...] = tuple(f"fr3_joint{index}" for index in range(1, 8))
FR3_BASE_BODY_NAME = "fr3_link0"
FR3_FLANGE_BODY_NAME = "fr3_link8"
BRACKET_BODY_NAME = "sharpa_bracket"
# The arm's bodies in the composed robot (no hand body): link0 (the base) ... link8 (the flange) and the bracket.
FR3_ARM_BODY_NAMES: tuple[str, ...] = tuple(f"fr3_link{index}" for index in range(9)) + (BRACKET_BODY_NAME,)

# Self-collision (user 11-20: collision counts every link and the bracket). Franka's SRDF (franka_description 7aeeddc,
# robots/common/franka_arm.srdf.xacro) disables only adjacent and never-colliding link pairs; among link0..link7 these
# are (link8 has no collider here). Every other link pair collides, and the hand's and the bracket's bodies collide with
# every arm link except the bracket with link7: its base plate sits on link7's flange face (0.2 mm), bolted. The palm is
# the bracket's fixed-joint neighbour (PhysX filters jointed pairs).
FR3_SRDF_DISABLED_LINK_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (2, 6), (3, 4), (3, 5), (3, 6), (3, 7),
    (4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7),
)
FR3_SELF_COLLISION_LINK_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (a, b) for a in range(8) for b in range(a + 1, 8) if (a, b) not in FR3_SRDF_DISABLED_LINK_PAIRS)
BRACKET_FILTERED_LINKS: tuple[int, ...] = (7,)

# The project FR3 USD's (pre-system-image-5.9.0, conservative) joint limits [rad], converted from its degrees.
FR3_JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = tuple(
    (math.radians(low), math.radians(high))
    for low, high in (
        (-157.20242, 157.20242), (-102.19848, 102.19848), (-166.19786, 166.19786), (-174.29948, -8.697499),
        (-160.8006, 160.8006), (31.19755, 258.7993), (-172.79832, 172.79832),
    )
)
FR3_VELOCITY_LIMITS_RAD_S: tuple[float, ...] = (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)
# The position-dependent, directional joint velocity limit of the lab's libfranka 0.15.0 (rate_limiting.h
# computeUpperLimitsJointVelocity / computeLowerLimitsJointVelocity, the pre-5.9 system image's constants): toward the
# upper limit min(v_max, max(0, -offset + sqrt(max(0, gain (upper - q))))) - tolerance, mirrored toward the lower one
# (v_max: FR3_VELOCITY_LIMITS_RAD_S; tolerance kLimitEps, no packet loss on the FR3).
FR3_VELOCITY_ENVELOPE_OFFSET_RAD_S: tuple[float, ...] = (0.30, 0.20, 0.20, 0.30, 0.35, 0.35, 0.35)
FR3_VELOCITY_ENVELOPE_GAIN_RAD_S2: tuple[float, ...] = (12.0, 5.17, 7.00, 8.00, 34.0, 11.0, 34.0)
FR3_VELOCITY_ENVELOPE_UPPER_RAD: tuple[float, ...] = (2.75010, 1.79180, 2.90650, -0.1458, 2.81010, 4.52050, 3.01960)
FR3_VELOCITY_ENVELOPE_LOWER_RAD: tuple[float, ...] = (-2.750100, -1.791800, -2.906500, -3.048100, -2.810100, 0.54092,
                                                      -3.019600)
FR3_VELOCITY_ENVELOPE_TOLERANCE_RAD_S = 1.0e-3
FR3_EFFORT_LIMITS_NM: tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)

# The arm's joint PD: PhysX's implicit joint drive (user 12-01; SimToolReal's arm), stiffness [N m/rad] and damping
# [N m s/rad] per joint, the drive force within FR3_EFFORT_LIMITS_NM, the gravity compensation the joint effort
# (core/control/arm_actions.py). Calibrated 12-01 per joint: J2 / J4 / J6 raised so that a 0.5 kg object's palm sag is
# ~2-3 mm against the 1 cm tolerance; J1 / J3 / J5 the libfranka example values; D a damping ratio of ~1 at each joint's
# effective inertia (the hand + bracket and the armature included). Evidence: the main checkout's
# logs/analysis/fr3_s2mount_20261201/gain_probe/ (summary_pdm4.md, calib/joint_calib.json).
# Armature [kg m^2] (MuJoCo Menagerie FR3, identified in torque control); the joint friction the robot's compensation
# leaves, 0 N m nominally (Coulomb, static = dynamic, a PhysX torque; randomized per environment at startup,
# core/scene/arm_friction.py).
FR3_STIFFNESS_NM_RAD: tuple[float, ...] = (600.0, 1000.0, 600.0, 1000.0, 250.0, 450.0, 112.5)
FR3_DAMPING_NM_S_RAD: tuple[float, ...] = (64.0, 90.0, 62.0, 77.0, 11.2, 18.0, 6.8)
FR3_ARMATURE_KG_M2: tuple[float, ...] = (0.195, 0.195, 0.195, 0.195, 0.074, 0.074, 0.074)
FR3_FRICTION_NM: tuple[float, ...] = (0.0,) * 7

# USD joint frames (see the module docstring). Quaternions (w, x, y, z) as authored (float32).
_H = 0.49999997
FR3_JOINT_PARENT_POSITION_M: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.333), (0.0, 0.0, 0.0), (0.0, -0.316, 0.0), (0.0825, 0.0, 0.0), (-0.0825, 0.384, 0.0),
    (0.0, 0.0, 0.0), (0.088, 0.0, 0.0),
)
FR3_JOINT_PARENT_ROT_WXYZ: tuple[tuple[float, float, float, float], ...] = (
    (0.70710677, 0.0, -0.70710677, 0.0), (_H, -_H, -_H, _H), (_H, _H, -_H, -_H), (_H, _H, -_H, -_H),
    (_H, -_H, -_H, _H), (_H, _H, -_H, -_H), (_H, _H, -_H, -_H),
)
FR3_CHILD_ROT_WXYZ: tuple[float, float, float, float] = (0.70710677, 0.0, -0.70710677, 0.0)
FR3_FLANGE_OFFSET_M = 0.107

def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat_wxyz(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    sign = 1.0 if q[0] >= 0.0 else -1.0
    return tuple(sign * float(v) for v in q)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _tilted_mount(roll_deg: float, tilt_deg: float, standoff_m: float, lateral_m: float, palm_offset_m: float):
    """sweep_v2.mount with the dorsal tilt: roll Rz(roll) about the flange axis, the hand's interface at (lateral, 0,
    standoff) of the rolled frame, the hand tilted by +tilt about its -y axis (hand axis +z -> -x', palm normal +x ->
    +z'), C_MC ``palm_offset`` along the hand axis from the interface. Returns link8 -> C_MC (R, p)."""
    roll = _rot_z(math.radians(roll_deg))
    angle = math.radians(tilt_deg)
    c, s = math.cos(angle), math.sin(angle)
    tilt = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    rotation = roll @ tilt
    return rotation, roll @ np.array([lateral_m, 0.0, standoff_m]) + rotation @ np.array([0.0, 0.0, palm_offset_m])


@dataclass(frozen=True)
class HandMount:
    """One link8 -> palm mount: the rigid transform, and the bracket body's colliders (empty: no bracket body)."""

    name: str
    rotation: np.ndarray
    translation: np.ndarray
    # The plates' boxes (minimum, maximum corner) in the frame link8 rotated by Rz(roll_deg).
    plate_boxes_rolled: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...]
    # The plates' total mass [kg], spread uniformly over their boxes.
    plate_mass_kg: float
    roll_deg: float
    # The Sharpa connector parts between the interface and the palm, (name, minimum, maximum, mass) in the C_MC frame.
    sharpa_boxes_palm: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...]
    # A machined adapter instead of plates and collar: its data file (assets/fr3_sharpa/..., under the project root)
    # with each convex collider piece's vertices (link8, m) and hull triangles and the merged body's mass properties.
    adapter: str | None = None
    # The composed asset built for this mount (build_fr3_sharpa_asset.py), under the project root.
    usd: str = "assets/fr3_sharpa/fr3_sharpa_arm.usda"


# The PLA bracket P4 S2 (designer session functional-grasping-8d, user 12-01: "相对 S2 不要再做移动了"; the transform from
# logs/analysis/fr3_bracket_design_20261120/pla_interface_p4/alt_L2/mount_transform.json): the 90-degree dorsal pose of
# 11-19 with the hand moved 84.05 mm along its axis (lateral 0.04 -> -0.04405 m): C_MC at (53.42, -53.42, 45.0) mm in
# link8, link8 -> C_MC rotation wxyz (0.27059805, 0.65328148, -0.27059805, 0.65328148) (unchanged). One merged rigid body
# on link8 (the printed bracket, its hardware and the Sharpa wrist shell): its convex collider pieces and mass
# properties in assets/fr3_sharpa/fr3_w01_pla_p4_s2_notie_adapter.npz, converted by
# scripts/functional_grasping/convert_fr3_adapter.py from the no-tie-ears revision (user 12-01: only the four cable-tie
# ears removed, the palm-side shape and the transform unchanged; designer session functional-grasping-99,
# alt_L2/no_tie_ears/FR3_W01_PLA_P4_NoTie_physx.npz + _mass.json: 7 pieces x 48 vertices, 0.255103 kg).
# The hand is the bare hand from C_MC.
_S2_ROTATION, _S2_TRANSLATION = _tilted_mount(135.0, 90.0, 0.045, -0.04405, 0.0315)
S2_MOUNT = HandMount(
    name="w01_pla_p4_s2_notie_bracket_l90_dorsal_standoff45_lateral-44p05_palm31p5",
    rotation=_S2_ROTATION,
    translation=_S2_TRANSLATION,
    roll_deg=135.0,
    plate_boxes_rolled=(),
    plate_mass_kg=0.0,
    sharpa_boxes_palm=(),
    adapter="assets/fr3_sharpa/fr3_w01_pla_p4_s2_notie_adapter.npz",
)
# The same S2 transform with the newest adapter design (user 12-02: "最新的那个也放进来作为可切换，默认还是现在这个"): the
# two-piece V3 AxialNut - two cylinders and two side braces, the printed part bolted to the lab flange,
# M6 hex nuts pushed in axially, three M6 to the FR3 (user 12-01 round 9; designer
# logs/analysis/fr3_bracket_design_20261120/pla_interface_p4/round9_simple_cylinders.md). Converted by
# convert_fr3_adapter.py from alt_L2/flange_chain/two_piece_v3_cylinders/axial_nut_access/
# FR3_W01_PLA_P4_V3_AxialNut_physx.npz (the designer's default: the printed part, the lab flange 76 g and the Sharpa
# wrist_A 50.5 g, no fasteners - 0.323014 kg; with fasteners 0.398797 kg; 7 pieces of 48-56 vertices and <= 30
# polygons, within PhysX's GPU hull limit unchanged). Its own composed asset; the start table stays the no-tie-ears
# one (user 12-01 for a bracket change on the same mount: "支架换但是不必重跑他们的碰撞差不多"), the grasp heights are
# derived for it (derive_arm_grasp_heights.py, 12-07: the table-clearing raise and the z_ref exemption of the running
# adapter). On that table's kept near starts (12-02, logs/analysis/adapter_switch_20261202) it penetrates no object, but
# 12,971 of 905,312 (1.4 %, 2,031 targets) would put it more than 1 mm into the table (at most 13.8 mm; the no-tie-ears
# adapter none): the reset IK checks the running adapter's table clearance and the reset the posture rule
# (core/mdp/arm_start_posture.py), so those cells start from another IK solution or a hover cell. The training default
# since 12-07 (user: the counterbore print's collision is byte-identical, +0.3 g, mass ignored).
S2_V3_AXIALNUT_MOUNT = HandMount(
    name="w01_pla_p4_v3_axialnut_bracket_l90_dorsal_standoff45_lateral-44p05_palm31p5",
    rotation=_S2_ROTATION,
    translation=_S2_TRANSLATION,
    roll_deg=135.0,
    plate_boxes_rolled=(),
    plate_mass_kg=0.0,
    sharpa_boxes_palm=(),
    adapter="assets/fr3_sharpa/fr3_w01_pla_p4_v3_axialnut_adapter.npz",
    # The Newton composition (scripts/functional_grasping/build_fr3_sharpa_hifi_newton_asset.py): the same FR3, bracket
    # and mount transform, the hand converted from the official high-fidelity MJCF.
    usd="assets/fr3_sharpa/fr3_sharpa_hifi_newton.usda",
)
# The S2 mount's adapters by the name FR3_ADAPTER takes; every process of a run (the training workers, the offline
# table and asset tools) reads the same variable.
S2_ADAPTER_MOUNTS = {"notie": S2_MOUNT, "v3_axialnut": S2_V3_AXIALNUT_MOUNT}
# The coaxial mount of the user's earlier composed asset (assets/franka_sharpa/fr3_sharpa.usd): link8 -> flange
# Rz(15 deg), flange -> wrist Rz(120 deg), wrist -> C_MC 0.029 m along the flange axis; no bracket plates, only the
# Sharpa wrist collar.
COAXIAL_MOUNT = HandMount(
    name="coaxial_fr3_sharpa_usd",
    rotation=_rot_z(math.radians(135.0)),
    translation=np.array([0.0, 0.0, 0.029]),
    roll_deg=135.0,
    plate_boxes_rolled=(),
    plate_mass_kg=0.0,
    sharpa_boxes_palm=(("sharpa_wrist", (-0.0165, -0.0165, -0.029), (0.0165, 0.0165, -0.0005), 0.0665),),
)
# THE mount of the composed asset, the IK and the contracts: FR3_ADAPTER's (default "v3_axialnut" since 12-07; the
# no-tie-ears "notie" the earlier FR3 runs trained with).
HAND_MOUNT = S2_ADAPTER_MOUNTS[os.environ.get("FR3_ADAPTER", "v3_axialnut")]
PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def adapter_pieces() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The adapter's convex collider pieces (name, vertices in link8 [m], hull triangles), or none."""
    if HAND_MOUNT.adapter is None:
        return []
    with np.load(PROJECT_ROOT / HAND_MOUNT.adapter, allow_pickle=False) as data:
        return [(str(name), np.array(data[f"{name}_vertices_link8_m"]), np.array(data[f"{name}_triangles"]))
                for name in data["pieces"]]


def rolled_flange_rotation() -> np.ndarray:
    """link8 -> the mount's rolled flange frame."""
    return _rot_z(math.radians(HAND_MOUNT.roll_deg))


def mount_transform() -> tuple[np.ndarray, np.ndarray]:
    """link8 -> C_MC as (R, p), float64 (the S2 bracket: equal to sweep_v2.mount(90, "dorsal", 0.045, lateral=-0.04405,
    palm_offset=0.0315))."""
    return HAND_MOUNT.rotation.copy(), HAND_MOUNT.translation.copy()


def fr3_forward_kinematics(q) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    """Link poses (R, p) of links 1..7 and link8 in the link0 frame from the USD joint frames, float64."""
    child = quat_wxyz_to_matrix(FR3_CHILD_ROT_WXYZ)
    rotation, position = np.eye(3), np.zeros(3)
    links = []
    for index in range(7):
        position = position + rotation @ np.asarray(FR3_JOINT_PARENT_POSITION_M[index])
        rotation = rotation @ quat_wxyz_to_matrix(FR3_JOINT_PARENT_ROT_WXYZ[index]) @ _rot_x(float(q[index])) @ child.T
        links.append((rotation.copy(), position.copy()))
    flange = (rotation.copy(), position + rotation @ np.array([0.0, 0.0, FR3_FLANGE_OFFSET_M]))
    return links, flange


def palm_pose_in_base(q) -> tuple[np.ndarray, np.ndarray]:
    """C_MC pose (R, p) in the link0 frame."""
    _, (rotation, position) = fr3_forward_kinematics(q)
    mount_rotation, mount_translation = mount_transform()
    return rotation @ mount_rotation, position + rotation @ mount_translation


def bracket_boxes_link8() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Every bracket collider (the plates and the Sharpa connector) as (name, center in link8 [m], rotation link8 <-
    box, size [m], mass [kg]): the composed asset's colliders and the reset IK's table clearance."""
    roll = rolled_flange_rotation()
    mount_rotation, mount_translation = mount_transform()
    boxes = []
    volume = sum(float(np.prod(np.subtract(high, low))) for _, low, high in HAND_MOUNT.plate_boxes_rolled)
    for name, low, high in HAND_MOUNT.plate_boxes_rolled:
        low, high = np.asarray(low), np.asarray(high)
        size = high - low
        boxes.append((name, roll @ (0.5 * (low + high)), roll, size,
                      HAND_MOUNT.plate_mass_kg * float(np.prod(size)) / volume))
    for name, low, high, mass in HAND_MOUNT.sharpa_boxes_palm:
        low, high = np.asarray(low), np.asarray(high)
        boxes.append((name, mount_translation + mount_rotation @ (0.5 * (low + high)), mount_rotation, high - low,
                      mass))
    return boxes


def bracket_polytopes_link8() -> list[tuple[str, np.ndarray, list[list[int]]]]:
    """Every bracket collider as a convex polytope (name, vertices in link8 [m], faces as vertex index lists): the boxes
    of ``bracket_boxes_link8`` and the adapter's pieces - the reset IK's table clearance and self collision."""
    corners = np.array([[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
    # Corner i has bits (x, y, z); the faces -x, +x, -y, +y, -z, +z, each counter-clockwise from outside.
    box_faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]
    shapes = [(name, center + (corners * size) @ rotation.T, box_faces)
              for name, center, rotation, size, _ in bracket_boxes_link8()]
    shapes += [(name, vertices, [list(triangle) for triangle in triangles])
               for name, vertices, triangles in adapter_pieces()]
    return shapes


def bracket_mass_properties() -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Mass [kg], center of mass in link8 [m], principal moments [kg m^2] and the principal axes (columns, link8): an
    adapter's delivered values, else the boxes'."""
    if HAND_MOUNT.adapter is not None:
        with np.load(PROJECT_ROOT / HAND_MOUNT.adapter, allow_pickle=False) as data:
            mass, com = float(data["mass_kg"]), np.array(data["com_link8_m"])
            moments, axes = np.linalg.eigh(np.array(data["inertia_about_com_link8_kg_m2"]))
        if np.linalg.det(axes) < 0.0:
            axes[:, 0] = -axes[:, 0]
        return mass, com, moments, axes
    boxes = [(mass, center, rotation, mass / 12.0 * np.diag([size[1] ** 2 + size[2] ** 2, size[0] ** 2 + size[2] ** 2,
                                                             size[0] ** 2 + size[1] ** 2]))
             for _, center, rotation, size, mass in bracket_boxes_link8()]
    mass = sum(box[0] for box in boxes)
    com = sum(box[0] * box[1] for box in boxes) / mass
    inertia = np.zeros((3, 3))
    for box_mass, center, rotation, local in boxes:
        offset = center - com
        inertia += rotation @ local @ rotation.T + box_mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0.0:
        axes[:, 0] = -axes[:, 0]
    return mass, com, moments, axes


__all__ = [
    "BRACKET_BODY_NAME",
    "BRACKET_FILTERED_LINKS",
    "COAXIAL_MOUNT",
    "HAND_MOUNT",
    "HandMount",
    "S2_ADAPTER_MOUNTS",
    "S2_MOUNT",
    "S2_V3_AXIALNUT_MOUNT",
    "FR3_ARMATURE_KG_M2",
    "FR3_ARM_BODY_NAMES",
    "FR3_BASE_BODY_NAME",
    "FR3_CHILD_ROT_WXYZ",
    "FR3_DAMPING_NM_S_RAD",
    "FR3_EFFORT_LIMITS_NM",
    "FR3_FLANGE_BODY_NAME",
    "FR3_FLANGE_OFFSET_M",
    "FR3_FRICTION_NM",
    "FR3_JOINT_LIMITS_RAD",
    "FR3_JOINT_NAMES",
    "FR3_JOINT_PARENT_POSITION_M",
    "FR3_JOINT_PARENT_ROT_WXYZ",
    "FR3_SELF_COLLISION_LINK_PAIRS",
    "FR3_SRDF_DISABLED_LINK_PAIRS",
    "FR3_STIFFNESS_NM_RAD",
    "FR3_VELOCITY_ENVELOPE_GAIN_RAD_S2",
    "FR3_VELOCITY_ENVELOPE_LOWER_RAD",
    "FR3_VELOCITY_ENVELOPE_OFFSET_RAD_S",
    "FR3_VELOCITY_ENVELOPE_TOLERANCE_RAD_S",
    "FR3_VELOCITY_ENVELOPE_UPPER_RAD",
    "FR3_VELOCITY_LIMITS_RAD_S",
    "bracket_boxes_link8",
    "bracket_mass_properties",
    "adapter_pieces",
    "bracket_polytopes_link8",
    "fr3_forward_kinematics",
    "matrix_to_quat_wxyz",
    "mount_transform",
    "palm_pose_in_base",
    "quat_wxyz_to_matrix",
    "rolled_flange_rotation",
]
