"""Typed views of the IsaacLab exports (``static.pt`` of export_isaac.py, ``objects.pt`` of export_objects.py), read
without Kit: the robot's kinematic tree, inertials, joints, cooked hulls, materials and visuals; the table; every object.

Frames and conventions: positions in m; quaternions in this module are MuJoCo's (w, x, y, z) unless a name says xyzw
(IsaacLab data); a body's ``pos`` / ``quat`` is its pose in its parent at q = 0 (USD joint frames: T_parent_child =
T(localPos0, localRot0) T(localPos1, localRot1)^-1); hinge / slide axes and anchors are in the child frame; inertia
tensors are about the COM in the body's axes; hull vertices are in the body frame (the cooked convex in the prim frame
times the prim -> body transform, scale included). ``Hull.piece`` is the hull-piece id the engine reports in contacts
(usd_export.collision_inventory: per body, prim order then convex order).
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# The PhysX friction / restitution combine modes, by priority (the pair takes the higher one's rule).
COMBINE_PRIORITY = {"average": 0, "min": 1, "multiply": 2, "max": 3}


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat_wxyz(m) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def xyzw_to_wxyz(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate((q[..., 3:], q[..., :3]), axis=-1)


def wxyz_to_xyzw(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate((q[..., 1:], q[..., :1]), axis=-1)


def usd_quat_wxyz(value) -> np.ndarray:
    """A USD GfQuat attribute as exported (list (real, i, j, k) or its string)."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=np.float64)
    return np.asarray(ast.literal_eval(str(value)), dtype=np.float64)


def rigid_from_usd_row(matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """USD row-vector 4x4 -> rotation R (column convention, scale removed), translation t, per-axis scale."""
    m = np.asarray(matrix, dtype=np.float64)
    linear = m[:3, :3].T
    scale = np.linalg.norm(linear, axis=0)
    u, _, vt = np.linalg.svd(linear / scale)
    return u @ vt, m[3, :3].copy(), scale


@dataclass(frozen=True)
class Material:
    """A physics material: PhysX coefficients, combine modes and compliant-contact spring (0: rigid)."""
    static_friction: float = 0.5
    dynamic_friction: float = 0.5
    restitution: float = 0.0
    friction_combine: str = "average"
    restitution_combine: str = "average"
    compliant_stiffness: float = 0.0
    compliant_damping: float = 0.0
    compliant_acceleration_spring: bool = False
    path: str = ""

    @classmethod
    def from_attributes(cls, attributes: dict | None, path: str = "", default: "Material | None" = None):
        base = default or cls()
        if not attributes:
            return base
        get = attributes.get
        return cls(static_friction=float(get("physics:staticFriction", base.static_friction)),
                   dynamic_friction=float(get("physics:dynamicFriction", base.dynamic_friction)),
                   restitution=float(get("physics:restitution", base.restitution)),
                   # An unauthored combine mode reads None: PhysX's default (the base material's).
                   friction_combine=str(get("physxMaterial:frictionCombineMode") or base.friction_combine),
                   restitution_combine=str(get("physxMaterial:restitutionCombineMode") or base.restitution_combine),
                   compliant_stiffness=float(get("physxMaterial:compliantContactStiffness", 0.0) or 0.0),
                   compliant_damping=float(get("physxMaterial:compliantContactDamping", 0.0) or 0.0),
                   compliant_acceleration_spring=bool(get("physxMaterial:compliantContactAccelerationSpring", False)),
                   path=path)


def combine(a: float, b: float, mode_a: str, mode_b: str) -> float:
    """PhysX's combine of two material coefficients: the higher-priority mode of the two."""
    mode = max((mode_a, mode_b), key=lambda m: COMBINE_PRIORITY[m])
    return {"average": 0.5 * (a + b), "min": min(a, b), "multiply": a * b, "max": max(a, b)}[mode]


@dataclass
class Hull:
    piece: int
    vertices: np.ndarray            # (V, 3) body frame
    material: Material
    contact_offset: float
    rest_offset: float
    source: str                     # collision prim path


@dataclass
class Box:
    piece: int
    half: np.ndarray                # (3,)
    pos: np.ndarray                 # body frame
    quat: np.ndarray                # wxyz, body frame
    material: Material
    contact_offset: float
    rest_offset: float
    source: str


@dataclass
class Visual:
    points: np.ndarray              # (V, 3) float32, body frame
    triangles: np.ndarray           # (F, 3) int32
    rgb: np.ndarray                 # (3,)


@dataclass
class JointAsset:
    name: str
    kind: str                       # "hinge" | "slide" | "fixed"
    axis: np.ndarray                # child frame
    anchor: np.ndarray              # child frame
    range: np.ndarray               # (2,) hard limits as PhysX holds them
    armature: float
    friction: float                 # PhysX static friction effort [N m]
    dynamic_friction: float
    viscous_friction: float
    max_velocity: float
    max_force: float


@dataclass
class BodyAsset:
    name: str
    parent: str | None              # None: welded to the world at the robot root pose
    pos: np.ndarray
    quat: np.ndarray                # wxyz
    joint: JointAsset | None        # None or kind "fixed": welded to the parent
    mass: float
    com: np.ndarray
    inertia: np.ndarray             # (3, 3) about the COM, body axes
    hulls: list = field(default_factory=list)     # Hull | Box
    visuals: list = field(default_factory=list)   # Visual
    gravity: bool = True


@dataclass
class ObjectAsset:
    key: str
    scale: float
    mass: float
    com: np.ndarray
    inertia: np.ndarray             # (3, 3) about the COM, object frame
    hulls: list
    visual: Visual | None
    volume_m3: float | None
    source: str


@dataclass
class TableAsset:
    half: np.ndarray
    pos: np.ndarray
    quat: np.ndarray                # wxyz
    material: Material
    contact_offset: float
    rest_offset: float


class SceneAssets:
    """Everything physical the MuJoCo scene needs, from ``static.pt`` (+ optional ``objects.pt``)."""

    def __init__(self, static: dict, objects: dict | None = None, hand_modes: str | Path | None = None):
        """``hand_modes``: the hand modes' JSON (evalbench.assets.hand_modes; None: its DEFAULT_PATH)."""
        from evalbench.assets import hand_modes as HM

        self.raw = static
        self.hand_modes_path = Path(hand_modes) if hand_modes is not None else HM.DEFAULT_PATH
        self.extra_objects = dict(objects["objects"]) if objects else {}
        sim = static.get("sim_cfg") or {}
        default = (sim.get("physics_material") or {}) if isinstance(sim, dict) else {}
        self.default_material = Material(float(default.get("static_friction", 0.5)),
                                         float(default.get("dynamic_friction", 0.5)),
                                         float(default.get("restitution", 0.0)),
                                         str(default.get("friction_combine_mode") or "average"),
                                         str(default.get("restitution_combine_mode") or "average"))
        self.physics_dt = float(static["physics_dt"])
        self.decimation = int(static["decimation"])
        robot = static["robot"]
        self.joint_names = list(robot["joint_names"])           # IsaacLab / PhysX dof order
        self.body_names = list(robot["body_names"])
        self.root_pose_xyzw = np.asarray(robot["data"]["default_root_pose"], dtype=np.float64)
        self.bodies = self._robot_bodies()
        self.table = self._table()
        self.arm_action = static["arm_action"]
        # The bodies whose table forces the task state samples (robot body indices, its order: the hand's, then the arm /
        # bracket's).
        self.table_force_bodies = [int(b) for b in static["table_force_bodies"]["body_ids"]]
        self.hand_action = static["hand_action"]
        self.sensors = static["sensors"]
        self.actuators = robot["actuators"]
        self.filtered_pairs = self._filtered_pairs()
        self.gravity = self._gravity()
        self._hand_modes: dict = {}

    def hand_mode(self, mode: str) -> dict:
        """The hand's actuation mode (evalbench.assets.hand_modes): per hand joint in canonical order (22,) the drive
        ``stiffness`` / ``damping``, ``effort_limit``, ``armature`` and ``friction`` [N m]. ``mit``: this export's
        resolved values (the training's hand); ``angle``: the hand-modes JSON (the official angle-mode USD's)."""
        from evalbench.assets import hand_modes as HM

        if mode not in HM.HAND_MODES:
            raise ValueError(f"A hand mode is one of {HM.HAND_MODES}, got {mode!r}.")
        if mode not in self._hand_modes:
            self._hand_modes[mode] = HM.static_mit(self.raw) if mode == "mit" else HM.load(self.hand_modes_path)
        return self._hand_modes[mode]

    # -- robot ------------------------------------------------------------------------------------------------------
    def _material(self, record: dict) -> Material:
        return Material.from_attributes(record.get("material"), record.get("material_path", ""), self.default_material)

    def _shapes(self, records: list[dict], body_frame=True) -> dict[str, list]:
        """Hulls / boxes per body name from collision records (enabled colliders only)."""
        out: dict[str, list] = {}
        for record in records:
            if not record.get("collision_enabled", True):
                continue
            body = record["body"].split("/")[-1] if record["body"] else None
            r_body, t_body, _ = rigid_from_usd_row(record["body_world"])
            prim_world = np.asarray(record["prim_world"], dtype=np.float64)
            material = self._material(record)
            offsets = (float(record.get("contact_offset") or 0.0), float(record.get("rest_offset") or 0.0))
            shapes = out.setdefault(body, [])
            if record["type"] == "Cube":
                r, t, scale = rigid_from_usd_row(np.asarray(record["prim_to_body"]))
                shapes.append(Box(record["pieces"][0], 0.5 * float(record["cube_size"]) * scale, t,
                                  matrix_to_quat_wxyz(r), material, *offsets, record["path"]))
                continue
            if record["type"] != "Mesh":
                raise ValueError(f"Collision prim type {record['type']} at {record['path']} is not mapped.")
            for piece, convex in zip(record["pieces"], record["cooked_convexes"]):
                v = np.asarray(convex["vertices"], dtype=np.float64)
                world = (np.c_[v, np.ones(len(v))] @ prim_world)[:, :3]
                shapes.append(Hull(piece, (world - t_body) @ r_body, material, *offsets, record["path"]))
        return out

    def _inertial(self, label: str, body_index: int, env_id: int = 0):
        """(mass, COM (3,), inertia (3, 3) about the COM in the body axes) from the PhysX view (module docstring)."""
        view = self.raw[label]["physx_view"]
        mass = float(np.asarray(view["get_masses"])[env_id].reshape(-1)[body_index])
        inertia = np.asarray(view["get_inertias"], dtype=np.float64)[env_id].reshape(-1, 3, 3)[body_index]
        com = np.asarray(view["get_coms"], dtype=np.float64)[env_id].reshape(-1, 7)[body_index]
        return mass, com[:3].copy(), 0.5 * (inertia + inertia.T)

    def _robot_bodies(self) -> list[BodyAsset]:
        static = self.raw
        data = static["robot"]["data"]
        view = static["robot"]["physx_view"]
        shapes = self._shapes(static["collisions"]["robot"])
        visuals = static.get("visuals", {}).get("robot", {})
        names = self.joint_names
        limits = np.asarray(data["joint_pos_limits"], dtype=np.float64)
        armature = np.asarray(data["joint_armature"], dtype=np.float64)
        friction = np.asarray(data["joint_friction_coeff"], dtype=np.float64)
        dynamic = np.asarray(data.get("joint_dynamic_friction_coeff", np.zeros(len(names))), dtype=np.float64)
        viscous = np.asarray(data.get("joint_viscous_friction_coeff", np.zeros(len(names))), dtype=np.float64)
        max_velocity = np.asarray(view.get("get_dof_max_velocities", np.full((1, len(names)), np.inf)),
                                  dtype=np.float64).reshape(-1, len(names))[0]
        max_force = np.asarray(view.get("get_dof_max_forces", np.full((1, len(names)), np.inf)),
                               dtype=np.float64).reshape(-1, len(names))[0]
        gravity_off = np.asarray(view.get("get_disable_gravities", np.zeros((1, len(self.body_names)))),
                                 dtype=np.float64).reshape(-1, len(self.body_names))[0]
        children: dict[str, list[tuple[str, dict]]] = {}
        root = None
        for path, joint in static["usd_joints"].items():
            if not joint["body1"]:
                continue
            child = joint["body1"][0].split("/")[-1]
            if not joint["body0"]:
                root = child
                continue
            parent = joint["body0"][0].split("/")[-1]
            if parent not in self.body_names or child not in self.body_names:
                continue
            children.setdefault(parent, []).append((child, dict(joint, name=path.split("/")[-1])))
        if root is None or root not in self.body_names:
            root = self.body_names[0]
        out: list[BodyAsset] = []
        root_index = self.body_names.index(root)
        mass, com, inertia = self._inertial("robot", root_index)
        out.append(BodyAsset(root, None, self.root_pose_xyzw[:3].copy(), xyzw_to_wxyz(self.root_pose_xyzw[3:]), None,
                             mass, com, inertia, shapes.get(root, []), self._visuals(visuals.get(root, [])),
                             not bool(gravity_off[root_index])))
        stack = [root]
        while stack:
            parent = stack.pop(0)
            for child, joint in children.get(parent, []):
                a = joint["attributes"]
                p0, p1 = np.asarray(a["physics:localPos0"], float), np.asarray(a["physics:localPos1"], float)
                r0 = quat_wxyz_to_matrix(usd_quat_wxyz(a["physics:localRot0"]))
                r1 = quat_wxyz_to_matrix(usd_quat_wxyz(a["physics:localRot1"]))
                r_pc = r0 @ r1.T
                t_pc = p0 - r_pc @ p1
                kind = ("hinge" if "Revolute" in joint["type"] else "slide" if "Prismatic" in joint["type"]
                        else "fixed")
                asset = None
                if kind == "fixed":
                    asset = JointAsset(joint["name"], "fixed", np.zeros(3), np.zeros(3), np.zeros(2), 0, 0, 0, 0, 0, 0)
                else:
                    k = names.index(joint["name"])
                    axis = r1 @ {"X": np.eye(3)[0], "Y": np.eye(3)[1], "Z": np.eye(3)[2]}[a["physics:axis"]]
                    asset = JointAsset(joint["name"], kind, axis, p1, limits[k].copy(), float(armature[k]),
                                       float(friction[k]), float(dynamic[k]), float(viscous[k]),
                                       float(max_velocity[k]), float(max_force[k]))
                index = self.body_names.index(child)
                mass, com, inertia = self._inertial("robot", index)
                out.append(BodyAsset(child, parent, t_pc, matrix_to_quat_wxyz(r_pc), asset, mass, com, inertia,
                                     shapes.get(child, []), self._visuals(visuals.get(child, [])),
                                     not bool(gravity_off[index])))
                stack.append(child)
        missing = set(self.body_names) - {b.name for b in out}
        if missing:
            raise ValueError(f"Robot bodies outside the USD joint tree: {sorted(missing)}.")
        return out

    @staticmethod
    def _visuals(entries: list[dict]) -> list[Visual]:
        return [Visual(np.asarray(e["points"], np.float32), np.asarray(e["triangles"], np.int32),
                       np.asarray(e["rgb"], np.float32)) for e in entries]

    def _filtered_pairs(self) -> set[frozenset]:
        out = set()
        for path, rels in (self.raw.get("usd_relationships") or {}).items():
            for name, targets in rels.items():
                if "filteredPairs" in name:
                    for t in targets:
                        out.add(frozenset((path.split("/")[-1], t.split("/")[-1])))
        return out

    def _gravity(self) -> np.ndarray:
        for attributes in (self.raw.get("physics_scene") or {}).values():
            direction = attributes.get("physics:gravityDirection")
            magnitude = attributes.get("physics:gravityMagnitude")
            if direction is not None and magnitude is not None and float(magnitude) > -1e30:
                direction = np.asarray(direction, dtype=np.float64)
                if np.linalg.norm(direction) > 0 and np.isfinite(float(magnitude)):
                    return direction / np.linalg.norm(direction) * float(magnitude)
        sim = self.raw.get("sim_cfg") or {}
        return np.asarray(sim.get("gravity", (0.0, 0.0, -9.81)), dtype=np.float64)

    # -- table ------------------------------------------------------------------------------------------------------
    def _table(self) -> TableAsset:
        records = self.raw["collisions"]["table"]
        cubes = [r for r in records if r["type"] == "Cube"]
        if len(cubes) != 1:
            raise ValueError("The table is expected to be one box collider.")
        record = cubes[0]
        r, t, scale = rigid_from_usd_row(record["prim_world"])
        origin = np.asarray(self.raw["env_origins"], dtype=np.float64)[0]
        return TableAsset(0.5 * float(record["cube_size"]) * scale, t - origin, matrix_to_quat_wxyz(r),
                          self._material(record), float(record.get("contact_offset") or 0.0),
                          float(record.get("rest_offset") or 0.0))

    # -- objects ----------------------------------------------------------------------------------------------------
    @property
    def training_object_keys(self) -> list[str]:
        return list(self.raw["catalog"]["keys"])

    def catalog_spec(self, key: str) -> dict:
        return self.raw["catalog"]["specs"][self.training_object_keys.index(key)]

    def object_asset(self, key: str, *, mass_model: str = "capped") -> ObjectAsset:
        """A training object (its PhysX-read mass properties and cooked hulls from the scene export) or an exported
        extra pair ``<object>@<scale>`` (objects.pt: the v3_mass manifest's ``capped`` or ``uncapped`` masses)."""
        if key in self.training_object_keys:
            if mass_model != "capped":
                raise ValueError("Training objects carry the training (capped) mass; export the pair for others.")
            entry = self.raw["collisions"]["objects"][key]
            spec = self.catalog_spec(key)
            mass, com, inertia = self._inertial("object", 0, int(entry["env_id"]))
            hulls = [h for shapes in self._shapes(entry["prims"]).values() for h in shapes]
            scale = float(spec.get("scale", 1.0))
            return ObjectAsset(key, scale, mass, com, inertia, hulls, object_visual(spec.get("geometry_path"), scale),
                               float(spec.get("volume_m3") or 0.0) or None, "static.pt")
        if key not in self.extra_objects:
            raise KeyError(f"Object {key!r} is neither a training object nor in objects.pt.")
        entry = self.extra_objects[key]
        props = entry["mass"][mass_model]
        hulls = [h for shapes in self._shapes(entry["prims"]).values() for h in shapes]
        return ObjectAsset(key, float(entry["scale"]), float(props["mass_kg"]),
                           np.asarray(props["center_of_mass_m"], np.float64),
                           np.asarray(props["inertia_kg_m2"], np.float64), hulls,
                           object_visual(entry.get("geometry"), float(entry["scale"])), None, "objects.pt")

    def body(self, name: str) -> BodyAsset:
        for b in self.bodies:
            if b.name == name:
                return b
        raise KeyError(name)


def object_visual(geometry_path: str | None, scale: float) -> Visual | None:
    """The object's watertight visual mesh (v2 geometry npz, unit scale, object frame; a relative path is under the
    data root, evalbench/data.py) at its scale, or None."""
    from evalbench.data import data_path

    if not geometry_path or not data_path(geometry_path).is_file():
        return None
    with np.load(data_path(geometry_path)) as g:
        if "visual_points" not in g or "visual_faces" not in g:
            return None
        return Visual((np.asarray(g["visual_points"], np.float64) * scale).astype(np.float32),
                      np.asarray(g["visual_faces"], np.int32), np.array([0.85, 0.55, 0.2], np.float32))


def load_static(path: str | Path, objects: str | Path | None = None,
                hand_modes: str | Path | None = None) -> SceneAssets:
    import torch

    static = torch.load(Path(path), weights_only=False)
    extra = torch.load(Path(objects), weights_only=False) if objects else None
    return SceneAssets(static, extra, hand_modes)


__all__ = ["Box", "BodyAsset", "Hull", "JointAsset", "Material", "ObjectAsset", "SceneAssets", "TableAsset", "Visual",
           "combine", "load_static", "matrix_to_quat_wxyz", "object_visual", "quat_wxyz_to_matrix", "rigid_from_usd_row",
           "usd_quat_wxyz", "wxyz_to_xyzw", "xyzw_to_wxyz"]
