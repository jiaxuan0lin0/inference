"""The training's plant in CPU MuJoCo: Newton's own compiled model (export.py), one object at a time.

The robot, its drives, the table and every collider are the model Newton's solver compiled for the training, read from
the bundle's ``scene.xml``; the object body gets the episode's object (its hulls, mass and inertia). MuJoCo then runs its
own collision detection where the training uses Newton's, and the contact law of contacts.py rewrites each contact as the
training's kernels do.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

PHYSICS_HZ = 240
DECIMATION = 4
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PALM = "right_hand_C_MC"
OBJECT_COLOR = np.array([0.95, 0.5, 0.15, 1.0])  # in the films
# Surface classes of the contact law (the training's SurfaceClass).
PAD, SKIN, METAL, ARM, OBJECT, TABLE = range(6)


@dataclass
class Scene:
    """One object's compiled model and the indices the plant and the judge read."""

    model: mujoco.MjModel
    dofs: np.ndarray
    """(29,) the robot's dof of every canonical joint (the arm's 7, the hand's 22); qpos addresses equal them."""
    qpos: np.ndarray
    object_qpos: int
    object_body: int
    base_body: int
    palm_body: int
    tip_bodies: np.ndarray
    geom_class: np.ndarray
    geom_cover: np.ndarray
    """The finger whose pad may cover this distal shell hull, else -1."""
    geom_pad: np.ndarray
    """The finger of a fingertip pad geom, else -1."""
    geom_row: np.ndarray
    """The judge's force row of each robot geom: hand bodies and tip pads first, then the arm's; else -1."""
    hand_rows: int
    rows: int
    pad_rows: np.ndarray
    finger_rows: list[list[int]]
    object_hull: np.ndarray
    law: dict = field(repr=False)


class Bundle:
    """The files of export.py, read once."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.plant, self.objects, self.targets, self.episodes = (
            dict(np.load(self.path / f"{name}.npz")) for name in ("plant", "objects", "targets", "episodes"))
        self.scene = lru_cache(maxsize=4)(self._scene)

    def _scene(self, slot: int) -> Scene:
        plant, objects = self.plant, self.objects
        spec = mujoco.MjSpec.from_file(str(self.path / "scene.xml"))
        origin = np.append(plant["env_origin"][:2], 0.0)
        for body in spec.worldbody.bodies:
            body.pos = np.asarray(body.pos) - origin
        for geom in spec.worldbody.geoms:
            if geom.type != mujoco.mjtGeom.mjGEOM_PLANE:
                geom.pos = np.asarray(geom.pos) - origin
        body = next(b for b in spec.worldbody.bodies if b.name.endswith("_Object"))
        pieces, template = list(body.geoms), None
        for geom in pieces:
            template = template or {name: np.array(getattr(geom, name)) for name in (
                "friction", "solref", "solimp", "margin", "gap", "condim", "priority", "contype", "conaffinity")}
            spec.delete(geom)
        vertices = np.split(objects[f"{slot}_vertices"], np.cumsum(objects[f"{slot}_vertex_count"])[:-1])
        faces = np.split(objects[f"{slot}_faces"], np.cumsum(objects[f"{slot}_face_count"])[:-1])
        for i, (points, triangles) in enumerate(zip(vertices, faces)):
            spec.add_mesh(name=f"object_{i}", uservert=points.ravel(), userface=triangles.ravel())
            geom = body.add_geom(name=f"object_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"object_{i}")
            for name, value in template.items():
                setattr(geom, name, value if value.ndim else value.item())
            geom.rgba = OBJECT_COLOR
        body.explicitinertial = True
        body.mass, body.ipos = float(objects[f"{slot}_mass"]), objects[f"{slot}_com"]
        inertia = objects[f"{slot}_inertia"]
        body.inertia, body.iquat = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        body.fullinertia = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        spec.visual.headlight.ambient = np.full(3, 0.45)
        spec.option.timestep = 1.0 / PHYSICS_HZ
        # The training collides in Newton; here MuJoCo's multi-point convex contacts are on.
        spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        model = spec.compile()
        return self._index(model, slot)

    def _index(self, model: mujoco.MjModel, slot: int) -> Scene:
        plant = self.plant
        bodies = [model.body(i).name for i in range(model.nbody)]
        body = lambda suffix: next(i for i, name in enumerate(bodies) if name.endswith("_" + suffix))  # noqa: E731
        joints = [model.joint(i).name for i in range(model.njnt)]
        order = [next(i for i, name in enumerate(joints) if name.endswith("_" + str(joint)))
                 for joint in plant["joint_names_canonical"]]
        exported = {str(name): i for i, name in enumerate(plant["geom_names"])}
        geoms = [exported.get(model.geom(i).name, -1) for i in range(model.ngeom)]
        known = np.array(geoms)
        take = lambda values, other: np.where(known >= 0, values[known], other)  # noqa: E731
        geom_class, geom_pad = take(plant["geom_class"], OBJECT), take(plant["geom_pad_finger"], -1)
        # Force rows as the training's contact sensing: one per hand body, one per pad, one per arm body.
        row, rows = np.full(model.ngeom, -1), {}
        hand = [g for g in range(model.ngeom) if geom_class[g] in (PAD, SKIN, METAL)]
        arm = [g for g in range(model.ngeom) if geom_class[g] == ARM]
        for g in hand + arm:
            row[g] = rows.setdefault((int(model.geom_bodyid[g]), bool(geom_pad[g] >= 0)), len(rows))
        finger_of = lambda g: next((f for f, name in enumerate(FINGERS)  # noqa: E731
                                    if f"_right_{name}_" in bodies[model.geom_bodyid[g]]), None)
        return Scene(
            model=model, dofs=model.jnt_dofadr[order], qpos=model.jnt_qposadr[order],
            object_qpos=int(model.jnt_qposadr[model.body(body("Object")).jntadr[0]]), object_body=body("Object"),
            base_body=body("fr3_link0"), palm_body=body(PALM),
            tip_bodies=np.array([body(f"right_{finger}_DP") for finger in FINGERS]), geom_class=geom_class,
            geom_cover=take(plant["geom_cover_finger"], -1), geom_pad=geom_pad, geom_row=row,
            hand_rows=len({int(row[g]) for g in hand}), rows=len(rows),
            pad_rows=np.array([next(row[g] for g in hand if geom_pad[g] == f) for f in range(len(FINGERS))]),
            finger_rows=[sorted({int(row[g]) for g in hand if finger_of(g) == f}) for f in range(len(FINGERS))],
            object_hull=self.objects[f"{slot}_hull"],
            law={name: plant[name] for name in ("pair_mu", "class_material", "torsion_table", "torsion_gain", "torsion_law",
                                                "cover_frame", "cover_origin", "cover_lower", "cover_cell", "cover_floor",
                                                "pad_ke", "pad_kd")})


__all__ = ["ARM", "Bundle", "DECIMATION", "FINGERS", "METAL", "OBJECT", "PAD", "PHYSICS_HZ", "SKIN", "Scene", "TABLE"]
