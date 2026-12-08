"""MjSpec scene of the training cell: FR3 + bracket + Sharpa Wave hand (the IsaacLab articulation's bodies and joints),
the locked table, the ground and one free object - built from the IsaacLab export (evalbench/assets/static.py), never
from a hand-written MJCF.

* Kinematics: the USD joint frames (fixed joints weld their child; the FR3 base welded to the world at the IsaacLab
  root pose, lowered by the episode's table-height draw at reset); hinge axes / anchors in the child frames; the
  PhysX hard limits, armature and joint friction (``frictionloss``; PhysX static = dynamic Coulomb friction effort).
* Inertials: the PhysX masses, COMs and full inertia tensors (``fullinertia``; MuJoCo finds the principal axes).
* Collision: the PhysX cooked convex hulls (one MuJoCo mesh geom per hull, named ``<body>/<piece>``), the table box,
  the ground plane. Every contact is an explicit ``<pair>`` so that its friction is PhysX's combine of the two materials
  (``average`` for every material of this scene; MuJoCo's own rule would take the max): robot x object, robot x table,
  object x table, object x ground, and robot x robot except bodies joined by a joint and the USD filtered pairs (PhysX
  articulation self-collision). The compliant pad material maps to a direct solref (-k / m_eff, -d / m_eff).
* Actuation: one motor per joint (``motor/<joint>``, gear 1, unclamped): the robot side (evalbench/control) writes the
  joint torques every physics tick in the canonical order - the hand's IdealPD torques and, on the arm joints, the joint
  effort target (PhysX's gravity compensation). The arm's joint PD is PhysX's implicit joint drive
  (robots/fr3_sharpa_cfg.py; the export's ``drive_*``) as PhysX's TGS solver runs it: within a physics step of dt its N
  position iterations (the articulation's solver_position_iteration_count, 8) are substeps of dt / N, each solving the
  PD force ``K (q* - q_i) + D (qd_d - v_i)`` at the substep's end position q_i, the target q* moving with the velocity
  target over the step, ``q* = q_d - qd_d (dt - t_i)`` (q_d at the step's end); the drive force is clamped to its max
  force, the joint effort target is added unclamped (both measured by the drive probe: PhysX's steady-state offsets
  under ramps, velocity targets and their mix, and the first-tick responses with and without saturation). One MuJoCo
  step reproduces the step's mean force: one general actuator per arm joint (``drive/<joint>``, gain 1, affine bias
  ``-K q - (D + b K dt) qd``, its force within the max force; ``set_drive_gains``), its control
  ``K (q_d - a dt qd_d) + D qd_d`` (``drive_control``, from the targets of engine.Engine.set_drive_targets), with the
  substeps' means ``a = (N - 1) / 2N`` (the target) and ``b = (N + 1) / 2N`` (the position) - ``drive_law``. Under
  MuJoCo's implicitfast integrator the bias's velocity term is implicit (the drive's damping and the position's advance
  ``b dt v'`` within the step); a clamped drive is not differentiated (MuJoCo skips the velocity derivative of an
  actuator at its force range), as PhysX's drive impulse at its max force is constant.
* Not mapped (documented): PhysX's per-joint max velocity clamp, rigid-body linear / angular damping and the object's
  max depenetration velocity have no MuJoCo counterpart (the export records them).

``build_scene`` returns the compiled model and a ``SceneIndex`` (geom -> body / piece / surface, the pairs' material
coefficients and surfaces for the friction draw, joint addresses in canonical order, body ids by IsaacLab name).
Render models (``visuals=True``) add the robot's render meshes (group 1) and the object's visual mesh (group 2); the
collision hulls are group 3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from evalbench.assets.static import Box, Hull, Material, ObjectAsset, SceneAssets, combine
from evalbench.engine.params import PhysicsParams

OBJECT_BODY = "Object"
TABLE_BODY = "Table"
GROUND_BODY = "Ground"
# Friction surfaces of the training draw (core/scene/friction.py SURFACES) plus the arm (FR3 links and bracket keep
# their spawned materials) and the ground (never randomized).
SURFACES = ("hand_pad", "hand_shell", "object", "table", "arm", "ground")
# The FR3 joints (the first canonical joints): the arm drive's actuators.
ARM_JOINTS = 7


def canonical_joint_names() -> tuple[str, ...]:
    from manipulation.robots.fr3_sharpa_geometry import FR3_JOINT_NAMES
    from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

    return tuple(FR3_JOINT_NAMES) + tuple(SHARPA_JOINT_NAMES)


def _surface_of(body: str) -> str:
    from manipulation.robots.fr3_sharpa_geometry import FR3_ARM_BODY_NAMES
    from manipulation.robots.sharpa_common import SHARPA_FINGERTIP_CONTACT_BODY_NAMES

    if body in SHARPA_FINGERTIP_CONTACT_BODY_NAMES:
        return "hand_pad"
    if body in FR3_ARM_BODY_NAMES:
        return "arm"
    return "hand_shell"


@dataclass
class GeomInfo:
    name: str
    body: str
    piece: int
    surface: str
    material: Material
    rest_offset: float


@dataclass
class SceneIndex:
    """Lookups of one compiled scene (all arrays indexed by MuJoCo ids)."""
    joint_names: tuple[str, ...]          # canonical order
    qadr: np.ndarray                      # (29,) qpos address per canonical joint
    dadr: np.ndarray                      # (29,) dof address per canonical joint
    actuator: np.ndarray                  # (29,) actuator id per canonical joint
    drive: np.ndarray                     # (7,) actuator id of each arm joint's drive
    jnt: np.ndarray                       # (29,) joint id per canonical joint
    robot_body_names: tuple[str, ...]     # IsaacLab order
    robot_body_ids: np.ndarray            # (B,) MuJoCo body ids in IsaacLab order
    root_body: int
    root_pos: np.ndarray                  # nominal root position (dh = 0)
    object_body: int
    object_qadr: int
    object_dadr: int
    table_geom: int
    geom_body_name: list                  # per geom: IsaacLab body name ("Object", "Table", "Ground") or ""
    geom_piece: np.ndarray                # per geom: hull-piece id, -1 for non-collision geoms
    geom_surface: np.ndarray              # per geom: SURFACES index, -1 for non-collision geoms
    pair_surface: np.ndarray              # (npair, 2)
    pair_mu: np.ndarray                   # (npair, 2) the two materials' coefficients (friction_mode)
    pair_combine: list                    # per pair: (mode_a, mode_b)
    object_mass: float
    object_inertia: np.ndarray            # MuJoCo principal inertia (3,)
    object_com: np.ndarray                # body frame
    object_key: str
    geoms: list = field(default_factory=list)   # GeomInfo per collision geom id (None elsewhere)


def _coefficient(material: Material, mode: str) -> float:
    return {"static": material.static_friction, "dynamic": material.dynamic_friction,
            "mean": 0.5 * (material.static_friction + material.dynamic_friction)}[mode]


def pair_friction(mu: np.ndarray, modes: list, factors_a: np.ndarray, factors_b: np.ndarray) -> np.ndarray:
    """(npair,) PhysX combine of the two surfaces' coefficients times their friction factors."""
    a, b = mu[:, 0] * factors_a, mu[:, 1] * factors_b
    out = 0.5 * (a + b)
    for k, (ma, mb) in enumerate(modes):
        if ma != "average" or mb != "average":
            out[k] = combine(a[k], b[k], ma, mb)
    return out


def drive_law(assets) -> tuple[float, float]:
    """(a, b) of the arm drive's one-step form of PhysX's TGS drive (module docstring): the means over the N position
    iterations of the target's lag behind its step-end value (a dt qd_d) and of the position's advance within the step
    (b dt v), a = (N - 1) / 2N, b = (N + 1) / 2N."""
    n = int(assets.raw["robot_cfg"]["solver_position_iteration_count"])
    return (n - 1) / (2 * n), (n + 1) / (2 * n)


def drive_bias(stiffness: np.ndarray, damping: np.ndarray, dt: float, b: float) -> np.ndarray:
    """(2, joints) the drive actuators' affine bias terms (position, velocity): ``-K`` and ``-(D + b K dt)``."""
    stiffness, damping = np.asarray(stiffness, np.float64), np.asarray(damping, np.float64)
    return np.stack((-stiffness, -(damping + b * dt * stiffness)))


def drive_control(stiffness, damping, position, velocity, dt: float, a: float):
    """The drive actuators' control ``K (q_d - a dt qd_d) + D qd_d`` of the position / velocity targets (numpy or torch,
    broadcasting)."""
    return stiffness * (position - (a * dt) * velocity) + damping * velocity


def set_drive_gains(model: mujoco.MjModel, index: "SceneIndex", stiffness: np.ndarray, damping: np.ndarray,
                    b: float) -> None:
    """Write the arm drives' gains (7,) into ``model`` (a lane's plant: nominal x its draw)."""
    model.actuator_biasprm[index.drive, 1:3] = drive_bias(stiffness, damping, model.opt.timestep, b).T


def _add_shape(spec: mujoco.MjSpec, body, name: str, shape, group: int, rgba) -> None:
    if isinstance(shape, Box):
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=shape.half.tolist(), pos=shape.pos.tolist(),
                      quat=shape.quat.tolist(), contype=0, conaffinity=0, group=group, rgba=rgba)
        return
    spec.add_mesh(name="mesh:" + name, uservert=np.asarray(shape.vertices, np.float64).ravel().tolist())
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="mesh:" + name, contype=0, conaffinity=0,
                  group=group, rgba=rgba)


def _add_visual(spec, body, name: str, visual, group: int, rgba=None) -> None:
    spec.add_mesh(name="vis:" + name, uservert=np.asarray(visual.points, np.float64).ravel().tolist(),
                  userface=np.asarray(visual.triangles, np.int32).ravel().tolist())
    color = list(rgba) if rgba is not None else [*np.asarray(visual.rgb, float).tolist(), 1.0]
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="vis:" + name, contype=0, conaffinity=0,
                  group=group, rgba=color, mass=0.0)


def _set_inertial(body, mass: float, com, inertia) -> None:
    body.explicitinertial = True
    body.mass = float(mass)
    body.ipos = np.asarray(com, np.float64).tolist()
    i = np.asarray(inertia, np.float64)
    body.fullinertia = [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]


def build_spec(assets: SceneAssets, obj: ObjectAsset, params: PhysicsParams, *, visuals: bool = False):
    """The MjSpec and the per-geom records (``GeomInfo`` by geom name) of the cell with object ``obj``."""
    spec = mujoco.MjSpec()
    spec.modelname = f"evalbench_{obj.key}"
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.compiler.autolimits = True
    # Joint ranges are radians (MjSpec's compiler defaults to degrees, as MJCF does).
    spec.compiler.degree = False
    spec.compiler.boundmass = 0.0
    spec.compiler.boundinertia = 0.0
    o = spec.option
    o.timestep = params.timestep
    o.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + params.integrator.upper())
    o.cone = getattr(mujoco.mjtCone, "mjCONE_" + params.cone.upper())
    o.impratio = params.impratio
    o.solver = getattr(mujoco.mjtSolver, "mjSOL_" + params.solver.upper())
    o.iterations = params.iterations
    o.ls_iterations = params.ls_iterations
    o.tolerance = params.tolerance
    o.noslip_iterations = params.noslip_iterations
    o.gravity = assets.gravity.tolist()
    if not params.multiccd:
        o.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    world = spec.worldbody
    world.add_light(name="key", pos=[0.3, -0.6, 1.4], dir=[-0.2, 0.4, -1.0], diffuse=[0.8, 0.8, 0.8])
    world.add_light(name="fill", pos=[-0.4, 0.6, 1.0], dir=[0.3, -0.4, -1.0], diffuse=[0.4, 0.4, 0.4])
    world.add_camera(name="overview", pos=[0.95, -0.95, 0.75], xyaxes=[0.707, 0.707, 0, -0.33, 0.33, 0.885])
    infos: dict[str, GeomInfo] = {}
    table = assets.table
    tbody = world.add_body(name=TABLE_BODY, pos=table.pos.tolist(), quat=table.quat.tolist())
    tbody.add_geom(name="Table/0", type=mujoco.mjtGeom.mjGEOM_BOX, size=table.half.tolist(), contype=0, conaffinity=0,
                   group=0, rgba=[0.62, 0.55, 0.45, 1.0])  # the table has no render mesh: its box is drawn
    infos["Table/0"] = GeomInfo("Table/0", TABLE_BODY, 0, "table", table.material, table.rest_offset)
    ground_z = float(table.pos[2] - table.half[2])
    gbody = world.add_body(name=GROUND_BODY, pos=[0.0, 0.0, ground_z])
    gbody.add_geom(name="Ground/0", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3.0, 3.0, 0.1], contype=0, conaffinity=0,
                   rgba=[0.3, 0.3, 0.3, 1.0])
    infos["Ground/0"] = GeomInfo("Ground/0", GROUND_BODY, 0, "ground", assets.default_material, 0.0)
    # The robot tree.
    handles = {}
    for b in assets.bodies:
        parent = world if b.parent is None else handles[b.parent]
        body = parent.add_body(name=b.name, pos=b.pos.tolist(), quat=b.quat.tolist())
        handles[b.name] = body
        if b.joint is not None and b.joint.kind in ("hinge", "slide"):
            j = b.joint
            body.add_joint(name=j.name, type=mujoco.mjtJoint.mjJNT_HINGE if j.kind == "hinge" else mujoco.mjtJoint.mjJNT_SLIDE,
                           axis=j.axis.tolist(), pos=j.anchor.tolist(), range=j.range.tolist(), limited=1,
                           armature=j.armature, frictionloss=j.friction, damping=0.0,
                           solref_limit=list(params.solref_limit), solimp_limit=list(params.solimp_limit),
                           solref_friction=list(params.solref_friction))
        if b.mass > 0:
            _set_inertial(body, b.mass, b.com, b.inertia)
        if not b.gravity:
            body.gravcomp = 1.0
        surface = _surface_of(b.name)
        for shape in b.hulls:
            name = f"{b.name}/{shape.piece}"
            _add_shape(spec, body, name, shape, 3, [0.2, 0.6, 0.9, 0.35])
            infos[name] = GeomInfo(name, b.name, shape.piece, surface, shape.material, shape.rest_offset)
        if visuals:
            for k, v in enumerate(b.visuals):
                _add_visual(spec, body, f"{b.name}/vis{k}", v, 1)
    # The object.
    body = world.add_body(name=OBJECT_BODY, pos=[0.0, 0.0, 0.2])
    body.add_freejoint(name="object_root")
    _set_inertial(body, obj.mass, obj.com, obj.inertia)
    for shape in obj.hulls:
        name = f"{OBJECT_BODY}/{shape.piece}"
        _add_shape(spec, body, name, shape, 3, [0.85, 0.55, 0.2, 1.0 if not visuals else 0.35])
        infos[name] = GeomInfo(name, OBJECT_BODY, shape.piece, "object", shape.material, shape.rest_offset)
    if visuals and obj.visual is not None:
        _add_visual(spec, body, f"{OBJECT_BODY}/visual", obj.visual, 2)
    # Actuators: the joint torque motors, then the arm's drives (nominal gains; a lane's draw rewrites them).
    names = canonical_joint_names()
    for name in names:
        spec.add_actuator(name=f"motor/{name}", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a = assets.arm_action
    stiffness, damping = np.asarray(a["drive_stiffness"], np.float64), np.asarray(a["drive_damping"], np.float64)
    bias = drive_bias(stiffness, damping, params.timestep, drive_law(assets)[1])
    for k, name in enumerate(names[:ARM_JOINTS]):
        limit = float(a["drive_max_force"][k])
        spec.add_actuator(name=f"drive/{name}", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[1.0] + [0.0] * 9,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0.0, *bias[:, k]] + [0.0] * 7,
                          forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE, forcerange=[-limit, limit])
    _add_pairs(spec, assets, infos, params)
    return spec, infos


def _pair_solver(a: GeomInfo, b: GeomInfo, params: PhysicsParams) -> tuple[list, list]:
    compliant = [m for m in (a.material, b.material) if m.compliant_stiffness > 0]
    if compliant:
        if any(m.compliant_acceleration_spring for m in compliant):
            raise ValueError("Acceleration-spring compliant contacts are not mapped.")
        k = max(m.compliant_stiffness for m in compliant)
        d = max(m.compliant_damping for m in compliant)
        m_eff = params.elastomer_effective_mass
        return [-k / m_eff, -d / m_eff], list(params.solimp_elastomer)
    return list(params.solref_hard), list(params.solimp_hard)


def _add_pairs(spec, assets: SceneAssets, infos: dict[str, GeomInfo], params: PhysicsParams) -> None:
    robot = [g for g in infos.values() if g.body not in (OBJECT_BODY, TABLE_BODY, GROUND_BODY)]
    objects = [g for g in infos.values() if g.body == OBJECT_BODY]
    table, ground = infos["Table/0"], infos["Ground/0"]
    adjacent = {frozenset((b.name, b.parent)) for b in assets.bodies if b.parent is not None}
    pairs = [(g, p) for g in robot for p in objects] + [(g, table) for g in robot]
    pairs += [(p, table) for p in objects] + [(p, ground) for p in objects]
    for i, a in enumerate(robot):
        for b in robot[i + 1:]:
            key = frozenset((a.body, b.body))
            if a.body != b.body and key not in adjacent and key not in assets.filtered_pairs:
                pairs.append((a, b))
    for a, b in pairs:
        mu = combine(_coefficient(a.material, params.friction_mode), _coefficient(b.material, params.friction_mode),
                     a.material.friction_combine, b.material.friction_combine)
        solref, solimp = _pair_solver(a, b, params)
        gap = 0.0
        if params.rest_offset_gap:
            gap = max(0.0, params.margin - (a.rest_offset + b.rest_offset))
        spec.add_pair(name=f"{a.name}|{b.name}", geomname1=a.name, geomname2=b.name, condim=params.condim,
                      friction=[mu, mu, params.torsional, 1e-4, 1e-4], solref=solref, solimp=solimp,
                      margin=params.margin, gap=gap)


def build_scene(assets: SceneAssets, obj: ObjectAsset, params: PhysicsParams, *, visuals: bool = False):
    """Compiled model and its ``SceneIndex`` (module docstring)."""
    spec, infos = build_spec(assets, obj, params, visuals=visuals)
    model = spec.compile()
    return model, index_scene(model, assets, obj, infos, params)


def index_scene(model: mujoco.MjModel, assets: SceneAssets, obj: ObjectAsset, infos: dict[str, GeomInfo],
                params: PhysicsParams) -> SceneIndex:
    def oid(kind, name):
        i = mujoco.mj_name2id(model, kind, name)
        if i < 0:
            raise KeyError(name)
        return i

    names = canonical_joint_names()
    jnt = np.array([oid(mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
    geom_body, geom_piece = [""] * model.ngeom, np.full(model.ngeom, -1)
    geom_surface, geoms = np.full(model.ngeom, -1), [None] * model.ngeom
    for name, info in infos.items():
        g = oid(mujoco.mjtObj.mjOBJ_GEOM, name)
        geom_body[g], geom_piece[g], geom_surface[g], geoms[g] = info.body, info.piece, SURFACES.index(info.surface), info
    g1, g2 = np.asarray(model.pair_geom1), np.asarray(model.pair_geom2)
    pair_surface = np.stack((geom_surface[g1], geom_surface[g2]), -1)
    pair_mu = np.array([[_coefficient(geoms[a].material, params.friction_mode),
                         _coefficient(geoms[b].material, params.friction_mode)] for a, b in zip(g1, g2)]).reshape(-1, 2)
    combine_modes = [(geoms[a].material.friction_combine, geoms[b].material.friction_combine) for a, b in zip(g1, g2)]
    obj_body = oid(mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
    obj_joint = oid(mujoco.mjtObj.mjOBJ_JOINT, "object_root")
    root = oid(mujoco.mjtObj.mjOBJ_BODY, assets.bodies[0].name)
    return SceneIndex(
        joint_names=names, qadr=model.jnt_qposadr[jnt].copy(), dadr=model.jnt_dofadr[jnt].copy(),
        actuator=np.array([oid(mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor/{n}") for n in names]), jnt=jnt,
        drive=np.array([oid(mujoco.mjtObj.mjOBJ_ACTUATOR, f"drive/{n}") for n in names[:ARM_JOINTS]]),
        robot_body_names=tuple(assets.body_names),
        robot_body_ids=np.array([oid(mujoco.mjtObj.mjOBJ_BODY, n) for n in assets.body_names]),
        root_body=root, root_pos=model.body_pos[root].copy(), object_body=obj_body,
        object_qadr=int(model.jnt_qposadr[obj_joint]), object_dadr=int(model.jnt_dofadr[obj_joint]),
        table_geom=oid(mujoco.mjtObj.mjOBJ_GEOM, "Table/0"), geom_body_name=geom_body, geom_piece=geom_piece,
        geom_surface=geom_surface, pair_surface=pair_surface, pair_mu=pair_mu, pair_combine=combine_modes,
        object_mass=float(model.body_mass[obj_body]), object_inertia=model.body_inertia[obj_body].copy(),
        object_com=model.body_ipos[obj_body].copy(), object_key=obj.key, geoms=geoms)


__all__ = ["ARM_JOINTS", "GROUND_BODY", "OBJECT_BODY", "SURFACES", "TABLE_BODY", "GeomInfo", "SceneIndex", "build_scene",
           "build_spec", "drive_bias", "drive_control", "drive_law", "set_drive_gains",
           "canonical_joint_names", "index_scene", "pair_friction"]
