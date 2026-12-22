"""Shared pieces of the Newton offline producers: kit-less, pure Newton, batched over worlds.

* The hand is P1's Newton asset of the Sharpa hi-fi hand (``assets/sharpa_hifi_newton``), its 22 joints driven by the
  asset's Newton PD actuators (the MIT law with the firmware clamp on the total torque, evaluated every physics step,
  feed-forward through ``control.joint_act``). The floating variant hangs the palm on a D6 joint to the world with the
  official virtual base's drives (``manipulation.robots.sharpa_floating_cfg``), as the PhysX floating hand.
* Objects are the prop-mass USDs: one rigid body, the authored mass / COM / inertia, the convex pieces as convex
  hulls. Static (kinematic) or dynamic.
* One physics step = the actuators, Newton collision, the MuJoCo step; graph-captured unless ``eager``.
* Contacts are read by one kernel over Newton's contact rows and the solver's per-row contact force.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics

import newton

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from manipulation.physics.newton.contact_materials import ContactMaterialCfg  # noqa: E402
from manipulation.physics.newton.pair_friction import PairFrictionCfg, PairFrictionSolverMuJoCo  # noqa: E402
from manipulation.physics.newton.solver_cfg import PHYSICS_DT, collision_pipeline_kwargs, mjwarp_solver_kwargs  # noqa: E402
from manipulation.sharpa_hand import SHARPA_JOINT_NAMES  # noqa: E402

HAND_USD = REPO / "assets" / "sharpa_hifi_newton" / "right_sharpa_wave_high_res_MITmode.usda"
PALM_LINK = "right_hand_C_MC"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
DT = PHYSICS_DT
OBJECT_LABEL = "/World/Object"  # the classes of P1's ShapePatterns: object "/Object", table "/Table", hand "right_"
TABLE_LABEL = "/World/Table"


class FLOATING_BASE:  # noqa: N801
    """The official virtual base's drives as f60ffb86 ``manipulation/robots/sharpa_floating_cfg.py`` defines them.
    That module does not import on Isaac Lab 3.1 until P2 ports its actuator cfgs; then import it instead."""

    FLOATING_TRANSLATION_STIFFNESS = 3000.0
    FLOATING_TRANSLATION_DAMPING = 100.0
    FLOATING_TRANSLATION_EFFORT_LIMIT = 200.0
    FLOATING_TRANSLATION_ARMATURE = 1.0
    FLOATING_ROTATION_STIFFNESS = 100.0
    FLOATING_ROTATION_DAMPING = 2.8
    FLOATING_ROTATION_EFFORT_LIMIT = 200.0
    FLOATING_ROTATION_ARMATURE = 0.01


def floating_base_joint() -> dict:
    """D6 joint of the palm to the world with the official virtual base's drives (3 prismatic + 3 revolute)."""
    fc = FLOATING_BASE
    lin = [newton.ModelBuilder.JointDofConfig(axis=axis, target_ke=fc.FLOATING_TRANSLATION_STIFFNESS,
                                              target_kd=fc.FLOATING_TRANSLATION_DAMPING,
                                              armature=fc.FLOATING_TRANSLATION_ARMATURE,
                                              effort_limit=fc.FLOATING_TRANSLATION_EFFORT_LIMIT,
                                              actuator_mode=newton.JointTargetMode.POSITION)
           for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
    ang = [newton.ModelBuilder.JointDofConfig(axis=axis, target_ke=fc.FLOATING_ROTATION_STIFFNESS,
                                              target_kd=fc.FLOATING_ROTATION_DAMPING,
                                              armature=fc.FLOATING_ROTATION_ARMATURE,
                                              effort_limit=fc.FLOATING_ROTATION_EFFORT_LIMIT,
                                              actuator_mode=newton.JointTargetMode.POSITION)
           for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
    return {"joint_type": newton.JointType.D6, "linear_axes": lin, "angular_axes": ang}


def new_builder(gravity: float = 0.0) -> newton.ModelBuilder:
    """An empty builder with the MuJoCo custom attributes; ``gravity`` is the z component [m/s^2]."""
    from newton.solvers import SolverMuJoCo

    b = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    SolverMuJoCo.register_custom_attributes(b)
    return b


def add_hand(b: newton.ModelBuilder, *, floating: bool, xform=None) -> list[int]:
    """P1's hand (no visuals) into ``b``; returns the hand's collision shapes."""
    s0 = len(b.shape_label)
    kwargs = {"base_joint": floating_base_joint()} if floating else {"floating": False}
    b.add_usd(str(HAND_USD), xform=xform if xform is not None else wp.transform_identity(), load_visual_shapes=False,
              load_sites=False, load_cameras=False, **kwargs)
    coll = int(newton.ShapeFlags.COLLIDE_SHAPES)
    return [s for s in range(s0, len(b.shape_label)) if b.shape_flags[s] & coll]


# ------------------------------------------------------------------------------------------------------------ objects


@dataclass(frozen=True)
class ObjectSpec:
    """One (object, scale) entry: its physical-size USD (spawn scale 1) and authored mass properties."""

    key: str
    usd_path: str
    mass: float
    com: tuple
    inertia: tuple  # 3 x 3 rows


def manifest_specs(mass_root: Path, keys: list[tuple[str, float]]) -> list[ObjectSpec]:
    """Specs of (object name, scale) entries from a mass dataset's ``manifest.json``."""
    root = Path(mass_root)
    pairs = {(p["object_name"], round(float(p["scale"]), 4)): p for p in json.loads((root / "manifest.json").read_text())["pairs"]}
    out = []
    for name, scale in keys:
        p = pairs[(name, round(float(scale), 4))]
        out.append(ObjectSpec(f"{name}_s{float(p['scale']):.2f}", str(root / p["usd"]), float(p["mass_kg"]),
                              tuple(p["center_of_mass_m"]), tuple(tuple(r) for r in p["inertia_kg_m2"])))
    return out


def target_specs(objects) -> list[ObjectSpec]:
    """Specs of target-set objects (``TargetSet.object(slot)``)."""
    return [ObjectSpec(o.object_key, str(o.usd_path), float(o.mass_kg), tuple(o.center_of_mass_m),
                       tuple(tuple(r) for r in o.inertia_kg_m2)) for o in objects]


@dataclass
class ObjectAsset:
    spec: ObjectSpec
    pieces: list  # newton.Mesh convex hulls in the object frame [m]
    volume: float  # solid volume of the pieces [m^3]
    points: np.ndarray  # all hull vertices (object frame) [m]


class ObjectLibrary:
    """Object colliders read from their USDs once each, at setup: the convex pieces (``CollisionAPI`` meshes) as
    convex hulls, as Newton's importer approximates them."""

    def __init__(self) -> None:
        self._cache: dict = {}

    def get(self, spec: ObjectSpec) -> ObjectAsset:
        if spec.key in self._cache:
            return self._cache[spec.key]
        stage = Usd.Stage.Open(spec.usd_path)
        root = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI))
        cache = UsdGeom.XformCache()
        pieces, points, volume = [], [], 0.0
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh) or not self._is_collider(prim, root):
                continue
            pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            m = np.asarray(cache.ComputeRelativeTransform(prim, root)[0], dtype=np.float64)
            pts = pts @ m[:3, :3] + m[3, :3]
            hull = trimesh.convex.convex_hull(pts)
            volume += float(hull.volume)
            points.append(np.asarray(hull.vertices))
            pieces.append(newton.Mesh(np.asarray(hull.vertices, np.float32), np.asarray(hull.faces, np.int32).reshape(-1),
                                      compute_inertia=False))
        if not pieces:
            raise RuntimeError(f"No collision meshes in {spec.usd_path}.")
        asset = ObjectAsset(spec, pieces, volume, np.concatenate(points))
        self._cache[spec.key] = asset
        return asset

    def variants(self, specs: list[ObjectSpec]) -> list[newton.ModelBuilder]:
        """One single-body builder per entry (its convex pieces, authored mass properties and the object contact
        material): the variants of the object body, stored once in the model and selected per world."""
        out = []
        for spec in specs:
            asset = self.get(spec)
            vb = new_builder()
            body = vb.add_body(mass=spec.mass, com=wp.vec3(*spec.com), inertia=wp.mat33(*np.asarray(spec.inertia).reshape(-1)),
                               lock_inertia=True, label=spec.key)
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
            shapes = [vb.add_shape_convex_hull(body, mesh=mesh, cfg=cfg, label=f"piece{i}")
                      for i, mesh in enumerate(asset.pieces)]
            out.append(vb)
        return out

    def hull_points(self, specs: list[ObjectSpec], device) -> torch.Tensor:
        """All hull vertices per entry, padded by repeating the first: (len(specs), P, 3) [m]."""
        points = [self.get(s).points for s in specs]
        width = max(len(p) for p in points)
        out = np.stack([np.concatenate([p, np.repeat(p[:1], width - len(p), 0)]) for p in points])
        return torch.as_tensor(out, dtype=torch.float32, device=device)

    @staticmethod
    def _is_collider(prim, root) -> bool:
        p = prim
        while p and p.IsValid():
            if p.HasAPI(UsdPhysics.CollisionAPI):
                return True
            if p == root:
                return False
            p = p.GetParent()
        return False


def add_object(b: newton.ModelBuilder, variants: list[newton.ModelBuilder], *, kinematic: bool) -> int:
    """The object body (a free root, kinematic or dynamic) with the given variants; variant 0 initially."""
    body = b.add_body(mass=0.0, is_kinematic=kinematic, label=OBJECT_LABEL)
    b.add_body_variants(body, variants)
    return body


def add_table(b: newton.ModelBuilder, top_z: float, size=(0.9, 1.2), center_xy=(0.0, 0.0)) -> int:
    """A static table box whose top face is at ``top_z`` (the f60ffb86 0.9 x 1.2 m table, 5 cm thick)."""
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
    s = b.add_shape_box(-1, xform=wp.transform(wp.vec3(center_xy[0], center_xy[1], top_z - 0.025), wp.quat_identity()),
                        hx=0.5 * size[0], hy=0.5 * size[1], hz=0.025, cfg=cfg, label=TABLE_LABEL)
    return s


# ---------------------------------------------------------------------------------------------- replicated worlds


class Layout:
    """Per-world indices of a model replicated from a one-world template: world w's entity = template index +
    w x (entities per world). Index arrays are (W, ...) int64 tensors on the model's device."""

    def __init__(self, template: newton.ModelBuilder, model, contact_links: list[str] | None = None) -> None:
        W = model.world_count
        self.worlds = W
        dev = torch.device(str(model.device))
        self.device = dev
        nb, ns, nj = template.body_count, len(template.shape_label), len(template.joint_label)
        nq, nqd = template.joint_coord_count, template.joint_dof_count
        if (model.body_count, model.shape_count, model.joint_count) != (W * nb, W * ns, W * nj):
            raise RuntimeError("The model is not a plain replica of the template.")
        if model.joint_coord_count != W * nq or model.joint_dof_count != W * nqd:
            raise RuntimeError("The model's coordinates are not a plain replica of the template.")
        self.per_world = {"body": nb, "shape": ns, "q": nq, "qd": nqd}
        names = [label.split("/")[-1] for label in template.joint_label]
        q_start, qd_start = template.joint_q_start, template.joint_qd_start
        self.hand_q_local = np.asarray([q_start[names.index(n)] for n in SHARPA_JOINT_NAMES if n in names], np.int64)
        self.hand_qd_local = np.asarray([qd_start[names.index(n)] for n in SHARPA_JOINT_NAMES if n in names], np.int64)
        bodies = [label.split("/")[-1] for label in template.body_label]
        self.palm_local = bodies.index(PALM_LINK) if PALM_LINK in bodies else -1
        self.object_local = template.body_label.index(OBJECT_LABEL) if OBJECT_LABEL in template.body_label else -1
        self.object_q_local = self.object_qd_local = -1
        if self.object_local >= 0:
            j = list(template.joint_child).index(self.object_local)
            self.object_q_local, self.object_qd_local = q_start[j], qd_start[j]
        self.hand_q = self.tile(self.hand_q_local, "q")
        self.hand_qd = self.tile(self.hand_qd_local, "qd")
        self.palm = self.tile(np.asarray([self.palm_local]), "body")[:, 0] if self.palm_local >= 0 else None
        self.object = self.tile(np.asarray([self.object_local]), "body")[:, 0] if self.object_local >= 0 else None
        self.object_q = self.tile(np.arange(7) + self.object_q_local, "q") if self.object_local >= 0 else None
        self.object_qd = self.tile(np.arange(6) + self.object_qd_local, "qd") if self.object_local >= 0 else None
        # Per model shape: contact link of a hand shape (-1 otherwise), pad finger, object row flag.
        link = np.full(nb, -1, np.int32)
        if contact_links is not None:
            for i, n in enumerate(bodies):
                if n in contact_links:
                    link[i] = contact_links.index(n)
        sb = np.asarray(template.shape_body)
        shape_link = np.where(sb >= 0, link[np.maximum(sb, 0)], -1).astype(np.int32)
        shape_pad = np.asarray([next((f for f, name in enumerate(FINGERS) if f"_{name}_" in label), -1)
                                if "elastomer" in label.split("/")[-1] else -1 for label in template.shape_label], np.int32)
        shape_object = (sb == self.object_local).astype(np.int32) if self.object_local >= 0 else np.zeros(ns, np.int32)
        shape_table = np.asarray([label == TABLE_LABEL for label in template.shape_label], np.int32)
        self.shape_link, self.shape_pad, self.shape_object, self.shape_table = (
            np.tile(a, W) for a in (shape_link, shape_pad, shape_object, shape_table))

    def tile(self, local: np.ndarray, kind: str) -> torch.Tensor:
        stride = self.per_world[kind]
        w = torch.arange(self.worlds, device=self.device, dtype=torch.int64).unsqueeze(1)
        return torch.as_tensor(local, device=self.device, dtype=torch.int64).unsqueeze(0) + w * stride


def replicate(template: newton.ModelBuilder, worlds: int, gravity: float, device: str = "cuda:0"):
    """``worlds`` copies of the template, finalized."""
    scene = new_builder(gravity)
    scene.replicate(template, copy_count=worlds)
    return scene.finalize(device=device)


def select_variants(model, layout: Layout, variant_ids: torch.Tensor, solver=None) -> None:
    """Each world's object variant (one device call, no host sync)."""
    flags = model.select_body_variants(wp.from_torch(variant_ids.to(torch.int32).contiguous()),
                                       bodies=wp.from_torch(layout.object.to(torch.int32).contiguous()))
    if solver is not None:
        solver.notify_model_changed(flags)


# ------------------------------------------------------------------------------------------------------------ stepping


class Stepper:
    """Actuators + Newton collision + MuJoCo step with P1's contact materials and pair friction, one CUDA graph per
    physics step (``eager``: no graph, fixed solver iterations so the eager reference does not sync every iteration).

    Build it after every model edit that precedes the run (variant selection, mass writes): the solver writes the
    contact materials into the model's shape rows when it is constructed."""

    def __init__(self, model, *, eager: bool = False, contact_forces: bool = True, materials: ContactMaterialCfg | None = None,
                 friction: PairFrictionCfg | None = None, deterministic: wp.DeterministicMode | None = None,
                 **solver_overrides):
        self.model = model
        self.solver = PairFrictionSolverMuJoCo(model, materials=materials or ContactMaterialCfg(),
                                               friction=friction or PairFrictionCfg(), deterministic=deterministic,
                                               **(mjwarp_solver_kwargs("point") | solver_overrides))
        self.pipeline = newton.CollisionPipeline(model, deterministic=deterministic,
                                                 **collision_pipeline_kwargs(max(1, model.world_count), "point"))
        if eager:
            # Fixed iteration count: the conditional solver loop would read its convergence flag back every iteration.
            self.solver.mjw_model.opt.graph_conditional = False
        self.contacts = self.pipeline.contacts()
        self.observables = None
        if contact_forces:
            kind = self.solver.ObservableKind.CONTACT_F
            self.observables = self.solver.observables([kind], contacts=self.contacts)
        self.state_0, self.state_1 = model.state(), model.state()
        self.control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        self.eager = eager
        self.graph = None

    def _step(self) -> None:
        self.control.joint_f.zero_()
        for actuator in self.model.actuators:
            actuator.step(self.state_0, self.control, None, None, dt=DT)
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, DT, observables=self.observables)
        self.state_0.assign(self.state_1)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            if self.eager:
                self._step()
                continue
            if self.graph is None:
                self._step()  # warm-up (kernel compilation) outside the capture
                with wp.ScopedCapture() as capture:
                    self._step()
                self.graph = capture.graph
                continue
            wp.capture_launch(self.graph)

    def write_joint_state(self, q: torch.Tensor | None = None, qd: torch.Tensor | None = None) -> None:
        """In-place joint state writes (captured buffers) followed by forward kinematics."""
        if q is not None:
            wp.to_torch(self.state_0.joint_q).copy_(q)
        if qd is not None:
            wp.to_torch(self.state_0.joint_qd).copy_(qd)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)


# ------------------------------------------------------------------------------------------------------- contact reading


@wp.kernel
def hand_object_contact_kernel(
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    margin0: wp.array(dtype=wp.float32),
    margin1: wp.array(dtype=wp.float32),
    force: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    shape_link: wp.array(dtype=wp.int32),
    shape_pad: wp.array(dtype=wp.int32),
    shape_object: wp.array(dtype=wp.int32),
    link_force: wp.array2d(dtype=wp.vec3),
    pad_force: wp.array2d(dtype=wp.vec3),
    link_present: wp.array2d(dtype=wp.int32),
    min_separation: wp.array(dtype=wp.float32),
):
    """Per hand-object contact row: the force on the hand link (net vector per (world, link) and per pad), whether the
    pair touches (separation <= 0 or a force), and the deepest separation per world."""
    i = wp.tid()
    if i >= count[0]:
        return
    a = shape0[i]
    b = shape1[i]
    if a < 0 or b < 0:
        return
    hand = int(-1)
    sign = float(1.0)
    if shape_object[b] != 0 and shape_link[a] >= 0:
        hand = a
    elif shape_object[a] != 0 and shape_link[b] >= 0:
        hand = b
        sign = -1.0
    if hand < 0:
        return
    w = shape_world[hand]
    xa = wp.transform_identity()
    xb = wp.transform_identity()
    if shape_body[a] >= 0:
        xa = body_q[shape_body[a]]
    if shape_body[b] >= 0:
        xb = body_q[shape_body[b]]
    pa = wp.transform_point(xa, point0[i])
    pb = wp.transform_point(xb, point1[i])
    sep = wp.dot(normal[i], pb - pa) - margin0[i] - margin1[i]
    f = sign * wp.spatial_top(force[i])  # force on the hand shape [N], world frame
    link = shape_link[hand]
    wp.atomic_add(link_force, w, link, f)
    if shape_pad[hand] >= 0:
        wp.atomic_add(pad_force, w, shape_pad[hand], f)
    if sep <= 0.0 or wp.length(f) > 0.0:
        link_present[w, link] = 1
    wp.atomic_min(min_separation, w, wp.min(sep, 0.0))


class ContactReader:
    """Hand-object contact summary per world, one kernel over the contact rows."""

    def __init__(self, stepper: Stepper, layout: Layout, links: int) -> None:
        m = stepper.model
        dev = m.device
        self.stepper, self.links = stepper, links
        W = m.world_count
        self.shape_object = wp.array(layout.shape_object, dtype=wp.int32, device=dev)
        self.shape_link = wp.array(layout.shape_link, dtype=wp.int32, device=dev)
        self.shape_pad = wp.array(layout.shape_pad, dtype=wp.int32, device=dev)
        self.link_force = wp.zeros((W, links), dtype=wp.vec3, device=dev)
        self.pad_force = wp.zeros((W, 5), dtype=wp.vec3, device=dev)
        self.link_present = wp.zeros((W, links), dtype=wp.int32, device=dev)
        self.min_separation = wp.zeros(W, dtype=wp.float32, device=dev)

    def read(self) -> dict[str, torch.Tensor]:
        s, c = self.stepper, self.stepper.contacts
        for a in (self.link_force, self.pad_force, self.link_present, self.min_separation):
            a.zero_()
        wp.launch(hand_object_contact_kernel, dim=c.rigid_contact_max,
                  inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1, c.rigid_contact_point0,
                          c.rigid_contact_point1, c.rigid_contact_normal, c.rigid_contact_margin0, c.rigid_contact_margin1,
                          s.observables.contact_f, s.model.shape_body, s.model.shape_world, s.state_0.body_q,
                          self.shape_link, self.shape_pad, self.shape_object],
                  outputs=[self.link_force, self.pad_force, self.link_present, self.min_separation], device=s.model.device)
        return {"link_force": wp.to_torch(self.link_force).clone(), "pad_force": wp.to_torch(self.pad_force).clone(),
                "link_present": wp.to_torch(self.link_present).bool(), "min_separation": wp.to_torch(self.min_separation).clone()}




@wp.kernel
def pair_separation_kernel(
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    margin0: wp.array(dtype=wp.float32),
    margin1: wp.array(dtype=wp.float32),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    group_a: wp.array(dtype=wp.int32),
    group_b: wp.array(dtype=wp.int32),
    min_separation: wp.array(dtype=wp.float32),
):
    """Deepest separation per world over the contact rows between a group-A shape and a group-B shape (stays at its
    initial value, +inf, without such a row)."""
    i = wp.tid()
    if i >= count[0]:
        return
    a = shape0[i]
    b = shape1[i]
    if a < 0 or b < 0:
        return
    if not ((group_a[a] != 0 and group_b[b] != 0) or (group_a[b] != 0 and group_b[a] != 0)):
        return
    xa = wp.transform_identity()
    xb = wp.transform_identity()
    if shape_body[a] >= 0:
        xa = body_q[shape_body[a]]
    if shape_body[b] >= 0:
        xb = body_q[shape_body[b]]
    sep = wp.dot(normal[i], wp.transform_point(xb, point1[i]) - wp.transform_point(xa, point0[i])) - margin0[i] - margin1[i]
    w = shape_world[a]
    if w < 0:
        w = shape_world[b]
    wp.atomic_min(min_separation, w, sep)


class PairSeparation:
    """Deepest separation per world between two shape groups (per model shape 0/1 flags), from the contact rows."""

    def __init__(self, stepper: Stepper, group_a: np.ndarray, group_b: np.ndarray) -> None:
        dev = stepper.model.device
        self.stepper = stepper
        self.group_a = wp.array(group_a.astype(np.int32), dtype=wp.int32, device=dev)
        self.group_b = wp.array(group_b.astype(np.int32), dtype=wp.int32, device=dev)
        self.out = wp.zeros(stepper.model.world_count, dtype=wp.float32, device=dev)

    def read(self) -> torch.Tensor:
        s, c = self.stepper, self.stepper.contacts
        self.out.fill_(float("inf"))
        wp.launch(pair_separation_kernel, dim=c.rigid_contact_max,
                  inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1, c.rigid_contact_point0,
                          c.rigid_contact_point1, c.rigid_contact_normal, c.rigid_contact_margin0, c.rigid_contact_margin1,
                          s.model.shape_body, s.model.shape_world, s.state_0.body_q, self.group_a, self.group_b],
                  outputs=[self.out], device=s.model.device)
        return wp.to_torch(self.out).clone()


# ------------------------------------------------------------------------------------------------------------ helpers


def quat_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of xyzw quaternions."""
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1),
    ), -2)


def matrix_quat_t(m: torch.Tensor) -> torch.Tensor:
    """xyzw quaternions (w >= 0) of rotation matrices ``(..., 3, 3)``."""
    w = 0.5 * torch.sqrt((1.0 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]).clamp_min(0.0))
    x = 0.5 * torch.sqrt((1.0 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]).clamp_min(0.0))
    y = 0.5 * torch.sqrt((1.0 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2]).clamp_min(0.0))
    z = 0.5 * torch.sqrt((1.0 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]).clamp_min(0.0))
    x = torch.copysign(x, m[..., 2, 1] - m[..., 1, 2])
    y = torch.copysign(y, m[..., 0, 2] - m[..., 2, 0])
    z = torch.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    q = torch.stack((x, y, z, w), -1)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
