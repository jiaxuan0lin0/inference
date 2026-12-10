"""The physics engine of the benchmark: CPU MuJoCo 4.0, one MjModel / MjData per lane, 240 Hz.

API (builders B / C)::

    assets = load_static(static_pt, objects_pt)              # evalbench.assets.static
    engine = Engine(assets, PhysicsParams.load("A"))         # or "B"
    engine.reset(lane, spec, draw)                           # EpisodeSpec + PhysicsDraw (evalbench.engine.randomization)
    robot.control(engine)                                    # evalbench.control.RobotSide writes engine.set_torques(...)
                                                             #   and engine.set_drive_targets(...)
    engine.step()                                            # one physics tick of every active lane
    engine.q / engine.qd                                     # (L, 29) canonical joints (FR3 then SHARPA_JOINT_NAMES)
    engine.body_link_poses() / engine.body_com_poses()       # (L, B, 7) xyz + xyzw, IsaacLab robot body order
    engine.object_root_pose() / engine.object_com_pose()     # (L, 7): the root ORIGIN (the native judge's height) / COM
    engine.object_velocity()                                 # (L, 6) [linear at the root origin, angular], world
    engine.body_link_velocity(name)                          # (L, 6) [linear at the link origin, angular], world
    engine.link8_pose() / engine.palm_pose()                 # (L, 7)
    engine.contacts(lane)                                    # ContactBatch of the last tick (+ the pre-tick body poses)
    engine.partner_forces()                                  # (L, B, 2) |normal-force resultant| per robot body vs
                                                             #   Object / Table (IsaacLab contact sensors' force matrix)
    engine.gravity_compensation()                            # (L, 7) PhysX-style gravity compensation of the arm joints
    engine.render_model(lane)                                # (MjModel, MjData) with visuals, synced to the lane
    engine.time_s                                            # (L,) simulated time since the lane's reset

Hand modes (evalbench.assets.hand_modes; per lane, the episode's method declares it): the robot side's IdealPD drives
the hand in both; the hand joints' armature and friction (``frictionloss``) are the mode's - ``mit`` the compiled
scene's (the training's hand, unchanged; no joint friction, as the training's PhysX in effect applies none: see
evalbench.assets.hand_modes), ``angle`` the official angle-mode USD's (``set_hand_joints``).

World frame = the IsaacLab environment frame (table top z = 0). The arm's joint PD is PhysX's implicit joint drive in the
model (evalbench/engine/scene.py: one ``drive/<joint>`` actuator per arm joint), its gains the lane's plant (nominal x
the episode's draw, written by randomization.apply_physics). A tick: the robot side reads the state and sets the 29
joint torques (the arm's: the joint effort target) and the arm drive's position / velocity targets, then ``step`` runs
``mj_step2`` (actuation, constraint solve, integration) on the state ``mj_step1``
prepared, records the tick's contacts with their solved forces and the body poses they were detected at (PhysX's
report of the step just simulated; the palmar classifier works in those body frames), and runs ``mj_step1`` on the new
state (kinematics, COMs, collision detection, velocities: every accessor is current).

Hot path: per lane one mj_step2 + one mj_step1; contact extraction vectorised over the lane's contacts (elliptic cones:
the contact-frame forces are the constraint forces at ``efc_address``); no per-contact Python loop.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from evalbench.assets.static import SceneAssets, xyzw_to_wxyz
from evalbench.core.cache import BoundedCache
from evalbench.engine.params import PhysicsParams
from evalbench.engine.scene import (GROUND_BODY, OBJECT_BODY, TABLE_BODY, SceneIndex, build_scene, drive_control, drive_law,
                                    pair_friction)

PALM_BODY = "right_hand_C_MC"
# Per-object models (compiled physics model, render model) an engine keeps per lane: the object the lane runs. A lane
# that moves on to another object drops the previous one's (core/cache.py; unbounded caches grew R1's runner lanes by
# ~0.5 GB per object visited).
OBJECTS_PER_LANE = 1
LINK8_BODY = "fr3_link8"
FR3_JOINTS = 7
# The hand joints' fields a hand mode sets (Engine.set_hand_joints): model field -> SceneAssets.hand_mode key.
HAND_JOINT_FIELDS = {"dof_armature": "armature", "dof_frictionloss": "friction"}


def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.concatenate((q[..., 1:], q[..., :1]), axis=-1)


def quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


@dataclass
class ContactBatch:
    """The contacts of one lane after a tick, ``n`` rows; side a is the robot body when one side is robot (else the
    Object against the Table / Ground). ``normal`` points from b to a; ``normal_force`` >= 0 [N]; ``friction`` is the
    friction force on a (world) [N]. ``piece_a`` / ``piece_b``: hull-piece ids (assets.static.Hull.piece).
    ``body_poses``: (nbody, 7) MuJoCo body poses (xyz + xyzw) at detection (before the tick's integration), indexed by
    ``body_id_a`` / ``body_id_b``."""
    body_a: list
    body_b: list
    body_id_a: np.ndarray
    body_id_b: np.ndarray
    piece_a: np.ndarray
    piece_b: np.ndarray
    position: np.ndarray
    normal: np.ndarray
    normal_force: np.ndarray
    friction: np.ndarray
    distance: np.ndarray
    body_poses: np.ndarray
    geom_a: np.ndarray
    geom_b: np.ndarray

    def __len__(self) -> int:
        return len(self.normal_force)

    def to_contacts(self) -> list:
        from evalbench.core.types import Contact

        return [Contact(self.body_a[k], self.body_b[k], int(self.piece_a[k]), int(self.piece_b[k]), self.position[k],
                        self.normal[k], float(self.normal_force[k]), self.friction[k]) for k in range(len(self))]


class Lane:
    """One lane's model, data and lookups."""

    def __init__(self, model: mujoco.MjModel, index: SceneIndex):
        self.model = model
        self.data = mujoco.MjData(model)
        self.index = index
        self.nominal_pair_friction = model.pair_friction[:, :2].copy()
        self.nominal_frictionloss = model.dof_frictionloss.copy()
        # The compiled hand joints (the MIT hand's), restored when the lane takes the MIT hand.
        hand = index.dadr[FR3_JOINTS:]
        self.nominal_hand = {field: getattr(model, field)[hand].copy() for field in HAND_JOINT_FIELDS}
        self.hand_mode = "mit"
        # The arm drive's plant gains (7,) (randomization.apply_physics: nominal x the episode's draw).
        self.drive_stiffness = np.zeros(FR3_JOINTS)
        self.drive_damping = np.zeros(FR3_JOINTS)
        self.active = True
        self.time = 0.0
        self.contacts: ContactBatch | None = None
        self.mass_model = "capped"           # the object's mass properties on this lane (Engine.prepare sets it)
        names = index.geom_body_name
        # Per geom: the contact side's rank (robot < Object < Table < Ground), the IsaacLab robot body index (-1: not
        # a robot body) and the partner column of the IsaacLab sensors (0 Object, 1 Table, -1 neither).
        self.geom_rank = np.array([_side_rank(b) for b in names])
        lookup = {b: k for k, b in enumerate(index.robot_body_names)}
        self.geom_robot = np.array([lookup.get(b, -1) for b in names])
        self.geom_partner = np.array([0 if b == OBJECT_BODY else 1 if b == TABLE_BODY else -1 for b in names])
        self.geom_name = np.array(names, dtype=object)


class Engine:
    """Per-lane CPU MuJoCo models (module docstring). ``lanes``: number of lanes; each lane's object is set by its
    reset (an object's model is compiled once and copied per lane; the compiled and render models of at most
    ``OBJECTS_PER_LANE`` objects per lane are kept)."""

    def __init__(self, assets: SceneAssets, params: PhysicsParams, lanes: int = 1):
        self.assets = assets
        self.params = params
        self.lanes: list[Lane | None] = [None] * lanes
        self._compiled = BoundedCache(OBJECTS_PER_LANE * lanes)     # (object key, mass model) -> (model, index)
        self._render = BoundedCache(OBJECTS_PER_LANE * lanes)       # (object key, mass model) -> (model, index, data)
        self.torques = np.zeros((lanes, len(self._joint_names())))
        # The arm drive's position and velocity targets of this tick (L, 2, 7).
        self.drive_targets = np.zeros((lanes, 2, FR3_JOINTS))
        self._drive_lag = drive_law(assets)[0]
        self.com_local = np.stack([assets.body(n).com for n in assets.body_names])
        self._states = None

    @staticmethod
    def _joint_names():
        from evalbench.engine.scene import canonical_joint_names

        return canonical_joint_names()

    @property
    def num_lanes(self) -> int:
        return len(self.lanes)

    def compiled(self, object_key: str, mass_model: str = "capped") -> tuple[mujoco.MjModel, SceneIndex]:
        """The compiled model of an object with its ``capped`` or ``uncapped`` mass properties (an exported pair
        carries both under one key, so the mass model is part of the cache key)."""
        def build():
            return build_scene(self.assets, self.assets.object_asset(object_key, mass_model=mass_model), self.params)

        return self._compiled.get((object_key, mass_model), build)

    # -- reset ------------------------------------------------------------------------------------------------------
    def prepare(self, lane: int, key: str, draw, mass_model: str = "capped", hand_mode: str = "mit") -> "Lane":
        """Put object ``key``'s model (with ``mass_model``'s mass properties) on ``lane`` (a fresh copy of its compiled
        model when the object or its mass model changes) with the ``hand_mode``'s hand joints (``set_hand_joints``),
        the physics ``draw`` (PhysicsDraw; evalbench.engine.randomization.apply_physics) and zeroed data; the state is
        set by ``reset`` or ``set_state``."""
        from evalbench.engine.randomization import apply_physics

        base, index = self.compiled(key, mass_model)
        current = self.lanes[lane]
        if current is None or current.index.object_key != key or current.mass_model != mass_model:
            current = Lane(copy.copy(base), index)
            current.mass_model = mass_model
            self.lanes[lane] = current
        mujoco.mj_resetData(current.model, current.data)
        self.set_hand_joints(current, hand_mode)
        apply_physics(current, draw, self.assets)
        self.torques[lane] = 0.0
        self.drive_targets[lane] = 0.0
        current.time = 0.0
        current.active = True
        current.contacts = None
        return current

    def reset(self, lane: int, spec, draw, hand_mode: str = "mit") -> None:
        """Start ``spec`` (EpisodeSpec) on ``lane`` with the physics ``draw``: the arm at ``spec.start_arm_q``, the hand
        at ``spec.start_hand_q``, zero velocities; the object at the rest quaternion turned by the yaw about world z,
        its root origin at (object_xy, rest_height_m + the spawn clearance), at rest (core/mdp/arm_starts.py
        object_start_pose). The hand joints are the ``hand_mode``'s (``set_hand_joints``; the robot side's actuator
        takes the same mode; default the training's MIT hand)."""
        mass_model = episode_mass_model(spec)
        current = self.prepare(lane, object_key(spec, self.assets, extra=mass_model != "capped"), draw, mass_model,
                               hand_mode)
        d, ix = current.data, current.index
        d.qpos[ix.qadr[:FR3_JOINTS]] = np.asarray(spec.start_arm_q, dtype=np.float64)
        # The drive holds the start joints until the robot side's first tick writes its targets.
        self.drive_targets[lane, 0] = d.qpos[ix.qadr[:FR3_JOINTS]]
        d.qpos[ix.qadr[FR3_JOINTS:]] = np.asarray(spec.start_hand_q, dtype=np.float64)
        if spec.object_start_pose is not None:
            # The manifest's written placement (rest height + spawn clearance as the training reset writes it).
            pose = np.asarray(spec.object_start_pose, dtype=np.float64)
            position, quat = pose[:3], pose[3:7]
        else:
            half = 0.5 * float(spec.object_yaw_rad)
            turn = np.array([0.0, 0.0, np.sin(half), np.cos(half)])
            quat = quat_mul_xyzw(turn, np.asarray(spec.rest_quaternion, dtype=np.float64))
            position = [float(spec.object_xy[0]), float(spec.object_xy[1]),
                        float(spec.rest_height_m) + spawn_clearance(spec, self.assets)]
        d.qpos[ix.object_qadr:ix.object_qadr + 3] = position
        d.qpos[ix.object_qadr + 3:ix.object_qadr + 7] = xyzw_to_wxyz(quat / np.linalg.norm(quat))
        self.set_state(lane)

    def set_hand_joints(self, ln: "Lane", hand_mode: str) -> None:
        """The lane's hand joints for ``hand_mode``: ``mit`` restores the compiled scene's armature and friction;
        ``angle`` takes the official angle-mode USD's (SceneAssets.hand_mode; its joint friction as a Coulomb
        ``frictionloss`` [N m]). Before mj_setConst (apply_physics), so the model's constants see the armature."""
        from evalbench.assets.hand_modes import HAND_MODES

        if hand_mode not in HAND_MODES:
            raise ValueError(f"A hand mode is one of {HAND_MODES}, got {hand_mode!r}.")
        hand = ln.index.dadr[FR3_JOINTS:]
        values = ln.nominal_hand if hand_mode == "mit" else {
            field: self.assets.hand_mode(hand_mode)[key] for field, key in HAND_JOINT_FIELDS.items()}
        for field in HAND_JOINT_FIELDS:
            getattr(ln.model, field)[hand] = values[field]
        ln.hand_mode = hand_mode

    def set_state(self, lane: int, *, joint_pos=None, joint_vel=None, object_pose=None, object_velocity=None) -> None:
        """Overwrite a lane's state (canonical joints; object root pose xyz + xyzw; object velocity [linear at the root
        origin, angular] world) and recompute everything that depends on it (replays and gates)."""
        ln = self.lanes[lane]
        m, d, ix = ln.model, ln.data, ln.index
        if joint_pos is not None:
            d.qpos[ix.qadr] = np.asarray(joint_pos, dtype=np.float64)
        if joint_vel is not None:
            d.qvel[ix.dadr] = np.asarray(joint_vel, dtype=np.float64)
        if object_pose is not None:
            pose = np.asarray(object_pose, dtype=np.float64)
            d.qpos[ix.object_qadr:ix.object_qadr + 3] = pose[:3]
            d.qpos[ix.object_qadr + 3:ix.object_qadr + 7] = xyzw_to_wxyz(pose[3:])
        if object_velocity is not None:
            vel = np.asarray(object_velocity, dtype=np.float64)
            quat = d.qpos[ix.object_qadr + 3:ix.object_qadr + 7]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, quat)
            # The free joint: linear velocity of the body origin in world, angular velocity in the body frame.
            d.qvel[ix.object_dadr:ix.object_dadr + 3] = vel[:3]
            d.qvel[ix.object_dadr + 3:ix.object_dadr + 6] = rot.reshape(3, 3).T @ vel[3:]
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_step1(m, d)
        ln.contacts = None

    # -- stepping ---------------------------------------------------------------------------------------------------
    def set_torques(self, torques: np.ndarray, lanes=None) -> None:
        """(L, 29) joint torques [N m] in canonical order for this tick."""
        if lanes is None:
            self.torques[:] = torques
        else:
            self.torques[lanes] = torques

    def set_drive_targets(self, position: np.ndarray, velocity: np.ndarray, lanes=None) -> None:
        """(L, 7) the arm drive's position [rad] and velocity [rad/s] targets for this tick (PhysX's joint position /
        velocity targets; the lane's plant gains turn them into the drive's control, scene.drive_control)."""
        rows = slice(None) if lanes is None else lanes
        self.drive_targets[rows, 0] = position
        self.drive_targets[rows, 1] = velocity

    def step(self) -> None:
        for k, ln in enumerate(self.lanes):
            if ln is None or not ln.active:
                continue
            m, d, ix = ln.model, ln.data, ln.index
            d.ctrl[ix.actuator] = self.torques[k]
            d.ctrl[ix.drive] = drive_control(ln.drive_stiffness, ln.drive_damping, self.drive_targets[k, 0],
                                             self.drive_targets[k, 1], m.opt.timestep, self._drive_lag)
            poses = np.concatenate((d.xpos, _wxyz_to_xyzw(d.xquat)), axis=-1)
            mujoco.mj_step2(m, d)
            ln.contacts = self._extract(ln, poses)
            mujoco.mj_step1(m, d)
            ln.time += m.opt.timestep

    def _extract(self, ln: Lane, poses: np.ndarray) -> ContactBatch:
        m, d, ix = ln.model, ln.data, ln.index
        n = d.ncon
        con = d.contact
        geom = np.asarray(con.geom[:n]).reshape(n, 2) if n else np.zeros((0, 2), dtype=np.int64)
        frame = np.asarray(con.frame[:n]).reshape(n, 3, 3) if n else np.zeros((0, 3, 3))
        adr = np.asarray(con.efc_address[:n]) if n else np.zeros(0, dtype=np.int64)
        dim = np.asarray(con.dim[:n]) if n else np.zeros(0, dtype=np.int64)
        force = np.zeros((n, 3))
        live = adr >= 0
        if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
            force[live, 0] = d.efc_force[adr[live]]
            tangential = live & (dim >= 3)
            force[tangential, 1] = d.efc_force[adr[tangential] + 1]
            force[tangential, 2] = d.efc_force[adr[tangential] + 2]
        else:
            out = np.zeros(6)
            for c in np.flatnonzero(live):
                mujoco.mj_contactForce(m, d, int(c), out)
                force[c] = out[:3]
        # f = force in the contact frame, applied by geom 1 on geom 2 along the frame (normal from geom 1 to geom 2).
        world = np.einsum("nij,ni->nj", frame, force)
        rank = ln.geom_rank
        swap = rank[geom[:, 0]] > rank[geom[:, 1]]
        ga = np.where(swap, geom[:, 1], geom[:, 0])
        gb = np.where(swap, geom[:, 0], geom[:, 1])
        normal_12 = frame[:, 0, :]
        # Normal from b to a: geom 1 -> geom 2 reversed when a = geom 1.
        normal = np.where(swap[:, None], normal_12, -normal_12)
        normal_force = force[:, 0]
        friction_on_2 = world - normal_force[:, None] * normal_12
        friction = np.where(swap[:, None], friction_on_2, -friction_on_2)
        names = ln.geom_name
        return ContactBatch(list(names[ga]), list(names[gb]), m.geom_bodyid[ga], m.geom_bodyid[gb],
                            ix.geom_piece[ga], ix.geom_piece[gb], np.asarray(con.pos[:n]).reshape(n, 3).copy(), normal,
                            normal_force, friction, np.asarray(con.dist[:n]).copy(), poses, ga, gb)

    # -- accessors --------------------------------------------------------------------------------------------------
    def _gather(self, fn, shape):
        out = np.full((self.num_lanes, *shape), np.nan)
        for k, ln in enumerate(self.lanes):
            if ln is not None:
                out[k] = fn(ln)
        return out

    @property
    def q(self) -> np.ndarray:
        return self._gather(lambda ln: ln.data.qpos[ln.index.qadr], (len(self._joint_names()),))

    @property
    def qd(self) -> np.ndarray:
        return self._gather(lambda ln: ln.data.qvel[ln.index.dadr], (len(self._joint_names()),))

    @property
    def time_s(self) -> np.ndarray:
        return np.array([np.nan if ln is None else ln.time for ln in self.lanes])

    def body_link_poses(self) -> np.ndarray:
        nb = len(self.assets.body_names)
        return self._gather(lambda ln: np.concatenate((ln.data.xpos[ln.index.robot_body_ids],
                                                       _wxyz_to_xyzw(ln.data.xquat[ln.index.robot_body_ids])), -1),
                            (nb, 7))

    def body_com_poses(self) -> np.ndarray:
        """COM position and the link orientation (IsaacLab's body_com_pose_w orientation is the COM frame's: compare
        with the exported COM quaternion composed on the link quaternion where that matters)."""
        nb = len(self.assets.body_names)

        def fn(ln):
            ids = ln.index.robot_body_ids
            return np.concatenate((ln.data.xipos[ids], _wxyz_to_xyzw(ln.data.xquat[ids])), -1)

        return self._gather(fn, (nb, 7))

    def _body_pose(self, ln: Lane, body: int) -> np.ndarray:
        return np.concatenate((ln.data.xpos[body], _wxyz_to_xyzw(ln.data.xquat[body])))

    def object_root_pose(self) -> np.ndarray:
        return self._gather(lambda ln: self._body_pose(ln, ln.index.object_body), (7,))

    def object_com_pose(self) -> np.ndarray:
        return self._gather(lambda ln: np.concatenate((ln.data.xipos[ln.index.object_body],
                                                       _wxyz_to_xyzw(ln.data.xquat[ln.index.object_body]))), (7,))

    def _velocity(self, ln: Lane, body: int) -> np.ndarray:
        out = np.zeros(6)
        mujoco.mj_objectVelocity(ln.model, ln.data, mujoco.mjtObj.mjOBJ_XBODY, body, out, 0)
        return np.concatenate((out[3:], out[:3]))

    def object_velocity(self) -> np.ndarray:
        return self._gather(lambda ln: self._velocity(ln, ln.index.object_body), (6,))

    def body_link_velocity(self, name: str) -> np.ndarray:
        k = self.assets.body_names.index(name)
        return self._gather(lambda ln: self._velocity(ln, ln.index.robot_body_ids[k]), (6,))

    def link8_pose(self) -> np.ndarray:
        k = self.assets.body_names.index(LINK8_BODY)
        return self._gather(lambda ln: self._body_pose(ln, ln.index.robot_body_ids[k]), (7,))

    def palm_pose(self) -> np.ndarray:
        k = self.assets.body_names.index(PALM_BODY)
        return self._gather(lambda ln: self._body_pose(ln, ln.index.robot_body_ids[k]), (7,))

    def contacts(self, lane: int) -> ContactBatch | None:
        return self.lanes[lane].contacts

    def state(self):
        """Every lane's state after the last tick as the judges and the sensing tiers read it (a TickState of
        evalbench.judge.shim, built by evalbench.judge.engine_state.EngineStates on the committed robot layout)."""
        if self._states is None:
            from evalbench.judge.engine_state import EngineStates
            from evalbench.judge.shim import DEFAULT_LAYOUT_PATH, RobotLayout

            self._states = EngineStates(self, RobotLayout.from_json(DEFAULT_LAYOUT_PATH))
        return self._states.read()

    def partner_forces(self) -> np.ndarray:
        """(L, B, 2): per robot body (IsaacLab order) the magnitude of its normal-force resultant from the Object and
        from the Table on the last tick (IsaacLab's force-matrix contact sensors filtered on Object then Table)."""
        nb = len(self.assets.body_names)

        def fn(ln):
            out = np.zeros((nb, 2, 3))
            c = ln.contacts
            if c is None or not len(c):
                return np.zeros((nb, 2))
            ka, partner = ln.geom_robot[c.geom_a], ln.geom_partner[c.geom_b]
            keep = (ka >= 0) & (partner >= 0)
            np.add.at(out, (ka[keep], partner[keep]), c.normal[keep] * c.normal_force[keep, None])
            return np.linalg.norm(out, axis=-1)

        return self._gather(fn, (nb, 2))

    def object_table_force(self) -> np.ndarray:
        """(L,) |normal-force resultant| between the Object and the Table on the last tick."""
        def fn(ln):
            c = ln.contacts
            if c is None or not len(c):
                return 0.0
            keep = (ln.geom_partner[c.geom_a] == 0) & (ln.geom_partner[c.geom_b] == 1)
            return float(np.linalg.norm((c.normal[keep] * c.normal_force[keep, None]).sum(0)))

        return self._gather(fn, ())

    def gravity_compensation(self) -> np.ndarray:
        """(L, 7): per FR3 joint the torque that holds the robot's own links against gravity (PhysX's
        gravity_compensation_forces of the articulation: every link below the joint, the hand and bracket included, the
        object not): tau_j = -g . (a_j x M_j (c_j - p_j)) with a_j / p_j the joint's world axis / anchor and M_j / c_j
        the mass / COM of the subtree the joint moves."""
        def fn(ln):
            m, d, ix = ln.model, ln.data, ln.index
            jnt = ix.jnt[:FR3_JOINTS]
            body = m.jnt_bodyid[jnt]
            lever = d.subtree_com[body] - d.xanchor[jnt]
            moment = np.cross(d.xaxis[jnt], m.body_subtreemass[body][:, None] * lever)
            return -moment @ m.opt.gravity

        return self._gather(fn, (FR3_JOINTS,))

    def render_model(self, lane: int) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """The lane's object's render model (robot render meshes, object visual mesh, hulls in group 3) with a data
        synced to the lane's state (same joints and bodies; kinematics recomputed)."""
        ln = self.lanes[lane]
        key = (ln.index.object_key, ln.mass_model)

        def build():
            model, index = build_scene(self.assets, self.assets.object_asset(key[0], mass_model=key[1]), self.params,
                                       visuals=True)
            return model, index, mujoco.MjData(model)

        model, index, data = self._render.get(key, build)
        model.body_pos[index.root_body] = ln.model.body_pos[ln.index.root_body]
        data.qpos[:] = ln.data.qpos
        mujoco.mj_kinematics(model, data)
        # The cameras and lights (mj_kinematics leaves cam_xpos / cam_xmat unset: the fixed overview camera rendered black).
        mujoco.mj_comPos(model, data)
        mujoco.mj_camlight(model, data)
        return model, data


def _side_rank(body: str) -> int:
    if body == OBJECT_BODY:
        return 1
    if body == TABLE_BODY:
        return 2
    if body == GROUND_BODY:
        return 3
    return 0


def episode_mass_model(spec) -> str:
    """The object's mass properties an episode runs with: the heavy challenge's frozen episodes (manifest label
    ``challenge == "heavy"``) the exported uncapped masses (no mass draw: the training range is capped at 0.5 kg), every
    other episode the capped ones. The manifest owns it, like the table-height shift."""
    return "uncapped" if spec.labels.get("challenge") == "heavy" else "capped"


def object_key(spec, assets: SceneAssets, *, extra: bool = False) -> str:
    """The engine's object key of an EpisodeSpec: the training catalog key when the target's object is a training
    object, else ``<object>@<scale>`` (objects.pt). ``extra``: prefer the exported pair (the uncapped mass model of a
    training object needs its objects.pt entry)."""
    key = spec.target.object_key
    # objects.pt keys a non-training object "<name>@<scale>" (export_objects); the manifests' object keys differ in
    # their scale suffix per source (G2 "<name>__s<scale>", the dataset splits "<name>_s<scale>"), so the name comes
    # from the manifest's object_name label.
    pair = f"{spec.labels['object_name']}@{float(spec.target.scale):.2f}"
    if extra and pair in assets.extra_objects:
        return pair
    if key in assets.training_object_keys or key in assets.extra_objects:
        return key
    if pair in assets.extra_objects:
        return pair
    raise KeyError(f"No exported physics for object {key!r} at scale {spec.target.scale}.")


def spawn_clearance(spec, assets: SceneAssets) -> float:
    """The object's spawn clearance above its resting height: ``spec.labels['spawn_clearance_m']`` when the protocol
    gives it, else the training catalog's value for training objects (the TargetSet's)."""
    if "spawn_clearance_m" in spec.labels:
        return float(spec.labels["spawn_clearance_m"])
    key = spec.target.object_key
    if key in assets.training_object_keys:
        return float(assets.catalog_spec(key).get("spawn_clearance_m", 0.0))
    raise KeyError(f"EpisodeSpec {spec.episode_id}: labels['spawn_clearance_m'] is needed for object {key!r}.")


__all__ = ["ContactBatch", "Engine", "LINK8_BODY", "Lane", "PALM_BODY", "object_key", "quat_mul_xyzw",
           "spawn_clearance"]
