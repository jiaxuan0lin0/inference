"""One episode's robot and scene at 240 Hz: the command path, the arm controller, the hand drive and MuJoCo's step.

Per physics tick, in the training's order: the delivered commands move the arm controller's ramp and set the hand's
drive on the joint state before the step; gravity is compensated for the arm joints outside their effort limit; then
collision, the contact law, the constraint solve and the implicit integration.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .contacts import ContactLaw
from .scene import DECIMATION, PHYSICS_HZ, TABLE, OBJECT, Scene

ARM, HAND = slice(0, 7), slice(7, 29)


@dataclass
class Randomization:
    """One episode's plant draw; the defaults are the nominal plant the training's playback runs."""

    arm_stiffness: np.ndarray
    arm_damping: np.ndarray
    hand_stiffness: np.ndarray
    hand_damping: np.ndarray
    arm_friction: np.ndarray
    surface_factors: np.ndarray
    """(6,) friction factors of the surface classes."""
    pad_scale: float = 1.0
    mass_place: float | None = None
    """The object's place in its mass range, [0, 1); None: the nominal mass."""

    @classmethod
    def nominal(cls) -> "Randomization":
        return cls(np.ones(7), np.ones(7), np.ones(22), np.ones(22), np.zeros(7), np.ones(6))

    @classmethod
    def draw(cls, rng: np.random.Generator, shared: dict) -> "Randomization":
        """A training environment's draw, with the ranges of the checkpoint's contract."""
        gains = shared["pd_gains"]["scale_range"]
        surface = {name: rng.uniform(*bounds) for name, bounds in shared["friction"]["ranges"].items()}
        classes = shared["friction"]["classes"]
        return cls(*(rng.uniform(*gains, n) for n in (7, 7, 22, 22)),
                   arm_friction=rng.uniform(*np.transpose(shared["arm_friction"]["ranges_nm"])),
                   surface_factors=np.array([surface[classes[name]] if classes[name] else 1.0
                                             for name in ("pad", "skin", "metal", "arm", "object", "table")]),
                   pad_scale=float(np.exp(rng.uniform(*np.log(shared["pad_stiffness"]["factor_range"])))),
                   mass_place=float(rng.random()))


def mass_range(nominal: float, shared: dict) -> tuple[float, float]:
    low, high = shared["object_mass"]["multipliers"]
    return low * nominal, min(high * nominal, shared["object_mass"]["max_object_mass_kg"])


class ArmRamp:
    """The FR3 controller's ramp: from its position toward each arrived joint target over one control step, its rate
    within libfranka's position-dependent velocity envelope, then a hold."""

    def __init__(self, command: dict, start: np.ndarray) -> None:
        envelope = command["velocity_envelope"]
        self.cap = np.asarray(command["velocity_limit_rad_s"])
        self.offset, self.gain, self.upper, self.lower = (np.asarray(envelope[name]) for name in (
            "offset_rad_s", "gain_rad_s2", "upper_rad", "lower_rad"))
        self.tolerance = envelope["tolerance_rad_s"]
        self.start = self.end = np.array(start, dtype=float)
        self.velocity, self.ticks = np.zeros(7), DECIMATION + 1

    def _limits(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up = np.maximum(-self.offset + np.sqrt(np.maximum(self.gain * (self.upper - q), 0)), 0)
        down = np.minimum(self.offset - np.sqrt(np.maximum(self.gain * (q - self.lower), 0)), 0)
        return np.maximum(down, -self.cap) + self.tolerance, np.minimum(up, self.cap) - self.tolerance

    def _position(self) -> np.ndarray:
        return self.start + min(self.ticks / DECIMATION, 1.0) * (self.end - self.start)

    def tick(self, target: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """The drive's position and velocity targets of this tick; ``target`` a newly arrived joint target."""
        dt = DECIMATION / PHYSICS_HZ
        if target is not None:
            value = self._position()
            desired = rate = (target - value) / dt
            upward = desired >= 0
            for at in (0, 1):
                low, high = self._limits(value + at * rate * dt)
                rate = np.where(upward, np.minimum(rate, high), np.maximum(rate, low))
            self.start, self.end, self.velocity = value, np.where(rate != desired, value + rate * dt, target), rate
            self.ticks = 0
        self.ticks = min(self.ticks + 1, DECIMATION + 1)
        return self._position(), self.velocity if self.ticks <= DECIMATION else np.zeros(7)


class Plant:
    """The scene at an episode's start; ``tick`` advances it one physics step."""

    def __init__(self, scene: Scene, drive: dict, shared: dict, randomization: Randomization,
                 joint_pos: np.ndarray, object_pose: np.ndarray, base_position: np.ndarray) -> None:
        self.scene, self.randomization = scene, randomization
        model = self.model = scene.model.__copy__()
        r, arm, body = randomization, scene.dofs[ARM], scene.object_body
        model.body_pos[scene.base_body] = base_position
        model.actuator_biasprm[:, 1] = scene.model.actuator_biasprm[:, 1] * r.arm_stiffness
        model.actuator_biasprm[:, 2] = scene.model.actuator_biasprm[:, 2] * r.arm_damping
        model.dof_frictionloss[arm] = r.arm_friction
        if r.mass_place is not None:
            low, high = mass_range(float(model.body_mass[body]), shared)
            scale = low * (high / low) ** r.mass_place / model.body_mass[body]
            model.body_mass[body] *= scale
            model.body_inertia[body] *= scale
        self.data = mujoco.MjData(model)
        if r.mass_place is not None or r.arm_friction.any():
            mujoco.mj_setConst(model, self.data)
        self.kp, self.kd, self.effort = drive["hand_kp"] * r.hand_stiffness, drive["hand_kd"] * r.hand_damping, drive["hand_effort"]
        self.law = ContactLaw(scene, r.surface_factors, r.pad_scale)
        self.law.inverse_weight = model.body_invweight0[:, 0].copy()
        self.ramp = ArmRamp(shared["base_actuation"]["command"], joint_pos[ARM])
        d = self.data
        d.qpos[scene.qpos] = joint_pos
        d.qpos[scene.object_qpos:scene.object_qpos + 7] = np.concatenate((object_pose[:3], np.roll(object_pose[3:], 1)))
        self._kinematics()

    def _kinematics(self) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    # -- the state after the last step ------------------------------------------------------------------------------

    @property
    def joint_pos(self) -> np.ndarray:
        return self.data.qpos[self.scene.qpos]

    @property
    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[self.scene.dofs]

    @property
    def object_pose(self) -> np.ndarray:
        """(7,) the object's pose in the environment frame, xyzw."""
        q = self.data.qpos[self.scene.object_qpos:self.scene.object_qpos + 7]
        return np.concatenate((q[:3], np.roll(q[3:], -1)))

    def body_pose(self, body) -> tuple[np.ndarray, np.ndarray]:
        """The world position and rotation matrix of ``body`` (or of several)."""
        return self.data.xpos[body], self.data.xmat[body].reshape(*np.shape(body), 3, 3)

    def forces(self) -> np.ndarray:
        """(rows, 2) the last step's contact force of every robot row on the object and on the table: the magnitude of
        its summed normal forces [N]."""
        d, scene = self.data, self.scene
        out = np.zeros((scene.rows, 2, 3))
        active = np.flatnonzero(d.contact.efc_address >= 0) if d.ncon else np.zeros(0, int)
        if len(active):
            geoms = d.contact.geom[active]
            normal = d.efc_force[d.contact.efc_address[active], None] * d.contact.frame[active, :3]
            for side, sign in ((0, 1.0), (1, -1.0)):
                row, other = scene.geom_row[geoms[:, side]], scene.geom_class[geoms[:, 1 - side]]
                for column, counterpart in enumerate((OBJECT, TABLE)):
                    hit = (row >= 0) & (other == counterpart)
                    np.add.at(out, (row[hit], column), sign * normal[hit])
        return np.linalg.norm(out, axis=-1)

    # -- a physics step ---------------------------------------------------------------------------------------------

    def gravity_compensation(self) -> np.ndarray:
        """(7,) the arm joint torques that hold the arm and the hand against gravity."""
        m, d, dofs = self.model, self.data, self.scene.dofs[ARM]
        joints = m.dof_jntid[dofs]
        body = m.jnt_bodyid[joints]
        weight = m.body_subtreemass[body, None] * m.opt.gravity
        return -np.einsum("ni,ni->n", d.xaxis[joints], np.cross(d.subtree_com[body] - d.xanchor[joints], weight))

    def tick(self, arm_target: np.ndarray | None, hand_target: np.ndarray, hand_feedforward: np.ndarray) -> None:
        m, d, scene = self.model, self.data, self.scene
        q, qd = self.joint_pos, self.joint_vel
        position, velocity = self.ramp.tick(arm_target)
        d.ctrl[:] = -m.actuator_biasprm[:, 1] * position - m.actuator_biasprm[:, 2] * velocity
        d.qfrc_applied[scene.dofs[ARM]] = self.gravity_compensation()
        d.qfrc_applied[scene.dofs[HAND]] = np.clip(
            self.kp * (hand_target - q[HAND]) - self.kd * qd[HAND] + hand_feedforward, -self.effort, self.effort)
        # mj_step's stages, the contact law between collision and constraint assembly.
        mujoco.mj_tendon(m, d)
        mujoco.mj_makeM(m, d)
        mujoco.mj_factorM(m, d)
        mujoco.mj_transmission(m, d)
        mujoco.mj_collision(m, d)
        self.law.apply(d)
        mujoco.mj_makeConstraint(m, d)
        mujoco.mj_island(m, d)
        mujoco.mj_projectConstraint(m, d)
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_fwdActuation(m, d)
        mujoco.mj_fwdAcceleration(m, d)
        mujoco.mj_fwdConstraint(m, d)
        mujoco.mj_implicit(m, d)
        self._kinematics()


__all__ = ["ArmRamp", "Plant", "Randomization", "mass_range"]
