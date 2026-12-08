"""The IsaacLab surface the repository's AdjustOnTable task state reads, backed by a simulator-agnostic state.

The judge runs the repository's own ``AdjustOnTableTaskState`` (stages/adjustontable/task_state.py) - its ladder, lift,
lifecycle, contact safety, palmar contact walk, finger-node / rope terms and every torch reference path - on a small
stand-in for the IsaacLab environment. This module is that stand-in and nothing else: the articulation and rigid-object
data views (``.torch`` tensors updated in place every physics tick), the contact sensors' configuration, the combined hand
contact view (the per-(body, partner) normal-force matrix and the raw contact buffers the palmar walk reads, in PhysX's
layout), the arm / bracket contact monitor, and the counters and managers the task state reads. Nothing here decides
anything; ``ContactStreams`` converts a tick's contacts (``evalbench.core.types.Contact`` lists from any engine, or the
PhysX buffers recorded in IsaacLab) into the two inputs PhysX gives the task state.

Conventions: one lane per environment; the judge's world frame is the environment frame (``env_origins`` zero) unless a
replay of IsaacLab records passes its origins; joints in the canonical order FR3 then SHARPA_JOINT_NAMES; bodies in the
robot layout's order (the IsaacLab articulation's, recorded once from the scene: ``RobotLayout``); quaternions xyzw.

Welded parts re-implemented here (covered by gates/judge_*): ``ArmContacts`` (stages/adjustontable/arm_contacts.py's
ArmContactMonitor launches a CUDA-only CachedLaunch of its kernel; here the same per-body norms and sums in torch) and the
hand contact view (core/sensing/hand_contact_view.py reads PhysX's tensor API).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from isaaclab.utils.string import resolve_matching_names

from manipulation.robots import FR3_SHARPA_ALL_JOINT_NAMES, SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    ARM_CONTACT_SENSOR_NAMES,
    HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES,
)

wp.init()

# The filter partners of every hand / arm contact sensor, in the scene's order (core/scene/scene_cfg.py).
PARTNERS = ("object", "table")
OBJECT_PARTNER, TABLE_PARTNER = 0, 1
# The raw contact capacity per (sensor body, environment) of the shim's buffers (PhysX's per-prim capacity is 64 for the
# palm, 1 for the other hand sensors x the combined view's rows; the shim only needs to hold every contact of a tick).
RAW_CONTACTS_PER_ROW = 64


@dataclass
class RobotLayout:
    """The FR3 + Sharpa articulation's static description the task state reads (recorded once from the IsaacLab scene by
    gates/judge_capture_isaaclab.py; builder A's engine exports the same names and frames).

    Attributes:
        joint_names: The joints in the canonical order (FR3_SHARPA_ALL_JOINT_NAMES).
        body_names: The articulation's bodies, in the IsaacLab articulation's order (every body pose is given in it).
        joint_pos_limits: (J, 2) hard limits [rad] as the running scene has them (after the hand action wrote the
            mechanical stops).
        soft_joint_pos_limits: (J, 2) the soft limits [rad] (the hand's command range).
        joint_vel_limits: (J,) [rad/s].
        hand_stiffness / hand_damping / hand_effort_limit: (22,) the Sharpa IdealPD actuator's nominal Kp, Kd and effort
            limit in SHARPA_JOINT_NAMES order.
        default_root_pose: (7,) the FR3 base pose in the environment frame (xyzw).
        sensor_bodies: Contact sensor name -> the robot body it reports (the scene's ``{ENV}/Robot/<body>`` prims).
    """

    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    joint_pos_limits: np.ndarray
    soft_joint_pos_limits: np.ndarray
    joint_vel_limits: np.ndarray
    hand_stiffness: np.ndarray
    hand_damping: np.ndarray
    hand_effort_limit: np.ndarray
    default_root_pose: np.ndarray
    sensor_bodies: dict
    # The IsaacLab articulation's own joint order (PhysX's): the sensor model draws its per-joint reading noise in it
    # (sensing/tiers.py); None: the canonical order.
    articulation_joint_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.articulation_joint_names is not None:
            self.articulation_joint_names = tuple(self.articulation_joint_names)
            if sorted(self.articulation_joint_names) != sorted(FR3_SHARPA_ALL_JOINT_NAMES):
                raise ValueError("The articulation joint order must hold the canonical joints.")
        if tuple(self.joint_names) != tuple(FR3_SHARPA_ALL_JOINT_NAMES):
            raise ValueError("The robot layout's joints must be the canonical FR3 + Sharpa order.")
        for name in ("joint_pos_limits", "soft_joint_pos_limits", "joint_vel_limits", "hand_stiffness", "hand_damping",
                     "hand_effort_limit", "default_root_pose"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.float32))
        missing = [s for s in HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES + ARM_CONTACT_SENSOR_NAMES
                   if self.sensor_bodies.get(s) not in self.body_names]
        if missing:
            raise ValueError(f"The robot layout lacks the bodies of contact sensors {missing}.")

    def to_json(self, path) -> None:
        payload = {k: (v.tolist() if isinstance(v, np.ndarray) else (list(v) if isinstance(v, tuple) else v))
                   for k, v in self.__dict__.items()}
        Path(path).write_text(json.dumps(payload, indent=1))

    @classmethod
    def from_json(cls, path) -> RobotLayout:
        payload = json.loads(Path(path).read_text())
        payload["joint_names"] = tuple(payload["joint_names"])
        payload["body_names"] = tuple(payload["body_names"])
        return cls(**payload)

    def body_index(self, name: str) -> int:
        return self.body_names.index(name)


DEFAULT_LAYOUT_PATH = Path(__file__).resolve().parent / "data" / "fr3_sharpa_layout.json"


class Field:
    """One data field as IsaacLab 3.0 exposes it (``.torch``), a persistent tensor written in place."""

    __slots__ = ("torch",)

    def __init__(self, tensor: torch.Tensor) -> None:
        self.torch = tensor


class IdealPDActuator:
    """The hand actuator group the task state's meters look up by class name (core/sensing/hand_command_over_limit.py):
    the nominal gains and effort limit; the meters themselves are off in the judge."""

    is_implicit_model = False

    def __init__(self, joint_names, stiffness, damping, effort_limit) -> None:
        self.joint_names = list(joint_names)
        self.stiffness, self.damping, self.effort_limit = stiffness, damping, effort_limit
        self.computed_effort = torch.zeros_like(stiffness)


def _permuted(layout: RobotLayout, order: list[int]) -> SimpleNamespace:
    """The layout's per-joint arrays in the joint order ``order`` (indices into the canonical order)."""
    return SimpleNamespace(**{**layout.__dict__, "joint_pos_limits": layout.joint_pos_limits[order],
                              "soft_joint_pos_limits": layout.soft_joint_pos_limits[order],
                              "joint_vel_limits": layout.joint_vel_limits[order]})


class ShimArticulation:
    """The robot: names, find_joints / find_bodies (IsaacLab's matching rule) and the data views."""

    def __init__(self, layout: RobotLayout, num_envs: int, device, joint_names=None) -> None:
        """``joint_names``: the joint order of the data views (default the canonical order; its limits follow)."""
        self.joint_names = list(layout.joint_names if joint_names is None else joint_names)
        order = [list(layout.joint_names).index(name) for name in self.joint_names]
        if order != list(range(len(order))):
            layout = _permuted(layout, order)
        self.body_names = list(layout.body_names)
        self.num_base_dofs = 0
        J, B = len(self.joint_names), len(self.body_names)
        f = lambda *shape: torch.zeros(*shape, dtype=torch.float32, device=device)  # noqa: E731
        expand = lambda array: torch.as_tensor(array, device=device).expand(num_envs, *array.shape).clone()  # noqa: E731
        root = expand(layout.default_root_pose)
        self.data = SimpleNamespace(
            joint_pos=Field(f(num_envs, J)), joint_vel=Field(f(num_envs, J)),
            joint_pos_limits=Field(expand(layout.joint_pos_limits)),
            soft_joint_pos_limits=Field(expand(layout.soft_joint_pos_limits)),
            joint_vel_limits=Field(expand(layout.joint_vel_limits)),
            body_link_pose_w=Field(f(num_envs, B, 7)), body_link_vel_w=Field(f(num_envs, B, 6)),
            root_link_pose_w=Field(root.clone()), root_link_vel_w=Field(f(num_envs, 6)),
            default_root_pose=Field(root), default_joint_pos=Field(f(num_envs, J)),
            default_joint_vel=Field(f(num_envs, J)))
        self.data.body_pose_w = self.data.body_link_pose_w
        self.data.root_pose_w = self.data.root_link_pose_w
        hand = lambda array: torch.as_tensor(array, device=device).expand(num_envs, len(array)).clone()  # noqa: E731
        self.actuators = {"sharpa_hand": IdealPDActuator(SHARPA_JOINT_NAMES, hand(layout.hand_stiffness),
                                                         hand(layout.hand_damping), hand(layout.hand_effort_limit))}

    def find_joints(self, names, preserve_order: bool = False):
        return resolve_matching_names(names, self.joint_names, preserve_order)

    def find_bodies(self, names, preserve_order: bool = False):
        return resolve_matching_names(names, self.body_names, preserve_order)


class ShimRigidObject:
    """The object: its root-origin pose and velocity, its mass per lane, the default pose."""

    def __init__(self, num_envs: int, device) -> None:
        f = lambda *shape: torch.zeros(*shape, dtype=torch.float32, device=device)  # noqa: E731
        pose = f(num_envs, 7)
        pose[:, 6] = 1.0
        self.data = SimpleNamespace(root_link_pose_w=Field(pose.clone()), root_link_vel_w=Field(f(num_envs, 6)),
                                    default_root_pose=Field(pose.clone()), default_root_vel=Field(f(num_envs, 6)),
                                    body_mass=Field(torch.ones(num_envs, 1, device=device)))
        self.data.root_pose_w = self.data.root_link_pose_w
        self.cfg = SimpleNamespace(spawn=None, prim_path="{ENV_REGEX_NS}/Object")


class ShimContactSensor:
    """A contact sensor's configuration as the task state checks it (body, ordered Object / Table filters) and, for the
    Table / Object reporter, its force matrix."""

    def __init__(self, body: str, filters: tuple[str, ...], num_envs: int, device) -> None:
        self.body_names = [body]
        self.cfg = SimpleNamespace(prim_path=f"{{ENV_REGEX_NS}}/Robot/{body}",
                                   filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/{name}" for name in filters],
                                   max_contact_data_count_per_prim=RAW_CONTACTS_PER_ROW)
        self.data = SimpleNamespace(force_matrix_w=Field(torch.zeros(num_envs, 1, len(filters), 3, device=device)))


@dataclass
class ContactStreams:
    """One physics tick's contacts in the two forms PhysX gives the task state, every lane.

    Attributes:
        hand_force: (S_h, N, 2, 3) the net normal force [N] on each hand sensor body (HAND_OBJECT_TABLE_CONTACT_SENSOR_
            NAMES order) from the object and from the table (the filtered force matrix; only its norm is read).
        arm_force: (S_a, N, 2, 3) the same for the arm / bracket bodies (ARM_CONTACT_SENSOR_NAMES).
        object_table_force: (N, 3) the object's normal force on the table.
        raw_force / raw_point / raw_normal: (M,) [N] / (M, 3) / (M, 3) the hand sensors' raw contacts with the object and
            the table, PhysX's convention: ``raw_force * raw_normal`` is the force on the hand body (raw_force >= 0 here,
            the normal unit), the point in the world frame.
        raw_sensor / raw_env / raw_partner: (M,) int64 each raw contact's hand sensor, lane and partner (PARTNERS).
    """

    hand_force: torch.Tensor
    arm_force: torch.Tensor
    object_table_force: torch.Tensor
    raw_force: torch.Tensor
    raw_point: torch.Tensor
    raw_normal: torch.Tensor
    raw_sensor: torch.Tensor
    raw_env: torch.Tensor
    raw_partner: torch.Tensor

    @classmethod
    def from_arrays(cls, layout: RobotLayout, num_lanes: int, *, lane, robot_body, partner, position, normal_into_robot,
                    normal_force, object_table_force, device="cpu") -> ContactStreams:
        """From one tick's contacts as arrays (the vectorised form an engine fills from its contact buffers): per
        contact (M,) its ``lane``, the robot body it acts on (``robot_body``: an index into RobotLayout.body_names),
        its ``partner`` (OBJECT_PARTNER / TABLE_PARTNER), the world ``position`` (M, 3), the unit normal pointing into
        the robot body (M, 3) and the normal force >= 0 (M,); ``object_table_force`` (N, 3) the object's normal force on
        the table. A contact's force on the robot body is ``normal_force * normal_into_robot``: the force matrices sum
        it per (sensed body, partner) as PhysX's filtered matrix sums the normal forces; the raw records keep it per
        contact for the hand sensors. Contacts of unsensed bodies are dropped."""
        t = lambda value, dtype=torch.float32: torch.as_tensor(value, dtype=dtype, device=device)  # noqa: E731
        lane, body, partner = t(lane, torch.long), t(robot_body, torch.long), t(partner, torch.long)
        position, normal, force = t(position).reshape(-1, 3), t(normal_into_robot).reshape(-1, 3), t(normal_force)
        hand_names, arm_names = HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES, ARM_CONTACT_SENSOR_NAMES
        lookup = torch.full((len(layout.body_names),), -1, dtype=torch.long, device=device)
        arm_lookup = lookup.clone()
        for k, name in enumerate(hand_names):
            lookup[layout.body_index(layout.sensor_bodies[name])] = k
        for k, name in enumerate(arm_names):
            arm_lookup[layout.body_index(layout.sensor_bodies[name])] = k
        vector = force[:, None] * normal
        hand_sensor, arm_sensor = lookup[body], arm_lookup[body]
        hand_force = torch.zeros(len(hand_names) * num_lanes * 2, 3, device=device)
        arm_force = torch.zeros(len(arm_names) * num_lanes * 2, 3, device=device)
        on_hand, on_arm = hand_sensor >= 0, arm_sensor >= 0
        hand_force.index_add_(0, ((hand_sensor * num_lanes + lane) * 2 + partner)[on_hand], vector[on_hand])
        arm_force.index_add_(0, ((arm_sensor * num_lanes + lane) * 2 + partner)[on_arm], vector[on_arm])
        return cls(hand_force.view(len(hand_names), num_lanes, 2, 3), arm_force.view(len(arm_names), num_lanes, 2, 3),
                   t(object_table_force).reshape(num_lanes, 3), force[on_hand], position[on_hand], normal[on_hand],
                   hand_sensor[on_hand], lane[on_hand], partner[on_hand])

    @classmethod
    def from_contacts(cls, lanes: list[list], layout: RobotLayout, object_body: str = "object",
                      table_body: str = "table", device="cpu") -> ContactStreams:
        """From per-lane lists of ``evalbench.core.types.Contact`` (``normal_world`` from b to a, the normal force >= 0):
        every contact between a robot body and the object or the table (from_arrays); the object-table contacts give
        the table reporter's force; robot-robot pairs are skipped."""
        index = {name: k for k, name in enumerate(layout.body_names)}
        rows, table_force = [], np.zeros((len(lanes), 3))
        for lane, contacts in enumerate(lanes):
            for c in contacts:
                if {c.body_a, c.body_b} == {object_body, table_body}:
                    sign = 1.0 if c.body_a == table_body else -1.0
                    table_force[lane] += sign * c.normal_force_n * np.asarray(c.normal_world)
                    continue
                for robot, partner, sign in ((c.body_a, c.body_b, 1.0), (c.body_b, c.body_a, -1.0)):
                    if robot in index and partner in (object_body, table_body):
                        rows.append((lane, index[robot], OBJECT_PARTNER if partner == object_body else TABLE_PARTNER,
                                     *np.asarray(c.position_world, np.float64),
                                     *(sign * np.asarray(c.normal_world, np.float64)), float(c.normal_force_n)))
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 10)
        return cls.from_arrays(layout, len(lanes), lane=a[:, 0], robot_body=a[:, 1], partner=a[:, 2],
                               position=a[:, 3:6], normal_into_robot=a[:, 6:9], normal_force=a[:, 9],
                               object_table_force=table_force, device=device)


class HandContactView:
    """The combined hand contact view (core/sensing/hand_contact_view.HandContactView's interface): body-major rows
    ``sensor * num_envs + env``; ``force_magnitudes`` the per-(env, sensor, partner) normal-force norms, ``contact_data``
    PhysX's raw buffers (force (C, 1), points (C, 3), normals (C, 3), separation (C, 1), counts (rows, 2), starts (rows,
    2); Warp arrays allocated once, filled in place each tick so the palmar walk's descriptors stay bound)."""

    def __init__(self, sensor_names, num_envs: int, device) -> None:
        self.sensor_names = tuple(sensor_names)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.filter_count = len(PARTNERS)
        rows = len(self.sensor_names) * self.num_envs
        self.capacity = RAW_CONTACTS_PER_ROW * rows
        self.view = self
        d = self.device
        self._force = torch.zeros(self.capacity, 1, device=d)
        self._points = torch.zeros(self.capacity, 3, device=d)
        self._normals = torch.zeros(self.capacity, 3, device=d)
        self._separation = torch.zeros(self.capacity, 1, device=d)
        self._counts = torch.zeros(rows, 2, dtype=torch.int32, device=d)
        self._starts = torch.zeros(rows, 2, dtype=torch.int32, device=d)
        self._buffers = (wp.from_torch(self._force), wp.from_torch(self._points), wp.from_torch(self._normals),
                         wp.from_torch(self._separation),
                         wp.from_torch(self._counts.view(torch.int32), dtype=wp.uint32),
                         wp.from_torch(self._starts.view(torch.int32), dtype=wp.uint32))
        self._magnitudes = torch.zeros(self.num_envs, len(self.sensor_names), self.filter_count, device=d)

    def row_offset(self, sensor_name: str) -> int:
        return self.sensor_names.index(sensor_name) * self.num_envs

    def force_magnitudes(self) -> torch.Tensor:
        return self._magnitudes

    def contact_data(self):
        return self._buffers

    def load(self, streams: ContactStreams) -> None:
        """This tick's force norms and raw contacts (rows sorted body-major, partners in filter order)."""
        self._magnitudes.copy_(torch.linalg.vector_norm(streams.hand_force, dim=-1).permute(1, 0, 2))
        n, rows = self.num_envs, len(self.sensor_names) * self.num_envs
        key = (streams.raw_sensor * n + streams.raw_env) * self.filter_count + streams.raw_partner
        order = torch.argsort(key, stable=True)
        count = int(order.numel())
        if count > self.capacity:
            raise RuntimeError(f"{count} raw hand contacts exceed the shim's capacity {self.capacity}.")
        self._force.zero_()
        self._force[:count, 0] = streams.raw_force[order].to(self._force)
        self._points[:count] = streams.raw_point[order].to(self._points)
        self._normals[:count] = streams.raw_normal[order].to(self._normals)
        slots = torch.bincount(key, minlength=rows * self.filter_count).view(rows, self.filter_count)
        starts = (torch.cumsum(slots.flatten(), 0) - slots.flatten()).view(rows, self.filter_count)
        self._counts.copy_(slots.to(torch.int32))
        self._starts.copy_(starts.to(torch.int32))


class ArmContacts:
    """stages/adjustontable/arm_contacts.ArmContactMonitor's per-tick values (its kernel arm_contact_kernel in torch:
    the welded part is its CUDA-only CachedLaunch): per arm / bracket body the table force norm, the zero object
    columns, and ``object_total`` the summed arm / bracket object force (the hand/object backstop's arm part, read by the
    safety through this very tensor)."""

    def __init__(self, num_envs: int, device, *, object_column: int, table_column: int) -> None:
        count = len(ARM_CONTACT_SENSOR_NAMES)
        self._object_column, self._table_column = object_column, table_column
        self._table_forces = torch.zeros(num_envs, count, device=device)
        self._zero_object_forces = torch.zeros(num_envs, count, device=device)
        self.object_total = torch.zeros(num_envs, device=device)
        self._matrix = torch.zeros(count, num_envs, 2, 3, device=device)

    def bind(self, arm_force: torch.Tensor) -> None:
        """The world's per-tick (S_a, N, 2, 3) arm / bracket force buffer this monitor reads at every sample."""
        self._matrix = arm_force

    def sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        norms = torch.linalg.vector_norm(self._matrix, dim=-1)
        self._table_forces.copy_(norms[:, :, self._table_column].T)
        self.object_total.copy_(norms[:, :, self._object_column].sum(0))
        return self._table_forces, self._zero_object_forces

    def clear(self) -> None:
        pass

    def drain(self) -> dict:
        return {}


class TerminationManager:
    """The termination terms the ladder event reads (``failure_terminations``, ``get_term('time_out')``): set by the
    judge from its own task state before each event, in the stage's order (AdjustOnTableTerminationsCfg)."""

    TERMS = ("time_out", "hand_table_overload", "hand_object_overload", "object_out_of_bounds", "success")

    def __init__(self, num_envs: int, device) -> None:
        self.active_terms = list(self.TERMS)
        self._values = {name: torch.zeros(num_envs, dtype=torch.bool, device=device) for name in self.TERMS}
        self.dones = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def get_term(self, name: str) -> torch.Tensor:
        return self._values[name]

    def get_term_cfg(self, name: str):
        return SimpleNamespace(time_out=name == "time_out")

    def set(self, name: str, value: torch.Tensor) -> None:
        self._values[name].copy_(value)


@dataclass
class ResetTerm:
    """The reset event term's fields the task state reads (start_window.py: the start kinds - the start window log and,
    since schema 142, the native start scan's support at t = 0 (task_state.start_ladder) -, the pool plan)."""

    start_kind: torch.Tensor
    continuation_pool: object = None


class ShimEnv:
    """The environment the task state is built on: counters, step lengths, scene, managers, the env configuration."""

    _physics_handles_decimation = False
    smoothness_lanes = None

    def __init__(self, env_cfg, layout: RobotLayout, num_envs: int, device, catalog) -> None:
        from manipulation.tasks.functional_grasping.core.scene.object_catalog import CATALOG_ATTRIBUTE

        self.cfg = env_cfg
        self.num_envs = int(num_envs)
        self.device = str(device)
        self.physics_dt = float(env_cfg.sim.dt)
        self.step_dt = self.physics_dt * int(env_cfg.decimation)
        self.max_episode_length = int(round(float(env_cfg.episode_length_s) / self.step_dt))
        self._sim_step_counter = 0
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.extras = {}
        robot = ShimArticulation(layout, self.num_envs, device)
        obj = ShimRigidObject(self.num_envs, device)
        sensors = {name: ShimContactSensor(layout.sensor_bodies[name], ("Object", "Table"), self.num_envs, device)
                   for name in HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES + ARM_CONTACT_SENSOR_NAMES}
        table = ShimContactSensor("Table", ("Object",), self.num_envs, device)
        table.cfg.prim_path = "{ENV_REGEX_NS}/Table"
        sensors[env_cfg.actions.task_state.object_table_contact_sensor_name] = table
        entities = {"robot": robot, "object": obj, **sensors}
        self.scene = _Scene(entities, sensors, torch.zeros(self.num_envs, 3, device=device))
        self.reset_term = ResetTerm(torch.zeros(self.num_envs, dtype=torch.long, device=device))
        self.event_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=self.reset_term))
        self.termination_manager = TerminationManager(self.num_envs, device)
        self.action_manager = SimpleNamespace(get_term=self._no_action_term, active_terms=[])
        setattr(self, CATALOG_ATTRIBUTE, catalog)

    @staticmethod
    def _no_action_term(name):
        raise KeyError(f"The judge's environment has no action term {name!r} (the judge reads no command).")

    @property
    def robot(self) -> ShimArticulation:
        return self.scene["robot"]

    @property
    def object(self) -> ShimRigidObject:
        return self.scene["object"]


class _Scene:
    def __init__(self, entities: dict, sensors: dict, env_origins: torch.Tensor) -> None:
        self._entities = entities
        self.sensors = sensors
        self.env_origins = env_origins

    def __getitem__(self, name):
        return self._entities[name]


@dataclass
class TickState:
    """One physics tick's simulator-agnostic state, every lane (after the tick's physics step).

    Attributes:
        joint_pos / joint_vel: (N, 29) canonical order (RobotLayout.joint_names) [rad, rad/s].
        body_pose: (N, B, 7) every robot body's link-frame world pose (RobotLayout.body_names order) [m, xyzw].
        body_vel: (N, B, 6) the link origins' world linear and angular velocity.
        root_pose / root_vel: (N, 7) / (N, 6) the FR3 base (fr3_link0) pose and velocity.
        object_pose / object_vel: (N, 7) / (N, 6) the object's ROOT ORIGIN pose (not its centre of mass) and velocity.
        object_mass: (N,) [kg] the lane's object mass (the episode's physics draw).
        contacts: this tick's ContactStreams.
    """

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    body_pose: torch.Tensor
    body_vel: torch.Tensor
    root_pose: torch.Tensor
    root_vel: torch.Tensor
    object_pose: torch.Tensor
    object_vel: torch.Tensor
    object_mass: torch.Tensor
    contacts: ContactStreams | None = field(default=None)


class JudgeWorld:
    """The shim environment and its data, shared by every machine judging the same state stream."""

    def __init__(self, env_cfg, layout: RobotLayout, num_envs: int, device, catalog) -> None:
        self.layout = layout
        self.env = ShimEnv(env_cfg, layout, num_envs, device, catalog)
        names = tuple(env_cfg.actions.task_state.hand_contact_sensor_names)
        if names != HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES:
            raise ValueError("The judge's hand contact view covers HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES.")
        self.hand_view = HandContactView(names, num_envs, device)
        self.arm_force = torch.zeros(len(ARM_CONTACT_SENSOR_NAMES), num_envs, 2, 3, device=device)

    def write_state(self, state: TickState, lanes: torch.Tensor | None = None) -> None:
        """Write ``state`` into the data views (every lane, or the rows ``lanes`` of a reset)."""
        robot, obj = self.env.robot.data, self.env.object.data
        rows = slice(None) if lanes is None else lanes
        for view, value in ((robot.joint_pos, state.joint_pos), (robot.joint_vel, state.joint_vel),
                            (robot.body_link_pose_w, state.body_pose), (robot.body_link_vel_w, state.body_vel),
                            (robot.root_link_pose_w, state.root_pose), (robot.root_link_vel_w, state.root_vel),
                            (obj.root_link_pose_w, state.object_pose), (obj.root_link_vel_w, state.object_vel)):
            view.torch[rows] = value.to(view.torch)
        obj.body_mass.torch[rows, 0] = state.object_mass.to(obj.body_mass.torch)

    def write_contacts(self, streams: ContactStreams) -> None:
        """This tick's contacts. Every lane the judge samples was stepped since its reset (a tick follows a physics
        step), so no lane reads IsaacLab's zeroed post-reset sensor buffers."""
        self.hand_view.load(streams)
        self.arm_force.copy_(streams.arm_force)
        sensor = self.env.scene.sensors[self.env.cfg.actions.task_state.object_table_contact_sensor_name]
        sensor.data.force_matrix_w.torch[:, 0, 0] = streams.object_table_force.to(sensor.data.force_matrix_w.torch)


__all__ = ["ArmContacts", "ContactStreams", "DEFAULT_LAYOUT_PATH", "Field", "HandContactView", "JudgeWorld",
           "PARTNERS", "RobotLayout", "ShimEnv", "TerminationManager", "TickState"]
