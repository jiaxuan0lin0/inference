"""Shared types of the evaluation benchmark (see evalbench/ARCHITECTURE.md).

Conventions: SI units; quaternions x y z w (IsaacLab 3.0 convention, normalised, w >= 0 not required); world frame =
table-top frame of the IsaacLab scene (z up, table top at the scene's table height); joint orders are the repository's
canonical orders (``manipulation.robots``: FR3 joints then ``SHARPA_JOINT_NAMES``). Arrays are numpy float64 unless a
field says otherwise; per-lane batches add a leading lane axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Split(str, Enum):
    G0 = "G0"            # training objects, training grasps
    G1 = "G1"            # training objects, new grasps
    G2 = "G2"            # held-out objects
    CHALLENGE = "challenge"
    DEV = "dev"          # protocol development objects (never reported)
    R1 = "R1"            # round-1 evaluation set: 40 training + 10 policy-unseen objects (evalbench/protocol/r1.py)
    R2 = "R2"            # round-2 evaluation set: 20 training + 20 policy-unseen objects (evalbench/protocol/r2.py)
    R2V2 = "R2v2"        # R2 with its policy-unseen objects re-selected near the training objects (protocol/r2v2.py)


class Perception(str, Enum):
    GT = "gt"
    GT_NOISE = "gt_noise"
    GT_NOISE_OUTAGES = "gt_noise_outages"   # stress test: gt_noise plus the pre-138 tracking loss (sensing/tiers.py)
    FP_STRICT = "fp_strict"
    FP_ORACLE_MASK = "fp_oracle_mask"
    FP_RAW = "fp_raw"


class LiftCommandSource(str, Enum):
    # Both give T = the robot base's height + H since the training's schema 149 (lift.LiftState.bind_targets: fixed for
    # the episode, no C anchor); the switch stays a condition of the runner.
    NATIVE_TRUE_T = "native_true_t"   # T of the native judge machine (the checkpoint's training definition)
    DEPLOYABLE = "deployable"         # T from what the robot knows: its base height + the episode's H


class JudgeKind(str, Enum):
    NATIVE = "native"
    ENDPOINT = "endpoint"


# The training's shaping arm whose task-state rules a judge runs (stages/adjustontable/best_progress.ARMS; since schema
# 144 the one arm T, layout T's two ladders): the endpoint judge is one fixed rule for every method (arm T); the native
# judge runs a checkpoint's own arm (its contract) and arm T for a method without a checkpoint
# (methods/api.Method.native_arm).
ENDPOINT_JUDGE_ARM = "T"
DEFAULT_NATIVE_JUDGE_ARM = "T"


class ClockMode(str, Enum):
    CAPABILITY = "capability"         # physics paused while a method computes (within its budget)
    REAL_TIME = "real_time"           # physics advances by the measured compute time


@dataclass(frozen=True)
class TargetSpec:
    """A functional grasp target in the object frame (dataset row) plus what the judge needs."""
    target_id: int                    # the TargetSet id (grasp id x 32 + mode + 1 for rest-mode sets)
    grasp_id: int                     # dataset grasp id
    object_key: str
    scale: float
    palm_position_object: np.ndarray  # (3,)
    palm_quaternion_object: np.ndarray  # (4,) xyzw
    hand_q_grasp: np.ndarray          # (22,) rad, hand_qpos_grasp_rad (measured after squeeze)
    hand_q_pregrasp: np.ndarray       # (22,) rad
    reference_fingers: np.ndarray     # (5,) bool, verified reference contact fingers (thumb..pinky)
    target_set: str                   # asset-index key (the manifest the target belongs to; heavy reuses "G2"):
                                      # evalbench.data.read_index resolves the TargetSet directories and
                                      # every actor / judge asset file of the target


@dataclass(frozen=True)
class Disturbance:
    """An exogenous disturbance applied at a fixed time (branching experiments)."""
    time_s: float
    kind: str                          # "object_push" | "object_twist" | "pose_jump" | "frame_dropout" | "wrench"
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeSpec:
    """One frozen episode; every method runs the identical list."""
    episode_id: str
    split: Split
    target: TargetSpec
    rest_mode: int
    rest_quaternion: np.ndarray       # (4,) xyzw of the object's stable rest orientation (before yaw)
    rest_height_m: float
    object_xy: np.ndarray             # (2,) world
    object_yaw_rad: float
    start_kind: str                    # "hover" | "near"
    start_arm_q: np.ndarray           # (7,) the actual start after IK fallback
    start_hand_q: np.ndarray          # (22,)
    lift_height_m: float               # H: the lift target T's height above the robot base (T = base z + H; training's
                                       # lift.LiftState since schema 149, H ~ U(25, 35 cm))
    physics_seed: int                  # PhysicsDraw stream
    sensing_seed: int                  # camera / noise / latency stream
    method_seed: int                   # the method's own stream
    table_blocked_mm: float            # seated depth D_s of the reference at this placement (strata)
    labels: dict = field(default_factory=dict)   # strata labels (thin, local_thin, heavy, ...)
    disturbance: Disturbance | None = None
    # The written start placement (builder C, 11-29): the object's spawn pose in the world frame (xyz + xyzw; rest height
    # + spawn clearance as the training reset writes it), the episode's table-height shift dh of the FR3 base
    # (arm_reset.ARM_TABLE_HEIGHT_DR_M; the start IK was solved at it) and the object's nominal mass before the mass DR
    # (None: the target set's; the heavy challenge sets the uncapped mass, inertia scaled with it).
    object_start_pose: np.ndarray | None = None
    table_height_shift_m: float = 0.0
    object_mass_kg: float | None = None
    # The episode's own test-time mass draw (R1's realistic masses): object_mass_kg x log-uniform[low, high] from the
    # physics stream, clipped at the training cap 0.5 kg, instead of the training mass DR (inertia per unit mass and COM
    # authored). None: the training DR.
    object_mass_range: tuple[float, float] | None = None


@dataclass
class PhysicsDraw:
    """The per-episode physics of one lane, drawn with the training DR distributions (core/scene/*)."""
    object_density_kg_m3: float
    object_mass_kg: float
    friction: dict                     # level per material group: hand_pad, hand_shell, object, table, arm
    arm_gain_scale: np.ndarray        # (2, 7) [stiffness; damping] scale draws of the plant (core/scene/pd_gains.py)
    hand_gain_scale: np.ndarray       # (2, 22) [Kp; Kd]
    table_height_m: float             # dh: the table top's shift relative to the FR3 base (= spec.table_height_shift_m)
    delays: dict                       # ticks: action, proprioception, object_pose, arm_command
    extra: dict = field(default_factory=dict)


@dataclass
class RobotCommand:
    """What a method sends to the robot once per control step (the PC -> robot boundary).

    The arm: a held joint target (the FR3 controller ramps to it, PhysX's implicit joint PD tracks the ramp); the hand:
    MIT mode q* and tau_ff.
    The robot side applies the same command delay / hold / miss model to every method."""
    arm_q_target: np.ndarray          # (7,)
    hand_q_target: np.ndarray         # (22,)
    hand_tau_ff: np.ndarray           # (22,) N m
    info: dict = field(default_factory=dict)


@dataclass
class CameraFrame:
    camera: str
    time_s: float                      # exposure time (sim clock)
    rgb: np.ndarray                    # (H, W, 3) uint8
    depth_m: np.ndarray               # (H, W) float32, sensor-noised
    K: np.ndarray                      # (3, 3)
    T_world_camera: np.ndarray        # (4, 4) believed extrinsics (with the episode's calibration error)


@dataclass
class Access:
    """What a method condition may read (the judge always reads truth)."""
    proprioception: bool = True        # delayed joint readings (the sensor model's path)
    object_pose_estimate: bool = True  # from the perception tier
    camera_frames: bool = False        # raw RGB-D (agents, CaP, FP-based baselines)
    simulator_state: bool = False      # privileged: the lane's true state every step (SimulatorState)
    nominal_model: bool = False        # may step its own copy of the engine (MPPI)


@dataclass
class SimulatorState:
    """The lane's true state at a control boundary (Access.simulator_state, privileged): the state only, never the
    episode's physics draw (object mass, friction, plant gains, arm joint friction, table height) nor its command-path
    draws (delays, misses, holds)."""
    joint_pos: np.ndarray             # (29,) canonical joints
    joint_vel: np.ndarray             # (29,)
    object_pose: np.ndarray           # (7,) root xyz + xyzw, world
    object_velocity: np.ndarray       # (6,) linear (root origin) + angular, world
    palm_pose: np.ndarray             # (7,) the palm frame's world pose (where the robot stands)
    arm_controller: dict              # the FR3 controller's ramp: ramp_start / ramp_end / ramp_velocity (7,),
                                      # ramp_ticks ()
    solver_warmstart: np.ndarray      # (nv,) MuJoCo's qacc_warmstart of the last tick


@dataclass
class Observation:
    """One control step's observation for a method (fields absent when its Access forbids them)."""
    step: int
    time_s: float
    arm_q: np.ndarray | None           # (7,) delayed reading
    arm_qd: np.ndarray | None
    hand_q: np.ndarray | None          # (22,)
    hand_qd: np.ndarray | None
    hand_tau_measured: np.ndarray | None   # (22,) current-estimated motor torque
    object_pose: np.ndarray | None     # (7,) xyz + xyzw, the perception tier's delivered estimate
    object_pose_age_s: float | None
    object_pose_valid: bool
    lift_target_m: float | None        # T (native) or T-hat (deployable), per LiftCommandSource
    frames: list[CameraFrame] = field(default_factory=list)
    sim_state: SimulatorState | None = None    # only with Access.simulator_state
    palm_pose: np.ndarray | None = None    # (7,) xyz + xyzw world, the delayed proprioception (the robot's own FK)
    palm_vel: np.ndarray | None = None     # (6,) linear + angular world


@dataclass
class ComputeRecord:
    wall_s: float = 0.0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0
    notes: dict = field(default_factory=dict)


@dataclass
class Contact:
    """One contact after a physics tick, in the format the S2 classifier and the judge consume."""
    body_a: str
    body_b: str
    geom_a: int
    geom_b: int
    position_world: np.ndarray        # (3,)
    normal_world: np.ndarray          # (3,) from b to a
    normal_force_n: float
    friction_force_world: np.ndarray  # (3,)


@dataclass
class JudgeResult:
    success_native: bool
    success_endpoint: bool | None
    # "success" | "time_out" | "out_of_bounds" | "running" (the horizon) | the runner's ends: "method_done",
    # "think_act_budget" | ...
    done_reason: str
    done_time_s: float
    funnel_times_s: dict               # first times: contact, two_finger_hold, C, height_band, final
    tau_star_grasp: float              # +inf when no qualifying window
    tau_star_lift: float
    accuracy: dict                     # errors in the best window: palm, pads, joints, height, contacts
    flags: dict                        # concurrent diagnostic flags (wrong_side, tracking_loss, put_back, ...)
    native_rows: dict                  # ladder rows confirmed and their times
    # Evaluation protocol v2 (the user 2026-11-30). The robot time [s] of each machine's success (+inf without one or
    # when that machine had not decided at the episode's end).
    success_time_endpoint_s: float = float("inf")
    success_time_native_s: float = float("inf")
    # Overloads are recorded, not terminal (judge/machine.py OverloadRecord): ``overload_free`` no overload event in the
    # episode (None: not measured); ``overload`` the peaks, the time at or above the sustained force, the sustained /
    # instant event counts per partner (table, object) and the first event's time.
    overload_free: bool | None = None
    overload: dict = field(default_factory=dict)
    # The relaxed record (judge/result.py; observational, the user 12-04): the best held windows per height rule without
    # C, the highest held lift and the last tick's snapshot (empty: not recorded).
    relaxed: dict = field(default_factory=dict)
    # The side record (judge/result.py; observational, the user 12-04): per distal pad its straight distance and
    # free-way excess at the start, the end and its closest approach, the time wrong-side, its push direction score
    # while loaded; the episode's wrong-side / reversed-push flags (empty: not recorded).
    side: dict = field(default_factory=dict)


@dataclass
class EpisodeResult:
    spec_id: str
    method: str
    condition: dict                    # perception, lift command source, clock mode, physics set, DR
    judge: JudgeResult
    compute: ComputeRecord
    wall_s: float
    trace_path: str | None = None
    video_paths: list[str] = field(default_factory=list)
