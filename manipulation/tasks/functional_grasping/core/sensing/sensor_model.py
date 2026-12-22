from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils.configclass import configclass

from manipulation.robots import SHARPA_JOINT_NAMES, SHARPA_PALM_BODY_NAME

"""The real loop's sensing and actuation latency and the object pose estimator's errors.

One zero-width action term (``sensors``, the last action term) owns, per environment and episode:

* the action delays - a control step's hand joint targets / feed-forward reach the actuators the hand's delay of
  physics ticks later, its arm command the arm's own delay later (two per-tick command FIFOs: a delay longer than one
  control step sends the command of two steps back); before an episode's first command arrives the command its reset
  or restore left held is sent. The arm command is the FR3's control-step joint target as the PC sends it to the
  robot's controller (``arm_command``; the controller's ramp - the joint PD's position and velocity targets - and the
  gravity compensation act on what arrived, core/control/arm_actions.py); on the floating hand (Grasp, PoseSearch,
  tools) the base pose command stands in for it (``base_command``);
* the command events (user 11-20) - per control step the whole command is missed with a probability (neither the hand's
  nor the arm's sent command updates: the last sent ones repeat), and when no hand hold is active one starts with a
  probability: a number of distinct hand joints, drawn without replacement, keep their last sent (q*, tau_ff) - the
  whole MIT command of the joint, never q* alone - for a drawn number of control steps (TeleDexter). The events act on
  the send side: the sent command is what enters the delay FIFO;
* the proprioception delay - the joints (the arm's and the hand's), the palm pose / velocity and the end effector's
  pose (the FR3's fr3_link8, ``end_effector_body_name``) the actor reads are that many ticks old;
* the hand joint reading noise (user 11-20) - zero-mean Gaussian noise on the actor's hand joint angles and velocities,
  fresh at every observation, on top of the delay (the palm pose / velocity, the end effector and the arm / base joints
  unchanged: user 11-20, the FR3's encoders are orders finer, Dex-X noises only the hand joints);
* the object pose estimator - the camera's exposures at a per-episode period and phase (30 Hz in training), each
  published as the true pose with the episode's world-frame bias (a rigid offset about the object's origin) and the
  exposure's own jitter, removed with a dropout probability (the last delivered frame stays), delivered after its own
  delay (the user 11-30, Codex logs/analysis/delay_sampling_20261130/reply1.md): the episode's base delay B
  (``object_pose_delay``) plus the exposure's jitter U1 - U2 (U1, U2 independent uniform on {0..H},
  ``object_pose_delay_jitter_ticks``) where that stays in the delay range, else B; the actor holds the delivered frame
  with the newest exposure stamp (an older exposure arriving later never replaces a newer one; zero-order hold); the
  critic reads its age (``object_pose_age_s``: the observation's time minus the pose's exposure time, clipped to
  [0, 3] s; a held pose keeps its exposure stamp, the reset's reading carries the reset's tick - an exposure on the
  reset's tick is that reading itself). The bias is a fixed episode part (camera extrinsics, drawn at the reset)
  composed with a fit residual (the registration's own error), drawn at the reset and again at every registration;
* the tracking loss (family A; user 11-20, Codex design round 2: logs/analysis/tracking_loss_design_20261120/
  round2_reply.md) - state-independent, from the episode's first exposure through the hold, no certificate gate. One
  gap onset rate per episode; on each free exposure (the estimator tracking: not in a gap, not re-locking, not fitting)
  a gap starts with probability 1 - exp(-rate * period * dt). A short gap (90 %) hides 3-12 exposures, then local
  tracking re-locks on the first usable exposure (one not hidden and not dropped) and publishes the second; a long gap
  (10 %) hides 15-30, its 15th missed exposure requests a registration, whose fit starts at the second usable exposure
  after the gap, takes 1.0-1.5 s, and publishes a pose refined on the first usable exposure at or after its end with a
  new fit residual. Nothing is published from a gap's start until its re-lock's or registration's frame; frames already
  in flight still arrive. The dropout alone never requests a registration (sensor_kernels._exposure).

Every draw happens at a reset's episode start except the per-step command events, the per-observation reading noise and
the estimator's per-exposure draws (its dropout, jitter, delay jitter, gap onsets and their kinds, lengths and fit
durations, the registrations' residuals), drawn on the device as they happen; the estimator's are keyed by the
episode's own seed and the exposure's episode-relative index, so a restored episode draws what the stored one would in
any process. The buffers start from the episode's start state: a delayed read before the episode has that many ticks
reads the start state (the object: the reset's reading). A continuation-pool restore draws nothing (user 11-20, "把旧
episode 的 DR 抽样、H、延迟缓冲区一起存下来再恢复。这样记忆是一致的"): the stored episode's whole sensing state (capture_episode: every
draw, its seed, the event state and its episode-relative deadlines, both bias parts, the rings in episode order, the
frames in flight, the held frame with its exposure stamp) replaces what the reset that precedes the restore drew, and
the restored episode reads, sends and draws its events from there as the stored one would at the same episode tick
(restore_episode). Rewards, terminations, the task
state, the course and the critic read the simulated state; the actor's policy group and the D2 split state read the
measured state (``measured=True``); the commands the host composes (held targets, feed-forward, the arm's held joint
target, the base pose command) are its own and are never delayed or altered for the actor. The critic reads the
simulated state (``policy_true``) and this term's draws and event state (``sensor_context``: the delays, the current
composed bias, the frame clock, the gap onset rate, whether the estimator is not tracking - in a gap, re-locking or
fitting -, the miss flag, the delivered object pose's age, the hold mask). The actor reads neither a loss bit nor the
pose's age (the user 12-08: the age is a critic input only). The work is batched: one Warp launch per physics tick
records, one per hand / base command per tick sends and delays the commands (hand, arm or base), one per control step
and command term begins the step (the hand's draws the command events), one per observation reads (the pose age
included), one per context read and one per reset draws (core/sensing/sensor_kernels.py).
"""


if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv


# The training stages' sensing model (user 11-10; 60 Hz policy, 240 Hz physics): hand commands and proprioception
# 0-25 ms, the arm command its own 0-33 ms (user 11-20: the arm's interpolator path; the FR3 joint target, or the floating
# hand's base pose command), the object pose estimator 0-150 ms (the user 11-30: U{0..36} ticks; until then 30-150 ms,
# U{7..36}), per episode in physics ticks.
TRAINING_HAND_ACTION_DELAY_TICKS = (0, 6)
TRAINING_ARM_ACTION_DELAY_TICKS = (0, 8)
TRAINING_PROPRIOCEPTION_DELAY_TICKS = (0, 6)
TRAINING_OBJECT_POSE_DELAY_TICKS = (0, 36)
# The object pose delay's per-exposure jitter (the user 11-30, Codex logs/analysis/delay_sampling_20261130/reply1.md):
# U1 - U2 with U1, U2 uniform on {0..4} ticks (+-16.7 ms, an SD of 8.3 ms inside the range; 6: +-25 ms), on the
# episode's base delay where the sum stays in TRAINING_OBJECT_POSE_DELAY_TICKS, else the base.
TRAINING_OBJECT_POSE_DELAY_JITTER_TICKS = 4
# The object pose estimator's errors: the world-frame bias (user 11-20, Codex design round 2) is a fixed episode part
# (translation uniform in a 3 mm ball, rotation of an angle uniform in [0, 1.5 deg] about a uniform axis, drawn at the
# reset) composed with a fit residual (a 2 mm ball, [0, 1 deg]) drawn at the reset and after every registration; per-frame
# jitter, 30 Hz frames (8 ticks) at a per-episode phase, 2.5 % frame dropout (user 11-19). The jitter (the user 11-29 /
# 11-30) follows SimToolReal (isaacgymenvs/tasks/simtoolreal/env.py: objectStateRotationNoiseDegrees 5.0 and a 1 cm
# position noise per 60 Hz policy step; sample_delta_quat_xyzw draws the rotation as an angle uniform in [-5 deg, 5 deg]
# about a random axis) converted to our 30 Hz held frames, the bounds divided by sqrt(2): the position per axis Gaussian
# 7 mm, the rotation an angle uniform in [-5 deg / sqrt(2), +5 deg / sqrt(2)] = [-3.54 deg, 3.54 deg] about an ISOTROPIC
# unit axis (a normalised N(0, I) direction; SimToolReal's axis lies in the positive octant, a bug not carried over) -
# per axis of its rotation vector an SD of 3.54 / 3 = 1.18 deg (E[angle^2] / 3: a^2 / 9). Until 11-30 a per-axis
# Gaussian 3.5 deg (the user's 11-29 conversion, corrected), until 11-29 4 mm / 2 deg.
TRAINING_OBJECT_FIXED_BIAS_POSITION_RADIUS_M = 0.003
TRAINING_OBJECT_FIXED_BIAS_ROTATION_MAX_RAD = math.radians(1.5)
TRAINING_OBJECT_FIT_RESIDUAL_POSITION_RADIUS_M = 0.002
TRAINING_OBJECT_FIT_RESIDUAL_ROTATION_MAX_RAD = math.radians(1.0)
TRAINING_OBJECT_JITTER_POSITION_STD_M = 0.007
TRAINING_OBJECT_JITTER_ROTATION_MAX_RAD = math.radians(5.0) / math.sqrt(2.0)
TRAINING_OBJECT_FRAME_PERIOD_TICKS = (8, 8)
TRAINING_OBJECT_FRAME_DROPOUT = 0.025
# The command events (user 11-20, TeleDexter style): a hand hold starts with 0.05 per control step while none is active,
# on 3 distinct joints for U{1..6} control steps; the whole command is missed with 0.01 per control step.
# The hand joint reading noise (user 11-20): 0.01 rad (Dex-X, the same FR3 + Sharpa hand) and 0.1 rad/s (SimToolReal).
TRAINING_HAND_JOINT_POSITION_NOISE_STD_RAD = 0.01
TRAINING_HAND_JOINT_VELOCITY_NOISE_STD_RAD_S = 0.1
TRAINING_HAND_HOLD_PROBABILITY = 0.05
TRAINING_HAND_HOLD_JOINTS = 3
TRAINING_HAND_HOLD_STEPS = (1, 6)
TRAINING_COMMAND_MISS_PROBABILITY = 0.01
# The tracking loss (family A; user 11-20, Codex design round 2, training defaults without a hardware calibration): one
# gap onset rate U(0, 0.20) / s per episode on the free 30 Hz exposures; 90 % short gaps of U{3..12} hidden exposures,
# 10 % long ones of U{15..30}; the 15th missed exposure requests a registration (the Sharpa-FR3 assembly system's 15
# low-confidence frames), whose fit takes U(1.0, 1.5) s (FoundationPose's 1.3 s registration); two usable exposures re-lock
# after a gap. The delivered pose's age (the critic's) is clipped to 3 s (the longest scheduled gap and fit reach 2.5 s
# before delivery).
TRAINING_OBJECT_OUTAGE_RATE_PER_S = (0.0, 0.20)
TRAINING_OBJECT_LONG_GAP_PROBABILITY = 0.10
TRAINING_OBJECT_SHORT_GAP_FRAMES = (3, 12)
TRAINING_OBJECT_LONG_GAP_FRAMES = (15, 30)
TRAINING_OBJECT_REGISTRATION_MISSED_FRAMES = 15
TRAINING_OBJECT_RELOCK_EXPOSURES = 2
TRAINING_OBJECT_REGISTRATION_DURATION_S = (1.0, 1.5)
OBJECT_POSE_AGE_MAX_S = 3.0

SENSOR_CONTEXT_KEY = "sensor_context"
# The critic's view of the episode's draws and the sensing events: the four delays and the estimator's period and phase
# in control steps, the current bias (the fixed part composed with the current fit residual) translation in cm and its
# rotation vector in units of 5 deg, the gap onset rate per second, whether the estimator is not tracking after the
# latest tick (in a gap, re-locking or fitting), whether the latest control step's command was missed, the age [s] of
# the object pose delivered to the actor at this observation (object_pose_age_s; the actor does not read it, the user
# 12-08), and the hand joints its hold kept (sensor_kernels._context).
SENSOR_CONTEXT_COLUMNS = (
    "hand_action_delay_steps", "arm_action_delay_steps", "proprioception_delay_steps", "object_pose_delay_steps",
    "object_bias_x_cm", "object_bias_y_cm", "object_bias_z_cm",
    "object_bias_rotation_x_5deg", "object_bias_rotation_y_5deg", "object_bias_rotation_z_5deg",
    "object_frame_period_steps", "object_frame_phase_steps",
    "object_outage_rate_per_s", "object_outage_active", "command_miss_active", "object_pose_age_s",
    *(f"hand_hold_{name}" for name in SHARPA_JOINT_NAMES),
)
SENSOR_CONTEXT_DIM = len(SENSOR_CONTEXT_COLUMNS)
BIAS_POSITION_CONTEXT_SCALE_M = 0.01
BIAS_ROTATION_CONTEXT_SCALE_RAD = math.radians(5.0)
# Seeds of the device random numbers: one per tick (command events, joint reading noise) and one per reset call (the
# estimator's exposures draw from each episode's own seed, sensor_kernels).
_SEED_MODULUS = 2**31 - 1
_SEED_STRIDE = 1_000_003
_EPISODE_SEED_STRIDE = 7_368_787


class RobotState(NamedTuple):
    """The robot as a reader sees it: joints (N, J), the palm's world pose (N, 7) and world velocity (N, 6), the end
    effector's world pose (N, 7; None without ``end_effector_body_name``)."""

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    palm_pose_w: torch.Tensor
    palm_vel_w: torch.Tensor
    end_effector_pose_w: torch.Tensor | None = None


def _ids(env_ids, device) -> torch.Tensor | slice:
    if env_ids is None or isinstance(env_ids, slice):
        return slice(None) if env_ids is None else env_ids
    return torch.as_tensor(env_ids, device=device).long().reshape(-1)


class EpisodeStateLayout(NamedTuple):
    """The packed episode state of one environment (SensorModelAction.capture_episode), built from the term's fields:

    * ``values``: every public per-environment tensor attribute that is no tick (the draws and the event state) and the
      per-environment frames among the episode buffers, in their order;
    * ``ticks``: every public per-environment int64 attribute besides ``start`` - each an absolute physics tick, stored
      relative to the episode's start and restored relative to the restoring environment's (whether a tick is set is
      an explicit flag among the values, e.g. ``fit_end`` under ``tracking_state``: a restore into a process younger
      than the episode gives ticks below 0);
    * the episode tick (the recorded ticks since the start);
    * ``rings``: the per-tick rings among the episode buffers ((rows, N, width), row = tick % rows), stored from the
      row of the tick ``count`` - ``rows`` on (the same row as ``count``'s): a history ring's last ``rows`` recorded
      ticks oldest first, the object frames in flight by their due ticks ``count`` ... ``count`` + ``rows`` - 1.

    ``columns``: (name, per-row shape) in packed order; ``positions`` / ``axes``: the packed columns holding world-frame
    coordinates and their axis (the environment's origin is subtracted on capture, the restoring one's added)."""

    values: tuple
    ticks: tuple
    rings: tuple
    columns: tuple
    width: int
    positions: torch.Tensor
    axes: torch.Tensor


class SensorModelAction(ActionTerm):
    """Zero-width action term: the per-episode sensing draws, the per-tick records, the sent and delayed commands, the
    reads and the critic's context."""

    cfg: SensorModelActionCfg
    _asset: Articulation

    def __init__(self, cfg: SensorModelActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._object: RigidObject = env.scene[cfg.object_name]
        palm_ids, palm_names = self._asset.find_bodies(cfg.palm_body_name, preserve_order=True)
        if len(palm_ids) != 1:
            raise RuntimeError(f"Expected one palm named {cfg.palm_body_name!r}; found {palm_names}.")
        self._palm_body_id = int(palm_ids[0])
        # The end effector the actor reads with the proprioception (the FR3's fr3_link8), -1: none.
        self._end_effector_body_id = -1
        if cfg.end_effector_body_name is not None:
            ee_ids, ee_names = self._asset.find_bodies(cfg.end_effector_body_name, preserve_order=True)
            if len(ee_ids) != 1:
                raise RuntimeError(f"Expected one end effector named {cfg.end_effector_body_name!r}; found {ee_names}.")
            self._end_effector_body_id = int(ee_ids[0])
        self._setup()

    def _setup(self) -> None:
        """The per-environment draws and flags (``cfg``, ``_env``, ``_asset``, ``_object`` and the palm id bound)."""
        cfg = self.cfg
        self._ranges = {}
        for name in ("hand_action_delay_ticks", "arm_action_delay_ticks", "proprioception_delay_ticks",
                     "object_pose_delay_ticks", "object_frame_period_ticks", "hand_hold_steps",
                     "object_short_gap_frames", "object_long_gap_frames"):
            low, high = (int(value) for value in getattr(cfg, name))
            if not 0 <= low <= high:
                raise ValueError(f"{name} needs 0 <= low <= high; got {(low, high)}.")
            self._ranges[name] = (low, high)
        for name in ("object_outage_rate_per_s", "object_registration_duration_s"):
            low, high = (float(value) for value in getattr(cfg, name))
            if not 0.0 <= low <= high:
                raise ValueError(f"{name} needs 0 <= low <= high; got {(low, high)}.")
        if self._ranges["object_frame_period_ticks"][0] < 1:
            raise ValueError("The object frame period is at least one tick.")
        if int(cfg.object_pose_delay_jitter_ticks) < 0:
            raise ValueError(f"object_pose_delay_jitter_ticks needs >= 0; got {cfg.object_pose_delay_jitter_ticks}.")
        if self._ranges["hand_hold_steps"][0] < 1:
            raise ValueError("A hand hold lasts at least one control step.")
        self.decimation = int(self._env.cfg.decimation)
        self.physics_dt = float(self._env.physics_dt)
        n, device = self.num_envs, self.device

        def ints(value):
            return torch.full((n,), value, dtype=torch.int32, device=device)

        self.hand_action_delay = ints(self._ranges["hand_action_delay_ticks"][0])
        self.arm_action_delay = ints(self._ranges["arm_action_delay_ticks"][0])
        self.proprioception_delay = ints(self._ranges["proprioception_delay_ticks"][0])
        self.object_pose_delay = ints(self._ranges["object_pose_delay_ticks"][0])
        self.frame_period = ints(self._ranges["object_frame_period_ticks"][0])
        self.frame_phase = ints(0)
        # The tick of each environment's episode start state (the record index of its first physics tick).
        self.start = torch.zeros(n, dtype=torch.int64, device=device)
        # The episode's own random key of the estimator's exposures (sensor_kernels: by the episode and the exposure's
        # episode-relative index), in [0, 2^24): exact in the float32 episode state.
        self.episode_seed = ints(0)
        # The world-frame object pose bias, each position (3) and (x, y, z, w) rotation (4): the episode's fixed part, the
        # current fit residual (the reset's, then the latest registration's), and their composition the frames carry
        # (the current bias) with its rotation vector.
        identity = torch.zeros(n, 7, device=device)
        identity[:, 6] = 1.0
        self.fixed_bias = identity.clone()
        self.fit_residual = identity.clone()
        self.bias = identity.clone()
        self.bias_rotation_vector = torch.zeros(n, 3, device=device)
        # The tracking loss: the episode's gap onset rate [1/s]; the estimator's state (sensor_kernels FREE / HIDDEN /
        # RELOCK / FITTING), the current gap's hidden exposures left and missed so far, its registration request (1),
        # the usable exposures since it ended, its fit duration [ticks] and the fit's end tick (valid while fitting: no
        # tick value is a sentinel, a restored episode older than the process has ticks below 0); whether the estimator
        # is not tracking after the latest recorded tick (1).
        self.outage_rate = torch.zeros(n, device=device)
        self.tracking_state = ints(0)
        self.gap_frames_left = ints(0)
        self.gap_frames_missed = ints(0)
        self.registration_requested = ints(0)
        self.relock_count = ints(0)
        self.fit_ticks = ints(0)
        self.fit_end = torch.zeros(n, dtype=torch.int64, device=device)
        self.outage_active = torch.zeros(n, device=device)
        # Command events: whether the latest control step's command was missed (1), the active hold's remaining control
        # steps after the latest one and its joints (hold_mask, (N, hand joints), allocated with the buffers).
        self.command_miss = ints(0)
        self.hold_left = ints(0)
        self.hold_mask = None
        self._all_ids = torch.arange(n, dtype=torch.int64, device=device)
        self._empty_actions = torch.empty(n, 0, device=device)
        self._count = 0
        self._epoch = 0
        self._read_key = None
        self._fit_ticks = tuple(float(value) / self.physics_dt for value in cfg.object_registration_duration_s)
        self._proprio_on = self._ranges["proprioception_delay_ticks"][1] > 0
        self._noise_on = (cfg.hand_joint_position_noise_std_rad > 0.0
                          or cfg.hand_joint_velocity_noise_std_rad_s > 0.0)
        self._outage_on = cfg.object_outage_rate_per_s[1] > 0.0
        self._object_on = (self._ranges["object_pose_delay_ticks"][1] > 0
                           or self._ranges["object_frame_period_ticks"][1] > 1
                           or cfg.object_fixed_bias_position_radius_m > 0.0
                           or cfg.object_fixed_bias_rotation_max_rad > 0.0
                           or cfg.object_fit_residual_position_radius_m > 0.0
                           or cfg.object_fit_residual_rotation_max_rad > 0.0
                           or cfg.object_jitter_position_std_m > 0.0 or cfg.object_jitter_rotation_max_rad > 0.0
                           or cfg.object_frame_dropout > 0.0 or self._outage_on)
        self._command_on = (self._ranges["hand_action_delay_ticks"][1] > 0
                            or self._ranges["arm_action_delay_ticks"][1] > 0
                            or cfg.hand_hold_probability > 0.0 or cfg.command_miss_probability > 0.0)
        self._seed = int(torch.randint(0, _SEED_MODULUS, (1,)).item())
        self._buffers = None
        self._launches = None
        self._episode = None

    # -- configuration readers ----------------------------------------------------------------------------------

    @property
    def records(self) -> bool:
        """Whether the actor's state reads differ from the live state (any proprioception or estimator model)."""
        return self._proprio_on or self._noise_on or self._object_on

    @property
    def delays_commands(self) -> bool:
        """Whether the sent commands pass this term (a hand or arm delay or a command event)."""
        return self._command_on

    @property
    def count(self) -> int:
        """Physics ticks recorded so far (the tick index of the next physics tick)."""
        return self._count

    def context(self) -> torch.Tensor:
        """(N, 38) the critic's view of the episode's draws, the sensing events and the delivered object pose's age
        (SENSOR_CONTEXT_COLUMNS), one launch (the age from this observation's read)."""
        age = self.object_pose_age_s()
        b = self._ensure()
        self._launches["context"](self.num_envs, (
            self.hand_action_delay, self.arm_action_delay, self.proprioception_delay, self.object_pose_delay,
            float(self.decimation), self.bias, self.bias_rotation_vector, BIAS_POSITION_CONTEXT_SCALE_M,
            BIAS_ROTATION_CONTEXT_SCALE_RAD, self.frame_period, self.frame_phase, self.outage_rate, self.outage_active,
            self.command_miss, age, self.hold_mask, b["context"]))
        return b["context"]

    # -- buffers ------------------------------------------------------------------------------------------------

    def _ensure(self):
        if self._buffers is not None:
            return self._buffers
        from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

        from . import sensor_kernels as kernels

        n, device = self.num_envs, self.device
        joints = int(self._asset.data.joint_pos.torch.shape[1])
        hand = self._env.action_manager.get_term("hand")
        hand_joints = int(hand.controller.num_joints)
        if not 0 <= int(self.cfg.hand_hold_joints) <= hand_joints:
            raise ValueError(f"A hand hold takes 0 to {hand_joints} joints; got {self.cfg.hand_hold_joints}.")
        proprio_rows = max(1, self._ranges["proprioception_delay_ticks"][1])
        zeros = lambda *shape: torch.zeros(*shape, device=device)  # noqa: E731
        # The delivered frame the actor holds: the pose (7) and its exposure tick relative to the episode's start (1).
        held = zeros(n, 8)
        held[:, 6] = 1.0
        # The frames in flight: one slot per due tick mod (the longest delay + 1) - the pose (7), its exposure tick and
        # its due tick relative to the episode's start (-1: empty; sensor_kernels).
        arrivals = zeros(self._ranges["object_pose_delay_ticks"][1] + 1, n, 9)
        arrivals[:, :, 8] = -1.0
        self.hold_mask = zeros(n, hand_joints)
        arm_ticks = self._ranges["arm_action_delay_ticks"][1] + 1
        arm_joints = int(self.cfg.arm_joints)
        end_effector = self._end_effector_body_id >= 0
        # The episode buffers (a continuation-pool frame carries them with the attributes, capture_episode): the
        # per-tick rings ((rows, N, width)) and the per-environment frames. Each command ring holds the sent commands of
        # its delay's ticks and of this tick; ``*_sent`` is the last sent command (q*, tau_ff per hand joint; the FR3's
        # joint target and its new-command flag; position, orientation, readiness of the floating base), ``*_pre`` the
        # pre-episode one; ``held`` the delivered object frame with its exposure tick (from the start the reset's
        # reading). The proprioception ring holds per tick the joints, the palm pose and velocity and the end effector's
        # pose (with one); ``object_arrivals`` the published object frames in flight by their due tick.
        episode = dict(
            proprio_ring=zeros(proprio_rows, n, 2 * joints + 13 + (7 if end_effector else 0)),
            object_arrivals=arrivals, held=held,
            hand_ring=zeros(self._ranges["hand_action_delay_ticks"][1] + 1, n, 2 * hand_joints),
            hand_pre=zeros(n, 2 * hand_joints), hand_sent=zeros(n, 2 * hand_joints),
            # The arm's command FIFO, delayed by the arm delay: the FR3's joint targets.
            arm_ring=zeros(arm_ticks, n, arm_joints + 1), arm_pre=zeros(n, arm_joints), arm_sent=zeros(n, arm_joints + 1))
        # The floating base's pose command FIFO (base_command), delayed by the arm delay: only a robot driven by the
        # floating base's action term has one (a frame carries it there).
        from manipulation.tasks.functional_grasping.core.control.actions import BaseDeltaPoseAction

        manager = self._env.action_manager
        if any(isinstance(manager.get_term(name), BaseDeltaPoseAction) for name in manager.active_terms):
            episode.update(base_ring=zeros(arm_ticks, n, 8), base_pre=zeros(n, 8), base_sent=zeros(n, 8))
        self._episode_buffers = tuple(episode)
        # The world-frame positions among them (the x column of each (x, y, z) on the last axis): the palm pose and the
        # end effector's pose of the proprioception and the object frames. The arm's joint targets are joint angles, the
        # base pose command is in the base frame.
        self._world_positions = {"proprio_ring": (2 * joints,) + ((2 * joints + 13,) if end_effector else ()),
                                 "object_arrivals": (0,), "held": (0,)}
        self._buffers = dict(
            **episode,
            joint_pos=zeros(n, joints), joint_vel=zeros(n, joints), palm_pose=zeros(n, 7), palm_vel=zeros(n, 6),
            end_effector_pose=zeros(n, 7), object_pose=zeros(n, 7), object_age=zeros(n, 1),
            hand_target=zeros(n, hand_joints), hand_feedforward=zeros(n, hand_joints),
            base_position=zeros(n, 3), base_orientation=zeros(n, 4),
            base_ready=torch.zeros(n, dtype=torch.bool, device=device),
            arm_target=zeros(n, arm_joints),
            arm_arrived=torch.zeros(n, dtype=torch.int32, device=device),
            context=zeros(n, len(SENSOR_CONTEXT_COLUMNS) - len(SHARPA_JOINT_NAMES) + hand_joints),
            # The articulation joints the hand drives (1): the joints with the reading noise.
            hand_joint=torch.zeros(joints, dtype=torch.int32, device=device).index_fill_(
                0, torch.as_tensor(hand._joint_ids, dtype=torch.int64, device=device), 1),
        )
        self._launches = {name: CachedLaunch(getattr(kernels, "_" + name), device)
                          for name in ("record", "read", "hand_fifo", "base_fifo", "arm_fifo", "hand_pre", "base_pre",
                                       "arm_pre", "episode_begin", "context")}
        return self._buffers

    def _tick_seed(self, tick: int) -> int:
        return (self._seed + tick * _SEED_STRIDE) % _SEED_MODULUS

    def _live_arrays(self):
        data = self._asset.data
        return (data.joint_pos.torch, data.joint_vel.torch, data.body_link_pose_w.torch, data.body_link_vel_w.torch,
                self._object.data.root_link_pose_w.torch)

    def _estimator_args(self):
        cfg = self.cfg
        return (self.start, self.frame_period, self.frame_phase, self.episode_seed, self.fixed_bias, self.fit_residual,
                self.bias, float(cfg.object_jitter_position_std_m), float(cfg.object_jitter_rotation_max_rad),
                float(cfg.object_frame_dropout), self.object_pose_delay, int(cfg.object_pose_delay_jitter_ticks),
                *self._ranges["object_pose_delay_ticks"])

    def _tracking_args(self):
        """The tracking loss's configuration and state (sensor_kernels._exposure)."""
        cfg, ranges = self.cfg, self._ranges
        return (int(self._outage_on), self.physics_dt, self.outage_rate, float(cfg.object_long_gap_probability),
                *ranges["object_short_gap_frames"], *ranges["object_long_gap_frames"],
                int(cfg.object_registration_missed_frames), int(cfg.object_relock_exposures), *self._fit_ticks,
                float(cfg.object_fit_residual_position_radius_m), float(cfg.object_fit_residual_rotation_max_rad),
                self.tracking_state, self.gap_frames_left, self.gap_frames_missed, self.registration_requested,
                self.relock_count, self.fit_ticks, self.fit_end)

    # -- live and measured state --------------------------------------------------------------------------------

    def _live_robot(self) -> RobotState:
        data = self._asset.data
        palm, end_effector = self._palm_body_id, self._end_effector_body_id
        poses = data.body_link_pose_w.torch
        return RobotState(data.joint_pos.torch, data.joint_vel.torch, poses[:, palm], data.body_link_vel_w.torch[:, palm],
                          poses[:, end_effector] if end_effector >= 0 else None)

    def robot_state(self, measured: bool = True) -> RobotState:
        """The robot as the actor reads it (``measured``) or as simulated."""
        if not measured or not self.records:
            return self._live_robot()
        b = self._read()
        return RobotState(b["joint_pos"], b["joint_vel"], b["palm_pose"], b["palm_vel"],
                          b["end_effector_pose"] if self._end_effector_body_id >= 0 else None)

    def object_pose_w(self, measured: bool = True) -> torch.Tensor:
        """(N, 7) the object's world pose as the estimator gives it to the actor (``measured``) or as simulated."""
        if not measured or not self.records:
            return self._object.data.root_link_pose_w.torch
        return self._read()["object_pose"]

    def object_pose_age_s(self) -> torch.Tensor:
        """(N, 1) the age [s] of the object pose the actor reads (object_pose_w(True)): the observation's time minus the
        exposure time of the delivered pose, clipped to [0, OBJECT_POSE_AGE_MAX_S]. A held pose keeps its exposure
        stamp, a registration's pose carries its refined frame's, the reset's reading the reset's tick; zero without an
        estimator model (the live pose). A critic input (``context``), not an actor input: from 11-20 to 12-08 the
        actor read it on Claude's proposal (logs/analysis/tracking_loss_design_20261120/claude_round1_design.md item 4,
        which Codex's round 2 seconded), which the user never approved."""
        if not self.records:
            return self._ensure()["object_age"]
        return self._read()["object_age"]

    def _read(self) -> dict:
        """The measured state of this observation, computed once per recorded tick and episode boundary."""
        b = self._ensure()
        key = (self._count, self._epoch)
        if key == self._read_key:
            return b
        joint_pos, joint_vel, body_pose, body_vel, object_pose = self._live_arrays()
        self._launches["read"](self.num_envs, (
            joint_pos, joint_vel, body_pose, body_vel, self._palm_body_id, self._end_effector_body_id, object_pose,
            b["proprio_ring"], self.proprioception_delay, *self._estimator_args(),
            self._tick_seed(self._count), self._count, b["held"], b["object_arrivals"], int(self._object_on),
            b["hand_joint"], float(self.cfg.hand_joint_position_noise_std_rad),
            float(self.cfg.hand_joint_velocity_noise_std_rad_s), *self._tracking_args(), OBJECT_POSE_AGE_MAX_S,
            b["joint_pos"], b["joint_vel"], b["palm_pose"], b["palm_vel"], b["end_effector_pose"], b["object_pose"],
            b["object_age"]))
        self._read_key = key
        return b

    # -- sent and delayed commands (called by the hand and the arm or base action terms) ------------------------

    def hand_begin(self, target: torch.Tensor, feedforward: torch.Tensor) -> None:
        """Before the hand composes this control step's command: an episode's pre-first-command command, then the step's
        command events (the whole-command miss, the hand hold)."""
        if self._command_on:
            b, cfg = self._ensure(), self.cfg
            low, high = self._ranges["hand_hold_steps"]
            self._launches["hand_pre"](self.num_envs, (
                target, feedforward, self.start, self._count, b["hand_pre"], b["hand_sent"], self._tick_seed(self._count),
                float(cfg.command_miss_probability), float(cfg.hand_hold_probability), int(cfg.hand_hold_joints), low,
                high, self.command_miss, self.hold_mask, self.hold_left))

    def hand_command(self, target: torch.Tensor, feedforward: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """This physics tick's hand command at the actuators: the one sent ``hand_action_delay`` ticks ago."""
        if not self._command_on:
            return target, feedforward
        b = self._ensure()
        self._launches["hand_fifo"](tuple(target.shape), (
            target, feedforward, b["hand_ring"], b["hand_pre"], b["hand_sent"], self.command_miss, self.hold_mask,
            self.hand_action_delay, self.start, self._count, b["hand_target"], b["hand_feedforward"]))
        return b["hand_target"], b["hand_feedforward"]

    def base_begin(self, position: torch.Tensor, orientation: torch.Tensor, ready: torch.Tensor) -> None:
        if self._command_on:
            b = self._ensure()
            self._launches["base_pre"](self.num_envs, (position, orientation, ready, self.start, self._count,
                                                       b["base_pre"], b["base_sent"]))

    def base_command(self, position: torch.Tensor, orientation: torch.Tensor, ready: torch.Tensor):
        """The floating hand: this physics tick's base pose command and its readiness at the controller, the ones sent
        ``arm_action_delay`` ticks ago (the base stands in for the arm)."""
        if not self._command_on:
            return position, orientation, ready
        b = self._ensure()
        self._launches["base_fifo"](self.num_envs, (
            position, orientation, ready, b["base_ring"], b["base_pre"], b["base_sent"], self.command_miss,
            self.arm_action_delay, self.start, self._count, b["base_position"], b["base_orientation"],
            b["base_ready"]))
        return b["base_position"], b["base_orientation"], b["base_ready"]

    def arm_begin(self, target: torch.Tensor) -> None:
        """Before the arm composes this control step's joint target: an episode's pre-first-command command is the
        controller's target as its reset or restore left it (``target`` (N, arm joints): the ramp end)."""
        if self._command_on:
            b = self._ensure()
            self._launches["arm_pre"](self.num_envs, (target, self.start, self._count, b["arm_pre"], b["arm_sent"]))

    def arm_command(self, target: torch.Tensor, first: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """This physics tick at the FR3's controller: the joint target sent ``arm_action_delay`` ticks ago (the PC sends
        the held target ``target`` on a control step's first tick, ``first``, unless the step's command is missed) and
        whether it is a newly sent command (int32 (N,), 1: the controller starts a new interpolation toward it; the
        pre-episode command never arrives: the controller goes on with the ramp the reset or restore left). Without
        command randomization: ``target``, arriving on the first tick."""
        b = self._ensure()
        if not self._command_on:
            b["arm_arrived"].fill_(1 if first else 0)
            return target, b["arm_arrived"]
        self._launches["arm_fifo"](self.num_envs, (
            target, int(bool(first)), b["arm_ring"], b["arm_pre"], b["arm_sent"], self.command_miss,
            self.arm_action_delay, self.start, self._count, b["arm_target"], b["arm_arrived"]))
        return b["arm_target"], b["arm_arrived"]

    # -- action-term interface ----------------------------------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._empty_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._empty_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._empty_actions.shape:
            raise ValueError(f"Expected zero-width sensor actions {self._empty_actions.shape}, got {actions.shape}.")

    def apply_actions(self) -> None:
        """Record this tick's state (before its simulation step), then count the tick."""
        if self.records:
            b = self._ensure()
            joint_pos, joint_vel, body_pose, body_vel, object_pose = self._live_arrays()
            tick = self._count
            self._launches["record"](self.num_envs, (
                joint_pos, joint_vel, body_pose, body_vel, self._palm_body_id, self._end_effector_body_id, object_pose,
                b["proprio_ring"], tick % b["proprio_ring"].shape[0], int(self._proprio_on), *self._estimator_args(),
                self.bias_rotation_vector, tick, b["held"], b["object_arrivals"], int(self._object_on),
                *self._tracking_args(), self.outage_active))
        self._count += 1

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        """An episode starts (a reset; a restore follows its reset): draw its delays, its estimator's bias parts, gap
        onset rate and seed, clear its event state, start its buffers at this tick."""
        ids = _ids(env_ids, self.device)
        count = self.num_envs if isinstance(ids, slice) else int(ids.shape[0])
        if isinstance(ids, slice) and ids != slice(None):
            count = len(range(*ids.indices(self.num_envs)))
        device = self.device
        for name, tensor in (("hand_action_delay_ticks", self.hand_action_delay),
                             ("arm_action_delay_ticks", self.arm_action_delay),
                             ("proprioception_delay_ticks", self.proprioception_delay),
                             ("object_pose_delay_ticks", self.object_pose_delay),
                             ("object_frame_period_ticks", self.frame_period)):
            low, high = self._ranges[name]
            if high > low:
                tensor[ids] = torch.randint(low, high + 1, (count,), dtype=torch.int32, device=device)
        period = self.frame_period[ids]
        phase = torch.floor(torch.rand(count, device=device) * period.to(torch.float32)).to(torch.int32)
        self.frame_phase[ids] = torch.minimum(phase, period - 1)
        # The bias parts, the gap onset rate, the episode's seed, the start tick and the cleared event state: one launch.
        b = self._ensure()
        cfg = self.cfg
        rows = self._all_ids[ids] if isinstance(ids, slice) else ids
        seed = (self._seed + (self._epoch + 1) * _EPISODE_SEED_STRIDE) % _SEED_MODULUS
        self._launches["episode_begin"](count, (
            rows, seed, self._count, float(cfg.object_fixed_bias_position_radius_m),
            float(cfg.object_fixed_bias_rotation_max_rad), float(cfg.object_fit_residual_position_radius_m),
            float(cfg.object_fit_residual_rotation_max_rad), *(float(value) for value in cfg.object_outage_rate_per_s),
            self.start, self.episode_seed, self.fixed_bias, self.fit_residual, self.bias, self.bias_rotation_vector,
            self.outage_rate, self.tracking_state, self.gap_frames_left, self.gap_frames_missed,
            self.registration_requested, self.relock_count, self.fit_ticks, self.fit_end, self.outage_active,
            self.command_miss, self.hold_mask, self.hold_left, b["object_arrivals"]))
        self._epoch += 1

    def set_episode_draws(self, env_ids, **values) -> None:
        """Replace these environments' current draws or event state (tests and replays): any per-environment attribute,
        e.g. ``hand_action_delay``, ``arm_action_delay``, ``proprioception_delay``, ``object_pose_delay``,
        ``frame_period``, ``frame_phase`` (ticks), ``outage_rate`` (1/s), ``episode_seed``. A bias part changes the
        frames only with the composed ``bias`` set to match."""
        ids = _ids(env_ids, self.device)
        for name, value in values.items():
            getattr(self, name)[ids] = torch.as_tensor(value, device=self.device).to(getattr(self, name).dtype)
        self._epoch += 1

    # -- the episode's state (continuation-pool frames) ---------------------------------------------------------

    def episode_layout(self) -> EpisodeStateLayout:
        """The packed episode state's layout (EpisodeStateLayout), built once from the term's fields: no field is
        named here, so a renamed or added attribute, ring or frame is carried as it is."""
        if self._episode is not None:
            return self._episode
        b = self._ensure()
        n = self.num_envs
        attributes = [(name, value) for name, value in vars(self).items()
                      if not name.startswith("_") and isinstance(value, torch.Tensor) and value.ndim
                      and value.shape[0] == n]
        values = [(name, value) for name, value in attributes if value.dtype != torch.int64]
        values += [(name, b[name]) for name in self._episode_buffers if b[name].ndim == 2]
        # Grouped by dtype (float32 first, the others in order of appearance): one concatenation and one conversion per
        # group.
        dtypes = list(dict.fromkeys([torch.float32] + [value.dtype for _, value in values]))
        values.sort(key=lambda item: dtypes.index(item[1].dtype))
        ticks = [(name, value) for name, value in attributes if value.dtype == torch.int64 and name != "start"]
        rings = [(name, b[name]) for name in self._episode_buffers if b[name].ndim == 3]
        columns = [(name, tuple(value.shape[1:])) for name, value in values]
        columns += [(name, ()) for name, _ in ticks] + [("episode_tick", ())]
        columns += [(name, (ring.shape[0], ring.shape[2])) for name, ring in rings]
        positions, axes, offset = [], [], 0
        for name, shape in columns:
            width = math.prod(shape)
            last = shape[-1] if shape else 1
            for first in self._world_positions.get(name, ()):
                for entry in range(width // last):
                    positions += [offset + entry * last + first + axis for axis in range(3)]
                    axes += [0, 1, 2]
            offset += width
        device = self.device
        self._episode = EpisodeStateLayout(
            tuple(values), tuple(ticks), tuple(rings), tuple(columns), offset,
            torch.tensor(positions, dtype=torch.int64, device=device), torch.tensor(axes, dtype=torch.int64, device=device))
        # Per ring: its rows in episode order for every tick mod rows (row = tick % rows: [s][j] = (s + j) % rows, the
        # rows of the ticks count - rows ... count - 1 at a count = s mod rows).
        self._episode_rotations = {}
        for _, ring in rings:
            length = ring.shape[0]
            if length not in self._episode_rotations:
                steps = torch.arange(length, dtype=torch.int64, device=device)
                self._episode_rotations[length] = (steps[:, None] + steps[None, :]) % length
        # Each world-frame column's origin coordinate per environment (the origins are fixed).
        self._episode_origins = self._env.scene.env_origins[:, self._episode.axes].contiguous()
        self._episode_groups = []
        for dtype in dtypes:
            group = [value for _, value in values if value.dtype == dtype]
            if group:
                self._episode_groups.append((dtype, group, sum(value[0].numel() for value in group)))
        return self._episode

    def capture_episode(self, ids: torch.Tensor) -> torch.Tensor:
        """(len(ids), width) float32: these environments' episode state at the current tick (EpisodeStateLayout), as
        the observation after ``count`` recorded ticks reads it; world positions relative to their origins. Every int
        the state holds is small (delays, counts, ticks relative to the episode's start): exact in float32. A fixed
        number of launches for any number of fields and rows."""
        layout = self.episode_layout()
        n, count, rows = self.num_envs, self._count, len(ids)
        pieces = [torch.cat([value.reshape(n, -1) for value in group], -1)[ids].to(torch.float32)
                  for _, group, _ in self._episode_groups]
        ticks = torch.stack([value for _, value in layout.ticks], -1)[ids]
        start = self.start[ids]
        relative = ticks - start[:, None]
        pieces.append(torch.cat((relative, (count - start)[:, None]), -1).to(torch.float32))
        for _, ring in layout.rings:
            order = self._episode_rotations[ring.shape[0]][count % ring.shape[0]]
            pieces.append(ring.transpose(0, 1)[ids[:, None], order[None, :]].reshape(rows, -1))
        packed = torch.cat(pieces, -1)
        return packed.index_add_(1, layout.positions, self._episode_origins[ids], alpha=-1.0)

    def episodes_restored(self) -> None:
        """Episodes were restored into this term's fields directly (the AdjustOnTable codec's one-launch restore,
        continuation_pool/state_gather.py, writes what restore_episode writes): the cached reads are stale."""
        self._epoch += 1

    def restore_episode(self, ids: torch.Tensor, packed: torch.Tensor) -> None:
        """Continue the episodes ``packed`` (capture_episode's rows) in the environments ``ids`` at the current tick:
        every draw, event state and frame is the stored one, the start moves so that the episode tick is the stored one
        (every stored tick with it) and each ring's rows rotate into the slots of the current ticks; world positions at
        these environments' origins. Nothing is drawn: the reset's draws for these environments are replaced."""
        layout = self.episode_layout()
        rows, count = len(ids), self._count
        local = packed.index_add(1, layout.positions, self._episode_origins[ids])
        column = 0
        for dtype, group, width in self._episode_groups:
            block = local[:, column:column + width].to(dtype)
            offset = 0
            for value in group:
                size = value[0].numel()
                value[ids] = block[:, offset:offset + size].reshape(rows, *value.shape[1:])
                offset += size
            column += width
        ticks = len(layout.ticks)
        stored = local[:, column:column + ticks + 1].to(torch.int64)
        column += ticks + 1
        start = count - stored[:, ticks]
        self.start[ids] = start
        relative = stored[:, :ticks]
        absolute = relative + start[:, None]
        for k, (_, value) in enumerate(layout.ticks):
            value[ids] = absolute[:, k]
        for _, ring in layout.rings:
            length, width = ring.shape[0], ring.shape[2]
            order = self._episode_rotations[length][count % length]
            ring.transpose(0, 1)[ids[:, None], order[None, :]] = local[:, column:column + length * width].reshape(
                rows, length, width)
            column += length * width
        self._epoch += 1


def sensor_model_contract(cfg: SensorModelActionCfg, physics_dt: float) -> dict:
    """The checkpoint's record of the sensing model."""
    return {"kind": "per_episode_delays_ticks_joint_reading_noise_command_events_object_pose_estimator_frames_tracking_loss",
            "physics_dt_s": float(physics_dt),
            "hand_action_delay_ticks": [int(v) for v in cfg.hand_action_delay_ticks],
            "arm_action_delay_ticks": [int(v) for v in cfg.arm_action_delay_ticks],
            "proprioception_delay_ticks": [int(v) for v in cfg.proprioception_delay_ticks],
            "object_pose_delay_ticks": [int(v) for v in cfg.object_pose_delay_ticks],
            "object_pose_delay_jitter_ticks": int(cfg.object_pose_delay_jitter_ticks),
            "object_frame_period_ticks": [int(v) for v in cfg.object_frame_period_ticks],
            "object_fixed_bias_position_radius_m": float(cfg.object_fixed_bias_position_radius_m),
            "object_fixed_bias_rotation_max_rad": float(cfg.object_fixed_bias_rotation_max_rad),
            "object_fit_residual_position_radius_m": float(cfg.object_fit_residual_position_radius_m),
            "object_fit_residual_rotation_max_rad": float(cfg.object_fit_residual_rotation_max_rad),
            "object_jitter_position_std_m": float(cfg.object_jitter_position_std_m),
            "object_jitter_rotation_max_rad": float(cfg.object_jitter_rotation_max_rad),
            "object_jitter_rotation": "an_angle_uniform_in_minus_max_max_about_an_isotropic_unit_axis",
            "object_frame_dropout": float(cfg.object_frame_dropout),
            "hand_joint_position_noise_std_rad": float(cfg.hand_joint_position_noise_std_rad),
            "hand_joint_velocity_noise_std_rad_s": float(cfg.hand_joint_velocity_noise_std_rad_s),
            "hand_hold_probability": float(cfg.hand_hold_probability),
            "hand_hold_joints": int(cfg.hand_hold_joints),
            "hand_hold_steps": [int(v) for v in cfg.hand_hold_steps],
            "command_miss_probability": float(cfg.command_miss_probability),
            "object_outage_rate_per_s": [float(v) for v in cfg.object_outage_rate_per_s],
            "object_long_gap_probability": float(cfg.object_long_gap_probability),
            "object_short_gap_frames": [int(v) for v in cfg.object_short_gap_frames],
            "object_long_gap_frames": [int(v) for v in cfg.object_long_gap_frames],
            "object_registration_missed_frames": int(cfg.object_registration_missed_frames),
            "object_relock_exposures": int(cfg.object_relock_exposures),
            "object_registration_duration_s": [float(v) for v in cfg.object_registration_duration_s],
            "object_pose_age_max_s": OBJECT_POSE_AGE_MAX_S,
            "commands": "per_tick_fifos_own_hand_and_arm_delays_pre_episode_command_until_the_first_arrives",
            "arm_command": "fr3_control_step_joint_target_sent_on_the_steps_first_tick_then_the_controllers_ramp_"
                           "as_the_joint_pd_position_and_velocity_targets_and_gravity_compensation_on_what_arrived",
            "arm_command_floating_hand": "base_pose_command_and_readiness",
            "command_events": "send_side_holds_of_q_target_and_feedforward_on_distinct_hand_joints_"
                              "whole_command_miss_of_hand_and_arm",
            "estimator": "world_bias_fixed_episode_part_composed_with_fit_residual_about_object_origin_per_frame_"
                         "jitter_dropout_hold_last_delivered_world_pose_with_its_exposure_stamp_an_exposure_on_the_"
                         "resets_tick_is_the_resets_reading",
            # The user 11-30 (Codex logs/analysis/delay_sampling_20261130/reply1.md).
            "object_pose_delay": "episode_base_delay_plus_per_exposure_jitter_u1_minus_u2_uniform_0_to_jitter_ticks_"
                                 "within_the_delay_range_else_the_base_frame_frozen_at_exposure_the_newest_exposure_"
                                 "stamp_delivered_ties_to_the_arriving_frame_older_arrivals_discarded",
            # User 11-20, Codex design round 2 (logs/analysis/tracking_loss_design_20261120/round2_reply.md): family A.
            "tracking_loss": "family_a_state_independent_from_the_first_exposure_episode_rate_onset_per_free_exposure_"
                             "short_gap_relock_on_first_usable_publish_second_keep_residual_long_gap_registration_"
                             "requested_at_the_missed_frame_count_fit_from_the_second_usable_exposure_refined_on_the_"
                             "first_usable_exposure_after_the_fit_new_residual_nothing_published_in_between_one_attempt_"
                             "no_certificate_gate_dropout_never_requests",
            "random_keys": "estimator_exposures_by_the_episodes_seed_and_frame_index_frame_event_residual_and_delay_"
                           "jitter_streams_command_events_and_reading_noise_per_tick",
            "actor_reads": "delayed joints (arm and hand), palm and end effector; the hand joints with per-observation "
                           "reading noise, the arm joints without; estimator object pose (in the palm and in the robot "
                           "base frame) without its age and without a loss bit; held commands live",
            "end_effector_body": cfg.end_effector_body_name,
            "critic_reads": "simulated state (policy_true) and the episode draws and sensing events (sensor_context: "
                            "the composed bias, the gap onset rate, not tracking, the delivered object pose's age in "
                            "seconds clipped to [0, 3])",
            "continuation_restore": "the_stored_episodes_draws_seed_event_state_deadlines_bias_parts_rings_object_"
                                    "frames_in_flight_and_held_pose_with_its_exposure_stamp_at_its_episode_tick"}


def configure_training_sensors(env_cfg) -> None:
    """The training stages' sensing model on an environment configuration (Contact, AdjustOnTable, Grasp)."""
    sensors = env_cfg.actions.sensors
    sensors.hand_action_delay_ticks = TRAINING_HAND_ACTION_DELAY_TICKS
    sensors.arm_action_delay_ticks = TRAINING_ARM_ACTION_DELAY_TICKS
    sensors.proprioception_delay_ticks = TRAINING_PROPRIOCEPTION_DELAY_TICKS
    sensors.object_pose_delay_ticks = TRAINING_OBJECT_POSE_DELAY_TICKS
    sensors.object_pose_delay_jitter_ticks = TRAINING_OBJECT_POSE_DELAY_JITTER_TICKS
    sensors.object_frame_period_ticks = TRAINING_OBJECT_FRAME_PERIOD_TICKS
    sensors.object_fixed_bias_position_radius_m = TRAINING_OBJECT_FIXED_BIAS_POSITION_RADIUS_M
    sensors.object_fixed_bias_rotation_max_rad = TRAINING_OBJECT_FIXED_BIAS_ROTATION_MAX_RAD
    sensors.object_fit_residual_position_radius_m = TRAINING_OBJECT_FIT_RESIDUAL_POSITION_RADIUS_M
    sensors.object_fit_residual_rotation_max_rad = TRAINING_OBJECT_FIT_RESIDUAL_ROTATION_MAX_RAD
    sensors.object_jitter_position_std_m = TRAINING_OBJECT_JITTER_POSITION_STD_M
    sensors.object_jitter_rotation_max_rad = TRAINING_OBJECT_JITTER_ROTATION_MAX_RAD
    sensors.object_frame_dropout = TRAINING_OBJECT_FRAME_DROPOUT
    sensors.hand_joint_position_noise_std_rad = TRAINING_HAND_JOINT_POSITION_NOISE_STD_RAD
    sensors.hand_joint_velocity_noise_std_rad_s = TRAINING_HAND_JOINT_VELOCITY_NOISE_STD_RAD_S
    sensors.hand_hold_probability = TRAINING_HAND_HOLD_PROBABILITY
    sensors.hand_hold_joints = TRAINING_HAND_HOLD_JOINTS
    sensors.hand_hold_steps = TRAINING_HAND_HOLD_STEPS
    sensors.command_miss_probability = TRAINING_COMMAND_MISS_PROBABILITY
    sensors.object_outage_rate_per_s = TRAINING_OBJECT_OUTAGE_RATE_PER_S
    sensors.object_long_gap_probability = TRAINING_OBJECT_LONG_GAP_PROBABILITY
    sensors.object_short_gap_frames = TRAINING_OBJECT_SHORT_GAP_FRAMES
    sensors.object_long_gap_frames = TRAINING_OBJECT_LONG_GAP_FRAMES
    sensors.object_registration_missed_frames = TRAINING_OBJECT_REGISTRATION_MISSED_FRAMES
    sensors.object_relock_exposures = TRAINING_OBJECT_RELOCK_EXPOSURES
    sensors.object_registration_duration_s = TRAINING_OBJECT_REGISTRATION_DURATION_S


def disable_object_outages(env_cfg) -> None:
    """No tracking loss (Grasp, and AdjustOnTable from the user's 11-30 decision): no gap starts, so no registration
    redraws the fit residual."""
    env_cfg.actions.sensors.object_outage_rate_per_s = (0.0, 0.0)


@configclass
class SensorModelActionCfg(ActionTermCfg):
    """Delay ranges in physics ticks (inclusive), the hand joint reading noise, the command events, the object pose
    estimator and its tracking loss; every delay, standard deviation, probability and rate at zero (and a one-tick
    frame period) reproduces the live environment."""

    class_type: type[SensorModelAction] = SensorModelAction
    object_name: str = "object"
    palm_body_name: str = SHARPA_PALM_BODY_NAME
    end_effector_body_name: str | None = None
    """The body the actor reads as the end effector with the proprioception (the FR3's fr3_link8); None: none."""
    arm_joints: int = 7
    """The arm command's joints (the FR3's 7; the floating hand's base command has its own layout)."""
    hand_action_delay_ticks: tuple[int, int] = (0, 0)
    arm_action_delay_ticks: tuple[int, int] = (0, 0)
    """The arm command's delay: the FR3 joint target's, or the floating hand's base pose command's."""
    proprioception_delay_ticks: tuple[int, int] = (0, 0)
    object_pose_delay_ticks: tuple[int, int] = (0, 0)
    """The object pose's base delay B per episode (uniform), the range every exposure's delay stays in."""
    object_pose_delay_jitter_ticks: int = 0
    """H: an exposure's delay is B + U1 - U2 (U1, U2 independent uniform on {0..H}) where that lies in
    ``object_pose_delay_ticks``, else B."""
    object_frame_period_ticks: tuple[int, int] = (1, 1)
    object_fixed_bias_position_radius_m: float = 0.0
    """The episode's fixed world-frame bias part: translation uniform in a ball of this radius (drawn at the reset)."""
    object_fixed_bias_rotation_max_rad: float = 0.0
    """The fixed part's rotation: an angle uniform in [0, this] about a uniform axis."""
    object_fit_residual_position_radius_m: float = 0.0
    """The fit residual composed after the fixed part (drawn at the reset and at every registration): its translation
    ball's radius."""
    object_fit_residual_rotation_max_rad: float = 0.0
    """The fit residual's largest rotation angle."""
    object_jitter_position_std_m: float = 0.0
    object_jitter_rotation_max_rad: float = 0.0
    """A frame's rotation jitter: an angle uniform in [-this, this] about an isotropic unit axis (SimToolReal's form)."""
    object_frame_dropout: float = 0.0
    hand_joint_position_noise_std_rad: float = 0.0
    """The standard deviation of the actor's hand joint angle readings' noise, per observation and joint."""
    hand_joint_velocity_noise_std_rad_s: float = 0.0
    """The standard deviation of the actor's hand joint velocity readings' noise, per observation and joint."""
    hand_hold_probability: float = 0.0
    """Per control step, while no hold is active: the probability a hand hold starts."""
    hand_hold_joints: int = 3
    """The distinct hand joints a hold keeps at their last sent (q*, tau_ff)."""
    hand_hold_steps: tuple[int, int] = (1, 6)
    """A hold's duration in control steps (inclusive, uniform)."""
    command_miss_probability: float = 0.0
    """Per control step: the probability the whole command (hand and arm) is missed."""
    object_outage_rate_per_s: tuple[float, float] = (0.0, 0.0)
    """The episode's gap onset rate lambda [1/s] (uniform, drawn at the reset): on each free exposure a gap starts with
    probability 1 - exp(-lambda * frame period)."""
    object_long_gap_probability: float = 0.1
    """A gap's probability of being long (else short)."""
    object_short_gap_frames: tuple[int, int] = (3, 12)
    """A short gap's hidden exposures (inclusive, uniform)."""
    object_long_gap_frames: tuple[int, int] = (15, 30)
    """A long gap's hidden exposures (inclusive, uniform)."""
    object_registration_missed_frames: int = 15
    """The missed (hidden) exposure of a gap that requests a registration."""
    object_relock_exposures: int = 2
    """The usable exposures after a gap that re-lock the tracker: at the last one a short gap's frame is published again
    and a requested registration's fit starts."""
    object_registration_duration_s: tuple[float, float] = (1.0, 1.5)
    """A registration's fit duration [s] (uniform, drawn per gap); then a frame refined on the first usable exposure at
    or after its end is published with a new fit residual."""


def get_sensor_model(env: ManagerBasedEnv) -> SensorModelAction:
    term = env.action_manager.get_term("sensors")
    if not isinstance(term, SensorModelAction):
        raise TypeError(f"The 'sensors' action term must be a SensorModelAction; got {type(term).__name__}.")
    return term


class SensorContextObservation(ManagerTermBase):
    """(N, 38): the episode's sensing draws and events and the delivered object pose's age (SENSOR_CONTEXT_COLUMNS) -
    the critic's view of what the actor reads and what the actuators receive."""

    feature_dim = SENSOR_CONTEXT_DIM
    COLUMNS = SENSOR_CONTEXT_COLUMNS

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return self._sensors.context()


@configclass
class SensorContextObservationCfg(ObsGroup):
    context = ObsTerm(func=SensorContextObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


__all__ = ["OBJECT_POSE_AGE_MAX_S", "RobotState", "SENSOR_CONTEXT_COLUMNS", "SENSOR_CONTEXT_DIM", "SENSOR_CONTEXT_KEY",
           "SensorContextObservation",
           "SensorContextObservationCfg", "SensorModelAction", "SensorModelActionCfg",
           "TRAINING_ARM_ACTION_DELAY_TICKS", "TRAINING_HAND_ACTION_DELAY_TICKS",
           "TRAINING_OBJECT_POSE_DELAY_JITTER_TICKS", "TRAINING_OBJECT_POSE_DELAY_TICKS",
           "TRAINING_PROPRIOCEPTION_DELAY_TICKS", "configure_training_sensors", "disable_object_outages",
           "get_sensor_model", "sensor_model_contract"]
