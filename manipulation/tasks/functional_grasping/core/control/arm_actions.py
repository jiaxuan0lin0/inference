"""The FR3 arm action: seven joint-space increments of a held joint target (manipulation/controllers/fr3_joint_delta.py).

Mirrors the hand's held-target structure (``SharpaMITAction``): one latent per joint clipped to [-1, 1] (the hand's
one-dimensional action map), the held target in the robot's joint space, a reset that holds the measured joints. The PC side, once per control step, reads only what a real
policy process reads - the arm joint reading the actor sees (the sensor model's delayed proprioception) - and the
simulated state only at a reset: the held target from the latents (the command filter on the bounded joint-speed
requests, core/control/command_filter.py, then the rate and acceleration limits, the windup bound around that
reading). What the robot's controller receives is that target after the arm command delay
(core/sensing/sensor_model.py ``arm_command``: per-episode delay, the pre-episode command, whole-command misses). The
controller side, per physics tick on what arrived (``fr3_joint_drive_kernel``, one launch): the ramp from its current
position to a newly arrived target over one control step (its rate within the FR3's position-dependent velocity
envelope), written as the position and velocity targets of PhysX's implicit joint PD (robots/fr3_sharpa_cfg.py: the
calibrated K / D - nominal, or the startup draw of core/scene/pd_gains.py - the drive force within the effort limits),
and the PhysX gravity compensation of the arm joints as the joint effort (the real FR3 compensates gravity itself, its
load configured in Desk).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils.configclass import configclass

from manipulation.controllers.fr3_joint_delta import fr3_joint_command_kernel, fr3_joint_drive_kernel
from manipulation.robots.fr3_sharpa_geometry import (
    FR3_FLANGE_BODY_NAME, FR3_JOINT_NAMES, FR3_VELOCITY_ENVELOPE_GAIN_RAD_S2, FR3_VELOCITY_ENVELOPE_LOWER_RAD,
    FR3_VELOCITY_ENVELOPE_OFFSET_RAD_S, FR3_VELOCITY_ENVELOPE_TOLERANCE_RAD_S, FR3_VELOCITY_ENVELOPE_UPPER_RAD,
    FR3_VELOCITY_LIMITS_RAD_S)
from manipulation.tensor_rows import fill_rows
from manipulation.tasks.functional_grasping.core.control.command_filter import CommandFilterState
from manipulation.tasks.functional_grasping.core.control.joint_index import (drive_actuator, select_joints,
                                                                            setter_joint_ids)
from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv

# Commanded joint speed per joint at a full latent [rad/s] (lead, 11-19).
FR3_ARM_MAX_JOINT_SPEED_RAD_S: tuple[float, ...] = (0.8, 0.8, 0.8, 0.8, 1.2, 1.2, 1.2)
# Half of the FR3's 10 rad/s^2 joint acceleration limit.
FR3_ARM_MAX_JOINT_ACCELERATION_RAD_S2 = 5.0
# Held targets stay this far inside the USD joint limits (FR3's position-dependent velocity limit falls to ~0.44 rad/s
# at 0.1 rad from a limit and to 0 at 0.036 rad).
FR3_ARM_JOINT_LIMIT_MARGIN_RAD = 0.10
# The PD torque a blocked joint may build beyond the delay lead [N m]: the windup bound's b = this / nominal drive
# stiffness. J1-J4: the libfranka example collision thresholds; J5-J7 6 N m (lead, 11-19; the former torque budget).
FR3_ARM_WINDUP_TORQUE_NM: tuple[float, ...] = (20.0, 20.0, 18.0, 18.0, 6.0, 6.0, 6.0)


class FR3JointDeltaAction(ActionTerm):
    """Map seven latents, clipped to [-1, 1], into joint-velocity commands of the held FR3 joint target."""

    cfg: FR3JointDeltaActionCfg
    _asset: Articulation

    def __init__(self, cfg: FR3JointDeltaActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._joint_ids, names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        if tuple(names) != tuple(cfg.joint_names):
            raise RuntimeError(f"FR3 joints did not resolve in canonical order: {tuple(names)}.")
        count = len(self._joint_ids)
        per_joint = (cfg.max_joint_speed_rad_s, cfg.windup_torque_nm, cfg.velocity_limit_rad_s,
                     cfg.velocity_envelope_offset_rad_s, cfg.velocity_envelope_gain_rad_s2,
                     cfg.velocity_envelope_upper_rad, cfg.velocity_envelope_lower_rad)
        if any(len(values) != count for values in per_joint):
            raise ValueError("The arm action needs one speed, windup torque and velocity envelope per FR3 joint.")
        device = self.device
        limits = select_joints(self._asset.data.joint_pos_limits.torch, self, "_joint_ids")[0]
        # Constants (the _fixed prefix keeps them out of replay snapshots).
        self._fixed_lower = (limits[:, 0] + cfg.joint_limit_margin_rad).contiguous()
        self._fixed_upper = (limits[:, 1] - cfg.joint_limit_margin_rad).contiguous()
        if bool((self._fixed_lower >= self._fixed_upper).any()):
            raise ValueError("The arm joint-limit margin leaves an empty range.")
        self._fixed_max_speed = torch.tensor(cfg.max_joint_speed_rad_s, dtype=torch.float32, device=device)
        # The drive's nominal stiffness (its configured K: the action is built before the startup gain draw,
        # core/scene/pd_gains.py); the PC side's windup bound b + v_max (largest arm command + proprioception delay)
        # dt_tick with b = windup torque / nominal K.
        actuator, columns = drive_actuator(self._asset, cfg.joint_names)
        self._fixed_nominal_stiffness = actuator.stiffness[0, columns].to(torch.float32).clone()
        margin = torch.tensor(cfg.windup_torque_nm, dtype=torch.float32, device=device) / self._fixed_nominal_stiffness
        sensors = env.cfg.actions.sensors
        delay_ticks = int(sensors.arm_action_delay_ticks[1]) + int(sensors.proprioception_delay_ticks[1])
        self._fixed_windup = margin + self._fixed_max_speed * (delay_ticks * float(env.physics_dt))
        self._fixed_velocity_limit = torch.tensor(cfg.velocity_limit_rad_s, dtype=torch.float32, device=device)
        self._fixed_envelope = tuple(torch.tensor(values, dtype=torch.float32, device=device) for values in (
            cfg.velocity_envelope_offset_rad_s, cfg.velocity_envelope_gain_rad_s2, cfg.velocity_envelope_upper_rad,
            cfg.velocity_envelope_lower_rad))
        self._fixed_joint_ids = torch.tensor(self._joint_ids, dtype=torch.int32, device=device)
        # The arm joints' columns of PhysX's gravity compensation (after a floating base's dofs; none here).
        self._fixed_gravity_ids = torch.tensor([i + self._asset.num_base_dofs for i in self._joint_ids],
                                               dtype=torch.int32, device=device)
        self._dt = float(env.step_dt)
        self._acceleration_step = float(cfg.max_joint_acceleration_rad_s2) * self._dt
        self._decimation = int(env.cfg.decimation)
        self._raw_actions = torch.zeros(self.num_envs, count, device=device)
        # The PC side: the held target q*_k and the executed joint velocity v_k (the limiter state).
        self.held_target = torch.zeros(self.num_envs, count, device=device)
        self.velocity = torch.zeros_like(self.held_target)
        # The command filter's state (core/control/command_filter.py, the hand's weight): the previous executed bounded
        # joint-speed request (N, 7), unitless (times v_max the requested speed), at rest after a reset. The filter acts
        # before the acceleration limiter, which is unchanged and limits the executed request; outside the network (the
        # smoothing SimToolReal / Dex-X / DeXtreme apply at their command interfaces; kl_b3 study 2026-11-23), and the
        # wrist mean high-pass scores the executed request through the same filter.
        self.command_filter = CommandFilterState(self.num_envs, device, env.cfg.command_ema_weight, speed=count)
        # The controller side: the ramp from its position at the latest arrival to the latest arrived target, its
        # rate and the ticks since the arrival.
        self.ramp_start = torch.zeros_like(self.held_target)
        self.ramp_end = torch.zeros_like(self.held_target)
        self.ramp_velocity = torch.zeros_like(self.held_target)
        self.ramp_ticks = torch.full((self.num_envs,), self._decimation + 1, dtype=torch.int32, device=device)
        self._tick = 0
        # What the windup bound and the joint limits cut from the requested target, in full steps v_max dt (N, 7): a
        # persistent buffer (the cached launch keeps its descriptor).
        self.discard_steps = torch.zeros(self.num_envs, count, device=device)
        cuda = torch.device(device).type == "cuda"
        self._fixed_launch = CachedLaunch(fr3_joint_command_kernel, device) if cuda else None
        self._fixed_drive_launch = CachedLaunch(fr3_joint_drive_kernel, device) if cuda else None
        # The sensor model (core/sensing/sensor_model.py, the last action term): bound at the first command.
        self._sensors = None

    @property
    def action_dim(self) -> int:
        return len(self._joint_ids)

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self.velocity

    @property
    def joint_ids(self) -> list[int]:
        return list(self._joint_ids)

    @property
    def max_joint_speed(self) -> torch.Tensor:
        return self._fixed_max_speed

    @property
    def nominal_stiffness(self) -> torch.Tensor:
        """The joint drive's nominal stiffness [N m/rad], (7,): the windup bound's K."""
        return self._fixed_nominal_stiffness

    @property
    def windup_bound(self) -> torch.Tensor:
        """The PC side's bound of |held target - measured joints| [rad], (7,)."""
        return self._fixed_windup

    @property
    def command_joint_limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Lower / upper bounds of the held target (the joint limits minus the margin), (7,) each."""
        return self._fixed_lower, self._fixed_upper

    def _sensor_model(self):
        if self._sensors is None:
            from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model

            self._sensors = get_sensor_model(self._env)
        return self._sensors

    def _launch(self, cached, kernel, dim, args) -> None:
        if cached is not None:
            cached(dim, args)
        else:
            wp.launch(kernel, dim=dim, inputs=[wp.from_torch(value) if isinstance(value, torch.Tensor) else value
                                               for value in args], device=str(self.device))

    @property
    def acceleration_step(self) -> float:
        """The limiter's bound on the executed velocity's change per step, a_max dt [rad/s]."""
        return self._acceleration_step

    @property
    def control_dt(self) -> float:
        return self._dt

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions.copy_(actions)
        # The controller's target as the reset or restore left it (its ramp end): its pre-episode command until the
        # episode's first command arrives (the arm command delay, core/sensing/sensor_model.py); a restore's in-flight
        # ramp goes on.
        sensors = self._sensor_model()
        sensors.arm_begin(self.ramp_end)
        # The arm joints as the actor read them in this step's observation (the delayed proprioception; the read is
        # cached per tick and episode boundary, so this is that observation's reading).
        self._launch(self._fixed_launch, fr3_joint_command_kernel, self.num_envs, (
            self._raw_actions, 0, sensors.robot_state(True).joint_pos, self._fixed_joint_ids, self._fixed_lower,
            self._fixed_upper, self._fixed_max_speed, self._fixed_windup, self._acceleration_step, self._dt,
            self.command_filter.weight, self.held_target, self.velocity, self.command_filter.speed,
            self.discard_steps))
        self._tick = 0

    def apply_actions(self) -> None:
        self._tick += 1
        # What reaches the controller this tick: the target sent arm_action_delay ticks ago (sent on the step's first
        # tick; a missed step sends nothing new), then the controller's ramp on it, written straight into the
        # articulation's joint position / velocity / effort target buffers at the arm columns (what
        # set_joint_*_target_index would write; the scene's write_data_to_sim hands them to PhysX).
        received, arrived = self._sensor_model().arm_command(self.held_target, self._tick == 1)
        data = self._asset.data
        self._launch(self._fixed_drive_launch, fr3_joint_drive_kernel, self.num_envs, (
            received, arrived, self._decimation, self._dt, self._fixed_velocity_limit, *self._fixed_envelope,
            float(self.cfg.velocity_envelope_tolerance_rad_s), self.ramp_start, self.ramp_end, self.ramp_velocity,
            self.ramp_ticks, self._fixed_joint_ids, data.gravity_compensation_forces.torch, self._fixed_gravity_ids,
            data.joint_pos_target.torch, data.joint_vel_target.torch, data.joint_effort_target.torch))

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        asset_env_ids = None if isinstance(ids, slice) else ids
        joint_pos = select_joints(self._asset.data.joint_pos.torch, self, "_joint_ids")
        self.held_target[ids] = joint_pos[ids]
        fill_rows(self.velocity, ids, 0.0)
        fill_rows(self._raw_actions, ids, 0.0)
        fill_rows(self.discard_steps, ids, 0.0)
        # Every episode starts with the command filter at rest (a continuation restore then installs its frame's state).
        self.command_filter.reset(ids)
        # The controller holds the measured joints: the drive's targets at them, no velocity, no joint effort yet (a
        # restore overwrites the ramp with the snapshot's; the next tick writes the targets from it).
        self.ramp_start[ids] = joint_pos[ids]
        self.ramp_end[ids] = joint_pos[ids]
        fill_rows(self.ramp_velocity, ids, 0.0)
        fill_rows(self.ramp_ticks, ids, self._decimation + 1)
        joint_ids = setter_joint_ids(self, "_joint_ids", self.device)
        self._asset.set_joint_position_target_index(target=joint_pos[ids].contiguous(), joint_ids=joint_ids,
                                                    env_ids=asset_env_ids)
        zeros = torch.zeros_like(joint_pos[ids])
        self._asset.set_joint_velocity_target_index(target=zeros, joint_ids=joint_ids, env_ids=asset_env_ids)
        self._asset.set_joint_effort_target_index(target=zeros, joint_ids=joint_ids, env_ids=asset_env_ids)


@configclass
class FR3JointDeltaActionCfg(ActionTermCfg):
    """The seven FR3 joints' held-target velocity commands."""

    class_type: type[FR3JointDeltaAction] = FR3JointDeltaAction
    joint_names: tuple[str, ...] = FR3_JOINT_NAMES
    max_joint_speed_rad_s: tuple[float, ...] = FR3_ARM_MAX_JOINT_SPEED_RAD_S
    max_joint_acceleration_rad_s2: float = FR3_ARM_MAX_JOINT_ACCELERATION_RAD_S2
    joint_limit_margin_rad: float = FR3_ARM_JOINT_LIMIT_MARGIN_RAD
    windup_torque_nm: tuple[float, ...] = FR3_ARM_WINDUP_TORQUE_NM
    # The ramp's rate and velocity target stay within the FR3's position-dependent, directional velocity envelope
    # (libfranka 0.15.0) with the joint velocity limits as its caps.
    velocity_limit_rad_s: tuple[float, ...] = FR3_VELOCITY_LIMITS_RAD_S
    velocity_envelope_offset_rad_s: tuple[float, ...] = FR3_VELOCITY_ENVELOPE_OFFSET_RAD_S
    velocity_envelope_gain_rad_s2: tuple[float, ...] = FR3_VELOCITY_ENVELOPE_GAIN_RAD_S2
    velocity_envelope_upper_rad: tuple[float, ...] = FR3_VELOCITY_ENVELOPE_UPPER_RAD
    velocity_envelope_lower_rad: tuple[float, ...] = FR3_VELOCITY_ENVELOPE_LOWER_RAD
    velocity_envelope_tolerance_rad_s: float = FR3_VELOCITY_ENVELOPE_TOLERANCE_RAD_S


__all__ = [
    "FR3_ARM_JOINT_LIMIT_MARGIN_RAD",
    "FR3_ARM_MAX_JOINT_ACCELERATION_RAD_S2",
    "FR3_ARM_MAX_JOINT_SPEED_RAD_S",
    "FR3_ARM_WINDUP_TORQUE_NM",
    "FR3JointDeltaAction",
    "FR3JointDeltaActionCfg",
]


from manipulation.tasks.functional_grasping.core.control.actions import SharpaMITActionCfg  # noqa: E402
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import SensorModelActionCfg  # noqa: E402
from manipulation.tasks.functional_grasping.core.task_state.tracker import TaskStateCfg  # noqa: E402


@configclass
class ArmActionsCfg:
    """Ordered 7-D FR3 arm, 44-D hand and the zero-width task-state and sensor-model terms (51 latents; the sensor
    model last: it records each physics tick after the arm and hand terms sent their commands)."""

    arm: FR3JointDeltaActionCfg = FR3JointDeltaActionCfg(asset_name="robot")
    hand: SharpaMITActionCfg = SharpaMITActionCfg(asset_name="robot")
    task_state: TaskStateCfg = TaskStateCfg(asset_name="object")
    # The actor reads fr3_link8 (the lift command's end effector) with the delayed proprioception.
    sensors: SensorModelActionCfg = SensorModelActionCfg(asset_name="robot", end_effector_body_name=FR3_FLANGE_BODY_NAME,
                                                         arm_joints=len(FR3_JOINT_NAMES))


__all__ += ["ArmActionsCfg"]
