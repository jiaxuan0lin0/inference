from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import subtract_frame_transforms

from manipulation.controllers import (
    ArmDeltaPoseController,
    ArmDeltaPoseControllerCfg,
    SharpaMITController,
    SharpaMITControllerCfg,
)
from manipulation.controllers.sharpa_mit import clamp_effort
from manipulation.robots import (
    FLOATING_BASE_JOINT_NAMES,
    SHARPA_JOINT_NAMES,
    SHARPA_PALM_BODY_NAME,
)
from manipulation.sharpa_coupled_limits import CoupledSoftLimits
from manipulation.sharpa_joint_limits import sharpa_joint_limits_rad
from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows
from manipulation.tasks.functional_grasping.core.constants import POLICY_FREQUENCY_HZ
from manipulation.tasks.functional_grasping.core.control.command_filter import CommandFilterState
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    joint_effort_limits,
    select_joints,
    setter_joint_ids,
)
from manipulation.tasks.functional_grasping.core.mdp.random_open_hand import (
    VIRTUAL_ROTATION_LIMIT_RAD,
)
from manipulation.tasks.functional_grasping.core.rl.model.action_mapping import (
    clip_command,
    sqrt_normalize,
)
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import SensorModelActionCfg
from manipulation.tasks.functional_grasping.core.task_state.tracker import TaskStateCfg

"""Policy actions for the standalone six-axis floating Sharpa hand.

The policy supplies 50 Gaussian latent values. Translation and rotation each
use a joint three-dimensional square-root map; each hand joint target increment
and each hand feed-forward torque increment is its latent clipped to [-1, 1]
(``clip_command``, since 2026-12-11; the one-dimensional square-root map before).
The palm increments act in the robot-base frame about the palm
(``BaseDeltaPoseAction``).
"""


if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


logger = logging.getLogger(__name__)


SHARPA_GRASP_JOINT_VELOCITY_LIMITS_RAD_S: tuple[float, ...] = (
    1.50,
) * len(SHARPA_JOINT_NAMES)


def validate_base_control_step(controller_cfg: ArmDeltaPoseControllerCfg, step_dt: float) -> None:
    """The configured control step is the one the base controller scales its speed limits with and the checkpoint
    contract records (shared_contract.base_actuation_contract): it must be the environment's."""
    if not math.isclose(float(controller_cfg.control_dt), float(step_dt), rel_tol=1.0e-9, abs_tol=0.0):
        raise ValueError(f"The base controller's control_dt {controller_cfg.control_dt} s differs from the "
                         f"environment's control step {step_dt} s.")


class BaseDeltaPoseAction(ActionTerm):
    """Map six latent values into bounded Cartesian palm increments."""

    cfg: BaseDeltaPoseActionCfg
    _asset: Articulation

    def __init__(self, cfg: BaseDeltaPoseActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        self._joint_ids, self._joint_names = self._asset.find_joints(
            cfg.joint_names,
            preserve_order=True,
        )
        if tuple(self._joint_names) != tuple(cfg.joint_names):
            raise RuntimeError(
                "Floating-base joints did not resolve in canonical order. "
                f"Expected {tuple(cfg.joint_names)}, got {tuple(self._joint_names)}."
            )

        # Continuous wrist rotation: the URDF's +-pi on the three virtual rotation joints would stop a turn at the wrap
        # (any random start orientation then turns either way, mdp/random_start.py).
        rotation_ids = self._joint_ids[3:]
        rotation_limits = torch.tensor([-VIRTUAL_ROTATION_LIMIT_RAD, VIRTUAL_ROTATION_LIMIT_RAD], device=self.device)
        self._asset.write_joint_position_limit_to_sim_index(
            limits=rotation_limits.expand(self.num_envs, len(rotation_ids), 2).contiguous(),
            joint_ids=rotation_ids, warn_limit_violation=False)

        body_ids, body_names = self._asset.find_bodies(
            cfg.body_name,
            preserve_order=True,
        )
        if len(body_ids) != 1:
            raise RuntimeError(
                f"Expected exactly one controlled palm named {cfg.body_name!r}; "
                f"found {body_names}."
            )
        self._body_id = body_ids[0]

        # The official floating-hand asset is a fixed-root articulation. PhysX
        # therefore omits the root-body row from its articulation Jacobian.
        self._jacobian_body_id = self._body_id - 1
        if self._jacobian_body_id < 0:
            raise RuntimeError("The controlled palm unexpectedly resolved to the fixed root body.")
        self._jacobian_joint_ids = [
            joint_id + self._asset.num_base_dofs for joint_id in self._joint_ids
        ]
        # Dynamics tensors prepend native floating-root DoFs.  This asset has a
        # fixed root (zero prepended DoFs), but cache the general conversion once
        # so the 240 Hz path neither rebuilds an index tensor nor synchronizes CUDA.
        self._gravity_dynamics_joint_ids = torch.tensor(
            [
                joint_id + self._asset.num_base_dofs
                for joint_id in self._joint_ids
            ],
            dtype=torch.long,
            device=self.device,
        )

        validate_base_control_step(cfg.controller, env.step_dt)
        self._controller = ArmDeltaPoseController(
            cfg.controller,
            num_envs=self.num_envs,
            device=self.device,
        )
        self._raw_actions = torch.zeros_like(self._controller.raw_actions)
        self._command_ready = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self._cached_palm_jacobian = None
        # The sensor model (core/sensing/sensor_model.py, the last action term): bound at the first command.
        self._sensors = None

        logger.info(
            "Resolved floating-base joints %s [%s] and palm %s [%d].",
            self._joint_names,
            self._joint_ids,
            cfg.body_name,
            self._body_id,
        )

    @property
    def action_dim(self) -> int:
        return self._controller.action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        """Unmodified Gaussian latent input, before the bounded command map."""
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._controller.processed_actions

    @property
    def controller(self) -> ArmDeltaPoseController:
        return self._controller

    @property
    def command_ready(self) -> torch.Tensor:
        """Return which environments currently hold an initialized pose target."""

        return self._command_ready

    def _sensor_model(self):
        if self._sensors is None:
            from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model

            self._sensors = get_sensor_model(self._env)
        return self._sensors

    def process_actions(self, actions: torch.Tensor) -> None:
        palm_pos_b, palm_quat_b = self._compute_palm_pose_b()
        # The pose command and its readiness as the reset or restore left them: sent at an episode's start until its
        # first command arrives (the action delay, core/sensing/sensor_model.py).
        self._sensor_model().base_begin(self._controller.command_pos_b, self._controller.command_quat_b,
                                        self._command_ready)
        bounded_actions = torch.cat(
            (sqrt_normalize(actions[:, :3]), sqrt_normalize(actions[:, 3:])), dim=-1
        )
        self._controller.set_bounded_command(bounded_actions, palm_pos_b, palm_quat_b)
        self._raw_actions.copy_(actions)
        self._command_ready[:] = True

    def apply_actions(self) -> None:
        base_joint_pos = select_joints(self._asset.data.joint_pos.torch, self, "_joint_ids")
        palm_pos_b, palm_quat_b = self._compute_palm_pose_b()
        sensors = self._sensor_model()
        command_ready = self._command_ready
        command_pos_b = command_quat_b = None
        if sensors.delays_commands:
            # The command sent base_action_delay ticks ago reaches the base this tick (a missed step resends the last).
            command_pos_b, command_quat_b, command_ready = sensors.base_command(
                self._controller.command_pos_b, self._controller.command_quat_b, self._command_ready)
        computed_target = self._controller.compute(
            palm_pos_b,
            palm_quat_b,
            self._compute_palm_jacobian_b(),
            base_joint_pos,
            joint_pos_limits=select_joints(self._asset.data.soft_joint_pos_limits.torch, self, "_joint_ids"),
            command_pos_b=command_pos_b,
            command_quat_b=command_quat_b,
        )
        target = torch.where(
            command_ready.unsqueeze(-1),
            computed_target,
            base_joint_pos,
        )
        self._asset.set_joint_position_target_index(
            target=target,
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
        )
        # Model-based g(q) feed-forward on all six virtual-base joints.
        effort_target = (
            self._asset.data.gravity_compensation_forces.torch.index_select(
                1,
                self._gravity_dynamics_joint_ids,
            )
        )
        self._asset.set_joint_effort_target_index(
            target=effort_target,
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
        )

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        self.invalidate_palm_jacobian_cache()
        ids = slice(None) if env_ids is None else env_ids
        asset_env_ids = None if isinstance(ids, slice) else ids
        self._controller.reset(ids)
        fill_rows(self._raw_actions, ids, 0.0)
        fill_rows(self._command_ready, ids, False)
        base_joint_pos = select_joints(self._asset.data.joint_pos.torch, self, "_joint_ids")
        self._asset.set_joint_position_target_index(
            target=base_joint_pos[ids],
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
            env_ids=asset_env_ids,
        )
        self._asset.set_joint_velocity_target_index(
            target=torch.zeros_like(base_joint_pos[ids]),
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
            env_ids=asset_env_ids,
        )
        self._asset.set_joint_effort_target_index(
            target=torch.zeros_like(base_joint_pos[ids]),
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
            env_ids=asset_env_ids,
        )

    def _compute_palm_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        root_pose_w = self._asset.data.root_pose_w.torch
        palm_pose_w = self._asset.data.body_pose_w.torch[:, self._body_id]
        return subtract_frame_transforms(
            root_pose_w[:, :3],
            root_pose_w[:, 3:7],
            palm_pose_w[:, :3],
            palm_pose_w[:, 3:7],
        )

    def _compute_palm_jacobian_b(self) -> torch.Tensor:
        """The selected palm Jacobian in the robot-base frame, computed on GPU with the link-local COM cached until
        reset (``invalidate_palm_jacobian_cache`` after changing COM parameters within an episode); dynamic Jacobians
        and body orientations are read every physics step."""
        if self._cached_palm_jacobian is None:
            from manipulation.controllers.palm_jacobian import CachedPalmJacobian

            self._cached_palm_jacobian = CachedPalmJacobian(
                self.num_envs, self._body_id, self._jacobian_body_id,
                self._jacobian_joint_ids, self.device,
            )
        return self._cached_palm_jacobian.compute(self._asset.data)

    def invalidate_palm_jacobian_cache(self) -> None:
        """Call after changing COM parameters outside an environment reset."""
        cached = self._cached_palm_jacobian
        if cached is not None:
            cached.invalidate()


class SharpaMITAction(ActionTerm):
    """Map 44 latent values into bounded Sharpa commands: 22 joint-target increments, then 22 increments of the
    feed-forward torque held for the control step, each the latent clipped to [-1, 1] (``clip_command``).

    Once per control step and hand joint (:meth:`process_actions`): each bounded request passes the command filter
    (core/control/command_filter.py; its own state per channel, ``command_filter.position`` / ``.feedforward``), then the
    joint target q* moves by the executed position increment and is clamped to the command range C (discard c), and the
    held feed-forward F moves by the executed feed-forward increment and is clamped to +-E (discard d). The clamped F is
    the held feed-forward every consumer reads (split state, observation, meters, snapshots)."""

    cfg: SharpaMITActionCfg
    _asset: Articulation

    def __init__(self, cfg: SharpaMITActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        self._joint_ids, self._joint_names = self._asset.find_joints(
            cfg.joint_names,
            preserve_order=True,
        )
        if tuple(self._joint_names) != tuple(cfg.joint_names):
            raise RuntimeError(
                "Sharpa joints did not resolve in canonical order. "
                f"Expected {tuple(cfg.joint_names)}, got {tuple(self._joint_names)}."
            )
        if len(cfg.joint_velocity_limits_rad_s) != len(self._joint_ids):
            raise ValueError(
                "joint_velocity_limits_rad_s must contain one value per Sharpa joint."
            )

        controller_cfg = cfg.controller.replace(
            action_scale_rad=tuple(
                velocity_rad_s * env.step_dt
                for velocity_rad_s in cfg.joint_velocity_limits_rad_s
            )
        )
        self._controller = SharpaMITController(
            controller_cfg,
            num_envs=self.num_envs,
            num_joints=len(self._joint_ids),
            device=self.device,
        )
        # Joint-target and feed-forward latents.
        self._raw_actions = torch.zeros(self.num_envs, 2 * self._controller.num_joints, device=self.device)
        # Project hard limits drive PhysX; distinct soft limits drive commands and soft-limit readers.
        # Pinky CMC has a 15-degree command bound inside the 25-degree physical bound.
        # Every stage records both complete limit tables in its checkpoint contract.
        self._command_joint_limits = self._apply_mechanical_stops()
        # Opt-in (cfg.coupled_side_soft_limits): the side (AA) joints' soft range becomes the firmware's coupled range
        # at the measured FE partner (manipulation/sharpa_coupled_limits.py); None keeps the scalar soft range. A
        # constant object, the _fixed prefix keeps it out of replay snapshots.
        # The controller projects the held target into the current bounds before every increment, so a coupled range
        # that moves with the measured FE between control steps needs nothing extra (anti-windup).
        self._fixed_coupled_limits = (CoupledSoftLimits(tuple(self._joint_names), self._command_joint_limits[0])
                                      if cfg.coupled_side_soft_limits else None)
        # Effort limit [N m] of every hand joint, (N, 22): the scale of the feed-forward command observation and the
        # bound of the held feed-forward torque. A constant: the _fixed prefix keeps it out of replay snapshots.
        effort = select_joints(joint_effort_limits(self._asset, explicit_only=True), self, "_joint_ids")
        if not bool(torch.isfinite(effort).all()) or bool((effort <= 0.0).any()):
            raise ValueError("Hand feed-forward torques need an explicit actuator with a positive effort "
                             "limit for every Sharpa joint.")
        self._fixed_feedforward_scale = effort
        # The Contact and Grasp over-limit penalty (mdp/hand_over_limit.py) reads the part of each position request the
        # command-range clamp discards.
        self._controller.record_discarded_requests()
        # The torque step of one full bounded feed-forward increment, Kp_j s_j [N m], (N, 22): one full feed-forward
        # increment moves the held torque as much as one full joint-target increment moves the PD torque at a fixed
        # state. A constant (_fixed prefix).
        actuator, columns = self._explicit_hand_actuator("The incremental feed-forward torque")
        stiffness = actuator.stiffness[:, columns]
        if not bool(torch.isfinite(stiffness).all()) or bool((stiffness <= 0.0).any()):
            raise ValueError("The incremental feed-forward torque needs a positive finite stiffness for every "
                             "Sharpa joint.")
        # The nominal gains (captured before the startup events): a plant gain randomization (core/scene/pd_gains.py)
        # changes the actuator's, never the controller's (the real controller steps its feed-forward with its own gains).
        self._fixed_feedforward_increment = stiffness * self._controller.action_scale_rad
        # The part of this step's feed-forward request beyond the effort bound, in full feed-forward increments (N, 22):
        # charged by the over-limit cost like the position request the command-range clamp discards. A plain record,
        # so replay snapshots never bind it; every executed control step overwrites it, a reset clears it.
        self._feedforward_discard = SimpleNamespace(value=torch.zeros(self.num_envs, self._controller.num_joints,
                                                                     device=self.device))
        # A reset's joint-target command other than the measured joints (set_reset_command; the place search's
        # calibrated preload): consumed by the next reset of those environments.
        self._reset_command = torch.zeros(self.num_envs, self._controller.num_joints, device=self.device)
        self._reset_command_pending = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reset_feedforward = torch.zeros_like(self._reset_command)
        # The command filter's state (core/control/command_filter.py): the previous executed bounded request of the joint
        # target (position) and of the feed-forward channel, (N, 22) each, at rest after a reset; outside the network
        # (the smoothing SimToolReal / Dex-X / DeXtreme apply at their command interfaces; kl_b3 study 2026-11-23), and
        # the hand mean high-pass scores the executed request through the same filter.
        self.command_filter = CommandFilterState(self.num_envs, self.device, env.cfg.command_ema_weight,
                                                 position=self._controller.num_joints,
                                                 feedforward=self._controller.num_joints)
        # The sensor model (core/sensing/sensor_model.py, the last action term): bound at the first command.
        self._sensors = None

    def _sensor_model(self):
        if self._sensors is None:
            from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model

            self._sensors = get_sensor_model(self._env)
        return self._sensors

    def _explicit_hand_actuator(self, purpose: str) -> tuple:
        """The one explicit IdealPDActuator group driving every Sharpa joint and its columns in canonical order."""
        names = list(self._joint_names)
        groups = [group for group in self._asset.actuators.values() if set(names) <= set(group.joint_names)]
        if len(groups) != 1 or groups[0].is_implicit_model or type(groups[0]).__name__ != "IdealPDActuator":
            raise ValueError(f"{purpose} needs one explicit IdealPDActuator group driving every Sharpa joint: its "
                             "PD law and effort clip define the summed motor command.")
        actuator = groups[0]
        return actuator, torch.tensor([list(actuator.joint_names).index(name) for name in names], device=self.device)

    @property
    def feedforward_increment(self) -> torch.Tensor:
        """Torque step of one full feed-forward increment, Kp s [N m], (N, 22)."""
        return self._fixed_feedforward_increment

    @property
    def feedforward_bound(self) -> torch.Tensor:
        """Bound E [N m] of the held feed-forward torque (the explicit actuator's effort limit), (N, 22)."""
        return self._fixed_feedforward_scale

    def split_state(self, joint_pos: torch.Tensor | None = None) -> torch.Tensor:
        """Per hand joint, (N, 8, 22); the first five in full increments (1 = one full command increment: the angle s,
        the torque Kp s): the PD offset ``p = (q* - Pi_C q) / s``, the held feed-forward ``f = tau_ff / (Kp s)``, the PD
        offsets that keep the target at its command bounds ``p_lo = (lo - Pi_C q) / s <= 0 <= p_hi``, and the
        feed-forward bound ``f_max = E / (Kp s)``; then the command filter's states ``z_q`` and ``z_f`` (the previous
        executed joint-target and feed-forward requests) and the joint reading ``Pi_C q`` [rad]. The motor sees the
        static drive ``p + f`` only. Commands and measured joints only: real-readable.
        ``joint_pos``: the hand joints (N, 22) as the reader measures them (the actor's delayed reading,
        core/sensing/sensor_model.py); the simulated joints by default."""
        if joint_pos is None:
            joint_pos = select_joints(self._asset.data.joint_pos.torch, self, "_joint_ids")
        limits = self.command_joint_limits
        lower, upper = limits[..., 0], limits[..., 1]
        nearest = torch.minimum(torch.maximum(joint_pos, lower), upper)
        scale = self._controller.action_scale_rad
        increment = self._fixed_feedforward_increment
        return torch.stack((
            (self._controller.joint_pos_target - nearest) / scale,
            self._controller.feedforward_effort / increment,
            (lower - nearest) / scale,
            (upper - nearest) / scale,
            self._fixed_feedforward_scale / increment,
            self.command_filter.position,
            self.command_filter.feedforward,
            nearest,
        ), dim=1)

    def _apply_mechanical_stops(self) -> torch.Tensor:
        """Apply project hard stops and retain separate soft bounds for commands and costs."""
        current = select_joints(self._asset.data.joint_pos_limits.torch, self, "_joint_ids")
        names = tuple(self._joint_names)
        working = current.new_tensor(sharpa_joint_limits_rad(names, kind="soft"))
        mechanical = current.new_tensor(sharpa_joint_limits_rad(names, kind="hard"))
        working = working.unsqueeze(0).expand(current.shape[0], -1, -1).clone()
        self._asset.write_joint_position_limit_to_sim_index(
            limits=mechanical.unsqueeze(0).expand(working.shape[0], -1, -1).contiguous(),
            joint_ids=self._joint_ids, warn_limit_violation=False)
        # Isaac Lab recalculates soft limits from one factor during the hard-limit write.
        # Restore the actual per-joint margins after that update.
        self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids] = working
        return working

    @property
    def command_joint_limits(self) -> torch.Tensor:
        """Scalar bounds of the hand joint commands [rad], (N, 22, 2): the working range under the mechanical stops.
        With the coupled side soft limits the side joints' commands are further bounded by their coupled range
        (:meth:`command_joint_limits_at`)."""
        return self._command_joint_limits

    @property
    def coupled_side_soft_limits(self) -> bool:
        """Whether the side joints' soft range is the firmware coupled range (``cfg.coupled_side_soft_limits``)."""
        return self._fixed_coupled_limits is not None

    def command_joint_limits_at(self, joint_pos: torch.Tensor) -> torch.Tensor:
        """Soft (command) bounds of the hand joints at these joint positions of every environment [rad], (N, 22, 2):
        :attr:`command_joint_limits`, with each side joint's firmware coupled range at its FE partner when the coupled
        side soft limits are on."""
        if self._fixed_coupled_limits is None:
            return self._command_joint_limits
        return self._fixed_coupled_limits.limits(joint_pos)

    @property
    def action_dim(self) -> int:
        return 2 * self._controller.action_dim

    @property
    def feedforward_torque(self) -> torch.Tensor:
        """Feed-forward torque [N m] held for the current control step, (N, 22)."""
        return self._controller.feedforward_effort

    @property
    def feedforward_command(self) -> torch.Tensor:
        """Held feed-forward command, (N, 22): the held torque over the effort limit, in [-1, 1] (the accumulator is
        bounded by the effort limit). The commanded feed-forward, not the delivered torque (the PD and feed-forward
        sum is clipped together)."""
        return self._controller.feedforward_effort / self._fixed_feedforward_scale

    @property
    def feedforward_discard_increments(self) -> torch.Tensor:
        """Part of this step's feed-forward request beyond the effort bound, in full feed-forward increments, (N, 22):
        zero for a joint whose held torque plus increment stays within +-E, below one increment otherwise."""
        return self._feedforward_discard.value

    @property
    def discarded_request_increments(self) -> torch.Tensor:
        """Part of this step's position request beyond the command range, in full command increments, (N, 22).

        The request is the executed action's increment added to the controller's reference; zero for a joint
        that stays inside its range or rests on its bound without a further push outward.
        """
        discarded = self._controller.discarded_request
        if discarded is None:
            raise RuntimeError("The discarded hand request is recorded in the Contact and Grasp stages only.")
        return discarded / self._controller.action_scale_rad

    @property
    def raw_actions(self) -> torch.Tensor:
        """Unmodified Gaussian latent input, before the bounded command map."""
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._controller.processed_actions

    @property
    def controller(self) -> SharpaMITController:
        return self._controller

    def process_actions(self, actions: torch.Tensor) -> None:
        hand_joint_pos = select_joints(self._asset.data.joint_pos.torch, self, "_joint_ids")
        # The soft range at the measured joints: the controller clamps the accumulated target to it and records the
        # discarded request (over-limit cost); its safe limits (feed-forward fight meter) follow it.
        command_limits = self.command_joint_limits_at(hand_joint_pos)
        joints = self._controller.num_joints
        # The command filter (core/control/command_filter.py) on each channel's bounded request, its own state per channel:
        # executed = lerp(previous executed, request, w), in place. The accumulators below integrate the executed
        # requests; their clamps and discards act on them as on the raw requests before (w = 1: the raw requests).
        command_filter = self.command_filter
        executed_position = command_filter.position.lerp_(clip_command(actions[:, :joints]), command_filter.weight)
        executed_feedforward = command_filter.feedforward.lerp_(clip_command(actions[:, joints:]),
                                                                command_filter.weight)
        # Once per control step, the held torque moves by Kp s u_f (the executed feed-forward request) and is kept within
        # the effort limit +-E (anti-windup, user 11-05: the accumulator must not wind up beyond what the actuator can
        # deliver at q* ~ q); the request beyond the bound is discarded and recorded in increments (the over-limit
        # meter; the PPO bounds loss prices it). Formed out of place before the new joint target clears the held torque.
        increment = self._fixed_feedforward_increment
        requested = self._controller.feedforward_effort + increment * executed_feedforward
        feedforward, excess = clamp_effort(requested, self._fixed_feedforward_scale)
        self._feedforward_discard.value.copy_(excess / increment)
        # The joint targets and the feed-forward as the reset or restore left them: sent at an episode's start until its
        # first command arrives (the action delay, core/sensing/sensor_model.py).
        self._sensor_model().hand_begin(self._controller.joint_pos_target, self._controller.feedforward_effort)
        self._controller.set_bounded_command(executed_position, hand_joint_pos, command_limits)
        self._controller.set_feedforward_effort(feedforward)
        self._raw_actions.copy_(actions)

    def apply_actions(self) -> None:
        joint_pos_target, joint_vel_target, feedforward_effort = self._controller.compute()
        # The command sent hand_action_delay ticks ago reaches the actuators this tick (a held joint or a missed step
        # resends the last sent (q*, tau_ff); the target velocity is always zero).
        joint_pos_target, feedforward_effort = self._sensor_model().hand_command(joint_pos_target, feedforward_effort)
        if self._fixed_coupled_limits is not None:
            # Like the firmware's limitCommand, every physics step clamps the sent side-joint targets to the coupled
            # range at the joints measured then; the held target is not changed.
            hand_joint_pos = select_joints(self._asset.data.joint_pos.torch, self, "_joint_ids")
            joint_pos_target = self._fixed_coupled_limits.clamp_sides(joint_pos_target, hand_joint_pos)
        self._asset.set_joint_position_target_index(
            target=joint_pos_target,
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
        )
        self._asset.set_joint_velocity_target_index(
            target=joint_vel_target,
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
        )
        self._asset.set_joint_effort_target_index(
            target=feedforward_effort,
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
        )

    def set_reset_command(self, env_ids: torch.Tensor, command: torch.Tensor,
                          feedforward: torch.Tensor | None = None) -> None:
        """Command these joint targets [rad] (n, 22) - and, given, this held feed-forward torque [N m] (n, 22), else zero -
        instead of the measured joints at the environments' next reset (the reset event calls this before the action
        manager resets; the place search's preload, mdp/contact_place.py). The command must lie within the command
        range (with the coupled side soft limits, the range it defines itself: the side joints' coupled range at the
        commanded FE partners)."""
        if command.shape != (len(env_ids), self._controller.num_joints) or not bool(torch.isfinite(command).all()):
            raise ValueError("A reset command needs one finite target per Sharpa joint and environment.")
        if feedforward is not None and (feedforward.shape != command.shape
                                        or not bool(torch.isfinite(feedforward).all())):
            raise ValueError("A reset feed-forward torque needs one finite value per Sharpa joint and environment.")
        if feedforward is not None:
            self.validate_feedforward(env_ids, feedforward, what="A reset feed-forward torque")
        limits = (self.command_joint_limits[env_ids] if self._fixed_coupled_limits is None
                  else self._fixed_coupled_limits.limits(command.to(self._command_joint_limits.dtype)))
        if bool(((command < limits[..., 0] - 1.0e-6) | (command > limits[..., 1] + 1.0e-6)).any()):
            raise ValueError("A reset command must lie within the hand's command range.")
        self._reset_command[env_ids] = command.to(self._reset_command.dtype)
        self._reset_feedforward[env_ids] = 0.0 if feedforward is None else feedforward.to(self._reset_feedforward.dtype)
        self._reset_command_pending[env_ids] = True

    def validate_feedforward(self, env_ids, feedforward: torch.Tensor, *, what: str) -> None:
        """Raise unless a held feed-forward torque [N m] (n, 22) for these environments lies within the effort bound
        +-E (a reset preload or a restored continuation state; never clipped silently)."""
        bound = self._fixed_feedforward_scale[env_ids].to(feedforward.device, feedforward.dtype)
        require(~(feedforward.abs() > bound * (1.0 + 1.0e-6) + 1.0e-6), ValueError,
                f"{what} exceeds the hand's feed-forward bound (the effort limit E); held feed-forward torques are "
                "bounded by E since 2026-11-05 - regenerate states recorded before.")

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        asset_env_ids = None if isinstance(ids, slice) else ids
        hand_joint_pos = select_joints(self._asset.data.joint_pos.torch, self, "_joint_ids")
        # A pending reset command (set_reset_command) replaces the measured joints as the held target and sets the held
        # feed-forward torque.
        pending = self._reset_command_pending.unsqueeze(-1)
        hand_joint_pos = torch.where(pending, self._reset_command.to(hand_joint_pos.dtype), hand_joint_pos)
        self._controller.reset(hand_joint_pos, ids)
        reset = torch.zeros_like(self._reset_command_pending)
        fill_rows(reset, ids, True)
        self._controller.set_feedforward_effort(torch.where(
            pending & reset.unsqueeze(-1), self._reset_feedforward.to(self._controller.feedforward_effort.dtype),
            self._controller.feedforward_effort))
        fill_rows(self._reset_command_pending, ids, False)
        fill_rows(self._raw_actions, ids, 0.0)
        fill_rows(self._feedforward_discard.value, ids, 0.0)
        # Every episode starts with the command filter at rest (a continuation restore then installs its frame's state
        # where its pool stores it, core/control/command_filter.py).
        self.command_filter.reset(ids)
        self._asset.set_joint_position_target_index(
            target=hand_joint_pos[ids],
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
            env_ids=asset_env_ids,
        )
        self._asset.set_joint_velocity_target_index(
            target=torch.zeros_like(hand_joint_pos[ids]),
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
            env_ids=asset_env_ids,
        )
        self._asset.set_joint_effort_target_index(
            target=self._controller.feedforward_effort[ids].to(hand_joint_pos.dtype),
            joint_ids=setter_joint_ids(self, "_joint_ids", self._asset.data.joint_pos.torch.device),
            env_ids=asset_env_ids,
        )


@configclass
class BaseDeltaPoseActionCfg(ActionTermCfg):
    """Configuration for the official six-joint virtual floating base."""

    class_type: type[BaseDeltaPoseAction] = BaseDeltaPoseAction
    joint_names: tuple[str, ...] = FLOATING_BASE_JOINT_NAMES
    body_name: str = SHARPA_PALM_BODY_NAME
    controller: ArmDeltaPoseControllerCfg = ArmDeltaPoseControllerCfg(
        ik_params={"lambda_val": 0.05},
        # 0.4 m/s and 1.2 rad/s at any control rate (the step limit is the speed times the control step): a random
        # start's turn of up to 180 deg takes ~2.5 s (0.6 rad/s: ~5 s).
        translational_limit_fraction=0.20,
        rotational_limit_fraction=0.60,
        max_translational_velocity_m_s=2.0,
        max_rotational_velocity_rad_s=2.0,
        control_dt=1.0 / POLICY_FREQUENCY_HZ,
    )


@configclass
class SharpaMITActionCfg(ActionTermCfg):
    """Configuration for the twenty-two Sharpa hand joints."""

    class_type: type[SharpaMITAction] = SharpaMITAction
    joint_names: tuple[str, ...] = SHARPA_JOINT_NAMES
    controller: SharpaMITControllerCfg = SharpaMITControllerCfg()
    coupled_side_soft_limits: bool = False
    """Use the firmware's coupled AA-vs-FE tables (manipulation/sharpa_coupled_limits.py) as the side joints' soft
    (command) range: the control-step target clamp at the measured joints (over-limit cost and feed-forward fight meter
    follow it, the held target is projected into the moving range), every physics step's sent side targets, the reset
    command check and the PoseSearch range legality; checkpoints record the coupled profile. Off: the scalar soft range
    (user 11-05: train without the coupling and check deployability by replaying under the emulated firmware clamp)."""
    joint_velocity_limits_rad_s: tuple[float, ...] = (
        SHARPA_GRASP_JOINT_VELOCITY_LIMITS_RAD_S
    )


@configclass
class ActionsCfg:
    """Ordered 6-D base, 22-D hand, and the zero-width task-state and sensor-model configuration (the sensor model last:
    it records each physics tick after the base and hand terms sent their commands)."""

    base: BaseDeltaPoseActionCfg = BaseDeltaPoseActionCfg(
        asset_name="robot"
    )
    hand: SharpaMITActionCfg = SharpaMITActionCfg(asset_name="robot")
    task_state: TaskStateCfg = TaskStateCfg(
        asset_name="object"
    )
    sensors: SensorModelActionCfg = SensorModelActionCfg(asset_name="robot")


__all__ = ['SHARPA_GRASP_JOINT_VELOCITY_LIMITS_RAD_S', 'ActionsCfg', 'BaseDeltaPoseAction', 'BaseDeltaPoseActionCfg', 'SharpaMITAction', 'SharpaMITActionCfg', 'TaskStateCfg', 'validate_base_control_step']

