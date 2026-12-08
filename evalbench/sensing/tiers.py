"""Perception tiers: what a method reads of the robot and the object, from the simulator-agnostic state stream.

Every tier implements ``PerceptionTier``: ``reset(lanes, draws, start)`` at an episode start (before its first physics
tick, ``start`` the written start state), ``tick(state)`` after every physics tick, ``observe()`` at a control step ->
``Sensed`` (the delayed joints and palm, the delivered object pose, its age and validity).

* ``gt`` - the live state: no delay, no noise, the object pose every tick (FINAL_PLAN section 4: the upper bound; the
  lift command's T source is the condition's LiftCommandSource);
* ``gt_noise`` - the checkpoint's training sensor model exactly: the repository's SensorModelAction (its record / read
  kernels, the per-episode draws' kernel, the estimator's per-exposure draws keyed by the episode) with the contract's
  distributions - proprioception delay, the hand joint reading noise, the 30 Hz object frames with per-episode bias and
  fit residual, 7 mm per-axis Gaussian / an angle uniform in +-3.54 deg about an isotropic axis of jitter, 2.5 %
  dropout, each exposure delivered after its own delay B + U1 - U2 (the episode's base delay B in U{0..36}, U1, U2
  uniform on {0..4} from the exposure's own key, B where the sum leaves the range) with the newest exposure delivered;
  no tracking loss (schema 138: the training's AdjustOnTable runs without it);
* ``gt_noise_outages`` - a stress test, never a formal condition: ``gt_noise`` with the shared kernels' family-A
  tracking loss (gaps, re-locks, registrations) at the gap onset rate training used until schema 138
  (sensor_model.TRAINING_OBJECT_OUTAGE_RATE_PER_S, U(0, 0.2) / s per episode; the gap parameters are the contract's);
* ``fp_oracle_mask`` (sensing/fp_tier.py): ``gt_noise`` with the object pose from simulated L515s, FoundationPose (the
  renderer's object mask at registration) and the deployed robot's pose fusion; the strict tier (SAM 3 segmentation)
  would implement the same interface.

The sensor model is an IsaacLab action term; ``TierSensorModel`` runs it on a minimal stand-in (the robot's joints, the
palm and fr3_link8 link poses and velocities, the object's root pose) with its Warp kernels launched by ``wp.launch``
off CUDA (core/kernels/launch.CachedLaunch is CUDA-only; stages/adjustontable/reference_guidance.KernelLaunch is the
repository's CPU form). Its per-episode random draws are replaced by the episode's ``SensingDraw`` (sensing/draws.py):
the integer delays (the object pose's base delay B) and the frame clock directly, the bias parts / rate / estimator key
by the repository's ``_episode_begin`` kernel launched for that episode alone with its ``estimator_seed`` - so a lane's
draws, the per-exposure delay jitter keyed by the estimator key included, depend on its episode specification only.
The per-observation hand-joint reading noise is keyed by the tier's seed and the tick (the repository's per-tick keys;
fixed per batch). The command events are the robot side's (draws.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from manipulation.robots import SHARPA_JOINT_NAMES, SHARPA_PALM_BODY_NAME
from manipulation.robots.fr3_sharpa_geometry import FR3_FLANGE_BODY_NAME
from manipulation.tasks.functional_grasping.core.kernels import launch as launch_module
from manipulation.tasks.functional_grasping.core.sensing import sensor_kernels
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import (
    TRAINING_OBJECT_OUTAGE_RATE_PER_S,
    SensorModelAction,
    SensorModelActionCfg,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.reference_guidance import KernelLaunch

from evalbench.judge.shim import ShimArticulation, ShimRigidObject, TickState

from .draws import SensingDraw

TIERS = ("gt", "gt_noise", "gt_noise_outages")


@dataclass
class Sensed:
    """What a method reads at a control step (every lane): ``joint_pos`` / ``joint_vel`` (N, 29) canonical,
    ``palm_pose`` (N, 7) / ``palm_vel`` (N, 6) and ``end_effector_pose`` (N, 7) world (the delayed proprioception),
    ``object_pose`` (N, 7) the delivered object root-origin pose, ``object_age`` (N, 1) [s], ``object_valid`` (N,)."""

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    palm_pose: torch.Tensor
    palm_vel: torch.Tensor
    end_effector_pose: torch.Tensor
    object_pose: torch.Tensor
    object_age: torch.Tensor
    object_valid: torch.Tensor


class PerceptionTier:
    """The interface every tier implements (module docstring)."""

    name: str

    def reset(self, lanes, draws: list[SensingDraw], start: TickState) -> None:
        raise NotImplementedError

    def tick(self, state: TickState) -> None:
        raise NotImplementedError

    def observe(self) -> Sensed:
        raise NotImplementedError

    def episode_notes(self, lane: int) -> dict:
        """What the tier records of ``lane``'s episode as it ends (EpisodeResult.compute.notes["perception"]; empty:
        nothing)."""
        return {}


class _Scene(dict):
    """The stand-in scene: ``scene[name]`` and the environment origins (zero: the judge's world is the environment)."""


class _Env:
    """The sensor model's stand-in environment: the robot and object views, the step lengths, the hand term's joints."""

    _physics_handles_decimation = False

    def __init__(self, layout, num_envs: int, device, decimation: int, physics_dt: float) -> None:
        self.num_envs, self.device, self.physics_dt = int(num_envs), str(device), float(physics_dt)
        self.cfg = SimpleNamespace(decimation=int(decimation))
        # The articulation's joint order (the per-joint reading noise is drawn in it, as in training).
        names = list(layout.articulation_joint_names or layout.joint_names)
        robot = ShimArticulation(layout, num_envs, device, joint_names=names)
        self.scene = _Scene(robot=robot, object=ShimRigidObject(num_envs, device))
        self.scene.env_origins = torch.zeros(num_envs, 3, device=device)
        hand_ids, _ = robot.find_joints(list(SHARPA_JOINT_NAMES), preserve_order=True)
        hand = SimpleNamespace(controller=SimpleNamespace(num_joints=22), _joint_ids=list(hand_ids))
        self.action_manager = SimpleNamespace(get_term=lambda name: hand)
        canonical = list(layout.joint_names)
        # to_articulation[k]: the canonical column of articulation joint k; to_canonical the inverse.
        self.to_articulation = torch.tensor([canonical.index(n) for n in names], dtype=torch.long, device=device)
        self.to_canonical = torch.tensor([names.index(n) for n in canonical], dtype=torch.long, device=device)


class TierSensorModel(SensorModelAction):
    """SensorModelAction on the stand-in environment, its kernels launched off CUDA (module docstring)."""

    def _ensure(self):
        if self._buffers is not None or torch.device(self.device).type == "cuda":
            return super()._ensure()
        original = launch_module.CachedLaunch
        launch_module.CachedLaunch = KernelLaunch
        try:
            return super()._ensure()
        finally:
            launch_module.CachedLaunch = original


class SensorModelTier(PerceptionTier):
    """A tier backed by the repository's sensor model (``gt``: every model part off; ``gt_noise``: the checkpoint's;
    ``gt_noise_outages``: the checkpoint's with the tracking loss at its pre-138 training rate)."""

    def __init__(self, name: str, env_cfg, layout, num_lanes: int, device="cpu", seed: int = 0) -> None:
        if name not in TIERS:
            raise ValueError(f"A sensor-model tier is one of {TIERS}, got {name!r}.")
        self.name = name
        self.device = torch.device(device)
        self.env = _Env(layout, num_lanes, device, int(env_cfg.decimation), float(env_cfg.sim.dt))
        trained = env_cfg.actions.sensors
        if name == "gt":
            cfg = SensorModelActionCfg(asset_name="robot", end_effector_body_name=trained.end_effector_body_name,
                                       arm_joints=trained.arm_joints)
        elif name == "gt_noise":
            cfg = trained.replace()
        else:
            cfg = trained.replace(object_outage_rate_per_s=TRAINING_OBJECT_OUTAGE_RATE_PER_S)
        self.cfg = cfg
        self.model = TierSensorModel(cfg, self.env)
        self.model._seed = int(seed) % (2 ** 31 - 1)
        self._palm = layout.body_index(SHARPA_PALM_BODY_NAME)
        self._end_effector = layout.body_index(FR3_FLANGE_BODY_NAME)
        self.layout = layout

    def _write(self, state: TickState, rows=None) -> None:
        robot, obj = self.env.scene["robot"].data, self.env.scene["object"].data
        rows = slice(None) if rows is None else rows
        robot.joint_pos.torch[rows] = state.joint_pos[:, self.env.to_articulation].to(robot.joint_pos.torch)
        robot.joint_vel.torch[rows] = state.joint_vel[:, self.env.to_articulation].to(robot.joint_vel.torch)
        robot.body_link_pose_w.torch[rows] = state.body_pose.to(robot.body_link_pose_w.torch)
        robot.body_link_vel_w.torch[rows] = state.body_vel.to(robot.body_link_vel_w.torch)
        obj.root_link_pose_w.torch[rows] = state.object_pose.to(obj.root_link_pose_w.torch)

    def reset(self, lanes, draws: list[SensingDraw], start: TickState) -> None:
        """The episodes' start on ``lanes``: the model's reset (its event state, buffers from this tick), then the
        episodes' own draws (module docstring)."""
        ids = torch.as_tensor(lanes, dtype=torch.long, device=self.device)
        self._write(start, ids)
        model = self.model
        model.reset(ids)
        if self.name == "gt":
            return
        i32 = lambda values: torch.tensor(values, dtype=torch.int32, device=self.device)  # noqa: E731
        model.set_episode_draws(ids, hand_action_delay=i32([d.hand_action_delay_ticks for d in draws]),
                                arm_action_delay=i32([d.arm_action_delay_ticks for d in draws]),
                                proprioception_delay=i32([d.proprioception_delay_ticks for d in draws]),
                                object_pose_delay=i32([d.object_pose_delay_ticks for d in draws]),
                                frame_period=i32([d.object_frame_period_ticks for d in draws]),
                                frame_phase=i32([d.object_frame_phase_ticks for d in draws]))
        cfg = self.cfg
        names = ("start", "episode_seed", "fixed_bias", "fit_residual", "bias", "bias_rotation_vector", "outage_rate",
                 "tracking_state", "gap_frames_left", "gap_frames_missed", "registration_requested", "relock_count",
                 "fit_ticks", "fit_end", "outage_active", "command_miss", "hold_mask", "hold_left")
        # The object frames in flight ((slots, N, 9): the environment is the second axis).
        arrivals = model._buffers["object_arrivals"]
        launch = KernelLaunch(sensor_kernels._episode_begin, self.device)
        for row, draw in zip(ids.tolist(), draws, strict=True):
            # The repository's episode-start kernel for this episode alone (one row, its own seed).
            single = {name: getattr(model, name)[row:row + 1].clone() for name in names}
            frames = arrivals[:, row:row + 1].clone(memory_format=torch.contiguous_format)
            launch(1, (torch.zeros(1, dtype=torch.int64, device=self.device), int(draw.estimator_seed),
                       int(model.count), float(cfg.object_fixed_bias_position_radius_m),
                       float(cfg.object_fixed_bias_rotation_max_rad), float(cfg.object_fit_residual_position_radius_m),
                       float(cfg.object_fit_residual_rotation_max_rad),
                       *(float(v) for v in cfg.object_outage_rate_per_s), *(single[name] for name in names), frames))
            for name in names:
                getattr(model, name)[row:row + 1] = single[name]
            arrivals[:, row:row + 1] = frames

    def tick(self, state: TickState) -> None:
        """After a physics tick: the model records the tick's PRE-step state (its apply_actions, as in IsaacLab before
        the step: the previous tick's post-step state, or the episode's start state), then the new state is current."""
        self.model.apply_actions()
        self._write(state)

    def observe(self) -> Sensed:
        model = self.model
        robot = model.robot_state(True)
        pose = model.object_pose_w(True)
        back = self.env.to_canonical
        return Sensed(robot.joint_pos[:, back].clone(), robot.joint_vel[:, back].clone(), robot.palm_pose_w.clone(),
                      robot.palm_vel_w.clone(), robot.end_effector_pose_w.clone(), pose.clone(),
                      model.object_pose_age_s().clone(), torch.isfinite(pose).all(-1))


__all__ = ["PerceptionTier", "Sensed", "SensorModelTier", "TIERS", "TierSensorModel"]
