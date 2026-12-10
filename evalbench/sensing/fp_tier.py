"""The ``fp_oracle_mask`` perception tier: the object pose the policy reads comes from simulated L515 cameras,
FoundationPose and the deployed robot's pose fusion; everything else is the ``gt_noise`` tier.

What changes against ``gt_noise`` is the object pose source only. The proprioception (delays, the hand joint reading
noise) and the robot side's command path are the ``gt_noise`` tier's and the episode's draws, unchanged: this tier
runs a ``SensorModelTier("gt_noise")`` and replaces its delivered object pose, the pose's age and validity. The
training's synthetic object pose error (bias, fit residual, jitter, 2.5 % dropout) is what the cameras, FoundationPose
and the fusion replace.

Per lane, per camera (``rig``: one or two L515 on a fixed rig around ``LOOK_AT``, sensing/l515.py):

* Capture clock: every camera captures every ``object_frame_period_ticks`` (the episode's draw, 30 Hz) at the episode's
  frame phase; with C cameras their captures are staggered by period / C ticks.
* Capture -> estimate: the lane's render model (engine.Engine.render_model) rendered by the camera, corrupted by the
  L515 sensor model (an episode generator keyed by the episode's estimator seed), FoundationPose on it
  (sensing/foundationpose.py). A camera tracks from its last estimate (FoundationPose's tracking, 1 refiner iteration
  as deployed) until a registration is due: at the start and when the fusion asks for one. A registration needs a mask:
  the renderer's segmentation of the object's visible pixels (the ORACLE mask; the deployed segmenter is SAM 3 by the
  object's name within the box of the last delivered pose) - fewer than ``min_mask_pixels`` and the frame is
  ``invisible`` and the next one is tried. While a camera registers its frames are dropped (the deployed selector's
  rule).
* Estimate -> fusion: the estimate in the world frame through the camera's BELIEVED extrinsics (the true pose and the
  episode's calibration error) arrives at the fusion after the training's per-exposure object pose delay - the
  episode's base delay B plus U1 - U2 (U1, U2 uniform on {0..object_pose_delay_jitter_ticks}; B where the sum leaves
  the delay range) - and a registration ``registration_latency_s`` later still (the deployed FoundationPose's
  registration compute; default the inference repository's measurement, env/PERCEPTION.md: 1.9-2.0 s). The fusion is
  the deployed one, ``inference.perception.pose_fusion.PoseFusion`` (the SE(3) constant-velocity Kalman filter, its
  chi-square gate, re-registration requests and the multi-camera start / dispute rules), fed in arrival order with each
  estimate's capture stamp; its re-registration requests make the camera register at its next capture. A camera takes
  requests while it tracks, from its registration's arrival on (the deployed selector's rule).
* Fusion -> policy: at a control step the policy reads the fusion's delivered pose (its posterior at the newest fused
  capture time) and the age now - that capture time, clipped to [0, OBJECT_POSE_AGE_MAX_S], as the deployed runtime
  computes it (inference/runtime/runtime.py ``InferenceRuntime.step``).
* Start: the deployed policy starts only once the pose stream has started. Before the episode's first tick the lane
  runs the perception on the static start scene (the start state rendered once per camera, each frame its own sensor
  noise) on the same clocks until the stream has started and run ``PREROLL_STEADY_TICKS`` more ticks; the episode starts
  then, its first observation reading the stream as it stands (the lane's clock continues). A stream that has not
  started within ``PREROLL_MAX_S`` raises.

Not modelled: the deployed FoundationPose is TensorRT / Isaac ROS (here NVlabs' PyTorch one with the same published
weights); the object's rendering is its visual mesh in one flat colour (the render model's) and FoundationPose is given
that mesh in that colour, so a symmetric shape's equivalent poses cannot be told apart (no texture; the fusion's
``symmetry_transforms`` stay the identity, as deployed by default).

``episode_notes(lane)`` (EpisodeResult.compute.notes["perception"]): per episode the policy-read pose error against the
simulator's pose at the read (median / p90 / max position [mm] and rotation [deg]), the age read (median / p90 / max
[ms]), the cameras' captures, registrations, tracking calls, invisible frames, dropped frames, rejected estimates and
re-registration requests, the start's pre-roll [s] and the FoundationPose / render time [s].
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from manipulation.tasks.functional_grasping.core.sensing.sensor_model import OBJECT_POSE_AGE_MAX_S

from inference.perception.pose_fusion import CameraNoise, PoseEstimate, PoseFusion, PoseFusionConfig

from .draws import SensingDraw
from .l515 import L515, L515Config, orbit_pose
from .tiers import PerceptionTier, Sensed, SensorModelTier

NAME = "fp_oracle_mask"
LOOK_AT = np.array([0.0, 0.0, 0.05])
# The rigs (distance m, elevation deg, azimuth deg from +x toward +y around LOOK_AT) by camera count.
RIGS = {1: ((0.6, 20.0, 60.0),), 2: ((0.6, 20.0, 0.0), (0.6, 20.0, 150.0))}
PREROLL_STEADY_TICKS = 48
PREROLL_MAX_S = 20.0
OBJECT_SEGMENT_GEOM = "Object/visual"


@dataclass
class _Camera:
    l515: L515
    error: np.ndarray                    # (4, 4) the episode's calibration error
    believed: np.ndarray                 # (4, 4) camera_to_world as calibrated
    mode: str = "register"               # "register" (due), "busy" (registering), "track"
    busy_until: int = 0
    tracking: object = None              # FoundationPose's tracking state


@dataclass
class _Lane:
    key: str
    rng: np.random.Generator
    period: int
    phase: int
    base_delay: int
    fusion: PoseFusion
    cameras: list
    tick: int = 0
    start_tick: int = 0
    pending: list = field(default_factory=list)      # heap of (arrival tick, sequence, camera, estimate)
    sequence: int = 0
    truth: np.ndarray | None = None                  # the start pose until the lane's first tick (observe)
    stats: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)       # (position m, rotation rad, age s) per control step


class FoundationPoseTier(PerceptionTier):
    """The ``fp_oracle_mask`` tier (module docstring). ``engine`` the stack's engine (its lanes' render models and
    objects), ``root`` the FoundationPose checkout, ``cameras`` 1 or 2 (``RIGS``; ``rig`` overrides it with explicit
    (distance, elevation, azimuth) triples)."""

    name = NAME

    def __init__(self, env_cfg, layout, num_lanes: int, device, engine, *, root: str, cameras: int = 2,
                 rig=None, registration_latency_s: float = 2.0, register_iterations: int = 5,
                 track_iterations: int = 1, min_mask_pixels: int = 50, seed: int = 0) -> None:
        from .foundationpose import PoseEstimator

        self.sensors = SensorModelTier("gt_noise", env_cfg, layout, num_lanes, device=device, seed=seed)
        self.device = torch.device(device)
        self.engine = engine
        self.n = int(num_lanes)
        self.dt = float(env_cfg.sim.dt)
        sensors = env_cfg.actions.sensors
        self.delay_range = tuple(int(v) for v in sensors.object_pose_delay_ticks)
        self.delay_jitter = int(sensors.object_pose_delay_jitter_ticks)
        self.rig = tuple(tuple(float(v) for v in view) for view in (RIGS[int(cameras)] if rig is None else rig))
        self.l515 = [L515(L515Config(), orbit_pose(LOOK_AT, *view)) for view in self.rig]
        self.registration_ticks = int(round(float(registration_latency_s) / self.dt))
        self.min_mask_pixels = int(min_mask_pixels)
        self.estimator = PoseEstimator(root, register_iterations=register_iterations,
                                       track_iterations=track_iterations)
        self.lanes: list[_Lane | None] = [None] * self.n
        self._renderers = {}
        self._truth = None
        self.seconds = {"foundationpose": 0.0, "render": 0.0, "fusion": 0.0}

    # -- the interface --------------------------------------------------------------------------------------------------
    def reset(self, lanes, draws: list[SensingDraw], start) -> None:
        self.sensors.reset(lanes, draws, start)
        poses = start.object_pose.detach().cpu().numpy().astype(np.float64)
        for row, (lane, draw) in enumerate(zip(torch.as_tensor(lanes).tolist(), draws, strict=True)):
            self._start_lane(lane, draw)
            self.lanes[lane].truth = poses[row]

    def tick(self, state) -> None:
        self.sensors.tick(state)
        self._truth = state.object_pose
        for lane, ln in enumerate(self.lanes):
            engine_lane = self.engine.lanes[lane]
            if ln is None or engine_lane is None or not engine_lane.active:
                continue
            ln.tick += 1
            ln.truth = None
            self._capture(lane, ln, frames=None)
            self._deliver(ln)

    def observe(self) -> Sensed:
        sensed = self.sensors.observe()
        pose = sensed.object_pose.detach().cpu().numpy().astype(np.float64)
        age = sensed.object_age.detach().cpu().numpy().astype(np.float64)
        ticked = None if self._truth is None else self._truth.detach().cpu().numpy().astype(np.float64)
        for lane, ln in enumerate(self.lanes):
            if ln is None:
                continue
            delivered = ln.fusion.latest()
            pose[lane] = delivered.pose_base
            age[lane, 0] = min(max(ln.tick * self.dt - delivered.stamp_s, 0.0), OBJECT_POSE_AGE_MAX_S)
            engine_lane = self.engine.lanes[lane]
            if engine_lane is not None and engine_lane.active:
                truth = ln.truth if ln.truth is not None else ticked[lane]
                ln.errors.append((*_pose_error(delivered.pose_base, truth), age[lane, 0]))
        f = lambda value: torch.as_tensor(value, dtype=sensed.object_pose.dtype, device=sensed.object_pose.device)  # noqa: E731
        pose = f(pose)
        return Sensed(sensed.joint_pos, sensed.joint_vel, sensed.palm_pose, sensed.palm_vel, sensed.end_effector_pose,
                      pose, f(age), torch.isfinite(pose).all(-1))

    def episode_notes(self, lane: int) -> dict:
        ln = self.lanes[lane]
        errors = np.asarray(ln.errors, dtype=np.float64).reshape(-1, 3)

        def quantiles(values, scale):
            if not len(values):
                return None
            return {"median": float(np.median(values) * scale), "p90": float(np.quantile(values, 0.9) * scale),
                    "max": float(values.max() * scale)}

        return {"tier": self.name, "cameras": len(self.rig), "rig": [list(view) for view in self.rig],
                "registration_latency_s": self.registration_ticks * self.dt,
                "position_error_mm": quantiles(errors[:, 0], 1e3), "rotation_error_deg": quantiles(errors[:, 1],
                                                                                                    180.0 / math.pi),
                "age_ms": quantiles(errors[:, 2], 1e3), "preroll_s": ln.start_tick * self.dt, **ln.stats}

    # -- a lane's perception ----------------------------------------------------------------------------------------
    def _start_lane(self, lane: int, draw: SensingDraw) -> None:
        """A new episode on ``lane``: its cameras' calibration errors, a fresh fusion, the pre-roll on the static start
        scene (module docstring)."""
        key = self.engine.lanes[lane].index.object_key
        self._ensure_object(lane, key)
        rng = np.random.default_rng([int(draw.estimator_seed), 0xF0E5])
        cameras = []
        for l515 in self.l515:
            error = l515.extrinsic_error(rng)
            cameras.append(_Camera(l515, error, l515.T_wc @ error))
        config = PoseFusionConfig(cameras={k: CameraNoise() for k in range(len(cameras))})
        ln = _Lane(key, rng, int(draw.object_frame_period_ticks), int(draw.object_frame_phase_ticks),
                   int(draw.object_pose_delay_ticks), PoseFusion(config), cameras)
        ln.stats = {"captures": 0, "registrations": 0, "tracks": 0, "invisible": 0, "dropped": 0, "rejected": 0,
                    "reregister_requests": 0, "foundationpose_s": 0.0, "render_s": 0.0}
        self.lanes[lane] = ln
        # The static start scene, rendered once per camera (each pre-roll frame its own sensor noise).
        frames = [self._render(lane, camera.l515, segmentation=True) for camera in cameras]
        started = None
        limit = int(round(PREROLL_MAX_S / self.dt))
        while True:
            self._capture(lane, ln, frames=frames)
            self._deliver(ln)
            if started is None and ln.fusion.latest() is not None:
                started = ln.tick
            if started is not None and ln.tick - started >= PREROLL_STEADY_TICKS:
                break
            if ln.tick >= limit:
                raise RuntimeError(f"lane {lane} ({key}): the object pose stream did not start within {PREROLL_MAX_S} s "
                                   f"of the static start scene ({ln.stats}).")
            ln.tick += 1
        ln.start_tick = ln.tick
        ln.errors = []

    def _capture(self, lane: int, ln: _Lane, frames) -> None:
        """The captures due at the lane's tick (``frames``: the pre-roll's clean frames, else rendered now)."""
        count = len(ln.cameras)
        for k, camera in enumerate(ln.cameras):
            if (ln.tick - ln.phase - k * (ln.period // count)) % ln.period:
                continue
            ln.stats["captures"] += 1
            if camera.mode == "busy":
                if ln.tick < camera.busy_until:
                    ln.stats["dropped"] += 1
                    continue
                camera.mode = "track"
            register = camera.mode == "register"
            rgb, depth, mask = self._render(lane, camera.l515, segmentation=register) if frames is None else frames[k]
            rgb, depth = camera.l515.corrupt(rgb, depth, ln.rng)
            delay = self._delay(ln)
            started = time.perf_counter()
            if register:
                if int(mask.sum()) < self.min_mask_pixels:
                    ln.stats["invisible"] += 1
                    continue
                T_co, state = self.estimator.register(ln.key, camera.l515.K, rgb, depth, mask)
                ln.stats["registrations"] += 1
                arrival = ln.tick + delay + self.registration_ticks
                camera.mode, camera.busy_until = "busy", arrival
            else:
                T_co, state = self.estimator.track(ln.key, camera.tracking, camera.l515.K, rgb, depth)
                ln.stats["tracks"] += 1
                arrival = ln.tick + delay
            spent = time.perf_counter() - started
            ln.stats["foundationpose_s"] += spent
            self.seconds["foundationpose"] += spent
            # The camera tracks on from this estimate (a registration's: the frames until its arrival are dropped).
            camera.tracking = state
            estimate = PoseEstimate(k, ln.tick * self.dt, _pose_of(camera.believed @ T_co), 1.0,
                                    "register" if register else "track")
            heapq.heappush(ln.pending, (arrival, ln.sequence, k, estimate))
            ln.sequence += 1

    def _deliver(self, ln: _Lane) -> None:
        """The estimates arrived by the lane's tick into the fusion, in arrival order; its re-registration requests."""
        started = time.perf_counter()
        while ln.pending and ln.pending[0][0] <= ln.tick:
            _, _, _, estimate = heapq.heappop(ln.pending)
            update = ln.fusion.add(estimate)
            ln.stats["rejected"] += int(not update.accepted)
            asked = update.reregister_camera
            if asked is not None:
                camera = ln.cameras[asked]
                # The deployed selector tracks again (and takes requests) once its registration has arrived.
                if camera.mode == "track" or (camera.mode == "busy" and ln.tick >= camera.busy_until):
                    camera.mode = "register"
                    ln.stats["reregister_requests"] += 1
        self.seconds["fusion"] += time.perf_counter() - started

    def _delay(self, ln: _Lane) -> int:
        """An exposure's delay [ticks]: the episode's base delay plus U1 - U2, the base where that leaves the range."""
        low, high = self.delay_range
        delay = ln.base_delay + int(ln.rng.integers(0, self.delay_jitter + 1)) - int(ln.rng.integers(0, self.delay_jitter + 1))
        return delay if low <= delay <= high else ln.base_delay

    # -- rendering and objects ----------------------------------------------------------------------------------------
    def _render(self, lane: int, l515: L515, segmentation: bool):
        """(rgb, depth, the object's visible-pixel mask or None) of the lane's current state."""
        import mujoco

        started = time.perf_counter()
        model, data = self.engine.render_model(lane)
        rgb, depth, seg = l515.render(self._renderer(model), model, data, segmentation)
        mask = None
        if segmentation:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, OBJECT_SEGMENT_GEOM)
            mask = (seg[..., 0] == geom) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        spent = time.perf_counter() - started
        self.lanes[lane].stats["render_s"] += spent
        self.seconds["render"] += spent
        return rgb, depth, mask

    def _renderer(self, model):
        import mujoco

        key = id(model)
        if key not in self._renderers:
            self._renderers[key] = (model, mujoco.Renderer(model, height=self.l515[0].cfg.height,
                                                           width=self.l515[0].cfg.width))
        return self._renderers[key][1]

    def _ensure_object(self, lane: int, key: str) -> None:
        """FoundationPose's model of the lane's object: its render model's visual mesh (the object frame, metres) in its
        rendered colour."""
        import trimesh

        if key in self.estimator.estimators:
            return
        visual = self.engine.assets.object_asset(key, mass_model=self.engine.lanes[lane].mass_model).visual
        if visual is None:
            raise ValueError(f"Object {key!r} has no visual mesh: the cameras and FoundationPose need one.")
        colour = np.clip(np.round(np.asarray(visual.rgb, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
        mesh = trimesh.Trimesh(np.asarray(visual.points, dtype=np.float64), np.asarray(visual.triangles),
                               vertex_colors=np.tile(np.r_[colour, 255], (len(visual.points), 1)), process=False)
        self.estimator.add_object(key, mesh)

    def close(self) -> None:
        for _, renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()


def _pose_of(T: np.ndarray) -> np.ndarray:
    """(7,) position + quaternion xyzw of a 4x4 transform."""
    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()])


def _pose_error(pose: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Position [m] and rotation [rad] distances of two (7,) xyz + xyzw poses."""
    rotation = Rotation.from_quat(pose[3:7]) * Rotation.from_quat(truth[3:7]).inv()
    return float(np.linalg.norm(pose[:3] - truth[:3])), float(rotation.magnitude())


__all__ = ["FoundationPoseTier", "LOOK_AT", "NAME", "RIGS"]
