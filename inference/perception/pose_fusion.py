"""The object pose stream the policy reads: the FoundationPose estimates of one or more cameras fused by one SE(3)
constant-velocity Kalman filter.

The policy was trained with this sensor (core/sensing/sensor_model.py): 30 Hz exposures, each delivered after its own
delay; the actor holds the delivered frame with the NEWEST exposure stamp and reads its age; per-frame noise (7 mm per
axis, a rotation of up to 3.54 deg) and 2.5 % dropout. :class:`PoseFusion` keeps that delivery contract: it delivers the
filter's posterior AT THE NEWEST FUSED CAPTURE TIME, stamped with that capture time, so the age the actor reads stays
honest and the policy compensates the delay itself, as trained. It never predicts to the present: a constant-velocity
extrapolation overshoots exactly at contact events, when the object starts or stops.

Filter: the position is a [p, v] state driven by white acceleration (``acceleration_density``); the orientation an
error state [dtheta, omega] around a nominal rotation (base-frame rotation vectors, ``angular_acceleration_density``).
An estimate measures [p, R] with its camera's noise (``cameras``: FoundationPose's per-frame error and the camera's
calibration error). Every accepted estimate of every camera updates the one filter at its capture time. An estimate
captured before the newest fused one (a slower camera, a registration that took seconds) is inserted at its capture
time and the estimates fused after it are fused again from there; the fused estimates of the last ``history_s`` are
kept, and one captured before them is ignored. ``history_s`` is longer than the slowest registration, so a registration
is judged at its capture time also while another camera keeps the stream fused.

The defaults smooth lightly. Measured with one camera at 30 Hz / two cameras interleaved, both with Gaussian noise of
the configured size; tests/inference/test_pose_fusion.py checks the bounds:

* Noise: the standard deviation is x0.87 / x0.73 of one estimate's for the position and x0.76 / x0.63 for the rotation.
* A 0.3 m/s ramp: no lag once the velocity is estimated. At the ramp's onset the error peaks at 6 ms of motion (1.8 mm).
* A 1 cm step: 82 % / 65 % of it is reached at the first estimate after it, 90 % within 33 / 17 ms, with an overshoot of
  8 % / 12 %.
* A 5 deg step: 68 % / 49 % at the first estimate, 90 % within 33 ms, with an overshoot of 12 % / 15 %.
* The gate passes a jump of up to 45 mm / 25 deg one 30 Hz frame after the last fused estimate, 12 cm / 50 deg after
  100 ms, and 29 cm / 105 deg from 200 ms on (``prediction_gap_max_s``).
* Training-size jitter (7 mm against the configured 4 mm): 0.6 % / 2.3 % of estimates are rejected.
* Cost: about 0.25 ms per estimate in order.

Rules:

* Gate: an estimate passes when the squared Mahalanobis distance of its 6-dof residual (position, rotation vector)
  under the filter's prediction at its capture time is at most ``gate_chi2``. The prediction spans at most
  ``prediction_gap_max_s`` of capture time, so a stale stream (every camera rejected or silent) does not accept just
  anything; a real jump is followed through re-registration.
* Re-registration: ``rejections_to_reregister`` consecutive rejected estimates of one camera ask that camera to
  re-register, again at most every ``reregister_interval_s`` of capture time until it has an estimate accepted.
* Start: the stream starts when the latest estimates of all the trial's cameras pass the gate against each other
  (pairwise: a filter started at the earlier estimate, the later one as its measurement; with one camera, its first
  estimate starts it); the filter starts from them. A registration that leaves them disagreeing asks the camera that
  disagrees with the most others (ties: the lower registration score) to register again. Nothing is delivered before.
* A registration that disagrees with the running stream:

  - the stream is not corroborated (no other camera had an estimate accepted within ``corroboration_s`` of the
    registration's capture time while tracking without rejections): the filter restarts from the registration
    (re-anchor), since no other camera vouches for the old pose (all lost it, or only this camera sees the object);
  - the stream is corroborated by another camera: two views disagree and the registration is held as a challenge while
    the corroborating camera re-registers (the referee). The referee's registration agreeing with the stream keeps the
    stream. Disagreeing, it withdraws the corroboration (the referee's own tracking vouched for the stream) and the
    filter restarts from it, with the challenge when the two agree. It need not agree with the challenge: it is captured
    once the challenge has arrived, at least one registration later, and while the hand moves the object the two
    describe different poses.

  With one camera no other camera corroborates, so its disagreeing registration always re-anchors. A re-anchor
  delivers the registration's posterior with its own capture stamp, which can be older than the last delivered one.

Training had no tracking loss (ages up to the 150 ms delay plus a frame): when rejections or a registration under
dispute let the age grow beyond that, the policy is outside its training conditions and the runtime decides.

Symmetric objects: FoundationPose's registration clusters its pose hypotheses modulo the symmetry transforms it is given
and otherwise has to break the symmetry from the texture; tracking refines from the last pose and stays on its branch.
An unresolved symmetric object can therefore register into any equivalent pose, which the gate sees as a jump of up to
180 deg. With ``symmetry_transforms`` (the object frame's equivalent poses), each estimate is first mapped onto the
equivalent pose nearest the filter's predicted orientation, so equivalent registrations pass and the delivered frame
stays continuous. A continuous symmetry (a body of revolution) needs a discretization finer than the gate.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

_MEASURED = np.r_[0:3, 6:9]
"""The state components an estimate measures: the position and the rotation."""


@dataclass
class PoseEstimate:
    """One camera's FoundationPose estimate of the object frame (:mod:`.mesh_alignment`) in the FR3 base frame."""

    camera_id: int
    """The camera."""

    stamp_s: float
    """Capture time of the image the estimate comes from [s] (the robot clock)."""

    pose_base: np.ndarray
    """Pose (7,) of the object frame in the base frame: position [m] + quaternion (x, y, z, w)."""

    score: float
    """FoundationPose's score of the estimate (registrations are ranked by it)."""

    mode: str
    """``'register'`` (a registration on a segmented frame) or ``'track'`` (refined from the camera's last pose)."""


@dataclass
class FusionUpdate:
    """The result of adding one estimate."""

    accepted: bool
    """Whether the estimate passed the gate (or started / re-anchored the stream)."""

    delivered: PoseEstimate | None
    """The pose the policy reads now, None before the stream starts: the filter's posterior at the newest fused capture
    time with that capture stamp, and the camera, score and mode of the estimate fused there."""

    reregister_camera: int | None
    """A camera that should register again now, None when none."""


@dataclass(frozen=True)
class CameraNoise:
    """One camera's measurement noise in the base frame: FoundationPose's per-frame error and the camera's calibration
    error (standard deviations per axis)."""

    position_m: float = 0.004
    """Of the position [m]."""

    rotation_rad: float = math.radians(3.0)
    """Of the rotation vector [rad]."""


@dataclass(frozen=True)
class PoseFusionConfig:
    """Cameras, filter, gate and re-registration parameters of :class:`PoseFusion`."""

    cameras: dict[int, CameraNoise]
    """The trial's cameras (one or more) and their measurement noise; the stream starts when all of them agree."""

    acceleration_density: float = 1.0
    """Spectral density [m^2/s^3] of the white acceleration driving the velocity: over dt the velocity changes by a
    standard deviation of sqrt(density * dt) per axis (0.18 m/s over a 30 Hz frame)."""

    angular_acceleration_density: float = 30.0
    """Spectral density [rad^2/s^3] of the white angular acceleration (1 rad/s over a 30 Hz frame)."""

    initial_speed_m_s: float = 0.3
    """Standard deviation per axis of the (zero) velocity the filter starts with [m/s]."""

    initial_angular_speed_rad_s: float = 1.0
    """Standard deviation per axis of the (zero) angular velocity the filter starts with [rad/s]."""

    gate_chi2: float = 22.46
    """Bound of the gate's squared Mahalanobis distance (the chi-square quantile of 6 dof at p = 0.999)."""

    prediction_gap_max_s: float = 0.2
    """Longest capture-time gap [s] the filter predicts across; a longer gap is predicted as this one."""

    rejections_to_reregister: int = 3
    """Consecutive rejected estimates of a camera that ask it to re-register."""

    reregister_interval_s: float = 2.0
    """Capture time [s] before a camera that keeps failing is asked again."""

    corroboration_s: float = 0.2
    """A camera corroborates the stream when its last accepted estimate is at most this much older [s] than a
    registration under dispute and it has no rejection since."""

    history_s: float = 6.0
    """Fused estimates kept for fusing late arrivals at their capture time [s of capture time]: longer than the slowest
    registration (capture to arrival 1.9-2.0 s measured, 3-6 s on a hot GPU, env/PERCEPTION.md; the deployed selector
    gives up on an estimation after 5 s). Fusing a late estimate costs in proportion to how late it is, not to this."""

    symmetry_transforms: np.ndarray = field(default_factory=lambda: np.eye(4)[None])
    """Equivalent poses of the object frame (M, 4, 4), a group (the identity included): the pose T and T @ S_k describe
    the same object state."""


@dataclass(frozen=True)
class _State:
    """The filter's state at a capture time."""

    stamp_s: float
    position: np.ndarray
    velocity: np.ndarray
    rotation: Rotation
    angular_velocity: np.ndarray
    """(3,) in the base frame [rad/s]."""
    covariance: np.ndarray
    """(12, 12) of [position, velocity, rotation (a base-frame rotation vector applied on the left), angular velocity]."""


@dataclass
class _Fused:
    """A fused estimate (on the stream's symmetric branch) and the filter's posterior after it."""

    estimate: PoseEstimate
    state: _State


class PoseFusion:
    """Fuses per-camera FoundationPose estimates into the pose stream the policy reads (see the module docstring)."""

    def __init__(self, config: PoseFusionConfig):
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Forgets everything (a new trial or a new object)."""
        self._fused: list[_Fused] = []
        self._delivered: PoseEstimate | None = None
        self._anchored = False
        self._branch: dict[int, PoseEstimate] = {}
        self._branch_score: dict[int, float] = {}
        self._rejections: dict[int, int] = {}
        self._last_accepted: dict[int, float] = {}
        self._requested: dict[int, float] = {}
        self._challenge: tuple[PoseEstimate, int] | None = None

    def latest(self) -> PoseEstimate | None:
        """The pose the policy reads now (:attr:`FusionUpdate.delivered`), None before the stream starts."""
        return self._delivered

    def predict_at(self, stamp_s: float) -> np.ndarray | None:
        """Provide a seed for a camera's refinement at its next capture time."""
        if not self._anchored or not self._fused:
            return None
        state = self._fused[-1].state
        if not 0.0 <= stamp_s - state.stamp_s <= self.config.prediction_gap_max_s:
            return None
        prediction = self._predicted(state, stamp_s)
        return np.r_[prediction.position, prediction.rotation.as_quat()]

    def add(self, estimate: PoseEstimate) -> FusionUpdate:
        """Adds one camera's estimate (in any arrival order).

        Args:
            estimate: The estimate.

        Returns:
            Whether it was accepted, the delivered pose, and a camera to re-register.
        """
        camera = estimate.camera_id
        self._rejections.setdefault(camera, 0)
        if estimate.mode == "register":
            self._branch_score[camera] = estimate.score
        self._branch[camera] = estimate
        if not self._anchored:
            return self._bootstrap(estimate)
        index = bisect.bisect_right(self._fused, estimate.stamp_s, key=lambda fused: fused.estimate.stamp_s)
        if index == 0:
            # Captured before the kept history: too old to fuse.
            return self._update(False, None)
        prior = self._predicted(self._fused[index - 1].state, estimate.stamp_s)
        mapped, _, distance, _ = self._innovation(prior, estimate)
        if distance <= self.config.gate_chi2:
            # The challenger now agrees with the stream, or the referee's registration confirmed it.
            if self._challenge is not None and (
                camera == self._challenge[0].camera_id or (camera == self._challenge[1] and estimate.mode == "register")
            ):
                self._challenge = None
            self._accept(mapped)
            return self._update(True, None)
        if estimate.mode == "track":
            return self._update(False, self._rejected_track(estimate))
        return self._disputed_registration(estimate, mapped)

    def _bootstrap(self, estimate: PoseEstimate) -> FusionUpdate:
        """No trusted stream: start it when the latest estimates of all cameras agree pairwise."""
        latest = [self._branch[camera] for camera in self.config.cameras if camera in self._branch]
        if len(latest) < len(self.config.cameras):
            return self._update(False, None)
        agreement = np.array([[self._agree(a, b)[1] for b in latest] for a in latest])
        if agreement.all():
            self._anchor([self._agree(other, estimate)[0] for other in latest])
            return self._update(True, None)
        if estimate.mode == "register":
            disagreements = (~agreement).sum(axis=1)
            outlier = max(
                range(len(latest)),
                key=lambda i: (disagreements[i], -self._branch_score.get(latest[i].camera_id, -math.inf)),
            )
            return self._update(False, self._request(latest[outlier].camera_id, estimate.stamp_s))
        return self._update(False, None)

    def _disputed_registration(self, estimate: PoseEstimate, mapped: PoseEstimate) -> FusionUpdate:
        """A registration the gate rejects (see the module docstring)."""
        camera = estimate.camera_id
        self._rejections[camera] += 1
        if self._challenge is not None:
            challenge, referee = self._challenge
            if camera == challenge.camera_id:
                self._challenge = (estimate, referee)
                return self._update(False, None)
            if camera == referee:
                challenge_mapped, agrees = self._agree(challenge, mapped)
                self._anchor([mapped, challenge_mapped] if agrees else [mapped])
                return self._update(True, None)
        corroborating = [
            other
            for other, stamp in self._last_accepted.items()
            if other != camera
            and self._rejections[other] == 0
            and stamp >= estimate.stamp_s - self.config.corroboration_s
        ]
        if not corroborating:
            self._anchor([mapped])
            return self._update(True, None)
        referee = max(corroborating, key=lambda other: self._last_accepted[other])
        self._challenge = (estimate, referee)
        return self._update(False, self._request(referee, estimate.stamp_s))

    def _rejected_track(self, estimate: PoseEstimate) -> int | None:
        """Counts a rejected tracking estimate; the camera to re-register when it has failed often enough."""
        camera = estimate.camera_id
        self._rejections[camera] += 1
        if self._rejections[camera] < self.config.rejections_to_reregister:
            return None
        requested = self._requested.get(camera)
        if requested is not None and estimate.stamp_s - requested < self.config.reregister_interval_s:
            return None
        return self._request(camera, estimate.stamp_s)

    def _request(self, camera: int, stamp_s: float) -> int:
        self._requested[camera] = stamp_s
        return camera

    def _agree(self, estimate: PoseEstimate, reference: PoseEstimate) -> tuple[PoseEstimate, bool]:
        """The estimate on the reference's symmetric branch, and whether the two pass the gate against each other (a
        filter started at the earlier one, the later one as its measurement)."""
        mapped = self._mapped(estimate, Rotation.from_quat(reference.pose_base[3:]))
        first, second = sorted((reference, mapped), key=lambda e: e.stamp_s)
        prior = self._predicted(self._started(first), second.stamp_s)
        return mapped, self._innovation(prior, second)[2] <= self.config.gate_chi2

    def _accept(self, estimate: PoseEstimate) -> None:
        """Fuses an accepted estimate at its capture time (the ones captured after it again) and delivers the newest."""
        camera = estimate.camera_id
        self._rejections[camera] = 0
        self._requested.pop(camera, None)
        self._last_accepted[camera] = max(self._last_accepted.get(camera, -math.inf), estimate.stamp_s)
        index = bisect.bisect_right(self._fused, estimate.stamp_s, key=lambda fused: fused.estimate.stamp_s)
        refused = [estimate, *(fused.estimate for fused in self._fused[index:])]
        del self._fused[index:]
        for measurement in refused:
            if self._fused:
                prior = self._predicted(self._fused[-1].state, measurement.stamp_s)
                measurement, residual, _, innovation_covariance = self._innovation(prior, measurement)
                state = self._corrected(prior, residual, innovation_covariance)
            else:
                state = self._started(measurement)
            self._fused.append(_Fused(measurement, state))
        horizon = self._fused[-1].state.stamp_s - self.config.history_s
        self._fused = [fused for fused in self._fused[:-1] if fused.state.stamp_s >= horizon] + self._fused[-1:]
        newest = self._fused[-1]
        self._delivered = PoseEstimate(
            newest.estimate.camera_id,
            newest.state.stamp_s,
            np.concatenate([newest.state.position, newest.state.rotation.as_quat()]),
            newest.estimate.score,
            newest.estimate.mode,
        )

    def _anchor(self, estimates: list[PoseEstimate]) -> None:
        """(Re)starts the stream and the filter from agreeing estimates."""
        self._anchored = True
        self._fused = []
        self._challenge = None
        for estimate in sorted(estimates, key=lambda e: e.stamp_s):
            self._accept(estimate)

    def _update(self, accepted: bool, reregister_camera: int | None) -> FusionUpdate:
        return FusionUpdate(accepted, self._delivered, reregister_camera)

    def _started(self, estimate: PoseEstimate) -> _State:
        """The filter started at an estimate: its pose, zero velocities."""
        noise = self.config.cameras[estimate.camera_id]
        c = self.config
        variances = np.repeat(
            [noise.position_m**2, c.initial_speed_m_s**2, noise.rotation_rad**2, c.initial_angular_speed_rad_s**2], 3
        )
        return _State(
            estimate.stamp_s,
            estimate.pose_base[:3].copy(),
            np.zeros(3),
            Rotation.from_quat(estimate.pose_base[3:]),
            np.zeros(3),
            np.diag(variances),
        )

    def _predicted(self, state: _State, stamp_s: float) -> _State:
        """The state predicted to a later capture time (across at most ``prediction_gap_max_s``)."""
        dt = min(stamp_s - state.stamp_s, self.config.prediction_gap_max_s)
        transition = np.eye(12)
        transition[0:3, 3:6] = transition[6:9, 9:12] = dt * np.eye(3)
        white_acceleration = np.kron(np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]]), np.eye(3))
        process = np.zeros((12, 12))
        process[0:6, 0:6] = self.config.acceleration_density * white_acceleration
        process[6:12, 6:12] = self.config.angular_acceleration_density * white_acceleration
        return _State(
            stamp_s,
            state.position + dt * state.velocity,
            state.velocity,
            Rotation.from_rotvec(dt * state.angular_velocity) * state.rotation,
            state.angular_velocity,
            transition @ state.covariance @ transition.T + process,
        )

    def _innovation(self, prior: _State, estimate: PoseEstimate) -> tuple[PoseEstimate, np.ndarray, float, np.ndarray]:
        """The estimate mapped onto the symmetric equivalent nearest the prior, its residual (position, rotation vector),
        the residual's squared Mahalanobis distance and covariance."""
        mapped = self._mapped(estimate, prior.rotation)
        noise = self.config.cameras[estimate.camera_id]
        residual = np.concatenate([
            mapped.pose_base[:3] - prior.position,
            (Rotation.from_quat(mapped.pose_base[3:]) * prior.rotation.inv()).as_rotvec(),
        ])
        covariance = prior.covariance[np.ix_(_MEASURED, _MEASURED)] + np.diag(
            np.repeat([noise.position_m**2, noise.rotation_rad**2], 3)
        )
        return mapped, residual, float(residual @ np.linalg.solve(covariance, residual)), covariance

    @staticmethod
    def _corrected(prior: _State, residual: np.ndarray, innovation_covariance: np.ndarray) -> _State:
        """The posterior after a measurement (the Kalman update; the rotation's correction applied on the left)."""
        cross = prior.covariance[:, _MEASURED]
        gain = np.linalg.solve(innovation_covariance, cross.T).T
        correction = gain @ residual
        covariance = prior.covariance - gain @ cross.T
        return _State(
            prior.stamp_s,
            prior.position + correction[0:3],
            prior.velocity + correction[3:6],
            Rotation.from_rotvec(correction[6:9]) * prior.rotation,
            prior.angular_velocity + correction[9:12],
            0.5 * (covariance + covariance.T),
        )

    def _mapped(self, estimate: PoseEstimate, rotation: Rotation) -> PoseEstimate:
        """The estimate's symmetric equivalent whose orientation is nearest the given one (the estimate itself when that
        is the identity's)."""
        T = _matrix(estimate.pose_base)
        candidates = T[None] @ self.config.symmetry_transforms
        cosines = np.einsum("kij,ij->k", candidates[:, :3, :3], rotation.as_matrix())
        nearest = candidates[int(np.argmax(cosines))]
        if np.allclose(nearest, T):
            return estimate
        return PoseEstimate(estimate.camera_id, estimate.stamp_s, _pose(nearest), estimate.score, estimate.mode)


def _matrix(pose: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def _pose(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()])
