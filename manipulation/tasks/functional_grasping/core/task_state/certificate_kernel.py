from __future__ import annotations

import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    clamp_t,
    f32,
    maximum_t,
    minimum_t,
    reciprocal_f32,
)

wp.init()


wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _acquisition_window(
    drop_latched: wp.array(dtype=wp.bool),
    hand_table_overload: wp.array(dtype=wp.bool),
    hand_object_overload: wp.array(dtype=wp.bool),
    possession: wp.array(dtype=wp.bool),
    table_contacting: wp.array(dtype=wp.bool),
    errors: wp.array2d(dtype=float),
    target_pose_cost: wp.array(dtype=float),
    object_in_palm_position: wp.array2d(dtype=float),
    object_in_palm_quaternion: wp.array2d(dtype=float),
    drift_m: wp.array(dtype=float),
    drift_rad: wp.array(dtype=float),
    episode_length: wp.array(dtype=wp.int64),
    hold_record_enabled: wp.bool,
    required_ticks: wp.int64,
    inverse_required_ticks: float,
    step_dt: float,
    acquisition_latched: wp.array(dtype=wp.bool),
    best_target_pose_cost: wp.array(dtype=float),
    start_position: wp.array2d(dtype=float),
    start_quaternion: wp.array2d(dtype=float),
    window_ticks: wp.array(dtype=wp.int64),
    max_drift_m_record: wp.array(dtype=float),
    max_drift_rad_record: wp.array(dtype=float),
    hold_record: wp.array(dtype=float),
    acquisition_time_s: wp.array(dtype=float),
    certified_errors: wp.array2d(dtype=float),
):
    n = wp.tid()
    running = not (drop_latched[n] or acquisition_latched[n] or hand_table_overload[n]
                   or hand_object_overload[n])
    # The on-table certificate: possession S2 with the hand off the table (its detection force).
    candidate = running and possession[n] and (not table_contacting[n])
    if candidate:
        best_target_pose_cost[n] = minimum_t(best_target_pose_cost[n], target_pose_cost[n])
    ticks = window_ticks[n]
    # No drift bound: the drift inside the window is recorded.
    held = candidate and ticks > wp.int64(0)
    held_m = float(0.0)
    held_rad = float(0.0)
    if held:
        held_m = drift_m[n]
        held_rad = drift_rad[n]
    max_drift_m_record[n] = maximum_t(max_drift_m_record[n], held_m)
    max_drift_rad_record[n] = maximum_t(max_drift_rad_record[n], held_rad)
    start = candidate and ticks == wp.int64(0)
    if start:
        for k in range(3):
            start_position[n, k] = object_in_palm_position[n, k]
        for k in range(4):
            start_quaternion[n, k] = object_in_palm_quaternion[n, k]
    if candidate:
        if start:
            ticks = wp.int64(1)
        else:
            ticks = ticks + wp.int64(1)
    else:
        ticks = wp.int64(0)
    window_ticks[n] = ticks
    certified = candidate and ticks >= required_ticks
    if hold_record_enabled:
        fraction = clamp_t(float(ticks) * inverse_required_ticks, 0.0, 1.0)
        hold_record[n] = maximum_t(hold_record[n], fraction)
    if certified:
        acquisition_time_s[n] = float(episode_length[n]) * step_dt
        for k in range(3):
            certified_errors[n, k] = errors[n, k]
        acquisition_latched[n] = True


class CertificateWindowKernel:
    """The on-table Contact acquisition certificate's physics tick (TaskStateTrackerAction._update_contact_acquisition
    after its errors, target pose cost and object-in-palm drift) as one kernel over the tracker's buffers, in place."""

    def __init__(self, tracker) -> None:
        self.device = tracker.certificate.latched.device
        self._tracker = tracker
        self._launch = CachedLaunch(_acquisition_window, self.device)
        required = int(tracker.certificate.required_ticks)
        self._constants = [
            False, required, reciprocal_f32(required),
            f32(tracker._env.step_dt),
        ]

    def __call__(self, *, possession, errors, target_pose_cost, object_in_palm_position, object_in_palm_quaternion,
                 drift_m, drift_rad) -> None:
        t = self._tracker
        progress, safety = t.lifecycle, t.safety
        inputs = [progress.drop_latched, safety.severe_table_collision_latched,
                  safety.excessive_object_contact_latched, possession, safety.current_table_contacting, errors,
                  target_pose_cost, object_in_palm_position, object_in_palm_quaternion, drift_m, drift_rad,
                  t._env.episode_length_buf]
        state = [t.certificate.latched, t.certificate.best_target_pose_cost, t.certificate.object_in_palm_position,
                 t.certificate.object_in_palm_quaternion, t.certificate.window_ticks, t.certificate.max_drift_m,
                 t.certificate.max_drift_rad, t.certificate.hold_record, t.certificate.time_s,
                 t.certificate.certified_errors]
        self._launch(possession.shape[0], inputs + self._constants + state)

