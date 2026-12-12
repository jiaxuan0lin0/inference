"""The sensor model's per-tick and per-step work as CUDA kernels (core/sensing/sensor_model.py).

One launch per physics tick records the measured state (``_record``: the proprioception ring and the object pose
estimator's frame pipeline with its tracking loss), one per hand / base command per tick sends and delays the
commands (``_hand_fifo``, ``_base_fifo`` / ``_arm_fifo``), one per control step and command term keeps the command held
before an episode's first command (``_hand_pre`` / ``_base_pre`` / ``_arm_pre``; the hand's also draws the control step's
command events), one
per observation reads the actor's measured state (``_read``: the delayed proprioception with the hand joints' reading
noise, the delivered object pose and its age) and one the critic's sensing context (``_context``), and
one per reset draws the episode's estimator and event parameters (``_episode_begin``). Every value is a copy or the same
IEEE single-precision operations without contraction: with zero delays, no bias, no jitter, no dropout, no tracking loss,
no command events, no joint reading noise and a one-tick frame period the reads equal the live state and the sent commands
the held ones bit for bit.

Object pose frames (the estimator): the camera's exposures are the episode's ticks ``start + phase + j * period``
(j >= 0, the episode-relative frame index). An exposure the estimator publishes is the true pose with the episode's
current world-frame bias and the exposure's own jitter (position + b_p + j_p, orientation q_j (x) q_b (x) q; j_p per
axis Gaussian, q_j a rotation of an angle uniform in [-max, max] about an isotropic unit axis); the
per-frame dropout removes an exposure (no frame: the last delivered one stays). A published frame exposed at tick c
(frame j) arrives at tick c + L_j (the user 11-30, Codex logs/analysis/delay_sampling_20261130/reply1.md): L_j = B + J_j
with the episode's base delay B (``object_delay``, drawn at the reset) and the exposure's jitter J_j = U1 - U2 (U1, U2
independent uniform on {0..``delay_jitter``}, drawn from the exposure's own stream) where B + J_j lies in the delay
range [``delay_low``, ``delay_high``], else B - over episodes with a uniform B the delay of an exposure stays uniform on
the range. ``held`` is the delivered frame the actor holds after a tick, with its exposure tick (episode-relative, the
eighth column): from the episode's start the reset's reading (the first measured pose with the episode's bias: the
start state's true pose, the bias and its own jitter, exposed at the start), then at each tick the arriving frame with
the newest exposure tick (on a tie the arriving one; an older exposure arriving after a newer one is discarded). An
exposure on the reset's tick (frame 0 at phase 0) is the reset's reading itself: the same pose, its own dropout and
delay. The frames in flight wait in ``arrivals`` ((delay_high + 1, N, 9): the slot of their due tick mod the slots - at
most one pending due tick per slot - the pose, its exposure tick and its due tick, both episode-relative, due -1: empty,
its pose and stamp 0;
a later exposure due at the same tick replaces the earlier one). Frames exposed before a gap still arrive. The read
gives the delivered pose's age (the observation's tick minus the exposure tick, in seconds, clipped to [0, ``age_max``];
a column of the critic's sensing context, not an actor input).

Tracking loss (``_exposure``, family A; user 11-20, Codex design round 2), state-independent, on the exposure clock.
Every exposure is FREE (tracking), HIDDEN (in a gap), RELOCK (after a gap, until two usable exposures) or FITTING (a
registration's fit); a usable exposure is one not hidden and not removed by the dropout:

* FREE: a gap starts with probability 1 - exp(-rate * period * dt) (the episode's rate); its kind (long with
  ``long_probability``), its hidden-frame count (short: U{short_low..short_high}, long: U{long_low..long_high}) and its
  fit duration (U(fit_low, fit_high) ticks) are drawn with the onset, and the onset exposure is the gap's first hidden
  one. Otherwise a usable exposure is published.
* HIDDEN: nothing is exposed; the ``registration_frames``-th missed exposure of the gap requests a registration (only a
  long gap reaches it; dropouts are no missed exposures). After the last hidden exposure: RELOCK.
* RELOCK: the usable exposures are counted; at the ``relock_exposures``-th (the first re-locks, the second ...) a gap
  without a registration request publishes it (local tracking resumes, the fit residual kept) and is FREE again, a
  requested registration's fit starts there and lasts the gap's fit duration: FITTING.
* FITTING: the first usable exposure at or after the fit's end is refined (it succeeds, one attempt per gap): its frame
  is published with a NEW fit residual (from it on the episode's bias is the fixed part composed with the new residual),
  and the estimator is FREE again. Nothing is published from the gap's start until this frame.

The record commits each exposure's transition and each tick's arrival; a read evaluates the same arrival and, for an
exposure of delay 0, the same transition without writing (the record of that tick follows the read). ``outage_active``
is 1 while the estimator is not FREE.

Bias: the composed world-frame offset of the episode's fixed part (drawn at the reset) and the fit residual (drawn at
the reset and at every registration): position f_p + r_p, rotation q_r (x) q_f.

Command events (``_hand_pre``, once per control step): the whole command is missed with probability ``miss`` (neither
the hand's nor the base's sent command updates that step), and when no hold is active a hold starts with probability
``hold``: ``hold_joints`` distinct hand joints keep their last sent (q*, tau_ff) for a drawn number of control steps.
The sent command (``sent``) is what enters the per-tick delay ring.

The random numbers come from Warp's counter-based generator keyed by (seed, offset). The estimator's exposures are keyed
by the episode's own seed (``episode_seed``, drawn at the reset, carried by a restore) and the frame index: 4 j + 0 (the
frame: its dropout draw first, then its jitter), 4 j + 1 (a free exposure's onset, kind, length and fit duration),
4 j + 2 (a registration's new fit residual), 4 j + 3 (its delay's jitter), -1 (the reset's reading, and the jitter of
an exposure on the reset's tick) - a restored episode draws in any process and
environment what the stored one would. A per-tick seed keys the command events (offset 2 N + n) and the joint reading
noise of the observation at that tick (7 N + n); a per-reset seed the episode's draws (4 N + n: its rate and its seed),
its fixed bias (5 N + n) and its first fit residual (6 N + n). The record and a zero-delay read of the same tick draw the
same numbers.
"""

from __future__ import annotations

import warp as wp

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

# The offsets of the per-tick and per-reset streams in units of the environment count.
_COMMAND_OFFSET = 2
_EPISODE_OFFSET = 4
_FIXED_BIAS_OFFSET = 5
_RESIDUAL_OFFSET = 6
_NOISE_OFFSET = 7
# The estimator's streams of one exposure (offset _STREAMS j + stream under the episode's seed) and the reset's reading.
_FRAME_STREAM = 0
_EVENT_STREAM = 1
_RESIDUAL_STREAM = 2
_LATENCY_STREAM = 3
_STREAMS = 4
_INITIAL_KEY = -1
# The columns of a frame in flight (``arrivals``) and of the delivered frame (``held``, the first eight): the pose (7),
# its exposure tick and its due tick (episode-relative; _EMPTY: no frame in the slot).
_STAMP = 7
_DUE = 8
_EMPTY = -1.0
# The episode seeds: [0, 2^24), exact in the float32 episode state (sensor_model.SensorModelAction.capture_episode).
EPISODE_SEEDS = 16777216
# The estimator's tracking states (``tracking_state``).
FREE = 0
HIDDEN = 1
RELOCK = 2
FITTING = 3
# The critic's context columns (sensor_model.SENSOR_CONTEXT_COLUMNS): the delivered object pose's age, then the hold
# mask.
_CONTEXT_AGE_COLUMN = 15
_CONTEXT_HOLD_COLUMN = 16


@wp.func
def _quat_mul(a: wp.vec4, b: wp.vec4):
    """Hamilton product a (x) b of two (x, y, z, w) quaternions, evaluated left to right."""
    ax, ay, az, aw = a[0], a[1], a[2], a[3]
    bx, by, bz, bw = b[0], b[1], b[2], b[3]
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    w = aw * bw - ax * bx - ay * by - az * bz
    return wp.vec4(x, y, z, w)


@wp.func
def _quat_rotation_vector(q: wp.vec4):
    """The rotation vector of an (x, y, z, w) quaternion (the shorter rotation); exactly zero for the identity."""
    sign = 1.0
    if q[3] < 0.0:
        sign = -1.0
    x = sign * q[0]
    y = sign * q[1]
    z = sign * q[2]
    w = sign * q[3]
    s = wp.sqrt(x * x + y * y + z * z)
    if s == 0.0:
        return wp.vec3(0.0, 0.0, 0.0)
    k = 2.0 * wp.atan2(s, w) / s
    return wp.vec3(x * k, y * k, z * k)


@wp.func
def _bias_position(bias: wp.array2d(dtype=float), n: int):
    return wp.vec3(bias[n, 0], bias[n, 1], bias[n, 2])


@wp.func
def _bias_quat(bias: wp.array2d(dtype=float), n: int):
    return wp.vec4(bias[n, 3], bias[n, 4], bias[n, 5], bias[n, 6])


@wp.func
def _compose(fixed_position: wp.vec3, fixed_quat: wp.vec4, residual_position: wp.vec3, residual_quat: wp.vec4):
    """The episode's current world-frame bias: the fit residual after the fixed part (position f_p + r_p, rotation
    q_r (x) q_f); exactly the identity for two identities."""
    return (wp.vec3(fixed_position[0] + residual_position[0], fixed_position[1] + residual_position[1],
                    fixed_position[2] + residual_position[2]), _quat_mul(residual_quat, fixed_quat))


@wp.func
def _frame(object_pose: wp.array2d(dtype=float), bias_position: wp.vec3, bias_quat: wp.vec4, n: int,
           position_std: float, rotation_max: float, seed: int, key: int):
    """The estimator frame of environment n's true object pose: (position (vec3), orientation (vec4)) with this bias and
    the jitter of the stream (seed, key): the position's per axis N(0, position_std^2), the orientation's a rotation of
    an angle uniform in [-rotation_max, rotation_max] about an isotropic unit axis (a normalised N(0, I) direction;
    SimToolReal's sample_delta_quat_xyzw without its positive-octant axis); exactly the identity for rotation_max 0."""
    state = wp.rand_init(seed, key)
    # The dropout draw comes first in every frame stream (read by _kept); the jitter after it.
    wp.randf(state)
    jx = position_std * wp.randn(state)
    jy = position_std * wp.randn(state)
    jz = position_std * wp.randn(state)
    jitter = wp.vec4(0.0, 0.0, 0.0, 1.0)
    if rotation_max > 0.0:
        ax = wp.randn(state)
        ay = wp.randn(state)
        az = wp.randn(state)
        axis_norm = wp.max(wp.sqrt(ax * ax + ay * ay + az * az), 1.0e-12)
        angle = rotation_max * (2.0 * wp.randf(state) - 1.0)
        s = wp.sin(0.5 * angle)
        jitter = wp.vec4(ax / axis_norm * s, ay / axis_norm * s, az / axis_norm * s, wp.cos(0.5 * angle))
    position = wp.vec3(object_pose[n, 0] + bias_position[0] + jx, object_pose[n, 1] + bias_position[1] + jy,
                       object_pose[n, 2] + bias_position[2] + jz)
    true_quat = wp.vec4(object_pose[n, 3], object_pose[n, 4], object_pose[n, 5], object_pose[n, 6])
    orientation = _quat_mul(jitter, _quat_mul(bias_quat, true_quat))
    return position, orientation


@wp.func
def _kept(seed: int, key: int, dropout: float):
    """Whether the exposure of the stream (seed, key) survives the dropout (its stream's first draw)."""
    state = wp.rand_init(seed, key)
    return not (wp.randf(state) < dropout)


@wp.func
def _exposure_index(tick: wp.int64, start: wp.int64, phase: int, period: int):
    """The episode-relative frame index j of the exposure at ``tick``; -1: no exposure then."""
    offset = tick - start - wp.int64(phase)
    if offset < wp.int64(0):
        return -1
    if offset % wp.int64(period) != wp.int64(0):
        return -1
    return int(offset // wp.int64(period))


@wp.func
def _frame_key(tick: wp.int64, start: wp.int64, j: int):
    """The jitter stream of the exposure j: an exposure on the reset's tick (frame 0 at phase 0) is the reset's reading
    itself (one realization of the pose, the user 11-30), every other exposure its own frame stream."""
    if tick == start:
        return _INITIAL_KEY
    return _STREAMS * j + _FRAME_STREAM


@wp.func
def _latency(base: int, seed: int, j: int, jitter: int, low: int, high: int):
    """The exposure j's delivery delay [ticks]: the episode's base delay plus the jitter U1 - U2 (U1, U2 independent
    uniform on {0..jitter}, the stream (seed, _STREAMS j + _LATENCY_STREAM)) where that lies in [low, high], else the
    base."""
    if jitter <= 0:
        return base
    state = wp.rand_init(seed, _STREAMS * j + _LATENCY_STREAM)
    u1 = wp.randi(state, 0, jitter + 1)
    u2 = wp.randi(state, 0, jitter + 1)
    delay = base + u1 - u2
    if delay < low or delay > high:
        delay = base
    return delay


@wp.func
def _store(target: wp.array2d(dtype=float), n: int, position: wp.vec3, orientation: wp.vec4):
    for k in range(3):
        target[n, k] = position[k]
    for k in range(4):
        target[n, 3 + k] = orientation[k]


@wp.func
def _store_arrival(arrivals: wp.array3d(dtype=float), row: int, n: int, position: wp.vec3, orientation: wp.vec4,
                   stamp: wp.int64, due: wp.int64):
    """A published frame in flight: its pose, exposure tick and due tick (episode-relative) in its due tick's slot."""
    for k in range(3):
        arrivals[row, n, k] = position[k]
    for k in range(4):
        arrivals[row, n, 3 + k] = orientation[k]
    arrivals[row, n, _STAMP] = float(stamp)
    arrivals[row, n, _DUE] = float(due)


@wp.func
def _empty_arrival(arrivals: wp.array3d(dtype=float), row: int, n: int):
    """An emptied slot (consumed, or cleared by a reset): no frame, and no payload either - its pose and stamp 0, so a
    consumed or abandoned frame's values (a NaN pose in flight before a reset) never reach a captured episode state
    (Codex review of 9152564d2, item 1: the continuation pool admits only finite states)."""
    for k in range(_DUE):
        arrivals[row, n, k] = 0.0
    arrivals[row, n, _DUE] = _EMPTY


@wp.func
def _exposure(
    outage_on: int,
    tick: wp.int64,
    j: int,
    seed: int,
    kept: bool,
    period: int,
    physics_dt: float,
    rate: float,
    long_probability: float,
    short_low: int,
    short_high: int,
    long_low: int,
    long_high: int,
    registration_frames: int,
    relock_exposures: int,
    fit_low_ticks: float,
    fit_high_ticks: float,
    state: int,
    gap_left: int,
    missed: int,
    requested: int,
    relocks: int,
    fit_ticks: int,
    fit_end: wp.int64,
):
    """The estimator's transition at the exposure j (tick ``tick``; ``kept``: not removed by the dropout) from its
    tracking state (nothing is written): whether the exposure is published, whether it is a registration's refined frame
    (a new fit residual from it on), and the new state, hidden exposures left, missed exposures, registration request,
    usable exposures since the gap, the gap's fit duration [ticks] and the fit's end tick (valid in FITTING). Without
    ``outage_on``: every usable exposure is published."""
    publish = False
    registered = False
    new_state = state
    new_left = gap_left
    new_missed = missed
    new_requested = requested
    new_relocks = relocks
    new_fit_ticks = fit_ticks
    new_fit_end = fit_end
    if outage_on == 0:
        publish = kept
    else:
        if new_state == FREE:
            # The onset and the gap's draws, keyed by the episode and the exposure.
            events = wp.rand_init(seed, _STREAMS * j + _EVENT_STREAM)
            onset = wp.randf(events) < 1.0 - wp.exp(-rate * float(period) * physics_dt)
            long_gap = wp.randf(events) < long_probability
            short_frames = wp.randi(events, short_low, short_high + 1)
            long_frames = wp.randi(events, long_low, long_high + 1)
            fit = int(fit_low_ticks + (fit_high_ticks - fit_low_ticks) * wp.randf(events) + 0.5)
            if onset:
                new_state = HIDDEN
                new_left = short_frames
                if long_gap:
                    new_left = long_frames
                new_missed = 0
                new_requested = 0
                new_relocks = 0
                new_fit_ticks = fit
            else:
                publish = kept
        if new_state == HIDDEN:
            # The onset exposure is the gap's first hidden one.
            new_missed = new_missed + 1
            new_left = new_left - 1
            if new_missed == registration_frames:
                new_requested = 1
            if new_left <= 0:
                new_state = RELOCK
                new_relocks = 0
        elif new_state == RELOCK:
            if kept:
                new_relocks = new_relocks + 1
                if new_relocks >= relock_exposures:
                    if new_requested != 0:
                        new_state = FITTING
                        new_fit_end = tick + wp.int64(new_fit_ticks)
                    else:
                        new_state = FREE
                        publish = True
        elif new_state == FITTING:
            if kept and tick >= new_fit_end:
                new_state = FREE
                new_requested = 0
                publish = True
                registered = True
    return publish, registered, new_state, new_left, new_missed, new_requested, new_relocks, new_fit_ticks, new_fit_end


@wp.func
def _bias_draw(seed: int, offset: int, radius: float, angle_max: float):
    """A world-frame bias: translation uniform in the ball of ``radius``, rotation of an angle uniform in [0, angle_max]
    about a uniform axis. (position (vec3), (x, y, z, w) rotation (vec4)); the identity when both bounds are zero."""
    if radius <= 0.0 and angle_max <= 0.0:
        return wp.vec3(0.0, 0.0, 0.0), wp.vec4(0.0, 0.0, 0.0, 1.0)
    state = wp.rand_init(seed, offset)
    dx = wp.randn(state)
    dy = wp.randn(state)
    dz = wp.randn(state)
    norm = wp.max(wp.sqrt(dx * dx + dy * dy + dz * dz), 1.0e-12)
    distance = radius * wp.pow(wp.randf(state), 1.0 / 3.0)
    ax = wp.randn(state)
    ay = wp.randn(state)
    az = wp.randn(state)
    axis_norm = wp.max(wp.sqrt(ax * ax + ay * ay + az * az), 1.0e-12)
    ax = ax / axis_norm
    ay = ay / axis_norm
    az = az / axis_norm
    angle = angle_max * wp.randf(state)
    s = wp.sin(0.5 * angle)
    position = wp.vec3(dx / norm * distance, dy / norm * distance, dz / norm * distance)
    return position, wp.vec4(ax * s, ay * s, az * s, wp.cos(0.5 * angle))


@wp.func
def _store_bias(bias: wp.array2d(dtype=float), bias_rotation: wp.array2d(dtype=float), n: int, position: wp.vec3,
                orientation: wp.vec4):
    """The episode's current (composed) bias and its rotation vector."""
    _store(bias, n, position, orientation)
    rotation = _quat_rotation_vector(orientation)
    for k in range(3):
        bias_rotation[n, k] = rotation[k]


@wp.kernel
def _record(
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    body_pose: wp.array3d(dtype=float),
    body_vel: wp.array3d(dtype=float),
    palm: int,
    end_effector: int,
    object_pose: wp.array2d(dtype=float),
    proprio_ring: wp.array3d(dtype=float),
    proprio_row: int,
    proprio_on: int,
    start: wp.array(dtype=wp.int64),
    period: wp.array(dtype=wp.int32),
    phase: wp.array(dtype=wp.int32),
    episode_seed: wp.array(dtype=wp.int32),
    fixed_bias: wp.array2d(dtype=float),
    residual: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    position_std: float,
    rotation_max: float,
    dropout: float,
    object_delay: wp.array(dtype=wp.int32),
    delay_jitter: int,
    delay_low: int,
    delay_high: int,
    bias_rotation: wp.array2d(dtype=float),
    tick: wp.int64,
    held: wp.array2d(dtype=float),
    arrivals: wp.array3d(dtype=float),
    object_on: int,
    outage_on: int,
    physics_dt: float,
    rate: wp.array(dtype=float),
    long_probability: float,
    short_low: int,
    short_high: int,
    long_low: int,
    long_high: int,
    registration_frames: int,
    relock_exposures: int,
    fit_low_ticks: float,
    fit_high_ticks: float,
    residual_radius: float,
    residual_angle: float,
    tracking: wp.array(dtype=wp.int32),
    gap_left: wp.array(dtype=wp.int32),
    gap_missed: wp.array(dtype=wp.int32),
    requested: wp.array(dtype=wp.int32),
    relocks: wp.array(dtype=wp.int32),
    fit_ticks: wp.array(dtype=wp.int32),
    fit_end: wp.array(dtype=wp.int64),
    outage_active: wp.array(dtype=float),
):
    n = wp.tid()
    if proprio_on != 0:
        joints = joint_pos.shape[1]
        for j in range(joints):
            proprio_ring[proprio_row, n, j] = joint_pos[n, j]
            proprio_ring[proprio_row, n, joints + j] = joint_vel[n, j]
        for k in range(7):
            proprio_ring[proprio_row, n, 2 * joints + k] = body_pose[n, palm, k]
        for k in range(6):
            proprio_ring[proprio_row, n, 2 * joints + 7 + k] = body_vel[n, palm, k]
        if end_effector >= 0:
            for k in range(7):
                proprio_ring[proprio_row, n, 2 * joints + 13 + k] = body_pose[n, end_effector, k]
    if object_on == 0:
        return
    s = start[n]
    seed = episode_seed[n]
    if tick == s:
        # The reset's reading: the first measured pose with the episode's bias, exposed at the start, delivered at once.
        p0, q0 = _frame(object_pose, _bias_position(bias, n), _bias_quat(bias, n), n, position_std, rotation_max, seed,
                        _INITIAL_KEY)
        _store(held, n, p0, q0)
        held[n, _STAMP] = 0.0
    # The frame due now arrives unless the delivered one is newer; its slot is emptied.
    row = int(tick % wp.int64(arrivals.shape[0]))
    if arrivals[row, n, _DUE] == float(tick - s):
        if arrivals[row, n, _STAMP] >= held[n, _STAMP]:
            for k in range(8):
                held[n, k] = arrivals[row, n, k]
        _empty_arrival(arrivals, row, n)
    frame = _exposure_index(tick, s, phase[n], period[n])
    if frame >= 0:
        kept = _kept(seed, _STREAMS * frame + _FRAME_STREAM, dropout)
        publish, registered, state, left, missed, request, relock, ticks, end = _exposure(
            outage_on, tick, frame, seed, kept, period[n], physics_dt, rate[n], long_probability, short_low, short_high,
            long_low, long_high, registration_frames, relock_exposures, fit_low_ticks, fit_high_ticks, tracking[n],
            gap_left[n], gap_missed[n], requested[n], relocks[n], fit_ticks[n], fit_end[n])
        tracking[n] = state
        gap_left[n] = left
        gap_missed[n] = missed
        requested[n] = request
        relocks[n] = relock
        fit_ticks[n] = ticks
        fit_end[n] = end
        if registered:
            # The registration's new fit residual: the episode's bias from its refined frame on.
            rp, rq = _bias_draw(seed, _STREAMS * frame + _RESIDUAL_STREAM, residual_radius, residual_angle)
            _store(residual, n, rp, rq)
            bp, bq = _compose(_bias_position(fixed_bias, n), _bias_quat(fixed_bias, n), rp, rq)
            _store_bias(bias, bias_rotation, n, bp, bq)
        if publish:
            # The frame frozen at its exposure; delivered now (delay 0: the newest exposure) or in its due tick's slot.
            p, q = _frame(object_pose, _bias_position(bias, n), _bias_quat(bias, n), n, position_std, rotation_max,
                          seed, _frame_key(tick, s, frame))
            delay = _latency(object_delay[n], seed, frame, delay_jitter, delay_low, delay_high)
            if delay == 0:
                _store(held, n, p, q)
                held[n, _STAMP] = float(tick - s)
            else:
                due = tick + wp.int64(delay)
                _store_arrival(arrivals, int(due % wp.int64(arrivals.shape[0])), n, p, q, tick - s, due - s)
        flag = 0.0
        if state != FREE:
            flag = 1.0
        outage_active[n] = flag


@wp.kernel
def _read(
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    body_pose: wp.array3d(dtype=float),
    body_vel: wp.array3d(dtype=float),
    palm: int,
    end_effector: int,
    object_pose: wp.array2d(dtype=float),
    proprio_ring: wp.array3d(dtype=float),
    proprio_delay: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int64),
    period: wp.array(dtype=wp.int32),
    phase: wp.array(dtype=wp.int32),
    episode_seed: wp.array(dtype=wp.int32),
    fixed_bias: wp.array2d(dtype=float),
    residual: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    position_std: float,
    rotation_max: float,
    dropout: float,
    object_delay: wp.array(dtype=wp.int32),
    delay_jitter: int,
    delay_low: int,
    delay_high: int,
    tick_seed: int,
    count: wp.int64,
    held: wp.array2d(dtype=float),
    arrivals: wp.array3d(dtype=float),
    object_on: int,
    hand_joint: wp.array(dtype=wp.int32),
    position_noise_std: float,
    velocity_noise_std: float,
    outage_on: int,
    physics_dt: float,
    rate: wp.array(dtype=float),
    long_probability: float,
    short_low: int,
    short_high: int,
    long_low: int,
    long_high: int,
    registration_frames: int,
    relock_exposures: int,
    fit_low_ticks: float,
    fit_high_ticks: float,
    residual_radius: float,
    residual_angle: float,
    tracking: wp.array(dtype=wp.int32),
    gap_left: wp.array(dtype=wp.int32),
    gap_missed: wp.array(dtype=wp.int32),
    requested: wp.array(dtype=wp.int32),
    relocks: wp.array(dtype=wp.int32),
    fit_ticks: wp.array(dtype=wp.int32),
    fit_end: wp.array(dtype=wp.int64),
    age_max: float,
    out_joint_pos: wp.array2d(dtype=float),
    out_joint_vel: wp.array2d(dtype=float),
    out_palm_pose: wp.array2d(dtype=float),
    out_palm_vel: wp.array2d(dtype=float),
    out_end_effector_pose: wp.array2d(dtype=float),
    out_object_pose: wp.array2d(dtype=float),
    out_object_age: wp.array2d(dtype=float),
):
    """The actor's measured state at the observation after ``count`` recorded ticks: the proprioception of tick
    max(count - delay, start) (with the end effector's pose where ``end_effector`` names a body), its hand joints
    (``hand_joint`` != 0) with this observation's reading noise, and the object pose delivered then with its age [s]
    (the observation's tick minus the pose's exposure tick, clipped to [0, ``age_max``]): the record of tick ``count``
    (which follows) previewed, nothing written."""
    n = wp.tid()
    s = start[n]
    joints = joint_pos.shape[1]
    tick = count - wp.int64(proprio_delay[n])
    if tick < s:
        tick = s
    if tick >= count:
        for j in range(joints):
            out_joint_pos[n, j] = joint_pos[n, j]
            out_joint_vel[n, j] = joint_vel[n, j]
        for k in range(7):
            out_palm_pose[n, k] = body_pose[n, palm, k]
        for k in range(6):
            out_palm_vel[n, k] = body_vel[n, palm, k]
        if end_effector >= 0:
            for k in range(7):
                out_end_effector_pose[n, k] = body_pose[n, end_effector, k]
    else:
        row = int(tick % wp.int64(proprio_ring.shape[0]))
        for j in range(joints):
            out_joint_pos[n, j] = proprio_ring[row, n, j]
            out_joint_vel[n, j] = proprio_ring[row, n, joints + j]
        for k in range(7):
            out_palm_pose[n, k] = proprio_ring[row, n, 2 * joints + k]
        for k in range(6):
            out_palm_vel[n, k] = proprio_ring[row, n, 2 * joints + 7 + k]
        if end_effector >= 0:
            for k in range(7):
                out_end_effector_pose[n, k] = proprio_ring[row, n, 2 * joints + 13 + k]
    if position_noise_std > 0.0 or velocity_noise_std > 0.0:
        # The hand joint encoders' reading noise, fresh at every observation (zero-mean Gaussian per joint).
        state = wp.rand_init(tick_seed, _NOISE_OFFSET * start.shape[0] + n)
        for j in range(joints):
            if hand_joint[j] != 0:
                position_noise = position_noise_std * wp.randn(state)
                velocity_noise = velocity_noise_std * wp.randn(state)
                if position_noise_std > 0.0:
                    out_joint_pos[n, j] = out_joint_pos[n, j] + position_noise
                if velocity_noise_std > 0.0:
                    out_joint_vel[n, j] = out_joint_vel[n, j] + velocity_noise
    if object_on == 0:
        for k in range(7):
            out_object_pose[n, k] = object_pose[n, k]
        out_object_age[n, 0] = 0.0
        return
    seed = episode_seed[n]
    # The delivered pose and its exposure tick (relative to the episode's start): the held one, at an episode's first
    # observation the reset's reading (the record of the start follows).
    stamp = wp.int64(0)
    if count == s:
        p0, q0 = _frame(object_pose, _bias_position(bias, n), _bias_quat(bias, n), n, position_std, rotation_max, seed,
                        _INITIAL_KEY)
        _store(out_object_pose, n, p0, q0)
    else:
        for k in range(7):
            out_object_pose[n, k] = held[n, k]
        stamp = wp.int64(held[n, _STAMP])
    # The frame due at this tick, unless the delivered one is newer.
    row = int(count % wp.int64(arrivals.shape[0]))
    if arrivals[row, n, _DUE] == float(count - s):
        arrived = wp.int64(arrivals[row, n, _STAMP])
        if arrived >= stamp:
            for k in range(7):
                out_object_pose[n, k] = arrivals[row, n, k]
            stamp = arrived
    # This tick's own exposure at delay 0, with the record's numbers and transition (written by the record).
    frame = _exposure_index(count, s, phase[n], period[n])
    if frame >= 0:
        if _latency(object_delay[n], seed, frame, delay_jitter, delay_low, delay_high) == 0:
            kept = _kept(seed, _STREAMS * frame + _FRAME_STREAM, dropout)
            publish, registered, next_state, next_left, next_missed, next_request, next_relock, next_ticks, next_end = (
                _exposure(
                outage_on, count, frame, seed, kept, period[n], physics_dt, rate[n], long_probability, short_low,
                short_high, long_low, long_high, registration_frames, relock_exposures, fit_low_ticks, fit_high_ticks,
                tracking[n], gap_left[n], gap_missed[n], requested[n], relocks[n], fit_ticks[n], fit_end[n]))
            if publish:
                bias_position = _bias_position(bias, n)
                bias_quat = _bias_quat(bias, n)
                if registered:
                    rp, rq = _bias_draw(seed, _STREAMS * frame + _RESIDUAL_STREAM, residual_radius, residual_angle)
                    cp, cq = _compose(_bias_position(fixed_bias, n), _bias_quat(fixed_bias, n), rp, rq)
                    bias_position = cp
                    bias_quat = cq
                p, q = _frame(object_pose, bias_position, bias_quat, n, position_std, rotation_max, seed,
                              _frame_key(count, s, frame))
                _store(out_object_pose, n, p, q)
                stamp = count - s
    age = float(count - s - stamp) * physics_dt
    out_object_age[n, 0] = wp.min(wp.max(age, 0.0), age_max)


@wp.kernel
def _hand_fifo(
    target: wp.array2d(dtype=float),
    feedforward: wp.array2d(dtype=float),
    ring: wp.array3d(dtype=float),
    pre: wp.array2d(dtype=float),
    sent: wp.array2d(dtype=float),
    miss: wp.array(dtype=wp.int32),
    hold_mask: wp.array2d(dtype=float),
    delay: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int64),
    tick: wp.int64,
    out_target: wp.array2d(dtype=float),
    out_feedforward: wp.array2d(dtype=float),
):
    """Tick ``tick``: the sent joint target and feed-forward (the held ones, or the last sent ones of a held joint or a
    missed control step) enter the per-tick ring; the actuator receives the ones sent ``delay`` ticks earlier, or the
    pre-episode command while that tick precedes the episode."""
    n, j = wp.tid()
    joints = target.shape[1]
    if miss[n] == 0 and hold_mask[n, j] == 0.0:
        sent[n, j] = target[n, j]
        sent[n, joints + j] = feedforward[n, j]
    length = wp.int64(ring.shape[0])
    ring[int(tick % length), n, j] = sent[n, j]
    ring[int(tick % length), n, joints + j] = sent[n, joints + j]
    source = tick - wp.int64(delay[n])
    if source < start[n]:
        out_target[n, j] = pre[n, j]
        out_feedforward[n, j] = pre[n, joints + j]
    else:
        row = int(source % length)
        out_target[n, j] = ring[row, n, j]
        out_feedforward[n, j] = ring[row, n, joints + j]


@wp.kernel
def _base_fifo(
    position: wp.array2d(dtype=float),
    orientation: wp.array2d(dtype=float),
    ready: wp.array(dtype=wp.bool),
    ring: wp.array3d(dtype=float),
    pre: wp.array2d(dtype=float),
    sent: wp.array2d(dtype=float),
    miss: wp.array(dtype=wp.int32),
    delay: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int64),
    tick: wp.int64,
    out_position: wp.array2d(dtype=float),
    out_orientation: wp.array2d(dtype=float),
    out_ready: wp.array(dtype=wp.bool),
):
    """The base's Cartesian pose command and its readiness, sent (the last sent ones in a missed control step) and
    delayed by the base's own delay like ``_hand_fifo``."""
    n = wp.tid()
    if miss[n] == 0:
        for k in range(3):
            sent[n, k] = position[n, k]
        for k in range(4):
            sent[n, 3 + k] = orientation[n, k]
        flag = 0.0
        if ready[n]:
            flag = 1.0
        sent[n, 7] = flag
    length = wp.int64(ring.shape[0])
    row = int(tick % length)
    for k in range(8):
        ring[row, n, k] = sent[n, k]
    source = tick - wp.int64(delay[n])
    if source < start[n]:
        for k in range(3):
            out_position[n, k] = pre[n, k]
        for k in range(4):
            out_orientation[n, k] = pre[n, 3 + k]
        out_ready[n] = pre[n, 7] > 0.5
    else:
        read = int(source % length)
        for k in range(3):
            out_position[n, k] = ring[read, n, k]
        for k in range(4):
            out_orientation[n, k] = ring[read, n, 3 + k]
        out_ready[n] = ring[read, n, 7] > 0.5


@wp.kernel
def _arm_fifo(
    target: wp.array2d(dtype=float),
    first: int,
    ring: wp.array3d(dtype=float),
    pre: wp.array2d(dtype=float),
    sent: wp.array2d(dtype=float),
    miss: wp.array(dtype=wp.int32),
    delay: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int64),
    tick: wp.int64,
    out_target: wp.array2d(dtype=float),
    out_arrived: wp.array(dtype=wp.int32),
):
    """The FR3's control-step joint target, as the PC sends it to the robot's controller: on a control step's first
    tick (``first``) the held target is sent unless the step's command is missed (the last sent one stays); a sent
    command enters the per-tick ring flagged as new, every other tick repeats the last sent target unflagged. The
    controller receives the ring entry of ``delay`` ticks earlier (``out_arrived`` 1 where it is a newly sent
    command); before that tick reaches the episode it receives the pre-episode command - the target its ramp already
    heads for (a reset: the start joints; a restore: the snapshot's ramp end) - without an arrival, so the ramp the
    reset or restore left goes on."""
    n = wp.tid()
    joints = target.shape[1]
    flag = 0.0
    if first != 0 and miss[n] == 0:
        for j in range(joints):
            sent[n, j] = target[n, j]
        flag = 1.0
    sent[n, joints] = flag
    length = wp.int64(ring.shape[0])
    row = int(tick % length)
    for k in range(joints + 1):
        ring[row, n, k] = sent[n, k]
    source = tick - wp.int64(delay[n])
    if source < start[n]:
        for j in range(joints):
            out_target[n, j] = pre[n, j]
        out_arrived[n] = 0
    else:
        read = int(source % length)
        for j in range(joints):
            out_target[n, j] = ring[read, n, j]
        arrived = 0
        if ring[read, n, joints] > 0.5:
            arrived = 1
        out_arrived[n] = arrived


@wp.kernel
def _hand_pre(
    target: wp.array2d(dtype=float),
    feedforward: wp.array2d(dtype=float),
    start: wp.array(dtype=wp.int64),
    count: wp.int64,
    pre: wp.array2d(dtype=float),
    sent: wp.array2d(dtype=float),
    seed: int,
    miss_probability: float,
    hold_probability: float,
    hold_joints: int,
    hold_steps_low: int,
    hold_steps_high: int,
    miss: wp.array(dtype=wp.int32),
    hold_mask: wp.array2d(dtype=float),
    hold_left: wp.array(dtype=wp.int32),
):
    """A control step begins (before the hand composes its command). Before an episode's first command (start == count):
    the command its reset or restore left held is the pre-episode and the last sent command. Then the step's command
    events: the whole-command miss, and the hand hold (continued, ended, or started on joints drawn without
    replacement)."""
    n = wp.tid()
    joints = target.shape[1]
    if start[n] == count:
        for j in range(joints):
            pre[n, j] = target[n, j]
            pre[n, joints + j] = feedforward[n, j]
            sent[n, j] = target[n, j]
            sent[n, joints + j] = feedforward[n, j]
    state = wp.rand_init(seed, _COMMAND_OFFSET * start.shape[0] + n)
    missed = wp.randf(state) < miss_probability
    begins = wp.randf(state) < hold_probability
    steps = wp.randi(state, hold_steps_low, hold_steps_high + 1)
    if missed:
        miss[n] = 1
    else:
        miss[n] = 0
    left = hold_left[n]
    if left > 0:
        hold_left[n] = left - 1
    else:
        for j in range(joints):
            hold_mask[n, j] = 0.0
        if begins:
            hold_left[n] = steps - 1
            for k in range(hold_joints):
                pick = wp.randi(state, 0, joints - k)
                seen = int(0)
                for j in range(joints):
                    if hold_mask[n, j] == 0.0:
                        if seen == pick:
                            hold_mask[n, j] = 1.0
                        seen += 1


@wp.kernel
def _base_pre(position: wp.array2d(dtype=float), orientation: wp.array2d(dtype=float), ready: wp.array(dtype=wp.bool),
              start: wp.array(dtype=wp.int64), count: wp.int64, pre: wp.array2d(dtype=float),
              sent: wp.array2d(dtype=float)):
    """Before an episode's first command: the pose command its reset or restore left held is the pre-episode and the
    last sent command."""
    n = wp.tid()
    if start[n] == count:
        for k in range(3):
            pre[n, k] = position[n, k]
        for k in range(4):
            pre[n, 3 + k] = orientation[n, k]
        flag = 0.0
        if ready[n]:
            flag = 1.0
        pre[n, 7] = flag
        for k in range(8):
            sent[n, k] = pre[n, k]


@wp.kernel
def _arm_pre(target: wp.array2d(dtype=float), start: wp.array(dtype=wp.int64), count: wp.int64,
             pre: wp.array2d(dtype=float), sent: wp.array2d(dtype=float)):
    """Before an episode's first command: the controller's target as its reset or restore left it (``target``, the ramp
    end) is the pre-episode and the last sent command."""
    n = wp.tid()
    if start[n] == count:
        joints = target.shape[1]
        for j in range(joints):
            pre[n, j] = target[n, j]
            sent[n, j] = target[n, j]
        sent[n, joints] = 0.0


@wp.kernel
def _episode_begin(
    ids: wp.array(dtype=wp.int64),
    seed: int,
    count: wp.int64,
    fixed_radius: float,
    fixed_angle: float,
    residual_radius: float,
    residual_angle: float,
    rate_low: float,
    rate_high: float,
    start: wp.array(dtype=wp.int64),
    episode_seed: wp.array(dtype=wp.int32),
    fixed_bias: wp.array2d(dtype=float),
    residual: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    bias_rotation: wp.array2d(dtype=float),
    rate: wp.array(dtype=float),
    tracking: wp.array(dtype=wp.int32),
    gap_left: wp.array(dtype=wp.int32),
    gap_missed: wp.array(dtype=wp.int32),
    requested: wp.array(dtype=wp.int32),
    relocks: wp.array(dtype=wp.int32),
    fit_ticks: wp.array(dtype=wp.int32),
    fit_end: wp.array(dtype=wp.int64),
    outage_active: wp.array(dtype=float),
    miss: wp.array(dtype=wp.int32),
    hold_mask: wp.array2d(dtype=float),
    hold_left: wp.array(dtype=wp.int32),
    arrivals: wp.array3d(dtype=float),
):
    """An episode starts at tick ``count`` (a reset; a restore follows its reset): its fixed bias and first fit residual
    (their composition the current bias), its gap onset rate and its own seed, and the cleared event state (the
    estimator tracking; the fit's end valid only while fitting; no frame in flight)."""
    i = wp.tid()
    n = int(ids[i])
    envs = start.shape[0]
    start[n] = count
    fp, fq = _bias_draw(seed, _FIXED_BIAS_OFFSET * envs + n, fixed_radius, fixed_angle)
    _store(fixed_bias, n, fp, fq)
    rp, rq = _bias_draw(seed, _RESIDUAL_OFFSET * envs + n, residual_radius, residual_angle)
    _store(residual, n, rp, rq)
    bp, bq = _compose(fp, fq, rp, rq)
    _store_bias(bias, bias_rotation, n, bp, bq)
    state = wp.rand_init(seed, _EPISODE_OFFSET * envs + n)
    rate[n] = rate_low + (rate_high - rate_low) * wp.randf(state)
    episode_seed[n] = wp.randi(state, 0, EPISODE_SEEDS)
    tracking[n] = FREE
    gap_left[n] = 0
    gap_missed[n] = 0
    requested[n] = 0
    relocks[n] = 0
    fit_ticks[n] = 0
    fit_end[n] = count
    outage_active[n] = 0.0
    miss[n] = 0
    hold_left[n] = 0
    for j in range(hold_mask.shape[1]):
        hold_mask[n, j] = 0.0
    for row in range(arrivals.shape[0]):
        _empty_arrival(arrivals, row, n)


@wp.kernel
def _context(
    hand_delay: wp.array(dtype=wp.int32),
    arm_delay: wp.array(dtype=wp.int32),
    proprio_delay: wp.array(dtype=wp.int32),
    object_delay: wp.array(dtype=wp.int32),
    steps: float,
    bias: wp.array2d(dtype=float),
    bias_rotation: wp.array2d(dtype=float),
    position_scale: float,
    rotation_scale: float,
    period: wp.array(dtype=wp.int32),
    phase: wp.array(dtype=wp.int32),
    rate: wp.array(dtype=float),
    outage_active: wp.array(dtype=float),
    miss: wp.array(dtype=wp.int32),
    age: wp.array2d(dtype=float),
    hold_mask: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
):
    """The critic's sensing context (sensor_model.SENSOR_CONTEXT_COLUMNS) of every environment: ``age`` is this
    observation's delivered object pose age (``_read``'s ``out_object_age``)."""
    n = wp.tid()
    out[n, 0] = float(hand_delay[n]) / steps
    out[n, 1] = float(arm_delay[n]) / steps
    out[n, 2] = float(proprio_delay[n]) / steps
    out[n, 3] = float(object_delay[n]) / steps
    for k in range(3):
        out[n, 4 + k] = bias[n, k] / position_scale
        out[n, 7 + k] = bias_rotation[n, k] / rotation_scale
    out[n, 10] = float(period[n]) / steps
    out[n, 11] = float(phase[n]) / steps
    out[n, 12] = rate[n]
    out[n, 13] = outage_active[n]
    out[n, 14] = float(miss[n])
    out[n, _CONTEXT_AGE_COLUMN] = age[n, 0]
    for j in range(hold_mask.shape[1]):
        out[n, _CONTEXT_HOLD_COLUMN + j] = hold_mask[n, j]


__all__ = ["EPISODE_SEEDS", "FITTING", "FREE", "HIDDEN", "RELOCK", "_arm_fifo", "_arm_pre", "_base_fifo", "_base_pre",
           "_context", "_episode_begin", "_hand_fifo", "_hand_pre", "_read", "_record"]
