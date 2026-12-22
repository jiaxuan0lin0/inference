"""AdjustOnTable's episode metrics at a reset in three Warp launches (2026-12-18).

The torch steps (TaskStateTracker._record_episode_metrics with _hand_over_limit_episode_metrics, the feedforward fight's
metrics and AdjustOnTableTaskState._stage_episode_metrics) gather about 130 per-episode quantities of the ending
environments one tensor operation at a time (several hundred launches per reset), then stack them for the per-target
accumulator. Here:

1. ``_episode_rows``: one thread per ending episode writes every quantity into a row of an (episodes, K) float32
   matrix (the quantity indices ``Q_*`` and the families after them);
2. ``_episode_scalars``: one thread per logged scalar reduces its column over the episodes - a mean, the fight's pooled
   rates and shares with their sampled count (EpisodePair: the phase may not have been sampled), a constant;
3. TargetEpisodeMetrics' fused add (core/rl/target_episode_kernel.py) of the per-target columns.

The names, their order and the irrelevant-word filter are the torch path's (built once from the same lists). Each
quantity is the torch step's elementwise result bit for bit (bool and integer columns convert exactly; divisions,
products and the float32 scalars as PyTorch rounds them; no FMA contraction; the row means over the finger nodes and
chains in ATen's lane order). The scalar means and the pooled sums add the episodes in another order than ATen's
reduction (the accepted reduction-order tolerance): equal for bool / integer columns, within float32 rounding for the
others; the per-target float64 sums within float64 rounding (atomics, as index_add_).
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.robots.sharpa_common import SHARPA_JOINT_NAMES
from manipulation.tensor_rows import row_index
from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import f32, lanes16, reciprocal_f32, torch_tree16_t
from manipulation.tasks.functional_grasping.core.rl.episode_metrics import EpisodePair
from manipulation.tasks.functional_grasping.core.rl.target_episode_kernel import TargetRowsLaunch
from manipulation.tasks.functional_grasping.core.sensing.feedforward_fight import FIGHT_PHASES
from manipulation.tasks.functional_grasping.core.sensing.hand_command_over_limit import HAND_OVER_LIMIT_METRIC_JOINTS
from manipulation.tasks.functional_grasping.core.sensing.possession import POSSESSION_MIN_FINGERS

wp.set_module_options({"enable_backward": False, "fuse_fp": False})

# Quantities: the fixed ones, then the families from offsets the launch passes.
(Q_POS, Q_WRIST, Q_PALM6, Q_ROT, Q_HAND_RMS, Q_HAND_MAX, Q_NODE_WAY_MAX, Q_NODE_ANGLE_MAX, Q_NODE_WAY_MEAN,
 Q_CHAIN_MEAN, Q_CHAIN_MAX, Q_FINGERTIP, Q_CONTACT_READY, Q_ESTABLISHED, Q_PHYS_STABLE, Q_BLEND, Q_FULL, Q_REL_HEIGHT,
 Q_THUMB, Q_THUMB_FREE, Q_OOB, Q_ENDED_FINAL, Q_BEST_SE3, Q_BEST_HAND, Q_TARGET_ACTIVE, Q_CLEARANCE, Q_OT_FORCE,
 Q_OT_CONTACT, Q_OT_IMPULSE, Q_HOL_TORQUE_J, Q_HOL_TORQUE_J_POST, Q_HOL_RANGE_J, Q_INIT_POS, Q_INIT_ROT, Q_FIXED_FINAL,
 Q_FIXED_FINAL_ALT, Q_LIFTED, Q_FINAL_BANDS, Q_LIFT_OFF, Q_LIFT_NO_SUCCESS, Q_RISE_CMD, Q_OFF_TABLE_END, Q_CARRIED,
 Q_BEST_RISE, Q_HEIGHT_ERR_END, Q_CONTIGUOUS, Q_START_TIME, Q_AFTER_START, Q_MAX_TILT, Q_HEIGHT_BAND, Q_TWO_WITNESS,
 Q_WRONG_ANY, Q_EPISODE_STEPS, Q_H0, Q_H, Q_PAID, Q_SOURCE, Q_AT_ZERO, Q_TABLE_DURATION, Q_TABLE_IMPULSE, Q_TABLE_PEAK,
 Q_OBJECT_PEAK, Q_TABLE_EVENTS, Q_CONTACT_FRACTION, Q_QUALIFIED, Q_BEST_CR_QUALITY, Q_BEST_GC_QUALITY,
 Q_STABLE_FRACTION, Q_STABLE, Q_ELIGIBLE, Q_HOL_TORQUE_SHARE_ROW, Q_HOL_RANGE_SHARE_ROW, Q_HOL_FF_RANGE_J,
 Q_HOL_FF_SHARE_ROW, Q_BIAS_J, Q_BIAS_SHARE, Q_BIAS_UNSUP, Q_WARN, Q_WARN_UNSUP, Q_FINGER_UNSUP, Q_POSSESSION_COUNT,
 Q_TABLE_CLEAR, Q_BEST_HOLD, Q_FIXED) = range(84)
# The fight's per-phase columns (offset + FIGHT_COLUMNS x phase).
F_COST, F_RAW, F_OUTSIDE_COST, F_TIME, F_FIGHT, F_BEYOND, F_OUTSIDE, F_OVERLAP, F_FEEDFORWARD, FIGHT_COLUMNS = range(10)
# The per-joint over-limit columns (offset + JOINT_COLUMNS x metric joint).
J_TORQUE_SHARE, J_U_MAX, J_RANGE_SHARE, J_RANGE_MEAN, JOINT_COLUMNS = range(5)
# The scalar reductions.
OP_MEAN, OP_RATE, OP_SHARE, OP_COUNT, OP_CONST = range(5)
# The torch path's filter (AdjustOnTableTaskState._stage_episode_metrics): lift and drop bookkeeping is not logged.
IRRELEVANT = ("prelift", "post_lift", "postcert", "airborne", "best_lift", "drop_")

_CONSTANTS = [name for name in globals() if name.startswith(("Q_", "F_", "J_", "OP_"))]
for _name in [*_CONSTANTS, "FIGHT_COLUMNS", "JOINT_COLUMNS"]:
    globals()[_name] = wp.constant(globals()[_name])


@wp.func
def flag_t(value: wp.bool):
    if value:
        return 1.0
    return 0.0


@wp.func
def row_mean_t(x: wp.array2d(dtype=wp.float32), e: wp.int64, inverse: float):
    """``x[e].mean()`` on CUDA for a row of fewer than 32 elements: last_pow2(width) lanes (lane t: x_t + x_{t+lanes}),
    halving shuffles, times float32(1 / width)."""
    width = x.shape[1]
    lanes = int(1)
    while lanes * 2 <= width:
        lanes = lanes * 2
    acc = lanes16()
    for j in range(width):
        if j < lanes:
            acc[j] = x[e, j]
        else:
            acc[j - lanes] = acc[j - lanes] + x[e, j]
    return torch_tree16_t(acc) * inverse


@wp.func
def row_amax_t(x: wp.array2d(dtype=wp.float32), e: wp.int64):
    """``x[e].amax()``: a NaN propagates."""
    value = x[e, 0]
    for j in range(1, x.shape[1]):
        v = x[e, j]
        if wp.isnan(v) or v > value:
            if not wp.isnan(value):
                value = v
    return value


@wp.kernel
def _episode_rows(
    ids: wp.array(dtype=wp.int64),
    # The tracker's target metrics.
    position: wp.array(dtype=wp.float32), wrist: wp.array(dtype=wp.float32), palm6: wp.array(dtype=wp.float32),
    rotation: wp.array(dtype=wp.float32), hand_rms: wp.array(dtype=wp.float32), hand_max: wp.array(dtype=wp.float32),
    node_way_max: wp.array(dtype=wp.float32), node_angle_max: wp.array(dtype=wp.float32),
    node_way: wp.array2d(dtype=wp.float32), chain: wp.array2d(dtype=wp.float32),
    # The lifecycle.
    object_contact: wp.array(dtype=wp.bool), contact_ready: wp.array(dtype=wp.bool),
    established: wp.array(dtype=wp.bool), physical_stable: wp.array(dtype=wp.bool),
    target_active: wp.array(dtype=wp.bool), grasp_stable: wp.array(dtype=wp.bool),
    terminal_eligible: wp.array(dtype=wp.bool), blend: wp.array(dtype=wp.float32),
    best_target: wp.array(dtype=wp.float32), best_hand: wp.array(dtype=wp.float32),
    best_contact_ready: wp.array(dtype=wp.float32), best_confirmation: wp.array(dtype=wp.float32),
    best_hold: wp.array(dtype=wp.float32), contact_steps: wp.array(dtype=wp.int64),
    stable_steps: wp.array(dtype=wp.int64),
    # The task state.
    relative_height: wp.array(dtype=wp.float32), signature: wp.array2d(dtype=wp.bool),
    possession: wp.array(dtype=wp.bool), out_of_bounds: wp.array(dtype=wp.bool),
    clearance: wp.array(dtype=wp.float32), object_table_force: wp.array(dtype=wp.float32),
    object_table_contact: wp.array(dtype=wp.bool), object_table_impulse: wp.array(dtype=wp.float32),
    initial_position: wp.array(dtype=wp.float32), initial_rotation: wp.array(dtype=wp.float32),
    fixed_final: wp.array(dtype=wp.bool), fixed_final_alt: wp.array(dtype=wp.bool),
    final_pose_eligible: wp.array(dtype=wp.bool), side_realized: wp.array2d(dtype=wp.bool),
    wrong_forces: wp.array2d(dtype=wp.float32), matched_forces: wp.array2d(dtype=wp.float32),
    episode_length: wp.array(dtype=wp.int64),
    # The safety.
    table_duration: wp.array(dtype=wp.float32), table_impulse: wp.array(dtype=wp.float32),
    table_peak: wp.array(dtype=wp.float32), object_peak: wp.array(dtype=wp.float32),
    table_events: wp.array(dtype=wp.int64), table_contacting: wp.array(dtype=wp.bool),
    # The ladder's snapshot.
    ended_final: wp.array(dtype=wp.bool), ended_contiguous: wp.array(dtype=wp.bool),
    ended_h: wp.array(dtype=wp.int64), ended_h0: wp.array(dtype=wp.int64), ended_paid: wp.array(dtype=wp.int64),
    ended_source: wp.array(dtype=wp.int64),
    # The lift.
    lifted_off: wp.array(dtype=wp.bool), step_rise: wp.array(dtype=wp.float32),
    off_table_steps: wp.array(dtype=wp.int64), carried_share: wp.array(dtype=wp.float32),
    best_rise: wp.array(dtype=wp.float32), height_error: wp.array(dtype=wp.float32),
    events: wp.array2d(dtype=wp.float32), start_time: wp.array(dtype=wp.float32),
    lift_time: wp.array(dtype=wp.float32), max_tilt: wp.array(dtype=wp.float32),
    # The hand over-limit meter and its feedforward bias.
    torque_cost: wp.array(dtype=wp.float32), torque_cost_postlift: wp.array(dtype=wp.float32),
    range_cost: wp.array(dtype=wp.float32), ff_range_cost: wp.array(dtype=wp.float32),
    ticks: wp.array(dtype=wp.float32), steps: wp.array(dtype=wp.float32),
    torque_ticks: wp.array2d(dtype=wp.float32), range_steps: wp.array2d(dtype=wp.float32),
    ff_range_steps: wp.array2d(dtype=wp.float32), u_max: wp.array2d(dtype=wp.float32),
    range_sum: wp.array2d(dtype=wp.float32),
    bias_closed: wp.array(dtype=wp.float32), bias_step: wp.array(dtype=wp.float32),
    bias_joint_ticks: wp.array(dtype=wp.float32), bias_ticks: wp.array(dtype=wp.float32),
    bias_unsupported: wp.array(dtype=wp.float32), warning_ticks: wp.array(dtype=wp.float32),
    warning_unsupported: wp.array(dtype=wp.float32), finger_ticks: wp.array(dtype=wp.float32),
    finger_unsupported: wp.array(dtype=wp.float32),
    # The feedforward fight meter (episodes, phases).
    fight_cost: wp.array2d(dtype=wp.float32), fight_raw: wp.array2d(dtype=wp.float32),
    fight_outside_cost: wp.array2d(dtype=wp.float32), fight_time: wp.array2d(dtype=wp.float32),
    fight_steps: wp.array2d(dtype=wp.float32), fight_beyond: wp.array2d(dtype=wp.float32),
    fight_outside: wp.array2d(dtype=wp.float32), fight_overlap: wp.array2d(dtype=wp.float32),
    fight_feedforward: wp.array2d(dtype=wp.float32),
    # The best-so-far payments (episodes, terms; 0 columns without the shaping).
    paid: wp.array2d(dtype=wp.float32),
    # Constants (float32 as PyTorch converts the Python numbers).
    inverse_nodes: float, inverse_chains: float, metric_joints: wp.array(dtype=wp.int32), bias_dt: float,
    full_threshold: float, final_hold_row: wp.int64, carry_ticks: wp.int64, height_band: float,
    band_low: wp.array(dtype=wp.float32), band_high: wp.array(dtype=wp.float32), min_fingers: int,
    possession_force: float, inverse_confirm: float, inverse_stable: float,
    o_paid: int, o_side: int, o_events: int, o_bands: int, o_joints: int, o_fight: int,
    rows: wp.array2d(dtype=wp.float32),
):
    i = wp.tid()
    e = ids[i]
    rows[i, Q_POS] = position[e]
    rows[i, Q_WRIST] = wrist[e]
    rows[i, Q_PALM6] = palm6[e]
    rows[i, Q_ROT] = rotation[e]
    rows[i, Q_HAND_RMS] = hand_rms[e]
    rows[i, Q_HAND_MAX] = hand_max[e]
    rows[i, Q_NODE_WAY_MAX] = node_way_max[e]
    rows[i, Q_NODE_ANGLE_MAX] = node_angle_max[e]
    rows[i, Q_NODE_WAY_MEAN] = row_mean_t(node_way, e, inverse_nodes)
    rows[i, Q_CHAIN_MEAN] = row_mean_t(chain, e, inverse_chains)
    rows[i, Q_CHAIN_MAX] = row_amax_t(chain, e)
    rows[i, Q_FINGERTIP] = flag_t(object_contact[e])
    rows[i, Q_CONTACT_READY] = flag_t(contact_ready[e])
    rows[i, Q_ESTABLISHED] = flag_t(established[e])
    rows[i, Q_PHYS_STABLE] = flag_t(physical_stable[e])
    rows[i, Q_BLEND] = blend[e]
    rows[i, Q_FULL] = flag_t(blend[e] >= full_threshold)
    rows[i, Q_REL_HEIGHT] = relative_height[e]
    thumb = signature[e, 0]
    rows[i, Q_THUMB] = flag_t(thumb)
    rows[i, Q_THUMB_FREE] = flag_t(possession[e] and not thumb)
    rows[i, Q_OOB] = flag_t(out_of_bounds[e])
    success = ended_final[e]
    rows[i, Q_ENDED_FINAL] = flag_t(success)
    rows[i, Q_BEST_SE3] = best_target[e]
    rows[i, Q_BEST_HAND] = best_hand[e]
    rows[i, Q_TARGET_ACTIVE] = flag_t(target_active[e])
    rows[i, Q_CLEARANCE] = clearance[e]
    rows[i, Q_OT_FORCE] = object_table_force[e]
    rows[i, Q_OT_CONTACT] = flag_t(object_table_contact[e])
    rows[i, Q_OT_IMPULSE] = object_table_impulse[e]
    rows[i, Q_HOL_TORQUE_J] = torque_cost[e]
    rows[i, Q_HOL_TORQUE_J_POST] = torque_cost_postlift[e]
    rows[i, Q_HOL_RANGE_J] = range_cost[e]
    rows[i, Q_INIT_POS] = initial_position[e]
    rows[i, Q_INIT_ROT] = initial_rotation[e]
    rows[i, Q_FIXED_FINAL] = flag_t(fixed_final[e])
    rows[i, Q_FIXED_FINAL_ALT] = flag_t(fixed_final_alt[e])
    # The lift of the ended episode (B10 confirmed: the ladder's snapshot).
    lifted = ended_h[e] >= final_hold_row
    rows[i, Q_LIFTED] = flag_t(lifted)
    rows[i, Q_FINAL_BANDS] = flag_t(final_pose_eligible[e])
    rows[i, Q_LIFT_OFF] = flag_t(lifted_off[e])
    rows[i, Q_LIFT_NO_SUCCESS] = flag_t(lifted and not success)
    rise = step_rise[e]
    rows[i, Q_RISE_CMD] = wp.where(lifted, rise, 0.0)
    rows[i, Q_OFF_TABLE_END] = flag_t(off_table_steps[e] >= carry_ticks)
    rows[i, Q_CARRIED] = carried_share[e]
    rows[i, Q_BEST_RISE] = best_rise[e]
    error = height_error[e]
    rows[i, Q_HEIGHT_ERR_END] = wp.where(lifted, error, 0.0)
    rows[i, Q_CONTIGUOUS] = flag_t(ended_contiguous[e])
    rows[i, Q_START_TIME] = wp.where(lifted, start_time[e], 0.0)
    rows[i, Q_AFTER_START] = wp.where(success and lifted, lift_time[e] - start_time[e], 0.0)
    rows[i, Q_MAX_TILT] = max_tilt[e]
    rows[i, Q_HEIGHT_BAND] = flag_t(lifted and error <= height_band)
    for b in range(band_low.shape[0]):
        band = rise > band_low[b] and rise <= band_high[b] and lifted
        rows[i, o_bands + 2 * b] = flag_t(band)
        rows[i, o_bands + 2 * b + 1] = flag_t(band and success)
    # The side witnesses of the latest tick (current_reference_side_loads).
    realized_count = int(0)
    wrong_any = bool(False)
    for f in range(side_realized.shape[1]):
        realized = side_realized[e, f]
        rows[i, o_side + f] = flag_t(realized)
        if realized:
            realized_count += 1
        wrong = wrong_forces[e, f]
        if wrong >= possession_force and wrong >= matched_forces[e, f]:
            wrong_any = True
    rows[i, Q_TWO_WITNESS] = flag_t(realized_count >= min_fingers)
    rows[i, Q_WRONG_ANY] = flag_t(wrong_any)
    rows[i, Q_EPISODE_STEPS] = float(episode_length[e])
    h = ended_h[e]
    rows[i, Q_H0] = float(ended_h0[e])
    rows[i, Q_H] = float(h)
    rows[i, Q_PAID] = float(ended_paid[e])
    rows[i, Q_SOURCE] = float(ended_source[e])
    rows[i, Q_AT_ZERO] = flag_t(h == wp.int64(0))
    for c in range(events.shape[1]):
        rows[i, o_events + c] = events[e, c]
    for c in range(paid.shape[1]):
        rows[i, o_paid + c] = paid[e, c]
    # The tracker's own scalars.
    rows[i, Q_TABLE_DURATION] = table_duration[e]
    rows[i, Q_TABLE_IMPULSE] = table_impulse[e]
    rows[i, Q_TABLE_PEAK] = table_peak[e]
    rows[i, Q_OBJECT_PEAK] = object_peak[e]
    rows[i, Q_TABLE_EVENTS] = float(table_events[e])
    rows[i, Q_CONTACT_FRACTION] = wp.min(float(contact_steps[e]) * inverse_confirm, 1.0)
    rows[i, Q_QUALIFIED] = flag_t(contact_ready[e] and terminal_eligible[e])
    rows[i, Q_BEST_CR_QUALITY] = best_contact_ready[e]
    rows[i, Q_BEST_GC_QUALITY] = best_confirmation[e]
    rows[i, Q_STABLE_FRACTION] = wp.min(float(stable_steps[e]) * inverse_stable, 1.0)
    rows[i, Q_STABLE] = flag_t(grasp_stable[e])
    rows[i, Q_ELIGIBLE] = flag_t(terminal_eligible[e])
    count = int(0)
    for f in range(signature.shape[1]):
        if signature[e, f]:
            count += 1
    rows[i, Q_POSSESSION_COUNT] = float(count)
    rows[i, Q_TABLE_CLEAR] = flag_t(not table_contacting[e])
    rows[i, Q_BEST_HOLD] = best_hold[e]
    # The over-limit meter: its shares per joint over the clamped tick / step counts.
    tick_count = wp.max(ticks[e], 1.0)
    step_count = wp.max(steps[e], 1.0)
    torque_row = float(0.0)
    range_row = float(0.0)
    ff_row = float(0.0)
    for j in range(torque_ticks.shape[1]):
        torque_row = torque_row + torque_ticks[e, j] / tick_count
        range_row = range_row + range_steps[e, j] / step_count
        ff_row = ff_row + ff_range_steps[e, j] / step_count
    rows[i, Q_HOL_TORQUE_SHARE_ROW] = torque_row
    rows[i, Q_HOL_RANGE_SHARE_ROW] = range_row
    rows[i, Q_HOL_FF_RANGE_J] = ff_range_cost[e]
    rows[i, Q_HOL_FF_SHARE_ROW] = ff_row
    for m in range(metric_joints.shape[0]):
        j = metric_joints[m]
        base = o_joints + J_TORQUE_SHARE + JOINT_COLUMNS * m
        rows[i, base] = torque_ticks[e, j] / tick_count
        rows[i, base + (J_U_MAX - J_TORQUE_SHARE)] = u_max[e, j]
        rows[i, base + (J_RANGE_SHARE - J_TORQUE_SHARE)] = range_steps[e, j] / step_count
        rows[i, base + (J_RANGE_MEAN - J_TORQUE_SHARE)] = range_sum[e, j] / step_count
    joint_count = wp.max(bias_ticks[e], 1.0)
    rows[i, Q_BIAS_J] = bias_closed[e] + bias_dt * bias_step[e]
    rows[i, Q_BIAS_SHARE] = bias_joint_ticks[e] / joint_count
    rows[i, Q_BIAS_UNSUP] = bias_unsupported[e] / joint_count
    rows[i, Q_WARN] = warning_ticks[e] / joint_count
    rows[i, Q_WARN_UNSUP] = warning_unsupported[e] / joint_count
    rows[i, Q_FINGER_UNSUP] = finger_unsupported[e] / wp.max(finger_ticks[e], 1.0)
    for p in range(fight_time.shape[1]):
        base = o_fight + FIGHT_COLUMNS * p
        rows[i, base + F_COST] = fight_cost[e, p]
        rows[i, base + F_RAW] = fight_raw[e, p]
        rows[i, base + F_OUTSIDE_COST] = fight_outside_cost[e, p]
        rows[i, base + F_TIME] = fight_time[e, p]
        rows[i, base + F_FIGHT] = fight_steps[e, p]
        rows[i, base + F_BEYOND] = fight_beyond[e, p]
        rows[i, base + F_OUTSIDE] = fight_outside[e, p]
        rows[i, base + F_OVERLAP] = fight_overlap[e, p]
        rows[i, base + F_FEEDFORWARD] = fight_feedforward[e, p]


@wp.kernel
def _episode_scalars(
    rows: wp.array2d(dtype=wp.float32), counted: wp.array(dtype=wp.bool), op: wp.array(dtype=wp.int32),
    a: wp.array(dtype=wp.int32), b: wp.array(dtype=wp.int32), value: wp.array(dtype=wp.float32), inverse_dt: float,
    joints: float, out: wp.array(dtype=wp.float32), present: wp.array(dtype=wp.float32),
):
    """One logged scalar per thread over the episodes ``counted`` (M of them): OP_MEAN (column ``a`` times
    float32(1 / (M x value)): a mean over the episodes, or over their ``value`` joints for a row-sum column; 0 without
    one), OP_RATE (sum a / sum b where sum b > 0, else 0), OP_SHARE (sum a / (sum b / dt x joints) where sum b > 0, else
    0), OP_COUNT (1 where sum b > 0, else 0), OP_CONST. Thread 0 also writes ``present`` (1 where M > 0, else 0: the
    plain scalars' pair count)."""
    s = wp.tid()
    kind = op[s]
    total_a = float(0.0)
    total_b = float(0.0)
    counted_episodes = int(0)
    for i in range(rows.shape[0]):
        if counted[i]:
            counted_episodes += 1
            if kind != OP_COUNT and kind != OP_CONST:
                total_a = total_a + rows[i, a[s]]
            if kind != OP_MEAN and kind != OP_CONST:
                total_b = total_b + rows[i, b[s]]
    if s == 0:
        present[0] = wp.where(counted_episodes > 0, 1.0, 0.0)
    if kind == OP_CONST:
        out[s] = value[s]
    elif kind == OP_MEAN:
        out[s] = wp.where(counted_episodes > 0, total_a * (1.0 / (float(counted_episodes) * value[s])), 0.0)
    elif kind == OP_RATE:
        out[s] = wp.where(total_b > 0.0, total_a / total_b, 0.0)
    elif kind == OP_SHARE:
        out[s] = wp.where(total_b > 0.0, total_a / ((total_b * inverse_dt) * joints), 0.0)
    else:
        out[s] = wp.where(total_b > 0.0, 1.0, 0.0)


def _relevant(name: str) -> bool:
    return not any(word in name for word in IRRELEVANT)


class EpisodeMetricsKernel:
    """The fused episode metrics of an AdjustOnTableTaskState (``applies(ids)``, then ``__call__(ids)``): the log's
    scalars and pairs into ``env.extras["log"]`` and the per-target columns into the runner's accumulator."""

    def __init__(self, tracker) -> None:
        from manipulation.tasks.functional_grasping.stages.adjustontable import best_progress
        from manipulation.tasks.functional_grasping.stages.adjustontable.hand_nodes import FINGERS as FINGER_NAMES
        from manipulation.tasks.functional_grasping.stages.adjustontable.ladder import EPISODE_METRIC_FIELDS
        from manipulation.tasks.functional_grasping.stages.adjustontable.lift import EVENT_COLUMNS, LIFT_HEIGHT_BAND_M
        from manipulation.tasks.functional_grasping.stages.adjustontable.task_state import LIFT_RISE_BANDS_M

        t = self._tracker = tracker
        self.device = t.final_pose_eligible.device
        hol = t.hand_over_limit_meter
        fight = t.hand_feedforward_fight_meter
        terms = best_progress.TERMS if t.best_progress is not None else ()
        self._metric_joints = torch.tensor([SHARPA_JOINT_NAMES.index(name) for name in HAND_OVER_LIMIT_METRIC_JOINTS],
                                           dtype=torch.int32, device=self.device)
        bands = LIFT_RISE_BANDS_M
        self._fingers = tuple(FINGER_NAMES)
        self._events = len(EVENT_COLUMNS)
        o_paid = Q_FIXED
        o_side = o_paid + len(terms)
        o_events = o_side + len(FINGER_NAMES)
        o_bands = o_events + len(EVENT_COLUMNS)
        o_joints = o_bands + 2 * len(bands)
        o_fight = o_joints + JOINT_COLUMNS * len(HAND_OVER_LIMIT_METRIC_JOINTS)
        self.columns = o_fight + FIGHT_COLUMNS * len(FIGHT_PHASES)
        self._offsets = (o_paid, o_side, o_events, o_bands, o_joints, o_fight)
        self._band_low = torch.tensor([f32(low) for _, low, _ in bands], dtype=torch.float32, device=self.device)
        self._band_high = torch.tensor([f32(high) for _, _, high in bands], dtype=torch.float32, device=self.device)
        self._no_paid = torch.zeros((t.final_pose_eligible.shape[0], 0), dtype=torch.float32, device=self.device)
        self._no_term = torch.zeros(t.final_pose_eligible.shape[0], dtype=torch.bool, device=self.device)
        lifecycle = t.lifecycle
        self._constants = (
            f32(1.0 - 1e-06), int(t._ladder_table.final_hold_row), int(t.lift.carry_ticks), f32(LIFT_HEIGHT_BAND_M),
            self._band_low, self._band_high, int(POSSESSION_MIN_FINGERS), f32(t.cfg.possession_finger_force_n),
            reciprocal_f32(float(lifecycle.grasp_confirm_steps)), reciprocal_f32(float(lifecycle.grasp_stable_steps)),
            *self._offsets)
        self._bias_dt = f32(hol.bias.control_dt)

        # The scalars, in the torch path's order (the tracker's, the over-limit meter's, the fight's, the stage's),
        # then its filter.
        scalars: list[tuple] = []

        def mean(name, column, width=1.0):
            scalars.append((name, OP_MEAN, column, 0, width))

        mean("Metrics/table_contact_duration_s", Q_TABLE_DURATION)
        mean("Metrics/table_excess_impulse_Ns", Q_TABLE_IMPULSE)
        if t.cfg.object_table_press_cost_rate > 0.0:
            mean("Metrics/object_table_excess_impulse_Ns", Q_OT_IMPULSE)
        for name, column in (("table_peak_force_N", Q_TABLE_PEAK), ("object_peak_force_N", Q_OBJECT_PEAK),
                             ("table_contact_events", Q_TABLE_EVENTS),
                             ("best_grasp_contact_fraction", Q_CONTACT_FRACTION),
                             ("contact_ready_rate", Q_CONTACT_READY), ("qualified_contact_ready_rate", Q_QUALIFIED),
                             ("best_contact_ready_quality", Q_BEST_CR_QUALITY),
                             ("best_grasp_confirmation_quality", Q_BEST_GC_QUALITY),
                             ("grasp_established_rate", Q_ESTABLISHED),
                             ("best_grasp_stable_fraction", Q_STABLE_FRACTION), ("grasp_stable_rate", Q_STABLE),
                             ("terminal_pose_eligible_rate", Q_ELIGIBLE)):
            mean(f"Metrics/{name}", column)
        joints = float(len(SHARPA_JOINT_NAMES))
        tag = "Metrics/hand_command_over_limit"
        mean(f"{tag}/torque_J", Q_HOL_TORQUE_J)
        mean(f"{tag}/torque_J_postlift", Q_HOL_TORQUE_J_POST)
        mean(f"{tag}/range_J", Q_HOL_RANGE_J)
        mean(f"{tag}/torque_share", Q_HOL_TORQUE_SHARE_ROW, joints)
        mean(f"{tag}/range_share", Q_HOL_RANGE_SHARE_ROW, joints)
        scalars.append((f"{tag}/ticks_per_step", OP_CONST, 0, 0, f32(float(hol.torque_step_ticks))))
        mean(f"{tag}/ff_range_J", Q_HOL_FF_RANGE_J)
        mean(f"{tag}/ff_range_share", Q_HOL_FF_SHARE_ROW, joints)
        for name, column in (("bias_J", Q_BIAS_J), ("bias_share", Q_BIAS_SHARE),
                             ("bias_unsupported_share", Q_BIAS_UNSUP), ("warning3_share", Q_WARN),
                             ("warning3_unsupported_share", Q_WARN_UNSUP),
                             ("unsupported_finger_share", Q_FINGER_UNSUP)):
            mean(f"{tag}/{name}", column)
        for m, name in enumerate(HAND_OVER_LIMIT_METRIC_JOINTS):
            base = o_joints + JOINT_COLUMNS * m
            joint = name.removeprefix("right_")
            mean(f"{tag}/{joint}/torque_share", base + J_TORQUE_SHARE)
            mean(f"{tag}/{joint}/u_max", base + J_U_MAX)
            mean(f"{tag}/{joint}/range_share", base + J_RANGE_SHARE)
            mean(f"{tag}/{joint}/range_mean", base + J_RANGE_MEAN)
        pairs: list[tuple[str, str]] = []
        for index, phase in enumerate(FIGHT_PHASES):
            tag = f"Metrics/feedforward_fight/{phase}"
            base = o_fight + FIGHT_COLUMNS * index
            count = f"{tag}/count"
            mean(f"{tag}/J", base + F_COST)
            mean(f"{tag}/J_raw", base + F_RAW)
            if fight.outside:
                mean(f"{tag}/J_outside", base + F_OUTSIDE_COST)
            mean(f"{tag}/seconds", base + F_TIME)
            scalars.append((count, OP_COUNT, 0, base + F_TIME, 0.0))
            pooled = [("rate", OP_RATE, F_COST), ("rate_raw", OP_RATE, F_RAW)]
            if fight.outside:
                pooled.append(("rate_outside", OP_RATE, F_OUTSIDE_COST))
            pooled += [("fight_share", OP_SHARE, F_FIGHT), ("beyond_effort_share", OP_SHARE, F_BEYOND),
                       ("outside_share", OP_SHARE, F_OUTSIDE), ("overlap_mean", OP_SHARE, F_OVERLAP),
                       ("feedforward_mean", OP_SHARE, F_FEEDFORWARD)]
            for name, kind, column in pooled:
                scalars.append((f"{tag}/{name}", kind, base + column, base + F_TIME, 0.0))
                pairs.append((f"{tag}/{name}", count))
        for name, column in (
                ("grasp/target_possession_finger_count", Q_POSSESSION_COUNT),
                ("grasp/target_thumb_contact_rate", Q_THUMB),
                ("grasp/target_thumb_free_support_rate", Q_THUMB_FREE), ("grasp/target_prelift_reached_rate", None),
                ("grasp/target_best_prelift_hold_fraction", None), ("grasp/target_blend", Q_BLEND),
                ("grasp/final_certificate_success_rate", Q_FIXED_FINAL), ("grasp/target_full_rate", Q_FULL),
                ("relative_object_height_m", Q_REL_HEIGHT), ("grasp/target_position_error_m", Q_POS),
                ("grasp/target_rotation_error_rad", Q_ROT), ("grasp/target_hand_rms_error_rad", Q_HAND_RMS),
                ("grasp/target_hand_max_error_rad", Q_HAND_MAX), ("grasp/target_node_way_max_m", Q_NODE_WAY_MAX),
                ("grasp/target_node_angle_max_rad", Q_NODE_ANGLE_MAX), ("grasp/target_table_clear_rate", Q_TABLE_CLEAR),
                ("grasp/best_target_quality", Q_BEST_SE3), ("grasp/best_hand_quality", Q_BEST_HAND),
                ("grasp/best_target_hold_fraction", Q_BEST_HOLD), ("object_out_of_bounds_rate", Q_OOB),
                ("object_clearance_m", Q_CLEARANCE), ("object_table_contact_force_n", Q_OT_FORCE),
                ("object_table_contact_rate", Q_OT_CONTACT), ("grasp/airborne_ready_rate", None),
                ("object_table_contact_after_prelift_time_s", None),
                ("grasp/post_lift_object_table_contact_rate", None), ("grasp/post_lift_hand_table_contact_rate", None),
                ("grasp/airborne_time_s", None), ("grasp/post_lift_time_s", None)):
            mean(f"Metrics/{name}", column)
        scalars = [entry for entry in scalars if _relevant(entry[0]) or entry[1] == OP_COUNT]
        if any(entry[2] is None for entry in scalars):
            raise RuntimeError("A logged episode scalar has no fused quantity.")
        pairs = [(name, count) for name, count in pairs if _relevant(name)]
        counted = {count for _, count in pairs}
        scalars = [entry for entry in scalars if entry[1] != OP_COUNT or entry[0] in counted]
        self._scalar_names = [entry[0] for entry in scalars]
        index = {name: i for i, name in enumerate(self._scalar_names)}
        paired = {name for name, _ in pairs} | counted
        self._plain = [(name, index[name]) for name in self._scalar_names if name not in paired]
        self._pairs = [(name, index[name], index[count]) for name, count in pairs]
        self._op = torch.tensor([entry[1] for entry in scalars], dtype=torch.int32, device=self.device)
        self._a = torch.tensor([entry[2] for entry in scalars], dtype=torch.int32, device=self.device)
        self._b = torch.tensor([entry[3] for entry in scalars], dtype=torch.int32, device=self.device)
        self._value = torch.tensor([entry[4] for entry in scalars], dtype=torch.float32, device=self.device)
        self._inverse_dt = reciprocal_f32(fight.control_dt)
        self._joints = f32(joints)

        # The per-target columns, in the torch path's order: a dict as its (an assignment keeps a key's place).
        target: dict[str, int | None] = {}
        for name, column in (
                ("position_error_m", Q_POS), ("wrist_position_error_m", Q_WRIST), ("palm6_position_error_m", Q_PALM6),
                ("rotation_error_rad", Q_ROT), ("hand_rms_error_rad", Q_HAND_RMS),
                ("hand_max_error_rad", Q_HAND_MAX), ("node_way_max_m", Q_NODE_WAY_MAX),
                ("node_angle_max_rad", Q_NODE_ANGLE_MAX), ("node_way_mean_m", Q_NODE_WAY_MEAN),
                ("chain_value_mean_m", Q_CHAIN_MEAN), ("chain_value_max_m", Q_CHAIN_MAX),
                ("fingertip_contact_rate", Q_FINGERTIP), ("contact_ready_rate", Q_CONTACT_READY),
                ("grasp_established_rate", Q_ESTABLISHED), ("physical_grasp_stable_rate", Q_PHYS_STABLE),
                ("prelift_reached_rate", None), ("best_prelift_hold_fraction", None), ("target_blend", Q_BLEND),
                ("target_full_rate", Q_FULL), ("relative_object_height_m", Q_REL_HEIGHT),
                ("thumb_contact_rate", Q_THUMB), ("thumb_free_support_rate", Q_THUMB_FREE), ("drop_rate", None),
                ("out_of_bounds_rate", Q_OOB), ("drop_and_out_of_bounds_rate", None), ("success_rate", Q_STABLE),
                ("post_lift_table_return_cost_integral", None), ("best_se3_quality", Q_BEST_SE3),
                ("best_hand_quality", Q_BEST_HAND), ("best_lift_quality", None),
                ("target_active_rate", Q_TARGET_ACTIVE), ("prelift_height_credit", None),
                ("prelift_hold_credit", None), ("prelift_completion_credit", None),
                ("object_clearance_m", Q_CLEARANCE), ("object_table_contact_force_n", Q_OT_FORCE),
                ("object_table_contact_rate", Q_OT_CONTACT), ("airborne_ready_rate", None),
                ("object_table_contact_after_prelift_time_s", None), ("postcert_object_table_contact_rate", None),
                ("postcert_hand_table_contact_rate", None), ("airborne_time_s", None), ("post_lift_time_s", None)):
            target[name] = column
        if t.cfg.object_table_press_cost_rate > 0.0:
            target["object_table_excess_impulse_Ns"] = Q_OT_IMPULSE
        target.update({"hand_over_limit_torque_J": Q_HOL_TORQUE_J,
                       "hand_over_limit_torque_J_postlift": Q_HOL_TORQUE_J_POST,
                       "hand_over_limit_range_J": Q_HOL_RANGE_J})
        target["hand_feedforward_fight_J_postlift"] = o_fight + FIGHT_COLUMNS * 1 + F_COST
        target["hand_feedforward_fight_seconds_postlift"] = o_fight + FIGHT_COLUMNS * 1 + F_TIME
        for column, term in enumerate(terms):
            target[f"{term}_paid"] = o_paid + column
        target["initial_position_error_m"] = Q_INIT_POS
        target["initial_rotation_error_rad"] = Q_INIT_ROT
        target = {name: column for name, column in target.items() if _relevant(name)}
        target["success_rate"] = Q_ENDED_FINAL
        target["final_certificate_success_rate"] = Q_FIXED_FINAL
        metric, other = ("six", "wrist") if t._palm_point_error is not None else ("wrist", "six")
        target[f"final_certificate_{metric}_success_rate"] = Q_FIXED_FINAL
        target[f"final_certificate_{other}_success_rate"] = Q_FIXED_FINAL_ALT
        target.update({"lift_episode_rate": Q_LIFTED, "final_bands_at_end_rate": Q_FINAL_BANDS,
                       "lift_off_rate": Q_LIFT_OFF, "lift_success_rate": Q_ENDED_FINAL,
                       "lift_no_success_rate": Q_LIFT_NO_SUCCESS, "lift_commanded_rise_m": Q_RISE_CMD,
                       "lift_off_table_at_end_rate": Q_OFF_TABLE_END, "lift_carried_share_at_end": Q_CARRIED,
                       "lift_best_rise_m": Q_BEST_RISE, "lift_height_error_at_end_m": Q_HEIGHT_ERR_END,
                       "lift_contiguous_success_rate": Q_CONTIGUOUS})
        target.update({f"lift_{name}": o_events + column for column, name in enumerate(EVENT_COLUMNS)})
        target.update({"lift_start_time_s": Q_START_TIME, "lift_success_after_start_s": Q_AFTER_START,
                       "lift_max_tilt_rad": Q_MAX_TILT, "lift_height_band_at_end_rate": Q_HEIGHT_BAND})
        for band, (name, _, _) in enumerate(bands):
            target[f"lift_rise_{name}_episode_rate"] = o_bands + 2 * band
            target[f"lift_rise_{name}_success_rate"] = o_bands + 2 * band + 1
        for finger, name in enumerate(FINGER_NAMES):
            target[f"side_realized_{name}_rate"] = o_side + finger
        target["side_two_witness_rate"] = Q_TWO_WITNESS
        target["side_wrong_side_loaded_rate"] = Q_WRONG_ANY
        target["episode_steps"] = Q_EPISODE_STEPS
        target.update(zip(EPISODE_METRIC_FIELDS, (Q_H0, Q_H, Q_PAID, Q_ENDED_FINAL, Q_SOURCE, Q_AT_ZERO), strict=True))
        if any(column is None for column in target.values()):
            raise RuntimeError("A per-target episode metric has no fused quantity.")
        self.target_names = tuple(target)
        self._target_columns = torch.tensor(list(target.values()), dtype=torch.int32, device=self.device)

        self._rows = CachedLaunch(_episode_rows, self.device)
        self._scalars = CachedLaunch(_episode_scalars, self.device)
        self._targets = TargetRowsLaunch(self.device)
        self._checked = None
        self._sources_now = None

    def _sources(self) -> tuple:
        t = self._tracker
        lifecycle, safety, ladder, lift = t.lifecycle, t.safety, t.ladder, t.lift
        hol = t.hand_over_limit_meter
        bias, fight = hol.bias, t.hand_feedforward_fight_meter
        manager = getattr(t._env, "termination_manager", None)
        oob = (manager.get_term("object_out_of_bounds")
               if manager is not None and "object_out_of_bounds" in manager.active_terms else self._no_term)
        sensing = t.contact_sensing
        paid = t.best_progress.episode if t.best_progress is not None else self._no_paid
        return (
            t.target_position_error_m, t.target_wrist_position_error_m, t.target_palm6_error_m,
            t.target_rotation_error_rad, t.target_hand_rms_error_rad, t.target_hand_max_error_rad,
            t.target_node_way_max_m, t.target_node_angle_max_rad, t.target_node_way_m, t.target_chain_value_m,
            lifecycle.object_contact_latched, lifecycle.contact_ready_latched, lifecycle.grasp_established,
            lifecycle.physical_grasp_stable_latched, lifecycle.target_active_latched, lifecycle.grasp_stable_latched,
            lifecycle.terminal_pose_eligible, lifecycle.target_blend, lifecycle.best_target_quality,
            lifecycle.best_hand_quality, lifecycle.best_contact_ready_quality,
            lifecycle.best_grasp_confirmation_quality,
            lifecycle.best_success_hold_fraction, lifecycle.best_grasp_contact_steps, lifecycle.best_grasp_stable_steps,
            t._sampled_relative_object_height_m, t.current_contact_signature, t.current_possession, oob,
            t.object_clearance_m, t.object_table_contact_force_n, t.object_table_contacting,
            t.object_table_excess_impulse_n_s, t.episode_initial_position_error_m,
            t.episode_initial_rotation_error_rad, t.ended_fixed_final, t.ended_fixed_final_alt, t.final_pose_eligible,
            t.current_side_realized, sensing.wrong_side_forces_n, sensing.matched_forces_n, t._env.episode_length_buf,
            safety.table_contact_duration_s, safety.table_excess_impulse_n_s, safety.table_peak_force_n,
            safety.object_peak_force_n, safety.table_contact_events, safety.current_table_contacting,
            ladder.ended_final, ladder.ended_final_contiguous, ladder.ended_h, ladder.ended_h0, ladder.ended_paid,
            ladder.ended_source,
            lift.lifted_off, lift.episode_step_rise, lift.off_table_steps, lift.carried_share, lift.best_rise,
            lift.height_error, lift.events, lift.start_time_s, lift.time_s, lift.max_tilt_rad,
            hol.torque_cost_s, hol.torque_cost_postlift_s, hol.range_cost_s, hol.ff_range_cost_s, hol.ticks, hol.steps,
            hol.torque_ticks, hol.range_steps, hol.ff_range_steps, hol.u_max, hol.range_sum,
            bias.closed_cost_s, bias.step_cost, bias.bias_joint_ticks, bias.joint_ticks,
            bias.unsupported_bias_joint_ticks, bias.warning_joint_ticks, bias.unsupported_warning_joint_ticks,
            bias.finger_ticks, bias.unsupported_finger_ticks,
            fight.cost_s, fight.raw_cost_s, fight.outside_cost_s, fight.time_s, fight.fight_steps,
            fight.beyond_effort_steps, fight.outside_steps, fight.overlap_sum, fight.feedforward_sum,
            paid)

    def applies(self, ids) -> bool:
        """The training layout: the runner's per-target accumulator, int64 environment ids on the device, both hand
        meters, every source as the kernel reads it (checked again when a source's storage changes)."""
        t = self._tracker
        if (getattr(t, "episode_metric_accumulator", None) is None or not isinstance(ids, torch.Tensor)
                or ids.dtype != torch.int64 or ids.ndim != 1 or ids.device != self.device
                or t.hand_over_limit_meter is None or t.hand_feedforward_fight_meter is None):
            return False
        sources = self._sources()
        key = tuple(source.data_ptr() if isinstance(source, torch.Tensor) else None for source in sources)
        if key != self._checked:
            if not self._check(sources):
                return False
            self._checked = key
        self._sources_now = sources
        return True

    def _check(self, sources) -> bool:
        """Every source an (environments, ...) tensor of its kernel argument's dtype and rank on the device, and the
        widths the kernel assumes (finger nodes and chains under 32, five fingers, the meters' joints and phases, the
        lift's event columns, the best-so-far terms)."""
        t = self._tracker
        count = t.final_pose_eligible.shape[0]
        args = [arg for arg in _episode_rows.adj.args if wp.types.is_array(arg.type)][1:1 + len(sources)]
        dtypes = {wp.float32: torch.float32, wp.bool: torch.bool, wp.int64: torch.int64}
        if len(args) != len(sources) or args[-1].label != "paid":
            return False
        for arg, value in zip(args, sources, strict=True):
            if (not isinstance(value, torch.Tensor) or value.device != self.device
                    or value.dtype != dtypes[arg.type.dtype] or value.ndim != arg.type.ndim or value.shape[0] != count):
                return False
        hol, fight = t.hand_over_limit_meter, t.hand_feedforward_fight_meter
        joints = len(SHARPA_JOINT_NAMES)
        fingers = len(self._fingers)
        return (0 < t.target_node_way_m.shape[1] < 32 and 0 < t.target_chain_value_m.shape[1] < 32
                and t.current_contact_signature.shape[1] == t.current_side_realized.shape[1] == fingers
                and t.contact_sensing.wrong_side_forces_n.shape[1] == t.contact_sensing.matched_forces_n.shape[1] == 5
                and fingers == 5
                and all(value.shape[1] == joints for value in (hol.torque_ticks, hol.range_steps, hol.ff_range_steps,
                                                               hol.u_max, hol.range_sum))
                and all(value.shape == (count, len(FIGHT_PHASES)) for value in (
                    fight.time_s, fight.cost_s, fight.raw_cost_s, fight.outside_cost_s, fight.fight_steps,
                    fight.beyond_effort_steps, fight.outside_steps, fight.overlap_sum, fight.feedforward_sum))
                and t.lift.events.shape[1] == self._events
                and sources[-1].shape[1] == self._offsets[1] - self._offsets[0])

    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        """The ending episodes' (episodes, columns) quantities: one launch (``applies(ids)`` first)."""
        t = self._tracker
        sources, self._sources_now = self._sources_now, None
        rows = torch.empty((ids.shape[0], self.columns), dtype=torch.float32, device=self.device)
        self._rows(ids.shape[0], (ids, *sources, reciprocal_f32(float(t.target_node_way_m.shape[1])),
                                  reciprocal_f32(float(t.target_chain_value_m.shape[1])), self._metric_joints,
                                  self._bias_dt, *self._constants, rows))
        return rows

    def __call__(self, ids: torch.Tensor, counted: torch.Tensor) -> None:
        """Three launches, no host synchronisation (``applies(ids)`` first), over the episodes ``counted`` ((len(ids),)
        bool; an episode the solver fault ended is no statistic): every logged scalar is a pair (the per-reset value,
        1 with a counted episode, else 0 - a reset without one drops out of the means), the per-target accumulator and
        the stage's episode logs take the counted episodes only."""
        t = self._tracker
        if ids.shape[0] == 0:
            self._sources_now = None
            return
        rows = self.rows(ids)
        out = torch.empty(len(self._scalar_names), dtype=torch.float32, device=self.device)
        present = torch.empty(1, dtype=torch.float32, device=self.device)
        self._scalars(len(self._scalar_names), (rows, counted, self._op, self._a, self._b, self._value,
                                                self._inverse_dt, self._joints, out, present))
        accumulator = t.episode_metric_accumulator
        accumulator.bind_names(self.target_names)
        self._targets(accumulator, t._episode_metrics_goal_index, ids, counted, rows, self._target_columns)
        values = out.unbind()
        log = {name: EpisodePair(values[index], present[0]) for name, index in self._plain}
        log.update({name: EpisodePair(values[total], values[count]) for name, total, count in self._pairs})
        t._env.extras.setdefault("log", {}).update(log)
        # The stage's episode logs (bound by the runner), fed as the torch path feeds them.
        logs = [owner for owner in (t.best_progress.slack_log if t.best_progress is not None else None,
                                    t.lift_event_log, t.ladder_log) if owner is not None]
        if logs:
            index, weight = row_index(ids), counted.to(torch.float64)
            for owner in logs:
                owner.add(index, weight)


__all__ = ["EpisodeMetricsKernel", "IRRELEVANT"]
