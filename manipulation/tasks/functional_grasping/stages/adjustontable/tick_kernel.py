"""The small per-environment steps of AdjustOnTableTaskState's physics tick, fused into four CUDA kernels.

* ``_tick_reference_possession``: after the contact sample - the tick's reference possession
  (task_state.reference_possession_at at the active band's level: the level's witnesses, the target's row of the
  reference table, one count of its loaded validated reference fingers, physical S2 for a target without reference
  fingers);
* ``_tick_prologue``: the success gate (preparation.success_possession at the episode's lift mask) and the contact
  memory's update (contact_memory.ContactMemory.update, every row; the per-row follower left with the potentials,
  11-27);
* ``_tick_support``: after the clearance sample - the recovery costs (object_clearance.object_table_recovery_costs) and
  their rate, the lift height quality, the
  object-table press charge, the post-lift timers and latches, and the lifecycle's derived inputs (halted, far from the
  reference, the hand cost 1 - quality, the target pose error pair, the height flag);
* ``_tick_fixed_final_hold``: after the lifecycle - the fixed final hold's count, the tick's part of the ladder's control
  interval (ladder.LadderState.accumulate: the four target errors' and the depth's NaN-propagating maxima, every tick
  valid and without overload, the hand loaded at every / some tick - the largest hand body object force at the
  possession threshold, the user 11-29 -, the object supported at every tick - table_support.object_supported, layout
  R, geometric -, reference S2 at every tick), and C / P as they stand before the lift's tick (the
  preparation log's ``certified_before`` / ``verified_before``). The hand side's table contact gates neither (the user
  11-26).

Each kernel computes what the torch steps compute, element by element, with the same IEEE single-precision
operations: Python numbers rounded to float32 as PyTorch converts them; a division by a Python number is the
multiplication by its float32 reciprocal; a Python number divided by a tensor is ``reciprocal(tensor) * number``
(Tensor.__rtruediv__); clamps, maximum and nan_to_num follow CUDA's NaN and signed-zero rules; bool and int64 values
convert as ``.float()`` / ``.to()`` convert them. No floating-point contraction or fast math.
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    f32,
    nan_to_num_t,
    reciprocal_f32,
    torch_clamp_max_t,
    torch_clamp_min_t,
    torch_clamp_t,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import reference_finger_table

from .ladder import FINAL_STAGE_TICK, INTERVAL_COLUMNS, TICKS_PER_LEVEL
from .reference_depth import effective_depth, live_depth, seated_depth
from .table_support import ON_TABLE_CLEARANCE_F32, SUPPORT_F32, object_supported

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _tick_prologue(
    level_in: wp.array(dtype=float),
    direction: wp.array(dtype=wp.bool),
    same_side_active: wp.array(dtype=wp.bool),
    same_side_passed: wp.array(dtype=wp.bool),
    identity_possession: wp.array(dtype=wp.bool),
    identity_true: wp.array(dtype=wp.bool),
    contact_gate: wp.array(dtype=wp.bool),
    certified: wp.array(dtype=wp.bool),
    possession: wp.array(dtype=wp.bool),
    severe_table_collision: wp.array(dtype=wp.bool),
    excessive_object_contact: wp.array(dtype=wp.bool),
    drop_latched: wp.array(dtype=wp.bool),
    ticks_per_level: float,
    final_stage_tick: float,
    physics_dt: float,
    hold_ticks: wp.int64,
    grace_ticks: wp.int64,
    success_gate: wp.array(dtype=wp.bool),
    s2_run: wp.array(dtype=wp.int64),
    missing_s2: wp.array(dtype=wp.int64),
    qualified: wp.array(dtype=wp.bool),
    ever_qualified: wp.array(dtype=wp.bool),
):
    n = wp.tid()
    level = level_in[n]
    finite_level = wp.isfinite(level)
    scaled = level * ticks_per_level
    held = possession[n]
    # success_possession(final_stage_mask(level), contact, identity, lift.certified)
    # The contact rows' old hold record reads identity S2 (Codex round 3 item 5), the other rows the gate's witnesses.
    gate = identity_possession[n]
    if contact_gate[n]:
        gate = identity_true[n]
    if finite_level and scaled >= final_stage_tick:
        gate = direction[n] and (((not same_side_active[n]) or same_side_passed[n]) or certified[n])
    success_gate[n] = gate
    # ContactMemory.update(s2=possession, safe=~(severe | excessive), running=~drop): every row, the whole episode.
    running = not drop_latched[n]
    safe = not (severe_table_collision[n] or excessive_object_contact[n])
    observe = running and safe
    if running:
        run = wp.int64(0)
        if observe and held:
            run = s2_run[n] + wp.int64(1)
            if run > hold_ticks:
                run = hold_ticks
        missing = wp.int64(0)
        if observe and ever_qualified[n] and (not held):
            missing = missing_s2[n] + wp.int64(1)
        s2_run[n] = run
        missing_s2[n] = missing
        expired = qualified[n] and missing >= grace_ticks
        qualified[n] = observe and ((qualified[n] and (not expired)) or run >= hold_ticks)
    ever_qualified[n] = ever_qualified[n] or qualified[n]


@wp.kernel
def _tick_support(
    clearance: wp.array(dtype=float),
    table_force: wp.array(dtype=float),
    object_table_contacting: wp.array(dtype=wp.bool),
    airborne_ready: wp.array(dtype=wp.bool),
    hand_table_contacting: wp.array(dtype=wp.bool),
    drop_latched: wp.array(dtype=wp.bool),
    prelift_latched: wp.array(dtype=wp.bool),
    severe_table_collision: wp.array(dtype=wp.bool),
    excessive_object_contact: wp.array(dtype=wp.bool),
    reference_position_error: wp.array(dtype=float),
    hand_quality: wp.array(dtype=float),
    body_mass: wp.array2d(dtype=float),
    gravity: float,
    clearance_floor: float,
    inverse_clearance_floor: float,
    contact_force: float,
    cost_rate: float,
    inverse_prelift_clearance: float,
    press: int,
    press_limit: float,
    press_allowance: float,
    press_rate: float,
    press_cap: float,
    physics_dt: float,
    release_distance: float,
    excess_impulse: wp.array(dtype=float),
    cumulative_table_cost: wp.array(dtype=float),
    post_lift_time: wp.array(dtype=float),
    contact_after_prelift_time: wp.array(dtype=float),
    post_lift_object_table_contact: wp.array(dtype=wp.bool),
    post_lift_hand_table_contact: wp.array(dtype=wp.bool),
    airborne_time: wp.array(dtype=float),
    clearance_cost: wp.array(dtype=float),
    table_cost_rate: wp.array(dtype=float),
    lift_height_quality: wp.array(dtype=float),
    halted: wp.array(dtype=wp.bool),
    far_from_reference: wp.array(dtype=wp.bool),
    hand_cost: wp.array(dtype=float),
    height_ready: wp.array(dtype=wp.bool),
):
    n = wp.tid()
    force = table_force[n]
    hand_table = hand_table_contacting[n]
    object_table = object_table_contacting[n]
    # object_table_recovery_costs and the cost rate
    deficit = nan_to_num_t(torch_clamp_t((clearance_floor - clearance[n]) * inverse_clearance_floor, 0.0, 1.0),
                           1.0, 1.0, 1.0)
    excess = torch_clamp_min_t(force - contact_force, 0.0)
    force_cost = nan_to_num_t(1.0 - (1.0 / (excess + contact_force)) * contact_force, 1.0, 1.0, 1.0)
    in_contact = float(0.0)
    if force > contact_force:
        in_contact = 1.0
    clearance_cost[n] = deficit
    table_cost_rate[n] = (in_contact * (1.0 + force_cost)) * cost_rate
    # The lift height quality from the clearance, off the table.
    quality = float(0.0)
    if (not object_table) and (not hand_table):
        quality = torch_clamp_t(clearance[n] * inverse_prelift_clearance, 0.0, 1.0)
    lift_height_quality[n] = quality
    overload = severe_table_collision[n] or excessive_object_contact[n]
    live = not (drop_latched[n] or overload)
    if press != 0:
        # _charge_object_table_press(live)
        weight = body_mass[n, 0] * gravity
        pressed = nan_to_num_t(force, press_limit, press_limit, 0.0)
        impulse = float(0.0)
        if live:
            impulse = torch_clamp_min_t((pressed - weight) - press_allowance, 0.0) * physics_dt
        excess_impulse[n] = excess_impulse[n] + impulse
        cumulative_table_cost[n] = cumulative_table_cost[n] + torch_clamp_max_t(impulse * press_rate, press_cap)
    # The post-lift timers and latches.
    postlift = live and prelift_latched[n]
    lifted = float(0.0)
    if postlift:
        lifted = 1.0
    post_lift_time[n] = post_lift_time[n] + lifted * physics_dt
    touching = float(0.0)
    if postlift and object_table:
        touching = 1.0
    contact_after_prelift_time[n] = contact_after_prelift_time[n] + touching * physics_dt
    post_lift_object_table_contact[n] = post_lift_object_table_contact[n] or (postlift and object_table)
    post_lift_hand_table_contact[n] = post_lift_hand_table_contact[n] or (postlift and hand_table)
    airborne = float(0.0)
    if postlift and airborne_ready[n]:
        airborne = 1.0
    airborne_time[n] = airborne_time[n] + airborne * physics_dt
    # The lifecycle's derived inputs.
    halted[n] = overload
    far_from_reference[n] = reference_position_error[n] > release_distance
    hand_cost[n] = 1.0 - hand_quality[n]
    height_ready[n] = True


@wp.func
def _nan_maximum(current: float, value: float):
    """torch.maximum(current, value) as LadderState.accumulate reads it: a NaN maximum stays, a NaN value replaces it."""
    if (not wp.isnan(current)) and (wp.isnan(value) or value > current):
        return value
    return current


@wp.kernel
def _tick_fixed_final_hold(
    final_pose_eligible: wp.array(dtype=wp.bool),
    final_pose_eligible_alt: wp.array(dtype=wp.bool),
    prelift_latched: wp.array(dtype=wp.bool),
    possession: wp.array(dtype=wp.bool),
    drop_latched: wp.array(dtype=wp.bool),
    severe_table_collision: wp.array(dtype=wp.bool),
    excessive_object_contact: wp.array(dtype=wp.bool),
    lift_certified: wp.array(dtype=wp.bool),
    lift_verified: wp.array(dtype=wp.bool),
    position_error: wp.array(dtype=float),
    rotation_error: wp.array(dtype=float),
    way_max: wp.array(dtype=float),
    angle_max: wp.array(dtype=float),
    metrics_valid: wp.array(dtype=wp.bool),
    reference_possession: wp.array(dtype=wp.bool),
    final_hold_steps: wp.array(dtype=wp.int64),
    final_hold_steps_alt: wp.array(dtype=wp.int64),
    interval_max: wp.array2d(dtype=float),
    interval_clear: wp.array(dtype=wp.bool),
    interval_loaded: wp.array(dtype=wp.bool),
    interval_loaded_any: wp.array(dtype=wp.bool),
    interval_supported: wp.array(dtype=wp.bool),
    interval_contact: wp.array(dtype=wp.bool),
    pad_pair: wp.array(dtype=wp.bool),
    interval_pads: wp.array(dtype=wp.bool),
    interval_resting: wp.array(dtype=wp.bool),
    interval_above: wp.array(dtype=wp.bool),
    certified_before: wp.array(dtype=wp.bool),
    verified_before: wp.array(dtype=wp.bool),
    clearance: wp.array(dtype=float),
    reference_height: wp.array(dtype=float),
    seated: wp.array(dtype=float),
    live: wp.array(dtype=float),
    effective: wp.array(dtype=float),
    holding_position: float,
    holding_rotation: float,
    resting_allowance: float,
    hand_peak: wp.array(dtype=float),
    load_threshold: float,
    object_pose: wp.array2d(dtype=float),
    origins: wp.array2d(dtype=float),
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
    below: float,
    support_rule: int,
    on_table_limit: float,
    table_height: float,
):
    n = wp.tid()
    # The fixed final hold at the configured palm metric and at the other one (the dual criterion).
    candidate = (prelift_latched[n] and possession[n] and (not drop_latched[n]) and (not severe_table_collision[n])
                 and (not excessive_object_contact[n]))
    steps = wp.int64(0)
    if candidate and final_pose_eligible[n]:
        steps = final_hold_steps[n] + wp.int64(1)
    final_hold_steps[n] = steps
    steps_alt = wp.int64(0)
    if candidate and final_pose_eligible_alt[n]:
        steps_alt = final_hold_steps_alt[n] + wp.int64(1)
    final_hold_steps_alt[n] = steps_alt
    # LadderState.accumulate: torch.maximum's NaN propagation (a NaN maximum stays; a NaN error replaces it).
    interval_max[n, 0] = _nan_maximum(interval_max[n, 0], position_error[n])
    interval_max[n, 1] = _nan_maximum(interval_max[n, 1], rotation_error[n])
    interval_max[n, 2] = _nan_maximum(interval_max[n, 2], way_max[n])
    interval_max[n, 3] = _nan_maximum(interval_max[n, 3], angle_max[n])
    # The reference hand's depths of this tick (reference_depth.py): the seated depth D_s (the object's clearance sampled
    # after the node term's h; the seated-depth guidance), the live depth D = max(0, -h) and the effective depth D* -
    # D where the palm is within the holding band, else max(D, D_s - the resting allowance) - the ladder's depth column
    # (the depth rows, the switch, the phase-B rows' reachability; the user 11-30).
    depth_s = seated_depth(clearance[n], reference_height[n])
    seated[n] = depth_s
    depth = live_depth(reference_height[n])
    live[n] = depth
    holding = position_error[n] <= holding_position and rotation_error[n] <= holding_rotation
    depth_star = effective_depth(depth, depth_s, holding, resting_allowance)
    effective[n] = depth_star
    interval_max[n, 4] = _nan_maximum(interval_max[n, 4], depth_star)
    interval_clear[n] = (interval_clear[n] and metrics_valid[n] and (not severe_table_collision[n])
                         and (not excessive_object_contact[n]))
    # The hand's load (the load-gated rows and the reach row's fine witness; the user 11-29): the tick's largest hand
    # body object force (object_safety.py, the overload check's reading) at the possession threshold; reference S2 for
    # the final hold.
    loaded = hand_peak[n] >= load_threshold
    interval_loaded[n] = interval_loaded[n] and loaded
    interval_loaded_any[n] = interval_loaded_any[n] or loaded
    # The object's support (table_support.object_supported, geometric on its centre; layout R, the user 11-29 / 11-30).
    # An arm without the support rule (best_progress.ARMS "support_rule", arm B: the user 11-30) reads it supported.
    height = (object_pose[n, 2] - origins[n, 2]) - table_height
    geometric = object_supported(object_pose[n, 0] - origins[n, 0], object_pose[n, 1] - origins[n, 1], height, x_low,
                                 x_high, y_low, y_high, below)
    supported = True
    if support_rule != 0:
        supported = geometric
    interval_supported[n] = interval_supported[n] and supported
    # On the table by height and supported (the reachability clock's earning ticks; Codex round 2 on f1b9b3e87, #2) -
    # whatever the arm's support rule.
    # A non-finite clearance never rests (Codex round 8, #3).
    interval_resting[n] = (interval_resting[n] and geometric and wp.isfinite(clearance[n])
                           and clearance[n] <= on_table_limit)
    # The centre not more than ``below`` under the top at every tick (the out-of-bounds ending's fall rule, the user
    # 11-30).
    interval_above[n] = interval_above[n] and height >= -below
    interval_contact[n] = interval_contact[n] and reference_possession[n]
    # A0's condition (the user 11-30): the thumb's distal pad and another finger's distal pad loaded.
    interval_pads[n] = interval_pads[n] and pad_pair[n]
    certified_before[n] = lift_certified[n]
    verified_before[n] = lift_verified[n]


# possession_witnesses' choice of witnesses per semantics: the loaded fingers, the side-realized ones, or the side-realized
# ones at the final stage only (side_witness_levels).
_WITNESSES_LOADED, _WITNESSES_SIDE, _WITNESSES_SIDE_AT_FINAL = 0, 1, 2


@wp.kernel
def _tick_reference_possession(
    signature: wp.array2d(dtype=wp.bool),
    side_realized: wp.array2d(dtype=wp.bool),
    level_in: wp.array(dtype=float),
    goal: wp.array(dtype=wp.int64),
    physical: wp.array(dtype=wp.bool),
    target_ids: wp.array(dtype=wp.int64),
    covered_rows: wp.array(dtype=wp.bool),
    finger_mask: wp.array2d(dtype=wp.bool),
    witnesses: int,
    ticks_per_level: float,
    final_stage_tick: float,
    minimum_fingers: wp.int64,
    reference_possession: wp.array(dtype=wp.bool),
    identity_possession: wp.array(dtype=wp.bool),
):
    n = wp.tid()
    level = level_in[n]
    # possession_witnesses(signature, side_realized, level): side_witness_levels per row (final_stage_mask at the final).
    side = witnesses == 1
    if witnesses == 2:
        side = wp.isfinite(level) and level * ticks_per_level >= final_stage_tick
    # ReferenceTable.slots: torch.searchsorted (the first row whose id is >= the goal; the ids are sorted and unique),
    # clamped to the last row, known when that row's id is the goal, covered when the row has reference fingers.
    value = goal[n]
    rows = target_ids.shape[0]
    low = int(0)
    high = rows
    while low < high:
        middle = (low + high) // 2
        if target_ids[middle] < value:
            low = middle + 1
        else:
            high = middle
    slot = wp.min(low, rows - 1)
    covered = low < rows and target_ids[slot] == value and covered_rows[slot]
    # reference_finger_count: the target's validated reference fingers among the witnesses.
    loaded = wp.int64(0)
    identity_loaded = wp.int64(0)
    for finger in range(5):
        witness = signature[n, finger]
        if witness and finger_mask[slot, finger]:
            identity_loaded = identity_loaded + wp.int64(1)
        if side:
            witness = side_realized[n, finger]
        if witness and finger_mask[slot, finger]:
            loaded = loaded + wp.int64(1)
    # reference_possession_of at POSSESSION_MIN_FINGERS: the level's witnesses and the identity ones (the loaded fingers).
    reference = physical[n]
    identity = physical[n]
    if covered:
        reference = loaded >= minimum_fingers
        identity = identity_loaded >= minimum_fingers
    reference_possession[n] = reference
    identity_possession[n] = identity


class TickKernels:
    """The four launches of the tick's small steps over the tracker's buffers (task_state._tick's reference
    possessions, then task_state._tick_after_contact). ``reference_possessions_apply`` and ``applies`` name the layouts
    they read; anything else takes the torch steps."""

    def __init__(self, tracker) -> None:
        self._tracker = tracker
        cfg = tracker.cfg
        self.device = tracker.post_lift_time_s.device
        self._prologue = CachedLaunch(_tick_prologue, self.device)
        self._support = CachedLaunch(_tick_support, self.device)
        self._final_hold = CachedLaunch(_tick_fixed_final_hold, self.device)
        self._possession = CachedLaunch(_tick_reference_possession, self.device)
        dt = tracker._env.physics_dt
        memory = tracker.contact_memory
        from manipulation.tasks.functional_grasping.core.sensing.possession import POSSESSION_MIN_FINGERS

        from .task_state import (
            POSSESSION_SEMANTICS,
            SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS,
            SIDE_REALIZED_POSSESSION_SEMANTICS,
        )

        # The witnesses of the configured semantics (None: one the kernel does not know takes the torch steps).
        self._witnesses = {POSSESSION_SEMANTICS: _WITNESSES_LOADED, SIDE_REALIZED_POSSESSION_SEMANTICS: _WITNESSES_SIDE,
                           SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS: _WITNESSES_SIDE_AT_FINAL}.get(
                               cfg.possession_semantics)
        self._possession_constants = (f32(TICKS_PER_LEVEL), f32(FINAL_STAGE_TICK - 0.01), int(POSSESSION_MIN_FINGERS))

        self._prologue_constants = (
            f32(TICKS_PER_LEVEL), f32(FINAL_STAGE_TICK - 0.01), f32(dt),
            int(memory.hold_ticks), int(memory.grace_ticks))
        self._support_constants = (
            f32(cfg.post_lift_clearance_m),
            reciprocal_f32(cfg.post_lift_clearance_m), f32(cfg.object_table_contact_force_n),
            f32(cfg.post_lift_object_table_contact_cost_rate), reciprocal_f32(cfg.prelift_clearance_m),
            int(cfg.object_table_press_cost_rate > 0.0), f32(cfg.hand_object_instant_limit_n),
            f32(cfg.object_table_press_allowance_n), f32(cfg.object_table_press_cost_rate),
            f32(cfg.object_table_press_max_cost_rate * dt), f32(dt),
            f32(cfg.pose_gate_release_distance_m))
        self._gravity = f32(abs(tracker._env.cfg.sim.gravity[2]))
        # The hand-load threshold: the possession threshold S2 compares each finger's load with (the user 11-29).
        self._load_threshold = f32(cfg.possession_finger_force_n)
        # The table top's height above the environment origin (the object centre's height: the support, the fall rule).
        self._table_height = f32(cfg.table_surface_height_m)
        count = tracker.post_lift_time_s.shape[0]
        # The steps' outputs the lifecycle and the lift read in the same tick (rewritten every tick).
        self.certified_before = torch.zeros(count, dtype=torch.bool, device=self.device)
        self.verified_before = torch.zeros_like(self.certified_before)

    def applies(self, contact, identity_possession, possession, reference_position_error) -> bool:
        t = self._tracker
        count = t.post_lift_time_s.shape[0]

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == (count, *shape))

        lifecycle, safety, memory, lift = t.lifecycle, t.safety, t.contact_memory, t.lift
        flags = (contact.direction, contact.same_side_active, contact.same_side_passed, identity_possession,
                 lift.certified, lift.verified, possession, t.episode_contact_gate,
                 safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
                 lifecycle.drop_latched, lifecycle.prelift_latched, memory.qualified,
                 memory.ever_qualified, t.object_table_contacting, t.airborne_ready, safety.current_table_contacting,
                 t.post_lift_object_table_contact, t.post_lift_hand_table_contact, t.final_pose_eligible,
                 t.target_metrics_valid, t.final_pose_eligible_alt, t.ladder.interval_clear, t.ladder.interval_loaded,
                 t.ladder.interval_loaded_any, t.ladder.interval_supported, t.ladder.interval_contact,
                 t.current_pad_pair, t.ladder.interval_pads, t.ladder.interval_resting, t.ladder.interval_above)
        floats = (t.episode_course_lambda, t.object_clearance_m,
                  t.object_table_contact_force_n, reference_position_error, t.hand_quality, t.target_position_error_m,
                  t.target_rotation_error_rad, t.target_node_way_max_m, t.target_node_angle_max_rad,
                  t.target_reference_height_m, t.target_seated_depth_m, t.target_reference_depth_m,
                  t.target_effective_depth_m, safety.hand_object_peak_n,
                  t.object_table_excess_impulse_n_s, safety.cumulative_table_cost,
                  t.post_lift_time_s, t.object_table_contact_after_prelift_time_s, t.airborne_time_s)
        mass = t._asset.data.body_mass.torch
        pose = t._asset.data.root_link_pose_w.torch
        force = t._object_table_force()
        origins = t._env.scene.env_origins
        return (all(ok(value, torch.bool) for value in flags) and all(ok(value, torch.float32) for value in floats)
                and all(ok(value, torch.int64) for value in (memory.s2_run, memory.missing_s2,
                                                              t.final_hold_steps_count, t.final_hold_steps_count_alt,
                                                              t.episode_goal_index))
                and ok(pose, torch.float32, 7) and pose.is_contiguous() and ok(origins, torch.float32, 3)
                and ok(force, torch.float32, 1, 1, 3)
                and origins.is_contiguous()
                and ok(t.ladder.interval_max, torch.float32, len(INTERVAL_COLUMNS))
                and t.ladder.interval_max.is_contiguous()
                and isinstance(mass, torch.Tensor) and mass.dtype == torch.float32 and mass.ndim == 2
                and mass.shape[0] == count and mass.device == self.device)

    def reference_possession_applies(self) -> bool:
        """Whether the tick's reference possession takes the launch: the layouts it reads and a known semantics."""
        t = self._tracker
        count = t.post_lift_time_s.shape[0]

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == shape)

        if self._witnesses is None or not (
                ok(t.current_contact_signature, torch.bool, count, 5) and ok(t.current_side_realized, torch.bool, count, 5)
                and ok(t.episode_course_lambda, torch.float32, count) and ok(t.episode_goal_index, torch.int64, count)
                and ok(t.current_possession, torch.bool, count)):
            return False
        table, mask = reference_finger_table(t)
        rows = table.target_ids.shape[0]
        return (rows > 0 and ok(table.target_ids, torch.int64, rows) and ok(table.covered, torch.bool, rows)
                and ok(mask, torch.bool, rows, 5))

    def reference_possession(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The tick's (reference possession - task_state.reference_possession_at at the current row's level -, the
        identity-witness possession) in one launch: the counts of the target's loaded validated reference fingers on the
        level's witnesses and on the loaded fingers, against POSSESSION_MIN_FINGERS."""
        t = self._tracker
        count = t.post_lift_time_s.shape[0]
        table, mask = reference_finger_table(t)
        reference = torch.empty(count, dtype=torch.bool, device=self.device)
        identity = torch.empty_like(reference)
        self._possession(count, (
            t.current_contact_signature, t.current_side_realized, t.episode_course_lambda, t.episode_goal_index,
            t.current_possession, table.target_ids, table.covered, mask, self._witnesses, *self._possession_constants,
            reference, identity))
        return reference, identity

    def prologue(self, contact, identity_possession, possession, identity_true) -> torch.Tensor:
        """The success gate (returned) and the contact memory of this tick."""
        t = self._tracker
        count = t.post_lift_time_s.shape[0]
        lifecycle, safety, memory = t.lifecycle, t.safety, t.contact_memory
        success_gate = torch.empty(count, dtype=torch.bool, device=self.device)
        self._prologue(count, (
            t.episode_course_lambda, contact.direction, contact.same_side_active, contact.same_side_passed,
            identity_possession, identity_true, t.episode_contact_gate, t.lift.certified, possession,
            safety.severe_table_collision_latched, safety.excessive_object_contact_latched, lifecycle.drop_latched,
            *self._prologue_constants, success_gate,
            memory.s2_run, memory.missing_s2, memory.qualified, memory.ever_qualified))
        return success_gate

    def support(self, reference_position_error) -> dict[str, torch.Tensor]:
        """This tick's recovery costs, press, post-lift timers and the lifecycle's derived inputs (returned by their
        update() names)."""
        t = self._tracker
        count = t.post_lift_time_s.shape[0]
        lifecycle, safety = t.lifecycle, t.safety
        number = lambda: torch.empty(count, dtype=torch.float32, device=self.device)
        flag = lambda: torch.empty(count, dtype=torch.bool, device=self.device)
        out = dict(post_lift_clearance_cost=number(), object_table_cost_rate=number(), lift_progress_quality=number(),
                   halted=flag(), far_from_reference=flag(), hand_cost=number(), target_height_ready=flag())
        self._support(count, (
            t.object_clearance_m, t.object_table_contact_force_n, t.object_table_contacting, t.airborne_ready,
            safety.current_table_contacting, lifecycle.drop_latched, lifecycle.prelift_latched,
            safety.severe_table_collision_latched, safety.excessive_object_contact_latched, reference_position_error,
            t.hand_quality, t._asset.data.body_mass.torch,
            self._gravity, *self._support_constants,
            t.object_table_excess_impulse_n_s, safety.cumulative_table_cost, t.post_lift_time_s,
            t.object_table_contact_after_prelift_time_s, t.post_lift_object_table_contact,
            t.post_lift_hand_table_contact, t.airborne_time_s, *out.values()))
        return out

    def fixed_final_hold(self, possession, reference_possession) -> tuple[torch.Tensor, torch.Tensor]:
        """The fixed final hold's tick, the tick's part of the ladder's control interval (``reference_possession`` the
        tick's) and (certified_before, verified_before) of the lift's coming tick."""
        t = self._tracker
        count = t.post_lift_time_s.shape[0]
        lifecycle, safety, ladder = t.lifecycle, t.safety, t.ladder
        self._final_hold(count, (
            t.final_pose_eligible, t.final_pose_eligible_alt, lifecycle.prelift_latched, possession,
            lifecycle.drop_latched, safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
            t.lift.certified, t.lift.verified, t.target_position_error_m, t.target_rotation_error_rad,
            t.target_node_way_max_m, t.target_node_angle_max_rad, t.target_metrics_valid, reference_possession,
            t.final_hold_steps_count, t.final_hold_steps_count_alt, ladder.interval_max, ladder.interval_clear,
            ladder.interval_loaded, ladder.interval_loaded_any, ladder.interval_supported, ladder.interval_contact,
            t.current_pad_pair, ladder.interval_pads, ladder.interval_resting, ladder.interval_above,
            self.certified_before, self.verified_before, t.object_clearance_m, t.target_reference_height_m,
            t.target_seated_depth_m, t.target_reference_depth_m, t.target_effective_depth_m, *t.effective_depth_constants,
            safety.hand_object_peak_n, self._load_threshold,
            t._asset.data.root_link_pose_w.torch, t._env.scene.env_origins, *SUPPORT_F32, int(t.support_rule),
            ON_TABLE_CLEARANCE_F32, self._table_height))
        return self.certified_before, self.verified_before


__all__ = ["TickKernels"]
