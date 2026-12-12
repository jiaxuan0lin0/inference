"""The ladder's control-boundary event (task_state.ladder_step; ladder.py, PLAN_D 2.3) as two Warp launches.

``_ladder_step`` - one thread per environment, a loop over the K rows - reads the control interval's error maxima and
its flags (accumulated by the physics ticks: ladder.LadderState.accumulate, the fused tick kernel), the lift's interval
verdict and the step's failure and time-out bits; it counts
the counting set's rows (ladder.counting_set, interval_qualifies: the palm, pad and D* gates, the hand-load, S2 and
thumb-pad gates, the switch's reachability certificate or F) and the current lift row's cumulative count (the user
12-11), confirms the deepest completed row (A0 and the switch with their anchors, ladder.anchors) or a lift row whose
count reached the hold and
pays it (ladder.advance_reference: every confirmed row's units, the paid / confirmed masks), the critic's d / c_d,
counts the hold attempts per row (ladder.hold_attempts), the lift rows' counting log and the payment size, writes the
step fields, the first payments, the funnel trackers and the end-of-step snapshot (LadderState.record), opens the next
interval, and where the row changed binds the new row from the row table (regime level, row id, limits, gates and
guidance flags, recall / K length, contact flags, lift active / strict) and starts the lift where B10 was confirmed
(lift.LiftState.start_lift: the rise T - z_obj, the tilt reference and the time). ``_memory_coupling_log`` then logs the contact memory's coupling on
the bound row (task_state._log_memory_coupling: the new row's flag; Codex PLAN_D code review 1 item 4; no potential
endpoints since the best-so-far shaping, 11-27, best_progress.py). The attempt, payment-size and coupling logs
count the training lanes only (``training`` the first lanes; the smoothness lanes are no episode metric).

Every value is the torch steps' (task_state._ladder_step_reference): comparisons and boolean algebra, int64 counters and
bit masks (the counting set and the qualified rows as int64 bit masks over the K <= 62 rows), the attempt and payment
counts as whole float64 increments (atomic adds: exact in any order), the coupling log as per-environment float64
sums (one thread per environment: the torch order), the table's float32 values copied, float32 differences and sums
where the torch steps form them (the payment: the passed rows' cumulative units plus the deepest row's). No floating-point contraction or fast math. Both kernels run on
CUDA (cached launches) and on the CPU (the same kernels, for the tests and CPU environments).
"""

from __future__ import annotations


import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.warp_math import f32

from .ladder import ATTEMPT_FIELDS, COUPLING_FIELDS, INTERVAL_COLUMNS, LIFT_HOLD_FIELDS, REFERENCE_REACH_MARGIN_M

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

# The attempt and coupling columns the kernel writes (ladder.ATTEMPT_FIELDS / COUPLING_FIELDS, in order).
_ATTEMPT_COLUMNS = ("started", "completed", "broken_other", "broken_contact", "broken_geometry", "censored_time_out",
                    "censored_failure")
_COUPLING_COLUMNS = ("gains", "losses", "gain_paid_rows", "loss_paid_rows")
_LIFT_HOLD_COLUMNS = ("intervals", "qualified", "passed", "passed_with_break")
if (ATTEMPT_FIELDS, COUPLING_FIELDS, LIFT_HOLD_FIELDS) != (_ATTEMPT_COLUMNS, _COUPLING_COLUMNS, _LIFT_HOLD_COLUMNS):
    raise RuntimeError("ladder_kernel's columns are written for ladder.ATTEMPT_FIELDS, COUPLING_FIELDS and "
                       "LIFT_HOLD_FIELDS.")
# The interval columns the kernel reads by position.
if INTERVAL_COLUMNS != ("palm_position", "palm_rotation", "pad_way", "pad_angle", "effective_reference_depth"):
    raise RuntimeError("ladder_kernel reads ladder.INTERVAL_COLUMNS by position.")


@wp.func
def _within(position: float, rotation: float, way: float, angle: float, r: int,
            palm_gate: wp.array(dtype=wp.bool), pad_gate: wp.array(dtype=wp.bool),
            table_position: wp.array(dtype=float), table_rotation: wp.array(dtype=float),
            table_node_position: wp.array(dtype=float), table_node_rotation: wp.array(dtype=float)):
    """ladder.within_row at row index r (a NaN fails a gated comparison)."""
    palm = position <= table_position[r] and rotation <= table_rotation[r]
    pads = way <= table_node_position[r] and angle <= table_node_rotation[r]
    return ((not palm_gate[r]) or palm) and ((not pad_gate[r]) or pads)


@wp.func
def _counted(row: wp.int64, h: wp.int64, rows: wp.int64, segment: wp.array(dtype=wp.int64),
             sequential: wp.array(dtype=wp.bool)):
    """Whether row id ``row`` is in the counting set A(h) (ladder.counting_set): the current row's segment above h and a
    sequential current row itself."""
    current = h + wp.int64(1)
    if current > rows:
        current = rows
    b = int(current) - 1
    in_set = segment[b] >= wp.int64(0) and segment[int(row) - 1] == segment[b] and row > h
    if sequential[b] and h < rows and row == current:
        in_set = True
    return in_set


@wp.kernel
def _ladder_step(
    interval_max: wp.array2d(dtype=float),
    interval_clear: wp.array(dtype=wp.bool),
    interval_loaded: wp.array(dtype=wp.bool),
    interval_loaded_any: wp.array(dtype=wp.bool),
    interval_supported: wp.array(dtype=wp.bool),
    interval_contact: wp.array(dtype=wp.bool),
    interval_pads: wp.array(dtype=wp.bool),
    hold_steps: wp.int64,
    training: int,
    interval_hold: wp.array(dtype=wp.bool),
    failed_in: wp.array(dtype=wp.bool),
    timeout_in: wp.array(dtype=wp.bool),
    goal: wp.array(dtype=wp.int64),
    episode_step: wp.array(dtype=wp.int64),
    rows: wp.int64,
    first_geometric: int,
    reach_margin: float,
    lift_row: wp.int64,
    strict_from_h: wp.int64,
    a0_row: wp.int64,
    b0_row: wp.int64,
    depth_first: wp.int64,
    depth_last: wp.int64,
    geometric_first: wp.int64,
    geometric_last: wp.int64,
    final_row: wp.int64,
    table_hold: wp.array(dtype=wp.bool),
    table_segment: wp.array(dtype=wp.int64),
    table_contact_hold: wp.array(dtype=wp.bool),
    table_hold_multiple: wp.array(dtype=wp.int64),
    table_units: wp.array(dtype=float),
    table_units_cum: wp.array(dtype=float),
    table_sequential: wp.array(dtype=wp.bool),
    table_palm_gate: wp.array(dtype=wp.bool),
    table_pad_gate: wp.array(dtype=wp.bool),
    table_loaded: wp.array(dtype=wp.bool),
    table_reachable: wp.array(dtype=wp.bool),
    table_depth_gate: wp.array(dtype=wp.bool),
    table_depth: wp.array(dtype=float),
    table_contact: wp.array(dtype=wp.bool),
    table_thumb_pads: wp.array(dtype=wp.bool),
    table_contact_gate: wp.array(dtype=wp.bool),
    table_shape: wp.array(dtype=wp.bool),
    table_coupled: wp.array(dtype=wp.bool),
    table_recall: wp.array(dtype=wp.bool),
    table_kept: wp.array(dtype=wp.bool),
    table_completion: wp.array(dtype=wp.bool),
    table_contact_required: wp.array(dtype=wp.bool),
    table_active: wp.array(dtype=wp.bool),
    table_strict: wp.array(dtype=wp.bool),
    table_level: wp.array(dtype=float),
    table_position: wp.array(dtype=float),
    table_rotation: wp.array(dtype=float),
    table_node_position: wp.array(dtype=float),
    table_node_rotation: wp.array(dtype=float),
    table_recall_length: wp.array(dtype=float),
    h_io: wp.array(dtype=wp.int64),
    c_io: wp.array2d(dtype=wp.int64),
    d_out: wp.array(dtype=wp.int64),
    c_d_out: wp.array(dtype=wp.int64),
    confirmed_mask: wp.array(dtype=wp.int64),
    paid_mask: wp.array(dtype=wp.int64),
    paid_count: wp.array(dtype=wp.int64),
    attempts: wp.array2d(dtype=wp.float64),
    delta_counts: wp.array(dtype=wp.float64),
    h0: wp.array(dtype=wp.int64),
    start_source: wp.array(dtype=wp.int64),
    step_delta_paid: wp.array(dtype=wp.int64),
    step_payment: wp.array(dtype=float),
    step_deepest: wp.array(dtype=wp.int64),
    step_final: wp.array(dtype=wp.bool),
    step_failed: wp.array(dtype=wp.bool),
    step_timeout: wp.array(dtype=wp.bool),
    reach_step: wp.array2d(dtype=wp.int64),
    loaded_seen: wp.array(dtype=wp.bool),
    contact_run: wp.array(dtype=wp.int64),
    contact_run_max: wp.array(dtype=wp.int64),
    geometry_ready: wp.array(dtype=wp.bool),
    ended_target: wp.array(dtype=wp.int64),
    ended_h: wp.array(dtype=wp.int64),
    ended_h0: wp.array(dtype=wp.int64),
    ended_paid: wp.array(dtype=wp.int64),
    ended_confirmed_mask: wp.array(dtype=wp.int64),
    ended_paid_mask: wp.array(dtype=wp.int64),
    ended_final: wp.array(dtype=wp.bool),
    ended_failed: wp.array(dtype=wp.bool),
    ended_timeout: wp.array(dtype=wp.bool),
    ended_source: wp.array(dtype=wp.int64),
    ended_reach_step: wp.array2d(dtype=wp.int64),
    ended_loaded_seen: wp.array(dtype=wp.bool),
    ended_contact_run_max: wp.array(dtype=wp.int64),
    ended_geometry_ready: wp.array(dtype=wp.bool),
    level: wp.array(dtype=float),
    course_level: wp.array(dtype=wp.int64),
    position_tolerance: wp.array(dtype=float),
    rotation_tolerance: wp.array(dtype=float),
    node_position_tolerance: wp.array(dtype=float),
    node_rotation_tolerance: wp.array(dtype=float),
    recall_length: wp.array(dtype=float),
    palm_gate: wp.array(dtype=wp.bool),
    pad_gate: wp.array(dtype=wp.bool),
    contact_gate: wp.array(dtype=wp.bool),
    shape: wp.array(dtype=wp.bool),
    coupled: wp.array(dtype=wp.bool),
    recall: wp.array(dtype=wp.bool),
    kept: wp.array(dtype=wp.bool),
    contact_required: wp.array(dtype=wp.bool),
    completion_contact: wp.array(dtype=wp.bool),
    lift_active: wp.array(dtype=wp.bool),
    lift_strict: wp.array(dtype=wp.bool),
    table_node: wp.array(dtype=wp.bool),
    memory_ever_qualified: wp.array(dtype=wp.bool),
    memory_s2_run: wp.array(dtype=wp.int64),
    memory_hold_ticks: wp.int64,
    possession: wp.array(dtype=wp.bool),
    first_paid_finger: wp.array(dtype=wp.bool),
    first_paid_s2: wp.array(dtype=wp.bool),
    ended_first_paid_finger: wp.array(dtype=wp.bool),
    ended_first_paid_s2: wp.array(dtype=wp.bool),
    ended_last_s2: wp.array(dtype=wp.bool),
    ended_last_s2_full: wp.array(dtype=wp.bool),
    switched: wp.array(dtype=wp.bool),
    h_max: wp.array(dtype=wp.int64),
    lift_streak: wp.array(dtype=wp.int64),
    lift_holds: wp.array2d(dtype=wp.float64),
    step_final_contiguous: wp.array(dtype=wp.bool),
    ended_final_contiguous: wp.array(dtype=wp.bool),
    height_target: wp.array(dtype=float),
    object_pose: wp.array2d(dtype=float),
    body_pose: wp.array3d(dtype=float),
    palm: int,
    lift_time: wp.array(dtype=float),
    c_rise: wp.array(dtype=float),
    reference_quat: wp.array2d(dtype=float),
    start_time: wp.array(dtype=float),
    reach_row: wp.int64,
    interval_above: wp.array(dtype=wp.bool),
    step_supported: wp.array(dtype=wp.bool),
    step_new_high: wp.array(dtype=wp.bool),
    contact_window: wp.array(dtype=wp.bool),
    a0_run: wp.array(dtype=wp.int64),
    step_fresh_paid: wp.array(dtype=wp.int64),
    step_h_delta: wp.array(dtype=wp.int64),
):
    n = wp.tid()
    h = h_io[n]
    failed = failed_in[n]
    timeout = timeout_in[n]
    one = wp.int64(1)
    # The logs (attempts, payment sizes) count the training lanes only.
    logged = n < training
    clear = interval_clear[n]
    loaded = interval_loaded[n]
    contact = interval_contact[n]
    pads = interval_pads[n]
    position = interval_max[n, 0]
    rotation = interval_max[n, 1]
    way = interval_max[n, 2]
    angle = interval_max[n, 3]
    supported = interval_supported[n]
    depth = interval_max[n, 4]
    base = clear and supported and (not failed)
    # The reachability criterion (ladder.reach_criterion, its Warp copy): the effective depth D* <= the margin at every
    # tick; the final grasp F (ladder.final_qualified): the final-hold row's palm and pad limits with reference S2 - the
    # switch's certificate either.
    reach_ok = depth <= reach_margin
    final_ok = base and contact and _within(position, rotation, way, angle, int(final_row) - 1, table_palm_gate,
                                            table_pad_gate, table_position, table_rotation, table_node_position,
                                            table_node_rotation)
    # The counting set A(h) and the qualified hold rows as bit masks; the deepest completed row k* (advance_reference).
    counting_bits = wp.int64(0)
    qualified_bits = wp.int64(0)
    deepest = wp.int64(0)
    for k in range(int(rows)):
        row = wp.int64(k + 1)
        bit = one << wp.int64(k)
        in_set = _counted(row, h, rows, table_segment, table_sequential)
        own = (_within(position, rotation, way, angle, k, table_palm_gate, table_pad_gate, table_position,
                       table_rotation, table_node_position, table_node_rotation)
               and ((not table_depth_gate[k]) or depth <= table_depth[k])
               and ((not table_loaded[k]) or loaded)
               and ((not table_contact[k]) or contact)
               and ((not table_thumb_pads[k]) or pads)
               and ((not table_reachable[k]) or reach_ok))
        qualified = table_hold[k] and base and (own or (table_reachable[k] and final_ok))
        if in_set:
            counting_bits = counting_bits | bit
        if qualified:
            qualified_bits = qualified_bits | bit
        if in_set and qualified and c_io[n, k] + one >= hold_steps * table_hold_multiple[k]:
            deepest = row
    held = deepest > wp.int64(0) and (not failed)
    qualified_a0 = (qualified_bits & (one << (a0_row - one))) != wp.int64(0)
    # A0's start window (ladder.advance_reference): at h = 0 it closes where the interval fails A0; once h > 0 it is
    # closed; a failure step keeps it.
    contact_after = contact_window[n]
    if not failed:
        if h == wp.int64(0):
            contact_after = contact_after and qualified_a0
        else:
            contact_after = False
    # The anchors (ladder.anchors): A0's - the consecutive prefix of the depth rows the interval qualifies -, the
    # switch's - the highest of B1 .. B9 the interval meets (the consecutive prefix by palm / pad bands, the hand loaded,
    # clear), else B0 (the switch confirms in ladder A, after A0's contact).
    a_anchor = wp.int64(0)
    a_open = bool(True)
    for kk in range(int(depth_first) - 1, int(depth_last)):
        if a_open and (qualified_bits & (one << wp.int64(kk))) != wp.int64(0):
            a_anchor = wp.int64(kk + 1)
        else:
            a_open = False
    clear_running = clear and (not failed)
    b_rows = wp.int64(0)
    b_open = bool(True)
    for kk in range(int(geometric_first) - 1, int(geometric_last)):
        if b_open and clear_running and loaded and _within(position, rotation, way, angle, kk, table_palm_gate,
                                                           table_pad_gate, table_position, table_rotation,
                                                           table_node_position, table_node_rotation):
            b_rows = wp.int64(kk + 1)
        else:
            b_open = False
    b_anchor = b0_row
    if b_rows > wp.int64(0):
        b_anchor = b_rows
    held_top = deepest
    if deepest == a0_row and a_anchor > held_top:
        held_top = a_anchor
    if deepest == reach_row and b_anchor > held_top:
        held_top = b_anchor
    from_start = held and deepest == a0_row and contact_after
    # B0 passed by a deeper B row: implied, unpaid (ladder.advance_reference).
    implied = held and h < b0_row and deepest > b0_row
    # The lift rows 11 ... 11.8 and 12 (ladder.advance_reference; the user 12-11): a qualifying interval adds one to the
    # current row's episode count, hold_steps confirm it (one per step), no support rule; the streak of consecutive
    # qualifying intervals tells a contiguous pass.
    current = h + one
    if current > rows:
        current = rows
    lift_counted = h >= lift_row - one and h < rows and lift_active[n] and (not failed)
    credit = lift_counted and interval_hold[n]
    lift_count = c_io[n, int(current) - 1]
    if credit:
        lift_count = lift_count + one
    lift_pass = credit and lift_count >= hold_steps
    streak = wp.int64(0)
    if credit:
        streak = lift_streak[n] + one
    contiguous = lift_pass and streak >= hold_steps
    window = lift_pass and h < strict_from_h
    strict = lift_pass and h >= strict_from_h
    confirmed = h
    if held:
        confirmed = held_top
    if window:
        confirmed = h + one
    if strict:
        confirmed = rows
    if failed:
        confirmed = h
    # Every confirmed row pays its units: the rows passed together, then the deepest row's (the user 11-29: flat); the
    # A0 held from the start nothing, B0 passed by a deeper B row nothing (implied), anchored rows nothing.
    payment = float(0.0)
    if held:
        r = int(deepest) - 1
        payment = (table_units_cum[r] - table_units_cum[int(h)]) + table_units[r]
        if implied:
            payment = payment - table_units[int(b0_row) - 1]
        if from_start:
            payment = 0.0
    if window:
        payment = table_units[int(h)]
    # Row 12 pays no unit here: ladder.LadderState.pay_holds spreads ladder.STRICT_ROW_TOTAL over its window (and every
    # paid row's units over its hold steps; the payment below is the record's, the logs').
    if strict or failed:
        payment = 0.0
    paid_top = confirmed
    if held:
        paid_top = deepest
    new_bits = wp.int64(0)
    if paid_top > h:
        new_bits = (one << paid_top) - (one << h)
    if implied:
        new_bits = new_bits - (one << (b0_row - one))
    if from_start or failed:
        new_bits = wp.int64(0)
    delta_paid = confirmed - h
    paid = paid_mask[n] | new_bits
    # The rows paid for the first time (LadderState.record).
    fresh_bits = new_bits & (paid_mask[n] ^ wp.int64(-1))
    fresh_count = wp.int64(0)
    passed = confirmed
    # Every row: the new counts, the hold attempts, the critic's d and the first payments.
    unit = wp.float64(1.0)
    step = episode_step[n]
    d = confirmed
    for k in range(int(rows)):
        row = wp.int64(k + 1)
        bit = one << wp.int64(k)
        in_set = (counting_bits & bit) != wp.int64(0)
        qualified = (qualified_bits & bit) != wp.int64(0)
        old = c_io[n, k]
        new = old
        if not failed:
            new = wp.int64(0)
            if in_set and qualified:
                new = old + one
            # A0's count of this boundary before the confirmation's restart (ladder.LadderEvent.a0_run).
            if row == a0_row:
                a0_run[n] = new
            if held and row <= held_top:
                new = wp.int64(0)
            # The lift rows keep their counts; the current one gains a qualifying interval.
            if table_active[k]:
                new = old
                if credit and row == current:
                    new = old + one
            c_io[n, k] = new
        elif row == a0_row:
            a0_run[n] = old
        # An attempt completes where its row is paid at this boundary (ladder.hold_attempts).
        paid_now = held and ((new_bits & bit) != wp.int64(0) or (implied and row == b0_row))
        if logged and in_set and (not failed):
            if old == wp.int64(0) and qualified:
                wp.atomic_add(attempts, k, 0, unit)
            if old >= one and (not qualified) and (not paid_now):
                if not (clear and supported):
                    wp.atomic_add(attempts, k, 2, unit)
                elif ((table_contact[k] and (not contact)) or (table_loaded[k] and (not loaded))
                      or (table_thumb_pads[k] and (not pads))):
                    wp.atomic_add(attempts, k, 3, unit)
                else:
                    wp.atomic_add(attempts, k, 4, unit)
            if timeout and new >= one and new < hold_steps * table_hold_multiple[k]:
                wp.atomic_add(attempts, k, 5, unit)
        if logged and paid_now and table_hold[k]:
            wp.atomic_add(attempts, k, 1, unit)
        if logged and in_set and failed and old >= one and old < hold_steps * table_hold_multiple[k]:
            wp.atomic_add(attempts, k, 6, unit)
        if table_hold[k] and qualified and row > confirmed:
            d = row
        if (fresh_bits & bit) != wp.int64(0):
            fresh_count = fresh_count + one
            reach_step[n, k] = step
        ended_reach_step[n, k] = reach_step[n, k]
    c_d = wp.int64(0)
    if d > confirmed and _counted(d, confirmed, rows, table_segment, table_sequential):
        c_d = c_io[n, int(d) - 1]
    # On the lift rows the current row's count (the row after d = h', the critic's target row).
    if confirmed >= lift_row - one:
        after = confirmed + one
        if after > rows:
            after = rows
        c_d = c_io[n, int(after) - 1]
    d_out[n] = d
    c_d_out[n] = c_d
    if logged and fresh_count > wp.int64(0):
        wp.atomic_add(delta_counts, int(fresh_count) - 1, unit)
    # The lift rows' counting log (LadderState.lift_holds) by the step-start row, and the streak: kept on a failure
    # step and off the lift rows, restarted by a pass.
    if lift_counted:
        j = int(h - (lift_row - one))
        if logged:
            wp.atomic_add(lift_holds, j, 0, unit)
            if credit:
                wp.atomic_add(lift_holds, j, 1, unit)
            if lift_pass:
                wp.atomic_add(lift_holds, j, 2, unit)
                if not contiguous:
                    wp.atomic_add(lift_holds, j, 3, unit)
        if lift_pass:
            streak = wp.int64(0)
        lift_streak[n] = streak
    # The funnel (R1).
    seen = loaded_seen[n]
    run = contact_run[n]
    ready = geometry_ready[n]
    if not failed:
        seen = seen or interval_loaded_any[n]
        run = wp.int64(0)
        if pads and supported and clear:
            run = contact_run[n] + wp.int64(1)
        if h == wp.int64(0) and clear and _within(
                position, rotation, way, angle, first_geometric, table_palm_gate, table_pad_gate, table_position,
                table_rotation, table_node_position, table_node_rotation):
            ready = True
    run_max = contact_run_max[n]
    if run > run_max:
        run_max = run
    loaded_seen[n] = seen
    contact_run[n] = run
    contact_run_max[n] = run_max
    geometry_ready[n] = ready
    # The state, the step fields and the snapshot. The b1 diagnostic first: the episode's first payment (its lowest row
    # h + 1) on a finger row, and whether the memory had qualified by then (ladder.LadderState.record).
    finger_first = first_paid_finger[n]
    s2_first = first_paid_s2[n]
    if paid_count[n] == wp.int64(0) and delta_paid > wp.int64(0) and table_node[int(h)]:
        finger_first = True
        if memory_ever_qualified[n]:
            s2_first = True
    first_paid_finger[n] = finger_first
    first_paid_s2[n] = s2_first
    reached = h_max[n]
    # A new episode high (LadderState.record; the user 11-29: the best-so-far records reset in its hold window).
    step_new_high[n] = confirmed > reached and (not failed)
    step_supported[n] = supported
    if confirmed > reached:
        reached = confirmed
    h_max[n] = reached
    count = paid_count[n] + fresh_count
    confirmed_bits = (one << passed) - one
    is_final = passed == rows and delta_paid > wp.int64(0) and (not failed)
    stored_deepest = deepest
    if failed:
        stored_deepest = wp.int64(0)
    h_io[n] = passed
    step_fresh_paid[n] = fresh_count
    step_h_delta[n] = passed - h
    contact_window[n] = contact_after
    confirmed_mask[n] = confirmed_bits
    paid_mask[n] = paid
    paid_count[n] = count
    step_delta_paid[n] = delta_paid
    step_payment[n] = payment
    step_deepest[n] = stored_deepest
    step_failed[n] = failed
    step_timeout[n] = timeout
    step_final[n] = is_final
    step_final_contiguous[n] = is_final and contiguous
    ended_first_paid_finger[n] = finger_first
    ended_first_paid_s2[n] = s2_first
    ended_last_s2[n] = possession[n]
    ended_last_s2_full[n] = memory_s2_run[n] >= memory_hold_ticks
    ended_target[n] = goal[n]
    ended_h[n] = reached
    ended_h0[n] = h0[n]
    ended_paid[n] = count
    ended_confirmed_mask[n] = confirmed_bits
    ended_paid_mask[n] = paid
    ended_final[n] = is_final
    ended_final_contiguous[n] = is_final and contiguous
    ended_failed[n] = failed
    ended_timeout[n] = timeout
    ended_source[n] = start_source[n]
    ended_loaded_seen[n] = seen
    ended_contact_run_max[n] = run_max
    ended_geometry_ready[n] = ready
    # The next interval.
    for column in range(interval_max.shape[1]):
        interval_max[n, column] = -wp.inf
    interval_clear[n] = True
    interval_loaded[n] = True
    interval_loaded_any[n] = False
    interval_supported[n] = True
    interval_contact[n] = True
    interval_pads[n] = True
    interval_above[n] = True
    # The new row's binding where the row changed (task_state._bind_switched), the clocks, the hand column.
    moved = passed != h
    switched[n] = moved
    if moved:
        row_id = passed + one
        if row_id > rows:
            row_id = rows
        q = int(row_id) - 1
        level[n] = table_level[q]
        course_level[n] = row_id
        position_tolerance[n] = table_position[q]
        rotation_tolerance[n] = table_rotation[q]
        node_position_tolerance[n] = table_node_position[q]
        node_rotation_tolerance[n] = table_node_rotation[q]
        recall_length[n] = table_recall_length[q]
        palm_gate[n] = table_palm_gate[q]
        pad_gate[n] = table_pad_gate[q]
        contact_gate[n] = table_contact_gate[q]
        shape[n] = table_shape[q]
        coupled[n] = table_coupled[q]
        recall[n] = table_recall[q]
        kept[n] = table_kept[q]
        contact_required[n] = table_contact_required[q]
        completion_contact[n] = table_completion[q] or table_contact_gate[q]
        # B10's confirmation (a lift row bound from below; a failure step confirms nothing) starts the lift
        # (lift.LiftState.start_lift): the rise T - z_obj, the palm orientation and the time of this boundary.
        if table_active[q] and not lift_active[n]:
            c_rise[n] = height_target[n] - object_pose[n, 2]
            for k in range(4):
                reference_quat[n, k] = body_pose[n, palm, 3 + k]
            start_time[n] = lift_time[n]
        lift_active[n] = table_active[q]
        lift_strict[n] = table_strict[q]


@wp.kernel
def _memory_coupling_log(
    training: int,
    coupled: wp.array(dtype=wp.bool),
    memory_qualified: wp.array(dtype=wp.bool),
    memory_q_previous: wp.array(dtype=wp.bool),
    step_fresh_paid: wp.array(dtype=wp.int64),
    coupling: wp.array2d(dtype=wp.float64),
):
    """The contact memory's coupling log (task_state._log_memory_coupling) on the bound row - its coupled flag -; the
    training lanes only."""
    n = wp.tid()
    qualified_now = memory_qualified[n]
    previous = memory_q_previous[n]
    is_coupled = coupled[n] and n < training
    gained = is_coupled and qualified_now and (not previous)
    lost = is_coupled and (not qualified_now) and previous
    paid_rows = wp.float64(step_fresh_paid[n])
    unit = wp.float64(1.0)
    # The torch steps add 0.0 to the other columns (a no-op on these sums).
    if gained:
        coupling[n, 0] = coupling[n, 0] + unit
        coupling[n, 2] = coupling[n, 2] + paid_rows
    if lost:
        coupling[n, 1] = coupling[n, 1] + unit
        coupling[n, 3] = coupling[n, 3] + paid_rows
    memory_q_previous[n] = qualified_now


def _launch(kernel, cache, dim, args, device) -> None:
    """One launch: ``cache`` a CachedLaunch on CUDA, else wp.launch on the CPU with zero-copy views."""
    if cache is not None:
        cache(dim, args)
        return
    dtypes = [arg.type.dtype if hasattr(arg.type, "dtype") else None for arg in kernel.adj.args]
    inputs = [wp.from_torch(value, dtype=dtype) if isinstance(value, torch.Tensor) else value
              for value, dtype in zip(args, dtypes)]
    wp.launch(kernel, dim=dim, inputs=inputs, device=str(device))


class LadderKernel:
    """The ladder event's two launches over the tracker's buffers (task_state.ladder_step). ``applies`` names the
    layouts they read; anything else takes the torch steps."""

    def __init__(self, tracker) -> None:
        self._tracker = tracker
        self.device = tracker.ladder.h.device
        if self.device.type == "cuda":
            from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

            self._step = CachedLaunch(_ladder_step, self.device)
            self._coupling = CachedLaunch(_memory_coupling_log, self.device)
        else:
            self._step = self._coupling = None
        self.switched = torch.zeros(tracker.ladder.h.shape[0], dtype=torch.bool, device=self.device)
        self._reach_margin = f32(REFERENCE_REACH_MARGIN_M)

    def _row_buffers(self):
        """The tracker's row-bound buffers in the kernel's order."""
        t = self._tracker
        return (t.episode_course_lambda, t.episode_course_level, t.episode_position_tolerance_m,
                t.episode_rotation_tolerance_rad, t.episode_node_position_tolerance_m,
                t.episode_node_rotation_tolerance_rad, t.episode_recall_length_m, t.episode_palm_gate,
                t.episode_pad_gate,
                t.episode_contact_gate, t.episode_shape, t.episode_coupled, t.episode_recall, t.episode_kept,
                t.episode_contact_required, t.episode_completion_contact, t.lift.active, t.lift.strict)

    def applies(self, failed: torch.Tensor, timeout: torch.Tensor) -> bool:
        t = self._tracker
        count = t.ladder.h.shape[0]

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == (count, *shape) and value.is_contiguous())

        lift, ladder = t.lift, t.ladder
        floats = (t.episode_course_lambda, t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad,
                  t.episode_node_position_tolerance_m, t.episode_node_rotation_tolerance_rad,
                  t.episode_recall_length_m, ladder.step_payment, lift.height_target, lift.time_s, lift.c_rise,
                  lift.start_time_s)
        flags = (ladder.interval_clear, ladder.interval_loaded, ladder.interval_loaded_any, ladder.interval_supported,
                 ladder.interval_contact, ladder.interval_pads, ladder.step_supported, ladder.step_new_high,
                 lift.interval_hold, failed, timeout, ladder.step_final_contiguous, ladder.ended_final_contiguous,
                 ladder.step_final, ladder.step_failed, ladder.step_timeout, ladder.loaded_seen, ladder.geometry_ready,
                 ladder.ended_final, ladder.ended_failed, ladder.ended_timeout, ladder.ended_loaded_seen,
                 ladder.ended_geometry_ready, t.episode_palm_gate, t.episode_pad_gate, t.episode_contact_gate,
                 t.episode_shape, t.episode_coupled, t.episode_recall, t.episode_kept, t.episode_contact_required,
                 t.episode_completion_contact, lift.active, lift.strict, t.contact_memory.qualified,
                 t.memory_q_previous, t.contact_memory.ever_qualified, t.current_possession, ladder.first_paid_finger,
                 ladder.first_paid_s2, ladder.ended_first_paid_finger, ladder.ended_first_paid_s2,
                 ladder.ended_last_s2, ladder.ended_last_s2_full, ladder.contact_window, ladder.interval_above)
        longs = (t.episode_goal_index, t._env.episode_length_buf, ladder.h, ladder.d, ladder.c_d,
                 ladder.confirmed_mask, ladder.paid_mask, ladder.paid_count,
                 ladder.h0, ladder.start_source, ladder.step_delta_paid, ladder.step_deepest,
                 ladder.contact_run, ladder.contact_run_max, ladder.ended_target, ladder.ended_h, ladder.ended_h0,
                 ladder.ended_paid, ladder.ended_confirmed_mask, ladder.ended_paid_mask,
                 ladder.ended_source, ladder.ended_contact_run_max, t.episode_course_level,
                 t.contact_memory.s2_run, ladder.h_max, ladder.lift_streak, ladder.a0_run,
                 ladder.step_fresh_paid, ladder.step_h_delta)
        K = ladder.K
        table_lift_row = t._ladder_table.lift_row
        body_pose = t._robot.data.body_link_pose_w.torch
        return (all(ok(value, torch.float32) for value in floats) and all(ok(value, torch.bool) for value in flags)
                and all(ok(value, torch.int64) for value in longs)
                and ok(lift.reference_quat, torch.float32, 4) and ok(t._asset.data.root_link_pose_w.torch, torch.float32, 7)
                and isinstance(body_pose, torch.Tensor) and body_pose.dtype == torch.float32 and body_pose.ndim == 3
                and body_pose.shape[0] == count and body_pose.shape[2] == 7 and body_pose.device == self.device
                and body_pose.is_contiguous()
                and ok(ladder.c, torch.int64, K)
                and ok(ladder.reach_step, torch.int64, K) and ok(ladder.ended_reach_step, torch.int64, K)
                and ok(ladder.interval_max, torch.float32, len(INTERVAL_COLUMNS))
                and ok(ladder.coupling, torch.float64, len(COUPLING_FIELDS))
                and ladder.attempts.shape == (K, len(ATTEMPT_FIELDS)) and ladder.attempts.dtype == torch.float64
                and ladder.attempts.is_contiguous() and ladder.attempts.device == self.device
                and ladder.lift_holds.shape == (K - table_lift_row + 1, len(LIFT_HOLD_FIELDS))
                and ladder.lift_holds.dtype == torch.float64 and ladder.lift_holds.is_contiguous()
                and ladder.lift_holds.device == self.device
                and ladder.delta_counts.shape == (K,) and ladder.delta_counts.dtype == torch.float64
                and ladder.delta_counts.device == self.device)

    def step(self, failed: torch.Tensor, timeout: torch.Tensor) -> torch.Tensor:
        """The event of every environment; returns the switched mask (a buffer of this object)."""
        t = self._tracker
        lift, ladder, table = t.lift, t.ladder, t._ladder_table
        count = ladder.h.shape[0]
        _launch(_ladder_step, self._step, count, (
            ladder.interval_max, ladder.interval_clear, ladder.interval_loaded, ladder.interval_loaded_any,
            ladder.interval_supported, ladder.interval_contact, ladder.interval_pads, ladder.hold_steps,
            int(ladder.training_lanes),
            lift.interval_hold, failed, timeout, t.episode_goal_index, t._env.episode_length_buf,
            table.K, table.geometric_rows[0] - 1, self._reach_margin, table.lift_row,
            table.strict_from_h, table.contact_rows[0], table.b0_row, table.depth_rows[0], table.depth_rows[-1],
            table.geometric_rows[0], table.geometric_rows[-1], table.final_hold_row,
            table.hold, table.segment, table.contact_hold, table.hold_multiple, table.units, table.units_cum,
            table.sequential,
            table.palm_gate, table.pad_gate, table.loaded, table.reachable, table.depth_gate, table.depth_m,
            table.contact, table.thumb_pads, table.contact_gate,
            table.shape, table.coupled, table.recall, table.kept, table.completion_contact, table.contact_required,
            table.lift_active, table.lift_strict, table.level, table.position_m, table.rotation_rad,
            table.node_position_m, table.node_rotation_rad, table.recall_length_m,
            ladder.h, ladder.c, ladder.d, ladder.c_d, ladder.confirmed_mask, ladder.paid_mask, ladder.paid_count,
            ladder.attempts, ladder.delta_counts, ladder.h0, ladder.start_source,
            ladder.step_delta_paid, ladder.step_payment, ladder.step_deepest,
            ladder.step_final, ladder.step_failed, ladder.step_timeout, ladder.reach_step,
            ladder.loaded_seen, ladder.contact_run, ladder.contact_run_max, ladder.geometry_ready,
            ladder.ended_target, ladder.ended_h, ladder.ended_h0, ladder.ended_paid,
            ladder.ended_confirmed_mask, ladder.ended_paid_mask, ladder.ended_final, ladder.ended_failed,
            ladder.ended_timeout, ladder.ended_source, ladder.ended_reach_step, ladder.ended_loaded_seen,
            ladder.ended_contact_run_max, ladder.ended_geometry_ready,
            *self._row_buffers(), table.node, t.contact_memory.ever_qualified, t.contact_memory.s2_run,
            t.contact_memory.hold_ticks,
            t.current_possession, ladder.first_paid_finger, ladder.first_paid_s2, ladder.ended_first_paid_finger,
            ladder.ended_first_paid_s2, ladder.ended_last_s2, ladder.ended_last_s2_full, self.switched,
            ladder.h_max, ladder.lift_streak, ladder.lift_holds, ladder.step_final_contiguous,
            ladder.ended_final_contiguous, lift.height_target,
            t._asset.data.root_link_pose_w.torch, t._robot.data.body_link_pose_w.torch, int(t._grasp_palm_body_id),
            lift.time_s, lift.c_rise, lift.reference_quat, lift.start_time_s,
            table.reach_row, ladder.interval_above,
            ladder.step_supported,
            ladder.step_new_high, ladder.contact_window, ladder.a0_run,
            ladder.step_fresh_paid, ladder.step_h_delta), self.device)
        return self.switched

    def coupling_log(self) -> None:
        """The contact memory's coupling log of every environment on its bound row (after the step's binding)."""
        t = self._tracker
        ladder = t.ladder
        _launch(_memory_coupling_log, self._coupling, ladder.h.shape[0], (
            int(ladder.training_lanes), t.episode_coupled, t.contact_memory.qualified, t.memory_q_previous,
            ladder.step_fresh_paid, ladder.coupling), self.device)


__all__ = ["LadderKernel"]
