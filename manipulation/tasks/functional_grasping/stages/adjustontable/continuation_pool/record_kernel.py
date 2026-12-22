"""The recorder's per-frame bookkeeping (ContinuationPool._record_frames) as two launches after the frame's capture.

The capture (state_gather) writes each recording lane's frame into its ring page record_frame % (hold + 1) and counts
its non-finite columns. ``_record_frame`` then evaluates, per lane, what the torch steps did over the lanes: the frame's
errors, restorability and h into the ring, the supported run, the fallback decided ``hold`` frames after its capture
(its score, the finiteness test, the comparison with the lane's best), the paid milestone frame, the best slot's errors,
score, h and milestone flag, the burn-in window adoption (BurnIn.adopt, the fallback's then the milestone's) and the
frame counter. ``_copy_best`` copies the chosen ring page into the best slot's state - only where a frame was adopted
(the torch steps rewrote every lane's row). The frame score is torch's (errors * weights).sum(-1) bit for bit: its
four products summed as (t0 + t2) + (t1 + t3), the order torch's CUDA reduction takes for a row of four (measured
12-18, every row count); the module compiles without floating-point contraction. A lane's state is finite when its
capture counted no non-finite column (the ring keeps each page's count beside the page)."""

from __future__ import annotations

import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import KernelLaunch

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

ERRORS = 5


@wp.func
def _score(e0: float, e1: float, e2: float, e3: float, weights: wp.array(dtype=float)):
    t0 = e0 * weights[0]
    t1 = e1 * weights[1]
    t2 = e2 * weights[2]
    t3 = e3 * weights[3]
    return (t0 + t2) + (t1 + t3)


@wp.kernel
def _record_frame(
    ids: wp.array(dtype=wp.int64),
    slots: wp.array(dtype=wp.int64),
    active: wp.array(dtype=wp.bool),
    milestone: wp.array(dtype=wp.bool),
    hold: wp.int64,
    nonfinite: wp.array(dtype=wp.int32),
    wrist_error: wp.array(dtype=float),
    rotation_error: wp.array(dtype=float),
    pad_way: wp.array(dtype=float),
    pad_angle: wp.array(dtype=float),
    palm6_error: wp.array(dtype=float),
    score_position: int,
    weights: wp.array(dtype=float),
    reference_valid: wp.array(dtype=wp.bool),
    prelift_latched: wp.array(dtype=wp.bool),
    drop_latched: wp.array(dtype=wp.bool),
    severe_table: wp.array(dtype=wp.bool),
    excessive_object: wp.array(dtype=wp.bool),
    retaining: wp.array(dtype=wp.bool),
    ladder_h: wp.array(dtype=wp.int64),
    ended_target: wp.array(dtype=wp.int64),
    goal: wp.array(dtype=wp.int64),
    ring_states: wp.array3d(dtype=float),
    window_column: int,
    episode_start: wp.array(dtype=wp.int64),
    best_start: wp.array(dtype=wp.int64),
    best_length: wp.array(dtype=wp.int64),
    record_frame: wp.array(dtype=wp.int64),
    record_run: wp.array(dtype=wp.int64),
    ring_errors: wp.array3d(dtype=float),
    ring_restorable: wp.array2d(dtype=wp.bool),
    ring_h: wp.array2d(dtype=wp.int64),
    ring_nonfinite: wp.array2d(dtype=wp.int32),
    best_errors: wp.array2d(dtype=float),
    best_score: wp.array(dtype=float),
    best_h: wp.array(dtype=wp.int64),
    best_milestone: wp.array(dtype=wp.bool),
    ring_out: wp.array(dtype=wp.int64),
    past_out: wp.array(dtype=wp.int64),
    choice_out: wp.array(dtype=wp.int32),
    errors_out: wp.array2d(dtype=float),
    paid_out: wp.array(dtype=wp.bool),
    frame_score_out: wp.array(dtype=float),
    frame_ok_out: wp.array(dtype=wp.bool),
):
    i = wp.tid()
    env = ids[i]
    slot = slots[i]
    on = active[i]
    frame = record_frame[slot]
    pages = hold + wp.int64(1)
    ring = frame % pages
    r = int(ring)
    # The frame's errors (ContinuationStateCodec.errors), restorability and h into the ring.
    errors = wp.vector(wrist_error[env], rotation_error[env], pad_way[env], pad_angle[env], palm6_error[env],
                       length=ERRORS, dtype=float)
    errors_finite = bool(True)
    for k in range(ERRORS):
        ring_errors[r, slot, k] = errors[k]
        errors_out[i, k] = errors[k]
        if not wp.isfinite(errors[k]):
            errors_finite = False
    restorable = (reference_valid[env] and prelift_latched[env] and not drop_latched[env] and not severe_table[env]
                  and not excessive_object[env])
    ring_restorable[r, slot] = restorable
    confirmed = ladder_h[env]
    ring_h[r, slot] = confirmed
    ring_nonfinite[r, slot] = nonfinite[i]
    run = wp.int64(0)
    if restorable and retaining[env]:
        run = record_run[slot] + wp.int64(1)
    if on:
        record_run[slot] = run
    # The fallback decided hold frames after its capture.
    decided = frame - hold
    past = wp.max(decided, wp.int64(0)) % pages
    p = int(past)
    c0 = ring_errors[p, slot, 0]
    c1 = ring_errors[p, slot, 1]
    c2 = ring_errors[p, slot, 2]
    c3 = ring_errors[p, slot, 3]
    c4 = ring_errors[p, slot, 4]
    candidate_position = c0
    if score_position == 4:
        candidate_position = c4
    score = _score(candidate_position, c1, c2, c3, weights)
    candidate_finite = (ring_nonfinite[p, slot] == 0 and wp.isfinite(c0) and wp.isfinite(c1) and wp.isfinite(c2)
                        and wp.isfinite(c3) and wp.isfinite(c4) and wp.isfinite(score))
    better = (on and not best_milestone[slot] and decided >= wp.int64(1) and run > hold and ring_restorable[p, slot]
              and candidate_finite and score < best_score[slot])
    # The paid milestone frame at the boundary before this frame.
    frame_position = errors[0]
    if score_position == 4:
        frame_position = errors[4]
    frame_score = _score(frame_position, errors[1], errors[2], errors[3], weights)
    frame_ok = nonfinite[i] == 0 and errors_finite and wp.isfinite(frame_score)
    paid = (on and milestone[i] and frame >= wp.int64(1) and restorable and frame_ok
            and ended_target[env] == goal[env])
    choice = int(0)
    if paid:
        choice = 1
        for k in range(ERRORS):
            best_errors[slot, k] = errors[k]
        best_score[slot] = frame_score
        best_h[slot] = confirmed
        best_milestone[slot] = True
    elif better:
        choice = 2
        best_errors[slot, 0] = c0
        best_errors[slot, 1] = c1
        best_errors[slot, 2] = c2
        best_errors[slot, 3] = c3
        best_errors[slot, 4] = c4
        best_score[slot] = score
        best_h[slot] = ring_h[p, slot]
    # The burn-in windows (BurnIn.adopt: the decided frame's, then this frame's own for a milestone).
    if window_column >= 0:
        start = episode_start[slot]
        if better:
            length = wp.int64(ring_states[p, slot, window_column])
            best_start[slot] = (start + decided) - length
            best_length[slot] = length
        if paid:
            length = wp.int64(ring_states[r, slot, window_column])
            best_start[slot] = (start + frame) - length
            best_length[slot] = length
    if on:
        record_frame[slot] = frame + wp.int64(1)
    ring_out[i] = ring
    past_out[i] = past
    choice_out[i] = choice
    paid_out[i] = paid
    frame_score_out[i] = frame_score
    frame_ok_out[i] = frame_ok


@wp.kernel
def _copy_best(
    slots: wp.array(dtype=wp.int64),
    ring: wp.array(dtype=wp.int64),
    past: wp.array(dtype=wp.int64),
    choice: wp.array(dtype=wp.int32),
    ring_states: wp.array3d(dtype=float),
    best_states: wp.array2d(dtype=float),
):
    i, c = wp.tid()
    chosen = choice[i]
    if chosen == 0:
        return
    page = ring[i]
    if chosen == 2:
        page = past[i]
    slot = slots[i]
    best_states[slot, c] = ring_states[int(page), slot, c]


# core._splitmix's multipliers (int64) as the unsigned words FINISH_FRAME multiplies by, and the fingerprint's quantum.
SPLITMIX = tuple(value % 2**64 for value in (-7046029254386353131, -4658895280553007687, -7723592293110705685))
FINGERPRINT_QUANTUM = 1.0e-4

# -- an ending episode's candidate (ContinuationPool._finish_recordings) ----------------------------------------------
#
# FINISH_PRE gives each ending lane its recording slot and whether its last frame may be recorded (the slot ready, h
# below the final-hold row, no lift-off, not LIFTED); after the frame's bookkeeping (RECORD_FRAME, COPY_BEST),
# FINISH_FRAME evaluates the candidate per lane: the terminal milestone frame or the best slot's, its errors, score,
# donor h, validity (no solver fault), milestone flag, failure flag, target and fingerprint, and adds the counts (the
# carried milestones, the faulted, candidate, milestone-candidate and failure counts per target slot, the candidate audit
# per donor row) - integer counts and integer-valued float64 sums, exact in any order. FINISH_STATES copies the chosen
# states, COUNT_UNRETAINED counts the failed candidates without stored possession. The fingerprint is
# core.condition_keys of the quantized physical columns (int64 arithmetic modulo 2^64, as torch's) after torch's
# quantization: x / q computed as x * (1 / q) in float32 (CUDA's division by a CPU scalar), rounded half to even.


@wp.func
def _splitmix(value: wp.uint64, mix: wp.array(dtype=wp.uint64)):
    value = value * mix[0]
    value = (value ^ (value >> wp.uint64(30))) * mix[1]
    value = (value ^ (value >> wp.uint64(27))) * mix[2]
    return value ^ (value >> wp.uint64(31))


@wp.func
def _target_slot(label: wp.int64, sorted_labels: wp.array(dtype=wp.int64), sorted_slots: wp.array(dtype=wp.int64)):
    """TargetIndex.slots: the left insertion point (torch.searchsorted), clamped to the last label; -1 if unknown."""
    count = sorted_labels.shape[0]
    low = int(0)
    high = count
    while low < high:
        middle = (low + high) // 2
        if sorted_labels[middle] < label:
            low = middle + 1
        else:
            high = middle
    position = wp.min(low, count - 1)
    if sorted_labels[position] == label:
        return sorted_slots[position]
    return wp.int64(-1)


@wp.func
def _count_index(slot: wp.int64, sources: int, width: int, column: int):
    return (int(slot) * sources) * width + column


@wp.kernel
def _finish_pre(
    ids: wp.array(dtype=wp.int64),
    record_slot: wp.array(dtype=wp.int64),
    record_ready: wp.array(dtype=wp.bool),
    h: wp.array(dtype=wp.int64),
    lifted_off: wp.array(dtype=wp.bool),
    lifted: wp.array(dtype=wp.bool),
    final_hold_row: wp.int64,
    slots: wp.array(dtype=wp.int64),
    active: wp.array(dtype=wp.bool),
):
    i = wp.tid()
    env = ids[i]
    slot = record_slot[env]
    slots[i] = slot
    active[i] = record_ready[slot] and h[env] < final_hold_row and not (lifted_off[env] or lifted[env])


@wp.kernel
def _finish_frame(
    ids: wp.array(dtype=wp.int64),
    slots: wp.array(dtype=wp.int64),
    ring: wp.array(dtype=wp.int64),
    terminal_errors: wp.array2d(dtype=float),
    terminal_score: wp.array(dtype=float),
    admissible: wp.array(dtype=wp.bool),
    record_ready: wp.array(dtype=wp.bool),
    record_frame: wp.array(dtype=wp.int64),
    ring_restorable: wp.array2d(dtype=wp.bool),
    ring_states: wp.array3d(dtype=float),
    best_states: wp.array2d(dtype=float),
    best_errors: wp.array2d(dtype=float),
    best_score: wp.array(dtype=float),
    best_h: wp.array(dtype=wp.int64),
    best_milestone: wp.array(dtype=wp.bool),
    h: wp.array(dtype=wp.int64),
    band: wp.array(dtype=wp.int64),
    step_fresh_paid: wp.array(dtype=wp.int64),
    step_failed: wp.array(dtype=wp.bool),
    ended_target: wp.array(dtype=wp.int64),
    ended_failed: wp.array(dtype=wp.bool),
    lifted_off: wp.array(dtype=wp.bool),
    lifted: wp.array(dtype=wp.bool),
    goal: wp.array(dtype=wp.int64),
    fault: wp.array(dtype=wp.bool),
    sorted_labels: wp.array(dtype=wp.int64),
    sorted_slots: wp.array(dtype=wp.int64),
    final_hold_row: wp.int64,
    rows: wp.int64,
    yields: wp.array(dtype=wp.int64),
    outcomes: wp.array(dtype=wp.int64),
    audit: wp.array2d(dtype=wp.float64),
    sources: int,
    yield_width: int,
    outcome_width: int,
    yield_candidates: int,
    yield_milestone: int,
    outcome_faulted: int,
    outcome_failure: int,
    fingerprint_width: int,
    quantum_inverse: float,
    mix: wp.array(dtype=wp.uint64),
    out_terminal: wp.array(dtype=wp.bool),
    out_valid: wp.array(dtype=wp.bool),
    out_errors: wp.array2d(dtype=float),
    out_score: wp.array(dtype=float),
    out_donor_h: wp.array(dtype=wp.int64),
    out_milestone: wp.array(dtype=wp.bool),
    out_failed: wp.array(dtype=wp.bool),
    out_target: wp.array(dtype=wp.int64),
    out_fingerprint: wp.array2d(dtype=wp.int64),
):
    i = wp.tid()
    env = ids[i]
    slot = slots[i]
    page = ring[i]
    ready = record_ready[slot]
    allowed = h[env] < final_hold_row and not (lifted_off[env] or lifted[env])
    terminal_ok = ring_restorable[page, slot] and admissible[i] and record_frame[slot] > wp.int64(1)
    target = goal[env]
    milestone = step_fresh_paid[env] > wp.int64(0) and h[env] <= final_hold_row and not step_failed[env]
    # The paid milestones of recording lanes that the carry keeps out (lifted_off), at their current row.
    if ready and milestone and lifted_off[env]:
        wp.atomic_add(audit, int(band[env]) - 1, 2, wp.float64(1.0))
    terminal = ready and allowed and milestone and terminal_ok and ended_target[env] == target
    for e in range(ERRORS):
        if terminal:
            out_errors[i, e] = terminal_errors[i, e]
        else:
            out_errors[i, e] = best_errors[slot, e]
    score = best_score[slot]
    donor_h = best_h[slot]
    if terminal:
        score = terminal_score[i]
        donor_h = h[env]
    target_slot = _target_slot(target, sorted_labels, sorted_slots)
    valid = ready and (terminal or wp.isfinite(best_score[slot])) and target_slot >= wp.int64(0)
    if valid and fault[env]:
        wp.atomic_add(outcomes, _count_index(target_slot, sources, outcome_width, outcome_faulted), wp.int64(1))
    valid = valid and not fault[env]
    if valid:
        wp.atomic_add(yields, _count_index(target_slot, sources, yield_width, yield_candidates), wp.int64(1))
    if valid and terminal:
        wp.atomic_add(yields, _count_index(target_slot, sources, yield_width, yield_milestone), wp.int64(1))
    milestone_row = terminal or best_milestone[slot]
    if valid:
        column = int(1)
        if milestone_row:
            column = 0
        wp.atomic_add(audit, int(wp.min(donor_h + wp.int64(1), rows) - wp.int64(1)), column, wp.float64(1.0))
    failed = valid and ended_failed[env]
    if failed:
        wp.atomic_add(outcomes, _count_index(target_slot, sources, outcome_width, outcome_failure), wp.int64(1))
    out_terminal[i] = terminal
    out_valid[i] = valid
    out_score[i] = score
    out_donor_h[i] = donor_h
    out_milestone[i] = milestone_row
    out_failed[i] = failed
    out_target[i] = target
    for seed in range(1, 3):
        total = wp.uint64(0)
        for c in range(fingerprint_width):
            value = best_states[slot, c]
            if terminal:
                value = ring_states[int(page), slot, c]
            quantized = wp.int64(wp.rint(value * quantum_inverse))
            multiplier = _splitmix(wp.uint64(c + seed * 1000003), mix) | wp.uint64(1)
            total = total + wp.uint64(quantized) * multiplier
        out_fingerprint[i, seed - 1] = wp.int64(_splitmix(total + wp.uint64(seed), mix))


@wp.kernel
def _finish_states(
    terminal: wp.array(dtype=wp.bool),
    ring: wp.array(dtype=wp.int64),
    slots: wp.array(dtype=wp.int64),
    ring_states: wp.array3d(dtype=float),
    best_states: wp.array2d(dtype=float),
    states: wp.array2d(dtype=float),
):
    i, c = wp.tid()
    slot = slots[i]
    if terminal[i]:
        states[i, c] = ring_states[int(ring[i]), slot, c]
    else:
        states[i, c] = best_states[slot, c]


@wp.kernel
def _count_unretained(
    target: wp.array(dtype=wp.int64),
    failed: wp.array(dtype=wp.bool),
    retained: wp.array(dtype=wp.bool),
    sorted_labels: wp.array(dtype=wp.int64),
    sorted_slots: wp.array(dtype=wp.int64),
    outcomes: wp.array(dtype=wp.int64),
    sources: int,
    outcome_width: int,
    column: int,
):
    i = wp.tid()
    if failed[i] and not retained[i]:
        slot = _target_slot(target[i], sorted_labels, sorted_slots)
        if slot >= wp.int64(0):
            wp.atomic_add(outcomes, _count_index(slot, sources, outcome_width, column), wp.int64(1))


RECORD_FRAME, COPY_BEST = _record_frame, _copy_best
FINISH_PRE, FINISH_FRAME, FINISH_STATES, COUNT_UNRETAINED = _finish_pre, _finish_frame, _finish_states, _count_unretained

__all__ = ["COPY_BEST", "COUNT_UNRETAINED", "ERRORS", "FINGERPRINT_QUANTUM", "FINISH_FRAME", "FINISH_PRE", "FINISH_STATES",
           "RECORD_FRAME", "SPLITMIX"]
