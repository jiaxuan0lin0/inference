"""The episode start's elementwise steps (task_state.start_errors' tail, task_state.bind_row) as one launch each.

``_start_tail``: the torch steps keep the gathers and every reduction and transform (the palm in the object frame, the
wrist distance, the geodesic, the quaternion norms, the node kernel's gate maxima and height, the hull's lowest point
of these rows); one launch then evaluates what start_errors built from them - the live-state mask (finite object /
palm poses and hand joints, unit quaternions within 1e-3; task_state._live_state_valid) with finite palm errors, the
six-point m6 on that arm (palm_points.six_point_error, the PalmPointError launch's function), the object's clearance
(object_clearance.hull_table_clearance per row: the origin's height plus the lowest point's offset minus the table top,
-inf for an invalid pose; a box object's clearance comes in), the seated / live / effective depths
(reference_depth.*_reference) and the stacked six start values. Every value is the torch steps': comparisons and
boolean algebra, clamp_min / maximum with CUDA's NaN and signed-zero rules (warp_math.torch_*), Python numbers rounded
to float32 as PyTorch converts them; the module compiles without floating-point contraction.

``_bind_row``: the current row min(h + 1, K) of each given environment into its row-bound tensors (the LadderTable
columns of task_state._ROW_BINDINGS, the row id, the completion | contact gate flag, the lift's active / strict flags)
- what ladder_kernel.py writes at a switch."""

from __future__ import annotations

import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.warp_math import torch_clamp_min_t, torch_maximum_t

from .palm_points import six_point_error

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

START_COLUMNS = 6


@wp.kernel
def _start_tail(
    object_pose: wp.array2d(dtype=float),
    body_pose: wp.array3d(dtype=float),
    palm: int,
    hand_q: wp.array2d(dtype=float),
    object_quaternion_norm: wp.array(dtype=float),
    palm_quaternion_norm: wp.array(dtype=float),
    quaternion_tolerance: float,
    wrist: wp.array(dtype=float),
    palm_position: wp.array2d(dtype=float),
    palm_quaternion: wp.array2d(dtype=float),
    target_position: wp.array2d(dtype=float),
    target_quaternion: wp.array2d(dtype=float),
    points: wp.array(dtype=wp.vec3),
    six: int,
    rotation: wp.array(dtype=float),
    way: wp.array(dtype=float),
    angle: wp.array(dtype=float),
    height: wp.array(dtype=float),
    hull: int,
    clearance_in: wp.array(dtype=float),
    ids: wp.array(dtype=wp.int64),
    origins: wp.array2d(dtype=float),
    table_height: float,
    norm_floor: float,
    holding_position: float,
    holding_rotation: float,
    allowance: float,
    errors: wp.array2d(dtype=float),
    valid: wp.array(dtype=wp.bool),
):
    i = wp.tid()
    object_finite = bool(True)
    for k in range(7):
        if not wp.isfinite(object_pose[i, k]):
            object_finite = False
    live = object_finite
    for k in range(7):
        if not wp.isfinite(body_pose[i, palm, k]):
            live = False
    for k in range(hand_q.shape[1]):
        if not wp.isfinite(hand_q[i, k]):
            live = False
    if not (wp.abs(object_quaternion_norm[i] - 1.0) <= quaternion_tolerance):
        live = False
    if not (wp.abs(palm_quaternion_norm[i] - 1.0) <= quaternion_tolerance):
        live = False
    position = float(0.0)
    if six != 0:
        t = wp.vec3(palm_position[i, 0], palm_position[i, 1], palm_position[i, 2])
        t_ref = wp.vec3(target_position[i, 0], target_position[i, 1], target_position[i, 2])
        q = wp.quat(palm_quaternion[i, 0], palm_quaternion[i, 1], palm_quaternion[i, 2], palm_quaternion[i, 3])
        q_ref = wp.quat(target_quaternion[i, 0], target_quaternion[i, 1], target_quaternion[i, 2],
                        target_quaternion[i, 3])
        position = six_point_error(t, q, t_ref, q_ref, points)
    else:
        position = wrist[i]
    turn = rotation[i]
    valid[i] = live and wp.isfinite(position) and wp.isfinite(turn)
    # The object's clearance at this pose (object_clearance.hull_table_clearance on this row).
    clearance = clearance_in[i]
    if hull != 0:
        table = origins[int(ids[i]), 2] + table_height
        clearance = (object_pose[i, 2] + clearance_in[i]) - table
        finite = (object_finite and wp.isfinite(table) and object_quaternion_norm[i] > norm_floor
                  and wp.isfinite(clearance))
        if not finite:
            clearance = -wp.inf
    # The depths (reference_depth: seated_depth_reference, live_depth_reference, effective_depth_reference).
    h = height[i]
    seated = float(wp.nan)
    if wp.isfinite(clearance) and wp.isfinite(h):
        seated = torch_clamp_min_t(clearance - h, 0.0)
    depth = float(wp.nan)
    if wp.isfinite(h):
        depth = torch_clamp_min_t(-h, 0.0)
    holding = position <= holding_position and turn <= holding_rotation
    effective = float(wp.nan)
    if wp.isfinite(depth) and (holding or wp.isfinite(seated)):
        if holding:
            effective = depth
        else:
            effective = torch_maximum_t(depth, seated - allowance)
    errors[i, 0] = position
    errors[i, 1] = turn
    errors[i, 2] = way[i]
    errors[i, 3] = angle[i]
    errors[i, 4] = effective
    errors[i, 5] = clearance


@wp.kernel
def _bind_row(
    ids: wp.array(dtype=wp.int64),
    h: wp.array(dtype=wp.int64),
    rows: wp.int64,
    table_level: wp.array(dtype=float),
    table_position: wp.array(dtype=float),
    table_rotation: wp.array(dtype=float),
    table_node_position: wp.array(dtype=float),
    table_node_rotation: wp.array(dtype=float),
    table_recall_length: wp.array(dtype=float),
    table_palm_gate: wp.array(dtype=wp.bool),
    table_pad_gate: wp.array(dtype=wp.bool),
    table_contact_gate: wp.array(dtype=wp.bool),
    table_shape: wp.array(dtype=wp.bool),
    table_coupled: wp.array(dtype=wp.bool),
    table_recall: wp.array(dtype=wp.bool),
    table_kept: wp.array(dtype=wp.bool),
    table_contact_required: wp.array(dtype=wp.bool),
    table_completion: wp.array(dtype=wp.bool),
    table_active: wp.array(dtype=wp.bool),
    table_strict: wp.array(dtype=wp.bool),
    level: wp.array(dtype=float),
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
    course_level: wp.array(dtype=wp.int64),
    completion_contact: wp.array(dtype=wp.bool),
    lift_active: wp.array(dtype=wp.bool),
    lift_strict: wp.array(dtype=wp.bool),
):
    i = wp.tid()
    n = int(ids[i])
    band = wp.min(h[n] + wp.int64(1), rows)
    q = int(band) - 1
    level[n] = table_level[q]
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
    course_level[n] = band
    completion_contact[n] = table_completion[q] or table_contact_gate[q]
    lift_active[n] = table_active[q]
    lift_strict[n] = table_strict[q]


START_TAIL, BIND_ROW = _start_tail, _bind_row

__all__ = ["BIND_ROW", "START_COLUMNS", "START_TAIL"]
