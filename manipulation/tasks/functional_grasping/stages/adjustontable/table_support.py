"""The object's SUPPORT on the table (object_supported below; geometric on the object's centre) and whether it is ON
THE TABLE by its clearance (object_on_table: at most 1 cm; the two-way approach excess settles only there, the user
12-02; until 12-02 also the best-so-far seated depth's off-table freeze and the reachability clock's resting ticks,
removed with the reachability guidance).
"""

from __future__ import annotations

import torch
import warp as wp

from ...core.kernels.warp_math import f32
from ...core.scene.scene_cfg import ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

# The on-the-table limit of the object's clearance [m] (the user 11-27: about 1 cm).
ON_TABLE_CLEARANCE_M = 0.01
# The limit as a float32 kernel argument (a float32 tensor compares a Python number at float32: the same value).
ON_TABLE_CLEARANCE_F32 = f32(ON_TABLE_CLEARANCE_M)
TABLE_SUPPORT_RULE = {
    "kind": "object_clearance_at_most_the_limit",
    "clearance": "the_objects_lowest_collider_hull_point_above_the_table_top_signed_per_physics_tick",
    "limit_m": ON_TABLE_CLEARANCE_M,
    "non_finite": "on_the_table_no_evidence_of_a_lift",
}

# The object's SUPPORT (layout R, the user 11-29: the fall loophole; 11-30, purely geometric on the object's centre:
# "直接看桌面高度和物体高度不就行了？支撑你说要么手撑着要么桌子撑着，你高度上升然后没有支撑你逗我呢", "现在应该也是物体中心吧"):
# the object is supported iff its centre lies over the table top's footprint minus the edge band SUPPORT_EDGE_BAND_M
# (a body whose centre has crossed the edge band is falling or tipping over it) and the centre is not below the top
# by more than SUPPORT_BELOW_TOP_M - no force test (until 11-30: resting - the table's |F_z| above the object-table
# contact threshold - or carried - the hand loaded, no object-table contact). While unsupported no table-phase row
# confirms, every hold count restarts and no table-phase guidance pays (ladder.py, best_progress.py). The lift phase
# carries no support rule; a centre more than SUPPORT_BELOW_TOP_M below the top at any tick ends the episode as the
# out-of-bounds failure (out_of_bounds.py; the user 11-30: "按照物体的中心低于桌面5mm吧保险点", "直接锁住结束掉回合"). The centre is the object's root link origin, its height taken above the table top.
SUPPORT_EDGE_BAND_M = 0.01
SUPPORT_BELOW_TOP_M = 0.005
SUPPORT_X_M = (ARM_TABLE_X_BOUNDS_M[0] + SUPPORT_EDGE_BAND_M, ARM_TABLE_X_BOUNDS_M[1] - SUPPORT_EDGE_BAND_M)
SUPPORT_Y_M = (ARM_TABLE_Y_BOUNDS_M[0] + SUPPORT_EDGE_BAND_M, ARM_TABLE_Y_BOUNDS_M[1] - SUPPORT_EDGE_BAND_M)
# The limits as float32 kernel arguments: x low / high, y low / high, the depth below the top.
SUPPORT_F32 = (f32(SUPPORT_X_M[0]), f32(SUPPORT_X_M[1]), f32(SUPPORT_Y_M[0]), f32(SUPPORT_Y_M[1]),
               f32(SUPPORT_BELOW_TOP_M))
OBJECT_SUPPORT_RULE = {
    "kind": "geometric_no_force_20261130",
    "supported": ("the_object_centre_inside_the_table_top_footprint_minus_the_edge_band_and_the_centre_not_below_the_"
                  "top_by_more_than_the_tolerance"),
    "lift_phase": ("no_support_rule_no_lift_phase_term_pays_from_the_tick_the_centre_is_more_than_the_tolerance_below_"
                   "the_top"),
    "edge_band_m": SUPPORT_EDGE_BAND_M, "below_top_m": SUPPORT_BELOW_TOP_M,
    "footprint_x_m": list(SUPPORT_X_M), "footprint_y_m": list(SUPPORT_Y_M),
    "start": "the_same_test_at_t_0",
}


@wp.func
def object_supported(x: float, y: float, height: float, x_low: float, x_high: float, y_low: float, y_high: float,
                     below: float):
    """The object's support at one tick (OBJECT_SUPPORT_RULE, geometric): ``x`` / ``y`` its centre relative to the
    environment origin [m] inside the footprint minus the edge band, ``height`` the centre's height above the table
    top [m] not below -``below``; a NaN compares false (unsupported)."""
    inside = x >= x_low and x <= x_high and y >= y_low and y <= y_high
    return inside and height >= -below


def object_supported_reference(centre: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
    """(N,) object_supported of every environment (``centre`` (N, 2) relative to its origin, ``height`` (N,) the
    centre's height above the table top; float32) - at a start's t = 0 too."""
    x_low, x_high, y_low, y_high, below = SUPPORT_F32
    inside = (centre[:, 0] >= x_low) & (centre[:, 0] <= x_high) & (centre[:, 1] >= y_low) & (centre[:, 1] <= y_high)
    return inside & (height >= -below)


@wp.func
def object_on_table(clearance: float, limit: float):
    """The object on the table: its clearance [m] not above ``limit`` (ON_TABLE_CLEARANCE_F32); a non-finite clearance
    counts as on the table."""
    return not (clearance > limit)


__all__ = ["OBJECT_SUPPORT_RULE", "ON_TABLE_CLEARANCE_F32", "ON_TABLE_CLEARANCE_M", "SUPPORT_BELOW_TOP_M",
           "SUPPORT_EDGE_BAND_M", "SUPPORT_F32", "SUPPORT_X_M", "SUPPORT_Y_M", "TABLE_SUPPORT_RULE", "object_on_table",
           "object_supported", "object_supported_reference"]
