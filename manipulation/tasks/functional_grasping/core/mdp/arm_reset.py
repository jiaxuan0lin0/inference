"""Reset starts of the FR3-mounted hand (AdjustOnTable) from the v8 arm start table (core/mdp/arm_starts.py) only.

- Physics bin (start choice v8, user 12-18; core/mdp/start_bins.py): every environment's bin ``native_start_bin``,
  computed at each start draw for the drawn environments from their own current draws (object mass place in its
  object's range, hand-object friction; physics_draws.own, never a donor's) - whatever wrote them before the draw
  (startup events, playback's nominal records, a reset's object swap and draws) is read; a near draw takes only the
  (orientation, level) pairs usable in it - the on-table pairs and the held-up pairs with a rung there.
- Object swap (user 12-18, "按照成功率切换物体练习"; _swap_objects): the grasp is drawn among EVERY target the rank holds,
  and the environment takes its object at the reset - the catalog's live index, the body variant, the mass of the
  environment's own mass place for that object - before its physics bin is computed.
- Grasp first, then the start type (rule 甲, user 11-27: "每个物体的每个grasp都有百分之50"; core/mdp/reset.py
  _draw_grasp_rows / _near_rows): per reset the grasp among all of the rank's grasps by the sampler's probabilities
  (user 11-26: the failure weighting per (object, grasp), the placement a random initialisation), then a coin
  independent of the grasp - near with WRAP_START_SHARE, else hover: near - one of the grasp's rows (rest modes)
  near-capable in the environment's bin uniformly (user 11-26: the rows alike, not weighted by their pair counts), then
  a pair usable in the bin uniformly within that row; hover (and a grasp without a row near-capable in the bin) - one of
  the grasp's rows uniformly.
- Near start (the composite, user 11-26): one of the row's (orientation, level) pairs of both kinds (self-stable,
  hand-supported) usable in the bin uniformly, then one of its cells (ArmStartTable.draw). The object at the
  orientation turned by the
  cell's yaw, its centre at the cell's xy, at rest height + spawn clearance + the pair's lift above the top; the hand
  joints the level times the grasp hand; the arm at the target's reference palm pose in that object frame. The cell
  centre's IK problem is the generator's (arm_starts.centre_palm_targets with the offset spawn + lift in float32,
  cell_kinematics, grasp_seeds, the solution nearest home); the jittered placement - yaw and position uniform inside
  the cell - is solved from the centre's solution and home (the successful one nearest home, the generator's preference;
  review 12-01 item 1: that solution may be another IK branch than the verified centre's, and 95 kept pairs wrote link5
  down to 49 mm below the table's plane at jitter 0).
  The joints the reset would write keep the published table's acceptance rule at the placement it writes
  (core/mdp/arm_start_posture.py: the generator's plane and arm-object clauses, and the user's posture clauses r1, r2, r4
  and r5 as the union of their S2 and Rev-D-equivalent evaluations - at the episode's table height, on the written
  joints, object pose and palm target; review 12-01 round 2), one batched check of the jittered and the centre
  solutions: the jittered placement where it solves and keeps the rule; else the cell centre exactly where it solves
  and keeps it; else the reset starts from a hover cell of the row (the near fallback, KIND_HOVER). A pinned zero
  jitter (the filter) takes the cell centre's solution itself. No lift check (none generated).
- Initial hand feed-forward (v8, user 12-18): a near start the reset writes holds the feed-forward of its stored
  (orientation, level) pair in the environment's bin - its rung's ladder scale times the target's reference squeeze
  torque (ArmStartTable.initial_feedforward), non-zero only for a held-up composite (lift > 0) - clamped per joint to
  the hand's feed-forward bound, constant from the reset (the hand target the written joints); hover starts and near
  fallbacks hold none.
- Hover start (user 11-25 / 11-26): a hover cell of the row (its stable orientations' on-table cells, uniformly), the
  object jittered inside it, resting (rest height + spawn clearance); the hand open (its default joints) and the arm at
  a palm pose drawn above the table - the palm position uniform over ARM_HOVER_PALM_X_M x ARM_HOVER_PALM_Y_M
  (environment frame) at ARM_HOVER_PALM_HEIGHT_M above the top, raised where needed so that every open-hand point (and
  HAND_GEOMETRY_MARGIN_M) stays ARM_HOVER_TABLE_CLEARANCE_M above the table and hand_object_clearance_m above the
  drawn object's top; the orientation the home one (palm down, fingers +x) tilted within a cone of ARM_HOVER_TILT_RAD
  and turned by U(+-ARM_HOVER_YAW_RAD) about the vertical - solved by the cell's reset IK (seeds: the ready pose and
  its J7 turned by the heading). ARM_HOVER_CANDIDATES draws per reset, the first that solves; with none the home start
  (the ready pose ``FR3_HOME_JOINT_POS_RAD`` plus symmetric uniform joint noise ARM_HOME_NOISE_RAD).
- ``start_kind`` (num_envs,) int64, written at every reset: the near start's orientation kind (KIND_SELF_STABLE /
  KIND_HAND_SUPPORTED) or KIND_HOVER (hover starts and near fallbacks); ``contact_start`` = start_kind != KIND_HOVER;
  ``start_cell`` the stored cell index drawn (ArmStartTable.cells decodes it).
- Table height (user 11-20): per episode the table top's height relative to the FR3 base is shifted by
  dh ~ U(-ARM_TABLE_HEIGHT_DR_M, +ARM_TABLE_HEIGHT_DR_M) by moving the fixed base by -dh, so the table, the object and
  every table rule stay where they are in the environment frame; the start table stays computed at dh = 0, the
  reset's solves take the shifted base. Playback: dh = 0 (table_height_dr_m through the stage's play overrides).
- The tracker's object reset pose is the written start placement (rest height + spawn clearance + lift above the top;
  coordinator 11-26): the object's height relative to it - and a lift target from it - starts at 0 for every start
  kind, so a hand-supported start held above the table gets no lift for free.
- The lift command's grasp height (``ArmStart.grasp_height``, core/mdp/arm_grasp_heights.py): the precomputed link8
  height of the target's reference grasp at the drawn orientation's bank index (a hand-supported orientation carries
  its source pose's), + dh.
- Filter hook (``pin_starts`` / ``unpin_starts``): a near-start filter pins per environment the target slot, the
  segment (near or hover) and the stored cell index (ArmStartTable.stored_index), optionally the jitter, dh and the
  initial feed-forward scale (the filter's ladder rung, in place of the table's), and runs the real reset; unpinned
  (``start_override`` None) it costs nothing.
Everything batched over the reset environments, no host read.

``arm_start_log.drain()`` gives, over the near draws, Reset/arm_start_jittered_rate (the jittered placement),
Reset/arm_start_centre_rate (the cell centre instead), Reset/arm_start_hover_fallback_rate (neither: a hover cell),
Reset/arm_cell_centre_fail_rate (cell centres without a solution at the episode's table height; at dh = 0 a last-bit
rounding difference on a marginal cell), Reset/arm_start_jittered_posture_fail_rate and
Reset/arm_start_centre_posture_fail_rate (a solved jittered / centre solution that breaks the posture rule), and over
the hover starts Reset/arm_hover_ik_rate (a drawn palm pose solved; else the home start), and over the start draws
Reset/object_swap_rate (the environment's object changed), per update as [sum, count] pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import warp as wp

from manipulation.robots import FR3_HOME_JOINT_POS_RAD, FR3_SHARPA_ALL_JOINT_NAMES
from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M
from manipulation.robots.fr3_sharpa_geometry import FR3_JOINT_LIMITS_RAD, FR3_JOINT_NAMES

from ..scene import physics_draws
from ..scene.friction import CLASS_SURFACE
from ..scene.object_density import object_density_contract
from .arm_grasp_heights import ArmGraspHeightTable
from .arm_start_posture import NearStartPosture
from .arm_starts import (ARM_CELL_TABLE_TOP_M, KIND_HOVER, NEAR_TOP_ROW_SHARE_CAP, ArmStartTable, base_position,
                         cell_kinematics, cell_placements, grasp_seeds, launch_kernel, quat_mul_xyzw,
                         read_near_start_rows, seed_tensors)
from .reset import ResetStart
from .settled_poses import settled_pose_bank_path
from .settled_wrap import WRAP_START_SHARE
from .start_bins import native_start_bins, start_bin_spec

ARM_HOME_NOISE_RAD: tuple[float, ...] = (0.10,) * 6 + (0.30,)
# The hover start's palm pose (module docstring; user 11-25): the palm position's region in the environment frame
# (x from the table's near edge, -0.25 m, over the object region; the FR3 base at x = -0.50) and its height above the
# table top [m] (the home palm: x = -0.118, 0.545 m), the orientation's tilt cone and yaw range about the home one, the
# open hand's clearance above the table top, and the draws per reset.
ARM_HOVER_PALM_X_M: tuple[float, float] = (-0.25, 0.15)
ARM_HOVER_PALM_Y_M: tuple[float, float] = (-0.25, 0.25)
ARM_HOVER_PALM_HEIGHT_M: tuple[float, float] = (0.15, 0.40)
ARM_HOVER_TILT_RAD = math.radians(30.0)
ARM_HOVER_YAW_RAD = math.radians(60.0)
ARM_HOVER_TABLE_CLEARANCE_M = 0.03
ARM_HOVER_CANDIDATES = 4
# The table top's height relative to the FR3 base: +- this half range [m], uniform per episode (user 11-20).
ARM_TABLE_HEIGHT_DR_M = 0.01
ARM_START_KIND = ("fr3_v8_arm_start_table_composite_near_pooled_pair_usable_in_the_environments_native_physics_bin_"
                  "then_cell_ik_at_the_composite_palm_jittered_else_"
                  "centre_each_kept_only_with_the_published_rule_plane_arm_object_r1_r2_r4_r5_s2_and_revd_on_the_written_"
                  "joints_object_and_palm_else_hover_cell_"
                  "hover_cell_cartesian_hover_table_height_dr_held_up_near_start_holds_its_bins_rung_ladder_scale_x_"
                  "reference_squeeze_torque_feedforward")
# Seed bases of the IK (J7 is replaced by the heading-turned value): the ready pose, the earlier planar home, two
# elbow-swivel variants, a low and a reaching configuration and two wrist-turned ones. The start table's generator
# solves every cell from these and the spread seeds; the reset re-solves the cell centre the same way and its jittered
# placement from the centre's solution and home.
ARM_IK_SEED_BASES: tuple[tuple[float, ...], ...] = (
    FR3_HOME_JOINT_POS_RAD,
    (0.0, -0.417, 0.0, -2.518, 0.0, 2.099, 0.785),
    (0.4, -0.785, -0.6, -2.356, 0.6, 1.571, 0.785),
    (-0.4, -0.785, 0.6, -2.356, -0.6, 1.571, 0.785),
    (0.0, 0.2, 0.0, -2.6, 0.0, 2.8, 0.785),
    (0.0, 0.3, 0.0, -1.9, 0.0, 2.2, 0.785),
    (0.0, -0.2, 0.0, -2.3, 1.5, 1.6, 0.785),
    (0.0, -0.2, 0.0, -2.3, -1.5, 1.6, 0.785),
)
ARM_IK_SPREAD_SEEDS = 16
ARM_IK_SPREAD_SEED = 7


@wp.kernel
def heading_seeds_kernel(target_quaternion: wp.array(dtype=wp.vec4), bases: wp.array2d(dtype=wp.float32),
                         spread: wp.array2d(dtype=wp.float32), seeds: wp.array3d(dtype=wp.float32)):
    """``heading_seeds`` per (target, seed): a base with J7 turned by the target's heading, then the spread seeds."""
    i, s = wp.tid()
    count = bases.shape[0]
    if s < count:
        q = target_quaternion[i]
        heading = wp.atan2(2.0 * (q[1] * q[2] - q[0] * q[3]), 2.0 * (q[0] * q[2] + q[1] * q[3]))
        for j in range(6):
            seeds[i, s, j] = bases[s, j]
        # torch.remainder (the divisor's sign) over fmodf (the dividend's).
        turn = wp.mod(bases[s, 6] - heading + wp.pi, 2.0 * wp.pi)
        if turn < 0.0:
            turn = turn + 2.0 * wp.pi
        seeds[i, s, 6] = turn - wp.pi
    else:
        for j in range(7):
            seeds[i, s, j] = spread[s - count, j]


@wp.func
def _quat_from_angle_axis(angle: float, axis: wp.vec3) -> wp.vec4:
    """isaaclab.utils.math.quat_from_angle_axis, term for term (normalize: x / max(|x|, 1e-9))."""
    theta = angle / 2.0
    xyz = axis / wp.max(wp.length(axis), 1.0e-9) * wp.sin(theta)
    q = wp.vec4(xyz[0], xyz[1], xyz[2], wp.cos(theta))
    return q / wp.max(wp.length(q), 1.0e-9)


@wp.kernel
def hover_palm_targets_kernel(
    u: wp.array2d(dtype=wp.float32), home: wp.array(dtype=wp.vec4), object_top: wp.array(dtype=wp.float32),
    candidates: int, object_clearance: float, points: wp.array(dtype=wp.vec3), geometry_margin: float,
    one_minus_cos_tilt: float, yaw_range: float, x_low: float, x_span: float, y_low: float, y_span: float,
    height_low: float, height_span: float, table_clearance: float,
    position: wp.array(dtype=wp.vec3), quaternion: wp.array(dtype=wp.vec4),
):
    """``hover_palm_targets`` per draw: the tilt and turn about the home orientation, the open hand's lowest point at
    it, the drawn position raised to clear the table and the object's top."""
    k = wp.tid()
    a = 2.0 * wp.pi * u[k, 0]
    tilt = _quat_from_angle_axis(wp.acos(1.0 - u[k, 1] * one_minus_cos_tilt), wp.vec3(wp.cos(a), wp.sin(a), 0.0))
    turn = quat_mul_xyzw(_quat_from_angle_axis((2.0 * u[k, 2] - 1.0) * yaw_range, wp.vec3(0.0, 0.0, 1.0)), tilt)
    q = quat_mul_xyzw(turn, home[0])
    rz = wp.vec3(2.0 * (q[0] * q[2] - q[1] * q[3]), 2.0 * (q[1] * q[2] + q[0] * q[3]),
                 1.0 - 2.0 * (q[0] * q[0] + q[1] * q[1]))
    lowest = float(1.0e30)
    for p in range(points.shape[0]):
        lowest = wp.min(lowest, wp.dot(rz, points[p]))
    below = -(lowest - geometry_margin)
    height = wp.max(height_low + height_span * u[k, 5], table_clearance + below)
    height = wp.max(height, object_top[k / candidates] + object_clearance + below)
    position[k] = wp.vec3(x_low + x_span * u[k, 3], y_low + y_span * u[k, 4], height)
    quaternion[k] = q


def spread_seeds(joint_margin_rad: float) -> torch.Tensor:
    """The fixed spread seeds (ARM_IK_SPREAD_SEEDS, 7): uniform in the joint limits minus the margin."""
    limits = torch.tensor(FR3_JOINT_LIMITS_RAD, dtype=torch.float32)
    low, high = limits[:, 0] + joint_margin_rad, limits[:, 1] - joint_margin_rad
    return low + (high - low) * torch.rand(ARM_IK_SPREAD_SEEDS, 7, generator=torch.Generator().manual_seed(
        ARM_IK_SPREAD_SEED))


def heading_seeds(target_quat_xyzw: torch.Tensor, bases: torch.Tensor, spread: torch.Tensor) -> torch.Tensor:
    """IK seeds (n, B + R, 7): every base with J7 = base J7 - heading (the palm-down hand's heading turns with -J7: the
    flange axis then points down), wrapped into [-pi, pi), then the spread seeds. The heading is the azimuth of the
    target's finger direction (palm +z). (The 2 pi alternatives of J7 are gone: J7's limits are +-172.8 deg.) One launch
    (heading_seeds_kernel), float32."""
    device = target_quat_xyzw.device
    count, width = target_quat_xyzw.shape[0], len(bases) + len(spread)
    seeds = torch.empty(count, width, 7, dtype=torch.float32, device=device)
    if count and width:
        f32 = lambda value: value.to(device, torch.float32).contiguous()  # noqa: E731
        launch_kernel(heading_seeds_kernel, (count, width),
                      [f32(target_quat_xyzw), f32(bases).reshape(-1, 7), f32(spread).reshape(-1, 7), seeds], device)
    return seeds


def hover_palm_targets(count: int, home_quaternion_xyzw: torch.Tensor, object_top_m: torch.Tensor,
                       object_clearance_m: float, open_hand_points: torch.Tensor,
                       candidates: int = ARM_HOVER_CANDIDATES) -> tuple[torch.Tensor, torch.Tensor]:
    """The hover start's palm poses (module docstring): ``candidates`` draws per reset, (count, candidates, 3)
    positions in the environment frame (the table top at z = 0) and (count, candidates, 4) quaternions xyzw.
    ``home_quaternion_xyzw`` (4,) the home palm orientation (the base frame's axes are the environment's),
    ``object_top_m`` (count,) the drawn object's top above the table, ``open_hand_points`` (P, 3) the open hand's points
    in the palm frame (random_open_hand.open_hand_points_palm). Batched, no host read: one draw and one launch
    (hover_palm_targets_kernel), float32."""
    from .random_open_hand import HAND_GEOMETRY_MARGIN_M

    device = object_top_m.device
    n = count * candidates
    u = torch.rand(n, 6, device=device, dtype=torch.float32)
    position = torch.empty(n, 3, dtype=torch.float32, device=device)
    quaternion = torch.empty(n, 4, dtype=torch.float32, device=device)
    if n:
        f32 = lambda value: value.to(device, torch.float32).contiguous()  # noqa: E731
        span = lambda bounds: (float(bounds[0]), float(bounds[1] - bounds[0]))  # noqa: E731
        launch_kernel(hover_palm_targets_kernel, n,
                      [u, f32(home_quaternion_xyzw).reshape(1, 4), f32(object_top_m), candidates,
                       float(object_clearance_m), f32(open_hand_points).reshape(-1, 3), HAND_GEOMETRY_MARGIN_M,
                       1.0 - math.cos(ARM_HOVER_TILT_RAD), ARM_HOVER_YAW_RAD, *span(ARM_HOVER_PALM_X_M),
                       *span(ARM_HOVER_PALM_Y_M), *span(ARM_HOVER_PALM_HEIGHT_M), ARM_HOVER_TABLE_CLEARANCE_M,
                       position, quaternion], device)
    return position.view(count, candidates, 3), quaternion.view(count, candidates, 4)


def orientation_heights(catalog, row_object: torch.Tensor, quaternion_xyzw: torch.Tensor) -> torch.Tensor:
    """(R,) the height [m] of objects ``row_object`` (R,) resting in orientations (R, 4) xyzw: the z extent of the
    object's collision hull (ObjectCatalog.hull_points) in that orientation. Once at the reset term's start (one
    product per object)."""
    q = quaternion_xyzw.to(torch.float32)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    rz = torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)
    height = torch.zeros_like(x)
    for index in range(catalog.count):
        rows = row_object == index
        offsets = rz[rows] @ catalog.hull_points(index).to(rz.device, rz.dtype).T
        height[rows] = offsets.amax(-1) - offsets.amin(-1)
    return height


@dataclass
class ArmStart(ResetStart):
    # The near start's arm joints at the composite's palm pose and its hand (the level times the grasp hand).
    arm_q: torch.Tensor | None = None
    hand_q: torch.Tensor | None = None
    # (n, 22) [N m]: the requested hand feed-forward from the reset - a held-up near start's stored scale times its
    # target's reference squeeze torque (ArmStartTable.initial_feedforward), zero for every other start; the hand holds
    # it clamped per joint to its feed-forward bound (SharpaMITAction.set_reset_feedforward).
    hand_feedforward: torch.Tensor | None = None
    # (n,) int64: KIND_SELF_STABLE / KIND_HAND_SUPPORTED for a near start, KIND_HOVER for a hover start or a near
    # fallback; and the stored cell index the start was placed from (ArmStartTable.cells).
    kind: torch.Tensor | None = None
    cell: torch.Tensor | None = None
    # (n,) bool: a written near start held up (lift > 0), the object in the hand above the table.
    held_up: torch.Tensor | None = None
    # The lift command's grasp height z_grasp [m]: fr3_link8 above the FR3 base at the target's reference grasp with the
    # object resting in the drawn orientation, at the episode's table height (arm_grasp_heights; + dh).
    grasp_height: torch.Tensor | None = None


@dataclass
class ArmStartOverride:
    """Pinned reset choices per environment (ArmMountedResetMixin.pin_starts): where ``active``, the reset takes
    ``slot``, the segment ``near`` and the stored cell ``stored`` instead of its draws; where ``jitter_pinned`` the cell
    jitter ``jitter`` ((yaw, x, y) in cell units, [-0.5, 0.5]; 0 the cell centre), where ``shift_pinned`` dh
    ``table_shift_m``, where ``feedforward_pinned`` the initial feed-forward scale ``feedforward_scale`` (times the
    slot's direction, for a near start the reset writes). All (num_envs, ...) on the device."""

    active: torch.Tensor
    slot: torch.Tensor
    near: torch.Tensor
    stored: torch.Tensor
    jitter_pinned: torch.Tensor
    jitter: torch.Tensor
    shift_pinned: torch.Tensor
    table_shift_m: torch.Tensor
    feedforward_pinned: torch.Tensor
    feedforward_scale: torch.Tensor


class ArmStartLog:
    """Per-update reset outcomes on the device over the near draws: (draws, jittered placement used, cell centre used,
    hover fallback, cell centre without a solution, a solved jittered / centre solution breaking the posture rule), then
    over the hover starts (resets, a drawn palm pose solved), then over the start draws (resets, the environment's
    object changed: the object swap)."""

    def __init__(self, device) -> None:
        self._totals = torch.zeros(11, dtype=torch.float64, device=device)

    def add(self, near: torch.Tensor, use_jittered: torch.Tensor, use_centre: torch.Tensor, centre_solved: torch.Tensor,
            jittered_posture_fail: torch.Tensor, centre_posture_fail: torch.Tensor) -> None:
        self._totals[:7] += torch.stack((near, near & use_jittered, near & use_centre, near & ~use_jittered & ~use_centre,
                                         near & ~centre_solved, near & jittered_posture_fail,
                                         near & centre_posture_fail)).sum(-1)

    def add_hover(self, solved: torch.Tensor, counted: torch.Tensor) -> None:
        self._totals[7:9] += torch.stack((counted, counted & solved)).sum(-1)

    def add_swaps(self, changed: torch.Tensor) -> None:
        self._totals[9:] += torch.stack((torch.ones_like(changed), changed)).sum(-1)

    def drain(self) -> dict[str, list[float]]:
        (resets, jittered, centre, hover, centre_fail, jittered_posture, centre_posture, hover_resets,
         solved, drawn, swapped) = self._totals.cpu().tolist()
        self._totals.zero_()
        return {"Reset/arm_start_jittered_rate": [jittered, resets], "Reset/arm_start_centre_rate": [centre, resets],
                "Reset/arm_start_hover_fallback_rate": [hover, resets],
                "Reset/arm_cell_centre_fail_rate": [centre_fail, resets],
                "Reset/arm_start_jittered_posture_fail_rate": [jittered_posture, resets],
                "Reset/arm_start_centre_posture_fail_rate": [centre_posture, resets],
                "Reset/arm_hover_ik_rate": [solved, hover_resets],
                "Reset/object_swap_rate": [swapped, drawn]}


class ArmMountedResetMixin:
    """Arm starts for a SettledWrapReset (it must precede it in the bases): the v8 arm start table only."""

    # The FR3 resets' draw (rule 甲): ResetScene._draw_grasp_rows - one uniform searched in the cumulative row weights
    # of every target the rank holds (its grasp's probability over the grasp's rows), then the start-type coin; the
    # environment takes the drawn target's object (_swap_objects); ResetScene._near_rows - a near coin on a grasp with a
    # row near-capable in the environment's physics bin (at its new object and mass) one uniform searched in those rows.
    TARGET_DRAW = ("grasp_first_over_the_ranks_targets_csr_of_grasp_probability_over_the_grasps_rows_one_uniform_binary_"
                   "search_the_environment_takes_its_object_then_an_independent_start_type_coin_near_a_uniform_row_of_"
                   "the_grasp_near_capable_in_the_native_bin")

    ROBOT_JOINT_NAMES = FR3_SHARPA_ALL_JOINT_NAMES
    BASE_JOINT_COUNT = len(FR3_JOINT_NAMES)

    def _init_stage(self, cfg, env, targets, dtype) -> None:
        if cfg.params.get("wrap_start_table_path") is not None:
            raise ValueError("The FR3 reset draws its near starts from the arm start table (core/mdp/arm_starts.py), "
                             "not from a wrap start table: set wrap_start_table_path to None.")
        super()._init_stage(cfg, env, targets, dtype)
        if self._random_start["hand_xy_offset_m"] or self._random_start["hand_tilt_limit_rad"]:
            raise ValueError("The arm's hover start draws its own palm poses (ARM_HOVER_*): set hand_xy_offset_m and "
                             "hand_tilt_limit_rad to 0.")
        device = env.device
        root = self._robot.data.default_root_pose.torch[0].double()
        expected = torch.tensor(FR3_BASE_POSITION_M + (0.0, 0.0, 0.0, 1.0), dtype=torch.float64, device=device)
        if bool(((root - expected).abs() > 1.0e-6).any()) or self._table_surface_height_m != ARM_CELL_TABLE_TOP_M:
            raise ValueError("The arm starts expect the FR3 base at FR3_BASE_POSITION_M (identity orientation) and the "
                             "table top at ARM_CELL_TABLE_TOP_M.")
        # The cell's reset IK: the box table in the base frame (arm_starts.cell_kinematics, the generator's).
        self.arm_kinematics = cell_kinematics(device)
        # The near start's posture rule on the joints the reset writes (arm_start_posture.py; the catalog's objects).
        self._arm_posture = NearStartPosture([spec.geometry_path for spec in self._object_catalog.specs],
                                             self.arm_kinematics.chain, device)
        self._arm_home = torch.tensor(FR3_HOME_JOINT_POS_RAD, dtype=dtype, device=device)
        self._arm_home_seed = torch.tensor(FR3_HOME_JOINT_POS_RAD, dtype=torch.float32, device=device)
        self._arm_base = base_position(device)
        self._arm_seeds = seed_tensors(device)
        self._arm_home_noise = torch.tensor(ARM_HOME_NOISE_RAD, dtype=dtype, device=device)
        # The hover start: the home palm orientation (the base frame's axes are the environment's).
        self._arm_home_palm_quaternion = self.arm_kinematics.fk(self._arm_home_seed[None])[1][0]
        # The top-row cap (user 12-21; arm_starts.NEAR_TOP_ROW_SHARE_CAP): each (target, level)'s near start row from the
        # near start row table, the cap over each (physics bin, grasp) group of the draw's grasps.
        if self._near_start_row_table_path is None:
            raise ValueError("The FR3 reset needs the near start row table (near_start_row_table_path; "
                             "scripts/functional_grasping/newton_producers/near_start_rows.py).")
        near_top = read_near_start_rows(self._near_start_row_table_path, self._target_ids.tolist(),
                                        target_set=self._target_set.digest)
        table = self._arm_starts = ArmStartTable(self._arm_start_table_path, self._target_ids.tolist(), device,
                                                 target_set=self._target_set.digest,
                                                 rest_quaternion_xyzw=self._target_rest_quaternion_xyzw,
                                                 near_top=near_top)
        grasp_of, grasps = self._slot_grasps()
        table.cap_top_share(grasp_of, grasps, NEAR_TOP_ROW_SHARE_CAP)
        # Every row starts hover from its own hover cells (the hover start and the near fallback; once, at the start).
        if not bool((table.slot_hover_count > 0).all()):
            empty = [int(t) for t, n in zip(self._target_ids.tolist(), table.slot_hover_count.tolist()) if n == 0]
            raise ValueError(f"The arm start table has no hover cell for targets {empty}: rebuild it "
                             "(scripts/functional_grasping/adjustontable/derive_arm_starts.py).")
        # Start-type rule 甲 with the start choice v8 (start_bins.py): in each physics bin the rows a near start can use
        # (those with a pair usable in the bin: table.near_weight (B, T)), each alike within its grasp (a near draw
        # picks one of the grasp's rows near-capable in the environment's bin uniformly, then a pair usable there).
        # The bins' definition is the table's, checked against this configuration's friction materials and ranges and
        # its object mass model (refused unless equal: the table was filtered for another randomization).
        self._mass_contract = object_density_contract(env.cfg)
        self._start_bin_spec = start_bin_spec(
            table.metadata, env.cfg.sim.physics.solver_cfg.pair_friction.class_mu, self._mass_contract,
            env.cfg.events.friction.params["ranges"], CLASS_SURFACE)
        # Every environment's bin, from its own current physics draws, computed for the environments of each start draw
        # (_native_start_bins): whatever wrote the object, its mass or its friction factors before the draw (the
        # startup events, playback's nominal records, a reset's object swap and its draws) is read there; never a
        # donor's physics; its mass place is the mass randomization's own (ObjectDensityRandomization.place_of).
        self.native_start_bin = torch.zeros(env.num_envs, dtype=torch.int64, device=device)
        # The object swap (_swap_objects): each catalog object's spawner variant (K,) int64 - its slot's position in the
        # scene's object_spawn_slots. With one spawned object (a single-object playback, a rank holding one object) the
        # body never changes and the scene has no variant selection (FunctionalGraspingEnv: no clone strategy, a plain
        # spawner whose Newton object refuses a variant write): the swap writes no variant.
        self._object_variant, spawned = self._spawn_variants(env)
        self._object_bodies_swap = spawned > 1
        self._arm_grasp_heights = ArmGraspHeightTable(
            self._arm_grasp_height_table_path, self._target_ids.tolist(), device, target_set=self._target_set.digest,
            arm_start_table_path=self._arm_start_table_path,
            settled_pose_bank_path=settled_pose_bank_path(self._object_settled_pose_path))
        # The height table holds a row per orientation in bank order (bank index + 1): every orientation the start
        # table can draw must have its own row inside its target's block (once, at initialisation).
        heights = self._arm_grasp_heights
        rows = torch.diff(torch.cat((heights.slot_first, heights.slot_first.new_tensor([len(heights.height_m)]))))
        counts = torch.diff(torch.cat((table.slot_orientation_first,
                                       table.slot_orientation_first.new_tensor([len(table.bank_index)]))))
        orientation_slots = torch.repeat_interleave(torch.arange(len(self._target_ids), device=device), counts)
        if not bool((table.bank_index + 1 < rows[orientation_slots]).all()):
            raise ValueError("The grasp-height table has no row for an orientation of the arm start table.")
        # Each stored orientation's object height above the table (its hull's z extent; a turn about the vertical keeps
        # it): with the spawn clearance (and a near start's lift) the drawn object's top, which the hover start's open
        # hand clears.
        self._arm_orientation_height_m = orientation_heights(
            self._object_catalog, torch.repeat_interleave(self._target_slot_object, counts), table.orientation_xyzw)
        self.arm_start_log = ArmStartLog(device)
        # The current episode's start: its kind (KIND_*; the metrics read it), its stored cell and whether it is a
        # written near start held up (the start window's per-bin counts).
        self.start_kind = torch.full((env.num_envs,), KIND_HOVER, dtype=torch.int64, device=device)
        self.start_cell = torch.full((env.num_envs,), -1, dtype=torch.int64, device=device)
        self.start_held_up = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        # The filter hook (pin_starts): None unless a filter pins starts.
        self.start_override: ArmStartOverride | None = None
        # dh per environment, the current episode's. A continuation-pool restore installs the stored episode's
        # (core/scene/physics_draws.py) next to its robot root pose, which the codec's physical state writes; the next
        # reset draws a new one.
        self.table_height_shift_m = torch.zeros(env.num_envs, dtype=torch.float32, device=device)
        self.table_height_dr_m = float(cfg.params["table_height_dr_m"])
        self.draw_key = "table_height"
        self.draw_fields = {"shift_m": self.table_height_shift_m}
        self.draw_per_episode = True
        physics_draws.register(env, self)

    def write(self, ids: torch.Tensor) -> None:
        """The record is set; the base's height itself is the restored robot root pose (on Newton the fixed base's
        world-joint anchor, written in place by the root-pose writer): nothing more to write."""

    def _spawn_variants(self, env) -> tuple[torch.Tensor, int]:
        """((K,) int64 each catalog object's variant of the object spawner: the position of its configured slot in the
        scene's spawn slots (cfg.object_spawn_slots; every configured object in order without them), the number of
        spawned objects). Every object a selected target uses must be spawned on this rank, since a reset may give any
        environment that target's object (checked here, once, on the host)."""
        catalog = self._object_catalog
        spawned = tuple(getattr(env.cfg, "object_spawn_slots", ()) or range(len(catalog.configured_specs)))
        position = {slot: index for index, slot in enumerate(spawned)}
        variants = [position.get(slot, -1) for slot in catalog.global_slots]
        missing = sorted({int(k) for k in self._target_slot_object_cpu.tolist() if variants[int(k)] < 0})
        if missing:
            raise ValueError(f"Selected targets use objects {[catalog.keys[k] for k in missing]} that this rank does not "
                             "spawn: the object swap needs every target's object among the spawner's variants.")
        return torch.tensor(variants, dtype=torch.int64, device=self._device), len(spawned)

    def _swap_objects(self, env_ids: torch.Tensor, objects: torch.Tensor) -> None:
        """The reset's object swap: the environments ``env_ids`` (n,) take the catalog objects ``objects`` (n,) int64
        (their drawn targets' objects). In this order (MIGRATION_PLAN 3.5 / 3.6: select -> mass -> friction):
        the catalog's live index (ObjectCatalog.assign); the simulator's body variant (``write_mesh_variant_to_sim``:
        the variant's colliders, materials and authored mass properties; variant -1 - Newton leaves the body - for an
        environment whose object did not change, so the launch has a fixed size and nothing is selected on the host);
        the mass of every resetting environment for its object from its own mass place (object_density.refresh). The
        friction class factors and the pad stiffness are per environment and object-independent (the pair friction
        applies them per contact): nothing to write. One model change of SHAPE_* | BODY_INERTIAL_PROPERTIES, replayed
        from its graph at the next forward (manipulation/physics/newton/model_update_graph.py). The share of resets
        that changed the object goes to the start log (Reset/object_swap_rate). Device work only."""
        if not len(env_ids):
            return
        # An episode reset's ids are int32 (Isaac Lab's reset buffer); the catalog's in-place copies index with int64.
        env_ids = env_ids.long()
        catalog = self._object_catalog
        changed = objects != catalog.env_object_index.index_select(0, env_ids)
        catalog.assign(env_ids, objects)
        if self._object_bodies_swap:
            variants = torch.where(changed, self._object_variant.index_select(0, objects), -1).to(torch.int32)
            self._object.write_mesh_variant_to_sim(variants, env_ids)
        density = getattr(self._env, "_object_density", None)
        if density is not None:
            density.refresh(env_ids)
        self.arm_start_log.add_swaps(changed)

    def pin_starts(self, env_ids: torch.Tensor, slots: torch.Tensor, stored: torch.Tensor, near: torch.Tensor,
                   jitter: torch.Tensor | None = None, table_shift_m: torch.Tensor | None = None,
                   feedforward_scale: torch.Tensor | None = None) -> None:
        """The near-start filter's hook: every later reset of ``env_ids`` (until ``unpin_starts``) takes the target slot
        ``slots`` (any of the rank's; the reset gives the environment its object), the segment ``near`` (True: a near
        cell, False: a hover cell) and
        the stored cell ``stored`` (an index into ArmStartTable.cell inside that slot's segment; a near cell's from
        ArmStartTable.stored_index(slot, orientation, level, cell)) instead of the reset's draws, then runs the real
        reset - the composite placement, the IK and its fallback (a pinned near start whose IK fails starts from a
        random hover cell of the slot and reads KIND_HOVER in ``start_kind``). ``jitter`` (n, 3) pins the cell jitter
        ((yaw, x, y) in cell units in [-0.5, 0.5]; zeros: the cell centre), ``table_shift_m`` (n,) dh; None keeps the
        random draw. ``feedforward_scale`` (n,) >= 0 replaces the stored pair's initial feed-forward scale (the ladder
        rung under test) for a pinned held-up near start the reset writes - the same product with the slot's direction
        and the hand's per-joint clamp; a near start on the table (lift 0) and a fallback still hold none; None keeps
        the table's. A refused pin (ids not distinct or out of range, lengths, non-finite values) changes nothing.
        Checked here, on the host (a filter's call, not the training's)."""
        table, count = self._arm_starts, self._env.num_envs
        device = self._device
        # Every argument is checked before anything is written: a refused pin leaves the override as it was.
        env_ids, slots, stored = (torch.as_tensor(v, dtype=torch.long, device=device).reshape(-1)
                                  for v in (env_ids, slots, stored))
        n = len(env_ids)
        if n == 0 or bool(((env_ids < 0) | (env_ids >= count)).any()) or len(torch.unique(env_ids)) != n:
            raise ValueError(f"Pinned environments must be distinct ids in [0, {count}).")
        near = torch.as_tensor(near, dtype=torch.bool, device=device).reshape(-1)
        if len(near) == 1:
            near = near.expand(n)
        if len(slots) != n or len(stored) != n or len(near) != n:
            raise ValueError("A pin needs one target slot, stored cell and segment per environment.")
        if bool(((slots < 0) | (slots >= len(self._target_slot_object))).any()):
            raise ValueError("A pinned target slot is out of range.")
        if jitter is not None:
            jitter = torch.as_tensor(jitter, dtype=torch.float32, device=device)
            if jitter.shape != (n, 3) or not bool((jitter.abs() <= 0.5).all()):
                raise ValueError("A pinned jitter needs (n, 3) values in [-0.5, 0.5] cell units.")
        if table_shift_m is not None:
            table_shift_m = torch.as_tensor(table_shift_m, dtype=torch.float32, device=device)
            if table_shift_m.shape != (n,) or not bool(torch.isfinite(table_shift_m).all()):
                raise ValueError("A pinned table height shift needs one finite value per environment.")
        if feedforward_scale is not None:
            feedforward_scale = torch.as_tensor(feedforward_scale, dtype=torch.float32, device=device)
            if feedforward_scale.shape != (n,) or not bool(
                    (torch.isfinite(feedforward_scale) & (feedforward_scale >= 0.0)).all()):
                raise ValueError("A pinned feed-forward scale needs one finite, non-negative value per environment.")
        first = torch.where(near, table.slot_near_first[slots], table.slot_hover_first[slots])
        size = torch.where(near, table.slot_near_count[slots], table.slot_hover_count[slots])
        if not bool(((stored >= first) & (stored < first + size)).all()):
            raise ValueError("A pinned stored cell is not in its slot's near (or hover) cells.")
        if self.start_override is None:
            zeros = torch.zeros(count, dtype=torch.long, device=device)
            self.start_override = ArmStartOverride(
                active=zeros.bool(), slot=zeros.clone(), near=zeros.bool(), stored=zeros.clone(),
                jitter_pinned=zeros.bool(), jitter=torch.zeros(count, 3, dtype=torch.float32, device=device),
                shift_pinned=zeros.bool(), table_shift_m=torch.zeros(count, dtype=torch.float32, device=device),
                feedforward_pinned=zeros.bool(), feedforward_scale=torch.zeros(count, dtype=torch.float32, device=device))
        override = self.start_override
        override.active[env_ids], override.slot[env_ids] = True, slots
        override.near[env_ids], override.stored[env_ids] = near, stored
        override.jitter_pinned[env_ids] = jitter is not None
        if jitter is not None:
            override.jitter[env_ids] = jitter
        override.shift_pinned[env_ids] = table_shift_m is not None
        if table_shift_m is not None:
            override.table_shift_m[env_ids] = table_shift_m
        override.feedforward_pinned[env_ids] = feedforward_scale is not None
        if feedforward_scale is not None:
            override.feedforward_scale[env_ids] = feedforward_scale

    def unpin_starts(self, env_ids: torch.Tensor | None = None) -> None:
        """Release pinned environments (all with None): their resets draw again; with none left the hook is off."""
        override = self.start_override
        if override is None:
            return
        if env_ids is None:
            self.start_override = None
            return
        override.active[torch.as_tensor(env_ids, dtype=torch.long, device=self._device)] = False
        if not bool(override.active.any()):
            self.start_override = None

    def _draw_table_height_shift(self, count: int, device) -> torch.Tensor:
        return (2.0 * torch.rand(count, device=device, dtype=torch.float32) - 1.0) * self.table_height_dr_m

    def _native_start_bins(self, env_ids: torch.Tensor) -> torch.Tensor:
        """(n,) int64 the physics bins (start_bins.native_start_bins) of the environments ``env_ids`` of a start draw,
        written to ``native_start_bin``: each one's object mass as its place u in its current object's mass range (the
        mass randomization's place, ObjectDensityRandomization.place_of) and its friction factors - its own draws
        (physics_draws.own: not a donor's, whose records the pool reverts only after this draw; under playback the
        nominal values). Called at the start draw, after every reset-time write of the object, its mass and its
        friction (the event terms before reset_scene). One batched computation over the drawn environments, no host
        read."""
        env = self._env
        objects = self._object_catalog.env_object_index[env_ids]
        mass = physics_draws.own(env, env._object_density, "mass", env_ids)
        factors = physics_draws.own(env, env._friction_randomization, "factors", env_ids)
        u = env._object_density.place_of(mass, objects)
        bins = native_start_bins(u, factors, self._start_bin_spec)
        self.native_start_bin[env_ids] = bins
        return bins

    def _sample_start(self, env, env_ids, object_root_pose, object_yaw_range_rad) -> ArmStart:
        """The row and start type (rule 甲), then a near cell and a hover cell of the row; the near cell's composite at
        its centre and jittered, solved as the generator solved it; the near start where one solves, else the hover
        cell (module docstring)."""
        count = len(env_ids)
        device, dtype = object_root_pose.device, object_root_pose.dtype
        table = self._arm_starts
        # The grasp and its hover row over every target of the rank (a pinned slot in its place), the environment
        # switched to its object with the mass of its own place, then the physics bin at that object and mass, then the
        # near row (rule 甲).
        hover, coin = self._draw_grasp_rows(count, self._near_coin_shares(WRAP_START_SHARE))
        override = self.start_override
        if override is not None:
            pinned = override.active[env_ids]
            hover = torch.where(pinned, override.slot[env_ids], hover)
        self._swap_objects(env_ids, self._target_slot_object[hover])
        bins = self._native_start_bins(env_ids)
        slots = self._near_rows(hover, coin, table.near_weight, bins)
        # A near draw: the near coin on a row with a pair usable in the environment's bin (a pinned slot's row may have
        # none).
        near = coin & (table.near_weight[bins, slots] > 0)
        # The unified start pool's fallback count: near coins and near starts of this draw.
        self._record_start_types(coin, near)
        jitter = torch.rand(2 * count, 3, device=device, dtype=torch.float32) - 0.5
        shift = self._draw_table_height_shift(count, device)
        if override is not None:
            slots = torch.where(pinned, override.slot[env_ids], slots)
            near = torch.where(pinned, override.near[env_ids], near)
            pinned_jitter = (pinned & override.jitter_pinned[env_ids]).repeat(2)
            jitter = torch.where(pinned_jitter[:, None], override.jitter[env_ids].repeat(2, 1), jitter)
            shift = torch.where(pinned & override.shift_pinned[env_ids], override.table_shift_m[env_ids], shift)
        # Two cells per reset: the first a near cell where ``near``, the second a hover cell (the hover start and the
        # near draw's fallback). One draw and one decode over both.
        both = torch.cat((slots, slots))
        near_cell = torch.cat((near, torch.zeros_like(near)))
        stored = table.draw(both, near_cell, torch.cat((bins, bins)))
        if override is not None:
            pinned_stored = override.stored[env_ids]
            stored = torch.where(torch.cat((pinned & near, pinned & ~near)), pinned_stored.repeat(2), stored)
        bank_index, orientation, rest_height, yaw_bin, x_bin, y_bin, kind, level, lift, row = table.cells(stored, both)
        objects = self._object_catalog.env_object_index[env_ids]
        spawn = self._object_catalog.spawn_clearance_m[objects].to(torch.float32)
        # The object's height above its resting placement: the spawn clearance, plus the composite's lift (near cells).
        offset = spawn.repeat(2) + torch.where(near_cell, lift, torch.zeros_like(lift))
        palm_position_object = self._final_palm_position_object[slots].to(torch.float32)
        palm_quaternion_object = self._final_palm_quaternion_object[slots].to(torch.float32)
        grid = table.grid
        # The table height: the fixed base moved by -dh (the table top dh higher in its frame).
        self.table_height_shift_m[env_ids] = shift
        base = self._arm_base.expand(count, 3).clone()
        base[:, 2] -= shift
        root = self._robot.data.default_root_pose.torch[env_ids].clone()
        root[:, :3] += env.scene.env_origins[env_ids]
        root[:, 2] -= shift.to(root.dtype)
        self._robot.write_root_pose_to_sim_index(root_pose=root, env_ids=env_ids)
        # One launch for both cells' placements: rows [0, count) the near cell's centre - the generator's IK problem
        # (centre_palm_targets: environment and FR3 base frames as it computes them) -, then both cells jittered inside
        # their yaw bin and square (rows [count, 2 count) the near cell, [2 count, 3 count) the hover cell).
        n, h = slice(0, count), slice(count, 2 * count)
        yaw_all, _, position_all, quaternion_all, _, palm_all, palm_q_all = cell_placements(
            orientation, rest_height, offset, yaw_bin, x_bin, y_bin, grid, palm_position_object, palm_quaternion_object,
            base, jitter=jitter, centres=count)
        yaw_c, centre_position, centre_quaternion, palm_c, palm_q_c = (
            value[n] for value in (yaw_all, position_all, quaternion_all, palm_all, palm_q_all))
        yaw_j, position, quaternion = (value[count:] for value in (yaw_all, position_all, quaternion_all))
        palm_j, palm_q_j = palm_all[h], palm_q_all[h]
        kinematics = self.arm_kinematics
        centre = kinematics.solve(palm_c, palm_q_c, grasp_seeds(palm_q_c, self._arm_seeds), home=self._arm_home_seed,
                                  table_offset=shift)
        # The jittered placement from the centre's solution and home. Only its outcome and a successful solution are
        # used: the clearance's sign suffices (decide_only).
        home_seed = self._arm_home_seed.expand(count, 7)
        jittered = kinematics.solve(palm_j, palm_q_j, torch.stack((centre.q, home_seed), 1), home=self._arm_home_seed,
                                    table_offset=shift, decide_only=True)
        # The published posture rule on both solutions the reset may write, at their placements and palm targets (one
        # launch; 0: every clause holds).
        posture = self._arm_posture.check(torch.cat((jittered.q, centre.q)), shift.repeat(2),
                                          torch.cat((position[n], centre_position)) - base.repeat(2, 1),
                                          torch.cat((quaternion[n], centre_quaternion)), objects.repeat(2),
                                          torch.cat((palm_j, palm_c)), torch.cat((palm_q_j, palm_q_c))) == 0
        # The near start: the jittered placement where it solves and keeps the rule (a pinned zero jitter: the centre's
        # own solution), else the cell centre where it does; neither - the hover cell.
        zero_jitter = (jitter[n] == 0.0).all(-1)
        use_jittered = ~zero_jitter & jittered.ok & posture[n]
        use_centre = ~use_jittered & centre.ok & posture[count:]
        self.arm_start_log.add(near, use_jittered, use_centre, centre.ok, ~zero_jitter & jittered.ok & ~posture[n],
                               centre.ok & ~posture[count:])
        started = near & (use_jittered | use_centre)
        pick = lambda near_value, hover_value: torch.where(  # noqa: E731
            started.view(-1, *([1] * (near_value.dim() - 1))), near_value, hover_value)
        near_position = torch.where(use_jittered[:, None], position[n], centre_position)
        near_quaternion = torch.where(use_jittered[:, None], quaternion[n], centre_quaternion)
        origin = env.scene.env_origins[env_ids]
        object_root_pose[:, :3] = pick(near_position, position[h]).to(dtype) + origin
        object_root_pose[:, 3:7] = pick(near_quaternion, quaternion[h]).to(dtype)
        # The tracker's object reset pose: the written placement itself (spawn clearance and lift included).
        settled_position = object_root_pose[:, :3].clone()
        yaw = pick(torch.where(use_jittered, yaw_j[n], yaw_c), yaw_j[h]).to(dtype)
        start_kind = torch.where(started, kind[n], torch.full_like(kind[n], KIND_HOVER))
        drawn_row = pick(row[n], row[h])
        # z_grasp: the precomputed height at dh = 0 of the drawn orientation, plus dh - the base sits dh lower, so link8
        # at the grasp of the resting object sits dh higher above it.
        grasp_height = self._arm_grasp_heights.lookup(slots, pick(bank_index[n], bank_index[h])) + shift
        # The spawned object's top in the world frame (the hover start's open hand clears it).
        object_top_w = origin[:, 2] + (ARM_CELL_TABLE_TOP_M + pick(offset[n], offset[h])
                                       + self._arm_orientation_height_m[drawn_row]).to(dtype)
        hand_q = level[n].to(dtype)[:, None] * self._final_hand_q[slots]
        # The held-up near start's initial feed-forward (table v8): the pair's rung in the environment's physics bin - a
        # pinned scale (the filter's rung) in its place, the same product with the slot's direction - on the written
        # near starts held up (lift > 0); zero on the table, for a hover start and a fallback, whatever scale was pinned
        # (Codex p3b2 Medium 12).
        hand_feedforward = table.initial_feedforward(stored[n], slots, bins)
        if override is not None:
            pinned_feedforward = pinned & override.feedforward_pinned[env_ids]
            hand_feedforward = torch.where(
                pinned_feedforward[:, None],
                override.feedforward_scale[env_ids].unsqueeze(-1) * table.feedforward_direction_nm[slots],
                hand_feedforward)
        held_up = started & (lift[n] > 0.0)
        hand_feedforward = torch.where(held_up[:, None], hand_feedforward, 0.0)
        arm_q = torch.where(use_jittered[:, None], jittered.q, centre.q).to(dtype)
        return ArmStart(slots, yaw, settled_position, object_top_w, arm_q=arm_q, hand_q=hand_q,
                        hand_feedforward=hand_feedforward, kind=start_kind, cell=pick(stored[n], stored[h]),
                        held_up=held_up, grasp_height=grasp_height)

    def _arm_hover_start(self, env_ids, joint_position, object_top_m) -> tuple[torch.Tensor, torch.Tensor]:
        """The hover start (module docstring), the hand at its default (open) joints: the arm at the first of the drawn
        palm poses (hover_palm_targets; ``object_top_m`` (n,) the drawn object's top above the table) that the reset IK
        solves at the episode's table height, else the home start (the ready pose plus joint noise). Returns the joints
        and whether a drawn pose was solved. Batched, no host read."""
        count = len(env_ids)
        shift = self.table_height_shift_m[env_ids]
        position, quaternion = hover_palm_targets(count, self._arm_home_palm_quaternion, object_top_m.to(torch.float32),
                                                  float(self._random_start["hand_object_clearance_m"]),
                                                  self._open_hand_points)
        draws = position.shape[1]
        # The base frame: the fixed base moved by -dh (the table top dh higher in it).
        palm = (position - self._arm_base).reshape(-1, 3)
        palm[:, 2] += shift.repeat_interleave(draws)
        palm_q = quaternion.reshape(-1, 4)
        # The ready pose turned by the heading, then the ready pose itself (as the one spread seed).
        seeds = heading_seeds(palm_q, self._arm_home_seed[None], self._arm_home_seed[None])
        result = self.arm_kinematics.solve(palm, palm_q, seeds, home=self._arm_home_seed,
                                           table_offset=shift.repeat_interleave(draws), decide_only=True)
        ok = result.ok.view(count, draws)
        first = ok.to(torch.int32).argmax(-1)
        solved = ok.any(-1)
        arm = result.q.view(count, draws, 7)[torch.arange(count, device=first.device), first]
        start = joint_position.clone()
        noise = (2.0 * torch.rand(count, 7, device=start.device, dtype=start.dtype) - 1.0) * self._arm_home_noise
        # The arm columns by the reset's device index (a Python-list index uploads the list: a host synchronization).
        start[:, self._fixed_base_joint_columns] = torch.where(solved[:, None], arm.to(start.dtype),
                                                               self._arm_home + noise)
        return start, solved

    def _hand_start(self, env, env_ids, default_joint_position, object_root_pose, start):
        """Hover: the hover start (_arm_hover_start). Near: the arm at the solved composite palm pose, the hand at the
        level times the grasp hand. Writes the episode's start kind, its cell and ``contact_start``, and stages the held
        hand feed-forward (``start.hand_feedforward``, zero but for a held-up near start) for the hand's reset, which
        follows this event (SharpaMITAction.set_reset_feedforward: one indexed write, no host synchronization)."""
        env.action_manager.get_term("hand").set_reset_feedforward(env_ids, start.hand_feedforward)
        hover, solved = self._arm_hover_start(env_ids, default_joint_position,
                                              start.object_top_w - env.scene.env_origins[env_ids, 2])
        near = start.kind != KIND_HOVER
        self.arm_start_log.add_hover(solved, ~near)
        joints = hover.clone()
        joints[:, self._fixed_base_joint_columns] = start.arm_q.to(joints.dtype)
        joints[:, self._fixed_hand_joint_columns] = start.hand_q.to(joints.dtype)
        self.start_kind[env_ids] = start.kind
        self.start_cell[env_ids] = start.cell
        self.start_held_up[env_ids] = start.held_up
        self.contact_start[env_ids] = near
        return torch.where(near[:, None], joints, hover)

    def sampling_metric_totals(self):
        totals = super().sampling_metric_totals()
        totals.update(self.arm_start_log.drain())
        return totals


__all__ = ["ARM_HOME_NOISE_RAD", "ARM_HOVER_CANDIDATES", "ARM_HOVER_PALM_HEIGHT_M", "ARM_HOVER_PALM_X_M",
           "ARM_HOVER_PALM_Y_M", "ARM_HOVER_TABLE_CLEARANCE_M", "ARM_HOVER_TILT_RAD", "ARM_HOVER_YAW_RAD",
           "ARM_IK_SEED_BASES", "ARM_START_KIND", "ARM_TABLE_HEIGHT_DR_M", "ArmMountedResetMixin", "ArmStart",
           "ArmStartLog", "ArmStartOverride", "heading_seeds", "hover_palm_targets", "orientation_heights",
           "spread_seeds"]
