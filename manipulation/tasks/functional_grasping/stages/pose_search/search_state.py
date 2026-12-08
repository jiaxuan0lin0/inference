"""The place search's per-environment state (mdp/contact_place.py), advanced by the task-state tracker.

Every physics tick: the hand/object force readings of the tick (the qualified per-finger loads of the S2 contract, the
palm's object force, the largest single-body force), the running two-finger rule (S2 within PLACE_S2_ACQUIRE_S of the
reset, then never missing for ``s2_loss_ticks`` consecutive ticks, by default PLACE_S2_LOSS_TICKS; its failure latch),
the force-closure certificate of the tick (``sample_closure``: q_FC, the 12 axis residuals, the guidance) and the
certificate's conditions - S2, force closure q_FC >= PLACE_CLOSURE_MIN and the rest compatibility h_rest >= 0. At a
success: the end grasp's closeness to the reference (kappa), the hand's joint load and normal force, and the harvested
endpoint (``record_endpoints``: per target the episode's endpoint with the best kappa since the last
``take_discoveries``, and whether the target ever succeeded). Diagnostics for the per-target logs.
"""

from __future__ import annotations


import math

import torch

from manipulation.tasks.functional_grasping.stages.pose_search.search import PLACE_BODY_FORCE_SCALE_N, CLOSURE_MARGIN_FLOOR, SEARCH_CONTEXT_DIM, PLACE_FINGER_FORCE_SCALE_N, PLACE_FINGERS, PLACE_LENGTH_SCALE_M, PLACE_PARTS, PLACE_RANGE_COLUMN_SCALE_RAD, RANGE_CONTEXT_DIM, POSSESSION_ACQUIRE_S, LOSS_CLOCK_INPUT_SCALE_TICKS, PLACE_SUSTAINED_TICKS_SCALE, HandRestClearance, closure_margin_encoding, force_ratio, grasp_closeness, grasp_distance_cost, part_mean_potential, softsign

# The certificate's conditions, in the order of ``condition_failure_ticks``; "stop_free" holds always unless the
# stop-support rule is on (``stop_support_limit``), "range_legal" unless the range-legality rule is
# (``range_tolerance_rad``).
PLACE_CONDITIONS = ("possession", "force_closure", "rest_clearance", "stops_unloaded", "free_joints_in_range")
# The stop-support rule (user 10-19 "可以排查 ..." and his go-ahead to settle it with gpt-6-astra, round 31; calibrated by
# logs/training/place_search_20261014/scripts/stop_calibration.py): a hand joint lies on its mechanical stop when it is
# within PLACE_STOP_TOLERANCE_RAD of an articulation limit or beyond it. There, with the stop's side s (+1 lower, -1
# upper), the stop's support of the external load is z = min([s r]_+, [s p]_+) over the joint's effort limit E, r the
# DOF projected joint force minus the applied actuator effort (the stop reaction in a static joint) and p the projected
# force itself (minus the external load in a static joint): an actuator pushing into a free stop gives r > 0 but p ~ 0
# and so no support; elsewhere z = 0 - which also keeps the friction-heavy proximal joints' interior residuals out.
# The stop's reaction estimate R = [s r]_+ splits exactly into that support and the actuator effort the stop opposes,
# m = min(R, [-s a]_+) with a the applied effort over E (gpt-6-astra round 32): z + m = R. m is the motor pressing the
# joint into its own stop - torque the stop cancels; an actuator balancing a load that pulls away from the stop has R = 0
# and so m = 0. A tick whose forces, positions, limits or effort limits are not finite fails "stop_free".
PLACE_STOP_TOLERANCE_RAD = math.radians(0.5)
# The range-legality rule (gpt-6-astra round 50; logs/training/place_search_20261014/scripts/support_trace2.py: the
# whole-episode over-range cost of the support-exempting arm priced the search's free-air approach - SLCO's 311 thumb
# pre-curled past its range before contact - not only the harvested pose, the search's only product): on every tick of
# the certificate window no hand joint the object does not load may lie beyond its command range by more than
# PLACE_RANGE_TOLERANCE_RAD - the certificate's "range_legal". A joint is loaded when the summed absolute moments of every
# Object contact (normal and friction) on the links distal to it about its axis reach the support floor of its effort
# limit (mdp/object_axis_load.py, the over-range cost's own measure and floor), so a finger pressing the object beyond its
# range or held out by the object stays legal, one curled onto its stop in free air does not. A failing tick restarts
# the window; nothing ends the search. Its own tolerance, numerically the stop rule's proximity.
PLACE_RANGE_TOLERANCE_RAD = math.radians(0.5)


def range_legality_contract(tolerance_rad: float, support_floor: float, staged: bool = False) -> dict:
    """What the checkpoints record of the range-legality rule: the tolerance beyond the command range, the support floor
    (fraction of the effort limit) at which the object's axis moments make a joint legal, the measure, where it enters
    (``staged``: the hold's entry tick and its final window instead of every window tick - gpt-6-astra round 64) and that
    the shared context carries none of its columns: the rule only enters the certificate (round 61's arm that keeps its
    parent's observation interface; the runner refuses the per-joint context columns, agents/checkpoint_runner.py)."""
    return {"kind": 'free_joints_in_range', "tolerance_deg": math.degrees(tolerance_rad), "support_floor": float(support_floor),
            "excess": "beyond_the_command_range",
            "support": "sum_abs_object_axis_moments_normal_and_friction_on_distal_links_over_effort",
            "condition": "range_legal_at_hold_entry_and_every_final_window_tick" if staged
            else "range_legal_on_every_window_tick", "cost": "none", "context": "none"}


def stop_support_contract(limit: float, cost: float, opposition_cost: float = 0.0) -> dict:
    """What the checkpoints record of the stop-support rule: its limit (fraction of the effort limit), the cost
    coefficient per second, the stop tolerance and the measure; with a motor-opposition cost (coefficient per second on
    m beyond the same limit) its coefficient and measure too."""
    contract = {"kind": 'stop_load', "limit": float(limit), "cost_per_s": float(cost),
                "tolerance_deg": math.degrees(PLACE_STOP_TOLERANCE_RAD),
                "measure": "min([s(projected-applied)]_+,[s projected]_+)/effort_on_a_mechanical_stop",
                "condition": "stop_free_on_every_window_tick"}
    if opposition_cost > 0.0:
        contract.update({"opposition_cost_per_s": float(opposition_cost),
                         "opposition_measure": "min([s(projected-applied)]_+,[-s applied]_+)/effort_on_a_mechanical_"
                                               "stop"})
    return contract
# The two-finger rule's failure kinds (``two_finger_failure_kind``).
S2_NOT_REACHED, S2_LOST = 1, 2
# The process rule after S2 is first reached: "two_finger" fails on ``loss_ticks`` consecutive ticks without S2;
# "one_finger" (user 10-15: "两指接触放宽到一指接触（只有调整过程中），最终验收仍保留现在的接触要求") only on ``loss_ticks``
# consecutive ticks without any qualified finger. The acquisition (S2 within PLACE_S2_ACQUIRE_S) and the certificate's
# possession S2 are the same under both.
# The diagnostics' height regions (the same for every arm): below the band, inside it (within PLACE_REGION_BAND_M
# under the rest plane) and at or above the plane.
PLACE_REGION_BAND_M = 0.01
# The diagnostics' S2 gaps: completed gaps shorter than PLACE_S2_LOSS_TICKS, up to PLACE_GAP_MEDIUM_TICKS, longer; a gap
# reaching PLACE_GAP_NEAR_LIMIT_SHARE of the tolerance; S2 runs of at most PLACE_BRIEF_S2_TICKS ticks between gaps.
PLACE_GAP_MEDIUM_TICKS = 60
PLACE_GAP_NEAR_LIMIT_SHARE = 0.8
PLACE_BRIEF_S2_TICKS = 2


class PoseSearchState:
    """Tensors of the place search for ``num_envs`` environments.

    ``hulls`` lists the hand's collision bodies' cooked hull vertices in the order of ``body_ids`` (articulation
    bodies) and ``body_parts`` each body's PLACE_PARTS index (contact_place.hand_part_index); ``pad_body_ids`` are the
    five elastomer bodies (thumb first) and ``pad_local`` (5, 3) their pad centres in those bodies' frames;
    ``reference_pads`` (T, 5, 3) and ``reference_normals`` (T, 3) the targets' reference pad centres and palmar normals in
    the object frame, indexed by the episode's target slot; ``physics_dt`` the physics tick;
    ``finger_loss_tolerance_ticks`` is the tolerance for consecutive ticks without a qualified finger.
    ``stop_support_limit`` is the stop-support rule's tolerance
    (``sample_stop_support``; None: off, "stop_free" always holds); ``range_tolerance_rad`` and ``range_support_floor``
    the range-legality rule's tolerance beyond the command range and support floor (``sample_range_legality``; both None:
    off, "range_legal" always holds)."""

    def __init__(self, num_envs: int, device, *, body_ids, hulls, body_parts, pad_body_ids, pad_local,
                 palm_body_id: int, reference_pads: torch.Tensor, reference_normals: torch.Tensor, target_ids,
                 physics_dt: float, finger_loss_tolerance_ticks: int = LOSS_CLOCK_INPUT_SCALE_TICKS,
                 stop_support_limit: float | None = None, range_tolerance_rad: float | None = None,
                 range_support_floor: float | None = None, dtype=torch.float32) -> None:
        if stop_support_limit is not None and (isinstance(stop_support_limit, bool)
                                               or not math.isfinite(float(stop_support_limit))
                                               or float(stop_support_limit) <= 0.0):
            raise ValueError("The stop-support limit is None or a positive fraction of the effort limit.")
        if (range_tolerance_rad is None) != (range_support_floor is None) or any(
                value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                       or not math.isfinite(float(value)) or float(value) <= 0.0)
                for value in (range_tolerance_rad, range_support_floor)):
            raise ValueError("The range-legality rule needs both a positive tolerance and a positive support floor, or "
                             "neither.")
        if len(body_ids) != len(hulls):
            raise ValueError("Every hand collision body needs its hull.")
        if len(body_parts) != len(hulls) or any(not 0 <= int(part) < len(PLACE_PARTS) for part in body_parts):
            raise ValueError("Every hand collision body needs its part (an index of PLACE_PARTS).")
        if len(pad_body_ids) != 5 or tuple(pad_local.shape) != (5, 3):
            raise ValueError("The place search needs five pad bodies and their pad centres.")
        if not math.isfinite(physics_dt) or physics_dt <= 0.0:
            raise ValueError("The place search needs a positive physics tick.")
        if (isinstance(finger_loss_tolerance_ticks, bool)
                or not isinstance(finger_loss_tolerance_ticks, int) or finger_loss_tolerance_ticks < 1):
            raise ValueError("The finger-loss tolerance must be a positive number of physics ticks.")
        self.num_envs, self.device, self.dtype = num_envs, device, dtype
        self.body_ids = torch.as_tensor(list(body_ids), dtype=torch.long, device=device)
        self.rest_clearance_model = HandRestClearance(hulls, device, dtype=dtype)
        parts = torch.as_tensor([int(part) for part in body_parts], dtype=torch.long, device=device)
        # (P, B): which bodies belong to each part; a part without a body reads +inf.
        self.part_masks = torch.stack([parts == part for part in range(len(PLACE_PARTS))])
        self.pad_body_ids = torch.as_tensor(list(pad_body_ids), dtype=torch.long, device=device)
        self.pad_local = torch.as_tensor(pad_local, dtype=dtype, device=device)
        self.palm_body_id = int(palm_body_id)
        self.reference_pads = reference_pads.to(device=device, dtype=dtype)
        self.reference_normals = reference_normals.to(device=device, dtype=dtype)
        self.target_ids = torch.as_tensor(list(target_ids), dtype=torch.long, device=device)
        self.physics_dt = float(physics_dt)
        # The physics ticks within which S2 must first hold (0.25 s: 60 ticks at 240 Hz).
        self.acquire_ticks = int(round(POSSESSION_ACQUIRE_S / self.physics_dt))
        # The consecutive physics ticks without S2 (one_finger: without any qualified finger) that fail the episode once
        # S2 was reached.
        self.loss_ticks = finger_loss_tolerance_ticks
        self.stop_support_limit = None if stop_support_limit is None else float(stop_support_limit)
        self.range_tolerance_rad = None if range_tolerance_rad is None else float(range_tolerance_rad)
        self.range_support_floor = None if range_support_floor is None else float(range_support_floor)
        # The gap length the diagnostics count as near the limit.
        self.near_limit_ticks = max(1, math.ceil(PLACE_GAP_NEAR_LIMIT_SHARE * finger_loss_tolerance_ticks))

        def zeros(*shape, dtype=dtype):
            return torch.zeros(num_envs, *shape, dtype=dtype, device=device)

        # The latest physics tick.
        self.finger_forces_n = zeros(5)
        self.palm_object_force_n = zeros()
        self.hand_object_body_max_n = zeros()
        self.rest_clearance_m = zeros()
        # Each PLACE_PARTS part's lowest point above the rest plane (its minimum is rest_clearance_m).
        self.part_clearance_m = zeros(len(PLACE_PARTS))
        self.conditions = zeros(len(PLACE_CONDITIONS), dtype=torch.bool)
        # The force-closure certificate of the latest tick (mdp/force_closure.ClosureCertificate's result): q_FC (-inf
        # uncertified), the 12 axis residuals d_j, the guidance g (the mean score); the corners its budget left out and
        # the finger points on unknown surfaces.
        self.closure_margin = torch.full((num_envs,), -math.inf, dtype=dtype, device=device)
        self.closure_residuals = torch.ones(num_envs, 12, dtype=dtype, device=device)
        self.closure_guidance = zeros()
        # The prospective guidance g_near of the latest control step's end (mdp/prospective_closure.py; the place
        # potential reads it instead of the real guidance when the task state's contact_place_closure_guidance is
        # "prospective"), its virtual contacts, whether the environment was scored (else g_near is the real guidance)
        # and the per-axis residuals it read (the real ones where unscored).
        self.closure_guidance_prospective = zeros()
        self.prospective_virtual = zeros(dtype=torch.long)
        self.prospective_scored = zeros(dtype=torch.bool)
        self.prospective_residuals = torch.ones(num_envs, 12, dtype=dtype, device=device)
        # The stop-support rule (``sample_stop_support``): this tick's largest joint support and its joint, its largest
        # motor opposition, whether every joint stays within the limit (always under the rule off), the two costs' tick
        # sums and ticks since their last take (``take_stop_cost``, ``take_opposition_cost``) and the episode's largest
        # support.
        self.stop_support_max = zeros()
        self.stop_support_joint = zeros(dtype=torch.long)
        self.stop_opposition_max = zeros()
        self.stop_free = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.stop_cost_sum = zeros()
        self.stop_cost_ticks = zeros(dtype=torch.long)
        self.stop_opposition_cost_sum = zeros()
        self.stop_opposition_cost_ticks = zeros(dtype=torch.long)
        self.episode_stop_support_max = zeros()
        # The range-legality rule (``sample_range_legality``): whether every hand joint lies within its command range up
        # to the tolerance or is loaded by the object (always under the rule off), this tick's unsupported excess per
        # joint [rad] (zero within the range or under support; the context's range columns) and the running ticks of
        # the episode that failed the rule.
        self.range_legal = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.range_unsupported_excess = zeros(RANGE_CONTEXT_DIM)
        self.range_violation_ticks = zeros(dtype=torch.long)
        self.closure_left_out = zeros(dtype=torch.long)
        self.closure_unknown_points = zeros(dtype=torch.long)
        # The two-finger rule: the episode's running ticks, whether S2 held on any of them, the consecutive ticks without
        # S2 since, the failure latch, its kind and tick; the first S2 tick, the completed shorter losses, the longest.
        self.ticks = zeros(dtype=torch.long)
        self.s2_reached = zeros(dtype=torch.bool)
        self.s2_loss_ticks = zeros(dtype=torch.long)
        # The one-finger clock: consecutive ticks without any qualified finger since S2 was reached (every rule counts it;
        # it decides the failure under "one_finger").
        self.no_finger_ticks = zeros(dtype=torch.long)
        self.contact_lost = zeros(dtype=torch.bool)
        self.two_finger_failure_kind = zeros(dtype=torch.long)
        self.two_finger_failure_tick = zeros(dtype=torch.long)
        self.first_s2_tick = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.short_losses = zeros(dtype=torch.long)
        self.longest_loss_ticks = zeros(dtype=torch.long)
        # Episode diagnostics: h_rest at the first tick and its largest value, the ticks on which exactly one condition
        # failed and which.
        self.start_rest_clearance_m = zeros()
        self._start_pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.max_rest_clearance_m = torch.full((num_envs,), -math.inf, dtype=dtype, device=device)
        self.condition_failure_ticks = zeros(len(PLACE_CONDITIONS), dtype=torch.long)
        self.near_ticks = zeros(dtype=torch.long)
        # Force-closure diagnostics of running episodes: the ticks at or above the floor, the first of them, the ticks with
        # S2 but no positive margin (a one-sided or open contact), the largest margin; the largest budget cut and the most
        # unknown-surface points.
        self.closure_ticks = zeros(dtype=torch.long)
        self.first_closure_tick = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.s2_open_ticks = zeros(dtype=torch.long)
        self.max_closure_margin = torch.full((num_envs,), -math.inf, dtype=dtype, device=device)
        self.max_closure_left_out = zeros(dtype=torch.long)
        self.max_closure_unknown_points = zeros(dtype=torch.long)
        # The potential at the control steps' ends of running episodes (record_potential): the sums of p, of its height
        # term, of phi_FC and of omega, the steps, the steps per height region and the first step at or above the plane.
        self.potential_sums = zeros(4)
        self.potential_steps = zeros(dtype=torch.long)
        self.region_steps = zeros(3, dtype=torch.long)
        self.first_above_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        # The transfer diagnostics (sample_potential): per running step the fingers whose lowest point is at or above
        # the rest plane and those of them qualified on the object - summed and the episode's largest - and the summed
        # part-mean psi.
        self.clear_sums = zeros(2, dtype=torch.long)
        self.clear_max = zeros(2, dtype=torch.long)
        self.part_potential_sum = zeros()
        # The S2 gaps after the first S2: ticks without S2 by the fingers left (none, one), the completed gaps by length
        # (short, medium, long), the gaps that reached the near-limit share of the tolerance, the current S2 run and the
        # brief S2 runs between gaps.
        self.gap_ticks_by_fingers = zeros(2, dtype=torch.long)
        self.gap_counts = zeros(3, dtype=torch.long)
        self.near_limit_gaps = zeros(dtype=torch.long)
        self.s2_run_ticks = zeros(dtype=torch.long)
        self.brief_s2_runs = zeros(dtype=torch.long)
        self._run_after_gap = zeros(dtype=torch.bool)
        # The success endpoint: kappa, C, the end grasp's features, its q_FC, the hand joints' largest load relative to
        # the effort limit and the hand's total accepted normal force.
        self.kappa = zeros()
        self.grasp_cost = zeros()
        self.success_closure_margin = zeros()
        self.success_joint_load = zeros()
        self.success_normal_force_n = zeros()
        self.end_pads_object = zeros(5, 3)
        self.end_palm_normal_object = zeros(3)
        # Harvested endpoints (record_endpoints / take_discoveries): per target slot the best kappa since the last
        # take and its state; whether the target ever succeeded.
        self._best_kappa = torch.full((len(self.target_ids),), -1.0, dtype=dtype, device=device)
        self._best_state: dict[str, torch.Tensor] = {}
        self.ever_succeeded = torch.zeros(len(self.target_ids), dtype=torch.bool, device=device)

    # ----------------------------------------------------------------------------------------------- physics tick
    def sample_forces(self, object_body_forces_n: torch.Tensor, palm_column: int) -> None:
        """One physics tick's hand/object forces (N, B): the palm's and the largest single body's."""
        object_forces = torch.nan_to_num(object_body_forces_n, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        self.palm_object_force_n.copy_(object_forces[:, palm_column].to(self.dtype))
        self.hand_object_body_max_n.copy_(object_forces.amax(dim=1).to(self.dtype))

    def process_clock(self) -> torch.Tensor:
        """Consecutive ticks without a qualified finger since possession was first reached."""
        return self.no_finger_ticks

    def process_fraction(self) -> torch.Tensor:
        """The binding share of the process rule's tolerance (N,) in [0, 1]: ``process_clock`` over ``loss_ticks``."""
        return (self.process_clock().to(self.dtype) / self.loss_ticks).clamp(max=1.0)

    def sample_fingers(self, finger_forces_n: torch.Tensor, possession: torch.Tensor, running: torch.Tensor,
                       finger_contacts: torch.Tensor) -> None:
        """The qualified per-finger object loads (N, 5), the qualified fingers (N, 5) and possession S2 of this tick,
        and the process rule: running episodes count the tick; S2 not reached within ``acquire_ticks`` or, once
        reached, ``process_clock`` reaching ``loss_ticks`` latches the failure. The gaps' diagnostics: the gap ticks
        by the fingers left, the completed gaps by length, the gaps reaching the near-limit share of the tolerance and
        the S2 runs of at most PLACE_BRIEF_S2_TICKS ticks between two gaps (touches that restart the tolerance)."""
        self.finger_forces_n.copy_(torch.nan_to_num(finger_forces_n, nan=0.0).clamp_min(0.0).to(self.dtype))
        possession = possession.to(torch.bool)
        self.ticks += running.long()
        first = running & possession & ~self.s2_reached
        self.first_s2_tick.copy_(torch.where(first, self.ticks, self.first_s2_tick))
        self.s2_reached |= running & possession
        missing = running & self.s2_reached & ~possession
        ended = running & possession & (self.s2_loss_ticks > 0)
        self.short_losses += (ended & (self.s2_loss_ticks < self.loss_ticks)).long()
        fingers = finger_contacts.to(torch.bool).sum(dim=-1)
        self.gap_ticks_by_fingers[:, 0] += (missing & (fingers == 0)).long()
        self.gap_ticks_by_fingers[:, 1] += (missing & (fingers > 0)).long()
        length = self.s2_loss_ticks
        self.gap_counts[:, 0] += (ended & (length < LOSS_CLOCK_INPUT_SCALE_TICKS)).long()
        self.gap_counts[:, 1] += (ended & (length >= LOSS_CLOCK_INPUT_SCALE_TICKS) & (length < PLACE_GAP_MEDIUM_TICKS)).long()
        self.gap_counts[:, 2] += (ended & (length >= PLACE_GAP_MEDIUM_TICKS)).long()
        run_ended = running & self.s2_reached & ~possession & (self.s2_run_ticks > 0)
        self.brief_s2_runs += (run_ended & self._run_after_gap & (self.s2_run_ticks <= PLACE_BRIEF_S2_TICKS)).long()
        self._run_after_gap.copy_(torch.where(ended, torch.ones_like(ended),
                                              torch.where(run_ended, torch.zeros_like(ended), self._run_after_gap)))
        self.s2_run_ticks.copy_(torch.where(running & possession, self.s2_run_ticks + 1,
                                            torch.where(running, torch.zeros_like(self.s2_run_ticks),
                                                        self.s2_run_ticks)))
        self.s2_loss_ticks.copy_(torch.where(missing, self.s2_loss_ticks + 1,
                                             torch.where(running, torch.zeros_like(self.s2_loss_ticks),
                                                         self.s2_loss_ticks)))
        self.near_limit_gaps += (missing & (self.s2_loss_ticks == self.near_limit_ticks)).long()
        self.longest_loss_ticks.copy_(torch.maximum(self.longest_loss_ticks, self.s2_loss_ticks))
        bare = running & self.s2_reached & (fingers == 0)
        self.no_finger_ticks.copy_(torch.where(bare, self.no_finger_ticks + 1,
                                               torch.where(running, torch.zeros_like(self.no_finger_ticks),
                                                           self.no_finger_ticks)))
        late = running & ~self.s2_reached & (self.ticks >= self.acquire_ticks)
        lost = running & self.s2_reached & (self.process_clock() >= self.loss_ticks)
        newly = ~self.contact_lost & (late | lost)
        self.two_finger_failure_kind.copy_(torch.where(
            newly, torch.where(late, torch.full_like(self.two_finger_failure_kind, S2_NOT_REACHED),
                               torch.full_like(self.two_finger_failure_kind, S2_LOST)), self.two_finger_failure_kind))
        self.two_finger_failure_tick.copy_(torch.where(newly, self.ticks, self.two_finger_failure_tick))
        self.contact_lost |= newly

    def sample_potential(self, height: torch.Tensor, closure: torch.Tensor, activation: torch.Tensor,
                         running: torch.Tensor, finger_contacts: torch.Tensor) -> None:
        """The potential's terms at a control step's end (mdp/contact_place.placement_potential_terms): running episodes
        add p, its height term, phi_FC and omega, count the step and its height region (more than PLACE_REGION_BAND_M
        below the rest plane, within it, at or above the plane) and the first step at or above it. The transfer
        diagnostics (every arm; gpt-6-astra round 16: fingers clearing the plane, then contacts above it): the part-mean
        psi, the fingers whose lowest point is at or above the plane and those of them among the qualified fingers
        ``finger_contacts`` (N, 5) - their sums over the steps and their episode maxima."""
        running = running.to(torch.bool)
        terms = torch.stack((height + activation * closure, height, closure, activation), dim=-1).to(self.dtype)
        self.potential_sums += torch.where(running[:, None], terms, torch.zeros_like(terms))
        self.potential_steps += running.long()
        clearance = self.rest_clearance_m
        valid = torch.isfinite(clearance)
        above = valid & (clearance >= 0.0)
        band = valid & (clearance < 0.0) & (clearance >= -PLACE_REGION_BAND_M)
        self.region_steps += (torch.stack((~(above | band), band, above), dim=-1) & running[:, None]).long()
        first = running & above & (self.first_above_step < 0)
        self.first_above_step.copy_(torch.where(first, self.potential_steps, self.first_above_step))
        clear = self.part_clearance_m[:, :len(PLACE_FINGERS)] >= 0.0
        counts = torch.stack((clear.sum(dim=-1), (clear & finger_contacts.to(torch.bool)).sum(dim=-1)), dim=-1)
        counts = torch.where(running[:, None], counts, torch.zeros_like(counts))
        self.clear_sums += counts
        self.clear_max.copy_(torch.maximum(self.clear_max, counts))
        self.part_potential_sum += torch.where(running, part_mean_potential(self.part_clearance_m).to(self.dtype),
                                               torch.zeros_like(self.part_potential_sum))

    def sample_closure(self, result: dict[str, torch.Tensor], left_out: torch.Tensor,
                       unknown_points: torch.Tensor) -> None:
        """This tick's force-closure certificate (mdp/force_closure.closure_certificate's result: q_fc, d, guidance),
        the corners its budget left out and the finger points on unknown surfaces; non-finite values never enter."""
        margin = result["q_fc"].to(self.dtype)
        self.closure_margin.copy_(torch.where(torch.isnan(margin), torch.full_like(margin, -math.inf), margin))
        self.closure_residuals.copy_(torch.nan_to_num(result["d"].to(self.dtype), nan=1.0, posinf=1.0, neginf=1.0))
        self.closure_guidance.copy_(torch.nan_to_num(result["guidance"].to(self.dtype), nan=0.0, posinf=0.0,
                                                     neginf=0.0))
        self.closure_left_out.copy_(left_out.to(torch.long))
        self.closure_unknown_points.copy_(unknown_points.to(torch.long))

    def real_closure_guidance(self) -> torch.Tensor:
        """The real contacts' closure guidance (E,): the certificate's mean score g of the axis residuals."""
        return self.closure_guidance

    def sample_prospective(self, result: dict[str, torch.Tensor]) -> None:
        """This control step's end's prospective guidance (mdp/prospective_closure.ProspectiveClosure.guidance:
        guidance, virtual, scored, residuals); non-finite values read the real guidance (``real_closure_guidance``)."""
        guidance = torch.nan_to_num(result["guidance"].to(self.dtype), nan=-1.0, posinf=-1.0, neginf=-1.0)
        self.closure_guidance_prospective.copy_(torch.where(guidance >= 0.0, guidance.clamp(max=1.0),
                                                            self.real_closure_guidance()))
        self.prospective_virtual.copy_(result["virtual"].to(torch.long))
        self.prospective_scored.copy_(result["scored"].to(torch.bool))
        self.prospective_residuals.copy_(torch.nan_to_num(result["residuals"].to(self.dtype), nan=1.0, posinf=1.0,
                                                          neginf=1.0))

    def sample_stop_support(self, *, projected: torch.Tensor, applied: torch.Tensor, joint_pos: torch.Tensor,
                            limits: torch.Tensor, effort: torch.Tensor, running: torch.Tensor) -> None:
        """This tick's stop support of the hand joints (PLACE_STOP_TOLERANCE_RAD's comment): ``projected`` the signed
        DOF projected joint forces, ``applied`` the explicit actuator's applied efforts, ``joint_pos`` (N, J),
        ``limits`` (N, J, 2) the articulation (mechanical) ranges and ``effort`` (N, J) the effort limits. Updates the
        tick's largest support and its joint, its largest motor opposition, "stop_free" (every joint's support at most
        ``stop_support_limit`` and every input finite; True with the rule off) and, for running episodes, the costs'
        sums of sum_j (sqrt(1 + x_j^2) - 1), x_j the support / the opposition beyond the limit, and the episode's
        largest support."""
        dtype = self.dtype
        q, bounds, scale = joint_pos.to(dtype), limits.to(dtype), effort.to(dtype)
        projected, applied = projected.to(dtype), applied.to(dtype)
        valid = (torch.isfinite(projected) & torch.isfinite(applied) & torch.isfinite(q)
                 & torch.isfinite(bounds).all(dim=-1) & torch.isfinite(scale) & (scale > 0.0)).all(dim=-1)
        side = torch.where(q - bounds[..., 0] <= PLACE_STOP_TOLERANCE_RAD, 1.0,
                           torch.where(bounds[..., 1] - q <= PLACE_STOP_TOLERANCE_RAD, -1.0, 0.0)).to(dtype)
        load = torch.nan_to_num(projected / scale, nan=0.0, posinf=0.0, neginf=0.0)
        effort_share = torch.nan_to_num(applied / scale, nan=0.0, posinf=0.0, neginf=0.0)
        reaction = (side * (load - effort_share)).clamp_min(0.0)
        support = torch.minimum(reaction, (side * load).clamp_min(0.0))
        opposition = torch.minimum(reaction, (-side * effort_share).clamp_min(0.0))
        largest, joint = support.max(dim=-1)
        self.stop_support_max.copy_(largest)
        self.stop_support_joint.copy_(joint)
        self.stop_opposition_max.copy_(opposition.amax(dim=-1))
        running = running.to(torch.bool)
        self.episode_stop_support_max.copy_(torch.where(running, torch.maximum(self.episode_stop_support_max, largest),
                                                        self.episode_stop_support_max))
        limit = self.stop_support_limit
        if limit is None:
            self.stop_free.fill_(True)
            return
        self.stop_free.copy_(valid & (largest <= limit))
        for value, total, ticks in ((support, self.stop_cost_sum, self.stop_cost_ticks),
                                    (opposition, self.stop_opposition_cost_sum, self.stop_opposition_cost_ticks)):
            excess = (value - limit).clamp_min(0.0)
            cost = (torch.sqrt(1.0 + excess.square()) - 1.0).sum(dim=-1)
            total += torch.where(running, cost, torch.zeros_like(cost))
            ticks += running.long()

    def sample_range_legality(self, *, excess: torch.Tensor, support: torch.Tensor, effort: torch.Tensor,
                              running: torch.Tensor) -> None:
        """This tick's range legality of the hand joints (PLACE_RANGE_TOLERANCE_RAD's comment): ``excess`` (N, J) each
        joint's distance beyond its command range [rad] (zero inside it), ``support`` (N, J) the summed absolute object
        moments about its axis [Nm] and ``effort`` (N, J) its effort limit [Nm], J = PLACE_RANGE_CONTEXT_DIM. A joint is
        legal within the tolerance or with support / effort at least the support floor; "range_legal" needs every joint
        legal and every input finite (always True with the rule off). Keeps the unsupported excess for the context and
        counts the running episodes' failing ticks."""
        if self.range_tolerance_rad is None:
            self.range_legal.fill_(True)
            return
        if excess.shape[-1] != RANGE_CONTEXT_DIM or support.shape != excess.shape or effort.shape != excess.shape:
            raise ValueError(f"The range-legality rule reads (N, {RANGE_CONTEXT_DIM}) excess, support and effort.")
        dtype = self.dtype
        excess, support, effort = excess.to(dtype), support.to(dtype), effort.to(dtype)
        valid = (torch.isfinite(excess) & torch.isfinite(support) & torch.isfinite(effort) & (effort > 0.0)).all(dim=-1)
        supported = support >= self.range_support_floor * effort
        unsupported = torch.where(supported, torch.zeros_like(excess), excess.clamp_min(0.0))
        unsupported = torch.nan_to_num(unsupported, nan=0.0, posinf=0.0, neginf=0.0)
        legal = valid & (unsupported <= self.range_tolerance_rad).all(dim=-1)
        self.range_legal.copy_(legal)
        self.range_unsupported_excess.copy_(unsupported)
        self.range_violation_ticks += (running.to(torch.bool) & ~legal).long()

    def range_context(self) -> torch.Tensor:
        """The range-legality columns (mdp/contact_place.PLACE_RANGE_CONTEXT_DIM), (N, 22): the latest tick's unsupported
        excess e of each joint as e / (e + PLACE_RANGE_COLUMN_SCALE_RAD)."""
        excess = self.range_unsupported_excess
        return excess / (excess + PLACE_RANGE_COLUMN_SCALE_RAD)

    def take_stop_cost(self) -> torch.Tensor:
        """The stop-support cost's mean per tick (N,) since the last take (zero without ticks); clears the sums."""
        mean = self.stop_cost_sum / self.stop_cost_ticks.clamp_min(1).to(self.dtype)
        self.stop_cost_sum.zero_()
        self.stop_cost_ticks.zero_()
        return mean

    def take_opposition_cost(self) -> torch.Tensor:
        """The motor-opposition cost's mean per tick (N,) since the last take (zero without ticks); clears the sums."""
        mean = self.stop_opposition_cost_sum / self.stop_opposition_cost_ticks.clamp_min(1).to(self.dtype)
        self.stop_opposition_cost_sum.zero_()
        self.stop_opposition_cost_ticks.zero_()
        return mean

    def update_conditions(self, *, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor,
                          up_axis_object: torch.Tensor, rest_height_m: torch.Tensor, possession: torch.Tensor,
                          running: torch.Tensor) -> torch.Tensor:
        """The certificate's conditions at this tick (after ``sample_fingers``, ``sample_closure`` and, with the
        stop-support rule, ``sample_stop_support``, with the range-legality rule ``sample_range_legality``); returns the
        candidate running & S2 & q_FC >= PLACE_CLOSURE_MIN & h_rest >= 0 & stop_free & range_legal."""
        heights = self.rest_clearance_model.heights(body_pose_w[:, self.body_ids], object_pose_w, up_axis_object,
                                                    rest_height_m)
        self.rest_clearance_m.copy_(heights.amin(dim=-1))
        self.part_clearance_m.copy_(torch.where(self.part_masks[None], heights[:, None, :],
                                                torch.full_like(heights[:, None, :], math.inf)).amin(dim=-1))
        possession = possession.to(torch.bool)
        closed = self.closure_margin >= CLOSURE_MARGIN_FLOOR
        conditions = torch.stack((possession, closed, self.rest_clearance_m >= 0.0, self.stop_free, self.range_legal),
                                 dim=-1)
        self.conditions.copy_(conditions)
        candidate = running & conditions.all(dim=-1)
        # Force-closure diagnostics of running episodes.
        self.closure_ticks += (running & closed).long()
        first = running & closed & (self.first_closure_tick < 0)
        self.first_closure_tick.copy_(torch.where(first, self.ticks, self.first_closure_tick))
        self.s2_open_ticks += (running & possession & ~(self.closure_margin > 0.0)).long()
        self.max_closure_margin.copy_(torch.where(running, torch.maximum(self.max_closure_margin, self.closure_margin),
                                                  self.max_closure_margin))
        self.max_closure_left_out.copy_(torch.maximum(self.max_closure_left_out, self.closure_left_out))
        self.max_closure_unknown_points.copy_(torch.maximum(self.max_closure_unknown_points,
                                                            self.closure_unknown_points))
        # Diagnostics of running episodes.
        self.start_rest_clearance_m.copy_(torch.where(self._start_pending, self.rest_clearance_m,
                                                      self.start_rest_clearance_m))
        self._start_pending.zero_()
        self.max_rest_clearance_m.copy_(torch.where(running, torch.maximum(self.max_rest_clearance_m,
                                                                           self.rest_clearance_m),
                                                    self.max_rest_clearance_m))
        failing = ~conditions
        near = running & (failing.sum(dim=-1) == 1)
        self.near_ticks += near.long()
        self.condition_failure_ticks += (near.unsqueeze(-1) & failing).long()
        return candidate

    # ----------------------------------------------------------------------------------------------- success endpoint
    def end_grasp(self, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor,
                  slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The live grasp's pads (N, 5, 3) and palmar normal (N, 3) in the object frame and C against the episode
        target's reference."""
        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        pads_pose = body_pose_w[:, self.pad_body_ids].to(self.dtype)
        n = pads_pose.shape[0]
        pads_w = quat_apply(pads_pose[..., 3:7].reshape(-1, 4), self.pad_local.repeat(n, 1)).view(n, 5, 3) \
            + pads_pose[..., :3]
        object_pose = object_pose_w.to(self.dtype)
        pads_object = quat_apply_inverse(object_pose[:, None, 3:7].expand(n, 5, 4).reshape(-1, 4),
                                         (pads_w - object_pose[:, None, :3]).reshape(-1, 3)).view(n, 5, 3)
        palm = body_pose_w[:, self.palm_body_id].to(self.dtype)
        axis = torch.zeros(n, 3, dtype=self.dtype, device=self.device)
        axis[:, 0] = 1.0
        normal_object = quat_apply_inverse(object_pose[:, 3:7], quat_apply(palm[:, 3:7], axis))
        cost = grasp_distance_cost(pads_object, self.reference_pads[slots], normal_object,
                                   self.reference_normals[slots])
        return pads_object, normal_object, cost

    def score_success(self, success: torch.Tensor, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor,
                      slots: torch.Tensor, joint_load: torch.Tensor, normal_force_n: torch.Tensor) -> torch.Tensor:
        """kappa of the environments whose episode succeeds at this step's end (zero elsewhere); records C, the end
        grasp's features, its q_FC, the hand joints' largest load relative to their effort limits ``joint_load`` (N,)
        and the hand's accepted normal force ``normal_force_n`` (N,) for the logs and the endpoint record."""
        pads, normal, cost = self.end_grasp(body_pose_w, object_pose_w, slots)
        kappa = torch.where(success, grasp_closeness(cost), torch.zeros_like(cost))
        self.kappa.copy_(torch.where(success, kappa, self.kappa))
        self.grasp_cost.copy_(torch.where(success, cost, self.grasp_cost))
        self.success_closure_margin.copy_(torch.where(success, self.closure_margin, self.success_closure_margin))
        self.success_joint_load.copy_(torch.where(success, joint_load.to(self.dtype), self.success_joint_load))
        self.success_normal_force_n.copy_(torch.where(success, normal_force_n.to(self.dtype),
                                                      self.success_normal_force_n))
        self.end_pads_object.copy_(torch.where(success[:, None, None], pads, self.end_pads_object))
        self.end_palm_normal_object.copy_(torch.where(success[:, None], normal, self.end_palm_normal_object))
        return kappa

    def record_endpoints(self, success: torch.Tensor, slots: torch.Tensor, state: dict[str, torch.Tensor]) -> None:
        """Keep, per target slot, the successful endpoint with the best kappa since the last take (``state``: per
        environment tensors of the endpoint, e.g. poses, joints, commands). Vectorized, without host syncs: per slot
        this step's best success (the lowest environment index among ties) replaces the record when its kappa is
        higher."""
        count, n = len(self.target_ids), success.shape[0]
        if not self._best_state:
            self._best_state = {name: torch.zeros((count, *value.shape[1:]), dtype=value.dtype, device=self.device)
                                for name, value in state.items()}
        slots = slots.to(device=self.device, dtype=torch.long)
        self.ever_succeeded |= torch.zeros(count, dtype=torch.long, device=self.device).scatter_reduce(
            0, slots, success.long(), reduce="amax").bool()
        kappa = torch.where(success, self.kappa, torch.full_like(self.kappa, -math.inf))
        step_best = torch.full((count,), -math.inf, dtype=self.dtype, device=self.device).scatter_reduce(
            0, slots, kappa, reduce="amax")
        index = torch.arange(n, device=self.device)
        candidate = torch.where(success & (kappa == step_best[slots]), index, torch.full_like(index, n))
        winner = torch.full((count,), n, dtype=torch.long, device=self.device).scatter_reduce(
            0, slots, candidate, reduce="amin")
        better = (winner < n) & (step_best > self._best_kappa)
        source = winner.clamp(max=n - 1)
        self._best_kappa.copy_(torch.where(better, step_best, self._best_kappa))
        for name, value in state.items():
            record = self._best_state[name]
            mask = better.view(-1, *([1] * (record.ndim - 1)))
            record.copy_(torch.where(mask, value[source].to(record.dtype), record))

    def take_discoveries(self) -> dict | None:
        """The best endpoints since the last take (slots with none are left out) and every target's ever-success flag;
        clears the record. None when nothing succeeded since the last take."""
        found = self._best_kappa >= 0.0
        if not bool(found.any()):
            return None
        slots = torch.nonzero(found, as_tuple=False).flatten()
        payload = {"target_ids": self.target_ids[slots].cpu(), "kappa": self._best_kappa[slots].cpu(),
                   "ever_succeeded": dict(zip(self.target_ids.tolist(), self.ever_succeeded.tolist()))}
        payload.update({name: value[slots].cpu() for name, value in self._best_state.items()})
        self._best_kappa.fill_(-1.0)
        return payload

    # ----------------------------------------------------------------------------------------------- context
    def context(self, *, remaining: torch.Tensor, window: torch.Tensor, hold_record: torch.Tensor,
                baseline: torch.Tensor, object_sustained_ticks: torch.Tensor) -> torch.Tensor:
        """The shared actor/critic context (mdp/contact_place.PLACE_CONTEXT_COLUMNS), (N, 30): the last 14 columns are
        the latest tick's force closure - the 12 axis residuals clipped to [0, 1], q_FC / PLACE_CLOSURE_MIN clipped to
        [-1, 2] (uncertified -1) and whether it reaches the floor. The "s2_loss_ticks" column is the process rule's
        binding share of its tolerance (``process_fraction``: the S2 gap, under "one_finger" the ticks without any
        finger) - the clock that decides the failure."""
        dtype = self.dtype
        acquire_left = ((1.0 - self.ticks.to(dtype) / self.acquire_ticks).clamp(0.0, 1.0)
                        * (~self.s2_reached).to(dtype))
        columns = torch.cat((
            force_ratio(self.finger_forces_n, PLACE_FINGER_FORCE_SCALE_N),
            force_ratio(self.palm_object_force_n, PLACE_FINGER_FORCE_SCALE_N).unsqueeze(-1),
            softsign(self.rest_clearance_m, PLACE_LENGTH_SCALE_M).unsqueeze(-1),
            self.s2_reached.to(dtype).unsqueeze(-1),
            self.process_fraction().to(dtype).unsqueeze(-1),
            acquire_left.unsqueeze(-1),
            torch.stack((remaining.to(dtype), window.to(dtype), hold_record.to(dtype), baseline.to(dtype)), dim=-1),
            force_ratio(self.hand_object_body_max_n, PLACE_BODY_FORCE_SCALE_N).unsqueeze(-1),
            (object_sustained_ticks.to(dtype) / PLACE_SUSTAINED_TICKS_SCALE).clamp(max=1.0).unsqueeze(-1),
            torch.nan_to_num(self.closure_residuals, nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0),
            closure_margin_encoding(self.closure_margin).to(dtype).unsqueeze(-1),
            (self.closure_margin >= CLOSURE_MARGIN_FLOOR).to(dtype).unsqueeze(-1),
        ), dim=-1)
        if columns.shape[-1] != SEARCH_CONTEXT_DIM:
            raise RuntimeError(f"The place context must have {SEARCH_CONTEXT_DIM} columns, got {columns.shape[-1]}.")
        return torch.nan_to_num(columns, nan=0.0, posinf=0.0, neginf=0.0)

    # ----------------------------------------------------------------------------------------------- reset
    def reset(self, ids) -> None:
        for value in (self.finger_forces_n, self.palm_object_force_n, self.hand_object_body_max_n,
                      self.rest_clearance_m, self.part_clearance_m, self.conditions, self.ticks, self.s2_reached, self.s2_loss_ticks,
                      self.no_finger_ticks,
                      self.contact_lost, self.two_finger_failure_kind, self.two_finger_failure_tick,
                      self.short_losses, self.longest_loss_ticks, self.start_rest_clearance_m,
                      self.condition_failure_ticks, self.near_ticks, self.kappa, self.grasp_cost,
                      self.end_pads_object, self.end_palm_normal_object, self.closure_guidance,
                      self.closure_guidance_prospective, self.prospective_virtual, self.prospective_scored,
                      self.closure_left_out, self.closure_unknown_points, self.closure_ticks, self.s2_open_ticks,
                      self.max_closure_left_out, self.max_closure_unknown_points, self.success_closure_margin,
                      self.success_joint_load, self.success_normal_force_n, self.potential_sums, self.potential_steps,
                      self.region_steps, self.clear_sums, self.clear_max, self.part_potential_sum,
                      self.gap_ticks_by_fingers, self.gap_counts, self.near_limit_gaps,
                      self.s2_run_ticks, self.brief_s2_runs, self._run_after_gap, self.stop_support_max,
                      self.stop_support_joint, self.stop_cost_sum, self.stop_cost_ticks, self.episode_stop_support_max,
                      self.stop_opposition_max, self.stop_opposition_cost_sum, self.stop_opposition_cost_ticks,
                      self.range_unsupported_excess, self.range_violation_ticks):
            value[ids] = 0
        self.closure_residuals[ids] = 1.0
        self.prospective_residuals[ids] = 1.0
        self.stop_free[ids] = True
        self.range_legal[ids] = True
        self.first_s2_tick[ids] = -1
        self.first_closure_tick[ids] = -1
        self.first_above_step[ids] = -1
        self._start_pending[ids] = True
        self.max_rest_clearance_m[ids] = -math.inf
        self.closure_margin[ids] = -math.inf
        self.max_closure_margin[ids] = -math.inf


__all__ = [
    "PoseSearchState",
    "PLACE_RANGE_TOLERANCE_RAD",
    "PLACE_STOP_TOLERANCE_RAD",
    "range_legality_contract",
    "stop_support_contract",
    "PLACE_BRIEF_S2_TICKS",
    "PLACE_CONDITIONS",
    "PLACE_GAP_MEDIUM_TICKS",
    "PLACE_GAP_NEAR_LIMIT_SHARE",
    "PLACE_REGION_BAND_M",
    "S2_LOST",
    "S2_NOT_REACHED",
]
