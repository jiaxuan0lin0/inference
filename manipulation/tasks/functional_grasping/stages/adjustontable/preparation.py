"""The contact conditions of the final stage's preparation C0 (N8, 2026-11-11) and their per-episode logs.

C0 (lift.py) adds two conditions to the success latch's conditions, on every physics tick of a final-stage episode
(stage 11, the old 12.0; core/sensing/reference_direction.py has the definitions and their history):

* the direction condition: at least two validated reference fingers loaded and none of them pushing against its
  reference rows (c_f >= 0 for every loaded one); fewer than two validated reference fingers keep the physical-S2
  fallback;
* the same-side rule R, before C only: active when the target's full validated row set is not one-sided at the
  object's current orientation, then the rows of the loaded validated fingers V must not be one-sided.

The identity-only reference possession (core tracker reference_possession_of) stays pure and unchanged for Contact,
for the stages below 11, for practice gates and for the stage-10 next-tick preview. exp/side-lift-20261115: under a
side-realized possession semantics (task_state.POSSESSION_SEMANTICS_VALUES) both possessions count side-realized
reference fingers at the frozen levels it names - the direction condition's veto, health, fallback and R unchanged.

PreparationLog keeps the per-episode accumulators of SPEC section 9's logs (direction and R failures per tick and per
C0 attempt, V at C, R / direction fallbacks, C0 completion delay, the thumb's score and the table force at C, lift-offs
before C, per-bound failures after C; until 11-28 also H and the table force by phase with H's settlements). It is a
plain object (no continuation-pool column) reset at every reset and restore; the tracker reports it per target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

from manipulation.tensor_rows import fill_rows, row_index


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
# C0 / P's bounds are the final bands themselves since 11-25 (the user, with the palm's final band 2 cm / 10 deg: "C0
# uses exactly the final bands - no 1.5 x anywhere in C0 / P"): palm 2 cm / 10 deg, the five distal pads 2 cm / 25 deg.
# From T (11-11, SPEC section 10; Codex round 7) until then 1.5 x the final bands - palm 15 mm / 7.5 deg, pads 30 mm /
# 37.5 deg, every hand joint 15 deg, hand RMS 0.15 rad -, because the stage-10 closings that support the object were
# measured looser (402 / 403: 1.5 x admitted 69 % / 78 % of them, the final bands 10 % / 35 %; r7 E1). The episode
# tolerance tensors stay final: the observations, the normalised costs, the potentials' fixed scales and the recall's
# length.


@dataclass(frozen=True)
class PreparationBounds:
    """The explicit bounds of C0 / P (T): the final bands themselves (11-25) - the palm's (position_m, rotation_rad),
    the pads' own (node_*) and the recorded joint-angle bounds (no condition)."""

    position_m: float
    rotation_rad: float
    node_position_m: float
    node_rotation_rad: float
    hand_rms_rad: float
    hand_joint_rad: tuple[float, ...]

    @classmethod
    def from_final(cls, bounds) -> "PreparationBounds":
        return cls(bounds.final_position_m, bounds.final_rotation_rad, bounds.final_node_position_m,
                   bounds.final_node_rotation_rad, bounds.final_hand_rms_rad, tuple(bounds.final_hand_joint_rad))

    def contract(self) -> dict:
        # The hand condition is every distal pad within the pads' bounds (hand_nodes.py; 11-24, until then within the
        # palm's); the joint-angle hand bounds (hand_rms_rad, hand_joint_rad) are no condition.
        return {"scale_of_final": 1.0, "position_m": self.position_m,
                "rotation_rad": self.rotation_rad, "node_position_m": self.node_position_m,
                "node_rotation_rad": self.node_rotation_rad,
                "hand": "every_distal_pad_way_le_node_position_m_and_link_rotation_le_node_rotation_rad",
                "applies": "C0_and_P_at_bands_11_and_12_explicit_bounds_episode_tolerances_unscaled",
                "hold": "canonical_final_pose_hand_direction_object_off_table_1cm_at_the_height_hand_table_no_condition"}


# Post-C per-bound failures (ticks after C on which each grasp condition fails), kept apart by attempt (round-9 review
# P1-3): P attempts (post-C ticks before P, at P's own bounds - the preparation bands, T) and airborne-hold attempts
# (post-P ticks, at the hold's own band, the canonical final bands; the hold itself may already accumulate inside P's
# window), plus the plainly labelled aggregate over every post-C tick at the canonical final bands.
# exp/way-potential-20261122: the hand columns are the worst distal pad's way and angle against the band's pad limits
# (the pad gate; 11-24, until then the palm limits), in place of "hand_joint" / "hand_rms". No "hand_table" column since
# the user's 11-26 decision (the hand side's table contact is no condition of C0, P or the hold).
POST_C_BOUNDS = ("position", "rotation", "node_way", "node_angle", "contact", "object_table")


class PreparationContact(NamedTuple):
    """The final stage's contact conditions of one tick."""

    direction: torch.Tensor          # (N,) direction-qualified possession (fallback included)
    covered: torch.Tensor            # (N,) at least two validated reference fingers (no fallback)
    loaded: torch.Tensor             # (N, 5) V: the loaded validated reference fingers
    same_side_active: torch.Tensor   # (N,) R applies: covered and the full validated row set not one-sided
    same_side_passed: torch.Tensor   # (N,) V's rows not one-sided

    @property
    def same_side_ok(self) -> torch.Tensor:
        return ~self.same_side_active | self.same_side_passed

    @property
    def passed(self) -> torch.Tensor:
        """C0's contact condition: direction and R."""
        return self.direction & self.same_side_ok


def success_possession(prepared_stage: torch.Tensor, contact: PreparationContact, identity: torch.Tensor,
                       certified: torch.Tensor) -> torch.Tensor:
    """The success hold's possession (the lifecycle's success gate): identity-only reference possession below the final
    stage 11 (``prepared_stage``); there the direction condition and, before C (``certified``: C latched on an earlier
    tick), the same-side rule - so the success hold is C0's window before C and the grasp hold (no R) after it."""
    return torch.where(prepared_stage, contact.direction & (contact.same_side_ok | certified), identity)


_TICK_FIELDS = (
    "base_ticks", "direction_fail_ticks", "same_side_fail_ticks", "joint_fail_ticks", "same_side_fallback_ticks",
    "attempts", "attempt_direction_failures", "attempt_same_side_failures", "attempt_joint_failures",
    "first_attempt_time_s", "lift_off_before_c", "direction_fallback",
    *(f"v_{name}_at_c" for name in FINGER_NAMES), "thumb_score_at_c", "thumb_loaded_at_c", "table_force_at_c_n",
    "c_final_window_ticks", "c_final_band",
    "postc_ticks", *(f"postc_fail_{name}_ticks" for name in POST_C_BOUNDS),
    "postc_p_attempt_ticks", *(f"postc_p_fail_{name}_ticks" for name in POST_C_BOUNDS),
    "postc_hold_attempt_ticks", *(f"postc_hold_fail_{name}_ticks" for name in POST_C_BOUNDS))


class PreparationLog:
    def __init__(self, num_envs: int, device) -> None:
        # One (N, fields) table; each accumulator is its column (the fused physics tick, preparation_kernel.py, writes
        # the table in one launch; a reset clears its rows at once).
        self._table = torch.zeros(num_envs, len(_TICK_FIELDS), device=device)
        self.values = {name: self._table[:, column] for column, name in enumerate(_TICK_FIELDS)}
        # Running per-attempt state (an attempt: a run of ticks meeting today's certificate conditions before C).
        self.in_attempt = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.attempt_direction = torch.zeros_like(self.in_attempt)
        self.attempt_same_side = torch.zeros_like(self.in_attempt)
        self.loaded_once = torch.zeros_like(self.in_attempt)
        self.attempted = torch.zeros_like(self.in_attempt)
        # The run of ticks on which C0 would also hold at the canonical final bands (T: C0 qualifies at the preparation
        # bands; a relaxed C is never logged as a final-band one).
        self.final_run = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, ids) -> None:
        # Row writes without a host-to-device copy and stream synchronization each (manipulation/tensor_rows.py).
        ids = row_index(ids)
        fill_rows(self._table, ids, 0.0)
        for flag in (self.in_attempt, self.attempt_direction, self.attempt_same_side, self.loaded_once,
                     self.attempted):
            fill_rows(flag, ids, False)
        fill_rows(self.final_run, ids, 0)

    # The accumulators add where(mask, amount, +0.0) and set where(mask, amount, value) in their own dtype (the default
    # float dtype, as Python amounts convert): a one-count is the mask itself, a Python amount and the +0.0 enter the
    # kernel as scalars - no full or zero tensor per call, the same values bit for bit.
    def _add(self, name: str, mask: torch.Tensor, amount=1.0) -> None:
        value = self.values[name]
        if isinstance(amount, torch.Tensor):
            value += torch.where(mask, amount.to(value.dtype), 0.0)
        elif amount == 1.0 and mask.dtype == torch.bool:
            value.add_(mask)
        else:
            value += torch.where(mask, float(amount), 0.0)

    def _set(self, name: str, mask: torch.Tensor, amount) -> None:
        value = self.values[name]
        if isinstance(amount, torch.Tensor):
            value.copy_(torch.where(mask, amount.to(value.dtype), value))
        else:
            value.masked_fill_(mask, float(amount))

    def record_tick(self, *, stage: torch.Tensor, certified_before: torch.Tensor, verified_before: torch.Tensor,
                    newly_certified: torch.Tensor, base: torch.Tensor, contact: PreparationContact,
                    scores: torch.Tensor, table_force: torch.Tensor, lifted_off_now: torch.Tensor,
                    failures: torch.Tensor, p_failures: torch.Tensor, any_loaded: torch.Tensor, time_s: torch.Tensor,
                    final_c0: torch.Tensor, hold_steps: int) -> None:
        """One physics tick. ``stage``: the final stage and running; ``certified_before`` / ``verified_before``: C / P
        before this tick; ``base``: C0's pose / possession conditions this tick (the preparation bands, identity
        possession); ``failures`` (N, len(POST_C_BOUNDS)) the failing conditions of the
        grasp at the canonical final bands (the plainly labelled aggregate and the hold's own band), ``p_failures`` the
        same at P's own bounds (the preparation bands); ``lifted_off_now``: the held object off the table through the
        carry window this tick (a lift-off before C is legal: logged); ``final_c0``: C0's conditions (with direction and
        R) at the canonical final bands this tick."""
        self.loaded_once |= any_loaded
        self.final_run.copy_(torch.where(final_c0 & stage, self.final_run + 1, torch.zeros_like(self.final_run)))
        self._set("c_final_window_ticks", newly_certified, self.final_run.float())
        self._set("c_final_band", newly_certified, (self.final_run >= hold_steps).float())
        pre = stage & ~certified_before
        base = pre & base
        direction_fail = base & ~contact.direction
        same_side_fail = base & ~contact.same_side_ok
        self._add("base_ticks", base)
        self._add("direction_fail_ticks", direction_fail)
        self._add("same_side_fail_ticks", same_side_fail)
        self._add("joint_fail_ticks", direction_fail & same_side_fail)
        self._add("same_side_fallback_ticks", base & contact.covered & ~contact.same_side_active)
        starting = base & ~self.in_attempt
        self._set("first_attempt_time_s", starting & ~self.attempted, time_s)
        self.attempted |= starting
        self._add("attempts", starting)
        self.attempt_direction &= ~starting
        self.attempt_same_side &= ~starting
        first_direction = direction_fail & ~self.attempt_direction
        first_same_side = same_side_fail & ~self.attempt_same_side
        both_before = self.attempt_direction & self.attempt_same_side
        self.attempt_direction |= direction_fail
        self.attempt_same_side |= same_side_fail
        self._add("attempt_direction_failures", first_direction)
        self._add("attempt_same_side_failures", first_same_side)
        self._add("attempt_joint_failures", self.attempt_direction & self.attempt_same_side & ~both_before)
        self.in_attempt.copy_(base)
        self._set("lift_off_before_c", pre & lifted_off_now, 1.0)
        self._set("direction_fallback", stage & ~contact.covered, 1.0)
        # At C: V, the thumb's direction score (where loaded) and the table force of the boundary tick.
        for finger, name in enumerate(FINGER_NAMES):
            self._set(f"v_{name}_at_c", newly_certified, contact.loaded[:, finger].float())
        self._set("thumb_score_at_c", newly_certified, torch.where(contact.loaded[:, 0], scores[:, 0],
                                                                   torch.zeros_like(scores[:, 0])))
        self._set("thumb_loaded_at_c", newly_certified, contact.loaded[:, 0].float())
        self._set("table_force_at_c_n", newly_certified, table_force)
        # After C, per tick: the aggregate at the canonical final bands; P attempts (before P) at P's own bounds; the
        # airborne-hold attempts (after P) at the hold's own band, the canonical final bands.
        post = stage & certified_before
        p_attempt = post & ~verified_before
        hold_attempt = post & verified_before
        self._add("postc_ticks", post)
        self._add("postc_p_attempt_ticks", p_attempt)
        self._add("postc_hold_attempt_ticks", hold_attempt)
        for column, name in enumerate(POST_C_BOUNDS):
            self._add(f"postc_fail_{name}_ticks", post & failures[:, column])
            self._add(f"postc_p_fail_{name}_ticks", p_attempt & p_failures[:, column])
            self._add(f"postc_hold_fail_{name}_ticks", hold_attempt & failures[:, column])

    def metrics(self, ids, lift) -> dict[str, torch.Tensor]:
        """Per-target episode values (means over a target's ended episodes; divide counts by the matching counts)."""
        values = {name: value[ids] for name, value in self.values.items()}
        result = {f"prep_{name}" if not name.startswith(("table_force", "postc")) else name: value
                  for name, value in values.items()}
        attempted = self.attempted[ids]
        certified = lift.certified[ids]
        start = values["first_attempt_time_s"]
        result["prep_completion_delay_s"] = torch.where(attempted & certified, lift.certificate_time_s[ids] - start,
                                                        torch.zeros_like(start))
        result["prep_unfinished_attempt_s"] = torch.where(attempted & ~certified, lift.time_s[ids] - start,
                                                          torch.zeros_like(start))
        result["prep_attempted_rate"] = attempted.float()
        return result


__all__ = ["FINGER_NAMES", "POST_C_BOUNDS", "PreparationBounds", "PreparationContact",
           "PreparationLog", "success_possession"]
