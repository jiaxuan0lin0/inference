"""The near-start check of the wrap-start generators: every candidate state entered as training enters it.

A lane is one candidate start (target slot, resting pose, interpolation level; core/mdp/wrap_starts.py). The check
holds it under zero actions for ``CHECK_TIME_S`` and records whether the episode ended, the largest hand / object and
hand / table force after each control step and the object's shift at the end.

How a lane is entered matters (11-10): a reset of every environment in one physics tick, hand and object overlapping
before and after, makes the PhysX GPU broadphase drop hand / object pairs, and a dropped pair stays lost while the
bodies overlap. At 4096 environments 31-39 % of the states with the hand inside the object then read 0 N and no
ending; the pilot table built that way held 10.7 % such rows, which training (a few hundred resets per tick, contacts
read) ended at the first step. Here every lane is entered by an in-step reset from the hover start: environment ``e``
parks at the hover start for ``CHECK_PARK_STEPS`` control steps (hand and object apart: the pair is formed anew), then
holds its lane, and the environments' cycles are staggered so that one ``period``-th of them enters a lane per control
step. A second pass in other environments repeats every passing lane and a share of the ended ones; a lane's record
is the worse of its passes, and the build stops when the passes disagree about endings beyond the alarm shares (the
signature of unread contacts).
"""

from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np
import torch

from manipulation.tasks.functional_grasping.core.mdp import wrap_starts as starts


class ContactReadingError(RuntimeError):
    """The two passes of the check disagree about endings beyond the alarm shares."""


# Fewer flips than this never raise the alarm (small test runs).
ALARM_MINIMUM_FLIPS = 5


class LaneSchedule:
    """Each environment's cycle of ``period = park_steps + check_steps + 1`` control steps: ``park_steps`` at the hover
    start, ``check_steps`` holding a lane, one more step in which the lane's episode is timed out.

    Environment ``e`` is at cycle position ``(step + e + shift) % period``, so one ``period``-th of the environments
    enters a lane per control step."""

    def __init__(self, num_envs: int, check_steps: int, park_steps: int = starts.CHECK_PARK_STEPS, shift: int = 0,
                 device="cpu") -> None:
        if min(num_envs, check_steps, park_steps) < 1:
            raise ValueError("The lane schedule needs environments, check steps and park steps.")
        self.park_steps, self.check_steps = int(park_steps), int(check_steps)
        self.period = self.park_steps + self.check_steps + 1
        self.phase = (torch.arange(num_envs, device=device) + int(shift)) % self.period

    def due(self, step: int) -> torch.Tensor:
        """(envs,) the environments whose park or lane ends with control step ``step`` (their episode is timed out)."""
        cycle = (step + self.phase) % self.period
        return (cycle == self.period - 1) | (cycle == self.park_steps - 1)

    def entering(self, step: int, env_ids: torch.Tensor) -> torch.Tensor:
        """(n,) which of the environments reset at the end of control step ``step`` enter a lane (the others park)."""
        return (step + 1 + self.phase[env_ids]) % self.period == self.park_steps


def merge_passes(first: dict, second: dict, second_lanes: np.ndarray) -> tuple[dict, dict]:
    """One record per lane from the two passes and the passes' agreement.

    ``first`` holds every lane's ``ended`` (L,) bool, ``object_force_n``, ``table_force_n``, ``object_shift_m`` (L,);
    ``second`` the same for the lanes ``second_lanes`` (indices into the first pass). A lane's record takes an ending
    of either pass and the larger force and shift; lanes outside the second pass keep their first record."""
    passed_first = lane_passes(first)
    merged = {key: np.array(first[key], copy=True) for key in ("ended", "object_force_n", "table_force_n",
                                                                "object_shift_m")}
    tests = np.ones(len(passed_first), dtype=np.int64)
    passed_second = lane_passes(second)
    merged["ended"][second_lanes] |= second["ended"]
    for key in ("object_force_n", "table_force_n", "object_shift_m"):
        merged[key][second_lanes] = np.maximum(merged[key][second_lanes], second[key])
    tests[second_lanes] += 1
    was_passing, was_ended = passed_first[second_lanes], first["ended"][second_lanes]
    agreement = {
        "lanes": int(len(passed_first)), "first_pass_passing": int(passed_first.sum()),
        "rechecked_passing": int(was_passing.sum()), "rechecked_ended": int(was_ended.sum()),
        # Overlapping states that the other pass read as free: the signature of unread contacts.
        "ended_then_passing": int((was_ended & passed_second).sum()),
        "passing_then_ended": int((was_passing & second["ended"]).sum()),
        "passing_then_failing": int((was_passing & ~passed_second).sum()),
        "passing": int(lane_passes(merged).sum()),
    }
    agreement["ended_then_passing_share"] = agreement["ended_then_passing"] / max(1, agreement["rechecked_ended"])
    agreement["passing_then_ended_share"] = agreement["passing_then_ended"] / max(1, agreement["rechecked_passing"])
    return {**merged, "tests": tests}, agreement


def lane_passes(record: dict) -> np.ndarray:
    """(L,) the start rule (wrap_starts.start_passes) on a pass's arrays."""
    return (~record["ended"] & (record["object_force_n"] <= starts.START_FORCE_LIMIT_N)
            & (record["table_force_n"] <= starts.START_FORCE_LIMIT_N)
            & (record["object_shift_m"] <= starts.START_SHIFT_LIMIT_M))


def raise_on_unread_contacts(agreement: dict) -> None:
    """Stop the build when the passes disagree about endings beyond the alarm shares."""
    for count, share, limit, text in (
            (agreement["ended_then_passing"], agreement["ended_then_passing_share"],
             starts.CHECK_ENDED_PASS_ALARM_SHARE, "ended states pass the other pass"),
            (agreement["passing_then_ended"], agreement["passing_then_ended_share"],
             starts.CHECK_PASS_ENDED_ALARM_SHARE, "passing states end in the other pass")):
        if count >= ALARM_MINIMUM_FLIPS and share > limit:
            raise ContactReadingError(
                f"The near-start check does not read the contacts of every state: {100 * share:.1f} % of the "
                f"rechecked {text} (limit {100 * limit:.0f} %). Agreement: {agreement}")


def second_pass_lanes(first: dict) -> np.ndarray:
    """The lanes of the second pass: every passing lane and every 1 / CHECK_RECHECK_ENDED_SHARE-th ended one."""
    passing = np.flatnonzero(lane_passes(first))
    ended = np.flatnonzero(first["ended"])
    stride = max(1, round(1.0 / starts.CHECK_RECHECK_ENDED_SHARE))
    return np.sort(np.concatenate((passing, ended[::stride])))


class WrapStartCheck:
    """The check on a constructed wrap-check environment (stages/contact_sapg/tools/wrap_check_env_cfg.py, the success
    ending replaced by one that never ends, no wrap-start table): binds the reset's samplers once, then ``run`` checks
    lists of lanes."""

    def __init__(self, env, seed: int) -> None:
        from manipulation.robots import FLOATING_BASE_JOINT_NAMES
        from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
            FINGERTIP_CONTACT_SENSOR_NAMES,
            HARD_HAND_OBJECT_CONTACT_SENSOR_NAMES,
        )
        from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

        self.env, self.seed = env, int(seed)
        self.device, self.num_envs = env.device, env.num_envs
        self.reset_term = reset = env.event_manager.get_term_cfg("reset_scene").func
        if getattr(reset, "_contact_starts", None) is not None:
            raise ValueError("The near-start check runs without a wrap-start table.")
        self.check_steps = max(1, round(starts.CHECK_TIME_S / float(env.step_dt)))
        self._tracker = get_task_state(env)
        self._object = env.scene["object"]
        # Hand bodies (palm, finger links, fingertip pads) with partners [Object, Table].
        self._sensors = [env.scene[name]
                         for name in HARD_HAND_OBJECT_CONTACT_SENSOR_NAMES + FINGERTIP_CONTACT_SENSOR_NAMES]
        self._zero = torch.zeros(self.num_envs, sum(env.action_manager.action_term_dim), device=self.device)
        self._env_object = reset._object_catalog.env_object_index.to(self.device)
        self._slot_object = reset._target_slot_object.to(self.device)
        self._hand_columns = reset._all_joint_ids[len(FLOATING_BASE_JOINT_NAMES):]
        self._final_position = reset._final_palm_position_object
        self._final_quaternion = reset._final_palm_quaternion_object
        self._grasp_hand_q = reset._final_hand_q

        slot_object = self._slot_object.cpu().tolist()
        first_slot = {}
        for slot, k in enumerate(slot_object):
            first_slot.setdefault(k, slot)
        self._env_object_list = self._env_object.cpu().tolist()
        # A parked environment keeps a target of its own object; a lane sets its target, resting pose and level.
        self._slot = torch.tensor([first_slot[k] for k in self._env_object_list], device=self.device)
        self._bank = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._level = torch.zeros(self.num_envs, device=self.device)
        self._lane = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._lane_start = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._schedule: LaneSchedule | None = None
        self._step = 0
        self._queues: dict[int, list[int]] = {}
        self._lane_values: tuple[list[int], list[int], list[float]] = ([], [], [])

        sample_bank, sample_banked = reset._sample_bank_indices, reset._sample_banked
        self._hover_start, self._sample_start = reset._hover_start, reset._sample_start
        self._open_hand_at = reset._open_hand_at
        reset._sample_target_slots = lambda count, env_ids: self._slot[env_ids]
        reset._sample_bank_indices = lambda objects, env_ids: torch.where(
            self._lane[env_ids] >= 0, self._bank[env_ids].clamp_min(0), sample_bank(objects, env_ids))
        reset._sample_banked = lambda env_ids: torch.where(
            self._lane[env_ids] >= 0, self._bank[env_ids] >= 0, sample_banked(env_ids))
        reset._hover_start = self._start
        reset._sample_start = self._enter

    # -- the reset's hooks ------------------------------------------------------------------------------------------

    def _enter(self, env, env_ids, object_root_pose, object_yaw_range_rad):
        """Before the reset samples: the environments whose park just ended take the next lane of their object."""
        ids = env_ids.cpu().tolist()
        entering = ([False] * len(ids) if self._schedule is None
                    else self._schedule.entering(self._step, env_ids).cpu().tolist())
        lanes, slots, banks, levels = [], [], [], []
        lane_slot, lane_bank, lane_level = self._lane_values
        current_slot = self._slot[env_ids].cpu().tolist()
        for position, (e, enters) in enumerate(zip(ids, entering)):
            queue = self._queues.get(self._env_object_list[e]) if enters else None
            if queue:
                lane = queue.pop()
                lanes.append(lane); slots.append(lane_slot[lane]); banks.append(lane_bank[lane])
                levels.append(lane_level[lane])
            else:
                lanes.append(-1); slots.append(current_slot[position]); banks.append(0); levels.append(0.0)
        self._lane[env_ids] = torch.tensor(lanes, dtype=torch.long, device=self.device)
        self._slot[env_ids] = torch.tensor(slots, dtype=torch.long, device=self.device)
        self._bank[env_ids] = torch.tensor(banks, dtype=torch.long, device=self.device)
        self._level[env_ids] = torch.tensor(levels, dtype=self._level.dtype, device=self.device)
        self._lane_start[env_ids] = self._step + 1
        return self._sample_start(env, env_ids, object_root_pose, object_yaw_range_rad)

    def _start(self, env, env_ids, joint_position, object_root_pose, settled_position, object_top_w, slots):
        """A lane's hand: the palm at the target's palm pose in the object frame, the hand at the lane's level of the
        open -> grasp-hand path; a parked environment's hand: the hover start."""
        hover = self._hover_start(env, env_ids, joint_position, object_root_pose, settled_position, object_top_w,
                                  slots)
        start = self._open_hand_at(env_ids, joint_position, object_root_pose, self._final_position[slots],
                                   self._final_quaternion[slots])
        start[:, self._hand_columns] = (self._level[env_ids, None] * self._grasp_hand_q[slots]).to(start.dtype)
        return torch.where((self._lane[env_ids] >= 0)[:, None], start, hover)

    # -- measurements -----------------------------------------------------------------------------------------------

    def _partner_forces(self) -> torch.Tensor:
        """(envs, [object, table]) largest normal force on one hand body at the latest physics tick [N]."""
        forces = torch.stack([torch.linalg.vector_norm(sensor.data.force_matrix_w.torch[:, 0], dim=-1)
                              for sensor in self._sensors], dim=1)
        return forces.amax(dim=1)

    def _run_pass(self, lanes: Sequence[tuple[int, int, float]], shift: int, reverse: bool, label: str) -> dict:
        """Every lane once: ``ended`` (L,) bool, ``ending`` (L,) the ending term, forces and shift (L,)."""
        env, count = self.env, len(lanes)
        slot_object = self._slot_object.cpu().tolist()
        self._lane_values = ([lane[0] for lane in lanes], [lane[1] for lane in lanes], [lane[2] for lane in lanes])
        queues: dict[int, list[int]] = {}
        for index, lane in enumerate(lanes):
            queues.setdefault(slot_object[lane[0]], []).append(index)
        # Popped from the end: the first pass in the lanes' order, the second pass (reverse) backwards, so a lane
        # meets another environment there.
        self._queues = {k: (queue if reverse else queue[::-1]) for k, queue in queues.items()}
        envs_of = np.bincount(np.asarray(self._env_object_list), minlength=max(queues, default=0) + 1)
        if any(envs_of[k] == 0 for k in queues):
            raise ValueError("A lane's object has no environment.")
        schedule = LaneSchedule(self.num_envs, self.check_steps, shift=shift, device=self.device)
        rounds = max((math.ceil(len(queue) / int(envs_of[k])) for k, queue in queues.items()), default=0)
        limit = (rounds + 3) * schedule.period

        ended = torch.zeros(count, dtype=torch.bool, device=self.device)
        tested = torch.zeros(count, dtype=torch.bool, device=self.device)
        force = torch.zeros(count, 2, device=self.device)
        shift_m = torch.zeros(count, device=self.device)
        ending = [""] * count
        terms = env.termination_manager
        self._schedule = None
        self._lane.fill_(-1)
        env.reset(seed=self.seed + shift)       # every environment parks at the hover start
        self._schedule = schedule
        started, step = time.time(), 0
        while int(tested.sum()) < count:
            if step >= limit:
                raise RuntimeError(f"The near-start check left {count - int(tested.sum())} lanes untested after "
                                   f"{step} control steps.")
            self._step = step
            env.episode_length_buf[schedule.due(step)] = int(env.max_episode_length) - 1
            lane, lane_start = self._lane.clone(), self._lane_start.clone()
            _, _, terminated, truncated, _ = env.step(self._zero)
            completed = step - lane_start + 1
            checking = (lane >= 0) & (completed >= 1) & (completed <= self.check_steps)
            over = checking & (terminated | truncated)
            if bool(over.any()):
                ended[lane[over]] = True
                tested[lane[over]] = True
                for name in terms.active_terms:
                    for index in lane[over & terms.get_term(name)].cpu().tolist():
                        ending[index] = ending[index] or name
            alive = checking & ~over
            index = lane[alive]
            force[index] = torch.maximum(force[index], self._partner_forces()[alive].to(force.dtype))
            last = alive & (completed == self.check_steps)
            if bool(last.any()):
                shift_m[lane[last]] = torch.linalg.vector_norm(
                    self._object.data.root_link_pose_w.torch[last, :3] - self._tracker.object_reset_position_w[last],
                    dim=-1).to(shift_m.dtype)
                tested[lane[last]] = True
            step += 1
            if step % (10 * schedule.period) == 0:
                print(f"[STARTS] {label}: {int(tested.sum())} / {count} lanes, {step} control steps, "
                      f"{time.time() - started:.0f} s", flush=True)
        self._schedule = None
        force = force.double().cpu().numpy()
        return {"ended": ended.cpu().numpy(), "ending": np.asarray(ending, dtype=object),
                "object_force_n": force[:, 0], "table_force_n": force[:, 1],
                "object_shift_m": shift_m.double().cpu().numpy(), "control_steps": step}

    def run(self, lanes: Sequence[tuple[int, int, float]]) -> tuple[dict, dict]:
        """Both passes over ``lanes`` (target slot, resting pose index or REST_POSE_INDEX, level): the merged
        per-lane arrays (``ended``, ``ending``, ``object_force_n``, ``table_force_n``, ``object_shift_m``,
        ``passed``, ``tests``) and the passes' agreement. Raises ContactReadingError on unread contacts."""
        lanes = list(lanes)
        first = self._run_pass(lanes, shift=0, reverse=False, label="pass 1")
        again = second_pass_lanes(first)
        period = self.check_steps + starts.CHECK_PARK_STEPS + 1
        second = self._run_pass([lanes[i] for i in again.tolist()], shift=period // 2, reverse=True, label="pass 2")
        merged, agreement = merge_passes(first, second, again)
        ending = np.array(first["ending"], copy=True)
        ending[again] = np.where(ending[again] == "", second["ending"], ending[again])
        merged.update(ending=ending, passed=lane_passes(merged))
        agreement.update(control_steps=[int(first["control_steps"]), int(second["control_steps"])],
                         environments=self.num_envs, period_steps=period)
        print(f"[STARTS] agreement of the two passes: {agreement}", flush=True)
        raise_on_unread_contacts(agreement)
        return merged, agreement


def candidate_lanes(reset_term, limit: int | None = None, shard: int = 0, shards: int = 1):
    """Every (target slot, resting pose, level) of the selected targets as lanes, the target palm origin's height
    over the table top per (slot, resting pose) [m], and the (slot, resting pose) pairs skipped because the palm
    origin lies under the table top there (the object spawned as the reset spawns it; yaw and offset do not change
    heights). ``limit``: at most this many bank poses per object (tests); ``shard`` / ``shards``: the resting poses
    with (index + 1) % shards == shard."""
    from isaaclab.utils.math import quat_apply

    catalog, bank = reset_term._object_catalog, reset_term._settled_bank
    device = reset_term._device
    slot_object = reset_term._target_slot_object.cpu().tolist()
    bank_counts = bank.count.cpu().tolist()
    final_position = reset_term._final_palm_position_object
    palm_height, lanes, skipped = {}, [], []
    for slot, k in enumerate(slot_object):
        count = bank_counts[k] if limit is None else min(bank_counts[k], limit)
        indices = [index for index in range(starts.REST_POSE_INDEX, count) if (index + 1) % shards == shard]
        if not indices:
            continue
        index_t = torch.tensor(indices, device=device)
        objects = torch.full_like(index_t, k)
        rest = reset_term._target_rest_quaternion_xyzw[slot].to(bank.quaternion_xyzw.dtype).expand(len(indices), 4)
        orientation = torch.where((index_t >= 0)[:, None], bank.orientation(objects, index_t.clamp_min(0)), rest)
        lowest = catalog.hull_z_range_of(objects, orientation)[0]
        root_height = torch.where(index_t >= 0, -lowest, reset_term._target_rest_height_m[slot].to(lowest.dtype))
        root_height = root_height + catalog.spawn_clearance_m[objects].to(lowest.dtype)
        palm = quat_apply(orientation, final_position[slot].to(orientation.dtype).expand(len(indices), 3))
        for index, height in zip(indices, (root_height + palm[:, 2]).cpu().tolist()):
            palm_height[(slot, index)] = height
            if height < 0.0:
                skipped.append((slot, index))
            else:
                lanes.extend((slot, index, level) for level in starts.INTERPOLATION_LEVELS)
    return lanes, palm_height, skipped


def lane_records(target_ids, lanes, result: dict, palm_height: dict, skipped):
    """The generators' two record lists, one row per (target, resting pose, level): the report rows (``passed``,
    ``palm_height_mm``, ``ended`` the ending's name, forces, ``shift_mm``, ``tests``) and the derivation rows
    (``palm_height_m``, ``ended`` bool, forces, ``object_shift_m``, ``passed``, ``ending``; the resting poses with the
    palm under the table as ``skipped``), and per target the passing (resting pose, level) entries."""
    records, native = [], []
    entries = {int(target_id): {"bank_index": [], "level": []} for target_id in target_ids}
    for slot, index in skipped:
        for level in starts.INTERPOLATION_LEVELS:
            height = palm_height[(slot, index)]
            native.append({"target": int(target_ids[slot]), "bank_index": index, "level": level,
                           "palm_height_m": height, "ended": False, "object_force_n": 0.0, "table_force_n": 0.0,
                           "object_shift_m": 0.0, "skipped": "palm_below_table"})
            records.append({"target": int(target_ids[slot]), "bank_index": index, "level": level, "passed": False,
                            "palm_height_mm": round(1000.0 * height, 1), "ended": "", "object_force_n": 0.0,
                            "table_force_n": 0.0, "shift_mm": 0.0, "tests": 0})
    for position, (slot, index, level) in enumerate(lanes):
        target_id = int(target_ids[slot])
        ended, passed = bool(result["ended"][position]), bool(result["passed"][position])
        object_force, table_force = float(result["object_force_n"][position]), float(result["table_force_n"][position])
        shift = float(result["object_shift_m"][position])
        if passed != starts.start_passes(ended, object_force, table_force, shift):
            raise RuntimeError("A lane's verdict differs from the start rule.")
        native.append({"target": target_id, "bank_index": index, "level": level,
                       "palm_height_m": palm_height[(slot, index)], "ended": ended, "object_force_n": object_force,
                       "table_force_n": table_force, "object_shift_m": shift, "passed": passed,
                       "ending": str(result["ending"][position])})
        records.append({"target": target_id, "bank_index": index, "level": level, "passed": passed,
                        "palm_height_mm": round(1000.0 * palm_height[(slot, index)], 1),
                        "ended": str(result["ending"][position]) or ("ended" if ended else ""),
                        "object_force_n": round(object_force, 3), "table_force_n": round(table_force, 3),
                        "shift_mm": round(1000.0 * shift, 2), "tests": int(result["tests"][position])})
        if passed:
            entries[target_id]["bank_index"].append(index)
            entries[target_id]["level"].append(level)
    return records, native, entries


__all__ = [
    "ALARM_MINIMUM_FLIPS",
    "ContactReadingError",
    "LaneSchedule",
    "WrapStartCheck",
    "candidate_lanes",
    "lane_passes",
    "lane_records",
    "merge_passes",
    "raise_on_unread_contacts",
    "second_pass_lanes",
]
