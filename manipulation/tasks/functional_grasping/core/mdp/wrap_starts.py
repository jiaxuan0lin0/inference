from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

"""The near starts of Contact and AdjustOnTable: the hand closing toward the target's own grasp hand.

The palm sits at the target's palm pose in the object frame and the hand joints take a frame of the straight
joint-space path from the open hand (home, all zero) to the target's grasp hand (``hand_q_rad``), at
``INTERPOLATION_LEVELS`` (0 = open, 1 = the grasp hand); only the finger joints differ between frames. Those states
are the starts; the policy then closes and makes the contact. (User 11-10: "直接用grasp手型来在近处插帧", replacing the
one five-finger wrap posture of 10-14 that every target shared: no experiment had produced that rule, the four-cube
reset pools it was modelled on closed toward each target's own grasp hand, and at the palm pose of 147 of the 1000
pilot targets no frame of the shared wrap path is free of the object and the table, while frames toward the target's
hand exist for 964. The names ``wrap start`` / ``WrapStartTable`` stay as the name of this near-start table.)

The object rests in a pose of the settled-pose bank (or the dataset rest pose) at a random yaw and table offset, and
the hand's start relative to the table depends only on the object's resting orientation (yaw and offset turn and move
the whole scene over the flat table). The generator (scripts/functional_grasping/contact/build_wrap_starts.py,
derive_dataset_wrap.py; the check itself in stages/contact_sapg/tools/wrap_check.py) enters every target's every
resting pose and level the way training enters it and keeps the states that pass the check (zero actions for
``CHECK_TIME_S``: no ending, at most ``START_FORCE_LIMIT_N`` between hand and object or table, the object within
``START_SHIFT_LIMIT_M`` of its resting position) in both of its passes. The table lists, per target, the passing
(resting pose, level) pairs; a near start draws one of the target's rows and the object rests in the row's pose, so
a resting pose in which the hand would meet the table is simply never used.

No Isaac dependency: the generator, the reset and the tests share these pieces.
"""


# 0 = the open hand, 1 = the target's grasp hand; 0.95 because the grasp hand itself touches the object (38 % of the
# pilot states above 1 N) while 5 % short of it most targets have a free frame (926 of 1000 against 803).
INTERPOLATION_LEVELS: tuple[float, ...] = tuple(round(0.1 * k, 1) for k in range(10)) + (0.95, 1.0)


CHECK_TIME_S = 0.5


START_FORCE_LIMIT_N = 1.0


START_SHIFT_LIMIT_M = 0.003


# How the generator enters a state it checks (stages/contact_sapg/tools/wrap_check.py). A reset of every environment
# in one physics tick loses PhysX hand / object broadphase pairs, which stay lost while the bodies overlap: at 4096
# environments 31-39 % of the states with the hand inside the object then read 0 N (11-10; the pilot table held
# 10.7 % such rows, all of the training's near-start failures). Every state is therefore entered by an in-step reset
# from the hover start, one CHECK_ENTRY_PERIOD_STEPS-th of the environments per control step, as training enters it.
CHECK_ENTRY = "in_step_reset_from_hover_start"
CHECK_PARK_STEPS = 1
# A second pass in other environments re-enters every passing state and CHECK_RECHECK_ENDED_SHARE of the ended ones:
# a row needs both passes, and the build aborts when ended states pass the other pass above
# CHECK_ENDED_PASS_ALARM_SHARE or passing states end in it above CHECK_PASS_ENDED_ALARM_SHARE (measured 0.1-0.3 % and
# below 1 % with sound contacts, 10.7 % for the lost pairs).
CHECK_PASSES = 2
CHECK_RECHECK_ENDED_SHARE = 0.1
CHECK_ENDED_PASS_ALARM_SHARE = 0.02
CHECK_PASS_ENDED_ALARM_SHARE = 0.05


WRAP_START_KIND = "interpolated_grasp_hand_at_target_pose"


WRAP_START_TABLE_SCHEMA = "wrap_start_table"


WRAP_START_TABLE_VERSION = 3


REST_POSE_INDEX = -1


def interpolated_hand_q(levels, grasp_hand_q) -> np.ndarray:
    """Hand joints (n, joints) of the open -> grasp-hand path: ``levels`` (n,) in [0, 1] times each row's target grasp
    hand ``grasp_hand_q`` (n, joints) or one hand (joints,) for all rows."""
    levels = np.asarray(levels, dtype=np.float64).reshape(-1)
    if not np.all((levels >= 0.0) & (levels <= 1.0)):
        raise ValueError("Interpolation levels must lie in [0, 1].")
    hand = np.asarray(grasp_hand_q, dtype=np.float64)
    if hand.ndim == 1:
        hand = np.broadcast_to(hand, (len(levels), hand.shape[0]))
    if hand.ndim != 2 or hand.shape[0] != len(levels) or not np.isfinite(hand).all():
        raise ValueError("The grasp hand needs one finite joint row per level.")
    return levels[:, None] * hand


def start_passes(ended: bool, object_force_n: float, table_force_n: float, object_shift_m: float) -> bool:
    """The start check: no ending, neither the object nor the table pressed above the limit, the object at rest."""
    return (not bool(ended) and object_force_n <= START_FORCE_LIMIT_N and table_force_n <= START_FORCE_LIMIT_N
            and object_shift_m <= START_SHIFT_LIMIT_M)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def start_parameters() -> dict:
    """The start rule as recorded in the table's metadata."""
    return {"kind": WRAP_START_KIND, "open_hand": "home_zero", "closed_hand": "target_grasp_hand",
            "palm_pose": "target_palm_pose_in_object_frame", "levels": list(INTERPOLATION_LEVELS),
            "check_time_s": CHECK_TIME_S, "start_force_limit_n": START_FORCE_LIMIT_N,
            "start_shift_limit_m": START_SHIFT_LIMIT_M,
            "check_entry": {"kind": CHECK_ENTRY, "park_steps": CHECK_PARK_STEPS, "passes": CHECK_PASSES,
                            "recheck_ended_share": CHECK_RECHECK_ENDED_SHARE,
                            "ended_pass_alarm_share": CHECK_ENDED_PASS_ALARM_SHARE,
                            "pass_ended_alarm_share": CHECK_PASS_ENDED_ALARM_SHARE}}


def write_wrap_start_table(path: str | Path, entries: dict[int, dict], metadata: dict) -> None:
    """Write the contact start table (.npz): per target ``t<id>_bank_index`` (n,) int32 (the resting pose of its object,
    ``REST_POSE_INDEX`` for the dataset rest pose) and ``t<id>_level`` (n,) float32 (the interpolation level) of every
    passing state, and a JSON ``metadata`` string (schema, version, the settled-pose bank's SHA-256, the target IDs,
    the start rule, the generator)."""
    arrays = {}
    for target_id, entry in sorted(entries.items()):
        arrays[f"t{int(target_id)}_bank_index"] = np.asarray(entry["bank_index"], dtype=np.int32).reshape(-1)
        arrays[f"t{int(target_id)}_level"] = np.asarray(entry["level"], dtype=np.float32).reshape(-1)
    payload = {"schema": WRAP_START_TABLE_SCHEMA, "version": WRAP_START_TABLE_VERSION, **metadata,
               "target_ids": sorted(int(target_id) for target_id in entries), "start": start_parameters()}
    with open(path, "wb") as handle:
        np.savez_compressed(handle, metadata=np.array(json.dumps(payload)), **arrays)


def read_wrap_start_table(path: str | Path) -> tuple[dict, dict[int, dict[str, np.ndarray]]]:
    """The table's metadata and, per target, its arrays; checks the schema, the start rule, shapes and values."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if "metadata" not in data:
            raise ValueError(f"{path} is not a contact start table.")
        metadata = json.loads(str(data["metadata"]))
        if (metadata.get("schema") != WRAP_START_TABLE_SCHEMA
                or metadata.get("version") != WRAP_START_TABLE_VERSION
                or metadata.get("start") != start_parameters()):
            raise ValueError(f"{path} is not a version-{WRAP_START_TABLE_VERSION} contact start table of this rule.")
        digest = metadata.get("object_settled_pose_sha256")
        if not (isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)):
            raise ValueError(f"{path}: object_settled_pose_sha256 must be a SHA-256 hex digest.")
        entries = {}
        for target_id in metadata.get("target_ids", []):
            index = np.asarray(data[f"t{target_id}_bank_index"])
            level = np.asarray(data[f"t{target_id}_level"])
            rounded = np.round(level.astype(np.float64), 3)
            pairs = set(zip(index.tolist(), rounded.tolist()))
            if (index.ndim != 1 or level.shape != index.shape or (index < REST_POSE_INDEX).any()
                    or not np.isin(rounded, np.round(np.asarray(INTERPOLATION_LEVELS, dtype=np.float64), 3)).all()
                    or len(pairs) != len(index)):
                raise ValueError(f"{path}: target {target_id}'s contact starts are malformed.")
            entries[int(target_id)] = {"bank_index": index, "level": level}
    return metadata, entries


class WrapStartTable:
    """The contact starts of the selected targets on the device: per (target slot, resting pose) its passing levels,
    drawn uniformly.

    ``slot_object`` (slots,) gives each target slot's object, ``bank_counts`` (objects,) each object's number of bank
    poses, ``grasp_hand_q`` (slots, joints) each target's grasp hand; a target the table does not list, or a resting
    pose without a passing level, looks up row -1 (the hover start). ``hand_q`` (rows, joints) holds each row's
    interpolated hand (its level times its target's grasp hand) and ``bank_index`` (rows,) its resting pose;
    ``sample_rows`` draws among all of a target's rows (settled_wrap.py starts near with one of them in
    WRAP_START_SHARE of the episodes).
    """

    def __init__(self, path, target_ids: Sequence[int], slot_object: Sequence[int], bank_counts: Sequence[int],
                 bank_sha256: str, device, dtype=torch.float32, *, target_set: str, grasp_hand_q) -> None:
        from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_assembled
        read_assembled(path, "derived_input/wrap_start_table", target_set=target_set)
        metadata, entries = read_wrap_start_table(path)
        if metadata["object_settled_pose_sha256"] != bank_sha256:
            raise ValueError(f"{path} was made from the settled-pose bank {metadata['object_settled_pose_sha256']}, "
                             f"the reset uses {bank_sha256}.")
        width = max(int(count) for count in bank_counts) + 1
        first = np.zeros((len(target_ids), width), dtype=np.int64)
        count_of = np.zeros((len(target_ids), width), dtype=np.int64)
        slot_first = np.zeros(len(target_ids), dtype=np.int64)
        slot_count = np.zeros(len(target_ids), dtype=np.int64)
        grasp_hand_q = np.asarray(torch.as_tensor(grasp_hand_q).detach().cpu(), dtype=np.float64)
        if grasp_hand_q.ndim != 2 or len(grasp_hand_q) != len(target_ids) or not np.isfinite(grasp_hand_q).all():
            raise ValueError("The near starts need one finite grasp hand per target slot.")
        levels, indices, hands, offset = [], [], [], 0
        self.pose_share = {}
        for slot, (target_id, k) in enumerate(zip(target_ids, slot_object)):
            entry = entries.get(int(target_id))
            poses = int(bank_counts[k])
            if entry is None:
                self.pose_share[int(target_id)] = (0.0, False)
                continue
            index = entry["bank_index"].astype(np.int64)
            if (index >= poses).any():
                raise ValueError(f"{path}: target {target_id} lists bank poses beyond its object's {poses}.")
            order = np.argsort(index, kind="stable")
            index = index[order]
            cells, starts, counts = np.unique(index + 1, return_index=True, return_counts=True)
            first[slot, cells] = offset + starts
            count_of[slot, cells] = counts
            slot_first[slot], slot_count[slot] = offset, len(index)
            levels.append(entry["level"][order])
            indices.append(index)
            hands.append(np.broadcast_to(grasp_hand_q[slot], (len(index), grasp_hand_q.shape[1])))
            offset += len(index)
            self.pose_share[int(target_id)] = (float((cells >= 1).sum()) / poses, bool((cells == 0).any()))
        self.metadata = metadata
        self.sha256 = file_sha256(path)
        self.first = torch.tensor(first, device=device)
        self.count = torch.tensor(count_of, device=device)
        self.slot_first = torch.tensor(slot_first, device=device)
        self.slot_count = torch.tensor(slot_count, device=device)
        # One padding row after the real rows (level 0, the open hand, pose -1), never drawn - lookup / sample_rows return
        # -1 without a real row - so the resets' gathers at a clamped -1 row (hand_q[rows.clamp_min(0)] under torch.where)
        # stay in range when the selected targets have no rows at all (a playback of such targets, 11-24).
        level = np.concatenate([*levels, np.zeros(1, dtype=np.float32)])
        self.level = torch.tensor(level, dtype=dtype, device=device)
        self.bank_index = torch.tensor(np.concatenate([*indices, np.full(1, -1, dtype=np.int64)]), device=device)
        hand = np.concatenate([*hands, np.zeros((1, grasp_hand_q.shape[1]))])
        self.hand_q = torch.tensor(interpolated_hand_q(level, hand), dtype=dtype, device=device)

    def lookup(self, slots: torch.Tensor, bank_index: torch.Tensor) -> torch.Tensor:
        """Row per environment, one of its pose's passing levels drawn uniformly (-1: none): ``bank_index`` the
        object's bank pose, ``REST_POSE_INDEX`` for the dataset rest pose. No host synchronization."""
        cell = bank_index + 1
        count = self.count[slots, cell]
        draw = (torch.rand(len(slots), device=slots.device, dtype=torch.float64) * count).long()
        row = self.first[slots, cell] + torch.minimum(draw, (count - 1).clamp_min(0))
        return torch.where(count > 0, row, torch.full_like(row, -1))

    def sample_rows(self, slots: torch.Tensor) -> torch.Tensor:
        """Row per environment drawn uniformly among all of its target's rows (-1: the target has none). No host
        synchronization."""
        count = self.slot_count[slots]
        draw = (torch.rand(len(slots), device=slots.device, dtype=torch.float64) * count).long()
        row = self.slot_first[slots] + torch.minimum(draw, (count - 1).clamp_min(0))
        return torch.where(count > 0, row, torch.full_like(row, -1))


def summarize_records(records: Sequence[dict], target_ids: Sequence[int]) -> dict[int, dict]:
    """Per target, from the generator's records (target, bank_index, level, passed, palm_height_mm, ended,
    object_force_n, table_force_n, shift_mm): the share of resting poses with a passing level (bank, rest pose), the
    start share (0.9 x bank + 0.1 x rest pose, the reset's mix), the pass rate per level and why the others failed (the
    target's palm under the table top, an ending, the table pressed, the object pressed, the object moved)."""
    summary = {}
    for target_id in target_ids:
        own = [record for record in records if record["target"] == target_id]
        reasons = {"palm_below_table": 0, "ended": 0, "table_force": 0, "object_force": 0, "object_moved": 0}
        per_level = {}
        poses, passing = set(), set()
        rest_pass = False
        for record in own:
            level = f"{record['level']:.2f}"
            tried, passed = per_level.get(level, (0, 0))
            per_level[level] = (tried + 1, passed + int(record["passed"]))
            if record["bank_index"] >= 0:
                poses.add(record["bank_index"])
            if record["passed"]:
                if record["bank_index"] >= 0:
                    passing.add(record["bank_index"])
                else:
                    rest_pass = True
                continue
            if record["palm_height_mm"] < 0.0:
                reasons["palm_below_table"] += 1
            elif record["ended"]:
                reasons["ended"] += 1
            elif record["table_force_n"] > START_FORCE_LIMIT_N:
                reasons["table_force"] += 1
            elif record["object_force_n"] > START_FORCE_LIMIT_N:
                reasons["object_force"] += 1
            else:
                reasons["object_moved"] += 1
        share = len(passing) / max(1, len(poses))
        summary[int(target_id)] = {
            "bank_poses": len(poses), "bank_pose_share": round(share, 4), "rest_pose": rest_pass,
            "start_share": round(0.9 * share + 0.1 * float(rest_pass), 4),
            "passing_states": sum(int(record["passed"]) for record in own),
            "level_pass_rate": {level: round(passed / tried, 3) for level, (tried, passed) in sorted(per_level.items())},
            "failures": reasons}
    return summary


__all__ = [
    "CHECK_ENDED_PASS_ALARM_SHARE",
    "CHECK_ENTRY",
    "CHECK_PARK_STEPS",
    "CHECK_PASSES",
    "CHECK_PASS_ENDED_ALARM_SHARE",
    "CHECK_RECHECK_ENDED_SHARE",
    "CHECK_TIME_S",
    "INTERPOLATION_LEVELS",
    "REST_POSE_INDEX",
    "START_FORCE_LIMIT_N",
    "START_SHIFT_LIMIT_M",
    "WRAP_START_KIND",
    "WRAP_START_TABLE_SCHEMA",
    "WRAP_START_TABLE_VERSION",
    "WrapStartTable",
    "file_sha256",
    "interpolated_hand_q",
    "read_wrap_start_table",
    "start_parameters",
    "start_passes",
    "summarize_records",
    "write_wrap_start_table",
]
