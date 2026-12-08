"""Calibrated reference grasps around fixed objects, with explicit tool starts."""
from __future__ import annotations
from ...core.targets.defaults import DEFAULT_SEARCH_TARGET_SET
import math
from dataclasses import dataclass
from pathlib import Path
import torch
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_mul
from manipulation.robots import FLOATING_BASE_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.mdp.reset import OBJECT_YAW_RANGE_RAD, ResetScene, ResetStart
from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set, normalize_labels
from .search import OBJECT_HOVER_HEIGHT_M

START_TABLE_SCHEMA = "search_start_table"
START_TABLE_VERSION = 2
def load_start_table(path: str | Path, targets, *, target_set: str, device, dtype=torch.float32) -> dict:
    """The place search's start table (place_start_table_path, user 10-14; mdp/contact_place.py) for the manifest
    ``targets`` in that order: ``hand_command`` (T, 22) - the calibrated joint-target command that puts two fingers on
    the fixed object from the exact reference grasp - and the file's ``sha256``. Every target needs exactly one entry,
    recorded for its exact reference grasp (palm pose and joints within 1e-6 of the manifest)."""
    import hashlib
    import json

    from manipulation.robots import SHARPA_JOINT_NAMES

    path = Path(path).expanduser().resolve()
    from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_assembled
    read_assembled(path, "derived_input/search_start_table", target_set=target_set)
    raw = path.read_bytes()
    table = json.loads(raw)
    if (not isinstance(table, dict) or table.get("schema") != START_TABLE_SCHEMA
            or table.get("version") != START_TABLE_VERSION or not isinstance(table.get("starts"), list)):
        raise ValueError(f"{path} is not a version-{START_TABLE_VERSION} place start table.")
    entries = {}
    for entry in table["starts"]:
        target = entry.get("target_id") if isinstance(entry, dict) else None
        if isinstance(target, bool) or not isinstance(target, int) or target in entries:
            raise ValueError(f"{path}: every start needs a distinct integer target_id.")
        entries[target] = entry
    commands = []
    for target in targets:
        entry = entries.get(int(target.target_id))
        if entry is None:
            raise ValueError(f"{path} has no start for target {target.target_id}.")
        reference = [entry.get(name) for name in ("palm_position_object_m", "palm_quaternion_object_xyzw",
                                                   "hand_q_rad")]
        expected = (target.palm_position_object_m, target.palm_quaternion_object_xyzw, target.hand_q_rad)
        if any(not isinstance(value, list) or len(value) != len(want)
               or max(abs(float(a) - float(b)) for a, b in zip(value, want)) > 1.0e-6
               for value, want in zip(reference, expected)):
            raise ValueError(f"{path}: target {target.target_id}'s start was not made for its manifest reference grasp.")
        command = entry.get("hand_command_rad")
        if (not isinstance(command, list) or len(command) != len(SHARPA_JOINT_NAMES)
                or not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                           for value in command)):
            raise ValueError(f"{path}: target {target.target_id} needs 22 finite command joints.")
        commands.append(command)
    return {"hand_command": torch.tensor(commands, dtype=dtype, device=device),
            "sha256": hashlib.sha256(raw).hexdigest()}
@dataclass
class PoseSearchResetStart(ResetStart):
    given: dict | None = None

class PoseSearchReset(ResetScene):
    def _init_stage(self, cfg, env, targets, dtype) -> None:
        self._start_source = None
        self._start_table_path = cfg.params.get("start_table_path")
        self._start_table = None
        if self._start_table_path is not None:
            self._start_table = load_start_table(self._start_table_path, targets, target_set=self._target_set.digest,
                                                device=env.device, dtype=dtype)
        if self._start_table is None or self._object_catalog is None:
            raise ValueError("Pose search needs a calibrated start table and dataset-object catalog.")

    def __call__(self, env, env_ids, object_yaw_range_rad: tuple[float, float], target_set_path: str,
                 selected_target_ids: tuple[int, ...], update_statistics: bool = True,
                 object_xy_offset_m: float = 0.0, hand_xy_offset_m: float = 0.0,
                 hand_height_range_m: tuple[float, float] = (0.0, 0.0), hand_tilt_limit_rad: float = 0.0,
                 failure_weighted_target_sampling: bool = False, start_table_path: str | None = None) -> None:
        requested = (update_statistics, failure_weighted_target_sampling,
            Path(target_set_path).expanduser().resolve(), normalize_labels(selected_target_ids),
            self._validate_ranges(dict(object_xy_offset_m=object_xy_offset_m, hand_xy_offset_m=hand_xy_offset_m,
                hand_height_range_m=hand_height_range_m, hand_tilt_limit_rad=hand_tilt_limit_rad)), start_table_path)
        constructed = (self._update_statistics, self._failure_weighted_target_sampling,
            self._target_set_path, self._selected_target_ids, self._random_start, self._start_table_path)
        self._check_unchanged(requested, constructed)
        self._apply_reset(env, env_ids, object_yaw_range_rad)

    def _sample_start(self, env, env_ids, object_root_pose, object_yaw_range_rad) -> PoseSearchResetStart:
        given = None if self._start_source is None else self._start_source(env_ids)
        if given is None:
            offset = self._random_start["object_xy_offset_m"]
            object_root_pose[:, :2] += torch.empty(
                len(env_ids), 2, device=env.device, dtype=object_root_pose.dtype).uniform_(-offset, offset)
            yaw = torch.empty(len(env_ids), device=env.device, dtype=object_root_pose.dtype).uniform_(
                *object_yaw_range_rad)
        else:
            object_root_pose[:, :2] += given["object_xy_m"].to(object_root_pose.dtype)
            yaw = given["object_yaw_rad"].to(object_root_pose.dtype)
        slots = (self._sample_target_slots(len(env_ids), env_ids) if given is None
                 else given["slots"].to(device=self._device, dtype=torch.long))
        torch._assert_async((self._target_slot_object[slots] == self._object_catalog.env_object_index[env_ids]).all())
        settled_position = object_root_pose[:, :3].clone()
        table_w = env.scene.env_origins[env_ids, 2] + self._table_surface_height_m
        yaw_quaternion = torch.zeros_like(object_root_pose[:, 3:7])
        yaw_quaternion[:, 2] = torch.sin(0.5 * yaw)
        yaw_quaternion[:, 3] = torch.cos(0.5 * yaw)
        object_root_pose[:, 3:7] = quat_mul(yaw_quaternion, self._target_rest_quaternion_xyzw[slots].to(yaw.dtype))
        settled_position[:, 2] = table_w + self._target_rest_height_m[slots].to(yaw.dtype)
        lift = (torch.full_like(yaw, OBJECT_HOVER_HEIGHT_M) if given is None or given.get("object_lift_m") is None
                else given["object_lift_m"].to(yaw.dtype))
        settled_position[:, 2] += lift
        object_root_pose[:, 2] = settled_position[:, 2]
        return PoseSearchResetStart(slots, yaw, settled_position, None, given)

    def _hand_start(self, env, env_ids, default_joint_position, object_root_pose, start):
        slots, given = start.slots, start.given
        own = given is None or given.get("hand_q") is None
        palm_position = self._final_palm_position_object[slots] if own else given["palm_position_object"]
        palm_quaternion = self._final_palm_quaternion_object[slots] if own else given["palm_quaternion_object"]
        joint_position = self._open_hand_at(env_ids, default_joint_position, object_root_pose, palm_position,
                                          palm_quaternion)
        joint_position[:, self._all_joint_ids[len(FLOATING_BASE_JOINT_NAMES):]] = (
            self._final_hand_q[slots] if own else given["hand_q"]).to(joint_position.dtype)
        command = (self._start_table["hand_command"][slots]
                   if given is None or given.get("hand_command") is None else given["hand_command"])
        feedforward = None if given is None else given.get("hand_feedforward")
        env.action_manager.get_term("hand").set_reset_command(
            env_ids, command.to(joint_position.dtype),
            None if feedforward is None else feedforward.to(joint_position.dtype))
        return joint_position

    def set_start_source(self, source) -> None:
        """Replace the place start's drawn target and object pose with given ones (the place tools, e.g.
        scripts/manipulation/place_pool_validate.py); ``None`` restores the drawn start. Only the place start table
        takes given starts.

        ``source(env_ids)`` returns a dict of per-environment tensors: ``slots`` (into the selected targets),
        ``object_yaw_rad`` and ``object_xy_m`` (the offset from the table center, (n, 2)). The hand is the target's
        exact reference grasp unless ``hand_q`` (n, 22) is given - then ``palm_position_object`` (n, 3) and
        ``palm_quaternion_object`` (n, 4, xyzw) place its palm in the frame of the object as this reset spawns it (a
        harvested endpoint's re-validation) - an optional ``hand_command`` (n, 22) replaces the table's preload (the
        calibration lanes, scripts/manipulation/place_start_calibration.py), an optional ``hand_feedforward`` (n, 22)
        sets the held feed-forward torque and an optional ``object_lift_m`` (n,) the fixed object's lowest point above
        the table (0: resting on it in its exact rest pose) instead of PLACE_OBJECT_LIFT_M.
        """
        if source is not None and self._start_table is None:
            raise ValueError("Given starts are place starts: set_start_source needs the place start table "
                             "(place_start_table_path).")
        self._start_source = source

@configclass
class PoseSearchEventsCfg:
    reset_scene = EventTermCfg(func=PoseSearchReset, mode="reset", params={
        "object_yaw_range_rad": OBJECT_YAW_RANGE_RAD, "target_set_path": str(load_target_set(DEFAULT_SEARCH_TARGET_SET).path),
        "selected_target_ids": (0,), "update_statistics": True,
        "failure_weighted_target_sampling": True, "object_xy_offset_m": 0.0, "hand_xy_offset_m": 0.0,
        "hand_height_range_m": (0.0, 0.0), "hand_tilt_limit_rad": 0.0, "start_table_path": None})
