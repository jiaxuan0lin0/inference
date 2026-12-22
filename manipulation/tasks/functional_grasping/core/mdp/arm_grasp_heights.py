"""The grasp height of the FR3-mounted hand per target and resting orientation (AdjustOnTable's lift command; user 11-20).

The episode's lift command is an absolute height of the arm's end: H_abs = z_grasp + dH, dH ~ U(LIFT_RISE_RANGE_M)
(stages/adjustontable/lift.py; user 11-20: "相对于抓好时候的末端上方1-15cm，比如我这个物体抓好了的时候已经末端高度是10，那我给输入就给
11-25这样"). z_grasp is the height of fr3_link8 above the FR3 base (fr3_link0) when the hand holds the target's reference
grasp - its final palm pose in the object frame - with the object resting on the table in the episode's settled
orientation, raised where that pose is not legal (11-20): z_grasp = max(z_ref, z_legal), z_legal the lowest height of
the reference palm pose moved straight up (world z) at which the parts rigid with the palm - the adapter pieces with the
collar, and link7 - clear the table top (the start generator's exact mount clearance >= 0, on a table without edges so
that it holds at every yaw and position). Only orientations whose reference grasp puts that rigid tool into the table
are raised - the hover-only targets' (their reference grasps are not reachable on the table); every orientation a grasp
or start cell of the arm start table uses keeps z_ref (the generator verified the grasp at those cells on the box table,
some with the rigid tool past a table edge, below the top's level). It is pure geometry: the orientation, the object's rest height, the palm-in-object pose and the rigid
link8 -> palm mount (robots/fr3_sharpa_geometry.mount_transform); the yaw about the world z axis and the position on the
table do not change it, and the episode's table-height draw dh (the base moved by -dh, core/mdp/arm_reset.py) adds dh.

Precomputed offline (user 11-20: precomputed, not FK at the reset) per target over every orientation the start table can
place its object in - the dataset rest pose and every settled pose of its object's bank, the rows of
derive_arm_starts.target_orientations(every_settled_pose=True) - at dh = 0, so the table does not depend on which cells
or orientations the arm start table keeps: a reset looks it up by its drawn cell's bank index
(``ArmGraspHeightTable.lookup``) and adds dh, for grasp, start and hover cells alike. Generator:
scripts/functional_grasping/adjustontable/derive_arm_grasp_heights.py (CPU, float64, seconds); the assembled table is a
derived input of the target set next to the arm start table (derived/arm_grasp_height_columns.npz and its header).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .arm_starts import ARM_CELL_TABLE_TOP_M, _wxyz_matrix, require_placement

# The table file: the targets' rows contiguous in one uncompressed .npz (write_arm_grasp_height_table), read in place.
ARM_GRASP_HEIGHT_KIND = "derived_input/arm_grasp_height_columns"
ARM_GRASP_HEIGHT_LAYOUT = "per_target_contiguous_rows"
HEIGHT_MEMBERS = frozenset({"metadata", "target_ids", "row_first", "link8_height_m", "raise_m"})
ARM_GRASP_HEIGHT_SCHEMA = "fr3_arm_grasp_height_table"
# v2 (11-20): z_grasp = max(z_ref, z_legal) (table_clearing_raise).
# v3 (12-01, review round 3): the rows a self-stable zero-lift near cell keeps at z_ref only where the running adapter
# clears that cell's centre on the bounded table (a start table shared by adapters was verified for another one).
ARM_GRASP_HEIGHT_VERSION = 3
# Per target its rows: the dataset rest pose (bank index -1) first, then the bank's settled poses in bank order.
ROW_ORDER = "dataset_rest_pose_then_every_settled_pose_of_the_objects_bank"


def _xyzw_matrix(q) -> np.ndarray:
    return _wxyz_matrix(np.roll(np.asarray(q, dtype=np.float64), 1, axis=-1))


def grasp_link8_heights(orientation_xyzw, rest_height_m, palm_position_object_m, palm_quaternion_object_xyzw) -> np.ndarray:
    """fr3_link8's height above fr3_link0 [m] (float64, (k,)) at the target's final palm pose with the object resting on
    the arm cell's table top in each orientation ``orientation_xyzw`` (k, 4) at ``rest_height_m`` (k,) (its origin's
    height above the top), at dh = 0: link8 = palm x mount^-1 (mount_transform: link8 -> C_MC as (R_m, p_m), so
    link8's position is p_palm - R_palm R_m^T p_m)."""
    from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M
    from manipulation.robots.fr3_sharpa_geometry import mount_transform

    object_rotation = _xyzw_matrix(np.asarray(orientation_xyzw, dtype=np.float64).reshape(-1, 4))
    palm_in_object = _xyzw_matrix(palm_quaternion_object_xyzw)
    mount_rotation, mount_translation = mount_transform()
    palm_position = np.asarray(palm_position_object_m, dtype=np.float64)
    palm_z = ARM_CELL_TABLE_TOP_M + np.asarray(rest_height_m, dtype=np.float64) + (object_rotation @ palm_position)[:, 2]
    link8_offset = (object_rotation @ palm_in_object) @ (mount_rotation.T @ mount_translation)
    return palm_z - link8_offset[:, 2] - FR3_BASE_POSITION_M[2]


def table_clearing_raise(orientation_xyzw, rest_height_m, palm_position_object_m, palm_quaternion_object_xyzw,
                         device="cpu") -> np.ndarray:
    """(k,) float64 [m]: how far the reference palm pose of each row (k orientations, with per-row palm-in-object poses
    (k, 3) / (k, 4) xyzw; the object resting on the table at dh = 0) must move straight up (world z) for the parts rigid
    with the palm - the adapter pieces with the collar, and link7 - to clear the table top: the start generator's exact
    mount clearance (FR3PalmKinematics.mount_clearance >= 0, derive_arm_starts) on its table without edges, so the
    value holds for every yaw and position. 0 where the reference already clears. The clearance grows exactly with the
    translation (one batched evaluation per pass); the later passes add the float32 rounding deficit and 1 um while a
    row is still below 0."""
    from manipulation.controllers.fr3_kinematics import FR3PalmKinematics, IKSettings
    from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M
    from .arm_starts import base_position, object_start_pose, palm_target_in_base

    orientation = torch.as_tensor(np.asarray(orientation_xyzw).reshape(-1, 4), dtype=torch.float32, device=device)
    count = orientation.shape[0]
    zeros = torch.zeros(count, dtype=torch.float32, device=device)
    position, quaternion, _ = object_start_pose(
        orientation, torch.as_tensor(np.asarray(rest_height_m), dtype=torch.float32, device=device), zeros, zeros,
        torch.zeros(count, 2, dtype=torch.float32, device=device), torch.full_like(zeros, ARM_CELL_TABLE_TOP_M))
    palm_position, palm_quaternion = palm_target_in_base(
        position, quaternion, torch.as_tensor(np.asarray(palm_position_object_m), dtype=torch.float32, device=device),
        torch.as_tensor(np.asarray(palm_quaternion_object_xyzw), dtype=torch.float32, device=device),
        base_position(device))
    edgeless = FR3PalmKinematics(device, (-1.0e3, 1.0e3), (-1.0e3, 1.0e3),
                                 ARM_CELL_TABLE_TOP_M - FR3_BASE_POSITION_M[2], IKSettings())
    up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device)
    raised = zeros.clone()
    for step in range(4):
        clearance = edgeless.mount_clearance(palm_position + raised[:, None] * up, palm_quaternion)
        raised = raised + torch.relu(-clearance) + (1.0e-6 if step else 0.0) * (clearance < 0.0)
    final = edgeless.mount_clearance(palm_position + raised[:, None] * up, palm_quaternion)
    if not bool((final >= 0.0).all()):
        raise RuntimeError("The raised reference palm poses do not clear the table")
    return raised.double().cpu().numpy()


def generation_parameters() -> dict:
    """The rule as recorded in the table and its header's provenance."""
    from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M
    from manipulation.robots.fr3_sharpa_geometry import HAND_MOUNT, mount_transform

    rotation, translation = mount_transform()
    return {"schema": ARM_GRASP_HEIGHT_SCHEMA, "version": ARM_GRASP_HEIGHT_VERSION, "rows": ROW_ORDER,
            "height": "fr3_link8_above_fr3_link0_at_the_targets_final_palm_pose_object_resting_on_the_table_dh_0",
            "legal": "max_z_ref_z_legal_the_palm_pose_moved_up_until_the_adapter_pieces_collar_and_link7_clear_the_"
                     "table_top_mount_clearance_at_least_0_table_without_edges_rows_of_a_self_stable_zero_lift_near_"
                     "cell_whose_centre_the_running_adapter_clears_on_the_bounded_table_keep_z_ref",
            "table_top_m": ARM_CELL_TABLE_TOP_M, "base_position_m": list(FR3_BASE_POSITION_M),
            "mount": {"name": HAND_MOUNT.name, "rotation": rotation.round(12).tolist(),
                      "translation_m": translation.round(12).tolist()}}


def write_arm_grasp_height_table(path: str | Path, heights: dict[int, np.ndarray], raised: dict[int, np.ndarray],
                                 metadata: dict) -> None:
    """The table file (ARM_GRASP_HEIGHT_LAYOUT, one uncompressed .npz, stored_arrays.py): ``target_ids`` (T,) int64
    ascending, ``row_first`` (T + 1,) int64 (target k's rows row_first[k] .. row_first[k + 1] - 1), per row its z_grasp
    (``link8_height_m``) and the raise in it (``raise_m``, 0: z_ref), float32, and ``metadata``."""
    from ..targets.stored_arrays import write_stored_npz

    targets = sorted(int(t) for t in heights)
    if not targets or sorted(int(t) for t in raised) != targets:
        raise ValueError("The grasp-height table needs the heights and raises of the same targets.")
    link8 = [np.asarray(heights[t], dtype=np.float32).reshape(-1) for t in targets]
    raise_m = [np.asarray(raised[t], dtype=np.float32).reshape(-1) for t in targets]
    if any(len(a) != len(b) for a, b in zip(link8, raise_m)):
        raise ValueError("Every target's raises need one value per height row.")
    payload = {**metadata, **generation_parameters(), "layout": ARM_GRASP_HEIGHT_LAYOUT, "target_ids": targets}
    write_stored_npz(path, {"metadata": np.array(json.dumps(payload)),
                            "target_ids": np.asarray(targets, dtype=np.int64),
                            "row_first": np.concatenate(([0], np.cumsum([len(r) for r in link8]))).astype(np.int64),
                            "link8_height_m": np.concatenate(link8), "raise_m": np.concatenate(raise_m)})


def read_rows(path: str | Path) -> tuple[dict, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """(metadata, per target id its rows' (link8_height_m, raise_m)) of a table file - the tools' per-target view."""
    from ..targets.stored_arrays import map_stored_npz

    members = map_stored_npz(path)
    metadata = json.loads(str(members["metadata"])) if "metadata" in members else {}
    if metadata.get("layout") != ARM_GRASP_HEIGHT_LAYOUT or set(members) != HEIGHT_MEMBERS:
        raise ValueError(f"The grasp-height table {path} is not of the layout {ARM_GRASP_HEIGHT_LAYOUT}.")
    first = np.asarray(members["row_first"])
    return metadata, {int(t): (np.array(members["link8_height_m"][first[k]:first[k + 1]]),
                               np.array(members["raise_m"][first[k]:first[k + 1]]))
                      for k, t in enumerate(np.asarray(members["target_ids"]).tolist())}


class ArmGraspHeightTable:
    """The selected targets' grasp heights on the device: per target slot its first row, per row (ROW_ORDER) link8's
    height above the base at dh = 0 (float32)."""

    def __init__(self, path, target_ids: Sequence[int], device, *, target_set: str, arm_start_table_path,
                 settled_pose_bank_path) -> None:
        """The table must have been derived from the arm start table and the settled-pose bank the run loads (their
        file sha256s, recorded at derivation; Codex r11: a rebound stale table changed a lift goal by 39.8 mm): the arm
        start table's from its header (ARM_START_COLUMNS_KIND: the digest is the file's sha256, checked offline), the
        small bank's hashed. Only the targets' rows are read (the table mapped)."""
        from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_bound
        from manipulation.tasks.functional_grasping.core.targets.stored_arrays import map_stored_npz
        from manipulation.tasks.functional_grasping.core.targets.target_set import sha256_file

        from .arm_starts import ARM_START_COLUMNS_KIND

        self.sha256 = read_bound(path, ARM_GRASP_HEIGHT_KIND, target_set=target_set).digest
        members = map_stored_npz(path)
        self.metadata = json.loads(str(members["metadata"])) if "metadata" in members else {}
        if self.metadata.get("layout") != ARM_GRASP_HEIGHT_LAYOUT or set(members) != HEIGHT_MEMBERS:
            raise ValueError(f"The grasp-height table {path} is not of the layout {ARM_GRASP_HEIGHT_LAYOUT} (regenerate "
                             f"it: derive_arm_grasp_heights.py).")
        require_placement(self.metadata, path, keys=("base_position_m", "table_top_m"))
        recorded = {"arm_start_table_sha256": read_bound(arm_start_table_path, ARM_START_COLUMNS_KIND,
                                                         target_set=target_set).digest,
                    "settled_pose_bank_sha256": sha256_file(settled_pose_bank_path)}
        for name, source in (("arm_start_table_sha256", arm_start_table_path),
                             ("settled_pose_bank_sha256", settled_pose_bank_path)):
            if self.metadata.get(name) != recorded[name]:
                raise ValueError(f"The grasp-height table {path} was derived from another {name[:-7]} than "
                                 f"{source} (recorded {self.metadata.get(name)}); regenerate it "
                                 f"(derive_arm_grasp_heights.py).")
        ids, first = np.asarray(members["target_ids"]), np.asarray(members["row_first"])
        heights = members["link8_height_m"]
        if (ids.dtype != np.int64 or ids.ndim != 1 or not len(ids) or (np.diff(ids) <= 0).any()
                or first.dtype != np.int64 or first.shape != (len(ids) + 1,) or first[0] != 0
                or (np.diff(first) < 0).any() or first[-1] != len(heights) or heights.dtype != np.float32
                or heights.shape != members["raise_m"].shape or heights.ndim != 1):
            raise ValueError(f"The grasp-height table {path} stores inconsistent target or row columns.")
        wanted = np.asarray([int(t) for t in target_ids], dtype=np.int64)
        index = np.searchsorted(ids, wanted).clip(0, len(ids) - 1)
        if (ids[index] != wanted).any():
            raise ValueError(f"The grasp-height table {path} has no rows of targets "
                             f"{wanted[ids[index] != wanted][:8].tolist()}.")
        count = first[index + 1] - first[index]
        rows = np.repeat(first[index] - (np.cumsum(count) - count), count) + np.arange(int(count.sum()))
        self.slot_first = torch.tensor(np.cumsum(count) - count, dtype=torch.long, device=device)
        self.height_m = torch.tensor(np.asarray(heights[rows]), dtype=torch.float32, device=device)

    def lookup(self, slots: torch.Tensor, bank_index: torch.Tensor) -> torch.Tensor:
        """(n,) link8's height above the base at dh = 0 for the target slots ``slots`` and the drawn orientations' bank
        indices ``bank_index`` (REST_POSE_INDEX = -1: the dataset rest pose). One gather, no host read."""
        return self.height_m[self.slot_first[slots] + bank_index + 1]


__all__ = ["ARM_GRASP_HEIGHT_KIND", "ARM_GRASP_HEIGHT_LAYOUT", "ARM_GRASP_HEIGHT_SCHEMA", "ARM_GRASP_HEIGHT_VERSION",
           "ArmGraspHeightTable", "HEIGHT_MEMBERS",
           "ROW_ORDER", "generation_parameters", "grasp_link8_heights", "read_rows", "table_clearing_raise",
           "write_arm_grasp_height_table"]
