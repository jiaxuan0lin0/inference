"""Derive a separate target set and starts from a certified native pose pool.

The parent reference set remains unchanged. Raw search discoveries are never
accepted here. The fixed Sharpa layout is six floating-base joints followed by
the parent's 22 hand joints; all validated state and command fields are retained.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..artifacts import content_digest, read_sidecar
from .derived_inputs import DerivedCache, _json_bytes, _write_bundle, assemble
from .target_set import TargetSet, normalize_labels

KIND = "derived_input/search_start_table"


def _finite_vector(value, size, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.shape != (size,) or array.dtype.kind != "f" or not np.isfinite(array).all():
        raise ValueError(f"Validated endpoint needs {size} finite floating values for {name}")
    return array.astype(np.float64)


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _checkpoint(value):
    if not isinstance(value, dict) or not {"sha256", "iteration"} <= value.keys():
        raise ValueError("Certified entry lacks source checkpoint SHA256 and iteration")
    digest = value["sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid source checkpoint SHA256")
    if type(value["iteration"]) is not int or value["iteration"] < 0:
        raise ValueError("Invalid source checkpoint iteration")
    return {"sha256": digest, "iteration": value["iteration"]}


def read_validated_pool(source, parent: TargetSet):
    source = Path(source)
    report = json.loads((source / "pool.json").read_text())
    pool = torch.load(source / "pool.pt", map_location="cpu", weights_only=True)
    header = read_sidecar(source / "pool", "pose_pool", {"pool": pool, "report": report}, target_set=parent.digest)
    if not isinstance(pool, list) or not pool:
        raise ValueError("Validated pose pool has no certified entries")
    contract = {key: report[key] for key in ("stop_support_limit", "range_tolerance_deg", "object_lift_m")}
    # The current producer records these two optional CLI overrides as None
    # when omitted. Preserve that source fact; do not infer effective defaults.
    for key, value in contract.items():
        if value is None and key in ("stop_support_limit", "range_tolerance_deg"):
            continue
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError("Invalid pose-pool validation contract")
    return header, pool, contract


def derive_from_pose_pool(source, parent: TargetSet, *, cache: DerivedCache, bundle, output, target_ids=None):
    """Select the best certified endpoint for each requested parent target.

    Selection uses highest final closeness, with source row as the stable tie
    break. Missing targets require an explicit smaller selection. Checkpoint
    provenance must already be bound by the producer; it is never inferred from
    a filename or substituted with an unrelated current checkpoint.
    """
    header, pool, contract = read_validated_pool(source, parent)
    labels = parent.target_ids if target_ids is None else normalize_labels(target_ids)
    selection = parent.select(labels)
    chosen = {}
    for index, row in enumerate(pool):
        if not isinstance(row, dict):
            raise ValueError("Malformed certified pool entry")
        endpoint = row["validated_endpoint"]
        label = endpoint["target_ids"]
        if type(label) is not int or label not in parent.target_ids:
            raise ValueError("Certified pool entry has an unknown parent target")
        validation = row["validation"]["recorded"]
        if validation.get("certified") is not True:
            raise ValueError("Pose-pool entry is not certified")
        if row["input"]["target_ids"] != label:
            raise ValueError("Endpoint and raw target label disagree")
        score = validation["final_kappa"]
        if type(score) not in (int, float) or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid certified final closeness")
        if label in labels and (label not in chosen or score > chosen[label][0]):
            chosen[label] = (float(score), index, row)
    missing = set(labels) - set(chosen)
    if missing:
        raise ValueError(f"No certified endpoint for requested targets {sorted(missing)}")
    subset = parent.subset(selection.target_ids)
    metadata = copy.deepcopy(subset.metadata)
    arrays = {key: np.array(value, copy=True) for key, value in subset.arrays.items()}
    rows = []
    identities = []
    for slot, label in enumerate(labels):
        score, source_index, row = chosen[label]
        endpoint = row["validated_endpoint"]
        position = _finite_vector(endpoint["palm_position_object"], 3, "palm position")
        quaternion = _finite_vector(endpoint["palm_quaternion_object"], 4, "palm quaternion")
        all_joints = _finite_vector(endpoint["joint_pos"], 28, "joint_pos")
        command = _finite_vector(endpoint["hand_command"], 22, "hand_command")
        feedforward = _finite_vector(endpoint["hand_feedforward"], 22, "hand_feedforward")
        for key, size in (("object_pose_env", 7), ("palm_pose_env", 7), ("base_command_pos_b", 3), ("base_command_quat_b", 4)):
            _finite_vector(endpoint[key], size, key)
        source_checkpoint = _checkpoint(row["input"].get("source_checkpoint"))
        arrays["palm_position_object_m"][slot] = position
        arrays["palm_quaternion_object_xyzw"][slot] = quaternion
        arrays["hand_q_rad"][slot] = all_joints[6:]
        identity = {"target_id": label, "pool_row": source_index, "source_checkpoint": source_checkpoint}
        identities.append(identity)
        rows.append({"target_id": label, "palm_position_object_m": position.tolist(),
                     "palm_quaternion_object_xyzw": quaternion.tolist(), "hand_q_rad": all_joints[6:].tolist(),
                     "hand_command_rad": command.tolist(), "hand_feedforward": feedforward.tolist(),
                     "validated_endpoint": _plain(endpoint), "validation": _plain(row["validation"]),
                     "source": identity, "source_input": _plain(row["input"]), "final_kappa": score})
    parameters = {"selection": "highest_final_kappa_then_first_pool_row", "validation_contract": contract,
                  "joint_layout": "six_floating_base_then_parent_22_hand_joints"}
    metadata["parent_digest"] = parent.digest
    metadata["filters"] = {**metadata["filters"], "from_pose_pool": True,
                           "pose_pool_parameters": parameters}
    event = {"producer": "target_set derive from-pose-pool", "inputs": {"parent": parent.digest, "pose_pool": header.digest},
             "parameters": parameters, "selected_endpoints": identities,
             "source_provenance": list(header.provenance)}
    target = TargetSet.create(metadata, arrays, asset_roots=parent.asset_roots,
                              provenance=(*parent.header.provenance, event))
    dependencies = {"pose_pool": header.digest, "parent_target_set": parent.digest}
    entries = []
    for slot, row in enumerate(rows):
        content = target.target_content(slot)
        entry = cache.put(KIND, inputs={"target": content, "dependencies": dependencies}, parameters=parameters,
                          data=_json_bytes(row), suffix=".json", provenance=[event])
        entries.append({"label": row["target_id"], "key": entry.key, "content_digest": content_digest(content)})
    document = {"schema": "search_start_table", "version": 2, "generator": "certified_pose_pool",
                "parent_target_set": parent.digest, "pose_pool": header.digest, "starts": rows}
    wire = _json_bytes(document)
    payload = {"kind": KIND, "scope": "target", "target_set": target.digest, "parameters": parameters,
               "dependencies": dependencies, "entries": entries, "original_entries": entries,
               "metadata": document, "suffix": ".json", "wire_sha256": hashlib.sha256(wire).hexdigest()}
    bundle = _write_bundle(Path(bundle), payload, wire)
    assembled = assemble(bundle, target, cache=cache, output=output)
    return target, assembled
