"""Native dataset-row adapters and batched, per-member derived-input jobs.

This module does not launch a simulator. Runtime/tool adapters provide a batch
backend, using the explicit controls carried by each job. CPU test doubles prove
orchestration only; they are not simulation acceptance evidence.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from ..artifacts import ArtifactHeader, content_digest, write_sidecar
from .build_geometry import derive_geometry
from .derived_inputs import DerivedCache, input_digest, read_assembled
from .target_set import TargetSet, _digest_text, npz_bytes, sha256_file

PREFIX = "derived_input/"
KINDS = {PREFIX + name for name in (
    "geometry", "settled_pose_bank", "search_start_table", "wrap_start_table", "table_feasibility")}
TARGET_FIELD = "hand_qpos_grasp_rad"


def _json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _positive(value, name, *, zero=False, integer=False):
    allowed = (int,) if integer else (int, float)
    if type(value) not in allowed or not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"Invalid {name}")
    return value


def _vector(value, size, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} needs {size} finite values")
    return array


def resolve_dataset_rows(target_set: TargetSet, dataset, *, require_torque=False):
    """Resolve only explicitly recorded build rows; reject stale or altered data."""
    dataset = Path(dataset).expanduser().resolve()
    events = [event for event in target_set.header.provenance if event.get("producer") == "target_set build"]
    if len(events) != 1:
        raise ValueError("Dataset derive requires one explicit target_set build source event")
    inputs = events[0]["inputs"]
    meta_path = dataset / "meta.json"
    if sha256_file(meta_path) != inputs["meta_sha256"]:
        raise ValueError("Dataset metadata hash differs from the build source")
    meta = json.loads(meta_path.read_text())
    if meta.get("schema_version") != 2 or meta.get("training_target_field") != TARGET_FIELD:
        raise ValueError("Dataset derive requires the merged measured-grasp schema")
    if meta["joint_names"] != target_set.metadata["joint_names"]:
        raise ValueError("Dataset joint order differs from the TargetSet")
    shards = {}
    for item in inputs["shards"]:
        name = item["shard"]
        if Path(name).name != name or name in shards:
            raise ValueError("Duplicate or nonlocal source shard")
        _digest_text(item["sha256"], "source shard")
        shards[name] = item["sha256"]
    rows = {}
    for item in inputs["selected_rows"]:
        label = item["target_id"]
        if type(label) is not int or label in rows:
            raise ValueError("Ambiguous source target row")
        rows[label] = item
    grouped = {}
    for slot, label in enumerate(target_set.target_ids):
        if label not in rows:
            raise ValueError("Target has no explicit dataset source row")
        item = rows[label]
        if item["shard"] not in shards or type(item["row"]) is not int or item["row"] < 0:
            raise ValueError("Invalid dataset row source")
        grouped.setdefault(item["shard"], []).append((slot, item))
    resolved = {}
    for shard, members in grouped.items():
        path = dataset / shard
        if sha256_file(path) != shards[shard]:
            raise ValueError(f"Dataset shard hash differs: {shard}")
        with np.load(path, allow_pickle=False) as data:
            if data["joint_names"].tolist() != target_set.metadata["joint_names"]:
                raise ValueError("Shard joint order differs")
            # NPZ members are decompressed on every indexing operation.  Load
            # each column once per shard instead of once per selected target.
            columns = {name: data[name] for name in (
                "object_index", "object_name", "obj_scale", "done", TARGET_FIELD,
                "palm_position_object_m", "palm_quaternion_object_xyzw")}
            if require_torque:
                columns["squeeze_joint_torque_nm"] = data["squeeze_joint_torque_nm"]
            count = len(columns["object_index"])
            if columns["done"].dtype != np.bool_:
                raise ValueError("Source row is absent or generation-incomplete")
            for source, width in ((TARGET_FIELD, 22), ("palm_position_object_m", 3),
                                  ("palm_quaternion_object_xyzw", 4)):
                array = columns[source]
                if array.dtype != np.float32 or array.shape != (count, width):
                    raise ValueError("Merged target column shape/dtype differs")
            if require_torque:
                torque_column = columns["squeeze_joint_torque_nm"]
                if torque_column.dtype != np.float32 or torque_column.shape != (count, 22):
                    raise ValueError("Measured source torque column shape/dtype differs")
            for slot, item in members:
                row = item["row"]; label = item["target_id"]
                if row >= count or not bool(columns["done"][row]):
                    raise ValueError("Source row is absent or generation-incomplete")
                obj = target_set.metadata["objects"][int(target_set.arrays["object_slot"][slot])]
                local = int(columns["object_index"][row])
                if not 0 <= local < len(columns["object_name"]):
                    raise ValueError("Source row has invalid object index")
                profile = obj["scene_profile"]
                scale = profile.get("dataset_scale", obj["scale"])
                if (item["object_key"] != obj["object_key"]
                        or str(columns["object_name"][local]) != profile["source_object_name"]
                        or float(columns["obj_scale"][row]) != float(np.float32(scale))):
                    raise ValueError("Source row object/scale identity differs")
                values = {}
                for output, source, width in (
                    ("hand_q_rad", TARGET_FIELD, 22),
                    ("palm_position_object_m", "palm_position_object_m", 3),
                    ("palm_quaternion_object_xyzw", "palm_quaternion_object_xyzw", 4),
                ):
                    array = columns[source]
                    value = array[row].astype(np.float64)
                    if not np.isfinite(value).all() or not np.array_equal(value, target_set.arrays[output][slot]):
                        raise ValueError(f"Source row differs from target {label}: {output}")
                    values[output] = value.tolist()
                torque = None
                if require_torque:
                    torque = _vector(columns["squeeze_joint_torque_nm"][row], 22, "source squeeze torque").tolist()
                proof = {"meta_sha256": inputs["meta_sha256"], "shard": shard,
                         "shard_sha256": shards[shard], "row": row, "target_field": TARGET_FIELD,
                         "joint_names": list(meta["joint_names"])}
                if require_torque:
                    proof["squeeze_torque_digest"] = content_digest(torque)
                resolved[label] = {"target_id": label, "object_local_index": local, "proof": proof,
                                   **values, "squeeze_joint_torque_nm": torque}
    return resolved


@dataclass(frozen=True)
class DeriveJob:
    kind: str
    scope: str
    member: int | str
    inputs: dict
    parameters: dict
    source: dict

    @property
    def key(self):
        return input_digest(self.kind, self.inputs, self.parameters)


def validate_controls(kind, controls):
    if kind not in KINDS or kind == PREFIX + "geometry":
        raise ValueError("Use derive_dataset_geometry for geometry")
    controls = copy.deepcopy(controls)
    _json(controls)
    _positive(controls["seed"], "seed", zero=True, integer=True)
    _digest_text(controls["runtime_contract_sha256"], "runtime contract")
    _digest_text(controls["builder"]["sha256"], "builder source")
    if not isinstance(controls["builder"]["entrypoint"], str) or not controls["builder"]["entrypoint"]:
        raise ValueError("Builder entrypoint must be explicit")
    name = kind.removeprefix(PREFIX)
    if name == "settled_pose_bank":
        for field in ("settle_s", "verify_s", "physics_dt_s"):
            _positive(controls[field], field)
        for field in ("spawn_clearance_m", "drop_height_m", "max_speed_m_s", "max_spin_rad_s"):
            _positive(controls[field], field, zero=True)
        for field in ("minimum_accepted", "consumer_minimum_poses"):
            _positive(controls[field], field, integer=True)
        if controls["minimum_accepted"] < controls["consumer_minimum_poses"]:
            raise ValueError("Requested bank does not satisfy the explicit consumer minimum")
    elif name == "search_start_table":
        _positive(controls["replicas"], "replicas", integer=True)
        for field in ("hold_s", "physics_dt_s", "control_dt_s"):
            _positive(controls[field], field)
        scales = controls["scales"]
        if not isinstance(scales, list) or not scales or scales != sorted(set(scales)):
            raise ValueError("Preload scales must be a sorted unique list")
        for scale in scales: _positive(scale, "preload scale", zero=True)
        kp = _vector(controls["joint_stiffness"], 22, "joint stiffness")
        effort = _vector(controls["effort_limit_nm"], 22, "effort limit")
        limits = np.asarray(controls["working_limits_rad"], dtype=np.float64)
        if np.any(kp <= 0) or np.any(effort <= 0) or limits.shape != (22, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("Invalid live actuator/working limits")
        if controls["acceptance_rule"] != "no_ending_and_possession_at_end":
            raise ValueError("Unexpected search calibration acceptance rule")
    elif name == "wrap_start_table":
        start = controls["start"]
        # The hand closes toward each target's own grasp hand (core/mdp/wrap_starts.py); the controls carry no posture.
        if start.get("closed_hand") != "target_grasp_hand" or "wrap_hand_q_rad" in start:
            raise ValueError("Near starts close toward the target's grasp hand")
        entry = start["check_entry"]
        if entry.get("kind") != "in_step_reset_from_hover_start":
            raise ValueError("Unexpected near-start check entry")
        for field in ("park_steps", "passes"):
            _positive(entry[field], field, integer=True)
        for field in ("recheck_ended_share", "ended_pass_alarm_share", "pass_ended_alarm_share"):
            if type(entry[field]) not in (float, int) or not 0 < entry[field] <= 1:
                raise ValueError("Near-start check shares must lie in (0, 1]")
        levels = start["levels"]
        if not levels or levels != sorted(set(levels)) or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in levels):
            raise ValueError("Invalid wrap interpolation levels")
        for field in ("check_time_s", "start_force_limit_n", "start_shift_limit_m"):
            _positive(start[field], field)
        _positive(controls["physics_dt_s"], "physics_dt_s")
        _positive(controls["control_dt_s"], "control_dt_s")
        _positive(controls["settled_consumer_minimum_poses"], "settled_consumer_minimum_poses", integer=True)
    else:
        _positive(controls["clearance_margin_m"], "clearance_margin_m", zero=True)
        if controls["frame"] != "object":
            raise ValueError("Table feasibility expects the object reference frame")
    return controls


def calibration_commands(source, controls):
    """Exact float64 arithmetic of the current real calibration command builder."""
    q = _vector(source["hand_q_rad"], 22, "measured grasp")
    torque = _vector(source["squeeze_joint_torque_nm"], 22, "squeeze torque")
    kp = _vector(controls["joint_stiffness"], 22, "stiffness")
    effort = _vector(controls["effort_limit_nm"], 22, "effort")
    limits = np.asarray(controls["working_limits_rad"], dtype=np.float64)
    lanes = []
    for scale in controls["scales"]:
        command = q + scale * torque / kp
        clipped = np.clip(command, limits[:, 0], limits[:, 1])
        bias = kp * (clipped - q)
        lanes.append({"scale": scale, "hand_command_rad": clipped.tolist(),
                      "command_clipped": bool(np.any(np.abs(clipped - command) > 1e-9)),
                      "nominal_pd_bias_nm": bias.tolist(),
                      "effort_saturated": bool(np.any(np.abs(bias) > effort))})
    return lanes


def plan_jobs(target_set, dataset, *, kind, controls, settled_bank=None):
    controls = validate_controls(kind, controls)
    rows = resolve_dataset_rows(target_set, dataset, require_torque=kind == PREFIX + "search_start_table")
    bank = {}
    if kind == PREFIX + "wrap_start_table":
        if settled_bank is None:
            raise ValueError("Wrap derivation requires a bound settled bank")
        bank = _load_bank(target_set, settled_bank, controls["settled_consumer_minimum_poses"])
    jobs = []
    if kind == PREFIX + "settled_pose_bank":
        for slot, obj in enumerate(target_set.metadata["objects"]):
            target_set.resolve_asset(slot, "usd")
            target_set.resolve_asset(slot, "geometry")
            source = {"object": target_set.object_content(slot), "asset_roots": dict(target_set.asset_roots)}
            jobs.append(DeriveJob(kind, "object", obj["object_key"],
                                 {"object": source["object"], "dependencies": {}}, controls, source))
    else:
        for slot, label in enumerate(target_set.target_ids):
            content = target_set.target_content(slot)
            source = copy.deepcopy(rows[label])
            source["object"] = content["object"]
            source["asset_roots"] = dict(target_set.asset_roots)
            dependencies = {"dataset_row": source["proof"]}
            if kind == PREFIX + "search_start_table":
                source["calibration_commands"] = calibration_commands(source, controls)
            if kind == PREFIX + "wrap_start_table":
                values = bank[content["object"]["object_key"]]
                dependencies["settled_component"] = content_digest(values)
                source["settled_quaternion_xyzw"] = values
            jobs.append(DeriveJob(kind, "target", label,
                                 {"target": content, "dependencies": dependencies}, controls, source))
    return tuple(jobs)


def _unit_quaternions(value):
    array = np.asarray(value, dtype=np.float64)
    if (array.ndim != 2 or array.shape[1] != 4 or not len(array)
            or not np.isfinite(array).all()
            or np.any(np.abs(np.linalg.norm(array, axis=1) - 1) > .001)):
        raise ValueError("Expected at least one finite unit quaternion")
    return array


def _load_bank(target_set, path, minimum):
    _, data = read_assembled(path, PREFIX + "settled_pose_bank", target_set=target_set.digest)
    result = {}
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"].item()))
        if meta["schema"] != "settled_object_pose_bank":
            raise ValueError("Wrong settled bank payload")
        expected = {"metadata", *(obj["object_key"] + "_quaternion_xyzw"
                                 for obj in target_set.metadata["objects"])}
        if set(archive.files) != expected:
            raise ValueError("Settled bank object membership differs")
        for obj in target_set.metadata["objects"]:
            values = _unit_quaternions(archive[obj["object_key"] + "_quaternion_xyzw"])
            if len(values) < minimum:
                raise ValueError("Settled bank is below the native consumer minimum")
            result[obj["object_key"]] = values.tolist()
    return result


def _validated_result(job, result):
    result = _plain(copy.deepcopy(result))
    _json(result)
    if result["controls_digest"] != content_digest(job.parameters):
        raise ValueError("Backend used different derivation controls")
    evidence = result["evidence"]
    if not isinstance(evidence, dict) or not isinstance(evidence.get("backend"), str) or not evidence["backend"]:
        raise ValueError("Backend evidence must name its implementation")
    controls = job.parameters
    name = job.kind.removeprefix(PREFIX)
    if name == "settled_pose_bank":
        quaternion = _unit_quaternions(result["quaternion_xyzw"])
        attempted = _positive(evidence["attempted"], "attempted", integer=True)
        accepted = _positive(evidence["accepted"], "accepted", integer=True)
        _positive(evidence["failed"], "failed", zero=True, integer=True)
        if accepted != len(quaternion) or attempted < accepted or evidence["failed"] != attempted - accepted:
            raise ValueError("Settled acceptance counts disagree")
        if accepted < controls["minimum_accepted"]:
            raise ValueError("Settled bank does not meet the native consumer minimum")
        if result["evidence"]["backend"] == "native_physx_random_drop_and_reset_verify":
            from .derive_settled import accepted_measurement
            measurements = result["measurements"]
            if len(measurements) != attempted:
                raise ValueError("Settled measurements do not cover every attempt")
            passing = []
            for index, row in enumerate(measurements):
                measured = accepted_measurement(row, controls)
                if row["attempt"] != index or row["accepted"] is not measured:
                    raise ValueError("Settled acceptance disagrees with actual measurements")
                if measured:
                    passing.append(row["quaternion_xyzw"])
            if not np.array_equal(np.asarray(passing, dtype=np.float64), quaternion):
                raise ValueError("Settled bank differs from accepted measured reset orientations")
        result["quaternion_xyzw"] = quaternion.tolist()
    elif name == "search_start_table":
        lanes = result["lanes"]
        expected = {(scale, replica) for scale in controls["scales"] for replica in range(controls["replicas"])}
        observed = {}
        for lane in lanes:
            key = (lane["scale"], lane["replica"])
            if (type(lane["scale"]) not in (int, float) or key not in expected
                    or key in observed or type(lane["replica"]) is not int):
                raise ValueError("Search backend omitted/duplicated a calibration lane")
            if type(lane["ended"]) is not bool or type(lane["possession_end"]) is not bool:
                raise ValueError("Search calibration requires actual end/possession evidence")
            passed = not lane["ended"] and lane["possession_end"]
            if "passes" in lane and lane["passes"] is not passed:
                raise ValueError("Search pass flag disagrees with measured evidence")
            observed[key] = passed
        if set(observed) != expected:
            raise ValueError("Search backend did not evaluate every replica")
        passing = [scale for scale in controls["scales"]
                   if all(observed[scale, r] for r in range(controls["replicas"]))]
        if not passing:
            raise ValueError("No preload scale passed every replica")
        chosen = next(command for command in job.source["calibration_commands"] if command["scale"] == passing[0])
        result["start"] = {"target_id": job.member,
                           **{key: job.source[key] for key in ("hand_q_rad", "palm_position_object_m",
                                                             "palm_quaternion_object_xyzw")},
                           "hand_command_rad": chosen["hand_command_rad"],
                           "preload": {"kind": "dataset_squeeze_torque_over_kp", **chosen,
                                       "squeeze_joint_torque_nm": job.source["squeeze_joint_torque_nm"],
                                       "source": job.source["proof"], "replicas": controls["replicas"]},
                           "validation": lanes}
    elif name == "wrap_start_table":
        start = controls["start"]; count = len(job.source["settled_quaternion_xyzw"])
        seen = set(); accepted = []
        expected = {(i, float(level)) for i in range(-1, count) for level in start["levels"]}
        for lane in result["lanes"]:
            pair = (lane["bank_index"], float(lane["level"]))
            if (type(lane["bank_index"]) is not int or type(lane["level"]) not in (float, int)
                    or pair not in expected or pair in seen):
                raise ValueError("Wrap backend has invalid or duplicate lanes")
            seen.add(pair)
            values = [lane[key] for key in ("object_force_n", "table_force_n", "object_shift_m", "palm_height_m")]
            if type(lane["ended"]) is not bool or any(type(v) not in (float, int) or not np.isfinite(v) for v in values):
                raise ValueError("Wrap backend needs measured finite forces/shift/height")
            if min(values[:3]) < 0:
                raise ValueError("Wrap force magnitudes/shift cannot be negative")
            passed = (lane["palm_height_m"] >= 0 and not lane["ended"]
                      and lane["object_force_n"] <= start["start_force_limit_n"]
                      and lane["table_force_n"] <= start["start_force_limit_n"]
                      and lane["object_shift_m"] <= start["start_shift_limit_m"])
            if "passed" in lane and lane["passed"] is not passed:
                raise ValueError("Wrap pass flag disagrees with measured evidence")
            if passed: accepted.append(pair)
        if seen != expected:
            raise ValueError("Wrap backend did not evaluate every bank/level lane")
        result["bank_index"] = [pair[0] for pair in accepted]
        result["level"] = [pair[1] for pair in accepted]
    elif name == "table_feasibility":
        clearance = result["minimum_clearance_m"]
        if type(clearance) not in (int, float) or not np.isfinite(clearance):
            raise ValueError("Table feasibility needs finite measured clearance")
        if type(result["feasible"]) is not bool or result["feasible"] != (clearance >= controls["clearance_margin_m"]):
            raise ValueError("Table feasibility disagrees with the explicit margin")
    return result


def run_jobs(jobs, *, cache: DerivedCache, backend):
    """Call one batch backend for missing members; validate all results before put."""
    jobs = tuple(jobs)
    if len({job.member for job in jobs}) != len(jobs):
        raise ValueError("Duplicate derivation member")
    entries = {}; missing = []
    original_keys = {job.member: job.key for job in jobs}
    original_sources = {job.member: content_digest(job.source) for job in jobs}
    for job in jobs:
        path = cache.root / job.kind.split("/", 1)[1] / job.key
        if path.exists():
            entry = cache.get(job.kind, job.key)
            _validated_result(job, json.loads(entry.data))
            entries[job.member] = entry
        else:
            missing.append(job)
    if missing:
        results = backend(tuple(missing))
        if not isinstance(results, dict) or set(results) != {job.member for job in missing}:
            raise ValueError("Batch backend results do not match requested members")
        checked = {}
        for job in missing:
            if (job.key != original_keys[job.member]
                    or content_digest(job.source) != original_sources[job.member]):
                raise ValueError("Backend mutated derivation inputs/controls")
            checked[job.member] = _validated_result(job, results[job.member])
        for job in missing:
            entries[job.member] = cache.put(job.kind, inputs=job.inputs, parameters=job.parameters,
                data=_json(checked[job.member]), suffix=".json",
                provenance=[{"producer": "target_set derive dataset", "inputs": job.inputs,
                             "parameters": job.parameters, "evidence": checked[job.member]["evidence"]}])
    return tuple(entries[job.member] for job in jobs)


def assemble_dataset(target_set, jobs, entries, *, output, settled_bank=None):
    """Write current native wire formats and the same typed whole-byte sidecar as F."""
    jobs = tuple(jobs); entries = tuple(entries)
    if not jobs or len(jobs) != len(entries) or len({job.kind for job in jobs}) != 1:
        raise ValueError("Assembly requires one complete derivation kind")
    kind = jobs[0].kind; scope = jobs[0].scope
    expected_scope = "object" if kind == PREFIX + "settled_pose_bank" else "target"
    if scope != expected_scope or any(job.scope != scope for job in jobs):
        raise ValueError("Derivation member scope differs")
    expected = ([obj["object_key"] for obj in target_set.metadata["objects"]] if scope == "object"
                else list(target_set.target_ids))
    if [job.member for job in jobs] != expected:
        raise ValueError("Derived members/order do not match the native TargetSet")
    records = []
    for slot, (job, entry) in enumerate(zip(jobs, entries, strict=True)):
        current = target_set.object_content(slot) if scope == "object" else target_set.target_content(slot)
        if job.inputs.get(scope) != current:
            raise ValueError("Derivation job content differs from the assembled TargetSet")
        if (entry.kind != job.kind or entry.key != job.key
                or entry.inputs != job.inputs or entry.parameters != job.parameters):
            raise ValueError("Derived cache entry has another identity")
        payload = {"inputs": entry.inputs, "parameters": entry.parameters,
                   "suffix": entry.suffix, "data": entry.data}
        if (entry.header.kind != kind or entry.header.target_set is not None
                or entry.header.digest != content_digest(payload)):
            raise ValueError("Derived cache payload digest differs")
        records.append(_validated_result(job, json.loads(entry.data)))
    controls = jobs[0].parameters
    if any(job.parameters != controls for job in jobs):
        raise ValueError("An assembled run needs consistent controls")
    metadata = {"target_set": target_set.digest, "controls": controls,
                "components": [{"member": job.member, "key": entry.key, "digest": entry.header.digest,
                                "evidence": record["evidence"]}
                               for job, entry, record in zip(jobs, entries, records, strict=True)]}
    if kind == PREFIX + "settled_pose_bank":
        metadata.update(schema="settled_object_pose_bank", version=1,
                        counts={job.member: len(record["quaternion_xyzw"]) for job, record in zip(jobs, records)})
        arrays = {job.member + "_quaternion_xyzw": np.asarray(record["quaternion_xyzw"], dtype=np.float64)
                  for job, record in zip(jobs, records)}
        data = npz_bytes({"metadata": np.array(_json(metadata).decode()), **arrays})
    elif kind == PREFIX + "search_start_table":
        data = _json({**metadata, "schema": "search_start_table", "version": 2,
                      "kind": "exact_reference_fixed_object_dataset_squeeze",
                      "scales": controls["scales"],
                      "acceptance": {"hold_s": controls["hold_s"], "replicas": controls["replicas"],
                                     "rule": controls["acceptance_rule"], "choice": "smallest_passing_scale"},
                      "starts": [record["start"] for record in records]})
    elif kind == PREFIX + "wrap_start_table":
        if settled_bank is None:
            raise ValueError("Native wrap output needs its complete settled-bank file")
        bank = _load_bank(target_set, settled_bank, controls["settled_consumer_minimum_poses"])
        for job in jobs:
            object_key = job.inputs["target"]["object"]["object_key"]
            if job.inputs["dependencies"]["settled_component"] != content_digest(bank[object_key]):
                raise ValueError("Wrap results refer to another settled-bank component")
        from ..mdp.wrap_starts import WRAP_START_TABLE_SCHEMA, WRAP_START_TABLE_VERSION
        metadata.update(schema=WRAP_START_TABLE_SCHEMA, version=WRAP_START_TABLE_VERSION,
                        target_ids=list(target_set.target_ids),
                        start=controls["start"], object_settled_pose_sha256=sha256_file(settled_bank))
        arrays = {}
        for job, record in zip(jobs, records):
            arrays[f"t{job.member}_bank_index"] = np.asarray(record["bank_index"], dtype=np.int32)
            arrays[f"t{job.member}_level"] = np.asarray(record["level"], dtype=np.float32)
        data = npz_bytes({"metadata": np.array(_json(metadata).decode()), **arrays})
    elif kind == PREFIX + "table_feasibility":
        data = _json({**metadata, "schema": "table_feasibility", "version": 1,
                      "targets": [{"target_id": job.member, **record} for job, record in zip(jobs, records)]})
    else:
        raise ValueError("Geometry uses its existing per-object cache/asset interface")
    output = Path(output)
    if output.exists() and output.read_bytes() != data:
        raise FileExistsError("Refusing to replace a different derived artifact")
    output.parent.mkdir(parents=True, exist_ok=True); output.write_bytes(data)
    header = ArtifactHeader(kind, content_digest({"data": data}), target_set.digest,
                            ({"producer": "target_set derive dataset assemble",
                              "inputs": {"components": [entry.key for entry in entries]},
                              "parameters": controls},))
    write_sidecar(output, header)
    return header


def derive_dataset_geometry(target_set, dataset, *, v2, repository_root, cache):
    """Reuse the one geometry writer, validating native rows and asset content."""
    dataset = Path(dataset); v2 = Path(v2); repository_root = Path(repository_root)
    rows = resolve_dataset_rows(target_set, dataset)
    output = {}
    for slot, obj in enumerate(target_set.metadata["objects"]):
        target_slot = int(np.flatnonzero(target_set.arrays["object_slot"] == slot)[0])
        row = rows[target_set.target_ids[target_slot]]
        name = obj["scene_profile"]["source_object_name"]; cube = name == "dex_cube"
        source = (repository_root / "assets/objects/dex_cube/dex_cube_6cm.npz" if cube
                  else v2 / "geometry" / (name + ".npz"))
        with np.load(dataset / row["proof"]["shard"], allow_pickle=False) as archive:
            cloud = np.array(archive["points"][row["object_local_index"]], copy=True)
        spec, entry = derive_geometry(source, obj["scale"], cloud, cache=cache, cube=cube)
        if spec["sha256"] != obj["geometry"]["sha256"]:
            raise ValueError("Derived geometry differs from the native object's recorded asset")
        output[obj["object_key"]] = (spec, entry)
    return output


def backend_command_plan(kind, source_root=None):
    """Describe the current native builder protocol; physics acceptance is separate."""
    from .derive_backend import TOOL_PATHS
    source_root = Path(source_root or Path(__file__).resolve().parents[5])
    name = kind.removeprefix(PREFIX)
    if name not in TOOL_PATHS:
        raise ValueError("Geometry uses the native CPU component builder")
    entrypoint = TOOL_PATHS[name]
    plan = {"kind": PREFIX + name, "entrypoint": entrypoint,
        "source_sha256": sha256_file(source_root / entrypoint),
        "implementation_available": True, "physics_validation_required": name != "table_feasibility",
        "execution": "batch missing members in one runtime process; cache each member",
        "command": ["python", entrypoint, "--derive-request", "<request.json>",
                    "--derive-result", "<results.json>", "--headless", "--device", "<device>"]}
    if name == "settled_pose_bank":
        import ast
        reader = source_root / "manipulation/tasks/functional_grasping/core/mdp/settled_poses.py"
        values = [ast.literal_eval(node.value) for node in ast.parse(reader.read_text()).body
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                and target.id == "SETTLED_POSE_BANK_MIN_POSES" for target in node.targets)]
        if len(values) != 1 or type(values[0]) is not int or values[0] < 1:
            raise ValueError("Cannot resolve the actual settled-bank consumer minimum")
        plan["consumer"] = {"entrypoint": str(reader.relative_to(source_root)),
                            "sha256": sha256_file(reader), "minimum_poses": values[0]}
    return plan
