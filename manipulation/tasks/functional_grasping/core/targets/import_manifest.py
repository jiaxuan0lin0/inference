"""Explicit one-time manifest import; native TargetSet loading never reads manifests or environment variables."""
from __future__ import annotations

import ast
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .authored_mass import (AUTHORED_MASS_ROOT, DEFAULT_AUTHORED_MASS_DATASET, authored_object_fields,
                            cube_mass_fields, read_authored_pairs)
from .build_geometry import DEX_CUBE_EDGE_M
from .target_set import SCHEMA, TargetSet, _keys, _number, _quaternion, normalize_labels, sha256_file

MANIFEST_SCHEMA = "sinobj_mulgra_target_manifest"
OBJECT_INPUT_KEYS = {"object_key", "usd_path", "scale", "rest_quaternion_xyzw", "rest_height_m",
                     "spawn_clearance_m", "top_height_m", "mass_kg", "geometry_path", "source"}


def joint_names_from_source(path: str | Path):
    """Read the frozen literal joint contract without importing the simulator."""
    source = ast.parse(Path(path).read_text())
    for node in source.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "SHARPA_JOINT_NAMES":
            return tuple(ast.literal_eval(node.value))
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SHARPA_JOINT_NAMES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise ValueError("Frozen source has no literal SHARPA_JOINT_NAMES contract")


def _source_path(root, relative, context):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"{context} must be source-root-relative without '..'")
    path = (root / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def registry_volumes(path) -> dict[str, float]:
    """The v2 registry's watertight visual volume at scale 1 [m^3] by object name (objects.npz ``visual_volume_m3``)."""
    with np.load(Path(path), allow_pickle=False) as registry:
        return dict(zip(registry["object_name"].tolist(), registry["visual_volume_m3"].astype(np.float64).tolist()))


def object_volume_m3(usd_path: str, scale: float, volumes: dict[str, float]) -> float:
    """An object's volume at its scale: the registry volume of its USD (named by the v2 object) x scale^3; the
    repository's 6 cm DexCube (USD stem ``dex_cube...``) 0.06^3 x scale^3."""
    stem = Path(usd_path).stem
    unit = DEX_CUBE_EDGE_M ** 3 if stem.startswith("dex_cube") else volumes[stem]
    return unit * float(scale) ** 3


def _object(raw, slot, source_root, scene_profile, volumes, authored_root, authored):
    """The object's historical geometry and, as its USD, its (object, scale) authored-mass asset (the repository
    DexCube: its own USD and the cube's authored values)."""
    _keys(raw, OBJECT_INPUT_KEYS, "manifest object")
    if not isinstance(raw["source"], dict):
        raise ValueError("Object source must be a mapping")
    assets = {}
    for kind in ("usd", "geometry"):
        relative = raw[kind + "_path"]
        path = _source_path(source_root, relative, kind)
        assets[kind] = {"root": "historical", "path": relative, "sha256": sha256_file(path)}
    stem = Path(raw["usd_path"]).stem
    if stem.startswith("dex_cube"):
        assets.update(cube_mass_fields(DEX_CUBE_EDGE_M * float(raw["scale"])))
    else:
        assets.update(authored_object_fields(authored_root, authored[stem, float(np.float32(raw["scale"]))]))
    return {"slot": slot, "object_key": raw["object_key"], **assets,
            **{name: copy.deepcopy(raw[name]) for name in ("scale", "spawn_clearance_m")},
            "volume_m3": object_volume_m3(raw["usd_path"], raw["scale"], volumes),
            "scene_profile": {key: copy.deepcopy(value) for key,value in scene_profile.items() if key != "reference"}}


def import_manifest(path, *, source_root, joint_names, registry, implicit_object=None, git="unknown", created=None,
                    authored_mass=DEFAULT_AUTHORED_MASS_DATASET):
    """Import exact recorded floats/order; no filtering, resampling or quaternion normalization. Each object's volume
    comes from the v2 registry ``registry`` (objects.npz) by its USD (:func:`object_volume_m3`), its USD and mass
    properties from the authored-mass dataset ``authored_mass`` (the manifest's recorded mass is not used)."""
    volumes = registry_volumes(registry)
    authored_mass = Path(authored_mass).expanduser().resolve()
    authored = read_authored_pairs(authored_mass)
    path = Path(path).expanduser().resolve()
    source_root = Path(source_root).expanduser().resolve()
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or raw.get("schema") != MANIFEST_SCHEMA or type(raw.get("version")) is not int or raw["version"] not in (1,2):
        raise ValueError("Unsupported source manifest schema/version")
    version = raw["version"]
    _keys(raw, {"schema", "version", "targets"} | ({"objects"} if version == 2 else set()), "source manifest")
    joint_names = tuple(joint_names)
    if len(joint_names) != 22 or len(set(joint_names)) != 22:
        raise ValueError("Import requires the frozen22-joint contract")
    if not isinstance(raw["targets"], list) or not raw["targets"]:
        raise ValueError("Source targets must be a nonempty list")
    if version == 1:
        if implicit_object is None:
            raise ValueError("A version1 implicit object needs its explicit frozen scene-object record")
        _keys(implicit_object, {"object", "scene_profile"}, "implicit object record")
        objects_raw = [implicit_object["object"]]
        profiles = [implicit_object["scene_profile"]]
    else:
        if implicit_object is not None:
            raise ValueError("An explicit object registry cannot accept an implicit object override")
        objects_raw = raw["objects"]
        if not isinstance(objects_raw, list) or not objects_raw:
            raise ValueError("Source objects must be a nonempty list")
        profiles = [{"binding": "dataset_registry"} for _ in objects_raw]
    objects = [_object(obj, slot, source_root, profiles[slot], volumes, authored_mass, authored)
               for slot, obj in enumerate(objects_raw)]
    object_of = {obj["object_key"]: obj["slot"] for obj in objects}
    # The manifest records a rest pose per object; every target on the object rests in it (TargetSet schema 4).
    rest_of = {raw["object_key"]: raw for raw in objects_raw}
    if len(object_of) != len(objects):
        raise ValueError("Source object keys must be unique")
    columns = {name: [] for name in ("target_id", "object_slot", "palm_position_object_m", "palm_quaternion_object_xyzw",
                                     "hand_q_rad", "rest_quaternion_xyzw", "rest_height_m", "top_height_m")}
    hand_inputs, source_targets = {}, []
    expected = {"target_id", "object_key", "palm_position_object_m", "palm_quaternion_object_xyzw", "hand_pose_path"} | ({"source"} if version == 2 else set())
    for target in raw["targets"]:
        _keys(target, expected, "source target")
        normalize_labels([target["target_id"]])
        if target["object_key"] not in object_of:
            raise ValueError("Target refers to an unregistered object")
        position = target["palm_position_object_m"]
        if not isinstance(position, list) or len(position) != 3:
            raise ValueError("Palm position requires3 coordinates")
        position = [_number(v, "palm position") for v in position]
        quaternion = target["palm_quaternion_object_xyzw"]
        _quaternion(quaternion, "palm quaternion")
        hand_path = _source_path(source_root, target["hand_pose_path"], "hand pose")
        hand = json.loads(hand_path.read_text())
        _keys(hand, {"hand_qpos_rad"}, "source hand pose")
        _keys(hand["hand_qpos_rad"], set(joint_names), "source hand joint mapping")
        hand_q = [_number(hand["hand_qpos_rad"][name], "hand q") for name in joint_names]
        columns["target_id"].append(target["target_id"])
        columns["object_slot"].append(object_of[target["object_key"]])
        columns["palm_position_object_m"].append(position)
        columns["palm_quaternion_object_xyzw"].append(quaternion)
        columns["hand_q_rad"].append(hand_q)
        for name in ("rest_quaternion_xyzw", "rest_height_m", "top_height_m"):
            columns[name].append(copy.deepcopy(rest_of[target["object_key"]][name]))
        hand_inputs[target["hand_pose_path"]] = sha256_file(hand_path)
        if version == 2 and not isinstance(target["source"], dict):
            raise ValueError("Target source must be a mapping")
        source_targets.append({"target_id": target["target_id"], "hand_pose_path": target["hand_pose_path"],
                               "source": copy.deepcopy(target.get("source", {}))})
    normalize_labels(columns["target_id"])
    arrays = {name: np.asarray(values, dtype=np.int64 if name in ("target_id","object_slot") else np.float64)
              for name, values in columns.items()}
    arrays["target_slot"] = np.arange(len(columns["target_id"]), dtype=np.int64)
    metadata = {"schema": SCHEMA, "joint_names": list(joint_names), "objects": objects,
                "filters": {}, "seed": None, "parent_digest": None}
    event = {"producer": "target_set import-manifest", "git": git,
             "created": created or datetime.now(timezone.utc).isoformat(),
             "inputs": {"manifest": str(path), "manifest_sha256": sha256_file(path),
                        "source_root": str(source_root), "hand_poses": hand_inputs,
                        "object_registry_sha256": sha256_file(registry),
                        "authored_mass_manifest_sha256": sha256_file(authored_mass / "manifest.json"),
                        "object_sources": {obj["object_key"]: obj["source"] for obj in objects_raw},
                        "scene_profiles": copy.deepcopy(profiles),
                        "target_sources": source_targets},
             "parameters": {"source_version": version, "selection": "all_in_recorded_order", "numeric_conversion": "float64_without_arithmetic"}}
    return TargetSet.create(metadata, arrays, asset_roots={"historical": str(source_root),
                                                           AUTHORED_MASS_ROOT: str(authored_mass)}, provenance=[event])
