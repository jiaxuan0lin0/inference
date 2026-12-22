"""Pure, explicit TargetSets. Runtime loading accepts only the native artifact schema."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import numpy as np
import torch

from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

from ..artifacts import ArtifactHeader, content_digest, require_kind

# Schema 3: an object's USD is its physical-size (object, scale) asset with the printed solid's mass, centre of mass and
# inertia authored (spawned at scale 1; ``scale`` is the dataset scale of its unit geometry and labels), and the object
# records those authored values (``mass_kg``, ``center_of_mass_m`` in the object frame, ``inertia_kg_m2`` about the
# centre of mass, core/scene/object_mass_properties.py) next to its watertight visual volume at its scale
# (``volume_m3``; open cavities excluded, sealed interiors solid). The run's mass draw keeps the authored inertia per
# unit mass (core/scene/object_density.py).
# Schema 4: the rest pose belongs to the target, not the object - per target the object's resting orientation
# (``rest_quaternion_xyzw``, xyzw), its origin's height above the table at rest (``rest_height_m``) and its top's
# (``top_height_m``), so one object carries targets on several of its rest modes (a target's case of a parent grasp on
# another mode, scripts/functional_grasping/pose_search/build_rest_mode_targets.py).
SCHEMA = "functional_grasping_target_set_v4"
TARGET_SET_ROOT = Path(__file__).resolve().parents[2] / "data" / "target_sets"
ARRAYS = {
    "target_slot": (np.dtype("<i8"), ()),
    "target_id": (np.dtype("<i8"), ()),
    "object_slot": (np.dtype("<i8"), ()),
    "palm_position_object_m": (np.dtype("<f8"), (3,)),
    "palm_quaternion_object_xyzw": (np.dtype("<f8"), (4,)),
    "hand_q_rad": (np.dtype("<f8"), (22,)),
    "rest_quaternion_xyzw": (np.dtype("<f8"), (4,)),
    "rest_height_m": (np.dtype("<f8"), ()),
    "top_height_m": (np.dtype("<f8"), ()),
}
# The per-target columns of a target's content besides its id and object.
TARGET_COLUMNS = ("palm_position_object_m", "palm_quaternion_object_xyzw", "hand_q_rad", "rest_quaternion_xyzw",
                  "rest_height_m", "top_height_m")
OBJECT_KEYS = {"slot", "object_key", "usd", "geometry", "scale", "spawn_clearance_m", "volume_m3", "mass_kg",
               "center_of_mass_m", "inertia_kg_m2", "scene_profile"}
META_KEYS = {"schema", "joint_names", "objects", "filters", "seed", "parent_digest"}


# Rest slots per case label: the 13 dataset seed slots and the lenient rule's new rest modes (ids 13, 14, ...).
REST_SLOTS = 32


def case_label(source_target_id: int, rest_index: int, slots: int = REST_SLOTS) -> int:
    """The label of a scene case (a table-collision or rest-mode case of a parent grasp ``source_target_id`` on rest index
    ``rest_index``): distinct and reversible, source_target_id * slots + rest_index + 1 (``slots`` REST_SLOTS; sets
    built before the lenient rest rule used 16, their filters' case_id records it)."""
    if (type(source_target_id) is not int or source_target_id < 1 or type(rest_index) is not int
            or not 0 <= rest_index < slots - 1):
        raise ValueError("Invalid target/rest identity")
    label = source_target_id * slots + rest_index + 1
    if label > np.iinfo(np.int64).max:
        raise ValueError("Target/rest label exceeds int64")
    return label


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest_text(value, context):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{context} must be a lowercase SHA-256 digest")
    return value


def _keys(value, expected, context):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{context} has missing or unknown keys")


def _number(value, context, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{context} must be finite")
    if positive and value <= 0 or nonnegative and value < 0:
        raise ValueError(f"{context} is outside its allowed range")
    return float(value)


def _quaternion(value, context):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{context} needs four xyzw values")
    numbers = [_number(v, context) for v in value]
    if abs(math.sqrt(sum(v*v for v in numbers)) - 1) > 1e-4:
        raise ValueError(f"{context} must have unit length; values are never normalized on import")


def normalize_labels(values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("target labels must be a nonempty integer sequence")
    result = tuple(values)
    if not result or any(type(v) is not int or not 0 < v <= np.iinfo(np.int64).max for v in result):
        raise ValueError("target labels must be positive int64 values, excluding bool")
    if len(set(result)) != len(result):
        raise ValueError("target labels must be unique")
    return result


def validate_name(value: str) -> str:
    if not value or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in value):
        raise ValueError("TargetSet names may contain letters, digits, underscore and hyphen")
    return value


def _mass_properties(obj, context):
    """The authored mass [kg], centre of mass (3) [m] and inertia about it (3 x 3, symmetric positive definite)
    [kg m^2]."""
    _number(obj["mass_kg"], context + ".mass_kg", positive=True)
    centre = obj["center_of_mass_m"]
    if not isinstance(centre, list) or len(centre) != 3:
        raise ValueError(f"{context}.center_of_mass_m needs three values")
    for value in centre:
        _number(value, context + ".center_of_mass_m")
    inertia = obj["inertia_kg_m2"]
    if not isinstance(inertia, list) or len(inertia) != 3 or any(not isinstance(row, list) or len(row) != 3
                                                                 for row in inertia):
        raise ValueError(f"{context}.inertia_kg_m2 needs a 3 x 3 nested list")
    matrix = np.array([[_number(value, context + ".inertia_kg_m2") for value in row] for row in inertia])
    scale = np.abs(matrix).max()
    if np.abs(matrix - matrix.T).max() > 1e-9 * scale or np.linalg.eigvalsh(matrix).min() <= 0.0:
        raise ValueError(f"{context}.inertia_kg_m2 must be symmetric positive definite")


def _asset(value, context):
    if value is None:
        return
    _keys(value, {"root", "path", "sha256"}, context)
    if not isinstance(value["root"], str) or not value["root"]:
        raise ValueError(f"{context}.root must be a named asset root")
    relative = Path(value["path"]) if isinstance(value["path"], str) else Path("/")
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"{context}.path must be root-relative without '..'")
    _digest_text(value["sha256"], context + ".sha256")


def validate(metadata: dict, arrays: Mapping[str, np.ndarray]) -> None:
    _keys(metadata, META_KEYS, "TargetSet metadata")
    if metadata["schema"] != SCHEMA:
        raise ValueError("Unsupported TargetSet schema")
    joints = metadata["joint_names"]
    if not isinstance(joints, list) or tuple(joints) != SHARPA_JOINT_NAMES:
        raise ValueError("TargetSet requires the canonical SHARPA joint order")
    if not isinstance(metadata["filters"], dict):
        raise ValueError("filters must be an explicit dictionary")
    if metadata["seed"] is not None and (type(metadata["seed"]) is not int or metadata["seed"] < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    if metadata["parent_digest"] is not None:
        _digest_text(metadata["parent_digest"], "parent_digest")
    objects = metadata["objects"]
    if not isinstance(objects, list) or not objects:
        raise ValueError("TargetSet needs at least one object")
    object_keys = []
    for slot, obj in enumerate(objects):
        _keys(obj, OBJECT_KEYS, f"objects[{slot}]")
        if type(obj["slot"]) is not int or obj["slot"] != slot:
            raise ValueError("object slots must be dense ordered0..M-1")
        key = obj["object_key"]
        if not isinstance(key, str) or not key:
            raise ValueError("object_key must be a nonempty string")
        object_keys.append(key)
        _asset(obj["usd"], "usd")
        if obj["usd"] is None:
            raise ValueError("Every object must identify its USD")
        _asset(obj["geometry"], "geometry")
        for name in ("scale", "volume_m3"):
            _number(obj[name], name, positive=True)
        _number(obj["spawn_clearance_m"], "spawn_clearance_m", nonnegative=True)
        _mass_properties(obj, f"objects[{slot}]")
        if not isinstance(obj["scene_profile"], dict):
            raise ValueError("scene_profile must preserve explicit source scene settings")
    if len(set(object_keys)) != len(object_keys):
        raise ValueError("object keys must be unique")
    if set(arrays) != set(ARRAYS):
        raise ValueError("TargetSet arrays have missing or unknown columns")
    labels = arrays["target_id"]
    if not isinstance(labels, np.ndarray) or labels.ndim != 1:
        raise ValueError("target_id must be a one-dimensional int64 array")
    n = len(labels)
    if n == 0:
        raise ValueError("TargetSet must not be empty")
    for name, (dtype, tail) in ARRAYS.items():
        value = arrays[name]
        if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != (n, *tail):
            raise ValueError(f"{name} must have shape{(n,*tail)} and dtype{dtype}")
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError(f"{name} contains nonfinite values")
    normalize_labels(arrays["target_id"].tolist())
    if not np.array_equal(arrays["target_slot"], np.arange(n, dtype=np.int64)):
        raise ValueError("target slots must be dense ordered0..N-1")
    if np.any(arrays["object_slot"] < 0) or np.any(arrays["object_slot"] >= len(objects)):
        raise ValueError("target refers to an unknown object slot")
    norms = np.linalg.norm(arrays["palm_quaternion_object_xyzw"], axis=1)
    if np.any(np.abs(norms - 1) > 1e-4):
        raise ValueError("palm quaternions must have unit length")
    if np.any(np.abs(np.linalg.norm(arrays["rest_quaternion_xyzw"], axis=1) - 1) > 1e-4):
        raise ValueError("rest quaternions must have unit length; values are never normalized on import")
    if np.any(arrays["rest_height_m"] <= 0):
        raise ValueError("rest_height_m must be positive")
    if np.any(arrays["top_height_m"] < arrays["rest_height_m"]):
        raise ValueError("top_height_m must be at least rest_height_m")


def canonical_payload(metadata, arrays):
    """Use the existing core artifact codec; file locations and provenance are outside this payload."""
    return {"metadata": copy.deepcopy(metadata),
            "arrays": {name: torch.from_numpy(np.array(value, copy=True)) for name, value in arrays.items()}}


def npz_bytes(arrays) -> bytes:
    """Stable NPZ bytes, including ZIP metadata, independent of clock and write order."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            data = io.BytesIO()
            np.lib.format.write_array(data, np.array(arrays[name], copy=True, order="C"), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data.getvalue())
    return buffer.getvalue()


@dataclass(frozen=True)
class Target:
    slot: int
    target_id: int
    object_key: str
    palm_position_object_m: tuple[float, float, float]
    palm_quaternion_object_xyzw: tuple[float, float, float, float]
    hand_q_rad: tuple[float, ...]
    # The object at rest on the table for this target: its orientation (xyzw), its origin's and its top's heights
    # above the table top [m].
    rest_quaternion_xyzw: tuple[float, float, float, float]
    rest_height_m: float
    top_height_m: float


@dataclass(frozen=True)
class TargetObject:
    slot: int
    object_key: str
    # The physical-size USD with the authored mass properties below, spawned at scale 1.
    usd_path: Path
    usd_sha256: str
    # The dataset scale of the object's unit geometry and labels (not a spawn scale).
    scale: float
    spawn_clearance_m: float
    # Watertight visual volume at the object's scale [m^3].
    volume_m3: float
    # The USD's authored mass [kg], centre of mass in the object frame [m] and inertia about it [kg m^2].
    mass_kg: float
    center_of_mass_m: tuple[float, float, float]
    inertia_kg_m2: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    geometry_path: Path
    geometry_sha256: str
    scene_profile: Mapping


@dataclass(frozen=True)
class TargetSelection:
    target_set: "TargetSet"
    slots: tuple[int, ...]

    @property
    def target_ids(self):
        return tuple(int(self.target_set.arrays["target_id"][s]) for s in self.slots)

    @property
    def object_slots(self):
        return tuple(dict.fromkeys(int(self.target_set.arrays["object_slot"][s]) for s in self.slots))

    def __len__(self):
        return len(self.slots)

    def __iter__(self):
        return (self.target_set.target(slot) for slot in self.slots)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return tuple(self.target_set.target(slot) for slot in self.slots[item])
        return self.target_set.target(self.slots[item])

    @property
    def objects(self):
        return tuple(self.target_set.object(slot) for slot in self.object_slots)

    @property
    def object_target_counts(self):
        """Per object of ``object_slots`` (in that order) the number of the selection's targets on it."""
        slots = self.target_set.arrays["object_slot"][np.asarray(self.slots, dtype=np.int64)]
        counts = np.bincount(slots, minlength=len(self.target_set.metadata["objects"]))
        return tuple(int(counts[slot]) for slot in self.object_slots)


@dataclass(frozen=True)
class TargetSet:
    path: Path | None
    header: ArtifactHeader
    metadata: dict
    arrays: Mapping[str, np.ndarray]
    asset_roots: Mapping[str, str]

    @classmethod
    def create(cls, metadata, arrays, *, asset_roots=None, provenance=()):
        metadata = copy.deepcopy(metadata)
        arrays = {name: np.array(value, copy=True, order="C") for name, value in arrays.items()}
        validate(metadata, arrays)
        digest = content_digest(canonical_payload(metadata, arrays))
        header = ArtifactHeader("target_set", digest, digest, tuple(copy.deepcopy(provenance)))
        for value in arrays.values():
            value.flags.writeable = False
        return cls(None, header, metadata, arrays, dict(asset_roots or {}))

    @property
    def digest(self):
        return self.header.digest

    @property
    def target_ids(self):
        return tuple(self.arrays["target_id"].tolist())

    def target(self, slot: int) -> Target:
        # target_content's values without its copy of the whole object record (only the key is kept).
        self._check_target_slot(slot)
        row = {name: self.arrays[name][slot].tolist() for name in TARGET_COLUMNS}
        key = self.metadata["objects"][int(self.arrays["object_slot"][slot])]["object_key"]
        return Target(slot, int(self.arrays["target_id"][slot]), key, tuple(row["palm_position_object_m"]),
                      tuple(row["palm_quaternion_object_xyzw"]), tuple(row["hand_q_rad"]),
                      tuple(row["rest_quaternion_xyzw"]), row["rest_height_m"], row["top_height_m"])

    def object(self, slot: int) -> TargetObject:
        content = self.object_content(slot)
        return TargetObject(slot, content["object_key"], self.resolve_asset(slot, "usd"),
                            content["usd"]["sha256"], content["scale"], content["spawn_clearance_m"], content["volume_m3"],
                            content["mass_kg"], tuple(content["center_of_mass_m"]),
                            tuple(tuple(row) for row in content["inertia_kg_m2"]),
                            self.resolve_asset(slot, "geometry"), content["geometry"]["sha256"],
                            content["scene_profile"])

    def select(self, target_ids):
        labels = normalize_labels(target_ids)
        slot_of = {label: slot for slot, label in enumerate(self.target_ids)}
        missing = [label for label in labels if label not in slot_of]
        if missing:
            raise ValueError(f"Unknown target labels{missing}; available{self.target_ids}")
        return TargetSelection(self, tuple(slot_of[label] for label in labels))

    def grasp_ids(self) -> dict[int, int]:
        """Per target id the id of the grasp it applies (the dataset build record's ``scene_cases``: a table-collision or
        rest-mode case of a parent grasp, ``original_target_id``); a target without a case record is its own grasp."""
        builds = [event for event in self.header.provenance if event.get("producer") == "target_set build"]
        formula = self.metadata["filters"].get("case_id")
        slots = REST_SLOTS
        if formula is not None:
            match = re.fullmatch(r"source_target_id\*(\d+)\+rest_index\+1", formula)
            if match is None:
                raise ValueError(f"Unknown scene-case label formula {formula!r}")
            slots = int(match[1])
        cases = {}
        for case in (case for event in builds for case in event.get("inputs", {}).get("scene_cases", ())):
            # The provenance is outside the digest; the case label (in it) and the formula (in the filters) fix the
            # mapping (Codex review 11-26).
            label, grasp, rest = int(case["target_id"]), int(case["original_target_id"]), int(case["rest_index"])
            if case_label(grasp, rest, slots) != label:
                raise ValueError(f"Scene case {label} is not case_label({grasp}, {rest})")
            cases[label] = grasp
        if formula is None:
            # A plain grasp set: every target its own grasp unless a case record says otherwise.
            return {int(label): cases.get(int(label), int(label)) for label in self.target_ids}
        # A set declaring case labels: every label decodes by the recorded stride (in the digest), whatever the
        # provenance holds (Codex r11: a missing case record silently turned a case into its own grasp); a record must
        # agree with its label's decoding.
        decoded = {}
        for label in (int(label) for label in self.target_ids):
            grasp, rest = divmod(label - 1, slots)
            if grasp < 1 or rest >= slots - 1:
                raise ValueError(f"Target {label} is no case label of {formula!r}")
            if cases.get(label, grasp) != grasp:
                raise ValueError(f"Scene case {label} records grasp {cases[label]}, its label decodes to {grasp}")
            decoded[label] = grasp
        return decoded

    def object_content(self, slot: int):
        if type(slot) is not int or not 0 <= slot < len(self.metadata["objects"]):
            raise ValueError("Unknown object slot")
        return {k: copy.deepcopy(v) for k, v in self.metadata["objects"][slot].items() if k != "slot"}

    def _check_target_slot(self, slot: int) -> None:
        if type(slot) is not int or not 0 <= slot < len(self.arrays["target_id"]):
            raise ValueError("Unknown target slot")

    def target_content(self, slot: int):
        self._check_target_slot(slot)
        return {"target_id": int(self.arrays["target_id"][slot]),
                "object": self.object_content(int(self.arrays["object_slot"][slot])),
                **{name: self.arrays[name][slot].tolist() for name in TARGET_COLUMNS}}

    def object_digest(self, slot: int):
        return content_digest(self.object_content(slot))

    def target_digest(self, slot: int):
        return content_digest(self.target_content(slot))

    def resolve_asset(self, object_slot: int, kind: str, *, asset_roots=None, verify=True):
        if kind not in ("usd", "geometry"):
            raise ValueError("Asset kind must be usd or geometry")
        spec = self.object_content(object_slot)[kind]
        if spec is None:
            raise ValueError(f"Object has no{kind} asset")
        roots = {**self.asset_roots, **dict(asset_roots or {})}
        if spec["root"] not in roots:
            raise ValueError(f"Missing explicit asset root{spec['root']!r}")
        path = (Path(roots[spec["root"]]).expanduser() / spec["path"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if verify and sha256_file(path) != spec["sha256"]:
            raise ValueError(f"Asset digest differs: {path}")
        return path

    def derived_path(self, kind: str) -> Path:
        """The set's one derived artifact of ``kind``, found by its header's kind alone: its consumer checks it once
        (derived_inputs.read_bound at a training start, read_assembled offline)."""
        if self.path is None:
            raise ValueError("Write a TargetSet before resolving its derived inputs")
        matches = []
        for sidecar in (self.path / "derived").glob("*.header.json"):
            header = ArtifactHeader.from_dict(json.loads(sidecar.read_text()))
            if header.kind == kind:
                matches.append(Path(str(sidecar).removesuffix(".header.json")))
        if len(matches) != 1:
            raise ValueError(f"TargetSet{self.path} requires one{kind} artifact; found{len(matches)}")
        return matches[0]

    def verified_derived_path(self, kind: str) -> Path:
        """derived_path with the offline check of the artifact's bytes against its header (verify_assembled): the
        offline tools' resolution."""
        from .derived_inputs import verify_assembled

        path = self.derived_path(kind)
        verify_assembled(path, kind, target_set=self.digest)
        return path

    def subset(self, target_ids, *, provenance=()):
        selection = self.select(target_ids)
        old_objects = selection.object_slots
        remap = {old: new for new, old in enumerate(old_objects)}
        metadata = copy.deepcopy(self.metadata)
        metadata["objects"] = [{**self.object_content(old), "slot": new} for new, old in enumerate(old_objects)]
        metadata["parent_digest"] = self.digest
        metadata["filters"] = {**metadata["filters"], "selected_target_ids": list(selection.target_ids)}
        arrays = {k: np.array(v[list(selection.slots)], copy=True) for k, v in self.arrays.items()}
        arrays["target_slot"] = np.arange(len(selection.slots), dtype=np.int64)
        arrays["object_slot"] = np.asarray([remap[int(v)] for v in arrays["object_slot"]], dtype=np.int64)
        events = (*self.header.provenance, *provenance)
        return TargetSet.create(metadata, arrays, asset_roots=self.asset_roots, provenance=events)

    def write(self, output: str | Path):
        validate(self.metadata, self.arrays)
        if content_digest(canonical_payload(self.metadata, self.arrays)) != self.digest:
            raise ValueError("TargetSet contents were mutated")
        output = Path(output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            existing = load(output)
            if existing.digest != self.digest:
                raise FileExistsError(f"Refusing to replace another TargetSet at{output}")
            return existing
        temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
        try:
            (temporary / "targets.npz").write_bytes(npz_bytes(self.arrays))
            (temporary / "target_set.json").write_text(json.dumps(
                {"header": self.header.to_dict(), "payload": self.metadata}, indent=2, allow_nan=False) + "\n")
            (temporary / "asset_locations.json").write_text(json.dumps(dict(self.asset_roots), indent=2) + "\n")
            os.rename(temporary, output)
        finally:
            if temporary.exists():
                import shutil
                shutil.rmtree(temporary)
        return load(output)


def resolve(name_or_path: str | Path, *, search_roots=None) -> Path:
    direct = Path(name_or_path).expanduser()
    if direct.is_dir():
        return direct.resolve()
    if direct.is_file() and direct.name == "target_set.json":
        return direct.parent.resolve()
    name = str(name_or_path)
    if "/" in name or name in ("", ".", ".."):
        raise FileNotFoundError(direct)
    validate_name(name)
    if search_roots is None:
        search_roots = (TARGET_SET_ROOT,)
    matches = [p for root in search_roots for p in Path(root).glob(name + "-*") if (p / "target_set.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"TargetSet name{name!r} needs one exact directory; found{len(matches)}")
    return matches[0].resolve()


def load(name_or_path: str | Path, *, search_roots=None, asset_roots=None) -> TargetSet:
    path = resolve(name_or_path, search_roots=search_roots)
    document = json.loads((path / "target_set.json").read_text())
    _keys(document, {"header", "payload"}, "TargetSet document")
    header = ArtifactHeader.from_dict(document["header"])
    require_kind(header, "target_set", target_set=header.digest)
    with np.load(path / "targets.npz", allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("TargetSet archive repeats a column")
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    validate(document["payload"], arrays)
    if content_digest(canonical_payload(document["payload"], arrays)) != header.digest:
        raise ValueError("TargetSet digest differs from canonical contents")
    roots_file = path / "asset_locations.json"
    roots = json.loads(roots_file.read_text()) if roots_file.exists() else {}
    if not isinstance(roots, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k,v in roots.items()):
        raise ValueError("Asset locations must map root names to filesystem paths")
    roots = {key: str((path / value).resolve()) if not Path(value).is_absolute() else value for key,value in roots.items()}
    roots.update(dict(asset_roots or {}))
    for value in arrays.values():
        value.flags.writeable = False
    return TargetSet(path, header, document["payload"], arrays, roots)


class SelectionDigests(NamedTuple):
    targets: dict[int, str]
    target_set: str


def selection_digests(target_set: TargetSet, target_ids: Sequence[int]) -> SelectionDigests:
    selection = target_set.select(target_ids)
    return SelectionDigests({label: target_set.target_digest(slot)
                             for label,slot in zip(selection.target_ids,selection.slots,strict=True)},target_set.digest)
