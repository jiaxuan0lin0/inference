"""Per-object/target derived-input cache with native headers and lossless historical assembly."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..artifacts import ArtifactHeader, content_digest, read_bound_sidecar, read_sidecar, require_kind, write_sidecar
from .target_set import TargetSet, _digest_text, _keys, npz_bytes, sha256_file

# The array files a training start maps in place (stored_arrays.py; uncompressed .npz): the arm start table's and the
# grasp-height table's per-target contiguous columns, the hand-patch arrays and the two way tables. Their header digest
# is the sha256 of the file's bytes (streamed by the offline check; the others' content_digest of the bytes holds them
# in memory as text). "derived_input/arm_start_table" stays the arm start generator's per-target cache kind.
FILE_DIGEST_KINDS = ("derived_input/arm_start_columns", "derived_input/arm_grasp_height_columns",
                     "derived_input/reference_contact_patch_arrays", "derived_input/hand_node_way_table",
                     "derived_input/hand_tip_way_table")
KINDS = ("derived_input/geometry", "derived_input/settled_pose_bank", "derived_input/wrap_start_table",
         "derived_input/search_start_table", "derived_input/table_feasibility",
         "derived_input/reference_contact_table", "derived_input/arm_start_table", *FILE_DIGEST_KINDS)


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def input_digest(kind, inputs, parameters):
    if kind not in KINDS:
        raise ValueError(f"Unsupported derived kind{kind!r}")
    return content_digest({"kind": kind, "inputs": inputs, "parameters": parameters})


@dataclass(frozen=True)
class CacheEntry:
    kind: str
    key: str
    path: Path
    header: ArtifactHeader
    inputs: dict
    parameters: dict
    suffix: str
    data: bytes


class DerivedCache:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()

    def _path(self, kind, key):
        if kind not in KINDS:
            raise ValueError("Unsupported derived kind")
        _digest_text(key, "cache input digest")
        return self.root / kind.split("/", 1)[1] / key

    def get(self, kind, key):
        path = self._path(kind, key)
        doc = json.loads((path / "entry.json").read_text())
        _keys(doc, {"header", "inputs", "parameters", "suffix", "input_digest"}, "cache entry")
        if doc["suffix"] not in (".npz", ".json", ".bin"):
            raise ValueError("Unsupported cache payload format")
        if doc["input_digest"] != key or input_digest(kind, doc["inputs"], doc["parameters"]) != key:
            raise ValueError("Cache input identity differs")
        data = (path / ("payload" + doc["suffix"])).read_bytes()
        header = ArtifactHeader.from_dict(doc["header"])
        require_kind(header, kind)
        if header.target_set is not None:
            raise ValueError("Reusable per-component cache entries must not bind a whole target set")
        payload = {"inputs": doc["inputs"], "parameters": doc["parameters"], "suffix": doc["suffix"], "data": data}
        if content_digest(payload) != header.digest:
            raise ValueError("Cached payload digest differs")
        return CacheEntry(kind, key, path, header, doc["inputs"], doc["parameters"], doc["suffix"], data)

    def put(self, kind, *, inputs, parameters, data: bytes, suffix=".bin", provenance=()):
        if not isinstance(data, bytes) or suffix not in (".npz", ".json", ".bin"):
            raise ValueError("Cache requires bytes and a supported suffix")
        key = input_digest(kind, inputs, parameters)
        path = self._path(kind, key)
        payload = {"inputs": inputs, "parameters": parameters, "suffix": suffix, "data": data}
        digest = content_digest(payload)
        if path.exists():
            existing = self.get(kind, key)
            if existing.header.digest != digest:
                raise ValueError("Same derived inputs produced different output; refusing to overwrite")
            return existing
        header = ArtifactHeader(kind, digest, None, tuple(copy.deepcopy(provenance)))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix="." + key + "-", dir=path.parent))
        try:
            (temporary / ("payload" + suffix)).write_bytes(data)
            (temporary / "entry.json").write_text(json.dumps({
                "header": header.to_dict(), "inputs": inputs, "parameters": parameters,
                "suffix": suffix, "input_digest": key}, indent=2, allow_nan=False) + "\n")
            os.rename(temporary, path)
        finally:
            if temporary.exists():
                import shutil
                shutil.rmtree(temporary)
        return self.get(kind, key)


def _decode(kind, data):
    if kind == "derived_input/search_start_table":
        doc = json.loads(data)
        if doc.get("schema") != "search_start_table" or not isinstance(doc.get("starts"), list):
            raise ValueError("Source is not a search start table")
        pieces = {}
        for row in doc["starts"]:
            label = row.get("target_id")
            if type(label) is not int or label <= 0 or label in pieces:
                raise ValueError("Search table has invalid or repeated target labels")
            pieces[label] = _json_bytes(row)
        return doc, pieces, ".json", "target"
    if kind not in ("derived_input/settled_pose_bank", "derived_input/wrap_start_table"):
        raise ValueError("Historical assembly supports settled/wrap/search; use component cache for other builders")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            raise ValueError("Historical table has no metadata")
        meta = json.loads(str(archive["metadata"].item()))
        pieces = {}
        if kind == "derived_input/settled_pose_bank":
            if meta.get("schema") != "settled_object_pose_bank":
                raise ValueError("Source is not a settled pose bank")
            for key in archive.files:
                if key == "metadata":
                    continue
                if not key.endswith("_quaternion_xyzw"):
                    raise ValueError("Unknown settled bank column")
                value = archive[key]
                if value.ndim != 2 or value.shape[1] != 4 or not np.isfinite(value).all():
                    raise ValueError("Malformed settled orientations")
                pieces[key.removesuffix("_quaternion_xyzw")] = npz_bytes({key: value})
            return meta, pieces, ".npz", "object"
        if meta.get("schema") != "wrap_start_table":
            raise ValueError("Source is not a wrap start table")
        labels = meta.get("target_ids")
        if not isinstance(labels, list) or any(type(v) is not int or v <= 0 for v in labels) or len(set(labels)) != len(labels):
            raise ValueError("Wrap table has invalid target labels")
        expected = {"metadata"}
        for label in labels:
            names = (f"t{label}_bank_index", f"t{label}_level")
            expected.update(names)
            index, level = (archive[name] for name in names)
            if index.ndim != 1 or level.shape != index.shape or index.dtype.kind not in "iu" or not np.isfinite(level).all() or np.any(index < -1):
                raise ValueError("Malformed wrap rows")
            pieces[label] = npz_bytes(dict(zip(names, (index, level))))
        if set(archive.files) != expected:
            raise ValueError("Wrap table has unknown or missing target columns")
        return meta, pieces, ".npz", "target"


def _members(target_set, scope):
    if scope == "object":
        return [(obj["object_key"], target_set.object_content(i)) for i,obj in enumerate(target_set.metadata["objects"])]
    return [(label, target_set.target_content(i)) for i,label in enumerate(target_set.target_ids)]


def _recorded_inputs(kind, metadata):
    """Keep builder controls and upstream content identities; paths and output summaries are provenance."""
    if kind == "derived_input/settled_pose_bank":
        names = ("schema", "version", "drop", "steps", "step_dt_s", "seed", "max_speed_m_s", "max_spin_rad_s", "frame")
        dependencies = {}
    elif kind == "derived_input/wrap_start_table":
        names = ("schema", "version", "generator", "start")
        dependencies = {"settled_pose_bank_sha256": metadata["object_settled_pose_sha256"]}
        _digest_text(dependencies["settled_pose_bank_sha256"], "source settled pose bank")
    else:
        names = ("schema", "version", "kind", "scales", "acceptance")
        dependencies = {"dataset_metadata_sha256": metadata["dataset"]["meta_sha256"]}
        _digest_text(dependencies["dataset_metadata_sha256"], "source dataset metadata")
    if any(name not in metadata for name in names):
        raise ValueError("Historical derived source lacks recorded builder parameters")
    return dependencies, {name: copy.deepcopy(metadata[name]) for name in names}


def import_derived(source, target_set: TargetSet, *, kind, cache: DerivedCache, output, parameters=None):
    """Split all logical entries; retain exact source wire format to avoid NPZ/JSON serialization drift."""
    data = Path(source).read_bytes()
    metadata, pieces, suffix, scope = _decode(kind, data)
    dependencies, recorded = _recorded_inputs(kind, metadata)
    parameters = {"import_schema": 1, "recorded_builder": recorded, "explicit": copy.deepcopy(parameters or {})}
    members = _members(target_set, scope)
    if set(label for label,_ in members) != set(pieces):
        raise ValueError("Derived source members do not exactly match the supplied TargetSet")
    entries = []
    for label, content in members:
        entry = cache.put(kind, inputs={scope: content, "dependencies": dependencies}, parameters=parameters,
                          data=pieces[label], suffix=suffix,
                          provenance=[{"producer":"target_set derive import","inputs":{"source_sha256":hashlib.sha256(data).hexdigest()},
                                       "parameters":parameters}])
        entries.append({"label": label, "key": entry.key, "content_digest": content_digest(content)})
    payload = {"kind": kind, "scope": scope, "target_set": target_set.digest, "parameters": parameters,
               "dependencies": dependencies,
               "entries": entries, "original_entries": entries,
               "metadata": metadata, "suffix": suffix, "wire_sha256": hashlib.sha256(data).hexdigest()}
    return _write_bundle(Path(output), payload, data)


def _write_bundle(output, payload, wire):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite derived bundle{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        header = ArtifactHeader(payload["kind"], content_digest(payload), payload["target_set"],
                                ({"producer":"target_set derive bundle","inputs":{"wire_sha256":payload["wire_sha256"]},"parameters":payload["parameters"]},))
        (temporary / "bundle.json").write_text(json.dumps({"header":header.to_dict(),"payload":payload},indent=2,allow_nan=False)+"\n")
        (temporary / "wire_template.bin").write_bytes(wire)
        os.rename(temporary, output)
    finally:
        if temporary.exists():
            import shutil
            shutil.rmtree(temporary)
    return output


def _read_bundle(path, target_set):
    path = Path(path)
    doc = json.loads((path / "bundle.json").read_text())
    _keys(doc, {"header","payload"}, "derived bundle")
    payload = doc["payload"]
    header = ArtifactHeader.from_dict(doc["header"])
    require_kind(header, payload["kind"], target_set=target_set.digest)
    if payload["target_set"] != target_set.digest or content_digest(payload) != header.digest:
        raise ValueError("Derived bundle digest or target binding differs")
    wire = (path / "wire_template.bin").read_bytes()
    if hashlib.sha256(wire).hexdigest() != payload["wire_sha256"]:
        raise ValueError("Lossless wire template digest differs")
    expected = _members(target_set, payload["scope"])
    if len(expected) != len(payload["entries"]):
        raise ValueError("Derived bundle member count differs")
    for (label,content),entry in zip(expected,payload["entries"],strict=True):
        if entry["label"] != label or entry["content_digest"] != content_digest(content):
            raise ValueError("Derived bundle member order/content differs")
        if input_digest(payload["kind"],{payload["scope"]:content,"dependencies":payload["dependencies"]},payload["parameters"]) != entry["key"]:
            raise ValueError("Derived cache key differs from actual target/object inputs")
    return payload,wire


def subset_bundle(parent_bundle, parent: TargetSet, subset: TargetSet, *, output, kind=None):
    payload,wire = _read_bundle(parent_bundle,parent)
    if kind is not None and payload["kind"] != kind:
        raise ValueError("Requested derived kind differs from parent bundle")
    if subset.metadata["parent_digest"] != parent.digest:
        raise ValueError("Subset must record the supplied parent TargetSet")
    old = {entry["label"]:entry for entry in payload["entries"]}
    entries = []
    for label,content in _members(subset,payload["scope"]):
        if label not in old or content_digest(content) != old[label]["content_digest"]:
            raise ValueError("Subset changed a parent component")
        entries.append(copy.deepcopy(old[label]))
    payload = {**copy.deepcopy(payload),"target_set":subset.digest,"entries":entries}
    return _write_bundle(Path(output),payload,wire)


def assemble(bundle, target_set: TargetSet, *, cache: DerivedCache, output, settled_pose_bank=None):
    payload,wire = _read_bundle(bundle,target_set)
    kind = payload["kind"]
    original_meta, original_pieces, _, _ = _decode(kind,wire)
    bank_sha256 = None
    if settled_pose_bank is not None:
        if kind != "derived_input/wrap_start_table":
            raise ValueError("A settled-pose bank dependency is only valid for wrap starts")
        bank_header, bank_data = read_assembled(settled_pose_bank, "derived_input/settled_pose_bank", target_set=target_set.digest)
        bank_sha256 = hashlib.sha256(bank_data).hexdigest()
        if payload["entries"] == payload["original_entries"]:
            if bank_sha256 != payload["dependencies"]["settled_pose_bank_sha256"]:
                raise ValueError("Full-set bank must match the original wrap generation byte for byte")
        else:
            origins = [event.get("inputs", {}).get("source_wire_sha256")
                       for event in bank_header.provenance if event.get("producer") == "target_set derive assemble"]
            if origins != [payload["dependencies"]["settled_pose_bank_sha256"]]:
                raise ValueError("Subset bank must preserve the original wrap generation's pose rows")
    if kind == "derived_input/wrap_start_table" and payload["entries"] != payload["original_entries"] and bank_sha256 is None:
        raise ValueError("Subset wrap starts require their assembled settled-pose bank")
    components = []
    for item in payload["entries"]:
        entry = cache.get(kind,item["key"])
        if entry.data != original_pieces[item["label"]]:
            raise ValueError("Cached component differs from its lossless source profile")
        components.append(entry)
    if payload["entries"] == payload["original_entries"] and (bank_sha256 is None or bank_sha256 == original_meta["object_settled_pose_sha256"]):
        data = wire
    elif kind == "derived_input/search_start_table":
        metadata = copy.deepcopy(original_meta)
        metadata["starts"] = [json.loads(entry.data) for entry in components]
        data = _json_bytes(metadata)
    else:
        metadata = copy.deepcopy(original_meta)
        if bank_sha256 is not None:
            metadata["object_settled_pose_sha256"] = bank_sha256
        labels = [entry["label"] for entry in payload["entries"]]
        if payload["scope"] == "target":
            metadata["target_ids"] = labels
            if "summary" in metadata:
                metadata["summary"] = {str(label):metadata["summary"][str(label)] for label in labels if str(label) in metadata["summary"]}
        elif "counts" in metadata:
            metadata["counts"] = {label:metadata["counts"][label] for label in labels if label in metadata["counts"]}
        arrays = {"metadata":np.array(json.dumps(metadata,sort_keys=True,separators=(",",":")))}
        for entry in components:
            with np.load(io.BytesIO(entry.data),allow_pickle=False) as archive:
                for name in archive.files:
                    if name in arrays:
                        raise ValueError("Duplicate assembled component")
                    arrays[name] = archive[name]
        data = npz_bytes(arrays)
    output = Path(output)
    if output.exists() and output.read_bytes() != data:
        raise FileExistsError(f"Refusing to replace another derived artifact at{output}")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(data)
    header = ArtifactHeader(kind,content_digest({"data":data}),target_set.digest,
        ({"producer":"target_set derive assemble","inputs":{"components":[entry.key for entry in components],
           "source_wire_sha256":payload["wire_sha256"]},
          "parameters":payload["parameters"]},))
    write_sidecar(output,header)
    return header


def read_assembled(path, kind, *, target_set):
    """The offline check of an artifact read whole (producers, tools): the header's binding and its digest of the bytes
    (an array file of FILE_DIGEST_KINDS: verify_assembled)."""
    if kind in FILE_DIGEST_KINDS:
        raise ValueError(f"A {kind} file is checked in place (verify_assembled), not read whole")
    data = Path(path).read_bytes()
    header = read_sidecar(path,kind,{"data":data},target_set=target_set)
    return header,data


def assembled_digest(path, kind) -> str:
    """The header digest of an assembled artifact's bytes: the file's sha256 for FILE_DIGEST_KINDS, else their
    content_digest."""
    if kind in FILE_DIGEST_KINDS:
        return sha256_file(path)
    return content_digest({"data": Path(path).read_bytes()})


def verify_assembled(path, kind, *, target_set) -> ArtifactHeader:
    """The offline check (check_target_set, publish): the header's kind and TargetSet binding and its digest of the
    file's bytes."""
    header = read_bound(path, kind, target_set=target_set)
    if header.digest != assembled_digest(path, kind):
        raise ValueError(f"Artifact digest differs from the payload: {path}")
    return header


def read_bound(path, kind, *, target_set) -> ArtifactHeader:
    """A training start's check of an assembled artifact: its header's kind and TargetSet binding (a file of another kind
    or set still fails), not the digest of its bytes - that stays with the offline check (verify_assembled)."""
    if kind not in KINDS:
        raise ValueError("Unsupported derived kind")
    _digest_text(target_set, "TargetSet digest")
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return read_bound_sidecar(path, kind, target_set=target_set)


def write_assembled_header(path, kind, *, target_set, provenance=()):
    """Bind a tool's exact output bytes to its native artifact kind and TargetSet."""
    if kind not in KINDS:
        raise ValueError("Unsupported derived kind")
    _digest_text(target_set, "TargetSet digest")
    header = ArtifactHeader(kind, assembled_digest(path, kind), target_set, tuple(copy.deepcopy(provenance)))
    write_sidecar(path, header)
    return header
