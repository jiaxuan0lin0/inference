"""Reference-contact tables: per target, the grasp's contacts at the target hand pose.

Source (user 11-10: "直接换成v3，统一用v3"): the v3 grasp labels (schema ``functional_grasping.grasp_labels/v2``, one
file per dataset shard, rows and contacts aligned with the dataset's; ``transport_batch`` of shape/grasp_contacts.py on
exp/hr-shape-20261109). Each dataset contact rides with its link from the pregrasp to the measured grasp joints and is
projected back onto the object surface (``contact_point_unit``, in unit-radius object coordinates: metres =
contact_point_unit x the row's ``radius_m``; ``contact_normal``).

A contact is ``validated`` exactly when the label marks it valid (``contact_valid``: the projection reached the surface,
within 5 mm outside or along a ray of at most 12 mm from inside, and the surface normal there agrees with the dataset's,
dot >= 0.5); there is no further rule (user 11-10: the earlier face rule dropped). ``finger`` is the link's finger in the
annotated hand geometry (core/sensing/data/palmar_contact_surfaces.json); links outside it (the palm) carry -1 and take no
part in the guidance. The coverage fingers are the fingers with a validated contact (11-10: at least two for every target
of sharpa_s011_contact and newton_pilot100x10).

The table is a TargetSet's derived input (``derived_input/reference_contact_table``, ``derived/reference_contacts.json``)
bound to its digest.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KIND = "derived_input/reference_contact_table"
FILE_NAME = "reference_contacts.json"
SCHEMA = "reference_contact_guidance_v1"
LABEL_SCHEMA = "functional_grasping.grasp_labels/v2"
VALIDATION = {"kind": "v3_grasp_label_contact_valid", "labels_schema": LABEL_SCHEMA}
_IDENTITY = (("palm_position_object_m", "palm_position_object_m"),
             ("palm_quaternion_object_xyzw", "palm_quaternion_object_xyzw"), ("hand_qpos_grasp_rad", "hand_q_rad"))


def provenance_sources(target_set) -> dict[int, tuple[str, int]]:
    """Target id -> (shard file, row) from the TargetSet's dataset build record (``selected_rows``)."""
    events = [event for event in target_set.header.provenance if event.get("producer") == "target_set build"]
    if len(events) != 1 or "selected_rows" not in events[0].get("inputs", {}):
        raise ValueError("The TargetSet records no dataset build rows; pass explicit sources.")
    rows = {int(item["target_id"]): (str(item["shard"]), int(item["row"])) for item in events[0]["inputs"]["selected_rows"]}
    if set(rows) != set(target_set.target_ids):
        raise ValueError("The recorded build rows do not cover exactly the TargetSet's targets.")
    return rows


def label_file(labels: Path, shard: str) -> Path:
    """The v3 label file of a dataset shard (``shard_007.npz`` -> ``grasp_labels_007.npz``)."""
    return Path(labels) / ("grasp_labels_" + shard.removeprefix("shard_"))


def build_reference_table(target_set, labels: Path, dataset: Path, *, annotation_path,
                          sources: dict | None = None) -> dict:
    """The reference-contact table of every target of ``target_set`` from the v3 label files in ``labels``.

    ``sources`` maps target id -> (dataset shard file, grasp row); by default the TargetSet's dataset build record. The
    label row's palm pose and grasp joints must equal the target's. ``dataset`` names the contact links (meta.json).
    """
    contact_links = json.loads((Path(dataset) / "meta.json").read_text())["contact_links"]
    annotation = Path(annotation_path)
    finger_of = {body["body_name"]: int(body["finger_index"]) for body in json.loads(annotation.read_text())["bodies"]}
    sources = provenance_sources(target_set) if sources is None else sources
    grouped = defaultdict(list)
    for slot, target_id in enumerate(target_set.target_ids):
        shard, row = sources[target_id]
        grouped[shard].append((slot, target_id, row))
    rows, shards = {}, {}
    for shard, members in sorted(grouped.items()):
        path = label_file(labels, shard)
        shards[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as lab:
            if str(lab["schema"]) != LABEL_SCHEMA:
                raise ValueError(f"{path.name} is not a {LABEL_SCHEMA} file.")
            offsets = lab["contact_offset"]
            for slot, target_id, i in members:
                target = target_set.target(slot)
                for key, field in _IDENTITY:
                    if not np.array_equal(lab[key][i].astype(np.float64), np.asarray(getattr(target, field), np.float64)):
                        raise ValueError(f"Target {target_id} differs from label row {path.name}:{i} ({key}).")
                radius = float(lab["radius_m"][i])  # contact_point_unit = metres / radius_m (not obj_scale)
                contacts = []
                for k in range(int(offsets[i]), int(offsets[i + 1])):
                    link = contact_links[int(lab["contact_link"][k])]
                    contacts.append({"link": link, "finger": finger_of.get(link, -1),
                                     "point_object": (lab["contact_point_unit"][k].astype(np.float64) * radius).tolist(),
                                     "normal_object": lab["contact_normal"][k].astype(np.float64).tolist(),
                                     "validated": bool(lab["contact_valid"][k])})
                fingers = sorted({c["finger"] for c in contacts if c["validated"] and c["finger"] >= 0})
                rows[target_id] = {"target_id": int(target_id),
                                   "source": {"labels": path.name, "shard": shard, "grasp_row": int(i)},
                                   "coverage_fingers": fingers, "contacts": contacts}
    return {"schema": SCHEMA, "geometry_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
            "target_set": target_set.digest, "validation": dict(VALIDATION),
            "label_shards_sha256": dict(sorted(shards.items())), "targets": [rows[t] for t in sorted(rows)]}


def write_reference_table(target_set, payload: dict, *, provenance=()) -> Path:
    """Write the table as the TargetSet's derived input (exact JSON bytes plus the bound header)."""
    from .derived_inputs import write_assembled_header

    if payload.get("target_set") != target_set.digest:
        raise ValueError("The reference table is bound to another TargetSet.")
    path = target_set.path / "derived" / FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != data:
        raise FileExistsError(f"Refusing to replace a different reference table: {path}")
    path.write_text(data)
    write_assembled_header(path, KIND, target_set=target_set.digest, provenance=provenance)
    return path


def reference_table_digest(target_set_path) -> str:
    """A TargetSet's reference table's identity without reading it: its header digest (the content digest of its bytes,
    checked offline by verify_assembled), the header bound to the TargetSet. The patch table and the contracts record
    it."""
    from .derived_inputs import read_bound
    from .target_set import load

    target_set = load(target_set_path)
    return read_bound(target_set.derived_path(KIND), KIND, target_set=target_set.digest).digest


def read_reference_table(target_set_path) -> tuple[dict, str]:
    """(payload, header digest: reference_table_digest) of a TargetSet's reference table; the header binds it to the
    TargetSet."""
    from .derived_inputs import read_bound
    from .target_set import load

    target_set = load(target_set_path)
    path = target_set.derived_path(KIND)
    header = read_bound(path, KIND, target_set=target_set.digest)
    payload = json.loads(path.read_bytes())
    if payload.get("schema") != SCHEMA or payload.get("target_set") != target_set.digest:
        raise ValueError("The reference table's schema or TargetSet binding differs.")
    return payload, header.digest


__all__ = ["FILE_NAME", "KIND", "LABEL_SCHEMA", "SCHEMA", "VALIDATION", "build_reference_table", "label_file",
           "provenance_sources", "read_reference_table", "reference_table_digest", "write_reference_table"]
