"""Build the point-token table (shape/point_tokens.py) for the objects of one or more TargetSets.

Per base object: the dataset's original FPS-ordered 2048-point cloud (merged shards' ``points``, unit scale), its
frozen per-point normal (nearest triangle of the unit-scale visual mesh, Warp's CPU BVH, outward winding normal, face
id kept) and the three prefix trees (2048 / 256 / 32, leaf 8). Checks: the registered metric cloud of every TargetSet
object equals unit x scale (float32) within 3e-8 m, every visual mesh is closed, consistently wound and has a positive
volume, and (optionally) the rows equal the 11-18 audit's bank (round4/bank.npz, canonical_normals.npz) bit for bit.

    python scripts/functional_grasping/build_point_token_table.py --target-set newton_pilot100x10_v3mass \
        --output /home/scc/pb24261876/ws/datasets/sharpa_object_point_tokens_v1/point_token_table.npz \
        --reference /home/scc/pb24261876/ws/tmp/aot-cloud-audit-M9DCxrJI/round4

Runs on a compute node (CPU only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET = Path("/home/scc/pb24261876/ws/datasets/sharpa_functional_grasp")


def unit_normals(points, vertices, faces):
    """Per point the nearest triangle of the unit visual mesh (CPU BVH) and its winding normal."""
    import warp as wp

    @wp.kernel
    def closest(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3),
                face: wp.array(dtype=wp.int32)):
        i = wp.tid()
        hit = wp.mesh_query_point_no_sign(mesh, x[i], 2.0)
        face[i] = -1
        if hit.result:
            normal[i] = wp.mesh_eval_face_normal(mesh, hit.face)
            face[i] = hit.face

    mesh = wp.Mesh(wp.array(vertices.astype(np.float32), dtype=wp.vec3, device="cpu"),
                   wp.array(faces.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"))
    normal = wp.empty(len(points), dtype=wp.vec3, device="cpu")
    face = wp.empty(len(points), dtype=wp.int32, device="cpu")
    wp.launch(closest, dim=len(points), inputs=[mesh.id, wp.array(points.astype(np.float32), dtype=wp.vec3,
                                                                    device="cpu"), normal, face], device="cpu")
    face = face.numpy().copy()
    if (face < 0).any():
        raise ValueError("A point has no nearest visual triangle.")
    return normal.numpy().copy(), face


def check_mesh(vertices, faces, name):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    direction = np.bincount(inverse.ravel(), weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    a, b, c = vertices[faces].transpose(1, 0, 2)
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    if not (np.all(counts == 2) and np.all(direction == 0) and volume > 0):
        raise ValueError(f"{name}: the visual mesh is not closed, consistently wound and positive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-set", action="append", required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="The audit directory holding bank.npz and canonical_normals.npz.")
    args = parser.parse_args()

    from manipulation.tasks.functional_grasping.core.targets.target_set import load
    from manipulation.tasks.functional_grasping.shape.point_tokens import (
        POINT_TOKEN_TABLE_SCHEMA,
        array_sha256,
        build_trees,
        file_sha256,
    )

    objects = {}
    for name in args.target_set:
        target_set = load(name)
        for entry in target_set.select(target_set.target_ids).objects:
            base = Path(entry.usd_path).stem
            objects.setdefault(base, []).append((float(entry.scale), str(entry.geometry_path), entry.object_key))
    names = sorted(objects)
    print(f"{len(names)} base objects from {args.target_set}", flush=True)

    clouds, sources = {}, []
    for path in sorted(args.dataset.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            shard_names = [str(n) for n in shard["object_name"]]
            wanted = [i for i, n in enumerate(shard_names) if n in objects and n not in clouds]
            if not wanted:
                continue
            points = shard["points"]
            for i in wanted:
                clouds[shard_names[i]] = np.array(points[i], dtype=np.float32, copy=True)
        sources.append({"shard": path.name, "sha256": file_sha256(path)})
        if len(clouds) == len(names):
            break
    missing = sorted(set(names) - set(clouds))
    if missing:
        raise ValueError(f"No dataset cloud for {missing[:5]} ({len(missing)} objects).")

    rows = {key: [] for key in ("points", "normals", "face", "order", "lower", "upper")}
    meshes, scale_error = [], 0.0
    for base in names:
        unit = clouds[base]
        if unit.shape != (2048, 3) or not np.isfinite(unit).all():
            raise ValueError(f"{base}: invalid dataset cloud.")
        mesh_digest = None
        for scale, geometry_path, key in objects[base]:
            with np.load(geometry_path) as geometry:
                metric = np.asarray(geometry["surface_points_m"], dtype=np.float32)
                vertices = np.asarray(geometry["visual_points"], dtype=np.float64)
                faces = np.asarray(geometry["visual_faces"], dtype=np.int32)
            error = float(np.abs(unit * np.float32(scale) - metric).max())
            if error >= 3e-8:
                raise ValueError(f"{key}: registered cloud differs from unit x scale by {error:.3g} m.")
            scale_error = max(scale_error, error)
            digest = array_sha256(np.concatenate((vertices.astype(np.float32).ravel().view(np.uint8),
                                                  faces.ravel().view(np.uint8))))
            if mesh_digest not in (None, digest):
                raise ValueError(f"{base}: its registrations carry different visual meshes.")
            mesh_digest = digest
        check_mesh(vertices, faces, base)
        normal, face = unit_normals(unit, vertices.astype(np.float32), faces)
        order, lower, upper = build_trees(unit)
        for key, value in zip(rows, (unit, normal, face, order, lower, upper)):
            rows[key].append(value)
        meshes.append(mesh_digest)
    arrays = {key: np.stack(value) for key, value in rows.items()}
    arrays["normals"] = arrays["normals"].astype(np.float32)

    verification = {"registered_cloud_max_error_m": scale_error}
    if args.reference is not None:
        bank = np.load(args.reference / "bank.npz")
        canonical = np.load(args.reference / "canonical_normals.npz")
        listed = [line.split(",") for line in (args.reference / "objects.csv").read_text().splitlines()[1:]]
        bank_row = {}
        for index, fields in enumerate(listed):
            bank_row.setdefault(fields[2], index)
        compared, mismatches = 0, {key: 0 for key in ("points", "normals", "face", "order", "lower", "upper")}
        for row, base in enumerate(names):
            if base not in bank_row:
                continue
            compared += 1
            j = bank_row[base]
            reference = {"points": bank["points"][j], "normals": canonical["normals"][j], "face": canonical["face"][j],
                         "order": bank["order"][j], "lower": bank["lower"][j], "upper": bank["upper"][j]}
            for key, value in reference.items():
                mismatches[key] += int(not np.array_equal(arrays[key][row], value))
        verification["audit_bank"] = {"objects_compared": compared, "objects_differing": mismatches,
                                      "bank_sha256": file_sha256(args.reference / "bank.npz"),
                                      "normals_sha256": file_sha256(args.reference / "canonical_normals.npz")}
        print("audit bank comparison", verification["audit_bank"], flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial.npz")
    np.savez(partial, schema=np.asarray(POINT_TOKEN_TABLE_SCHEMA), names=np.asarray(names), **arrays,
             mesh_sha256=np.asarray(meshes))
    partial.replace(args.output)
    record = {"schema": POINT_TOKEN_TABLE_SCHEMA, "objects": len(names), "sha256": file_sha256(args.output),
              "points_sha256": array_sha256(arrays["points"]), "normals_sha256": array_sha256(arrays["normals"]),
              "target_sets": args.target_set, "dataset": str(args.dataset), "dataset_shards": sources,
              "levels": [2048, 256, 32], "neighbours": 8, "normal": "nearest unit visual triangle (Warp CPU BVH, "
              "mesh_query_point_no_sign), its winding normal, face id kept", "verification": verification}
    args.output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "dataset_shards"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
