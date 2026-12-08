from __future__ import annotations

import hashlib
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import warp as wp

from manipulation.tensor_rows import fill_rows, row_index

from manipulation.tasks.functional_grasping.core.sensing.palmar_contract import (
    PALMAR_ACCEPTED_SURFACE_LABELS,
    PALMAR_ANNOTATION_SCHEMA_VERSION,
    PALMAR_ANNOTATION_SHA256,
    PALMAR_BOUNDARY_TOLERANCE_M,
    PALMAR_NORMAL_AGREEMENT_MIN,
    PALMAR_SOURCE_ANNOTATION_SHA256,
)

"""Object support on reviewed inner and side surfaces of the whole finger.

The authored labels describe the actual cooked PhysX collision hulls.  This
module only locates a contact on those labelled surfaces; it does not infer
anatomical sides from a normal axis, a bounding box, or a fingertip sensor.
The caller captures body poses before integration and samples the matching
raw contacts after that physics step.  Quaternions are XYZW throughout.
"""


ANNOTATION_PATH = Path(__file__).resolve().parent / "data" / "palmar_contact_surfaces.json"


_MESH_DIRECTORY = Path(__file__).resolve().parents[5] / "assets/sharpa_wave/wave_01/right_sharpa_wave/meshes"


LABEL_NAMES = ("palmar", "dorsal", "side", "unknown")

PALMAR, DORSAL, SIDE, UNKNOWN = range(4)


_NORMAL_AGREEMENT_MIN = wp.constant(PALMAR_NORMAL_AGREEMENT_MIN)


_FingerForces = wp.types.vector(length=5, dtype=wp.float32)


@dataclass(frozen=True)
class BodyBinding:
    body_name: str
    sensor_name: str
    mesh: str
    finger_index: int


@dataclass(frozen=True)
class AnnotationGeometry:
    bodies: tuple[BodyBinding, ...]
    triangles: np.ndarray
    normals: np.ndarray
    labels: np.ndarray
    mesh_ranges: dict[str, tuple[int, int]]
    schema_version: int
    source_annotation_sha256: str
    annotation_sha256: str


@lru_cache(maxsize=4)
def load_annotation_geometry(
    annotation_path: str = str(ANNOTATION_PATH), mesh_directory: str = str(_MESH_DIRECTORY)
) -> AnnotationGeometry:
    """Verify sources and load exactly the reviewed face labels, once per process."""
    raw = Path(annotation_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PALMAR_ANNOTATION_SHA256:
        raise ValueError("Palmar annotation changed without updating its reviewed contact contract")
    payload = json.loads(raw)
    if payload.get("schema_version") != PALMAR_ANNOTATION_SCHEMA_VERSION or payload.get("finger_order") != ["thumb", "index", "middle", "ring", "pinky"]:
        raise ValueError("Unsupported palmar annotation schema or finger order")
    if payload.get("source_annotation_sha256") != PALMAR_SOURCE_ANNOTATION_SHA256:
        raise ValueError("Palmar annotation does not match the reviewed source")
    triangles, normals, labels, ranges = [], [], [], {}
    offset = 0
    for name, record in payload["meshes"].items():
        actual_sha = hashlib.sha256((Path(mesh_directory) / name).read_bytes()).hexdigest()
        if actual_sha != record["mesh_sha256"]:
            raise ValueError(f"Palmar source geometry changed: {name}; review its surfaces again")
        vertices = np.asarray(record["vertices_local"], dtype=np.float32)
        faces = np.asarray(record["faces"], dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError(f"Invalid vertices in palmar annotation: {name}")
        if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError(f"Invalid faces in palmar annotation: {name}")
        face_labels = record["face_labels"]
        if len(face_labels) != len(faces) or any(label not in LABEL_NAMES for label in face_labels):
            raise ValueError(f"Every collision face needs an explicit reviewed label: {name}")
        polygon_ids = record["face_polygon_ids"]
        planes = {int(p["id"]): p["plane"] for p in record["polygons"]}
        if len(polygon_ids) != len(faces) or any(int(i) not in planes for i in polygon_ids):
            raise ValueError(f"Missing cooked collision polygon plane: {name}")
        face_normals = np.asarray([planes[int(i)][:3] for i in polygon_ids], dtype=np.float32)
        lengths = np.linalg.norm(face_normals, axis=1)
        if not np.isfinite(face_normals).all() or np.any(lengths < 1e-12):
            raise ValueError(f"Invalid cooked collision polygon plane: {name}")
        face_normals /= lengths[:, None]
        tri = vertices[faces]
        if np.any(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) < 1e-14):
            raise ValueError(f"Degenerate annotated collision triangle: {name}")
        if np.any(np.sum(face_normals * (tri.mean(axis=1) - vertices.mean(axis=0)), axis=1) <= 0):
            raise ValueError(f"Cooked collision normal must point outward: {name}")
        triangles.append(tri)
        normals.append(face_normals)
        labels.extend(LABEL_NAMES.index(label) for label in face_labels)
        ranges[name] = (offset, len(faces))
        offset += len(faces)
    bodies = tuple(BodyBinding(**record) for record in payload["bodies"])
    if len(bodies) != 25 or len({b.body_name for b in bodies}) != 25 or len({b.sensor_name for b in bodies}) != 25:
        raise ValueError("Palmar annotation must cover the 25 distinct finger collision bodies")
    for body in bodies:
        if body.mesh not in ranges or body.finger_index not in range(5) or "hand_C_MC" in body.body_name:
            raise ValueError(f"Invalid finger binding: {body}")
        if not body.body_name.startswith(f"right_{payload['finger_order'][body.finger_index]}_"):
            raise ValueError(f"Incorrect finger grouping: {body}")
    return AnnotationGeometry(bodies, np.concatenate(triangles), np.concatenate(normals),
                              np.asarray(labels, dtype=np.int32), ranges, payload["schema_version"],
                              payload["source_annotation_sha256"], hashlib.sha256(raw).hexdigest())


@wp.func
def _closest_triangle_point(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Ericson's Voronoi-region test includes edges and vertices, not just the
    # supporting plane (which would accept unrelated neighbouring polygons).
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab
    cp = p - c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denom = 1.0 / (va + vb + vc)
    return a + (vb * denom) * ab + (vc * denom) * ac


@wp.struct
class Projection:
    label: int
    distance: float
    normal_agreement: float


@wp.func
def _project_point(
    point: wp.vec3, outward: wp.vec3, triangles: wp.array2d(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3), labels: wp.array(dtype=int),
    start: int, count: int, boundary_tolerance: float,
):
    result = Projection()
    result.label = 3
    result.distance = wp.inf
    result.normal_agreement = 0.0
    norm = wp.length(outward)
    if not wp.isfinite(point[0]) or not wp.isfinite(point[1]) or not wp.isfinite(point[2]) or not wp.isfinite(norm) or norm < 1.0e-12:
        return result
    best = float(wp.inf)
    best_face = int(-1)
    by_label = wp.vec4(wp.inf, wp.inf, wp.inf, wp.inf)
    compatible_by_label = wp.vec4(wp.inf, wp.inf, wp.inf, wp.inf)
    compatible_agreement = wp.vec4(0.0, 0.0, 0.0, 0.0)
    unit_outward = outward / norm
    for face in range(start, start + count):
        closest = _closest_triangle_point(point, triangles[face, 0], triangles[face, 1], triangles[face, 2])
        delta = closest - point
        distance_sq = wp.dot(delta, delta)
        label = labels[face]
        by_label[label] = wp.min(by_label[label], distance_sq)
        normal_agreement = wp.dot(unit_outward, normals[face])
        if normal_agreement > _NORMAL_AGREEMENT_MIN and distance_sq < compatible_by_label[label]:
            compatible_by_label[label] = distance_sq
            compatible_agreement[label] = normal_agreement
        if distance_sq < best:
            best = distance_sq
            best_face = face
    if best_face >= 0:
        result.distance = wp.sqrt(best)
        result.normal_agreement = wp.dot(unit_outward, normals[best_face])
        chosen_label = labels[best_face]
        ambiguous = bool(False)
        for label in range(4):
            if label != chosen_label and wp.sqrt(by_label[label]) <= result.distance + boundary_tolerance:
                ambiguous = True
        # Labels here are acceptance regions: inner and side faces share one
        # region, so their common edges are valid support too.
        # A convex edge or vertex has several equally valid outward planes.
        # Arbitrarily selecting one nearest triangle makes support flicker with
        # float rounding. Preserve cross-label exclusion, but accept a shared
        # same-label surface if any nearby plane agrees with the measured force.
        if not ambiguous and wp.sqrt(compatible_by_label[chosen_label]) <= result.distance + boundary_tolerance:
            result.label = chosen_label
            result.normal_agreement = compatible_agreement[chosen_label]
    return result


@wp.kernel
def _classify_local_kernel(
    points: wp.array(dtype=wp.vec3), outward: wp.array(dtype=wp.vec3),
    triangles: wp.array2d(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), labels: wp.array(dtype=int),
    start: int, count: int, tolerance: float,
    classifications: wp.array(dtype=int), distances: wp.array(dtype=float), agreements: wp.array(dtype=float),
):
    i = wp.tid()
    result = _project_point(points[i], outward[i], triangles, normals, labels, start, count, tolerance)
    classifications[i] = result.label
    distances[i] = result.distance
    agreements[i] = result.normal_agreement


@wp.kernel
def _classify_points_kernel(
    points: wp.array(dtype=wp.vec3), outward: wp.array(dtype=wp.vec3), starts: wp.array(dtype=int),
    counts: wp.array(dtype=int), triangles: wp.array2d(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
    labels: wp.array(dtype=int), tolerance: float, classifications: wp.array(dtype=int),
):
    i = wp.tid()
    result = _project_point(points[i], outward[i], triangles, normals, labels, starts[i], counts[i], tolerance)
    classifications[i] = result.label


@wp.struct
class ContactBuffers:
    force: wp.array2d(dtype=float)
    points: wp.array2d(dtype=float)
    normals: wp.array2d(dtype=float)
    counts: wp.array2d(dtype=wp.uint32)
    starts: wp.array2d(dtype=wp.uint32)
    capacity: int
    # Row of environment 0 in counts/starts: 0 for a single-body view, body
    # slot * num_envs in a combined body-major hand view.
    row_offset: int
    body_id: int
    finger_id: int
    face_start: int
    face_count: int


@wp.func
def _object_rotation(object_poses: wp.array2d(dtype=float), env: int):
    """The object's unit rotation at the contact sample (identity and invalid when its quaternion is not usable)."""
    rotation = wp.quat(object_poses[env, 3], object_poses[env, 4], object_poses[env, 5], object_poses[env, 6])
    norm = wp.length(rotation)
    if not wp.isfinite(norm) or norm < 1.0e-12:
        return wp.quat_identity()
    return rotation / norm


@wp.func
def _object_pose_valid(object_poses: wp.array2d(dtype=float), env: int):
    rotation = wp.quat(object_poses[env, 3], object_poses[env, 4], object_poses[env, 5], object_poses[env, 6])
    norm = wp.length(rotation)
    return wp.isfinite(norm) and norm >= 1.0e-12


@wp.func
def _object_position_valid(object_poses: wp.array2d(dtype=float), env: int):
    return wp.isfinite(object_poses[env, 0]) and wp.isfinite(object_poses[env, 1]) and wp.isfinite(object_poses[env, 2])


@wp.kernel
def _sample_contacts_kernel(
    sensors: wp.array(dtype=ContactBuffers), poses: wp.array3d(dtype=float),
    triangles: wp.array2d(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), labels: wp.array(dtype=int),
    boundary_tolerance: float,
    object_poses: wp.array2d(dtype=float), reference_slots: wp.array(dtype=int),
    reference_normals: wp.array2d(dtype=wp.vec3), reference_fingers: wp.array2d(dtype=int),
    reference_points: wp.array2d(dtype=wp.vec3), sides_bound: int, side_offset: float, side_cos: float,
    body_forces: wp.array2d(dtype=float), loaded: wp.array2d(dtype=int), unknown: wp.array2d(dtype=int),
    occupancy: wp.array(dtype=int), health_flags: wp.array(dtype=int), body_directions: wp.array2d(dtype=float),
    body_matched: wp.array2d(dtype=float), body_wrong: wp.array2d(dtype=float),
):
    env, link = wp.tid()
    sensor = sensors[link]
    body_forces[env, link] = 0.0
    body_directions[env, link] = 0.0
    body_matched[env, link] = 0.0
    body_wrong[env, link] = 0.0
    loaded[env, link] = 0
    unknown[env, link] = 0
    valid = bool(True)
    # Capacity belongs to the whole contact view, including Table contacts.
    # Saturation is checked after the global count reduction in the next kernel.
    row = sensor.row_offset + env
    for partner in range(2):
        partner_count = int(sensor.counts[row, partner])
        partner_start = int(sensor.starts[row, partner])
        if partner_count < 0 or partner_count > sensor.capacity or (partner_count > 0 and (partner_start < 0 or partner_start > sensor.capacity - partner_count)):
            wp.atomic_or(health_flags, link, 1)
            valid = False
        wp.atomic_add(occupancy, link, wp.max(partner_count, 0))
    if not valid:
        return
    object_count = int(sensor.counts[row, 0])
    object_start = int(sensor.starts[row, 0])
    if object_count == 0:
        return
    body = sensor.body_id
    position = wp.vec3(poses[env, body, 0], poses[env, body, 1], poses[env, body, 2])
    rotation = wp.quat(poses[env, body, 3], poses[env, body, 4], poses[env, body, 5], poses[env, body, 6])
    rotation_norm = wp.length(rotation)
    if not wp.isfinite(rotation_norm) or rotation_norm < 1.0e-12:
        wp.atomic_or(health_flags, link, 4)
        return
    rotation = rotation / rotation_norm
    # The direction score's reference rows (reference_direction.py): this env's target row, the rows of this finger.
    object_rotation = _object_rotation(object_poses, env)
    direct = _object_pose_valid(object_poses, env)
    slot = reference_slots[env]
    # The reference side of the same contacts (reference_direction.py, the side-realized witnesses): bound rows and a
    # usable object pose, its position included (otherwise no load is side-matched: the witnesses fail closed).
    sided = sides_bound != 0 and direct and _object_position_valid(object_poses, env)
    object_position = wp.vec3(0.0, 0.0, 0.0)
    if sided:
        object_position = wp.vec3(object_poses[env, 0], object_poses[env, 1], object_poses[env, 2])
    force_sum = float(0.0)
    direction_sum = float(0.0)
    matched_sum = float(0.0)
    wrong_sum = float(0.0)
    loaded_count, unknown_count = int(0), int(0)
    for index in range(object_start, object_start + object_count):
        scalar = sensor.force[index, 0]
        raw_normal = wp.vec3(sensor.normals[index, 0], sensor.normals[index, 1], sensor.normals[index, 2])
        load = wp.abs(scalar) * wp.length(raw_normal)
        if wp.isfinite(load) and load > 1.0e-6:
            loaded_count += 1
            point_w = wp.vec3(sensor.points[index, 0], sensor.points[index, 1], sensor.points[index, 2])
            # Raw fn is signed. fn * normal is the force on this finger;
            # the geometric outward normal points against that force.
            outward_w = raw_normal * (-scalar / load)
            point = wp.quat_rotate_inv(rotation, point_w - position)
            outward = wp.quat_rotate_inv(rotation, outward_w)
            result = _project_point(point, outward, triangles, normals, labels,
                                    sensor.face_start, sensor.face_count, boundary_tolerance)
            if result.label == 0:
                force_sum += load
                if direct:
                    # The hand's outward normal is the push on the object; against each reference row's inward
                    # normal -n_r of this finger, the best row (no maximum over contacts: their loads weight them).
                    push = wp.quat_rotate_inv(object_rotation, outward_w)
                    best = float(-2.0)
                    # The side test's offset from the row nearest in position (object frame, the same rows).
                    contact_o = wp.quat_rotate_inv(object_rotation, point_w - object_position)
                    nearest = float(wp.inf)
                    offset = float(0.0)
                    for row in range(reference_fingers.shape[1]):
                        if reference_fingers[slot, row] == sensor.finger_id:
                            best = wp.max(best, -wp.dot(push, reference_normals[slot, row]))
                            if sided:
                                delta = contact_o - reference_points[slot, row]
                                distance_sq = wp.dot(delta, delta)
                                if distance_sq < nearest:
                                    nearest = distance_sq
                                    offset = wp.dot(delta, reference_normals[slot, row])
                    if best > -2.0:
                        direction_sum += load * best
                        if sided:
                            # best = max_r nu . n_r with nu = -push the object's outward normal at the contact: the
                            # contact is on the wrong side iff it lies more than side_offset behind the nearest row's
                            # face AND its normal is more than the cone angle from every row normal of the finger.
                            if offset < -side_offset and best < side_cos:
                                wrong_sum += load
                            else:
                                matched_sum += load
            elif result.label == 3:
                unknown_count += 1
        elif not wp.isfinite(load):
            wp.atomic_or(health_flags, link, 4)
    body_forces[env, link] = force_sum
    body_directions[env, link] = direction_sum
    body_matched[env, link] = matched_sum
    body_wrong[env, link] = wrong_sum
    loaded[env, link] = loaded_count
    unknown[env, link] = unknown_count


@wp.kernel
def _aggregate_fingers_kernel(
    sensors: wp.array(dtype=ContactBuffers), body_forces: wp.array2d(dtype=float),
    occupancy: wp.array(dtype=int), health_flags: wp.array(dtype=int), threshold: float,
    body_directions: wp.array2d(dtype=float), object_poses: wp.array2d(dtype=float), directions_bound: int,
    body_matched: wp.array2d(dtype=float), body_wrong: wp.array2d(dtype=float),
    forces: wp.array2d(dtype=float), contacts: wp.array2d(dtype=wp.bool), contact_count: wp.array(dtype=int),
    direction_sums: wp.array2d(dtype=float), direction_valid: wp.array(dtype=wp.bool),
    matched_forces: wp.array2d(dtype=float), wrong_side_forces: wp.array2d(dtype=float),
    side_realized: wp.array2d(dtype=wp.bool), pad_links: wp.array(dtype=int), pad_contacts: wp.array2d(dtype=wp.bool),
    pad_pair: wp.array(dtype=wp.bool),
):
    env = wp.tid()
    valid = bool(True)
    finger_forces = _FingerForces()
    finger_directions = _FingerForces()
    finger_matched = _FingerForces()
    finger_wrong = _FingerForces()
    for link in range(25):
        sensor = sensors[link]
        if occupancy[link] >= sensor.capacity:
            # Full buffers may have been truncated by PhysX. They are never
            # accepted as complete observations, even if indices are in range.
            if env == 0:
                wp.atomic_or(health_flags, link, 2)
            valid = False
        if health_flags[link] != 0:
            valid = False
        finger_forces[sensor.finger_id] += body_forces[env, link]
        finger_directions[sensor.finger_id] += body_directions[env, link]
        finger_matched[sensor.finger_id] += body_matched[env, link]
        finger_wrong[sensor.finger_id] += body_wrong[env, link]
    total = int(0)
    thumb_pad = bool(False)
    other_pad = bool(False)
    for finger in range(5):
        force = float(0.0)
        direction = float(0.0)
        matched = float(0.0)
        wrong = float(0.0)
        if valid:
            force = finger_forces[finger]
            direction = finger_directions[finger]
            matched = finger_matched[finger]
            wrong = finger_wrong[finger]
        forces[env, finger] = force
        direction_sums[env, finger] = direction
        contact = force >= threshold
        contacts[env, finger] = contact
        if contact:
            total += 1
        # A side-realized finger: accepted AND side-matched load >= the same threshold (unhealthy data: none).
        matched_forces[env, finger] = matched
        wrong_side_forces[env, finger] = wrong
        side_realized[env, finger] = matched >= threshold
        # The finger's distal pad (its elastomer body): its own accepted load at the same threshold (unhealthy: none).
        pad = valid and body_forces[env, pad_links[finger]] >= threshold
        pad_contacts[env, finger] = pad
        if finger == 0:
            thumb_pad = pad
        elif pad:
            other_pad = True
    contact_count[env] = total
    pad_pair[env] = thumb_pad and other_pad
    # Unhealthy buffers, an unusable object pose or no bound reference table: no direction sample passes.
    direction_valid[env] = valid and directions_bound != 0 and _object_pose_valid(object_poses, env)


class PalmarSurfaceClassifier:
    """Shared exact GPU/CPU projection kernel, also usable by offline audits."""

    def __init__(self, device: str | torch.device = "cpu", *, boundary_tolerance_m: float = PALMAR_BOUNDARY_TOLERANCE_M):
        if not math.isfinite(boundary_tolerance_m) or boundary_tolerance_m < 0:
            raise ValueError("Palmar boundary tolerance must be finite and nonnegative")
        self.device = torch.device(device)
        self.boundary_tolerance_m = float(boundary_tolerance_m)
        self.geometry = load_annotation_geometry()
        # Warp's host copies use its current device stream (cudaMemcpyAsync).
        # Queue them on the same Torch stream as the consuming kernels.
        stream = self._stream()
        with wp.ScopedStream(stream) if stream is not None else nullcontext():
            self.triangles = wp.array(self.geometry.triangles, dtype=wp.vec3, device=str(self.device))
            self.normals = wp.array(self.geometry.normals, dtype=wp.vec3, device=str(self.device))
            # Keep anatomical labels in geometry for inspection, but project
            # onto acceptance regions. This also admits inner/side seams while
            # preserving exclusion at dorsal or unreviewed boundaries.
            accepted = [LABEL_NAMES.index(label) for label in PALMAR_ACCEPTED_SURFACE_LABELS]
            regions = np.where(np.isin(self.geometry.labels, accepted), PALMAR, self.geometry.labels)
            self.labels = wp.array(regions, dtype=wp.int32, device=str(self.device))

    def _stream(self):
        return wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None

    def classify_local(self, mesh: str, points: torch.Tensor, outward_normals: torch.Tensor):
        """Return region IDs (inner/side both PALMAR), distances and agreements."""
        points = points.to(device=self.device, dtype=torch.float32).contiguous()
        outward_normals = outward_normals.to(device=self.device, dtype=torch.float32).contiguous()
        if points.ndim != 2 or points.shape[1] != 3 or outward_normals.shape != points.shape:
            raise ValueError("Local points and outward normals must both have shape (N, 3)")
        start, count = self.geometry.mesh_ranges[mesh]
        labels = torch.empty(len(points), device=self.device, dtype=torch.int32)
        distances = torch.empty(len(points), device=self.device)
        agreements = torch.empty_like(distances)
        if len(points):
            wp.launch(_classify_local_kernel, dim=len(points),
                      inputs=[wp.from_torch(points, dtype=wp.vec3), wp.from_torch(outward_normals, dtype=wp.vec3),
                              self.triangles, self.normals, self.labels, start, count, self.boundary_tolerance_m],
                      outputs=[wp.from_torch(labels), wp.from_torch(distances), wp.from_torch(agreements)],
                      device=str(self.device), stream=self._stream())
        return labels, distances, agreements

    def classify_points(self, points: torch.Tensor, outward_normals: torch.Tensor, face_start: torch.Tensor,
                        face_count: torch.Tensor) -> torch.Tensor:
        """Region IDs of points of several meshes in one launch: point i in its body's frame with its outward normal,
        on the faces [face_start[i], face_start[i] + face_count[i]) of the annotation (a zero count reads UNKNOWN)."""
        points = points.to(device=self.device, dtype=torch.float32).contiguous()
        outward_normals = outward_normals.to(device=self.device, dtype=torch.float32).contiguous()
        if points.ndim != 2 or points.shape[1] != 3 or outward_normals.shape != points.shape:
            raise ValueError("Local points and outward normals must both have shape (N, 3)")
        labels = torch.empty(len(points), device=self.device, dtype=torch.int32)
        if len(points):
            wp.launch(_classify_points_kernel, dim=len(points),
                      inputs=[wp.from_torch(points, dtype=wp.vec3), wp.from_torch(outward_normals, dtype=wp.vec3),
                              wp.from_torch(face_start.to(device=self.device, dtype=torch.int32).contiguous()),
                              wp.from_torch(face_count.to(device=self.device, dtype=torch.int32).contiguous()),
                              self.triangles, self.normals, self.labels, self.boundary_tolerance_m],
                      outputs=[wp.from_torch(labels)], device=str(self.device), stream=self._stream())
        return labels


class PalmarContactTracker(PalmarSurfaceClassifier):
    """Count fingers with at least 0.1 N of reviewed inner/side Object load.

    ``capture_poses()`` precedes a physics step. ``sample()`` consumes the raw
    contacts from that step and updates reusable ``forces_n``, ``contacts`` and
    ``contact_count`` tensors. ``check_health()`` must be called at each policy
    boundary: device errors are sticky and fail closed immediately, then raise
    there rather than silently training with incomplete contact buffers.

    Bound to a reference table (``bind_reference_directions``, AdjustOnTable), the same walk also reduces each finger's
    contact direction against its reference rows (core/sensing/reference_direction.py): ``direction_sums_n`` holds
    sum_i F_i a_i over the accepted contacts and ``direction_valid`` whether the sample is usable; the loads are
    ``forces_n``. The contact classification and the loads do not depend on it.

    Bound also to the rows' object points (``bind_reference_sides``, AdjustOnTable; exp/side-lift-20261115), the same
    walk splits each accepted contact's load of a reference finger into side-matched and wrong-side load against the
    same rows, object pose and best row agreement (reference_direction.py, the side-realized witnesses): per finger
    ``matched_forces_n``, ``wrong_side_forces_n`` and ``side_realized`` (matched load >= the threshold); unhealthy data
    reads 0, as ``forces_n``.

    ``pad_contacts`` (N, 5) per finger: its distal pad - the elastomer body right_<finger>_elastomer - alone carries at
    least the threshold of accepted load (AdjustOnTable's A0, the user 11-30: the thumb's pad and another finger's pad;
    "应该要求指腹吧"), from the same walk, and pad_pair (N,) the thumb's pad with at least one other pad; unhealthy
    data reads False.
    """

    def __init__(self, env, *, force_threshold_n: float = 0.1, boundary_tolerance_m: float = PALMAR_BOUNDARY_TOLERANCE_M,
                 contact_view=None):
        super().__init__(env.device, boundary_tolerance_m=boundary_tolerance_m)
        # Optional HandContactView over these bodies: one raw-contact PhysX
        # call per tick instead of one per body, with identical per-pair data.
        self._contact_view = contact_view
        if not math.isfinite(force_threshold_n) or force_threshold_n <= 0:
            raise ValueError("Palmar force threshold must be finite and positive")
        self.env, self.robot = env, env.scene["robot"]
        self.force_threshold_n = float(force_threshold_n)
        self.num_envs = int(env.num_envs)
        self.physics_dt = float(env.physics_dt)
        self._body_ids = [self.robot.body_names.index(b.body_name) for b in self.geometry.bodies]
        self._sensors = [env.scene.sensors[b.sensor_name] for b in self.geometry.bodies]
        self._poses = torch.empty((self.num_envs, len(self.robot.body_names), 7), device=self.device)
        self._poses_wp = wp.from_torch(self._poses)
        self._pose_ready = False
        self.forces_n = torch.zeros((self.num_envs, 5), device=self.device)
        self.contacts = torch.zeros((self.num_envs, 5), device=self.device, dtype=torch.bool)
        self.contact_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self._body_forces = torch.zeros((self.num_envs, 25), device=self.device)
        self.loaded_contact_count = torch.zeros((self.num_envs, 25), device=self.device, dtype=torch.int32)
        self.unknown_contact_count = torch.zeros_like(self.loaded_contact_count)
        self._occupancy = torch.zeros(25, device=self.device, dtype=torch.int32)
        self._health_flags = torch.zeros_like(self._occupancy)
        # The direction reduction (reference_direction.py) of the same accepted contacts: per finger the load-weighted
        # sum of the best reference-row agreement, its validity, the object pose of the contact sample and each env's
        # reference-table row. Unbound (bind_reference_directions) every sum is 0 and no sample is valid.
        self.direction_sums_n = torch.zeros_like(self.forces_n)
        self.direction_valid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._body_directions = torch.zeros_like(self._body_forces)
        self._object = None
        self._object_poses = torch.zeros((self.num_envs, 7), device=self.device)
        self._object_poses[:, 6] = 1.0
        self.reference_slots = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self._reference_normals = torch.zeros((1, 1, 3), device=self.device)
        self._reference_fingers = torch.full((1, 1), -1, device=self.device, dtype=torch.int32)
        self._directions_bound = 0
        # The side test of the same contacts (bind_reference_sides): the rows' object points and the tolerances; unbound
        # no load is side-matched.
        self.matched_forces_n = torch.zeros_like(self.forces_n)
        self.wrong_side_forces_n = torch.zeros_like(self.forces_n)
        self.side_realized = torch.zeros_like(self.contacts)
        # The distal pads (pad_contacts): each finger's elastomer body among the 25 bound bodies.
        names = [body.body_name for body in self.geometry.bodies]
        fingers = ("thumb", "index", "middle", "ring", "pinky")
        self._pad_links = torch.tensor([names.index(f"right_{finger}_elastomer") for finger in fingers],
                                       dtype=torch.int32, device=self.device)
        self.pad_contacts = torch.zeros_like(self.contacts)
        self.pad_pair = torch.zeros_like(self.direction_valid)
        self._body_matched = torch.zeros_like(self._body_forces)
        self._body_wrong = torch.zeros_like(self._body_forces)
        self._reference_points = torch.zeros((1, 1, 3), device=self.device)
        self._sides_bound = 0
        self._side_offset_m = 0.0
        self._side_cos = 1.0
        self._descriptor_signature = None
        self._descriptors = None
        self._raw_buffers = None
        self._validated_views = False
        self._sample_outputs = [wp.from_torch(x) for x in (self._body_forces, self.loaded_contact_count,
                                self.unknown_contact_count, self._occupancy, self._health_flags)]
        self._aggregate_outputs = [wp.from_torch(x) for x in (self.forces_n, self.contacts, self.contact_count)]
        self._bind_direction_arrays()

    def bind_reference_directions(self, normals: torch.Tensor, fingers: torch.Tensor, object_asset) -> None:
        """Enable the direction reduction: ``normals`` (targets, rows, 3) the reference rows' outward object normals,
        ``fingers`` (targets, rows) their finger (-1: not a validated row), ``object_asset`` the object whose pose
        ``capture_poses`` records with the hand's. The caller keeps ``reference_slots`` (each env's target row) current."""
        if normals.ndim != 3 or normals.shape[-1] != 3 or tuple(fingers.shape) != tuple(normals.shape[:2]):
            raise ValueError("Reference directions need (targets, rows, 3) normals and (targets, rows) fingers.")
        valid = fingers >= 0
        length = torch.linalg.vector_norm(normals, dim=-1)
        if bool((valid & (~torch.isfinite(length) | (length < 0.5))).any()):
            raise ValueError("A validated reference row has no unit outward normal.")
        unit = torch.where(valid[..., None], normals / length.clamp_min(1.0e-12)[..., None], torch.zeros_like(normals))
        self._reference_normals = unit.to(device=self.device, dtype=torch.float32).contiguous()
        self._reference_fingers = torch.where(valid, fingers, torch.full_like(fingers, -1)).to(
            device=self.device, dtype=torch.int32).contiguous()
        self._object = object_asset
        self._directions_bound = 1
        self._bind_direction_arrays()

    def bind_reference_sides(self, points: torch.Tensor, *, offset_m: float, cone_rad: float) -> None:
        """Enable the side test on the bound direction rows (bind_reference_directions first): ``points`` (targets,
        rows, 3) the rows' object points (object frame); an accepted contact of a reference finger is on the wrong side
        when it lies more than ``offset_m`` behind the face of the finger's row nearest in position AND its normal is
        more than ``cone_rad`` from every row normal of the finger (reference_direction.py)."""
        if not self._directions_bound:
            raise RuntimeError("The reference sides need the bound reference directions.")
        if tuple(points.shape) != tuple(self._reference_normals.shape):
            raise ValueError("Reference sides need (targets, rows, 3) points matching the bound reference normals.")
        if not bool(torch.isfinite(points).all()):
            raise ValueError("Reference points must be finite.")
        if not math.isfinite(offset_m) or offset_m < 0.0 or not math.isfinite(cone_rad) or not 0.0 < cone_rad < math.pi:
            raise ValueError("The side offset must be nonnegative and the cone angle in (0, pi).")
        self._reference_points = points.to(device=self.device, dtype=torch.float32).contiguous()
        self._side_offset_m, self._side_cos = float(offset_m), math.cos(cone_rad)
        self._sides_bound = 1
        self._bind_direction_arrays()

    def capture_poses(self) -> None:
        self._poses.copy_(self.robot.data.body_link_pose_w.torch)
        if self._object is not None:
            self._object_poses.copy_(self._object.data.root_link_pose_w.torch)
        self._pose_ready = True

    @property
    def captured_object_poses(self) -> torch.Tensor:
        """The object pose captured with the hand's before the latest physics step (the direction sample's frame)."""
        if not self._pose_ready:
            raise RuntimeError("Palmar contacts require capture_poses() before the matching physics step")
        return self._object_poses

    @property
    def captured_poses(self) -> torch.Tensor:
        """The robot's body poses captured before the latest physics step, the poses its raw contacts belong to (the
        force-closure reader classifies the same contacts with them)."""
        if not self._pose_ready:
            raise RuntimeError("Palmar contacts require capture_poses() before the matching physics step")
        return self._poses

    def _bind_buffers(self) -> None:
        if self._contact_view is not None:
            return self._bind_combined_buffers()
        raw_buffers, signatures, views = [], [], []
        for sensor in self._sensors:
            view = sensor.contact_view
            # get_contact_data refreshes PhysX's output buffers. It must still
            # run every physics tick even when all device pointers are stable.
            buffers = view.get_contact_data(dt=self.physics_dt)
            arrays = (buffers[0], buffers[1], buffers[2], buffers[4], buffers[5])
            signatures.append((id(view), int(view.max_contact_data_count), tuple(
                (array.ptr, tuple(array.shape), tuple(array.strides), array.dtype, array.device)
                for array in arrays
            )))
            raw_buffers.append(buffers)
            views.append(view)
        signature = tuple(signatures)
        if signature == self._descriptor_signature:
            self._raw_buffers = raw_buffers
            return

        # Shapes, types and filter ordering are binding invariants. Validate and
        # construct Warp descriptors only on the first bind or a changed buffer
        # or view. The device kernels still validate live counts and values on
        # every sample; sticky health/overflow checks are unchanged.
        descriptors = []
        for body, body_id, sensor, view, buffers in zip(
            self.geometry.bodies, self._body_ids, self._sensors, views, raw_buffers, strict=True
        ):
            if sensor.body_names != [body.body_name] or view.filter_count != 2:
                raise RuntimeError(f"Palmar sensor body/filter contract mismatch: {body.sensor_name}")
            filters = list(sensor.cfg.filter_prim_paths_expr)
            if len(filters) != 2 or not filters[0].endswith("/Object") or filters[1] != filters[0][:-len("Object")] + "Table":
                raise RuntimeError(f"Palmar sensor requires ordered Object, Table filters: {body.sensor_name}")
            if int(view.max_contact_data_count) < self.num_envs * 4:
                raise RuntimeError(f"Palmar raw contact capacity too small: {body.sensor_name}; use at least 4 per prim")
            force, points, normals, _separation, counts, starts = buffers
            capacity = int(view.max_contact_data_count)
            expected = ((capacity, 1), (capacity, 3), (capacity, 3), (self.num_envs, 2), (self.num_envs, 2))
            arrays = (force, points, normals, counts, starts)
            if any(tuple(array.shape) != shape for array, shape in zip(arrays, expected, strict=True)):
                raise RuntimeError(f"Unexpected raw contact buffer shapes: {body.sensor_name}")
            if any(array.device != self.triangles.device for array in arrays):
                raise RuntimeError(f"Raw contact buffers and palmar classifier must share a device: {body.sensor_name}")
            if force.dtype != wp.float32 or points.dtype != wp.float32 or normals.dtype != wp.float32 or counts.dtype != wp.uint32 or starts.dtype != wp.uint32:
                raise RuntimeError(f"Unexpected raw contact buffer dtypes: {body.sensor_name}")
            descriptor = ContactBuffers()
            descriptor.force, descriptor.points, descriptor.normals = force, points, normals
            descriptor.counts, descriptor.starts, descriptor.capacity = counts, starts, capacity
            descriptor.row_offset = 0
            descriptor.body_id, descriptor.finger_id = body_id, body.finger_index
            descriptor.face_start, descriptor.face_count = self.geometry.mesh_ranges[body.mesh]
            descriptors.append(descriptor)
        stream = self._stream()
        with wp.ScopedStream(stream) if stream is not None else nullcontext():
            self._descriptors = wp.array(descriptors, dtype=ContactBuffers, device=str(self.device))
        self._descriptor_signature = signature
        self._raw_buffers = raw_buffers
        self._validated_views = True

    def _bind_combined_buffers(self) -> None:
        view = self._contact_view
        buffers = view.contact_data()
        force, points, normals, _separation, counts, starts = buffers
        arrays = (force, points, normals, counts, starts)
        signature = (id(view.view), view.capacity, tuple(
            (array.ptr, tuple(array.shape), tuple(array.strides), array.dtype, array.device) for array in arrays
        ))
        if signature == self._descriptor_signature:
            self._raw_buffers = buffers
            return
        if view.filter_count != 2:
            raise RuntimeError("Palmar contacts require ordered Object, Table filters in the combined hand view")
        for sensor, body in zip(self._sensors, self.geometry.bodies, strict=True):
            filters = list(sensor.cfg.filter_prim_paths_expr)
            if (sensor.body_names != [body.body_name] or len(filters) != 2 or not filters[0].endswith("/Object")
                    or filters[1] != filters[0][:-len("Object")] + "Table"):
                raise RuntimeError(f"Palmar sensor body/filter contract mismatch: {body.sensor_name}")
        rows = len(view.sensor_names) * self.num_envs
        capacity = view.capacity
        if capacity < rows * 4:
            raise RuntimeError("Palmar raw contact capacity too small in the combined hand view; use at least 4 per prim")
        expected = ((capacity, 1), (capacity, 3), (capacity, 3), (rows, 2), (rows, 2))
        if any(tuple(array.shape) != shape for array, shape in zip(arrays, expected, strict=True)):
            raise RuntimeError("Unexpected raw contact buffer shapes in the combined hand view")
        if any(array.device != self.triangles.device for array in arrays):
            raise RuntimeError("Raw contact buffers and palmar classifier must share a device")
        if force.dtype != wp.float32 or points.dtype != wp.float32 or normals.dtype != wp.float32 or counts.dtype != wp.uint32 or starts.dtype != wp.uint32:
            raise RuntimeError("Unexpected raw contact buffer dtypes in the combined hand view")
        descriptors = []
        for body, body_id in zip(self.geometry.bodies, self._body_ids, strict=True):
            descriptor = ContactBuffers()
            descriptor.force, descriptor.points, descriptor.normals = force, points, normals
            descriptor.counts, descriptor.starts, descriptor.capacity = counts, starts, capacity
            descriptor.row_offset = view.row_offset(body.sensor_name)
            descriptor.body_id, descriptor.finger_id = body_id, body.finger_index
            descriptor.face_start, descriptor.face_count = self.geometry.mesh_ranges[body.mesh]
            descriptors.append(descriptor)
        stream = self._stream()
        with wp.ScopedStream(stream) if stream is not None else nullcontext():
            self._descriptors = wp.array(descriptors, dtype=ContactBuffers, device=str(self.device))
        # Capacity is shared by every body of the view, the palm included.
        self._combined_counts = wp.to_torch(counts).view(torch.int32)
        self._descriptor_signature = signature
        self._raw_buffers = buffers
        self._validated_views = True

    def sample(self) -> torch.Tensor:
        if not self._pose_ready:
            raise RuntimeError("Palmar contacts require capture_poses() before the matching physics step")
        self._bind_buffers()
        self._occupancy.zero_()
        if self._contact_view is not None:
            # A full shared buffer may have been truncated for any body: fail closed.
            full = self._combined_counts.sum() >= self._contact_view.capacity
            self._health_flags.bitwise_or_(full.to(torch.int32) * 2)
        object_poses, slots, reference_normals, reference_fingers, body_directions, sums, valid = self._direction_arrays
        points, body_matched, body_wrong, matched, wrong, realized, pad_links, pads, pad_pair = self._side_arrays
        wp.launch(_sample_contacts_kernel, dim=(self.num_envs, 25),
                  inputs=[self._descriptors, self._poses_wp, self.triangles, self.normals, self.labels,
                          self.boundary_tolerance_m, object_poses, slots, reference_normals, reference_fingers,
                          points, self._sides_bound, self._side_offset_m, self._side_cos],
                  outputs=[*self._sample_outputs, body_directions, body_matched, body_wrong],
                  device=str(self.device), stream=self._stream())
        wp.launch(_aggregate_fingers_kernel, dim=self.num_envs,
                  inputs=[self._descriptors, self._sample_outputs[0], self._sample_outputs[3],
                          self._sample_outputs[4], self.force_threshold_n, body_directions, object_poses,
                          self._directions_bound, body_matched, body_wrong],
                  outputs=[*self._aggregate_outputs, sums, valid, matched, wrong, realized, pad_links, pads, pad_pair],
                  device=str(self.device), stream=self._stream())
        return self.contacts

    def _bind_direction_arrays(self) -> None:
        self._direction_arrays = (
            wp.from_torch(self._object_poses), wp.from_torch(self.reference_slots),
            wp.from_torch(self._reference_normals, dtype=wp.vec3), wp.from_torch(self._reference_fingers),
            wp.from_torch(self._body_directions), wp.from_torch(self.direction_sums_n), wp.from_torch(self.direction_valid))
        self._side_arrays = (
            wp.from_torch(self._reference_points, dtype=wp.vec3), wp.from_torch(self._body_matched),
            wp.from_torch(self._body_wrong), wp.from_torch(self.matched_forces_n), wp.from_torch(self.wrong_side_forces_n),
            wp.from_torch(self.side_realized), wp.from_torch(self._pad_links), wp.from_torch(self.pad_contacts),
            wp.from_torch(self.pad_pair))

    def check_health(self) -> None:
        """One deliberate policy-boundary synchronization; never hides overflow."""
        flags = self._health_flags.detach().cpu().tolist()
        problems = [f"{body.sensor_name}: flag={flag}"
                    for body, flag in zip(self.geometry.bodies, flags, strict=True) if flag]
        if problems:
            raise RuntimeError("Palmar contact data invalid (1=range, 2=saturated, 4=nonfinite): " + "; ".join(problems))

    def reset(self, env_ids=None) -> None:
        """Clear reset environments while preserving other environments' poses."""
        index = row_index(env_ids)
        for tensor in (self.forces_n, self.contacts, self.contact_count, self._body_forces,
                       self.loaded_contact_count, self.unknown_contact_count, self.direction_sums_n,
                       self.direction_valid, self._body_directions, self.matched_forces_n, self.wrong_side_forces_n,
                       self.side_realized, self._body_matched, self._body_wrong, self.pad_contacts,
                       self.pad_pair):
            fill_rows(tensor, index, 0)

