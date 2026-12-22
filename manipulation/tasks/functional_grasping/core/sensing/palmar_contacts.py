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

from manipulation.tasks.functional_grasping.core.sensing.palmar_contract import (
    PALMAR_ACCEPTED_SURFACE_LABELS,
    PALMAR_ANNOTATION_SCHEMA_VERSION,
    PALMAR_ANNOTATION_SHA256,
    PALMAR_BOUNDARY_TOLERANCE_M,
    PALMAR_NORMAL_AGREEMENT_MIN,
    PALMAR_SOURCE_ANNOTATION_SHA256,
)

"""Object support on reviewed inner and side surfaces of the whole finger.

The reviewed labels sit on the official Sharpa link meshes (their convex polygons); each labelled triangle carries
its polygon's outward plane normal. They are the reference surface the contact sensing projects contacts onto
(core/sensing/contact_sensing.py): a contact point in its body's frame and the hand's outward contact normal pick the
closest labelled triangle. This module does not infer anatomical sides from a normal axis, a bounding box, or a
fingertip sensor. Every surface is written in the frame of the Newton body that carries it: the link frames, and for
the fingertip pads (surface "pad", shapes of their DP bodies) the DP frame (schema 2). Quaternions are XYZW
throughout.
"""


ANNOTATION_PATH = Path(__file__).resolve().parent / "data" / "palmar_contact_surfaces.json"


LABEL_NAMES = ("palmar", "dorsal", "side", "unknown")

PALMAR, DORSAL, SIDE, UNKNOWN = range(4)


_NORMAL_AGREEMENT_MIN = wp.constant(PALMAR_NORMAL_AGREEMENT_MIN)


@dataclass(frozen=True)
class BodyBinding:
    """One reviewed collision surface: its carrier body (a DP carries its rigid shell and its pad), its contact row
    name, mesh and finger, and whether it is the pad (``surface`` "pad") or a rigid surface ("rigid")."""

    body_name: str
    sensor_name: str
    mesh: str
    finger_index: int
    surface: str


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
def load_annotation_geometry(annotation_path: str = str(ANNOTATION_PATH)) -> AnnotationGeometry:
    """Load exactly the reviewed face labels (and their mesh vertices, carried by the annotation), once per process."""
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
    if (len(bodies) != 25 or len({(b.body_name, b.surface) for b in bodies}) != 25
            or len({b.sensor_name for b in bodies}) != 25
            or sorted(b.body_name for b in bodies if b.surface == "pad")
            != sorted(f"right_{finger}_DP" for finger in payload["finger_order"])):
        raise ValueError("Palmar annotation must cover the 25 distinct finger collision surfaces, a pad on each DP")
    for body in bodies:
        if (body.mesh not in ranges or body.finger_index not in range(5) or "hand_C_MC" in body.body_name
                or body.surface not in ("pad", "rigid")):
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
            # Keep anatomical labels in geometry for inspection, but project onto acceptance regions.
            self.labels = wp.array(acceptance_regions(self.geometry.labels), dtype=wp.int32, device=str(self.device))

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



def acceptance_regions(labels: np.ndarray) -> np.ndarray:
    """Project anatomical labels onto acceptance regions: the accepted labels (inner and side) share PALMAR, so their
    common edges are valid support; dorsal and unreviewed faces keep their own label."""
    accepted = [LABEL_NAMES.index(label) for label in PALMAR_ACCEPTED_SURFACE_LABELS]
    return np.where(np.isin(labels, accepted), PALMAR, labels).astype(np.int32)


__all__ = ["ANNOTATION_PATH", "AnnotationGeometry", "BodyBinding", "DORSAL", "LABEL_NAMES",
           "PALMAR", "PalmarSurfaceClassifier", "SIDE", "UNKNOWN", "acceptance_regions",
           "load_annotation_geometry"]
