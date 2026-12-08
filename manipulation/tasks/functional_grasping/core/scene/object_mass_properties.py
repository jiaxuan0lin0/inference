"""Mass properties of the printed solid of a dataset object, as the object USDs author them.

The printed solid is the object's watertight visual mesh at unit scale (open cavities outside, sealed interiors solid;
the v2 dataset's ``geometry/<name>.npz`` ``visual_points`` / ``visual_faces``). :func:`solid_mass_properties` integrates
it exactly (signed tetrahedra on a reference point, the divergence theorem): the volume V1 [m^3], the centre of mass
c1 [m] and the inertia tensor about the centre of mass per unit density J1 = int(|r|^2 I - r r^T) dV [m^5], all in the
object frame.

At dataset scale s an object is that solid at ``PRINT_DENSITY_KG_M3`` with its mass capped at ``OBJECT_MASS_MAX_KG``
(user 11-25, "上限0.5kg ... 超过的话就按照上限就行"; :func:`nominal_mass_properties`):

* m = min(rho V1 s^3, m_max) [kg];
* COM = s c1 [m];
* inertia about the COM = m s^2 J1 / V1 [kg m^2] (a uniform solid: the inertia per unit mass scales with s^2, so a
  capped object keeps the solid's centre of mass, principal axes and radii of gyration).

The USD carries the mass, the COM and the inertia as UsdPhysics ``diagonalInertia`` and ``principalAxes``
(:func:`principal_axes`: inertia = R diag(d) R^T, R the rotation of ``principalAxes``). The training draw of the mass
(core/scene/object_density.py) scales this inertia per unit mass.
"""

from __future__ import annotations

import numpy as np

# The uniform print density (the v2 dataset's choice for FDM PLA prints, sharpa_functional_grasp_v2/README.md).
PRINT_DENSITY_KG_M3 = 450.0
# The heaviest object (user 11-20 / 11-25): the authored mass and every training draw stay at or below it.
OBJECT_MASS_MAX_KG = 0.5


def solid_mass_properties(points: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume [m^3], centre of mass (3,) [m] and inertia about the centre of mass per unit density (3, 3) [m^5] of the
    uniform solid bounded by the closed triangle mesh ``points`` (V, 3) / ``faces`` (F, 3).

    The mesh must be closed and consistently oriented; an inward-facing mesh gives the same result (its signed volume
    is negative and every moment flips with it).
    """

    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("The mesh needs finite (V, 3) points.")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu" or len(faces) < 4:
        raise ValueError("The mesh needs integer (F, 3) triangles, F >= 4.")
    if faces.min() < 0 or faces.max() >= len(points):
        raise ValueError("The mesh's triangles index missing points.")
    # Integrate about the mean vertex: the products of the tetrahedra stay small next to the object's size.
    origin = points.mean(axis=0)
    a, b, c = (points[faces[:, k]] - origin for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    total = volume.sum()
    if not np.isfinite(total) or abs(total) <= 1.0e-12 * np.ptp(points, axis=0).max() ** 3:
        raise ValueError("The mesh encloses no volume.")
    corner_sum = a + b + c
    first = (volume[:, None] * corner_sum).sum(axis=0) / 4.0
    # int r r^T dV over the tetrahedron (0, a, b, c) = V / 20 (a a^T + b b^T + c c^T + (a + b + c)(a + b + c)^T).
    second = np.einsum("t,ti,tj->ij", volume, a, a) + np.einsum("t,ti,tj->ij", volume, b, b)
    second += np.einsum("t,ti,tj->ij", volume, c, c) + np.einsum("t,ti,tj->ij", volume, corner_sum, corner_sum)
    second /= 20.0
    centre = first / total
    # The same sign for an inward-facing mesh: every integral above carries the sign of the volume.
    covariance = (second - total * np.outer(centre, centre)) * np.sign(total)
    inertia = np.trace(covariance) * np.eye(3) - covariance
    return float(abs(total)), origin + centre, 0.5 * (inertia + inertia.T)


def nominal_mass_properties(volume_m3: float, center_of_mass_m: np.ndarray, inertia_per_density_m5: np.ndarray,
                            scale: float, density_kg_m3: float = PRINT_DENSITY_KG_M3,
                            max_mass_kg: float = OBJECT_MASS_MAX_KG) -> tuple[float, np.ndarray, np.ndarray]:
    """The object at dataset scale ``scale`` from its unit-scale solid (:func:`solid_mass_properties`): mass [kg] =
    min(density V1 s^3, max mass), centre of mass (3,) [m] = s c1 and inertia about it (3, 3) [kg m^2] =
    m s^2 J1 / V1."""

    scale = float(scale)
    if not (np.isfinite(scale) and scale > 0.0 and volume_m3 > 0.0):
        raise ValueError("The scale and the volume must be positive.")
    mass = min(float(density_kg_m3) * float(volume_m3) * scale ** 3, float(max_mass_kg))
    centre = scale * np.asarray(center_of_mass_m, dtype=np.float64)
    inertia = mass * scale ** 2 * np.asarray(inertia_per_density_m5, dtype=np.float64) / float(volume_m3)
    return mass, centre, inertia


def rotation_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    """The unit quaternion (x, y, z, w), w >= 0, of the proper rotation matrix ``rotation`` (3, 3)."""

    m = np.asarray(rotation, dtype=np.float64)
    trace = np.trace(m)
    if trace > max(m[0, 0], m[1, 1], m[2, 2]):
        w = 0.5 * np.sqrt(1.0 + trace)
        q = np.array([(m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w), w])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = 0.5 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = np.zeros(4)
        q[i] = r
        q[j] = (m[j, i] + m[i, j]) / (4 * r)
        q[k] = (m[k, i] + m[i, k]) / (4 * r)
        q[3] = (m[k, j] - m[j, k]) / (4 * r)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0.0 else q


def quaternion_matrix_xyzw(quaternion: np.ndarray) -> np.ndarray:
    """The rotation matrix (3, 3) of the unit quaternion (x, y, z, w)."""

    x, y, z, w = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def principal_axes(inertia: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The principal moments (3,) and the principal-axes quaternion (x, y, z, w) of the symmetric inertia (3, 3):
    inertia = R diag(moments) R^T with R = quaternion_matrix_xyzw(quaternion) (the columns of R are the principal
    axes in the object frame; UsdPhysics ``diagonalInertia`` and ``principalAxes``)."""

    inertia = np.asarray(inertia, dtype=np.float64)
    moments, axes = np.linalg.eigh(0.5 * (inertia + inertia.T))
    if np.linalg.det(axes) < 0.0:
        axes[:, 2] = -axes[:, 2]
    return moments, rotation_quaternion_xyzw(axes)


__all__ = ["OBJECT_MASS_MAX_KG", "PRINT_DENSITY_KG_M3", "nominal_mass_properties", "principal_axes",
           "quaternion_matrix_xyzw", "rotation_quaternion_xyzw", "solid_mass_properties"]
