"""The rest-pose rule (user 11-25: "放下后等一会儿如果能够停下来就可以收纳进来 ... 就算有一些偏差，大致位置是对的 ... 我们应该允许宽松
点，反正还要进来训练优化"): a dataset seed pose placed on the table as training places it is a usable start once it comes
to rest, wherever that is; the start is the pose where it rests.

The pieces scripts/functional_grasping/validate_dataset_rest_poses.py runs on GPU batches, kept here simulator-free:

* :func:`window_motion` - "stopped": the pose centres of two adjacent windows (0.5 s each) agree and the samples of the
  later window stay close to its centre (every resting pose keeps ~1 mm/s and ~1 deg/s of jitter, so no single
  end-velocity sample decides);
* :func:`up_axes` / :func:`assign_modes` - a settled pose is a rest MODE of its object, identified by the table normal in
  the object frame (yaw is free on the table): a seed that stays in its own face keeps its seed index as the mode ID, a
  seed that settles onto a face another seed defines joins that mode, a new face gets the next free ID (13, 14, ...);
* :func:`admitted` - a stored pose placed exactly where it is stored (as training places it) stays near it at task scale;
* :func:`rotation_angle` - the task-scale comparison of a re-placed pose with its stored one.
"""
from __future__ import annotations

import numpy as np
import torch

# The dataset's seed slots per object (sharpa_functional_grasp rest_quat_xyzw (13, 4)); new modes are numbered after.
DATASET_SEED_SLOTS = 13
# Two resting orientations are the same rest MODE when their up axes (up_axes) are within this angle [deg] (the rest
# table's modes were assigned with it: validate_dataset_rest_poses.py --mode-tolerance-deg, default 10).
REST_MODE_TOLERANCE_DEG = 10.0


def quaternion_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors ``v`` (..., 3) by the inverse of the unit quaternions ``q`` (..., 4), x y z w."""
    u, w = -q[..., :3], q[..., 3:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def rotation_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """The rotation angle [rad] between unit quaternions (..., 4)."""
    return 2.0 * torch.acos(torch.sum(q1 * q2, dim=-1).abs().clamp(max=1.0))


def window_motion(positions: torch.Tensor, quaternions: torch.Tensor, window: int) -> dict[str, torch.Tensor]:
    """The motion of the last two adjacent windows of ``window`` samples each in the pose histories ``positions``
    (N, T, 3) [m] and ``quaternions`` (N, T, 4) (T >= 2 window): per row (N,) the distance and the angle between the two
    window centres (mean position; sign-aligned, renormalised mean quaternion) and the largest distance / angle of a
    sample of the later window from its centre."""
    if positions.shape[1] < 2 * window:
        raise ValueError("The history holds fewer than two windows.")
    first_p, last_p = positions[:, -2 * window:-window], positions[:, -window:]
    first_q, last_q = quaternions[:, -2 * window:-window], quaternions[:, -window:]

    def centre(q):
        reference = q[:, -1:]
        aligned = torch.where((torch.sum(q * reference, -1, keepdim=True) < 0.0), -q, q)
        mean = aligned.mean(dim=1)
        return mean / torch.linalg.vector_norm(mean, dim=-1, keepdim=True)

    centre_first, centre_last = first_p.mean(dim=1), last_p.mean(dim=1)
    rotation_first, rotation_last = centre(first_q), centre(last_q)
    return {
        "centre_shift_m": torch.linalg.vector_norm(centre_last - centre_first, dim=-1),
        "centre_rotation_rad": rotation_angle(rotation_last, rotation_first),
        "excursion_m": torch.linalg.vector_norm(last_p - centre_last[:, None], dim=-1).amax(dim=1),
        "excursion_rad": rotation_angle(last_q, rotation_last[:, None]).amax(dim=1),
    }


def stopped(motion: dict[str, torch.Tensor], thresholds: dict[str, float]) -> torch.Tensor:
    """(N,) bool: every :func:`window_motion` quantity at or below its threshold (the same keys)."""
    result = torch.ones_like(motion["centre_shift_m"], dtype=torch.bool)
    for key, value in thresholds.items():
        result &= motion[key] <= value
    return result


def admitted(replace: dict[str, np.ndarray], task_m: float, task_rad: float) -> np.ndarray:
    """Whether a stored rest pose placed exactly where it is stored (0 mm, as training places it) admits it, per element
    of the arrays of ``replace``: it stops (quiet tail), supported and without an anomaly, ends within the task tolerance
    (``task_m`` / ``task_rad``) of the stored pose and stays within it through the first window (it rests where it is
    put)."""
    return ((replace["stopped"] > 0.5) & (replace["supported"] > 0.5) & (replace["anomaly"] < 0.5)
            & (replace["final_shift_m"] <= task_m) & (replace["final_turn_rad"] <= task_rad)
            & (replace["early_m"] <= task_m) & (replace["early_rad"] <= task_rad))


def up_axes(quaternions: np.ndarray) -> np.ndarray:
    """The world +Z axis in the object frame (..., 3) of object orientations (..., 4) x y z w: what a rest mode is
    (yaw about the table normal is free)."""
    q = np.asarray(quaternions, dtype=np.float64)
    x, y, z, w = (q[..., i] for i in range(4))
    # Third row of the rotation matrix (R^T e_z).
    return np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1)


def assign_modes(seed_up: np.ndarray, seed_valid: np.ndarray, settled_up: np.ndarray, settled_ok: np.ndarray,
                 tolerance_rad: float) -> np.ndarray:
    """Rest-mode IDs of one object's settled releases.

    ``seed_up`` (K, 3) the seeds' up axes (:func:`up_axes`), ``seed_valid`` (K,) which seed slots exist,
    ``settled_up`` (K, R, 3) the up axes after the R releases of each seed and ``settled_ok`` (K, R) which releases
    came to rest. Returns (K, R) int64 mode IDs (-1 where the release did not come to rest): a release within
    ``tolerance_rad`` of its own seed's face keeps the seed index; otherwise the mode of the nearest face within the
    tolerance among the seeds' own faces that some release of that seed kept, then among the new modes found so far
    (in seed, then release order); otherwise a new mode, numbered from DATASET_SEED_SLOTS on."""
    K, R = settled_ok.shape
    ids = np.full((K, R), -1, dtype=np.int64)
    cos_tol = np.cos(tolerance_rad)

    def unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    seed_up, settled_up = unit(seed_up), unit(settled_up)
    # Faces of the seeds whose own release kept them.
    for k in range(K):
        for r in range(R):
            if seed_valid[k] and settled_ok[k, r] and np.dot(settled_up[k, r], seed_up[k]) >= cos_tol:
                ids[k, r] = k
    kept = [k for k in range(K) if (ids[k] == k).any()]
    new_modes: list[np.ndarray] = []
    for k in range(K):
        for r in range(R):
            if not (seed_valid[k] and settled_ok[k, r]) or ids[k, r] >= 0:
                continue
            u = settled_up[k, r]
            best, best_cos = -1, cos_tol
            for j in kept:
                c = float(np.dot(u, seed_up[j]))
                if c >= best_cos:
                    best, best_cos = j, c
            if best < 0:
                for n, v in enumerate(new_modes):
                    c = float(np.dot(u, v))
                    if c >= best_cos:
                        best, best_cos = DATASET_SEED_SLOTS + n, c
            if best < 0:
                new_modes.append(u)
                best = DATASET_SEED_SLOTS + len(new_modes) - 1
            ids[k, r] = best
    return ids


__all__ = ["DATASET_SEED_SLOTS", "admitted", "assign_modes", "quaternion_apply_inverse", "rotation_angle", "stopped", "up_axes",
           "window_motion"]
