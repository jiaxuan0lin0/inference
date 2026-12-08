"""Shared mdp settled_poses."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from manipulation.robots.sharpa_common import PROJECT_ROOT
from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_assembled

SETTLED_POSE_BANK_SCHEMA = "settled_object_pose_bank"
SETTLED_POSE_BANK_MIN_POSES = 64


def settled_pose_bank_path(path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def settled_pose_bank_sha256(path) -> str:
    return hashlib.sha256(settled_pose_bank_path(path).read_bytes()).hexdigest()


class SettledPoseBank:
    def __init__(self, path, keys, device, dtype=torch.float32, *, target_set: str) -> None:
        if path is None:
            raise ValueError(
                "The settled-pose object start needs settled_pose_bank_path."
            )
        resolved = settled_pose_bank_path(path)
        read_assembled(resolved, "derived_input/settled_pose_bank", target_set=target_set)
        poses = []
        with np.load(resolved, allow_pickle=False) as data:
            if (
                "metadata" not in data
                or json.loads(str(data["metadata"])).get("schema")
                != SETTLED_POSE_BANK_SCHEMA
            ):
                raise ValueError(f"{resolved} is not a settled-pose bank.")
            for key in keys:
                name = f"{key}_quaternion_xyzw"
                quaternion = (
                    np.asarray(data[name], dtype=np.float64) if name in data else None
                )
                if (
                    quaternion is None
                    or quaternion.ndim != 2
                    or quaternion.shape[1] != 4
                    or (len(quaternion) < SETTLED_POSE_BANK_MIN_POSES)
                    or (not np.isfinite(quaternion).all())
                    or (np.abs(np.linalg.norm(quaternion, axis=1) - 1.0).max() > 0.001)
                ):
                    raise ValueError(
                        f"The settled-pose bank {resolved} needs at least {SETTLED_POSE_BANK_MIN_POSES} finite unit quaternions for object {key!r}."
                    )
                poses.append(
                    quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)
                )
        self.count = torch.tensor(
            [len(quaternion) for quaternion in poses], dtype=torch.long, device=device
        )
        self.start = torch.cumsum(self.count, 0) - self.count
        self.quaternion_xyzw = torch.tensor(
            np.concatenate(poses), dtype=dtype, device=device
        )
        self.sha256 = settled_pose_bank_sha256(path)

    def sample_indices(self, objects: torch.Tensor) -> torch.Tensor:
        count = self.count[objects]
        draw = (
            torch.rand(len(objects), device=objects.device, dtype=torch.float64) * count
        ).long()
        return torch.minimum(draw, count - 1)

    def orientation(self, objects: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return self.quaternion_xyzw[self.start[objects] + indices]

    def sample(self, objects: torch.Tensor) -> torch.Tensor:
        return self.orientation(objects, self.sample_indices(objects))


__all__ = [
    "SETTLED_POSE_BANK_MIN_POSES",
    "SETTLED_POSE_BANK_SCHEMA",
    "SettledPoseBank",
    "settled_pose_bank_path",
    "settled_pose_bank_sha256",
]
