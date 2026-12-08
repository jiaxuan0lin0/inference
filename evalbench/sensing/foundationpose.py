"""NVlabs FoundationPose (model-based, the Python reference implementation) as the object pose source of the
``fp_oracle_mask`` perception tier (sensing/fp_tier.py): the old platform's sim2sim/perception/estimator.py with the
checkout's directory a parameter.

The deployed robot runs FoundationPose through TensorRT (the inference repository's FoundationPose-TensorRT /
Isaac ROS FoundationPose); this is NVlabs' PyTorch one with the same networks' published weights. It is used unchanged
except for two import shims:

* pytorch3d may be installed without its compiled ops: FoundationPose imports its renderer / structures at module level
  but the model-based path only calls pytorch3d.transforms (so3_exp_map, rotation_6d_to_matrix), which are pure PyTorch;
* mycpp.cluster_poses (pose-hypothesis clustering at registration, C++/Boost/Eigen) is ported 1:1 to NumPy.

Process-wide state FoundationPose changes and every call restores: its predictors set torch's default tensor type to
CUDA, and its registration seeds the global generators and sets cuDNN deterministic (Utils.set_seed) - the policy runs
in the same process with the training's numerics (PyTorch's cuDNN defaults). FoundationPose writes a copy of each mesh to
/tmp/<uuid>.obj and trimesh puts the material next to it under fixed names (another user's files of those names make
the export fail): the copies and its debug directory go to a private temporary directory. Registrations of all
processes on one GPU are serialized by a file lock: each scores 252 hypotheses in one batch (4-5 GB peak at 640 x 360);
four processes on one GPU ran out of memory at 720p.

One FoundationPose instance per object (the rotation grid and the networks shared); each caller keeps its own tracking
state (``pose_last``), swapped in around ``register`` / ``track``. Poses are T_camera_object (4, 4) of the mesh's own
frame.
"""
from __future__ import annotations

import fcntl
import math
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np


def cluster_poses(angle_diff, dist_diff, poses_in, symmetry_tfs):
    """mycpp/src/app/pybind_api.cpp cluster_poses: greedy, first pose kept, a pose is new unless some kept pose within
    dist_diff has a symmetry-equivalent rotation within angle_diff degrees."""
    poses_in = np.asarray(poses_in, dtype=np.float32)
    symmetry_tfs = np.asarray(symmetry_tfs, dtype=np.float32)
    threshold = angle_diff / 180.0 * math.pi
    out = [poses_in[0]]
    for current in poses_in[1:]:
        new = True
        for cluster in out:
            if np.linalg.norm(cluster[:3, 3] - current[:3, 3]) >= dist_diff:
                continue
            for tf in symmetry_tfs:
                r = (current @ tf)[:3, :3]
                cos = (np.trace(r @ cluster[:3, :3].T) - 1.0) / 2.0
                if math.acos(max(min(cos, 1.0), -1.0)) < threshold:
                    new = False
                    break
            if not new:
                break
        if new:
            out.append(current)
    return np.asarray(out)


def _install_shims(root: Path) -> None:
    def stub(name):
        module = types.ModuleType(name)

        def getattr_(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return type(attr, (), {})

        module.__getattr__ = getattr_
        return module

    for name in ("pytorch3d.renderer", "pytorch3d.renderer.mesh", "pytorch3d.renderer.mesh.rasterize_meshes",
                 "pytorch3d.renderer.mesh.shader", "pytorch3d.renderer.mesh.textures", "pytorch3d.structures"):
        sys.modules.setdefault(name, stub(name))
    mycpp = types.ModuleType("mycpp")
    mycpp.cluster_poses = cluster_poses
    sys.modules["mycpp"] = mycpp
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


class _Restore:
    """Restores the process-wide torch state FoundationPose changes (module docstring) after a call."""

    def __enter__(self):
        import torch

        self.cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        return self

    def __exit__(self, *exc):
        import torch

        torch.set_default_tensor_type(torch.FloatTensor)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = self.cudnn
        return False


class PoseEstimator:
    """FoundationPose from the checkout ``root`` (github.com/NVlabs/FoundationPose with its ``weights/``):
    ``register_iterations`` / ``track_iterations`` the refiner's iterations (the deployed perception: 5 at registration,
    1 when tracking). ``add_object(key, mesh)`` gives it an object's mesh (a trimesh.Trimesh in the object frame, metres,
    with the object's colours)."""

    def __init__(self, root: str | Path, *, register_iterations: int = 5, track_iterations: int = 1) -> None:
        import logging

        import torch

        root = Path(root)
        if not (root / "estimater.py").is_file() or not (root / "weights").is_dir():
            raise FileNotFoundError(f"{root} is not a FoundationPose checkout with its weights/ (module docstring).")
        _install_shims(root)
        with _Restore():
            import nvdiffrast.torch as dr

            import estimater as fp_estimater
            import Utils as fp_utils
            from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

            fp_utils.mycpp = sys.modules["mycpp"]
            fp_estimater.mycpp = sys.modules["mycpp"]
            logging.getLogger().setLevel(logging.WARNING)
            self._foundationpose = FoundationPose
            self.scorer = ScorePredictor()
            self.refiner = PoseRefinePredictor()
            self.glctx = dr.RasterizeCudaContext()
        self.private = Path(tempfile.mkdtemp(prefix="fp_mesh_"))
        self.estimators = {}
        self.register_iterations = int(register_iterations)
        self.track_iterations = int(track_iterations)
        self._lock_path = Path(tempfile.gettempdir()) / (
            f"fp_register_{os.environ.get('SLURM_JOB_ID', 'local')}_{os.getuid()}"
            f"_gpu{os.environ.get('CUDA_VISIBLE_DEVICES', torch.cuda.current_device())}.lock")

    def add_object(self, key: str, mesh) -> None:
        mesh.export = self._export_into(self.private / f"mesh{len(self.estimators)}", mesh.export)
        with _Restore():
            self.estimators[key] = self._foundationpose(
                model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=self.scorer,
                refiner=self.refiner, glctx=self.glctx, debug=0, debug_dir=str(self.private / "debug"))

    @staticmethod
    def _export_into(directory: Path, export):
        directory.mkdir()

        def redirected(file_obj, *args, **kwargs):
            return export(str(directory / Path(file_obj).name), *args, **kwargs)

        return redirected

    def register(self, key: str, K, rgb, depth, mask) -> tuple[np.ndarray, object]:
        """A registration on a segmented frame -> (T_camera_object, the tracking state)."""
        import torch

        estimator = self.estimators[key]
        with open(self._lock_path, "w") as lock, _Restore():
            fcntl.flock(lock, fcntl.LOCK_EX)
            pose = estimator.register(K=K, rgb=rgb, depth=depth, ob_mask=mask.astype(bool),
                                      iteration=self.register_iterations)
            torch.cuda.empty_cache()
            return np.asarray(pose, dtype=np.float64), estimator.pose_last.clone()

    def track(self, key: str, state, K, rgb, depth) -> tuple[np.ndarray, object]:
        """Tracking from ``state`` (the last estimate's) -> (T_camera_object, the new tracking state)."""
        estimator = self.estimators[key]
        estimator.pose_last = state
        with _Restore():
            pose = estimator.track_one(rgb=rgb, depth=depth, K=K, iteration=self.track_iterations)
            return np.asarray(pose, dtype=np.float64), estimator.pose_last.clone()


__all__ = ["PoseEstimator", "cluster_poses"]
