"""Target data and MuJoCo overlays for the grasp workbench."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from inference.grasp_target import candidates


class GraspTargets:
    def __init__(self, path: Path):
        with np.load(path) as targets:
            self.preview_only = bool(targets.get("preview_only", False))
            self.mesh = Path(str(targets["mesh_path"])).resolve()
            self.templates = targets["grasp_type"].astype(str)
            self.positions = targets["palm_position_object_m"].astype(float)
            self.quaternions = targets["palm_quaternion_object_xyzw"].astype(float)
            self.joints = targets["hand_qpos_grasp_rad"].astype(float)
            self.length = float(targets["normalisation_length_m"])

        count = len(self.templates)
        if not count:
            raise ValueError("The target file contains no grasps")
        if not self.mesh.is_file():
            raise ValueError(f"Object mesh does not exist ({self.mesh})")
        for values, width in ((self.positions, 3), (self.quaternions, 4), (self.joints, 22)):
            if values.shape != (count, width) or not np.isfinite(values).all():
                raise ValueError("The target file contains invalid grasp poses or joint angles")
        if not np.isfinite(self.length) or self.length <= 0 or np.any(np.linalg.norm(self.quaternions, axis=1) < 1e-8):
            raise ValueError("The target file contains an invalid scale or quaternion")
        self.quaternions /= np.linalg.norm(self.quaternions, axis=1, keepdims=True)

    def select(self, count: int) -> list[int]:
        return candidates.select(self.templates, self.positions, self.quaternions, self.length,
                                 fill=True, count=count)

    def task(self, row: int) -> dict:
        return {
            "palm_position_object": self.positions[row],
            "palm_quaternion_object": self.quaternions[row],
            "hand_q_target": self.joints[row],
        }


def pose_vector(transform: np.ndarray) -> np.ndarray:
    return np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]


class GraspOverlay:
    """Render the selected hand in its grasp configuration using the scene's hand meshes."""
    def __init__(self, model, hand_q):
        self.model = model
        self.data = mujoco.MjData(model)
        self.hand_q = hand_q
        self.palm = model.body("right_hand_C_MC").id
        bodies = {self.palm}
        for body, parent in enumerate(model.body_parentid):
            if parent in bodies:
                bodies.add(body)
        self.geoms = [i for i, body in enumerate(model.geom_bodyid)
                      if body in bodies and model.geom_group[i] == 1
                      and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
        self.mark_size = np.full(3, 0.004)
        self.identity = np.eye(3).ravel()
        self.selected_color = np.array([0.17, 0.92, 0.78, 0.66], dtype=np.float32)
        self.marker_color = np.array([0.48, 0.72, 0.88, 0.9], dtype=np.float32)
        self.row = None

    def update_hand(self, joints: np.ndarray) -> None:
        self.data.qpos[self.hand_q] = joints
        mujoco.mj_kinematics(self.model, self.data)
        palm_rotation = self.data.xmat[self.palm].reshape(3, 3)
        self.positions = (self.data.geom_xpos[self.geoms] - self.data.xpos[self.palm]) @ palm_rotation
        self.rotations = palm_rotation.T @ self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)

    def draw(self, scene, targets: GraspTargets, rows: list[int], selected: int, pose: np.ndarray,
             show_markers: bool) -> None:
        selected_row = rows[selected]
        position, quaternion = candidates.in_base(pose, targets.positions[selected_row], targets.quaternions[selected_row])
        if self.row != selected_row:
            self.update_hand(targets.joints[selected_row])
            self.row = selected_row
        rotation = Rotation.from_quat(quaternion).as_matrix()
        for geom_id, point, matrix in zip(self.geoms, self.positions, self.rotations, strict=True):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_MESH, self.model.geom_size[geom_id],
                                position + rotation @ point, (rotation @ matrix).ravel(), self.selected_color)
            # MuJoCo uses 2 * mesh ID for the visual surface and 2 * mesh ID + 1 for its convex hull.
            geom.dataid = 2 * int(self.model.geom_dataid[geom_id])
            scene.ngeom += 1
        if show_markers:
            positions = pose[:3] + candidates.rotate(pose[3:], targets.positions[rows])
            for label, point in enumerate(positions):
                if scene.ngeom >= scene.maxgeom:
                    break
                geom = scene.geoms[scene.ngeom]
                color = self.selected_color if label == selected else self.marker_color
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, self.mark_size, point, self.identity, color)
                geom.label = str(label)
                scene.ngeom += 1
