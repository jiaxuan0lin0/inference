"""The hand's link poses as the real hand computes them: forward kinematics of joint readings on a palm pose.

The chains palm (``right_hand_C_MC``) -> link of the deployment URDF (robots/sharpa_kinematics.SHARPA_URDF_PATH, the
file the simulated USD was converted from): every joint a fixed origin (xyz, rpy) and, for a revolute joint, a turn
about its axis by the joint's reading, composed as ``T_child = T_parent * Trans(xyz) * Rot(rpy) * Rot(axis, q)``
(SharpaHandGeometry.link_frames). The constants are computed once in float64 and stored in float32; ONE Warp launch
over (environment, link) composes every link's world pose [x, y, z, qx, qy, qz, qw] from the palm's world pose and the
joint readings (N, articulation joints), in float32 without contraction.

The actor's hand-object geometry (core/mdp/hand_object_geometry.py) reads it with the sensor model's measured joints
(delayed, with the reading noise) on the measured palm pose: the keypoints the robot computes from its encoders. With
the live joints and the live palm it reproduces the simulator's link poses to float32 rounding (tests).
"""
from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import warp as wp

from manipulation.robots.sharpa_kinematics import SHARPA_ROOT_LINK_NAME, SHARPA_URDF_PATH

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False, "fast_math": False})

# The deepest palm -> link chain of the hand (the thumb's and the pinky's distal phalanges: five revolute joints).
MAX_CHAIN = 8


def _rpy_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """(x, y, z, w) of R = Rz(yaw) Ry(pitch) Rx(roll), the URDF origin rotation."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                     cr * cp * cy + sr * sp * sy])


def _vector(text: str | None) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.zeros(3)


def urdf_chains(links, urdf_path: str | Path = SHARPA_URDF_PATH, root: str = SHARPA_ROOT_LINK_NAME):
    """Per link the joints from ``root`` to it: (name, type, xyz, rpy quaternion, unit axis) in chain order."""
    parent_joint = {}
    for joint in ET.parse(urdf_path).getroot().findall("joint"):
        kind = joint.attrib["type"]
        if kind not in ("revolute", "fixed"):
            raise ValueError(f"Unsupported URDF joint type {kind!r} ({joint.attrib['name']}).")
        origin, axis = joint.find("origin"), joint.find("axis")
        direction = _vector(None if axis is None else axis.attrib.get("xyz")) if kind == "revolute" else np.zeros(3)
        if kind == "revolute":
            direction = direction / np.linalg.norm(direction)
        parent_joint[joint.find("child").attrib["link"]] = (
            joint.find("parent").attrib["link"],
            (joint.attrib["name"], kind, _vector(None if origin is None else origin.attrib.get("xyz")),
             _rpy_quaternion(*_vector(None if origin is None else origin.attrib.get("rpy"))), direction))
    chains = []
    for link in links:
        chain, current = [], link
        while current != root:
            if current not in parent_joint:
                raise ValueError(f"{link} is not below {root} in {urdf_path}.")
            current, joint = parent_joint[current]
            chain.append(joint)
        if len(chain) > MAX_CHAIN:
            raise ValueError(f"{link}: a chain of {len(chain)} joints exceeds {MAX_CHAIN}.")
        chains.append(chain[::-1])
    return chains


@wp.kernel
def _link_poses(joint_pos: wp.array2d(dtype=wp.float32), palm_pose: wp.array2d(dtype=wp.float32),
                steps: wp.array(dtype=wp.int32), translation: wp.array2d(dtype=wp.vec3),
                rotation: wp.array2d(dtype=wp.quat), axis: wp.array2d(dtype=wp.vec3),
                joint: wp.array2d(dtype=wp.int32), out: wp.array3d(dtype=wp.float32)):
    env, link = wp.tid()
    p = wp.vec3(palm_pose[env, 0], palm_pose[env, 1], palm_pose[env, 2])
    q = wp.quat(palm_pose[env, 3], palm_pose[env, 4], palm_pose[env, 5], palm_pose[env, 6])
    for s in range(steps[link]):
        p = p + wp.quat_rotate(q, translation[link, s])
        q = q * rotation[link, s]
        j = joint[link, s]
        if j >= 0:
            q = q * wp.quat_from_axis_angle(axis[link, s], joint_pos[env, j])
    out[env, link, 0] = p[0]
    out[env, link, 1] = p[1]
    out[env, link, 2] = p[2]
    out[env, link, 3] = q[0]
    out[env, link, 4] = q[1]
    out[env, link, 5] = q[2]
    out[env, link, 6] = q[3]


class HandLinkKinematics:
    """The world poses (N, len(links), 7) of ``links`` from joint readings (N, J) of the articulation ``robot`` on a palm
    pose (N, 7): one launch per call into a persistent buffer (``out``)."""

    def __init__(self, robot, links, num_envs: int, device, urdf_path: str | Path = SHARPA_URDF_PATH) -> None:
        self.links = tuple(links)
        chains = urdf_chains(self.links, urdf_path)
        names = sorted({joint[0] for chain in chains for joint in chain if joint[1] == "revolute"})
        ids, found = robot.find_joints(names, preserve_order=True)
        if list(found) != names:
            raise RuntimeError(f"Hand joints {names} resolve to {found}.")
        column = dict(zip(names, (int(i) for i in ids)))
        count = len(self.links)
        translation = np.zeros((count, MAX_CHAIN, 3), np.float32)
        rotation = np.zeros((count, MAX_CHAIN, 4), np.float32)
        rotation[..., 3] = 1.0
        axis = np.zeros((count, MAX_CHAIN, 3), np.float32)
        joint = np.full((count, MAX_CHAIN), -1, np.int32)
        for row, chain in enumerate(chains):
            for step, (name, kind, xyz, quaternion, direction) in enumerate(chain):
                translation[row, step], rotation[row, step], axis[row, step] = xyz, quaternion, direction
                joint[row, step] = column[name] if kind == "revolute" else -1
        self.device = torch.device(device)
        tensor = lambda value: torch.as_tensor(value, device=self.device).contiguous()  # noqa: E731
        self._steps = tensor(np.asarray([len(chain) for chain in chains], np.int32))
        self._translation, self._rotation, self._axis, self._joint = (tensor(translation), tensor(rotation),
                                                                      tensor(axis), tensor(joint))
        self.out = torch.zeros(num_envs, count, 7, device=self.device)
        self._launch = None
        if self.device.type == "cuda":
            from ..kernels.launch import CachedLaunch

            self._launch = CachedLaunch(_link_poses, self.device)

    def __call__(self, joint_pos: torch.Tensor, palm_pose: torch.Tensor) -> torch.Tensor:
        """ONE launch over (environment, link): the links' world poses into ``out``."""
        args = (joint_pos.contiguous(), palm_pose.contiguous(), self._steps, self._translation, self._rotation,
                self._axis, self._joint, self.out)
        dim = (self.out.shape[0], self.out.shape[1])
        if self._launch is not None:
            self._launch(dim, args)
        else:
            wp.launch(_link_poses, dim=dim, inputs=[wp.from_torch(args[0]), wp.from_torch(args[1]),
                                                    wp.from_torch(self._steps), wp.from_torch(self._translation,
                                                                                              dtype=wp.vec3),
                                                    wp.from_torch(self._rotation, dtype=wp.quat),
                                                    wp.from_torch(self._axis, dtype=wp.vec3),
                                                    wp.from_torch(self._joint), wp.from_torch(self.out)],
                      device=str(self.device))
        return self.out


def kinematics_contract(links, urdf_path: str | Path = SHARPA_URDF_PATH) -> dict:
    """The checkpoint's record of the forward kinematics of ``links``."""
    return {"source": "deployment_urdf_forward_kinematics_from_the_palm", "root_link": SHARPA_ROOT_LINK_NAME,
            "urdf": Path(urdf_path).name, "urdf_sha256": hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest(),
            "links": list(links), "composition": "T_parent_Trans_xyz_Rot_rpy_Rot_axis_q_float32_one_warp_launch"}


__all__ = ["HandLinkKinematics", "MAX_CHAIN", "kinematics_contract", "urdf_chains"]
