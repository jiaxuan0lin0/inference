"""The runtime's data types: what the robot reads, the episode's task and the command sent back once per control step.

Every pose and position is in the FR3 base frame (link0: the frame the arm's joint chain starts from; z up), metres and
quaternions ``(x, y, z, w)``. Joint vectors are in the FR3 joint order (``fr3_joint1`` .. ``fr3_joint7``) and the
Sharpa order ``manipulation.robots.SHARPA_JOINT_NAMES``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Reading:
    """The robot's readings at a control step."""

    arm_q: np.ndarray
    """(7,) measured FR3 joint positions [rad]."""
    arm_dq: np.ndarray
    """(7,) measured FR3 joint velocities [rad/s]."""
    hand_q: np.ndarray
    """(22,) measured Sharpa joint positions [rad]."""
    hand_dq: np.ndarray
    """(22,) measured Sharpa joint velocities [rad/s]."""
    object_pose: np.ndarray
    """(7,) the latest perceived object pose, xyz [m] + quaternion xyzw: the pose of the object mesh's own frame (the
    frame of the mesh given to :meth:`InferenceRuntime.set_object`) in the FR3 base frame."""
    object_age_s: float
    """Now minus the camera capture time of ``object_pose`` [s]. Not an actor input (the trained policy reads no pose
    age); the policy node checks it against training's object pose delay range and logs it."""


@dataclass
class TaskSpec:
    """The episode's target, fixed for the episode."""

    palm_position_object: np.ndarray
    """(3,) the final palm (``right_hand_C_MC``) position in the object mesh's frame [m]."""
    palm_quaternion_object: np.ndarray
    """(4,) the final palm orientation in the object mesh's frame, xyzw (normalized here, as training does)."""
    hand_q_target: np.ndarray
    """(22,) the final grasp's hand joint positions [rad]."""
    lift_height_m: float
    """H: the lift target is the object frame's origin at height H above the FR3 base (training draws H from
    U(0.25, 0.35) m per episode)."""


@dataclass
class RobotCommand:
    """The commands of one control step, held until the next step."""

    arm_q_target: np.ndarray
    """(7,) the held FR3 joint target [rad]; the low-level controller ramps to it over the control step and runs the
    joint PD."""
    hand_q_target: np.ndarray
    """(22,) the MIT position target q* [rad]."""
    hand_qd_target: np.ndarray
    """(22,) the MIT velocity target qd* (always zero) [rad/s]."""
    hand_tau_ff: np.ndarray
    """(22,) the MIT feed-forward torque [N m]."""


@dataclass(frozen=True)
class HubCheckpoint:
    """A file in a Hugging Face model repository: the checkpoint or the frozen shape encoder (``InferenceRuntime``
    downloads it with ``huggingface_hub.hf_hub_download``: the hub's own cache, the token of the standard Hugging Face
    login)."""

    repo_id: str
    """The repository, ``owner/name``."""
    filename: str
    """The file's path in the repository."""
    revision: str = "main"
    """A branch, tag or commit hash."""


__all__ = ["HubCheckpoint", "Reading", "RobotCommand", "TaskSpec"]
