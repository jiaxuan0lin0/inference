"""The ZeroMQ protocol between the policy PC (``policy_server``) and the low-level robot PC (FR3 + Sharpa), in place of
the ROS 2 topics of ``inference/ros2`` (same contents, same timing).

Sockets. The policy PC binds every socket; the other PCs connect to its address:

=========================  =====  ============  ==========================================================
socket (policy PC side)    port   peer          messages
=========================  =====  ============  ==========================================================
SUB  ``state``             5555   PUB           ``arm_state``, ``hand_state`` (low-level PC),
                                                ``object_pose`` (perception, ``ros_pose_bridge``)
PUB  ``arm``               5556   SUB           ``arm_target`` (once per 60 Hz policy step)
PUB  ``hand``              5557   SUB           ``hand_command`` (every 240 Hz tick, zero-order hold)
PUB  ``diagnostics``       5558   SUB           ``policy_step`` (per step), ``episode`` (start / end)
REP  ``control``           5559   REQ           ``run_grasp``, ``cancel``, ``status``
=========================  =====  ============  ==========================================================

Frames. A PUB/SUB message is two frames ``[topic, payload]``; a REQ/REP message is one frame ``payload``. The topic is
the ASCII message name; the payload a msgpack map. Numbers are float64 (``float``) or int64 (``int``), vectors msgpack
arrays of floats - every msgpack library reads them (C++: msgpack-c / cppzmq; Python: msgpack).

Joint orders: arm ``fr3_joint1`` .. ``fr3_joint7``; hand ``inference.runtime.robot.HAND_JOINT_NAMES`` (22, the order of
inference/robot_settings.yaml). Frames: every pose in the FR3 base frame (link0), metres, quaternions xyzw.

Clocks: ``stamp`` is Unix time [s] (``time.time()``; ROS time is the same clock). The policy's object age is its own
clock minus the pose's capture stamp: the PCs need synchronized clocks (PTP / chrony), as with ROS 2.

Messages (payload fields):

``arm_state``     low-level -> policy, at its own rate (>= 240 Hz; kHz is fine)
    ``stamp`` measurement time, ``q`` (7) [rad], ``dq`` (7) [rad/s]
``hand_state``    low-level -> policy, at its own rate (>= 240 Hz)
    ``stamp``, ``q`` (22) [rad], ``dq`` (22) [rad/s]
    Both joint-state messages may include ``hardware_enabled: true`` from the execution-enabled hardware bridge.
``object_pose``   perception -> policy, per fused estimate (30 Hz cameras)
    ``stamp`` the image's capture time, ``pose`` (7) xyz + xyzw (the aligned mesh's frame in the base frame),
    optional ``camera_id``, ``score``
``arm_target``    policy -> low-level, once per policy step (60 Hz)
    ``stamp`` the step's reading time, ``seq``, ``q_target`` (7) [rad]: the held joint target; ramp to it linearly over
    one control step (1/60 s) and track the ramp with the joint PD + gravity compensation (ROBOT_SETTINGS.md)
``hand_command``  policy -> low-level, every 240 Hz tick (the newest step's command, repeated until the next one)
    ``stamp``, ``seq``, ``q`` (22) [rad], ``qd`` (22, zeros) [rad/s], ``tau_ff`` (22) [N m]:
    ``set_mit_control(q, qd, tau_ff)`` with the training's MIT gains, set once before the episode (ROBOT_SETTINGS.md)
``policy_step``   policy -> diagnostics, per computed step: the ages, delays and step time (``PolicyStep.msg``);
    ``held``: the step repeated the previous command (the object pose was older than training's range)
``episode``       policy -> diagnostics: ``{"event": "start" | "end", ...}`` (the end carries the result)
``robot_state``   policy -> diagnostics, at the policy rate, in and between episodes: the newest measured joints,
    ``stamp`` (the older of the arm's and the hand's), ``arm_q`` (7), ``hand_q`` (22) [rad]. The object tracker reads
    them to know where the robot is in the camera image (perception/robot_view.py)

Control (REQ -> REP, one reply per request):

``{"cmd": "run_grasp", "mesh_path", "palm_position_object" (3), "palm_quaternion_object" (4, xyzw),
   "hand_q_target" (22), "lift_height_m"}`` -> ``{"ok": true}`` once the episode starts (after the object is encoded),
   ``{"ok": false, "error"}`` when rejected (an episode runs, an input has not arrived, a bad field)
   In hardware mode, the optional ``preview_pose`` (7) allows the server to recheck the operator's preview pose before moving.
   A server started with ``--preview-session`` requires that session ID in ``preview_session`` and a ``preview_pose``.
``{"cmd": "cancel"}`` -> ``{"ok": true, "running": bool}``: the running episode ends at its next policy step
``{"cmd": "status"}`` -> ``{"ok": true, "running", "inputs": {topic: age [s] or null}, "last_result"}``
   ``robot_state`` contains the latest measured ``arm_q`` (7), ``hand_q`` (22), and their oldest ``stamp`` when both are fresh.

After an episode ends (length, cancel, stale input or error) the policy stops publishing: the low-level PC holds the
last targets. The e-stop is the safety.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import msgpack
import numpy as np

STATE_PORT = 5555
ARM_PORT = 5556
HAND_PORT = 5557
DIAGNOSTICS_PORT = 5558
CONTROL_PORT = 5559

ARM_STATE = "arm_state"
HAND_STATE = "hand_state"
OBJECT_POSE = "object_pose"
ARM_TARGET = "arm_target"
HAND_COMMAND = "hand_command"
POLICY_STEP = "policy_step"
EPISODE = "episode"
ROBOT_STATE = "robot_state"
INPUT_TOPICS = (ARM_STATE, HAND_STATE, OBJECT_POSE)

ARM_JOINTS = 7
HAND_JOINTS = 22


def pack(payload: dict) -> bytes:
    return msgpack.packb(payload, default=_default, use_bin_type=True)


def unpack(data: bytes) -> dict:
    return msgpack.unpackb(data, raw=False)


def message(topic: str, payload: dict) -> list[bytes]:
    """The two frames of a PUB message."""
    return [topic.encode(), pack(payload)]


def _default(value):
    if isinstance(value, np.ndarray):
        return value.astype(np.float64).tolist() if value.dtype.kind == "f" else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot pack {type(value).__name__}")


def vector(payload: dict, field: str, size: int) -> np.ndarray:
    """``payload[field]`` as a finite float64 vector of ``size`` values (ValueError otherwise)."""
    if field not in payload:
        raise ValueError(f"missing field {field!r}")
    values = np.asarray(payload[field], dtype=np.float64)
    if values.shape != (size,):
        raise ValueError(f"{field!r} has shape {values.shape}, expected ({size},)")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{field!r} is not finite")
    return values


def number(payload: dict, field: str) -> float:
    if field not in payload:
        raise ValueError(f"missing field {field!r}")
    value = float(payload[field])
    if not math.isfinite(value):
        raise ValueError(f"{field!r} is not finite")
    return value


@dataclass
class JointState:
    stamp: float
    q: np.ndarray
    dq: np.ndarray
    hardware_enabled: bool = False

    @classmethod
    def decode(cls, payload: dict, joints: int) -> JointState:
        return cls(number(payload, "stamp"), vector(payload, "q", joints), vector(payload, "dq", joints),
                   payload.get("hardware_enabled") is True)


@dataclass
class ObjectPose:
    stamp: float
    pose: np.ndarray

    @classmethod
    def decode(cls, payload: dict) -> ObjectPose:
        pose = vector(payload, "pose", 7)
        if not 0.5 < np.linalg.norm(pose[3:]) < 1.5:
            raise ValueError("'pose' quaternion is not near unit length")
        return cls(number(payload, "stamp"), pose)


def pose_moved(reference: np.ndarray, current: np.ndarray) -> bool:
    """Whether the tracked object moved more than 2 cm or 10 degrees since the preview."""
    if np.linalg.norm(reference[:3] - current[:3]) > 0.02:
        return True
    a, b = reference[3:], current[3:]
    return abs(np.dot(a, b)) < math.cos(math.radians(5)) * np.linalg.norm(a) * np.linalg.norm(b)


DECODERS = {
    ARM_STATE: lambda payload: JointState.decode(payload, ARM_JOINTS),
    HAND_STATE: lambda payload: JointState.decode(payload, HAND_JOINTS),
    OBJECT_POSE: ObjectPose.decode,
}

__all__ = [
    "ARM_JOINTS", "ARM_PORT", "ARM_STATE", "ARM_TARGET", "CONTROL_PORT", "DECODERS", "DIAGNOSTICS_PORT", "EPISODE",
    "HAND_COMMAND", "HAND_JOINTS", "HAND_PORT", "HAND_STATE", "INPUT_TOPICS", "JointState", "OBJECT_POSE",
    "ObjectPose", "POLICY_STEP", "ROBOT_STATE", "STATE_PORT", "message", "number", "pack", "unpack", "vector",
]
