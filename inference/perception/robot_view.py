"""The robot as the camera sees it, for the tracker's occlusion handling (fp_tracking.py).

The policy server publishes the measured joints on its diagnostics socket (``robot_state``, protocol.py).
:class:`RobotStates` keeps the last seconds of them, :class:`RobotModel` poses the URDF's collision meshes with them
(numpy kinematics, no simulator) and :class:`RobotObserver` returns, for a frame's capture time, the robot's surface
points and the flange pose in the camera frame.
"""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "assets/fr3_sharpa/urdf/fr3_sharpa_v3_axialnut.urdf"
HAND_BASE_LINK = "fr3_link8"
"""The flange: every link from here to the hand's base moves as one body."""


@dataclass(frozen=True)
class RobotView:
    """The robot at a frame's capture time, in the camera's optical frame."""

    points: np.ndarray
    """(N, 3) points on the robot's surface [m]."""
    hand: np.ndarray
    """(4, 4) pose of the flange."""


def _transform(element: ET.Element | None) -> np.ndarray:
    pose = np.eye(4)
    if element is not None:
        pose[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in element.get("rpy", "0 0 0").split()]).as_matrix()
        pose[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return pose


class RobotModel:
    """The URDF's links, their collision surfaces as points, and the forward kinematics.

    The joint positions are in the URDF's order of revolute joints: the FR3's seven, then the hand's
    (``robot_settings.yaml``: ``fr3.joint_names`` + ``sharpa.joint_names``).
    """

    def __init__(self, urdf: Path = URDF, spacing_m: float = 0.005, arm_spacing_m: float = 0.010):
        """
        Args:
            urdf: The robot description; its mesh files are relative to it.
            spacing_m: The size of the cells that each keep one surface point, from the flange on (the hand reaches
                closest to the camera). The tracker's grid cell is 4 pixels, 2.7 mm at the 0.46 m the hand comes to
                with the calibrated camera, and it widens the robot by two cells.
            arm_spacing_m: The same for the arm's links, 0.7 m and more from the camera.
        """
        robot = ET.parse(urdf).getroot()
        links = {link.get("name"): index for index, link in enumerate(robot.findall("link"))}
        joints = robot.findall("joint")
        self.joint_names = [joint.get("name") for joint in joints if joint.get("type") == "revolute"]
        parents = {joint.find("child").get("link"): joint.find("parent").get("link") for joint in joints}

        def depth(link: str) -> int:
            return 0 if link not in parents else 1 + depth(parents[link])

        # Parents before children: one pass over the joints poses every link.
        joints = sorted(joints, key=lambda joint: depth(joint.find("child").get("link")))
        self.parent = np.array([links[joint.find("parent").get("link")] for joint in joints])
        self.child = np.array([links[joint.find("child").get("link")] for joint in joints])
        self.origin = np.stack([_transform(joint.find("origin")) for joint in joints])
        self.position = np.array([self.joint_names.index(joint.get("name")) if joint.get("type") == "revolute" else -1
                                  for joint in joints])
        axes = np.array([[float(v) for v in joint.find("axis").get("xyz").split()]
                         if joint.get("type") == "revolute" else [0.0, 0.0, 0.0] for joint in joints])
        x, y, z = (axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)).T
        zero = np.zeros(len(joints))
        self.skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
        self.skew_squared = self.skew @ self.skew
        self.links = len(links)
        self.root = next(index for name, index in links.items() if name not in parents)
        self.hand_base = links[HAND_BASE_LINK]

        points, self.spans = [], []
        count = 0
        for link in robot.findall("link"):
            name = link.get("name")
            spacing = spacing_m if depth(name) >= depth(HAND_BASE_LINK) else arm_spacing_m
            for collision in link.findall("collision"):
                mesh = trimesh.load(urdf.parent / collision.find("geometry/mesh").get("filename"), force="mesh")
                mesh.apply_transform(_transform(collision.find("origin")))
                # One point per occupied cell of a ``spacing`` lattice: no part of the surface is left without one.
                dense, _ = trimesh.sample.sample_surface(mesh, int(np.ceil(16 * mesh.area / spacing**2)) + 64, seed=0)
                _, kept = np.unique(np.floor(dense / spacing).astype(np.int64), axis=0, return_index=True)
                surface = dense[np.sort(kept)]
                points.append(surface)
                # The points of one collision mesh are contiguous: one product per mesh poses them.
                self.spans.append((links[link.get("name")], count, count + len(surface)))
                count += len(surface)
        self.points = np.concatenate(points)

    def link_poses(self, q: np.ndarray) -> np.ndarray:
        """(links, 4, 4) poses of the links in the root link's frame for the joint positions ``q`` [rad]."""
        angle = np.where(self.position >= 0, np.asarray(q, dtype=np.float64)[self.position], 0.0)
        local = self.origin.copy()
        rotation = (np.eye(3) + np.sin(angle)[:, None, None] * self.skew
                    + (1.0 - np.cos(angle))[:, None, None] * self.skew_squared)
        local[:, :3, :3] = self.origin[:, :3, :3] @ rotation
        poses = np.empty((self.links, 4, 4))
        poses[self.root] = np.eye(4)
        for joint, (parent, child) in enumerate(zip(self.parent, self.child)):
            poses[child] = poses[parent] @ local[joint]
        return poses

    def surface(self, poses: np.ndarray) -> np.ndarray:
        """(N, 3) surface points for the link poses, in the frame the poses are in."""
        surface = np.empty_like(self.points)
        for link, start, end in self.spans:
            surface[start:end] = self.points[start:end] @ poses[link, :3, :3].T + poses[link, :3, 3]
        return surface


class RobotStates:
    """The measured joint positions of the last seconds by their stamps. Any thread may add or read."""

    def __init__(self, history_s: float = 2.0, gap_max_s: float = 0.1, hold_max_s: float = 0.03):
        """
        Args:
            history_s: The stamps kept.
            gap_max_s: The widest interval between two states that is interpolated.
            hold_max_s: The longest time after the newest state that still reads it.
        """
        self.history_s, self.gap_max_s, self.hold_max_s = history_s, gap_max_s, hold_max_s
        self.lock = threading.Lock()
        self.stamps: deque[float] = deque()
        self.positions: deque[np.ndarray] = deque()

    def add(self, stamp: float, q: np.ndarray) -> None:
        with self.lock:
            if self.stamps and stamp <= self.stamps[-1]:
                return
            self.stamps.append(stamp)
            self.positions.append(np.asarray(q, dtype=np.float64))
            while self.stamps[0] < stamp - self.history_s:
                self.stamps.popleft()
                self.positions.popleft()

    def at(self, stamp: float) -> np.ndarray | None:
        """The joint positions at ``stamp`` (linear between its neighbours), None when no state covers it."""
        with self.lock:
            after = bisect.bisect_left(self.stamps, stamp)
            if after == len(self.stamps):
                held = self.stamps and stamp - self.stamps[-1] <= self.hold_max_s
                return self.positions[-1].copy() if held else None
            if self.stamps[after] == stamp:
                return self.positions[after].copy()
            if after == 0 or self.stamps[after] - self.stamps[after - 1] > self.gap_max_s:
                return None
            weight = (stamp - self.stamps[after - 1]) / (self.stamps[after] - self.stamps[after - 1])
            return (1.0 - weight) * self.positions[after - 1] + weight * self.positions[after]


def subscribe_robot_states(states: RobotStates, endpoint: str, stop: threading.Event) -> threading.Thread:
    """Starts the thread that fills ``states`` from the policy server's diagnostics socket at ``endpoint``."""
    import zmq

    from inference.zmq_io import protocol as p

    def receive() -> None:
        with zmq.Context.instance().socket(zmq.SUB) as socket:
            socket.linger = 0
            socket.rcvtimeo = 200
            socket.setsockopt_string(zmq.SUBSCRIBE, p.ROBOT_STATE)
            socket.connect(endpoint)
            while not stop.is_set():
                try:
                    _, payload = socket.recv_multipart()
                except zmq.Again:
                    continue
                state = p.unpack(payload)
                states.add(p.number(state, "stamp"), np.r_[p.vector(state, "arm_q", p.ARM_JOINTS),
                                                           p.vector(state, "hand_q", p.HAND_JOINTS)])

    thread = threading.Thread(target=receive, name="robot-states", daemon=True)
    thread.start()
    return thread


class RobotObserver:
    """The robot's view at a capture time: ``observer(stamp)`` is a :class:`RobotView`, or None without the joints of
    that time (the policy server is not running, or the low-level PC is not publishing)."""

    def __init__(self, model: RobotModel, T_base_camera: np.ndarray, states: RobotStates):
        self.model, self.states = model, states
        self.T_camera_base = np.linalg.inv(T_base_camera)

    @classmethod
    def connect(cls, T_base_camera: np.ndarray, endpoint: str, stop: threading.Event) -> RobotObserver:
        """The observer of the robot whose joints the policy server publishes at ``endpoint`` (its diagnostics
        socket), until ``stop`` is set."""
        states = RobotStates()
        subscribe_robot_states(states, endpoint, stop)
        return cls(RobotModel(), T_base_camera, states)

    def __call__(self, stamp: float) -> RobotView | None:
        q = self.states.at(stamp)
        if q is None:
            return None
        poses = self.T_camera_base @ self.model.link_poses(q)
        return RobotView(self.model.surface(poses), poses[self.model.hand_base])


__all__ = ["RobotModel", "RobotObserver", "RobotStates", "RobotView", "subscribe_robot_states"]
