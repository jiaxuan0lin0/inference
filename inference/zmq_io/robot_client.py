"""The low-level robot PC's side of the protocol (protocol.py), a reference for its implementation, and a simulated
low-level PC for testing the policy server without the robot:

    python -m inference.zmq_io.robot_client --policy-host 127.0.0.1 --fake      # a simulated FR3 + Sharpa + object

:class:`RobotLink` is what the low-level PC's Python process would use (a C++ process does the same with cppzmq and
msgpack-c): publish the joint states at the controllers' rate, and take the newest arm target and hand command.
"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np
import zmq

from . import protocol as p


class RobotLink:
    """Connects to the policy PC: PUB to its state port, SUB to its arm and hand ports (each socket used by one
    thread: call :meth:`publish_arm_state` / :meth:`publish_hand_state` from one thread and the ``take`` methods from
    one thread, or guard them)."""

    def __init__(self, policy_host: str, context: zmq.Context | None = None, *, state_port: int = p.STATE_PORT,
                 arm_port: int = p.ARM_PORT, hand_port: int = p.HAND_PORT, hardware_enabled: bool = False):
        self.context = context or zmq.Context.instance()
        self.hardware_enabled = hardware_enabled
        self.state = self.context.socket(zmq.PUB)
        self.state.setsockopt(zmq.LINGER, 0)
        self.state.setsockopt(zmq.SNDHWM, 100)
        self.state.connect(f"tcp://{policy_host}:{state_port}")
        self.arm = self._subscriber(policy_host, arm_port, p.ARM_TARGET)
        self.hand = self._subscriber(policy_host, hand_port, p.HAND_COMMAND)

    def _subscriber(self, host: str, port: int, topic: str) -> zmq.Socket:
        socket = self.context.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SUBSCRIBE, topic.encode())
        socket.connect(f"tcp://{host}:{port}")
        return socket

    def publish_arm_state(self, q: np.ndarray, dq: np.ndarray, stamp: float | None = None) -> None:
        self.state.send_multipart(p.message(p.ARM_STATE, {"stamp": time.time() if stamp is None else stamp,
                                                          "q": np.asarray(q), "dq": np.asarray(dq),
                                                          "hardware_enabled": self.hardware_enabled}))

    def publish_hand_state(self, q: np.ndarray, dq: np.ndarray, stamp: float | None = None) -> None:
        self.state.send_multipart(p.message(p.HAND_STATE, {"stamp": time.time() if stamp is None else stamp,
                                                           "q": np.asarray(q), "dq": np.asarray(dq),
                                                           "hardware_enabled": self.hardware_enabled}))

    @staticmethod
    def _newest(socket: zmq.Socket) -> dict | None:
        newest = None
        while True:
            try:
                _, payload = socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return None if newest is None else p.unpack(newest)
            newest = payload

    def pending_targets(self):
        """Yield every queued component for consumers that match arm and hand by policy step."""
        for topic, socket in ((p.ARM_TARGET, self.arm), (p.HAND_COMMAND, self.hand)):
            while True:
                try:
                    _, payload = socket.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                yield topic, p.unpack(payload)

    def take_arm_target(self) -> dict | None:
        """The newest ``arm_target`` since the last call (None if none): ``stamp``, ``seq``, ``q_target``."""
        return self._newest(self.arm)

    def take_hand_command(self) -> dict | None:
        """The newest ``hand_command`` since the last call (None if none): ``stamp``, ``seq``, ``q``, ``qd``,
        ``tau_ff``."""
        return self._newest(self.hand)

    def close(self) -> None:
        for socket in (self.state, self.arm, self.hand):
            socket.close(linger=0)


class FakeRobot:
    """A simulated low-level PC: joint states at ``state_hz`` (the arm and hand follow their targets with a first-order
    lag), and an object pose at 30 Hz, captured ``pose_latency_s`` before it is sent. Counts what it receives."""

    FR3_HOME = np.array([0.0, -np.pi / 4.0, 0.0, -3.0 * np.pi / 4.0, 0.0, np.pi / 2.0, np.pi / 4.0])

    def __init__(self, policy_host: str, *, state_hz: float = 1000.0, pose_latency_s: float = 0.05,
                 object_pose=(0.55, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0), context: zmq.Context | None = None):
        self.link = RobotLink(policy_host, context)
        self.state_hz = state_hz
        self.pose_latency_s = pose_latency_s
        self.object_pose = None if object_pose is None else np.asarray(object_pose, dtype=np.float64)
        self.arm_q = self.FR3_HOME.copy()
        self.hand_q = np.zeros(p.HAND_JOINTS)
        self.arm_target = self.arm_q.copy()
        self.hand_target = self.hand_q.copy()
        self.arm_targets: list[tuple[float, dict]] = []
        self.hand_commands: list[tuple[float, dict]] = []
        self.stop = threading.Event()

    def run(self) -> None:
        period = 1.0 / self.state_hz
        next_pose = start = time.monotonic()
        tick = 0
        lag = 1.0 - np.exp(-period / 0.03)
        while not self.stop.is_set():
            now = time.monotonic()
            for message in self._drain(self.link.arm):
                self.arm_targets.append((now, message))
                self.arm_target = np.asarray(message["q_target"])
            for message in self._drain(self.link.hand):
                self.hand_commands.append((now, message))
                self.hand_target = np.asarray(message["q"])
            arm_dq = (self.arm_target - self.arm_q) * lag / period
            hand_dq = (self.hand_target - self.hand_q) * lag / period
            self.arm_q += arm_dq * period
            self.hand_q += hand_dq * period
            self.link.publish_arm_state(self.arm_q, arm_dq)
            self.link.publish_hand_state(self.hand_q, hand_dq)
            if self.object_pose is not None and now >= next_pose:
                self.link.state.send_multipart(p.message(p.OBJECT_POSE, {
                    "stamp": time.time() - self.pose_latency_s, "pose": self.object_pose}))
                next_pose += 1.0 / 30.0
            tick += 1
            wait = start + tick * period - time.monotonic()
            if wait > 0:
                time.sleep(wait)

    @staticmethod
    def _drain(socket: zmq.Socket) -> list[dict]:
        messages = []
        while True:
            try:
                messages.append(p.unpack(socket.recv_multipart(zmq.NOBLOCK)[1]))
            except zmq.Again:
                return messages

    def close(self) -> None:
        self.link.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--fake", action="store_true", help="run the simulated low-level PC")
    parser.add_argument("--live-object-pose", action="store_true", help="let the camera supply the object pose")
    parser.add_argument("--state-hz", type=float, default=1000.0)
    args = parser.parse_args()
    if not args.fake:
        parser.error("only --fake runs here; RobotLink is the library for the low-level PC")
    kwargs = {"object_pose": None} if args.live_object_pose else {}
    robot = FakeRobot(args.policy_host, state_hz=args.state_hz, **kwargs)
    pose_source = "camera supplies object pose" if args.live_object_pose else "object pose at 30 Hz"
    print(f"fake robot: states at {args.state_hz:.0f} Hz -> {args.policy_host} | {pose_source}", flush=True)
    try:
        robot.run()
    except KeyboardInterrupt:
        pass
    finally:
        print(f"received {len(robot.arm_targets)} arm targets, {len(robot.hand_commands)} hand commands")
        robot.close()


if __name__ == "__main__":
    main()
