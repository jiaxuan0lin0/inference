"""Connect the FR3 + Sharpa controller's JSON reference interface to the grasp policy."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import time
from pathlib import Path

import numpy as np
import yaml
import zmq

from inference.zmq_io import protocol as p
from inference.zmq_io.robot_client import RobotLink

INFERENCE = Path(__file__).resolve().parents[1] / "inference"
DEFAULT_POLICY_CONFIG = INFERENCE / "zmq_io" / "config.yaml"
DEFAULT_SETTINGS = INFERENCE / "robot_settings.yaml"
COMMAND_TIMEOUT_S = 0.1
CLOCK_TOLERANCE_S = 0.01
LIMIT_TOLERANCE = 1e-6


def reply(arm_q: np.ndarray, hand_q: np.ndarray, hand_tau: np.ndarray) -> dict:
    return {"arm_q": arm_q.tolist(), "arm_dq": None,
            "hand_q": hand_q.tolist(), "hand_tau_ff": hand_tau.tolist()}


def velocity(state: dict, joints: int, q: np.ndarray, previous: np.ndarray | None,
             dt: float) -> np.ndarray | None:
    for field in ("velocity", "velocities"):
        if field in state:
            return p.vector(state, field, joints)
    if previous is not None and 0 < dt <= COMMAND_TIMEOUT_S:
        with np.errstate(over="ignore", invalid="ignore"):
            dq = (q - previous) / dt
        if np.isfinite(dq).all():
            return dq
    return None


class GraspBridge:
    def __init__(self, link: RobotLink, diagnostics: zmq.Socket, settings: dict,
                 object_max_age_s: float, *, execute: bool = False):
        self.link, self.diagnostics = link, diagnostics
        self.execute = execute
        self.object_max_age_s = object_max_age_s
        self.arm_limits = np.asarray(settings["fr3"]["pc_command"]["held_target_limits_rad"])
        self.hand_limits = np.asarray(settings["sharpa"]["command_range_rad"])
        self.hand_effort = p.vector(settings["sharpa"], "effort_limit_nm", p.HAND_JOINTS)
        self.policy_hz = settings["common"]["policy_rate_hz"]
        arm_step = np.asarray(settings["fr3"]["pc_command"]["max_joint_speed_rad_s"]) / self.policy_hz
        self.recovery_step = np.r_[arm_step, settings["sharpa"]["position_increment_rad"],
                                   settings["sharpa"]["feedforward_increment_nm"]]
        self.session_id = None
        self.last_request = -math.inf
        self.elapsed = -math.inf
        self.arm_q = self.hand_q = None
        self.episode_event_stamp = -math.inf
        self.faulted_start = None
        self.disarm()

    def disarm(self) -> None:
        self.episode_start = None
        self.continuous = False
        self.pending = {}
        self.accepted_stamp = -math.inf
        self.reply_reason = "idle"
        self.command = None
        self.recovery = None

    def _hold(self, arm_q, hand_q, received):
        if self.execute and self.continuous and self.command is not None:
            # Measured positions can be outside the soft target range. Start recovery at its nearest legal point.
            positions = np.r_[np.clip(arm_q, *self.arm_limits.T), np.clip(hand_q, *self.hand_limits.T)]
            self.recovery = (received, np.r_[positions, np.zeros(p.HAND_JOINTS)])
        return reply(arm_q, hand_q, np.zeros(p.HAND_JOINTS))

    def _resume(self, command, received):
        if self.recovery is None:
            return command
        previous_time, previous = self.recovery
        desired = np.r_[command["arm_q"], command["hand_q"], command["hand_tau_ff"]]
        limit = self.recovery_step * np.clip((received - previous_time) * self.policy_hz, 0., 1.)
        delta = desired - previous
        if np.all(np.abs(delta) <= limit):
            self.recovery = None
            return command
        applied = previous + np.clip(delta, -limit, limit)
        self.recovery = received, applied
        self.reply_reason = "policy_resuming"
        arm, hand, torque = np.split(applied, [p.ARM_JOINTS, p.ARM_JOINTS + p.HAND_JOINTS])
        return reply(arm, hand, torque)

    def interrupt(self) -> None:
        if self.continuous:
            self.faulted_start = self.episode_start
            self.link.hardware_enabled = False  # End this run on the policy server as well.
        self.disarm()

    def _remember(self, topic: str, message: dict, now: float) -> None:
        if self.episode_start is None:
            return
        stamp, seq = p.number(message, "stamp"), message["seq"]
        if (type(seq) is int and seq >= 0 and stamp >= self.episode_start and stamp > self.accepted_stamp
                and -CLOCK_TOLERANCE_S <= now - stamp <= COMMAND_TIMEOUT_S):
            self.pending.setdefault((stamp, seq), {})[topic] = message

    def _read_diagnostics(self, now: float) -> None:
        while True:
            try:
                topic, payload = self.diagnostics.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return
            message = p.unpack(payload)
            stamp = p.number(message, "stamp")
            if topic == p.EPISODE.encode():
                if (self.faulted_start is not None and message.get("event") == "end"
                        and self.faulted_start < stamp <= now + CLOCK_TOLERANCE_S):
                    self.link.hardware_enabled = self.execute
                    self.faulted_start = None
                if self.episode_event_stamp < stamp <= now + CLOCK_TOLERANCE_S:
                    self.episode_event_stamp = stamp
                    self.disarm()
                    if message.get("event") == "start":
                        self.episode_start = stamp
                        self.continuous = message.get("continuous") is True
            elif topic == p.POLICY_STEP.encode():
                self._remember(p.POLICY_STEP, message, now)

    def _validated_command(self, parts: dict):
        arm, hand, step = parts[p.ARM_TARGET], parts[p.HAND_COMMAND], parts[p.POLICY_STEP]
        arm_q = p.vector(arm, "q_target", p.ARM_JOINTS)
        hand_q = p.vector(hand, "q", p.HAND_JOINTS)
        hand_tau = p.vector(hand, "tau_ff", p.HAND_JOINTS)
        hand_dq = p.vector(hand, "qd", p.HAND_JOINTS)
        for q, limits in ((arm_q, self.arm_limits), (hand_q, self.hand_limits)):
            if np.any(q < limits[:, 0] - LIMIT_TOLERANCE) or np.any(q > limits[:, 1] + LIMIT_TOLERANCE):
                raise ValueError("policy requested a position outside the command limits")
        if np.any(hand_dq != 0) or np.any(np.abs(hand_tau) > self.hand_effort + LIMIT_TOLERANCE):
            raise ValueError("policy requested an unsupported Sharpa velocity or torque")
        stamp = p.number(step, "stamp")
        return stamp, stamp - p.number(step, "object_age_s"), reply(arm_q, hand_q, hand_tau)

    def _policy_reply(self, now: float) -> dict | None:
        self._read_diagnostics(now)
        for topic, message in self.link.pending_targets():
            self._remember(topic, message, now)
        if self.episode_start is None:
            self.reply_reason = "idle"
            return None

        # Keep newer partial steps across requests. Advance only to a complete, fresh step.
        now = time.time()
        self.pending = {key: parts for key, parts in self.pending.items()
                        if key[0] > self.accepted_stamp and now - key[0] <= COMMAND_TIMEOUT_S}
        newest = max((key for key, parts in self.pending.items() if len(parts) == 3), default=None)
        if newest is not None:
            self.command = self._validated_command(self.pending.pop(newest))
            self.accepted_stamp = newest[0]

        if self.command is None:
            self.reply_reason = "awaiting_step"
            return None
        stamp, pose_stamp, command = self.command
        self.command_age_ms = 1000 * (now - stamp)
        self.pose_age_ms = 1000 * (now - pose_stamp)
        fresh_command = -CLOCK_TOLERANCE_S <= now - stamp <= COMMAND_TIMEOUT_S
        fresh_pose = -CLOCK_TOLERANCE_S <= now - pose_stamp <= self.object_max_age_s
        if fresh_command and fresh_pose:
            self.reply_reason = "policy" if self.execute else "preview"
            return command
        if not self.continuous:
            self.disarm()
        if not fresh_pose and not fresh_command:
            self.reply_reason = "stale_command_and_pose"
        else:
            self.reply_reason = "stale_pose" if fresh_command else "stale_command"
        return None

    def handle(self, request: dict) -> dict:
        self.command_age_ms = self.pose_age_ms = None
        now = time.time()
        received = time.monotonic()
        elapsed = p.number(request, "elapsed_time")
        arm, hand = request["arm_state"], request["hand_state"]
        arm_q = p.vector(arm, "position", p.ARM_JOINTS)
        hand_q = p.vector(hand, "angles", p.HAND_JOINTS)
        session = request.get("session_id")
        duplicate = session == self.session_id and elapsed == self.elapsed
        if (session != self.session_id or elapsed < self.elapsed
                or received - self.last_request > COMMAND_TIMEOUT_S):
            self.interrupt()
            self.episode_event_stamp = now
            self.arm_q = self.hand_q = None
        if duplicate:
            self.reply_reason = "duplicate_state"
            return self._hold(arm_q, hand_q, received)
        dt = elapsed - self.elapsed
        arm_dq = velocity(arm, p.ARM_JOINTS, arm_q, self.arm_q, dt)
        hand_dq = velocity(hand, p.HAND_JOINTS, hand_q, self.hand_q, dt)
        self.elapsed, self.session_id, self.last_request = elapsed, session, received
        self.arm_q, self.hand_q = arm_q, hand_q
        self.reply_reason = "awaiting_velocity"
        if arm_dq is not None and hand_dq is not None:
            self.link.publish_arm_state(arm_q, arm_dq, now)
            self.link.publish_hand_state(hand_q, hand_dq, now)
            try:
                command = self._policy_reply(time.time())
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                self.interrupt()
                self.reply_reason = "rejected_command"
                print(f"Policy command rejected ({error}). Start a new episode to resume.", flush=True)
                command = None
            if self.execute and command is not None:
                return self._resume(command, received)
        return self._hold(arm_q, hand_q, received)


def serve_bridge(bind: str, policy_host: str, *, policy_config: Path = DEFAULT_POLICY_CONFIG,
                 settings_path: Path = DEFAULT_SETTINGS, execute: bool = False) -> None:
    config = yaml.safe_load(policy_config.read_text())
    ports = config.get("zmq", {})
    object_max_age = float(config.get("policy", {}).get("object_age_training_max_s", 0.17))
    if not math.isfinite(object_max_age) or object_max_age <= 0.0:
        raise ValueError("object_age_training_max_s must be finite and positive")
    settings = yaml.safe_load(settings_path.read_text())
    with zmq.Context() as context, context.socket(zmq.REP) as socket, context.socket(zmq.SUB) as diagnostics:
        socket.linger = diagnostics.linger = 0
        for topic in (p.EPISODE, p.POLICY_STEP):
            diagnostics.setsockopt_string(zmq.SUBSCRIBE, topic)
        diagnostics.connect(f"tcp://{policy_host}:{ports.get('diagnostics_port', p.DIAGNOSTICS_PORT)}")
        socket.bind(bind)
        link = RobotLink(policy_host, context, state_port=ports.get("state_port", p.STATE_PORT),
                         arm_port=ports.get("arm_port", p.ARM_PORT), hand_port=ports.get("hand_port", p.HAND_PORT),
                         hardware_enabled=execute)
        try:
            bridge = GraspBridge(link, diagnostics, settings, object_max_age, execute=execute)
            mode = "policy targets enabled" if execute else "measured-position replies with zero feedforward"
            print(f"Controller endpoint {bind} ({mode})", flush=True)
            counts = Counter()
            window = last_request = None
            max_gap = 0.0
            while True:
                try:
                    frames = socket.recv_multipart()
                    received = time.monotonic()
                    payload, = frames
                    request = json.loads(payload)
                    response = bridge.handle(request)
                    if request.get("report_timing") is True:
                        response["bridge"] = {"reason": bridge.reply_reason, "command_age_ms": bridge.command_age_ms,
                                              "pose_age_ms": bridge.pose_age_ms}
                except (ValueError, TypeError, KeyError, OverflowError) as error:
                    bridge.interrupt()
                    bridge.reply_reason = "invalid_state"
                    response = {"error": f"invalid controller state ({error})"}
                socket.send_json(response, allow_nan=False)
                if last_request is None:
                    window = received
                else:
                    max_gap = max(max_gap, received - last_request)
                last_request = received
                counts[bridge.reply_reason] += 1
                elapsed = received - window
                if elapsed >= 2:
                    reasons = " ".join(f"{reason}={count}" for reason, count in sorted(counts.items()))
                    print(f"Controller {sum(counts.values()) / elapsed:.1f} replies/s | "
                          f"max request gap {max_gap * 1000:.1f} ms | {reasons}", flush=True)
                    counts.clear()
                    window, max_gap = received, 0.0
        except KeyboardInterrupt:
            pass
        finally:
            link.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="tcp://127.0.0.1:5554", help="JSON endpoint for the low-level controller")
    parser.add_argument("--policy-host", default="127.0.0.1", help="host running policy_server")
    parser.add_argument("--policy-config", type=Path, default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--execute", action="store_true", help="allow trained policy targets in JSON replies")
    args = parser.parse_args()
    try:
        serve_bridge(args.bind, args.policy_host, policy_config=args.policy_config,
                     settings_path=args.settings, execute=args.execute)
    except (OSError, KeyError, ValueError, zmq.ZMQError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
