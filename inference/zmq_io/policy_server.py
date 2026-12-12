"""The policy server over ZeroMQ: :class:`inference.runtime.InferenceRuntime` episodes for the low-level robot PC, the
ROS-free counterpart of ``inference/ros2/src/policy_node`` (protocol.py: sockets and messages).

    python -m inference.zmq_io.policy_server --config inference/zmq_io/config.yaml
    python -m inference.zmq_io.policy_server --config ... --hold      # no policy: hold the start pose (link test)

Timing (policy_node's, training's control step, command hold and command delay): a control loop runs 240 Hz ticks on
the steady clock; every fourth tick is a 60 Hz policy tick, which drains the state socket (the newest arm state, hand
state and object pose; nothing is decoded between ticks, so a kHz state rate costs one recv per message and one decode
per topic per tick), handles pending control requests and hands the reading to the step thread (:class:`StepWorker`).
The step thread steps the runtime (7-10 ms on the CPU) and publishes the step's ``arm_target`` as soon as it is
computed (on its own socket: a ZeroMQ socket belongs to one thread). Every tick publishes the newest computed
``hand_command``: training's zero-order hold of the hand command over the 240 Hz physics ticks. No tick waits for a
computation; a step still waiting at the next policy tick is replaced by that tick's (``skipped_steps``). The interpreter
switch interval is 0.2 ms (policy_node: with the default 5 ms a tick's publication came up to 5.4 ms late).

Beyond policy_node: an episode ends early when an arm or hand state has not arrived for ``input_timeout_s`` (the
receive time on this PC's steady clock, so clock offsets between the PCs do not matter), and a runtime error ends the
episode (reported in its result) instead of the server. Either way the server stops publishing and the low-level PC
holds the last targets.

Object pose age (``--require-hardware``): training delivers each 30 Hz frame after a delay of up to 150 ms and drops
2.5 % of the frames, so the actor reads poses up to 150 ms + two frame periods = 217 ms old
(``object_age_training_max_s``). At a policy tick whose newest pose is older, the actor is not stepped: its memory and
the runtime's command state stay, and the step publishes the held command again with the tick's stamp (a held step,
``held`` in its ``policy_step``; ``held_steps`` in the result). The robot keeps its joint targets and hand
feed-forward, and the next pose inside the range continues from exactly that command.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

import numpy as np
import zmq

from inference.runtime.api import HubCheckpoint, Reading, RobotCommand, TaskSpec

from . import protocol as p

CONTROL_HZ = 60.0
HAND_TICKS_PER_STEP = 4
LOCK_SWITCH_INTERVAL_S = 2e-4
IDLE_POLL_MS = 20
ROBOT_STATE_PERIOD_S = 0.8 / CONTROL_HZ
"""The shortest time between two ``robot_state`` messages: one per policy tick, as many between episodes."""

END_EPISODE_LENGTH = "episode_length"
END_CANCELED = "canceled"
END_STALE_INPUT = "stale_input"
END_ERROR = "error"


@dataclass
class ServerConfig:
    bind_host: str = "*"
    state_port: int = p.STATE_PORT
    arm_port: int = p.ARM_PORT
    hand_port: int = p.HAND_PORT
    diagnostics_port: int = p.DIAGNOSTICS_PORT
    control_port: int = p.CONTROL_PORT
    episode_length_s: float = 15.0
    object_age_training_max_s: float = 0.2167
    """The oldest object pose training's actor reads [s]: the 150 ms delay range plus two 30 Hz frame periods (a
    dropped frame). Hardware mode holds the command at policy ticks whose pose is older."""
    input_timeout_s: float = 0.1
    """End the episode when no arm or hand state arrived for this long [s] (0: never)."""
    require_hardware: bool = False
    preview_session: str | None = None
    continuous: bool = False

    def address(self, port: int) -> str:
        return f"tcp://{self.bind_host}:{port}"


class Inbox:
    """The newest valid message of each input topic, from a SUB socket drained on request."""

    def __init__(self, socket: zmq.Socket, log: Callable[[str], None] = print):
        self.socket = socket
        self.log = log
        self.values: dict[str, object] = {}
        self.received: dict[str, float] = {}
        self.invalid = 0

    def drain(self) -> None:
        newest: dict[str, bytes] = {}
        while True:
            try:
                frames = self.socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            if len(frames) == 2:
                newest[frames[0].decode(errors="replace")] = frames[1]
        now = time.monotonic()
        for topic, payload in newest.items():
            decoder = p.DECODERS.get(topic)
            if decoder is None:
                continue
            try:
                self.values[topic] = decoder(p.unpack(payload))
                self.received[topic] = now
            except Exception as error:  # noqa: BLE001 - a bad message is counted, the last valid one kept
                self.invalid += 1
                if self.invalid in (1, 10, 100) or self.invalid % 1000 == 0:
                    self.log(f"invalid {topic} message ({self.invalid} so far): {error}")

    def take(self, topic: str):
        return self.values.get(topic)

    def silence(self, topic: str) -> float:
        """Seconds since the topic's newest valid message arrived (inf before the first)."""
        return time.monotonic() - self.received[topic] if topic in self.received else float("inf")

    def ready(self) -> bool:
        return all(topic in self.values for topic in p.INPUT_TOPICS)


@dataclass
class Step:
    seq: int
    scheduled: float
    read: float
    period: float
    stamp: float
    reading: Reading
    arm_age: float
    hand_age: float
    hold: bool = False
    """The step publishes the held command again instead of stepping the runtime (module docstring)."""
    inference_s: float = 0.0
    arm_sent: float = 0.0
    hand: list[bytes] | None = None


class StepWorker:
    """policy_node's StepWorker: the runtime's steps in a thread of their own. It first prepares the episode with
    ``reading`` (one step pays the new object's and thread's one-time costs before the episode's clock starts), then
    steps each submitted policy tick's reading, publishes its arm target on ``arm_socket`` and leaves the hand command's
    frames for the control loop. A step submitted while another waits replaces it."""

    def __init__(self, runtime, task: TaskSpec, reading: Reading, arm_socket: zmq.Socket):
        self.runtime = runtime
        self.arm_socket = arm_socket
        self.condition = threading.Condition()
        self.waiting: Step | None = None
        self.computed: Step | None = None
        self.error: BaseException | None = None
        self.stopping = False
        self.skipped = 0
        prepared = threading.Event()
        self.thread = threading.Thread(target=self.run, args=(task, reading, prepared), name="policy_step", daemon=True)
        self.thread.start()
        prepared.wait()
        if self.error is not None:
            raise RuntimeError(f"the episode start failed: {self.error}") from self.error

    def submit(self, step: Step) -> None:
        with self.condition:
            self.skipped += self.waiting is not None
            self.waiting = step
            self.condition.notify()

    def take_computed(self) -> Step | None:
        with self.condition:
            if self.error is not None:
                raise RuntimeError(f"the runtime's step failed: {self.error}") from self.error
            computed, self.computed = self.computed, None
        return computed

    def stop(self) -> None:
        with self.condition:
            self.stopping = True
            self.condition.notify()
        self.thread.join()

    def run(self, task: TaskSpec, reading: Reading, prepared: threading.Event) -> None:
        try:
            self.runtime.reset(task, reading)
            self.runtime.step(reading)
            self.runtime.reset(task, reading)
        except BaseException as error:  # noqa: BLE001 - reported by the constructor
            self.error = error
            traceback.print_exc()
            return
        finally:
            prepared.set()
        # The command the robot holds before the episode's first step: the reset's (the measured joints, no
        # feed-forward).
        command = RobotCommand(arm_q_target=np.asarray(reading.arm_q), hand_q_target=np.asarray(reading.hand_q),
                               hand_qd_target=np.zeros(p.HAND_JOINTS), hand_tau_ff=np.zeros(p.HAND_JOINTS))
        while True:
            with self.condition:
                while self.waiting is None and not self.stopping:
                    self.condition.wait()
                if self.stopping:
                    return
                step, self.waiting = self.waiting, None
            try:
                started = time.monotonic()
                if not step.hold:
                    command = self.runtime.step(step.reading)
                step.inference_s = time.monotonic() - started
                self.arm_socket.send_multipart(p.message(p.ARM_TARGET, {
                    "stamp": step.stamp, "seq": step.seq, "q_target": np.asarray(command.arm_q_target)}))
                step.arm_sent = time.monotonic()
                step.hand = p.message(p.HAND_COMMAND, {
                    "stamp": step.stamp, "seq": step.seq, "q": np.asarray(command.hand_q_target),
                    "qd": np.asarray(command.hand_qd_target), "tau_ff": np.asarray(command.hand_tau_ff)})
            except BaseException as error:  # noqa: BLE001 - handed to the control loop, which ends the episode
                traceback.print_exc()
                with self.condition:
                    self.error = error
                return
            with self.condition:
                self.computed = step


@dataclass
class EpisodeResult:
    end_reason: str = END_EPISODE_LENGTH
    steps: int = 0
    skipped_steps: int = 0
    held_steps: int = 0
    object_age_beyond_training_steps: int = 0
    duration_s: float = 0.0
    error: str = ""
    stale_topics: list[str] = field(default_factory=list)


class PolicyServer:
    """Serves control requests; runs one episode at a time in the calling thread (:meth:`serve`)."""

    def __init__(self, runtime, config: ServerConfig, context: zmq.Context | None = None,
                 log: Callable[[str], None] = print):
        self.runtime = runtime
        self.config = config
        self.log = log
        self.context = context or zmq.Context.instance()
        self.state = self._socket(zmq.SUB, config.state_port)
        for topic in p.INPUT_TOPICS:
            self.state.setsockopt(zmq.SUBSCRIBE, topic.encode())
        self.arm = self._socket(zmq.PUB, config.arm_port)
        self.hand = self._socket(zmq.PUB, config.hand_port)
        self.diagnostics = self._socket(zmq.PUB, config.diagnostics_port)
        self.control = self._socket(zmq.REP, config.control_port)
        self.inbox = Inbox(self.state, log)
        self.running = False
        self.cancel_requested = False
        self.robot_state_sent = -float("inf")
        self.last_result: EpisodeResult | None = None
        self.episode_steps = round(config.episode_length_s * CONTROL_HZ)

    def _socket(self, kind: int, port: int) -> zmq.Socket:
        socket = self.context.socket(kind)
        socket.setsockopt(zmq.LINGER, 0)
        if kind == zmq.PUB:
            socket.setsockopt(zmq.SNDHWM, 100)
        socket.bind(self.config.address(port))
        return socket

    def close(self) -> None:
        for socket in (self.state, self.arm, self.hand, self.diagnostics, self.control):
            socket.close(linger=0)

    # Control requests ---------------------------------------------------------------------------------------------

    def serve(self, stop: threading.Event | None = None) -> None:
        """Serve until ``stop`` is set (or forever)."""
        sys.setswitchinterval(LOCK_SWITCH_INTERVAL_S)
        poller = zmq.Poller()
        poller.register(self.state, zmq.POLLIN)
        poller.register(self.control, zmq.POLLIN)
        self.log(f"policy server ready: state {self.config.state_port}, arm {self.config.arm_port}, hand "
                 f"{self.config.hand_port}, diagnostics {self.config.diagnostics_port}, control "
                 f"{self.config.control_port}")
        while stop is None or not stop.is_set():
            events = dict(poller.poll(IDLE_POLL_MS))
            if self.state in events:
                self.inbox.drain()
                self.publish_robot_state()
            if self.control in events:
                episode = self.handle_request(idle=True)
                if episode is not None:
                    self.run_episode(*episode)

    def handle_request(self, *, idle: bool):
        """Answers one pending request. Idle, an accepted run_grasp returns the episode to run (the reply is sent once
        it starts, by :meth:`run_episode`)."""
        try:
            request = p.unpack(self.control.recv(zmq.NOBLOCK))
        except zmq.Again:
            return None
        except Exception as error:  # noqa: BLE001
            self.control.send(p.pack({"ok": False, "error": f"unreadable request: {error}"}))
            return None
        command = request.get("cmd") if isinstance(request, dict) else None
        if command == "status":
            self.control.send(p.pack(self.status()))
        elif command == "cancel":
            self.cancel_requested = self.running
            self.control.send(p.pack({"ok": True, "running": self.running}))
        elif command == "run_grasp":
            if not idle:
                self.control.send(p.pack({"ok": False, "error": "an episode is running"}))
                return None
            if self.config.preview_session is not None and (
                    request.get("preview_session") != self.config.preview_session or "preview_pose" not in request):
                self.control.send(p.pack({"ok": False, "error": "select a candidate from this session's live preview"}))
                return None
            if not self.inbox.ready():
                missing = [topic for topic in p.INPUT_TOPICS if self.inbox.take(topic) is None]
                self.control.send(p.pack({"ok": False, "error": f"no input yet: {', '.join(missing)}"}))
                return None
            try:
                task, mesh_path = task_from_request(request)
                preview_pose = (p.ObjectPose.decode({"stamp": 0, "pose": request["preview_pose"]}).pose
                                if "preview_pose" in request else None)
            except (ValueError, TypeError, OverflowError) as error:
                self.control.send(p.pack({"ok": False, "error": str(error)}))
                return None
            return task, mesh_path, preview_pose
        else:
            self.control.send(p.pack({"ok": False, "error": f"unknown cmd {command!r}"}))
        return None

    def hardware_inputs_missing(self) -> list[str]:
        now = time.time()
        missing = []
        for topic in (p.ARM_STATE, p.HAND_STATE):
            state = self.inbox.take(topic)
            if (state is None or not state.hardware_enabled
                    or not -0.01 <= now - state.stamp <= (self.config.input_timeout_s or 0.1)):
                missing.append(topic)
        return missing

    def publish_robot_state(self) -> None:
        """Publishes the newest measured joints for the object tracker (protocol.py: ``robot_state``)."""
        arm, hand = self.inbox.take(p.ARM_STATE), self.inbox.take(p.HAND_STATE)
        now = time.monotonic()
        if arm is None or hand is None or now - self.robot_state_sent < ROBOT_STATE_PERIOD_S:
            return
        self.robot_state_sent = now
        self.diagnostics.send_multipart(p.message(p.ROBOT_STATE, {
            "stamp": min(arm.stamp, hand.stamp), "arm_q": arm.q, "hand_q": hand.q}))

    def age_in_training(self, age_s: float) -> bool:
        """Whether an object pose of this age [s] is one training's actor reads (``object_age_training_max_s``)."""
        return -0.01 <= age_s <= self.config.object_age_training_max_s

    def pose_is_fresh(self, pose: p.ObjectPose | None) -> bool:
        return pose is not None and self.age_in_training(time.time() - pose.stamp)

    def status(self) -> dict:
        inputs = {topic: (None if self.inbox.take(topic) is None else round(self.inbox.silence(topic), 4))
                  for topic in p.INPUT_TOPICS}
        last = None if self.last_result is None else vars(self.last_result)
        pose = self.inbox.take(p.OBJECT_POSE)
        arm, hand = (self.inbox.take(topic) for topic in (p.ARM_STATE, p.HAND_STATE))
        robot_state = None
        if arm is not None and hand is not None:
            now = time.time()
            timeout = self.config.input_timeout_s or 0.1
            if all(-0.01 <= now - state.stamp <= timeout for state in (arm, hand)):
                robot_state = {"stamp": min(arm.stamp, hand.stamp), "arm_q": arm.q.tolist(), "hand_q": hand.q.tolist()}
        return {"ok": True, "running": self.running, "inputs": inputs, "invalid_messages": self.inbox.invalid,
                "last_result": last, "hardware_enabled": not self.hardware_inputs_missing(),
                "preview_session": self.config.preview_session, "robot_state": robot_state,
                "object_pose": {"stamp": pose.stamp, "pose": pose.pose.tolist()} if self.pose_is_fresh(pose) else None}

    # Episodes -----------------------------------------------------------------------------------------------------

    def run_episode(self, task: TaskSpec, mesh_path: str, preview_pose: np.ndarray | None = None) -> EpisodeResult:
        """Encodes the object, starts the step thread, replies to the run_grasp request, runs the episode."""
        self.running, self.cancel_requested = True, False
        worker = None
        try:
            if self.config.require_hardware:
                self.check_hardware_start()
            self.runtime.set_object(mesh_path)
            self.inbox.drain()
            if self.config.require_hardware:
                self.check_hardware_start()
            worker = StepWorker(self.runtime, task, self.reading()[0], self.arm)
            if self.config.require_hardware:
                self.inbox.drain()
                self.check_hardware_start()
                if preview_pose is not None and p.pose_moved(preview_pose, self.inbox.take(p.OBJECT_POSE).pose):
                    raise ValueError("object moved since the grasp preview")
        except Exception as error:  # noqa: BLE001 - the request's reply
            if worker is not None:
                worker.stop()
            self.running = False
            traceback.print_exc()
            self.control.send(p.pack({"ok": False, "error": f"{type(error).__name__}: {error}"}))
            return EpisodeResult(end_reason=END_ERROR, error=str(error))
        self.control.send(p.pack({"ok": True}))
        self.diagnostics.send_multipart(p.message(p.EPISODE, {"event": "start", "mesh_path": mesh_path,
                                                                "continuous": self.config.continuous,
                                                                "stamp": time.time()}))
        self.log(f"episode started: {mesh_path}")
        result = EpisodeResult()
        try:
            self.episode(worker, result)
        except Exception as error:  # noqa: BLE001 - the step thread's error ends the episode, not the server
            result.end_reason, result.error = END_ERROR, str(error)
        finally:
            worker.stop()
            self.running = False
        result.skipped_steps = worker.skipped
        self.last_result = result
        self.diagnostics.send_multipart(p.message(p.EPISODE, {"event": "end", "stamp": time.time(), **vars(result)}))
        self.log(f"episode ended: {result.end_reason}, {result.steps} steps, {result.skipped_steps} skipped, "
                 f"{result.held_steps} held, {result.object_age_beyond_training_steps} with an object pose older "
                 f"than {self.config.object_age_training_max_s * 1e3:.0f} ms"
                 + (f", {result.error}" if result.error else ""))
        return result

    def check_hardware_start(self) -> None:
        if self.hardware_inputs_missing():
            raise ValueError("fresh arm and hand state from an execution-enabled hardware bridge is required")
        if not self.pose_is_fresh(self.inbox.take(p.OBJECT_POSE)):
            raise ValueError("fresh calibrated object tracking is required")

    def episode(self, worker: StepWorker, result: EpisodeResult) -> None:
        tick_s = 1.0 / (CONTROL_HZ * HAND_TICKS_PER_STEP)
        timeout = self.config.input_timeout_s
        start = time.monotonic()
        previous_reading = start
        tick_delay_max = 0.0
        hand = None
        sent = start
        ticks = count() if self.config.continuous else range(self.episode_steps * HAND_TICKS_PER_STEP)
        for tick in ticks:
            scheduled = start + tick * tick_s
            wait = scheduled - time.monotonic()
            if wait > 0.0:
                time.sleep(wait)
            computed = worker.take_computed()
            if computed is not None:
                hand = computed.hand
            if hand is not None:
                self.hand.send_multipart(hand)
                sent = time.monotonic()
                tick_delay_max = max(tick_delay_max, sent - scheduled)
            if computed is not None:
                self.record(result, computed, sent, tick_delay_max)
                tick_delay_max = 0.0
            if tick % HAND_TICKS_PER_STEP:
                continue
            self.handle_request(idle=False)
            if self.cancel_requested:
                result.end_reason = END_CANCELED
                break
            self.inbox.drain()
            self.publish_robot_state()
            if self.config.require_hardware:
                stale = self.hardware_inputs_missing()
            else:
                stale = [topic for topic in (p.ARM_STATE, p.HAND_STATE)
                         if timeout > 0.0 and self.inbox.silence(topic) > timeout]
            if stale:
                result.end_reason, result.stale_topics = END_STALE_INPUT, stale
                break
            reading, now, arm_age, hand_age = self.reading()
            # Hardware mode: a pose older than training's range holds the command (module docstring).
            hold = self.config.require_hardware and not self.age_in_training(reading.object_age_s)
            read = time.monotonic()
            worker.submit(Step(seq=tick // HAND_TICKS_PER_STEP, scheduled=scheduled, read=read,
                               period=read - previous_reading, stamp=now, reading=reading, arm_age=arm_age,
                               hand_age=hand_age, hold=hold))
            previous_reading = read
        result.duration_s = time.monotonic() - start

    def record(self, result: EpisodeResult, step: Step, hand_sent: float, tick_delay_max: float) -> None:
        beyond = step.reading.object_age_s > self.config.object_age_training_max_s
        result.steps += 1
        result.held_steps += int(step.hold)
        result.object_age_beyond_training_steps += int(beyond)
        self.diagnostics.send_multipart(p.message(p.POLICY_STEP, {
            "stamp": step.stamp, "seq": step.seq, "episode_time_s": step.seq / CONTROL_HZ, "held": step.hold,
            "object_age_s": step.reading.object_age_s, "object_age_beyond_training": bool(beyond),
            "arm_state_age_s": step.arm_age, "hand_state_age_s": step.hand_age,
            "start_delay_s": step.read - step.scheduled, "period_s": step.period, "inference_s": step.inference_s,
            "arm_command_delay_s": step.arm_sent - step.scheduled, "hand_command_delay_s": hand_sent - step.scheduled,
            "hand_tick_delay_max_s": tick_delay_max}))

    def reading(self) -> tuple[Reading, float, float, float]:
        """The runtime's reading from the newest inputs, its time (Unix) and the arm and hand state ages [s]."""
        arm, hand, pose = (self.inbox.take(topic) for topic in p.INPUT_TOPICS)
        now = time.time()
        reading = Reading(arm_q=arm.q, arm_dq=arm.dq, hand_q=hand.q, hand_dq=hand.dq, object_pose=pose.pose.copy(),
                          object_age_s=now - pose.stamp)
        return reading, now, now - arm.stamp, now - hand.stamp


def task_from_request(request: dict) -> tuple[TaskSpec, str]:
    mesh_path = request.get("mesh_path")
    if not isinstance(mesh_path, str) or not Path(mesh_path).is_file():
        raise ValueError(f"mesh_path {mesh_path!r} is not a file on the policy PC")
    task = TaskSpec(palm_position_object=p.vector(request, "palm_position_object", 3),
                    palm_quaternion_object=p.vector(request, "palm_quaternion_object", 4),
                    hand_q_target=p.vector(request, "hand_q_target", p.HAND_JOINTS),
                    lift_height_m=p.number(request, "lift_height_m"))
    if not 0.05 <= task.lift_height_m <= 0.6:
        raise ValueError(f"lift_height_m {task.lift_height_m} outside [0.05, 0.6] (training: 0.25 .. 0.35)")
    return task, mesh_path


def load_config(path: Path) -> tuple[ServerConfig, dict]:
    import yaml

    config = yaml.safe_load(Path(path).read_text())
    server = ServerConfig(**config.get("zmq", {}), **{key: config["policy"][key] for key in (
        "episode_length_s", "object_age_training_max_s", "input_timeout_s") if key in config.get("policy", {})})
    return server, config.get("policy", {})


def make_runtime(policy: dict, hold: bool):
    if hold:
        from .stand_in import HoldRuntime

        return HoldRuntime()
    from inference.runtime import InferenceRuntime

    return InferenceRuntime(policy_file(policy, "checkpoint"), shape_encoder=policy_file(policy, "shape_encoder"),
                            block=int(policy.get("block", 2)), device=policy.get("device", "cuda"))


def policy_file(policy: dict, prefix: str) -> str | HubCheckpoint:
    """``<prefix>_path`` if non-empty, else the hub file ``<prefix>_repo_id`` / ``_file`` / ``_revision`` (as the ROS
    policy node reads its parameters)."""
    return policy.get(f"{prefix}_path") or HubCheckpoint(
        policy[f"{prefix}_repo_id"], policy[f"{prefix}_file"], policy.get(f"{prefix}_revision", "main"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--hold", action="store_true",
                        help="no policy: every step commands the episode's start pose (a link and timing test)")
    parser.add_argument("--require-hardware", action="store_true",
                        help="require an execution-enabled hardware bridge and fresh camera tracking")
    parser.add_argument("--preview-session", help="session ID required on grasp requests from the preview command")
    parser.add_argument("--continuous", action="store_true",
                        help="run the selected hardware grasp until canceled, holding during camera gaps")
    args = parser.parse_args()
    if args.preview_session and not args.require_hardware:
        parser.error("--preview-session requires --require-hardware")
    server_config, policy = load_config(args.config)
    server_config.require_hardware = args.require_hardware
    if args.continuous and not args.require_hardware:
        parser.error("--continuous requires --require-hardware")
    server_config.continuous = args.continuous
    server_config.preview_session = args.preview_session
    if not args.hold:
        import torch

        torch.set_num_threads(int(policy.get("torch_threads", 1)))
    runtime = make_runtime(policy, args.hold)
    server = PolicyServer(runtime, server_config)
    try:
        server.serve()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
