"""The RunGrasp action server (``/policy/run_grasp``): one episode of :class:`inference.runtime.InferenceRuntime`.

Timing (training's control step, command hold and command delay): a control loop runs 240 Hz ticks on the steady
clock; every fourth tick is a 60 Hz policy tick, which reads the latest arm and hand JointState and the latest
ObjectPoseEstimate (``object_age_s`` = now - the pose's capture stamp) and hands the reading to the step thread
(:class:`StepWorker`). The step thread steps the runtime (7-10 ms on the CPU) and publishes the step's ArmJointTarget
as soon as it is computed. Every tick publishes the newest computed HandMitCommand: a new one goes out at the first tick
after it is computed and is published again at every tick until the next one replaces it, training's zero-order hold
of the hand command over the 240 Hz physics ticks with a command delay. No tick waits for a computation: the ticks keep
their schedule whatever a step costs. A step whose tick comes while the previous step still computes is computed after
it; one still waiting at the next policy tick is replaced by that tick's (counted in the result's ``skipped_steps``).
The episode ends after ``episode_length_s`` (training's 15 s) or on cancel; the node then stops publishing and the
low-level PC holds the last targets.

Threads and the interpreter lock: the runtime's step is mostly Python (a single-lane actor and its observation terms),
so it holds the interpreter lock most of its time, and a waiting thread gets the lock only after the switch interval
(5 ms by default, longer than a tick). The node sets the switch interval to ``LOCK_SWITCH_INTERVAL_S`` (0.2 ms): with
steps that hold the lock throughout (tests/inference/ros2/test_policy_node.py) a tick's publication came at most
0.8 ms late, 5.4 ms with the default. Threads rather than a separate runtime process: the runtime keeps its state (the
LSTM memory, the command filters) in the node's process and needs no transport; the tick delays are reported in
PolicyStep. ``torch_threads`` sets the runtime's CPU threads (main; one measured best on four cores).

Object age: an age beyond ``object_age_training_max_s`` (training's delay range and two frame periods: a dropped
frame) is outside training. It is
reported (PolicyStep, the result's count, a warning after the episode) and the episode goes on: the e-stop is the
safety.

Clocks: the tick schedule runs on the steady clock; stamps and ages use ROS time (the system clock), the clock of the
camera stamps. The low-level PC stamps its JointState on its own clock: the joint-state ages in PolicyStep need the
two PCs synchronized (PTP or chrony).

Every step's PolicyStep (``/policy/step``), published at its hand command's first publication: the object and
joint-state ages, the policy tick's delay and period, the runtime's step time, both commands' delays after the policy
tick and the largest hand tick delay since the previous PolicyStep.

Readings: the joint states may arrive at the low-level PC's kHz rate. Their subscriptions live on a node no executor
spins and the policy tick takes the newest message of each (``Newest``), so incoming messages cost no executor
callbacks: with callbacks, rclpy's executor took the interpreter from the loop and steps came seconds late.

The node runs in the Python environment of the training code (torch, the ``manipulation`` package): its script runs
the ``python3`` first on PATH.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import rclpy
from inference_msgs.action import RunGrasp
from inference_msgs.msg import ArmJointTarget, HandMitCommand, ObjectPoseEstimate, PolicyStep
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from inference.runtime.api import HubCheckpoint, Reading, RobotCommand, TaskSpec

CONTROL_HZ = 60.0
HAND_TICKS_PER_STEP = 4
"""Hand command publications per policy step: 240 Hz."""

FEEDBACK_EVERY_STEPS = 15

LOCK_SWITCH_INTERVAL_S = 2e-4
"""The interpreter's switch interval [s] (``sys.setswitchinterval``): how long a tick may wait for the step thread."""


class PolicyNode(Node):
    """Parameters: the checkpoint - ``checkpoint_repo_id``, ``checkpoint_file`` and ``checkpoint_revision`` (a Hugging
    Face model repository, the file's path in it and the revision), or a local file ``checkpoint_path`` (non-empty:
    used instead) -, the frozen shape encoder the same way (``shape_encoder_repo_id``, ``shape_encoder_file``,
    ``shape_encoder_revision``, ``shape_encoder_path``), ``block`` (the SAPG block), ``device``, ``torch_threads``, ``episode_length_s``,
    ``object_age_training_max_s``, the JointState names in the runtime's order ``arm_joint_names`` (fr3_joint1 ..
    fr3_joint7) and ``hand_joint_names`` (manipulation.sharpa_hand.SHARPA_JOINT_NAMES), and the topics
    ``arm_joint_state_topic``, ``hand_joint_state_topic``, ``object_pose_topic``, ``arm_target_topic``,
    ``hand_command_topic``.

    Args:
        make_runtime: ``(checkpoint, *, shape_encoder, block, device)`` -> the runtime (``InferenceRuntime``);
            ``checkpoint`` and ``shape_encoder`` each a local path or a ``HubCheckpoint``.
    """

    def __init__(self, make_runtime: Callable):
        super().__init__("policy")
        sys.setswitchinterval(LOCK_SWITCH_INTERVAL_S)

        def parameter(name: str, default):
            return self.declare_parameter(name, default).value

        self.episode_steps = round(parameter("episode_length_s", 15.0) * CONTROL_HZ)
        self.object_age_training_max_s = parameter("object_age_training_max_s", 0.2167)
        self.torch_threads = parameter("torch_threads", 1)
        self.arm_joint_names = list(parameter("arm_joint_names", Parameter.Type.STRING_ARRAY))
        self.hand_joint_names = list(parameter("hand_joint_names", Parameter.Type.STRING_ARRAY))
        def file(prefix: str):
            """``<prefix>_path`` if non-empty, else the hub file ``<prefix>_repo_id`` / ``_file`` / ``_revision``."""
            hub = HubCheckpoint(
                parameter(f"{prefix}_repo_id", ""), parameter(f"{prefix}_file", ""), parameter(f"{prefix}_revision", "main")
            )
            return parameter(f"{prefix}_path", "") or hub

        self.runtime = make_runtime(
            file("checkpoint"),
            shape_encoder=file("shape_encoder"),
            block=parameter("block", 2),
            device=parameter("device", "cuda"),
        )
        self.running = False
        # The readings' subscriptions live on a node no executor spins: the control loop takes their newest messages
        # itself, so the joint states' kHz rate costs no executor callbacks (in Python they starved the loop).
        self.readings_node = rclpy.create_node("policy_readings")
        self.arm_state = Newest(
            self.readings_node, JointState, parameter("arm_joint_state_topic", "/fr3/joint_states")
        )
        self.hand_state = Newest(
            self.readings_node, JointState, parameter("hand_joint_state_topic", "/sharpa/joint_states")
        )
        self.object_pose = Newest(
            self.readings_node, ObjectPoseEstimate, parameter("object_pose_topic", "/perception/object_pose")
        )
        self.arm_publisher = self.create_publisher(
            ArmJointTarget, parameter("arm_target_topic", "/fr3/joint_target"), 10
        )
        self.hand_publisher = self.create_publisher(
            HandMitCommand, parameter("hand_command_topic", "/sharpa/mit_command"), 10
        )
        self.step_publisher = self.create_publisher(PolicyStep, "/policy/step", 10)
        self.server = ActionServer(
            self,
            RunGrasp,
            "/policy/run_grasp",
            self.execute,
            goal_callback=self.on_goal,
            cancel_callback=lambda goal_handle: CancelResponse.ACCEPT,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def destroy_node(self):
        self.readings_node.destroy_node()
        return super().destroy_node()

    def on_goal(self, goal: RunGrasp.Goal) -> GoalResponse:
        """Rejects a goal while an episode runs or before the robot and the object have been read."""
        if self.running or None in (self.arm_state.take(), self.hand_state.take(), self.object_pose.take()):
            self.get_logger().warning("RunGrasp rejected: an episode is running or an input has not arrived")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute(self, goal_handle) -> RunGrasp.Result:
        self.running = True
        try:
            result = self.episode(goal_handle)
        finally:
            self.running = False
        if result.object_age_beyond_training_steps:
            self.get_logger().warning(
                f"{result.object_age_beyond_training_steps} of {result.steps} steps read an object pose older than "
                f"the training's range ({self.object_age_training_max_s * 1e3:.0f} ms)"
            )
        return result

    def episode(self, goal_handle) -> RunGrasp.Result:
        goal = goal_handle.request
        self.runtime.set_object(goal.mesh_path)
        p, q = goal.palm_position_object, goal.palm_quaternion_object
        task = TaskSpec(
            palm_position_object=np.array([p.x, p.y, p.z]),
            palm_quaternion_object=np.array([q.x, q.y, q.z, q.w]),
            hand_q_target=np.array(goal.hand_q_target),
            lift_height_m=goal.lift_height_m,
        )
        result = RunGrasp.Result(end_reason=RunGrasp.Result.END_EPISODE_LENGTH)
        worker = StepWorker(self.runtime, task, self.reading()[0], self.arm_publisher)
        tick_s = 1.0 / (CONTROL_HZ * HAND_TICKS_PER_STEP)
        start = time.monotonic()
        previous_reading = start
        tick_delay_max = 0.0
        hand = None
        try:
            for tick in range(self.episode_steps * HAND_TICKS_PER_STEP):
                scheduled = start + tick * tick_s
                wait = scheduled - time.monotonic()
                if wait > 0.0:
                    time.sleep(wait)
                computed = worker.take_computed()
                if computed is not None:
                    hand = computed.hand
                if hand is not None:
                    self.hand_publisher.publish(hand)
                    sent = time.monotonic()
                    tick_delay_max = max(tick_delay_max, sent - scheduled)
                if computed is not None:
                    self.log(goal_handle, result, computed, sent, tick_delay_max)
                    tick_delay_max = 0.0
                if tick % HAND_TICKS_PER_STEP:
                    continue
                if goal_handle.is_cancel_requested:
                    result.end_reason = RunGrasp.Result.END_CANCELED
                    break
                reading, now, arm_age, hand_age = self.reading()
                read = time.monotonic()
                worker.submit(
                    Step(
                        seq=tick // HAND_TICKS_PER_STEP,
                        scheduled=scheduled,
                        read=read,
                        period=read - previous_reading,
                        stamp=now,
                        reading=reading,
                        arm_age=arm_age,
                        hand_age=hand_age,
                    )
                )
                previous_reading = read
        finally:
            worker.stop()
        result.skipped_steps = worker.skipped
        if result.end_reason == RunGrasp.Result.END_CANCELED:
            goal_handle.canceled()
        else:
            goal_handle.succeed()
        return result

    def log(self, goal_handle, result: RunGrasp.Result, step: Step, hand_sent: float, tick_delay_max: float) -> None:
        """A computed step's PolicyStep, feedback and counts, at its hand command's first publication."""
        beyond = step.reading.object_age_s > self.object_age_training_max_s
        result.steps += 1
        result.object_age_beyond_training_steps += int(beyond)
        self.step_publisher.publish(
            PolicyStep(
                header=step.hand.header,
                seq=step.seq,
                episode_time_s=step.seq / CONTROL_HZ,
                object_age_s=step.reading.object_age_s,
                object_age_beyond_training=bool(beyond),
                arm_joint_state_age_s=step.arm_age,
                hand_joint_state_age_s=step.hand_age,
                start_delay_s=step.read - step.scheduled,
                period_s=step.period,
                inference_s=step.inference_s,
                arm_command_delay_s=step.arm_sent - step.scheduled,
                hand_command_delay_s=hand_sent - step.scheduled,
                hand_tick_delay_max_s=tick_delay_max,
            )
        )
        if step.seq % FEEDBACK_EVERY_STEPS == 0:
            goal_handle.publish_feedback(
                RunGrasp.Feedback(
                    seq=step.seq, episode_time_s=step.seq / CONTROL_HZ, object_age_s=step.reading.object_age_s
                )
            )

    def reading(self) -> tuple[Reading, Time, float, float]:
        """The runtime's reading, its time (after the newest messages were taken) and the ages [s] of the arm and hand
        joint states."""
        arm, hand, pose = self.arm_state.take(), self.hand_state.take(), self.object_pose.take()
        now = self.get_clock().now()
        arm_q, arm_dq = _joint_values(arm, self.arm_joint_names)
        hand_q, hand_dq = _joint_values(hand, self.hand_joint_names)
        p, q = pose.pose.position, pose.pose.orientation
        reading = Reading(
            arm_q=arm_q,
            arm_dq=arm_dq,
            hand_q=hand_q,
            hand_dq=hand_dq,
            object_pose=np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w]),
            object_age_s=_age(now, pose.header),
        )
        return reading, now, _age(now, arm.header), _age(now, hand.header)


@dataclass
class Step:
    """A policy step: its reading at the policy tick (steady-clock times [s]), then its commands once computed."""

    seq: int
    scheduled: float
    read: float
    period: float
    stamp: Time
    reading: Reading
    arm_age: float
    hand_age: float
    inference_s: float = 0.0
    arm_sent: float = 0.0
    hand: HandMitCommand | None = None


class StepWorker:
    """The runtime's steps in a thread of their own (module docstring). The thread first prepares the episode with
    ``reading`` (the robot at rest before it): one step pays the runtime's one-time costs of a new object and a new
    thread (on the CPU 90 ms and 10 ms; paid before the episode's clock starts), then the runtime is reset for the
    episode. :meth:`submit` then hands it a policy tick's step: it steps the runtime, publishes the ArmJointTarget at
    once and leaves the HandMitCommand for the control loop (:meth:`take_computed`). A step submitted while another
    waits replaces it."""

    def __init__(self, runtime, task: TaskSpec, reading: Reading, arm_publisher):
        self.runtime = runtime
        self.arm_publisher = arm_publisher
        self.condition = threading.Condition()
        self.waiting: Step | None = None
        self.computed: Step | None = None
        self.error: Exception | None = None
        self.stopping = False
        self.skipped = 0
        prepared = threading.Event()
        self.thread = threading.Thread(target=self.run, args=(task, reading, prepared), name="policy_step", daemon=True)
        self.thread.start()
        prepared.wait()
        if self.error is not None:
            raise RuntimeError("the runtime's episode start failed") from self.error

    def submit(self, step: Step) -> None:
        with self.condition:
            self.skipped += self.waiting is not None
            self.waiting = step
            self.condition.notify()

    def take_computed(self) -> Step | None:
        """The newest step computed since the last call (None if none); raises the step thread's error."""
        with self.condition:
            if self.error is not None:
                raise RuntimeError("the runtime's step failed") from self.error
            computed, self.computed = self.computed, None
        return computed

    def stop(self) -> None:
        """Stops the thread after the step it computes."""
        with self.condition:
            self.stopping = True
            self.condition.notify()
        self.thread.join()

    def run(self, task: TaskSpec, reading: Reading, prepared: threading.Event) -> None:
        try:
            self.runtime.reset(task, reading)
            self.runtime.step(reading)
            self.runtime.reset(task, reading)
        except Exception as error:  # raised by the constructor
            self.error = error
            return
        finally:
            prepared.set()
        while True:
            with self.condition:
                while self.waiting is None and not self.stopping:
                    self.condition.wait()
                if self.stopping:
                    return
                step, self.waiting = self.waiting, None
            try:
                started = time.monotonic()
                command: RobotCommand = self.runtime.step(step.reading)
                step.inference_s = time.monotonic() - started
                header = Header(stamp=step.stamp.to_msg())
                self.arm_publisher.publish(
                    ArmJointTarget(
                        header=header, seq=step.seq, q_target=np.asarray(command.arm_q_target, dtype=np.float64)
                    )
                )
                step.arm_sent = time.monotonic()
                step.hand = HandMitCommand(
                    header=header,
                    seq=step.seq,
                    q=command.hand_q_target.astype(np.float32),
                    qd=command.hand_qd_target.astype(np.float32),
                    tau_ff=command.hand_tau_ff.astype(np.float32),
                )
            except Exception as error:  # handed to the control loop, which ends the episode with it
                with self.condition:
                    self.error = error
                return
            with self.condition:
                self.computed = step


class Newest:
    """The newest message of a topic, taken on request from a subscription no executor spins (history depth 1)."""

    def __init__(self, node: Node, message_type, topic: str):
        self.subscription = node.create_subscription(message_type, topic, lambda message: None, 1)
        self.message = None

    def take(self):
        """The newest message received so far (None before the first)."""
        handle = self.subscription.handle
        with handle:
            while (taken := handle.take_message(self.subscription.msg_type, self.subscription.raw)) is not None:
                self.message = taken[0]
        return self.message


def _joint_values(state: JointState, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    index = {name: i for i, name in enumerate(state.name)}
    order = [index[name] for name in names]
    return np.asarray(state.position)[order], np.asarray(state.velocity)[order]


def _age(now: Time, header: Header) -> float:
    return (now - Time.from_msg(header.stamp)).nanoseconds * 1e-9


def main(args=None):
    import torch

    from inference.runtime import InferenceRuntime

    rclpy.init(args=args)
    node = PolicyNode(InferenceRuntime)
    torch.set_num_threads(node.torch_threads)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
