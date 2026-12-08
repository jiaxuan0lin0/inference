"""policy_node timing with stand-in robot inputs (robot_stand_in.py: 1 kHz arm / 500 Hz hand JointState, a 30 Hz
object pose 50 ms old).

With a stand-in runtime (policy_stand_in.py: 9 ms steps that hold the interpreter, one of 40 ms): the hand ticks keep
240 Hz while the steps compute, every computed step's HandMitCommand goes out at the first tick after it and is held
(published again every tick) until the next one, the ArmJointTarget goes out once per step when computed, a step
whose tick comes during a long step is computed late and the one after replaced (skipped), the readings are mapped by
joint name, the episode ends after its length or on cancel.

With the real runtime (InferenceRuntime on the CPU; run when INFERENCE_POLICY_CHECKPOINT, INFERENCE_POLICY_SHAPE_ENCODER
and INFERENCE_POLICY_MESH are set, INFERENCE_POLICY_TORCH_THREADS its torch threads): the delays stay within training's ranges (hand command
0-25 ms, arm command 0-33 ms, proprioception 0-25 ms). The measured timing is printed (pytest -s).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("policy_node")

from inference_msgs.action import RunGrasp  # noqa: E402
from inference_msgs.msg import ArmJointTarget, HandMitCommand, PolicyStep  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402

from .robot_stand_in import ARM, ARM_Q, HAND, HAND_Q, OBJECT_DELAY_S  # noqa: E402

# The policy node runs in the training code's Python environment. A marker, not a module-level skip: with ROS 2's
# launch_testing pytest plugin loaded, a module skipped at import ends the collection of the whole directory.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the training code's Python environment (torch)"
)

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TICK_S = 1.0 / 240.0
HAND_COMMAND_DELAY_MAX_S, ARM_COMMAND_DELAY_MAX_S, PROPRIOCEPTION_DELAY_MAX_S = 0.025, 0.033, 0.025
"""Training's delay ranges (core/sensing/sensor_model.py)."""


class Streams:
    """The policy node's outputs as the test receives them (hand commands with their arrival times)."""

    def __init__(self, node):
        self.arm: list[ArmJointTarget] = []
        self.hand: list[tuple[float, HandMitCommand]] = []
        self.steps: list[PolicyStep] = []
        node.create_subscription(ArmJointTarget, "/fr3/joint_target", self.arm.append, 1000)
        node.create_subscription(
            HandMitCommand, "/sharpa/mit_command", lambda m: self.hand.append((time.monotonic(), m)), 1000
        )
        node.create_subscription(PolicyStep, "/policy/step", self.steps.append, 1000)

    def clear(self) -> None:
        self.arm.clear(), self.hand.clear(), self.steps.clear()


def _start(ros, processes, module: str, parameters: dict) -> tuple[Streams, ActionClient]:
    """The robot stand-in and the policy node (``python -m module``) with ``parameters``."""
    processes([sys.executable, "-m", "tests.inference.ros2.robot_stand_in"], cwd=REPOSITORY)
    command = [sys.executable, "-m", module, "--ros-args"]
    for name, value in {**parameters, "arm_joint_names": ARM, "hand_joint_names": HAND}.items():
        command += ["-p", f"{name}:={value}"]
    processes(command, cwd=REPOSITORY)
    streams = Streams(ros.node)
    client = ActionClient(ros.node, RunGrasp, "/policy/run_grasp")
    ros.spin_until(client.server_is_ready, 120.0, "the policy node")
    ros.spin_for(1.0)  # the node has read every input
    return streams, client


def _run(ros, client, mesh_path: str, timeout_s: float, cancel_after_s: float | None = None) -> RunGrasp.Result:
    goal = RunGrasp.Goal(mesh_path=mesh_path, lift_height_m=0.3, hand_q_target=np.full(22, 0.2))
    goal.palm_position_object.y, goal.palm_position_object.z, goal.palm_quaternion_object.w = -0.1, 0.05, 1.0
    sent = client.send_goal_async(goal)
    ros.spin_until(sent.done, 5.0, "the goal's acceptance")
    goal_handle = sent.result()
    assert goal_handle.accepted
    result = goal_handle.get_result_async()
    if cancel_after_s is not None:
        ros.spin_for(cancel_after_s)
        cancel = goal_handle.cancel_goal_async()
        ros.spin_until(cancel.done, 5.0, "the cancellation")
    ros.spin_until(result.done, timeout_s, "the episode's end")
    ros.spin_for(0.5)  # the last messages
    return result.result().result


def _report(streams: Streams, result: RunGrasp.Result) -> dict[str, np.ndarray]:
    """Prints the timing of an episode's PolicySteps and hand arrivals; the per-step series [s]."""
    log = streams.steps
    series = {
        "policy period": np.array([m.period_s for m in log[1:]]),
        "policy tick delay": np.array([m.start_delay_s for m in log]),
        "runtime step": np.array([m.inference_s for m in log]),
        "arm command delay": np.array([m.arm_command_delay_s for m in log]),
        "hand command delay": np.array([m.hand_command_delay_s for m in log]),
        "hand tick delay (node, largest per step)": np.array([m.hand_tick_delay_max_s for m in log[1:]]),
        "hand arrival interval (test node)": np.diff([t for t, _ in streams.hand]),
        "arm joint state age": np.array([m.arm_joint_state_age_s for m in log]),
        "hand joint state age": np.array([m.hand_joint_state_age_s for m in log]),
        "object age": np.array([m.object_age_s for m in log]),
    }
    long_steps = [(m.seq, round(1e3 * m.inference_s, 1)) for m in log if m.inference_s > 1.0 / 60.0]
    print(f"\n{result.steps} steps, {result.skipped_steps} skipped, {len(streams.hand)} hand publications; "
          f"steps longer than a period (seq, ms): {long_steps}")
    for name, values in series.items():
        p50, p99 = 1e3 * np.quantile(values, [0.5, 0.99])
        print(f"  {name:42s} [ms] mean {1e3 * values.mean():7.3f}  p50 {p50:7.3f}  p99 {p99:7.3f}  "
              f"min {1e3 * values.min():7.3f}  max {1e3 * values.max():7.3f}")
    return series


def test_the_hand_ticks_keep_240_hz_while_the_steps_compute(ros, processes):
    from .policy_stand_in import LONG_STEP, STEP_S

    episode_s = 2.0
    streams, client = _start(ros, processes, "tests.inference.ros2.policy_stand_in", {"episode_length_s": episode_s})
    result = _run(ros, client, "/objects/mug/object.obj", episode_s + 10.0)
    series = _report(streams, result)
    episode_steps = round(episode_s * 60)

    # The step after the long one waited and was computed late; the next policy tick replaced the one after that.
    skipped = LONG_STEP  # the LONG_STEP-th step is seq LONG_STEP - 1
    computed = [seq for seq in range(episode_steps) if seq != skipped]
    assert (result.end_reason, result.steps, result.skipped_steps) == (
        RunGrasp.Result.END_EPISODE_LENGTH, episode_steps - 1, 1
    )
    assert [m.seq for m in streams.steps] == computed and [m.seq for m in streams.arm] == computed

    # The arm target once per computed step, when computed; the readings mapped by joint name.
    steps = np.arange(1, len(computed) + 1)
    np.testing.assert_allclose([m.q_target for m in streams.arm], ARM_Q + 0.001 * steps[:, None])
    arm_delay, hand_delay = series["arm command delay"], series["hand command delay"]
    computing = series["policy tick delay"] + series["runtime step"]
    waited = [computed.index(LONG_STEP + 1)]  # computed after the long step
    assert np.all(np.delete(arm_delay - computing, waited) < 0.001)

    # The hand: every tick from the first command's on, the newest computed command, each held until the next one.
    hands = [m for _, m in streams.hand]
    first_tick = round(hand_delay[0] / TICK_S)
    assert len(hands) == 4 * episode_steps - first_tick
    seqs = [m.seq for m in hands]
    assert seqs == sorted(seqs) and sorted(set(seqs)) == computed
    by_seq = defaultdict(list)
    for message in hands:
        by_seq[message.seq].append(message)
    for i, seq in enumerate(computed):
        messages = by_seq[seq]
        assert all(m.header == messages[0].header and np.array_equal(m.tau_ff, messages[0].tau_ff) for m in messages)
        np.testing.assert_allclose(messages[0].q, HAND_Q, atol=1e-6)
        np.testing.assert_allclose(messages[0].tau_ff, 0.001 * (i + 1), rtol=1e-5)
    # A new command goes out at the first tick after it is computed (the arm target's publication).
    assert np.all((hand_delay >= arm_delay) & (hand_delay < arm_delay + TICK_S + 0.001))
    assert np.all(np.abs(hand_delay - TICK_S * np.round(hand_delay / TICK_S)) < 0.001)

    # The ticks keep their schedule while a step holds the interpreter, the long one included.
    tick_delay = series["hand tick delay (node, largest per step)"]
    assert np.quantile(tick_delay, 0.99) < 0.001 and tick_delay.max() < 0.002
    assert abs(series["policy period"].mean() - 1.0 / 60.0) < 1e-4
    assert OBJECT_DELAY_S <= series["object age"].min()

    streams.clear()
    canceled = _run(ros, client, "/objects/mug/object.obj", episode_s + 10.0, cancel_after_s=0.5)
    assert canceled.end_reason == RunGrasp.Result.END_CANCELED and 20 <= canceled.steps <= 45


CHECKPOINT = os.environ.get("INFERENCE_POLICY_CHECKPOINT")
SHAPE_ENCODER = os.environ.get("INFERENCE_POLICY_SHAPE_ENCODER")
MESH = os.environ.get("INFERENCE_POLICY_MESH")


@pytest.mark.skipif(not (CHECKPOINT and SHAPE_ENCODER and MESH),
                    reason="INFERENCE_POLICY_CHECKPOINT / _SHAPE_ENCODER / _MESH not set")
def test_the_real_runtime_on_the_cpu_stays_within_the_training_delays(ros, processes):
    parameters = {
        "checkpoint_path": CHECKPOINT,
        "shape_encoder_path": SHAPE_ENCODER,
        "device": "cpu",
        "torch_threads": int(os.environ.get("INFERENCE_POLICY_TORCH_THREADS", "1")),
    }
    streams, client = _start(ros, processes, "policy_node.policy_node", parameters)
    result = _run(ros, client, MESH, 15.0 + 60.0)
    series = _report(streams, result)
    assert result.end_reason == RunGrasp.Result.END_EPISODE_LENGTH and result.steps >= 899
    assert series["hand command delay"].max() <= HAND_COMMAND_DELAY_MAX_S
    assert series["arm command delay"].max() <= ARM_COMMAND_DELAY_MAX_S
    assert max(series["arm joint state age"].max(), series["hand joint state age"].max()) <= PROPRIOCEPTION_DELAY_MAX_S
    assert np.quantile(series["hand tick delay (node, largest per step)"], 0.99) < 0.001
