"""The ZeroMQ policy server end to end on localhost: a simulated low-level PC (robot_client.FakeRobot), the hold
runtime with the real runtime's step time, and the operator's client."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import zmq

from inference.zmq_io import protocol as p
from inference.zmq_io.policy_server import (
    END_CANCELED, END_EPISODE_LENGTH, END_ERROR, END_STALE_INPUT, PolicyServer, ServerConfig,
)
from inference.zmq_io.robot_client import FakeRobot
from inference.zmq_io.run_grasp import PolicyClient
from inference.zmq_io.stand_in import HoldRuntime

TASK = {"palm_position_object": [0.0, -0.08, 0.02], "palm_quaternion_object": [0.0, 0.0, 0.0, 1.0],
        "hand_q_target": np.full(22, 0.3), "lift_height_m": 0.3}


class FailingRuntime(HoldRuntime):
    def step(self, reading):
        if self.steps >= 10:
            raise RuntimeError("boom")
        return super().step(reading)


@pytest.fixture
def mesh(tmp_path):
    path = tmp_path / "object.obj"
    path.write_text("v 0 0 0\n")
    return str(path)


def start_server(runtime, episode_length_s=1.0, input_timeout_s=0.1):
    context = zmq.Context()
    server = PolicyServer(runtime, ServerConfig(bind_host="127.0.0.1", episode_length_s=episode_length_s,
                                                input_timeout_s=input_timeout_s), context, log=lambda _: None)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve, args=(stop,), daemon=True)
    thread.start()

    def close():
        stop.set()
        thread.join(5)
        server.close()
        context.term()

    return server, close, context


def start_robot(context):
    robot = FakeRobot("127.0.0.1", context=context)
    thread = threading.Thread(target=robot.run, daemon=True)
    thread.start()
    time.sleep(0.3)  # the connections and the first states

    def close():
        robot.stop.set()
        thread.join(5)
        robot.close()

    return robot, close


def client(context):
    return PolicyClient("127.0.0.1", context=context, timeout_s=10.0)


def test_rejects_until_inputs_arrive(mesh):
    server, close, context = start_server(HoldRuntime())
    try:
        reply = client(context).run_grasp(mesh, **TASK)
        assert not reply["ok"] and "no input yet" in reply["error"]
        status = client(context).status()
        assert status["inputs"] == {topic: None for topic in p.INPUT_TOPICS}
    finally:
        close()


def test_episode_timing_and_commands(mesh):
    runtime = HoldRuntime(step_s=0.009)
    server, close_server, context = start_server(runtime, episode_length_s=1.0)
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        status = operator.status()
        assert all(age is not None and age < 0.1 for age in status["inputs"].values()), status
        assert operator.run_grasp(mesh, **TASK) == {"ok": True}
        assert operator.run_grasp(mesh, **TASK)["error"] == "an episode is running"
        result = operator.wait(poll_s=0.1)
        time.sleep(0.05)
    finally:
        close_robot()
        close_server()
    assert result["end_reason"] == END_EPISODE_LENGTH, result
    assert runtime.objects == [mesh]
    assert 58 <= result["steps"] <= 60 and result["skipped_steps"] <= 1, result
    assert abs(result["duration_s"] - 1.0) < 0.05, result
    arm_seq = [message["seq"] for _, message in robot.arm_targets]
    assert arm_seq == sorted(arm_seq) and len(arm_seq) >= 58
    # 240 Hz zero-order hold of the hand command: ~4 publications per step.
    assert 220 <= len(robot.hand_commands) <= 240, len(robot.hand_commands)
    # The hold runtime commands the start pose.
    np.testing.assert_allclose(robot.arm_targets[-1][1]["q_target"], FakeRobot.FR3_HOME, atol=1e-3)
    hand = robot.hand_commands[-1][1]
    assert len(hand["q"]) == len(hand["qd"]) == len(hand["tau_ff"]) == 22
    # Arm targets 60 Hz: the median gap between arrivals is one control step.
    gaps = np.diff([arrived for arrived, _ in robot.arm_targets])
    assert abs(np.median(gaps) - 1 / 60) < 0.003, np.median(gaps)


def test_cancel(mesh):
    server, close_server, context = start_server(HoldRuntime(), episode_length_s=5.0)
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        assert operator.run_grasp(mesh, **TASK)["ok"]
        time.sleep(0.3)
        assert operator.cancel() == {"ok": True, "running": True}
        result = operator.wait(poll_s=0.05)
    finally:
        close_robot()
        close_server()
    assert result["end_reason"] == END_CANCELED and result["duration_s"] < 1.0, result


def test_stale_input_ends_the_episode(mesh):
    server, close_server, context = start_server(HoldRuntime(), episode_length_s=5.0)
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        assert operator.run_grasp(mesh, **TASK)["ok"]
        time.sleep(0.3)
        close_robot()  # the low-level PC goes silent
        result = operator.wait(poll_s=0.05)
    finally:
        close_server()
    assert result["end_reason"] == END_STALE_INPUT and set(result["stale_topics"]) == {p.ARM_STATE, p.HAND_STATE}
    assert result["duration_s"] < 1.0, result


def test_runtime_error_ends_the_episode_not_the_server(mesh):
    server, close_server, context = start_server(FailingRuntime(), episode_length_s=2.0)
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        assert operator.run_grasp(mesh, **TASK)["ok"]
        result = operator.wait(poll_s=0.05)
        assert operator.status()["ok"]  # still serving
    finally:
        close_robot()
        close_server()
    assert result["end_reason"] == END_ERROR and "boom" in result["error"], result


def test_bad_requests(mesh):
    server, close_server, context = start_server(HoldRuntime())
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        assert "not a file" in operator.run_grasp("/nonexistent.obj", **TASK)["error"]
        assert "shape" in operator.run_grasp(mesh, **{**TASK, "hand_q_target": np.zeros(21)})["error"]
        assert "lift_height_m" in operator.run_grasp(mesh, **{**TASK, "lift_height_m": 2.0})["error"]
        assert "unknown cmd" in operator.request({"cmd": "fly"})["error"]
    finally:
        close_robot()
        close_server()


def test_protocol_validation():
    payload = p.unpack(p.pack({"stamp": 1.0, "q": np.arange(7.0), "dq": np.zeros(7)}))
    state = p.DECODERS[p.ARM_STATE](payload)
    np.testing.assert_array_equal(state.q, np.arange(7.0))
    with pytest.raises(ValueError):
        p.DECODERS[p.HAND_STATE](payload)
    with pytest.raises(ValueError):
        p.DECODERS[p.OBJECT_POSE]({"stamp": 1.0, "pose": [0, 0, 0, 0, 0, 0, 0]})
    with pytest.raises(ValueError):
        p.DECODERS[p.ARM_STATE]({"stamp": 1.0, "q": [float("nan")] * 7, "dq": [0.0] * 7})
