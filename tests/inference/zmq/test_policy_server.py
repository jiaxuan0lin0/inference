"""The ZeroMQ policy server end to end on localhost: a simulated low-level PC (robot_client.FakeRobot), the hold
runtime with the real runtime's step time, and the operator's client."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import zmq

from inference.perception.robot_view import RobotStates, subscribe_robot_states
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


class DriftRuntime(HoldRuntime):
    """Every step moves the first arm joint's target by 0.1 mrad: a held step repeats the previous target."""

    def step(self, reading):
        command = super().step(reading)
        command.arm_q_target[0] += 1e-4 * self.steps
        return command


@pytest.fixture
def mesh(tmp_path):
    path = tmp_path / "object.obj"
    path.write_text("v 0 0 0\n")
    return str(path)


def start_server(runtime, episode_length_s=1.0, input_timeout_s=0.1, *, require_hardware=False, preview_session=None,
                 continuous=False):
    context = zmq.Context()
    server = PolicyServer(runtime, ServerConfig(bind_host="127.0.0.1", episode_length_s=episode_length_s,
                                                input_timeout_s=input_timeout_s, require_hardware=require_hardware,
                                                preview_session=preview_session, continuous=continuous),
                          context, log=lambda _: None)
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
        assert status["robot_state"] is None
    finally:
        close()


def test_measured_joints_reach_the_tracker_between_and_in_episodes(mesh):
    server, close_server, context = start_server(HoldRuntime(), episode_length_s=0.6)
    robot, close_robot = start_robot(context)
    states, stop = RobotStates(), threading.Event()
    subscribe_robot_states(states, f"tcp://127.0.0.1:{p.DIAGNOSTICS_PORT}", stop)
    try:
        time.sleep(0.4)
        q = states.at(time.time() - 0.05)  # A camera frame's capture time: some tens of milliseconds ago.
        np.testing.assert_allclose(q[:7], FakeRobot.FR3_HOME, atol=1e-3)
        assert q.shape == (29,)
        idle = len(states.stamps)
        assert idle >= 12, idle
        assert client(context).run_grasp(mesh, **TASK)["ok"]
        time.sleep(0.4)
        assert states.at(time.time() - 0.05) is not None
        # One per policy tick: about 24 in 0.4 s, and not the kHz of the arm's states.
        assert 15 <= len(states.stamps) - idle <= 40, len(states.stamps) - idle
    finally:
        stop.set()
        close_robot()
        close_server()


def test_episode_timing_and_commands(mesh):
    runtime = HoldRuntime(step_s=0.009)
    server, close_server, context = start_server(runtime, episode_length_s=1.0)
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        status = operator.status()
        assert all(age is not None and age < 0.1 for age in status["inputs"].values()), status
        state = status["robot_state"]
        np.testing.assert_allclose(state["arm_q"], FakeRobot.FR3_HOME, atol=1e-3)
        assert len(state["hand_q"]) == p.HAND_JOINTS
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


def test_hardware_mode_requires_live_telemetry_and_reviewed_pose(mesh):
    server, close_server, context = start_server(HoldRuntime(), episode_length_s=2.0, require_hardware=True)
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        status = operator.status()
        assert not status["hardware_enabled"] and status["object_pose"] is not None
        reply = operator.run_grasp(mesh, **TASK)
        assert not reply["ok"] and "hardware bridge" in reply["error"]

        robot.link.hardware_enabled = True  # Emulate the bridge's telemetry, with no hardware connected.
        deadline = time.monotonic() + 1.0
        while not operator.status()["hardware_enabled"] and time.monotonic() < deadline:
            time.sleep(0.01)
        outdated = robot.object_pose.copy()
        outdated[0] += 0.03
        reply = operator.run_grasp(mesh, **TASK, preview_pose=outdated)
        assert not reply["ok"] and "object moved" in reply["error"]
        assert operator.run_grasp(mesh, **TASK, preview_pose=robot.object_pose) == {"ok": True}
        robot.object_pose = None  # The camera stops: the episode holds its command to its end.
        result = operator.wait(0.05)
        assert result["end_reason"] == END_EPISODE_LENGTH and result["stale_topics"] == [], result
        assert result["held_steps"] > 90 and result["steps"] >= 115, result
    finally:
        close_robot()
        close_server()


def test_preview_session_rejects_other_pick_requests(mesh):
    server, close_server, context = start_server(HoldRuntime(), require_hardware=True, preview_session="live")
    robot, close_robot = start_robot(context)
    try:
        operator = client(context)
        assert operator.status()["preview_session"] == "live"
        reply = operator.run_grasp(mesh, **TASK, preview_pose=robot.object_pose, preview_session="old")
        assert not reply["ok"] and "this session's live preview" in reply["error"]
        reply = operator.run_grasp(mesh, **TASK, preview_session="live")
        assert not reply["ok"] and "this session's live preview" in reply["error"]
        robot.link.hardware_enabled = True  # Emulate the execution-enabled bridge on loopback.
        deadline = time.monotonic() + 1.0
        while not operator.status()["hardware_enabled"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert operator.run_grasp(mesh, **TASK, preview_pose=robot.object_pose, preview_session="live") == {"ok": True}
        operator.cancel()
        assert operator.wait(0.05)["end_reason"] == END_CANCELED
    finally:
        close_robot()
        close_server()


def test_continuous_run_survives_horizon_motion_and_camera_gap(mesh):
    runtime = DriftRuntime()
    _, close_server, context = start_server(runtime, episode_length_s=0.15, require_hardware=True, continuous=True)
    robot, close_robot = start_robot(context)
    try:
        robot.link.hardware_enabled = True
        operator = client(context)
        deadline = time.monotonic() + 1.0
        while not operator.status()["hardware_enabled"] and time.monotonic() < deadline:
            time.sleep(0.01)
        pose = robot.object_pose.copy()
        assert operator.run_grasp(mesh, **TASK, preview_pose=pose)["ok"]
        robot.object_pose = None
        time.sleep(0.35)  # The last pose is now older than training's range.
        status = operator.status()
        assert status["running"] and status["object_pose"] is None
        steps, count = runtime.steps, len(robot.arm_targets)
        time.sleep(0.1)
        held = [message["q_target"][0] for _, message in robot.arm_targets[count:]]
        # The actor is not stepped and the held command keeps arriving at the policy rate.
        assert runtime.steps == steps and len(held) >= 4 and len(set(held)) == 1, (runtime.steps, steps, held)
        pose[0] += 0.05
        robot.object_pose = pose
        deadline = time.monotonic() + 1.0
        while runtime.steps <= steps + 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert runtime.steps > steps + 3 and runtime.objects == [mesh]
        time.sleep(0.05)
        assert robot.arm_targets[-1][1]["q_target"][0] > held[0]
        assert operator.cancel()["running"]
        assert operator.wait(0.02)["end_reason"] == END_CANCELED
    finally:
        close_robot()
        close_server()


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
