from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
import zmq

from inference.zmq_io import protocol as p
from inference.zmq_io.robot_client import RobotLink
from real_world import grasp_bridge as g


@pytest.fixture
def setup_bridge(monkeypatch):
    settings = yaml.safe_load((g.INFERENCE / "robot_settings.yaml").read_text())
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(g, "time", SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now))
    link = Mock(spec=RobotLink)
    link.take_arm_target.return_value = link.take_hand_command.return_value = None
    link.pending_targets.side_effect = lambda: [
        (topic, channel.return_value) for topic, channel in
        ((p.ARM_TARGET, link.take_arm_target), (p.HAND_COMMAND, link.take_hand_command))
        if channel.return_value is not None
    ]
    diagnostics = Mock(spec=zmq.Socket)
    messages = deque()

    def receive(_):
        if not messages:
            raise zmq.Again()
        return messages.popleft()

    diagnostics.recv_multipart.side_effect = receive
    request = {"session_id": "first", "elapsed_time": 0.0,
               "arm_state": {"position": settings["fr3"]["start"]["home_rad"]},
               "hand_state": {"angles": [0.0] * p.HAND_JOINTS}}
    return clock, link, diagnostics, settings, messages, request


def tick(bridge, clock, request, dt=0.004):
    clock.now += dt
    request["elapsed_time"] += dt
    return bridge.handle(request)


def start_episode(clock, messages, *, continuous=False):
    messages.append(p.message(p.EPISODE, {"event": "start", "stamp": clock.now + 0.001, "continuous": continuous}))


def queue_step(clock, link, messages, request, *, seq=0, pose_age=0.05, held=False):
    stamp = clock.now + 0.002
    arm_target = request["arm_state"]["position"].copy()
    arm_target[-1] += 0.01
    link.take_arm_target.return_value = {"seq": seq, "stamp": stamp, "q_target": arm_target}
    link.take_hand_command.return_value = {
        "seq": seq, "stamp": stamp, "q": [0.01] * p.HAND_JOINTS,
        "qd": [0.0] * p.HAND_JOINTS, "tau_ff": [0.01] * p.HAND_JOINTS,
    }
    messages.append(p.message(p.POLICY_STEP, {"seq": seq, "stamp": stamp, "object_age_s": pose_age, "held": held}))


def test_preview_publishes_derived_velocities_and_returns_measured_positions(setup_bridge):
    clock, link, diagnostics, settings, messages, request = setup_bridge
    bridge = g.GraspBridge(link, diagnostics, settings)
    tick(bridge, clock, request)
    link.publish_arm_state.assert_not_called()
    request["arm_state"]["position"][0] += 0.004
    start_episode(clock, messages)
    queue_step(clock, link, messages, request)
    response = tick(bridge, clock, request)
    np.testing.assert_allclose(link.publish_arm_state.call_args.args[1], [1.0, 0, 0, 0, 0, 0, 0])
    assert response["arm_q"] == request["arm_state"]["position"]
    assert response["arm_dq"] is None and not any(response["hand_tau_ff"])


def test_execute_only_uses_matching_step_from_current_episode(setup_bridge):
    clock, link, diagnostics, settings, messages, request = setup_bridge
    bridge = g.GraspBridge(link, diagnostics, settings, execute=True)
    request["arm_state"]["velocity"] = [0.0] * p.ARM_JOINTS
    request["hand_state"]["velocities"] = [0.0] * p.HAND_JOINTS
    start_episode(clock, messages)
    queue_step(clock, link, messages, request)
    assert not any(tick(bridge, clock, request)["hand_tau_ff"])  # episode preceded controller session
    start_episode(clock, messages)
    queue_step(clock, link, messages, request)
    link.take_hand_command.return_value["seq"] = 1
    assert not any(tick(bridge, clock, request)["hand_tau_ff"])
    link.take_hand_command.return_value["seq"] = 0
    response = tick(bridge, clock, request)
    assert response["arm_q"] == link.take_arm_target.return_value["q_target"]
    assert response["hand_tau_ff"] == [0.01] * p.HAND_JOINTS
    published = link.publish_arm_state.call_count
    assert not any(bridge.handle(request)["hand_tau_ff"])
    assert link.publish_arm_state.call_count == published
    messages.append(p.message(p.EPISODE, {"event": "end", "stamp": clock.now + 0.001}))
    assert not any(tick(bridge, clock, request)["hand_tau_ff"])


@pytest.mark.parametrize("fault", ["command timeout", "out of limits", "new session"])
def test_hold_on_fault_until_next_episode(setup_bridge, fault):
    clock, link, diagnostics, settings, messages, request = setup_bridge
    bridge = g.GraspBridge(link, diagnostics, settings, execute=True)
    tick(bridge, clock, request)
    start_episode(clock, messages)
    queue_step(clock, link, messages, request)
    assert any(tick(bridge, clock, request)["hand_tau_ff"])

    if fault == "out of limits":
        queue_step(clock, link, messages, request, seq=1)
        link.take_hand_command.return_value["tau_ff"][0] = 100.0
    if fault == "new session":
        request["session_id"] = "second"
    dt = 0.055 if fault == "command timeout" else 0.004
    tick(bridge, clock, request, dt)
    assert not any(tick(bridge, clock, request, dt)["hand_tau_ff"])
    queue_step(clock, link, messages, request, seq=2)
    assert not any(tick(bridge, clock, request)["hand_tau_ff"])
    start_episode(clock, messages)
    queue_step(clock, link, messages, request)
    assert any(tick(bridge, clock, request)["hand_tau_ff"])


def test_old_pose_keeps_the_command_and_held_steps_are_reported(setup_bridge):
    """The policy server judges the pose age; a fresh command passes whatever its pose's age."""
    clock, link, diagnostics, settings, messages, request = setup_bridge
    bridge = g.GraspBridge(link, diagnostics, settings, execute=True)
    tick(bridge, clock, request)
    start_episode(clock, messages)
    queue_step(clock, link, messages, request, pose_age=0.5)
    assert tick(bridge, clock, request)["hand_tau_ff"] == [0.01] * p.HAND_JOINTS
    assert bridge.reply_reason == "policy" and bridge.pose_age_ms > 500
    queue_step(clock, link, messages, request, seq=1, pose_age=0.6, held=True)
    assert tick(bridge, clock, request)["hand_tau_ff"] == [0.01] * p.HAND_JOINTS
    assert bridge.reply_reason == "policy_hold"


def test_continuous_bridge_resumes_fresh_commands_and_reports_hard_faults(setup_bridge):
    clock, link, diagnostics, settings, messages, request = setup_bridge
    bridge = g.GraspBridge(link, diagnostics, settings, execute=True)
    tick(bridge, clock, request)
    start_episode(clock, messages, continuous=True)
    queue_step(clock, link, messages, request)
    assert any(tick(bridge, clock, request)["hand_tau_ff"])
    assert any(tick(bridge, clock, request, dt=0.05)["hand_tau_ff"])
    assert not any(tick(bridge, clock, request, dt=0.05)["hand_tau_ff"])
    assert bridge.reply_reason == "stale_command"
    queue_step(clock, link, messages, request, seq=1)
    assert any(tick(bridge, clock, request)["hand_tau_ff"])

    queue_step(clock, link, messages, request, seq=2)
    link.take_hand_command.return_value["tau_ff"][0] = 100.0
    assert not any(tick(bridge, clock, request)["hand_tau_ff"])
    assert link.hardware_enabled is False
    queue_step(clock, link, messages, request, seq=3)
    assert not any(tick(bridge, clock, request)["hand_tau_ff"])
    messages.append(p.message(p.EPISODE, {"event": "end", "stamp": clock.now + 0.001}))
    assert not any(tick(bridge, clock, request)["hand_tau_ff"])
    assert link.hardware_enabled is True


def test_recovery_limits_reentry_and_holds_immediately_on_second_dropout(setup_bridge):
    clock, link, diagnostics, settings, messages, request = setup_bridge
    bridge = g.GraspBridge(link, diagnostics, settings, execute=True)
    tick(bridge, clock, request)
    start_episode(clock, messages, continuous=True)
    queue_step(clock, link, messages, request)
    assert any(tick(bridge, clock, request)["hand_tau_ff"])
    tick(bridge, clock, request, .05)
    assert not any(tick(bridge, clock, request, .05)["hand_tau_ff"])
    queue_step(clock, link, messages, request, seq=1)
    link.take_arm_target.return_value["q_target"][0] = .05
    link.take_hand_command.return_value["q"][0] = .1
    link.take_hand_command.return_value["tau_ff"][0] = 1.
    arm_step = settings["fr3"]["pc_command"]["max_joint_speed_rad_s"][0] / 60
    hand_step = settings["sharpa"]["position_increment_rad"][0]
    for step in range(1, 5):
        response = tick(bridge, clock, request, 1 / 60)
        assert response["arm_q"][0] == pytest.approx(min(.05, step * arm_step))
        assert response["hand_q"][0] == pytest.approx(hand_step * step)
        assert response["hand_tau_ff"][0] == pytest.approx(min(step * settings["sharpa"]["feedforward_increment_nm"][0], 1.))
    assert tick(bridge, clock, request, .06)["hand_tau_ff"] == [0.] * 22
    assert bridge.reply_reason == "stale_command"


def test_multipart_streams_one_policy_step_apart(setup_bridge):
    """An arm target for N+1 can already be queued when hand and diagnostics for N arrive."""
    clock, _, _, settings, _, request = setup_bridge
    with zmq.Context() as context:
        def channel(name):
            publisher = context.socket(zmq.XPUB)
            subscriber = context.socket(zmq.SUB)
            subscriber.subscribe(b"")
            publisher.bind(f"inproc://{name}")
            subscriber.connect(f"inproc://{name}")
            assert publisher.recv() == b"\x01"
            return publisher, subscriber

        arm_pub, arm_sub = channel("arm")
        hand_pub, hand_sub = channel("hand")
        diag_pub, diag_sub = channel("diagnostics")
        link = RobotLink.__new__(RobotLink)
        link.arm, link.hand = arm_sub, hand_sub
        link.state = context.socket(zmq.PUB)
        link.hardware_enabled = True
        try:
            bridge = g.GraspBridge(link, diag_sub, settings, execute=True)
            tick(bridge, clock, request)
            start = clock.now
            diag_pub.send_multipart(p.message(p.EPISODE, {"event": "start", "stamp": start + .001}))
            def arm(seq):
                target = request["arm_state"]["position"].copy()
                target[0] += .001 * (seq + 1)
                arm_pub.send_multipart(p.message(p.ARM_TARGET, {
                    "seq": seq, "stamp": start + .002 + seq / 60, "q_target": target}))

            arm(0)
            for seq in range(12):
                arm(seq + 1)
                fields = {"seq": seq, "stamp": start + .002 + seq / 60}
                hand_pub.send_multipart(p.message(p.HAND_COMMAND, {
                    **fields, "q": [0.] * 22, "qd": [0.] * 22, "tau_ff": [.01] * 22}))
                diag_pub.send_multipart(p.message(p.POLICY_STEP, {**fields, "object_age_s": .02}))
                response = tick(bridge, clock, request, 1 / 60 + (.003 if seq == 0 else 0.))
                assert response["arm_q"][0] == pytest.approx(request["arm_state"]["position"][0] + .001 * (seq + 1))
                assert response["hand_tau_ff"][0] == .01
        finally:
            link.close()
            for socket in (arm_pub, hand_pub, diag_pub, diag_sub):
                socket.close(linger=0)
