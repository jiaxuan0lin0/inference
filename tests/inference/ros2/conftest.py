"""ROS 2 test fixtures: a test node spun by the test's own thread, and node processes started from the built overlay.
The tests here run in a ROS 2 Jazzy environment with the inference overlay sourced and the repository root on
PYTHONPATH; elsewhere they are skipped."""

from __future__ import annotations

import os
import signal
import subprocess
import time

import pytest


class Ros:
    """A test node and its single-threaded executor; :meth:`spin_until` spins it in the test's thread."""

    def __init__(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor

        rclpy.init()
        self.node = rclpy.create_node("inference_test")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

    def spin_until(self, condition, timeout_s: float, what: str) -> None:
        deadline = time.monotonic() + timeout_s
        while not condition():
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out waiting for {what}")
            self.executor.spin_once(timeout_sec=0.01)

    def spin_for(self, duration_s: float) -> None:
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)

    def close(self) -> None:
        import rclpy

        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.try_shutdown()


@pytest.fixture
def ros():
    pytest.importorskip("rclpy")
    ros = Ros()
    yield ros
    ros.close()


@pytest.fixture
def processes():
    """Starts node processes (``start(command)``), each in its own process group (``ros2 run`` starts the node as a
    child); stops the groups after the test."""
    started = []

    def start(command: list[str], **kwargs) -> subprocess.Popen:
        process = subprocess.Popen(command, start_new_session=True, **kwargs)
        started.append(process)
        return process

    yield start
    for process in started:
        os.killpg(process.pid, signal.SIGINT)
    for process in started:
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
