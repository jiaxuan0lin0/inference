"""A test-only runtime for the policy node's timing: each step holds the interpreter for ``STEP_S`` (a busy loop, as
the runtime's Python work does; ``LONG_STEP_S`` for the ``LONG_STEP``-th step) and echoes its readings into the
commands. Runs the policy node with it:

    python -m tests.inference.ros2.policy_stand_in --ros-args -p ...
"""

from __future__ import annotations

import sys
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

from inference.runtime.api import Reading, RobotCommand, TaskSpec
from policy_node.policy_node import PolicyNode

STEP_S = 0.009
"""A step's computation [s] (the real runtime's on the CPU: about 7 ms median, 10 ms p99)."""
LONG_STEP = 31
LONG_STEP_S = 0.040
"""One step longer than two policy periods: the next step waits, the one after replaces it."""


class StandInRuntime:
    """Commands: the arm target is the arm reading plus 1 mrad per step since the reset, the hand target the hand
    reading, the feed-forward torque the step count in mN m."""

    def __init__(self, checkpoint, *, shape_encoder, block: int, device: str):
        self.steps = 0

    def set_object(self, mesh_path: str) -> None:
        pass

    def reset(self, task: TaskSpec, reading: Reading) -> None:
        self.steps = 0

    def step(self, reading: Reading) -> RobotCommand:
        self.steps += 1
        end = time.perf_counter() + (LONG_STEP_S if self.steps == LONG_STEP else STEP_S)
        while time.perf_counter() < end:
            pass
        return RobotCommand(
            arm_q_target=reading.arm_q + 0.001 * self.steps,
            hand_q_target=reading.hand_q.copy(),
            hand_qd_target=np.zeros(22),
            hand_tau_ff=np.full(22, 0.001 * self.steps),
        )


def main() -> None:
    rclpy.init(args=sys.argv)
    node = PolicyNode(StandInRuntime)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
