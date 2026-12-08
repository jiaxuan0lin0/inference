"""Runtimes without a policy, with :class:`inference.runtime.InferenceRuntime`'s interface (the policy server's
``--hold`` and the tests)."""

from __future__ import annotations

import time

import numpy as np

from inference.runtime.api import Reading, RobotCommand, TaskSpec


class HoldRuntime:
    """Every step commands the reading of the episode's reset: the arm and the hand hold where they started, no
    feed-forward. On the real robot: the ZeroMQ link, the command rates and the low-level PC's handling of the targets,
    with nothing moving. ``step_s`` busy-waits per step (the real runtime's Python work holds the interpreter ~7-10 ms
    on the CPU)."""

    def __init__(self, step_s: float = 0.0):
        self.step_s = step_s
        self.start: Reading | None = None
        self.steps = 0
        self.objects: list[str] = []

    def set_object(self, mesh_path: str) -> None:
        self.objects.append(mesh_path)

    def reset(self, task: TaskSpec, reading: Reading) -> None:
        self.start = reading
        self.steps = 0

    def step(self, reading: Reading) -> RobotCommand:
        self.steps += 1
        if self.step_s:
            end = time.perf_counter() + self.step_s
            while time.perf_counter() < end:
                pass
        return RobotCommand(arm_q_target=self.start.arm_q.copy(), hand_q_target=self.start.hand_q.copy(),
                            hand_qd_target=np.zeros(22), hand_tau_ff=np.zeros(22))


__all__ = ["HoldRuntime"]
