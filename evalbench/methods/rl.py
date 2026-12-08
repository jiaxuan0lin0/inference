"""Our policy as a Method: the glue between the episode loop and builder B's policy adapter (evalbench/policy).

The seam is ``PolicyBackend``: B's ``evalbench.policy.load_policy(checkpoint, **kwargs)`` returns an object that owns
everything checkpoint-specific (contract, actor observation builder, normaliser, LSTM / D2 state, action mapping and
command filter) and turns one Observation into one RobotCommand per control step. No policy code lives here: this
class only declares the access (proprioception + the perception tier's object pose; no camera, no simulator state),
times the call and reports it.

Plug a checkpoint: ``--method rl --method-kwargs '{"checkpoint": "<model.pt>", "device": "cpu"}'``; plug any other
backend: ``{"backend": "<module>:<factory>", ...}``.
"""
from __future__ import annotations

import time
from typing import Any, Protocol

from evalbench.core.types import Access, ComputeRecord, EpisodeSpec, Observation, RobotCommand

from .api import Budget, Method, TaskInfo, resolve

DEFAULT_BACKEND = "evalbench.policy:load_policy"


class PolicyBackend(Protocol):
    native_arm: str

    def reset(self, spec: EpisodeSpec, task: TaskInfo) -> None: ...

    def act(self, obs: Observation) -> tuple[RobotCommand, dict]: ...

    def close(self) -> None: ...


class RLPolicyMethod(Method):
    access = Access(proprioception=True, object_pose_estimate=True)
    # The policy was trained on the MIT hand (q* and tau_ff); every other method drives the angle-mode hand.
    hand_mode = "mit"
    budget = Budget()

    def __init__(self, checkpoint: str | None = None, backend: str | Any = DEFAULT_BACKEND, name: str = "rl",
                 **backend_kwargs) -> None:
        self.name = name
        self.policy: PolicyBackend = (resolve(backend)(checkpoint, **backend_kwargs) if isinstance(backend, str)
                                      else backend)

    @property
    def native_arm(self) -> str:
        """The checkpoint's own shaping arm (its contract; the native judge runs the training's rules of it)."""
        return self.policy.native_arm

    def reset(self, spec: EpisodeSpec, task: TaskInfo) -> None:
        self.policy.reset(spec, task)

    def act(self, obs: Observation) -> tuple[RobotCommand, ComputeRecord]:
        t0 = time.perf_counter()
        command, info = self.policy.act(obs)
        return command, ComputeRecord(wall_s=time.perf_counter() - t0,
                                      notes={k: v for k, v in (info or {}).items() if isinstance(v, (int, float))})

    def close(self) -> None:
        self.policy.close()
