"""The Method API: every evaluated method is one class with the same calls, so a checkpoint or a new method plugs in by
naming its factory (this repository carries our policy's, ``rl``).

- ``access``: the method's declared information condition (core.types.Access); the runner builds observations and
  services from it and the method never sees anything else.
- ``budget``: its declared online compute budget (capability clock: per call, per episode, calls).
- ``reset(spec, task)``: a sanitised EpisodeSpec (``public_spec``: ids and the method's own seed; no truth of the start
  placement, no strata labels) and the TaskInfo (the functional grasp target in the object frame, the public lift rise
  dH, the object's CAD, the robot / table description and the services the access grants).
- ``act(obs) -> (RobotCommand, ComputeRecord)``: one call per control step it is given (60 Hz in the capability clock;
  in real time only when its previous call has returned).
- ``done() -> str | None``: None while the method acts; once it has nothing more to do (its one plan executed, no plan
  found), the reason. The runner then holds its last command for METHOD_DONE_GRACE_S (the judges' strict window fits
  in it) and ends the episode (done reason ``method_done``) unless a judge ends it first.
- ``close()``.
- ``native_arm``: the training shaping arm whose rules the native judge runs for this method - a checkpoint's own
  (methods/rl.py), arm T for every method without one (core.types.DEFAULT_NATIVE_JUDGE_ARM).
- ``hand_mode``: the Sharpa hand the robot side drives for this method (evalbench.assets.hand_modes; the user
  2026-12-01): ``mit`` (q* and tau_ff, the MIT-mode hand) for our RL policy only, ``angle`` (the official angle-mode
  hand: position only, its own gains, a tau_ff is ignored as on the real hand) for every other method.

A method is named in a run by ``"module:factory"`` plus keyword arguments (``build_method``); ``REGISTRY`` holds the
benchmark's own names.
"""
from __future__ import annotations

import dataclasses
import importlib
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from evalbench.core.types import (
    DEFAULT_NATIVE_JUDGE_ARM,
    Access,
    ComputeRecord,
    EpisodeSpec,
    Observation,
    RobotCommand,
    TargetSpec,
)

# FR3 + table description shared by every method (the environment frame of the IsaacLab scene; table top z = 0).
FR3_BASE_POSITION_M = (-0.50, 0.0, 0.0)
TABLE_X_BOUNDS_M = (-0.25, 0.30)
TABLE_Y_BOUNDS_M = (-0.35, 0.35)
AGENT_TURN_BUDGET_S = 300.0       # user 2026-11-29: agents 5 minutes per turn (CaP's one call)
# Evaluation protocol v2 (the user 2026-11-30): the interactive agent's "think + act" budget - its model calls' wall time
# plus the elapsed robot time - per episode, and the robot-time horizon of an agent run.
AGENT_THINK_ACT_S = 300.0
# The runner's hold after a method's done() before it ends the episode: longer than the judges' strict window (48 ticks).
METHOD_DONE_GRACE_S = 1.0


@dataclass(frozen=True)
class Budget:
    """Online compute budget. ``per_call_s``: one ``act`` call (an agent turn); ``per_episode_s``: the episode's total;
    ``max_calls``: model / planner calls the method reports. None = unbounded. Exceeding any ends the method's control
    for the episode: the runner holds its last command and flags ``budget_exhausted``. ``think_act_s``: the episode
    ends (done reason ``think_act_budget``) once the method's charged call wall time (its ``act`` calls, less a
    provider's rate-limit backoff; or what the method reports as ``CHARGED_NOTE``) plus the elapsed robot time reaches
    it."""

    per_call_s: float | None = None
    per_episode_s: float | None = None
    max_calls: int | None = None
    think_act_s: float | None = None


# A method that charges an ``act`` call itself reports the charged time [s] in its ComputeRecord notes under this key
# (the interactive agent: its successful model calls' wall, the user 2026-12-01); the runner charges that instead of
# the call's measured wall and records the rest (runner/loop.ComputeAccount). Methods without it are charged their
# measured wall less a provider's rate-limit backoff, as before.
CHARGED_NOTE = "charged_s"


@dataclass
class TaskInfo:
    """What every method is told about the episode (public information)."""

    episode_id: str
    target: TargetSpec
    object_name: str
    category: str | None
    object_mesh: Path | None
    lift_height_m: float               # H: the lift target T's height above the robot base (EpisodeSpec.lift_height_m)
    control_hz: float
    horizon_s: float
    clock: str
    access: Access
    budget: Budget
    base_position_w: np.ndarray = field(default_factory=lambda: np.array(FR3_BASE_POSITION_M))
    table: dict = field(default_factory=lambda: {"x_bounds_m": TABLE_X_BOUNDS_M, "y_bounds_m": TABLE_Y_BOUNDS_M,
                                                 "top_z_m": 0.0})
    services: dict = field(default_factory=dict)
    # The target's public grasp data the stack provides (runner.interfaces.Stack.task_data): the dataset's squeeze torque
    # (22,) [N m] by grasp id and the hand's description (methods/hand.py HandSpec) - every method gets the same.
    squeeze_torque: np.ndarray | None = None
    hand: Any = None

    @property
    def lift_target_m(self) -> float:
        """T [m, world z] at the robot base's nominal height (the episode's table-height shift is not public; the
        observation's ``lift_target_m`` carries the episode's T)."""
        return float(self.base_position_w[2]) + float(self.lift_height_m)


def public_spec(spec: EpisodeSpec, access: Access) -> EpisodeSpec:
    """The spec a method may read: without the simulator-state access the truth of the start placement, the strata,
    the physics and sensing seeds are removed (the start joints stay: proprioception reads them anyway). With it the
    start placement and the strata stay, never the episode's physics draw or command-path events (their seeds, the
    table-height shift, the object mass and its test-time range): the state, not the noise."""
    nan = float("nan")
    if access.simulator_state:
        return dataclasses.replace(spec, physics_seed=0, sensing_seed=0, table_height_shift_m=nan, object_mass_kg=None,
                                   object_mass_range=None)
    return dataclasses.replace(spec, labels={}, table_blocked_mm=nan, physics_seed=0, sensing_seed=0,
                               rest_quaternion=np.full(4, nan), rest_height_m=nan, object_xy=np.full(2, nan),
                               object_yaw_rad=nan, object_start_pose=None, table_height_shift_m=nan,
                               object_mass_kg=None)


def task_info(spec: EpisodeSpec, access: Access, budget: Budget, *, clock: str, control_hz: float, horizon_s: float,
              services: dict | None = None, squeeze_torque=None, hand=None) -> TaskInfo:
    name = spec.labels["object_name"]
    category = spec.labels.get("category")
    # No CAD library here (the benchmark's per-episode methods read the v2 geometry): object_mesh None.
    return TaskInfo(episode_id=spec.episode_id, target=spec.target, object_name=name, category=category,
                    object_mesh=None, lift_height_m=float(spec.lift_height_m),
                    control_hz=control_hz, horizon_s=horizon_s, clock=clock, access=access, budget=budget,
                    services=dict(services or {}), squeeze_torque=squeeze_torque, hand=hand)


class Method(ABC):
    """Base of every method (module docstring)."""

    name: str = "method"
    access: Access = Access()
    budget: Budget = Budget()
    native_arm: str = DEFAULT_NATIVE_JUDGE_ARM
    hand_mode: str = "angle"

    @abstractmethod
    def reset(self, spec: EpisodeSpec, task: TaskInfo) -> None:
        ...

    @abstractmethod
    def act(self, obs: Observation) -> tuple[RobotCommand, ComputeRecord]:
        ...

    def done(self) -> str | None:
        """None while the method acts; once it has nothing more to do, the reason (module docstring)."""
        return None

    def close(self) -> None:
        """Release resources (clients, processes)."""


REGISTRY: dict[str, str] = {
    "rl": "evalbench.methods.rl:RLPolicyMethod",
}


def resolve(name: str):
    """A factory from a registry name or ``"module:attribute"``."""
    path = REGISTRY.get(name, name)
    module, _, attribute = path.partition(":")
    return getattr(importlib.import_module(module), attribute)


def build_method(factory: str, /, **kwargs: Any) -> Method:
    return resolve(factory)(**kwargs)


def record(wall_s: float = 0.0, **notes) -> ComputeRecord:
    """A ComputeRecord with notes (the runner overwrites ``wall_s`` with its own measurement)."""
    return ComputeRecord(wall_s=wall_s, notes=notes)


def finite_or(value: float, default: float) -> float:
    return value if value is not None and math.isfinite(value) else default
