"""The component seams of the episode loop (evalbench/ARCHITECTURE.md "The episode loop").

Structural protocols: builder A's engine / robot / physics sampler, builder B's sensing / judges / lift commander and the
fakes of ``runner/fakes.py`` satisfy them without inheriting. The runner calls exactly these methods, in the order of
ARCHITECTURE.md; anything else a component offers (snapshots, rendering, traces) is an optional capability the runner
detects by attribute.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from evalbench.core.types import (Access, ClockMode, EpisodeSpec, JudgeKind, JudgeResult, LiftCommandSource,
                                  Observation, Perception, PhysicsDraw, RobotCommand)

TICK_HZ = 240.0
CONTROL_HZ = 60.0
TICKS_PER_STEP = 4
# The robot-time horizon of every non-agent method (evaluation protocol v2, the user 2026-11-30: 60 s; the success by
# 15 s is the former protocol's reading); an agent run's horizon is its think + act budget (methods/api.py).
HORIZON_S = 60.0


class PhysicsSampler(Protocol):
    """A's per-episode physics draw (training DR distributions; DR off gives the nominal draw)."""

    def draw(self, spec: EpisodeSpec) -> PhysicsDraw: ...


class Engine(Protocol):
    """A's CPU MuJoCo scene of one lane: ``reset`` places the spec's start (EpisodeSpec.object_start_pose, start_arm_q,
    start_hand_q, table_height_shift_m) under ``draw``; ``step`` advances one 240 Hz tick; ``state`` returns the
    state object the robot, the judges and the sensing read (with its contacts)."""

    def reset(self, spec: EpisodeSpec, draw: PhysicsDraw) -> None: ...

    def step(self) -> None: ...

    def state(self) -> Any: ...


class Robot(Protocol):
    """A's robot side: ``deliver`` takes the PC's command at a control boundary (the command delay / hold / miss model),
    ``control`` writes this tick's joint torques into its engine from the current state."""

    def reset(self, spec: EpisodeSpec, draw: PhysicsDraw, state: Any) -> None: ...

    def deliver(self, command: RobotCommand) -> None: ...

    def control(self, state: Any) -> None: ...


class Sensing(Protocol):
    """B's sensing tier: sees every tick (cameras keep their own clock), delivers one Observation per control step with
    only what ``access`` allows."""

    def reset(self, spec: EpisodeSpec, access: Access, state: Any) -> None: ...

    def tick(self, state: Any) -> None: ...

    def observe(self, step: int) -> Observation: ...


class Judge(Protocol):
    """B's judges (native ladder, endpoint): read truth every tick, decide at control boundaries."""

    kind: JudgeKind

    def reset(self, spec: EpisodeSpec, target, contract, state: Any) -> None: ...

    def tick(self, state: Any) -> None: ...

    def boundary(self) -> "Boundary": ...

    def result(self) -> JudgeResult: ...


class LiftCommander(Protocol):
    """The lift command every method receives (``Observation.lift_target_m``): the deployable T-hat from observable
    signals, or the native true T read from the native judge (diagnostic condition)."""

    def reset(self, spec: EpisodeSpec) -> None: ...

    def update(self, observation: Observation) -> float | None: ...


@runtime_checkable
class Snapshotting(Protocol):
    """Optional engine capability (branching experiments, MPPI nominal copies)."""

    def snapshot(self) -> Any: ...

    def restore(self, snapshot: Any) -> None: ...


class NominalModel(Protocol):
    """A method's own copy of the engine + robot (Access.nominal_model): synced from the public estimate and the shared
    controller state, rolled forward with BATCHES of candidate command sequences; never the lane's engine
    (evalbench/methods/nominal.py), built by the stack's factory with the method's model options. ``bind`` once per
    episode (the public task, the robot side's reset joints) and ``prepare`` its batch size (setup); ``observe`` /
    ``record`` every control step (the newest proprioception, the command the method sent: the shadow of the robot-side
    controller); ``sync`` before a batch
    (``sync_true`` instead for a privileged method: the lane's true state, core.types.SimulatorState, in the nominal
    physics); ``rollout`` (S, H, 7) arm targets, (S, H, 22) hand q* and tau_ff -> per-step feature arrays (S, H, ...);
    ``target_pads_object`` (5, 3), ``target_pad_rotations`` (5, 3, 3), ``pad_way`` (the judge's final-band pad
    quantities of the target) and ``command_limits()`` serve the cost and the commands; ``take_stats()`` the compute
    since its last call."""

    target_pads_object: np.ndarray
    target_pad_rotations: np.ndarray
    pad_way: Any

    def bind(self, task, start_arm_q, start_hand_q) -> None: ...

    def prepare(self, samples: int) -> None: ...

    def observe(self, observation: Observation) -> None: ...

    def record(self, command: RobotCommand) -> None: ...

    def sync(self, observation: Observation) -> None: ...

    def sync_true(self, state) -> None: ...

    def rollout(self, arm_q: np.ndarray, hand_q: np.ndarray, hand_tau_ff: np.ndarray) -> dict: ...

    def command_limits(self) -> tuple[np.ndarray, np.ndarray]: ...

    def take_stats(self) -> dict: ...


class ViewService(Protocol):
    """Rendered camera views on request (Access.camera_frames; the agents' render tool, CaP): named views and an
    optional free viewpoint (stack/views.py)."""

    def render(self, names: Sequence[str] | None = None, viewpoint: dict | None = None) -> list: ...


@dataclass
class Boundary:
    done: bool
    reason: str = ""
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Condition:
    """One evaluation condition (ARCHITECTURE.md "Conditions"). Defaults (user decisions 2026-11-29): the endpoint judge
    is the formal success, the native ladder runs as the secondary column on the same state stream; the lift command is
    the deployable T-hat (the native true T is a diagnostic switch). ``horizon_s``: the robot time an episode may run
    (the judges' time-out follows it)."""

    perception: Perception = Perception.GT
    lift_command: LiftCommandSource = LiftCommandSource.DEPLOYABLE
    clock: ClockMode = ClockMode.CAPABILITY
    primary_judge: JudgeKind = JudgeKind.ENDPOINT
    secondary_judges: tuple[JudgeKind, ...] = (JudgeKind.NATIVE,)
    physics_set: str = "A"
    domain_randomization: bool = True
    horizon_s: float = HORIZON_S

    def as_dict(self) -> dict:
        return {"perception": self.perception.value, "lift_command": self.lift_command.value,
                "clock": self.clock.value, "primary_judge": self.primary_judge.value,
                "secondary_judges": [k.value for k in self.secondary_judges], "physics_set": self.physics_set,
                "domain_randomization": self.domain_randomization, "horizon_s": self.horizon_s}


@dataclass
class Stack:
    """One lane's components. ``judges`` maps every judge kind the condition runs; ``lift`` is the condition's lift
    commander (None: the method reads no lift command); ``views`` / ``nominal`` are built per method access."""

    physics: PhysicsSampler
    engine: Engine
    robot: Robot
    sensing: Sensing
    judges: dict
    lift: LiftCommander | None = None
    contract: Any = None
    views: Callable[[], ViewService] | None = None
    nominal: Callable[..., NominalModel] | None = None      # (**model options) -> the method's own nominal model
    close: Callable[[], None] | None = None
    # The target's public grasp data for TaskInfo (squeeze_torque, hand): the same for every method.
    task_data: Callable[[EpisodeSpec], dict] | None = None


def hold_command(last: RobotCommand | None, observation: Observation | None) -> RobotCommand:
    """The command a method that has nothing new sends: its last one, else hold the measured joints."""
    if last is not None:
        return last
    return RobotCommand(arm_q_target=np.asarray(observation.arm_q, dtype=np.float64).copy(),
                        hand_q_target=np.asarray(observation.hand_q, dtype=np.float64).copy(),
                        hand_tau_ff=np.zeros(22), info={"hold": True})
