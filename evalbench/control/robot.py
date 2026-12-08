"""The robot side of every method: the PC -> robot command path, the FR3 controller and the Sharpa MIT actuator, per
physics tick, on the MuJoCo state.

API (runner, builder C; policy adapters produce ``RobotCommand``, builder B)::

    robot = RobotSide(assets, lanes)
    robot.reset(lane, spec, physics_draw, command_draws)   # after engine.reset(lane, spec, physics_draw)
    robot.deliver(lanes, commands)                         # once per control step: RobotCommand per lane
    for tick in range(4):
        robot.control(engine)                              # this tick's torques and arm drive targets -> engine
        engine.step()

``RobotCommand``: ``arm_q_target`` (7,) the PC's held joint target (after the PC side: command filter, rate /
acceleration limits, windup bound, joint-limit margin - core/control/arm_actions.py process_actions); ``hand_q_target``
(22,) and ``hand_tau_ff`` (22,) the hand's held q* and feed-forward (after the hand's command range and effort bound).

Per tick (training order: the arm term, the hand term, then the task state's contact sample and the sensor record):
the command path delivers (delivery.py), the arm controller ramps on the delivered target and writes the arm drive's
position / velocity targets (the engine's implicit joint PD, its gains the episode's plant: randomization.apply_physics)
and the joint effort target (PhysX-style gravity compensation), the hand's IdealPD on the delivered (q*, tau_ff); the
torques and the drive targets go to the engine. ``last`` keeps the tick's inputs and outputs (gates, traces).
"""
from __future__ import annotations

import numpy as np

from evalbench.control.arm import ArmController
from evalbench.control.delivery import CommandDelivery, CommandDraws
from evalbench.control.hand import HandController

ARM = slice(0, 7)
HAND = slice(7, 29)


class RobotSide:
    def __init__(self, assets, lanes: int):
        self.assets = assets
        self.n = lanes
        self.delivery = CommandDelivery(lanes)
        self.arm = ArmController(assets.arm_action, lanes)
        self.hand = HandController(assets.actuators, lanes, assets.hand_mode)
        self.decimation = int(assets.decimation)
        self.tick_in_step = np.zeros(lanes, np.int64)
        self.last: dict = {}

    def reset(self, lane: int, spec, physics_draw, command_draws: CommandDraws, hand_mode: str = "mit") -> None:
        """The episode on ``lane``: the command path, the arm controller and the hand in ``hand_mode`` (control/hand.py;
        the method declares it: methods/api.Method.hand_mode; default the training's MIT hand). The arm drive's plant
        gains are the engine's (its reset applied the draw)."""
        arm_q = np.asarray(spec.start_arm_q, np.float64)
        hand_q = np.asarray(spec.start_hand_q, np.float64)
        self.delivery.reset(lane, hand_q, arm_q, command_draws)
        hand_gain = np.asarray(physics_draw.hand_gain_scale, np.float64).reshape(2, 22)
        self.arm.reset(lane, arm_q)
        self.hand.reset(lane, hand_gain[0], hand_gain[1], hand_mode)
        self.tick_in_step[lane] = 0

    def deliver(self, lanes, commands) -> None:
        lanes = np.atleast_1d(lanes)
        arm = np.stack([np.asarray(c.arm_q_target, np.float64) for c in commands])
        hand = np.stack([np.asarray(c.hand_q_target, np.float64) for c in commands])
        ff = np.stack([np.asarray(c.hand_tau_ff, np.float64) for c in commands])
        self.delivery.begin_step(lanes, arm, hand, ff)
        self.tick_in_step[lanes] = 0

    def control(self, engine) -> np.ndarray:
        """This tick's torques of every lane (L, 29) canonical (the arm's: the joint effort target) and the arm drive's
        targets, written to ``engine``."""
        self.tick_in_step += 1
        first = self.tick_in_step == 1
        if len(set(first.tolist())) > 1:
            raise RuntimeError("Lanes must share the control-step phase (deliver every lane together).")
        q, qd = engine.q, engine.qd
        received, arrived, hand_target, hand_ff = self.delivery.deliver(bool(first[0]))
        gravity = engine.gravity_compensation()
        position, velocity, effort = self.arm.tick(received, arrived, gravity)
        hand = self.hand.tick(hand_target, hand_ff, q[:, HAND], qd[:, HAND])
        torques = np.concatenate((effort, hand), axis=-1)
        engine.set_torques(torques)
        engine.set_drive_targets(position, velocity)
        self.last = dict(received=received, arrived=arrived, hand_target=hand_target, hand_feedforward=hand_ff,
                         gravity=gravity, arm_position_target=position, arm_velocity_target=velocity,
                         arm_effort=effort, hand_effort=hand)
        return torques


__all__ = ["RobotSide"]
