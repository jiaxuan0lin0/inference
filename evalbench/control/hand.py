"""The Sharpa hand's actuator per physics tick, as the IsaacLab actuator applies it: an explicit ``IdealPDActuator``
over the Sharpa joints, computed by IsaacLab's own ``IdealPDActuator.compute`` (isaaclab/actuators/actuator_pd.py):

    tau = clip(Kp (q* - q) + Kd (0 - qd) + tau_ff, -E, E)

on the delivered (q*, tau_ff) (evalbench/control/delivery.py; the target velocity is always zero) and the simulated
joints of the tick, float32. Per lane the episode's hand mode (evalbench.assets.hand_modes; the method declares it,
methods/api.Method.hand_mode): ``mit`` - the training's MIT hand (manipulation/robots/fr3_sharpa_cfg.py: the official
MIT USD's Kp / Kd and effort limits, the export's resolved ``robot.actuators['sharpa_hand']``) - or ``angle`` - the
official angle-mode hand, position only like the real hand's angle mode: the angle-mode USD's Kp / Kd and effort
limits (the clip E) and no feed-forward (a delivered tau_ff is ignored), its joints the USD's armature and friction
(the engine: evalbench/engine/engine.py). The plant's gains are the mode's nominal x the episode's draw
(core/scene/pd_gains.py); the controller side (the PC's feed-forward increment) is not here.
"""
from __future__ import annotations

import numpy as np
import torch


class HandController:
    def __init__(self, actuators: dict, lanes: int, hand_mode=None):
        """``actuators``: the export's actuator groups (its ``sharpa_hand`` IdealPD group: the training's MIT hand);
        ``hand_mode``: mode -> its values (SceneAssets.hand_mode: stiffness, damping, effort limit), read when a lane
        first takes another mode than mit (None: the MIT hand only)."""
        from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
        from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

        groups = [g for g in actuators.values() if set(SHARPA_JOINT_NAMES) <= set(g["joint_names"])]
        if len(groups) != 1 or groups[0]["cls"] != "IdealPDActuator":
            raise ValueError("The hand needs one exported IdealPDActuator group over the Sharpa joints.")
        group = groups[0]
        order = [list(group["joint_names"]).index(name) for name in SHARPA_JOINT_NAMES]
        as_row = lambda key: torch.as_tensor(np.asarray(group[key], np.float32).reshape(-1)[order])  # noqa: E731
        # The export's (MIT) nominal gains (other components read them: methods/nominal_warp.py).
        self.nominal_stiffness, self.nominal_damping = as_row("stiffness"), as_row("damping")
        self.effort_limit = as_row("effort_limit")
        self.nominal = {"mit": (self.nominal_stiffness, self.nominal_damping, self.effort_limit)}
        self.hand_mode = hand_mode
        cfg = IdealPDActuatorCfg(joint_names_expr=list(SHARPA_JOINT_NAMES), stiffness=None, damping=None)
        self.actuator = IdealPDActuator(
            cfg, list(SHARPA_JOINT_NAMES), slice(None), lanes, "cpu",
            stiffness=self.nominal_stiffness.expand(lanes, -1).clone(),
            damping=self.nominal_damping.expand(lanes, -1).clone(),
            effort_limit=self.effort_limit.expand(lanes, -1).clone())
        self.n = lanes
        self.zero_velocity = torch.zeros(lanes, len(SHARPA_JOINT_NAMES))
        # Per lane: 1 where the hand takes a feed-forward (mit), 0 where it does not (angle).
        self.feedforward_gate = np.ones((lanes, 1), np.float32)
        self.mode = ["mit"] * lanes

    def reset(self, lane: int, stiffness_scale: np.ndarray, damping_scale: np.ndarray, hand_mode: str = "mit") -> None:
        """The episode's plant on ``lane``: the ``hand_mode``'s nominal gains x the draw's scales and its effort
        limits; angle: no feed-forward."""
        if hand_mode not in self.nominal:
            values = self.hand_mode(hand_mode)
            self.nominal[hand_mode] = tuple(torch.as_tensor(np.asarray(values[k], np.float32))
                                            for k in ("stiffness", "damping", "effort_limit"))
        stiffness, damping, effort_limit = self.nominal[hand_mode]
        self.actuator.stiffness[lane] = stiffness * torch.as_tensor(np.asarray(stiffness_scale, np.float32))
        self.actuator.damping[lane] = damping * torch.as_tensor(np.asarray(damping_scale, np.float32))
        self.actuator.effort_limit[lane] = effort_limit
        self.feedforward_gate[lane] = 1.0 if hand_mode == "mit" else 0.0
        self.mode[lane] = hand_mode

    def tick(self, target: np.ndarray, feedforward: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        """(N, 22) joint torques [N m] (float64) for the delivered command and the tick's joints."""
        from isaaclab.utils.types import ArticulationActions

        t = lambda x: torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32))  # noqa: E731
        action = ArticulationActions(joint_positions=t(target), joint_velocities=self.zero_velocity.clone(),
                                     joint_efforts=t(np.asarray(feedforward, np.float32) * self.feedforward_gate))
        out = self.actuator.compute(action, joint_pos=t(joint_pos), joint_vel=t(joint_vel))
        return out.joint_efforts.numpy().astype(np.float64)


__all__ = ["HandController"]
