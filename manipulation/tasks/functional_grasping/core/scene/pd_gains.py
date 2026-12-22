from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from manipulation.robots.fr3_sharpa_geometry import FR3_JOINT_NAMES
from manipulation.sharpa_hand import SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.control.joint_index import drive_actuator, explicit_hand_group

from . import physics_draws

"""PD gain randomization of the FR3-mounted hand's plant: one factor per environment and joint, drawn at startup.

* the FR3 arm's joint PD (Isaac Lab's implicit actuator: on Newton a MuJoCo position actuator inside the solver,
  robots/fr3_sharpa_cfg.py): its stiffness and damping, each x U[0.8, 1.2] of the nominal gains, independent draws,
  written into Newton's ``joint_target_ke`` / ``joint_target_kd`` (Isaac Lab's device-side writers, flag
  ``JOINT_DOF_FORCE_PROPERTIES``: MuJoCo Warp's actuator gains follow before the next physics step) and the actuator
  group's copies;
* the hand's explicit MIT PD (executed by Newton's actuators, core/control/joint_index.NewtonPDGroup): Kp and Kd, each
  x U[0.8, 1.2] of its nominal gains, independent draws, written into the actuators' storage in place.

Drawn once per environment when the simulation starts and kept for the whole run (user 11-20): no reset-time code.
``scales`` (name -> (N, joints), one tensor per quantity) holds the draws; ``write`` puts the gains of any rows into the
simulator, device work only (a continuation-pool restore installs the stored episode's factors in the restoring
environment, core/scene/physics_draws.py). Only the plant changes: every controller-side quantity keeps the nominal
gains, as the real controllers do - the hand's feed-forward increment Kp s, the over-limit / bias / fight meters, the
split head's state (captured by the action and task-state terms before the startup events run) and the arm's windup
bound (the drive's nominal stiffness). Neither the actor nor the critic reads the factors. Playback restores the
nominal gains (``restore_nominal``); renders and checks run without the event.
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# User 11-20: arm K / D and hand Kp / Kd, each x U[0.8, 1.2]. The arm's range is Dex-X's (Table 8, the same FR3 +
# Sharpa platform); the hand's +-20 % follows WM-Craftnet and TeleDexter (Table 9) - Dex-X draws the hand's Kp / Kd
# from x[0.5, 2.0].
TRAINING_GAIN_SCALE_RANGE = (0.8, 1.2)
GAINS = ("arm_stiffness", "arm_damping", "hand_stiffness", "hand_damping")
ARM_GAINS = GAINS[:2]


class PDGainRandomization(ManagerTermBase):
    """Startup event: the per-environment gain factors (``scales``: name -> (N, joints), ones without the event) and
    the arm drive / hand actuator gains they set."""

    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        low, high = (float(v) for v in cfg.params["scale_range"])
        if not 0.0 < low <= high:
            raise ValueError(f"The gain scale range needs 0 < low <= high; got {(low, high)}.")
        self.range = (low, high)
        self.scales = {name: torch.ones(env.num_envs, len(FR3_JOINT_NAMES if name.startswith("arm") else
                                                           SHARPA_JOINT_NAMES), device=env.device) for name in GAINS}
        self.nominal = None
        self.drawn = False
        env._pd_gain_randomization = self
        # A continuation-pool restore carries the episode's factors (core/scene/physics_draws.py).
        self.draw_key = "pd_gains"
        self.draw_fields = self.scales
        physics_draws.register(env, self)

    def _bind(self) -> None:
        """At the startup draw (the robot's actuators exist): the arm's implicit group and the hand's Newton PD group
        with the columns of the canonical joint orders in their groups; the arm joints' articulation ids (device,
        built once)."""
        robot, device = self._env.scene["robot"], self._env.device
        self._robot = robot
        self._arm, arm_columns = drive_actuator(robot, FR3_JOINT_NAMES)
        self._arm_columns = torch.tensor(arm_columns, device=device)
        self._hand, self._hand_columns = explicit_hand_group(robot, SHARPA_JOINT_NAMES, device, "The gain randomization")
        self._arm_ids = torch.tensor(robot.find_joints(list(FR3_JOINT_NAMES), preserve_order=True)[0],
                                     dtype=torch.int32, device=device)

    def _gains(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        return self.nominal[name][ids] * self.scales[name][ids]

    def write(self, ids: torch.Tensor) -> None:
        """The gains nominal x scale of the environments ``ids`` (device) into the simulator: the arm's Newton joint
        drive (the implicit group's gains read the articulation's buffers), the hand's Newton actuators."""
        robot, env_ids = self._robot, ids.to(torch.int32)
        robot.write_joint_stiffness_to_sim_index(stiffness=self._gains("arm_stiffness", ids), joint_ids=self._arm_ids,
                                                 env_ids=env_ids)
        robot.write_joint_damping_to_sim_index(damping=self._gains("arm_damping", ids), joint_ids=self._arm_ids,
                                               env_ids=env_ids)
        # The hand group's gains in its own joint order (its columns of the canonical order replaced).
        hand, columns = self._hand, self._hand_columns
        kp, kd = hand.stiffness[ids], hand.damping[ids]
        kp[:, columns] = self._gains("hand_stiffness", ids)
        kd[:, columns] = self._gains("hand_damping", ids)
        hand.write_gains(kp, kd, env_ids=ids)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, scale_range) -> None:
        self._bind()
        arm, hand = self._arm, self._hand
        self.nominal = {"arm_stiffness": arm.stiffness[:, self._arm_columns].clone(),
                        "arm_damping": arm.damping[:, self._arm_columns].clone(),
                        "hand_stiffness": hand.stiffness[:, self._hand_columns].clone(),
                        "hand_damping": hand.damping[:, self._hand_columns].clone()}
        low, high = self.range
        for name in GAINS:
            self.scales[name].copy_(low + (high - low) * torch.rand_like(self.nominal[name]))
        self.write(torch.arange(env.num_envs, device=env.device))
        self.drawn = True

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Back to the nominal gains in every environment (playback)."""
        if self.nominal is None:
            return
        for name in GAINS:
            self.scales[name].fill_(1.0)
        self.write(torch.arange(env.num_envs, device=env.device))


def pd_gain_event(scale_range=TRAINING_GAIN_SCALE_RANGE):
    from isaaclab.managers import EventTermCfg

    return EventTermCfg(func=PDGainRandomization, mode="startup",
                        params={"scale_range": tuple(float(v) for v in scale_range)})


def pd_gain_contract(env_cfg) -> dict | None:
    event = getattr(getattr(env_cfg, "events", None), "pd_gains", None)
    if event is None:
        return None
    return {"gains": list(GAINS), "scale_range": [float(v) for v in event.params["scale_range"]],
            "distribution": "uniform_independent_per_joint", "schedule": "per_env_startup",
            "continuation_restore": "the_stored_episodes_factors_for_the_restored_episode_then_the_environments_own",
            "arm": "newton_mujoco_position_actuator_stiffness_and_damping",
            "hand": "newton_explicit_pd_actuator_kp_and_kd",
            "controller_side": "nominal", "critic_context": None, "playback": "nominal"}


def restore_nominal_pd_gains(env: ManagerBasedEnv) -> None:
    """Playback: the nominal gains, whatever the training run drew."""
    term = getattr(env, "_pd_gain_randomization", None)
    if term is not None:
        term.restore_nominal(env)


__all__ = ["GAINS", "PDGainRandomization", "TRAINING_GAIN_SCALE_RANGE", "pd_gain_contract", "pd_gain_event",
           "restore_nominal_pd_gains"]
