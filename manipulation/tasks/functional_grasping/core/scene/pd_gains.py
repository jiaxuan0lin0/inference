from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from manipulation.robots.fr3_sharpa_geometry import FR3_JOINT_NAMES
from manipulation.sharpa_hand import SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.control.joint_index import drive_actuator

from . import physics_draws

"""PD gain randomization of the FR3-mounted hand's plant: one factor per environment and joint, drawn at startup.

* the FR3 arm's joint PD (PhysX's implicit joint drive, robots/fr3_sharpa_cfg.py): its stiffness and damping, each
  x U[0.8, 1.2] of the nominal gains, independent draws, written into the PhysX drive (and the actuator group's and the
  articulation data's copies);
* the hand's explicit IdealPD actuator: Kp and Kd, each x U[0.8, 1.2] of its nominal gains, independent draws.

Drawn once per environment when the simulation starts and kept for the whole run (user 11-20): no reset-time code, and
every gain record is a device tensor (``scales``: name -> (N, joints), one tensor per quantity; ``apply`` writes the
device-side gains of any rows from them, no host access). The drive gains are PhysX model properties it takes on the
host: written at startup and by playback (Isaac Lab's ``write_joint_stiffness_to_sim_index`` /
``write_joint_damping_to_sim_index``), and by a continuation-pool restore, which installs the stored episode's factors
in the restoring environment (core/scene/physics_draws.py: ``restore_device`` of its rows, then the PhysX write from
the host copies within the restore's one host transfer) and keeps them for its later episodes. Only the plant changes:
every controller-side quantity keeps the nominal gains, as the real controllers do - the hand's feed-forward increment
Kp s, the over-limit / bias / fight meters, the split head's state (captured by the action and task-state terms before
the startup events run) and the arm's windup bound (the drive's nominal stiffness). Neither the actor nor the critic
reads the factors. Playback restores the nominal gains (``restore_nominal``); renders and checks run without the event.
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# User 11-20: arm K / D and hand Kp / Kd, each x U[0.8, 1.2]. The arm's range is Dex-X's (Table 8, the same FR3 +
# Sharpa platform); the hand's +-20 % follows WM-Craftnet and TeleDexter (Table 9) - Dex-X draws the hand's Kp / Kd
# from x[0.5, 2.0].
TRAINING_GAIN_SCALE_RANGE = (0.8, 1.2)
GAINS = ("arm_stiffness", "arm_damping", "hand_stiffness", "hand_damping")
ARM_GAINS = GAINS[:2]


def _hand_group(robot, device):
    groups = [actuator for actuator in robot.actuators.values() if set(SHARPA_JOINT_NAMES) <= set(actuator.joint_names)]
    if len(groups) != 1 or groups[0].is_implicit_model:
        raise ValueError("The gain randomization needs one explicit hand actuator group.")
    columns = torch.tensor([list(groups[0].joint_names).index(name) for name in SHARPA_JOINT_NAMES], device=device)
    return groups[0], columns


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
        self._targets = None
        self._host = None
        env._pd_gain_randomization = self
        # A continuation-pool restore carries the episode's factors (core/scene/physics_draws.py).
        self.draw_key = "pd_gains"
        self.draw_fields = self.scales
        physics_draws.register(env, self)

    def _bind(self) -> None:
        """At the startup draw (the robot's actuators exist): name -> (the gain tensor the plant reads, (N, group
        joints), and the columns of the canonical joint order); the arm joints' articulation ids (device and host)."""
        robot, device = self._env.scene["robot"], self._env.device
        arm, arm_columns = drive_actuator(robot, FR3_JOINT_NAMES)
        hand, hand_columns = _hand_group(robot, device)
        arm_columns = torch.tensor(arm_columns, device=device)
        self._robot = robot
        self._targets = {"arm_stiffness": (arm.stiffness, arm_columns), "arm_damping": (arm.damping, arm_columns),
                         "hand_stiffness": (hand.stiffness, hand_columns), "hand_damping": (hand.damping, hand_columns)}
        arm_ids = robot.find_joints(list(FR3_JOINT_NAMES), preserve_order=True)[0]
        self._arm_ids = (torch.tensor(arm_ids, device=device), torch.tensor(arm_ids))

    def _gains(self, name: str, env_ids: torch.Tensor | None) -> torch.Tensor:
        rows = slice(None) if env_ids is None else env_ids
        return self.nominal[name][rows] * self.scales[name][rows]

    def apply(self, env_ids: torch.Tensor | None = None) -> None:
        """Write the gains nominal x scale of the environments ``env_ids`` (all: None) into the device-side gains: the
        arm drive's actuator group and articulation data copies, the explicit hand actuator's Kp / Kd (device tensors
        only; the PhysX drive is ``write_arm_drive`` / ``restore_host``)."""
        for name, (tensor, columns) in self._targets.items():
            gains = self._gains(name, env_ids)
            if env_ids is None:
                tensor[:, columns] = gains
            else:
                tensor[env_ids[:, None], columns[None, :]] = gains
        data = self._robot.data
        joints = self._arm_ids[0]
        for name, copy in zip(ARM_GAINS, (data.joint_stiffness.torch, data.joint_damping.torch)):
            if env_ids is None:
                copy[:, joints] = self._gains(name, None)
            else:
                copy[env_ids[:, None], joints[None, :]] = self._gains(name, env_ids)

    def write_arm_drive(self) -> None:
        """Every environment's arm gains into the PhysX drive (Isaac Lab's writers: a host-side model write), and the
        host copies of PhysX's drive gains (N, joints) a restore writes from."""
        import warp as wp

        robot, joints = self._robot, self._arm_ids[1].tolist()
        robot.write_joint_stiffness_to_sim_index(stiffness=self._gains("arm_stiffness", None).contiguous(),
                                                 joint_ids=joints)
        robot.write_joint_damping_to_sim_index(damping=self._gains("arm_damping", None).contiguous(), joint_ids=joints)
        self._host = (wp.to_torch(robot.root_view.get_dof_stiffnesses()).clone(),
                      wp.to_torch(robot.root_view.get_dof_dampings()).clone())

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, scale_range) -> None:
        self._bind()
        self.nominal ={name: tensor[:, columns].clone() for name, (tensor, columns) in self._targets.items()}
        low, high = self.range
        for name in GAINS:
            self.scales[name].copy_(low + (high - low) * torch.rand_like(self.nominal[name]))
        self.apply()
        self.write_arm_drive()
        self.drawn = True

    def restore_device(self, ids: torch.Tensor) -> torch.Tensor:
        """The restored environments' gains from their factors (the records are set) into the device-side gains; the
        (len(ids), 14) arm stiffness and damping for the PhysX write."""
        self.apply(ids)
        return torch.cat([self._gains(name, ids) for name in ARM_GAINS], -1)

    def restore_host(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        """The restored environments' arm gains into the PhysX drive (host ids and values)."""
        import warp as wp

        rows, joints = ids[:, None], self._arm_ids[1][None, :]
        width = joints.shape[1]
        stiffness, damping = self._host
        stiffness[rows, joints] = values[:, :width]
        damping[rows, joints] = values[:, width:]
        indices = wp.from_torch(ids.to(torch.int32), dtype=wp.int32)
        view = self._robot.root_view
        view.set_dof_stiffnesses(wp.from_torch(stiffness, dtype=wp.float32), indices=indices)
        view.set_dof_dampings(wp.from_torch(damping, dtype=wp.float32), indices=indices)

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Back to the nominal gains in every environment (playback)."""
        if self.nominal is None:
            return
        for name in GAINS:
            self.scales[name].fill_(1.0)
        self.apply()
        self.write_arm_drive()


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
            "arm": "physx_implicit_drive_stiffness_and_damping", "hand": "explicit_ideal_pd_kp_and_kd",
            "controller_side": "nominal", "critic_context": None, "playback": "nominal"}


def restore_nominal_pd_gains(env: ManagerBasedEnv) -> None:
    """Playback: the nominal gains, whatever the training run drew."""
    term = getattr(env, "_pd_gain_randomization", None)
    if term is not None:
        term.restore_nominal(env)


__all__ = ["GAINS", "PDGainRandomization", "TRAINING_GAIN_SCALE_RANGE", "pd_gain_contract", "pd_gain_event",
           "restore_nominal_pd_gains"]
