"""The checkpoint's policy as a PC process: readings in, ``RobotCommand`` out, once per control step.

``CheckpointPolicy`` holds what the deployed PC holds: the actor (LSTM memory per lane, the SAPG leader block), the PC
side of the action terms (actions.CommandSide), the lift command source (lift_command.py) and the observation builder
(observations.py). Per control step and lane batch:

    policy.reset(lanes, targets, start_joint_pos, lift_target)   # an episode start (after the reset's write)
    command = policy.act(sensed, root_pose, root_vel, native_target=..., prelift=...)

``act`` builds the actor groups from the tier's reading (sensing/tiers.Sensed) and the PC state, runs the actor's
deterministic D2 mean (``[mean latents, load estimates]``, its memory advanced), maps the env actions through the PC side
and returns the held commands. ``native_target`` is the native judge machine's T, read only under
LiftCommandSource.NATIVE_TRUE_T; with DEPLOYABLE the episode's T = base + H (lift_command.DeployableLift).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from evalbench.core.types import LiftCommandSource

from .actions import CommandSide
from .checkpoint import attach_token_table, build_actor, read_contract
from .lift_command import DeployableLift
from .observations import ActorObservations, Reading, TaskInputs

# The actor groups' widths (the term classes' feature dims; hand_object_geometry the raw snapshot).
GROUP_WIDTHS = {"policy": 195, "feedforward_command": 22, "lift_command": 1, "object_shape": 30,
                "hand_object_geometry": 275, "hand_split": 110, "policy_block": 1}


@dataclass
class PolicyStep:
    """One control step's outputs: the commands (arm_q_target (N, 7), hand_q_target (N, 22), hand_tau_ff (N, 22)), the
    actor's observation groups, its raw D2 output and env actions, and the lift target it read."""

    arm_q_target: torch.Tensor
    hand_q_target: torch.Tensor
    hand_tau_ff: torch.Tensor
    observations: object
    raw_action: torch.Tensor
    action: torch.Tensor
    lift_target: torch.Tensor


class CheckpointPolicy:
    def __init__(self, checkpoint, env_cfg, layout, catalog, num_lanes: int, *,
                 lift_source: LiftCommandSource = LiftCommandSource.DEPLOYABLE, device="cpu", encodings=None,
                 block: int | None = None) -> None:
        """``catalog`` the configured object catalog (the actor's object slots), ``encodings`` the files of its encoding
        rows (observations.EncodingFiles; policy/backend.py's bind), ``block`` the evaluated SAPG block (its
        ``policy_block`` input; None = the leader, the user 12-03: the best follower may be evaluated instead)."""
        self.contract, loaded = read_contract(checkpoint)
        self.device = torch.device(device)
        if self.device.type == "cuda":
            # The training's and the IsaacLab playback's numerics (scripts/functional_grasping/train.py sets neither
            # flag: PyTorch's defaults): the LSTM in cuDNN with TF32, fp32 matmuls. With these the actor's outputs are
            # IsaacLab's bit for bit (gates/obs_compare.py); fp32 cuDNN or the CPU differ by TF32's rounding (3e-4 at
            # the first step), which the recurrence grows over an episode.
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False
        self.lift_source = LiftCommandSource(lift_source)
        self.num_lanes = int(num_lanes)
        self.observations = ActorObservations(env_cfg, layout, num_lanes, catalog,
                                              block=self.contract.leader_block if block is None else int(block),
                                              device=device, encodings=encodings)
        self.actor = build_actor(self.contract, loaded, env_cfg, GROUP_WIDTHS, device=device)
        attach_token_table(self.actor, self.observations.tokens)
        self.commands = CommandSide(env_cfg, layout, num_lanes, device)
        self.deployable = DeployableLift(num_lanes, device)
        n = self.num_lanes
        f = lambda *shape: torch.zeros(*shape, device=self.device)  # noqa: E731
        self.palm_position, self.palm_quaternion, self.hand_q = f(n, 3), f(n, 4), f(n, 22)
        self.object_index = torch.zeros(n, dtype=torch.long, device=self.device)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.actor.ensure_memory(n)

    def reset(self, lanes, targets, object_index, start_joint_pos: torch.Tensor, lift_target_m: torch.Tensor) -> None:
        """New episodes on ``lanes``: ``targets`` the TargetSet targets (palm pose in the object frame, grasp hand),
        ``object_index`` their objects' configured catalog slots, the start joints (canonical), T = base + H [m]
        (lift_command.lift_target)."""
        ids = torch.as_tensor(lanes, dtype=torch.long, device=self.device)
        f = lambda values: torch.tensor(values, dtype=torch.float32, device=self.device)  # noqa: E731
        self.palm_position[ids] = f([t.palm_position_object_m for t in targets])
        q = f([t.palm_quaternion_object_xyzw for t in targets])
        self.palm_quaternion[ids] = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        self.hand_q[ids] = f([t.hand_q_rad for t in targets])
        self.object_index[ids] = torch.as_tensor(object_index, dtype=torch.long, device=self.device)
        self.steps[ids] = 0
        self.commands.reset(ids, start_joint_pos)
        self.deployable.reset(ids, lift_target_m)
        done = torch.zeros(self.num_lanes, dtype=torch.bool, device=self.device)
        done[ids] = True
        self.actor.reset(done)

    def task_inputs(self, lift_target, root_pose, root_vel) -> TaskInputs:
        return TaskInputs(self.palm_position, self.palm_quaternion, self.hand_q, self.object_index, lift_target,
                          self.steps > 0, root_pose.to(self.device), root_vel.to(self.device))

    @torch.inference_mode()
    def act(self, sensed, root_pose, root_vel, *, native_target: torch.Tensor | None = None) -> PolicyStep:
        reading = Reading(sensed.joint_pos.to(self.device), sensed.joint_vel.to(self.device),
                          sensed.palm_pose.to(self.device), sensed.palm_vel.to(self.device),
                          sensed.object_pose.to(self.device), sensed.object_age.to(self.device))
        task = self.task_inputs(None, root_pose, root_vel)
        if self.lift_source is LiftCommandSource.NATIVE_TRUE_T:
            if native_target is None:
                raise ValueError("The native lift command reads the native judge machine's T.")
            target = native_target.to(self.device)
        else:
            target = self.deployable.update()
        task.lift_target = target
        obs = self.observations.build(reading, task, self.commands)
        raw = self.actor(obs)
        action = self.actor.env_actions(raw, obs)
        self.commands.step(action, reading.joint_pos)
        self.steps += 1
        arm, hand, ff = self.commands.command()
        return PolicyStep(arm, hand, ff, obs, raw, action, target.clone())


__all__ = ["CheckpointPolicy", "GROUP_WIDTHS", "PolicyStep"]
