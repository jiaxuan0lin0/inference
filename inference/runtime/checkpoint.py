"""A trained checkpoint as the policy core reads it: its recorded robot and control constants and its actor's weights.

Everything the policy needs of the robot is in the checkpoint's contract (control step, joint limits, command steps and
speeds, windup and acceleration bounds, the arm's joint frames, the hand mount, sensor delays, goal-error smoothing);
the hand's chains and joint velocity limits are its deployment URDF's (robot.py). The contract also records the actor's
structure; :func:`check_structure` refuses a checkpoint whose structure is not the core's.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .api import HubCheckpoint
from .robot import (
    ARM_CHILD_INVERSE,
    FLANGE_POSITION_M,
    HAND_JOINT_NAMES,
    hand_velocity_limits,
    keypoint_chains,
    quaternion_from_matrix,
)

ACTOR_GROUPS = ("policy", "feedforward_command", "lift_command", "object_shape", "hand_object_geometry", "hand_split",
                "policy_block")
NORMALIZER_EPSILON = 1e-2


def resolve_checkpoint(checkpoint: str | Path | HubCheckpoint) -> Path:
    """The local file of ``checkpoint``: a hub reference downloaded (``huggingface_hub.hf_hub_download``), else the path
    itself."""
    if isinstance(checkpoint, HubCheckpoint):
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(checkpoint.repo_id, checkpoint.filename, revision=checkpoint.revision))
    return Path(checkpoint)


def read_checkpoint(checkpoint: str | Path | HubCheckpoint) -> tuple[dict, dict]:
    """(the actor's weights as float32 numpy arrays, the contract). Reads tensors and plain values only."""
    loaded = torch.load(resolve_checkpoint(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    weights = {name: value.float().numpy() for name, value in loaded["actor_state_dict"].items()}
    return weights, loaded["infos"]["functional_grasping"]["contract"]


def check_structure(contract: dict) -> None:
    """The checkpoint's actor and command law are the ones the core implements."""
    shared, actor = contract["shared"], contract["shared"]["model_inputs"]["actor"]
    recurrent = actor["recurrent"]
    found = {
        "actor groups": tuple(actor["groups"]), "LSTM output normalization": recurrent["output_norm"],
        "action head": recurrent["mlp_head"]["kind"], "command filter": shared.get("command_filter"),
        "sampled latents": contract["training"]["split_head"]["actor"]["sampled_latents"],
        "force heads": contract["training"]["split_head"]["actor"]["force_heads"]}
    ours = {"actor groups": ACTOR_GROUPS, "LSTM output normalization": None, "action head": "plain",
            "command filter": None, "sampled latents": 29, "force heads": None}
    differing = {name: value for name, value in found.items() if value != ours[name]}
    if differing:
        raise ValueError(f"This runtime does not implement the checkpoint's {differing}.")


@dataclass(frozen=True)
class CheckpointConstants:
    """The contract's records the runtime uses, float64, in the FR3 / Sharpa joint orders."""

    physics_dt_s: float
    step_dt_s: float
    hand_soft_limits: np.ndarray            # (22, 2) the command range
    hand_hard_limits: np.ndarray            # (22, 2) the mechanical stops
    hand_feedforward_increment: np.ndarray  # (22,) [N m]
    hand_feedforward_bound: np.ndarray      # (22,) [N m]
    hand_position_increment: np.ndarray     # (22,) [rad]
    arm_joint_limits: np.ndarray            # (7, 2)
    arm_velocity_limits: np.ndarray         # (7,)
    arm_drive_stiffness: np.ndarray         # (7,) [N m/rad]
    arm_max_joint_speed: np.ndarray         # (7,)
    arm_max_joint_acceleration: float
    arm_joint_limit_margin: float
    arm_windup_torque: np.ndarray           # (7,)
    arm_delay_ticks: int                    # largest arm command delay + largest proprioception delay [physics ticks]
    arm_parent_position: np.ndarray         # (7, 3) each joint's frame in its parent link
    arm_parent_rotation: np.ndarray         # (7, 4) xyzw
    mount_position: np.ndarray              # (3,) the palm in the flange's frame
    mount_rotation: np.ndarray              # (4,) xyzw
    goal_smoothing: tuple[float, float]     # position [m], rotation [rad]
    target_position_input_scale_m: float
    sapg_blocks: int
    sapg_leader: int

    @classmethod
    def from_contract(cls, contract: dict) -> CheckpointConstants:
        shared = contract["shared"]
        control, sensors = shared["control"], shared["sensor_model"]
        stops, scales = shared["hand_actuation"]["stops"], shared["hand_actuation"]["feedforward_scales"]
        robot, drive = shared["base_actuation"]["robot"], shared["base_actuation"]["drive"]
        command = shared["base_actuation"]["command"]
        goal_error = shared["model_inputs"]["encodings"]["goal_error"]
        array = lambda value: np.asarray(value, dtype=np.float64)  # noqa: E731

        def hand_rows(names, values):
            row = dict(zip(names, values))
            return array([row[name] for name in HAND_JOINT_NAMES])

        return cls(
            physics_dt_s=float(control["physics_dt_s"]),
            step_dt_s=float(control["physics_dt_s"]) * int(control["decimation"]),
            hand_soft_limits=hand_rows(stops["joint_names"], stops["soft_limits_rad"]),
            hand_hard_limits=hand_rows(stops["joint_names"], stops["hard_limits_rad"]),
            hand_feedforward_increment=hand_rows(scales["joints"], scales["increment_nm"]),
            hand_feedforward_bound=hand_rows(scales["joints"], scales["effort_nm"]),
            hand_position_increment=hand_rows(scales["joints"], scales["position_increment_rad"]),
            arm_joint_limits=array(robot["joint_limits_rad"]),
            arm_velocity_limits=array(drive["configured_velocity_limit_rad_s_not_enforced"]),
            arm_drive_stiffness=array(drive["stiffness_nm_rad"]),
            arm_max_joint_speed=array(command["max_joint_speed_rad_s"]),
            arm_max_joint_acceleration=float(command["max_joint_acceleration_rad_s2"]),
            arm_joint_limit_margin=float(command["joint_limit_margin_rad"]),
            arm_windup_torque=array(command["windup_torque_nm"]),
            arm_delay_ticks=int(sensors["arm_action_delay_ticks"][1]) + int(sensors["proprioception_delay_ticks"][1]),
            arm_parent_position=array(robot["joint_parent_position_m"]),
            arm_parent_rotation=np.roll(array(robot["joint_parent_rot_wxyz"]), -1, axis=1),
            mount_position=array(robot["mount"]["translation_m"]),
            mount_rotation=quaternion_from_matrix(robot["mount"]["rotation"]),
            goal_smoothing=(float(goal_error["position_smoothing_m"]), float(goal_error["rotation_smoothing_rad"])),
            target_position_input_scale_m=float(shared["objects"]["target_position_input_scale_m"]),
            sapg_blocks=int(contract["training"]["sapg"]["blocks"]),
            sapg_leader=int(contract["training"]["sapg"]["leader"]))

    def arrays(self) -> dict[str, np.ndarray]:
        """The core's robot and command arrays (inference/core/core.h)."""
        windup = self.arm_windup_torque / self.arm_drive_stiffness + self.arm_max_joint_speed * (
            self.arm_delay_ticks * self.physics_dt_s)
        return {"arm_parent_position": self.arm_parent_position, "arm_parent_rotation": self.arm_parent_rotation,
                "arm_child_inverse": ARM_CHILD_INVERSE, "flange_position": FLANGE_POSITION_M,
                "mount_position": self.mount_position, "mount_rotation": self.mount_rotation,
                "arm_limits": self.arm_joint_limits, "arm_velocity_limits": self.arm_velocity_limits,
                "arm_max_speed": self.arm_max_joint_speed, "arm_windup": windup,
                "arm_acceleration_step": [self.arm_max_joint_acceleration * self.step_dt_s],
                "arm_margin": [self.arm_joint_limit_margin], "step_dt": [self.step_dt_s],
                "hand_hard_limits": self.hand_hard_limits, "hand_soft_limits": self.hand_soft_limits,
                "hand_velocity_limits": hand_velocity_limits(), "position_increment": self.hand_position_increment,
                "feedforward_increment": self.hand_feedforward_increment,
                "feedforward_bound": self.hand_feedforward_bound, "goal_smoothing": self.goal_smoothing,
                "target_position_scale": [self.target_position_input_scale_m], **keypoint_chains()}


def network(weights: dict[str, np.ndarray], block: int) -> tuple[dict[str, np.ndarray], list[tuple]]:
    """The core's network arrays and layers of an actor's ``weights`` for the SAPG ``block``."""
    w = {name.removeprefix("hand_object_attention."): value for name, value in weights.items()}
    features, heads, width = 8, 4, 64
    norm = w["query_norm.weight"], w["query_norm.bias"]
    query = w["keypoint_query"].astype(np.float64)
    query = (query - query.mean(1, keepdims=True)) / np.sqrt(query.var(1, keepdims=True) + 1e-5) * norm[0] + norm[1]
    query = (query @ w["query.weight"].T + w["query.bias"]).reshape(len(query), heads, -1)
    arrays = {
        "column_mean": w["obs_normalizer._mean"], "column_scale": 1.0 / (w["obs_normalizer._std"] + NORMALIZER_EPSILON),
        "block_embedding": w["block_embedding"][block],
        "token_weight": w["token_in.weight"][:, :features].T,
        "token_level": w["level_embedding"] @ w["token_in.weight"][:, features:].T + w["token_in.bias"],
        "embed_weight": w["token_out.weight"].T, "embed_bias": w["token_out.bias"],
        "token_norm_weight": w["token_norm.weight"], "token_norm_bias": w["token_norm.bias"],
        # Each keypoint's query folded into the keys: the attention logits are linear in the embedded tokens.
        "key_weight": np.einsum("khd,hdc->khc", query, w["key.weight"].reshape(heads, -1, width)),
        "key_bias": np.einsum("khd,hd->kh", query, w["key.bias"].reshape(heads, -1)),
        "value_weight": w["value.weight"].T, "value_bias": w["value.bias"],
        "mix_weight": w["output_projection.weight"].T, "mix_bias": w["output_projection.bias"],
        "mix_norm_weight": w["output_norm.weight"], "mix_norm_bias": w["output_norm.bias"],
        "project_weight": w["project.weight"], "project_bias": w["project.bias"]}

    def linear(net: str, prefix: str) -> list[tuple]:
        rows = sorted(int(name.removeprefix(prefix).split(".")[0]) for name in w
                      if name.startswith(prefix) and name.endswith(".weight"))
        return [(net, w[f"{prefix}{row}.weight"], w[f"{prefix}{row}.bias"]) for row in rows]

    lstm = ("lstm", np.concatenate((w["lstm.weight_ih_l0"], w["lstm.weight_hh_l0"]), axis=1),
            w["lstm.bias_ih_l0"] + w["lstm.bias_hh_l0"])
    return arrays, [lstm, *linear("mlp", "mlp."), *linear("split", "split_head.net.")]


__all__ = ["CheckpointConstants", "check_structure", "network", "read_checkpoint", "resolve_checkpoint"]
