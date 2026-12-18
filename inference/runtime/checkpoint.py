"""An AdjustOnTable checkpoint as the runtime reads it: its recorded actor-side constants and its actor.

The constants are the checkpoint contract's records where the contract records them (control step, command filter,
hand stops and feed-forward scales, the FR3 limits, drive stiffness and command parameters, sensor delays, goal-error
smoothing, target position scale, SAPG blocks, actor groups); the rest are this code line's definitions, imported (the
observation scales, the course's reference errors and final tolerances, the hand command velocity) or the deployment
URDF's (the hand joint velocity limits).

Two scales are the simulator's in a slightly different rounding (inference/tools/compare_isaaclab.py): the simulator
reads the FR3 joint limits and the hand joint velocity limits from the USD in degrees, the contract records the FR3
limits in radians (they differ by <= 5e-7 rad) and the URDF the hand velocity limits (the MIT USD rounds thumb_IP's to
665.7 deg/s: 3e-5 relative, at most 2.9e-5 in its normalized velocity column).

The actor is built as ``core/rl/playback.PlaybackRunner`` builds it: the stage's runner configuration
(``AdjustOnTableRunnerCfg``: the D2 actor, SAPG, the recurrent trunk) with the feed-forward observation group and the
hand-object attention applied, its weights loaded strictly, in eval mode. The head MLP's widths are the checkpoint's
own (its ``mlp.<k>.weight`` rows; a run may set ``agent.actor.hidden_dims``, which the contract does not record - the
padfric line trains [1024, 1024, 512, 512], the recipe's default is [512, 256, 128]). The D2 split (rule B since schema
172, core/rl/split_head.py) routes the net drive through the hand command filter at the split head's configured weight
(the recipe's 0.5, the contract's ``training.split_head.actor.head.command_ema_weight``), the PC side's filter weight
``shared.command_filter.weight`` (0.5).

This code line runs rule-B checkpoints only (schema 172 on: the 8 x 22 split state, the fixed-unit net drive); an
earlier checkpoint (e.g. aot_fr3_cumhold_main_r3 model_6000, schema 171) needs the code line it was trained with.
"""
from __future__ import annotations

import copy
import importlib.metadata
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.robots.sharpa_kinematics import SHARPA_URDF_PATH

from .api import HubCheckpoint


def resolve_checkpoint(checkpoint: str | Path | HubCheckpoint) -> Path:
    """The local file of ``checkpoint``: a hub reference downloaded (``huggingface_hub.hf_hub_download``), else the path
    itself."""
    if isinstance(checkpoint, HubCheckpoint):
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(checkpoint.repo_id, checkpoint.filename, revision=checkpoint.revision))
    return Path(checkpoint)


def read_checkpoint(checkpoint: str | Path | HubCheckpoint) -> tuple[dict, dict]:
    """(the loaded model file, its contract)."""
    loaded = torch.load(resolve_checkpoint(checkpoint), map_location="cpu", weights_only=False)
    return loaded, loaded["infos"]["functional_grasping"]["contract"]


def urdf_joint_velocity_limits(names, path: str | Path = SHARPA_URDF_PATH) -> np.ndarray:
    """The ``<limit velocity>`` [rad/s] of ``names`` in the deployment URDF (the hand-velocity scale of the actor's
    proprioception; module docstring)."""
    limits = {joint.get("name"): joint.find("limit") for joint in ElementTree.parse(path).getroot().iter("joint")}
    return np.asarray([float(limits[name].get("velocity")) for name in names], dtype=np.float64)


@dataclass(frozen=True)
class CheckpointConstants:
    """The actor-side constants of a checkpoint (module docstring). Arrays are float64 numpy in the FR3 / Sharpa joint
    orders; the consumers convert them to float32 tensors as the simulator's buffers hold them."""

    physics_dt_s: float
    step_dt_s: float
    command_filter_weight: float
    hand_soft_limits: np.ndarray            # (22, 2) the command range C
    hand_hard_limits: np.ndarray            # (22, 2) the mechanical stops (the articulation's joint limits)
    hand_velocity_limits: np.ndarray        # (22,)
    hand_feedforward_increment: np.ndarray  # (22,) Kp s [N m]
    hand_feedforward_bound: np.ndarray      # (22,) E [N m]
    hand_command_velocity: tuple[float, ...]  # (22,) s / step_dt [rad/s]
    arm_joint_limits: np.ndarray            # (7, 2)
    arm_velocity_limits: np.ndarray         # (7,)
    arm_drive_stiffness: np.ndarray         # (7,) nominal K [N m/rad]
    arm_max_joint_speed: np.ndarray         # (7,)
    arm_max_joint_acceleration: float
    arm_joint_limit_margin: float
    arm_windup_torque: np.ndarray           # (7,)
    arm_delay_ticks: int                    # largest arm command delay + largest proprioception delay [physics ticks]
    goal_position_smoothing_m: float
    goal_rotation_smoothing_rad: float
    target_position_input_scale_m: float
    sapg_blocks: int
    sapg_leader: int
    actor_groups: tuple[str, ...]

    @classmethod
    def from_contract(cls, contract: dict) -> CheckpointConstants:
        from manipulation.tasks.functional_grasping.core.control.actions import SHARPA_GRASP_JOINT_VELOCITY_LIMITS_RAD_S

        shared = contract["shared"]
        control, sensors = shared["control"], shared["sensor_model"]
        stops = shared["hand_actuation"]["stops"]
        scales = shared["hand_actuation"]["feedforward_scales"]
        robot, drive = shared["base_actuation"]["robot"], shared["base_actuation"]["drive"]
        command = shared["base_actuation"]["command"]
        goal_error = shared["model_inputs"]["encodings"]["goal_error"]

        def hand_rows(names, values):
            row = {name: value for name, value in zip(names, values)}
            return np.asarray([row[name] for name in SHARPA_JOINT_NAMES], dtype=np.float64)

        return cls(
            physics_dt_s=float(control["physics_dt_s"]),
            step_dt_s=float(control["physics_dt_s"]) * int(control["decimation"]),
            command_filter_weight=float(shared["command_filter"]["weight"]),
            hand_soft_limits=hand_rows(stops["joint_names"], stops["soft_limits_rad"]),
            hand_hard_limits=hand_rows(stops["joint_names"], stops["hard_limits_rad"]),
            hand_velocity_limits=urdf_joint_velocity_limits(SHARPA_JOINT_NAMES),
            hand_feedforward_increment=hand_rows(scales["joints"], scales["increment_nm"]),
            hand_feedforward_bound=hand_rows(scales["joints"], scales["effort_nm"]),
            hand_command_velocity=tuple(SHARPA_GRASP_JOINT_VELOCITY_LIMITS_RAD_S),
            arm_joint_limits=np.asarray(robot["joint_limits_rad"], dtype=np.float64),
            arm_velocity_limits=np.asarray(drive["velocity_limit_rad_s"], dtype=np.float64),
            arm_drive_stiffness=np.asarray(drive["stiffness_nm_rad"], dtype=np.float64),
            arm_max_joint_speed=np.asarray(command["max_joint_speed_rad_s"], dtype=np.float64),
            arm_max_joint_acceleration=float(command["max_joint_acceleration_rad_s2"]),
            arm_joint_limit_margin=float(command["joint_limit_margin_rad"]),
            arm_windup_torque=np.asarray(command["windup_torque_nm"], dtype=np.float64),
            arm_delay_ticks=int(sensors["arm_action_delay_ticks"][1]) + int(sensors["proprioception_delay_ticks"][1]),
            goal_position_smoothing_m=float(goal_error["position_smoothing_m"]),
            goal_rotation_smoothing_rad=float(goal_error["rotation_smoothing_rad"]),
            target_position_input_scale_m=float(shared["objects"]["target_position_input_scale_m"]),
            sapg_blocks=int(contract["training"]["sapg"]["blocks"]),
            sapg_leader=int(contract["training"]["sapg"]["leader"]),
            actor_groups=tuple(shared["model_inputs"]["actor"]["groups"]),
        )


def check_robot_geometry(contract: dict) -> None:
    """The palm forward kinematics' FR3 chain and hand mount (fr3_sharpa_geometry; ``FR3_ADAPTER`` selects the mount)
    are the checkpoint's recorded ones."""
    from manipulation.robots import fr3_sharpa_geometry as geometry

    recorded = contract["shared"]["base_actuation"]["robot"]
    rotation, translation = geometry.mount_transform()
    ours = {"mount": geometry.HAND_MOUNT.name, "rotation": rotation.round(9).tolist(),
            "translation_m": translation.round(9).tolist(),
            "joint_parent_position_m": [list(p) for p in geometry.FR3_JOINT_PARENT_POSITION_M],
            "joint_parent_rot_wxyz": [list(q) for q in geometry.FR3_JOINT_PARENT_ROT_WXYZ]}
    theirs = {"mount": recorded["mount"]["name"], "rotation": recorded["mount"]["rotation"],
              "translation_m": recorded["mount"]["translation_m"],
              "joint_parent_position_m": recorded["joint_parent_position_m"],
              "joint_parent_rot_wxyz": recorded["joint_parent_rot_wxyz"]}
    if ours != theirs:
        raise ValueError(f"The FR3 chain / hand mount {ours['mount']} is not the checkpoint's {theirs['mount']} "
                         "(set FR3_ADAPTER to the checkpoint's adapter).")


def actor_hidden_dims(state_dict: dict) -> list[int]:
    """The head MLP's hidden widths of an actor state dict: the rows of every ``mlp.<k>.weight`` but the output
    layer's, in layer order."""
    rows = sorted((int(key.split(".")[1]), int(value.shape[0])) for key, value in state_dict.items()
                  if key.startswith("mlp.") and key.endswith(".weight"))
    if len(rows) < 2:
        raise ValueError("The actor state dict has no hidden MLP layer.")
    return [width for _, width in rows[:-1]]


def build_actor(loaded: dict, constants: CheckpointConstants, widths: dict[str, int], device: torch.device):
    """The checkpoint's actor (module docstring); ``widths`` each actor group's width."""
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from rsl_rl.utils import resolve_callable

    from manipulation.tasks.functional_grasping.core.checkpoint.shared_contract import (
        apply_hand_feedforward_observation_groups,
        validate_action_configuration,
    )
    from manipulation.tasks.functional_grasping.core.rl.model.action_mapping import ARM_ACTION_LAYOUT
    from manipulation.tasks.functional_grasping.core.rl.model.hand_object_attention import apply_hand_object_attention
    from manipulation.tasks.functional_grasping.stages.adjustontable.runner_cfg import AdjustOnTableRunnerCfg

    train = handle_deprecated_rsl_rl_cfg(AdjustOnTableRunnerCfg(), importlib.metadata.version("rsl-rl-lib")).to_dict()
    validate_action_configuration(train)
    apply_hand_feedforward_observation_groups(train, None)
    apply_hand_object_attention(train)
    groups = tuple(train["obs_groups"]["actor"])
    if groups != constants.actor_groups:
        raise ValueError(f"This code line's actor groups {groups} are not the checkpoint's {constants.actor_groups}.")
    actor_cfg = copy.deepcopy(train["actor"])
    actor_cfg["hidden_dims"] = actor_hidden_dims(loaded["actor_state_dict"])
    actor_class = resolve_callable(actor_cfg.pop("class_name"))
    obs = TensorDict({g: torch.zeros(1, widths[g], device=device) for g in groups}, batch_size=[1], device=device)
    actor = actor_class(obs, train["obs_groups"], "actor", ARM_ACTION_LAYOUT.action_dim, **actor_cfg).to(device)
    actor.load_state_dict(loaded["actor_state_dict"], strict=True)
    actor.eval()
    return actor


def use_training_numerics(device: torch.device) -> None:
    """On CUDA, the training's and the IsaacLab playback's numerics (PyTorch's defaults, which train.py keeps): the
    LSTM in cuDNN with TF32, fp32 matmuls; the actor's outputs then equal IsaacLab's bit for bit. The CPU has no TF32:
    its outputs differ by TF32's rounding (inference/tools/compare_isaaclab.py reports both)."""
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False


__all__ = ["CheckpointConstants", "actor_hidden_dims", "build_actor", "check_robot_geometry", "read_checkpoint",
           "resolve_checkpoint", "urdf_joint_velocity_limits", "use_training_numerics"]
