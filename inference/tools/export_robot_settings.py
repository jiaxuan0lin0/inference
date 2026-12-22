"""Export the robot settings an AdjustOnTable checkpoint was trained with, to set the real FR3 and Sharpa hand up
identically: ``robot_settings.yaml`` (machine-readable, the low-level IPC's) and ``ROBOT_SETTINGS.md`` (the tables).

Every value is the checkpoint contract's record where the contract has one; the rest is this code line's definition -
imported, or read from the trained assets' text (the hand's MIT USD layer, the deployment URDF, the adapter file) -
with its source ``path:line``. The YAML's ``sources`` names each value's origin (``contract:<key path>``,
``code:<path>:<line>``, or ``vendor:`` / ``deployment:`` for values outside the training code); ``provenance`` the
trained commit (the checkpoint's latest provenance event) and the files among the code sources that differ between it
and this tree (none: the code values are the trained ones).

The hand's per-joint MIT gains are the asset's Newton actuators' (``NewtonActuator`` prims; ``IdealPDActuatorCfg`` with
``stiffness=None``, robots/fr3_sharpa_cfg.py), its armature, joint friction, passive damping and joint speed cap the
joint prims' ``newton:*`` attributes, read from the robot asset's text layers in strength order (the root layer, its
sublayers, then its references and payloads; the first opinion wins; binary layers are not read). The passive damping
and the speed cap are per degree in the asset, the values here per radian. The FR3 flange load is the real robot's: its adapter's
installed mass properties (``REAL_ADAPTER``, with the fasteners the trained adapter file leaves out) plus the deployment
URDF's hand links at the open home pose placed by the recorded mount transform.

``provenance.checkpoint`` names the checkpoint by its run and file (``<run>/<file>``: the directory above ``runs/`` of a
training run's checkpoint, else the file's directory), not by a local path.

Run on a compute node in the checkpoint's code line: ``manipulation/`` of the trained commit (it imports Isaac Lab
modules)::

    python -m inference.tools.export_robot_settings CHECKPOINT [--out inference]
"""
from __future__ import annotations

import argparse
import inspect
import math
import re
import subprocess
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import torch
import yaml

from manipulation import sharpa_hand
from manipulation.controllers import fr3_joint_delta, sharpa_mit
from manipulation.robots import fr3_sharpa_cfg, fr3_sharpa_geometry, sharpa_kinematics
from manipulation.robots.sharpa_common import PROJECT_ROOT
from manipulation.tasks.functional_grasping.core.control import arm_actions
from manipulation.tasks.functional_grasping.core.mdp import reference_patches

from inference.runtime.checkpoint import CheckpointConstants

# Vendor values (not training code): the Sharpa firmware v3.0.11 right-hand JointConfig mit_params (identical since
# v2.0.0; torque_source CURRENT everywhere) and the W01 manual 2.4.6's recommended Kp range (outside it the vendor warns
# of oscillation; keep Kd at its default), per joint kind; the manual's default list differs from the firmware only at
# the finger MCP AA (manual 25).
SHARPA_FIRMWARE_MIT = {  # joint kind: (kp [N m/rad], kd [N m s/rad], recommended kp range [N m/rad])
    "thumb_CMC_FE": (20.0, 0.5, (10.0, 40.0)),
    "thumb_CMC_AA": (20.0, 0.5, (10.0, 40.0)),
    "thumb_MCP_FE": (8.0, 0.2, (2.0, 20.0)),
    "thumb_MCP_AA": (25.0, 0.25, (10.0, 25.0)),
    "thumb_IP": (4.0, 0.1, (2.0, 8.0)),
    "MCP_FE": (5.0, 0.2, (2.0, 20.0)),
    "MCP_AA": (20.0, 0.25, (10.0, 25.0)),
    "PIP": (4.0, 0.1, (2.0, 8.0)),
    "DIP": (1.0, 0.01, (0.2, 1.2)),
    "CMC": (2.0, 0.01, (1.0, 2.0)),
}
VENDOR_SOURCE = ("vendor: Sharpa firmware v3.0.11 right_hand_config mit_params, W01 manual 2.4.6 (main checkout "
                 "logs/analysis/sharpa_gains_20261105/joint_config_table.txt, gain_comparison.json)")
SHARPA_MIT_CONTROL_MODE = 15
SHARPA_FIRMWARE_INTERPOLATION_DEG = 5.0
LIBFRANKA_CALL = "robot.control(torque_callback, /*limit_rate=*/true, /*cutoff_frequency=*/franka::kMaxCutoffFrequency)"
LIBFRANKA_SOURCE = ("deployment: libfranka 0.15 franka::Robot::control torque overload; the simulator has no torque "
                    "low-pass; limit_rate only as a safety net (the user 12-08: the IPC keeps the torque rate)")
LIBFRANKA_RATE_HZ = 1000.0
# The FR3's bound on the commanded torque's rate (FCI interface limits; libfranka rate_limiting.h kMaxTorqueRate).
FR3_TORQUE_RATE_LIMIT_NM_S = 1000.0
# The user 12-08 (no training change): the IPC's 1 kHz ramp keeps its velocity target continuous, every change of it at
# the per-joint rate a_j = this share of the torque rate limit over D_j.
IPC_VELOCITY_TARGET_TORQUE_RATE_SHARE = 0.9
IPC_SOURCE = "deployment: the IPC's 1 kHz interpolation (the user 12-08; no training change)"
# The real robot's adapter (the user 12-08: the newest, the V3 AxialNut, stays mounted): the S2 mount's link8 -> C_MC
# transform, shared by every adapter of the S2 mount (they differ in the bracket's collider and mass only; the user
# 12-01: a bracket change on the same mount needs no retraining). Its installed mass properties with the fasteners, link8
# frame (the adapter file assets/fr3_sharpa/fr3_w01_pla_p4_v3_axialnut_adapter.npz holds them without, 0.323 kg).
REAL_ADAPTER = {
    "name": fr3_sharpa_geometry.S2_V3_AXIALNUT_MOUNT.name,
    "mass_kg": 0.3987968518178753,
    "com_link8_m": [0.018271206257770175, -0.018346758041772132, 0.035008503184526425],
    "inertia_about_com_link8_kg_m2": [[0.00038793206624318527, 5.793557414644679e-05, -9.550882918325019e-05],
                                      [5.793557414644672e-05, 0.00038703081207487735, 9.617730039032035e-05],
                                      [-9.550882918325019e-05, 9.617730039032035e-05, 0.0004067441079163751]],
}
REAL_ADAPTER_SOURCE = ("deployment: the V3 AxialNut adapter with its fasteners, the designer's mass ledger (main checkout "
                       "logs/analysis/fr3_bracket_design_20261120/pla_interface_p4/alt_L2/flange_chain/two_piece_v3_"
                       "cylinders/axial_nut_access/FR3_W01_PLA_P4_V3_AxialNut_mass.json, with_fasteners)")

_LAYER = re.compile(r"@([^@]+\.usda)@")
_PRIM = re.compile(r'^\s*(?:over|def)\s+(?:\w+\s+)?"([^"]+)"')
_FIRST_PRIM = re.compile(r"^\s*(?:over|def)\b", re.MULTILINE)
_FLOAT = re.compile(r"^\s*(?:custom\s+)?(?:uniform\s+)?float\s+([\w:]+)\s*=\s*([-+0-9.eE]+)\s*$")
USD_ACTUATOR_SUFFIX = "_actuator"  # the NewtonActuator prim of joint X is X_actuator
USD_HAND_ATTRIBUTES = {
    "newton:kp": "kp",
    "newton:kd": "kd",
    "newton:armature": "armature",
    "newton:friction": "joint_friction",
    "newton:damping": "passive_damping_per_deg",
    "newton:velocityLimit": "max_velocity_deg_s",
}


def relative(path) -> str:
    return str(Path(path).resolve().relative_to(PROJECT_ROOT))


def line_of(path, pattern: str) -> str:
    """``code:<path>:<line>`` of the first line of ``path`` matching ``pattern``."""
    compiled = re.compile(pattern)
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if compiled.search(line):
            return f"code:{relative(path)}:{number}"
    raise ValueError(f"{pattern!r} not found in {path}.")


def defined_at(module, name: str) -> str:
    """``code:<path>:<line>`` of the module-level assignment, ``def`` or ``class`` of ``name``."""
    escaped = re.escape(name)
    return line_of(inspect.getsourcefile(module), rf"^(?:{escaped}\b\s*(?::[^=]*)?=|(?:def|class)\s+{escaped}\b)")


def text_layers(root) -> list[Path]:
    """The text (.usda) layers of ``root``'s composition in strength order: the layer, its sublayers (each with its
    own), then its references and payloads; each layer once."""
    ordered: list[Path] = []

    def visit(layer: Path) -> None:
        layer = layer.resolve()
        if layer in ordered or not layer.is_file() or layer.read_bytes()[:5] != b"#usda":
            return
        ordered.append(layer)
        text = layer.read_text()
        first = _FIRST_PRIM.search(text)
        split = first.start() if first else len(text)
        for found in _LAYER.findall(text[:split]) + _LAYER.findall(text[split:]):
            visit(layer.parent / found)

    visit(Path(root))
    return ordered


def usd_joint_attributes(root, joint_names) -> dict[str, dict[str, tuple[float, str]]]:
    """Per joint: attribute key (USD_HAND_ATTRIBUTES' values) -> (value, ``code:<layer>:<line>``), the strongest text
    opinion of the joint prim's (or its Newton actuator prim's) own attribute."""
    found: dict[str, dict[str, tuple[float, str]]] = {name: {} for name in joint_names}
    for layer in text_layers(root):
        scopes: list[str | None] = []
        pending = None
        for number, line in enumerate(layer.read_text().splitlines(), 1):
            prim = _PRIM.match(line)
            if prim:
                pending = prim.group(1).removesuffix(USD_ACTUATOR_SUFFIX)
            # A prim's body opens on its own line (or its declaration's); every other brace is a dictionary's.
            for index in range(line.count("{")):
                opens_prim = index == 0 and (line.strip() == "{" or prim is not None)
                scopes.append(pending if opens_prim else None)
                pending = None if opens_prim else pending
            for _ in range(line.count("}")):
                scopes.pop()
            attribute = _FLOAT.match(line)
            if attribute and scopes and scopes[-1] in found and attribute.group(1) in USD_HAND_ATTRIBUTES:
                found[scopes[-1]].setdefault(USD_HAND_ATTRIBUTES[attribute.group(1)],
                                             (float(attribute.group(2)), f"code:{relative(layer)}:{number}"))
    missing = [(name, key) for name in joint_names for key in USD_HAND_ATTRIBUTES.values() if key not in found[name]]
    if missing:
        raise ValueError(f"The robot asset's text layers lack {missing[:4]}.")
    return found


def flange_load(contract: dict, adapter: dict) -> dict:
    """The FR3 flange (link8) load: ``adapter``'s mass, centre of mass and inertia (link8) plus the deployment URDF's
    hand links at the open home pose (SHARPA_HOME_JOINT_POS) placed by the recorded mount transform; the inertia about
    the load's centre of mass, link8 axes."""
    mount = contract["shared"]["base_actuation"]["robot"]["mount"]
    parts = [(float(adapter["mass_kg"]), np.array(adapter["com_link8_m"], dtype=np.float64),
              np.array(adapter["inertia_about_com_link8_kg_m2"], dtype=np.float64))]
    w, x, y, z = fr3_sharpa_geometry.matrix_to_quat_wxyz(np.asarray(mount["rotation"], dtype=np.float64))
    frames = reference_patches.link_transforms(sharpa_kinematics.SHARPA_URDF_PATH, sharpa_kinematics.SHARPA_ROOT_LINK_NAME,
                                               np.asarray(mount["translation_m"], dtype=np.float64), (x, y, z, w),
                                               sharpa_hand.SHARPA_HOME_JOINT_POS)
    for link in ElementTree.parse(sharpa_kinematics.SHARPA_URDF_PATH).getroot().findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        origin = inertial.find("origin")
        local = np.eye(4)
        if origin is not None:
            local[:3, :3] = reference_patches._rpy([float(v) for v in origin.get("rpy", "0 0 0").split()])
            local[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        frame = frames[link.get("name")] @ local
        i = {key: float(value) for key, value in inertial.find("inertia").attrib.items()}
        tensor = np.array([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]])
        parts.append((float(inertial.find("mass").get("value")), frame[:3, 3], frame[:3, :3] @ tensor @ frame[:3, :3].T))
    total = sum(mass for mass, _, _ in parts)
    com = sum(mass * centre for mass, centre, _ in parts) / total
    inertia = sum(tensor + mass * (float((centre - com) @ (centre - com)) * np.eye(3) - np.outer(centre - com, centre - com))
                  for mass, centre, tensor in parts)
    return {"adapter": adapter["name"], "mass_kg": total, "adapter_mass_kg": parts[0][0],
            "hand_mass_kg": total - parts[0][0],
            "com_flange_m": com.tolist(), "inertia_about_com_flange_kg_m2": inertia.tolist()}


def checkpoint_name(checkpoint) -> str:
    """``<run>/<file>`` of ``checkpoint`` (module docstring): a hub reference's path in its repository, a local file's
    run directory (the one above ``runs/``) or, outside a run tree, its directory, and its name."""
    if not isinstance(checkpoint, (str, Path)):
        return str(checkpoint.filename)
    path = Path(checkpoint).resolve()
    parts = path.parts
    run = parts[len(parts) - 1 - parts[::-1].index("runs") - 1] if "runs" in parts[:-1] else path.parent.name
    return f"{run}/{path.name}"


def differing_files(commit: str, paths) -> list[str]:
    """The ``paths`` whose content in this tree differs from ``commit``'s, whether or not this tree tracks them. The hand
    vendor's files (assets/sharpa_wave) are left out: the training commits link them and record no content."""
    git = lambda *command: subprocess.run(  # noqa: E731
        ["git", "-C", str(PROJECT_ROOT), *command], capture_output=True, text=True).stdout.strip()
    return [path for path in sorted(paths) if not path.startswith("assets/sharpa_wave/")
            and git("hash-object", "--", path) != git("rev-parse", "--verify", f"{commit}:{path}")]


def vendor_kind(name: str) -> str:
    """SHARPA_FIRMWARE_MIT's key of a Sharpa joint name."""
    rest = name.removeprefix("right_")
    return rest if rest.startswith("thumb_") else rest.split("_", 1)[1]


def robot_settings(checkpoint) -> dict:
    """The settings (module docstring): provenance, sharpa, fr3, common, sim_only and sources."""
    infos = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["infos"]["functional_grasping"]
    contract = infos["contract"]
    constants = CheckpointConstants.from_contract(contract)
    shared, stage = contract["shared"], contract["stage"]
    robot, drive, command = (shared["base_actuation"][key] for key in ("robot", "drive", "command"))
    sensors, cell = shared["sensor_model"], shared["base_actuation"]["cell"]
    hand_names = list(sharpa_hand.SHARPA_JOINT_NAMES)
    step_dt, physics_dt = constants.step_dt_s, constants.physics_dt_s
    sources: dict[str, str] = {}

    def section(prefix: str, entries: dict) -> dict:
        """``entries``: key -> (value, source) or a nested section."""
        out = {}
        for key, entry in entries.items():
            if isinstance(entry, dict):
                out[key] = section(f"{prefix}.{key}", entry)
            else:
                out[key], sources[f"{prefix}.{key}"] = entry
        return out

    def recorded(path: str, *, at=None):
        """(the contract's value at the dotted ``path``, its source)."""
        value = contract
        for key in path.split("."):
            value = value[key]
        return value, f"contract:{path}" + (f"; {at}" if at else "")

    usd = usd_joint_attributes(PROJECT_ROOT / robot["usd"], hand_names)
    first_line = {key: usd[hand_names[0]][key][1] for key in USD_HAND_ATTRIBUTES.values()}
    hand_actuator = line_of(inspect.getsourcefile(fr3_sharpa_cfg), r'"sharpa_hand": IdealPDActuatorCfg\(')
    per_radian = 180.0 / math.pi
    kp = [usd[name]["kp"][0] for name in hand_names]
    kd = [usd[name]["kd"][0] for name in hand_names]
    if not np.allclose(np.multiply(kp, constants.hand_position_increment), constants.hand_feedforward_increment, rtol=1e-5):
        raise ValueError("The asset's Kp is not the contract's feed-forward increment over its position increment.")
    vendor = [SHARPA_FIRMWARE_MIT[vendor_kind(name)] for name in hand_names]
    stops, scales = "shared.hand_actuation.stops", "shared.hand_actuation.feedforward_scales"
    usd_note = "per joint: the joint's own lines of the same layer"

    sharpa = section("sharpa", {
        "joint_names": (hand_names, defined_at(sharpa_hand, "SHARPA_JOINT_NAMES")),
        "sdk_control_mode": (SHARPA_MIT_CONTROL_MODE, VENDOR_SOURCE),
        "command": ("set_mit_control(q_target, qd_target=0, tau_ff)", defined_at(sharpa_mit, "SharpaMITController")),
        "policy_rate_hz": (1.0 / step_dt, "1 / contract:shared.control.control_dt_s"),
        "resend_rate_hz": (1.0 / physics_dt, "1 / contract:shared.control.physics_dt_s (zero-order hold every tick)"),
        "mit_kp_nm_rad": (kp, f"{hand_actuator} (stiffness=None: the asset's) <- {first_line['kp']} "
                              f"newton:kp; {usd_note}"),
        "mit_kd_nm_s_rad": (kd, f"{hand_actuator} <- {first_line['kd']} newton:kd; {usd_note}"),
        "firmware_default_kp_nm_rad": ([v[0] for v in vendor], VENDOR_SOURCE),
        "firmware_default_kd_nm_s_rad": ([v[1] for v in vendor], VENDOR_SOURCE),
        "vendor_recommended_kp_nm_rad": ([list(v[2]) for v in vendor], VENDOR_SOURCE),
        "command_range_rad": (constants.hand_soft_limits.tolist(), f"contract:{stops}.soft_limits_rad"),
        "hard_limits_rad": (constants.hand_hard_limits.tolist(), f"contract:{stops}.hard_limits_rad"),
        "command_velocity_rad_s": ((constants.hand_position_increment / step_dt).tolist(),
                                   "position_increment_rad / control_dt_s"),
        "position_increment_rad": (constants.hand_position_increment.tolist(), f"contract:{scales}.position_increment_rad"),
        "effort_limit_nm": (constants.hand_feedforward_bound.tolist(), f"contract:{scales}.effort_nm"),
        "feedforward_increment_nm": (constants.hand_feedforward_increment.tolist(), f"contract:{scales}.increment_nm"),
        "coupled_aa_limits": ("coupled_soft_limits" in shared["hand_actuation"]["stops"],
                              f"contract:{stops}.coupled_soft_limits (absent: off)"),
        "joint_limit_profile": recorded(f"{stops}.profile"),
    })

    windup = constants.arm_windup_torque / constants.arm_drive_stiffness + constants.arm_max_joint_speed * (
        constants.arm_delay_ticks * physics_dt)
    held_limits = constants.arm_joint_limits + np.array([1.0, -1.0]) * constants.arm_joint_limit_margin
    command_path = "shared.base_actuation.command"
    fr3 = section("fr3", {
        "joint_names": (list(fr3_sharpa_geometry.FR3_JOINT_NAMES), defined_at(fr3_sharpa_geometry, "FR3_JOINT_NAMES")),
        "libfranka_control": (LIBFRANKA_CALL, LIBFRANKA_SOURCE),
        "callback_rate_hz": (LIBFRANKA_RATE_HZ, LIBFRANKA_SOURCE),
        "torque_rate_limit_nm_s": (FR3_TORQUE_RATE_LIMIT_NM_S, "deployment: FCI interface limits (libfranka "
                                                               "rate_limiting.h kMaxTorqueRate); none in the simulator"),
        "impedance_law": ("tau_d = clip(K (q_ramp - q) + D (qd_ramp - dq), -tau_max, tau_max); gravity by the robot",
                          "the real robot's form of contract:shared.base_actuation.drive.torque"),
        "stiffness_nm_rad": recorded("shared.base_actuation.drive.stiffness_nm_rad"),
        "damping_nm_s_rad": recorded("shared.base_actuation.drive.damping_nm_s_rad"),
        "torque_limit_nm": recorded("shared.base_actuation.drive.effort_limit_nm"),
        "gravity_compensation": recorded("shared.base_actuation.drive.joint_effort"),
        "flange_load": (flange_load(contract, REAL_ADAPTER),
                        f"{REAL_ADAPTER_SOURCE}; contract:shared.base_actuation.robot.mount (rotation, translation_m); "
                        f"{defined_at(sharpa_kinematics, 'SHARPA_URDF_PATH')} inertials at "
                        f"{defined_at(sharpa_hand, 'SHARPA_HOME_JOINT_POS')} via "
                        f"{defined_at(reference_patches, 'link_transforms')}"),
        "ramp": {
            "duration_s": recorded("shared.control.control_dt_s"),
            "rule": recorded(f"{command_path}.tick_target", at=defined_at(fr3_joint_delta, "fr3_joint_drive_kernel")),
            "velocity_limit_rad_s": recorded(f"{command_path}.velocity_limit_rad_s"),
            "envelope_offset_rad_s": recorded(f"{command_path}.velocity_envelope.offset_rad_s"),
            "envelope_gain_rad_s2": recorded(f"{command_path}.velocity_envelope.gain_rad_s2"),
            "envelope_upper_rad": recorded(f"{command_path}.velocity_envelope.upper_rad"),
            "envelope_lower_rad": recorded(f"{command_path}.velocity_envelope.lower_rad"),
            "envelope_tolerance_rad_s": recorded(f"{command_path}.velocity_envelope.tolerance_rad_s"),
            "velocity_target_rate_rad_s2": (
                [IPC_VELOCITY_TARGET_TORQUE_RATE_SHARE * FR3_TORQUE_RATE_LIMIT_NM_S / d
                 for d in drive["damping_nm_s_rad"]],
                f"{IPC_SOURCE}: {IPC_VELOCITY_TARGET_TORQUE_RATE_SHARE} x torque_rate_limit_nm_s / damping_nm_s_rad"),
            "segment_start": ("on the 60 Hz schedule of the packet's seq / stamp, not on its arrival; a late packet: "
                              "hold the end point, qd_ramp to 0 at velocity_target_rate_rad_s2", IPC_SOURCE),
        },
        "pc_command": {
            "bounded_request": ("a = clip(x, -1, 1)", defined_at(fr3_joint_delta, "fr3_joint_command_kernel")),
            "max_joint_speed_rad_s": recorded(f"{command_path}.max_joint_speed_rad_s"),
            "max_joint_acceleration_rad_s2": recorded(f"{command_path}.max_joint_acceleration_rad_s2"),
            "acceleration_step_rad_s": (constants.arm_max_joint_acceleration * step_dt,
                                        "max_joint_acceleration_rad_s2 x control_dt_s"),
            "windup_torque_nm": recorded(f"{command_path}.windup_torque_nm"),
            "windup_delay_ticks": (constants.arm_delay_ticks, "contract:shared.sensor_model.arm_action_delay_ticks[1] "
                                                              "+ proprioception_delay_ticks[1]"),
            "windup_bound_rad": (windup.tolist(), "windup_torque_nm / stiffness_nm_rad + max_joint_speed_rad_s x "
                                                  "windup_delay_ticks x physics_dt_s; "
                                 + line_of(inspect.getsourcefile(arm_actions), r"self\._fixed_windup = ")),
            "joint_limit_margin_rad": recorded(f"{command_path}.joint_limit_margin_rad"),
            "held_target_limits_rad": (held_limits.tolist(), "joint_limits_rad +- joint_limit_margin_rad"),
        },
        "joint_limits_rad": recorded("shared.base_actuation.robot.joint_limits_rad"),
        "velocity_limit_rad_s": recorded(
            "shared.base_actuation.drive.configured_velocity_limit_rad_s_not_enforced"),
        "start": {
            "home_rad": recorded("shared.base_actuation.starts.home_rad"),
            "home_noise_rad": recorded("shared.base_actuation.starts.home_noise_rad"),
        },
    })

    sensing_keys = (
        "hand_action_delay_ticks", "arm_action_delay_ticks", "proprioception_delay_ticks", "object_pose_delay_ticks",
        "object_pose_delay_jitter_ticks", "object_frame_period_ticks", "object_frame_dropout",
        "object_fixed_bias_position_radius_m", "object_fixed_bias_rotation_max_rad",
        "object_fit_residual_position_radius_m", "object_fit_residual_rotation_max_rad",
        "object_jitter_position_std_m", "object_jitter_rotation_max_rad", "object_outage_rate_per_s",
        "object_pose_age_max_s", "hand_joint_position_noise_std_rad", "hand_joint_velocity_noise_std_rad_s",
        "hand_hold_probability", "hand_hold_joints", "hand_hold_steps", "command_miss_probability")
    mount = "shared.base_actuation.robot.mount"
    common = section("common", {
        "physics_rate_hz": (1.0 / physics_dt, "1 / contract:shared.control.physics_dt_s"),
        "policy_rate_hz": (1.0 / step_dt, "1 / contract:shared.control.control_dt_s"),
        "decimation": recorded("shared.control.decimation"),
        "physics_dt_s": recorded("shared.control.physics_dt_s"),
        "sensing": {key: recorded(f"shared.sensor_model.{key}") for key in sensing_keys},
        "geometry": {
            "base_position_m": recorded("shared.base_actuation.robot.base_position_m"),
            "base_quaternion_xyzw": (list(fr3_sharpa_cfg.FR3_BASE_QUATERNION_XYZW),
                                     defined_at(fr3_sharpa_cfg, "FR3_BASE_QUATERNION_XYZW")),
            "table_top_z_m": recorded("shared.table_rules.table_surface_height_m"),
            "table_box_x_m": recorded("shared.base_actuation.cell.table_box_x_m"),
            "table_box_y_m": recorded("shared.base_actuation.cell.table_box_y_m"),
            "table_box_thickness_m": recorded("shared.base_actuation.cell.table_box_thickness_m"),
            "table_height_shift_half_range_m": recorded(
                "shared.base_actuation.cell.table_height_shift_m.uniform_half_range"),
            "out_of_bounds_x_m": recorded("shared.base_actuation.cell.out_of_bounds_x_m"),
            "out_of_bounds_y_m": recorded("shared.base_actuation.cell.out_of_bounds_y_m"),
            "mount_name": recorded(f"{mount}.name"),
            "mount_rotation_flange_to_palm": recorded(f"{mount}.rotation"),
            "mount_translation_flange_to_palm_m": recorded(f"{mount}.translation_m"),
            "adapter_file": recorded(f"{mount}.adapter.file"),
            "adapter_mass_kg": recorded(f"{mount}.adapter.mass_kg"),
        },
        "lift": {
            "target_height_above_base_range_m": recorded("stage.lift.target_height_above_base_range_m"),
            "full_rise_m": recorded("stage.lift.command.full_rise_m"),
            "command_clamp": recorded("stage.lift.command.clamp"),
        },
    })

    sim_only = section("sim_only", {
        "sharpa": {
            "armature_kg_m2": ([usd[name]["armature"][0] for name in hand_names],
                               f"{first_line['armature']} newton:armature; {usd_note}"),
            "joint_friction": ([usd[name]["joint_friction"][0] for name in hand_names],
                               f"{first_line['joint_friction']} newton:friction; {usd_note}"),
            "joint_max_velocity_rad_s": ([math.radians(usd[name]["max_velocity_deg_s"][0]) for name in hand_names],
                                         f"{first_line['max_velocity_deg_s']} newton:velocityLimit [deg/s]; "
                                         f"{usd_note}"),
            "passive_joint_damping_nm_s_rad": ([usd[name]["passive_damping_per_deg"][0] * per_radian for name in hand_names],
                                               f"{first_line['passive_damping_per_deg']} newton:damping [N m s/deg] x "
                                               f"180/pi; {usd_note}"),
        },
        "fr3": {
            "armature_kg_m2": recorded("shared.base_actuation.drive.armature_kg_m2"),
            "friction_nominal_nm": recorded("shared.base_actuation.drive.friction_nm"),
            "friction_randomization_nm": recorded("shared.arm_friction.ranges_nm"),
        },
        "pd_gain_scale_range": recorded("shared.pd_gains.scale_range"),
        "pd_gains_randomized": recorded("shared.pd_gains.gains"),
        "contact_friction_ranges": recorded("shared.friction.ranges"),
        "object_mass_multipliers": recorded("shared.object_mass.multipliers"),
        "object_max_mass_kg": recorded("shared.object_mass.max_object_mass_kg"),
    })

    commit = str(infos["provenance"][-1]["git"])
    files = {source.split(":")[1] for source in sources.values() if source.startswith("code:")}
    files |= {relative(layer) for layer in text_layers(PROJECT_ROOT / robot["usd"])}
    files |= {relative(sharpa_kinematics.SHARPA_URDF_PATH), robot["mount"]["adapter"]["file"]}
    provenance = {"checkpoint": checkpoint_name(checkpoint), "stage": str(infos["stage"]),
                  "schema_version": int(infos["schema_version"]), "trained_commit": commit,
                  "code_files_differing_from_trained_commit": differing_files(commit, files)}
    return {"provenance": provenance, "sharpa": sharpa, "fr3": fr3, "common": common, "sim_only": sim_only,
            "sources": sources}


# -- ROBOT_SETTINGS.md --------------------------------------------------------------------------------------------------

def g(value, digits: int = 6) -> str:
    if isinstance(value, bool):
        return "开" if value else "关"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(g(v, digits) for v in value) + "]"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def table(header: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(g(cell) if not isinstance(cell, str) else cell for cell in row) + " |" for row in rows])


def render_markdown(s: dict) -> str:
    p, h, a, c, sim = s["provenance"], s["sharpa"], s["fr3"], s["common"], s["sim_only"]
    names = [name.removeprefix("right_") for name in h["joint_names"]]
    sensing, geo, lift = c["sensing"], c["geometry"], c["lift"]
    tick_ms = 1000.0 * c["physics_dt_s"]
    step_dt = 1.0 / c["policy_rate_hz"]
    differing = p["code_files_differing_from_trained_commit"]
    out_of_range = [f"{n} {g(k, 4)}（推荐 {g(r[0])}–{g(r[1])}）" for n, k, r in
                    zip(names, h["mit_kp_nm_rad"], h["vendor_recommended_kp_nm_rad"]) if not r[0] <= k <= r[1]]
    load = a["flange_load"]
    pc = a["pc_command"]
    ramp = a["ramp"]
    rate = ramp["velocity_target_rate_rad_s2"]
    step_v = pc["acceleration_step_rad_s"]
    settle_ms = [1e3 * step_v / r for r in rate]
    lag_mrad = [1e3 * step_v ** 2 / (2.0 * r) for r in rate]
    lag_nm = [k * lag / 1e3 for k, lag in zip(a["stiffness_nm_rad"], lag_mrad)]
    late_ms = [1e3 * v / r for v, r in zip(pc["max_joint_speed_rad_s"], rate)]
    lines = [
        "# 真机设置清单：FR3 + Sharpa Wave（与训练一致）",
        "",
        "由 `inference/tools/export_robot_settings.py` 从检查点生成，请勿手改；机器可读版本是同目录的 "
        "`robot_settings.yaml`（低层 IPC 读取，键名和单位与本文相同）。",
        "",
        f"- 检查点：`{p['checkpoint']}`（stage {p['stage']}，schema {p['schema_version']}）",
        f"- 训练版本：`{p['trained_commit'][:9]}`（检查点 provenance 的最后一条）。下文代码来源文件与训练版本相比："
        + ("无差异，代码取值即训练取值。" if not differing else "有差异：" + ", ".join(f"`{f}`" for f in differing)),
        "- 取值规则：检查点合同有记录的一律取合同（`contract:` 键路径）；合同没有的取训练版本代码或资产文本"
        "（`code:` 文件:行）；厂商值（`vendor:`）和部署要求（`deployment:`）另行注明。每个值的来源见第 5 节。",
        "",
        "## 1. Sharpa Wave 手（22 个关节，SHARPA_JOINT_NAMES 顺序）",
        "",
        "### 1.1 控制方式（所有关节相同）",
        "",
        f"- SDK 控制模式：MIT（{h['sdk_control_mode']}）；指令形式 `{h['command']}`，即 `set_mit_control(q*, qd* = 0, tau_ff)`。",
        "- 力矩律（固件与仿真 IdealPDActuator 相同）：`tau = mit_kp (q* - q) + mit_kd (qd* - v) + tau_ff`，`qd*` 恒为 0；"
        "仿真中 `|tau|` 截在 E 以内。",
        f"- 节拍：策略 {g(h['policy_rate_hz'])} Hz，每步生成一次 (q*, tau_ff)；同一个包以 {g(h['resend_rate_hz'])} Hz 重发"
        "（零阶保持；仿真每个物理 tick 用同一条指令）。",
        f"- q* 每步最多变化 s = {g(h['position_increment_rad'][0])} rad（{g(math.degrees(h['position_increment_rad'][0]), 3)}°），"
        f"低于固件自动插值阈值 {g(SHARPA_FIRMWARE_INTERPOLATION_DEG)}°。mit_kp / mit_kd 在初始化时设置一次，"
        "回合内不调用任何设置接口（设置调用会触发固件插值）。",
        f"- 耦合 AA 限位：{g(h['coupled_aa_limits'])}（训练用标量 soft 范围，限位表 `{h['joint_limit_profile']}`）。",
        "- PC 端（推理运行时已实现，IPC 不需要重复）：动作裁剪到 [-1, 1] 并经 EMA 后，q* 在上一步保持值上累加 s·a 并夹在指令范围内，"
        "tau_ff 在上一步保持值上累加 Kp·s·b 并夹在 ±E 内。",
        "",
        "### 1.2 增益：训练值、固件默认值、厂商推荐范围",
        "",
        "训练值是官方 MIT USD 的数值（N m/rad、N m s/rad），不是固件默认值；“推荐范围”是厂商手册给出的 Kp 范围，"
        "超出时厂商提示可能振荡。",
        "",
        *table(["#", "关节", "mit_kp 训练 [N m/rad]", "固件默认 kp", "厂商推荐 kp", "在推荐范围内", "mit_kd 训练 [N m s/rad]",
                "固件默认 kd"],
               [[i, n, kp, fk, f"{g(r[0])}–{g(r[1])}", "是" if r[0] <= kp <= r[1] else "**否**", kd, fd]
                for i, (n, kp, fk, r, kd, fd) in enumerate(zip(
                    names, h["mit_kp_nm_rad"], h["firmware_default_kp_nm_rad"], h["vendor_recommended_kp_nm_rad"],
                    h["mit_kd_nm_s_rad"], h["firmware_default_kd_nm_s_rad"]))]),
        "",
        "### 1.3 范围、速度与力矩",
        "",
        "指令范围（soft）是 q* 的夹取范围；硬限位（hard）是仿真里的机械限位。s = 指令速度 × 控制周期 "
        f"{g(step_dt)} s；E 是 tau_ff 的上限（也是仿真里 |PD + tau_ff| 的截断值）；Kp·s 是前馈每步的满幅增量。",
        "",
        *table(["#", "关节", "指令范围 soft [rad]", "硬限位 hard [rad]", "指令速度 [rad/s]", "s [rad/步]", "E [N m]",
                "Kp·s [N m]"],
               [[i, n, soft, hard, v, s_, e, inc] for i, (n, soft, hard, v, s_, e, inc) in enumerate(zip(
                   names, h["command_range_rad"], h["hard_limits_rad"], h["command_velocity_rad_s"],
                   h["position_increment_rad"], h["effort_limit_nm"], h["feedforward_increment_nm"]))]),
        "",
        "### 1.4 仅仿真（真机无法设置，仅供参考）",
        "",
        *table(["#", "关节", "armature [kg m²]", "jointFriction（USD 原值）", "关节速度上限 maxJointVelocity [rad/s]"],
               [[i, n, arm, fr, mv] for i, (n, arm, fr, mv) in enumerate(zip(
                   names, sim["sharpa"]["armature_kg_m2"], sim["sharpa"]["joint_friction"],
                   sim["sharpa"]["joint_max_velocity_rad_s"]))]),
        "",
        f"- 被动关节阻尼：不超过 {g(max(sim['sharpa']['passive_joint_damping_nm_s_rad']), 3)} N m s/rad，可忽略（Kd 只出现在 MIT 力矩律里）。",
        f"- 增益随机化：{', '.join(k for k in sim['pd_gains_randomized'] if k.startswith('hand_'))} 每个环境、每个关节乘 "
        f"U{g(sim['pd_gain_scale_range'])}（启动时抽取；PC 端前馈增量用名义 Kp）。",
        f"- 接触摩擦随机化（对数均匀）：{', '.join(f'{k} {g(v)}' for k, v in sim['contact_friction_ranges'].items())}。",
        f"- 物体质量随机化：物体基准质量 × {g(sim['object_mass_multipliers'])}（对数均匀），上限 {g(sim['object_max_mass_kg'])} kg。",
        "",
        "## 2. FR3（7 个关节）",
        "",
        "### 2.1 控制方式",
        "",
        f"- libfranka 调用：`{a['libfranka_control']}`，{g(a['callback_rate_hz'])} Hz 力矩回调。仿真里没有力矩低通"
        "（kMaxCutoffFrequency 关闭 libfranka 的低通）。limit_rate = true 只作安全网：指令力矩变化率由 IPC 保证"
        f"（≤ {g(a['torque_rate_limit_nm_s'])} N m/s，见下面的 IPC 要求），正常时它不起作用。",
        f"- 训练的阻抗律：`{a['impedance_law']}`。K、D、tau_max 见 2.2。",
        "- 重力补偿：仿真里是对整条关节链（含支架和手，按当前手指姿态）的重力补偿，作为关节力矩叠加；"
        "真机由机器人按自身模型加末端负载补偿，所以末端负载要按实物设置（Desk 或 `setLoad`）。"
        f"真机末端负载（实物 V3 AxialNut 支架 `{load['adapter']}` 含紧固件 {g(load['adapter_mass_kg'], 4)} kg + 手 URDF "
        f"{g(load['hand_mass_kg'], 4)} kg，手张开 home 姿态）：质量 {g(load['mass_kg'], 4)} kg，质心（flange/link8 系）"
        f"{g(load['com_flange_m'], 4)} m，绕质心惯量 {g(load['inertia_about_com_flange_kg_m2'], 3)} kg m²。"
        f"策略训练时的支架是 `{geo['mount_name']}`（仿真质量 {g(geo['adapter_mass_kg'], 4)} kg，不含紧固件）。"
        "S2 安装的各支架 link8 → C_MC 变换相同，只差支架的碰撞体和质量（用户 12-01：同一安装换支架不必重训）。",
        f"- 斜坡（IPC，{g(a['callback_rate_hz'])} Hz）：每个 {g(c['policy_rate_hz'])} Hz 目标到达时，从当前斜坡位置线性走向它，"
        f"用时 {g(ramp['duration_s'])} s，速率 = (目标 − 起点) / {g(ramp['duration_s'])} s；该速率在起点和终点各按速度包络"
        "取更严的一侧，包络限住时斜坡停在目标之前。斜坡期间 `q_ramp` 为线性插值、`qd_ramp` 为斜坡速率；斜坡结束后保持终点，"
        "`qd_ramp = 0`，直到下一个目标到达。",
        "- IPC 要求（不改训练）：`q_ramp` 按上面的线性斜坡；`qd_ramp` 在 1 kHz 下必须连续，它的每次变化（新的 60 Hz 段、"
        "斜坡先于下一个目标结束、包络截停、投影跳变）都按每关节速率 a_j 过渡，D_j · a_j = "
        f"{g(IPC_VELOCITY_TARGET_TORQUE_RATE_SHARE)} × {g(a['torque_rate_limit_nm_s'])} N m/s："
        f"a_j = {g([round(v, 1) for v in rate])} rad/s²（训练中执行速度的加速度上限 "
        f"{g(pc['max_joint_acceleration_rad_s2'])} rad/s² 对应 D × {g(pc['max_joint_acceleration_rad_s2'])} = "
        f"{g([round(d * pc['max_joint_acceleration_rad_s2']) for d in a['damping_nm_s_rad']])} N m/s，都在限内）。"
        f"每段的速度变化 ≤ {g(step_v, 3)} rad/s，在 {g([round(v, 1) for v in settle_ms])} ms 内过渡完；"
        f"与训练斜坡的累计差 ∫Δqd dt ≤ {g([round(v, 2) for v in lag_mrad])} mrad（乘 K 为 "
        f"{g([round(v, 3) for v in lag_nm])} N m），可忽略。",
        f"- 段的起点按 {g(c['policy_rate_hz'])} Hz 时间表（包的 seq / 时间戳，固定偏移计入臂指令延迟），不按收包时刻，"
        "按时到达的包不留 1 kHz 间隙；迟到的包：保持终点，`qd_ramp` 以同一速率 a_j 降到 0"
        f"（从 v_max 降到 0 需 {g([round(v) for v in late_ms])} ms）。",
        "- 速度包络（libfranka 0.15，系统镜像 5.9 以前的常数）：朝上限 "
        "`min(v_max, max(0, -offset + sqrt(max(0, gain (upper - q))))) - tolerance`，朝下限对称；"
        f"tolerance = {g(ramp['envelope_tolerance_rad_s'])} rad/s。",
        f"- PC 端指令（推理运行时已实现，`inference/core/geometry.cpp` 的 `command`）：动作 x → 有界请求 `{pc['bounded_request']}`（无指令滤波）→ "
        f"速度请求 = 请求 × v_max（动作尺度）→ 加速度限制 |v − v_prev| ≤ "
        f"{g(pc['max_joint_acceleration_rad_s2'])} rad/s² × {g(step_dt)} s = {g(pc['acceleration_step_rad_s'])} rad/s → "
        "保持目标 q* += v · dt → 投影到 `q_meas ± w`（anti-windup，w 见 2.2）→ 夹到关节限位内缩 "
        f"{g(pc['joint_limit_margin_rad'])} rad → 执行速度 = (q*_k − q*_(k−1)) / dt，限在 ±v_max。"
        "IPC 只接收 60 Hz 的 q*_k。",
        f"- windup 界 w = windup 力矩 / K + v_max × ({pc['windup_delay_ticks']} tick × {g(tick_ms, 4)} ms)"
        "（最大臂指令延迟 + 最大本体感知延迟）。",
        "",
        "### 2.2 每关节参数",
        "",
        *table(["#", "关节", "K [N m/rad]", "D [N m s/rad]", "tau_max [N m]", "关节限位 [rad]", "保持目标限位 [rad]",
                "速度上限 [rad/s]", "v_max（动作尺度）[rad/s]", "windup 力矩 [N m]", "windup 界 w [rad]"],
               [[i + 1, n, k, d, t, lim, held, vl, vm, wt, w] for i, (n, k, d, t, lim, held, vl, vm, wt, w) in enumerate(zip(
                   a["joint_names"], a["stiffness_nm_rad"], a["damping_nm_s_rad"], a["torque_limit_nm"],
                   a["joint_limits_rad"], pc["held_target_limits_rad"], a["velocity_limit_rad_s"],
                   pc["max_joint_speed_rad_s"], pc["windup_torque_nm"], pc["windup_bound_rad"]))]),
        "",
        *table(["#", "关节", "包络 offset [rad/s]", "包络 gain [rad/s²]", "包络 upper [rad]", "包络 lower [rad]"],
               [[i + 1, n, o, gn, u, lo] for i, (n, o, gn, u, lo) in enumerate(zip(
                   a["joint_names"], ramp["envelope_offset_rad_s"], ramp["envelope_gain_rad_s2"],
                   ramp["envelope_upper_rad"], ramp["envelope_lower_rad"]))]),
        "",
        "### 2.3 仅仿真（真机无法设置，仅供参考）",
        "",
        *table(["#", "关节", "armature [kg m²]", "名义摩擦 [N m]", "摩擦随机化 [N m]"],
               [[i + 1, n, arm, fr, rng] for i, (n, arm, fr, rng) in enumerate(zip(
                   a["joint_names"], sim["fr3"]["armature_kg_m2"], sim["fr3"]["friction_nominal_nm"],
                   sim["fr3"]["friction_randomization_nm"]))]),
        "",
        "- 摩擦随机化是机器人自身摩擦补偿之后的残余库仑摩擦（静 = 动），每环境每关节独立均匀抽取；"
        f"K、D 每环境每关节乘 U{g(sim['pd_gain_scale_range'])}（启动时抽取；PC 端 windup 界用名义 K）。",
        "",
        "### 2.4 起始姿态",
        "",
        f"- home：{g(a['start']['home_rad'])} rad；训练中 home 起始加每关节均匀噪声 ±{g(a['start']['home_noise_rad'])} rad。",
        "",
        "## 3. 公共",
        "",
        "### 3.1 节拍",
        "",
        f"- 物理 {g(c['physics_rate_hz'])} Hz（dt = {g(c['physics_dt_s'])} s），策略 {g(c['policy_rate_hz'])} Hz"
        f"（每 {c['decimation']} 个物理 tick 一步）。",
        "",
        "### 3.2 延迟与感知随机化（每回合抽取；真机实测应落在这些范围内）",
        "",
        *table(["量", "训练值", "换算"], [
            ["手指令延迟 hand_action_delay_ticks", sensing["hand_action_delay_ticks"],
             f"{g(sensing['hand_action_delay_ticks'][0] * tick_ms, 3)}–{g(sensing['hand_action_delay_ticks'][1] * tick_ms, 3)} ms"],
            ["臂指令延迟 arm_action_delay_ticks", sensing["arm_action_delay_ticks"],
             f"{g(sensing['arm_action_delay_ticks'][0] * tick_ms, 3)}–{g(sensing['arm_action_delay_ticks'][1] * tick_ms, 3)} ms"],
            ["本体感知延迟 proprioception_delay_ticks（臂和手）", sensing["proprioception_delay_ticks"],
             f"{g(sensing['proprioception_delay_ticks'][0] * tick_ms, 3)}–{g(sensing['proprioception_delay_ticks'][1] * tick_ms, 3)} ms"],
            ["物体位姿延迟 object_pose_delay_ticks", sensing["object_pose_delay_ticks"],
             f"{g(sensing['object_pose_delay_ticks'][0] * tick_ms, 3)}–{g(sensing['object_pose_delay_ticks'][1] * tick_ms, 3)} ms"],
            ["物体位姿延迟抖动 object_pose_delay_jitter_ticks", sensing["object_pose_delay_jitter_ticks"],
             f"每帧 U1 − U2，U ~ U{{0..{sensing['object_pose_delay_jitter_ticks']}}}，±{g(sensing['object_pose_delay_jitter_ticks'] * tick_ms, 3)} ms"],
            ["物体位姿帧周期 object_frame_period_ticks", sensing["object_frame_period_ticks"],
             f"{g(1000.0 / (sensing['object_frame_period_ticks'][0] * tick_ms), 3)} Hz"],
            ["物体位姿丢帧 object_frame_dropout", sensing["object_frame_dropout"], "每帧概率，丢帧时保持上一帧"],
            ["固定偏差（相机外参）位置 / 旋转", [sensing["object_fixed_bias_position_radius_m"],
                                       sensing["object_fixed_bias_rotation_max_rad"]],
             f"半径 {g(1000 * sensing['object_fixed_bias_position_radius_m'])} mm，"
             f"≤ {g(math.degrees(sensing['object_fixed_bias_rotation_max_rad']), 3)}°"],
            ["配准残差 位置 / 旋转", [sensing["object_fit_residual_position_radius_m"],
                                sensing["object_fit_residual_rotation_max_rad"]],
             f"半径 {g(1000 * sensing['object_fit_residual_position_radius_m'])} mm，"
             f"≤ {g(math.degrees(sensing['object_fit_residual_rotation_max_rad']), 3)}°"],
            ["每帧抖动 位置 std / 旋转", [sensing["object_jitter_position_std_m"], sensing["object_jitter_rotation_max_rad"]],
             f"{g(1000 * sensing['object_jitter_position_std_m'])} mm，"
             f"U[±{g(math.degrees(sensing['object_jitter_rotation_max_rad']), 3)}°]（各向同性轴）"],
            ["跟踪丢失 object_outage_rate_per_s", sensing["object_outage_rate_per_s"], "训练中关闭"],
            ["手关节读数噪声 位置 / 速度", [sensing["hand_joint_position_noise_std_rad"],
                                   sensing["hand_joint_velocity_noise_std_rad_s"]], "rad / rad/s（std）；臂关节读数无噪声"],
            ["手指令发送端保持 hand_hold", [sensing["hand_hold_probability"], sensing["hand_hold_joints"],
                                      sensing["hand_hold_steps"]], "每步概率 / 关节数 / 持续步数"],
            ["整条指令丢失 command_miss_probability", sensing["command_miss_probability"], "手和臂同时，每步概率"],
        ]),
        "",
        "### 3.3 关节顺序",
        "",
        f"- Sharpa（SDK 与策略同序）：{', '.join(h['joint_names'])}",
        f"- FR3：{', '.join(a['joint_names'])}",
        "",
        "### 3.4 基座、桌面与安装",
        "",
        f"- 世界系里 FR3 基座（link0）位于 {g(geo['base_position_m'])} m，姿态 xyzw {g(geo['base_quaternion_xyzw'])}；"
        f"桌面高度 z = {g(geo['table_top_z_m'])} m，与基座安装面齐平；训练中每回合基座相对桌面上下移动 "
        f"±{g(geo['table_height_shift_half_range_m'])} m。",
        f"- 桌面范围（世界系）x {g(geo['table_box_x_m'])} m、y {g(geo['table_box_y_m'])} m"
        f"（基座系 x {g([v - geo['base_position_m'][0] for v in geo['table_box_x_m']])} m），厚度 "
        f"{g(geo['table_box_thickness_m'])} m（仅仿真）；物体出界（世界系）x {g(geo['out_of_bounds_x_m'])}、"
        f"y {g(geo['out_of_bounds_y_m'])} m。",
        f"- 手的安装（训练）：`{geo['mount_name']}`；flange（link8）→ 掌心 C_MC 旋转 "
        f"{g(geo['mount_rotation_flange_to_palm'])}，平移 {g(geo['mount_translation_flange_to_palm_m'])} m；支架 "
        f"`{geo['adapter_file']}`，质量 {g(geo['adapter_mass_kg'])} kg（不含紧固件）。真机装 V3 AxialNut 支架（同一变换，"
        "负载见 2.1）；推理运行时在构造时核对安装名和变换。",
        "",
        "### 3.5 抬升高度",
        "",
        f"- 目标高度 T = 基座高度 + H，H ~ U{g(lift['target_height_above_base_range_m'])} m（每回合固定）；抬升指令输入 "
        f"(T − 物体高度) / {g(lift['full_rise_m'])} m，夹在 {g(lift['command_clamp'])}。",
        "",
        "## 4. 需上机核对（设置相同也可能不等价）",
        "",
        "1. tau_ff 的单位：固件 torque_source 为 CURRENT，SDK 的 tau_ff 经 current_coeff 换成电流；E（"
        f"{g(sorted(set(round(e, 4) for e in h['effort_limit_nm'])))} N m）与固件电流上限的对应关系未知；"
        "差动关节（拇指 CMC、拇指 MCP、四指 MCP 的 FE/AA）两台电机共用，真机力矩上限是耦合的，仿真是两个独立的 E。",
        "2. 增益：训练值是 MIT USD 的拟合值，不是固件标称值；"
        f"{len(out_of_range)}/22 个关节超出厂商推荐 Kp 范围：{'；'.join(out_of_range)}。需要用阶跃响应确认不振荡、"
        "跟踪与仿真一致。",
        "3. 末端负载与摩擦：仿真重力补偿按完整模型（含当前手指姿态）精确计算；真机按设置的固定负载补偿。2.1 的负载取"
        "设计质量表的 V3 含紧固件值，手质量取 URDF；上机称重核对后设置实物负载。"
        "真机自身的关节摩擦补偿残差应在仿真随机化范围（2.3）内。",
        "4. FR3 限位和速度包络用的是 libfranka 0.15、系统镜像 5.9 以前的常数；若实验室 FR3 升级到 5.9 及以上"
        "（libfranka ≥ 0.18），机器人自身的限位和包络会不同，需重新导出或保持旧版本。",
        "5. 延迟与物体位姿误差需实测并落在 3.2 的范围内；训练中跟踪丢失关闭，真机长时间丢失跟踪属于分布外。",
        "",
        "## 5. 来源",
        "",
        *table(["键", "来源"], [[f"`{key}`", source.replace("|", "\\|")] for key, source in s["sources"].items()]),
        "",
    ]
    return "\n".join(lines)


class _Dumper(yaml.SafeDumper):
    """Block style, a list of scalars (a per-joint row) on one line."""


_Dumper.add_representer(list, lambda dumper, data: dumper.represent_sequence(
    "tag:yaml.org,2002:seq", data, flow_style=all(not isinstance(v, (list, dict)) for v in data)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "inference"),
                        help="directory for robot_settings.yaml and ROBOT_SETTINGS.md")
    args = parser.parse_args()
    settings = robot_settings(args.checkpoint)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "robot_settings.yaml").write_text(yaml.dump(settings, Dumper=_Dumper, sort_keys=False, allow_unicode=True,
                                                       width=120, default_flow_style=False))
    (out / "ROBOT_SETTINGS.md").write_text(render_markdown(settings))
    print(f"wrote {out / 'robot_settings.yaml'} and {out / 'ROBOT_SETTINGS.md'}")


if __name__ == "__main__":
    main()
