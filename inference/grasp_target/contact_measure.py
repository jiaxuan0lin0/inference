"""The measured contact joints of grasps: the hand joints a grasp reaches under its held squeeze, as the dataset's
``hand_qpos_grasp_rad`` (the RL target) was made.

The procedure of ``sharpa_functional_grasp_squeeze_contact`` (README there; tool
logs/training/got_unstick_20261015/scratch/dataset_squeeze.py): PhysX at 240 Hz, gravity off. The training scene's
floating Sharpa hand (rubber USD, the same IdealPD actuators, the hand joints' mechanical stops as in training) with
its base held at the home pose, and the object kinematic. Each grasp, in its own cell:

1. the object leaves the cell for one step and the hand is set to the grasp's joints ``q``;
2. the object returns at ``palm_world o inv(palm_in_object)``, at most ``PRIMING_BATCH`` cells per physics step (the
   GPU broadphase drops pair events of mass teleports into contact);
3. the hand holds ``q`` for ``HOLD_S``;
4. its position target ramps to ``q + tau / kp`` in ``RAMP_S`` (``kp`` the hand actuator's stiffness, the target
   clamped to the joints' working range as the training controller clamps its commands);
5. the target holds ``SQUEEZE_S``, then the measured joints are read.

The dataset ran one cell per (object, scale) and its grasps one after another; here an object gets up to
``cells_per_object`` cells (copies of the same object, collisions filtered between cells) that take its grasps in
rounds, which changes nothing per grasp. :func:`measure_contact_joints` needs a running Kit app (AppLauncher);
``main`` is the command line for one object:

    python -m inference.grasp_target.contact_measure --grasps GRASPS.npz --object-usd OBJECT.usd \\
        --output CONTACT.npz --headless --device cuda:0
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manipulation.sharpa_hand import SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.constants import PHYSICS_FREQUENCY_HZ

HOLD_S = 0.1
RAMP_S = 0.25
SQUEEZE_S = 0.5
PRIMING_BATCH = 1024
CELL_SPACING_M = 1.0
AWAY_M = (0.0, 0.0, -20.0)


@dataclass
class ObjectGrasps:
    """One object and its grasps, in the object's frame (positions in metres at the spawn scale)."""

    usd_path: Path
    spawn_scale: float
    hand_qpos_pregrasp_rad: np.ndarray  # (N, 22), SHARPA_JOINT_NAMES order
    squeeze_joint_torque_nm: np.ndarray  # (N, 22)
    palm_position_object_m: np.ndarray  # (N, 3)
    palm_quaternion_object_xyzw: np.ndarray  # (N, 4)


@dataclass
class ContactJoints:
    hand_qpos_grasp_rad: np.ndarray  # (N, 22) measured joints under the held squeeze
    squeeze_command_rad: np.ndarray  # (N, 22) the held position target, clamped to the working range
    palm_shift_mm: np.ndarray  # (N,) deflection of the floating base under the squeeze


def measure_contact_joints(objects: list[ObjectGrasps], cells_per_object: int, device: str) -> list[ContactJoints]:
    """Measure every object's grasps (see the module docstring); one result per object, rows in its grasps' order."""

    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
    from isaaclab.cloner import filter_collisions
    from isaaclab.sim import SimulationContext
    from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
    from isaaclab_physx.physics import PhysxCfg
    from pxr import UsdGeom

    from manipulation.robots import FLOATING_SHARPA_CFG
    from manipulation.robots.sharpa_common import sharpa_urdf_joint_limits_rad
    from manipulation.robots.sharpa_floating_cfg import FLOATING_SHARPA_RUBBER_USD_PATH
    from manipulation.robots.sharpa_kinematics import SHARPA_ROOT_LINK_NAME

    joints = len(SHARPA_JOINT_NAMES)
    grasps = [len(item.hand_qpos_pregrasp_rad) for item in objects]
    object_cells = [min(count, cells_per_object) for count in grasps]
    owner = np.repeat(np.arange(len(objects)), object_cells)
    slot = np.concatenate([np.arange(count) for count in object_cells])
    count = len(owner)
    if count == 0:
        return [ContactJoints(np.zeros((0, joints), np.float32), np.zeros((0, joints), np.float32),
                              np.zeros(0, np.float32)) for _ in objects]
    rounds = max(math.ceil(n / c) for n, c in zip(grasps, object_cells) if c)

    physics = PhysxCfg(
        gpu_max_rigid_contact_count=2**24,
        gpu_max_rigid_patch_count=2**21,
        gpu_found_lost_pairs_capacity=2**23,
        gpu_found_lost_aggregate_pairs_capacity=2**25,
        gpu_total_aggregate_pairs_capacity=2**23,
        gpu_collision_stack_size=2**26,
        gpu_heap_capacity=2**26,
        gpu_temp_buffer_capacity=2**24,
    )
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1.0 / PHYSICS_FREQUENCY_HZ, device=device,
                                                    gravity=(0.0, 0.0, 0.0), physics=physics))
    stage = sim_utils.get_current_stage()
    device = sim.device

    # Cells on a grid: the hand at the cell origin, the object kinematic and away until its round.
    columns = math.ceil(math.sqrt(count))
    grid = np.stack(np.divmod(np.arange(count), columns), -1)[:, ::-1].astype(np.float64)
    grid_xy = (grid - 0.5 * (columns - 1)) * CELL_SPACING_M
    robot_spawn = FLOATING_SHARPA_CFG.spawn.replace(usd_path=str(FLOATING_SHARPA_RUBBER_USD_PATH),
                                                    activate_contact_sensors=False)
    object_rigid_props = sim_utils.RigidBodyPropertiesCfg(
        kinematic_enabled=True,
        disable_gravity=True,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=1,
        max_depenetration_velocity=5.0,
    )
    object_spawns = [sim_utils.UsdFileCfg(usd_path=str(item.usd_path), scale=(item.spawn_scale,) * 3,
                                          rigid_props=object_rigid_props) for item in objects]
    cell_paths = [f"/World/Cells/cell_{index:05d}" for index in range(count)]
    for index, cell in enumerate(cell_paths):
        UsdGeom.Xform.Define(stage, cell)
        x, y = float(grid_xy[index, 0]), float(grid_xy[index, 1])
        robot_spawn.func(f"{cell}/Robot", robot_spawn, translation=(x, y, 0.0))
        spawn = object_spawns[owner[index]]
        spawn.func(f"{cell}/Object", spawn, translation=(x + AWAY_M[0], y + AWAY_M[1], AWAY_M[2]))
    filter_collisions(stage, sim.cfg.physics_prim_path, "/World/collisions", cell_paths)
    robot = Articulation(FLOATING_SHARPA_CFG.replace(prim_path="/World/Cells/cell_.*/Robot", spawn=None))
    bodies = RigidObject(RigidObjectCfg(prim_path="/World/Cells/cell_.*/Object", spawn=None))
    sim.reset()
    if list(bodies.root_view.prim_paths) != [f"{cell}/Object" for cell in cell_paths]:
        raise RuntimeError("Rigid body view order differs from the spawn order.")
    if [path.split("/Robot")[0] for path in robot.root_view.prim_paths] != cell_paths:
        raise RuntimeError("Articulation view order differs from the spawn order.")
    dt = sim.get_physics_dt()

    hand_ids = robot.find_joints(list(SHARPA_JOINT_NAMES), preserve_order=True)[0]
    hand = torch.as_tensor(hand_ids, device=device, dtype=torch.long)
    palm_id = robot.find_bodies(SHARPA_ROOT_LINK_NAME)[0][0]
    actuator = robot.actuators["sharpa_hand"]
    order = [list(actuator.joint_names).index(name) for name in SHARPA_JOINT_NAMES]
    kp = actuator.stiffness.torch[0] if hasattr(actuator.stiffness, "torch") else actuator.stiffness[0]
    kp = kp.to(torch.float32)[order]
    # The training's hand limits (mdp/actions.py _apply_mechanical_stops): the joints get the URDF mechanical ranges,
    # the commands keep the authored working range.
    working = robot.data.joint_pos_limits.torch[0, hand].clone()
    mechanical = torch.tensor(sharpa_urdf_joint_limits_rad(tuple(SHARPA_JOINT_NAMES)), dtype=working.dtype,
                              device=device)
    robot.write_joint_position_limit_to_sim_index(
        limits=mechanical.unsqueeze(0).expand(count, -1, -1).contiguous(), joint_ids=hand_ids,
        warn_limit_violation=False)
    lower, upper = working[:, 0], working[:, 1]

    default = robot.data.default_joint_pos.torch.clone()
    zeros = torch.zeros_like(default)
    every = torch.arange(count, device=device)

    def step(joint_target: torch.Tensor) -> None:
        robot.set_joint_position_target_index(target=joint_target, full_data=True)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        bodies.update(dt)

    robot.write_joint_state_to_sim_index(position=default, velocity=zeros, full_data=True)
    for _ in range(round(0.2 / dt)):
        step(default)
    palm = robot.data.body_link_pose_w.torch[:, palm_id].clone()
    palm_r, palm_t = matrix_from_quat(palm[:, 3:7]), palm[:, :3]
    origin = torch.as_tensor(np.c_[grid_xy, np.zeros(count)], dtype=torch.float32, device=device)
    away = torch.cat([origin + torch.tensor(AWAY_M, device=device),
                      torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device).expand(count, 4)], -1)

    def stack(field: str) -> torch.Tensor:
        return torch.as_tensor(np.concatenate([getattr(item, field) for item in objects]), dtype=torch.float32,
                               device=device)

    q_all, tau_all = stack("hand_qpos_pregrasp_rad"), stack("squeeze_joint_torque_nm")
    p_all, r_all = stack("palm_position_object_m"), matrix_from_quat(stack("palm_quaternion_object_xyzw"))
    first_row = np.concatenate([[0], np.cumsum(grasps)])
    total = int(first_row[-1])
    contact = torch.full((total, joints), math.nan, device=device)
    command = torch.full_like(contact, math.nan)
    shift = torch.full((total,), math.nan, device=device)
    hold_steps, ramp_steps, squeeze_steps = (max(1, round(s / dt)) for s in (HOLD_S, RAMP_S, SQUEEZE_S))
    # Row of each cell in each round (-1: idle).
    local = slot[:, None] + np.arange(rounds)[None, :] * np.asarray(object_cells)[owner][:, None]
    padded_np = np.where(local < np.asarray(grasps)[owner][:, None], first_row[owner][:, None] + local, -1)
    padded = torch.as_tensor(padded_np, dtype=torch.long, device=device)

    for r in range(rounds):
        rows = padded[:, r]
        active = rows >= 0
        cells = every[active]
        rows_a = rows[active]
        q = default[:, hand].clone()
        q[active] = q_all[rows_a]
        goal = q.clone()
        goal[active] = torch.minimum(torch.maximum(q_all[rows_a] + tau_all[rows_a] / kp, lower), upper)
        # The object frame in the world: palm_world o inv(palm_in_object).
        object_r = palm_r[active] @ r_all[rows_a].transpose(-1, -2)
        object_t = palm_t[active] - (object_r @ p_all[rows_a].unsqueeze(-1)).squeeze(-1)
        pose = torch.cat([object_t, quat_from_matrix(object_r)], -1)
        # Objects away (old pairs lost) while the hand takes the grasp's joints, then back in batches.
        bodies.write_root_pose_to_sim_index(root_pose=away)
        target = default.clone()
        target[:, hand] = q
        robot.write_joint_state_to_sim_index(position=target, velocity=zeros, full_data=True)
        step(target)
        for start in range(0, len(cells), PRIMING_BATCH):
            batch = slice(start, start + PRIMING_BATCH)
            bodies.write_root_pose_to_sim_index(root_pose=pose[batch], env_ids=cells[batch])
            step(target)
        for _ in range(hold_steps):
            step(target)
        for i in range(ramp_steps):
            target[:, hand] = q + (i + 1) / ramp_steps * (goal - q)
            step(target)
        for _ in range(squeeze_steps):
            step(target)
        contact[rows_a] = robot.data.joint_pos.torch[:, hand][active]
        command[rows_a] = goal[active]
        palm_now = robot.data.body_link_pose_w.torch[:, palm_id, :3]
        shift[rows_a] = 1000.0 * torch.linalg.vector_norm(palm_now - palm_t, dim=-1)[active]

    contact, command, shift = contact.cpu().numpy(), command.cpu().numpy(), shift.cpu().numpy()
    return [ContactJoints(hand_qpos_grasp_rad=contact[a:b], squeeze_command_rad=command[a:b],
                          palm_shift_mm=shift[a:b]) for a, b in zip(first_row[:-1], first_row[1:])]


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Measured contact joints of one object's grasps.")
    parser.add_argument("--grasps", type=Path, required=True,
                        help="npz with hand_qpos_pregrasp_rad, squeeze_joint_torque_nm, palm_position_object_m, "
                             "palm_quaternion_object_xyzw (dexonomy_generate's output).")
    parser.add_argument("--object-usd", type=Path, required=True, help="The object's USD (mesh_prep's object.usd).")
    parser.add_argument("--spawn-scale", type=float, default=1.0)
    parser.add_argument("--cells", type=int, default=1024, help="Cells (object copies) measured in parallel.")
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    started = time.time()
    try:
        with np.load(args.grasps) as data:
            item = ObjectGrasps(args.object_usd, args.spawn_scale, data["hand_qpos_pregrasp_rad"],
                                data["squeeze_joint_torque_nm"], data["palm_position_object_m"],
                                data["palm_quaternion_object_xyzw"])
        result = measure_contact_joints([item], args.cells, args.device)[0]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, hand_qpos_grasp_rad=result.hand_qpos_grasp_rad,
                 squeeze_command_rad=result.squeeze_command_rad, palm_shift_mm=result.palm_shift_mm,
                 joint_names=np.asarray(SHARPA_JOINT_NAMES), seconds=time.time() - started)
        print(f"[contact_measure] {len(result.palm_shift_mm)} grasps in {time.time() - started:.1f} s", flush=True)
    except BaseException:
        import os
        import sys
        import traceback

        # Kit's exit hook reports 0 for a failed script: exit 1 so the caller sees the failure.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()


if __name__ == "__main__":
    main()
