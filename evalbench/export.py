"""Export what the MuJoCo evaluation plays from the training environment: its own plant, start states and rules' data.

    PYTHONPATH=<training tree>:<this tree> OMNI_KIT_ACCEPT_EULA=Y <the training environment's python> \
        evalbench/export.py --out <bundle dir> --target-set <the run's target set> [--objects <first slots>] \
        [--starts 64] [--num_envs 64] [--seed 0] --headless --device cuda:0 [env.<path>=<value> ...]

Run once per target set, the training tree first on the path. It builds the training's playback environment (the
configuration of inference/tools/capture_isaaclab.py), resets it until it has drawn ``--starts`` hover starts (the
object resting on the table, the open hand above it: how a deployed episode begins) and writes a bundle; no policy runs:

* ``scene.xml``: the MuJoCo model Newton's own solver compiled for one environment (robot, table, object 0), and
  ``plant.npz``: the surface class of every collider, the pair friction and pad compliance constants, the fingertip
  coverage maps, the hand drive's gains and limits;
* ``objects.npz``: per object its collision hulls, mass, centre of mass, inertia, the encoding the policy reads;
* ``episodes.npz``: the starts: joints, object pose, base position, the target, the lift height;
* ``targets.npz``: per played target the final palm pose and joints, the fingertip pads' way grids and reference
  orientations, the validated reference fingers and the reference hand's points (the judge's data).

Everything is in the environment frame (origin on the table top), metres, quaternions xyzw unless a name says wxyz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TASK = "Isaac-FunctionalGrasping-AdjustOnTable-v0"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def host(value) -> np.ndarray:
    """A torch tensor or Warp array as a NumPy copy."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return np.array(value.numpy() if hasattr(value, "numpy") else value)


def plant(env) -> dict:
    """The solver's compiled model and the contact law's constants (``manipulation/physics/newton``), one world."""
    solver = env.sim.backend_manager.backend.solver
    mj, pair, pads = solver.mj_model, solver.pair_friction, solver.pad_compliance
    table = solver.shape_table
    out = {"geom_names": np.array([mj.geom(i).name for i in range(mj.ngeom)])}
    # Each geom's Newton shape in the first environment, its class and the finger whose pad may cover it.
    mapping = host(solver.mjc_geom_to_newton_shape)
    shape = mapping[0] if mapping.ndim == 2 else mapping
    known = shape >= 0
    out["geom_class"] = np.where(known, table.shape_class[np.maximum(shape, 0)], -1)
    out["geom_cover_finger"] = np.where(known, table.cover_finger[np.maximum(shape, 0)], -1)
    pad = np.full(len(shape), -1)
    for finger, index in enumerate(table.pad_ids[0]):
        pad[shape == index] = finger
    out["geom_pad_finger"] = pad
    for name in ("pair_mu", "class_material", "torsion_table", "torsion_gain", "cover_frame", "cover_origin",
                 "cover_lower", "cover_cell", "cover_floor"):
        out[name] = host(getattr(pair, name))
    torsion = pair.cfg.pad_torsion
    out["torsion_law"] = np.array([torsion.exponent, torsion.r_min, torsion.r_max])
    out["pad_ke"], out["pad_kd"] = host(pads.pad_ke)[:len(FINGERS)], host(pads.pad_kd)[:len(FINGERS)]
    return out


def start_states(env, canon: list[int]) -> dict:
    """The environments' present start states (after a reset, before any step)."""
    import torch

    from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

    tracker, robot, body, origins = get_task_state(env), env.scene["robot"], env.scene["object"], env.scene.env_origins
    relative = lambda pose: torch.cat((pose[:, :3] - origins, pose[:, 3:]), -1)  # noqa: E731
    return {name: host(value) for name, value in {
        "joint_pos": robot.data.joint_pos.torch[:, canon], "object_pose": relative(body.data.root_link_pose_w.torch),
        "base_position": relative(robot.data.root_link_pose_w.torch)[:, :3], "target_id": tracker.episode_goal_index,
        "object": tracker._object_catalog.env_object_index, "lift_height": tracker.lift.step_rise}.items()}


def objects(env, records: dict, used: list[int], target_set) -> dict:
    """Every played object: its hulls, mass properties and the encoding the policy reads."""
    from manipulation.tasks.functional_grasping.core.mdp.object_shape import shape_object_name
    from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state
    from manipulation.tasks.functional_grasping.shape.point_tokens import PointTokenTable
    from manipulation.tasks.functional_grasping.shape.policy_table import PolicyShapeTable
    from scripts.functional_grasping.newton_producers.producer_scene import ObjectLibrary, target_specs

    catalog = get_task_state(env)._object_catalog
    by_key = {spec.key: spec for spec in target_specs(target_set.select(sorted(records)).objects)}
    names = [shape_object_name(spec.usd_path) for spec in catalog.specs]
    scales = [float(spec.scale) for spec in catalog.specs]
    shapes = PolicyShapeTable(env.cfg.shape_table_path, names, scales).global_inputs
    clouds = PointTokenTable(env.cfg.point_token_table_path, names, scales)
    library, out = ObjectLibrary(), {}
    for slot in used:
        asset = library.get(by_key[catalog.keys[slot]])
        vertices = [np.asarray(piece.vertices) for piece in asset.pieces]
        out |= {
            f"{slot}_vertices": np.concatenate(vertices), f"{slot}_vertex_count": np.array([len(v) for v in vertices]),
            f"{slot}_faces": np.concatenate([np.asarray(p.indices).reshape(-1, 3) for p in asset.pieces]),
            f"{slot}_face_count": np.array([len(p.indices) // 3 for p in asset.pieces]),
            f"{slot}_mass": np.array(asset.spec.mass), f"{slot}_com": np.array(asset.spec.com),
            f"{slot}_inertia": np.array(asset.spec.inertia), f"{slot}_hull": host(catalog.hull_points(slot)),
            f"{slot}_shape": host(shapes[slot]), f"{slot}_normals": host(clouds.normals[slot]),
            f"{slot}_points": host((clouds.points[slot] * clouds.scales[slot]).float())}
    return out


def targets(env, records: dict) -> dict:
    """Every played target: its grasp and the judge's data."""
    from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state, reference_finger_table

    tracker = get_task_state(env)
    way, (table, mask) = tracker.hand_node_way(), reference_finger_table(tracker)
    tips = [way.nodes.links.index(f"right_{finger}_DP") for finger in FINGERS]
    way_ids = {int(value): row for row, value in enumerate(host(way.targets))}
    table_ids = {int(value): row for row, value in enumerate(host(table.target_ids))}
    grasp_points, start, slot_grasp = host(way.grasp_points), host(way.grasp_start), host(way.slot_grasp)
    field, reference = host(way.field), host(way.reference)
    origin, centre, shape, offset = host(way.origin), host(way.centre), host(way.shape), host(way.offset)
    out = {"spacing": np.array(way.spacing), "unit": np.array(way.unit), "pad_offset": host(way.node_offset)[tips],
           "shared_points": host(way.shared_points)}
    for index, record in records.items():
        row, grasp = way_ids[int(index)], slot_grasp[way_ids[int(index)]]
        grids = field[row, tips]
        out |= {
            f"{index}_palm": np.array([*record.palm_position_object_m, *record.palm_quaternion_object_xyzw]),
            f"{index}_hand": np.array(record.hand_q_rad), f"{index}_pad_reference": reference[row, tips],
            f"{index}_way_origin": origin[grids], f"{index}_way_centre": centre[grids],
            f"{index}_way_shape": shape[grids],
            f"{index}_way_data": np.concatenate(
                [host(way.data[int(offset[g]):int(offset[g]) + int(shape[g].prod())]) for g in grids]),
            f"{index}_fingers": host(mask[table_ids[int(index)]]),
            f"{index}_points": grasp_points[start[grasp]:start[grasp + 1]]}
    return out


def restore_nominal(env) -> None:
    """The nominal plant, as the training's playback restores it: the evaluation draws its own randomization."""
    from manipulation.tasks.functional_grasping.core.scene.arm_friction import restore_nominal_arm_friction
    from manipulation.tasks.functional_grasping.core.scene.friction import restore_nominal_friction
    from manipulation.tasks.functional_grasping.core.scene.object_density import restore_nominal_density
    from manipulation.tasks.functional_grasping.core.scene.pad_stiffness import restore_nominal_pad_stiffness
    from manipulation.tasks.functional_grasping.core.scene.pd_gains import restore_nominal_pd_gains

    for restore in (restore_nominal_pd_gains, restore_nominal_arm_friction, restore_nominal_friction,
                    restore_nominal_density, restore_nominal_pad_stiffness):
        restore(env)


def write_bundle(out: Path, env, canon: list[int], episodes: dict, target_set) -> None:
    """The bundle's arrays for the starts ``episodes`` (``start_states`` rows); ``scene.xml`` is the solver's."""
    from manipulation.robots import FR3_SHARPA_ALL_JOINT_NAMES
    from manipulation.sharpa_hand import SHARPA_JOINT_NAMES
    from manipulation.tasks.functional_grasping.core.control.joint_index import explicit_hand_group

    drive, columns = explicit_hand_group(env.scene["robot"], SHARPA_JOINT_NAMES, env.device, "The export")
    records = {target.target_id: target for target in target_set.select(sorted(set(episodes["target_id"].tolist())))}
    used = sorted(set(episodes["object"].tolist()))
    np.savez(out / "episodes.npz", **episodes)
    np.savez(out / "plant.npz", **plant(env), hand_kp=host(drive.stiffness[:, columns])[0],
             hand_kd=host(drive.damping[:, columns])[0], hand_effort=host(drive.effort_limit[:, columns])[0],
             joint_names_canonical=np.array(FR3_SHARPA_ALL_JOINT_NAMES), env_origin=host(env.scene.env_origins)[0])
    np.savez(out / "objects.npz", **objects(env, records, used, target_set))
    np.savez(out / "targets.npz", **targets(env, records))
    print(f"[export] {len(episodes['target_id'])} starts, {len(used)} objects, {len(records)} targets", flush=True)


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import setup_preset_cli

    from inference.tools.capture_isaaclab import playback_cfgs

    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--objects", type=int, help="Only the targets of the first object slots.")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--starts", type=int, default=64, help="Hover starts to record.")
    parser.add_argument("--seed", type=int, default=0)
    args, overrides = setup_preset_cli(parser)
    overrides = [value for value in overrides if "=" in value]
    sys.argv = [sys.argv[0]]
    args.out.mkdir(parents=True, exist_ok=True)

    from manipulation.robots import FR3_SHARPA_ALL_JOINT_NAMES

    cfg, _, target_set, _ = playback_cfgs(args.target_set, overrides, num_envs=args.num_envs, device=args.device,
                                          seed=args.seed, objects=args.objects)
    cfg.sim.physics.solver_cfg.save_to_mjcf = str(args.out / "scene.xml")
    with launch_simulation(cfg, args):
        import gymnasium as gym

        from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER

        env = gym.make(TASK, cfg=cfg).unwrapped
        restore_nominal(env)
        canon, _ = env.scene["robot"].find_joints(list(FR3_SHARPA_ALL_JOINT_NAMES), preserve_order=True)
        starts = env.event_manager.get_term_cfg("reset_scene").func
        rows, found = [], 0
        while found < args.starts:
            env.reset()
            hover = host(starts.start_kind) == KIND_HOVER
            rows.append({name: value[hover] for name, value in start_states(env, canon).items()})
            found += int(hover.sum())
        episodes = {name: np.concatenate([row[name] for row in rows])[:args.starts] for name in rows[0]}
        write_bundle(args.out, env, canon, episodes, target_set)
        env.close()


if __name__ == "__main__":
    main()
