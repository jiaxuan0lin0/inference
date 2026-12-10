"""Measure Sharpa grasps in MuJoCo and select candidates reachable at the observed object pose."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from dexonomy.sim import HandCfg, MuJoCo_EvalCfg, MuJoCo_EvalEnv
from dexonomy.util.file_util import load_scene_cfg
from dexonomy.util.traj_util import get_planner
from inference.grasp_target.candidates import COUNT, in_base, select
from inference.grasp_target.render_candidates import scene_model
from inference.mujoco_sim import ROOT, FR3_XML, build_scene, load_pose


def measure(args):
    frame = json.loads((args.work / "object-frame.json").read_text())
    mesh_path = Path(frame["mesh"])
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    transform = load_pose(args.pose, args.calibration)
    object_pose = np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]
    settings = yaml.safe_load((ROOT / "inference/robot_settings.yaml").read_text())
    model, data, joints, _, _ = build_scene(FR3_XML, None, None, args.mass, settings)
    arm_indices = joints[:7]
    home = np.asarray(settings["fr3"]["start"]["home_rad"])
    arm_limits = np.asarray(settings["fr3"]["joint_limits_rad"])
    palm = model.body("right_hand_C_MC").id
    hand_limits = np.asarray(settings["sharpa"]["command_range_rad"])
    hand = scene_model(args.dexonomy, mesh.vertices, mesh.faces, object_pose)
    hand_data = mujoco.MjData(hand)
    joint_names = settings["sharpa"]["joint_names"]
    addresses = [hand.joint(name).qposadr.item() for name in joint_names]
    geometry = settings["common"]["geometry"]
    tabletop = geometry["table_top_z_m"] - geometry["base_position_m"][2]

    surfaces = []
    for i in range(hand.ngeom):
        geom = hand.geom(i)
        if geom.bodyid.item() > 0 and geom.contype.item() and geom.dataid.item() >= 0:
            surface = hand.mesh(geom.dataid.item())
            start = surface.vertadr.item()
            surfaces.append((i, hand.mesh_vert[start:start + surface.vertnum.item()]))
    if not surfaces:
        raise RuntimeError("Hand collision geometry missing")

    def clearance(position, quaternion, angles):
        hand_data.qpos[:7] = [*position, quaternion[3], *quaternion[:3]]
        hand_data.qpos[addresses] = angles
        mujoco.mj_kinematics(hand, hand_data)
        return min((vertices @ hand_data.geom_xmat[i].reshape(3, 3)[2]).min() + hand_data.geom_xpos[i, 2]
                   for i, vertices in surfaces) - tabletop

    def solve_arm(position, quaternion, seed):
        desired = Rotation.from_quat(quaternion)

        def residual(q):
            data.qpos[arm_indices] = q
            mujoco.mj_kinematics(model, data)
            rotation = Rotation.from_quat(data.xquat[palm], scalar_first=True)
            return np.r_[data.xpos[palm] - position, 0.1 * (desired * rotation.inv()).as_rotvec()]

        lower, upper = arm_limits.T
        fit = least_squares(residual, np.clip(seed, lower + 1e-6, upper - 1e-6), bounds=(lower, upper),
                            max_nfev=65, ftol=1e-6)
        return fit.x, np.linalg.norm(fit.fun[:3]), np.rad2deg(np.linalg.norm(fit.fun[3:]) / 0.1)

    scene = load_scene_cfg(frame["scene"])
    entry = scene["scene"][scene["task"]["obj_name"]]
    info = json.loads(Path(entry["info_path"]).read_text())
    entry["density"] = args.mass / (info["mass"] * np.prod(entry["scale"]))
    sim = MuJoCo_EvalEnv(HandCfg(str(args.dexonomy / "assets/hand/sharpa/right.xml"), freejoint=True),
                         scene, MuJoCo_EvalCfg(miu_coef=[0.6, 0.02]), debug_view=False)
    sim._model.opt.timestep *= 0.5
    sim._model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    sim._model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    with np.load(args.work / "dexonomy-grasps.npz", allow_pickle=False) as archive:
        grasps = dict(archive)
    sources = list((args.work / "results").glob("*/succ_grasp"))
    if len(sources) != 1:
        raise RuntimeError("Expected one Dexonomy force-closure output")
    valid, arm_seeds, hand_targets = [], [], []
    names = grasps["grasp_type"]
    if not len(names):
        raise RuntimeError("Dexonomy produced no force-closure grasps")
    # Try diverse poses first. Stop the expensive contact measurements once the preview is full.
    ranked = select(names, grasps["palm_position_object_m"], grasps["palm_quaternion_object_xyzw"],
                    frame["length_m"], fill=True, count=len(names))
    for index in ranked:
        source = grasps["dexonomy_source"][index]
        sample = np.load(sources[0] / source, allow_pickle=True).item()
        approach = np.asarray(sample["pregrasp_qpos"]).reshape(-1, 29)
        grasp = np.asarray(sample["grasp_qpos"]).reshape(29)
        squeeze = np.asarray(sample["squeeze_qpos"]).reshape(29)
        sim.reset_qpos(approach[0])
        planner = get_planner(scene["task"])
        ctrl, kinds, force, _ = planner.plan_trajectory(sim.get_active_obj_pose().copy(), approach, grasp, squeeze, None)
        sim.run_trajectory(ctrl, kinds, force, substep=10)
        sim.step_sim(substep=100)
        measured = sim.get_hand_qpos()[7:].copy()
        if not np.isfinite(measured).all() or any(warning.number for warning in sim._data.warning):
            continue
        measured = np.clip(measured, *hand_limits.T)
        # Dexonomy centres its collision mesh. Tracking and the learned policy use the original mesh frame.
        position, quaternion = in_base(object_pose, grasps["palm_position_object_m"][index] + frame["centre"],
                                       grasps["palm_quaternion_object_xyzw"][index])
        margin = clearance(position, quaternion, measured)
        for row in np.vstack([approach[::max(len(approach) // 5, 1)], grasp]):
            palm_pos, palm_quat = in_base(object_pose, row[:3] + frame["centre"], row[[4, 5, 6, 3]])
            margin = min(margin, clearance(palm_pos, palm_quat, row[7:]))
        if margin < 0.005:
            continue
        arm, linear, angle = solve_arm(position, quaternion, home)
        if linear > 0.004 or angle > 5:
            alternate = home.copy()
            alternate[0] = 0.35 if position[1] >= 0 else -0.35
            arm, linear, angle = solve_arm(position, quaternion, alternate)
        if linear <= 0.004 and angle <= 5:
            valid.append(index)
            arm_seeds.append(arm)
            hand_targets.append(measured)
            if len(valid) == COUNT:
                break
    if not valid:
        raise RuntimeError("No measured grasp passed the table clearance and endpoint IK checks at the observed pose")
    indices = np.asarray(valid)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "targets.npz", mesh_path=str(mesh_path.resolve()), grasp_type=grasps["grasp_type"][indices],
             palm_position_object_m=grasps["palm_position_object_m"][indices] + frame["centre"],
             palm_quaternion_object_xyzw=grasps["palm_quaternion_object_xyzw"][indices],
             hand_qpos_grasp_rad=np.asarray(hand_targets), normalisation_length_m=frame["length_m"],
             joint_names=grasps["joint_names"], arm_q_seed_rad=np.asarray(arm_seeds))
    print(f"Prepared {len(valid)} reachable grasps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("work", "dexonomy", "pose", "calibration", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--mass", type=float, required=True)
    measure(parser.parse_args())
