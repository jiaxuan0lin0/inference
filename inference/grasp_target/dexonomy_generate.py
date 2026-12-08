"""Dexonomy (GraspADMM) grasps of one prepared object, in the dataset's fields and the object frame.

The archived Sharpa Dexonomy checkout of the dataset's generator (its configs, the 33 Sharpa grasp templates
``assets/hand/sharpa/init_tmpl``, the hand ``assets/hand/sharpa/right.xml`` with the menagerie meshes) runs its own
three operations in order, unchanged: ``operate_init`` per template (template matching, the init filters),
``operate_grasp_admm`` (GraspADMM contact optimisation, squeeze and pregrasp) and ``operate_eval`` (MuJoCo, six force
directions). Only the Hydra overrides below differ from the defaults, as in this checkout's Sharpa GraspADMM run
(output/first_try_admm_sharpa: ``op.grasp.step=100``): the object's scene config, the output directory and the
devices / worker counts. The run that made the dataset itself is not archived (none of its rows is in that run). The
template library starts from the 33 initial templates (``tmpl_upd_mode=hybrid`` as configured; evolved templates of
this object reach no later init because the operations run in sequence).

Each successful grasp (``succ_grasp``) becomes one row; the object frame of mesh_prep (the scene is the normalised mesh
x L at the identity pose) is the dataset's object frame, so no transform is applied:

* ``palm_position_object_m`` (N, 3), ``palm_quaternion_object_xyzw`` (N, 4, w >= 0): Dexonomy's ``grasp_qpos``
  [:3] and [3:7] (w, x, y, z);
* ``hand_qpos_pregrasp_rad`` (N, 22): ``grasp_qpos[7:]`` (the stored grasp ~1 mm off its contacts; the dataset's
  ``hand_qpos_pregrasp_rad``), SHARPA_JOINT_NAMES order;
* ``squeeze_joint_torque_nm`` (N, 22): (squeeze_qpos - grasp_qpos)[7:] x the MJCF position gain of each joint
  (Dexonomy's squeeze target is grasp + J^T(10 f_QP) / kp, sim/mujoco_env.py get_squeeze_qpos);
* ``contact_offset`` (N + 1), ``contact_link`` (C), ``contact_point_object_m`` (C, 3), ``contact_normal_object``
  (C, 3): Dexonomy's hand-object contacts ``ho_c`` at the grasp in the dataset's convention, the point on the object's
  collision surface (``pos + 1.5 dist n``: Dexonomy stores mid - dist n; the dataset's points and these lie on the
  CoACD pieces within 0.01 mm) and the normal out of the object (-n; n points from the hand to the object);
  ``contact_links`` the hand bodies with collision geoms (MJCF order, the dataset's ``contact_links``);
* ``grasp_type`` (N,): the template name; ``dexonomy_pregrasp_qpos`` (N, 29): Dexonomy's own pregrasp (4.5 cm
  margin, palm pose + joints) for reference.

    python -m inference.grasp_target.dexonomy_generate --object-dir DIR --name NAME --dexonomy ROOT \\
        --output GRASPS.npz --gpu 0 --workers 32
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

ADMM_STEPS = 100
INIT_PROCESSES = 8


def compose(dexonomy: Path, op: str, overrides: list[str]):
    """Dexonomy's Hydra config for one operation (its config directory, its defaults)."""

    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir

    with initialize_config_dir(config_dir=str(dexonomy / "dexonomy" / "config"), version_base=None):
        return hydra_compose(config_name="base", overrides=[f"op={op}", "hand=sharpa", f"op_name={op}",
                                                            "hand_name=sharpa", *overrides])


def _log() -> None:
    """Dexonomy reports through ``logging`` (Hydra's format when it runs its own CLI)."""

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s", force=True)


def _seed() -> None:
    """dexonomy/main.py's seeds."""

    import random

    import torch

    np.random.seed(12)
    torch.manual_seed(12)
    random.seed(12)


def _init_templates(job: tuple) -> None:
    """``operate_init`` for some templates, in one process (spawned: CUDA stays out of the parent)."""

    dexonomy, overrides, templates = job
    from dexonomy.op.gen_init import operate_init

    _log()
    _seed()
    for template in templates:
        operate_init(compose(dexonomy, "init", [*overrides, f"tmpl_name={template}"]))


def mujoco_hand_model(xml_path: Path) -> dict:
    """Per hand joint (SHARPA_JOINT_NAMES order) the MJCF position gain, and the hand bodies with collision geoms."""

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    gain = {}
    for actuator in range(model.nu):
        joint = model.joint(model.actuator_trnid[actuator, 0]).name
        gain[joint] = float(model.actuator_gainprm[actuator, 0])
    colliding = sorted({int(model.geom_bodyid[geom]) for geom in range(model.ngeom)
                        if model.geom_contype[geom] != 0 or model.geom_conaffinity[geom] != 0})
    contact_links = [model.body(body).name for body in colliding]
    joint_order = [model.joint(j).name for j in range(model.njnt) if model.joint(j).name in gain]
    if joint_order != list(SHARPA_JOINT_NAMES):
        raise ValueError(f"The MJCF hand joint order differs from SHARPA_JOINT_NAMES: {joint_order}")
    return {"gain": np.array([gain[name] for name in SHARPA_JOINT_NAMES]), "contact_links": contact_links}


def collect(succ_dir: Path, hand: dict) -> dict[str, np.ndarray]:
    """The successful grasps in the dataset's fields (module docstring)."""

    paths = sorted(glob.glob(str(succ_dir / "**" / "*.npy"), recursive=True))
    links = {name: index for index, name in enumerate(hand["contact_links"])}
    rows = {key: [] for key in ("palm_position_object_m", "palm_quaternion_object_xyzw", "hand_qpos_pregrasp_rad",
                                "squeeze_joint_torque_nm", "grasp_type", "dexonomy_pregrasp_qpos", "source")}
    contact = {key: [] for key in ("contact_link", "contact_point_object_m", "contact_normal_object")}
    offset = [0]
    for path in paths:
        data = np.load(path, allow_pickle=True).item()
        grasp = np.asarray(data["grasp_qpos"], dtype=np.float64).reshape(-1)
        squeeze = np.asarray(data["squeeze_qpos"], dtype=np.float64).reshape(-1)
        wxyz = grasp[3:7] / np.linalg.norm(grasp[3:7])
        xyzw = np.r_[wxyz[1:], wxyz[:1]]
        rows["palm_position_object_m"].append(grasp[:3])
        rows["palm_quaternion_object_xyzw"].append(-xyzw if xyzw[3] < 0 else xyzw)
        rows["hand_qpos_pregrasp_rad"].append(grasp[7:])
        rows["squeeze_joint_torque_nm"].append((squeeze[7:] - grasp[7:]) * hand["gain"])
        rows["grasp_type"].append(str(data["tmpl_name"]))
        # Dexonomy stores its pregrasp sequence far-to-near ([::-2] of the margin ramp); the first is the 4.5 cm one.
        rows["dexonomy_pregrasp_qpos"].append(np.asarray(data["pregrasp_qpos"], dtype=np.float64)[0])
        rows["source"].append(os.path.relpath(path, succ_dir))
        ho = data["ho_c"]
        normal = np.asarray(ho["normal"], dtype=np.float64).reshape(-1, 3)
        distance = np.asarray(ho["dist"], dtype=np.float64).reshape(-1)
        contact["contact_point_object_m"].append(np.asarray(ho["pos"], dtype=np.float64).reshape(-1, 3)
                                                 + 1.5 * distance[:, None] * normal)
        contact["contact_normal_object"].append(-normal)
        contact["contact_link"].append(np.array([links[name] for name in ho["bn1"]], dtype=np.int64))
        offset.append(offset[-1] + len(distance))
    out = {
        "palm_position_object_m": np.asarray(rows["palm_position_object_m"], dtype=np.float32).reshape(-1, 3),
        "palm_quaternion_object_xyzw": np.asarray(rows["palm_quaternion_object_xyzw"], dtype=np.float32).reshape(-1, 4),
        "hand_qpos_pregrasp_rad": np.asarray(rows["hand_qpos_pregrasp_rad"], dtype=np.float32).reshape(-1, 22),
        "squeeze_joint_torque_nm": np.asarray(rows["squeeze_joint_torque_nm"], dtype=np.float32).reshape(-1, 22),
        "grasp_type": np.asarray(rows["grasp_type"]),
        "dexonomy_pregrasp_qpos": np.asarray(rows["dexonomy_pregrasp_qpos"], dtype=np.float32).reshape(-1, 29),
        "dexonomy_source": np.asarray(rows["source"]),
        "contact_offset": np.asarray(offset, dtype=np.int64),
        "contact_link": np.concatenate(contact["contact_link"]) if paths else np.zeros(0, np.int64),
        "contact_point_object_m": (np.concatenate(contact["contact_point_object_m"]).astype(np.float32) if paths
                                   else np.zeros((0, 3), np.float32)),
        "contact_normal_object": (np.concatenate(contact["contact_normal_object"]).astype(np.float32) if paths
                                  else np.zeros((0, 3), np.float32)),
        "contact_links": np.asarray(hand["contact_links"]),
        "joint_names": np.asarray(SHARPA_JOINT_NAMES),
    }
    return out


def generate(object_dir: Path, name: str, dexonomy: Path, work: Path, gpu: int, workers: int,
             admm_steps: int = ADMM_STEPS, init_processes: int = INIT_PROCESSES) -> tuple[dict, dict]:
    """Run init / grasp_admm / eval on the prepared object (mesh_prep's ``DIR/dexonomy``); returns the grasps and
    the stage timings [s]."""

    from dexonomy.util.file_util import get_template_names

    scene_cfgs = sorted(glob.glob(str(object_dir / "dexonomy" / "scene_cfg" / name / "floating" / "*.npy")))
    if len(scene_cfgs) != 1:
        raise FileNotFoundError(f"Expected one floating scene config of {name} under {object_dir}, got {scene_cfgs}.")
    common = [f"asset_root={dexonomy / 'assets'}", f"save_root={work}", f"exp_name={name}"]
    init_overrides = [*common, f"init_gpu=[{gpu}]", "n_worker=2", f"op.object.cfg_path={scene_cfgs[0]}"]
    cfg = compose(dexonomy, "init", init_overrides)
    templates = get_template_names(None, cfg.init_tmpl_dir)
    timings = {}

    started = time.perf_counter()
    groups = [templates[k::init_processes] for k in range(init_processes)]
    # Non-daemonic spawned workers: operate_init starts its own DataLoader workers.
    with ProcessPoolExecutor(len(groups), mp_context=multiprocessing.get_context("spawn")) as executor:
        list(executor.map(_init_templates, [(dexonomy, init_overrides, group) for group in groups if group]))
    timings["init_s"] = time.perf_counter() - started
    init_files = glob.glob(os.path.join(cfg.init_dir, "**", "*.npy"), recursive=True)

    from dexonomy.op.eval_data import operate_eval
    from dexonomy.op.gen_grasp_admm import operate_grasp_admm

    _seed()
    started = time.perf_counter()
    admm = compose(dexonomy, "grasp_admm", [*common, f"n_worker={workers}", f"op.grasp.step={admm_steps}"])
    os.makedirs(admm.log_dir, exist_ok=True)
    operate_grasp_admm(admm)
    timings["grasp_admm_s"] = time.perf_counter() - started
    grasp_files = glob.glob(os.path.join(admm.grasp_dir, "**", "*.npy"), recursive=True)

    started = time.perf_counter()
    evaluation = compose(dexonomy, "eval", [*common, f"n_worker={max(1, workers // 3)}"])
    os.makedirs(evaluation.log_dir, exist_ok=True)
    operate_eval(evaluation)
    timings["eval_s"] = time.perf_counter() - started

    hand = mujoco_hand_model(Path(cfg.hand.xml_path))
    grasps = collect(Path(evaluation.succ_grasp_dir), hand)
    counts = {"templates": len(templates), "init": len(init_files), "grasp_admm": len(grasp_files),
              "succ": len(grasps["grasp_type"])}
    return grasps, {"timings_s": timings, "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Dexonomy (GraspADMM) grasps of one prepared object.")
    parser.add_argument("--object-dir", type=Path, required=True, help="mesh_prep's output directory.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--dexonomy", type=Path, required=True, help="The Sharpa Dexonomy checkout.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=None, help="Dexonomy's output root (default: next to --output).")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--admm-steps", type=int, default=ADMM_STEPS)
    parser.add_argument("--init-processes", type=int, default=INIT_PROCESSES)
    args = parser.parse_args()
    _log()
    work = (args.work or args.output.parent / "dexonomy_output").resolve()
    grasps, report = generate(args.object_dir.resolve(), args.name, args.dexonomy.resolve(), work, args.gpu,
                              args.workers, args.admm_steps, args.init_processes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **grasps)
    (args.output.with_suffix(".json")).write_text(json.dumps(report, indent=1))
    print(f"[dexonomy_generate] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
