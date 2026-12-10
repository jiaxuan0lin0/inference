"""Generate a small set of Dexonomy ADMM grasp poses for the live preview."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from inference.grasp_target.candidates import COUNT, select
from inference.grasp_target.dexonomy_generate import _init_templates, _seed, compose
from manipulation.sharpa_hand import SHARPA_JOINT_NAMES


def generate(work, dexonomy, output):
    from dexonomy.op.gen_grasp_admm import operate_grasp_admm
    from dexonomy.util.file_util import get_template_names

    frame = json.loads((work / "object-frame.json").read_text())
    common = [f"asset_root={dexonomy / 'assets'}", f"save_root={work / 'preview-results'}", "exp_name=preview"]
    init = [*common, "init_gpu=[0]", "n_worker=2", f"op.object.cfg_path={frame['scene']}", "op.epoch=1"]
    cfg = compose(dexonomy, "init", init)
    templates = sorted(get_template_names(None, cfg.init_tmpl_dir))
    if not templates:
        raise ValueError(f"No Dexonomy grasp templates found in {cfg.init_tmpl_dir}")
    np.random.default_rng(12).shuffle(templates)
    admm = compose(dexonomy, "grasp_admm", [*common, "n_worker=6", "op.grasp.step=85"])
    Path(admm.log_dir).mkdir(parents=True, exist_ok=True)
    _seed()
    paths = []
    # GPU template matching stays in a separate process from the CPU ADMM worker pool.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as executor:
        start = 0
        while start < len(templates) and len(paths) < COUNT:
            remaining = COUNT - len(paths)
            batch = templates[start:start + min(3, remaining)]
            per_template = min(3, remaining // len(batch))
            overrides = [*init, f"op.filter.general.n_final={per_template}"]
            executor.submit(_init_templates, (dexonomy, overrides, batch)).result()
            start += len(batch)
            operate_grasp_admm(admm)  # Dexonomy skips initializations already processed in earlier batches.
            paths = sorted(Path(admm.grasp_dir).rglob("*.npy"))
            print(f"Refined {len(paths)} preview candidates after {start} templates", flush=True)
    if not paths:
        raise ValueError("Dexonomy refined no preview candidates for this mesh")
    samples = [np.load(path, allow_pickle=True).item() for path in paths]
    poses = np.stack([sample["grasp_qpos"].reshape(29) for sample in samples])
    positions = poses[:, :3] + frame["centre"]
    quaternions = poses[:, [4, 5, 6, 3]]
    names = np.array([sample["tmpl_name"] for sample in samples])
    rows = select(names, positions, quaternions, frame["length_m"], fill=True, count=COUNT)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, mesh_path=frame["mesh"], normalisation_length_m=frame["length_m"],
             grasp_type=names[rows], palm_position_object_m=positions[rows],
             palm_quaternion_object_xyzw=quaternions[rows], hand_qpos_grasp_rad=poses[rows, 7:],
             joint_names=np.asarray(SHARPA_JOINT_NAMES), preview_only=True)
    print(f"Saved {len(rows)} preview grasps to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "dexonomy", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    generate(args.work.resolve(), args.dexonomy.resolve(), args.output.resolve())
