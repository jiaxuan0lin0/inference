"""Candidate grasp targets of one new object: metric mesh -> mesh_prep -> dexonomy_generate -> contact_measure.

Each stage runs in its own interpreter (Dexonomy's environment for the first two, Isaac Lab's for the measurement):

    python -m inference.grasp_target.generate_targets --mesh MESH --name NAME --output DIR \\
        --dexonomy DEXONOMY_ROOT --coacd COACD --acvd ACVD \\
        --dexonomy-python ENV_DEXONOMY/bin/python --isaaclab-python ENV_ISAACLAB/bin/python --gpu 0

``DIR/targets.npz`` holds one row per grasp in the object frame (the mesh's frame, origin at its bounding-box centre,
metres): dexonomy_generate's fields plus the measured ``hand_qpos_grasp_rad`` (the RL target), ``squeeze_command_rad``
and ``palm_shift_mm``, the frame (``bounding_box_centre_in_mesh_frame_m``, ``normalisation_length_m``) and the input
``mesh_path``. ``DIR/timings.json`` has the stage times. :func:`command` is this command line for a settings mapping (the
onboarding node runs it with :func:`foreign_environment`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
# The settings of :func:`command` (the bringup configuration's ``grasp_targets`` section).
SETTINGS = ("dexonomy_python", "isaaclab_python", "dexonomy", "coacd", "acvd", "gpu", "workers", "cells")


def command(mesh: Path, name: str, output: Path, settings: dict) -> list[str]:
    """This module's command line for one mesh, run by ``settings["dexonomy_python"]`` (keys: :data:`SETTINGS`)."""
    return [str(settings["dexonomy_python"]), "-m", "inference.grasp_target.generate_targets", "--mesh", str(mesh),
            "--name", name, "--output", str(output), "--dexonomy", str(settings["dexonomy"]),
            "--coacd", str(settings["coacd"]), "--acvd", str(settings["acvd"]),
            "--dexonomy-python", str(settings["dexonomy_python"]), "--isaaclab-python", str(settings["isaaclab_python"]),
            "--gpu", str(settings["gpu"]), "--workers", str(settings["workers"]), "--cells", str(settings["cells"])]


def foreign_environment(pythonpath: list[Path]) -> dict:
    """The environment for another interpreter (Dexonomy's, Isaac Lab's): the caller's without its Python and library
    search paths - a sourced ROS 2 workspace puts its own there - and ``pythonpath`` as the Python path."""
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")}
    environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in pythonpath)
    return environment


def _stage(name: str, command: list[str], env: dict, log: Path) -> float:
    started = time.perf_counter()
    with log.open("w") as stream:
        stream.write(" ".join(command) + "\n")
        stream.flush()
        result = subprocess.run(command, cwd=REPOSITORY, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"{name} failed (exit {result.returncode}); see {log}")
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dexonomy", type=Path, required=True)
    parser.add_argument("--coacd", type=Path, required=True)
    parser.add_argument("--acvd", type=Path, required=True)
    parser.add_argument("--dexonomy-python", type=Path, required=True)
    parser.add_argument("--isaaclab-python", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--cells", type=int, default=1024, help="Parallel cells of the contact measurement.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    base = foreign_environment([REPOSITORY])
    timings = {}
    timings["mesh_prep_s"] = _stage("mesh_prep", [
        str(args.dexonomy_python), "-m", "inference.grasp_target.mesh_prep", "--mesh", str(args.mesh.resolve()),
        "--name", args.name, "--output", str(output), "--coacd", str(args.coacd.resolve()),
        "--acvd", str(args.acvd.resolve())], base, output / "mesh_prep.log")

    dexonomy_env = foreign_environment([REPOSITORY, args.dexonomy.resolve()])
    # One thread per worker process: Dexonomy's ADMM / eval pools run one grasp per process.
    dexonomy_env["OMP_NUM_THREADS"] = "1"
    timings["dexonomy_s"] = _stage("dexonomy_generate", [
        str(args.dexonomy_python), "-m", "inference.grasp_target.dexonomy_generate", "--object-dir", str(output),
        "--name", args.name, "--dexonomy", str(args.dexonomy.resolve()), "--output", str(output / "grasps.npz"),
        "--gpu", str(args.gpu), "--workers", str(args.workers)], dexonomy_env, output / "dexonomy_generate.log")

    timings["contact_measure_s"] = _stage("contact_measure", [
        str(args.isaaclab_python), "-m", "inference.grasp_target.contact_measure", "--grasps",
        str(output / "grasps.npz"), "--object-usd", str(output / "object.usd"), "--cells", str(args.cells),
        "--output", str(output / "contact.npz"), "--headless", "--device", f"cuda:{args.gpu}"], base,
        output / "contact_measure.log")

    frame = json.loads((output / "object_frame.json").read_text())
    with np.load(output / "grasps.npz") as grasps, np.load(output / "contact.npz") as contact:
        targets = {key: grasps[key] for key in grasps.files}
        for key in ("hand_qpos_grasp_rad", "squeeze_command_rad", "palm_shift_mm"):
            targets[key] = contact[key].astype(np.float32)
    targets["bounding_box_centre_in_mesh_frame_m"] = np.asarray(frame["bounding_box_centre_in_mesh_frame_m"])
    targets["normalisation_length_m"] = np.float64(frame["normalisation_length_m"])
    targets["object_usd"] = np.asarray(str(output / "object.usd"))
    targets["mesh_path"] = np.asarray(str(args.mesh.resolve()))
    np.savez(output / "targets.npz", **targets)
    timings["total_s"] = time.perf_counter() - started
    report = {"timings_s": timings, "mesh_prep": frame["timings_s"],
              "dexonomy": json.loads((output / "grasps.json").read_text()),
              "grasps": int(len(targets["grasp_type"]))}
    (output / "timings.json").write_text(json.dumps(report, indent=1))
    print(f"[generate_targets] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
