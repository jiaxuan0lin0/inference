"""Generate and preview grasps, then run the operator's selection on the robot."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
import webbrowser
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import yaml

from inference.grasp_target import generate_targets
from inference.grasp_target.candidates import COUNT
from inference.zmq_io import protocol as p
from inference.zmq_io.run_grasp import PolicyClient, candidate

ROOT = generate_targets.REPOSITORY
LOCALHOST = "127.0.0.1"
GRASP_CONFIG_TEMPLATE = ROOT / "inference/ros2/src/bringup/config/inference.yaml"
DEFAULT_CALIBRATION = ROOT / "inference/l515_camera.yaml"


@contextmanager
def running(command: list[str]):
    with subprocess.Popen(command, cwd=ROOT, start_new_session=True) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def read_status(client: PolicyClient, processes: dict) -> dict:
    check_processes(processes)
    try:
        return client.status()
    except TimeoutError:
        return {}


def check_processes(processes: dict) -> None:
    for name, child in processes.items():
        if child.poll() is not None:
            raise RuntimeError(f"{name} exited with status {child.returncode}")


def wait_for_pose(client: PolicyClient, processes: dict, timeout: float, *, require_hardware: bool = False) -> np.ndarray:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = read_status(client, processes)
        if status.get("running"):
            raise RuntimeError("a grasp is already running")
        pose = status.get("object_pose")
        if pose is not None and (not require_hardware or status.get("hardware_enabled")):
            return p.ObjectPose.decode(pose).pose
        time.sleep(0.2)
    if require_hardware:
        raise RuntimeError("timed out waiting for the execution-enabled FR3 and Sharpa bridge and live object tracking")
    raise RuntimeError("timed out waiting for a calibrated object pose. Select the object in the L515 viewer.")


def wait_for_rgb(newest_frame, processes: dict, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        check_processes(processes)
        frame = newest_frame()
        if frame is not None:
            return frame
        time.sleep(0.025)
    raise RuntimeError("timed out waiting for L515 RGB frames")


def onboard(args: argparse.Namespace) -> Path:
    output = args.output / "onboarding"
    subprocess.run([str(args.fp_python), "-m", "inference.perception.onboard", "--l515",
                    "--calibration", str(args.calibration), "--serial", args.serial,
                    "--objects", args.object, "--output", str(output), "--owl-url", args.owl_url,
                    "--sam-url", args.sam_url, "--sam3d-url", args.sam3d_url], cwd=ROOT, check=True)
    manifest = json.loads((output / "results.json").read_text())
    objects = [entry for entry in manifest["objects"] if entry["accepted"]]
    if len(objects) != 1:
        raise RuntimeError(f"expected one accepted object, found {len(objects)}. See {output / 'results.json'}")
    return output / objects[0]["mesh"]


def prepare_targets(args: argparse.Namespace, settings: dict, *, minimum: int = COUNT) -> tuple[Path, Path]:
    if args.targets:
        with np.load(args.targets) as rows:
            mesh = Path(str(rows["mesh_path"])).resolve()
        targets = args.targets
    else:
        mesh = args.mesh or onboard(args)
        work = args.output / "grasp_targets"
        subprocess.run(generate_targets.command(mesh, "object", work, settings), cwd=ROOT, check=True,
                       env=generate_targets.foreign_environment([ROOT]))
        targets = work / "targets.npz"
    if not mesh.is_file():
        raise ValueError(f"mesh file does not exist ({mesh})")
    with np.load(targets) as rows:
        if len(rows["grasp_type"]) < minimum:
            raise ValueError(f"the target generator produced {len(rows['grasp_type'])} grasps. {minimum} required.")
    return targets, mesh


def show_preview(targets: Path, settings: dict, output: Path, pose: np.ndarray,
                 *, preview_session: str | None = None) -> Path:
    output.mkdir()
    pose_file = output / "object_pose.json"
    pose_file.write_text(json.dumps({"frame_id": "fr3_link0", "position_m": pose[:3].tolist(),
                                    "quaternion_xyzw": pose[3:].tolist()}))
    subprocess.run([settings["dexonomy_python"], "-m", "inference.grasp_target.render_candidates",
                    "--targets", str(targets), "--dexonomy", settings["dexonomy"],
                    "--pose-file", str(pose_file), "--output", str(output), "--exact-count"], cwd=ROOT, check=True,
                   env=generate_targets.foreign_environment([ROOT]))
    manifest = output / "candidates.json"
    if preview_session is not None:
        data = json.loads(manifest.read_text())
        data["preview_session"] = preview_session
        ready = manifest.with_suffix(".tmp")
        ready.write_text(json.dumps(data, indent=2) + "\n")
        ready.replace(manifest)
    image = output / "candidates.png"
    print(f"Grasp preview: {image}", flush=True)
    try:
        webbrowser.open(image.as_uri())
    except webbrowser.Error:
        pass
    return manifest


def publish_previews(args: argparse.Namespace, settings: dict, targets: Path, client: PolicyClient,
                     processes: dict, preview_session: str, control_port: int) -> None:
    pose = wait_for_pose(client, processes, args.ready_timeout)
    for index in count(1):
        manifest = show_preview(targets, settings, args.output / f"preview-{index:02d}", pose,
                                preview_session=preview_session)
        example = [sys.executable, "-m", "inference.zmq_io.run_grasp", "--port", str(control_port), "pick",
                   "--preview", str(manifest), "--label", "3", "--lift-height-m", str(args.lift_height_m)]
        print("Pick a label from 0 to 9 and run the command in a second terminal. Example for label 3:", flush=True)
        print(shlex.join(example), flush=True)
        while True:
            time.sleep(0.5)
            status = read_status(client, processes)
            if status.get("running") or status.get("object_pose") is None:
                continue
            current = p.ObjectPose.decode(status["object_pose"]).pose
            if p.pose_moved(pose, current):
                print("The object moved. Review the updated candidates.", flush=True)
                pose = current
                break


def choose_grasp(manifest: Path) -> int | None:
    rows = json.loads(manifest.read_text())["candidates"]
    labels = {str(entry["label"]): entry["label"] for entry in rows}
    for entry in rows:
        print(f"  {entry['label']}  {entry['template']}")
    while True:
        try:
            answer = input("Enter 0–9 to execute that grasp on the real robot, or q to quit: ").strip()
        except EOFError:
            return None
        if answer.lower() == "q":
            return None
        if answer in labels:
            return labels[answer]


def run_grasp(args: argparse.Namespace, settings: dict, targets: Path, status_client: PolicyClient,
              client: PolicyClient, processes: dict) -> None:
    for preview_index in count(1):
        pose = wait_for_pose(status_client, processes, args.ready_timeout)
        manifest = show_preview(targets, settings, args.output / f"preview-{preview_index:02d}", pose)
        label = choose_grasp(manifest)
        if label is None:
            return
        current = wait_for_pose(status_client, processes, args.ready_timeout, require_hardware=True)
        if p.pose_moved(pose, current):
            print("The object moved since the preview. Review the updated candidates.", flush=True)
            continue
        reply = client.run_grasp(**candidate(targets, label, manifest=manifest), lift_height_m=args.lift_height_m,
                                 preview_pose=pose)
        if not reply["ok"]:
            if "object moved since the grasp preview" in reply["error"]:
                print("The object moved while the policy was loading. Review the updated candidates.", flush=True)
                continue
            raise RuntimeError(reply["error"])
        print(json.dumps(client.wait(), indent=2), flush=True)
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--object", help="object name to scan with the live L515")
    source.add_argument("--mesh", type=Path, help="existing metric mesh to generate grasps for")
    source.add_argument("--targets", type=Path, help="reuse an existing targets.npz and its mesh")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION,
                        help="L515 to FR3 base T_base_camera YAML (default: inference/l515_camera.yaml)")
    parser.add_argument("--output", required=True, type=Path, help="new directory for this session")
    user_config = Path.home() / "grasp_config.yaml"
    parser.add_argument("--grasp-config", type=Path, default=user_config if user_config.is_file() else GRASP_CONFIG_TEMPLATE,
                        help="YAML containing the existing grasp_targets settings")
    parser.add_argument("--policy-config", type=Path, default=ROOT / "inference/zmq_io/config.yaml")
    parser.add_argument("--fp-python", type=Path, default=ROOT / ".venv-fp/bin/python")
    parser.add_argument("--serial", default="", help="L515 serial number")
    parser.add_argument("--l515-color-fps", type=int, choices=(30, 60), default=30,
                        help="See python -m inference.perception.l515_latency")
    parser.add_argument("--owl-url", default="http://127.0.0.1:4000/owl_detect")
    parser.add_argument("--sam-url", default="http://127.0.0.1:4000/sam_mask_by_bbox")
    parser.add_argument("--sam3d-url", default="http://127.0.0.1:4021/sam3d_query")
    parser.add_argument("--lift-height-m", type=float, default=0.30)
    parser.add_argument("--ready-timeout", type=float, default=120, help="seconds to wait for camera or hardware")
    pick_mode = parser.add_mutually_exclusive_group()
    pick_mode.add_argument("--external-pick", action="store_true", help="keep tracking and accept picks from a second terminal")
    pick_mode.add_argument("--mujoco-ui", action="store_true", help="review grasps in MuJoCo and execute from the workbench")
    parser.add_argument("--grasp-count", type=int, default=COUNT, help="initial number of grasps in the MuJoCo workbench")
    args = parser.parse_args()
    if not math.isfinite(args.ready_timeout) or args.ready_timeout <= 0.0:
        parser.error("--ready-timeout must be finite and positive")
    if not 0.25 <= args.lift_height_m <= 0.35:
        parser.error("--lift-height-m must be in [0.25, 0.35]")
    if args.mujoco_ui and args.grasp_count <= 0:
        parser.error("--grasp-count must be positive")
    for flag in ("calibration", "output", "grasp_config", "policy_config", "fp_python", "mesh", "targets"):
        path = getattr(args, flag)
        if path is not None:
            setattr(args, flag, path.absolute())

    try:
        from inference.perception.fp_live import load_calibration
        from inference.perception.sam3d import validate_transform

        camera_calibration = load_calibration(args.calibration)
        validate_transform(camera_calibration, "T_base_camera")
        settings, paths = {}, ()
        if not (args.targets and args.mujoco_ui):
            settings = yaml.safe_load(args.grasp_config.read_text())["grasp_targets"]
            paths = ("dexonomy_python", "dexonomy") if args.targets else (
                "dexonomy_python", "dexonomy", "isaaclab_python", "coacd", "acvd")
        for key in paths:
            path = Path(settings[key]).expanduser().absolute()
            if not path.exists():
                raise ValueError(f"grasp_targets.{key} does not exist ({path})")
            settings[key] = str(path)
        for key, default in (("gpu", 0), ("workers", os.cpu_count() or 1), ("cells", 1024)):
            settings.setdefault(key, default)
        ports = yaml.safe_load(args.policy_config.read_text()).get("zmq", {})
        control_port = ports.get("control_port", p.CONTROL_PORT)
        client = PolicyClient(LOCALHOST, port=control_port, timeout_s=1)
        try:
            client.status()
        except TimeoutError:
            pass
        else:
            raise RuntimeError("the policy port is already in use. Stop the other policy server first.")
        args.output.mkdir(parents=True)
        targets, mesh = prepare_targets(args, settings, minimum=1 if args.mujoco_ui else COUNT)
        policy = [sys.executable, "-u", "-m", "inference.zmq_io.policy_server", "--require-hardware",
                  "--config", str(args.policy_config)]
        preview_session = uuid4().hex if args.external_pick or args.mujoco_ui else None
        if preview_session is not None:
            policy.extend(["--preview-session", preview_session])
        camera = [str(args.fp_python), "-m", "inference.perception.fp_viewer", "--mesh", str(mesh),
                  "--calibration", str(args.calibration), "--serial", args.serial, "--policy-host", LOCALHOST,
                  "--l515-color-fps", str(args.l515_color_fps),
                  "--state-port", str(ports.get("state_port", p.STATE_PORT)),
                  "--diagnostics-port", str(ports.get("diagnostics_port", p.DIAGNOSTICS_PORT))]
        with ExitStack() as stack:
            if args.mujoco_ui:
                from inference.perception.twin_stream import subscribe_frames

                stream_dir = stack.enter_context(TemporaryDirectory(prefix="grasp-twin-"))
                endpoint = f"ipc://{stream_dir}/rgb.sock"
                camera.extend(["--twin-stream", endpoint])
                newest_frame = stack.enter_context(subscribe_frames(endpoint))
            server = stack.enter_context(running(policy))
            viewer = stack.enter_context(running(camera))
            try:
                processes = {"policy server": server, "L515 viewer": viewer}
                if args.mujoco_ui:
                    from inference.grasp_ui import launch

                    first_frame = wait_for_rgb(newest_frame, processes, args.ready_timeout)
                    try:
                        launch(targets, first_frame.object_pose, count=args.grasp_count, lift_height_m=args.lift_height_m,
                               robot_client=client, session=preview_session,
                               newest_frame=newest_frame, first_frame=first_frame, camera_transform=camera_calibration,
                               check_processes=lambda: check_processes(processes))
                    finally:
                        try:
                            client.cancel()
                        except TimeoutError:
                            pass
                elif args.external_pick:
                    publish_previews(args, settings, targets, client, processes, preview_session, control_port)
                else:
                    operator = PolicyClient(LOCALHOST, port=control_port)
                    run_grasp(args, settings, targets, client, operator, processes)
            except KeyboardInterrupt:
                try:
                    client.cancel()
                except TimeoutError:
                    pass
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
