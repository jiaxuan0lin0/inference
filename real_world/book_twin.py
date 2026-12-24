#!/usr/bin/env python3
"""Choose an object, preview its tracked grasps, then press Enter to execute on the FR3."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
FP = ROOT / ".venv-fp"
if __name__ == "__main__" and (Path(sys.prefix) != FP or not os.environ.get("FP_TRT_DIR")):
    # The activation hook also configures TensorRT's native libraries and Python bindings.
    os.execv("/bin/bash", ["bash", "-c", 'source "$1" && shift && exec python "$@"',
                           "book-twin", str(FP / "bin/activate"), str(Path(__file__).resolve()), *sys.argv[1:]])
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(ROOT))

import cv2
import mujoco
import numpy as np
import trimesh
import yaml
import zmq

from inference.grasp_target.generate_targets import foreign_environment
from inference.grasp_preview import GraspOverlay, GraspTargets
from inference.mujoco_sim import FR3_XML, build_scene
from inference.perception.fp_live import L515Source, matrix_to_pose
from inference.perception.fp_tracking import pose_matrix
from inference.perception.fp_viewer import TargetNotVisible, detect_box, masked_crop, register
from inference.perception.sam3d import SAM3DReconstructor
from inference.perception.mujoco_camera import ColorIntrinsics, RGBD_CAMERA, load_sim_camera, rgbd_scene_option
from inference.perception.robot_view import RobotObserver
from inference.zmq_io import protocol as p
from inference.zmq_io.run_grasp import PolicyClient, run_reviewed_grasp
from real_world.run_session import check_processes, running

ARTIFACTS = ROOT / "artifacts"
SAVED_TARGETS = {
    "book": ARTIFACTS / "book-grasps-rerun-v7klne1m/grasps/targets.npz",
    "hammer": ARTIFACTS / "hammer-pipeline/grasps/targets.npz",
    "watering can": ARTIFACTS / "watering-can-grasps-76c11k7l/grasps/targets.npz",
    "glue gun": ARTIFACTS / "full-pipeline-dnpYhr/glue-gun-grasps/targets.npz",
}
TRACKING_MESHES = {
    SAVED_TARGETS["book"]: ARTIFACTS / "book-pipeline/book-sam3d-tracking.glb",
    SAVED_TARGETS["hammer"]: ARTIFACTS / "hammer-pipeline/hammer-tracking.glb",
}
WINDOW = "Live L515 and MuJoCo"


def select_object(name, targets):
    name = " ".join(name.split())
    if not name:
        raise ValueError("Enter an object name")
    key = " ".join(name.lower().replace("-", " ").replace("_", " ").split())
    if targets is None:
        targets = SAVED_TARGETS.get(key)
        if targets is None:
            return name, None
        name = key
    targets = targets.expanduser().resolve()
    if not targets.is_file():
        raise ValueError(f"Grasp targets file does not exist: {targets}")
    if key in SAVED_TARGETS and targets in SAVED_TARGETS.values() and targets != SAVED_TARGETS[key]:
        raise ValueError(f"These saved grasps belong to a different object. Choose the targets for {name}.")
    return name, targets


def object_dialog(targets):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Grasp preview")
    form = ttk.Frame(root, padding=16)
    form.grid(sticky="nsew")
    ttk.Label(form, text="Object name").grid(row=0, column=0, sticky="w")
    names = [name for name, path in SAVED_TARGETS.items() if path.is_file()]
    field = ttk.Combobox(form, values=names, width=36)
    field.grid(row=1, column=0, sticky="ew", pady=(4, 8))
    initial = "book" if targets is None else next(
        (name for name, path in SAVED_TARGETS.items() if path == targets.expanduser().resolve()), "")
    field.set(initial)
    field.selection_range(0, "end")
    field.focus_set()
    status = tk.StringVar()
    ttk.Label(form, textvariable=status, wraplength=350).grid(row=2, column=0, sticky="w")
    selection = None

    def preview(_event=None):
        nonlocal selection
        name = field.get()
        path = targets
        try:
            selection = select_object(name, path)
        except ValueError as err:
            status.set(str(err))
            return
        root.destroy()

    ttk.Button(form, text="Open preview", command=preview).grid(row=3, column=0, sticky="e", pady=(8, 0))
    root.bind("<Return>", preview)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.mainloop()
    return selection


def cache_directory(name):
    # Detector text can contain spaces, slashes or non-ASCII characters.
    key = " ".join(name.casefold().split())
    digest = hashlib.sha256(key.encode()).hexdigest()[:20]
    return ARTIFACTS / "live-objects" / digest


def reconstruct_object(args, attempt):
    print(f"Detecting and segmenting {args.object} with the L515", flush=True)
    camera = L515Source(serial=args.serial, color_fps=args.l515_color_fps, depth_preset="short-range")
    try:
        for _ in range(12):
            frame = camera.newest()
        intrinsics = camera.K.copy()
    finally:
        camera.close()
    try:
        box = detect_box(frame, args)
    except TargetNotVisible:
        raise ValueError(f"Could not detect {args.object!r}. Place it in view of the L515 and retry.") from None
    view, _ = masked_crop(frame, intrinsics, box, args)
    print(f"Reconstructing {args.object} with SAM3D", flush=True)
    result = SAM3DReconstructor(args.sam3d_url, attempt, target_faces=12000).reconstruct([view])
    if result.pose_base is None:
        raise ValueError("SAM3D returned a mesh without its camera pose")
    Path(result.mesh_path).replace(attempt / "object.glb")
    # masked_crop expresses this reconstruction in the optical frame.
    (attempt / "pose.json").write_text(json.dumps({
        "frame_id": "camera_color_optical_frame", "position_m": result.pose_base[:3].tolist(),
        "quaternion_xyzw": result.pose_base[3:].tolist(),
    }))


def generate_object_targets(attempt):
    work = attempt / "work"
    assets = ARTIFACTS / "full-pipeline-dnpYhr/grasp-work"
    dexonomy = assets / "dexonomy_sharpa"
    python = str(ROOT / ".venv/bin/python")
    env = foreign_environment([ROOT, assets / "dexonomy-deps", dexonomy])
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    output = work / "dexonomy-targets.npz"
    steps = [
        ("Mesh preparation", "laptop_mesh", [work, attempt / "object.glb"]),
        ("Dexonomy grasp generation", "fast_preview", [work, dexonomy, output]),
    ]
    for label, module, arguments in steps:
        log = attempt / f"{module}.log"
        print(f"{label} (log: {log})", flush=True)
        with log.open("w") as stream:
            step = subprocess.run([python, "-m", f"inference.grasp_target.{module}", *arguments],
                                  cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if step.returncode:
            raise RuntimeError(f"{label} failed. See {log}")
    return output


def prepare_object(args):
    directory = cache_directory(args.object)
    directory.mkdir(parents=True, exist_ok=True)
    targets = directory / "targets.npz"
    with (directory / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if targets.is_file():
            print(f"Loading saved grasp targets for {args.object}: {targets}", flush=True)
            return targets.resolve()
        # Older versions cached the same refined candidates separately for preview.
        candidates = directory / "preview-targets.npz"
        if not candidates.is_file():
            attempt = Path(mkdtemp(prefix="capture-", dir=directory))
            reconstruct_object(args, attempt)
            candidates = generate_object_targets(attempt)
        validated = GraspTargets(candidates)
        settings = yaml.safe_load((ROOT / "inference/robot_settings.yaml").read_text())["sharpa"]
        with np.load(candidates) as raw:
            if not np.array_equal(raw["joint_names"], settings["joint_names"]):
                raise ValueError("Dexonomy joint order does not match the Sharpa controller")
            data = {key: raw[key] for key in raw.files if key != "preview_only"}
        # Use the controller's hand position range for both the rendered grasp and the policy task.
        data["hand_qpos_grasp_rad"] = np.clip(validated.joints, *np.asarray(settings["command_range_rad"]).T)
        with TemporaryDirectory(dir=directory) as staging:
            prepared = Path(staging) / "targets.npz"
            np.savez(prepared, **data)
            prepared.replace(targets)
        print(f"Saved {len(validated.templates)} grasp targets for {args.object}: {targets}", flush=True)
        return targets


def latest(queue, item):
    try:
        queue.put_nowait(item)
    except Full:
        try:
            queue.get_nowait()
        except Empty:
            pass
        queue.put_nowait(item)


def capture(camera, tracking_frames, display_frames, stop, on_frame=None):
    """Feed tracking and display independently. A slow render can drop only its own frames."""
    while not stop.is_set():
        frame = camera.newest()
        if on_frame is not None:
            on_frame(frame)
        latest(tracking_frames, frame)
        latest(display_frames, frame)


def track(frames, updates, stop, K, transform, port, args, robot=None):
    """Track only the latest RGB-D sample and publish the original capture timestamp. ``robot``: the robot's view at a
    capture time, for the tracker's occlusion handling."""
    tracker = None
    retry_at = 0
    with ExitStack() as stack:
        publisher = None
        if port is not None:
            publisher = stack.enter_context(zmq.Context.instance().socket(zmq.PUB))
            publisher.linger = 0
            publisher.connect(f"tcp://127.0.0.1:{port}")
        while not stop.is_set():
            try:
                frame = frames.get(timeout=0.2)
            except Empty:
                continue
            if tracker is None or tracker.lost:
                if time.monotonic() < retry_at:
                    continue
                latest(updates, (None, 0, f"Detecting and segmenting {args.object}"))
                try:
                    tracker, _ = register(frame, K, None, None, args, previous=tracker, robot=robot)
                except (ValueError, OSError, RuntimeError) as error:
                    message = f"Looking for {args.object}" if isinstance(error, TargetNotVisible) else str(error)
                    latest(updates, (None, 0, message))
                    print(f"{args.object} registration: {message}", flush=True)
                    retry_at = time.monotonic() + 2
                continue  # Registration can take seconds. Verify against a new capture first.

            def deliver(estimate):
                """Publish the accepted pose before the tracker's bookkeeping and drawing."""
                pose = matrix_to_pose(transform @ pose_matrix(estimate.pose_base))
                if publisher is not None:
                    publisher.send_multipart(p.message(p.OBJECT_POSE, {
                        "stamp": estimate.stamp_s, "pose": pose, "camera_id": estimate.camera_id, "score": estimate.score,
                    }))
                latest(updates, (pose, estimate.stamp_s,
                                 f"{args.object} tracked | depth agreement {estimate.score:.0%}"))

            overlay, _, _ = tracker.step(frame, deliver)
            if overlay is None:
                latest(updates, (None, 0, tracker.reason))


def policy_services(stack, bind, *, execute=True):
    session = uuid4().hex
    directory = Path(stack.enter_context(TemporaryDirectory(prefix="book-twin-")))
    config = yaml.safe_load((ROOT / "inference/zmq_io/config.yaml").read_text())
    ports = config["zmq"]
    ports["bind_host"] = "127.0.0.1"
    # Keep the controller's tested LAN port and isolate all five internal channels per window.
    with ExitStack() as reservations:
        for channel in ("state_port", "arm_port", "hand_port", "diagnostics_port", "control_port"):
            reservation = reservations.enter_context(socket.socket())
            reservation.bind(("127.0.0.1", 0))
            ports[channel] = reservation.getsockname()[1]
    path = directory / "policy.yaml"
    path.write_text(yaml.safe_dump(config))
    command = [str(ROOT / ".venv/bin/python"), "-u", "-m"]
    processes = {"policy server": stack.enter_context(running(command + [
        "inference.zmq_io.policy_server", "--config", str(path), "--require-hardware", "--continuous",
        "--preview-session", session,
    ]))}
    client = PolicyClient(port=ports["control_port"], timeout_s=0.25)
    processes["remote policy"] = stack.enter_context(running(command + [
        "real_world.remote_policy", "--bind", bind, "--grasp-policy-host", "127.0.0.1",
        "--policy-config", str(path), *(["--execute"] if execute else []),
    ]))
    return (processes, client, session, ports["state_port"], ports["diagnostics_port"],
            config["policy"]["object_age_training_max_s"])


def display(rgb, simulation, tracking, robot, controls):
    comparison = np.hstack((cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), simulation))
    footer = np.full((76, comparison.shape[1], 3), (28, 25, 24), np.uint8)
    for y, message in ((28, f"L515   {tracking}     |     MuJoCo   {robot}"), (60, controls)):
        cv2.putText(footer, message, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.73, (242, 242, 242), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, np.vstack((comparison, footer)))


def live_scene(stack, mesh, transform, K, w, h):
    settings = yaml.safe_load((ROOT / "inference/robot_settings.yaml").read_text())
    model, data, joints, _, _ = build_scene(
        FR3_XML, trimesh.load(mesh, force="mesh", process=False), np.eye(4), 1, settings,
        transform, camera_intrinsics=ColorIntrinsics(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]),
    )
    # The live twin and FoundationPose share the GPU. Decorative render passes
    # can delay a verified camera pose past the policy freshness deadline.
    model.vis.quality.offsamples = 0
    renderer = stack.enter_context(mujoco.Renderer(model, height=h, width=w))
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    offset = model.joint("object_free").qposadr.item()
    data.qpos[offset + 2] = -10  # Off camera until the first live estimate.
    return model, data, joints, renderer, offset


def run(args):
    cv2.setNumThreads(1)
    targets = GraspTargets(args.targets)
    preview_only = args.fast_preview or targets.preview_only
    if args.grasp_count is None:
        args.grasp_count = min(10, len(targets.templates))
    if not 1 <= args.grasp_count <= len(targets.templates):
        raise ValueError(f"Choose --grasp-count between 1 and {len(targets.templates)}")
    rows = targets.select(args.grasp_count)
    args.mesh = args.tracking_mesh or TRACKING_MESHES.get(args.targets, targets.mesh)
    transform, _ = load_sim_camera(args.calibration)
    with ThreadPoolExecutor(max_workers=3) as pool, ExitStack() as stack:
        camera = L515Source(serial=args.serial, color_fps=args.l515_color_fps, depth_preset="short-range", require_capture_time=True)
        stack.callback(camera.close)
        frame = camera.newest()
        K = camera.K.copy()
        h, w = frame.color.shape[:2]
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        stack.callback(cv2.destroyAllWindows)
        cv2.resizeWindow(WINDOW, 1500, round(1500 * (h + 76) / (2 * w)))
        display(frame.color, np.zeros_like(frame.color), "Starting", "Loading scene and policy", "")
        cv2.waitKey(1)
        processes, client, session, port, diagnostics_port, max_age = policy_services(
            stack, args.bind, execute=not preview_only)
        frames, display_frames, updates = Queue(maxsize=1), Queue(maxsize=1), Queue(maxsize=1)
        stop = Event()
        camera_worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="l515"))
        capturing = camera_worker.submit(capture, camera, frames, display_frames, stop)
        stack.callback(stop.set)
        robot = RobotObserver.connect(transform, f"tcp://127.0.0.1:{diagnostics_port}", stop)
        tracking = pool.submit(track, frames, updates, stop, K, transform, port, args, robot)
        model, data, joints, renderer, offset = live_scene(stack, targets.mesh, transform, K, w, h)
        option = rgbd_scene_option()
        ghost = GraspOverlay(model, joints[7:])
        selected = 0
        pose, stamp, tracking_text = None, 0, f"Detecting and segmenting {args.object}"
        status, status_job, next_poll = {}, None, 0
        submission = None
        executing = False
        notice = ""
        had_feedback = False
        show_report = True
        try:
            while True:
                check_processes(processes)
                if tracking.done():
                    tracking.result()
                    break
                if capturing.done():
                    capturing.result()
                    break
                try:
                    frame = display_frames.get(timeout=0.05)
                except Empty:
                    pass  # Keep the UI responsive while waiting for the next capture.
                try:
                    pose, stamp, tracking_text = updates.get_nowait()
                except Empty:
                    pass
                current = pose is not None and -0.01 <= time.time() - stamp <= max_age
                if pose is not None:
                    data.qpos[offset:offset + 7] = pose[[0, 1, 2, 6, 3, 4, 5]]
                if status_job is not None and status_job.done():
                    try:
                        status = status_job.result()
                    except TimeoutError:
                        status = {}
                    status_job = None
                    if status and status.get("preview_session") != session:
                        raise RuntimeError("Unexpected policy server on this session's control port")
                    if executing and status and not status["running"]:
                        result = status.get("last_result")
                        if result:
                            notice = f"Episode ended: {result['end_reason']}"
                            if result.get("stale_topics"):
                                notice += " (" + ", ".join(result["stale_topics"]) + ")"
                            print(notice, flush=True)
                            executing = False
                if status_job is None and time.monotonic() >= next_poll:
                    status_job = pool.submit(client.status)
                    next_poll = time.monotonic() + 0.04
                if submission is not None and submission.done():
                    try:
                        reply = submission.result()
                        executing = reply["ok"]
                        notice = "Policy running" if executing else reply["error"]
                    except (TimeoutError, ValueError) as error:
                        notice = str(error)
                    print(notice, flush=True)
                    submission = None
                    status = {}
                    if status_job is not None:
                        status_job.cancel()
                        status_job = None
                robot = status.get("robot_state")
                feedback = robot is not None and -0.01 <= time.time() - robot["stamp"] <= 0.25
                if feedback:
                    data.qpos[joints] = np.r_[robot["arm_q"], robot["hand_q"]]
                    had_feedback = True
                busy = submission is not None or executing or status.get("running", False)
                ready = (not preview_only and current and feedback and status.get("hardware_enabled")
                         and status.get("object_pose") is not None)
                robot_text = "Live FR3 + Sharpa" if feedback else (
                    "Robot feedback stale" if had_feedback else "Waiting for controller | robot at reference pose")
                mujoco.mj_kinematics(model, data)
                mujoco.mj_camlight(model, data)
                renderer.update_scene(data, camera=RGBD_CAMERA, scene_option=option)
                if current and not busy:
                    ghost.draw(renderer.scene, targets, rows, selected, pose, show_markers=True)
                    if show_report:
                        print(f"Showing {args.object} grasp {selected} ({targets.templates[rows[selected]]})", flush=True)
                        show_report = False
                simulation = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                action = "Enter: start continuous policy" if ready else f"Waiting for live {args.object} and robot feedback"
                if preview_only:
                    action = "Preview only"
                controls = (f"Grasp {selected}   {targets.templates[rows[selected]]}   [ / ]: select   "
                            f"- / +: count ({len(rows)})   {action}")
                if busy:
                    if submission is not None:
                        controls = "Starting learned policy"
                    else:
                        controls = ("Executing on robot" if current and status.get("object_pose") else
                                    f"Robot execution | waiting for fresh {args.object} pose")
                        controls += "   Space: stop and return to preview"
                tracking_label = f"{args.object} pose stale" if pose is not None and not current else tracking_text
                display(frame.color, simulation, tracking_label, robot_text, f"{controls}   Q: close   {notice}")
                key = cv2.waitKey(1) & 0xff
                if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if busy:
                    if key == ord(" ") and submission is None:
                        try:
                            client.cancel()
                        except TimeoutError:
                            notice = "Waiting for stop acknowledgement"
                    continue
                if key in (10, 13) and ready and time.time() - stamp <= max_age:
                    task = dict(mesh_path=str(targets.mesh), **targets.task(rows[selected]))
                    submission = pool.submit(run_reviewed_grasp, PolicyClient(port=client.port), task, 0.30,
                                             pose.copy(), session)
                    notice = ""
                elif key in (ord("["), ord("]")):
                    selected = (selected + (1 if key == ord("]") else -1)) % len(rows)
                    notice, show_report = "", True
                elif key in (ord("-"), ord("="), ord("+")):
                    row = rows[selected]
                    count = min(len(targets.templates), max(1, len(rows) + (-1 if key == ord("-") else 1)))
                    rows = targets.select(count)
                    selected = rows.index(row) if row in rows else 0
                    notice, show_report = "", True
                elif ord("0") <= key <= ord("9") and key - ord("0") < len(rows):
                    selected = key - ord("0")
                    notice, show_report = "", True
        finally:
            if submission is not None or executing or status.get("running"):
                try:
                    client.cancel()
                except TimeoutError:
                    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", help="object name for detection (opens the object picker when omitted)")
    parser.add_argument("--fast-preview", action="store_true",
                        help="open the live grasp preview with robot execution disabled")
    parser.add_argument("--targets", type=Path, help="grasp targets for this object")
    parser.add_argument("--grasp-count", type=int, help="initial candidate count (default: up to 10)")
    parser.add_argument("--tracking-mesh", type=Path, help="lighter tracking mesh in the same frame as the targets")
    parser.add_argument("--calibration", type=Path, default=ROOT / "inference/l515_camera.yaml")
    parser.add_argument("--l515-color-fps", type=int, choices=(30, 60), default=30,
                        help="L515 color rate; inference.perception.l515_latency measures which one arrives earlier")
    parser.add_argument("--serial", default="")
    parser.add_argument("--bind", default="tcp://172.16.0.51:5555", help="controller-facing remote_policy endpoint")
    parser.add_argument("--owl-url", default="http://127.0.0.1:4000/owl_detect")
    parser.add_argument("--sam-url", default="http://127.0.0.1:4000/sam_mask_by_bbox")
    parser.add_argument("--sam3d-url", default="http://127.0.0.1:4021/sam3d_query")
    parser.set_defaults(save_mesh=None, track_refine_iter=2)
    try:
        args = parser.parse_args()
        selection = object_dialog(args.targets) if args.object is None else select_object(args.object, args.targets)
        if selection is not None:
            args.object, args.targets = selection
            if args.targets is None:
                args.targets = prepare_object(args)
            run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
