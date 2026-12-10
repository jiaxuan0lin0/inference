"""The operator's client of the policy server (bringup's run_grasp over ZeroMQ):

    python -m inference.zmq_io.run_grasp status
    python -m inference.zmq_io.run_grasp pick --targets DIR/targets.npz --label 3 [--lift-height-m 0.30]
    python -m inference.zmq_io.run_grasp pick --preview DIR/candidates.json --label 3
    python -m inference.zmq_io.run_grasp cancel

``pick`` sends the candidate shown with that label (``DIR/candidates.json``, made by bringup's ``run_grasp`` show step
or ``inference.grasp_target.render_candidates``): the targets' mesh, the grasp's palm pose in the object frame and its
measured hand joints, and waits for the episode's end. ``mesh_path`` must be readable on the policy PC.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import zmq

from . import protocol as p


class PolicyClient:
    def __init__(self, host: str = "127.0.0.1", port: int = p.CONTROL_PORT, timeout_s: float = 60.0,
                 context: zmq.Context | None = None):
        self.host, self.port = host, port
        self.address = f"tcp://{host}:{port}"
        self.timeout_ms = int(timeout_s * 1000)
        self.context = context or zmq.Context.instance()
        self.socket = None

    def request(self, payload: dict) -> dict:
        """One request and its reply; a fresh socket per request, so a timeout leaves no REQ socket stuck."""
        socket = self.context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.connect(self.address)
        try:
            socket.send(p.pack(payload))
            return p.unpack(socket.recv())
        except zmq.Again:
            raise TimeoutError(f"no reply from {self.address} within {self.timeout_ms} ms") from None
        finally:
            socket.close(linger=0)

    def status(self) -> dict:
        return self.request({"cmd": "status"})

    def cancel(self) -> dict:
        return self.request({"cmd": "cancel"})

    def run_grasp(self, mesh_path: str, palm_position_object, palm_quaternion_object, hand_q_target,
                  lift_height_m: float, *, preview_pose=None, preview_session: str | None = None) -> dict:
        request = {"cmd": "run_grasp", "mesh_path": str(mesh_path),
                   "palm_position_object": np.asarray(palm_position_object, dtype=np.float64),
                   "palm_quaternion_object": np.asarray(palm_quaternion_object, dtype=np.float64),
                   "hand_q_target": np.asarray(hand_q_target, dtype=np.float64), "lift_height_m": float(lift_height_m)}
        if preview_pose is not None:
            request["preview_pose"] = np.asarray(preview_pose, dtype=np.float64)
        if preview_session is not None:
            request["preview_session"] = preview_session
        return self.request(request)

    def wait(self, poll_s: float = 0.5) -> dict:
        """Waits for the running episode to end; its result."""
        while True:
            status = self.status()
            if not status["running"]:
                return status["last_result"]
            time.sleep(poll_s)


def candidate(targets: Path, label: int, *, manifest: Path | None = None) -> dict:
    """The grasp of the candidate shown with ``label`` (candidates.json next to targets.npz by default)."""
    shown = json.loads((manifest or targets.parent / "candidates.json").read_text())
    row = next((entry["row"] for entry in shown["candidates"] if entry["label"] == label), None)
    if row is None:
        raise ValueError(f"candidate {label} is not in the preview")
    with np.load(targets) as data:
        return {"mesh_path": str(data["mesh_path"]),
                "palm_position_object": data["palm_position_object_m"][row],
                "palm_quaternion_object": data["palm_quaternion_object_xyzw"][row],
                "hand_q_target": data["hand_qpos_grasp_rad"][row]}


def pick_preview(client: PolicyClient, preview: Path, label: int, lift_height_m: float) -> dict:
    manifest = json.loads(preview.read_text())
    session = manifest.get("preview_session")
    if not isinstance(session, str) or not session:
        raise ValueError("use candidates.json printed by the live session with --external-pick")
    pose = p.ObjectPose.decode({"stamp": 0, "pose": manifest["object_pose_base"]}).pose
    task = candidate(Path(manifest["targets"]).resolve(), label, manifest=preview)
    return run_reviewed_grasp(client, task, lift_height_m, pose, session)


def run_reviewed_grasp(client: PolicyClient, task: dict, lift_height_m: float,
                       pose: np.ndarray, session: str) -> dict:
    """Submit the exact grasp and object pose reviewed in the current live session."""
    status = client.status()
    if status.get("preview_session") != session:
        raise ValueError("the preview does not belong to the running robot session")
    if status.get("running"):
        raise ValueError("a grasp is already running")
    if not status.get("hardware_enabled") or status.get("object_pose") is None:
        raise ValueError("fresh robot state and calibrated live object tracking are required")
    current = p.ObjectPose.decode(status["object_pose"]).pose
    if p.pose_moved(pose, current):
        raise ValueError("the object moved since this preview. Review the updated pose before executing")
    return client.run_grasp(**task, lift_height_m=lift_height_m, preview_pose=pose, preview_session=session)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1", help="the policy PC")
    parser.add_argument("--port", type=int, default=p.CONTROL_PORT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("cancel")
    pick = commands.add_parser("pick")
    source = pick.add_mutually_exclusive_group(required=True)
    source.add_argument("--targets", type=Path)
    source.add_argument("--preview", type=Path, help="candidates.json from the live robot session")
    pick.add_argument("--label", type=int, required=True)
    pick.add_argument("--lift-height-m", type=float, default=0.30)
    pick.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()
    client = PolicyClient(args.host, args.port)
    if args.command == "status":
        print(json.dumps(client.status(), indent=2))
    elif args.command == "cancel":
        print(client.cancel())
    else:
        try:
            if args.preview:
                reply = pick_preview(client, args.preview.resolve(), args.label, args.lift_height_m)
            else:
                reply = client.run_grasp(**candidate(args.targets.resolve(), args.label), lift_height_m=args.lift_height_m)
        except (OSError, KeyError, ValueError) as error:
            raise SystemExit(str(error)) from error
        if not reply["ok"]:
            raise SystemExit(f"rejected: {reply['error']}")
        print("episode started")
        if not args.no_wait:
            try:
                print(json.dumps(client.wait(), indent=2))
            except KeyboardInterrupt:
                print("cancelling:", client.cancel())


if __name__ == "__main__":
    main()
