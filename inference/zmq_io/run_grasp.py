"""The operator's client of the policy server (bringup's run_grasp over ZeroMQ):

    python -m inference.zmq_io.run_grasp status
    python -m inference.zmq_io.run_grasp pick --targets DIR/targets.npz --label 3 [--lift-height-m 0.30]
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
                  lift_height_m: float) -> dict:
        return self.request({"cmd": "run_grasp", "mesh_path": str(mesh_path),
                             "palm_position_object": np.asarray(palm_position_object, dtype=np.float64),
                             "palm_quaternion_object": np.asarray(palm_quaternion_object, dtype=np.float64),
                             "hand_q_target": np.asarray(hand_q_target, dtype=np.float64),
                             "lift_height_m": float(lift_height_m)})

    def wait(self, poll_s: float = 0.5) -> dict:
        """Waits for the running episode to end; its result."""
        while True:
            status = self.status()
            if not status["running"]:
                return status["last_result"]
            time.sleep(poll_s)


def candidate(targets: Path, label: int) -> dict:
    """The grasp of the candidate shown with ``label`` (candidates.json next to targets.npz)."""
    shown = json.loads((targets.parent / "candidates.json").read_text())
    row = next(entry["row"] for entry in shown["candidates"] if entry["label"] == label)
    with np.load(targets) as data:
        return {"mesh_path": str(data["mesh_path"]),
                "palm_position_object": data["palm_position_object_m"][row],
                "palm_quaternion_object": data["palm_quaternion_object_xyzw"][row],
                "hand_q_target": data["hand_qpos_grasp_rad"][row]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1", help="the policy PC")
    parser.add_argument("--port", type=int, default=p.CONTROL_PORT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("cancel")
    pick = commands.add_parser("pick")
    pick.add_argument("--targets", type=Path, required=True)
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
        reply = client.run_grasp(**candidate(args.targets.resolve(), args.label), lift_height_m=args.lift_height_m)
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
