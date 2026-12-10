#!/usr/bin/env python3
"""Read joint state and return joint targets from a remote Python policy."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import zmq


def reference_fn(elapsed_time, arm_state, hand_state):
    """Return ((arm_q, arm_dq), (hand_q, hand_tau_ff)) as in main.py."""
    # Replace these targets with your policy output. State vectors are lists.
    return (arm_state.position, None), (hand_state.angles, [0.0] * 22)


def serve(endpoint, make_reference):
    with zmq.Context() as context, context.socket(zmq.REP) as socket:
        socket.linger = 0
        socket.bind(endpoint)
        print(f"Waiting for controller at {endpoint}", flush=True)
        reference = None
        session_id = None
        last_display = -1.0
        while True:
            state = socket.recv_json()
            if reference is None or state.get("session_id") != session_id:
                reference = make_reference()
                session_id = state.get("session_id")
                last_display = -1.0
            elapsed_time = state["elapsed_time"]
            arm_state = SimpleNamespace(**state["arm_state"])
            hand_state = SimpleNamespace(**state["hand_state"])
            (arm_q, arm_dq), (hand_q, hand_tau_ff) = reference(
                elapsed_time, arm_state, hand_state
            )
            socket.send_json({
                "arm_q": list(arm_q),
                "arm_dq": None if arm_dq is None else list(arm_dq),
                "hand_q": list(hand_q),
                "hand_tau_ff": list(hand_tau_ff),
            }, allow_nan=False)
            if elapsed_time < last_display or elapsed_time >= last_display + 1.0:
                print(
                    f"t={elapsed_time:.2f} s  arm={arm_state.position}  hand={hand_state.angles}",
                    flush=True,
                )
                last_display = elapsed_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bind",
        default="tcp://172.16.0.51:5555",
        help="Local ZeroMQ endpoint to bind (default: %(default)s)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sinusoidal", action="store_true", help="use the motion demo from main.py"
    )
    mode.add_argument("--grasp-policy-host", help="use the trained grasp policy served by the workbench PC")
    parser.add_argument("--policy-config", type=Path, help="ZeroMQ configuration used by the grasp policy PC")
    parser.add_argument("--execute", action="store_true", help="allow confirmed grasp episodes to drive the controller")
    args = parser.parse_args()
    if (args.execute or args.policy_config) and not args.grasp_policy_host:
        parser.error("--execute and --policy-config require --grasp-policy-host")
    if args.grasp_policy_host:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from real_world.grasp_bridge import DEFAULT_POLICY_CONFIG, serve_bridge

        try:
            serve_bridge(args.bind, args.grasp_policy_host, policy_config=args.policy_config or DEFAULT_POLICY_CONFIG,
                         execute=args.execute)
        except (OSError, KeyError, ValueError, zmq.ZMQError) as error:
            parser.error(str(error))
        return

    if args.sinusoidal:
        if __package__:
            from .sinusoidal_reference import make_sinusoidal_reference
        else:
            from sinusoidal_reference import make_sinusoidal_reference

        make_reference = make_sinusoidal_reference
    else:
        def make_reference():
            return reference_fn

    try:
        serve(args.bind, make_reference)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
