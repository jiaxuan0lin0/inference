"""The runtime gate: the deployed runtime (inference/runtime) against a simulator trace of the same checkpoint
(capture_isaaclab.py).

    python inference/tools/compare_isaaclab.py --trace <dir>/trace.pt [--checkpoint <model.pt>] [--out <report.json>]

Every recorded lane is played through ``InferenceRuntime``'s core on the recorded readings, taken into the FR3 base frame
(the base position subtracted; its orientation is the identity, reported). Before every step the held commands are set to
the simulator's; the LSTM memory is the runtime's own over the whole episode.

Reported: the median, 99th percentile and largest difference per step of the actions clipped to [-1, 1], the arm target
[rad], the hand target [rad] and the feed-forward [N m]. The simulator's world frame rounds a position by about 1e-6 m;
that alone moves the actions by a few 1e-3 at the 99th percentile and a few 1e-2 at most. Steps that ended an episode are
compared by their actions alone. Also the palm by the runtime's forward kinematics against the simulator's reading (its
noise included), and the time per step.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from inference.core import PolicyCore  # noqa: E402
from inference.runtime.checkpoint import CheckpointConstants, check_structure, network, read_checkpoint  # noqa: E402
from inference.runtime.objects import ObjectRows  # noqa: E402

COMMANDS = {"arm_held": "arm target [rad]", "hand_target": "hand target [rad]", "hand_feedforward": "feed-forward [N m]"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="default: the path the trace records")
    parser.add_argument("--lanes", type=int, help="lanes played (default: all)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    trace = torch.load(args.trace, map_location="cpu", weights_only=False)
    meta = trace["meta"]
    stacked = {group: {key: np.stack([np.asarray(step[group][key]) for step in trace["steps"]])
                       for key in trace["steps"][0][group]} for group in ("reading", "command", "command_after", "task")}
    actions, dones = (np.stack([np.asarray(step[key]) for step in trace["steps"]]) for key in ("action", "dones"))
    weights, contract = read_checkpoint(args.checkpoint or meta["checkpoint"])
    check_structure(contract)
    arrays, layers = network(weights, int(meta["policy_block"]))
    core = PolicyCore({**CheckpointConstants.from_contract(contract).arrays(), **arrays}, layers)
    objects = {slot: ObjectRows(**{key: np.asarray(value) for key, value in rows.items()}).arrays()
               for slot, rows in trace["objects"].items()}

    reading, command, after, task = (stacked[key] for key in ("reading", "command", "command_after", "task"))
    root = reading["root_pose"]
    joints, rates = reading["joint_pos"], reading["joint_vel"]
    poses = np.concatenate((reading["object_pose"][..., :3] - root[..., :3], reading["object_pose"][..., 3:]), axis=-1)
    inputs = np.concatenate((joints[..., :7], rates[..., :7], joints[..., 7:], rates[..., 7:], poses), axis=-1)
    goals = np.concatenate((task["final_palm_position"], task["final_palm_quaternion"], task["final_hand_q"],
                            np.reshape(task["height_target"], (*dones.shape, 1)) - root[..., 2:3]), axis=-1)
    palms = reading["palm_pose"][..., :3] - root[..., :3]
    found: dict[str, list[float]] = {}
    palm_error, milliseconds, episodes = 0.0, [], 0

    def add(key: str, ours, theirs) -> None:
        found.setdefault(key, []).append(float(np.abs(np.asarray(ours) - theirs).max()))

    for lane in range(min(args.lanes or dones.shape[1], dones.shape[1])):
        start = True
        for step in range(len(dones)):
            if start:
                for key, value in objects[int(task["object_index"][step, lane])].items():
                    core.set(key, value)
                core.reset(goals[step, lane], joints[step, lane, :7], joints[step, lane, 7:])
                episodes += 1
            for key in command:
                core.view(key)[:] = command[key][step, lane]
            begin = time.perf_counter()
            core.step(inputs[step, lane])
            milliseconds.append(1e3 * (time.perf_counter() - begin))
            palm_error = max(palm_error, float(np.linalg.norm(core.view("palm")[:3] - palms[step, lane])))
            add("clipped actions", np.clip(core.view("action"), -1, 1), np.clip(actions[step, lane], -1, 1))
            start = bool(dones[step, lane])
            if not start:
                for key, label in COMMANDS.items():
                    add(label, core.view(key), after[key][step, lane])
    report = {"trace": str(args.trace), "checkpoint": str(args.checkpoint or meta["checkpoint"]), "block": int(meta["policy_block"]),
              "steps": len(dones), "lanes": dones.shape[1], "episode_starts": episodes, "difference_p50_p99_max": {
                  key: [float(f"{value:.2g}") for value in np.percentile(values, [50, 99, 100])]
                  for key, values in found.items()},
              "palm_position_fk_vs_reading_m": palm_error,
              "base_orientation_off_identity": float(np.abs(root[..., 3:] - [0, 0, 0, 1]).max()),
              "step_ms": dict(zip(("p50", "p95", "max"), np.percentile(milliseconds, [50, 95, 100]).round(3).tolist())),
              "simulator_outcomes": meta["outcomes"]}
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
