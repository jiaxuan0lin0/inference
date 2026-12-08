"""The operator's RunGrasp client: show the object's grasp candidates, then run the one the operator picks.

1. ``ros2 run bringup run_grasp --config inference.yaml --targets DIR/targets.npz`` renders one grasp from each of up
   to 10 initial templates (:mod:`inference.grasp_target.candidates`, :mod:`inference.grasp_target.render_candidates`
   with the configuration's Dexonomy interpreter) on the table at the object's onboarding pose into
   ``DIR/candidates.png`` and prints the labels.
2. ``ros2 run bringup run_grasp --config inference.yaml --targets DIR/targets.npz --pick LABEL`` sends RunGrasp
   (``/policy/run_grasp``) for that candidate (``DIR/candidates.json``, the image's labels): the targets' mesh, the
   grasp's palm pose in the object frame, ``hand_q_target`` = its measured ``hand_qpos_grasp_rad`` and the lift height
   (``--lift-height-m``, else the configuration's ``run_grasp.lift_height_m``), and waits for the episode's end.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from inference.grasp_target import generate_targets

RUN_GRASP = "/policy/run_grasp"


def show(config: dict, targets: Path) -> None:
    settings = config["grasp_targets"]
    command = [str(settings["dexonomy_python"]), "-m", "inference.grasp_target.render_candidates",
               "--targets", str(targets), "--dexonomy", str(settings["dexonomy"])]
    subprocess.run(command, env=generate_targets.foreign_environment([generate_targets.REPOSITORY]),
                   stdout=subprocess.DEVNULL, check=True)
    shown = json.loads((targets.parent / "candidates.json").read_text())
    print(f"candidates: {shown['image']}")
    for candidate in shown["candidates"]:
        print(f"  {candidate['label']}: {candidate['template']} (row {candidate['row']})")
    print("run one with --pick LABEL")


def goal(targets: Path, label: int, lift_height_m: float):
    """The RunGrasp goal of the candidate shown with this label."""
    from inference_msgs.action import RunGrasp

    shown = json.loads((targets.parent / "candidates.json").read_text())
    row = next(candidate["row"] for candidate in shown["candidates"] if candidate["label"] == label)
    with np.load(targets) as data:
        message = RunGrasp.Goal(mesh_path=str(data["mesh_path"]), lift_height_m=float(lift_height_m))
        x, y, z = (float(value) for value in data["palm_position_object_m"][row])
        message.palm_position_object.x, message.palm_position_object.y, message.palm_position_object.z = x, y, z
        quaternion = message.palm_quaternion_object
        quaternion.x, quaternion.y, quaternion.z, quaternion.w = (
            float(value) for value in data["palm_quaternion_object_xyzw"][row]
        )
        message.hand_q_target = [float(value) for value in data["hand_qpos_grasp_rad"][row]]
    return message


def run(message) -> None:
    import rclpy
    from inference_msgs.action import RunGrasp
    from rclpy.action import ActionClient

    rclpy.init()
    node = rclpy.create_node("run_grasp")
    try:
        client = ActionClient(node, RunGrasp, RUN_GRASP)
        if not client.wait_for_server(timeout_sec=10.0):
            raise SystemExit(f"no RunGrasp server at {RUN_GRASP}")
        sent = client.send_goal_async(message)
        rclpy.spin_until_future_complete(node, sent)
        handle = sent.result()
        if not handle.accepted:
            raise SystemExit("RunGrasp rejected (an episode is running or an input has not arrived)")
        finished = handle.get_result_async()
        rclpy.spin_until_future_complete(node, finished)
        result = finished.result().result
        print(f"episode ended: reason {result.end_reason}, {result.steps} steps, "
              f"{result.object_age_beyond_training_steps} with an object pose older than the training's range")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="The bringup configuration (inference.yaml).")
    parser.add_argument("--targets", type=Path, required=True, help="OnboardObject's targets_path.")
    parser.add_argument("--pick", type=int, help="The label of the candidate to run (candidates.png).")
    parser.add_argument("--lift-height-m", type=float, help="The lift target [m]; default the configuration's.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    targets = args.targets.resolve()
    if args.pick is None:
        show(config, targets)
        return
    lift_height_m = args.lift_height_m if args.lift_height_m is not None else config["run_grasp"]["lift_height_m"]
    run(goal(targets, args.pick, lift_height_m))


if __name__ == "__main__":
    main()
