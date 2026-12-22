"""Play a trained checkpoint in CPU MuJoCo and judge it by the training's rules.

    python -m evalbench.play --checkpoint model.pt --shape-encoder encoder.pt --bundle <export.py's directory> \
        [--block 0] [--perception gt_noise|gt] [--randomization nominal|training] [--episodes 64] [--workers 8] \
        [--seed 0] [--out results.json] [--video <directory>]

The policy is the deployed runtime itself (inference/runtime): it gets the readings a robot would send and returns the
commands a robot would receive. The plant is the training's own compiled model (scene.py), the contact law, command path
and sensor model the training's (contacts.py, plant.py, sensing.py), the verdict its success and failure rules
(judge.py). Episode ``i`` of the bundle always gets the same random draws for a given ``--seed``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .judge import Judge, Sample, Target, rotation
from .plant import Plant, Randomization
from .scene import DECIMATION, PHYSICS_HZ, Bundle
from .sensing import Sensing

VIDEO_SIZE, VIDEO_EVERY = (480, 640), 2


def sample(plant: Plant) -> Sample:
    """What the judge reads after a physics step."""
    scene, forces, pose = plant.scene, plant.forces(), plant.object_pose
    palm, tips = plant.body_pose(scene.palm_body), plant.body_pose(scene.tip_bodies)
    hand = forces[:scene.hand_rows, 0]
    return Sample(object_position=pose[:3], object_rotation=rotation(pose[3:]), palm_position=palm[0].copy(),
                  palm_rotation=palm[1].copy(), tip_position=tips[0], tip_rotation=tips[1],
                  pad_object_force=forces[scene.pad_rows, 0],
                  finger_object_force=np.array([hand[rows].max() for rows in scene.finger_rows]),
                  object_force=float(forces[:, 0].sum()), table_force=float(forces[:, 1].sum()))


class Player:
    """The policy, the bundle and the options of one process."""

    def __init__(self, options: argparse.Namespace) -> None:
        from inference.runtime.checkpoint import read_checkpoint
        from inference.runtime.runtime import InferenceRuntime

        self.options, self.bundle = options, Bundle(options.bundle)
        self.contract = read_checkpoint(options.checkpoint)[1]
        self.runtime = InferenceRuntime(options.checkpoint, shape_encoder=options.shape_encoder, block=options.block)

    def play(self, episode: int) -> dict:
        from inference.runtime.api import Reading, TaskSpec
        from inference.runtime.objects import ObjectRows

        started, options, objects = time.perf_counter(), self.options, self.bundle.objects
        start = {name: values[episode] for name, values in self.bundle.episodes.items()}
        slot, shared = int(start["object"]), self.contract["shared"]
        target = Target(self.bundle.targets, int(start["target_id"]))
        rng_plant, rng_sensing = (np.random.default_rng((options.seed, episode, k)) for k in range(2))
        base, lift_height = start["base_position"].astype(float), float(start["lift_height"])
        randomization = Randomization.nominal()
        if options.randomization == "training":
            randomization = Randomization.draw(rng_plant, shared)
            half = shared["base_actuation"]["cell"]["table_height_shift_m"]["uniform_half_range"]
            base[2] -= rng_plant.uniform(-half, half)
        scene, joints = self.bundle.scene(slot), start["joint_pos"].astype(float)
        plant = Plant(scene, self.bundle.plant, shared, randomization, joints, start["object_pose"].astype(float), base)
        sensing = Sensing(shared["sensor_model"] if options.perception == "gt_noise" else None, rng_sensing, joints)
        judge = Judge(self.contract, target, scene.object_hull, base[2] + lift_height)
        judge.begin(sample(plant))
        self.runtime.use_object(ObjectRows(*(objects[f"{slot}_{name}"] for name in ("shape", "points", "normals"))))
        video = Video(scene.model) if options.video else None

        def reading() -> Reading:
            position, velocity, pose, age = sensing.read()
            pose = np.concatenate((pose[:3] - base, pose[3:]))
            return Reading(arm_q=position[:7], arm_dq=velocity[:7], hand_q=position[7:], hand_dq=velocity[7:],
                           object_pose=pose, object_age_s=age / PHYSICS_HZ)

        outcome, policy_s = None, 0.0
        while outcome is None:
            for tick in range(DECIMATION):
                sensing.record(plant.joint_pos, plant.joint_vel, plant.object_pose)
                if tick == 0:
                    now = reading()
                    if judge.steps == 0:
                        self.runtime.reset(TaskSpec(target.palm[:3], target.palm[3:], target.hand_q, lift_height), now)
                    clock = time.perf_counter()
                    command = self.runtime.step(now)
                    policy_s += time.perf_counter() - clock
                    sensing.send(command.arm_q_target, command.hand_q_target, command.hand_tau_ff)
                plant.tick(*sensing.deliver(joints[7:], DECIMATION))
                judge.tick(sample(plant))
            outcome = judge.step(plant.object_pose[:3])
            if video and judge.steps % VIDEO_EVERY == 0:
                video.add(plant.data)
        if video:
            video.save(Path(options.video) / f"{episode:04d}_{outcome}.mp4")
        steps = judge.steps
        return {"episode": episode, "target": target.index, "object": slot, "outcome": outcome, "stage": judge.stage,
                "steps": steps, "seconds": steps * DECIMATION / PHYSICS_HZ,
                "rise_m": round(float(plant.object_pose[2] - start["object_pose"][2]), 4),
                "errors": [round(float(value), 4) for value in judge.errors],
                "policy_ms": round(policy_s / steps * 1e3, 3), "wall_s": round(time.perf_counter() - started, 2)}


class Video:
    """The colliders from the robot's front left, 30 frames per second."""

    def __init__(self, model) -> None:
        import mujoco

        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:], self.camera.distance = (-0.1, 0.0, 0.2), 1.3
        self.camera.azimuth, self.camera.elevation = 140, -20
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 1
        self.renderer, self.frames = mujoco.Renderer(model, *VIDEO_SIZE), []

    def add(self, data) -> None:
        self.renderer.update_scene(data, self.camera, self.option)
        self.frames.append(self.renderer.render().copy())

    def save(self, path: Path) -> None:
        import cv2

        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60 / VIDEO_EVERY, VIDEO_SIZE[::-1])
        for frame in self.frames:
            writer.write(frame[:, :, ::-1])
        writer.release()
        self.renderer.close()


_player: Player | None = None


def _play(episode: int) -> dict:
    return _player.play(episode)


def summary(rows: list[dict]) -> dict:
    """Successes over the judged episodes; a solver fault is no verdict on the policy."""
    judged = [row for row in rows if row["outcome"] != "solver_fault"]
    success = sum(row["outcome"] == "success" for row in judged)
    return {"episodes": len(rows), "judged": len(judged), "success": success,
            "success_rate": success / max(len(judged), 1), "outcomes": dict(Counter(row["outcome"] for row in rows)),
            "last_stage": dict(Counter(row["stage"] for row in rows if row["outcome"] != "success"))}


def main() -> None:
    global _player
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--shape-encoder", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--block", type=int, default=0, help="The exploration block to play.")
    parser.add_argument("--perception", choices=("gt_noise", "gt"), default="gt_noise")
    parser.add_argument("--randomization", choices=("nominal", "training"), default="nominal")
    parser.add_argument("--episodes", type=int, help="The bundle's first episodes; default all.")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--video", type=Path, help="Write each episode's film into this directory.")
    options = parser.parse_args()
    # Loaded once; the forked workers share it.
    _player = Player(options)
    available = len(_player.bundle.episodes["target_id"])
    episodes, rows = range(min(options.episodes or available, available)), []
    with multiprocessing.get_context("fork").Pool(min(options.workers, len(episodes))) as pool:
        for row in pool.imap_unordered(_play, episodes):
            rows.append(row)
            print("[play]", json.dumps(row), flush=True)
    rows.sort(key=lambda row: row["episode"])
    result = {"options": {name: str(value) if isinstance(value, Path) else value
                          for name, value in vars(options).items()}, "summary": summary(rows), "episodes": rows}
    print("[play]", json.dumps(result["summary"]))
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
