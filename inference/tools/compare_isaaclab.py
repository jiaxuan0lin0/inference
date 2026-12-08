"""The runtime gate: inference.runtime against an IsaacLab trace of the same checkpoint (capture_isaaclab.py).

    PYTHONPATH=<this tree> <env_isaaclab python> inference/tools/compare_isaaclab.py --trace <dir>/trace.pt \
        [--device cpu|cuda] [--out <report.json>]

Every comparison reads the trace's recorded inputs; the robot readings are taken into the FR3 base frame (the base
position subtracted; the base orientation is the identity, reported) as the runtime reads them.

(a) observation groups: every actor group rebuilt by ``ActorObservations`` from the recorded readings, task and command
    state, the palm by the runtime's forward kinematics; the policy group per term and the proprioception per part.
    ``a_palm_fk_vs_simulator``: the forward kinematics against the simulator's palm reading;
    ``a_observations_recorded_palm``: the groups on the recorded palm instead (the observation terms alone);
    ``a_hand_object_geometry_world_frame``: the snapshot on the simulator's world-frame poses, as training computes it
    (the runtime's base frame differs from it by the float32 rounding of the world coordinates).
    The hand-object snapshot packs its neighbour ids as int bits and holds the palm-from-object quaternion (sign free):
    it is compared by its keypoint columns, its quaternion up to sign, the count of lane-steps whose neighbour ids
    differ and the actor's attention output (the 126-d input the actor reads from it).
(a') PC side: ``CommandSide`` from each step's recorded state, the recorded env actions and the measured joints, against
    the recorded state after the step (lane-steps without a reset in the step).
(b) actor: the checkpoint's actor on the recorded observation groups (memory reset at the recorded episode ends), env
    actions against the recorded ones, as latents and as the bounded requests the PC side executes (x / sqrt(1 + x^2)).
(b') closed loop: ONE ``InferenceRuntime`` played through every lane's recorded readings in turn (lanes in sequence):
    at each episode start ``reset`` on the recorded task and reading, then IsaacLab's reset command state loaded (its
    reset takes the simulated joints and a start's preload command, the robot's the measured ones); every step
    ``step(reading)`` on its own state, its observation groups, env actions and command state against the trace's. The
    runtime holds one object (slot 0): the policy group's object-index column, which the actor drops, is left out.
    A trained policy amplifies its own small differences in this loop (the readings are replayed, the plant does not
    respond): the rounding differences of (a) / (a') grow to full-range requests within tens of steps, as fast as a
    1e-6 perturbation of one reading makes the runtime diverge from itself; the loop's maxima are then not a measure
    of the runtime.
Plus the runtime's time per step (b') and per ``set_object`` of a dataset object's mesh, and that mesh-drawn object's
rows against the training tables' rows of the object.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

POLICY_TERMS = (("proprioception", 109), ("object_pose_in_palm", 9), ("object_pose_in_base", 9),
                ("object_pose_age", 1), ("goal_error", 31), ("target_condition", 32), ("goal_error_magnitude", 2),
                ("goal_progress", 2))
# The target condition's first column, the object index.
OBJECT_INDEX_COLUMN = sum(width for name, width in POLICY_TERMS[:[n for n, _ in POLICY_TERMS].index("target_condition")])
POLICY_TERMS_WITHOUT_INDEX = tuple((name, width - (name == "target_condition")) for name, width in POLICY_TERMS)
PROPRIOCEPTION_PARTS = (("palm_position", 3), ("palm_rotation", 6), ("palm_linear_velocity", 3),
                        ("palm_angular_velocity", 3), ("arm_q", 7), ("arm_dq", 7), ("arm_target_error", 7),
                        ("arm_velocity", 7), ("hand_q", 22), ("hand_dq", 22), ("hand_target_error", 22))
ACTION_PARTS = (("arm", 7), ("hand_position", 22), ("hand_feedforward", 22))
PACKED_IDS, KEYPOINTS, QUATERNION = slice(0, 216), slice(216, 270), slice(270, 274)


class MaxDiff:
    """Running max |a - b| per name (with the column of the max) over masked rows, and counters."""

    def __init__(self) -> None:
        self.values: dict[str, tuple[float, int]] = {}
        self.counts: dict[str, int] = {}

    def add(self, name: str, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        self.add_values(name, (a.float() - b.float().to(a.device)).abs(), mask)

    def add_values(self, name: str, diff: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        diff = diff.reshape(diff.shape[0], -1)
        if mask is not None:
            diff = diff[mask.to(diff.device)]
        if diff.numel() == 0:
            self.values.setdefault(name, (0.0, -1))
            return
        column = diff.amax(0)
        value, index = float(column.max()), int(column.argmax())
        if value >= self.values.get(name, (-1.0, -1))[0]:
            self.values[name] = (value, index)

    def count(self, name: str, flags: torch.Tensor) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(flags.sum())

    def spans(self, prefix: str, a: torch.Tensor, b: torch.Tensor, spans, mask=None) -> None:
        start = 0
        for name, width in spans:
            self.add(f"{prefix}.{name}", a[:, start:start + width], b[:, start:start + width], mask)
            start += width

    def actions(self, prefix: str, a: torch.Tensor, b: torch.Tensor) -> None:
        """Env actions as latents and as the bounded requests x / sqrt(1 + x^2) the PC side executes."""
        from manipulation.tasks.functional_grasping.core.rl.model.action_mapping import feedforward_command

        b = b.to(a.device)
        self.spans(f"{prefix}.latent", a, b, ACTION_PARTS)
        self.spans(f"{prefix}.request", feedforward_command(a), feedforward_command(b), ACTION_PARTS)

    def geometry(self, prefix: str, built: torch.Tensor, recorded: torch.Tensor, built_latent: torch.Tensor,
                 recorded_latent: torch.Tensor) -> None:
        """The hand-object snapshot (module docstring)."""
        recorded = recorded.to(built.device)
        self.add(f"{prefix}.keypoints", built[:, KEYPOINTS], recorded[:, KEYPOINTS])
        q, r = built[:, QUATERNION], recorded[:, QUATERNION]
        self.add_values(f"{prefix}.quaternion_up_to_sign", torch.minimum((q - r).abs(), (q + r).abs()))
        other = (built[:, PACKED_IDS].view(torch.int32) != recorded[:, PACKED_IDS].view(torch.int32)).any(1)
        self.count(f"{prefix}.lane_steps", torch.ones_like(other))
        self.count(f"{prefix}.lane_steps_with_other_neighbour_ids", other)
        self.add(f"{prefix}.attention_output_same_neighbour_ids", built_latent, recorded_latent, ~other)
        self.add(f"{prefix}.attention_output_other_neighbour_ids", built_latent, recorded_latent, other)
        rms = recorded_latent.float().square().mean(-1, keepdim=True).sqrt()
        self.add_values(f"{prefix}.attention_output_row_rms_max", rms)

    def report(self) -> dict:
        out = {name: {"max_abs": value, "column": column} for name, (value, column) in self.values.items()}
        out.update({name: {"count": value} for name, value in self.counts.items()})
        return out


def training_rows(names, scales):
    """The training tables' rows of the catalog objects (slot order): ObjectRows."""
    from manipulation.tasks.functional_grasping.shape.point_tokens import POINT_TOKEN_TABLE_PATH, PointTokenTable
    from manipulation.tasks.functional_grasping.shape.policy_table import POLICY_SHAPE_TABLE_PATH, PolicyShapeTable

    from inference.runtime.objects import ObjectRows

    shape = PolicyShapeTable(POLICY_SHAPE_TABLE_PATH, names, scales)
    tokens = PointTokenTable(POINT_TOKEN_TABLE_PATH, names, scales)
    return ObjectRows(shape_inputs=shape.global_inputs, points=tokens.points, normals=tokens.normals,
                      order=tokens.order, lower=tokens.lower, upper=tokens.upper, scales=tokens.scales)


def object_row(rows, slot: int):
    from inference.runtime.objects import ObjectRows

    return ObjectRows(*(getattr(rows, f.name)[slot:slot + 1] for f in fields(rows)))


def base_pose(pose: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
    return torch.cat((pose[:, :3] - root[:, :3], pose[:, 3:]), dim=-1)


def without_index(policy: torch.Tensor) -> torch.Tensor:
    return torch.cat((policy[:, :OBJECT_INDEX_COLUMN], policy[:, OBJECT_INDEX_COLUMN + 1:]), dim=-1)


def training_shape_encoder() -> Path:
    """The frozen shape encoder file the training's shape table was built with (its provenance's ``frozen_file``; the
    cluster's copy)."""
    from manipulation.tasks.functional_grasping.shape.policy_table import POLICY_SHAPE_TABLE_PATH, load_table

    return Path(load_table(POLICY_SHAPE_TABLE_PATH)["provenance"]["frozen_file"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--closed-loop-lanes", type=int, default=None, help="Lanes played in (b') (default all).")
    args = parser.parse_args()

    from isaaclab.utils.math import quat_error_magnitude

    from inference.runtime import InferenceRuntime, Reading, TaskSpec
    from inference.runtime.checkpoint import CheckpointConstants, build_actor, read_checkpoint, use_training_numerics
    from inference.runtime.commands import CommandSide
    from inference.runtime.objects import load_mesh
    from inference.runtime.observations import GROUP_WIDTHS, ActorObservations, Readings, Task
    from inference.runtime.palm import PalmReading

    trace = torch.load(args.trace, map_location="cpu", weights_only=False)
    meta, steps = trace["meta"], trace["steps"]
    device = torch.device(args.device)
    use_training_numerics(device)
    loaded, contract = read_checkpoint(meta["checkpoint"])
    constants = CheckpointConstants.from_contract(contract)
    n, block = int(meta["num_envs"]), int(meta["policy_block"])
    groups = tuple(meta["groups"])
    rows = training_rows(meta["objects"], meta["scales"])
    rows_device = rows.to(device)
    observations = ActorObservations(constants, n, device, block=block)
    commands = CommandSide(constants, n, device)
    palm = PalmReading(n, device)
    actor = build_actor(loaded, constants, GROUP_WIDTHS, device)
    actor.hand_object_attention.set_token_table(rows_device.points, rows_device.normals, rows_device.scales)
    attention = actor.hand_object_attention
    d = lambda value: value.to(device)  # noqa: E731
    report: dict = {"trace": str(args.trace), "device": str(device), "num_envs": n, "steps": len(steps),
                    "policy_block": block, "checkpoint": meta["checkpoint"]}

    def readings(record, fk: bool) -> Readings:
        r = record["reading"]
        root = d(r["root_pose"])
        joints, rates = d(r["joint_pos"]), d(r["joint_vel"])
        arm_q, arm_dq = joints[:, :7].contiguous(), rates[:, :7].contiguous()
        if fk:
            palm_pose, palm_vel = (value.clone() for value in palm(arm_q, arm_dq))
        else:
            palm_pose, palm_vel = base_pose(d(r["palm_pose"]), root), d(r["palm_vel"])
        return Readings(arm_q=arm_q, arm_dq=arm_dq, hand_q=joints[:, 7:].contiguous(),
                        hand_dq=rates[:, 7:].contiguous(), palm_pose=palm_pose, palm_vel=palm_vel,
                        object_pose=base_pose(d(r["object_pose"]), root), object_age=d(r["object_age"]))

    def task(record) -> Task:
        t, root = record["task"], d(record["reading"]["root_pose"])
        return Task(palm_position=d(t["final_palm_position"]), palm_quaternion=d(t["final_palm_quaternion"]),
                    hand_q=d(t["final_hand_q"]), object_slot=d(t["object_index"]).long(),
                    lift_target=d(t["height_target"]) - root[:, 2], prelift=d(t["prelift_latched"]).bool())

    def load_state(side: CommandSide, recorded: dict, lanes=slice(None)) -> None:
        for key, value in side.state().items():
            value.copy_(d(recorded[key][lanes]))

    # The base frame: the FR3 base's orientation and twist over the trace.
    root_pose = torch.stack([s["reading"]["root_pose"] for s in steps])
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0])
    report["base"] = {
        "orientation_max_abs_from_identity": float((root_pose[..., 3:] - identity).abs().max()),
        "twist_max_abs": float(torch.stack([s["reading"]["root_vel"] for s in steps]).abs().max()),
        "height_range_m": [float(root_pose[..., 2].min()), float(root_pose[..., 2].max())],
        "episode_ends": int(sum(int(s["dones"].sum()) for s in steps))}

    # (a) the observation groups, (a') the PC side (its controllers initialized as an episode start initializes them,
    # then every step's state loaded).
    obs_fk, obs_recorded, palm_diff, pc_diff, world_diff = MaxDiff(), MaxDiff(), MaxDiff(), MaxDiff(), MaxDiff()
    with torch.inference_mode():
        first = readings(steps[0], False)
        commands.reset(torch.arange(n, device=device), first.arm_q, first.hand_q)
        for record in steps:
            the_task = task(record)
            recorded_geometry = d(record["obs"]["hand_object_geometry"])
            recorded_latent = attention(recorded_geometry)
            # The snapshot from the simulator's world-frame palm and object poses, as training computes it.
            world = readings(record, False)
            world.palm_pose, world.object_pose = d(record["reading"]["palm_pose"]), d(record["reading"]["object_pose"])
            geometry = observations.hand_object_geometry(world, the_task, rows_device)
            world_diff.geometry("hand_object_geometry", geometry, recorded_geometry, attention(geometry),
                                recorded_latent)
            for diff, fk in ((obs_fk, True), (obs_recorded, False)):
                load_state(commands, record["command"])
                r = readings(record, fk)
                built = observations.build(r, the_task, commands, rows_device)
                for g in groups:
                    if g != "hand_object_geometry":
                        diff.add(g, built[g], record["obs"][g])
                diff.geometry("hand_object_geometry", built["hand_object_geometry"], recorded_geometry,
                              attention(built["hand_object_geometry"]), recorded_latent)
                diff.spans("policy", built["policy"], record["obs"]["policy"], POLICY_TERMS)
                diff.spans("proprioception", built["policy"][:, :109], record["obs"]["policy"][:, :109],
                           PROPRIOCEPTION_PARTS)
                if fk:
                    measured = readings(record, False)
                    palm_diff.add("position_m", r.palm_pose[:, :3], measured.palm_pose[:, :3])
                    angle = quat_error_magnitude(r.palm_pose[:, 3:].double(), measured.palm_pose[:, 3:].double())
                    palm_diff.add_values("rotation_rad", angle[:, None])
                    palm_diff.add("linear_velocity_m_s", r.palm_vel[:, :3], measured.palm_vel[:, :3])
                    palm_diff.add("angular_velocity_rad_s", r.palm_vel[:, 3:], measured.palm_vel[:, 3:])
            load_state(commands, record["command"])
            r = readings(record, False)
            commands.step(d(record["action"]), r.arm_q, r.hand_q)
            keep = ~record["dones"].bool()
            pc_diff.count("lane_steps", torch.ones_like(keep))
            pc_diff.count("lane_steps_compared", keep)
            after = record["command_after"]
            for key, value in commands.state().items():
                pc_diff.add(key, value, after[key], keep)
    report["a_observations"] = obs_fk.report()
    report["a_observations_recorded_palm"] = obs_recorded.report()
    report["a_hand_object_geometry_world_frame"] = world_diff.report()
    report["a_palm_fk_vs_simulator"] = palm_diff.report()
    report["a_prime_commands"] = pc_diff.report()

    # (b) the actor on the recorded groups.
    actor.ensure_memory(n)
    action_diff = MaxDiff()
    with torch.inference_mode():
        for record in steps:
            obs = TensorDict({g: d(record["obs"][g]) for g in groups}, batch_size=[n], device=device)
            action_diff.actions("actions", actor.env_actions(actor(obs), obs), record["action"])
            actor.reset(d(record["dones"]).bool())
    report["b_actions"] = action_diff.report()

    # (b') the runtime, closed loop over every lane's readings.
    runtime = InferenceRuntime(meta["checkpoint"], shape_encoder=training_shape_encoder(), block=block,
                               device=args.device)
    loop_diff, step_times = MaxDiff(), []
    lanes = range(n if args.closed_loop_lanes is None else args.closed_loop_lanes)
    with torch.inference_mode():
        for lane in lanes:
            start = True
            for record in steps:
                r, t = record["reading"], record["task"]
                root = r["root_pose"][lane]
                object_pose = r["object_pose"][lane].clone()
                object_pose[:3] -= root[:3]
                reading = Reading(arm_q=r["joint_pos"][lane, :7].numpy(), arm_dq=r["joint_vel"][lane, :7].numpy(),
                                  hand_q=r["joint_pos"][lane, 7:].numpy(), hand_dq=r["joint_vel"][lane, 7:].numpy(),
                                  object_pose=object_pose.numpy(), object_age_s=float(r["object_age"][lane, 0]))
                if start:
                    spec = TaskSpec(palm_position_object=t["final_palm_position"][lane].numpy(),
                                    palm_quaternion_object=t["final_palm_quaternion"][lane].numpy(),
                                    hand_q_target=t["final_hand_q"][lane].numpy(),
                                    lift_height_m=float(t["height_target"][lane] - root[2]))
                    runtime.use_object(object_row(rows, int(t["object_index"][lane])))
                    runtime.reset(spec, reading)
                    load_state(runtime.commands, record["command"], slice(lane, lane + 1))
                    start = False
                    loop_diff.count("episodes", torch.ones(1, dtype=torch.bool))
                begin = time.perf_counter()
                runtime.step(reading)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times.append(time.perf_counter() - begin)
                loop_diff.count("observation_steps", torch.ones(1, dtype=torch.bool))
                built, lane_obs = runtime.last_observations, {g: d(record["obs"][g][lane:lane + 1]) for g in groups}
                for g in groups:
                    if g not in ("policy", "hand_object_geometry"):
                        loop_diff.add(f"observations.{g}", built[g], lane_obs[g])
                loop_diff.add("observations.policy_without_object_index", without_index(built["policy"]),
                              without_index(lane_obs["policy"]))
                loop_diff.spans("observations.policy", without_index(built["policy"]),
                                without_index(lane_obs["policy"]), POLICY_TERMS_WITHOUT_INDEX)
                loop_diff.geometry("observations.hand_object_geometry", built["hand_object_geometry"],
                                   lane_obs["hand_object_geometry"],
                                   runtime.actor.hand_object_attention(built["hand_object_geometry"]),
                                   attention(lane_obs["hand_object_geometry"]))
                loop_diff.actions("actions", runtime.last_actions, record["action"][lane:lane + 1])
                if bool(record["dones"][lane]):
                    start = True
                else:
                    loop_diff.count("command_steps", torch.ones(1, dtype=torch.bool))
                    for key, value in runtime.commands.state().items():
                        loop_diff.add(f"commands.{key}", value, record["command_after"][key][lane:lane + 1])
    report["b_prime_closed_loop"] = loop_diff.report()
    times = np.asarray(step_times[10:]) * 1e3
    report["step_ms"] = {"device": str(device), "threads": torch.get_num_threads(), "median": float(np.median(times)),
                         "p95": float(np.percentile(times, 95)), "max": float(times.max())}

    # A dataset object's metric mesh through set_object: its time and its rows against the training tables'.
    import trimesh

    from manipulation.tasks.functional_grasping.core.mdp.object_shape import shape_object_name
    from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set

    target_set = load_target_set(meta["target_set"])
    entry = target_set.select(target_set.target_ids).objects[0]
    slot = meta["objects"].index(shape_object_name(entry.usd_path))
    with np.load(entry.geometry_path) as geometry:
        vertices = np.asarray(geometry["visual_points"], dtype=np.float64) * float(entry.scale)
        faces = np.asarray(geometry["visual_faces"], dtype=np.int64)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"{meta['objects'][slot]}.obj"
        trimesh.Trimesh(vertices, faces, process=False).export(path)
        set_times = []
        for _ in range(3):
            begin = time.perf_counter()
            runtime.set_object(str(path))
            set_times.append(time.perf_counter() - begin)
        loaded_vertices, _ = load_mesh(path)
    drawn, recorded = runtime.objects.to(torch.device("cpu")), object_row(rows, slot)
    width = drawn.shape_inputs.shape[1] - 4
    difference = (drawn.shape_inputs - recorded.shape_inputs).abs()[0]
    report["set_object"] = {
        "object": meta["objects"][slot], "scale": float(entry.scale), "mesh_vertices": int(len(loaded_vertices)),
        "seconds": set_times, "threads": torch.get_num_threads(),
        "shape_feature_max_abs": float(difference[:width].max()), "shape_size_max_abs": float(difference[width:].max()),
        "shape_feature_rms_recorded": float(recorded.shape_inputs[0, :width].square().mean().sqrt()),
        "cloud_to_recorded_cloud_max_m": float(torch.cdist(drawn.points[0] * drawn.scales[0],
                                                           recorded.points[0] * recorded.scales[0]).amin(1).max())}

    text = json.dumps(report, indent=1)
    print(text)
    if args.out is not None:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
