"""The runtime gate's IsaacLab trace: a checkpoint played in IsaacLab, every control step's actor inputs and outputs.

    PYTHONPATH=<training tree>:<this tree> OMNI_KIT_ACCEPT_EULA=Y <the training environment's python> \
        inference/tools/capture_isaaclab.py --checkpoint <model.pt> --out <dir> --target-set <name> \
        [--objects N] [--num_envs 256] [--steps 1200] [--record-lanes 64] [--record-steps 600] \
        [--policy-block <b>] --headless --device cuda:0 [agent.<path>=<value> ...] [env.<path>=<value> ...]

Run in the checkpoint's code line: the training tree first on the path (its code, target sets and data), this tree for
``inference``. The environment and agent configurations are built the way the training launcher builds a playback
(scripts/functional_grasping/train.py --play): the registered task's configurations resolved with the launch's Hydra
overrides (isaaclab_tasks.utils.hydra.resolve_task_config) - ``env.target_set`` / ``env.targets`` the target set's path
and its targets (the target set's own environment tables then bind, core/env_cfg.bind_target_tables), with
``--objects N`` those of its first N object slots only, the playback overrides (curriculum off, statistics frozen, the
stage's play overrides) and the run's own overrides passed through (e.g. ``agent.actor.hidden_dims=[1024,1024,512,512]``)
-, then IsaacLab's play.py steps (seed, device, ``gym.make``, the RSL-RL wrapper, the stage's PlaybackRunner with the SAPG block
``--policy-block`` - default the leader -, the deterministic mean actions through the D2 env_actions).

A capture whose finger-node term does not build is refused: the training's setup agreement that raises such a failure
never runs in a playback, and NaN node buffers hold every episode at the first ladder row (0 successes).

Per control step, for the first ``--record-lanes`` lanes and ``--record-steps`` steps: the actor's observation groups,
its env actions, the sensor model's measured readings, the FR3 base pose, the PC side's command state before and after
the step (arm held target, executed velocity; hand q*, held feed-forward), the task the
actor reads (final palm pose, grasp hand, object slot, T, the block). The trace's ``objects`` hold, per object a recorded
lane played, the encoding the environment read (shape row, metric surface points, normals). Over all lanes and steps, the
episode outcomes: per termination term the episodes it ended, and the success rate.
inference/tools/compare_isaaclab.py plays the trace through inference.runtime and compares.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TASK = "Isaac-FunctionalGrasping-AdjustOnTable-v0"
# scripts/functional_grasping/train.py PLAY_OVERRIDES: playback freezes the curriculum and the target statistics.
PLAY_OVERRIDES = ("env.curriculum=null", "env.events.reset_scene.params.update_statistics=false")


def playback_cfgs(target_set_name: str, overrides, *, num_envs: int, device: str, seed: int,
                  objects: int | None = None):
    """(env_cfg, agent_cfg) of a playback as train.py --play resolves them (module docstring): every target of the set,
    with ``objects`` those of its first object slots."""
    import gymnasium as gym  # noqa: F401
    from isaaclab_tasks.utils.hydra import resolve_task_config

    from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set
    from manipulation.tasks.functional_grasping.registry import register_gym_tasks, stage_spec

    register_gym_tasks()
    target_set = load_target_set(target_set_name)
    selected = target_set.select(target_set.target_ids)
    slots = [int(target_set.arrays["object_slot"][slot]) for slot in selected.slots]
    kept = sorted(set(slots))[:objects]
    targets = [target for target, slot in zip(selected.target_ids, slots) if slot in kept]
    arguments = [*overrides, f"env.target_set={json.dumps(str(target_set.path))}",
                 f"env.targets={json.dumps(targets, separators=(',', ':'))}", *PLAY_OVERRIDES,
                 *stage_spec(TASK).play_overrides]
    previous = sys.argv
    sys.argv = [previous[0], *arguments]
    try:
        env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    finally:
        sys.argv = previous
    agent_cfg.seed = seed
    agent_cfg.device = device
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = device
    return env_cfg, agent_cfg, target_set, arguments


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-set", required=True, help="The run's target set (its --target-set).")
    parser.add_argument("--objects", type=int, help="Play the targets of the set's first N object slots (default all).")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1200, help="Control steps played (episode statistics).")
    parser.add_argument("--record-lanes", type=int, default=64, help="Lanes recorded in the trace (the first ones).")
    parser.add_argument("--record-steps", type=int, default=600, help="Steps recorded in the trace (the first ones).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy-block", type=int, default=None, help="The SAPG block played (default the leader).")
    args, overrides = setup_preset_cli(parser)
    overrides = [value for value in overrides if "=" in value]
    sys.argv = [sys.argv[0]]
    args.out.mkdir(parents=True, exist_ok=True)

    import torch

    # Full float32: cuDNN's LSTM otherwise multiplies in TF32, which would set the comparison's floor.
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    from manipulation.robots import FR3_SHARPA_ALL_JOINT_NAMES
    from manipulation.tasks.functional_grasping.core.rl.playback import PlaybackRunner
    from manipulation.tasks.functional_grasping.stages.adjustontable.runner import AdjustOnTableRunner

    header = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["infos"]["functional_grasping"]
    groups = tuple(header["contract"]["shared"]["model_inputs"]["actor"]["groups"])
    cfg, agent, target_set, arguments = playback_cfgs(args.target_set, overrides, num_envs=args.num_envs,
                                                      device=args.device, seed=args.seed,
                                                      objects=args.objects)
    k, record_steps = min(args.record_lanes, args.num_envs), min(args.record_steps, args.steps)
    trace = {"steps": [], "meta": {}}
    with launch_simulation(cfg, args):
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from manipulation.tasks.functional_grasping.core.mdp.object_shape import shape_object_name
        from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model
        from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state
        from manipulation.tasks.functional_grasping.shape.point_tokens import PointTokenTable
        from manipulation.tasks.functional_grasping.shape.policy_table import PolicyShapeTable

        env = gym.make(TASK, cfg=cfg)
        raw = env.unwrapped
        tracker = get_task_state(raw)
        # The finger-node term must have built (module docstring): this raises its recorded build failure.
        tracker.hand_node_way()
        sensors = get_sensor_model(raw)
        robot = raw.scene["robot"]
        canon, _ = robot.find_joints(list(FR3_SHARPA_ALL_JOINT_NAMES), preserve_order=True)
        canon = torch.tensor(canon, dtype=torch.long, device=raw.device)
        cpu = lambda value: value[:k].detach().to("cpu").clone()  # noqa: E731
        env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        player = PlaybackRunner(env, agent.to_dict(), device=agent.device, stage_runner=AdjustOnTableRunner,
                                policy_block=args.policy_block)
        player.load(str(args.checkpoint))
        actor = player.get_inference_policy(device=raw.device)
        arm, hand = raw.action_manager.get_term("arm"), raw.action_manager.get_term("hand")
        catalog = tracker._object_catalog
        trace["meta"] = {"checkpoint": str(args.checkpoint.resolve()), "num_envs": k, "played_envs": raw.num_envs,
                         "target_set": str(target_set.path), "objects": args.objects,
                         "targets": len(raw.cfg.events.reset_scene.params["selected_target_ids"]),
                         "policy_block": int(player.policy_block),
                         "groups": groups, "code_tree": str(Path(sys.modules["manipulation"].__file__).parents[1]),
                         "arguments": arguments, "hidden_dims": list(agent.actor.hidden_dims),
                         "device": args.device}
        def command_state():
            return {"arm_held": cpu(arm.held_target), "arm_velocity": cpu(arm.velocity),
                    "hand_target": cpu(hand.controller.joint_pos_target),
                    "hand_feedforward": cpu(hand.controller.feedforward_effort)}

        def reading():
            state = sensors.robot_state(True)
            return {"joint_pos": cpu(state.joint_pos[:, canon]), "joint_vel": cpu(state.joint_vel[:, canon]),
                    "palm_pose": cpu(state.palm_pose_w), "palm_vel": cpu(state.palm_vel_w),
                    "object_pose": cpu(sensors.object_pose_w(True)), "object_age": cpu(sensors.object_pose_age_s()),
                    "root_pose": cpu(robot.data.root_link_pose_w.torch),
                    "root_vel": cpu(robot.data.root_link_vel_w.torch)}

        def task_view():
            return {"final_palm_position": cpu(tracker.final_target_palm_position_object),
                    "final_palm_quaternion": cpu(tracker.final_target_palm_quaternion_object),
                    "final_hand_q": cpu(tracker.final_target_hand_q), "height_target": cpu(tracker.lift.height_target),
                    "object_index": cpu(catalog.global_env_object_index), "policy_block": cpu(raw.policy_block_ids)}

        terms = raw.termination_manager
        names = list(terms.active_terms)
        ended = torch.zeros((), dtype=torch.long, device=raw.device)
        by_term = {name: torch.zeros((), dtype=torch.long, device=raw.device) for name in names}
        obs = env.get_observations()
        # This observation was computed before the runner bound the played block.
        if "policy_block" in groups:
            obs["policy_block"][:] = float(player.policy_block)
        started = time.time()
        with torch.inference_mode():
            for step in range(args.steps):
                recording = step < record_steps
                if recording:
                    record = {"step": int(raw.common_step_counter), "obs": {g: cpu(obs[g]) for g in groups},
                              "reading": reading(), "command": command_state(), "task": task_view()}
                action = actor(obs)
                if recording:
                    record["action"] = cpu(action)
                obs, _, dones, _ = env.step(action)
                actor.reset(dones.bool())
                done = dones.bool()
                ended += done.sum()
                for name in names:
                    by_term[name] += (terms.get_term(name) & done).sum()
                if recording:
                    record["dones"] = cpu(dones)
                    record["command_after"] = command_state()
                    trace["steps"].append(record)
                if step % 100 == 0:
                    print(f"[CAPTURE] step {step} / {args.steps}, {time.time() - started:.1f} s", flush=True)
        # An environment changes its object between episodes: every object a recorded lane played.
        played = sorted({int(slot) for record in trace["steps"] for slot in record["task"]["object_index"]})
        names = [shape_object_name(spec.usd_path) for spec in catalog.configured_specs]
        scales = [float(spec.scale) for spec in catalog.configured_specs]
        shapes = PolicyShapeTable(raw.cfg.shape_table_path, names, scales).global_inputs
        clouds = PointTokenTable(raw.cfg.point_token_table_path, names, scales)
        trace["objects"] = {slot: {"shape": shapes[slot].cpu(), "normals": clouds.normals[slot].cpu(),
                                   "points": (clouds.points[slot] * clouds.scales[slot]).float().cpu()}
                            for slot in played}
        outcomes = {"episodes": int(ended), **{name: int(value) for name, value in by_term.items()}}
        outcomes["success_rate"] = outcomes.get("success", 0) / max(outcomes["episodes"], 1)
        trace["meta"]["outcomes"] = outcomes
        torch.save(trace, args.out / "trace.pt")
        (args.out / "outcomes.json").write_text(json.dumps({"meta": {key: value for key, value in trace["meta"].items()
                                                                     if key != "arguments"},
                                                            "steps": args.steps}, indent=1))
        print(f"[CAPTURE] outcomes {json.dumps(outcomes)}", flush=True)
        print(f"[CAPTURE] wrote {args.out / 'trace.pt'}: {len(trace['steps'])} steps x {k} lanes, "
              f"code {trace['meta']['code_tree']}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
