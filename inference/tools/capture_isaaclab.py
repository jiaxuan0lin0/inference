"""The runtime gate's IsaacLab trace: a checkpoint played in IsaacLab, every control step's actor inputs and outputs.

    PYTHONPATH=<training tree>:<this tree> OMNI_KIT_ACCEPT_EULA=Y <env_isaaclab_physx513fix python> \
        inference/tools/capture_isaaclab.py --checkpoint <model.pt> --out <dir> --target-set <name> \
        [--object-shard K/N] [--num_envs 256] [--steps 1200] [--record-lanes 64] [--record-steps 600] \
        [--policy-block <b>] --headless --device cuda:0 [agent.<path>=<value> ...] [env.<path>=<value> ...]

Run in the checkpoint's code line: the training tree first on the path (its code, target sets and data), this tree for
``inference``. The environment and agent configurations are built the way the training launcher builds a playback
(scripts/functional_grasping/train.py --play): the registered task's configurations resolved with the launch's Hydra
overrides (isaaclab_tasks.utils.hydra.resolve_task_config) - ``env.target_set`` / ``env.targets`` the target set's path
and every target (the target set's own environment tables then bind, core/env_cfg.bind_target_tables), with
``--object-shard K/N`` also ``env.object_shard=[K,N]``, the playback overrides (curriculum off, statistics frozen, the
stage's play overrides) and the run's own overrides passed through (e.g. ``agent.actor.hidden_dims=[1024,1024,512,512]``)
-, the agent's smoothness lanes bound to the environment (clone_strategy.bind_smoothness_lanes), then IsaacLab's play.py
steps (seed, device, ``gym.make``, the RSL-RL wrapper, the stage's PlaybackRunner with the SAPG block
``--policy-block`` - default the leader -, the deterministic mean actions through the D2 env_actions).

``--object-shard K/N`` (train.py --play's option): the process is configured as rank K of an N-rank run (the training
tree's core/env_cfg.run_rank): the whole set's catalog (the checkpoint's contract), rank K's objects spawned and its
targets played. One process cannot hold the finger-node term of a large set (its way cells exceed the term's int32
offsets), so such a set is captured one shard at a time and the N shards' outcomes are
summed. A capture whose node term does not build is refused: the training's setup agreement that raises such a failure
never runs in a playback, and NaN node buffers hold every episode at ladder row A1 (0 successes).

Per control step, for the first ``--record-lanes`` lanes and ``--record-steps`` steps: the actor's observation groups,
its env actions, the sensor model's measured readings, the FR3 base pose, the PC side's command state before and after
the step (arm held target, executed velocity and filter; hand q*, held feed-forward and both filters), the task the
actor reads (final palm pose, grasp hand, object slot, T, the block). The catalog's object names and scales (slot order)
and the shape / point-token tables the environment reads go into the trace's meta. Over all lanes and steps, the
episode outcomes: per termination term the episodes it ended (all lanes, and the training lanes without the smoothness
lanes), the playback's success rate next to the training's.
inference/tools/compare_isaaclab.py rebuilds every group and command with inference.runtime and compares.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

TASK = "Isaac-FunctionalGrasping-AdjustOnTable-v0"
# scripts/functional_grasping/train.py PLAY_OVERRIDES: playback freezes the curriculum and the target statistics.
PLAY_OVERRIDES = ("env.curriculum=null", "env.events.reset_scene.params.update_statistics=false")


def playback_cfgs(target_set_name: str, overrides, *, num_envs: int, device: str, seed: int,
                  object_shard: str | None = None):
    """(env_cfg, agent_cfg) of a playback as train.py --play resolves them (module docstring): every target of the set,
    with ``object_shard`` (``K/N``) the process configured as rank K of an N-rank run (``env.object_shard=[K,N]``)."""
    import gymnasium as gym  # noqa: F401
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.hydra import resolve_task_config

    from manipulation.tasks.functional_grasping.core.scene.clone_strategy import bind_smoothness_lanes
    from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set
    from manipulation.tasks.functional_grasping.registry import register_gym_tasks, stage_spec

    register_gym_tasks()
    target_set = load_target_set(target_set_name)
    selected = target_set.select(target_set.target_ids).target_ids
    shard = []
    if object_shard is not None:
        from manipulation.tasks.functional_grasping.core.targets.selection import parse_object_shard

        shard = ["env.object_shard=[{},{}]".format(*parse_object_shard(object_shard))]
    arguments = [*overrides, f"env.target_set={json.dumps(str(target_set.path))}",
                 f"env.targets={json.dumps(list(selected), separators=(',', ':'))}", *shard, *PLAY_OVERRIDES,
                 *stage_spec(TASK).play_overrides]
    previous = sys.argv
    sys.argv = [previous[0], *arguments]
    try:
        env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    finally:
        sys.argv = previous
    bind_smoothness_lanes(env_cfg, agent_cfg)
    agent_cfg.seed = seed
    agent_cfg.device = device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = device
    return env_cfg, agent_cfg, target_set, arguments


def main():
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-set", required=True, help="The run's target set (its --target-set).")
    parser.add_argument("--object-shard", metavar="K/N",
                        help="Configure the process as rank K (from 0) of an N-rank run: rank K's objects and targets "
                             "(module docstring); a set whose node term one process cannot hold needs it.")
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

    from manipulation.robots import FR3_SHARPA_ALL_JOINT_NAMES
    from manipulation.tasks.functional_grasping.core.rl.playback import PlaybackRunner
    from manipulation.tasks.functional_grasping.stages.adjustontable.runner import AdjustOnTableRunner
    from scripts.functional_grasping.performance_support import preserve_failure_exit_status

    header = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["infos"]["functional_grasping"]
    groups = tuple(header["contract"]["shared"]["model_inputs"]["actor"]["groups"])
    cfg, agent, target_set, arguments = playback_cfgs(args.target_set, overrides, num_envs=args.num_envs,
                                                      device=args.device, seed=args.seed,
                                                      object_shard=args.object_shard)
    k, record_steps = min(args.record_lanes, args.num_envs), min(args.record_steps, args.steps)
    trace = {"steps": [], "meta": {}}
    with launch_simulation(cfg, args), preserve_failure_exit_status():
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from manipulation.tasks.functional_grasping.core.mdp.object_shape import shape_object_name
        from manipulation.tasks.functional_grasping.core.rl.smoothness_lanes import training_lanes
        from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model
        from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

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
                         "target_set": str(target_set.path), "object_shard": args.object_shard,
                         "targets": len(raw.cfg.events.reset_scene.params["selected_target_ids"]),
                         "policy_block": int(player.policy_block),
                         "groups": groups, "code_tree": str(Path(sys.modules["manipulation"].__file__).parents[1]),
                         "arguments": arguments, "hidden_dims": list(agent.actor.hidden_dims),
                         "shape_table": str(raw.cfg.shape_table_path),
                         "point_tokens": str(raw.cfg.point_token_table_path),
                         "objects": [shape_object_name(spec.usd_path) for spec in catalog.configured_specs],
                         "scales": [float(spec.scale) for spec in catalog.configured_specs], "device": args.device}

        def command_state():
            return {"arm_held": cpu(arm.held_target), "arm_velocity": cpu(arm.velocity),
                    "arm_filter": cpu(arm.command_filter.speed),
                    "hand_target": cpu(hand.controller.joint_pos_target),
                    "hand_feedforward": cpu(hand.controller.feedforward_effort),
                    "hand_filter_position": cpu(hand.command_filter.position),
                    "hand_filter_feedforward": cpu(hand.command_filter.feedforward)}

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
        train_mask = training_lanes(raw)
        ended = {name: torch.zeros((), dtype=torch.long, device=raw.device) for name in ("all", "training")}
        by_term = {scope: {name: torch.zeros((), dtype=torch.long, device=raw.device) for name in names}
                   for scope in ("all", "training")}
        obs = env.get_observations()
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
                for scope, mask in (("all", done), ("training", done & train_mask)):
                    ended[scope] += mask.sum()
                    for name in names:
                        by_term[scope][name] += (terms.get_term(name) & mask).sum()
                if recording:
                    record["dones"] = cpu(dones)
                    record["command_after"] = command_state()
                    trace["steps"].append(record)
                if step % 100 == 0:
                    print(f"[CAPTURE] step {step} / {args.steps}, {time.time() - started:.1f} s", flush=True)
        outcomes = {scope: {"episodes": int(ended[scope]),
                            **{name: int(value) for name, value in by_term[scope].items()}} for scope in ended}
        for scope, counts in outcomes.items():
            counts["success_rate"] = counts.get("success", 0) / max(counts["episodes"], 1)
        trace["meta"]["outcomes"] = outcomes
        torch.save(trace, args.out / "trace.pt")
        (args.out / "outcomes.json").write_text(json.dumps({"meta": {key: value for key, value in trace["meta"].items()
                                                                     if key not in ("objects", "scales", "arguments")},
                                                            "steps": args.steps}, indent=1))
        print(f"[CAPTURE] outcomes {json.dumps(outcomes)}", flush=True)
        print(f"[CAPTURE] wrote {args.out / 'trace.pt'}: {len(trace['steps'])} steps x {k} lanes, "
              f"code {trace['meta']['code_tree']}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
