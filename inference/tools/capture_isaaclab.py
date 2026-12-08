"""The runtime gate's IsaacLab trace: a checkpoint played in IsaacLab, every control step's actor inputs and outputs.

    PYTHONPATH=<this tree>:<this tree>/third_party OMNI_KIT_ACCEPT_EULA=Y <env_isaaclab_physx513fix python> \
        inference/tools/capture_isaaclab.py --checkpoint <model.pt> --out <dir> [--num_envs 64] [--steps 300] \
        [--policy-block <b>] [--target-set <name>] --headless --device cuda:0

Run in the checkpoint's code line (this tree). The checkpoint's playback (PlaybackRunner: its contract checked against
this tree, the SAPG block ``--policy-block`` - default the leader -, the deterministic mean actions through the D2
env_actions) over the training TargetSet, seed 42, and per control step: the actor's observation groups, its env
actions, the sensor model's measured readings, the FR3 base pose, the PC side's command state before and after the
step (arm held target, executed velocity and filter; hand q*, held feed-forward and both filters), the task the actor
reads (final palm pose, grasp hand, object slot, T, the prelift latch, the block). The catalog's object names and
scales (slot order) go into the trace's meta.
inference/tools/compare_isaaclab.py rebuilds every group and command with inference.runtime and compares.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import sys
import time
from pathlib import Path


def main():
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--target-set", default="newton_pilot100x10_restmodes")
    parser.add_argument("--policy-block", type=int, default=None, help="The SAPG block played (default the leader).")
    args, _ = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]]
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    from manipulation.robots import FR3_SHARPA_ALL_JOINT_NAMES
    from manipulation.tasks.functional_grasping.core.rl.playback import PlaybackRunner
    from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set
    from manipulation.tasks.functional_grasping.stages.adjustontable.env_cfg import AdjustOnTableEnvCfg
    from manipulation.tasks.functional_grasping.stages.adjustontable.runner import AdjustOnTableRunner
    from manipulation.tasks.functional_grasping.stages.adjustontable.runner_cfg import AdjustOnTableRunnerCfg
    from scripts.functional_grasping.performance_support import preserve_failure_exit_status

    header = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["infos"]["functional_grasping"]
    groups = tuple(header["contract"]["shared"]["model_inputs"]["actor"]["groups"])
    target_set = load_target_set(args.target_set)
    chosen = [int(t) for t in target_set.target_ids]
    cfg = AdjustOnTableEnvCfg(target_set=str(target_set.path), targets=chosen)
    cfg.actions.task_state.shaping_arm = str(header["contract"]["stage"]["reward"]["shaping_arm"]["name"])
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, 42
    cfg.events.reset_scene.params["update_statistics"] = False
    cfg.curriculum = None
    agent = handle_deprecated_rsl_rl_cfg(AdjustOnTableRunnerCfg(), importlib.metadata.version("rsl-rl-lib"))
    agent.device = args.device
    trace = {"steps": [], "meta": {}}
    with launch_simulation(cfg, args), preserve_failure_exit_status():
        from manipulation.tasks.functional_grasping.core.env import FunctionalGraspingEnv
        from manipulation.tasks.functional_grasping.core.mdp.object_shape import shape_object_name
        from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model
        from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state

        raw = FunctionalGraspingEnv(cfg=cfg)
        tracker = get_task_state(raw)
        sensors = get_sensor_model(raw)
        robot = raw.scene["robot"]
        canon, _ = robot.find_joints(list(FR3_SHARPA_ALL_JOINT_NAMES), preserve_order=True)
        canon = torch.tensor(canon, dtype=torch.long, device=raw.device)
        cpu = lambda value: value.detach().to("cpu").clone()  # noqa: E731
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        player = PlaybackRunner(env, agent.to_dict(), device=args.device, stage_runner=AdjustOnTableRunner,
                                policy_block=args.policy_block)
        player.load(str(args.checkpoint))
        actor = player.get_inference_policy(device=args.device)
        arm, hand = raw.action_manager.get_term("arm"), raw.action_manager.get_term("hand")
        catalog = tracker._object_catalog
        trace["meta"] = {"checkpoint": str(args.checkpoint.resolve()), "num_envs": raw.num_envs,
                         "target_set": str(target_set.path), "policy_block": int(player.policy_block),
                         "groups": groups, "code_tree": str(Path(sys.modules["manipulation"].__file__).parents[1]),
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
                    "prelift_latched": cpu(tracker.lifecycle.prelift_latched),
                    "object_index": cpu(catalog.global_env_object_index), "policy_block": cpu(raw.policy_block_ids)}

        obs = env.get_observations()
        started = time.time()
        with torch.inference_mode():
            for step in range(args.steps):
                record = {"step": int(raw.common_step_counter), "obs": {g: cpu(obs[g]) for g in groups},
                          "reading": reading(), "command": command_state(), "task": task_view()}
                action = actor(obs)
                record["action"] = cpu(action)
                obs, _, dones, _ = env.step(action)
                actor.reset(dones.bool())
                record["dones"] = cpu(dones)
                record["command_after"] = command_state()
                trace["steps"].append(record)
                if step % 50 == 0:
                    print(f"[CAPTURE] step {step} / {args.steps}, {time.time() - started:.1f} s", flush=True)
        torch.save(trace, args.out / "trace.pt")
        print(f"[CAPTURE] wrote {args.out / 'trace.pt'}: {len(trace['steps'])} steps, "
              f"code {trace['meta']['code_tree']}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
