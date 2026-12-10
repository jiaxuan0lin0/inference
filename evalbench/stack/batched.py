"""Batched MuJoCo lanes in one process: builder A's CPU engine and robot side for N lanes, builder B's sensing tier,
judges and the checkpoint policy batched on one device.

    python -m evalbench.runner.cli --manifest <manifests_v4>/G0.jsonl --method rl \
        --method-kwargs '{"checkpoint": "<model.pt>", "device": "cuda:0"}' --stack evalbench.stack.batched:make_stack \
        --stack-kwargs '{"static": "<export>/static.pt", "objects": "<export>/objects.pt", "lanes": 16,
                         "device": "cuda:0"}' --out <dir> [--video 3]

runner/lanes.py hands a stack with ``run_episodes`` its whole episode list. All lanes run in lockstep, each in
runner/loop.py's per-lane order: at a control step the tier's observation, the policy's commands (its lift command the
deployable T-hat, or the native machine's T in the NATIVE_TRUE_T condition), the robot side's delivery; per physics
tick the robot side's torques, the engine step (every lane on the CPU, one after another), the state (Engine.state),
the judges' tick, the tier's tick; at the boundary the judges' decisions. A lane whose primary judge is done (or that
reached the horizon) ends its episode - each judge's result taken at its own first done boundary, a secondary still
running taken then and flagged truncated (runner/loop._merge_judges) - and the next manifest episode starts on it at
once. The capability clock only: the policy has no compute budget; ``compute.wall_s`` is the lane's share of the
batched policy calls.

Command path: the robot side's delays and events are the episode's sensing draws (draw_sensing, the training's
distributions) whenever the condition's domain randomization is on, whatever the perception tier (they are the robot's,
the same for every method); ``CommandDraws.none`` with it off. Perception: ``gt``, ``gt_noise`` and the stress tier
``gt_noise_outages`` (sensing/tiers.py), and ``fp_oracle_mask`` (sensing/fp_tier.py: ``gt_noise`` with the object pose
from simulated L515s, FoundationPose and the deployed pose fusion; its settings are the stack's ``foundationpose``
keyword, e.g. ``{"root": <FoundationPose checkout>, "cameras": 2}``, and each result's ``compute.notes["perception"]``
records the episode's perception).
Hooks: the video hook per lane (runner/media.VideoHook on the lane's render model); traces are not recorded here.
"""
from __future__ import annotations

import copy
import time
from types import SimpleNamespace

import numpy as np
import torch

from evalbench.core.types import ComputeRecord, EpisodeResult, JudgeKind, LiftCommandSource, Perception
from evalbench.policy.lift_command import lift_target

TICKS_PER_STEP = 4
STATE_FIELDS = ("joint_pos", "joint_vel", "body_pose", "body_vel", "root_pose", "root_vel", "object_pose",
                "object_vel", "object_mass")


def _rows(state, ids):
    from evalbench.judge.shim import TickState

    return TickState(*(getattr(state, name)[ids] for name in STATE_FIELDS))


def simulator_state(engine, robot, lane: int, access):
    """``Observation.sim_state`` of a lane at a control boundary (core.types.SimulatorState) for a method whose access
    declares ``simulator_state``, else None: the engine's joints, object pose and velocity, palm pose and solver warm
    start, the robot side's FR3 controller ramp - the state, never the episode's physics draw (the plant gains, friction,
    mass and table shift stay in the engine and the robot side)."""
    from evalbench.core.types import SimulatorState

    if not access.simulator_state:
        return None
    ln = engine.lanes[lane]
    d, ix = ln.data, ln.index
    arm = robot.arm
    return SimulatorState(
        joint_pos=d.qpos[ix.qadr].copy(), joint_vel=d.qvel[ix.dadr].copy(),
        object_pose=engine.object_root_pose()[lane].copy(), object_velocity=engine.object_velocity()[lane].copy(),
        palm_pose=engine.palm_pose()[lane].copy(),
        arm_controller={name: getattr(arm, name)[lane].numpy().copy() for name in arm.STATE},
        solver_warmstart=d.qacc_warmstart.copy())


class _LaneRender:
    """The engine as runner/media.VideoHook reads it, for one lane (its render model synced to the lane)."""

    def __init__(self, engine, lane: int) -> None:
        from evalbench.engine.scene import OBJECT_BODY

        self._engine, self._lane, self.object_body = engine, lane, OBJECT_BODY

    @property
    def mj_model(self):
        return self._engine.render_model(self._lane)[0]

    @property
    def mj_data(self):
        return self._engine.render_model(self._lane)[1]


class _MethodLane:
    """A per-episode method (methods/api.Method: reset / act on one Observation) as the stack's policy on a ONE-lane
    stack (the runner's ``--lanes`` processes run several): the tier's reading as the method's access allows, the
    deployable lift command (policy/lift_command.DeployableLift: the episode's T = base + H) or the native machine's T,
    the method's RobotCommand to the robot side; the lane's true state (``simulator_state``) when the method's access
    declares it."""

    def __init__(self, method, condition, layout, device, engine, robot) -> None:
        from evalbench.policy.lift_command import DeployableLift

        self.method, self.condition, self.device = method, condition, torch.device(device)
        self.engine, self.robot = engine, robot
        self.lift = DeployableLift(1, self.device)
        self.last = None

    def bind(self, layout, num_lanes: int, lift_source, **_) -> None:
        if num_lanes != 1:
            raise ValueError("A per-episode method runs on a one-lane stack (lanes 1; the runner's --lanes processes).")

    def reset_lanes(self, lanes, targets, start_joint_pos, lift_target_m, *, specs) -> None:
        from evalbench.core.types import RobotCommand
        from evalbench.methods.api import public_spec, task_info
        from evalbench.runner.interfaces import CONTROL_HZ

        spec, access = specs[0], self.method.access
        self.method.reset(public_spec(spec, access), task_info(spec, access, self.method.budget,
                                                               clock=self.condition.clock.value, control_hz=CONTROL_HZ,
                                                               horizon_s=self.condition.horizon_s))
        q = start_joint_pos[0].double().cpu().numpy()
        self.last = RobotCommand(arm_q_target=q[:7], hand_q_target=q[7:], hand_tau_ff=np.zeros(22))
        self.lift.reset(torch.zeros(1, dtype=torch.long, device=self.device), lift_target_m.to(self.device))
        self.step = 0
        self.done_step = None

    def act_lanes(self, sensed, root_pose, root_vel, native_target=None):
        from evalbench.core.types import Observation

        s = {k: v.to(self.device) for k, v in vars(sensed).items()}
        target = self.lift.update() if native_target is None else native_target.to(self.device)
        access = self.method.access
        n = lambda key: s[key][0].double().cpu().numpy()  # noqa: E731
        obs = Observation(step=self.step, time_s=self.step / 60.0,
                          arm_q=n("joint_pos")[:7] if access.proprioception else None,
                          arm_qd=n("joint_vel")[:7] if access.proprioception else None,
                          hand_q=n("joint_pos")[7:] if access.proprioception else None,
                          hand_qd=n("joint_vel")[7:] if access.proprioception else None, hand_tau_measured=None,
                          object_pose=n("object_pose") if access.object_pose_estimate else None,
                          object_pose_age_s=float(s["object_age"][0, 0]) if access.object_pose_estimate else None,
                          object_pose_valid=bool(s["object_valid"][0]) and access.object_pose_estimate,
                          lift_target_m=float(target[0]), palm_pose=n("palm_pose") if access.proprioception else None,
                          palm_vel=n("palm_vel") if access.proprioception else None,
                          sim_state=simulator_state(self.engine, self.robot, 0, access))
        if self.done_step is None:
            command, _record = self.method.act(obs)
            self.last = command
            if self.method.done() is not None:
                # The method is done: its last command is held, the stack ends the lane after the grace.
                self.done_step = self.step
        self.step += 1
        command = self.last
        t = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)[None]  # noqa: E731
        return SimpleNamespace(arm_q_target=t(command.arm_q_target), hand_q_target=t(command.hand_q_target),
                               hand_tau_ff=t(command.hand_tau_ff), lift_target=target)

    def commands(self, step, lanes) -> list:
        return [self.last for _ in lanes]


class BatchedMujocoStack:
    def __init__(self, condition, *, static, objects=None, hand_modes=None, lanes: int = 16, device: str = "cuda:0",
                 layout: str | None = None, fused_tick: bool = True, foundationpose: dict | None = None) -> None:
        from evalbench.assets.static import load_static
        from evalbench.control.robot import RobotSide
        from evalbench.engine.engine import Engine
        from evalbench.engine.params import PhysicsParams
        from evalbench.judge.shim import DEFAULT_LAYOUT_PATH, RobotLayout

        if condition.perception not in (Perception.GT, Perception.GT_NOISE, Perception.GT_NOISE_OUTAGES,
                                        Perception.FP_ORACLE_MASK):
            raise ValueError(f"The batched MuJoCo stack serves the sensor-model tiers (sensing/tiers.TIERS) and "
                             f"fp_oracle_mask, not {condition.perception}.")
        if (condition.perception == Perception.FP_ORACLE_MASK) != (foundationpose is not None):
            raise ValueError("The fp_oracle_mask tier takes the stack's foundationpose settings (and only it).")
        self.foundationpose = foundationpose
        self.condition = condition
        self.n = int(lanes)
        self.device = torch.device(device)
        self.layout = RobotLayout.from_json(layout or DEFAULT_LAYOUT_PATH)
        self.assets = load_static(static, objects, hand_modes)
        # The hand the run's method drives (run_episodes: methods/api.Method.hand_mode; EpisodeStack.prepare).
        self.hand_mode = "mit"
        self.engine = Engine(self.assets, PhysicsParams.load(condition.physics_set), lanes=self.n)
        self.robot = RobotSide(self.assets, self.n)
        self.fused_tick = bool(fused_tick)
        self.stats = {}

    # -- the run's judges and tier (they need the run's targets) --------------------------------------------------------
    def _prepare(self, specs, native_arm: str) -> None:
        """The run's judges (the native machine on the method's shaping arm ``native_arm``, methods/api.Method
        .native_arm) and its sensing tier."""
        from manipulation.tasks.functional_grasping.core.sensing.sensor_model import sensor_model_contract
        from manipulation.tasks.functional_grasping.stages.adjustontable.env_cfg import AdjustOnTableEnvCfg

        from evalbench.data import data_path, read_index
        from evalbench.judge.engine_state import EngineStates
        from evalbench.judge.judge import Judge
        from evalbench.sensing.tiers import SensorModelTier

        keys = {s.target.target_set for s in specs}
        if len(keys) != 1:
            raise ValueError(f"One run judges one asset index (split), got {sorted(keys)}.")
        index = read_index(keys.pop())
        self.index = index
        ids = sorted({int(s.target.target_id) for s in specs})
        files = index["files"]
        missing = [t for t in ids if index["targets"][str(t)]["way"]["kind"] != "table"]
        if missing or not files.get("way_node_table") or not files.get("way_tip_table"):
            raise ValueError(f"The {index['split']} index has no way tables for {len(missing)} of the run's targets "
                             f"(e.g. {missing[:3]}): the judge reads the training-format tables (builder D).")
        # The judge's configuration: this tree's stage on the run's targets (the reset event's start tables are not
        # read: the manifest places every start), its per-target tables from the split's asset index.
        cfg = AdjustOnTableEnvCfg(target_set=str(data_path(index["target_set"]["rest_set"])), targets=ids,
                                  target_artifacts={})
        state = cfg.actions.task_state
        state.hand_node_way_table_path = str(data_path(files["way_node_table"]))
        state.hand_tip_way_table_path = str(data_path(files["way_tip_table"]))
        state.hand_rope_value_path = str(data_path(files["rope_v3"]))
        state.hand_rope_sdf_path = str(data_path(files["object_sdf"]))
        cfg.episode_length_s = float(self.condition.horizon_s)
        self.cfg = cfg
        self.kinds = tuple(k.value for k in (self.condition.primary_judge, *self.condition.secondary_judges))
        self.judge = Judge(cfg, self.layout, self.n, self.device, kinds=self.kinds, fused_tick=self.fused_tick,
                           native_arm=native_arm)
        if self.condition.perception == Perception.FP_ORACLE_MASK:
            from evalbench.sensing.fp_tier import FoundationPoseTier

            self.tier = FoundationPoseTier(cfg, self.layout, self.n, self.device, self.engine, **self.foundationpose)
        else:
            self.tier = SensorModelTier(self.condition.perception.value, cfg, self.layout, self.n, device=self.device)
        self.sensor_model = sensor_model_contract(cfg.actions.sensors, float(cfg.sim.dt))
        self.engine._states = EngineStates(self.engine, self.layout, self.device)

    def _start(self, lanes: list[int], specs: list, backend) -> None:
        from evalbench.control.delivery import CommandDraws
        from evalbench.engine.randomization import draw_physics
        from evalbench.judge.judge import JudgeEpisode
        from evalbench.sensing.draws import EPISODE_STEPS, draw_sensing

        draws = []
        # The command-path events cover the whole horizon (stack/episode.py's rule).
        steps = max(EPISODE_STEPS, int(round(self.condition.horizon_s * 60.0)))
        for lane, spec in zip(lanes, specs, strict=True):
            physics = draw_physics(spec, self.assets, enabled=self.condition.domain_randomization)
            self.engine.reset(lane, spec, physics, self.hand_mode)
            sensing = draw_sensing(spec, self.sensor_model, steps=steps)
            command = (CommandDraws(sensing.hand_action_delay_ticks, sensing.arm_action_delay_ticks,
                                    sensing.command_miss, sensing.hand_hold)
                       if self.condition.domain_randomization else CommandDraws.none())
            self.robot.reset(lane, spec, physics, command, self.hand_mode)
            draws.append(sensing)
        ids = torch.tensor(lanes, dtype=torch.long, device=self.device)
        start = _rows(self.engine.state(), ids)
        targets = [self.judge._targets[int(s.target.target_id)] for s in specs]
        episodes = [JudgeEpisode(int(s.target.target_id), float(s.lift_height_m), s.start_kind == "near", 0.0)
                    for s in specs]
        self.judge.reset(ids, episodes, start)
        self.tier.reset(ids, draws, start)
        height = torch.tensor([float(s.lift_height_m) for s in specs], device=self.device)
        target = lift_target(height, start.root_pose[:, 2].to(self.device))
        backend.reset_lanes(ids, targets, start.joint_pos, target, **({"specs": specs} if isinstance(backend, _MethodLane) else {}))

    # -- the run ----------------------------------------------------------------------------------------------------------
    def run_episodes(self, specs, method, condition, hooks, path) -> int:
        from evalbench.methods.api import METHOD_DONE_GRACE_S
        from evalbench.runner import results as R
        from evalbench.runner.loop import _merge_judges
        from evalbench.runner.media import VideoHook

        backend = getattr(method, "policy", None)
        if not hasattr(backend, "act_lanes"):
            # A per-episode method (methods/api.Method): one lane, one Observation per control step.
            backend = _MethodLane(method, condition, self.layout, self.device, self.engine, self.robot)
        if not specs:
            return 0
        if len(specs) < self.n:
            raise ValueError(f"{len(specs)} episodes for {self.n} lanes: give the stack at most as many lanes.")
        self.hand_mode = method.hand_mode
        self._prepare(specs, method.native_arm)
        backend.bind(self.layout, self.n, condition.lift_command, index=self.index,
                     target_ids=sorted({int(s.target.target_id) for s in specs}))
        n, kinds, primary = self.n, self.kinds, condition.primary_judge.value
        horizon = int(round(condition.horizon_s * 60.0))
        grace = int(round(METHOD_DONE_GRACE_S * 60.0))
        videos = [h for h in hooks.items if isinstance(h, VideoHook)]
        lane_hooks = [[copy.deepcopy(h) for h in videos] for _ in range(n)]
        views = [SimpleNamespace(engine=_LaneRender(self.engine, k)) for k in range(n)]
        queue = list(specs)
        spec_of = [None] * n
        steps = np.zeros(n, dtype=np.int64)
        started = np.zeros(n)
        policy_s = np.zeros(n)
        results: list[dict] = [{} for _ in range(n)]

        def start(lanes):
            take = [queue.pop(0) for _ in lanes]
            self._start(lanes, take, backend)
            now = time.perf_counter()
            for lane, spec in zip(lanes, take):
                spec_of[lane], steps[lane], started[lane], policy_s[lane], results[lane] = spec, 0, now, 0.0, {}
                for hook in lane_hooks[lane]:
                    hook.on_reset(spec, views[lane])

        start(list(range(min(n, len(queue)))))
        state = self.engine.state()
        count, lane_ticks, run_started = 0, 0, time.perf_counter()
        timing = {"policy": 0.0, "engine": 0.0, "judge": 0.0, "tier": 0.0, "state": 0.0}
        while any(s is not None for s in spec_of):
            running = [k for k in range(n) if spec_of[k] is not None]
            t0 = time.perf_counter()
            sensed = self.tier.observe()
            native = (self.judge.lift_target("native") if condition.lift_command == LiftCommandSource.NATIVE_TRUE_T
                      else None)
            step = backend.act_lanes(sensed, state.root_pose, state.root_vel, native_target=native)
            # Every lane together (the robot side keeps one control-step phase); an idle lane's engine is off.
            commands = backend.commands(step, range(n))
            t1 = time.perf_counter()
            timing["policy"] += t1 - t0
            policy_s[running] += (t1 - t0) / len(running)
            self.robot.deliver(list(range(n)), commands)
            self.judge.begin_step()
            for k in range(TICKS_PER_STEP):
                a = time.perf_counter()
                self.robot.control(self.engine)
                self.engine.step()
                b = time.perf_counter()
                state = self.engine.state()
                c = time.perf_counter()
                self.judge.tick(state, boundary=k == TICKS_PER_STEP - 1)
                d = time.perf_counter()
                self.tier.tick(state)
                e = time.perf_counter()
                timing["engine"] += b - a
                timing["state"] += c - b
                timing["judge"] += d - c
                timing["tier"] += e - d
                for lane in running:
                    for hook in lane_hooks[lane]:
                        hook.on_tick(int(steps[lane]) * TICKS_PER_STEP + k, None, views[lane])
            a = time.perf_counter()
            decisions = self.judge.end_step()
            timing["judge"] += time.perf_counter() - a
            lane_ticks += TICKS_PER_STEP * len(running)
            steps[running] += 1
            done = {kind: decisions[kind].done.cpu().numpy() for kind in kinds}
            for kind in kinds:
                for lane in running:
                    if kind not in results[lane] and done[kind][lane]:
                        results[lane][kind] = self.judge.results([lane], kind)[0]
            # A one-lane per-episode method that is done ends after the grace (runner/loop.py's rule).
            method_done = (isinstance(backend, _MethodLane) and backend.done_step is not None
                           and steps[0] - backend.done_step >= grace)
            ended = [lane for lane in running if primary in results[lane] or steps[lane] >= horizon or method_done]
            for lane in ended:
                finished = {kind: kind in results[lane] for kind in kinds}
                for kind in kinds:
                    if kind not in results[lane]:
                        results[lane][kind] = self.judge.results([lane], kind)[0]
                spec = spec_of[lane]
                end = "method_done" if method_done and primary not in results[lane] else None
                merged = _merge_judges(condition, {JudgeKind(k): v for k, v in results[lane].items()},
                                       {JudgeKind(k): v for k, v in finished.items()}, end)
                notes = {"steps": int(steps[lane]), "sim_time_s": int(steps[lane]) / 60.0, "lanes": n}
                perception = self.tier.episode_notes(lane)
                if perception:
                    notes["perception"] = perception
                compute = ComputeRecord(wall_s=float(policy_s[lane]), model_calls=int(steps[lane]), notes=notes)
                privileged = bool(method.access.simulator_state)
                result = EpisodeResult(spec_id=spec.episode_id, method=method.name,
                                       condition={**condition.as_dict(), "privileged": privileged},
                                       judge=merged, compute=compute, wall_s=time.perf_counter() - started[lane])
                paths = {}
                for hook in lane_hooks[lane]:
                    paths.update(hook.on_end(result, views[lane]) or {})
                result.video_paths = list(paths.get("video_paths", []))
                R.append(path, result)
                count += 1
                print(f"[STACK] {spec.episode_id}: {merged.done_reason} at {merged.done_time_s:.2f} s, endpoint "
                      f"{merged.success_endpoint}, native {merged.success_native}; {count} / {len(specs)} episodes, "
                      f"{lane_ticks / (time.perf_counter() - run_started):.0f} lane-ticks/s", flush=True)
                spec_of[lane] = None
            refill = [lane for lane in ended if queue]
            if refill:
                start(refill)
                state = self.engine.state()
            for lane in ended:
                if spec_of[lane] is None and self.engine.lanes[lane] is not None:
                    self.engine.lanes[lane].active = False
        wall = time.perf_counter() - run_started
        self.stats = {"episodes": count, "wall_s": wall, "lane_ticks": lane_ticks, "lane_ticks_per_s": lane_ticks / wall,
                      "lanes": n, "seconds": timing, **({"perception_seconds": self.tier.seconds}
                                                         if condition.perception == Perception.FP_ORACLE_MASK else {})}
        print(f"[STACK] done: {self.stats}", flush=True)
        return count

    def close(self) -> None:
        self.judge = self.tier = None


def make_stack(condition, **kwargs) -> BatchedMujocoStack:
    return BatchedMujocoStack(condition, **kwargs)


__all__ = ["BatchedMujocoStack", "make_stack"]
