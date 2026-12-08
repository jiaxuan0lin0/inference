"""The evaluation judge: the endpoint machine (the formal success) and the native ladder machine on one state stream.

Per lane the judge reads only the simulator-agnostic state of every physics tick (``shim.TickState``: joints, body link
poses and velocities, the object's ROOT ORIGIN pose, the object mass, the tick's contacts) and the episode's task
parameters (``JudgeEpisode``: the target, the start kind, H). It never sees which method acts. The call order mirrors
IsaacLab's environment step exactly (ManagerBasedRLEnv.step and the task state's sampling, see machine.py), so that the
same inputs give the same decisions:

    judge.reset(lanes, episodes, start_state)        # the reset event's writes and calls, then the task-state reset
    for each control step:
        judge.begin_step()                           # process_actions: the step's safety, C's visibility, P's window
        for tick in 1 .. 4:
            judge.tick(state, boundary=tick == 4)    # ticks 1-3 sampled here, the pre-step poses of the next captured
        decisions = judge.end_step()                 # the boundary sample, the terminations, the ladder event

``end_step`` returns per machine the step's discrete decisions (``StepDecisions``); a lane whose ``done`` is set must be
reset (or frozen) before the next ``begin_step``. A done lane in the middle of a batch keeps stepping with the others
until the runner resets it; its decisions after done are not read.

The endpoint machine is the formal judge (JudgeKind.ENDPOINT, the user 2026-11-29); the native machine is the training's
rule (JudgeKind.NATIVE) and gives the native true T of the lift command (LiftCommandSource.NATIVE_TRUE_T).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from manipulation.tasks.functional_grasping.core.mdp.arm_starts import KIND_HOVER, KIND_SELF_STABLE
from manipulation.tasks.functional_grasping.core.scene.object_catalog import ObjectCatalog, up_axis_object
from manipulation.tasks.functional_grasping.core.constants import POSSESSION_FINGER_FORCE_N
from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set
from manipulation.tasks.functional_grasping.stages.adjustontable.ladder import (
    START_SOURCE_NATIVE_HOVER,
    START_SOURCE_NATIVE_NEAR,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.out_of_bounds import (
    ANOMALY_SPEED_M_S,
    CAUSES,
    HAND_CONTACT_WINDOW_S,
    MINIMUM_CENTER_Z_M,
    OUT_OF_BOUNDS_X_M,
    OUT_OF_BOUNDS_Y_M,
    out_of_bounds_reference,
)

from evalbench.core.types import DEFAULT_NATIVE_JUDGE_ARM

from .machine import MACHINE_KINDS, build_machine
from .result import EpisodeScorer
from .shim import JudgeWorld, RobotLayout, TickState


@dataclass(frozen=True)
class JudgeEpisode:
    """One lane's episode as the judge needs it.

    Attributes:
        target_id: The TargetSet target id (its grasp, rest pose and reference contacts).
        height_m: The lift command H [m]: the target T's height above the robot base (EpisodeSpec.lift_height_m; the
            training's U(25, 35 cm) since schema 149, frozen in the manifest).
        near_start: A near start (the hand at an interpolated grasp; KIND_SELF_STABLE in the start window log) or a
            hover start (KIND_HOVER) - the ladder start's source and the native start scan's support at t = 0 (since
            schema 142 a near start counts as supported, so its first state may pass row 8.1 unpaid; task_state.
            start_ladder). The endpoint machine's start does not depend on it.
        grasp_height_m: The lift's z_grasp diagnostic (link8 at the reference grasp); 0 when unknown (no rule reads it).
    """

    target_id: int
    height_m: float
    near_start: bool = False
    grasp_height_m: float = 0.0


@dataclass
class StepDecisions:
    """One machine's discrete decisions at a control boundary (every lane; (N,) tensors on the judge's device).

    ``success``: the strict row confirmed on this step without a failure (the ladder's step_final); ``time_out``,
    ``out_of_bounds``: the termination terms; ``done`` their union with ``success``; ``hand_table_overload`` /
    ``hand_object_overload``: an overload event of that partner seen in the episode so far (recorded, not a termination
    - evaluation protocol v2, machine.OverloadRecord);
    ``h`` / ``band`` the confirmed rows and the current row after the event; ``confirmed`` the rows confirmed at this
    boundary; ``put_back``; ``certified`` C (latched until a put-back); ``height_target`` T [m]; ``target_stored``;
    ``window_ok`` / ``strict_ok`` the lift windows' verdicts; ``success_hold_steps`` the C0 clock [ticks];
    ``out_of_bounds_cause`` the out-of-bounds cause index (CAUSES) where it ended, -1 elsewhere."""

    success: torch.Tensor
    time_out: torch.Tensor
    hand_table_overload: torch.Tensor
    hand_object_overload: torch.Tensor
    out_of_bounds: torch.Tensor
    done: torch.Tensor
    h: torch.Tensor
    band: torch.Tensor
    confirmed: torch.Tensor
    put_back: torch.Tensor
    certified: torch.Tensor
    height_target: torch.Tensor
    target_stored: torch.Tensor
    window_ok: torch.Tensor
    strict_ok: torch.Tensor
    success_hold_steps: torch.Tensor
    out_of_bounds_cause: torch.Tensor = field(default=None)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class _OutOfBounds:
    """The out-of-bounds term's per-lane state (stages/adjustontable/out_of_bounds.ObjectOutOfBounds; its torch reference
    out_of_bounds_reference, called with the term's arguments)."""

    def __init__(self, num_envs: int, device, step_dt: float) -> None:
        self.window = max(1, int(round(HAND_CONTACT_WINDOW_S / float(step_dt))))
        self.since = torch.full((num_envs,), self.window, dtype=torch.int32, device=device)
        self.ended = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.counts = torch.zeros(len(CAUSES), dtype=torch.float64, device=device)

    def reset(self, ids) -> None:
        self.since[ids] = self.window

    def __call__(self, tracker, origins) -> tuple[torch.Tensor, torch.Tensor]:
        data = tracker._asset.data
        above = tracker.ladder.interval_above
        out_of_bounds_reference(data.root_link_pose_w.torch, data.root_link_vel_w.torch, origins, above,
                                tracker.safety.step_object_force_max_n, POSSESSION_FINGER_FORCE_N, self.window,
                                MINIMUM_CENTER_Z_M, OUT_OF_BOUNDS_X_M[0], OUT_OF_BOUNDS_X_M[1], OUT_OF_BOUNDS_Y_M[0],
                                OUT_OF_BOUNDS_Y_M[1], ANOMALY_SPEED_M_S, self.since, self.ended, self.counts)
        # The ending lanes' cause (the reference counts causes; one more pass for the per-lane label).
        position = data.root_link_pose_w.torch[:, :3] - origins
        below = (position[:, 2] < MINIMUM_CENTER_Z_M) | ~above
        contact = tracker.safety.step_object_force_max_n > POSSESSION_FINGER_FORCE_N
        cause = torch.where(below, torch.where(self.since < self.window, CAUSES.index("dropped_from_hand"),
                                               CAUSES.index("fell_from_table")),
                            torch.where(contact, CAUSES.index("outside_held"), CAUSES.index("outside_free")))
        return self.ended.clone(), torch.where(self.ended, cause, -1)


class Judge:
    """The endpoint and native machines over ``num_lanes`` lanes (module docstring).

    ``env_cfg``: the checkpoint's AdjustOnTable environment configuration (evalbench.policy.contract.environment_cfg:
    its task state, reset parameters, sensors, step lengths); ``layout``: the robot layout (shim.RobotLayout);
    ``kinds``: the machines to run (both by default; the endpoint first); ``native_arm``: the shaping arm of the native
    machine (the evaluated method's, methods/api.Method.native_arm; the endpoint machine's is ENDPOINT_JUDGE_ARM)."""

    def __init__(self, env_cfg, layout: RobotLayout, num_lanes: int, device="cpu",
                 kinds: tuple[str, ...] = MACHINE_KINDS, fused_tick: bool = False,
                 native_arm: str = DEFAULT_NATIVE_JUDGE_ARM) -> None:
        """``fused_tick``: on CUDA the repository's fused physics-tick kernels (the path training runs; bit-exact with the
        torch steps, gates/judge_compare.py --fused), else the torch steps."""
        if not kinds or any(kind not in MACHINE_KINDS for kind in kinds):
            raise ValueError(f"Judge machines are among {MACHINE_KINDS}, got {kinds}.")
        self.device = torch.device(device)
        self.native_arm = str(native_arm)
        params = env_cfg.events.reset_scene.params
        self.target_set = load_target_set(params["target_set_path"])
        selection = self.target_set.select(params["selected_target_ids"])
        self._targets = {target.target_id: target for target in selection}
        specs = tuple(env_cfg.actions.task_state.object_catalog or ())
        self._object_keys = tuple(spec.object_key for spec in specs)
        catalog = ObjectCatalog(specs, torch.zeros(num_lanes, dtype=torch.long), device=self.device)
        self.world = JudgeWorld(env_cfg, layout, num_lanes, self.device, catalog)
        env = self.world.env
        env.judge_hand_view, env.judge_arm_force = self.world.hand_view, self.world.arm_force
        self.env = env
        self.catalog = catalog
        self.kinds = tuple(kinds)
        self.machines = {kind: build_machine(kind, env_cfg.actions.task_state, env, self.native_arm)
                         for kind in self.kinds}
        for tracker in self.machines.values():
            tracker._fused_tick_kernels = bool(fused_tick) and self.device.type == "cuda"
        self._oob = {kind: _OutOfBounds(num_lanes, self.device, env.step_dt) for kind in self.kinds}
        self._empty = torch.empty(num_lanes, 0, device=self.device)
        # The overload termination terms: never set (evaluation protocol v2: recorded, not terminal; machine.py).
        self._no_overload = torch.zeros(num_lanes, dtype=torch.bool, device=self.device)
        self.num_lanes = int(num_lanes)
        # The episode results of every machine (result.py), fed at every sampled tick and boundary.
        self.scorers = {kind: EpisodeScorer(tracker, num_lanes, env.physics_dt, self.device)
                        for kind, tracker in self.machines.items()}
        self.last = None
        # Callbacks (kind, tracker) after every sampled tick, before a boundary's event (the gates read the per-tick
        # internals there).
        self.tick_observers = []

    # -- episodes ------------------------------------------------------------------------------------------------------
    def _assign_objects(self, lanes: torch.Tensor, objects: torch.Tensor) -> None:
        """The lanes' objects in the catalog (its per-environment index and the hull tables' cache, in place: every
        task state holds this catalog)."""
        catalog = self.catalog
        catalog.env_object_index[lanes] = objects
        catalog.global_env_object_index[lanes] = torch.tensor(catalog.global_slots, dtype=torch.long,
                                                              device=self.device)[objects]
        catalog._hull_tables_cache = None
        catalog.active_slots = tuple(int(k) for k in catalog.env_object_index.unique(sorted=True).tolist())

    def reset(self, lanes, episodes: list[JudgeEpisode], start: TickState) -> None:
        """Start the episodes ``episodes`` on ``lanes`` from the start state ``start`` (rows for those lanes: the
        written placement, before any physics tick): IsaacLab's reset event (the object's reset and rest pose, the
        episode goal, the grasp height, the ladder start with H), the task-state reset, then the observation pass's
        target-cache refresh."""
        ids = torch.as_tensor(lanes, dtype=torch.long, device=self.device)
        if len(episodes) != len(ids):
            raise ValueError("One episode per reset lane.")
        targets = [self._targets[int(e.target_id)] for e in episodes]
        objects = torch.tensor([self._object_keys.index(t.object_key) for t in targets], device=self.device)
        self._assign_objects(ids, objects)
        self.world.write_state(start, ids)
        f = lambda values: torch.tensor(values, dtype=torch.float32, device=self.device)  # noqa: E731
        hand_q = f([t.hand_q_rad for t in targets])
        palm_p = f([t.palm_position_object_m for t in targets])
        palm_q = f([t.palm_quaternion_object_xyzw for t in targets])
        rest_q = f([t.rest_quaternion_xyzw for t in targets])
        rest_q = rest_q / torch.linalg.vector_norm(rest_q, dim=-1, keepdim=True)
        rest_h = f([t.rest_height_m for t in targets])
        goal = torch.tensor([t.target_id for t in targets], dtype=torch.long, device=self.device)
        near = torch.tensor([e.near_start for e in episodes], dtype=torch.bool, device=self.device)
        source = torch.where(near, START_SOURCE_NATIVE_NEAR, START_SOURCE_NATIVE_HOVER)
        self.env.reset_term.start_kind[ids] = torch.where(near, KIND_SELF_STABLE, KIND_HOVER)
        self.env.episode_length_buf[ids] = 0
        settled = start.object_pose[:, :3].to(self.device)
        for kind, tracker in self.machines.items():
            tracker.set_object_reset_pose(ids, settled)
            tracker.set_object_rest_pose(ids, up_axis_object(rest_q), rest_h)
            tracker.set_episode_goal(ids, hand_q=hand_q, final_hand_q=hand_q, palm_position_object_m=palm_p,
                                     palm_quaternion_object_xyzw=palm_q, goal_index=goal)
            tracker.lift.grasp_height[ids] = f([e.grasp_height_m for e in episodes])
            tracker.start_ladder(ids, source)
            tracker.set_lift_height(ids, f([e.height_m for e in episodes]))
            tracker.reset(ids)
            self._oob[kind].reset(ids)
            self.scorers[kind].reset(ids)
        for tracker in self.machines.values():
            tracker.refresh_target_cache()

    # -- the step --------------------------------------------------------------------------------------------------------
    def begin_step(self) -> None:
        """A control step starts (the action manager's process_action: the task state's step start), then the first
        tick's pre-step poses (the palmar walk classifies the tick's contacts in them)."""
        for tracker in self.machines.values():
            tracker.process_actions(self._empty)
            tracker._get_palmar_contact_tracker().capture_poses()

    def tick(self, state: TickState, boundary: bool) -> None:
        """One physics tick's state (after its step). The boundary tick is sampled by end_step (the control boundary's
        endpoint sample: C and P are decided there)."""
        if state.contacts is None:
            raise ValueError("A judged tick needs its contacts.")
        self.world.write_state(state)
        self.world.write_contacts(state.contacts)
        self.env._sim_step_counter += 1
        if boundary:
            return
        step = int(self.env._sim_step_counter)
        for kind, tracker in self.machines.items():
            tracker._sample_if_new(step)
            tracker._get_palmar_contact_tracker().capture_poses()
            self.scorers[kind].tick()
            for observer in self.tick_observers:
                observer(kind, tracker)

    def end_step(self) -> dict[str, StepDecisions]:
        """The control boundary: the counters, every machine's boundary sample, its termination terms in the stage's order
        (time-out, the overloads - never set: recorded, not terminal -, out of bounds) and its ladder event (the success
        term)."""
        env = self.env
        env.episode_length_buf += 1
        env.common_step_counter += 1
        time_out = env.episode_length_buf >= env.max_episode_length
        out = {}
        for kind, tracker in self.machines.items():
            tracker.sync_latest()
            self.scorers[kind].tick()
            for observer in self.tick_observers:
                observer(kind, tracker)
            manager = env.termination_manager
            oob, cause = self._oob[kind](tracker, env.scene.env_origins)
            for name, value in (("time_out", time_out), ("hand_table_overload", self._no_overload),
                                ("hand_object_overload", self._no_overload), ("object_out_of_bounds", oob)):
                manager.set(name, value)
            success = tracker.ladder_step().clone()
            ladder, lift = tracker.ladder, tracker.lift
            out[kind] = StepDecisions(
                success=success, time_out=time_out.clone(), hand_table_overload=tracker.overloads.seen("table"),
                hand_object_overload=tracker.overloads.seen("object"), out_of_bounds=oob, done=success | time_out | oob,
                h=ladder.h.clone(), band=ladder.band.clone(), confirmed=ladder.step_delta_paid.clone(),
                put_back=ladder.step_put_back.clone(), certified=lift.certified.clone(),
                height_target=lift.height_target.clone(), target_stored=lift.target_stored.clone(),
                window_ok=lift.window_ok.clone(), strict_ok=lift.strict_ok.clone(),
                success_hold_steps=tracker.lifecycle.success_hold_steps_count.clone(), out_of_bounds_cause=cause)
            self.scorers[kind].boundary(out[kind])
        # The observation pass (after the resets, which the runner calls next) refreshes the target cache; the
        # trackers read nothing from it that a tick does not overwrite, so it is done here for the lanes going on.
        for tracker in self.machines.values():
            tracker.refresh_target_cache()
        self.last = out
        return out

    def results(self, lanes, kind: str = "endpoint") -> list:
        """The JudgeResults of the episodes on ``lanes`` that ended at the latest boundary, scored on machine ``kind``
        (the endpoint machine: the formal success; both machines' successes are reported)."""
        decisions = self.last
        out = []
        for lane in torch.as_tensor(lanes).tolist():
            endpoint = bool(decisions["endpoint"].success[lane]) if "endpoint" in decisions else None
            native = bool(decisions["native"].success[lane]) if "native" in decisions else False
            result = self.scorers[kind].result(lane, decisions[kind], endpoint, native)
            for machine, scorer in self.scorers.items():
                setattr(result, f"success_time_{machine}_s", float(scorer.first["final"][lane]))
            if "native" in self.machines:
                ladder = self.machines["native"].ladder
                result.native_rows = {"arm": self.native_arm, "h": int(ladder.h[lane]),
                                      "h_max": int(ladder.h_max[lane]), "h0": int(ladder.h0[lane]),
                                      "labels": ladder.layout.labels(), "reach_step": ladder.reach_step[lane].tolist()}
            out.append(result)
        return out

    # -- readers ---------------------------------------------------------------------------------------------------------
    def machine(self, kind: str):
        return self.machines[kind]

    def lift_target(self, kind: str = "native") -> torch.Tensor:
        """(N,) the machine's current T [m] (the native machine's is the training's lift command target)."""
        return self.machines[kind].lift.height_target


__all__ = ["Judge", "JudgeEpisode", "StepDecisions"]
