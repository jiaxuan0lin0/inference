"""Grasp runner, exact course continuation and explicit resume amendments."""

from __future__ import annotations
import copy
import re
from collections.abc import Mapping
from dataclasses import asdict
import torch
from manipulation.tasks.functional_grasping.core.rl.runner import StageRunner
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from . import contract
from .course.course import COURSE_SNAPSHOT_VERSION, ToleranceCourse
from .course.term import ToleranceCourseTerm, DEFAULT_TRAINING_EMA_ALPHA
from .course.course_sync import CourseSyncPart
from .continuation_pool.runtime import ContinuationPool
from .potential import validated_endpoint_margin_rate


def load_course_snapshot(target_ids, snapshot):
    version = snapshot.get("version") if isinstance(snapshot, dict) else None
    if version != COURSE_SNAPSHOT_VERSION:
        raise ValueError(f"Unsupported course snapshot: version {version!r}, this course reads version "
                         f"{COURSE_SNAPSHOT_VERSION}")
    configuration = snapshot.get("configuration")
    alpha = configuration.get("ema_alpha") if isinstance(configuration, dict) else None
    if type(alpha) not in (int, float) or alpha not in (0.30, 0.50):
        raise ValueError(
            "Unsupported saved course configuration ema_alpha; expected0.30 or0.50"
        )
    try:
        margin = validated_endpoint_margin_rate(
            configuration.get("endpoint_margin_rate")
        )
    except ValueError as error:
        raise ValueError("Unsupported saved endpoint-margin promotion rate") from error
    controller = ToleranceCourse(
        target_ids,
        ema_alpha=alpha,
        endpoint_margin_rate=margin,
        stage_progress_enabled="course_pose_progress" in snapshot,
    )
    controller.load_state_dict(snapshot)
    return controller


def reset_promotion_evidence(controller):
    """The ``reset_promotion_evidence`` amendment: every target's promotion EMAs and current-epoch windows restart, a
    hand calibration that has not been fitted restarts its collection, the pending batches are dropped."""
    for state in controller._targets.values():
        state.success_ema = state.margin_ema = None
        state.epoch_windows = 0
        if not state.hand_validated:
            state.hand_phase = "waiting"
            state.hand_samples.clear()
    controller.reset_cohort()
    controller.completed_batches.clear()
    controller.load_state_dict(controller.state_dict())


def _level(value):
    if type(value) is int:
        level = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        level = int(value)
    else:
        raise ValueError("course.level must be an integer from1 to10")
    if not 1 <= level <= 10:
        raise ValueError("course.level must be an integer from1 to10")
    return level


def _target_levels(value):
    if isinstance(value, str):
        pairs = []
        for part in value.split(","):
            target, separator, level = part.partition(":")
            if not separator or not target.isdecimal():
                raise ValueError("course.target_levels must be ID:LEVEL pairs")
            pairs.append((int(target), _level(level)))
    elif isinstance(value, Mapping):
        pairs = list(value.items())
    else:
        raise ValueError("course.target_levels must map selected target IDs to levels")
    result = {}
    for target, level in pairs:
        if type(target) is not int or target < 1 or target in result:
            raise ValueError("course.target_levels needs unique positive target IDs")
        result[target] = _level(level)
    if not result:
        raise ValueError("course.target_levels cannot be empty")
    return result


def _alpha(value):
    if isinstance(value, bool):
        raise ValueError("course.ema_alpha must be0.30 or0.50")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("course.ema_alpha must be0.30 or0.50") from error
    if parsed not in (0.30, 0.50):
        raise ValueError("course.ema_alpha must be0.30 or0.50")
    return parsed


def _reset_evidence(value):
    if value is True or value == "true":
        return True
    raise ValueError("reset_promotion_evidence must be true")


def _levels(controller):
    return {
        str(target): 1.0 + tick / 1024
        for target, tick in zip(controller.target_ids, controller.target_ticks())
    }


def _evidence_summary(controller):
    return {
        "pending_members": len(controller.members),
        "pending_batches": sum(len(x) for x in controller.batches.values()),
        "completed_batches": len(controller.completed_batches),
        "targets": {
            str(t): {
                "success_ema": s.success_ema,
                "margin_ema": s.margin_ema,
                "epoch_windows": s.epoch_windows,
                "hand_phase": s.hand_phase,
                "hand_samples": len(s.hand_samples),
                "hand_validated": s.hand_validated,
            }
            for t, s in controller._targets.items()
        },
    }


class GraspRunner(StageRunner):
    STAGE_ID = "grasp"
    TASK_LOGGER = True
    STATE_SECTIONS = ("course", "continuation_pool")
    RESUME_AMENDMENTS = {
        "course.level": _level,
        "course.target_levels": _target_levels,
        "course.ema_alpha": _alpha,
        "reset_promotion_evidence": _reset_evidence,
    }

    def _parse_amendments(self, amendments):
        parsed = super()._parse_amendments(amendments)
        if "course.level" in parsed and "course.target_levels" in parsed:
            raise ValueError(
                "Global and per-target course amendments cannot be combined"
            )
        return parsed

    def validate_train_cfg(self, train_cfg):
        contract.validate_grasp_training_configuration(train_cfg, self._task_env)
        overrides = self._amendments.get("course.target_levels", {})
        selected = self._task_env.cfg.events.reset_scene.params["selected_target_ids"]
        if set(overrides) - set(selected):
            raise ValueError("Course amendment contains an unselected target")

    def before_algorithm(self, train_cfg):
        manager_cfg = self._task_env.curriculum_manager.cfg
        term_cfg = (
            manager_cfg["course"]
            if isinstance(manager_cfg, dict)
            else manager_cfg.course
        )
        self._course_term = term_cfg.func
        if not isinstance(self._course_term, ToleranceCourseTerm):
            raise TypeError("Expected an initialized tolerance course")
        self._course_term.controller.ema_alpha = float(DEFAULT_TRAINING_EMA_ALPHA)

    def stage_state(self):
        return self._course_term.state_dict()

    def configure_logger(self):
        if not self.is_distributed:
            self.alg.before_update_callback = self._course_term.prepare_training_update
        self.logger.curriculum_metrics_provider = self._course_term.controller.metrics
        self.logger.compact_grasp_metrics = True
        from . import metrics

        self.logger.console = metrics.log_console

    def build_stage_runtime(self, train_cfg):
        self._continuation_pool = ContinuationPool(
            self._task_env,
            self.alg,
            self._course_term,
            self._reset_sampler,
            train_cfg.get("continuation_pool", {}),
        )
        self.alg.rollout_observers = (self._continuation_pool,)
        self.alg.rollout_lane_kind = lambda: self._continuation_pool.kind
        self._initial_pool_state = copy.deepcopy(self._continuation_pool.state_dict())

    def distributed_parts(self):
        return (CourseSyncPart(self._course_term),)

    def print_lanes(self):
        print(
            f"[COURSE] {self.alg.storage.num_envs} of {self._task_env.num_envs} environments per GPU are PPO training "
            "lanes; promotion batches and the stage-8 hand calibration read their stochastic original-start episodes."
        )

    @classmethod
    def build_stage_contract(cls, runner):
        return contract.build_stage_contract(runner)

    @classmethod
    def build_model_input_contract(cls, runner):
        return contract.build_model_input_contract(runner)

    def training_contract(self):
        return contract.build_training_contract(self)

    def validate_before_save(self):
        contract.validate_grasp_success_hold_configuration(
            self._task_env.cfg.actions.task_state
        )

    def state_dict(self):
        state = super().state_dict()
        state.update(
            course=self._course_term.state_dict(),
            continuation_pool=self._continuation_pool.state_dict(),
        )
        return state

    def _prepare_course_state(self, state, amendments):
        controller = load_course_snapshot(self._target_ids, state["course"])
        if (
            controller.endpoint_margin_rate
            != self._course_term.controller.endpoint_margin_rate
            or not controller.stage_progress_enabled
        ):
            raise ValueError(
                "Saved course configuration differs from the fixed Grasp rule"
            )
        details = {}
        if "course.ema_alpha" in amendments:
            previous = controller.ema_alpha
            controller.ema_alpha = amendments["course.ema_alpha"]
            details["course.ema_alpha"] = {"from": previous, "to": controller.ema_alpha}
        if amendments.get("reset_promotion_evidence", False):
            before = _evidence_summary(controller)
            reset_promotion_evidence(controller)
            details["reset_promotion_evidence"] = {"from": before, "to": _evidence_summary(controller)}
        if "course.level" in amendments:
            before = _levels(controller)
            requested = amendments["course.level"]
            controller = ToleranceCourse(
                self._target_ids,
                initial_level=(requested - 1) / 9,
                ema_alpha=controller.ema_alpha,
                endpoint_margin_rate=controller.endpoint_margin_rate,
                stage_progress_enabled=controller.stage_progress_enabled,
            )
            details["course.level"] = {
                "from": before,
                "to": {"requested": requested, "actual": _levels(controller)},
            }
        overrides = amendments.get("course.target_levels", {})
        if set(overrides) - set(self._target_ids):
            raise ValueError("Course amendment contains an unselected target")
        if overrides:
            before = {
                str(t): 1.0 + controller.target_ticks([t])[0] / 1024 for t in overrides
            }
            for target, requested in sorted(overrides.items()):
                controller.restart_target(target, level=(requested - 1) / 9)
            details["course.target_levels"] = {
                "from": before,
                "to": {
                    str(t): {
                        "requested": overrides[t],
                        "actual": 1.0 + controller.target_ticks([t])[0] / 1024,
                    }
                    for t in overrides
                },
            }
        return controller.state_dict(), details

    def validate_state(self, state, amendments):
        super().validate_state(state, amendments)
        self._prepare_course_state(state, amendments)
        saved = state["continuation_pool"]
        pool = self._continuation_pool
        if (
            not isinstance(saved, dict)
            or saved.get("version") != pool.VERSION
            or tuple(saved.get("target_ids", ())) != pool.target_ids
        ):
            raise ValueError("Incompatible continuation-pool checkpoint")
        if saved.get("config") != asdict(pool.cfg):
            raise ValueError("Continuation-pool configuration differs")
        pool.state_codec.validate_state_dict(saved["simulator"])
        trial = copy.copy(pool.pool)
        trial.load_state_dict(saved["pool"])
        count = len(trial.uid)
        shapes = {
            "states": (count, pool.state_codec.width),
            "errors": (count, 4),
            "target": (count,),
            "uid": (count,),
            "fingerprint": (count, 2),
            "recorded": (count,),
            "score": (count,),
        }
        for name, shape in shapes.items():
            if tuple(getattr(trial, name).shape) != shape:
                raise ValueError(f"Continuation-pool {name} shape differs")
        for name in ("serial", "updates"):
            if type(saved[name]) is not int or saved[name] < 0:
                raise ValueError("Invalid continuation-pool counter")
        if saved["yield_total"].shape != pool._yield_total.shape:
            raise ValueError("Continuation-pool yield shape differs")
        for key in ("last_levels", "last_epochs"):
            if set(saved[key]) != set(self._target_ids):
                raise ValueError("Continuation-pool target state differs")

    def load_state(self, state, amendments):
        course, details = self._prepare_course_state(state, amendments)
        self._reset_sampler.load_state_dict(state["target_sampler"])
        self._course_term.controller.ema_alpha = course["configuration"]["ema_alpha"]
        self._course_term.load_state_dict(course)
        self._continuation_pool.load_state_dict(
            state["continuation_pool"],
            curriculum_overridden=bool(
                "course.level" in amendments or amendments.get("course.target_levels")
            ),
        )
        self._amendment_details = details

    def fresh_state(self):
        state = super().fresh_state()
        state.update(
            course=copy.deepcopy(self._initial_stage_state),
            continuation_pool=copy.deepcopy(self._initial_pool_state),
        )
        return state

    @classmethod
    def prepare_playback_state(cls, playback, state, course_level):
        reset = playback.task_env.event_manager.get_term_cfg("reset_scene").func
        snapshot = state.get("course")
        target_ids = (
            snapshot.get("configuration", {}).get("target_ids")
            if isinstance(snapshot, dict)
            else None
        )
        if target_ids is None:
            raise ValueError("Grasp checkpoint has no course snapshot")
        controller = load_course_snapshot(target_ids, snapshot)
        if (
            controller.endpoint_margin_rate
            != playback.task_env.cfg.actions.task_state.promotion_margin_rate
            or not controller.stage_progress_enabled
        ):
            raise ValueError(
                "Saved course configuration differs from the fixed Grasp rule"
            )
        if course_level is None:
            levels = dict(
                zip(
                    controller.target_ids,
                    controller.target_levels(controller.target_ids),
                )
            )
        else:
            playback._validate_playback_level(course_level)
            levels = {target: float(course_level) for target in controller.target_ids}
        missing = set(reset._selected_target_ids) - set(levels)
        if missing:
            raise ValueError(
                f"Playback target IDs are absent from the checkpoint: {sorted(missing)}"
            )
        validated = dict(zip(controller.target_ids, controller.target_hand_validated()))
        baselines = {
            t: ref if validated[t] else None
            for t, ref in zip(controller.target_ids, controller.target_hand_baselines())
        }
        missing = [
            t
            for t in reset._selected_target_ids
            if 7 / 9 < levels[t] < 1 and baselines[t] is None
        ]
        if missing:
            raise ValueError(
                f"Intermediate hand-gated playback requires a validated saved level-8 reference: {missing}"
            )
        tracker = get_task_state(playback.task_env)
        from manipulation.tasks.functional_grasping.core.mdp.potential import (
            AbsolutePotentialCredit,
        )

        if not isinstance(tracker.lifecycle.potential_credit, AbsolutePotentialCredit):
            raise ValueError("Grasp playback requires its absolute potential credit")
        contract.validate_object_table_clearance_configuration(tracker.cfg)
        contract.validate_grasp_success_hold_configuration(tracker.cfg)
        contract.validate_grasp_observation_configuration(tracker.cfg)
        return levels, baselines

    @classmethod
    def apply_playback_state(cls, playback, prepared):
        levels, baselines = prepared
        env = playback.task_env
        reset = env.event_manager.get_term_cfg("reset_scene").func
        tracker = get_task_state(env)
        contract.validate_prelift_reward_configuration(env)
        ids = torch.arange(env.num_envs, device=env.device)
        reset.fixed_course_levels = levels
        reset.fixed_course_hand_baselines = baselines
        tracker.set_hand_course_start_level(8)
        slots = reset._episode_target_slot[ids]
        values = torch.tensor(
            [levels[t] for t in reset._selected_target_ids],
            device=env.device,
            dtype=torch.float32,
        )
        references = [baselines[t] for t in reset._selected_target_ids]
        hand = torch.tensor(
            [ref if ref is not None else [0.0] * 23 for ref in references],
            device=env.device,
            dtype=torch.float32,
        )
        valid = torch.tensor([ref is not None for ref in references], device=env.device)
        selected = slots.clamp_min(0)
        tracker.set_hand_course_reference(
            ids, hand[selected, 0], hand[selected, 1:], valid[selected]
        )
        tracker.set_course(ids, values[slots.clamp_min(0)])
        print(f"[INFO] Playback freezes per-target course levels: {levels}.")
        print(
            "[INFO] Playback target handoff: immediate final target after2 cm collision clearance /0.05 s; maintain1 cm clearance without object/table force."
        )
        print(
            "[INFO] Playback hand course entry level:8; preserving saved hand-reference interpolation."
        )
