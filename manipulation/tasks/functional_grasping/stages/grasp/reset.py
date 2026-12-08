"""Random open-hand Grasp reset and course/continuation bindings."""

from __future__ import annotations
from ...core.targets.defaults import DEFAULT_TARGET_SET
from pathlib import Path
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.scene.friction import friction_event
from manipulation.tasks.functional_grasping.core.scene.object_density import object_density_event
from isaaclab.utils.math import quat_mul
from manipulation.tasks.functional_grasping.core.mdp.reset import (
    ResetScene,
    ResetStart,
    OBJECT_YAW_RANGE_RAD,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from manipulation.tasks.functional_grasping.core.targets.target_set import (
    load as load_target_set,
    normalize_labels,
)
from manipulation.tasks.functional_grasping.core.constants import (
    OBJECT_XY_OFFSET_M,
    HAND_XY_OFFSET_M,
    HAND_HEIGHT_RANGE_M,
    HAND_TILT_LIMIT_RAD,
)
from .course.course import TICKS_PER_LEVEL

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class GraspReset(ResetScene):
    def _init_stage(
        self, cfg: EventTerm, env: ManagerBasedEnv, targets, dtype: torch.dtype
    ) -> None:
        if self._failure_weighted_target_sampling:
            raise ValueError(
                "failure_weighted_target_sampling is a Contact option; Grasp always samples adaptively."
            )
        self.course_cohort = None
        self.continuation_pool = None
        self.fixed_course_levels = None
        self.fixed_course_hand_baselines = None

    def _samples_adaptively(self) -> bool:
        return self._update_statistics

    def _curriculum_sampling_inputs(self) -> dict:
        curriculum = self.course_cohort
        if curriculum is None:
            return {}
        controller = curriculum.controller
        tensor = self._target_sampler.success_ema.new_tensor
        final = controller.final_tick / TICKS_PER_LEVEL
        return {
            "curriculum_levels": tensor(
                [
                    level / final
                    for level in controller.target_levels(self._selected_target_ids)
                ]
            ),
            "curriculum_success_rates": tensor(
                controller.target_success_rates(self._selected_target_ids)
            ),
            "curriculum_mastered": torch.tensor(
                controller.target_mastered(self._selected_target_ids),
                dtype=torch.bool,
                device=self._device,
            ),
        }

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        object_yaw_range_rad: tuple[float, float],
        target_set_path: str,
        selected_target_ids: tuple[int, ...],
        update_statistics: bool = True,
        object_xy_offset_m: float = 0.0,
        hand_xy_offset_m: float = 0.0,
        hand_height_range_m: tuple[float, float] = (0.0, 0.0),
        hand_tilt_limit_rad: float = 0.0,
        failure_weighted_target_sampling: bool = False,
    ) -> None:
        requested = (
            update_statistics,
            failure_weighted_target_sampling,
            Path(target_set_path).expanduser().resolve(),
            normalize_labels(selected_target_ids),
            self._validate_ranges(
                dict(
                    object_xy_offset_m=object_xy_offset_m,
                    hand_xy_offset_m=hand_xy_offset_m,
                    hand_height_range_m=hand_height_range_m,
                    hand_tilt_limit_rad=hand_tilt_limit_rad,
                )
            ),
        )
        self._check_unchanged(
            requested,
            (
                self._update_statistics,
                self._failure_weighted_target_sampling,
                self._target_set_path,
                self._selected_target_ids,
                self._random_start,
            ),
        )
        self._apply_reset(env, env_ids, object_yaw_range_rad)

    def _outcome_candidates(self, env_ids: torch.Tensor) -> torch.Tensor:
        replay = self.continuation_pool
        return (
            env_ids if replay is None else env_ids[replay.curriculum_eligible[env_ids]]
        )

    def _sample_start(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        object_root_pose: torch.Tensor,
        object_yaw_range_rad: tuple[float, float],
    ) -> ResetStart:
        slots = self._sample_target_slots(len(env_ids), env_ids)
        offset = self._random_start["object_xy_offset_m"]
        object_root_pose[:, :2] += torch.empty(
            len(env_ids), 2, device=env.device, dtype=object_root_pose.dtype
        ).uniform_(-offset, offset)
        yaw = torch.empty(
            len(env_ids), device=env.device, dtype=object_root_pose.dtype
        ).uniform_(*object_yaw_range_rad)
        settled_position = object_root_pose[:, :3].clone()
        object_top_w = None
        if self._object_catalog is None:
            object_root_pose[:, 3:5] = 0.0
            object_root_pose[:, 5] = torch.sin(0.5 * yaw)
            object_root_pose[:, 6] = torch.cos(0.5 * yaw)
        else:
            catalog = self._object_catalog
            objects = catalog.env_object_index[env_ids]
            table_w = env.scene.env_origins[env_ids, 2] + self._table_surface_height_m
            clearance = catalog.spawn_clearance_m[objects].to(yaw.dtype)
            yaw_quaternion = torch.zeros_like(object_root_pose[:, 3:7])
            yaw_quaternion[:, 2] = torch.sin(0.5 * yaw)
            yaw_quaternion[:, 3] = torch.cos(0.5 * yaw)
            object_root_pose[:, 3:7] = quat_mul(
                yaw_quaternion, self._target_rest_quaternion_xyzw[slots].to(yaw.dtype)
            )
            settled_position[:, 2] = table_w + self._target_rest_height_m[slots].to(
                yaw.dtype
            )
            object_root_pose[:, 2] = settled_position[:, 2] + clearance
            object_top_w = (
                settled_position[:, 2]
                + catalog.hull_z_range_of(objects, object_root_pose[:, 3:7])[1]
            )
        return ResetStart(slots, yaw, settled_position, object_top_w)

    def _hand_start(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        default_joint_position: torch.Tensor,
        object_root_pose: torch.Tensor,
        start: ResetStart,
    ) -> torch.Tensor:
        return self._hover_start(
            env,
            env_ids,
            default_joint_position,
            object_root_pose,
            start.settled_position,
            start.object_top_w,
            start.slots,
        )

    def _after_write(
        self, env: ManagerBasedEnv, env_ids: torch.Tensor, start: ResetStart
    ) -> None:
        slots = start.slots
        targets = self._target_ids[slots]
        cohort = self.course_cohort
        if cohort is not None:
            replay = self.continuation_pool
            if replay is not None:
                replay.plan_reset(env_ids, targets)
            cohort.record_episode_starts(env, env_ids, targets)
            return
        levels = self.fixed_course_levels
        if levels is None or not env_ids.numel():
            return
        lookup = torch.tensor(
            [levels[target] for target in self._selected_target_ids],
            dtype=torch.float32,
            device=self._device,
        )
        tracker = get_task_state(env)
        baselines = self.fixed_course_hand_baselines
        if baselines is not None:
            references = [baselines[target] for target in self._selected_target_ids]
            values = torch.tensor(
                [
                    reference if reference is not None else [0.0] * 23
                    for reference in references
                ],
                dtype=torch.float32,
                device=self._device,
            )
            ready = torch.tensor(
                [reference is not None for reference in references], device=self._device
            )
            tracker.set_hand_course_reference(
                env_ids, values[slots, 0], values[slots, 1:], ready[slots]
            )
        tracker.set_course(env_ids, lookup[slots])


@configclass
class GraspEventsCfg:
    reset_scene = EventTerm(
        func=GraspReset,
        mode="reset",
        params={
            "object_yaw_range_rad": OBJECT_YAW_RANGE_RAD,
            "target_set_path": str(load_target_set(DEFAULT_TARGET_SET).path),
            "selected_target_ids": load_target_set(DEFAULT_TARGET_SET).target_ids,
            "update_statistics": True,
            "object_xy_offset_m": OBJECT_XY_OFFSET_M,
            "hand_xy_offset_m": HAND_XY_OFFSET_M,
            "hand_height_range_m": HAND_HEIGHT_RANGE_M,
            "hand_tilt_limit_rad": HAND_TILT_LIMIT_RAD,
            "failure_weighted_target_sampling": False,
        },
    )
    # Domain randomization at startup (user 11-19: on in every run): one object mass per environment, log-uniform in its
    # object's range (core/scene/object_density.py, user 11-20); hand pad / shell, object and table friction levels per
    # environment (core/scene/friction.py).
    object_density = object_density_event()
    friction = friction_event()
