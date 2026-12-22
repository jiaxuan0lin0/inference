"""Ordered reset template and per-target outcome sampling."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.managers import EventTermCfg
    from isaaclab.envs import ManagerBasedEnv
from dataclasses import dataclass
import math
import os
from numbers import Real
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import combine_frame_transforms
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.math import quat_conjugate
from isaaclab.utils.math import quat_mul
from manipulation.robots import FLOATING_ALL_JOINT_NAMES
from manipulation.robots import FLOATING_BASE_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.rl.episode_metrics import MetricTable, expand_tables
from manipulation.tasks.functional_grasping.core.scene.object_catalog import (
    object_catalog,
    up_axis_object,
)
from manipulation.tasks.functional_grasping.core.scene.object_cloud import (
    dex_cube_surface_points,
)
from manipulation.tasks.functional_grasping.core.targets.target_set import (
    load as load_target_set,
)
from manipulation.tasks.functional_grasping.core.targets.target_set import (
    normalize_labels,
)
from manipulation.tasks.functional_grasping.core.mdp.random_open_hand import (
    HAND_GEOMETRY_MARGIN_M,
)
from manipulation.tasks.functional_grasping.core.mdp.random_open_hand import (
    lowest_open_hand_offset,
)
from manipulation.tasks.functional_grasping.core.mdp.random_open_hand import (
    open_hand_points_palm,
)
from manipulation.tasks.functional_grasping.core.mdp.random_open_hand import (
    random_palm_down_quaternions,
)
from manipulation.tasks.functional_grasping.core.mdp.random_open_hand import (
    virtual_base_joints,
)
from manipulation.tasks.functional_grasping.core.targets.target_sampling import (
    FailureWeightedTargetSampler,
    LADDER_OUTCOME_COLUMNS,
    LADDER_START_SOURCE_NATIVE_HOVER,
    LADDER_START_SOURCE_NATIVE_NEAR,
    LadderTargetSampler,
)
from manipulation.tensor_checks import require
from manipulation.tasks.functional_grasping.core.newton.solver_health import faulted
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)

OBJECT_YAW_RANGE_RAD = (-math.pi, math.pi)
RESET_STATE_SCHEMA = "target_sampler_state"
RESET_STATE_VERSION = 1
_RANDOM_START_SCALARS = (
    "object_xy_offset_m",
    "hand_xy_offset_m",
    "hand_tilt_limit_rad",
)


@dataclass
class ResetStart:
    slots: torch.Tensor
    yaw: torch.Tensor
    settled_position: torch.Tensor
    object_top_w: torch.Tensor | None = None


class ResetScene(ManagerTermBase):
    # The robot's joints in reset order: the base joints (the floating hand's six virtual joints), then the hand's.
    ROBOT_JOINT_NAMES = FLOATING_ALL_JOINT_NAMES
    BASE_JOINT_COUNT = len(FLOATING_BASE_JOINT_NAMES)
    # How a reset draws its target within its environment's object (the object-sharding contract records it):
    # _sample_target_slots' multinomial over the object's targets.
    TARGET_DRAW = "multinomial_over_the_environments_object_targets"

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._distributed_state_enabled = int(os.environ.get("WORLD_SIZE", "1")) > 1
        self._distributed_target_outcomes: list[
            tuple[int, torch.Tensor, torch.Tensor]
        ] = []
        self._validate_yaw_range(cfg.params["object_yaw_range_rad"])
        self._random_start = self._validate_ranges(cfg.params)
        self._target_set = load_target_set(cfg.params["target_set_path"])
        self._target_set_path = self._target_set.path
        self._selected_target_ids = normalize_labels(
            cfg.params["selected_target_ids"]
        )
        self._episode_target_slot = torch.full(
            (env.num_envs,), -1, dtype=torch.long, device=env.device
        )
        self._target_outcome_ready = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self._update_statistics = cfg.params.get("update_statistics", True)
        if not isinstance(self._update_statistics, bool):
            raise ValueError("update_statistics must be a bool.")
        self._failure_weighted_target_sampling = cfg.params.get(
            "failure_weighted_target_sampling", False
        )
        if not isinstance(self._failure_weighted_target_sampling, bool):
            raise ValueError("failure_weighted_target_sampling must be a bool.")
        self._object = env.scene["object"]
        self._robot = env.scene["robot"]
        self._device = env.device
        self._all_joint_ids, all_joint_names = self._robot.find_joints(
            list(self.ROBOT_JOINT_NAMES), preserve_order=True
        )
        if tuple(all_joint_names) != tuple(self.ROBOT_JOINT_NAMES):
            raise RuntimeError(
                f"Robot joint order mismatch in the reset: {tuple(all_joint_names)}."
            )
        # The base and hand columns of a start row as device indices (a Python list index uploads at every write).
        base_count = self.BASE_JOINT_COUNT
        self._fixed_base_joint_columns = torch.tensor(self._all_joint_ids[:base_count], dtype=torch.long, device=self._device)
        self._fixed_hand_joint_columns = torch.tensor(self._all_joint_ids[base_count:], dtype=torch.long, device=self._device)
        dtype = self._robot.data.default_joint_pos.torch.dtype
        targets = self._target_set.select(self._selected_target_ids)
        self._target_ids = torch.tensor(
            [target.target_id for target in targets],
            dtype=torch.long,
            device=env.device,
        )
        self._final_hand_q = torch.tensor(
            [target.hand_q_rad for target in targets], dtype=dtype, device=env.device
        )
        self._final_palm_position_object = torch.tensor(
            [target.palm_position_object_m for target in targets],
            dtype=dtype,
            device=env.device,
        )
        self._final_palm_quaternion_object = torch.tensor(
            [target.palm_quaternion_object_xyzw for target in targets],
            dtype=dtype,
            device=env.device,
        )
        self._table_surface_height_m = float(
            env.cfg.actions.task_state.table_surface_height_m
        )
        self.object_yaw_rad = torch.zeros(env.num_envs, dtype=dtype, device=env.device)
        self._object_catalog = object_catalog(env)
        self._target_slot_object = self._object_slot_mask = None
        self._target_rest_quaternion_xyzw = self._target_rest_height_m = self._target_top_height_m = None
        self._target_rest_up_axis = self._target_slot_object_cpu = None
        if self._object_catalog is not None:
            keys = self._object_catalog.keys
            unknown = sorted({target.object_key for target in targets} - set(keys))
            if unknown:
                raise ValueError(
                    f"Selected targets use objects {unknown} that the scene does not spawn."
                )
            self._target_slot_object_cpu = torch.tensor(
                [keys.index(target.object_key) for target in targets], dtype=torch.long
            )
            self._target_slot_object = self._target_slot_object_cpu.to(env.device)
            # Every spawned object needs a target (counted on the host table; the dense (objects, targets) mask of
            # _sample_target_slots' multinomial is built on its first use only - the FR3 resets search per-object
            # cumulative tables instead and never hold it).
            if not bool((torch.bincount(self._target_slot_object_cpu, minlength=self._object_catalog.count) > 0).all()):
                raise ValueError(
                    "Every spawned object needs at least one selected target."
                )
            # Each selected target's rest pose (TargetSet schema 4, a target's own): its object's unit orientation
            # (T, 4) xyzw and the heights of its origin and its top above the table top (T,) [m].
            rows = list(targets.slots)
            arrays = self._target_set.arrays
            rest = torch.tensor(arrays["rest_quaternion_xyzw"][rows], dtype=dtype, device=env.device)
            self._target_rest_quaternion_xyzw = rest / torch.linalg.vector_norm(rest, dim=-1, keepdim=True)
            self._target_rest_height_m = torch.tensor(arrays["rest_height_m"][rows], dtype=dtype, device=env.device)
            self._target_top_height_m = torch.tensor(arrays["top_height_m"][rows], dtype=dtype, device=env.device)
            self._target_rest_up_axis = up_axis_object(self._target_rest_quaternion_xyzw)
        self._target_sampler = self._new_target_sampler(env)
        self._open_hand_points = torch.tensor(
            open_hand_points_palm(), dtype=dtype, device=env.device
        )
        self._init_stage(cfg, env, targets, dtype)
        self._validate_start_clearance()

    def _init_stage(
        self, cfg: EventTermCfg, env: ManagerBasedEnv, targets, dtype: torch.dtype
    ) -> None:
        raise NotImplementedError

    def _new_target_sampler(self, env: ManagerBasedEnv):
        """The target sampler (after the object catalog is known): the success-EMA / curriculum sampler."""
        return FailureWeightedTargetSampler(self._selected_target_ids, env.device)

    @staticmethod
    def _validate_ranges(params: dict) -> dict:

        def finite(value):
            return (
                not isinstance(value, bool)
                and isinstance(value, Real)
                and math.isfinite(value)
            )

        ranges = {}
        for name in _RANDOM_START_SCALARS:
            value = params.get(name, 0.0)
            if not finite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number.")
            ranges[name] = float(value)
        height = params.get("hand_height_range_m", (0.0, 0.0))
        if (
            not isinstance(height, (tuple, list))
            or len(height) != 2
            or (not all(map(finite, height)))
            or (not 0.0 <= height[0] <= height[1])
        ):
            raise ValueError(
                f"hand_height_range_m must be (minimum, maximum) with 0 <= minimum <= maximum, got {height!r}."
            )
        ranges["hand_height_range_m"] = (float(height[0]), float(height[1]))
        clearance = params.get("hand_object_clearance_m")
        if clearance is not None and (not finite(clearance) or clearance <= 0.0):
            raise ValueError(
                "hand_object_clearance_m must be None or a finite positive number."
            )
        if clearance is not None and ranges["hand_height_range_m"] != (0.0, 0.0):
            raise ValueError(
                "A hand start above the object takes its height from hand_object_clearance_m: set hand_height_range_m to (0, 0)."
            )
        ranges["hand_object_clearance_m"] = (
            None if clearance is None else float(clearance)
        )
        return ranges

    def _validate_start_clearance(self) -> None:
        if self._random_start["hand_object_clearance_m"] is not None:
            return
        points = torch.tensor(open_hand_points_palm(), dtype=torch.float64)
        reach = (
            float(torch.linalg.vector_norm(points, dim=-1).max())
            + HAND_GEOMETRY_MARGIN_M
        )
        if self._object_catalog is None:
            top = (
                float(self._object.data.default_root_pose.torch[:, 2].max())
                + float(dex_cube_surface_points()[:, 2].max())
                - self._table_surface_height_m
            )
        else:
            top = float(
                (
                    self._target_top_height_m
                    + self._object_catalog.spawn_clearance_m[self._target_slot_object]
                ).max()
            )
        lowest = self._random_start["hand_height_range_m"][0] - reach
        if lowest <= top:
            raise ValueError(
                f"The open hand at the lowest start height reaches {lowest:.3f} m above the table, not above the object top at {top:.3f} m: raise hand_height_range_m."
            )

    @staticmethod
    def _validate_yaw_range(object_yaw_range_rad: tuple[float, float]) -> None:
        if (
            not isinstance(object_yaw_range_rad, (tuple, list))
            or len(object_yaw_range_rad) != 2
        ):
            raise ValueError(
                "object_yaw_range_rad must contain exactly (minimum, maximum)."
            )
        if any(
            (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or (not math.isfinite(value))
                for value in object_yaw_range_rad
            )
        ):
            raise ValueError("object_yaw_range_rad values must be finite numbers.")
        if object_yaw_range_rad[0] > object_yaw_range_rad[1]:
            raise ValueError(
                f"object_yaw_range_rad minimum must not exceed its maximum, got {object_yaw_range_rad}."
            )

    def _check_unchanged(self, requested: tuple, constructed: tuple) -> None:
        if requested != constructed:
            raise ValueError(
                "The reset's targets, statistics and sampling modes, start ranges and start tables cannot change after construction."
            )

    def validate_state_dict(self, payload: dict, *, sampler_from_version_3: bool = False) -> dict:
        """``sampler_from_version_3``: the ladder sampler's version 3 state (AdjustOnTable's start_pool resume
        amendment)."""
        if not isinstance(payload, dict):
            raise TypeError("Reset sampling state must be a dict.")
        if (
            payload.get("schema") != RESET_STATE_SCHEMA
            or type(payload.get("version")) is not int
            or payload.get("version") != RESET_STATE_VERSION
            or (tuple(payload.get("target_ids", ())) != self._selected_target_ids)
        ):
            raise ValueError(
                "Reset sampling schema, target IDs or training stage does not match this reset term."
            )
        self._target_sampler.validate_state_dict(payload.get("target_sampling"),
                                                 **self._sampler_load_options(sampler_from_version_3))
        return payload

    def load_state_dict(self, payload: dict, *, sampler_from_version_3: bool = False) -> None:
        self._target_sampler.load_state_dict(
            self.validate_state_dict(payload, sampler_from_version_3=sampler_from_version_3)["target_sampling"],
            **self._sampler_load_options(sampler_from_version_3),
        )
        self._target_outcome_ready.zero_()
        self._distributed_target_outcomes.clear()

    def state_dict(self) -> dict:
        return dict(
            schema=RESET_STATE_SCHEMA,
            version=RESET_STATE_VERSION,
            target_ids=list(self._selected_target_ids),
            target_sampling=self._target_sampler.state_dict(),
        )

    def _sampler_load_options(self, sampler_from_version_3: bool) -> dict:
        """The sampler's load options: none (only the ladder sampler has a version 3 path)."""
        if sampler_from_version_3:
            raise ValueError("Only the ladder target sampler loads a version 3 state.")
        return {}

    def _near_coin_shares(self, share: float):
        """The start type's near coin per draw (_draw_grasp_rows): rule 甲's ``share`` for every grasp (the ladder
        sampler's unified start pool gives one per slot)."""
        return share

    def _record_start_types(self, coin: torch.Tensor, near: torch.Tensor) -> None:
        """A start draw's near coins and near starts (the ladder sampler counts them)."""

    def _record_target_outcomes(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
        """The ending episodes of ``env_ids`` to the target sampler (masks instead of a host selection of the ids)."""
        if not self._update_statistics:
            return
        if not hasattr(env, "reset_buf"):
            return
        completed = env.reset_buf[env_ids] & (env.episode_length_buf[env_ids] > 0)
        old_slots = self._episode_target_slot[env_ids]
        counted = (completed & self._target_outcome_ready[env_ids] & (old_slots >= 0)
                   & self._sampler_counts(env_ids))
        self._observe_target_outcomes(env, env_ids, old_slots, counted)
        self._target_outcome_ready[env_ids] |= completed

    def _observe_target_outcomes(
        self, env: ManagerBasedEnv, env_ids: torch.Tensor, slots: torch.Tensor, counted: torch.Tensor
    ) -> None:
        """Hand the sampler the ending episodes ``counted`` (per environment of ``env_ids``; ``slots``: their target
        slots): the success sampler's update now (one rank) or its distributed queue (DistributedTaskState)."""
        valid = counted.nonzero().flatten()
        slots = slots[valid]
        success = env.termination_manager.get_term("success")[env_ids][valid]
        if self._distributed_state_enabled:
            if slots.numel():
                self._distributed_target_outcomes.append(
                    (
                        int(env.common_step_counter),
                        slots.detach().clone(),
                        success.detach().clone(),
                    )
                )
        else:
            self._target_sampler.update(slots, success)

    def _sampler_counts(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Which of these environments' ending episodes the target sampler counts: every one (a stage whose starts
        differ in kind narrows it). An episode it does not count still makes the environment's next one countable."""
        return torch.ones_like(env_ids, dtype=torch.bool)

    def _monitor_counts(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Which of these environments' ending episodes the outcome monitors count (the SAPG per-block monitor, a
        stage's start-kind monitor): every one by default; a stage whose resets can restore stored states leaves
        those episodes out (a mask, no host selection)."""
        return torch.ones_like(env_ids, dtype=torch.bool)

    def _record_block_outcomes(self, env: ManagerBasedEnv, env_ids: torch.Tensor, sapg) -> None:
        """The ending episodes of ``env_ids`` to the SAPG per-block monitor."""
        if not self._update_statistics or not hasattr(env, "reset_buf"):
            return
        completed = env.reset_buf[env_ids] & (env.episode_length_buf[env_ids] > 0)
        valid = (completed & self._target_outcome_ready[env_ids] & (self._episode_target_slot[env_ids] >= 0)
                 & self._monitor_counts(env_ids))
        manager = env.termination_manager
        success = manager.get_term("success")[env_ids]
        # Every term at the ending step, for the per-block failure mix (which failures each block's noise produces). The
        # monitor counts the valid episodes itself (``mask``): no host-side selection per term.
        terminations = {name: manager.get_term(name)[env_ids] for name in manager.active_terms}
        # Every block's training lanes also reach the sampler: _record_target_outcomes sets their readiness after it
        # reads it.
        sapg.record_outcomes(env_ids, success, terminations, mask=valid)

    def _samples_adaptively(self) -> bool:
        return self._update_statistics and self._failure_weighted_target_sampling

    def _target_sampling_probabilities(self) -> torch.Tensor:
        if self._samples_adaptively():
            # The same probabilities until their inputs change: the course's per-target state (a stage's
            # _curriculum_sampling_key) and, without course levels, the sampler's success EMA (its in-place version).
            # Computing them reads mastery counts and masks on the host; within a rollout they do not change.
            inputs = self._curriculum_sampling_inputs()
            success_ema = self._target_sampler.success_ema
            key = (self._curriculum_sampling_key(), None if inputs.get("curriculum_levels") is not None
                   else (success_ema.data_ptr(), success_ema._version))
            cached = self.__dict__.get("_fixed_sampling_probabilities")
            if cached is None or cached[0] != key:
                cached = self._fixed_sampling_probabilities = (key, self._target_sampler.probabilities(**inputs))
            return cached[1]
        return torch.full_like(
            self._target_sampler.success_ema, 1.0 / len(self._selected_target_ids)
        )

    def _curriculum_sampling_inputs(self) -> dict:
        return {}

    def _curriculum_sampling_key(self):
        """What _curriculum_sampling_inputs depends on, comparable across calls; a stage without such a key returns
        a new object (never equal), so its probabilities are computed at every call."""
        return () if type(self)._curriculum_sampling_inputs is ResetScene._curriculum_sampling_inputs else object()

    def reset(self, env_ids=None) -> None:
        if getattr(self, "defer_sampling_metrics", False):
            return
        if self._update_statistics:
            metrics = expand_tables(self.sampling_metrics())
            self._env.extras.setdefault("log", {}).update(metrics)

    def sampling_metric_totals(self):
        """sampling_metrics() as [sum, count] pairs for the logger's pooling over ranks. The target sampler is
        replicated over ranks (DistributedTaskState), so every rank reports the same value with weight one. A
        MetricTable entry (one process's ladder sampler: its per-target and per-grasp means) goes as it is."""
        return {key: value if isinstance(value, MetricTable) else [value, 1]
                for key, value in self.sampling_metrics().items()}

    def sampling_metrics(self):
        if not self._update_statistics:
            return {}
        metrics = self._target_sampler.metrics(**self._curriculum_sampling_inputs())
        return metrics if self._samples_adaptively() else {
            key: value for key, value in metrics.items() if not key.endswith("/probability")}

    def _sample_target_slots(self, count: int, env_ids: torch.Tensor) -> torch.Tensor:
        if count == 0:
            return torch.empty(0, dtype=torch.long, device=self._device)
        objects = (
            None
            if self._object_catalog is None
            else self._object_catalog.env_object_index[env_ids]
        )
        if objects is not None:
            if self._object_slot_mask is None:
                self._object_slot_mask = torch.stack(
                    [self._target_slot_object == k for k in range(self._object_catalog.count)])
            weights = (
                self._target_sampling_probabilities().unsqueeze(0)
                * self._object_slot_mask[objects]
            )
            sampled = torch.multinomial(weights, 1, replacement=True).squeeze(-1)
        else:
            sampled = torch.multinomial(
                self._target_sampling_probabilities(), count, replacement=True
            )
        if objects is not None:
            torch._assert_async((self._target_slot_object[sampled] == objects).all())
        return sampled

    def _sampling_revision(self):
        """A key that compares equal across calls exactly while _target_sampling_probabilities is unchanged (the start
        draw's cumulative row table is rebuilt when it changes); a stage without one returns a new object (never
        equal): its table is rebuilt at every draw."""
        return object()

    def _group_index(self, groups: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The target slots grouped by ``groups`` (T,) (values in [0, count)) as one flat index (``rows``, ascending
        slot within a group) and each group's interval in it (``offsets`` (count + 1,): group k's slots
        ``rows[offsets[k]:offsets[k + 1]]``). A normal tensor even when built inside PPO's inference mode."""
        with torch.inference_mode(False):
            rows = torch.argsort(groups, stable=True)
            counts = torch.zeros(count, dtype=torch.long, device=self._device).index_add_(
                0, groups, torch.ones_like(groups))
            return torch.cat((counts.new_zeros(1), torch.cumsum(counts, 0))), rows

    def _object_index(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The catalog objects' target slots as one flat index and each object's interval in it (_group_index): the
        start draw's grasp search covers only the environment's object's interval. Built once."""
        cached = self.__dict__.get("_fixed_object_index")
        if cached is None:
            cached = self._fixed_object_index = self._group_index(self._target_slot_object, self._object_catalog.count)
        return cached

    def _grasp_index(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The grasps' target slots (_slot_grasps) as one flat index and each grasp's interval in it (_group_index):
        the near draw searches only the drawn grasp's interval. Built once."""
        cached = self.__dict__.get("_fixed_grasp_index")
        if cached is None:
            cached = self._fixed_grasp_index = self._group_index(*self._slot_grasps())
        return cached

    def _slot_grasps(self) -> tuple[torch.Tensor, int]:
        """(T,) each target slot's grasp index and the grasp count: the draw's grasps (every slot its own here;
        LadderTargetSampling: the sampler's parent grasps)."""
        cached = self.__dict__.get("_fixed_slot_grasps")
        if cached is None:
            count = len(self._selected_target_ids)
            cached = self._fixed_slot_grasps = (torch.arange(count, device=self._device), count)
        return cached

    def _near_index(self, bins: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The grasp index (_grasp_index) repeated for ``bins`` physics bins, bin-major, over the flat (bins x T) slot
        axis: group b x G + g is grasp g's interval in bin b's copy (its rows offset by b x T). Built once per bin
        count."""
        cached = self.__dict__.get("_fixed_near_index")
        if cached is None or cached[0] != bins:
            offsets, rows = self._grasp_index()
            slots = len(rows)
            with torch.inference_mode(False):
                shift = torch.arange(bins, device=self._device, dtype=torch.long)[:, None] * slots
                index = (torch.cat(((offsets[:-1][None] + shift).reshape(-1), offsets.new_full((1,), bins * slots))),
                         (rows[None] + shift).reshape(-1))
            cached = self._fixed_near_index = (bins, index)
        return cached[1]

    def _start_tables(self, near_weight: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Start-type rule 甲's cumulative tables: (T,) float64 the running sums of the rows' reset probabilities over
        the object index (_object_index; _target_sampling_probabilities: a row's share is its grasp's probability over
        the grasp's rows - a grasp per row outside the ladder sampler), so one search over the whole table (_rank_index)
        draws the grasp by its probability and one of its rows uniformly; (B x T,) float64 the running sums of
        ``near_weight`` (B, T) per physics bin and slot over the bins' grasp index (_near_index; the FR3 reset: 1 per row
        near-capable in the bin, 0 = no near start there), so one search in a (bin, grasp) interval draws one of the
        grasp's rows near-capable in that bin uniformly; (B x G,) bool whether each grasp has a row near-capable in each
        bin (bin-major). The first is rebuilt when the probabilities change (_sampling_revision: the tables are
        inference tensors when built inside PPO's rollout, which carry no version counter), the others when
        ``near_weight`` does (fixed for the term); ``near_weight`` None: the first table only (the other two None).
        Every object needs finite, non-negative row weights of positive sum, ``near_weight`` finite and non-negative
        values (checked on the device)."""
        key = self._sampling_revision()
        cached = self.__dict__.get("_fixed_object_tables")
        if cached is None or cached[0] != key:
            offsets, rows = self._object_index()
            with torch.inference_mode(False):
                weights = self._target_sampling_probabilities().to(torch.float64)[rows]
                every = torch.cumsum(weights, 0)
                last, first = (offsets[1:] - 1).clamp_min(0), (offsets[:-1] - 1).clamp_min(0)
                sums = every[last] - torch.where(offsets[:-1] > 0, every[first], torch.zeros_like(every[last]))
                require(torch.isfinite(weights).all() & (weights >= 0).all() & (sums > 0).all(), ValueError,
                        "Every object's reset weights must be finite, non-negative and of positive sum.")
            cached = self._fixed_object_tables = (key, every)
        if near_weight is None:
            return cached[1], None, None
        fixed = self.__dict__.get("_fixed_near_tables")
        if fixed is None or fixed[0] is not near_weight:
            _, rows = self._grasp_index()
            grasp, grasps = self._slot_grasps()
            if near_weight.dim() != 2 or near_weight.shape[1] != len(rows):
                raise ValueError(f"The near weights need one row of {len(rows)} slot weights per physics bin; got "
                                 f"{tuple(near_weight.shape)}.")
            with torch.inference_mode(False):
                own = near_weight.to(torch.float64)
                require(torch.isfinite(own).all() & (own >= 0).all(), ValueError,
                        "The near weights must be finite and non-negative.")
                has_near = torch.zeros(len(own), grasps, dtype=torch.long, device=self._device).index_add_(
                    1, grasp, (own > 0).long()) > 0
                fixed = self._fixed_near_tables = (near_weight, torch.cumsum(own[:, rows].reshape(-1), 0),
                                                   has_near.reshape(-1))
        return cached[1], fixed[1], fixed[2]

    @staticmethod
    def _search_rows(cdf: torch.Tensor, index: tuple[torch.Tensor, torch.Tensor], groups: torch.Tensor,
                     uniform: torch.Tensor) -> torch.Tensor:
        """One row per reset from its group's interval of ``cdf`` (one running sum over ``index`` = (offsets, rows),
        _group_index) with its ``uniform`` (count,) float64 in [0, 1): row j of the interval [lo, hi) with probability
        (cdf[j] - cdf[j - 1]) / (cdf[hi - 1] - cdf[lo - 1]), the multinomial over the group's rows' weights. The
        threshold is capped below the interval's end (a uniform just below 1 can round to it), so a zero-weight row is
        never drawn from an interval with weight; the index stays clamped into the interval. No dense mask, no
        (count x T) temporary, no host synchronization."""
        offsets, rows = index
        low, high = offsets[groups], offsets[groups + 1]
        base = torch.where(low > 0, cdf[(low - 1).clamp_min(0)], torch.zeros_like(cdf[low]))
        end = cdf[high - 1]
        threshold = torch.minimum(base + uniform * (end - base), torch.nextafter(end, base))
        position = torch.searchsorted(cdf, threshold, right=True)
        return rows[torch.minimum(torch.maximum(position, low), high - 1)]

    def _rank_index(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The object index's flat slot order (_object_index) as ONE interval over every target this term holds (the
        rank's, rank-local): a search in it draws among all of them. Built once."""
        cached = self.__dict__.get("_fixed_rank_index")
        if cached is None:
            offsets, rows = self._object_index()
            cached = self._fixed_rank_index = (torch.stack((offsets[0], offsets[-1])), rows)
        return cached

    def _draw_grasp_rows(self, count: int, near_share) -> tuple[torch.Tensor, torch.Tensor]:
        """Start-type rule 甲's first draw (user 11-27: "每个物体的每个grasp都有百分之50") over EVERY target this term
        holds, not only the environment's object's (the reset then gives the environment the drawn target's object,
        _swap_objects): per reset the grasp by the sampler's probabilities - a row's share is its grasp's probability
        over the grasp's rows (_target_sampling_probabilities) - with one of its rows uniformly, the hover row (one
        uniform searched in the cumulative row table, _start_tables / _rank_index); then the start type, a coin: near
        with probability ``near_share`` - a float for every grasp (rule 甲), or (T,) float64 per slot (the unified start
        pool's near coin, _near_coin_shares), gathered at the drawn hover row. The coin's uniform is drawn first, as
        rule 甲 drew it. Returns (hover rows, coin) (count,). Needs the object catalog. No host synchronization."""
        if count == 0:
            empty = torch.empty(0, dtype=torch.long, device=self._device)
            return empty, empty.bool()
        coin_uniform = torch.rand(count, device=self._device)
        uniform = torch.rand(count, dtype=torch.float64, device=self._device)
        every = self._start_tables(None)[0]
        hover = self._search_rows(every, self._rank_index(), torch.zeros(count, dtype=torch.long, device=self._device),
                                  uniform)
        share = near_share.index_select(0, hover) if isinstance(near_share, torch.Tensor) else near_share
        return hover, coin_uniform < share

    def _near_rows(self, hover: torch.Tensor, coin: torch.Tensor, near_weight: torch.Tensor,
                   bins: torch.Tensor) -> torch.Tensor:
        """Start-type rule 甲's second draw, after the object swap and the physics bins (``bins`` (count,) int64, the
        environments' bins at their new objects and masses): a near coin on a grasp with a row near-capable in the
        reset's bin (``near_weight`` (B, T) per bin and slot > 0) takes the row among the grasp's rows by its bin's
        ``near_weight`` (the FR3 reset: its rows near-capable in the bin alike, start choice v8); every other reset -
        hover, or a grasp without one in the bin (its coin ignored: a hover start) - the hover row. So every grasp
        near-capable in a bin starts near with probability ``near_share`` there whatever its probability. One uniform,
        one search. Returns the slots (count,). No host synchronization."""
        count = len(hover)
        if count == 0:
            return hover
        _, near, has_near = self._start_tables(near_weight)
        grasp_of, grasps = self._slot_grasps()
        group = bins * grasps + grasp_of[hover]
        slots = near_weight.shape[1]
        uniform = torch.rand(count, dtype=torch.float64, device=self._device)
        return torch.where(coin & has_near[group],
                           self._search_rows(near, self._near_index(near_weight.shape[0]), group, uniform) % slots,
                           hover)

    def _open_hand_at(
        self,
        env_ids,
        joint_position,
        object_root_pose,
        palm_position_object,
        palm_quaternion_object,
    ):
        root = self._robot.data.root_pose_w.torch[env_ids]
        dtype = root.dtype
        position, quaternion = combine_frame_transforms(
            object_root_pose[:, :3],
            object_root_pose[:, 3:7],
            palm_position_object.to(dtype),
            palm_quaternion_object.to(dtype),
        )
        start = joint_position.clone()
        start[:, self._fixed_base_joint_columns] = (
            virtual_base_joints(
                quat_apply_inverse(root[:, 3:7], position - root[:, :3]),
                quat_mul(quat_conjugate(root[:, 3:7]), quaternion),
            )
        )
        return start

    def _hover_start(
        self,
        env,
        env_ids,
        joint_position,
        object_root_pose,
        settled_position,
        object_top_w,
        slots,
    ):
        return self._random_open_hand_start(
            env, env_ids, joint_position, settled_position[:, :2], object_top_w
        )

    def _random_open_hand_start(
        self, env, env_ids, joint_position, object_xy_w, object_top_w
    ):
        settings, count = (self._random_start, len(env_ids))
        root = self._robot.data.root_pose_w.torch[env_ids]
        dtype, device = (root.dtype, root.device)
        quaternion = random_palm_down_quaternions(
            count, settings["hand_tilt_limit_rad"], device, dtype
        )
        position = torch.empty(count, 3, dtype=dtype, device=device)
        offset, clearance = (
            settings["hand_xy_offset_m"],
            settings["hand_object_clearance_m"],
        )
        if clearance is None:
            center = (
                self._object.data.default_root_pose.torch[env_ids, :2]
                + env.scene.env_origins[env_ids, :2]
            )
            position[:, 2] = (
                env.scene.env_origins[env_ids, 2]
                + self._table_surface_height_m
                + torch.empty(count, dtype=dtype, device=device).uniform_(
                    *settings["hand_height_range_m"]
                )
            )
        else:
            center = object_xy_w.to(dtype)
            position[:, 2] = (
                object_top_w.to(dtype)
                + clearance
                - lowest_open_hand_offset(quaternion, self._open_hand_points)
            )
        position[:, :2] = center + torch.empty(
            count, 2, dtype=dtype, device=device
        ).uniform_(-offset, offset)
        start = joint_position.clone()
        start[:, self._fixed_base_joint_columns] = (
            virtual_base_joints(
                quat_apply_inverse(root[:, 3:7], position - root[:, :3]),
                quat_mul(quat_conjugate(root[:, 3:7]), quaternion),
            )
        )
        return start

    def _record_outcomes(self, env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
        """The resetting environments' ending episodes to the block monitor (SAPG) and the target sampler, every
        environment a training lane (no host selection of the ids). The sampler pools every SAPG block (12-07; before,
        the leader's only)."""
        outcome_ids = self._outcome_candidates(env_ids)
        sapg = getattr(env, "sapg", None)
        if sapg is not None:
            # SAPG (core/rl/sapg.py): every block is monitored on its own.
            self._record_block_outcomes(env, outcome_ids, sapg)
        self._record_target_outcomes(env, outcome_ids)

    def _apply_reset(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        object_yaw_range_rad: tuple[float, float],
    ) -> None:
        self._validate_yaw_range(object_yaw_range_rad)
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        self._record_outcomes(env, env_ids)
        object_root_pose = self._object.data.default_root_pose.torch[env_ids].clone()
        object_root_velocity = self._object.data.default_root_vel.torch[env_ids].clone()
        object_root_pose[:, :3] += env.scene.env_origins[env_ids]
        start = self._sample_start(env, env_ids, object_root_pose, object_yaw_range_rad)
        self.object_yaw_rad[env_ids] = start.yaw
        self._object.write_root_pose_to_sim_index(
            root_pose=object_root_pose, env_ids=env_ids
        )
        self._object.write_root_velocity_to_sim_index(
            root_velocity=object_root_velocity, env_ids=env_ids
        )
        default_joint_position = self._robot.data.default_joint_pos.torch[env_ids]
        joint_position = self._hand_start(
            env, env_ids, default_joint_position, object_root_pose, start
        )
        self._episode_target_slot[env_ids] = start.slots
        joint_velocity = self._robot.data.default_joint_vel.torch[env_ids].clone()
        tracker = get_task_state(env)
        tracker.set_object_reset_pose(env_ids, start.settled_position)
        if self._object_catalog is not None:
            tracker.set_object_rest_pose(env_ids, self._target_rest_up_axis[start.slots],
                                         self._target_rest_height_m[start.slots])
        tracker.set_episode_goal(
            env_ids,
            hand_q=self._final_hand_q[start.slots],
            final_hand_q=self._final_hand_q[start.slots],
            palm_position_object_m=self._final_palm_position_object[start.slots],
            palm_quaternion_object_xyzw=self._final_palm_quaternion_object[start.slots],
            goal_index=self._target_ids[start.slots],
        )
        self._robot.write_joint_position_to_sim_index(
            position=joint_position, env_ids=env_ids
        )
        self._robot.write_joint_velocity_to_sim_index(
            velocity=joint_velocity, env_ids=env_ids
        )
        self._after_write(env, env_ids, start)

    def _outcome_candidates(self, env_ids: torch.Tensor) -> torch.Tensor:
        return env_ids

    def _sample_start(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        object_root_pose: torch.Tensor,
        object_yaw_range_rad: tuple[float, float],
    ) -> ResetStart:
        raise NotImplementedError

    def _hand_start(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        default_joint_position: torch.Tensor,
        object_root_pose: torch.Tensor,
        start: ResetStart,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _after_write(
        self, env: ManagerBasedEnv, env_ids: torch.Tensor, start: ResetStart
    ) -> None:
        pass


class LadderTargetSampling:
    """Mixin (first base) of a dataset-object ResetScene whose task state keeps the in-episode ladder's end-of-step
    snapshot ``tracker.ladder`` (AdjustOnTable plan B; the layout's K rows since plan C): the target sampler is the
    LadderTargetSampler over the rows the stage names (``_ladder_row_labels``: the term is built before the task state,
    so the stage reads its ladder layout from the configuration), with one update contract for one and N ranks.

    - Keyed by the parent grasp (user 11-26; TargetSet.grasp_ids): the statistics pool a grasp's rows (its rest
      modes); a reset draws the grasp by its probability and the row as its placement (ResetScene._start_tables).

    - Counted episodes: as every sampler's (``_record_target_outcomes``: the training lanes of every SAPG block, the
      environment's first episode after startup or a load not counted) and only native starts - hover and near, each
      to its own item of the unified start pool (``ended_source``; continuation-pool restores are left out).
    - At a reset the counted endings are queued as event rows (LADDER_OUTCOME_COLUMNS: end step, rank, environment,
      target slot, the confirmed rows ``ended_h``, the start type) with a validity column, without a host selection;
      nothing is applied there.
    - The unified start pool's near items: the grasps with a row near-capable in some physics bin
      (``_near_capable_slots``, the stage's start table); the draw's near coin per slot (``_near_coin_shares``).
    - At the PPO update boundary the queue becomes one packet (``target_outcome_packet``) that the sampler applies in
      the canonical order: ``synchronize_target_outcomes`` - the runner's before-update callback on one rank, and on N
      ranks inside stages/adjustontable/rank_local.LocalLadderTaskState.synchronize: rank-local, every rank's sampler
      holds its own objects' targets and applies its own packet (each sampler normalizes over its own targets). The
      new probabilities are published there; a reset only reads them (``_target_sampling_probabilities``) and draws
      within its environment's object (ResetScene._sample_target_slots).
    """

    def _init_stage(self, cfg, env, targets, dtype) -> None:
        super()._init_stage(cfg, env, targets, dtype)
        # Event-row blocks (LADDER_OUTCOME_COLUMNS + the validity column) since the last update boundary.
        self._target_outcome_queue: list[torch.Tensor] = []
        self._outcome_rank = int(os.environ.get("RANK", "0"))
        # The unified start pool's near items, once the stage's start table is built.
        self._target_sampler.set_near_items(self._near_capable_slots())

    def _new_target_sampler(self, env) -> LadderTargetSampler:
        from .settled_wrap import WRAP_START_SHARE      # here: settled_wrap imports this module

        if self._object_catalog is None:
            raise ValueError("The ladder target sampler draws within each environment's object: it needs the "
                             "dataset-object catalog.")
        grasp_ids = self._target_set.grasp_ids()
        return LadderTargetSampler(self._selected_target_ids, self._target_slot_object, self._object_catalog.count,
                                   env.device, row_labels=self._ladder_row_labels(env),
                                   grasp_of_target=tuple(grasp_ids[int(t)] for t in self._selected_target_ids),
                                   near_share=WRAP_START_SHARE, reports=int(os.environ.get("WORLD_SIZE", "1")) == 1)

    def _near_capable_slots(self) -> torch.Tensor:
        """(T,) bool: the slots with a near start in some physics bin (the unified start pool's near items); the stage
        implements it."""
        raise NotImplementedError

    def _near_coin_shares(self, share: float):
        """The unified start pool's near coin per slot (LadderTargetSampler.near_coin: its grasp's near item's share of
        the grasp's items); without statistics (playback) rule 甲's ``share``."""
        return self._target_sampler.near_coin if self._update_statistics else share

    def _record_start_types(self, coin: torch.Tensor, near: torch.Tensor) -> None:
        if self._update_statistics:
            self._target_sampler.record_starts(coin, near)

    def _sampler_load_options(self, sampler_from_version_3: bool) -> dict:
        return {"from_version_3": bool(sampler_from_version_3)}

    def _slot_grasps(self) -> tuple[torch.Tensor, int]:
        """The sampler's parent grasps (its statistics' rows)."""
        return self._target_sampler.target_grasp, len(self._target_sampler.grasp_ids)

    def _ladder_row_labels(self, env) -> tuple[str, ...]:
        """The stage's ladder layout's row labels in row order (ladder.LadderLayout.labels(): the sampler's K rows);
        the stage implements it."""
        raise NotImplementedError

    def _sampler_counts(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Native starts, hover and near (the ending episode's ``ended_source``; continuation-pool restores are left
        out), without the ones the solver fault ended (no outcome, core/newton/solver_health.py; the environment's next
        episode still counts)."""
        source = get_task_state(self._env).ladder.ended_source[env_ids]
        native = (source == LADDER_START_SOURCE_NATIVE_HOVER) | (source == LADDER_START_SOURCE_NATIVE_NEAR)
        return native & ~faulted(self._env, env_ids)

    def _observe_target_outcomes(self, env, env_ids, slots, counted) -> None:
        """Queue every environment of ``env_ids`` as an event row, the ``counted`` ones valid: the episode's end step,
        this rank, the environment, its target slot, the ladder snapshot's confirmed rows ``ended_h`` and its start
        type (1: a native near start)."""
        ladder = get_task_state(env).ladder
        ids = env_ids.to(torch.long)
        require(~counted | (self._target_ids[slots.clamp_min(0)] == ladder.ended_target[ids]), RuntimeError,
                "The ladder snapshot of an ending episode names another target than the episode's.")
        self._target_outcome_queue.append(torch.stack((
            torch.full_like(ids, int(env.common_step_counter)), torch.full_like(ids, self._outcome_rank), ids,
            slots, ladder.ended_h[ids], (ladder.ended_source[ids] == LADDER_START_SOURCE_NATIVE_NEAR).long(),
            counted.to(torch.long)), 1))

    def target_outcome_packet(self) -> torch.Tensor:
        """This rank's endings since the last call, ``(M, len(LADDER_OUTCOME_COLUMNS))`` int64 (M may be 0, the width
        is fixed); an uncounted ending keeps its row with target slot -1, which the sampler skips (no host selection:
        the update boundary's only host read is its fail-together reduction). The queue is emptied."""
        queue = self._target_outcome_queue
        rows = (torch.cat(queue) if queue else
                torch.zeros((0, len(LADDER_OUTCOME_COLUMNS) + 1), dtype=torch.long, device=self._device))
        queue.clear()
        packet = rows[:, :-1].clone()
        packet[:, 3] = torch.where(rows[:, -1].bool(), rows[:, 3], -1)
        return packet

    def synchronize_target_outcomes(self) -> None:
        """The update boundary: apply this rank's packet to its own sampler (N ranks: LocalLadderTaskState.synchronize,
        rank-local)."""
        self._target_sampler.apply(self.target_outcome_packet())

    def discard_target_outcomes(self) -> None:
        """Drop the queued endings (a load or a distributed rebase replaces the sampler state)."""
        self._target_outcome_queue.clear()

    def load_state_dict(self, payload: dict, *, sampler_from_version_3: bool = False) -> None:
        super().load_state_dict(payload, sampler_from_version_3=sampler_from_version_3)
        self.discard_target_outcomes()

    def _samples_adaptively(self) -> bool:
        return self._update_statistics

    def _sampling_revision(self):
        """The published probabilities' revision (LadderTargetSampler.revision: every apply and load) and whether
        statistics are on (uniform without them)."""
        return ("ladder", self._target_sampler.revision, self._update_statistics)

    def _target_sampling_probabilities(self) -> torch.Tensor:
        """The rows' shares the last update boundary published (their grasps' probabilities over the grasps' rows;
        without statistics, e.g. in playback, every grasp of the rank alike, then its rows alike)."""
        if self._update_statistics:
            return self._target_sampler.probability
        return self._target_sampler.uniform_probability


__all__ = [
    "LadderTargetSampling",
    "OBJECT_YAW_RANGE_RAD",
    "RESET_STATE_SCHEMA",
    "RESET_STATE_VERSION",
    "ResetScene",
    "ResetStart",
]
