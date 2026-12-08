"""Settled-object and wrap-start mechanics shared by tabletop stages."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from collections.abc import Sequence
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_mul

from manipulation.robots import FLOATING_BASE_JOINT_NAMES
from manipulation.tensor_rows import fill_rows
from manipulation.tasks.functional_grasping.core.mdp.reset import (
    OBJECT_YAW_RANGE_RAD,
    ResetScene,
    ResetStart,
)
from manipulation.tasks.functional_grasping.core.mdp.settled_poses import (
    SettledPoseBank,
    settled_pose_bank_path,
)
from manipulation.tasks.functional_grasping.core.targets.target_set import (
    load as load_target_set,
    normalize_labels,
)

from manipulation.tasks.functional_grasping.core.rl.episode_metrics import MetricTable, PairTable
from .wrap_starts import REST_POSE_INDEX, WrapStartTable

# The start monitor's per-target pairs (sampling_metric_totals): one PairTable under this key, its columns the tags'
# last parts.
START_MONITOR_FAMILY = "Curriculum/target_sampling/start_monitor"
START_MONITOR_NAMES = ("start_wrap_share", "success_wrap_start", "success_hover_start", "episodes_wrap_start",
                       "episodes_hover_start")

# One start distribution for Contact and AdjustOnTable (user 11-06: Contact's starts must match AdjustOnTable's,
# "一半近处一半悬停"). Per episode, with probability WRAP_START_SHARE one of the target's validated wrap rows is drawn and
# the object rests in that row's pose (the near start: the palm at the target palm pose, the hand a frame of the open ->
# target-grasp-hand path, core/mdp/wrap_starts.py); otherwise the object's resting pose, yaw and offset are drawn
# independently and the hand starts from the hover start above it. A target without rows always starts from the hover
# start. (11-08, user "按照2吧": the earlier reading "per resting pose" -
# draw the pose first, wrap with probability 1/2 only if that pose happens to have a row - realised ~13 % near starts, and
# 0-6 % on 314 / 211 / 114, instead of the intended half; S and the long Contact, both 15/16 by AdjustOnTable own 1000,
# pointed at that near-target practice.)
WRAP_START_RESET_KIND = "target_row_half_wrap_else_hover"
WRAP_START_SHARE = 0.5
# The start-kind outcome monitor's memory [s] (monitoring only): per call (calls = environment steps with resets) it
# decays by 1 - control step / memory - 0.999 at 20 Hz (the per-call constant until the 60 Hz line, 2026-11-15).
START_MONITOR_MEMORY_S = 50.0


def start_monitor_decay(step_dt: float) -> float:
    """The start monitor's per-call decay at the control step ``step_dt`` [s]."""
    if not (math.isfinite(step_dt) and 0.0 < step_dt < START_MONITOR_MEMORY_S):
        raise ValueError("The start monitor needs a positive control step shorter than its memory.")
    return 1.0 - step_dt / START_MONITOR_MEMORY_S


def _immutable(value) -> bool:
    """Whether a call parameter cannot change while it is the same object: None, a bool, number or string, or a tuple
    of such values."""
    if type(value) is tuple:
        return all(_immutable(item) for item in value)
    return value is None or type(value) in (bool, int, float, str)


def _typed_snapshot(value):
    """A call parameter's items with their types, as an immutable value: a sequence (a list, a tuple, an OmegaConf
    ListConfig) item by item, anything else with its type (so 111 and 111.0, or True and 1, differ)."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return (Sequence, tuple(_typed_snapshot(item) for item in value))
    return (type(value), value)


@dataclass
class SettledWrapStart(ResetStart):
    bank_choice: torch.Tensor | None = None
    # The wrap row drawn for each environment (-1: the hover start - the coin chose hover, or the target has no rows).
    drawn_rows: torch.Tensor | None = None


class SettledWrapReset(ResetScene):
    def _init_stage(self, cfg, env, targets, dtype) -> None:
        if self._object_catalog is None:
            raise ValueError("The settled-pose object start needs the dataset-object catalog (its hulls).")
        if self._random_start["hand_object_clearance_m"] is None:
            raise ValueError("The settled-pose Contact start requires hover clearance.")
        self._object_settled_pose_path = cfg.params.get("settled_pose_bank_path")
        self._settled_bank = SettledPoseBank(
            self._object_settled_pose_path, self._object_catalog.keys, env.device, dtype,
            target_set=self._target_set.digest,
        )
        if self._random_start["hand_object_clearance_m"] is not None and self._object_catalog is None:
            raise ValueError("The hand start above the object needs the dataset-object catalog (its hulls).")
        self._object_rest_pose_probability = self._validate_rest_pose_probability(
            cfg.params.get("dataset_rest_pose_share", 0.0)
        )
        self._contact_start_table_path = cfg.params.get("wrap_start_table_path")
        # The FR3 arm's start cells (core/mdp/arm_reset.py reads them; None for the floating hand).
        self._arm_start_table_path = cfg.params.get("arm_start_table_path")
        # Its grasp heights of the lift command (core/mdp/arm_grasp_heights.py; None for the floating hand).
        self._arm_grasp_height_table_path = cfg.params.get("arm_grasp_height_table_path")
        # The FR3 table height's half range (arm_reset.ARM_TABLE_HEIGHT_DR_M; None for the floating hand).
        self._table_height_dr_param = cfg.params.get("table_height_dr_m")
        self._contact_starts = None
        self.contact_start = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        if self._contact_start_table_path is not None:
            self._contact_starts = WrapStartTable(
                settled_pose_bank_path(self._contact_start_table_path), self._target_ids.tolist(),
                self._target_slot_object.tolist(), self._settled_bank.count.tolist(), self._settled_bank.sha256,
                env.device, dtype, target_set=self._target_set.digest, grasp_hand_q=self._final_hand_q,
            )
        # Decayed (wrap, hover) x (episodes, successes) per target slot of the ending episodes offered to the sampler.
        self._start_monitor = torch.zeros(2, 2, len(self._selected_target_ids), dtype=torch.float64, device=env.device)
        self._start_monitor_decay = start_monitor_decay(float(env.step_dt))
        self._start_monitor_decay_tensor = torch.tensor(self._start_monitor_decay, dtype=torch.float64,
                                                        device=env.device)

    @staticmethod
    def _validate_rest_pose_probability(value) -> float:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("dataset_rest_pose_share must be a number in [0, 1].")
        return float(value)

    def __call__(
        self, env, env_ids, object_yaw_range_rad: tuple[float, float], target_set_path: str,
        selected_target_ids: tuple[int, ...], update_statistics: bool = True,
        object_xy_offset_m: float = 0.0, hand_xy_offset_m: float = 0.0,
        hand_height_range_m: tuple[float, float] = (0.0, 0.0), hand_tilt_limit_rad: float = 0.0,
        failure_weighted_target_sampling: bool = False, dataset_rest_pose_share: float = 0.0,
        settled_pose_bank_path: str | None = None, hand_object_clearance_m: float | None = None,
        wrap_start_table_path: str | None = None, arm_start_table_path: str | None = None,
        table_height_dr_m: float | None = None, arm_grasp_height_table_path: str | None = None,
    ) -> None:
        # The call parameters are the configuration's objects, the same at every reset: validated once, not
        # O(targets) at every reset - an object validated as immutable (a scalar, a tuple of them) is the same while it
        # is the same object; any other (a list, an OmegaConf ListConfig) is compared as a typed snapshot of its items,
        # so an in-place change or another item type (111 -> 111.0) is validated again (Codex r11, r13).
        raw = (update_statistics, failure_weighted_target_sampling, target_set_path, selected_target_ids,
               object_xy_offset_m, hand_xy_offset_m, hand_height_range_m, hand_tilt_limit_rad, dataset_rest_pose_share,
               settled_pose_bank_path, hand_object_clearance_m, wrap_start_table_path, arm_start_table_path,
               table_height_dr_m, arm_grasp_height_table_path)
        cached = self.__dict__.get("_validated_call_parameters")
        if cached is None or not all(value is old if fixed else _typed_snapshot(value) == old
                                     for value, (fixed, old) in zip(raw, cached)):
            self._validate_call(*raw)
            self._validated_call_parameters = tuple(
                (True, value) if _immutable(value) else (False, _typed_snapshot(value)) for value in raw)
        self._apply_reset(env, env_ids, object_yaw_range_rad)

    def _validate_call(self, update_statistics, failure_weighted_target_sampling, target_set_path,
                       selected_target_ids, object_xy_offset_m, hand_xy_offset_m, hand_height_range_m,
                       hand_tilt_limit_rad, dataset_rest_pose_share, settled_pose_bank_path, hand_object_clearance_m,
                       wrap_start_table_path, arm_start_table_path, table_height_dr_m, arm_grasp_height_table_path):
        requested = (
            update_statistics, failure_weighted_target_sampling,
            Path(target_set_path).expanduser().resolve(), normalize_labels(selected_target_ids),
            self._validate_ranges(dict(
                object_xy_offset_m=object_xy_offset_m, hand_xy_offset_m=hand_xy_offset_m,
                hand_height_range_m=hand_height_range_m, hand_tilt_limit_rad=hand_tilt_limit_rad,
                hand_object_clearance_m=hand_object_clearance_m,
            )),
            self._validate_rest_pose_probability(dataset_rest_pose_share), settled_pose_bank_path, wrap_start_table_path,
            arm_start_table_path, table_height_dr_m, arm_grasp_height_table_path,
        )
        constructed = (
            self._update_statistics, self._failure_weighted_target_sampling,
            self._target_set_path, self._selected_target_ids, self._random_start,
            self._object_rest_pose_probability, self._object_settled_pose_path, self._contact_start_table_path,
            self._arm_start_table_path, self._table_height_dr_param, self._arm_grasp_height_table_path,
        )
        self._check_unchanged(requested, constructed)

    def _sample_bank_indices(self, objects: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        return self._settled_bank.sample_indices(objects)

    def _sample_banked(self, env_ids: torch.Tensor) -> torch.Tensor:
        return torch.rand(len(env_ids), device=self._device) >= self._object_rest_pose_probability

    @staticmethod
    def _draw_rows(table, slots: torch.Tensor) -> torch.Tensor:
        """The wrap row of each episode, -1 for the hover start: one of the target's rows with probability
        WRAP_START_SHARE; a target without rows draws -1."""
        rows = table.sample_rows(slots)
        near = torch.rand(len(slots), device=slots.device) < WRAP_START_SHARE
        return torch.where(near, rows, torch.full_like(rows, -1))

    def _sample_start(self, env, env_ids, object_root_pose, object_yaw_range_rad) -> SettledWrapStart:
        slots = self._sample_target_slots(len(env_ids), env_ids)
        drawn_rows = (self._draw_rows(self._contact_starts, slots)
                      if self._contact_starts is not None else None)
        offset = self._random_start["object_xy_offset_m"]
        object_root_pose[:, :2] += torch.empty(
            len(env_ids), 2, device=env.device, dtype=object_root_pose.dtype
        ).uniform_(-offset, offset)
        yaw = torch.empty(len(env_ids), device=env.device, dtype=object_root_pose.dtype).uniform_(*object_yaw_range_rad)
        settled_position = object_root_pose[:, :3].clone()
        catalog = self._object_catalog
        objects = catalog.env_object_index[env_ids]
        table_w = env.scene.env_origins[env_ids, 2] + self._table_surface_height_m
        clearance = catalog.spawn_clearance_m[objects].to(yaw.dtype)
        yaw_quaternion = torch.zeros_like(object_root_pose[:, 3:7])
        yaw_quaternion[:, 2] = torch.sin(0.5 * yaw)
        yaw_quaternion[:, 3] = torch.cos(0.5 * yaw)
        object_root_pose[:, 3:7] = quat_mul(yaw_quaternion, self._target_rest_quaternion_xyzw[slots].to(yaw.dtype))
        settled_position[:, 2] = table_w + self._target_rest_height_m[slots].to(yaw.dtype)
        bank_index = self._sample_bank_indices(objects, env_ids)
        banked = self._sample_banked(env_ids)
        if drawn_rows is not None:
            # The drawn row's resting pose (a bank pose, or the dataset rest pose for REST_POSE_INDEX).
            drawn = drawn_rows >= 0
            drawn_pose = self._contact_starts.bank_index[drawn_rows.clamp_min(0)]
            bank_index = torch.where(drawn, drawn_pose.clamp_min(0), bank_index)
            banked = torch.where(drawn, drawn_pose >= 0, banked)
        orientation = quat_mul(yaw_quaternion, self._settled_bank.orientation(objects, bank_index).to(yaw.dtype))
        x, y, z, w = orientation.unbind(-1)
        bank_choice = torch.where(banked, bank_index, torch.full_like(bank_index, REST_POSE_INDEX))
        object_root_pose[:, 3:7] = torch.where(banked[:, None], orientation, object_root_pose[:, 3:7])
        lowest, _ = catalog.hull_z_range_of(objects, orientation)
        settled_position[:, 2] = torch.where(banked, table_w - lowest, settled_position[:, 2])
        yaw = torch.where(banked, torch.atan2(2.0 * (x * y + z * w), 1.0 - 2.0 * (y * y + z * z)), yaw)
        object_root_pose[:, 2] = settled_position[:, 2] + clearance
        object_top_w = settled_position[:, 2] + catalog.hull_z_range_of(objects, object_root_pose[:, 3:7])[1]
        return SettledWrapStart(slots, yaw, settled_position, object_top_w, bank_choice, drawn_rows)

    def _hand_start(self, env, env_ids, default_joint_position, object_root_pose, start):
        fill_rows(self.contact_start, env_ids, False)
        joint_position = self._hover_start(
            env, env_ids, default_joint_position, object_root_pose,
            start.settled_position, start.object_top_w, start.slots,
        )
        if self._contact_starts is not None:
            joint_position = self._interpolated_start(
                env_ids, joint_position, object_root_pose, start.slots, start.bank_choice, start.drawn_rows
            )
        return joint_position

    def _interpolated_start(self, env_ids, hover_start, object_root_pose, slots, bank_choice, rows):
        """``rows`` (from ``_draw_rows``; the object already rests in each drawn row's pose): every row >= 0 is a wrap
        start, -1 keeps the hover start."""
        table = self._contact_starts
        if rows is None:
            raise ValueError("The wrap start needs the rows drawn with the resting pose (_draw_rows).")
        found = rows >= 0
        start = self._open_hand_at(
            env_ids, hover_start, object_root_pose, self._final_palm_position_object[slots],
            self._final_palm_quaternion_object[slots],
        )
        start[:, self._fixed_hand_joint_columns] = table.hand_q[rows.clamp_min(0)].to(start.dtype)
        self.contact_start[env_ids] = found
        return torch.where(found[:, None], start, hover_start)

    def _sampler_counts(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Only hover-start episodes count toward the target sampler (user 11-10, "晋级和停止用的成功率只算悬停起点": a near
        start already places the palm at the target palm pose, so its successes are no evidence for promotion or
        stopping). Its success EMA is the Contact stop's statistic (core/rl/convergence_stop.py) and, with
        failure-weighted target sampling, the sampling weights. A target without wrap rows only has hover starts and
        counts as before."""
        return ~self.contact_start[env_ids]

    def _record_target_outcomes(self, env, env_ids: torch.Tensor, eligible: torch.Tensor | None = None) -> None:
        """The ending episodes' outcomes by start kind (monitoring only), read before the sampler marks them seen; the
        sampler counts the hover-start ones (_sampler_counts). ``eligible``: ResetScene._record_target_outcomes'."""
        if self._update_statistics and hasattr(env, "reset_buf") and len(env_ids):
            completed = env.reset_buf[env_ids] & (env.episode_length_buf[env_ids] > 0)
            if eligible is not None:
                completed = completed & eligible
            slots = self._episode_target_slot[env_ids]
            valid = completed & self._target_outcome_ready[env_ids] & (slots >= 0) & self._monitor_counts(env_ids)
            success = env.termination_manager.get_term("success")[env_ids].to(torch.float64)
            wrap = self.contact_start[env_ids]
            # The monitor decays at a reset where an eligible candidate ends (the former path's filtered ids nonempty,
            # ready or not), not at a follower- or smoothness-only one (Codex r13): the decay chosen on the device.
            decay = (self._start_monitor_decay if eligible is None else
                     torch.where(eligible.any(), self._start_monitor_decay_tensor, 1.0))
            self._start_monitor.mul_(decay)
            # Every row is added, the unselected ones as +0.0 (to slot 0 where they have none): adding +0.0 leaves the
            # non-negative monitor unchanged, so the sums are those of the selected rows, without a host selection.
            index = slots.clamp_min(0)
            for kind, mask in ((0, valid & wrap), (1, valid & ~wrap)):
                self._start_monitor[kind, 0].index_add_(0, index, mask.to(success.dtype))
                self._start_monitor[kind, 1].index_add_(0, index, torch.where(mask, success, 0.0))
        super()._record_target_outcomes(env, env_ids, eligible)

    def sampling_metrics(self):
        """The sampler's metrics plus, per target, the decayed wrap-start share and success by start kind."""
        metrics = super().sampling_metrics()
        if not self._update_statistics:
            return metrics
        episodes, successes = self._start_monitor[:, 0], self._start_monitor[:, 1]
        share = episodes[0] / (episodes.sum(0)).clamp_min(1e-12)
        rate = successes / episodes.clamp_min(1e-12)
        values = torch.stack((share, rate[0], rate[1], episodes[0], episodes[1])).cpu().tolist()
        names = ("start_wrap_share", "success_wrap_start", "success_hover_start", "episodes_wrap_start",
                 "episodes_hover_start")
        for slot, target_id in enumerate(self._selected_target_ids):
            for index, name in enumerate(names):
                metrics[f"Curriculum/target_sampling/{target_id}/{name}"] = values[index][slot]
        return metrics

    def sampling_metric_totals(self):
        """The start monitor pooled over ranks. Objects are sharded across ranks (shard_objects_across_ranks), so all
        of a target's episodes live on one rank; a mean of per-rank ratios let the other ranks' empty monitors in as
        zeros (11-07: 2-GPU runs logged half the wrap share and half of both success rates). Ratios therefore go out
        as [numerator, denominator] and the decayed episode counts as [count, 1 / world size] (summed over ranks): every
        rank reports every selected target. A rank-local stage's rank reports its own targets alone (each on its owner
        rank only, cfg.RANK_LOCAL_TARGETS): their counts go out as [count, 1]. The per-target pairs are one PairTable
        (START_MONITOR_FAMILY: ``Curriculum/target_sampling/<id>/<name>`` per target and name), one host transfer."""
        totals = {key: value if isinstance(value, MetricTable) else [value, 1]
                  for key, value in super().sampling_metrics().items()}
        if not self._update_statistics:
            return totals
        episodes, successes = self._start_monitor[:, 0], self._start_monitor[:, 1]
        wrap, total, wrap_successes, hover_successes, hover = torch.stack(
            (episodes[0], episodes.sum(0), successes[0], successes[1], episodes[1])).cpu().numpy().astype(np.float64)
        weight = 1.0 if self._env.cfg.RANK_LOCAL_TARGETS else 1.0 / int(os.environ.get("WORLD_SIZE", "1"))
        totals[START_MONITOR_FAMILY] = PairTable(
            head="Curriculum/target_sampling", tails=START_MONITOR_NAMES,
            ids=np.asarray(self._selected_target_ids, dtype=np.int64),
            sums=np.stack((wrap, wrap_successes, hover_successes, wrap, hover), axis=1),
            counts=np.stack((total, wrap, hover, np.full_like(wrap, weight), np.full_like(hover, weight)), axis=1))
        return totals
