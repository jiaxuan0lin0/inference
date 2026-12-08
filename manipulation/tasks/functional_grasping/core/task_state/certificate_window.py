"""Shared uninterrupted certification window and final-target measurements."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manipulation.tasks.functional_grasping.core.task_state.tracker import (
        TaskStateTracker,
    )
from manipulation.tasks.functional_grasping.core.constants import (
    TARGET_POSE_COST_HAND_SCALE_RAD,
)
import math
import torch
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import subtract_frame_transforms
from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    select_joints,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    normalized_target_pose_cost,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    quaternion_geodesic_error_rad,
)

CERTIFICATE_SUCCESS = "certified_contact"


@configclass
class CertificateWindowCfg:
    window_s: float = 0.2
    target_pose_cost_position_scale_m: float = 0.02
    target_pose_cost_rotation_scale_rad: float = math.radians(20.0)


class CertificateWindow:
    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        dtype: torch.dtype,
        *,
        window_s: float,
        physics_dt: float,
    ) -> None:
        self.window_s = window_s
        self.hold_record = torch.zeros(num_envs, dtype=dtype, device=device)
        self.required_ticks = max(1, int(round(window_s / physics_dt)))
        self.window_ticks = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.latched = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.time_s = torch.zeros(num_envs, dtype=dtype, device=device)
        self.max_drift_m = torch.zeros(num_envs, dtype=dtype, device=device)
        self.max_drift_rad = torch.zeros(num_envs, dtype=dtype, device=device)
        self.object_in_palm_position = torch.zeros(
            num_envs, 3, dtype=dtype, device=device
        )
        self.object_in_palm_quaternion = torch.zeros(
            num_envs, 4, dtype=dtype, device=device
        )
        self.object_in_palm_quaternion[:, 3] = 1.0
        self.start_target_pose_cost = torch.zeros(num_envs, dtype=dtype, device=device)
        self.start_pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.best_target_pose_cost = torch.full(
            (num_envs,), math.inf, dtype=dtype, device=device
        )
        self.certified_errors = torch.zeros(num_envs, 3, dtype=dtype, device=device)
        self.target_hand_scale = torch.tensor(
            TARGET_POSE_COST_HAND_SCALE_RAD, dtype=dtype, device=device
        )

    def reset(self, ids) -> None:
        ids = row_index(ids)
        for name in (
            "window_ticks",
            "latched",
            "time_s",
            "max_drift_m",
            "max_drift_rad",
            "start_target_pose_cost",
            "certified_errors",
            "hold_record",
        ):
            fill_rows(getattr(self, name), ids, 0)
        fill_rows(self.best_target_pose_cost, ids, math.inf)
        fill_rows(self.start_pending, ids, True)

    def record_start_cost(self, target_pose_cost: torch.Tensor) -> None:
        self.start_target_pose_cost.copy_(
            torch.where(
                self.start_pending, target_pose_cost, self.start_target_pose_cost
            )
        )
        self.start_pending.zero_()

    def measure(self, object_pose_w: torch.Tensor, palm_pose_w: torch.Tensor):
        object_in_palm_position, object_in_palm_quaternion = subtract_frame_transforms(
            palm_pose_w[:, :3],
            palm_pose_w[:, 3:7],
            object_pose_w[:, :3],
            object_pose_w[:, 3:7],
        )
        drift_m = torch.linalg.vector_norm(
            object_in_palm_position - self.object_in_palm_position, dim=-1
        )
        drift_rad = quaternion_geodesic_error_rad(
            object_in_palm_quaternion,
            self.object_in_palm_quaternion,
            validate_quaternion_values=False,
        )
        return (object_in_palm_position, object_in_palm_quaternion, drift_m, drift_rad)

    def advance(
        self,
        candidate: torch.Tensor,
        *,
        object_pose_w: torch.Tensor,
        palm_pose_w: torch.Tensor,
        target_pose_cost: torch.Tensor,
    ) -> torch.Tensor:
        self.best_target_pose_cost.copy_(
            torch.where(
                candidate,
                torch.minimum(self.best_target_pose_cost, target_pose_cost),
                self.best_target_pose_cost,
            )
        )
        object_pose = object_pose_w
        palm_pose = palm_pose_w
        object_in_palm_position, object_in_palm_quaternion = subtract_frame_transforms(
            palm_pose[:, :3], palm_pose[:, 3:7], object_pose[:, :3], object_pose[:, 3:7]
        )
        in_window = candidate & (self.window_ticks > 0)
        drift_m = torch.linalg.vector_norm(
            object_in_palm_position - self.object_in_palm_position, dim=-1
        )
        drift_rad = quaternion_geodesic_error_rad(
            object_in_palm_quaternion,
            self.object_in_palm_quaternion,
            validate_quaternion_values=False,
        )
        self.max_drift_m.copy_(
            torch.maximum(
                self.max_drift_m,
                torch.where(in_window, drift_m, torch.zeros_like(drift_m)),
            )
        )
        self.max_drift_rad.copy_(
            torch.maximum(
                self.max_drift_rad,
                torch.where(in_window, drift_rad, torch.zeros_like(drift_rad)),
            )
        )
        start = candidate & (self.window_ticks == 0)
        column = start.unsqueeze(-1)
        self.object_in_palm_position.copy_(
            torch.where(
                column,
                object_in_palm_position.to(self.object_in_palm_position.dtype),
                self.object_in_palm_position,
            )
        )
        self.object_in_palm_quaternion.copy_(
            torch.where(
                column,
                object_in_palm_quaternion.to(self.object_in_palm_quaternion.dtype),
                self.object_in_palm_quaternion,
            )
        )
        self.window_ticks.copy_(
            torch.where(
                candidate,
                torch.where(
                    start, torch.ones_like(self.window_ticks), self.window_ticks + 1
                ),
                torch.zeros_like(self.window_ticks),
            )
        )
        certified = candidate & (self.window_ticks >= self.required_ticks)
        return certified

    def finish(
        self,
        certified: torch.Tensor,
        *,
        errors: torch.Tensor,
        elapsed_s: torch.Tensor,
        latch_each_tick: bool,
        record_hold: bool,
    ) -> None:
        if record_hold:
            fraction = (
                self.window_ticks.to(self.hold_record.dtype) / self.required_ticks
            ).clamp(0.0, 1.0)
            self.hold_record.copy_(torch.maximum(self.hold_record, fraction))
        self.time_s.copy_(torch.where(certified, elapsed_s, self.time_s))
        self.certified_errors.copy_(
            torch.where(
                certified.unsqueeze(-1),
                errors.to(self.certified_errors.dtype),
                self.certified_errors,
            )
        )
        if latch_each_tick:
            self.latched.copy_(certified)
        else:
            self.latched |= certified

    def fraction(self) -> torch.Tensor:
        ticks = self.window_ticks.to(self.time_s.dtype)
        fraction = torch.clamp(ticks / float(self.required_ticks), max=1.0)
        return torch.where(self.latched, torch.ones_like(fraction), fraction)


def live_grasp_in_object_frame(
    tracker: TaskStateTracker,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    object_pose = tracker._asset.data.root_link_pose_w.torch
    palm_pose = tracker._robot.data.body_link_pose_w.torch[
        :, tracker._goal_palm_body_id
    ]
    palm_position_object, palm_quaternion_object = subtract_frame_transforms(
        object_pose[:, :3], object_pose[:, 3:7], palm_pose[:, :3], palm_pose[:, 3:7]
    )
    return (
        palm_position_object,
        palm_quaternion_object,
        select_joints(tracker._robot.data.joint_pos.torch, tracker, "_hand_joint_ids"),
    )


def target_pose_cost_of(
    tracker: TaskStateTracker, palm_position_object, palm_quaternion_object, hand_q
) -> torch.Tensor:
    return normalized_target_pose_cost(
        palm_position_object,
        tracker._final_target_palm_position_object,
        palm_quaternion_object,
        tracker._final_target_palm_quaternion_object,
        hand_q,
        tracker._final_target_hand_q,
        tracker.cfg.certificate.target_pose_cost_position_scale_m,
        tracker.cfg.certificate.target_pose_cost_rotation_scale_rad,
        tracker.certificate.target_hand_scale,
        validate_input_values=False,
        validate_quaternion_values=False,
    )


def final_band_errors(
    tracker: TaskStateTracker,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    reference = tracker.final_band_reference
    if reference is None:
        raise RuntimeError(
            "The Contact critic's progress inputs exist only in the Contact stage."
        )
    errors = reference.errors(
        tracker._asset.data.root_link_pose_w.torch,
        tracker._robot.data.body_link_pose_w.torch[:, tracker._goal_palm_body_id],
        select_joints(tracker._robot.data.joint_pos.torch, tracker, "_hand_joint_ids"),
        tracker._final_target_palm_position_object,
        tracker._final_target_palm_quaternion_object,
        tracker._final_target_hand_q,
    )
    return (*errors, reference.observe(*errors))


def certificate_episode_rows(tracker: TaskStateTracker, ids) -> dict[str, torch.Tensor]:
    certified = tracker.certificate.latched[ids].to(torch.float32)
    best = tracker.certificate.best_target_pose_cost[ids].to(torch.float32)
    seen = torch.isfinite(best)
    rows = {
        "certificate_rate": certified,
        "certificate_time_s_x_rate": tracker.certificate.time_s[ids].to(torch.float32)
        * certified,
        "certificate_max_drift_m": tracker.certificate.max_drift_m[ids].to(
            torch.float32
        ),
        "certificate_max_drift_rad": tracker.certificate.max_drift_rad[ids].to(
            torch.float32
        ),
        "episode_steps": tracker._env.episode_length_buf[ids].to(torch.float32),
        "target_pose_cost_start_of_episode": tracker.certificate.start_target_pose_cost[
            ids
        ].to(torch.float32),
        "best_target_pose_cost_x_seen": torch.where(seen, best, torch.zeros_like(best)),
        "candidate_seen": seen.to(torch.float32),
        "grip_established_rate": tracker.lifecycle.grasp_established[ids].to(
            torch.float32
        ),
        "grip_stable_rate": tracker.lifecycle.physical_grasp_stable_latched[ids].to(
            torch.float32
        ),
    }
    for index, name in enumerate(("position_m", "rotation_rad", "hand_rms_rad")):
        rows[f"certified_{name}_x_rate"] = (
            tracker.certificate.certified_errors[ids, index].to(torch.float32)
            * certified
        )
    return rows


def target_pose_cost(tracker: TaskStateTracker) -> torch.Tensor:
    return target_pose_cost_of(tracker, *live_grasp_in_object_frame(tracker))


def certificate_window_fraction(tracker: TaskStateTracker) -> torch.Tensor:
    if tracker.certificate is None:
        raise ValueError("The completion fraction requires a certificate window.")
    return tracker.certificate.fraction()


def certificate_errors(
    tracker: TaskStateTracker, palm_position_object, palm_quaternion_object, hand_q
):
    hand_error = torch.abs(hand_q - tracker._final_target_hand_q)
    errors = torch.stack(
        (
            torch.linalg.vector_norm(
                palm_position_object - tracker._final_target_palm_position_object,
                dim=-1,
            ),
            quaternion_geodesic_error_rad(
                palm_quaternion_object,
                tracker._final_target_palm_quaternion_object,
                validate_quaternion_values=False,
            ),
            torch.sqrt(torch.mean(torch.square(hand_error), dim=-1)),
        ),
        dim=-1,
    )
    return (errors, hand_error)


def charge_press_until_certified(tracker: TaskStateTracker) -> None:
    if tracker.cfg.object_table_press_cost_rate > 0.0:
        tracker._charge_object_table_press(
            ~(
                tracker.certificate.latched
                | tracker.safety.severe_table_collision_latched
                | tracker.safety.excessive_object_contact_latched
            )
        )


__all__ = [
    "CERTIFICATE_SUCCESS",
    "CertificateWindow",
    "CertificateWindowCfg",
    "certificate_episode_rows",
    "certificate_errors",
    "certificate_window_fraction",
    "charge_press_until_certified",
    "final_band_errors",
    "live_grasp_in_object_frame",
    "target_pose_cost",
    "target_pose_cost_of",
]
