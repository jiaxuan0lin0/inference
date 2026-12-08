"""Contact certification, bounded potential, and final-band progress state."""

from __future__ import annotations

import math

import torch
from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    pose_qualified_lift_quality,
)
from manipulation.tasks.functional_grasping.core.task_state.certificate_window import (
    CertificateWindowCfg,
    certificate_episode_rows,
    charge_press_until_certified,
    target_pose_cost,
)
from manipulation.tasks.functional_grasping.core.task_state.contact_certificate import (
    ContactCertificateMixin,
)
from manipulation.tasks.functional_grasping.core.task_state.final_band import (
    FinalBandReference,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    TaskStateCfg,
    TaskStateTracker,
    TickSample,
)

from .potential import POTENTIAL_COLUMNS


def validate_contact_task_state_cfg(cfg) -> None:
    """Validate the Contact certificate and its transition discount."""
    if cfg.certificate is None:
        raise ValueError("Contact requires a certificate window.")
    clearance = cfg.prelift_clearance_m
    if isinstance(clearance, bool) or not math.isfinite(clearance) or clearance <= 0.0:
        raise ValueError("prelift_clearance_m must be finite and positive.")
    for name in ("window_s", "target_pose_cost_position_scale_m", "target_pose_cost_rotation_scale_rad"):
        value = getattr(cfg.certificate, name)
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"certificate.{name} must be finite and positive.")
    discount = cfg.potential_discount
    if isinstance(discount, bool) or not math.isfinite(discount) or not 0.0 < discount <= 1.0:
        raise ValueError("potential_discount must lie in (0, 1].")


class ContactTaskState(ContactCertificateMixin, TaskStateTracker):
    """Certify uninterrupted possession while the hand stays within the table allowance (the certificate and its
    potential: core/task_state/contact_certificate.py, shared with AdjustOnTable's stage 0)."""

    def _init_stage(self, env, dtype: torch.dtype) -> None:
        validate_contact_task_state_cfg(self.cfg)
        self._init_contact_certificate(env, dtype)

    def _after_object_reset_state(self, env, dtype: torch.dtype) -> None:
        cfg = self.cfg
        self.final_band_reference = FinalBandReference(
            env.num_envs, env.device, position_epsilon_m=cfg.final_position_tolerance_m,
            rotation_epsilon_rad=cfg.final_rotation_tolerance_rad,
            hand_rms_epsilon_rad=cfg.final_hand_rms_tolerance_rad,
            hand_joint_epsilon_rad=cfg.final_hand_joint_tolerance_rad, dtype=dtype,
        )

    def _after_approach_records(self) -> None:
        self.certificate.record_start_cost(target_pose_cost(self))

    def _tick(self, sample: TickSample) -> None:
        lift_height_quality = self.touch_lift_height_quality(sample)
        self.lifecycle.update(**self._lifecycle_inputs(
            sample, lift_progress_quality=pose_qualified_lift_quality(
                lift_height_quality, sample.reference.lift_pose_quality
            )
        ))
        # Only the certificate takes reference-finger possession (core tracker; user 11-09 "接触位置我觉得暂时没必要":
        # finger identity only); the possession hold potential and the lifecycle keep physical S2 (gates v2).
        self._update_certificate(sample.possession, certificate_possession=self.current_reference_possession)
        charge_press_until_certified(self)

    def _stage_episode_metrics(self, ids, metrics):
        metrics["Metrics/certificate_rate"] = self.certificate.latched[ids].float().mean()
        rows = certificate_episode_rows(self, ids)
        credit = self.contact_potential_credit.cumulative_reward[ids].to(torch.float32)
        for index, name in enumerate(POTENTIAL_COLUMNS):
            rows[f"{name}_credit"] = credit[:, index]
        return (self._episode_metrics_goal_index[ids], rows)

    def _reset_after_lifecycle(self, ids) -> None:
        self.final_band_reference.reset(ids)

    def _reset_stage(self, ids) -> None:
        self._reset_contact_certificate(ids)

    def goal_pose_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.final_target_pose_errors()


@configclass
class ContactTaskStateCfg(TaskStateCfg):
    class_type: type = ContactTaskState
    certificate: CertificateWindowCfg = CertificateWindowCfg()


__all__ = ["ContactTaskState", "ContactTaskStateCfg", "validate_contact_task_state_cfg"]
