"""The table-top Contact certificate and its bounded potential (the Contact stage).

Moved from stages/contact_sapg/task_state.py on 11-10 unchanged, when AdjustOnTable took Contact in as its first course
stage (user 11-10: "contact作为stage0, 然后采用它的晋级规则"; AdjustOnTable's stage 0 was removed with its course, 11-25). The
certificate: reference-finger possession with the hand off the table (its detection force), uninterrupted for the
window (0.2 s), outside an overload. The potential: the four bounded columns of core/mdp/contact_potential.py, sampled
into an AbsolutePotentialCredit with the follower z and the gates G_A (hand off the table, object pressed onto it at
most its weight + the press margin) and G_T (hand off the table, object off the table).

CertificateMixin is the certificate alone; ContactCertificateMixin adds the potential for the Contact stage.
"""

from __future__ import annotations

import torch
from isaaclab.utils.math import subtract_frame_transforms

from manipulation.tensor_rows import fill_rows, row_index

from ..mdp.contact_potential import POTENTIAL_COLUMNS, advance_hold_follower, contact_potential_components
from ..mdp.potential import AbsolutePotentialCredit
from ..sensing.pose_metrics import quaternion_geodesic_error_rad
from .certificate_window import CertificateWindow, certificate_errors, live_grasp_in_object_frame, target_pose_cost_of


class CertificateMixin:
    """A TaskStateTracker part: ``certificate`` (CertificateWindow, the configuration's ``certificate`` window). The owner
    calls ``_init_certificate`` from its ``_init_stage``, ``_advance_certificate`` once per physics tick after the
    lifecycle and ``_reset_certificate`` from its ``_reset_stage``."""

    _certificate_window_kernel_cache = None

    def _init_certificate(self, env, dtype: torch.dtype) -> None:
        self.certificate = CertificateWindow(
            env.num_envs, env.device, dtype, window_s=self.cfg.certificate.window_s, physics_dt=env.physics_dt
        )

    def _reset_certificate(self, ids) -> None:
        self.certificate.reset(row_index(ids))

    def _advance_certificate(self, certificate_possession: torch.Tensor, errors: torch.Tensor, palm_position_object,
                             palm_quaternion_object, hand_q) -> None:
        """One physics tick of the window: a candidate tick is running (no drop, no latch, no overload), certificate
        possession and the hand off the table; ``errors`` (N, 3) the final-target errors certificate_errors gives, the
        grasp in the object frame from live_grasp_in_object_frame."""
        window = self.certificate
        window_kernel = self._certificate_window_kernel()
        if window_kernel is not None:
            object_pose = self._asset.data.root_link_pose_w.torch
            palm_pose = self._robot.data.body_link_pose_w.torch[:, self._goal_palm_body_id]
            object_in_palm_position, object_in_palm_quaternion = subtract_frame_transforms(
                palm_pose[:, :3], palm_pose[:, 3:7], object_pose[:, :3], object_pose[:, 3:7]
            )
            window_kernel(
                possession=certificate_possession, errors=errors,
                target_pose_cost=target_pose_cost_of(self, palm_position_object, palm_quaternion_object, hand_q),
                object_in_palm_position=object_in_palm_position, object_in_palm_quaternion=object_in_palm_quaternion,
                drift_m=torch.linalg.vector_norm(object_in_palm_position - window.object_in_palm_position, dim=-1),
                drift_rad=quaternion_geodesic_error_rad(
                    object_in_palm_quaternion, window.object_in_palm_quaternion, validate_quaternion_values=False
                ),
            )
            return
        running = ~(
            self.lifecycle.drop_latched | window.latched
            | self.safety.severe_table_collision_latched | self.safety.excessive_object_contact_latched
        )
        candidate = running & certificate_possession & ~self.safety.current_table_contacting
        object_pose = self._asset.data.root_link_pose_w.torch
        palm_pose = self._robot.data.body_link_pose_w.torch[:, self._goal_palm_body_id]
        certified = window.advance(
            candidate,
            target_pose_cost=target_pose_cost_of(self, palm_position_object, palm_quaternion_object, hand_q),
            object_pose_w=object_pose, palm_pose_w=palm_pose,
        )
        elapsed_s = self._env.episode_length_buf.to(window.time_s.dtype) * self._env.step_dt
        window.finish(certified, errors=errors, elapsed_s=elapsed_s, latch_each_tick=False, record_hold=False)

    def _certificate_window_kernel(self):
        kernel = self._certificate_window_kernel_cache
        if kernel is None and self._fused_tick_kernels and self.certificate.latched.is_cuda:
            from .certificate_kernel import CertificateWindowKernel

            kernel = self._certificate_window_kernel_cache = CertificateWindowKernel(self)
        return kernel


class ContactCertificateMixin(CertificateMixin):
    """The Contact stage's part: the certificate (CertificateMixin) with ``contact_potential_credit`` and the follower /
    gates ``possession_follower``, ``table_load_gate``, ``airborne_gate``. The owner calls ``_init_contact_certificate``
    from its ``_init_stage``, ``_update_certificate`` once per physics tick after the lifecycle and
    ``_reset_contact_certificate`` from its ``_reset_stage``."""

    def _init_contact_certificate(self, env, dtype: torch.dtype) -> None:
        cfg = self.cfg
        self.possession_follower = torch.zeros_like(self.object_clearance_m)
        self.table_load_gate = torch.zeros_like(self.object_table_contacting)
        self.airborne_gate = torch.zeros_like(self.object_table_contacting)
        self.contact_potential_credit = AbsolutePotentialCredit(
            env.num_envs, env.device, discount=cfg.potential_discount, components=len(POTENTIAL_COLUMNS)
        )
        self._init_certificate(env, dtype)

    def _reset_contact_certificate(self, ids) -> None:
        ids = row_index(ids)
        for name in ("possession_follower", "table_load_gate", "airborne_gate"):
            fill_rows(getattr(self, name), ids, 0)
        self._reset_certificate(ids)
        self.contact_potential_credit.reset(ids)

    def _update_certificate(self, possession: torch.Tensor, *, certificate_possession: torch.Tensor,
                            sample_clearance: bool = True) -> None:
        """possession: physical S2 (the hold potential); certificate_possession: the certificate's requirement;
        sample_clearance=False when the owner already sampled the object's clearance this physics tick."""
        if sample_clearance:
            self._sample_object_clearance()
        palm_position_object, palm_quaternion_object, hand_q = live_grasp_in_object_frame(self)
        errors, hand_error = certificate_errors(self, palm_position_object, palm_quaternion_object, hand_q)
        self._sample_contact_potential(possession, errors[:, 0], errors[:, 1], hand_error)
        self._advance_certificate(certificate_possession, errors, palm_position_object, palm_quaternion_object, hand_q)

    def _sample_contact_potential(self, possession, position_error_m, rotation_error_rad, hand_error_rad) -> None:
        failed = self.safety.severe_table_collision_latched | self.safety.excessive_object_contact_latched
        hand_clear = ~self.safety.current_table_contacting & ~failed
        self.possession_follower.copy_(
            advance_hold_follower(self.possession_follower, possession, self._env.physics_dt)
        )
        self.table_load_gate.copy_(hand_clear & (
            self.object_table_contact_force_n <= self._object_weight_n() + self.cfg.object_table_press_allowance_n
        ))
        self.airborne_gate.copy_(hand_clear & ~self.object_table_contacting)
        running, terminal = contact_potential_components(
            position_error_m, rotation_error_rad, hand_error_rad, self.possession_follower, possession,
            self.object_clearance_m, self.table_load_gate, self.airborne_gate,
        )
        self.contact_potential_credit.sample(running, gate=~failed, terminal_potential=terminal)


__all__ = ["CertificateMixin", "ContactCertificateMixin"]
