from __future__ import annotations

from typing import TYPE_CHECKING

import torch

"""Reusable contact and grasp signals for the floating-hand task."""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def contact_partner_force_magnitudes(
    env: ManagerBasedRLEnv,
    sensor_names: tuple[str, ...],
) -> torch.Tensor:
    """Return per-sensor normal-force magnitudes for every filtered partner.

    The result has shape ``(num_envs, num_sensors, num_partners)``. Magnitudes
    are reduced within each sensed body before sensors are stacked, so forces
    from distinct hand bodies cannot cancel one another as vectors.
    """

    if not sensor_names:
        raise ValueError("At least one filtered contact sensor is required.")

    sensor_forces: list[torch.Tensor] = []
    expected_partner_count: int | None = None
    for sensor_name in sensor_names:
        sensor = env.scene[sensor_name]
        data = sensor.data
        if data.force_matrix_w is None:
            raise RuntimeError(
                f"Contact sensor {sensor.cfg.prim_path!r} must track filtered forces."
            )
        forces_w = data.force_matrix_w.torch
        if forces_w.ndim != 4 or forces_w.shape[0] != env.num_envs:
            raise RuntimeError(
                "Filtered contact forces must have shape "
                f"(N, B, P, 3); got {tuple(forces_w.shape)} for {sensor_name!r}."
            )
        if forces_w.shape[-1] != 3:
            raise RuntimeError(
                "Contact force vectors must have three components; got "
                f"{forces_w.shape[-1]} for {sensor_name!r}."
            )
        partner_count = int(forces_w.shape[-2])
        if expected_partner_count is None:
            expected_partner_count = partner_count
        elif partner_count != expected_partner_count:
            raise RuntimeError("Filtered contact sensors have different partner counts.")
        sensor_forces.append(
            torch.linalg.vector_norm(forces_w, dim=-1).sum(dim=1)
        )
    return torch.stack(sensor_forces, dim=1)


__all__ = ['contact_partner_force_magnitudes']

