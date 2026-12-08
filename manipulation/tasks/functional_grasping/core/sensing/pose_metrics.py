from __future__ import annotations

import math
from numbers import Real

import torch
from isaaclab.utils.math import quat_conjugate, quat_mul

"""Shared reference-pose metrics for physics state and reward terms."""


_TARGET_HAND_DOF = 22


def _batched_float_tensor(
    name: str,
    value: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Validate one live, batched floating-point tensor."""

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if value.ndim != 2 or value.shape[1] != width:
        raise ValueError(
            f"{name} must have shape (N, {width}), got {tuple(value.shape)}."
        )
    if not value.dtype.is_floating_point:
        raise ValueError(f"{name} must use a floating dtype.")
    return value


def _broadcast_float_target(
    name: str,
    value: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Validate and broadcast one fixed or per-environment target tensor."""

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if not value.dtype.is_floating_point:
        raise ValueError(f"{name} must use a floating dtype.")
    width = reference.shape[1]
    if value.ndim == 1 and value.shape[0] == width:
        target = value.unsqueeze(0).expand(reference.shape[0], -1)
    elif value.ndim == 2 and value.shape == reference.shape:
        target = value
    else:
        raise ValueError(
            f"{name} must have shape ({width},) or {tuple(reference.shape)}, "
            f"got {tuple(value.shape)}."
        )
    return target.to(device=reference.device, dtype=reference.dtype)


def _validate_quaternion_norm_tolerance(value: float) -> float:
    """Return a validated unit-quaternion norm tolerance."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            "quaternion_norm_tolerance must be a finite non-negative number."
        )
    tolerance = float(value)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            "quaternion_norm_tolerance must be a finite non-negative number."
        )
    return tolerance


def quaternion_geodesic_error_rad(
    quaternion_xyzw: torch.Tensor,
    target_quaternion_xyzw: torch.Tensor,
    *,
    validate_quaternion_values: bool = True,
    quaternion_norm_tolerance: float = 1.0e-4,
) -> torch.Tensor:
    """Return the shortest geodesic rotation error in radians.

    Both quaternion arguments use ``(x, y, z, w)`` order. The live quaternion
    must have shape ``(N, 4)``; the target may have shape ``(4,)`` or
    ``(N, 4)``. Quaternion sign is immaterial, so ``q`` and ``-q`` produce zero
    error. The returned angle lies in ``[0, pi]`` and has shape ``(N,)``.

    Set ``validate_quaternion_values=False`` only after the caller has validated
    persistent targets and trusts the live simulator state. Shape and dtype
    checks remain active either way.
    """

    quaternion = _batched_float_tensor("quaternion_xyzw", quaternion_xyzw, 4)
    target = _broadcast_float_target(
        "target_quaternion_xyzw",
        target_quaternion_xyzw,
        quaternion,
    )
    tolerance = _validate_quaternion_norm_tolerance(quaternion_norm_tolerance)
    quaternion_norm = torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    target_norm = torch.linalg.vector_norm(target, dim=-1, keepdim=True)
    if validate_quaternion_values:
        valid = (
            torch.isfinite(quaternion).all()
            & torch.isfinite(target).all()
            & torch.isfinite(quaternion_norm).all()
            & torch.isfinite(target_norm).all()
            & torch.all(torch.abs(quaternion_norm - 1.0) <= tolerance)
            & torch.all(torch.abs(target_norm - 1.0) <= tolerance)
        )
        if not valid.item():
            raise ValueError(
                "Quaternion values must be finite and unit length within "
                f"quaternion_norm_tolerance={tolerance}."
            )

    # Normalize even validated inputs so small representational drift cannot
    # push the result outside [0, pi]. The clamp only affects callers that have
    # explicitly disabled value validation and supplied a degenerate quaternion.
    minimum_norm = torch.finfo(quaternion.dtype).tiny
    quaternion = quaternion / torch.clamp_min(quaternion_norm, minimum_norm)
    target = target / torch.clamp_min(target_norm, minimum_norm)
    relative = quat_mul(target, quat_conjugate(quaternion))
    sin_half_angle = torch.linalg.vector_norm(relative[:, :3], dim=-1)
    cos_half_angle = torch.abs(relative[:, 3])
    return 2.0 * torch.atan2(sin_half_angle, cos_half_angle)


def pseudo_huber_cost(
    normalized_error: torch.Tensor,
    *,
    validate_error_values: bool = True,
) -> torch.Tensor:
    r"""Apply the unit-delta pseudo-Huber cost without a tolerance dead zone.

    The elementwise function is ``sqrt(1 + x^2) - 1``. It is evaluated through
    an algebraically equivalent rationalized form that remains finite for the
    largest finite value of a floating dtype. Mathematically every non-zero
    input has positive cost; no explicit interval around zero is ignored.
    """

    if not isinstance(normalized_error, torch.Tensor):
        raise TypeError("normalized_error must be a torch.Tensor.")
    if not normalized_error.dtype.is_floating_point:
        raise ValueError("normalized_error must use a floating dtype.")
    if validate_error_values and not torch.isfinite(normalized_error).all().item():
        raise ValueError("normalized_error values must be finite.")
    absolute_error = torch.abs(normalized_error)
    hypotenuse = torch.hypot(absolute_error, torch.ones_like(absolute_error))
    return absolute_error * (absolute_error / (hypotenuse + 1.0))


def _positive_scale_for_dtype(
    name: str,
    value: float,
    dtype: torch.dtype,
) -> float:
    """Validate a scalar normalization scale for the live tensor dtype."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite, strictly positive number.")
    scale = float(value)
    if not math.isfinite(scale) or scale <= 0.0 or scale < torch.finfo(dtype).tiny:
        raise ValueError(
            f"{name} must be finite, strictly positive, and representable in {dtype}."
        )
    return scale


def _positive_pose_scale(
    name: str,
    value: float | torch.Tensor,
    reference: torch.Tensor,
    *,
    validate_values: bool,
) -> float | torch.Tensor:
    """Accept one fixed scale or one frozen scale per environment.

    Shape and dtype checks do not synchronize the device. Physics-rate callers
    can skip tensor value checks after validating their episode scales at reset.
    """

    if not isinstance(value, torch.Tensor):
        return _positive_scale_for_dtype(name, value, reference.dtype)
    if value.ndim != 0 and tuple(value.shape) != (reference.shape[0],):
        raise ValueError(
            f"{name} must be a scalar or have shape ({reference.shape[0]},), "
            f"got {tuple(value.shape)}."
        )
    if not value.dtype.is_floating_point:
        raise ValueError(f"{name} must use a floating dtype.")
    scale = value.to(device=reference.device, dtype=reference.dtype)
    if validate_values and not torch.all(torch.isfinite(scale) & (scale > 0.0)).item():
        raise ValueError(f"{name} values must be finite and strictly positive.")
    return scale


def normalized_target_pose_cost(
    palm_position_m: torch.Tensor,
    target_palm_position_m: torch.Tensor,
    palm_quaternion_xyzw: torch.Tensor,
    target_palm_quaternion_xyzw: torch.Tensor,
    hand_q_rad: torch.Tensor,
    target_hand_q_rad: torch.Tensor,
    position_scale_m: float | torch.Tensor,
    rotation_scale_rad: float | torch.Tensor,
    hand_joint_scale_rad: torch.Tensor,
    *,
    validate_input_values: bool = True,
    validate_quaternion_values: bool = True,
    quaternion_norm_tolerance: float = 1.0e-4,
) -> torch.Tensor:
    r"""Return a dead-zone-free normalized SE(3)-plus-hand target cost.

    Live tensors must have shapes ``(N, 3)``, ``(N, 4)``, and ``(N, 22)``.
    Each target may be one fixed vector or a matching batched tensor. Palm poses
    must be expressed in the same frame, and all quaternions use ``xyzw`` order.
    ``hand_joint_scale_rad`` must contain 22 positive normalization scales.
    Position and rotation scales may be numbers, scalar floating tensors, or
    floating tensors of shape ``(N,)`` for per-environment normalization. Scale
    tensors are converted to the live pose dtype and device.

    With ``PH`` denoting :func:`pseudo_huber_cost`, the aggregate is::

        PH(||p - p*|| / s_p)
        + PH(geodesic(q, q*) / s_R)
        + mean(PH(abs(q_hand - q_hand*) / s_hand))
        + max(PH(abs(q_hand - q_hand*) / s_hand))

    The scales control reward sensitivity only; they do not create an accepted
    tolerance region. Cost is zero only at the unique full target pose.
    """

    se3_cost, hand_cost = normalized_target_pose_cost_components(
        palm_position_m,
        target_palm_position_m,
        palm_quaternion_xyzw,
        target_palm_quaternion_xyzw,
        hand_q_rad,
        target_hand_q_rad,
        position_scale_m,
        rotation_scale_rad,
        hand_joint_scale_rad,
        validate_input_values=validate_input_values,
        validate_quaternion_values=validate_quaternion_values,
        quaternion_norm_tolerance=quaternion_norm_tolerance,
    )
    return se3_cost + hand_cost


def normalized_target_pose_cost_components(
    palm_position_m: torch.Tensor,
    target_palm_position_m: torch.Tensor,
    palm_quaternion_xyzw: torch.Tensor,
    target_palm_quaternion_xyzw: torch.Tensor,
    hand_q_rad: torch.Tensor,
    target_hand_q_rad: torch.Tensor,
    position_scale_m: float | torch.Tensor,
    rotation_scale_rad: float | torch.Tensor,
    hand_joint_scale_rad: torch.Tensor,
    *,
    hand_max_weight: float = 1.0,
    validate_input_values: bool = True,
    validate_quaternion_values: bool = True,
    quaternion_norm_tolerance: float = 1.0e-4,
    position_error_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return independent normalized SE(3) and hand target costs.

    ``position_error_m`` (N,): the palm position error the translation cost reads when the caller's palm metric is not
    the origin's distance (AdjustOnTable's six-point m6, stages/adjustontable/palm_points.py); None the distance.

    Inputs and validation match :func:`normalized_target_pose_cost`. The first
    component sums pseudo-Huber translation and one geodesic rotation cost;
    it does not depend on the hand joints. The second combines the mean joint
    cost with ``hand_max_weight`` times its maximum. The weight must be finite
    and non-negative; one preserves the original aggregate cost.

    Keeping the components separate lets callers shape pose progress without
    diminishing its sensitivity during temporary departures from the final
    hand shape, while retaining independent endpoint acceptance tests.
    """

    if (
        isinstance(hand_max_weight, bool)
        or not isinstance(hand_max_weight, Real)
        or not math.isfinite(hand_max_weight)
        or hand_max_weight < 0.0
    ):
        raise ValueError("hand_max_weight must be a finite non-negative number.")
    hand_max_weight = float(hand_max_weight)

    position = _batched_float_tensor("palm_position_m", palm_position_m, 3)
    quaternion = _batched_float_tensor("palm_quaternion_xyzw", palm_quaternion_xyzw, 4)
    hand_q = _batched_float_tensor("hand_q_rad", hand_q_rad, _TARGET_HAND_DOF)
    if quaternion.shape[0] != position.shape[0] or hand_q.shape[0] != position.shape[0]:
        raise ValueError("Live palm and hand tensors must have the same batch size.")
    if quaternion.device != position.device or hand_q.device != position.device:
        raise ValueError("Live palm and hand tensors must be on the same device.")
    if quaternion.dtype != position.dtype or hand_q.dtype != position.dtype:
        raise ValueError("Live palm and hand tensors must use the same floating dtype.")

    target_position = _broadcast_float_target(
        "target_palm_position_m", target_palm_position_m, position
    )
    target_quaternion = _broadcast_float_target(
        "target_palm_quaternion_xyzw", target_palm_quaternion_xyzw, quaternion
    )
    target_hand_q = _broadcast_float_target(
        "target_hand_q_rad", target_hand_q_rad, hand_q
    )
    if not isinstance(hand_joint_scale_rad, torch.Tensor):
        raise TypeError("hand_joint_scale_rad must be a torch.Tensor.")
    if (
        hand_joint_scale_rad.ndim != 1
        or hand_joint_scale_rad.shape[0] != _TARGET_HAND_DOF
    ):
        raise ValueError(
            f"hand_joint_scale_rad must have shape ({_TARGET_HAND_DOF},)."
        )
    if not hand_joint_scale_rad.dtype.is_floating_point:
        raise ValueError("hand_joint_scale_rad must use a floating dtype.")
    hand_scale = hand_joint_scale_rad.to(device=hand_q.device, dtype=hand_q.dtype)
    position_scale = _positive_pose_scale(
        "position_scale_m", position_scale_m, position,
        validate_values=validate_input_values,
    )
    rotation_scale = _positive_pose_scale(
        "rotation_scale_rad", rotation_scale_rad, position,
        validate_values=validate_input_values,
    )

    if validate_input_values:
        values_are_finite = torch.stack(
            tuple(
                torch.isfinite(value).all()
                for value in (
                    position,
                    target_position,
                    quaternion,
                    target_quaternion,
                    hand_q,
                    target_hand_q,
                    hand_scale,
                )
            )
        ).all()
        if not values_are_finite.item():
            raise ValueError(
                "Target-pose inputs and scales must contain only finite values."
            )
        if not torch.all(hand_scale > 0.0).item():
            raise ValueError(
                "hand_joint_scale_rad values must be finite and strictly positive."
            )

    maximum_normalized_error = torch.finfo(position.dtype).max / 8.0
    if position_error_m is None:
        position_error_m = torch.linalg.vector_norm(
            position - target_position,
            dim=-1,
        )
    else:
        position_error_m = position_error_m.to(position.dtype)
    normalized_position_error = torch.clamp(
        position_error_m / position_scale,
        max=maximum_normalized_error,
    )
    rotation_error_rad = quaternion_geodesic_error_rad(
        quaternion,
        target_quaternion,
        validate_quaternion_values=validate_quaternion_values,
        quaternion_norm_tolerance=quaternion_norm_tolerance,
    )
    normalized_rotation_error = torch.clamp(
        rotation_error_rad / rotation_scale,
        max=maximum_normalized_error,
    )
    normalized_hand_error = torch.clamp(
        torch.abs(hand_q - target_hand_q) / hand_scale,
        max=maximum_normalized_error,
    )

    position_cost = pseudo_huber_cost(
        normalized_position_error,
        validate_error_values=False,
    )
    rotation_cost = pseudo_huber_cost(
        normalized_rotation_error,
        validate_error_values=False,
    )
    hand_element_cost = pseudo_huber_cost(
        normalized_hand_error,
        validate_error_values=False,
    )
    return (
        position_cost + rotation_cost,
        torch.mean(hand_element_cost, dim=-1)
        + hand_max_weight * torch.amax(hand_element_cost, dim=-1),
    )


def normalized_target_pose_quality(
    palm_position_m: torch.Tensor,
    target_palm_position_m: torch.Tensor,
    palm_quaternion_xyzw: torch.Tensor,
    target_palm_quaternion_xyzw: torch.Tensor,
    hand_q_rad: torch.Tensor,
    target_hand_q_rad: torch.Tensor,
    position_scale_m: float | torch.Tensor,
    rotation_scale_rad: float | torch.Tensor,
    hand_joint_scale_rad: torch.Tensor,
    *,
    validate_input_values: bool = True,
    validate_quaternion_values: bool = True,
    quaternion_norm_tolerance: float = 1.0e-4,
) -> torch.Tensor:
    """Return ``1 / (1 + cost)`` for the unique normalized full target pose."""

    return torch.reciprocal(
        1.0
        + normalized_target_pose_cost(
            palm_position_m,
            target_palm_position_m,
            palm_quaternion_xyzw,
            target_palm_quaternion_xyzw,
            hand_q_rad,
            target_hand_q_rad,
            position_scale_m,
            rotation_scale_rad,
            hand_joint_scale_rad,
            validate_input_values=validate_input_values,
            validate_quaternion_values=validate_quaternion_values,
            quaternion_norm_tolerance=quaternion_norm_tolerance,
        )
    )


def _quat_multiply_xyzw_1d(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return the Hamilton product of two one-dimensional XYZW quaternions."""

    x1, y1, z1, w1 = first.unbind()
    x2, y2, z2, w2 = second.unbind()
    return torch.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )
    )


def proximity_blend(
    position_error_m: torch.Tensor,
    activation_start_m: float,
    activation_full_m: float,
) -> torch.Tensor:
    """Smoothly map reference distance to a blend in ``[0, 1]``."""

    if not 0.0 <= activation_full_m < activation_start_m:
        raise ValueError(
            "Reference activation distances must satisfy "
            "0 <= activation_full_m < activation_start_m."
        )
    progress = torch.clamp(
        (activation_start_m - position_error_m)
        / (activation_start_m - activation_full_m),
        min=0.0,
        max=1.0,
    )
    return progress.square() * (3.0 - 2.0 * progress)


def reference_band_raw_cost(
    hand_q: torch.Tensor,
    target_hand_q: torch.Tensor,
    joint_tolerance_rad: torch.Tensor,
    *,
    validate_tolerance_values: bool = True,
) -> torch.Tensor:
    """Return the unbounded Huber cost outside a per-joint tolerance band.

    Each normalized excess is ``u = relu(abs(q - q_ref) / tolerance - 1)``.
    The unit-delta Huber values are aggregated as ``mean(h) + max(h)`` so a
    single badly misplaced joint cannot disappear in the hand-wide mean.
    """

    if hand_q.ndim != 2:
        raise ValueError("hand_q must have shape (N, H).")
    if not hand_q.dtype.is_floating_point:
        raise ValueError("hand_q must use a floating dtype.")
    if not target_hand_q.dtype.is_floating_point:
        raise ValueError("target_hand_q must use a floating dtype.")
    if target_hand_q.shape[-1] != hand_q.shape[-1]:
        raise ValueError("target_hand_q size does not match hand_q.")
    if joint_tolerance_rad.ndim != 1 or joint_tolerance_rad.shape[0] != hand_q.shape[1]:
        raise ValueError("joint_tolerance_rad must have shape (H,) matching hand_q.")
    if not joint_tolerance_rad.dtype.is_floating_point:
        raise ValueError("joint_tolerance_rad must use a floating dtype.")
    target = target_hand_q.to(device=hand_q.device, dtype=hand_q.dtype)
    tolerance = joint_tolerance_rad.to(device=hand_q.device, dtype=hand_q.dtype)
    if (
        validate_tolerance_values
        and not torch.all(torch.isfinite(tolerance) & (tolerance > 0.0)).item()
    ):
        raise ValueError(
            "joint_tolerance_rad values must be finite and strictly positive."
        )
    # Clamp only at the dtype's representational boundary. This keeps finite
    # inputs finite when a very large error divided by a small tolerance would
    # otherwise overflow; ordinary robot joint errors are many orders below it.
    maximum_normalized_excess = torch.finfo(hand_q.dtype).max / 4.0
    normalized_excess = torch.clamp(
        torch.relu(torch.abs(hand_q - target) / tolerance - 1.0),
        max=maximum_normalized_excess,
    )
    # This is algebraically the unit-delta Huber function, but unlike a direct
    # torch.where it never squares the unselected, arbitrarily large branch.
    quadratic_excess = torch.clamp(normalized_excess, max=1.0)
    huber_cost = 0.5 * torch.square(quadratic_excess) + torch.relu(
        normalized_excess - 1.0
    )
    # Divide before summation so the mean itself cannot overflow when every
    # joint is at the representational clamp above.
    mean_cost = torch.sum(huber_cost / hand_q.shape[1], dim=-1)
    return mean_cost + torch.amax(huber_cost, dim=-1)


def reference_band_quality(
    hand_q: torch.Tensor,
    target_hand_q: torch.Tensor,
    joint_tolerance_rad: torch.Tensor,
    *,
    validate_tolerance_values: bool = True,
) -> torch.Tensor:
    """Return ``1 / (1 + C_raw)`` for the tolerance-banded hand pose."""

    return torch.reciprocal(
        1.0
        + reference_band_raw_cost(
            hand_q,
            target_hand_q,
            joint_tolerance_rad,
            validate_tolerance_values=validate_tolerance_values,
        )
    )


def reference_band_satisfied(
    hand_q: torch.Tensor,
    target_hand_q: torch.Tensor,
    joint_tolerance_rad: torch.Tensor,
    *,
    validate_tolerance_values: bool = True,
) -> torch.Tensor:
    """Return whether every hand joint lies inside its reference tolerance.

    Lift/Approach retain this boolean for diagnostics, while their functional
    success uses contact retention and lift height. Continuous reference quality
    shapes their rewards and qualifies the Contact/Grasp curriculum stages.
    """

    if hand_q.ndim != 2:
        raise ValueError("hand_q must have shape (N, H).")
    if not hand_q.dtype.is_floating_point:
        raise ValueError("hand_q must use a floating dtype.")
    if not target_hand_q.dtype.is_floating_point:
        raise ValueError("target_hand_q must use a floating dtype.")
    if target_hand_q.shape[-1] != hand_q.shape[-1]:
        raise ValueError("target_hand_q size does not match hand_q.")
    if joint_tolerance_rad.ndim != 1 or joint_tolerance_rad.shape[0] != hand_q.shape[1]:
        raise ValueError("joint_tolerance_rad must have shape (H,) matching hand_q.")
    if not joint_tolerance_rad.dtype.is_floating_point:
        raise ValueError("joint_tolerance_rad must use a floating dtype.")
    target = target_hand_q.to(device=hand_q.device, dtype=hand_q.dtype)
    tolerance = joint_tolerance_rad.to(device=hand_q.device, dtype=hand_q.dtype)
    if (
        validate_tolerance_values
        and not torch.all(torch.isfinite(tolerance) & (tolerance > 0.0)).item()
    ):
        raise ValueError(
            "joint_tolerance_rad values must be finite and strictly positive."
        )
    return torch.all(torch.abs(hand_q - target) <= tolerance, dim=-1)


def pose_qualified_contact_quality(
    raw_reference_blend: torch.Tensor,
    hand_pose_quality: torch.Tensor,
) -> torch.Tensor:
    """Return ``g_contact = alpha_raw(d) * g_q`` for the same physics tick."""

    if raw_reference_blend.shape != hand_pose_quality.shape:
        raise ValueError(
            "raw_reference_blend and hand_pose_quality must have matching shapes."
        )
    return torch.clamp(raw_reference_blend, 0.0, 1.0) * torch.clamp(
        hand_pose_quality, 0.0, 1.0
    )


def pose_qualified_lift_quality(
    height_quality: torch.Tensor,
    pose_quality: torch.Tensor,
) -> torch.Tensor:
    """Return height quality times aggregate pose quality."""

    if height_quality.shape != pose_quality.shape:
        raise ValueError("Height and pose quality tensors must have matching shapes.")
    return torch.clamp(height_quality, 0.0, 1.0) * torch.clamp(pose_quality, 0.0, 1.0)


def effective_reference_blend(
    raw_blend: torch.Tensor,
    pose_gate_latched: torch.Tensor,
) -> torch.Tensor:
    """Keep reference guidance fully active after the contact gate latches."""

    if raw_blend.shape != pose_gate_latched.shape:
        raise ValueError("raw_blend and pose_gate_latched must have matching shapes.")
    if pose_gate_latched.dtype != torch.bool:
        raise ValueError("pose_gate_latched must be boolean.")
    return torch.maximum(raw_blend, pose_gate_latched.to(dtype=raw_blend.dtype))


__all__ = ['effective_reference_blend', 'normalized_target_pose_cost', 'normalized_target_pose_cost_components', 'normalized_target_pose_quality', 'pose_qualified_contact_quality', 'pose_qualified_lift_quality', 'proximity_blend', 'pseudo_huber_cost', 'quaternion_geodesic_error_rad', 'reference_band_quality', 'reference_band_raw_cost', 'reference_band_satisfied']

