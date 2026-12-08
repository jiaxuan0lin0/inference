"""The palm's position metric of the ladder (plan C section 6; the experiment config ``palm_points``).

``"wrist"`` (the default): the palm position error is the distance of the palm body's origin (right_hand_C_MC) from its
reference position in the object frame - the error of every gate, guidance and critic input until 11-25.

``"six"`` (the A-6pt / B-6pt arms): m6 = the largest of six points' Euclidean errors (PLAN_C_v2 9.1 (b), this batch): the
wrist origin and the five palm-fixed joint origins of the fingers, each placed by the palm's current pose against its
place under the reference palm pose (both in the object frame),

    m6 = max_i | R p_i + t - (R* p_i + t*) |,   p_0 = 0 (so m6 >= the wrist's translation error)

with the points PALM_POINTS_M in the right_hand_C_MC frame (the URDF's joint origins; USD the same). The rotation error
stays the wrist's geodesic angle. Wherever a reader takes the tracker's palm position error (target_position_error_m:
the row gates and the latch, C0 / P and the airborne hold, the start geometry, the pose potential, the pool's stored
errors, the critic's final-band progress) it then reads m6; the wrist's distance stays logged
(target_wrist_position_error_m) so a six-point run reports both criteria on the same starts.

One Warp function (six_point_error) evaluates it: inside the fused target-metrics tail on CUDA (no launch of its own; the
wrist arm's m6 for the pool and the logs), and in PalmPointError's launch where a value is needed before the tail (the
six-point arm's target quality) or on the CPU path (Warp's quaternion rotation, float32; a test compares it with a
float64 evaluation of the formula).
"""

from __future__ import annotations

import torch
import warp as wp

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

PALM_POINTS_VALUES = ("wrist", "six")
# The five palm-fixed finger joint origins in the right_hand_C_MC frame [m] (logs/analysis/fr3_ladder_20261125/plan_c/
# palm6_points.txt: right_thumb_CMC_FE, right_index_MCP_FE, right_middle_MCP_FE, right_ring_MCP_FE, right_pinky_CMC);
# the sixth point is the frame's origin.
PALM_POINT_NAMES = ("wrist", "thumb_cmc", "index_mcp", "middle_mcp", "ring_mcp", "pinky_cmc")
PALM_POINTS_M = ((0.0100, 0.0260, 0.0214), (0.0010, 0.0303, 0.0959), (0.0000, 0.0100, 0.0989),
                 (0.0015, -0.0103, 0.0929), (0.01136, -0.0263, 0.0869))
PALM_POINTS_RULE = "max_over_wrist_origin_and_five_palm_fixed_finger_joint_origins_euclidean_object_frame"


def validated_palm_points(value: str) -> str:
    """``value`` if it is one of PALM_POINTS_VALUES."""
    if value not in PALM_POINTS_VALUES:
        raise ValueError(f"palm_points must be one of {PALM_POINTS_VALUES}, got {value!r}")
    return value


@wp.func
def six_point_error(t: wp.vec3, q: wp.quat, t_ref: wp.vec3, q_ref: wp.quat, points: wp.array(dtype=wp.vec3)):
    """m6 of one pose against its reference (the origin and the ``points``; a NaN propagates): the one evaluation every
    caller shares (this module's launch, target_metrics_kernel.py's tail), so their values are the same bits."""
    worst = wp.length(t - t_ref)
    for i in range(points.shape[0]):
        p = points[i]
        distance = wp.length(wp.quat_rotate(q, p) + t - (wp.quat_rotate(q_ref, p) + t_ref))
        if wp.isnan(distance) or distance > worst:
            worst = distance
    return worst


@wp.kernel
def _six_point_error(position: wp.array2d(dtype=float), quaternion: wp.array2d(dtype=float),
                     target_position: wp.array2d(dtype=float), target_quaternion: wp.array2d(dtype=float),
                     points: wp.array(dtype=wp.vec3), error: wp.array(dtype=float)):
    n = wp.tid()
    t = wp.vec3(position[n, 0], position[n, 1], position[n, 2])
    t_ref = wp.vec3(target_position[n, 0], target_position[n, 1], target_position[n, 2])
    q = wp.quat(quaternion[n, 0], quaternion[n, 1], quaternion[n, 2], quaternion[n, 3])
    q_ref = wp.quat(target_quaternion[n, 0], target_quaternion[n, 1], target_quaternion[n, 2], target_quaternion[n, 3])
    error[n] = six_point_error(t, q, t_ref, q_ref, points)


class PalmPointError:
    """m6 of every row given (M, 3) positions and (M, 4) xyzw quaternions in one frame (one launch)."""

    def __init__(self, device) -> None:
        self.device = torch.device(device)
        self.points = torch.tensor(PALM_POINTS_M, dtype=torch.float32, device=self.device)
        self._launch = None
        if self.device.type == "cuda":
            from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

            self._launch = CachedLaunch(_six_point_error, self.device)

    def __call__(self, position: torch.Tensor, quaternion: torch.Tensor, target_position: torch.Tensor,
                 target_quaternion: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """(M,) float32 m6 [m]; written into ``out`` (an (M,) buffer) when given - in place where it is a contiguous
        float32 buffer on the device, else through a float32 result copied into it (its dtype's rounding)."""
        count = position.shape[0]
        direct = (out is not None and out.dtype == torch.float32 and out.device == self.device
                  and out.is_contiguous())
        error = out if direct else torch.empty(count, dtype=torch.float32, device=self.device)
        if count:
            arguments = (*(value.to(self.device, torch.float32).contiguous()
                           for value in (position, quaternion, target_position, target_quaternion)), self.points, error)
            if self._launch is not None:
                self._launch(count, arguments)
            else:
                dtypes = [arg.type.dtype if hasattr(arg.type, "dtype") else None for arg in _six_point_error.adj.args]
                inputs = [wp.from_torch(value, dtype=dtype) for value, dtype in zip(arguments, dtypes)]
                wp.launch(_six_point_error, dim=count, inputs=inputs, device=str(self.device))
        if out is not None and not direct:
            out.copy_(error)
            return out
        return error


__all__ = ["PALM_POINTS_M", "six_point_error", "PALM_POINTS_RULE", "PALM_POINTS_VALUES", "PALM_POINT_NAMES", "PalmPointError",
           "validated_palm_points"]
