"""The feed-forward bias parts of every hand joint (hand_feedforward_bias.feedforward_bias_parts) in one Warp launch: a
registered fused unit (core/kernels/fused_units.py), called once per physics tick by the hand over-limit meter.

The specification is ``feedforward_bias_parts`` (29 elementwise torch launches); the kernel evaluates the same float32
operations per (environment, joint): torch.maximum / minimum / clamp_min with CUDA's NaN and signed-zero rules
(core/kernels/warp_math.py), the IEEE quotient feedforward / stiffness, the stop margins against ``eps`` rounded to
float32 as PyTorch rounds a Python number. ``eps`` is an argument (FEEDFORWARD_BIAS_STOP_EPS_RAD by default), never
part of the kernel source. Other shapes, devices or dtypes take the torch steps.
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.fused_units import FusedUnit, register
from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    f32,
    torch_clamp_min_t,
    torch_maximum_t,
    torch_minimum_t,
)

from .hand_feedforward_bias import FEEDFORWARD_BIAS_STOP_EPS_RAD, feedforward_bias_parts

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _feedforward_bias_parts_kernel(
    q: wp.array2d(dtype=float),
    lower: wp.array2d(dtype=float),
    upper: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    feedforward: wp.array2d(dtype=float),
    stiffness: wp.array2d(dtype=float),
    hard_lower: wp.array2d(dtype=float),
    hard_upper: wp.array2d(dtype=float),
    eps: float,
    motion: wp.array2d(dtype=float),
    stop: wp.array2d(dtype=float),
):
    n, j = wp.tid()
    qv = q[n, j]
    low = lower[n, j]
    up = upper[n, j]
    z = torch_minimum_t(torch_maximum_t(target[n, j], low), up)
    v = z + feedforward[n, j] / stiffness[n, j]
    motion[n, j] = (torch_minimum_t(torch_clamp_min_t(qv - up, 0.0), torch_clamp_min_t(v - up, 0.0))
                    + torch_minimum_t(torch_clamp_min_t(low - qv, 0.0), torch_clamp_min_t(low - v, 0.0)))
    hard_up = hard_upper[n, j]
    hard_low = hard_lower[n, j]
    upper_stop = float(0.0)
    if qv >= hard_up - eps:
        upper_stop = torch_clamp_min_t(v - torch_maximum_t(qv, hard_up), 0.0)
    lower_stop = float(0.0)
    if qv <= hard_low + eps:
        lower_stop = torch_clamp_min_t(torch_minimum_t(qv, hard_low) - v, 0.0)
    stop[n, j] = upper_stop + lower_stop


_LAUNCHES: dict = {}


def feedforward_bias_parts_fused(q, lower, upper, target, feedforward, stiffness, hard_lower, hard_upper,
                                 eps: float = FEEDFORWARD_BIAS_STOP_EPS_RAD):
    values = (q, lower, upper, target, feedforward, stiffness, hard_lower, hard_upper)
    if not (q.is_cuda and q.ndim == 2 and all(value.shape == q.shape and value.dtype == torch.float32
                                              and value.device == q.device for value in values)):
        return feedforward_bias_parts(q, lower, upper, target, feedforward, stiffness, hard_lower, hard_upper, eps)
    motion, stop = torch.empty_like(q), torch.empty_like(q)
    launch = _LAUNCHES.get(q.device)
    if launch is None:
        launch = _LAUNCHES[q.device] = CachedLaunch(_feedforward_bias_parts_kernel, q.device)
    launch(tuple(q.shape), (*values, f32(eps), motion, stop))
    return motion, stop


FEEDFORWARD_BIAS_PARTS = register(FusedUnit("feedforward_bias_parts", feedforward_bias_parts, feedforward_bias_parts_fused))

__all__ = ["FEEDFORWARD_BIAS_PARTS", "feedforward_bias_parts_fused"]
