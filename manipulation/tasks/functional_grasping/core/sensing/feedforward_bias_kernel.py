"""The feed-forward bias parts of one hand joint (hand_feedforward_bias.feedforward_bias_parts) as a Warp function, for
the hand over-limit tick's kernel (hand_over_limit_tick.py), which evaluates it once per (environment, joint) and
physics tick.

The specification is ``feedforward_bias_parts``; the function evaluates the same float32 operations: torch.maximum /
minimum / clamp_min with CUDA's NaN and signed-zero rules (core/kernels/warp_math.py), the IEEE quotient feedforward /
stiffness, the stop margins against ``eps`` (an argument, FEEDFORWARD_BIAS_STOP_EPS_RAD rounded to float32 as PyTorch
rounds a Python number, never part of the source). No contraction (``fuse_fp=False``): IEEE float32 as PyTorch
computes it.
"""

from __future__ import annotations

import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    torch_clamp_min_t,
    torch_maximum_t,
    torch_minimum_t,
)

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def feedforward_bias_parts_t(qv: float, low: float, up: float, target: float, feedforward: float, stiffness: float,
                             hard_low: float, hard_up: float, eps: float):
    """One joint's (a_motion, a_stop) [rad] (hand_feedforward_bias.feedforward_bias_parts' float32 steps)."""
    z = torch_minimum_t(torch_maximum_t(target, low), up)
    v = z + feedforward / stiffness
    motion = (torch_minimum_t(torch_clamp_min_t(qv - up, 0.0), torch_clamp_min_t(v - up, 0.0))
              + torch_minimum_t(torch_clamp_min_t(low - qv, 0.0), torch_clamp_min_t(low - v, 0.0)))
    upper_stop = float(0.0)
    if qv >= hard_up - eps:
        upper_stop = torch_clamp_min_t(v - torch_maximum_t(qv, hard_up), 0.0)
    lower_stop = float(0.0)
    if qv <= hard_low + eps:
        lower_stop = torch_clamp_min_t(torch_minimum_t(qv, hard_low) - v, 0.0)
    return motion, upper_stop + lower_stop


__all__ = ["feedforward_bias_parts_t"]
