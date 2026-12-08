"""The command filter (kl_b3 study, 2026-11-23): a fixed causal exponential moving average of the policy's per-step
bounded requests at the command interface, one weight w for the hand and the FR3 arm::

    executed_t = w request_t + (1 - w) executed_{t-1}        (torch.lerp(executed_{t-1}, request_t, w))

Filtered are the per-step bounded requests - what is integrated into a held command - never the held commands
themselves: the hand's joint-target request u_q (it moves the held target q*) and its feed-forward request u_f (it
moves the held tau_ff), each with its own state (the two accumulators are never merged: target = position, force =
tau_ff), and the FR3 arm's seven joint-speed requests before the acceleration limiter. Everything downstream - the held
accumulators, the command-range and effort-bound clamps and their discards (the over-limit cost), the arm's
acceleration limiter, windup bound and joint limits - acts on the executed request exactly as it acted on the raw one.
The floating base's palm increments are not filtered.

Why: the smoothing sits outside the network, as SimToolReal, Dex-X and DeXtreme smooth their commands, so the policy's
recurrence does not have to low-pass its own output; the hand / wrist mean high-pass (core/rl/hand_command_smoothness.py)
scores the executed request through the same filter, so its budget does not force the recurrence to low-pass
internally either.

The state is zero (at rest) at every episode start; the AdjustOnTable continuation pool stores it with a frame and a
restore continues the donor's (its codec's ``arm_filter`` / ``hand_filter`` columns); the floating-hand Grasp pool does not
store it, so its restores start the filter at rest (the reset before the restore zeroes it). The actor never observes the
state: its inputs read the held commands. w = 1 executes every request unchanged (bit for bit).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import warp as wp

from manipulation.tensor_rows import fill_rows

wp.set_module_options({"enable_backward": False})

# The executed request's share of this step's request (owner, 2026-11-23): an equal mix with the previous executed one.
COMMAND_EMA_WEIGHT = 0.5
COMMAND_FILTER_KIND = "per_step_bounded_request_ema"


def validate_command_ema_weight(weight) -> float:
    """``weight`` as a float; raises unless it is a finite number in (0, 1]."""
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) \
            or not 0.0 < weight <= 1.0:
        raise ValueError(f"command_ema_weight must be a number in (0, 1]; got {weight!r}")
    return float(weight)


class CommandFilterState:
    """The executed-request filter state of one action term: one (N, width) tensor per request channel (the previous
    executed request, unitless like the bounded request), and the weight. A plain object of the term: only a codec that
    binds its group explicitly (the AdjustOnTable continuation pool) stores it."""

    def __init__(self, num_envs: int, device, weight: float, **widths: int) -> None:
        self.weight = validate_command_ema_weight(weight)
        for name, width in widths.items():
            setattr(self, name, torch.zeros(num_envs, width, device=device))

    def channels(self) -> dict[str, torch.Tensor]:
        return {name: value for name, value in vars(self).items() if isinstance(value, torch.Tensor)}

    def reset(self, ids) -> None:
        """At rest for the environments ``ids`` (an episode start)."""
        for value in self.channels().values():
            fill_rows(value, ids, 0.0)


@wp.kernel
def _replay_forward(requests: wp.array3d(dtype=Any), state: wp.array2d(dtype=Any), valid: wp.array2d(dtype=wp.uint8),
                    weight: Any, complement: Any, small: int, executed: wp.array3d(dtype=Any)):
    """One thread per (window, column): the filter along the window's rows from its state, torch.lerp's two-sided form
    (``small``: weight < 0.5); a row outside the episode leaves it unchanged."""
    n, j = wp.tid()
    current = state[n, j]
    for row in range(requests.shape[1]):
        if valid[n, row] != wp.uint8(0):
            request = requests[n, row, j]
            if small != 0:
                current = current + weight * (request - current)
            else:
                current = request - (request - current) * complement
        executed[n, row, j] = current


@wp.kernel
def _replay_backward(grad: wp.array3d(dtype=Any), valid: wp.array2d(dtype=wp.uint8), weight: Any, complement: Any,
                     zero: Any, grad_requests: wp.array3d(dtype=Any)):
    """The reverse scan: d executed_t / d request_t = w, d executed_t / d executed_(t-1) = 1 - w inside the episode;
    a row outside it passes the gradient on unchanged and receives none."""
    n, j = wp.tid()
    rows = grad.shape[1]
    carry = zero
    for step in range(rows):
        row = rows - 1 - step
        total = grad[n, row, j] + carry
        if valid[n, row] != wp.uint8(0):
            grad_requests[n, row, j] = weight * total
            carry = complement * total
        else:
            grad_requests[n, row, j] = zero
            carry = total


def _launch(kernel, dim, inputs, device: torch.device) -> None:
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None
    wp.launch(kernel, dim=dim, inputs=inputs, device=str(device), stream=stream)


def _scalars(dtype: torch.dtype, weight: float):
    """The weight, 1 - weight and zero in the requests' precision, 1 - weight formed there as torch.lerp forms it."""
    if dtype == torch.float32:
        return wp.float32(weight), wp.float32(float(np.float32(1.0) - np.float32(weight))), wp.float32(0.0)
    if dtype == torch.float64:
        return wp.float64(weight), wp.float64(1.0 - weight), wp.float64(0.0)
    raise TypeError(f"The command-filter replay takes float32 or float64 requests; got {dtype}.")


def _wp(tensor: torch.Tensor):
    return wp.from_torch(tensor, requires_grad=False)


class _ReplayExecutedRequests(torch.autograd.Function):
    @staticmethod
    def forward(ctx, requests, state, valid, weight):
        requests = requests.detach().contiguous()
        flags = valid.contiguous().view(torch.uint8)
        executed = torch.empty_like(requests)
        scaled, complement, _ = _scalars(requests.dtype, weight)
        _launch(_replay_forward, (requests.shape[0], requests.shape[2]),
                [_wp(requests), _wp(state.detach().to(requests.dtype).contiguous()), _wp(flags), scaled, complement,
                 int(weight < 0.5), _wp(executed)], requests.device)
        ctx.save_for_backward(flags)
        ctx.weight = weight
        return executed

    @staticmethod
    def backward(ctx, grad):
        (flags,) = ctx.saved_tensors
        grad = grad.contiguous()
        grad_requests = torch.empty_like(grad)
        _launch(_replay_backward, (grad.shape[0], grad.shape[2]),
                [_wp(grad), _wp(flags), *_scalars(grad.dtype, ctx.weight), _wp(grad_requests)], grad.device)
        return grad_requests, None, None, None


def replay_executed_requests(requests: torch.Tensor, state: torch.Tensor, valid: torch.Tensor,
                             weight: float) -> torch.Tensor:
    """The executed requests of (n, T, J) request windows through the command filter, the high-pass's replay of the
    action terms' recursion: from each window's filter state before its first row ``state`` (n, J; detached), the
    action terms' step ``torch.lerp(executed, request, w)`` per row (its two-sided form) on the rows inside the episode
    (``valid``, (n, T)); a row before the episode does not advance the filter (its executed request is the held state).
    Differentiable in ``requests``: the gradient reaches every earlier request of the window through the filter, none
    the rows before the episode. One Warp kernel over (window, column) each way, no host read."""
    # Warp's runtime at the first replay (idempotent): importing this module (the environment configuration does, for
    # the weight) starts nothing.
    wp.init()
    return _ReplayExecutedRequests.apply(requests, state, valid, validate_command_ema_weight(weight))


def command_filter_contract(weight: float, *, arm: bool) -> dict:
    """The filter's identity in the shared checkpoint contract; ``arm``: the FR3-mounted hand (its arm filtered too)."""
    return {"kind": COMMAND_FILTER_KIND, "weight": validate_command_ema_weight(weight),
            "recursion": "torch_lerp_previous_executed_request_toward_this_request",
            "hand": "bounded_joint_target_and_feedforward_requests_separate_states_before_their_accumulators",
            "arm": "bounded_joint_speed_requests_before_the_acceleration_limiter" if arm else None,
            "floating_base": None if arm else "unfiltered",
            "episode_start": "at_rest",
            "continuation_restore": "the_stored_frame_state" if arm else "at_rest_after_the_reset",
            "actor_input": "none"}


__all__ = ["COMMAND_EMA_WEIGHT", "COMMAND_FILTER_KIND", "CommandFilterState", "command_filter_contract",
           "replay_executed_requests", "validate_command_ema_weight"]
