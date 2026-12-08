from __future__ import annotations

import numpy as np
import torch
import warp as wp


def f32(value: float) -> float:
    """``value`` rounded to float32, as PyTorch converts a Python number for a float32 kernel."""
    return float(np.float32(value))


def reciprocal_f32(value: float) -> float:
    """The factor PyTorch multiplies by when a float32 CUDA tensor is divided by the Python number ``value``: the
    reciprocal taken in double precision, then rounded to float32 (``x / d == x * (1.0 / d)`` bit for bit)."""
    return f32(1.0 / value)


@wp.func
def clamp_t(x: float, low: float, high: float):
    """``torch.clamp(x, low, high)``: NaN stays NaN."""
    if wp.isnan(x):
        return x
    y = x
    if y < low:
        y = low
    if y > high:
        y = high
    return y


@wp.func
def clamp_min_t(x: float, low: float):
    """``torch.clamp_min(x, low)``: NaN stays NaN."""
    if wp.isnan(x):
        return x
    if x < low:
        return low
    return x


@wp.func
def nan_to_num_t(x: float, nan: float, posinf: float, neginf: float):
    """``torch.nan_to_num(x, nan, posinf, neginf)``."""
    if wp.isnan(x):
        return nan
    if wp.isinf(x):
        if x > 0.0:
            return posinf
        return neginf
    return x


@wp.func
def maximum_t(a: float, b: float):
    """``torch.maximum(a, b)``: NaN propagates."""
    if wp.isnan(a):
        return a
    if wp.isnan(b):
        return b
    if a > b:
        return a
    return b


@wp.func
def unit_quality_t(x: float):
    """``clamp(nan_to_num(x, nan=0, posinf=1, neginf=0), 0, 1)``: the progress tracker's quality normalization."""
    return clamp_t(nan_to_num_t(x, 0.0, 1.0, 0.0), 0.0, 1.0)


@wp.func
def minimum_t(a: float, b: float):
    """``torch.minimum(a, b)``: NaN propagates."""
    if wp.isnan(a):
        return a
    if wp.isnan(b):
        return b
    if a < b:
        return a
    return b


# PyTorch's CUDA elementwise semantics for the fused tick kernels, signed zeros included (the helpers above order
# zeros arbitrarily; CUDA's fmaxf / fminf, which maximum / minimum / clamp call, put +0 above -0).
@wp.func
def fmax_t(a: float, b: float):
    """CUDA's ``fmaxf`` of two non-NaN values: +0 is above -0."""
    if a == b and a == 0.0:
        return a + b
    if a > b:
        return a
    return b


@wp.func
def fmin_t(a: float, b: float):
    """CUDA's ``fminf`` of two non-NaN values: -0 is below +0. The zero case negates by multiplying with -1: Warp's
    unary minus is ``0 - x``, which maps -0 to +0."""
    if a == b and a == 0.0:
        return ((a * -1.0) + (b * -1.0)) * -1.0
    if a < b:
        return a
    return b


@wp.func
def torch_maximum_t(a: float, b: float):
    """``torch.maximum(a, b)`` on CUDA: a NaN operand propagates, else ``fmaxf``."""
    if wp.isnan(a):
        return a
    if wp.isnan(b):
        return b
    return fmax_t(a, b)


@wp.func
def torch_minimum_t(a: float, b: float):
    """``torch.minimum(a, b)`` on CUDA: a NaN operand propagates, else ``fminf``."""
    if wp.isnan(a):
        return a
    if wp.isnan(b):
        return b
    return fmin_t(a, b)


@wp.func
def torch_clamp_t(x: float, low: float, high: float):
    """``torch.clamp(x, low, high)`` with number bounds on CUDA: NaN stays NaN, else ``fminf(fmaxf(x, low), high)``."""
    if wp.isnan(x):
        return x
    return fmin_t(fmax_t(x, low), high)


@wp.func
def torch_clamp_min_t(x: float, low: float):
    """``torch.clamp_min(x, low)`` with a number bound on CUDA: NaN stays NaN, else ``fmaxf(x, low)``."""
    if wp.isnan(x):
        return x
    return fmax_t(x, low)


@wp.func
def torch_clamp_max_t(x: float, high: float):
    """``torch.clamp_max(x, high)`` with a number bound on CUDA: NaN stays NaN, else ``fminf(x, high)``."""
    if wp.isnan(x):
        return x
    return fmin_t(x, high)


def _wp(tensor: torch.Tensor):
    """A zero-copy Warp view of a CUDA tensor (float32, bool, int32 or int64); Warp arrays keep the tensor's strides,
    so a column of a matrix is read in place."""
    return wp.from_torch(tensor)


def _stream(device: torch.device):
    return wp.stream_from_torch(torch.cuda.current_stream(device))


__all__ = ['f32', 'reciprocal_f32']

