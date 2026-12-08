"""Cooperative CUDA FISTA: one program keeps an axis solve's coefficients on chip.

The objectives, momentum sequence, iteration counts and per-part simplex projections
are the same as the Warp/CPU references. Only the reduction order changes. No
coefficient scratch array is read from or written to global memory per iteration.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _nonnegative(W, Keep, Step, Factors, Warm, Out, M: tl.constexpr,
                 ITERATIONS: tl.constexpr, REGULARIZATION: tl.constexpr,
                 HAS_WARM: tl.constexpr, BLOCK: tl.constexpr):
    env = tl.program_id(0)
    axis = tl.program_id(1)
    m = tl.arange(0, BLOCK)
    keep = tl.load(Keep + env * M + m, m < M, other=0)
    base = W + env * 6 * M + m
    w0 = tl.load(base, m < M, other=0.)
    w1 = tl.load(base + M, m < M, other=0.)
    w2 = tl.load(base + 2 * M, m < M, other=0.)
    w3 = tl.load(base + 3 * M, m < M, other=0.)
    w4 = tl.load(base + 4 * M, m < M, other=0.)
    w5 = tl.load(base + 5 * M, m < M, other=0.)
    lam = tl.full((BLOCK,), 0., tl.float32)
    if HAS_WARM:
        lam = tl.load(Warm + (env * 12 + axis) * M + m, m < M, other=0.)
        lam = tl.where((lam == lam) & (tl.abs(lam) != float('inf')) & keep,
                       tl.maximum(lam, 0.), 0.)
    # Distinct initial IR values are required for Triton 3.5/3.6 loop carries.
    # Removing +0 silently freezes previous: github.com/triton-lang/triton/issues/12104.
    previous = lam + 0.
    sign = 1. - 2. * (axis % 2)
    target_column = tl.where(axis // 2 == 0, w0, tl.where(axis // 2 == 1, w1,
                    tl.where(axis // 2 == 2, w2, tl.where(axis // 2 == 3, w3,
                    tl.where(axis // 2 == 4, w4, w5))))) * sign
    step = tl.load(Step + env)
    if tl.sum(keep.to(tl.int32), 0) > 0:
        for k in range(ITERATIONS):
            beta = tl.load(Factors + k)
            y = lam + beta * (lam - previous)
            v0, v1, v2 = tl.sum(y * w0, 0), tl.sum(y * w1, 0), tl.sum(y * w2, 0)
            v3, v4, v5 = tl.sum(y * w3, 0), tl.sum(y * w4, 0), tl.sum(y * w5, 0)
            gradient = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 - target_column + REGULARIZATION
            updated = tl.where(keep, tl.maximum(y - step * gradient, 0.), 0.)
            previous, lam = lam, updated
    tl.store(Out + (env * 12 + axis) * M + m, lam, m < M)


@triton.jit
def _budgeted(W, Keep, Regularization, Step, Factors, Warm, Active, Out,
              M: tl.constexpr, REAL: tl.constexpr, REAL_PAD: tl.constexpr,
              GROUP_SIZE: tl.constexpr, ITERATIONS: tl.constexpr, BLOCK: tl.constexpr):
    env = tl.program_id(0)
    axis = tl.program_id(1)
    distance = 1.
    if tl.load(Active + env):
        m = tl.arange(0, BLOCK)
        keep = tl.load(Keep + env * M + m, m < M, other=0.) > 0
        base = W + env * 6 * M + m
        w0 = tl.load(base, m < M, other=0.)
        w1 = tl.load(base + M, m < M, other=0.)
        w2 = tl.load(base + 2 * M, m < M, other=0.)
        w3 = tl.load(base + 3 * M, m < M, other=0.)
        w4 = tl.load(base + 4 * M, m < M, other=0.)
        w5 = tl.load(base + 5 * M, m < M, other=0.)
        regularization = tl.load(Regularization + env * M + m, m < M, other=0.)
        lam = tl.load(Warm + (env * 12 + axis) * REAL + m, m < REAL, other=0.)
        lam = tl.where((lam == lam) & (tl.abs(lam) != float('inf')) & keep, tl.maximum(lam, 0.), 0.)
        previous = lam + 0.  # Keep both loop carries; see _nonnegative.
        sign = 1. - 2. * (axis % 2)
        target_column = tl.where(axis // 2 == 0, w0, tl.where(axis // 2 == 1, w1,
                        tl.where(axis // 2 == 2, w2, tl.where(axis // 2 == 3, w3,
                        tl.where(axis // 2 == 4, w4, w5))))) * sign
        step = tl.load(Step + env)
        for k in range(ITERATIONS):
            beta = tl.load(Factors + k)
            y = lam + beta * (lam - previous)
            v0, v1, v2 = tl.sum(y * w0, 0), tl.sum(y * w1, 0), tl.sum(y * w2, 0)
            v3, v4, v5 = tl.sum(y * w3, 0), tl.sum(y * w4, 0), tl.sum(y * w5, 0)
            gradient = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4 + w5 * v5 - target_column + regularization
            value = y - step * gradient
            moved = tl.reshape(tl.where(keep & (m >= REAL_PAD), value, -1.), (BLOCK // GROUP_SIZE, GROUP_SIZE))
            positive = moved > 0.
            total = tl.sum(tl.where(positive, moved, 0.), 1)
            count = tl.sum(positive.to(tl.int32), 1)
            theta = tl.maximum((total - 1.) / tl.maximum(count, 1), 0.)
            changing = total > 1.
            # Michelot's projection, with the reference's stopping rule.
            projection_step = 0
            while (projection_step < GROUP_SIZE) & (tl.sum(changing.to(tl.int32), 0) > 0):
                above = moved > theta[:, None]
                members = tl.sum(above.to(tl.int32), 1)
                candidate = (tl.sum(tl.where(above, moved, 0.), 1) - 1.) / tl.maximum(members, 1)
                changing = changing & (members > 0) & (candidate > theta + 1.e-9)
                theta = tl.where(changing, candidate, theta)
                projection_step += 1
            projected = tl.reshape(tl.maximum(moved - theta[:, None], 0.), (BLOCK,))
            updated = tl.where(m < REAL_PAD, tl.where(keep, tl.maximum(value, 0.), 0.), projected)
            previous, lam = lam, updated
        r0, r1, r2 = tl.sum(lam * w0, 0), tl.sum(lam * w1, 0), tl.sum(lam * w2, 0)
        r3, r4, r5 = tl.sum(lam * w3, 0), tl.sum(lam * w4, 0), tl.sum(lam * w5, 0)
        r0 -= tl.where(axis // 2 == 0, sign, 0.)
        r1 -= tl.where(axis // 2 == 1, sign, 0.)
        r2 -= tl.where(axis // 2 == 2, sign, 0.)
        r3 -= tl.where(axis // 2 == 3, sign, 0.)
        r4 -= tl.where(axis // 2 == 4, sign, 0.)
        r5 -= tl.where(axis // 2 == 5, sign, 0.)
        distance = tl.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5)
    tl.store(Out + env * 12 + axis, distance)


def nonnegative(wrenches, mask, step, factors, regularization, warm_start=None, *, num_warps=1):
    n, _, m = wrenches.shape
    out = torch.empty((n, 12, m), device=wrenches.device, dtype=wrenches.dtype)
    warm = out if warm_start is None else warm_start.contiguous()
    _nonnegative[(n, 12)](wrenches.contiguous(), mask.contiguous(), step.contiguous(), factors, warm, out,
        m, factors.numel(), regularization, warm_start is not None, triton.next_power_of_2(m), num_warps=num_warps)
    return out


def budgeted(wrenches, keep, regularization, step, factors, real_lam, active, group_size, *, num_warps=2):
    n, _, m = wrenches.shape
    real = real_lam.shape[-1]
    real_pad = triton.cdiv(real, group_size) * group_size
    if real_pad != real:
        pad = real_pad - real
        wrenches = torch.cat((wrenches[:, :, :real], wrenches.new_zeros(n, 6, pad), wrenches[:, :, real:]), 2)
        keep = torch.cat((keep[:, :real], keep.new_zeros(n, pad), keep[:, real:]), 1)
        regularization = torch.cat((regularization[:, :real], regularization.new_zeros(n, pad), regularization[:, real:]), 1)
        m += pad
    out = torch.empty((n, 12), device=wrenches.device, dtype=wrenches.dtype)
    _budgeted[(n, 12)](wrenches.contiguous(), keep.contiguous(), regularization.contiguous(), step.contiguous(),
        factors, real_lam.contiguous(), active.contiguous(), out, m, real, real_pad, group_size, factors.numel(),
        triton.next_power_of_2(m), num_warps=num_warps)
    return out
