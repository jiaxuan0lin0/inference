"""Force closure of the hand's contacts on the object (user 10-14: "我觉得加入力闭合是一个比较好的方式 ... 两根手指侧面对夹这种也应该是
力闭合的吧"; agreed with gpt-6-astra, logs/training/place_search_20261014/codex_place rounds 7-10).

The contact model: hard point contacts at the accepted PhysX contact points (finger palmar and side surfaces, the palm's
grasping surface), each with a friction pyramid of FC_EDGES edges at FC_MU - below the simulator's 0.65-0.8, so that a
certified contact set keeps a margin - and unit normal force per primitive: for a contact at p with inward normal n (the
direction the hand pushes the object),

    w = [f ; (p - c) x f / rho],    f = n + FC_MU (cos a t1 + sin a t2),

with c the object's centre of mass and rho its bounding radius about c (scale-free across objects). No torsion term: a
contact resists the twist about its normal only through the spread of its patch's points, as the simulator's friction
does; a two-point pinch lies on the closure boundary, a pinch between two face contacts (several points each) is closed.

The certificate: for each of the 12 axis wrenches b_j = +-e_k a nonnegative combination lambda_j of the primitives with
W lambda_j close to b_j - an L1-regularized nonnegative least-squares solve (FISTA), not an exact linear program -
with c_j = sum lambda_j and d_j = |W lambda_j - b_j|,

    q_FC = [sum_k max(c_k+, c_k-)^2]^(-1/2) - max_j d_j / c_j - FC_TOLERANCE.

The points b_j / c_j lie within d_j / c_j of the primitives' hull, and their cross-polytope holds the ball of radius
[sum_k max(c_k+, c_k-)^2]^(-1/2): a positive q_FC certifies closure in the model and is a lower bound of the ball the
hull holds around the origin (conservative, not the exact Ferrari-Canny epsilon; any nonnegative lambda gives a valid
bound, the optimum only a tighter one). No contact or a non-positive c_j: no certificate. The guidance scores the
current solution's axis residuals (not a proven minimum): g = 1 - mean_j min(1, d_j) - zero without contact, one when
every axis wrench is reached. The wrenches are in the object's frame (points relative to its centre of mass), so the 12
axes are the object's and the certificate does not change when the hand and the object turn together.

Per tick (ClosureCertificate, codex_place rounds 8-10): the combinations are solved at a control step's end on the
distinct points of the contact reader's corner slots (mdp/closure_contacts.py) and verified on every later tick against
the same slots' current points, so the certificate holds on each tick of a window, not only where it was solved.

This module has no simulator dependencies.
"""

from __future__ import annotations


import math
from functools import lru_cache

import torch
import warp as wp

wp.init()

FC_MU = 0.5
FC_EDGES = 8
FC_TOLERANCE = 1.0e-3
FC_ITERATIONS = 400
FC_REGULARIZATION = 1.0e-3
FC_MAX_CORNERS = 32
FC_MATCH_M = 2.0e-3

# The CUDA eigensolver's workspace grows sharply with the batch count even
# for these 6-by-6 matrices (over 4 GiB at 16,384 environments). Matrices are
# independent, so bounded batches preserve the same eigenvalue calculation.
FC_EIGEN_BATCH_SIZE = 256


def largest_gram_eigenvalue(gram: torch.Tensor) -> torch.Tensor:
    if not gram.is_cuda or gram.shape[0] <= FC_EIGEN_BATCH_SIZE:
        return torch.linalg.eigvalsh(gram)[:, -1]
    return torch.cat([torch.linalg.eigvalsh(block)[:, -1]
                      for block in gram.split(FC_EIGEN_BATCH_SIZE)])


def axis_wrenches(device=None, dtype=torch.float32) -> torch.Tensor:
    """The 12 unit axis wrenches +-e_k, (12, 6): rows 2k (+) and 2k + 1 (-)."""
    eye = torch.eye(6, device=device, dtype=dtype)
    return torch.stack((eye, -eye), dim=1).reshape(12, 6)


def tangent_frame(normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two unit tangents (..., 3) orthogonal to unit normals (..., 3)."""
    helper = torch.zeros_like(normals)
    use_y = normals[..., 0].abs() > 0.9
    helper[..., 0] = torch.where(use_y, 0.0, 1.0)
    helper[..., 1] = torch.where(use_y, 1.0, 0.0)
    t1 = torch.nn.functional.normalize(torch.cross(normals, helper, dim=-1), dim=-1)
    t2 = torch.cross(normals, t1, dim=-1)
    return t1, t2


def primitive_wrenches(points: torch.Tensor, normals: torch.Tensor, valid: torch.Tensor, center: torch.Tensor,
                       rho: torch.Tensor, mu: float = FC_MU,
                       edges: int = FC_EDGES) -> tuple[torch.Tensor, torch.Tensor]:
    """The primitive wrenches of contacts at ``points`` (E, K, 3) with inward ``normals`` (E, K, 3), ``valid`` (E, K):
    W (E, 6, K * edges) and its mask (E, K * edges); ``center`` (E, 3) the object's centre of mass and ``rho`` (E,) its
    bounding radius, same frame as the points. A primitive with a non-finite component (a bad contact, a radius that is
    not finite and positive) is masked out and zero, so W is always finite."""
    n = torch.nn.functional.normalize(normals, dim=-1)
    t1, t2 = tangent_frame(n)
    angles = torch.arange(edges, device=points.device, dtype=points.dtype) * (2.0 * math.pi / edges)
    forces = (n[:, :, None] + mu * (torch.cos(angles)[None, None, :, None] * t1[:, :, None]
                                    + torch.sin(angles)[None, None, :, None] * t2[:, :, None]))
    arms = (points - center[:, None])[:, :, None].expand_as(forces)
    torques = torch.cross(arms, forces, dim=-1) / rho[:, None, None, None]
    wrenches = torch.cat((forces, torques), dim=-1).reshape(points.shape[0], -1, 6)
    mask = valid[:, :, None].expand(-1, -1, edges).reshape(points.shape[0], -1)
    mask = mask & torch.isfinite(wrenches).all(dim=-1) & (torch.isfinite(rho) & (rho > 0.0))[:, None]
    wrenches = torch.where(mask[..., None], wrenches, torch.zeros_like(wrenches))
    return wrenches.transpose(1, 2), mask


@lru_cache(maxsize=32)
def _momentum_factors(iterations: int) -> list[float]:
    """FISTA's extrapolation factors (t_k - 1) / t_{k+1}, t_0 = 1."""
    factors, momentum = [], 1.0
    for _ in range(iterations):
        next_momentum = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum * momentum))
        factors.append((momentum - 1.0) / next_momentum)
        momentum = next_momentum
    return factors


@lru_cache(maxsize=32)
def _cuda_momentum_factors(iterations: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(_momentum_factors(iterations), dtype=torch.float32, device=device)


@wp.kernel(enable_backward=False)
def _fista_kernel(wrenches: wp.array3d(dtype=wp.float32), keep: wp.array2d(dtype=wp.float32),
                  step: wp.array(dtype=wp.float32), factors: wp.array(dtype=wp.float32), regularization: float,
                  lam: wp.array2d(dtype=wp.float32), previous: wp.array2d(dtype=wp.float32)):
    """One thread per (environment, axis wrench) t = 12 e + j: the iterations of solve_axis_combinations' PyTorch loop,
    one pass over the primitives each: W y = (1 + beta) W lambda - beta W lambda_previous, with W lambda accumulated
    while lambda is updated. The arrays are primitive-major - wrenches (M, 6, E), keep (M, E), lam and previous
    (M, 12 E) - so that neighbouring threads read neighbouring addresses."""
    t = wp.tid()
    e = t // 12
    j = t - 12 * e
    count = lam.shape[0]
    axis = j // 2
    sign = 1.0 - 2.0 * float(j - 2 * axis)
    size = step[e]
    reached = wp.vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for m in range(count):
        start = wp.max(lam[m, t], 0.0) * keep[m, e]
        lam[m, t] = start
        previous[m, t] = start
        column = wp.vector(wrenches[m, 0, e], wrenches[m, 1, e], wrenches[m, 2, e], wrenches[m, 3, e],
                           wrenches[m, 4, e], wrenches[m, 5, e])
        reached = reached + start * column
    reached_before = reached
    for k in range(factors.shape[0]):
        beta = factors[k]
        residual = (1.0 + beta) * reached - beta * reached_before
        following = wp.vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for m in range(count):
            current = lam[m, t]
            y = current + beta * (current - previous[m, t])
            column = wp.vector(wrenches[m, 0, e], wrenches[m, 1, e], wrenches[m, 2, e], wrenches[m, 3, e],
                               wrenches[m, 4, e], wrenches[m, 5, e])
            gradient = wp.dot(column, residual) - sign * column[axis] + regularization
            updated = wp.max(y - size * gradient, 0.0) * keep[m, e]
            previous[m, t] = current
            lam[m, t] = updated
            following = following + updated * column
        reached_before = reached
        reached = following


def solve_axis_combinations(wrenches: torch.Tensor, mask: torch.Tensor, *, iterations: int = FC_ITERATIONS,
                            regularization: float = FC_REGULARIZATION,
                            warm_start: torch.Tensor | None = None, cuda_backend: str = "cooperative") -> torch.Tensor:
    """Nonnegative lambda (E, 12, M) with W lambda close to each axis wrench: FISTA on
    1/2 |W lambda - b_j|^2 + regularization * sum lambda over lambda >= 0, masked primitives held at zero. On CUDA one
    cooperative kernel keeps coefficients on chip; ``cuda_backend="warp"`` retains the serial CUDA reference.
    The PyTorch loop below is the CPU reference, up to the order of floating-point sums."""
    if cuda_backend not in ("cooperative", "warp"):
        raise ValueError("Unknown force-closure CUDA backend.")
    num_envs, _, m = wrenches.shape
    gram = wrenches @ wrenches.transpose(1, 2)
    lipschitz = largest_gram_eigenvalue(gram).clamp_min(1.0e-6)
    if wrenches.is_cuda and wrenches.dtype == torch.float32 and cuda_backend == "cooperative":
        from .closure_solver_cuda import nonnegative
        return nonnegative(wrenches, mask, lipschitz.reciprocal(),
                           _cuda_momentum_factors(iterations, wrenches.device), regularization, warm_start)
    keep = mask.to(wrenches.dtype)
    lam = (torch.zeros(num_envs, 12, m, device=wrenches.device, dtype=wrenches.dtype) if warm_start is None
           else torch.nan_to_num(warm_start, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0) * keep[:, None, :])
    if wrenches.is_cuda and wrenches.dtype == torch.float32:
        lam_t = lam.permute(2, 0, 1).reshape(m, num_envs * 12).contiguous()
        del lam  # The kernel owns the converted layout; release the old copy before scratch allocation.
        factors = _cuda_momentum_factors(iterations, wrenches.device)
        wp.launch(_fista_kernel, dim=num_envs * 12,
                  inputs=[wp.from_torch(wrenches.permute(2, 1, 0).contiguous()), wp.from_torch(keep.T.contiguous()),
                          wp.from_torch((1.0 / lipschitz).contiguous()), wp.from_torch(factors), float(regularization)],
                  outputs=[wp.from_torch(lam_t), wp.from_torch(torch.empty_like(lam_t))],
                  device=str(wrenches.device), stream=wp.stream_from_torch(torch.cuda.current_stream(wrenches.device)))
        return lam_t.view(m, num_envs, 12).permute(1, 2, 0).contiguous()
    targets = axis_wrenches(wrenches.device, wrenches.dtype)
    step = (1.0 / lipschitz)[:, None, None]
    previous = lam
    for factor in _momentum_factors(iterations):
        y = lam + factor * (lam - previous)
        residual = torch.einsum("eam,ejm->eja", wrenches, y) - targets[None]
        gradient = torch.einsum("eam,eja->ejm", wrenches, residual) + regularization
        previous, lam = lam, (y - step * gradient).clamp_min(0.0) * keep[:, None, :]
    return lam


def closure_certificate(wrenches: torch.Tensor, mask: torch.Tensor, lam: torch.Tensor,
                        tolerance: float = FC_TOLERANCE) -> dict[str, torch.Tensor]:
    """The certificate of nonnegative combinations ``lam`` (E, 12, M) on the wrenches ``wrenches`` (E, 6, M) (the
    primitives the combinations are checked against, e.g. a later tick's): c (E, 12), d (E, 12), q_FC (E,) (-inf where
    no certificate exists), certified (E,) (q_FC > 0) and the guidance g (E,). An environment with a non-finite wrench
    or coefficient gets the values of no contact - c 0, d 1, q_FC -inf, uncertified, guidance 0 - never a NaN."""
    targets = axis_wrenches(wrenches.device, wrenches.dtype)
    broken = ~(torch.isfinite(wrenches).all(dim=(1, 2)) & torch.isfinite(lam).all(dim=(1, 2)))
    wrenches = torch.where(broken[:, None, None], torch.zeros_like(wrenches), wrenches)
    mask = mask & ~broken[:, None]
    lam = torch.where(broken[:, None, None], torch.zeros_like(lam), lam)
    lam = lam.clamp_min(0.0) * mask[:, None, :].to(lam.dtype)
    totals = lam.sum(dim=-1)
    residual = torch.einsum("eam,ejm->eja", wrenches, lam) - targets[None]
    distance = torch.linalg.vector_norm(residual, dim=-1)
    contact = mask.any(dim=-1)
    positive = (totals > 1.0e-9).all(dim=-1) & contact
    safe = totals.clamp_min(1.0e-9)
    worst = torch.maximum(safe[:, 0::2], safe[:, 1::2])
    radius = worst.square().sum(dim=-1).rsqrt()
    margin = radius - (distance / safe).amax(dim=-1) - tolerance
    margin = torch.where(positive & torch.isfinite(margin), margin, torch.full_like(margin, -math.inf))
    guidance = torch.where(contact, 1.0 - distance.clamp(max=1.0).mean(dim=-1), torch.zeros_like(margin))
    distance = torch.where(broken[:, None], torch.ones_like(distance), distance)
    return {"c": totals, "d": distance, "q_fc": margin, "certified": margin > 0.0, "guidance": guidance}


def force_closure(points: torch.Tensor, normals: torch.Tensor, valid: torch.Tensor, center: torch.Tensor,
                  rho: torch.Tensor, *, mu: float = FC_MU, edges: int = FC_EDGES, iterations: int = FC_ITERATIONS,
                  regularization: float = FC_REGULARIZATION,
                  warm_start: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """The closure certificate of contact sets (see the module docstring); also returns lambda for reuse."""
    wrenches, mask = primitive_wrenches(points, normals, valid, center, rho, mu, edges)
    lam = solve_axis_combinations(wrenches, mask, iterations=iterations, regularization=regularization,
                                  warm_start=warm_start)
    result = closure_certificate(wrenches, mask, lam)
    result["lambda"] = lam
    return result


class ClosureCertificate:
    """Every environment's certificate under the per-tick protocol (codex_place rounds 8-10): at a control step's end
    ``solve`` takes the contact set's distinct points from the contact reader's corner slots (mdp/closure_contacts.py,
    object frame: one slot per point) and refines the combinations on them from the previous step's (the warm start
    follows the points on their bodies); on every other physics tick ``verify`` checks the latest combinations against
    the same slots' current points (a slot that lost its point drops its coefficients): no new solve, and a new
    certificate never reaches back to earlier ticks. Over ``max_corners`` distinct points the bodies take turns, each in
    its slots' direction order - every touching body keeps its first corners, whatever the force (a subset, so a
    certificate on them is one on all); ``truncated`` counts the points left out at the latest solve. ``result`` holds
    the latest certificate (closure_certificate's c, d, q_fc, certified (q_fc > 0, not the task's threshold),
    guidance)."""

    def __init__(self, num_envs: int, device, *, max_corners: int = FC_MAX_CORNERS,
                 iterations: int = FC_ITERATIONS):
        self.max_corners, self.iterations = int(max_corners), int(iterations)
        self.keys = torch.full((num_envs, self.max_corners), -1, dtype=torch.long, device=device)
        self.block = torch.full_like(self.keys, -1)
        self.local = torch.zeros(num_envs, self.max_corners, 3, device=device)
        self.lam = torch.zeros(num_envs, 12, self.max_corners * FC_EDGES, device=device)
        self.truncated = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.result = {"c": torch.zeros(num_envs, 12, device=device), "d": torch.ones(num_envs, 12, device=device),
                       "q_fc": torch.full((num_envs,), -math.inf, device=device),
                       "certified": torch.zeros(num_envs, dtype=torch.bool, device=device),
                       "guidance": torch.zeros(num_envs, device=device)}

    def reset(self, env_ids) -> None:
        self.keys[env_ids] = -1
        self.block[env_ids] = -1
        self.lam[env_ids] = 0.0
        self.truncated[env_ids] = 0
        self.result["c"][env_ids] = 0.0
        self.result["d"][env_ids] = 1.0
        self.result["q_fc"][env_ids] = -math.inf
        self.result["certified"][env_ids] = False
        self.result["guidance"][env_ids] = 0.0

    def primitives(self, contacts: dict[str, torch.Tensor], rho: torch.Tensor):
        """The primitive wrenches (E, 6, max_corners * FC_EDGES) and mask of the current slots' points in ``contacts``
        (the combinations in ``lam`` belong to them; mdp/prospective_closure.py extends them)."""
        slot = self.keys.clamp_min(0)
        points = contacts["points"].gather(1, slot[..., None].expand(-1, -1, 3))
        normals = contacts["normals"].gather(1, slot[..., None].expand(-1, -1, 3))
        valid = contacts["valid"].gather(1, slot) & (self.keys >= 0)
        return primitive_wrenches(points, normals, valid, torch.zeros_like(points[:, 0]), rho)

    def solve(self, contacts: dict[str, torch.Tensor], rho: torch.Tensor) -> dict[str, torch.Tensor]:
        """A control step's end: new slots and combinations from ``contacts`` (the reader's output of this tick: points
        relative to the object's centre of mass in its frame) with ``rho`` (E,) the object's bounding radius."""
        valid, source, blocks = contacts["valid"], contacts["source"], contacts["slot_block"]
        n, slots = valid.shape
        per_body = int((blocks == blocks[0]).sum())
        num_bodies = slots // per_body
        slot_ids = torch.arange(slots, device=valid.device).expand(n, slots)
        # One slot per contact point (the lowest slot holding it).
        distinct = valid.clone()
        if bool(valid.any()):
            first = torch.full((int(source.max()) + 1,), slots, dtype=torch.long, device=valid.device).scatter_reduce(
                0, source[valid], slot_ids[valid], "amin")
            distinct &= first[source.clamp_min(0)] == slot_ids
        # Over the budget the bodies take turns: every body's first corner (its slots' direction order), then every
        # body's second, and so on.
        rank = distinct.view(n, num_bodies, per_body).cumsum(dim=2).view(n, slots) - 1
        priority = (rank * num_bodies + blocks[None, :]).to(torch.float32)
        score = torch.where(distinct, -priority, torch.full_like(priority, -math.inf))
        top = score.topk(min(self.max_corners, slots), dim=1)
        keys = torch.where(torch.isfinite(top.values), top.indices, torch.full_like(top.indices, slots))
        keys = keys.sort(dim=1).values
        keys = torch.where(keys < slots, keys, torch.full_like(keys, -1))
        if keys.shape[1] < self.max_corners:
            keys = torch.nn.functional.pad(keys, (0, self.max_corners - keys.shape[1]), value=-1)
        self.truncated = (distinct.sum(dim=1) - self.max_corners).clamp_min(0)
        # The warm start: each kept point takes the coefficients of the previous step's nearest point on the same body
        # (within FC_MATCH_M in the body's frame) - the slot that first holds a point may change between step ends.
        block = torch.where(keys >= 0, blocks[keys.clamp_min(0)], torch.full_like(keys, -1))
        local = contacts["local_points"].gather(1, keys.clamp_min(0)[..., None].expand(-1, -1, 3))
        distance = torch.linalg.vector_norm(local[:, :, None] - self.local[:, None], dim=-1)
        distance = torch.where((block[:, :, None] == self.block[:, None, :]) & (block[:, :, None] >= 0), distance,
                               torch.full_like(distance, math.inf))
        nearest, previous = distance.min(dim=2)
        found = nearest <= FC_MATCH_M
        old = self.lam.view(n, 12, self.max_corners, FC_EDGES)
        warm = old.gather(2, previous[:, None, :, None].expand(-1, 12, -1, FC_EDGES)) * found[:, None, :, None]
        self.keys, self.block, self.local = keys, block, local
        wrenches, mask = self.primitives(contacts, rho)
        self.lam = solve_axis_combinations(wrenches, mask, iterations=self.iterations,
                                           warm_start=warm.reshape(n, 12, -1))
        self.result = closure_certificate(wrenches, mask, self.lam)
        return self.result

    def verify(self, contacts: dict[str, torch.Tensor], rho: torch.Tensor) -> dict[str, torch.Tensor]:
        """A physics tick between two step ends: the latest combinations on the same slots' current points."""
        wrenches, mask = self.primitives(contacts, rho)
        self.result = closure_certificate(wrenches, mask, self.lam)
        return self.result


__all__ = [
    "FC_EDGES",
    "FC_ITERATIONS",
    "FC_MATCH_M",
    "FC_MAX_CORNERS",
    "FC_MU",
    "FC_REGULARIZATION",
    "FC_TOLERANCE",
    "ClosureCertificate",
    "axis_wrenches",
    "closure_certificate",
    "force_closure",
    "primitive_wrenches",
    "solve_axis_combinations",
    "tangent_frame",
]
