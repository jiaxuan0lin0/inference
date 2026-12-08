"""D2: the actor's null-space split - an analytic ownership split from a learned load estimate (2026-11-07).

Design: logs/analysis/fight_20261105/c15_root/DESIGN_null_space_split_head.md (main checkout). Per hand joint, in full
command increments (1 = the angle s, the torque Kp s): the PD offset ``p``, the held feed-forward ``f``, the PD offsets of
the command bounds ``p_lo <= 0 <= p_hi`` and the feed-forward bound ``f_max`` (``SharpaMITAction.split_state``). Inside the
command range the static drive depends only on ``e = p + f``. PPO samples the net drive ``m_v = g(b_v)`` (both commands move
by ``m_v``; ``e`` moves by ``2 m_v``); the split ``m_n`` (``u_q = m_v + m_n``, ``u_f = m_v - m_n``) never changes ``e``:

    e' = p + f + 2 m_v,  p0 = (1 - lam) e',
    p* = clip(clip(p0, [e' - f_max, e' + f_max]), [p_lo, p_hi]),  z* = 2 p* - e',  m_n0 = (z* - (p - f)) / 2,
    m_n = m_n0 projected on the +-E interval, then the q* range interval, then the diamond |m_n| < 1 - |m_v|.

``lam`` in [0, 1] is the load estimate: 0 free (the target carries the drive, tau_ff -> 0), 1 loaded (q* stays at the
measured joint, tau_ff carries the load). The private split head estimates it from detached actor features and the
real-readable split state; only a supervised loss against the simulated distal contact load trains it (never PPO).
The symmetric P keeps the target on the same-v line inside both accumulator boxes (design 2.7); an empty P puts q* on
its bound and lets the feed-forward accumulator discard the rest (the nested clip; a plain clamp with min > max would
pick the wrong side at the lower bound).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from ..constants import POLICY_FREQUENCY_HZ

SPLIT_KIND = "d2_analytic_ownership_split_from_learned_load_estimate"
SPLIT_FEATURE_COUNT = 5
# The diamond's open boundary: both bounded commands stay strictly inside (-1, 1).
DIAMOND_MARGIN = 1.0e-3
# Bounded commands are inverted to the environment's latent format with |u| <= 1 - COMMAND_EDGE.
COMMAND_EDGE = 1.0e-6
# Split-state features enter the head through g(x / FEATURE_SCALE): bounded, linear for |x| < ~FEATURE_SCALE increments.
# The scale is physical (60 Hz line, 2026-11-15): FEATURE_SCALE_S of motion at the velocity limit (Kp times it for the
# feed-forward) - 0.15 rad at 1.5 rad/s, the 2 increments of the 20 Hz rate - so 6 increments at 60 Hz; the analytic
# split itself is exact in increments at any rate.
FEATURE_SCALE_S = 0.1
FEATURE_SCALE = FEATURE_SCALE_S * POLICY_FREQUENCY_HZ
# The new head's load logit: sigmoid(-3) ~ 0.047 (free).
INITIAL_LOGIT = -3.0


def bounded(x: Tensor) -> Tensor:
    """The scalar sqrt map g(x) = x / sqrt(1 + x^2) of the action map."""
    return x * torch.rsqrt(1.0 + x * x)


def bounded_inverse(u: Tensor) -> Tensor:
    """g^-1(u) = u / sqrt(1 - u^2) for |u| <= 1 - COMMAND_EDGE (clamped there)."""
    u = u.clamp(-1.0 + COMMAND_EDGE, 1.0 - COMMAND_EDGE)
    return u * torch.rsqrt((1.0 - u) * (1.0 + u))


def split_features(state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(p, f, p_lo, p_hi, f_max)`` of a flattened (..., 5 x J) split state (feature-major)."""
    if state.shape[-1] % SPLIT_FEATURE_COUNT:
        raise ValueError(f"The split state must have {SPLIT_FEATURE_COUNT} x J columns; got {state.shape[-1]}.")
    return tuple(state.unflatten(-1, (SPLIT_FEATURE_COUNT, -1)).unbind(-2))


def project_split(m_n: Tensor, p: Tensor, f: Tensor, p_lo: Tensor, p_hi: Tensor, f_max: Tensor,
                  m_v: Tensor) -> Tensor:
    """Project the split command on the step's feasible set: keep the held feed-forward within +-E, then q* inside its
    command range, then both commands inside the diamond (priority diamond > range > +-E where they conflict)."""
    m_n = torch.minimum(torch.maximum(m_n, f + m_v - f_max), f + m_v + f_max)
    m_n = torch.minimum(torch.maximum(m_n, p_lo - p - m_v), p_hi - p - m_v)
    budget = (1.0 - m_v.abs()) * (1.0 - DIAMOND_MARGIN)
    return torch.minimum(torch.maximum(m_n, -budget), budget)


def ownership_split(load: Tensor, m_v: Tensor, p: Tensor, f: Tensor, p_lo: Tensor, p_hi: Tensor,
                    f_max: Tensor) -> Tensor:
    """The split command m_n that moves the next split toward the ownership target for the load estimate ``load`` and
    the net drive ``m_v`` (all (..., J), increments); see the module docstring."""
    e_next = p + f + 2.0 * m_v
    p_target = (1.0 - load) * e_next
    p_target = torch.minimum(torch.maximum(p_target, e_next - f_max), e_next + f_max)
    p_target = torch.minimum(torch.maximum(p_target, p_lo), p_hi)
    m_n = (2.0 * p_target - e_next - (p - f)) / 2.0
    return project_split(m_n, p, f, p_lo, p_hi, f_max, m_v)


def split_commands(net_latent: Tensor, load: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
    """Bounded joint-target and feed-forward commands (u_q, u_f) of the net latent b_v and the load estimate."""
    m_v = bounded(net_latent)
    p, f, p_lo, p_hi, f_max = split_features(state)
    m_n = ownership_split(load, m_v, p, f, p_lo, p_hi, f_max)
    return m_v + m_n, m_v - m_n


def load_label(load_n: Tensor, config: "SplitHeadConfig") -> Tensor:
    """The teacher's load label in [0, 1] from the distal Object + Table force [N]."""
    if config.label == "hard":
        return (load_n >= config.contact_threshold_n).to(load_n.dtype)
    return (load_n / config.full_load_n).clamp(0.0, 1.0)


@dataclass
class SplitHeadConfig:
    """The split head and its teacher (train_cfg['split_head']); every field is recorded in the checkpoint contract."""

    hidden_dims: tuple[int, ...] = (256, 256)
    learning_rate: float = 3.0e-4
    # "soft": lam = min(1, N / full_load_n); "hard": lam = 1[N >= contact_threshold_n] (the S2 contact threshold).
    label: str = "soft"
    full_load_n: float = 0.5
    contact_threshold_n: float = 0.1
    # Weight of the high-pass L1 term on the estimate along each lane's episode (the hand high-pass FIR, 4 Hz).
    highpass_weight: float = 0.1
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        self.hidden_dims = tuple(int(width) for width in self.hidden_dims)
        if not self.hidden_dims or any(width < 1 for width in self.hidden_dims):
            raise ValueError("split_head.hidden_dims must be positive widths")
        if self.label not in ("soft", "hard"):
            raise ValueError("split_head.label must be 'soft' or 'hard'")
        for name in ("learning_rate", "full_load_n", "contact_threshold_n", "max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"split_head.{name} must be a positive number")
        if isinstance(self.highpass_weight, bool) or not math.isfinite(float(self.highpass_weight)) \
                or float(self.highpass_weight) < 0.0:
            raise ValueError("split_head.highpass_weight must be a nonnegative number")

    def contract(self) -> dict:
        return {"kind": SPLIT_KIND, **asdict(self), "hidden_dims": list(self.hidden_dims),
                "feature_scale_increments": FEATURE_SCALE, "feature_scale_s": FEATURE_SCALE_S,
                "diamond_margin": DIAMOND_MARGIN,
                "command_edge": COMMAND_EDGE}


class SplitHead(nn.Module):
    """Load estimate lam in (0, 1) per hand joint from the actor's latent (detached by the caller) and the split state."""

    def __init__(self, latent_dim: int, joints: int, config: SplitHeadConfig) -> None:
        super().__init__()
        self.joints = int(joints)
        layers: list[nn.Module] = []
        width = int(latent_dim) + SPLIT_FEATURE_COUNT * self.joints
        for hidden in config.hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ELU()]
            width = hidden
        layers.append(nn.Linear(width, self.joints))
        self.net = nn.Sequential(*layers)
        # Start free everywhere (lam ~ 0.05): before the teacher has spoken the actor is a position controller whose held
        # feed-forward stays near zero, the free-finger ownership rule.
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.fill_(INITIAL_LOGIT)

    def logits(self, latent: Tensor, state: Tensor) -> Tensor:
        if state.shape[-1] != SPLIT_FEATURE_COUNT * self.joints:
            raise ValueError(f"The split state must have {SPLIT_FEATURE_COUNT * self.joints} columns.")
        return self.net(torch.cat((latent, bounded(state / FEATURE_SCALE)), dim=-1))

    def forward(self, latent: Tensor, state: Tensor) -> Tensor:
        return torch.sigmoid(self.logits(latent, state))


__all__ = [
    "COMMAND_EDGE",
    "DIAMOND_MARGIN",
    "FEATURE_SCALE",
    "FEATURE_SCALE_S",
    "SPLIT_KIND",
    "SplitHead",
    "SplitHeadConfig",
    "bounded",
    "bounded_inverse",
    "load_label",
    "ownership_split",
    "project_split",
    "split_commands",
    "split_features",
]
