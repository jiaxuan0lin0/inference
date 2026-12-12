"""D2: the actor's null-space split - an analytic ownership split from a learned load estimate (2026-11-07).

Design: logs/analysis/fight_20261105/c15_root/DESIGN_null_space_split_head.md (main checkout). Per hand joint, in full
command increments (1 = the angle s, the torque Kp s): the PD offset ``p``, the held feed-forward ``f``, the PD offsets of
the command bounds ``p_lo <= 0 <= p_hi`` and the feed-forward bound ``f_max`` (``SharpaMITAction.split_state``). Inside the
command range the static drive depends only on ``e = p + f``. PPO samples the net drive ``m_v = clip(b_v, -1, 1)`` (the
one-dimensional action map, model/action_mapping.clip_command, since 12-11; the sqrt map g before) - both commands move
by ``m_v``; ``e`` moves by ``2 m_v`` -; the split ``m_n`` (``u_q = m_v + m_n``, ``u_f = m_v - m_n``) keeps ``e``:

    e' = p + f + 2 m_v,  B = lam f_max,  p0 = (1 - lam) e',
    p* = clip(clip(p0, [e' - B, e' + B]), [p_lo, p_hi]),  z* = 2 p* - e',  m_n0 = (z* - (p - f)) / 2,
    m_n = m_n0 projected on the band interval, then the q* range interval, then the diamond |m_n| < 1 - |m_v|.

``lam`` in [0, 1] is the load estimate: 0 free (the target carries the drive, tau_ff -> 0), 1 loaded (q* stays at the
measured joint, tau_ff carries the load). The private split head estimates it from detached actor features and the
split state's two accumulators ``p`` and ``f`` (real-readable; HEAD_FEATURES); only a supervised loss against the
simulated distal contact load trains it (never PPO).
The symmetric P keeps the target on the same-v line inside both boxes (design 2.7); an empty P puts q* on its bound
(the nested clip; a plain clamp with min > max would pick the wrong side at the lower bound).

The load band (user 12-03, "可以一起放进去吧"): the held feed-forward after the step lies in ``[-B, B]``, ``B = lam f_max``.
Until then the split kept ``e`` and stored the drive the range or the diamond could not carry in the feed-forward up to
``f_max`` - with lam ~ 0 and q* pinned at its bound a full free-air feed-forward (measured 11-14), the over-limit cost's
free-air bias. Where the step above would store a feed-forward beyond the band, the feed-forward moves to the band (at
most one increment per step, the command bound: a shrinking band drains it at that rate) and the position request
carries the rest of the drive - beyond the command range where the range cannot carry it, which the environment's range
clamp discards and the over-limit cost's range part charges, as for the position-only hand - at most one increment per
step (the rest of a larger request is not executed, as the bounded command of the position-only hand). With lam = 1 the
band is the feed-forward accumulator's own bound +-E and the split is the earlier one. The split stays continuous in
(lam, m_v, state).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from ..constants import POLICY_FREQUENCY_HZ
from .model.action_mapping import clip_command

SPLIT_KIND = "d2_analytic_ownership_split_from_learned_load_estimate"
SPLIT_FEATURE_COUNT = 5
# The split head's learned input (the user 12-08): per joint only the two accumulators the split partitions, the PD
# offset p and the held feed-forward f - the split state's first two feature blocks (feature-major), 2 x J columns. The
# bounds are not head inputs: f_max = E / (Kp s) is a per-joint constant (a constant column), and p_lo / p_hi are the
# measured joint against its fixed command bounds, which the actor's proprioception already carries into the latent.
# The analytic split (split_commands) reads all five features.
HEAD_FEATURES = ("p", "f")
HEAD_FEATURE_COUNT = len(HEAD_FEATURES)
# The diamond's open boundary: both bounded commands stay strictly inside (-1, 1).
DIAMOND_MARGIN = 1.0e-3
# Split-state features enter the head through g(x / FEATURE_SCALE): bounded, linear for |x| < ~FEATURE_SCALE increments.
# The scale is physical (60 Hz line, 2026-11-15): FEATURE_SCALE_S of motion at the velocity limit (Kp times it for the
# feed-forward) - 0.15 rad at 1.5 rad/s, the 2 increments of the 20 Hz rate - so 6 increments at 60 Hz; the analytic
# split itself is exact in increments at any rate.
FEATURE_SCALE_S = 0.1
FEATURE_SCALE = FEATURE_SCALE_S * POLICY_FREQUENCY_HZ
# The new head's load logit: sigmoid(-3) ~ 0.047 (free).
INITIAL_LOGIT = -3.0


def bounded(x: Tensor) -> Tensor:
    """The scalar sqrt map g(x) = x / sqrt(1 + x^2): the split head's feature encoding (not an action map)."""
    return x * torch.rsqrt(1.0 + x * x)


def split_features(state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(p, f, p_lo, p_hi, f_max)`` of a flattened (..., 5 x J) split state (feature-major)."""
    if state.shape[-1] % SPLIT_FEATURE_COUNT:
        raise ValueError(f"The split state must have {SPLIT_FEATURE_COUNT} x J columns; got {state.shape[-1]}.")
    return tuple(state.unflatten(-1, (SPLIT_FEATURE_COUNT, -1)).unbind(-2))


def project_split(m_n: Tensor, p: Tensor, f: Tensor, p_lo: Tensor, p_hi: Tensor, band: Tensor,
                  m_v: Tensor) -> Tensor:
    """Project the split command on the step's feasible set along the net drive: keep the held feed-forward within the
    load band +-``band``, then q* inside its command range, then both commands inside the diamond (priority diamond >
    range > band where they conflict)."""
    m_n = torch.minimum(torch.maximum(m_n, f + m_v - band), f + m_v + band)
    m_n = torch.minimum(torch.maximum(m_n, p_lo - p - m_v), p_hi - p - m_v)
    budget = (1.0 - m_v.abs()) * (1.0 - DIAMOND_MARGIN)
    return torch.minimum(torch.maximum(m_n, -budget), budget)


def ownership_split(load: Tensor, m_v: Tensor, p: Tensor, f: Tensor, p_lo: Tensor, p_hi: Tensor,
                    f_max: Tensor) -> tuple[Tensor, Tensor]:
    """The bounded commands (u_q, u_f) that move the next split toward the ownership target for the load estimate
    ``load`` and the net drive ``m_v`` with the held feed-forward in the load band (all (..., J), increments); see the
    module docstring."""
    band = load * f_max
    e_next = p + f + 2.0 * m_v
    p_target = (1.0 - load) * e_next
    p_target = torch.minimum(torch.maximum(p_target, e_next - band), e_next + band)
    p_target = torch.minimum(torch.maximum(p_target, p_lo), p_hi)
    m_n = (2.0 * p_target - e_next - (p - f)) / 2.0
    m_n = project_split(m_n, p, f, p_lo, p_hi, band, m_v)
    u_q, u_f = m_v + m_n, m_v - m_n
    # Where the range or the diamond won over the band, the accumulator would hold a feed-forward beyond it: the
    # feed-forward moves to the band point nearest that request instead (at most one increment) and the position
    # request takes the rest of the drive (at most one increment; beyond the range where it must).
    requested = f + u_f
    held = torch.minimum(torch.maximum(requested, -f_max), f_max)
    beyond = held.abs() > band
    bound = 1.0 - DIAMOND_MARGIN
    u_f_band = (torch.minimum(torch.maximum(requested, -band), band) - f).clamp(-bound, bound)
    u_q_band = (2.0 * m_v - u_f_band).clamp(-bound, bound)
    return torch.where(beyond, u_q_band, u_q), torch.where(beyond, u_f_band, u_f)


def split_commands(net_latent: Tensor, load: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
    """Bounded joint-target and feed-forward commands (u_q, u_f) of the net latent b_v (its net drive m_v = clip(b_v))
    and the load estimate."""
    p, f, p_lo, p_hi, f_max = split_features(state)
    return ownership_split(load, clip_command(net_latent), p, f, p_lo, p_hi, f_max)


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
                "diamond_margin": DIAMOND_MARGIN, "net_drive_map": "clip_to_unit_interval"}


class SplitHead(nn.Module):
    """Load estimate lam in (0, 1) per hand joint from the actor's latent (detached by the caller) and, of the split
    state (5 x J columns), its p and f (HEAD_FEATURES, the leading 2 x J columns). The actor's trunk also reads p and f
    (the hand target error normalized by the joint range, the held feed-forward command f / f_max), but the head reads
    the detached latent, so it gets them directly, in the split's increments."""

    def __init__(self, latent_dim: int, joints: int, config: SplitHeadConfig) -> None:
        super().__init__()
        self.joints = int(joints)
        layers: list[nn.Module] = []
        width = int(latent_dim) + HEAD_FEATURE_COUNT * self.joints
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
        head_state = state[..., :HEAD_FEATURE_COUNT * self.joints]
        return self.net(torch.cat((latent, bounded(head_state / FEATURE_SCALE)), dim=-1))

    def forward(self, latent: Tensor, state: Tensor) -> Tensor:
        return torch.sigmoid(self.logits(latent, state))


__all__ = [
    "DIAMOND_MARGIN",
    "FEATURE_SCALE",
    "FEATURE_SCALE_S",
    "HEAD_FEATURES",
    "HEAD_FEATURE_COUNT",
    "SPLIT_FEATURE_COUNT",
    "SPLIT_KIND",
    "SplitHead",
    "SplitHeadConfig",
    "bounded",
    "load_label",
    "ownership_split",
    "project_split",
    "split_commands",
    "split_features",
]
