"""D2: the actor's split - a fixed-unit net drive routed by a learned load estimate (rule B, 2026-12-12).

Per hand joint, in full command increments (1 = the angle s, the torque Kp s) of the split state
(``SharpaMITAction.split_state``): the PD offset ``p``, the held feed-forward ``f``, the PD offsets of the command bounds
``p_lo <= 0 <= p_hi``, the feed-forward bound ``f_max`` (the rated torque), the command filter's two states ``z_q`` and
``z_f`` (the previous executed requests, core/control/command_filter.py) and the joint reading ``q`` [rad]. The motor sees
only the static drive ``e = p + f``.

The unit (the split redesign, rounds 7-9 with Codex): PPO samples one net drive per joint, ``d = clip(b, -1, 1)``, and one
unit of it is one increment of ``e`` per step whatever the load estimate reads (until 12-12 both channels moved by the
drive: a free joint executed at most one increment and stopped answering beyond |b| = 0.5, a loaded one two). The net
request passes the command filter as a whole, ``D = (1 - w)(z_q + z_f) + w d``.

The book-keeping (``lam`` in [0, 1] the load estimate: 0 free, 1 loaded) decides only which accumulator carries the
executed drive ``v`` - ``x`` on the joint target, ``y`` on the feed-forward, ``x + y = v``:

* reach: ``x`` in ``[p_lo - p, p_hi - p]`` and ``y`` so that the held feed-forward stays in
  ``[min(f, -lam f_max), max(f, lam f_max)]`` within ``+-f_max``, each also within its own filter's reach
  (``(1 - w) z +- w``); ``v`` is ``D`` projected on the sum of the two;
* a request against the held feed-forward retires it first; of the rest the share ``lam`` goes to the feed-forward, the
  remainder to the joint target, each part pointing the way the request does;
* hand-over: under load the PD offset moves into the feed-forward, ``h = lam (lam e' - f')`` with ``e'``, ``f'`` the
  drive and the feed-forward after the fresh drive, never beyond the offset there is (``h`` between 0 and ``p``, and
  between 0 and ``p + x``) nor either channel's reach - the drive ``e`` is unchanged by it;
* a low estimate never drains the feed-forward: with ``lam = 0`` it moves only by a request against it.

What neither channel can execute, ``D - v``, is issued on the joint-target request: beyond the command range the
environment's range clamp discards it and the over-limit cost and the bounds loss charge it, as for a position-only
hand (beyond the filter's reach the command clip drops it). The split is continuous and piecewise linear in ``d``.

``lam``: the private split head estimates it from detached actor features and the split state's two accumulators ``p``
and ``f`` (real-readable; HEAD_FEATURES); only a supervised loss against the simulated distal contact load trains it
(never PPO).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from ..constants import POLICY_FREQUENCY_HZ
from ..control.command_filter import COMMAND_EMA_WEIGHT, validate_command_ema_weight
from .model.action_mapping import clip_command

SPLIT_KIND = "d2_fixed_unit_net_drive_routed_by_the_learned_load_estimate_rule_b"
# The split state's features, feature-major (SharpaMITAction.split_state): p, f, p_lo, p_hi, f_max, z_q, z_f, q.
SPLIT_FEATURE_COUNT = 8
# The split head's learned input (the user 12-08): per joint only the two accumulators the split partitions, the PD
# offset p and the held feed-forward f - the split state's first two feature blocks (feature-major), 2 x J columns. The
# bounds are not head inputs: f_max = E / (Kp s) is a per-joint constant (a constant column), and p_lo / p_hi are the
# measured joint against its fixed command bounds, which the actor's proprioception already carries into the latent.
# The analytic split (split_commands) reads the first seven features, the force heads (core/rl/model/d2.py) f, f_max, q.
HEAD_FEATURES = ("p", "f")
HEAD_FEATURE_COUNT = len(HEAD_FEATURES)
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


def split_features(state: Tensor) -> tuple[Tensor, ...]:
    """``(p, f, p_lo, p_hi, f_max, z_q, z_f, q)`` of a flattened (..., 8 x J) split state (feature-major)."""
    if state.shape[-1] % SPLIT_FEATURE_COUNT:
        raise ValueError(f"The split state must have {SPLIT_FEATURE_COUNT} x J columns; got {state.shape[-1]}.")
    return tuple(state.unflatten(-1, (SPLIT_FEATURE_COUNT, -1)).unbind(-2))


def _clip(value: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
    return torch.minimum(torch.maximum(value, lower), upper)


def ownership_split(load: Tensor, d: Tensor, p: Tensor, f: Tensor, p_lo: Tensor, p_hi: Tensor, f_max: Tensor,
                    z_q: Tensor, z_f: Tensor, weight: float) -> tuple[Tensor, Tensor]:
    """The joint-target and feed-forward requests ``(u_q, u_f)`` in [-1, 1] of the net drive ``d`` in [-1, 1] (rule B, the
    module docstring); ``weight`` the command filter's. Elementwise on equal shapes; differentiable in ``d``."""
    w = weight
    zero = torch.zeros_like(p)
    carry_q, carry_f = (1.0 - w) * z_q, (1.0 - w) * z_f
    net = carry_q + carry_f + w * d
    # Each channel's reach this step: its bound and its filter's; never excluding a standstill.
    q_lo = torch.minimum(torch.maximum(p_lo - p, carry_q - w), zero)
    q_hi = torch.maximum(torch.minimum(p_hi - p, carry_q + w), zero)
    band = load * f_max
    f_lo = torch.minimum(torch.maximum(torch.maximum(-f_max, torch.minimum(-band, f)) - f, carry_f - w), zero)
    f_hi = torch.maximum(torch.minimum(torch.minimum(f_max, torch.maximum(band, f)) - f, carry_f + w), zero)
    v = _clip(net, q_lo + f_lo, q_hi + f_hi)
    # The fresh drive: against the held feed-forward it retires it first; the share lam of the rest is feed-forward.
    retire = torch.where(v * f < 0.0, v.sign() * torch.minimum(v.abs(), f.abs()), zero)
    y = _clip(retire + load * (v - retire), torch.maximum(torch.maximum(f_lo, v - q_hi), torch.minimum(v, zero)),
              torch.minimum(torch.minimum(f_hi, v - q_lo), torch.maximum(v, zero)))
    x = v - y
    # The hand-over of the PD offset to the feed-forward under load (the drive p + f is unchanged by it).
    offset = p + x
    h = load * (load * (offset + f + y) - (f + y))
    h = _clip(h, torch.maximum(torch.maximum(x - q_hi, f_lo - y), torch.maximum(torch.minimum(p, zero),
                                                                                  torch.minimum(offset, zero))),
              torch.minimum(torch.minimum(x - q_lo, f_hi - y), torch.minimum(torch.maximum(p, zero),
                                                                             torch.maximum(offset, zero))))
    x, y = x - h, y + h
    # The requests the filter turns into x and y; the part no channel can execute rides the joint-target request.
    u_q = ((x + (net - v) - carry_q) / w).clamp(-1.0, 1.0)
    u_f = ((y - carry_f) / w).clamp(-1.0, 1.0)
    return u_q, u_f


def split_commands(net_latent: Tensor, load: Tensor, state: Tensor, weight: float) -> tuple[Tensor, Tensor]:
    """The bounded commands ``(u_q, u_f)`` of the sampled net-drive latent ``b`` (``d = clip(b, -1, 1)``, the unit map)
    in the split state ``(..., 8 x J)`` with the load estimate ``lam`` and the command filter's ``weight``."""
    p, f, p_lo, p_hi, f_max, z_q, z_f, _ = split_features(state)
    return ownership_split(load, clip_command(net_latent), p, f, p_lo, p_hi, f_max, z_q, z_f, weight)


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
    # The command filter's weight the split routes through (the environment's env.command_ema_weight; the runner checks).
    command_ema_weight: float = COMMAND_EMA_WEIGHT

    def __post_init__(self) -> None:
        self.command_ema_weight = validate_command_ema_weight(self.command_ema_weight)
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
                "net_drive_map": "clip_to_unit_interval_one_increment_of_the_static_drive_per_step",
                "unexecutable_drive": "issued_on_the_joint_target_request"}


class SplitHead(nn.Module):
    """Load estimate lam in (0, 1) per hand joint from the actor's latent (detached by the caller) and, of the split
    state (8 x J columns), its p and f (HEAD_FEATURES, the leading 2 x J columns). The actor's trunk also reads p and f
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
    "split_commands",
    "split_features",
]
