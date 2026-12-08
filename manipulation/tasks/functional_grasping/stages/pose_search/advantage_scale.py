"""The shared conditional advantage scale (2026-10-21; the joint-training root cause, gpt-6-astra round 72).

In the shared PPO update a target that already succeeds keeps a raw advantage (returns - values) of standard deviation
3.5-5.6 (success timing, closeness, the rare failure), while a target that has never succeeded has only its dense progress
signal (0.2-0.6). With one rollout-wide normalization and one optimizer step for every target, the never-succeeded targets
then receive under 1 % of the policy gradient each for the whole run (logs/training/place_search_20261014, scripts/
signal_share.py) and their behaviour stops being learned from their own experience.

One shared predictor of the raw advantage's conditional second moment, v(s) ~ E[A_raw^2 | s], reads the critic's features
(detached) with the episode noise scale's log b, which the critic reads too, and weights every controlled transition by

    A_i / sqrt(v_old(s_i) + floor * R_old^2),

R_old^2 the previous rollout's controlled-sample second moment of A_raw (global across ranks) - before the rollout's usual
normalization (agents/ppo.py). v_old is the predictor fitted on earlier rollouts, frozen while the rollout's weights are
computed; after PPO's update the predictor is fitted on this rollout (Gaussian negative log-likelihood of A_raw with
variance v, the critic's features detached, its own optimizer outside the PPO loss and its gradient clipping). The floor
bounds a nearly deterministic state's inverse weight at 1 / sqrt(floor) times the global inverse RMS. It has no
target-indexed parameter, table or statistic: the scale comes from the state's features, so it applies unchanged to new
objects and grasp targets. A constant predictor reproduces the unweighted update (the rollout normalization removes a
common factor). This is a state-dependent weighting of the actor's surrogate - it changes which states receive
optimization effort - not an unbiased estimate of the original policy gradient; the rewards, the critic's targets and GAE
are unchanged."""

from __future__ import annotations


import copy
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
from torch import nn

ADVANTAGE_SCALE_KIND = "conditional_second_moment_inverse_rms"
LOG_VARIANCE_BOUND = 30.0


@dataclass
class ConditionalAdvantageScaleConfig:
    # The denominator's floor relative to the lagged global second moment R_old^2.
    floor: float = 0.01
    hidden_dim: int = 64
    learning_rate: float = 1.0e-3
    # The fit after each update: passes over the rollout's controlled transitions and minibatches per pass.
    epochs: int = 5
    mini_batches: int = 4
    # Transitions per feature forward pass.
    chunk: int = 8192

    def __post_init__(self) -> None:
        if not (math.isfinite(self.floor) and self.floor > 0.0):
            raise ValueError("conditional_advantage_scale.floor must be positive")
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0.0):
            raise ValueError("conditional_advantage_scale.learning_rate must be positive")
        for name in ("hidden_dim", "epochs", "mini_batches", "chunk"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"conditional_advantage_scale.{name} must be a positive integer")


def conditional_advantage_scale_config(train_cfg: dict) -> ConditionalAdvantageScaleConfig | None:
    """The runner configuration's advantage_scale entry (only the place search's runner declares one), else None."""
    entry = train_cfg.get("conditional_advantage_scale")
    return None if entry is None else ConditionalAdvantageScaleConfig(**entry)


class ConditionalAdvantageScale:
    """The shared predictor, its optimizer and the lagged global second moment (see the module docstring).

    ``features`` maps a flat batch of stored observations to the predictor's input (N, ``feature_dim``) without gradient
    into the critic; ``distributed`` averages the fit's gradients and the second moment across ranks."""

    def __init__(self, features: Callable[[object], torch.Tensor], feature_dim: int, config: ConditionalAdvantageScaleConfig,
                 device: str | torch.device, distributed: bool = False) -> None:
        self.features = features
        self.config = config
        self.device = torch.device(device)
        self.distributed = distributed
        self.head = nn.Sequential(nn.Linear(feature_dim, config.hidden_dim), nn.ELU(),
                                  nn.Linear(config.hidden_dim, 1)).to(self.device)
        with torch.no_grad():
            # A constant predictor (log v = 0) until the first fit: the first update is the unweighted one.
            self.head[-1].weight.zero_()
            self.head[-1].bias.zero_()
        if distributed:
            for parameter in self.head.parameters():
                torch.distributed.broadcast(parameter.data, src=0)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=config.learning_rate)
        self.r2: float | None = None
        self._pending: tuple[torch.Tensor, torch.Tensor] | None = None

    # The contract and the checkpoint state ------------------------------------------------------------------------
    def contract(self) -> dict:
        # The v27 record keeps the removed on/off setting at its only value, first.
        return {"kind": ADVANTAGE_SCALE_KIND, "config": {**asdict(self.config)}}

    def state_dict(self) -> dict:
        return {"kind": ADVANTAGE_SCALE_KIND, "head": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
                "optimizer": copy.deepcopy(self.optimizer.state_dict()), "r2": self.r2}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("kind") != ADVANTAGE_SCALE_KIND:
            raise ValueError("The checkpoint's advantage scale state is missing or of another kind.")
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.r2 = None if state["r2"] is None else float(state["r2"])

    # The rollout's weights ----------------------------------------------------------------------------------------
    def _sum(self, *values: torch.Tensor) -> torch.Tensor:
        total = torch.stack([value.reshape(()).to(torch.float64) for value in values])
        if self.distributed:
            torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        return total

    @torch.no_grad()
    def _log_variance(self, observations, count: int) -> torch.Tensor:
        parts = []
        for start in range(0, count, self.config.chunk):
            stop = min(count, start + self.config.chunk)
            parts.append(self.head(self.features(observations[start:stop])).reshape(-1))
        return torch.cat(parts).clamp(-LOG_VARIANCE_BOUND, LOG_VARIANCE_BOUND)

    @torch.no_grad()
    def weights(self, observations, raw: torch.Tensor, controlled: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """``raw`` (any shape, N elements) divided by sqrt(v_old + floor R_old^2) for the flat stored ``observations``
        (N transitions); ``controlled`` (N) the transitions PPO's actor learns from. Keeps this rollout's raw
        advantages for the fit and its second moment for the next rollout's floor. Returns the weighted advantages (the
        input's shape) and the logged statistics."""
        flat = raw.reshape(-1)
        keep = controlled.reshape(-1).to(torch.bool)
        count, squares = self._sum(keep.sum(), (flat[keep].double() ** 2).sum())
        m2 = float(squares / count.clamp_min(1.0))
        r2 = m2 if self.r2 is None else self.r2
        variance = self._log_variance(observations, flat.numel()).exp().to(flat.dtype)
        floor = self.config.floor * r2
        scaled = flat / torch.sqrt(variance + floor)
        self._pending = (flat.detach().clone(), keep.clone())
        self.r2 = m2
        # Statistics over the controlled transitions (global): the floor's activity, the predicted scale relative to
        # the global one and the calibration of the predictor on the new rollout (E[A^2 / v] ~ 1 when calibrated).
        ratio = (variance[keep] / max(r2, 1e-12)).double()
        active, calibration, log_ratio = self._sum(
            (variance[keep] < floor).sum(), (flat[keep].double() ** 2 / variance[keep].double()).sum(),
            ratio.clamp_min(1e-12).log().sum())
        n = float(count.clamp_min(1.0))
        stats = {"advantage_scale_floor_active": float(active) / n,
                 "advantage_scale_calibration": float(calibration) / n,
                 "advantage_scale_mean_log_relative_v": float(log_ratio) / n,
                 "advantage_scale_r2": r2}
        return scaled.reshape(raw.shape), stats

    # The fit after the update -------------------------------------------------------------------------------------
    def fit(self, observations) -> dict:
        """Fits the predictor on the rollout whose weights were last computed (its controlled transitions), the
        critic's features detached; returns the fit's statistics. Every rank takes exactly epochs x mini_batches
        optimizer steps with one gradient all-reduce each (a rank whose minibatch is empty contributes a zero gradient),
        so the ranks' collectives always match whatever their transition counts. Feature extraction also takes the
        same number of chunks on every rank: the critic may contain SyncBatchNorm, even under no_grad()."""
        if self._pending is None:
            return {}
        raw, keep = self._pending
        self._pending = None
        ids = torch.nonzero(keep).flatten()
        parameters = list(self.head.parameters())
        with torch.no_grad():
            chunks = math.ceil(ids.numel() / self.config.chunk)
            if self.distributed:
                count = torch.tensor(chunks, dtype=torch.int64, device=self.device)
                torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
                chunks = int(count.item())
            parts = []
            for chunk in range(chunks):
                selected = ids[chunk * self.config.chunk:(chunk + 1) * self.config.chunk]
                # A rank with no remaining controlled rows still participates in the critic's collectives.
                # The dummy row is discarded; it never enters the predictor loss or second moment.
                value = self.features(observations[selected] if selected.numel() else observations[:1])
                if selected.numel():
                    parts.append(value)
            features = (torch.cat(parts).detach() if parts
                        else torch.zeros((0, self.head[0].in_features), device=self.device))
            target = raw[ids].detach().double().square().to(features.dtype)
        n = features.shape[0]
        batch = math.ceil(n / self.config.mini_batches) if n else 0
        loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        loss_count = torch.zeros((), dtype=torch.float64, device=self.device)
        for _ in range(self.config.epochs):
            order = torch.randperm(n, device=features.device)
            for step in range(self.config.mini_batches):
                chosen = order[step * batch:(step + 1) * batch]
                if chosen.numel():
                    log_v = self.head(features[chosen]).reshape(-1).clamp(-LOG_VARIANCE_BOUND, LOG_VARIANCE_BOUND)
                    loss = 0.5 * (log_v + target[chosen] * torch.exp(-log_v)).mean()
                    grads = torch.autograd.grad(loss, parameters)
                    loss_sum += loss.detach().double()
                    loss_count += 1.0
                else:
                    grads = [torch.zeros_like(parameter) for parameter in parameters]
                flat = torch.cat([g.reshape(-1) for g in grads])
                if self.distributed:
                    torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
                    flat /= torch.distributed.get_world_size()
                offset = 0
                for parameter in parameters:
                    size = parameter.numel()
                    parameter.grad = flat[offset:offset + size].view_as(parameter).clone()
                    offset += size
                self.optimizer.step()
        total = self._sum(loss_sum, loss_count)
        return {"advantage_scale_fit_nll": float(total[0] / total[1].clamp_min(1.0))}


__all__ = ["ADVANTAGE_SCALE_KIND", "ConditionalAdvantageScale", "ConditionalAdvantageScaleConfig", "conditional_advantage_scale_config"]
