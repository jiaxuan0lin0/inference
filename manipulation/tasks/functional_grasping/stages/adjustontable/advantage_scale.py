"""AdjustOnTable's conditional advantage scale (v209 recipe, exp/aot-bg10-g999-20261030 conditional_scale.py).

One shared predictor of the raw advantage's conditional second moment, v(s) ~ E[A_raw^2 | s], reads the critic's
detached hidden features (the input of its final linear layer, every Sequential slot executed) and a constant zero
column, and weights every row by A_i / sqrt(v_old(s_i) + floor * R_old^2) before the rollout's usual normalization;
R_old^2 is the previous rollout's controlled second moment of A_raw (global across ranks; the first rollout uses its
own). After PPO's update the predictor fits this rollout's controlled rows (Gaussian negative log-likelihood of A_raw
with variance v, clamped log v, its own Adam, gradients averaged across ranks, no clipping). Its creation and fits never
consume the policy's random stream. Under SAPG it weights and fits every block's rows alike (core/rl/sapg.py).
It has no target-indexed parameter, table or statistic. A recurrent critic's features are its final-linear inputs saved
at act time (the weights) and re-evaluated over the rollout's saved sequences after the update (the fit).
agent.advantage_scale.enabled False (12-09 ablation): no predictor at all - the raw GAE goes to the usual normalization
(core/rl/ppo.py, core/rl/sapg.py without a weighting), nothing is captured, fitted or saved, and the contract's
training.advantage_scale is NO_ADVANTAGE_SCALE_CONTRACT.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from ...core.rl.ppo import SCALE_FEATURES_KEY
from ...core.rl.sapg import preserved_buffers

ADVANTAGE_SCALE_KIND = "conditional_second_moment_inverse_rms"
FEATURE_KIND = "critic_final_linear_input_plus_constant_zero"
RECURRENT_FEATURE_KIND = FEATURE_KIND + "_saved_sequences_post_update_refresh"
FIT_LOSS_KIND = "gaussian_nll_clamped_fp32"
LOG_VARIANCE_BOUND = 30.0
INIT_SEED = 424242
FIT_SEED = 600000
# The contract's training.advantage_scale of a run without the scale (agent.advantage_scale.enabled False).
NO_ADVANTAGE_SCALE_CONTRACT = {"kind": "none", "advantages": "raw_gae_then_the_usual_normalization"}


@dataclass
class AdvantageScaleConfig:
    # The denominator's floor relative to the lagged global second moment R_old^2.
    floor: float = 0.01
    hidden_dim: int = 64
    learning_rate: float = 1.0e-3
    # The fit after each update: passes over the rollout's controlled rows and minibatches per pass.
    epochs: int = 5
    mini_batches: int = 4
    # Rows per feature forward pass; every rank runs the same number of passes.
    chunk: int = 8192
    diagnostic_samples: int = 4096

    def __post_init__(self) -> None:
        if not (math.isfinite(self.floor) and self.floor > 0.0):
            raise ValueError("advantage_scale.floor must be positive")
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0.0):
            raise ValueError("advantage_scale.learning_rate must be positive")
        for name in ("hidden_dim", "epochs", "mini_batches", "chunk", "diagnostic_samples"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"advantage_scale.{name} must be a positive integer")


def advantage_scale_config(entry: dict) -> AdvantageScaleConfig | None:
    """agent.advantage_scale: the predictor's configuration, or None when ``enabled`` is False."""
    values = dict(entry)
    enabled = values.pop("enabled")
    if type(enabled) is not bool:
        raise ValueError("advantage_scale.enabled must be a bool")
    return AdvantageScaleConfig(**values) if enabled else None


def critic_features(critic):
    """The critic's final-linear input plus a constant zero column, detached, the critic's buffers untouched."""

    @torch.no_grad()
    def features(observations) -> torch.Tensor:
        with preserved_buffers(critic):
            hidden = critic.hidden_output(observations)
        return torch.cat((hidden, hidden.new_zeros(len(hidden), 1)), -1).detach()

    return features


def saved_critic_features(observations) -> torch.Tensor:
    """A recurrent critic's saved features (FunctionalGraspingPPO.scale_rows)."""
    return observations[SCALE_FEATURES_KEY].detach()


class AdvantageScale:
    """The predictor, its optimizer and the lagged global second moment (see the module docstring)."""

    def __init__(self, critic, config: AdvantageScaleConfig, device, distributed: bool = False) -> None:
        self.recurrent = bool(getattr(critic, "is_recurrent", False))
        self.features = saved_critic_features if self.recurrent else critic_features(critic)
        self.config = config
        self.device = torch.device(device)
        self.distributed = distributed
        self.fits = 0
        feature_dim = critic.hidden_output_dim() + 1
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(INIT_SEED)
            self.head = nn.Sequential(nn.Linear(feature_dim, config.hidden_dim), nn.ELU(),
                                      nn.Linear(config.hidden_dim, 1)).to(self.device)
        with torch.no_grad():
            # A constant predictor (log v = 0) until the first fit: the first update is the unweighted one.
            self.head[-1].weight.zero_()
            self.head[-1].bias.zero_()
        # The same initial head on every rank: its fixed seed (INIT_SEED, on the CPU) - no broadcast; a rank-local run's
        # setup agreement compares parameter_digest() across ranks (stages/adjustontable/rank_local.py).
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=config.learning_rate)
        self.r2: float | None = None
        self._pending: tuple[torch.Tensor, torch.Tensor] | None = None

    def parameter_digest(self) -> str:
        """The head's parameters' bytes (sha256; one host copy, at setup)."""
        import hashlib

        digest = hashlib.sha256()
        for parameter in self.head.parameters():
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    # The contract and the checkpoint state ----------------------------------------------------------------------------
    def contract(self) -> dict:
        return {"kind": ADVANTAGE_SCALE_KIND, "features": RECURRENT_FEATURE_KIND if self.recurrent else FEATURE_KIND,
                "fit_loss": FIT_LOSS_KIND,
                "init_seed": INIT_SEED, "fit_seed": FIT_SEED, "config": asdict(self.config)}

    def state_dict(self) -> dict:
        return {"contract": self.contract(), "fits": self.fits,
                "head": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
                "optimizer": copy.deepcopy(self.optimizer.state_dict()), "r2": self.r2}

    def validate_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or set(state) != {"contract", "fits", "head", "optimizer", "r2"}:
            raise ValueError("The checkpoint's advantage scale state is missing or malformed")
        if state["contract"] != self.contract():
            raise ValueError("The saved advantage scale differs from this configuration")
        r2 = state["r2"]
        if r2 is not None and (not math.isfinite(float(r2)) or float(r2) < 0):
            raise ValueError("Invalid saved global advantage second moment")
        if type(state["fits"]) is not int or state["fits"] < 0:
            raise ValueError("Invalid saved advantage scale fit count")
        if any(group["lr"] != self.config.learning_rate for group in state["optimizer"]["param_groups"]):
            raise ValueError("Saved advantage scale learning rate differs from its contract")

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.r2 = None if state["r2"] is None else float(state["r2"])
        self.fits = state["fits"]
        self._pending = None
        # Local: every rank loads the same model file, and a rank-local resume folds this rank's failure into its load
        # status (stages/adjustontable/runner.py load) - a collective here would leave a rank that failed earlier in the
        # status exchange while its peers wait in it (fr3-ladder B1: the tampered-shard resume hung).
        self._ensure_finite(*self.head.parameters(),
                            *(value for entry in self.optimizer.state.values() for value in entry.values()
                              if isinstance(value, torch.Tensor)), collective=False)

    def _ensure_finite(self, *values: torch.Tensor, collective: bool = True) -> None:
        """Raise when a value is not finite: on every rank together (one all_reduce(MAX)) when ``collective`` and
        distributed, else on this rank."""
        bad = torch.stack([(~torch.isfinite(value).all()).to(self.device) for value in values]).to(torch.int32)
        if self.distributed and collective:
            torch.distributed.all_reduce(bad, op=torch.distributed.ReduceOp.MAX)
        if bool(bad.any()):
            raise FloatingPointError("Non-finite advantage scale input, loss or gradient; every rank stops")

    def _sum(self, *values: torch.Tensor) -> torch.Tensor:
        total = torch.stack([value.reshape(()).to(torch.float64) for value in values])
        if self.distributed:
            torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        return total

    @torch.no_grad()
    def _quantiles(self, values: torch.Tensor) -> list[float] | None:
        limit = self.config.diagnostic_samples
        sample = values.new_full((limit,), torch.nan)
        count = min(values.numel(), limit)
        if count:
            ids = torch.arange(count, device=values.device) * values.numel() // count
            sample[:count] = values[ids]
        if self.distributed:
            parts = [torch.empty_like(sample) for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather(parts, sample)
            sample = torch.cat(parts)
        sample = sample[torch.isfinite(sample)]
        if not sample.numel():
            return None
        positions = torch.tensor([0.01, 0.5, 0.99], dtype=torch.float64, device=sample.device)
        return torch.quantile(sample.double(), positions).cpu().tolist()

    # The rollout's weights --------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _log_variance(self, observations, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        parts, energy = [], []
        for start in range(0, count, self.config.chunk):
            features = self.features(observations[start:min(count, start + self.config.chunk)])
            parts.append(self.head(features).reshape(-1))
            energy.append(features.double().square().sum(-1))
        raw_z, feature_energy = torch.cat(parts), torch.cat(energy)
        self._ensure_finite(raw_z, feature_energy)
        return raw_z, feature_energy

    @torch.no_grad()
    def weights(self, observations, raw: torch.Tensor, controlled: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """``raw`` (N elements) divided by sqrt(v_old + floor R_old^2) for the flat stored ``observations`` (N rows);
        ``controlled`` the rows that define the second moment and the next fit. Returns the weighted advantages (the
        input's shape) and the logged statistics."""
        flat = raw.reshape(-1)
        keep = controlled.reshape(-1).to(torch.bool)
        self._ensure_finite(flat[keep])
        count, squares = self._sum(keep.sum(), (flat[keep].double() ** 2).sum())
        m2 = float(squares / count.clamp_min(1.0))
        r2 = m2 if self.r2 is None else self.r2
        raw_z, feature_energy = self._log_variance(observations, flat.numel())
        variance = raw_z.clamp(-LOG_VARIANCE_BOUND, LOG_VARIANCE_BOUND).exp().to(flat.dtype)
        floor = self.config.floor * r2
        scaled = flat / torch.sqrt(variance + floor)
        self._pending = (flat.detach().clone(), keep.clone())
        self.r2 = m2
        ratio = (variance[keep] / max(r2, 1e-12)).double()
        active, calibration, log_ratio, below, above, energy = self._sum(
            (variance[keep] < floor).sum(), (flat[keep].double() ** 2 / variance[keep].double()).sum(),
            ratio.clamp_min(1e-12).log().sum(), (raw_z[keep] < -LOG_VARIANCE_BOUND).sum(),
            (raw_z[keep] > LOG_VARIANCE_BOUND).sum(), feature_energy[keep].sum())
        n = float(count.clamp_min(1.0))
        stats = {"advantage_scale_floor_active": float(active) / n,
                 "advantage_scale_calibration": float(calibration) / n,
                 "advantage_scale_mean_log_relative_v": float(log_ratio) / n,
                 "advantage_scale_r2": r2,
                 "advantage_scale_raw_z_below_fraction": float(below) / n,
                 "advantage_scale_raw_z_above_fraction": float(above) / n,
                 "advantage_scale_feature_rms": math.sqrt(float(energy) / n / self.head[0].in_features)}
        coefficient = torch.rsqrt(variance + floor)
        for label, values in (("raw_z", raw_z[keep]), ("coefficient", coefficient[keep])):
            quantiles = self._quantiles(values)
            if quantiles is not None:
                stats.update({f"advantage_scale_{label}_{q}": value for q, value in zip(("q01", "q50", "q99"), quantiles)})
        return scaled.reshape(raw.shape), stats

    # The fit after the update -----------------------------------------------------------------------------------------
    def fit(self, observations) -> dict:
        """Fits the predictor on the controlled rows of the rollout whose weights were last computed (they index the
        stored ``observations``). Every rank takes exactly epochs x mini_batches optimizer steps with one gradient
        all-reduce each and the same number of feature passes."""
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
                # A rank without remaining rows still joins the critic's collectives; the dummy row is discarded.
                value = self.features(observations[selected] if selected.numel() else observations[:1])
                if selected.numel():
                    parts.append(value)
            features = (torch.cat(parts).detach() if parts
                        else torch.zeros((0, self.head[0].in_features), device=self.device))
            target = raw[ids].detach().double().square().to(features.dtype)
        self._ensure_finite(features, target)
        n = features.shape[0]
        batch = math.ceil(n / self.config.mini_batches) if n else 0
        loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        loss_count = torch.zeros_like(loss_sum)
        grad_norm_sum = torch.zeros_like(loss_sum)
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(FIT_SEED + self.fits)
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
                        loss = loss_sum.new_zeros(())
                    flat = torch.cat([g.reshape(-1) for g in grads])
                    if self.distributed:
                        torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
                        flat /= torch.distributed.get_world_size()
                    self._ensure_finite(loss, flat)
                    grad_norm_sum += flat.double().norm()
                    offset = 0
                    for parameter in parameters:
                        size = parameter.numel()
                        parameter.grad = flat[offset:offset + size].view_as(parameter).clone()
                        offset += size
                    self.optimizer.step()
        self.fits += 1
        self._ensure_finite(*parameters)
        total = self._sum(loss_sum, loss_count)
        steps = self.config.epochs * self.config.mini_batches
        return {"advantage_scale_fit_nll": float(total[0] / total[1].clamp_min(1.0)),
                "advantage_scale_fit_grad_norm_mean": float(grad_norm_sum) / steps}


__all__ = ["ADVANTAGE_SCALE_KIND", "NO_ADVANTAGE_SCALE_CONTRACT", "AdvantageScale", "AdvantageScaleConfig",
           "advantage_scale_config", "critic_features"]
