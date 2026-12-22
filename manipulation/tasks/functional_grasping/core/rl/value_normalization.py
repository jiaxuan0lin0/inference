"""The critic's value normalization: rl_games' RunningMeanStd on the value (SimToolReal's PPO trains with it).

Validated on the KL-collapse study's harness (logs/analysis/kl_collapse_20261111/stopreject_20261115/harness/
train_probe43.py and train_probe48.py, PROBE_VALUE_NORM=rlgames, 11-17 / 11-18; 1 and 2 GPUs) before it became the one
code path of FunctionalGraspingPPO; this module ports exactly those semantics.

The critic network regresses normalized returns. Its output ``v`` therefore means

    V = sqrt(var + 1e-5) * clamp(v, -5, 5) + mean          reward units

wherever a value is read outside the PPO loss: the rollout's stored values, the bootstrap of GAE and of time-outs, any
diagnostic. Inside the loss the network's own output is compared, unclamped, with the clipped normalized return
``clamp((R - mean) / sqrt(var + 1e-5), -5, 5)`` (plain MSE, no value clipping). Advantages stay the raw-unit GAE of the
denormalized values, normalized as before.

The statistics are rl_games' cumulative ones: mean 0, var 1 and count 1 at the start, and once per PPO update, before
its epochs, the rollout's stored values and then its GAE returns are merged in (every row of the storage; Chan's
parallel update with the batch's unbiased variance). Under torch.distributed the batch's count, sum and sum of squares
are all-reduced first, so every rank merges the same three numbers and holds bit-identical statistics. The values the
statistics feed are not preserved when they move (no PopArt rewrite of the last layer), as in rl_games.

The statistics are float64 buffers of this module, which FunctionalGraspingPPO installs as the critic's
``value_normalization`` submodule: they are part of the critic's state dict, so a resume restores them and the Contact ->
AdjustOnTable initialization carries them with the critic weights whose output they interpret.

Monitoring (readouts, once per update; counts kept on the device and summed over ranks): the shares of the update's
returns whose normalized value lies below -5 / above +5 (their targets are clamped), and of the critic outputs
denormalized since the previous update (the rollout's values and its bootstrap) whose network value lay below -5 /
above +5 (cut by the clamp of the denormalization). Whether ordinary values are cut by the clip is read here.
"""
from __future__ import annotations

import contextlib

import torch
from torch import Tensor, nn

VALUE_NORMALIZATION_KIND = "rl_games_running_mean_std"
# rl_games' constants: the variance floor inside the square root and the clip of the normalized value (both directions).
VALUE_EPSILON = 1e-5
VALUE_CLIP = 5.0


class ValueNormalization(nn.Module):
    """The value's running mean / variance / count (float64 scalars) and its two maps (see the module docstring)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("var", torch.ones((), dtype=torch.float64))
        # rl_games starts the count at 1: the prior N(0, 1) weighs as one sample.
        self.register_buffer("count", torch.ones((), dtype=torch.float64))
        # True only inside normalized_output(): the PPO loss reads the network's own output.
        self._normalized_output = False
        # Denormalized outputs since the last readouts: their count (host) and those below -clip / above +clip (device).
        self._output_count = 0
        self._output_clipped: Tensor | None = None

    @staticmethod
    def contract() -> dict:
        return {"kind": VALUE_NORMALIZATION_KIND, "initial": {"mean": 0.0, "var": 1.0, "count": 1.0},
                "statistics": "every_update_rollout_values_then_gae_returns_cumulative_float64_all_ranks",
                "batch_variance": "unbiased", "epsilon": VALUE_EPSILON, "clip": VALUE_CLIP,
                "output": "denormalized_clamped_everywhere_but_the_ppo_loss",
                "loss": "mse_of_the_unclamped_output_and_the_clipped_normalized_return_no_value_clipping",
                "output_preserving": False}

    def scale(self) -> Tensor:
        """sqrt(var + epsilon), float64."""
        return (self.var + VALUE_EPSILON).sqrt()

    def denormalize(self, output: Tensor) -> Tensor:
        """The critic network's output ``output`` in reward units - or unchanged inside normalized_output()."""
        if self._normalized_output:
            return output
        self._count_clipped_output(output)
        # The float64 statistics are rounded to the output's dtype first, as rl_games and the harness compute.
        scale, mean = self.scale().to(output.dtype), self.mean.to(output.dtype)
        return scale * output.clamp(-VALUE_CLIP, VALUE_CLIP) + mean

    @torch.no_grad()
    def _count_clipped_output(self, output: Tensor) -> None:
        clipped = torch.stack(((output < -VALUE_CLIP).sum(), (output > VALUE_CLIP).sum()))
        if self._output_clipped is None or self._output_clipped.device != clipped.device:
            # A normal tensor (also when the first count happens in a rollout's inference mode): updated in place in
            # and outside inference mode.
            with torch.inference_mode(False):
                self._output_clipped = torch.zeros(2, dtype=torch.long, device=clipped.device)
        self._output_clipped.add_(clipped)
        self._output_count += output.numel()

    def critic_hook(self, module: nn.Module, inputs, output: Tensor) -> Tensor:
        """A forward hook on the critic: every critic forward returns reward units (denormalize)."""
        return self.denormalize(output)

    @contextlib.contextmanager
    def normalized_output(self):
        """The PPO loss's scope: the critic's forward returns the network's own (normalized, unclamped) output."""
        if self._normalized_output:
            raise RuntimeError("The value normalization's normalized-output scope does not nest")
        self._normalized_output = True
        try:
            yield
        finally:
            self._normalized_output = False

    @torch.no_grad()
    def update(self, values: Tensor, distributed: bool = False, valid: Tensor | None = None) -> None:
        """Merge every element of ``values`` (reward units) into the statistics: rl_games'
        RunningMeanStd._update_mean_var_count_from_moments with the batch's unbiased variance. ``distributed``: the
        batch is the union of every rank's ``values`` (count, sum and sum of squares all-reduced in float64).
        ``valid``: ``values``' elements that enter (a bool of their element count; None: all) - SAPG leaves the
        discarded episodes' steps out (core/rl/sapg.py)."""
        x = values.detach().reshape(-1).double()
        if valid is None:
            count = x.new_tensor(float(x.numel()))
        else:
            keep = valid.reshape(-1)
            x = torch.where(keep, x, x.new_zeros(()))
            count = keep.sum(dtype=torch.float64)
        moments = torch.stack((count, x.sum(), (x * x).sum()))
        if distributed:
            torch.distributed.all_reduce(moments)
        batch_count, total, total_square = moments.tolist()
        if not batch_count > 1.0:
            raise ValueError("The value normalization needs at least two values per update")
        # Python floats (IEEE double) in the reference's order of operations: every rank computes the same bits.
        mean, var, count = (float(value) for value in torch.stack((self.mean, self.var, self.count)).tolist())
        batch_mean = total / batch_count
        batch_var = max(total_square - batch_count * batch_mean ** 2, 0.0) / (batch_count - 1.0)
        delta = batch_mean - mean
        merged = count + batch_count
        m2 = var * count + batch_var * batch_count + delta ** 2 * count * batch_count / merged
        self.mean.fill_(mean + delta * batch_count / merged)
        self.var.fill_(m2 / merged)
        self.count.fill_(merged)

    @torch.no_grad()
    def normalize(self, returns: Tensor) -> tuple[Tensor, Tensor]:
        """The value loss's targets clamp((returns - mean) / scale, -5, 5) in the returns' dtype, and how many of
        ``returns`` lie below -5 / above +5 when normalized (a (2,) int64 tensor on their device)."""
        scale, mean = self.scale().to(returns.dtype), self.mean.to(returns.dtype)
        normalized = (returns - mean) / scale
        clipped = torch.stack(((normalized < -VALUE_CLIP).sum(), (normalized > VALUE_CLIP).sum()))
        return normalized.clamp(-VALUE_CLIP, VALUE_CLIP), clipped

    @torch.no_grad()
    def readouts(self, target_clipped: Tensor, target_count: int, distributed: bool = False) -> dict[str, float]:
        """Once per update, after normalize: the statistics (mean, std = sqrt(var + epsilon)) and the clip shares, low
        and high, of the update's ``target_count`` returns (``target_clipped`` from normalize) and of the critic outputs
        denormalized since the previous readouts, whose counts restart here. ``distributed``: counts summed over ranks
        (one all-reduce; every rank calls it)."""
        device = target_clipped.device
        output_clipped = (torch.zeros(2, dtype=torch.long, device=device) if self._output_clipped is None
                          else self._output_clipped.to(device))
        counts = torch.cat((target_clipped.to(torch.float64), output_clipped.to(torch.float64),
                            torch.tensor([float(target_count), float(self._output_count)], dtype=torch.float64,
                                         device=device)))
        self._output_count = 0
        if self._output_clipped is not None:
            self._output_clipped.zero_()
        if distributed:
            torch.distributed.all_reduce(counts)
        target_low, target_high, output_low, output_high, targets, outputs = counts.tolist()

        def share(part: float, total: float) -> float:
            return part / total if total > 0.0 else 0.0

        return {"mean": float(self.mean), "std": float(self.scale()),
                "target_clip_fraction": share(target_low + target_high, targets),
                "target_clip_low_fraction": share(target_low, targets),
                "target_clip_high_fraction": share(target_high, targets),
                "output_clip_low_fraction": share(output_low, outputs),
                "output_clip_high_fraction": share(output_high, outputs)}


__all__ = ["VALUE_CLIP", "VALUE_EPSILON", "VALUE_NORMALIZATION_KIND", "ValueNormalization"]
