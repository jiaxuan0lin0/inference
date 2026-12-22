
from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Protocol

import torch
from manipulation.tensor_constants import constant_like
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from ..checkpoint.schema import IncompatibleCheckpoint
from .distributed_normalization import (
    distributed_batch_moments,
    enable_distributed_normalization,
    normalize_distributed_advantages,
    synchronize_batch_norm_buffers,
)
from .model.action_mapping import ACTION_LAYOUTS, action_layout_of_width
from .model.model import LOG_STD_CAP
from .sapg import preserved_buffers
from .sequence_storage import TruncatedRolloutStorage
from .update_diagnostics import UpdateDiagnostics
from .value_normalization import ValueNormalization

KL_SPLIT_NAMES = ("kl_base", "kl_hand_position", "kl_feedforward_mean", "kl_feedforward_std", "kl_top1pct_share")
# The share of the minibatch KL carried by its largest (sample, action dimension) elements (the place search's std
# readout, Codex 10-14: a few elements pinned the adaptive learning rate in GOTc); the last KL_SPLIT_NAMES entry, computed
# and logged only in the place search (PPOWithKLLogging.search_readouts).
KL_TOP_FRACTION = 0.01
# Logged wall time of the learning phase (seconds, the maximum over ranks), in execution order.
UPDATE_TIME_NAMES = ("compute_returns", "curriculum_sync", "before_update", "ppo", "metrics", "after_update")
# A recurrent critic's advantage-scale features (its final-linear input plus a constant zero column), as the observation
# key of the rows the advantage scale reads (FunctionalGraspingPPO.scale_rows).
SCALE_FEATURES_KEY = "critic_scale_features"
# Lanes per sequence forward when the saved rollout sequences are re-evaluated.
SEQUENCE_LANE_CHUNK = 2048
# The KL-adaptive rule of the actor's learning rate (agent.algorithm.kl_schedule, 12-10): rsl_rl's before every
# minibatch's step, or rl_games' AdaptiveScheduler (schedule_type "standard", as SimToolReal uses it) once per epoch on
# the epoch's mean minibatch KL averaged over the ranks, the rate held within the epoch (11-05 4f6fe8cbf, removed in
# 4a252b770, ported back).
KL_SCHEDULES = ("minibatch", "epoch_mean")


def kl_group_split(old_params, new_params, controlled: torch.Tensor | None = None,
                   top_share: bool = True) -> torch.Tensor | None:
    pairs = (old_params, new_params)
    if not all(isinstance(params, (tuple, list)) and len(params) == 2
               and all(isinstance(value, torch.Tensor) for value in params) for params in pairs):
        return None
    (old_mean, old_std), (new_mean, new_std) = old_params, new_params
    if old_mean.shape[-1] not in [layout.action_dim for layout in ACTION_LAYOUTS]:
        return None
    layout = action_layout_of_width(old_mean.shape[-1])
    base, position = layout.base_dim, layout.position_dim
    if controlled is not None:
        keep = controlled.reshape(-1).to(torch.bool)
        if not bool(keep.any()):
            return None
        old_mean, old_std, new_mean, new_std = old_mean[keep], old_std[keep], new_mean[keep], new_std[keep]
    with torch.no_grad():
        variance = new_std.square()
        std_term = torch.log(new_std / old_std) + old_std.square() / (2.0 * variance) - 0.5
        mean_term = (old_mean - new_mean).square() / (2.0 * variance)
        per_dim = std_term + mean_term
        parts = [per_dim[..., :base].sum(dim=-1), per_dim[..., base:position].sum(dim=-1)]
        parts += [mean_term[..., position:].sum(dim=-1), std_term[..., position:].sum(dim=-1)]
        if not top_share:
            return torch.stack([part.mean() for part in parts])
        flat = per_dim.flatten()
        top = torch.topk(flat, max(1, int(KL_TOP_FRACTION * flat.numel()))).values.sum()
        share = top / flat.sum().clamp_min(torch.finfo(flat.dtype).tiny)
        return torch.stack([part.mean() for part in parts] + [share])


def control_masked_advantages(advantages: torch.Tensor, controlled: torch.Tensor, distributed: bool
                              ) -> tuple[torch.Tensor, float]:
    flat = advantages.reshape(-1)
    keep = controlled.reshape(-1).to(torch.bool)
    selected = flat[keep].reshape(-1, 1)
    total = torch.tensor(float(flat.numel()), device=flat.device, dtype=torch.float64)
    if distributed:
        count, mean, m2 = distributed_batch_moments(selected)
        torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        count = count.to(torch.float64)
    else:
        count = torch.tensor(float(selected.shape[0]), device=flat.device, dtype=torch.float64)
        values = selected.double()
        mean = values.mean(dim=0) if selected.shape[0] else values.new_zeros(1)
        m2 = (values - mean).square().sum(dim=0)
    if not float(count) > 0.0:
        return torch.zeros_like(advantages), 0.0
    std = (m2 / (count - 1.0).clamp_min(1.0)).sqrt()
    scale = float(total / count)
    normalized = (flat - mean.to(flat.dtype).reshape(())) / (std.to(flat.dtype).reshape(()) + 1e-8)
    return torch.where(keep, normalized * scale, torch.zeros_like(flat)).reshape(advantages.shape), scale


NOISE_SCALE_GROUPS = ("low", "full")
# Per scale: summed statistics over the controlled samples (the KL of the scheduler's minibatches, the first minibatch's KL -
# before any optimizer step -, |log ratio|, clipped samples, clipped positive-advantage samples, the network's base std of the
# pose and hand dims) and their counts; the positive-advantage samples (the clipped-positive share's denominator); the
# rollout's controlled transitions (unique exposure - the minibatch counts repeat them once per epoch).
NOISE_SCALE_FIELDS = ("kl_sum", "kl_count", "kl_first_sum", "kl_first_count", "abs_log_ratio_sum", "clipped_sum",
                      "clipped_positive_sum", "base_pose_std_sum", "base_hand_std_sum", "ratio_count", "positive_count",
                      "rollout_count")


def reduce_noise_scale_statistics(sums: torch.Tensor, distributed: bool) -> dict[str, float]:
    totals = sums.detach().to(torch.float64).clone()
    if distributed:
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    field = {name: index for index, name in enumerate(NOISE_SCALE_FIELDS)}
    out: dict[str, float] = {}
    for row, scale in enumerate(NOISE_SCALE_GROUPS):
        kl_count = float(totals[row, field["kl_count"]])
        first_count = float(totals[row, field["kl_first_count"]])
        ratio_count = float(totals[row, field["ratio_count"]])
        out[f"kl_noise_{scale}"] = float(totals[row, field["kl_sum"]]) / kl_count if kl_count else 0.0
        out[f"kl_noise_{scale}_first"] = float(totals[row, field["kl_first_sum"]]) / first_count if first_count else 0.0
        for name in ("abs_log_ratio", "clipped", "clipped_positive", "base_pose_std", "base_hand_std"):
            out[f"noise_{name}_{scale}"] = (float(totals[row, field[f"{name}_sum"]]) / ratio_count
                                           if ratio_count else 0.0)
        out[f"noise_samples_{scale}"] = ratio_count
        positive = float(totals[row, field["positive_count"]])
        # Of the positive-advantage samples, the share whose likelihood ratio left the clip range upward (their
        # improving surrogate gradient is clipped).
        out[f"noise_clipped_positive_share_{scale}"] = (float(totals[row, field["clipped_positive_sum"]]) / positive
                                                        if positive else 0.0)
        out[f"noise_rollout_samples_{scale}"] = float(totals[row, field["rollout_count"]])
    total = out["noise_samples_low"] + out["noise_samples_full"]
    out["noise_low_controlled_share"] = out["noise_samples_low"] / total if total else 0.0
    rollout = out["noise_rollout_samples_low"] + out["noise_rollout_samples_full"]
    out["noise_rollout_low_share"] = out["noise_rollout_samples_low"] / rollout if rollout else 0.0
    return out


class _NoiseScaleRecorder:

    def __init__(self, clip_param: float, device, group: str) -> None:
        self.group = group
        self.clip = float(clip_param)
        self.sums = torch.zeros(len(NOISE_SCALE_GROUPS), len(NOISE_SCALE_FIELDS), dtype=torch.float64, device=device)
        self.field = {name: index for index, name in enumerate(NOISE_SCALE_FIELDS)}
        self.scales: torch.Tensor | None = None
        self.old_log_prob: torch.Tensor | None = None
        self.advantages: torch.Tensor | None = None
        self.first_minibatch = True

    def observe_batch(self, batch) -> None:
        self.scales = batch.observations[self.group].reshape(-1)
        self.old_log_prob = batch.old_actions_log_prob.reshape(-1)
        self.advantages = batch.advantages.reshape(-1)

    def _masks(self, count: int, controlled: torch.Tensor | None):
        if self.scales is None or self.scales.numel() != count:
            raise RuntimeError("The noise recorder's stored scales do not match this minibatch.")
        keep = (torch.ones(count, dtype=torch.bool, device=self.scales.device) if controlled is None
                else controlled.reshape(-1).to(torch.bool))
        return keep & (self.scales < 1.0), keep & (self.scales >= 1.0)

    def _add(self, row: int, name: str, value) -> None:
        self.sums[row, self.field[name]] += value

    def record_kl(self, kl: torch.Tensor, controlled: torch.Tensor | None) -> None:
        with torch.no_grad():
            raw = kl.detach().reshape(kl.shape[0], -1).mean(dim=-1).to(torch.float64)
            for row, mask in enumerate(self._masks(raw.shape[0], controlled)):
                count = mask.sum()
                self._add(row, "kl_sum", raw[mask].sum())
                self._add(row, "kl_count", count)
                if self.first_minibatch:
                    self._add(row, "kl_first_sum", raw[mask].sum())
                    self._add(row, "kl_first_count", count)
            self.first_minibatch = False

    def record_log_prob(self, log_prob: torch.Tensor, std: torch.Tensor, controlled: torch.Tensor | None) -> None:
        with torch.no_grad():
            flat = log_prob.detach().reshape(-1).to(torch.float64)
            log_ratio = flat - self.old_log_prob.to(torch.float64)
            ratio_deviation = (log_ratio.exp() - 1.0).abs()
            clipped = ratio_deviation > self.clip
            positive = clipped & (self.advantages > 0.0) & (log_ratio > 0.0)
            base = std.detach().to(torch.float64) / self.scales.to(torch.float64).unsqueeze(-1)
            base_dim = action_layout_of_width(base.shape[-1]).base_dim
            for row, mask in enumerate(self._masks(flat.shape[0], controlled)):
                self._add(row, "abs_log_ratio_sum", log_ratio[mask].abs().sum())
                self._add(row, "clipped_sum", clipped[mask].sum())
                self._add(row, "clipped_positive_sum", positive[mask].sum())
                self._add(row, "base_pose_std_sum", base[mask][:, :base_dim].mean(dim=-1).sum())
                self._add(row, "base_hand_std_sum", base[mask][:, base_dim:].mean(dim=-1).sum())
                self._add(row, "ratio_count", mask.sum())
                self._add(row, "positive_count", (self.advantages > 0.0)[mask].sum())

    def record_rollout(self, scales: torch.Tensor, controlled: torch.Tensor | None) -> None:
        with torch.no_grad():
            flat = scales.reshape(-1)
            keep = (torch.ones_like(flat, dtype=torch.bool) if controlled is None
                    else controlled.reshape(-1).to(torch.bool))
            self._add(0, "rollout_count", (keep & (flat < 1.0)).sum())
            self._add(1, "rollout_count", (keep & (flat >= 1.0)).sum())


class _BoundsLoss:
    """The bounds loss on the FR3 D2 policy mean (agent.algorithm.bounds_loss_*; 12-11, with the clipped action map),
    hand and arm alike. Per sample of a sequence minibatch, with mu the 29 mean latents (7 arm, 22 hand net drives):

    * global: ``coef * sum_dims relu(|mu| - soft_bound)^2`` over all 29 (rl_games' a2c_continuous bound loss);
    * state: ``state_coef * sum_channels relu(discard - allowance)^2`` over the arm's 7 and the hand's 2 x 22 channels,
      the discard [full steps] the executable chain would cut for the clipped mean in the sample's stored state
      (core/control/command_chain.chain_discards: the D2 split with the stored load estimates and split state, the
      hand's feed-forward clip and range clamp, the arm's acceleration limiter, windup and joint-limit clamps from the
      command_chain group). Differentiable in mu inside the clip.

    PPO's loss takes its minibatch mean through the entropy term (entropy_coef 1, SAPG): one backward. Its readouts stay
    on the device and ride the KL's reduction and transfer (rank_means, then metrics on the host): per group (arm,
    hand) the share of mean latents beyond the soft bound, the share of samples with a channel's discard beyond the
    allowance, the mean discard per channel, both terms, the at-bound lead (pressing-at-bound force share: over the
    joints the chain cuts - the arm's windup / joint-limit clamp, the hand's range clamp or feed-forward clip - the
    arm's |q*' - q| / windup bound with q the simulated joints, the hand's static drive |p' + f'| / f_max after the
    step) and, on the update's first minibatch, the norms of the loss's and of the surrogate's gradient on mu."""

    GROUPS = ("arm", "hand")
    # Per group, in this order (rank_means); the lead's sum and count become one share (metrics).
    MINIBATCH_FIELDS = ("mu_outside_share", "discard_share", "discard_mean_per_channel", "global_loss", "state_loss",
                        "lead_sum", "lead_count")

    def __init__(self, coef: float, soft_bound: float, state_coef: float, allowance: float, base_dim: int) -> None:
        self.coef, self.soft_bound, self.state_coef, self.allowance = coef, soft_bound, state_coef, allowance
        self.base_dim = base_dim
        self.chain = None
        self.minibatches: list[torch.Tensor] = []
        self._gradient_norms: torch.Tensor | None = None
        self._probe = True
        self._obs = self._masks = self._actions = None

    def bind(self, arm) -> None:
        """The environment's chain constants: the arm term's (command_chain.ArmChainConstants)."""
        self.chain = arm

    def begin_update(self) -> None:
        self._probe = True

    def observe(self, obs, masks) -> None:
        self._obs, self._masks = obs, masks

    def observe_actions(self, actions: torch.Tensor) -> None:
        self._actions = actions

    def minibatch(self, mean: torch.Tensor) -> torch.Tensor:
        """The per-sample bound term of this minibatch's mean latents (steps, lanes, 29) in its stored states."""
        from ..control.command_chain import COMMAND_CHAIN_KEY, chain_discards
        from .model.d2 import SPLIT_GROUP
        from .sequence_storage import unpad

        if self.chain is None or self._masks is None or self._actions is None:
            raise RuntimeError("The bounds loss needs its chain constants and the minibatch's observations and actions.")
        arm = self.chain
        # The unpadded output's (steps, lanes) samples are the mask's valid entries: their count is known, so the index
        # needs no host synchronization (nonzero_static; masks.T.nonzero's order).
        length = len(self._masks)
        valid = torch.nonzero_static(self._masks.T, size=mean.shape[0] * mean.shape[1])
        steps = (valid[:, 0], valid[:, 1])
        dim = mean.shape[-1]
        flat = mean.reshape(-1, dim)
        split = unpad(self._obs[SPLIT_GROUP], steps, length).reshape(flat.shape[0], -1).to(flat)
        chain = unpad(self._obs[COMMAND_CHAIN_KEY], steps, length).reshape(flat.shape[0], -1).to(flat)
        load = self._actions.reshape(flat.shape[0], -1)[:, dim:].to(flat)
        self._obs = self._masks = self._actions = None
        discards = chain_discards(flat, load, split, chain, arm)
        base = self.base_dim
        excess = torch.relu(flat.abs() - self.soft_bound)
        # Per group: the mean latents' excess, the channels' discards, the joints' lead and which joints the chain cuts.
        groups = ((excess[:, :base], discards.arm, discards.arm_lead, discards.arm > 0.0),
                  (excess[:, base:], torch.cat((discards.hand_position, discards.hand_feedforward), dim=-1),
                   discards.hand_drive, (discards.hand_position > 0.0) | (discards.hand_feedforward > 0.0)))
        terms, readouts = [], []
        for group_excess, discard, lead, at_bound in groups:
            global_term = self.coef * group_excess.square().sum(dim=-1)
            state_term = self.state_coef * torch.relu(discard - self.allowance).square().sum(dim=-1)
            terms.append(global_term + state_term)
            with torch.no_grad():
                lead = lead.detach()
                readouts.append(torch.stack((
                    (group_excess > 0.0).float().mean(), (discard > self.allowance).any(dim=-1).float().mean(),
                    discard.mean(), global_term.mean(), state_term.mean(),
                    torch.where(at_bound, lead, torch.zeros_like(lead)).sum(), at_bound.sum().to(lead.dtype))))
        per_sample = terms[0] + terms[1]
        self.minibatches.append(torch.cat(readouts))
        if self._probe and mean.requires_grad:
            self._probe = False
            self._probe_gradients(mean, per_sample)
        return per_sample.reshape(mean.shape[:-1])

    def _probe_gradients(self, mean: torch.Tensor, per_sample: torch.Tensor) -> None:
        """The loss's gradient on mu now (its own small graph, kept for PPO's backward); PPO's whole gradient on mu
        at its backward (a hook): the surrogate's is the difference (no other actor-loss term reads the mean)."""
        (bounds,) = torch.autograd.grad(per_sample.mean(), mean, retain_graph=True)
        base = self.base_dim

        def norms(total: torch.Tensor) -> None:
            surrogate = total - bounds
            self._gradient_norms = torch.stack((
                bounds[..., :base].norm(), surrogate[..., :base].norm(),
                bounds[..., base:].norm(), surrogate[..., base:].norm())).detach().to(torch.float64)

        mean.register_hook(norms)

    def rank_means(self) -> torch.Tensor:
        """This rank's means over the update's minibatches then the gradient norms (float64; cleared for the next)."""
        values = torch.stack(self.minibatches).to(torch.float64).mean(dim=0)
        self.minibatches = []
        norms = self._gradient_norms
        self._gradient_norms = None
        if norms is None:
            norms = values.new_zeros(4)
        return torch.cat((values, norms))

    def metrics(self, values: list[float]) -> dict[str, float]:
        """The logged readouts of rank_means' reduced values; ``bounds_loss`` the whole term."""
        fields = len(self.MINIBATCH_FIELDS)
        out, total = {}, 0.0
        for index, group in enumerate(self.GROUPS):
            row = dict(zip(self.MINIBATCH_FIELDS, values[index * fields:(index + 1) * fields]))
            bounds_norm, surrogate_norm = values[2 * fields + 2 * index:2 * fields + 2 * index + 2]
            total += row["global_loss"] + row["state_loss"]
            out.update({f"bounds/{group}_{name}": row[name] for name in self.MINIBATCH_FIELDS[:5]})
            # A share without samples (no joint at the chain bound in the update, every rank: the values are already
            # reduced) or a ratio without a surrogate gradient is not logged, on every rank alike.
            if row["lead_count"] > 0:
                out[f"bounds/{group}_at_bound_lead_share"] = row["lead_sum"] / row["lead_count"]
            if surrogate_norm > 0:
                out[f"bounds/{group}_grad_norm_ratio"] = bounds_norm / surrogate_norm
        out["bounds_loss"] = total
        return out


class _BoundsLossActor:
    """Subtracts the bound term from the per-sample entropy PPO's loss reads (loss = ... - entropy.mean()); keeps the
    minibatch's observations, masks and stored actions for it."""

    def __init__(self, actor, bounds: _BoundsLoss) -> None:
        self._actor = actor
        self._bounds = bounds

    def __getattr__(self, name):
        return getattr(self._actor, name)

    def __call__(self, obs, *args, **kwargs):
        self._bounds.observe(obs, kwargs.get("masks"))
        return self._actor(obs, *args, **kwargs)

    def get_output_log_prob(self, actions):
        self._bounds.observe_actions(actions)
        return self._actor.get_output_log_prob(actions)

    @property
    def output_entropy(self):
        entropy = self._actor.output_entropy
        return entropy - self._bounds.minibatch(self._actor.output_distribution_params[0]).reshape(entropy.shape)


class _NoiseRatioActor:

    def __init__(self, actor, recorder: _NoiseScaleRecorder, control) -> None:
        self._actor = actor
        self._recorder = recorder
        self._control = control

    def __getattr__(self, name):
        return getattr(self._actor, name)

    def __call__(self, obs, *args, **kwargs):
        return self._actor(obs, *args, **kwargs)

    def get_output_log_prob(self, actions):
        log_prob = self._actor.get_output_log_prob(actions)
        self._recorder.record_log_prob(log_prob, self._actor.output_std,
                                       None if self._control is None else self._control.controlled)
        return log_prob


class _ControlWeights:

    def __init__(self, group: str, column: int, scale: float) -> None:
        self.group, self.column, self.scale = group, int(column), float(scale)
        self.controlled: torch.Tensor | None = None
        self.old_log_prob: torch.Tensor | None = None
        self.samples = 0
        self.controlled_samples = 0

    def observe(self, obs) -> None:
        self.controlled = obs[self.group][..., self.column] <= 0.5
        self.samples += int(self.controlled.numel())
        self.controlled_samples += int(self.controlled.sum())

    def apply(self, value: torch.Tensor) -> torch.Tensor:
        if self.controlled is None or value.shape[0] != self.controlled.shape[0]:
            raise RuntimeError("The control mask's weights do not match this minibatch.")
        mask = self.controlled.reshape(-1, *([1] * (value.dim() - 1)))
        return torch.where(mask, value * self.scale, torch.zeros_like(value))


class _ControlMaskedActor:

    def __init__(self, actor, weights: _ControlWeights) -> None:
        self._actor = actor
        self._weights = weights

    def __getattr__(self, name):
        return getattr(self._actor, name)

    def __call__(self, obs, *args, **kwargs):
        self._weights.observe(obs)
        return self._actor(obs, *args, **kwargs)

    def get_output_log_prob(self, actions):
        log_prob = self._actor.get_output_log_prob(actions)
        weights = self._weights
        if weights.old_log_prob is None or weights.controlled is None:
            raise RuntimeError("The control mask needs the minibatch's stored log-probabilities.")
        old = weights.old_log_prob.reshape(log_prob.shape).to(log_prob.dtype)
        return torch.where(weights.controlled.reshape(log_prob.shape[:1] + (1,) * (log_prob.dim() - 1)),
                           log_prob, old.detach())

    @property
    def output_entropy(self):
        return self._weights.apply(self._actor.output_entropy)


class _ConditionalStdActor:

    def __init__(self, actor, measurements: list[torch.Tensor]) -> None:
        self._actor = actor
        self._measurements = measurements

    def __getattr__(self, name):
        return getattr(self._actor, name)

    def __call__(self, *args, **kwargs):
        return self._actor(*args, **kwargs)

    def _measure(self) -> None:
        # Latent Gaussian units, before the bounded action map.
        std = self._actor.distribution.std
        base_dim = action_layout_of_width(std.shape[-1]).base_dim
        self._measurements.append(torch.stack((std.detach()[..., :base_dim].mean(),
                                               std.detach()[..., base_dim:].mean())))

    @property
    def output_entropy(self):
        self._measure()
        return self._actor.output_entropy

    @property
    def output_entropy_per_group(self):
        # SAPG's per-channel coefficients read the per-group entropy (core/rl/sapg.py), the same measurement.
        self._measure()
        return self._actor.output_entropy_per_group


class AdvantageWeighting(Protocol):
    def weights(self, observations, advantages: torch.Tensor, controlled: torch.Tensor) -> tuple[torch.Tensor, dict]: ...
    def fit(self, observations) -> dict[str, float]: ...


class RolloutObserver(Protocol):
    def record_step(self) -> None: ...
    def before_update(self) -> None: ...
    def after_update(self) -> dict[str, float]: ...


class RolloutNanCheck:
    """rsl_rl's per-step NaN check of the environment's outputs (rsl_rl.utils.check_nan: every observation group, the
    rewards, the dones) without a host synchronization per step: each step ORs its outputs' per-column NaN flags into one
    device vector; the rollout's end (compute_returns) reads it once and raises check_nan's error for the first output
    that held a NaN. The same outputs are checked (an integer or bool output never holds one); the error comes at the end
    of the rollout instead of at its step.

    ``deferred`` (a rank-local AdjustOnTable run on several ranks): the rollout's end keeps its flags on the device
    instead of reading them; the PPO boundary folds ``pending_failed()`` into its one fail-together reduction and raises
    ``raise_pending()``'s error on every rank together (stages/adjustontable/rank_local.py).

    ``fault_rate_exceeded`` (bound by the runner for a Newton environment: core/newton/solver_health.SolverHealth
    .fault_rate_exceeded, a (1,) device bool): the rollout's solver faults - environments ended and reset after a
    non-finite physics state - above their limit per env-step; read with the NaN flags (no extra host read) and raised
    the same way. ``pool_overflowed`` (bound with it: SolverHealth.pool_overflowed, a (1,) device bool): a shared contact
    buffer of the physics step overflowed during the rollout (contacts dropped in worlds no bit names); the same."""

    def __init__(self) -> None:
        self.flags: torch.Tensor | None = None
        self.columns: list[tuple[str, int]] = []
        self.deferred = False
        self._pending: torch.Tensor | None = None
        self.fault_rate_exceeded: Callable[[], torch.Tensor] | None = None
        self.pool_overflowed: Callable[[], torch.Tensor] | None = None

    def record(self, obs, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        values = [(f"observation group '{key}'", value) for key, value in obs.items()]
        values += [("rewards", rewards), ("dones", dones)]
        values = [(name, value) for name, value in values if value.is_floating_point()]
        if not self.columns:
            self.columns = [(name, value[0].numel()) for name, value in values]
        rows = torch.cat([value.reshape(value.shape[0], -1) for _, value in values], dim=-1)
        flags = torch.isnan(rows).any(dim=0)
        self.flags = flags if self.flags is None else self.flags | flags

    def check(self) -> None:
        if self.flags is None:
            return
        flags, self.flags = self.flags, None
        stops = [check() for check in (self.fault_rate_exceeded, self.pool_overflowed) if check is not None]
        if stops:
            flags = torch.cat((flags, *(stop.reshape(1) for stop in stops)))
        if self.deferred:
            self._pending = flags if self._pending is None else self._pending | flags
            return
        self._raise_flags(flags.cpu().tolist())

    def pending_failed(self) -> torch.Tensor | None:
        """Whether a deferred rollout's outputs held a NaN, its solver faults exceeded their limit or a shared contact
        buffer overflowed: a device bool, no host read (None: nothing pending)."""
        return None if self._pending is None else self._pending.any()

    def raise_pending(self) -> None:
        """Raise the deferred rollouts' error (check_nan's message for the first output that held a NaN), if any;
        clears them either way."""
        pending, self._pending = self._pending, None
        if pending is not None:
            self._raise_flags(pending.cpu().tolist())

    def _raise_flags(self, flags: list[bool]) -> None:
        start = 0
        for name, width in self.columns:
            if any(flags[start:start + width]):
                if name.startswith("observation"):
                    raise ValueError(f"The {name} returned by the environment contains NaN values. This usually "
                                     "indicates a bug in the environment's step() or reset() function.")
                raise ValueError(f"The {name} returned by the environment contain NaN values. This usually indicates a "
                                 f"bug in the environment's {'reward computation' if name == 'rewards' else 'termination logic'}.")
            start += width
        if self.fault_rate_exceeded is not None:
            if flags[start]:
                raise RuntimeError("The rollout's solver faults (environments ended by a non-finite physics state) "
                                   "exceed their limit per env-step (core/newton/solver_health.FAULT_RATE_LIMIT, from "
                                   "FAULT_MIN_COUNT faults on; Metrics/solver/fault_rate): a rate like this is a bug, "
                                   "not an occasional blow-up.")
            start += 1
        if self.pool_overflowed is not None and flags[start]:
            raise RuntimeError("A shared contact buffer of the physics step overflowed in the rollout (core/newton/"
                               "solver_health.POOL_OVERFLOW_COUNTERS: rigid_contact_max, naconmax or the broad-phase "
                               "shape_pairs_max; Metrics/solver/*_peak_share): contacts were dropped in worlds no bit "
                               "names. Raise the capacity above the peak.")


class FunctionalGraspingPPO(PPO):

    before_update_callback: Callable[[], None] | None = None
    # The control mask (the place search's frozen-command verification, mdp/place_verification.py): (observation group,
    # column) of the acting observation's flag that the environment freezes that step's action. The actor's
    # surrogate, entropy and KL leave those steps out (control_masked_advantages, _ControlMaskedActor), the command
    # high-pass monitor treats each as its own episode; their rewards and values stay in the returns and the value loss.
    actor_loss_mask: tuple[str, int] | None = None
    # The place search's std readouts (the KL's top-1 % share, the element-level acting log std); the runner sets it for
    # that task only, so the other stages keep their metric set and per-step cost.
    search_readouts: bool = False
    # The learning-phase wall times (Loss/update_time/*, UPDATE_TIME_NAMES); the runner turns them off in the place
    # search, which keeps its metric set and per-update collectives.
    update_timing: bool = True
    # rsl_rl's per-step NaN check, deferred to the rollout's end (StageRunner installs it in place of check_nan).
    rollout_nan_check: RolloutNanCheck | None = None
    # D2's ownership teacher of the actor's split head (core/rl/split_teacher.py), bound by the runner; None otherwise.
    split_teacher = None
    advantage_weighting = None
    # SAPG's leader-follower update (core/rl/sapg.py LeaderFollowerUpdate), bound by the runner.
    sapg = None
    # (steps, envs) bool: the rollout's discards (the environment's ``extras["discards"]``, its solver faults,
    # core/newton/solver_health.py), allocated at SAPG's first step; SAPG leaves their episodes out of every loss.
    discards: torch.Tensor | None = None
    # A recurrent run's continuation-pool codec with pending memory restores (apply_pending), None otherwise.
    paired_memory = None
    rollout_observers: tuple[RolloutObserver, ...] = ()
    rollout_lane_kind: Callable[[], torch.Tensor] | None = None
    exploration_scale_group: str | None = None
    # Bound from the first rollout or update on: the rollout std summaries (_record_rollout_std), this update's phase
    # times (compute_returns), the advantage scale's statistics and the control mask's controlled share 1 / f
    # (_compute_returns).
    _rollout_std_samples: list | None = None
    _element_std_samples: list | None = None
    _update_times: dict | None = None
    _advantage_scale_stats: dict | None = None
    _control_scale: float = 1.0
    # A recurrent critic's act-time advantage-scale features (steps, training lanes, features) and its capture state.
    _scale_features: torch.Tensor | None = None
    _scale_capture: list | None = None
    # One Adam, one named parameter group per role: the actor's mean network, the critic and the actor's
    # state-independent exploration std. The adaptive schedule reads the actor's KL and sets only the actor's step; the
    # critic and the std keep their configured learning rates. A critic stepped by the actor's KL rule overshoots its
    # fit at the rates the rule reaches in signal-poor phases and is starved after the rule crashes (GOT 10-13:
    # logs/analysis/got_std_lock_20261102). The KL barely sees the std's drift (D x delta^2), while Adam moves a
    # sign-consistent parameter by about its rate per step, so a std at the actor's rate moved as fast as the mean's KL
    # allowed - faster on more GPUs (logs/analysis/kl_collapse_20261111).
    OPTIMIZER_GROUPS = ("actor", "critic", "std")
    # agent.actor_lstm_weight_decay / critic_lstm_weight_decay (configure_lstm_weight_decay, 12-10): a role with a decay
    # > 0 has its LSTM matrices in its own group actor_lstm / critic_lstm, appended after these three.
    lstm_weight_decay = {"actor": 0.0, "critic": 0.0}  # noqa: RUF012 - replaced, never mutated
    # agent.actor_lstm_norm_cap (configure_lstm_norm_cap, 12-12): the cap of the actor's LSTM matrices as a multiple of
    # their nominal initialization norm (0: none), each matrix's Frobenius radius by name, and the (matrix, radius)
    # pairs the step hook projects.
    lstm_norm_cap = 0.0
    lstm_norm_cap_radii = {}  # noqa: RUF012 - replaced, never mutated
    _lstm_norm_caps = ()
    # agent.actor_lstm_rate_ratio (configure_lstm_rate_ratio, 12-13): the actor_lstm group's rate as a fraction of the
    # actor's adaptive rate (1: the actor's rate).
    lstm_rate_ratio = 1.0
    # agent.actor_lstm_square_decay / critic_lstm_square_decay (configure_lstm_square_decay, 12-13; the critic 12-20): per
    # role the coefficient kappa of its LSTM matrices' decay W <- W * (1 - kappa * (lr / r0)^2) per optimizer step (0:
    # none), and kappa / r0^2 - the role's LSTM group's torch weight decay per unit rate.
    lstm_square_decay = {"actor": 0.0, "critic": 0.0}  # noqa: RUF012 - replaced, never mutated
    _lstm_square_decay_per_rate = {"actor": 0.0, "critic": 0.0}  # noqa: RUF012 - replaced, never mutated
    # agent.actor_head_square_decay / critic_head_square_decay (configure_head_square_decay, user 12-20, step 6): per
    # role kappa of its MLP head's hidden Linear weights' decay W <- W * (1 - kappa * (lr / r0)^2) per optimizer step,
    # r0 = 1 / sqrt(3 * fan_in) each tensor's initialization rms (0: none); per decayed tensor (its own group
    # <role>_head_<k>) the parameter's name and r0, and kappa / r0^2 - the group's torch weight decay per unit rate.
    head_square_decay = {"actor": 0.0, "critic": 0.0}  # noqa: RUF012 - replaced, never mutated
    head_square_decay_tensors = {}  # noqa: RUF012 - replaced, never mutated
    _head_square_decay_per_rate = {}  # noqa: RUF012 - replaced, never mutated
    # configure_std_rate_follows_actor: the std group steps at the actor's adaptive rate.
    _std_follows_actor = False

    def __init__(self, *args, learning_rate_ceiling: float | None = None, std_learning_rate: float = 3e-4,
                 use_clipped_value_loss: bool = False, kl_schedule: str = "minibatch", epoch_kl_threshold: float = 0.016,
                 epoch_start_learning_rate: float = 1e-4, epoch_min_learning_rate: float = 1e-6,
                 epoch_max_learning_rate: float = 1e-2, bounds_loss_coef: float = 0.0, bounds_loss_soft_bound: float = 1.1,
                 bounds_loss_state_coef: float = 0.0, bounds_loss_state_allowance: float = 0.1,
                 use_mixed_precision: bool = False, **kwargs) -> None:
        if use_mixed_precision:
            # Isaac Lab 3.1's algorithm field (bfloat16 autocast) belongs to rsl-rl 6; the 5.0.1 update this subclasses
            # runs in float32.
            raise ValueError("FunctionalGraspingPPO updates in float32 (use_mixed_precision must be False)")
        for name, value, low in (("bounds_loss_coef", bounds_loss_coef, 0.0), ("bounds_loss_soft_bound", bounds_loss_soft_bound, None),
                                 ("bounds_loss_state_coef", bounds_loss_state_coef, 0.0),
                                 ("bounds_loss_state_allowance", bounds_loss_state_allowance, 0.0)):
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or (value < 0 if low == 0.0 else value <= 0)):
                raise ValueError(f"{name} must be a finite number ({'>= 0' if low == 0.0 else '> 0'}); got {value!r}")
        self.bounds_loss_coef, self.bounds_loss_soft_bound = float(bounds_loss_coef), float(bounds_loss_soft_bound)
        self.bounds_loss_state_coef = float(bounds_loss_state_coef)
        self.bounds_loss_state_allowance = float(bounds_loss_state_allowance)
        self._bounds_loss: _BoundsLoss | None = None
        if kl_schedule not in KL_SCHEDULES:
            raise ValueError(f"kl_schedule must be one of {KL_SCHEDULES}; got {kl_schedule!r}")
        epoch = {"kl_threshold": epoch_kl_threshold, "start_learning_rate": epoch_start_learning_rate,
                 "min_learning_rate": epoch_min_learning_rate, "max_learning_rate": epoch_max_learning_rate}
        for name, value in epoch.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"epoch_{name} must be a positive finite number; got {value!r}")
        if epoch_min_learning_rate > epoch_max_learning_rate:
            raise ValueError("epoch_min_learning_rate must not exceed epoch_max_learning_rate")
        self.kl_schedule = kl_schedule
        # rl_games' settings, used by "epoch_mean" only.
        self.epoch_schedule = {name: float(value) for name, value in epoch.items()}
        # While set (an epoch_mean update), upstream's per-minibatch assignments of the rate are ignored.
        self._learning_rate_frozen = False
        self._epoch_kls: list[float] = []
        self._epoch_sensitivity: list[float] = []
        # The heads' per-update diagnostics (core/rl/update_diagnostics.py), built at the first update.
        self._diagnostics: UpdateDiagnostics | None = None
        if use_clipped_value_loss:
            # The value loss compares the critic's normalized output with normalized returns (ValueNormalization);
            # upstream's clipped loss would mix them with the stored reward-unit values.
            raise ValueError("FunctionalGraspingPPO's value loss is never clipped (use_clipped_value_loss must be False)")
        if learning_rate_ceiling is not None and (isinstance(learning_rate_ceiling, bool)
                                                  or not math.isfinite(learning_rate_ceiling)
                                                  or learning_rate_ceiling <= 0):
            raise ValueError("learning_rate_ceiling must be positive")
        if (isinstance(std_learning_rate, bool) or not isinstance(std_learning_rate, (int, float))
                or not math.isfinite(std_learning_rate) or std_learning_rate <= 0):
            raise ValueError(f"std_learning_rate must be a positive finite number; got {std_learning_rate!r}")
        # Read by the learning_rate setter from upstream's constructor on.
        self.learning_rate_ceiling = None if learning_rate_ceiling is None else float(learning_rate_ceiling)
        self.std_learning_rate = float(std_learning_rate)
        super().__init__(*args, use_clipped_value_loss=False, **kwargs)
        if self.actor.is_recurrent != self.critic.is_recurrent:
            raise ValueError("The actor and the critic must both be recurrent or both feed-forward")
        if self.bounds_loss_coef or self.bounds_loss_state_coef:
            # The FR3 D2 actor: 7 arm latents, then the hand's 22 net-drive latents (core/rl/model/d2.py).
            layout = getattr(getattr(self.actor, "distribution", None), "layout", None)
            if (layout is None or layout.vector_groups or getattr(self.actor, "split_group", None) is None
                    or not self.actor.is_recurrent or self.entropy_coef != 1.0 or self.schedule != "adaptive"
                    or self.desired_kl is None):
                # Its readout rides the KL's (adaptive schedule); its term enters through the entropy's (coefficient 1).
                raise ValueError("bounds_loss_coef / bounds_loss_state_coef need the recurrent FR3 D2 actor, "
                                 "entropy_coef 1 (SAPG) and the adaptive schedule")
            self._bounds_loss = _BoundsLoss(self.bounds_loss_coef, self.bounds_loss_soft_bound,
                                            self.bounds_loss_state_coef, self.bounds_loss_state_allowance,
                                            layout.base_dim)
        if self.kl_schedule == "epoch_mean" and not (self.actor.is_recurrent and self.schedule == "adaptive"
                                                      and self.desired_kl is not None):
            # Recorded in the recurrent PPO contract; it reads the KL upstream measures for its adaptive schedule.
            raise ValueError("kl_schedule='epoch_mean' needs a recurrent actor and schedule='adaptive' with a desired_kl")
        if self.actor.is_recurrent:
            # Explicit 16-step sequences and their saved starting memory (core/rl/sequence_storage.py).
            if self.actor.recurrent_sequence_length != TruncatedRolloutStorage.sequence_length:
                raise ValueError("The recurrent model's truncation differs from the sequence storage's")
            self.storage.__class__ = TruncatedRolloutStorage
            self.storage.check_sequences(self.num_mini_batches)
        self.critic_learning_rate = float(self.learning_rate)
        (group,) = self.optimizer.param_groups
        actor, critic = list(self.actor.parameters()), list(self.critic.parameters())
        if [id(p) for p in group["params"]] != [id(p) for p in actor + critic]:
            raise RuntimeError("The PPO optimizer must hold exactly the actor's and then the critic's parameters.")
        # The actor names its exploration std itself (core/rl/model/model.py); every task actor has one.
        named = getattr(self.actor, "exploration_std_parameters", None)
        std = [] if named is None else list(named())
        actor_ids = {id(param) for param in actor}
        if not std or any(id(param) not in actor_ids for param in std):
            raise ValueError("The actor must name its trainable state-independent exploration std parameters "
                             "(exploration_std_parameters()); the optimizer's 'std' group would be empty or foreign.")
        excluded = {id(param) for param in std}
        # D2 (core/rl/model/d2.py): the split head belongs to the actor (checkpoints, deployment) but only its teacher
        # trains it - its parameters are outside PPO's optimizer (no PPO step, no Adam moments, no weight decay).
        split_head = getattr(self.actor, "split_head", None)
        if split_head is not None:
            excluded |= {id(param) for param in split_head.parameters()}
        group["params"], group["name"] = [param for param in actor if id(param) not in excluded], "actor"
        self.optimizer.add_param_group({"params": critic, "lr": self.critic_learning_rate, "name": "critic"})
        self.optimizer.add_param_group({"params": std, "lr": self.std_learning_rate, "name": "std"})
        if self.kl_schedule == "epoch_mean":
            # rl_games' start rate is the actor's; agent.algorithm.learning_rate stays the critic's fixed rate.
            self.learning_rate = self.epoch_schedule["start_learning_rate"]
            group["lr"] = self.learning_rate
        # Upstream's schedule writes its rate into every group before each step.
        self.optimizer.register_step_pre_hook(self._hold_fixed_learning_rates)
        # The std cap (user 12-11): every step ends with the std group projected onto log std <= LOG_STD_CAP.
        self.optimizer.register_step_post_hook(self._project_exploration_std)
        # rl_games' value normalization (core/rl/value_normalization.py), every stage: the critic's forward returns reward
        # units (a hook on its output, whatever the critic's class), the PPO loss regresses normalized returns. Its
        # statistics are float64 buffers of the critic (no parameters: the optimizer's groups are unchanged).
        if hasattr(self.critic, "value_normalization"):
            raise ValueError("The critic already carries a value normalization (one PPO per critic)")
        self.critic.value_normalization = ValueNormalization().to(self.device)
        self.critic.register_forward_hook(self.critic.value_normalization.critic_hook)
        if self.is_multi_gpu:
            for model in (self.actor, self.critic, self.rnd):
                if model is not None:
                    enable_distributed_normalization(model)

    @property
    def value_normalization(self) -> ValueNormalization:
        """The critic's value normalization statistics (its ``value_normalization`` submodule)."""
        return self.critic.value_normalization

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value) -> None:
        # The KL-adaptive schedule, a resume and the constructor all assign here. The LSTM runs cap the schedule at
        # 1e-3 instead of rsl_rl's 1e-2 (LSTM line, user 11-01: 1e-2 destroyed MLP and LSTM alike; the LSTM's weak KL
        # response let the schedule push it there).
        if getattr(self, "_learning_rate_frozen", False):
            return
        value = float(value)
        ceiling = self.learning_rate_ceiling
        self._learning_rate = value if ceiling is None else min(value, ceiling)

    def configure_lstm_weight_decay(self, *, actor, critic) -> None:
        """agent.actor_lstm_weight_decay / agent.critic_lstm_weight_decay (12-10): decoupled (AdamW) weight decay lambda of
        a role's LSTM matrices (lstm.weight_ih_l<k>, lstm.weight_hh_l<k>) and of nothing else. A role with lambda > 0 has
        them in its own group, actor_lstm (the actor's KL-adaptive rate, its ceiling included) or critic_lstm (the
        critic's fixed rate); each Adam step is W <- W - lr * lambda * W - lr * adam_step with the group's current lr
        (torch Adam, decoupled_weight_decay). The LSTM biases, the norms, the attention, the MLPs, the std, the split head
        and the advantage scale keep weight decay 0; a role with 0 keeps its group exactly as it is. Setup only, on the
        fresh three-group optimizer."""
        decay = {"actor": actor, "critic": critic}
        for role, value in decay.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{role}_lstm_weight_decay must be a finite number >= 0; got {value!r}")
        if not any(decay.values()):
            return
        if self.optimizer.state or [group["name"] for group in self.optimizer.param_groups] != list(type(self).OPTIMIZER_GROUPS):
            raise RuntimeError("The LSTM weight decay is configured once, on the fresh three-group optimizer")
        for role in ("actor", "critic"):
            if decay[role]:
                self._own_lstm_group(role, float(decay[role]))
        self.lstm_weight_decay = {role: float(value) for role, value in decay.items()}

    def _own_lstm_group(self, role: str, weight_decay: float) -> None:
        """Move a role's LSTM matrices (lstm.weight_ih_l<k>, lstm.weight_hh_l<k>) from its optimizer group into their own
        group <role>_lstm, appended last: the role's rate, the decoupled weight decay ``weight_decay``."""
        lstm = getattr({"actor": self.actor, "critic": self.critic}[role], "lstm", None)
        if not isinstance(lstm, torch.nn.LSTM):
            raise ValueError(f"{role}_lstm_weight_decay needs a recurrent {role} (an nn.LSTM named lstm)")
        matrices = [getattr(lstm, f"weight_{kind}_l{layer}") for layer in range(lstm.num_layers)
                    for kind in ("ih", "hh")]
        own = {id(matrix) for matrix in matrices}
        group = next(group for group in self.optimizer.param_groups if group["name"] == role)
        if not own <= {id(param) for param in group["params"]}:
            raise RuntimeError(f"The {role}'s LSTM matrices are not in its optimizer group")
        group["params"] = [param for param in group["params"] if id(param) not in own]
        self.optimizer.add_param_group({"params": matrices, "lr": group["lr"], "name": f"{role}_lstm",
                                        "weight_decay": weight_decay, "decoupled_weight_decay": True})
        self.OPTIMIZER_GROUPS = (*self.OPTIMIZER_GROUPS, f"{role}_lstm")

    def configure_lstm_norm_cap(self, multiple) -> None:
        """agent.actor_lstm_norm_cap (12-12): the size cap of the actor's LSTM matrices (lstm.weight_ih_l<k>,
        lstm.weight_hh_l<k>), in place of their weight decay. A matrix's radius is ``multiple`` times its nominal
        initialization norm, sqrt(numel / (3 * hidden_size)) - nn.LSTM draws every weight from
        U(-1/sqrt(hidden_size), 1/sqrt(hidden_size)) - so one number serves every input width and hidden size. After
        every optimizer step each matrix is projected onto its own Frobenius ball, W <- W * min(1, R / ||W||_F): an
        upper bound only (a smaller matrix stays as it is); the gradient, Adam's moments and the rates are untouched,
        and the bound does not depend on the learning rate (under the decoupled decay the equilibrium size followed
        sqrt(lr): every cut of the KL schedule started a slow shrink of the matrices;
        logs/analysis/split_design_20261211/r10_impl/r3). 0: no cap. The matrices sit in the actor_lstm group (the
        actor's KL-adaptive rate), made here unless the weight decay made it. Setup only, on the fresh optimizer."""
        if isinstance(multiple, bool) or not isinstance(multiple, (int, float)) or not math.isfinite(multiple) or multiple < 0:
            raise ValueError(f"actor_lstm_norm_cap must be a finite number >= 0; got {multiple!r}")
        if not multiple:
            return
        lstm = getattr(self.actor, "lstm", None)
        if not isinstance(lstm, torch.nn.LSTM):
            raise ValueError("actor_lstm_norm_cap needs a recurrent actor (an nn.LSTM named lstm)")
        if self.optimizer.state or self._lstm_norm_caps:
            raise RuntimeError("The LSTM norm cap is configured once, on the fresh optimizer")
        if "actor_lstm" not in self.OPTIMIZER_GROUPS:
            self._own_lstm_group("actor", 0.0)
        names = [f"weight_{kind}_l{layer}" for layer in range(lstm.num_layers) for kind in ("ih", "hh")]
        radii = {name: float(multiple) * math.sqrt(getattr(lstm, name).numel() / (3.0 * lstm.hidden_size))
                 for name in names}
        self.lstm_norm_cap, self.lstm_norm_cap_radii = float(multiple), radii
        self._lstm_norm_caps = tuple((getattr(lstm, name), radius) for name, radius in radii.items())
        self.optimizer.register_step_post_hook(self._project_lstm_norm)

    def configure_lstm_rate_ratio(self, ratio) -> None:
        """agent.actor_lstm_rate_ratio (12-13): the actor's LSTM matrices (the actor_lstm group) step at ``ratio`` times
        the actor's adaptive rate. Adam moves every entry by about one rate per optimizer step whatever its gradient's
        noise, so the matrices' random rotation per update is proportional to their rate and their growth to its
        square; the heads' rate is set by the KL of 16-step windows, which does not see a recurrent change compound
        over an episode (logs/analysis/split_design_20261211/r10_impl/r3: wd_fit.txt, toy_split_a.txt, the fa7000_*
        replays). 1: the actor's rate. Recorded with the norm cap's contract entry, so it needs the cap (a large
        multiple caps nothing). Setup only, after configure_lstm_norm_cap, on the fresh optimizer."""
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"actor_lstm_rate_ratio must be a finite number > 0; got {ratio!r}")
        if ratio == 1:
            return
        if not self.lstm_norm_cap:
            raise ValueError("actor_lstm_rate_ratio is recorded with agent.actor_lstm_norm_cap: set the cap too")
        if self.optimizer.state:
            raise RuntimeError("The LSTM rate ratio is configured once, on the fresh optimizer")
        self.lstm_rate_ratio = float(ratio)

    def configure_std_rate_follows_actor(self, follows) -> None:
        """agent.std_rate_follows_actor (12-14, experiment): the exploration std parameters (the 'std' group) step at
        the actor's KL-adaptive rate, as in rl_games and rsl_rl (one rate for the policy and its sigma), in place of the
        fixed std_learning_rate. Setup only."""
        if not isinstance(follows, bool):
            raise ValueError(f"std_rate_follows_actor must be a bool; got {follows!r}")
        self._std_follows_actor = follows

    def configure_lstm_square_decay(self, *, actor, critic) -> None:
        """agent.actor_lstm_square_decay / agent.critic_lstm_square_decay (12-13; the critic 12-20, user: the same kappa
        means the same thing for both roles): a role's LSTM matrices (lstm.weight_ih_l<k>, lstm.weight_hh_l<k>) shrink by
        kappa * (lr / r0)^2 per optimizer step, W <- W * (1 - kappa * (lr / r0)^2), with the <role>_lstm group's current
        rate lr (the actor's adaptive rate, the critic's fixed rate) and r0 = 1 / sqrt(3 * hidden_size) of that role's
        LSTM, the rms entry nn.LSTM initializes with. Adam moves
        every entry by about one rate per step whatever its gradient's noise, so the matrices' mean square entry grows
        by D * lr^2 per step (D = 0.91 fitted on three runs: logs/analysis/split_design_20261211/r10_impl/r3/wd_fit.txt).
        A decay proportional to lr (torch's decoupled decay at a constant lambda, configure_lstm_weight_decay) balances
        that at rms^2 = D * lr / (2 * lambda): the size follows sqrt(lr), and every cut of the KL schedule starts a slow
        shrink of the matrices. Proportional to lr^2 it balances at (rms / r0)^2 = D / (2 * kappa) at every rate:
        kappa = 0.114 holds the matrices at about twice their initialization. The decay is torch's decoupled one with
        the group's weight_decay set to kappa * lr / r0^2 before every step (_hold_fixed_learning_rates). 0: none.
        Setup only, on the fresh optimizer; not together with the same role's constant-lambda decay (one weight_decay
        per group)."""
        kappas = {"actor": actor, "critic": critic}
        for role, kappa in kappas.items():
            if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa < 0:
                raise ValueError(f"{role}_lstm_square_decay must be a finite number >= 0; got {kappa!r}")
        if not any(kappas.values()):
            return
        if self.optimizer.state or any(self.lstm_square_decay.values()):
            raise RuntimeError("The LSTM square decay is configured once, on the fresh optimizer")
        per_rate = {"actor": 0.0, "critic": 0.0}
        for role, kappa in kappas.items():
            if not kappa:
                continue
            lstm = getattr({"actor": self.actor, "critic": self.critic}[role], "lstm", None)
            if not isinstance(lstm, torch.nn.LSTM):
                raise ValueError(f"{role}_lstm_square_decay needs a recurrent {role} (an nn.LSTM named lstm)")
            if self.lstm_weight_decay[role]:
                raise ValueError(f"{role}_lstm_square_decay and {role}_lstm_weight_decay both set the {role}_lstm "
                                 "group's decay")
            if f"{role}_lstm" not in self.OPTIMIZER_GROUPS:
                self._own_lstm_group(role, 0.0)
            per_rate[role] = float(kappa) * 3.0 * lstm.hidden_size
        self.lstm_square_decay = {role: float(kappa) for role, kappa in kappas.items()}
        self._lstm_square_decay_per_rate = per_rate

    def configure_head_square_decay(self, *, actor, critic) -> None:
        """agent.actor_head_square_decay / agent.critic_head_square_decay (user 12-20, step 6): the LSTM square decay
        (configure_lstm_square_decay) on a role's MLP head - each hidden Linear weight (heads.hidden_linear_weights: the
        resnet head's branch Linears and its bias-free projection; not the output Linear, no bias, LayerNorm, block
        embedding, attention or std) shrinks by kappa * (lr / r0)^2 per optimizer step, W <- W * (1 - kappa * (lr /
        r0)^2), r0 = 1 / sqrt(3 * fan_in) the rms of the tensor's initialization (nn.Linear's U(+-1 / sqrt(fan_in)),
        recorded per tensor), from its shape - never the drawn values: every rank draws its own initialization before
        rank 0's parameters are broadcast (the first launch of step 6 stopped at the setup agreement on the measured
        values, and each rank would have decayed by its own r0), lr its group's current rate. Each tensor has its own
        group <role>_head_<k> (one weight_decay per group: kappa * lr / r0^2, set before every step by
        _hold_fixed_learning_rates): the actor's at the actor's adaptive rate, the critic's at the critic's fixed rate. Adam's growth D * lr^2 per step balances at (rms / r0)^2 = D / (2 * kappa)
        at every rate (D ~ 0.91: kappa 0.5 holds the matrices near their initialization). 0: none. Setup only, on the
        fresh optimizer; no host read."""
        from .model.heads import hidden_linear_weights

        kappas = {"actor": actor, "critic": critic}
        for role, kappa in kappas.items():
            if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa < 0:
                raise ValueError(f"{role}_head_square_decay must be a finite number >= 0; got {kappa!r}")
        if not any(kappas.values()):
            return
        if self.optimizer.state or any(self.head_square_decay.values()):
            raise RuntimeError("The head square decay is configured once, on the fresh optimizer")
        tensors, per_rate = {}, {}
        for role, kappa in kappas.items():
            if not kappa:
                continue
            model = {"actor": self.actor, "critic": self.critic}[role]
            names = {id(param): name for name, param in model.named_parameters()}
            group = next(group for group in self.optimizer.param_groups if group["name"] == role)
            matrices = hidden_linear_weights(model.mlp)
            own = {id(matrix) for matrix in matrices}
            if not own <= {id(param) for param in group["params"]}:
                raise RuntimeError(f"The {role}'s head weights are not in its optimizer group")
            group["params"] = [param for param in group["params"] if id(param) not in own]
            for index, matrix in enumerate(matrices):
                name = f"{role}_head_{index}"
                r0 = 1.0 / math.sqrt(3.0 * matrix.shape[1])
                self.optimizer.add_param_group({"params": [matrix], "lr": group["lr"], "name": name,
                                                "weight_decay": 0.0, "decoupled_weight_decay": True})
                self.OPTIMIZER_GROUPS = (*self.OPTIMIZER_GROUPS, name)
                tensors[name] = {"parameter": f"{role}.{names[id(matrix)]}", "r0": r0}
                per_rate[name] = float(kappa) / r0 ** 2
        self.head_square_decay = {role: float(kappa) for role, kappa in kappas.items()}
        self.head_square_decay_tensors, self._head_square_decay_per_rate = tensors, per_rate

    def _schedule_epoch(self, kls: list[torch.Tensor]) -> None:
        """rl_games' AdaptiveScheduler after one epoch: the epoch's KL over the valid rows of every rank's minibatches
        (``kls``: this rank's minibatches' (sum, count) over their valid rows, record_kl; summed, then over the ranks,
        the same two entries on every rank), the rate kept when no rank has a valid row; x1.5 below half the threshold,
        /1.5 above twice it, within [min, max] (then the ceiling); every group takes it (the fixed groups are reset by
        the pre-step hook). One host read per epoch."""
        total = torch.stack(kls).sum(dim=0)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        kl_sum, count = total.cpu().tolist()
        if count == 0.0:
            return
        kl = kl_sum / count
        settings, rate = self.epoch_schedule, self._learning_rate
        # The schedule's sensitivity: the epoch's KL over the square of the rate it stepped at.
        self._epoch_sensitivity.append(kl / rate ** 2)
        if kl > 2.0 * settings["kl_threshold"]:
            rate = max(rate / 1.5, settings["min_learning_rate"])
        elif kl < 0.5 * settings["kl_threshold"]:
            rate = min(rate * 1.5, settings["max_learning_rate"])
        frozen, self._learning_rate_frozen = self._learning_rate_frozen, False
        try:
            self.learning_rate = rate
        finally:
            self._learning_rate_frozen = frozen
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
        self._epoch_kls.append(kl)

    def _epoch_scheduled(self, generator, kl_sums: list[torch.Tensor]):
        """``generator``'s minibatches; the epoch rule runs after every num_mini_batches of them (their KLs are recorded
        by then), the last time when the generator is exhausted (the rate of the next update's first epoch)."""
        size, done = self.num_mini_batches, 0
        for batch in generator:
            if done and done % size == 0:
                self._schedule_epoch(kl_sums[done - size:done])
            yield batch
            done += 1
        if done:
            self._schedule_epoch(kl_sums[done - size:done])

    def kl_schedule_contract(self) -> dict:
        if self.kl_schedule == "minibatch":
            return {"kind": "minibatch"}
        return {"kind": "epoch_mean", **self.epoch_schedule,
                "form": "rl_games_adaptive_scheduler_standard_once_per_epoch_on_the_rank_mean_epoch_kl_held_within_it"}

    def bind_bounds_loss(self, task_env) -> None:
        """Bind the bounds loss to the environment's command chain (its arm term's constants); the environment must
        record the command_chain group."""
        if self._bounds_loss is None:
            return
        from ..control.command_chain import COMMAND_CHAIN_KEY, ArmChainConstants

        if COMMAND_CHAIN_KEY not in task_env.observation_manager.active_terms:
            raise ValueError(f"The bounds loss reads the {COMMAND_CHAIN_KEY!r} observation group.")
        actions = task_env.action_manager
        self._bounds_loss.bind(ArmChainConstants.of(actions.get_term("arm")))

    def bounds_loss_contract(self) -> dict:
        bounds = self._bounds_loss
        if bounds is None:
            return {"coef": 0.0, "state_coef": 0.0}
        return {"coef": self.bounds_loss_coef, "soft_bound": self.bounds_loss_soft_bound,
                "state_coef": self.bounds_loss_state_coef, "state_allowance": self.bounds_loss_state_allowance,
                "dims": "the_7_arm_and_22_hand_net_drive_latents_of_the_policy_mean",
                "state_channels": "arm_7_windup_and_joint_limit_discards_hand_22_range_and_22_feedforward_discards",
                "state_discard": "full_steps_the_executable_chain_cuts_for_the_clipped_mean_in_the_stored_state",
                "chain": None if bounds.chain is None else {"arm": bounds.chain.contract()},
                "form": "coef_x_sum_relu_abs_mu_minus_soft_bound_sq_plus_state_coef_x_sum_relu_discard_minus_allowance_sq_"
                        "batch_mean_in_the_actor_loss"}

    def lstm_weight_decay_contract(self) -> dict:
        contract = {"actor": self.lstm_weight_decay["actor"], "critic": self.lstm_weight_decay["critic"]}
        if any(contract.values()):
            contract.update(form="decoupled_adamw_w_minus_lr_lambda_w_at_the_group_rate",
                            parameters="lstm.weight_ih_l*_and_weight_hh_l*_of_each_role_with_lambda_above_0",
                            groups={"actor_lstm": "actor_adaptive_rate", "critic_lstm": "critic_fixed_rate"})
        return contract

    def lstm_norm_cap_contract(self) -> dict | None:
        """The actor's LSTM norm cap, None without it (the recurrent PPO contract then has no entry)."""
        if not self.lstm_norm_cap:
            return None
        contract = {"actor_multiple_of_the_nominal_initialization_norm": self.lstm_norm_cap,
                    "actor_frobenius_radius": dict(self.lstm_norm_cap_radii),
                    "form": "after_every_optimizer_step_w_times_min_1_radius_over_frobenius_norm_no_lower_bound",
                    "group": "actor_lstm_at_the_actor_adaptive_rate_gradient_and_adam_moments_untouched"}
        if self.lstm_rate_ratio != 1.0:
            contract["actor_lstm_rate_as_a_fraction_of_the_actor_adaptive_rate"] = self.lstm_rate_ratio
        return contract

    def lstm_square_decay_contract(self) -> dict | None:
        """The roles' LSTM square decay, None without any (the recurrent PPO contract then has no entry); an actor-only
        decay keeps its 12-13 entry."""
        kappa = self.lstm_square_decay
        if not any(kappa.values()):
            return None
        contract = {"form": "every_optimizer_step_w_times_1_minus_kappa_x_3_hidden_size_x_group_rate_squared"}
        if kappa["actor"]:
            contract.update(actor_kappa=kappa["actor"],
                            group="actor_lstm_at_its_current_rate_gradient_and_adam_moments_untouched")
        if kappa["critic"]:
            contract.update(critic_kappa=kappa["critic"],
                            critic_group="critic_lstm_at_the_critic_fixed_rate_gradient_and_adam_moments_untouched")
        return contract

    def head_square_decay_contract(self) -> dict | None:
        """The roles' head square decay, None without any (the training contract then has no entry): kappa per role
        and the decayed tensors (group, parameter name, the r0 measured at construction)."""
        kappa = self.head_square_decay
        if not any(kappa.values()):
            return None
        return {"form": "every_optimizer_step_w_times_1_minus_kappa_x_group_rate_over_r0_squared_r0_the_tensors_own_"
                        "initialization_rms_actor_groups_at_the_actor_adaptive_rate_critic_groups_at_the_critic_fixed_"
                        "rate_gradient_and_adam_moments_untouched",
                "actor_kappa": kappa["actor"], "critic_kappa": kappa["critic"],
                "tensors": {name: dict(entry) for name, entry in self.head_square_decay_tensors.items()}}

    def learning_rate_summary(self) -> str:
        """The groups' rates, for the runner's start-up line."""
        decay = "".join(f"; {role}_lstm: the {role}'s rate, decoupled weight decay {value:.6g}"
                        for role, value in self.lstm_weight_decay.items() if value)
        if self.lstm_norm_cap:
            decay += (f"; actor_lstm: the actor's rate, norm cap {self.lstm_norm_cap:.6g} x the initialization ("
                      + ", ".join(f"{name} {radius:.6g}" for name, radius in self.lstm_norm_cap_radii.items()) + ")")
        if self.lstm_rate_ratio != 1.0:
            decay += f"; actor_lstm steps at {self.lstm_rate_ratio:.6g} x the actor's rate"
        decay += "".join(f"; {role}_lstm: square decay kappa {kappa:.6g} (weight decay "
                         f"{self._lstm_square_decay_per_rate[role]:.6g} x its rate)"
                         for role, kappa in self.lstm_square_decay.items() if kappa)
        decay += "".join(f"; {role}_head_*: square decay kappa {kappa:.6g} on "
                         f"{sum(name.startswith(role + '_head_') for name in self.head_square_decay_tensors)} hidden "
                         f"Linear weights (r0 " + ", ".join(f"{entry['r0']:.4g}" for name, entry
                                                           in self.head_square_decay_tensors.items()
                                                           if name.startswith(role + "_head_")) + ")"
                         for role, kappa in self.head_square_decay.items() if kappa)
        rule = (f"kl_schedule=epoch_mean {self.epoch_schedule}" if self.kl_schedule == "epoch_mean"
                else f"kl_schedule=minibatch, desired_kl={self.desired_kl}")
        return (f"Adam groups {list(self.OPTIMIZER_GROUPS)}: "
                f"actor learning_rate={self.learning_rate:.6g} (schedule={self.schedule}, {rule}, "
                f"ceiling={self.learning_rate_ceiling}); critic learning_rate={self.critic_learning_rate:.6g} "
                f"(configured, fixed); {self._std_rate_text()}{decay}")

    def _std_rate_text(self) -> str:
        """The std group's rate for the start-up and restore lines: the actor's adaptive rate when it follows it
        (configure_std_rate_follows_actor), else its configured fixed rate."""
        if self._std_follows_actor:
            return f"std learning_rate=the actor's adaptive rate (std_rate_follows_actor; now {self.learning_rate:.6g})"
        return f"std learning_rate={self.std_learning_rate:.6g} (configured, fixed)"

    def _hold_fixed_learning_rates(self, optimizer, args, kwargs) -> None:
        # The critic and the std keep their configured rates. Every rank's configuration gives the same values, so these
        # groups agree across ranks without a broadcast; only the actor's adaptive rate is broadcast (upstream, rank 0).
        fixed = {"critic": self.critic_learning_rate, "critic_lstm": self.critic_learning_rate,
                 "std": self.std_learning_rate}
        for group in optimizer.param_groups:
            if group["name"] in fixed:
                group["lr"] = fixed[group["name"]]
            elif group["name"].startswith("critic_head_"):
                group["lr"] = self.critic_learning_rate
        if self._std_follows_actor:
            # The broadcast actor rate, so the ranks agree.
            groups = {group["name"]: group for group in optimizer.param_groups}
            groups["std"]["lr"] = groups["actor"]["lr"]
        if self.lstm_rate_ratio != 1.0:
            # The schedule writes the actor's rate into actor_lstm too; the group steps at its fraction of it.
            groups = {group["name"]: group for group in optimizer.param_groups}
            groups["actor_lstm"]["lr"] = groups["actor"]["lr"] * self.lstm_rate_ratio
        if any(self._lstm_square_decay_per_rate.values()):
            groups = {group["name"]: group for group in optimizer.param_groups}
            for role, per_rate in self._lstm_square_decay_per_rate.items():
                if per_rate:
                    # torch's decoupled decay shrinks by lr * weight_decay: kappa * (lr / r0)^2 at the rate this step
                    # uses (critic_lstm's fixed rate was set above).
                    lstm = groups[f"{role}_lstm"]
                    lstm["weight_decay"] = per_rate * lstm["lr"]
        if self._head_square_decay_per_rate:
            # The heads' square decay (configure_head_square_decay): kappa * (lr / r0)^2 per tensor at its group's rate
            # this step (the critic's fixed rate set above, the actor's adaptive one written by the schedule).
            for group in optimizer.param_groups:
                per_rate = self._head_square_decay_per_rate.get(group["name"])
                if per_rate is not None:
                    group["weight_decay"] = per_rate * group["lr"]

    @staticmethod
    @torch.no_grad()
    def _project_exploration_std(optimizer, args, kwargs) -> None:
        """The std cap (user 12-11; core/rl/model/model.py LOG_STD_CAP): after every optimizer step the log std table
        (the 'std' group) is clamped in place to log std <= LOG_STD_CAP - a projection of the parameter, not a clamp in
        the forward; its gradient and Adam moments are untouched. One kernel per step, no host read."""
        for group in optimizer.param_groups:
            if group["name"] == "std":
                for parameter in group["params"]:
                    parameter.clamp_(max=LOG_STD_CAP)

    @torch.no_grad()
    def _project_lstm_norm(self, optimizer, args, kwargs) -> None:
        """The LSTM norm cap (configure_lstm_norm_cap): after every optimizer step each capped matrix is scaled in place
        by min(1, R / ||W||_F) - a projection of the parameter; its gradient and Adam moments are untouched. Per matrix
        one reduction and one scaling on the device, no host read."""
        for matrix, radius in self._lstm_norm_caps:
            matrix.mul_((radius / torch.linalg.vector_norm(matrix)).clamp_(max=1.0))

    def act(self, obs):
        recurrent = self.actor.is_recurrent
        if recurrent:
            for model in (self.actor, self.critic):
                model.ensure_memory(self.storage.num_envs)
            if self.paired_memory is not None:
                # Restores of a reset outside env.step (the first observation): burned in from this observation.
                self.paired_memory.apply_pending(obs)
            self._begin_scale_capture()
        actions = super().act(obs)
        if recurrent:
            self._finish_scale_capture()
        self._record_rollout_std()
        env_actions = getattr(self.actor, "env_actions", None)
        if env_actions is not None:
            # D2: the stored action is [sampled latents, load estimates]; the environment receives the split commands
            # in its usual latent format (the storage keeps the stored action for PPO's likelihood).
            actions = env_actions(actions, obs)
        for observer in self.rollout_observers:
            # The simulator still holds the state these actions were chosen in.
            observer.record_step()
        return actions

    # -- recurrent advantage-scale features ----------------------------------------------------------------------------
    def _begin_scale_capture(self) -> None:
        if self.advantage_weighting is None:
            return
        if self._scale_capture is None:
            self._scale_capture = []
            capture = self._scale_capture

            def hidden(module, inputs):
                # Only while act runs the critic: the actual final-linear input of the stored value.
                if capture and capture[0] is None:
                    capture[0] = inputs[0].detach()

            self.critic.mlp[-1].register_forward_pre_hook(hidden)
        self._scale_capture[:] = [None]

    def _finish_scale_capture(self) -> None:
        capture = self._scale_capture
        if capture is None or not capture:
            return
        value = capture[0]
        capture.clear()
        if value is None:
            raise RuntimeError("The recurrent critic's final-linear input was not captured")
        if self._scale_features is None:
            st = self.storage
            with torch.inference_mode(False):
                self._scale_features = torch.zeros(st.num_transitions_per_env, st.num_envs, value.shape[-1] + 1,
                                                   device=self.device)
        self._scale_features[self.storage.step, :, :-1] = value

    def scale_rows(self, *, refresh: bool = False):
        """The rows the advantage scale reads, rollout order: the stored observations (a feed-forward critic computes
        its features) or a recurrent critic's saved features (act time; ``refresh`` re-evaluates the saved sequences
        with the current critic, as the feed-forward features after the update)."""
        if not self.critic.is_recurrent:
            return self.storage.observations.reshape(-1)
        if refresh:
            self._refresh_scale_features()
        features = self._scale_features
        return TensorDict({SCALE_FEATURES_KEY: features.reshape(-1, features.shape[-1])},
                          batch_size=[features.shape[0] * features.shape[1]], device=features.device)

    @torch.no_grad()
    def _refresh_scale_features(self) -> None:
        st, critic = self.storage, self.critic
        live = critic.get_hidden_state()
        lanes = torch.arange(st.num_envs, device=self.device)
        with preserved_buffers(critic):
            for start in range(0, st.num_transitions_per_env, st.sequence_length):
                for first in range(0, st.num_envs, SEQUENCE_LANE_CHUNK):
                    chunk = lanes[first:first + SEQUENCE_LANE_CHUNK]
                    padded, masks, (_, critic_state) = st.window(start, chunk)
                    hidden, _ = critic.sequence_head(padded, masks, critic_state)
                    self._scale_features[start:start + st.sequence_length, chunk, :-1] = hidden
        # Sequence replays use explicit saved states; the rollout's live memory stays untouched.
        if not all(a is b for a, b in zip(live, critic.get_hidden_state())):
            raise RuntimeError("Sequence replay changed the live recurrent memory")

    ROLLOUT_STD_QUANTILES = (0.01, 0.05)

    def _record_rollout_std(self) -> None:
        lane_kind = self.rollout_lane_kind
        if not getattr(self.actor, "conditional_std_enabled", False):
            return
        if self.search_readouts:
            self._record_element_std()
        if lane_kind is None:
            return
        with torch.no_grad():
            log_std = self.actor.distribution.std.detach().log().amin(-1)
            pool = lane_kind().bool()
            quantiles = constant_like(log_std, self.ROLLOUT_STD_QUANTILES)
            rows = []
            for lanes in (~pool, pool):
                low = torch.nanquantile(torch.where(lanes, log_std, torch.nan), quantiles)
                rows.append(torch.cat((low, torch.where(lanes, log_std, torch.inf).amin().unsqueeze(0))))
            if self._rollout_std_samples is None:
                self._rollout_std_samples = []
            self._rollout_std_samples.append(torch.stack(rows))

    # Element-level acting log std of every training lane (the place search's readout, Codex 10-14), without the Grasp
    # replay: the q01 / q05 / minimum over all (lane, dimension) elements and the q01 of the base, hand-position and
    # feed-forward groups.
    def _record_element_std(self) -> None:
        with torch.no_grad():
            log_std = self.actor.distribution.std.detach().log()
            if log_std.ndim != 2 or log_std.shape[-1] not in [layout.action_dim for layout in ACTION_LAYOUTS]:
                return
            layout = action_layout_of_width(log_std.shape[-1])
            base_dim, position_dim = layout.base_dim, layout.position_dim
            flat = log_std.flatten().float()
            quantiles = torch.quantile(flat, flat.new_tensor(self.ROLLOUT_STD_QUANTILES))
            groups = (log_std[:, :base_dim], log_std[:, base_dim:position_dim], log_std[:, position_dim:])
            group_q01 = torch.stack([torch.quantile(group.flatten().float(), 0.01) for group in groups])
            row = torch.cat((quantiles, flat.amin().unsqueeze(0), group_q01))
            if self._element_std_samples is None:
                self._element_std_samples = []
            self._element_std_samples.append(row)

    def _element_std_metrics(self) -> dict[str, float]:
        samples = self._element_std_samples
        if not samples:
            return {}
        stacked = torch.stack(samples).double()
        samples.clear()
        names = ([f"rollout_log_std_element_q{round(100 * q):02d}" for q in self.ROLLOUT_STD_QUANTILES]
                 + ["rollout_log_std_element_min", "rollout_log_std_base_q01", "rollout_log_std_hand_position_q01",
                    "rollout_log_std_feedforward_q01"])
        values = stacked.mean(dim=0)
        values[len(self.ROLLOUT_STD_QUANTILES)] = stacked[:, len(self.ROLLOUT_STD_QUANTILES)].amin()
        return dict(zip(names, values.cpu().tolist()))

    def _rollout_std_metrics(self) -> dict[str, float]:
        """The rollout's acting log std per lane kind (original, continuation-pool restore): the quantiles' mean over
        the steps that had lanes of the kind and the minimum, pooled over the ranks (global: logged after the rank-mean
        average of the losses). A kind no step of any rank had (an empty pool's update) is not logged, on every rank
        alike. One sum and one min reduction, one host copy."""
        samples = self._rollout_std_samples
        if not samples:
            return {}
        stacked = torch.stack(samples).double()  # (steps, kinds, quantiles + min); NaN / inf where a kind had no lane
        samples.clear()
        had = torch.isfinite(stacked[..., 0])
        totals = torch.cat((torch.where(had[..., None], stacked[..., :-1], 0.0).sum(0).flatten(), had.sum(0).double()))
        minimum = stacked[..., -1].amin(0)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(minimum, op=torch.distributed.ReduceOp.MIN)
        kinds, width = stacked.shape[1], stacked.shape[2] - 1
        host = torch.cat((totals, minimum)).cpu().tolist()
        sums, counts, minima = host[:kinds * width], host[kinds * width:kinds * (width + 1)], host[-kinds:]
        names = [f"rollout_log_std_q{round(100 * q):02d}" for q in self.ROLLOUT_STD_QUANTILES]
        metrics = {}
        for k, lane in enumerate(("original", "pool")):  # the fixed lane kinds
            if counts[k] > 0.0:
                metrics.update({f"{name}_{lane}": sums[k * width + j] / counts[k] for j, name in enumerate(names)})
                metrics[f"rollout_log_std_min_{lane}"] = minima[k]
        return metrics

    def process_env_step(self, obs, rewards, dones, extras):
        if self.rollout_nan_check is not None:
            self.rollout_nan_check.record(obs, rewards, dones)
        if self.sapg is not None:
            # The per-block reward readouts of the training lanes.
            self.sapg.record_step(rewards)
            # The step's discards (user 12-20: a solver fault's episode counts nowhere). Each one is an ending (its done
            # stays, so no GAE crosses it); SAPG leaves its episode's buffered steps out of every loss
            # (LeaderFollowerUpdate.compute_advantages).
            if self.discards is None:
                self.discards = torch.zeros(self.storage.num_transitions_per_env, self.storage.num_envs,
                                            dtype=torch.bool, device=self.device)
            self.discards[self.storage.step] = extras["discards"]
        super().process_env_step(obs, rewards, dones, extras)
        if self.paired_memory is not None:
            # Upstream zeroed the finished lanes' memory; continuation-pool restores install theirs now, burned in
            # through the current networks (continuation_pool/burn_in.py) with the restored frames' observation.
            self.paired_memory.apply_pending(obs)

    def compute_returns(self, obs) -> None:
        if self.rollout_nan_check is not None:
            self.rollout_nan_check.check()
        # Logging only: wall time per learning phase (UPDATE_TIME_NAMES), without added device synchronization
        # (GPU work queued by one phase may finish in the next).
        start = time.perf_counter()
        # Bootstrapping never advances the recurrent critic's live memory.
        memory = self.critic.get_hidden_state() if self.critic.is_recurrent else None
        try:
            self._compute_returns(obs)
        finally:
            if memory is not None:
                self.critic.set_hidden_state(memory)
        self._update_times = {"compute_returns": time.perf_counter() - start}

    def _compute_returns(self, obs) -> None:
        scale = self.advantage_weighting
        if self.sapg is not None:
            # Raw GAE, then SAPG's normalization over every rank (after the shared conditional scale, if any) and its
            # per-block readouts.
            self.normalize_advantage_per_mini_batch = True
            try:
                super().compute_returns(obs)
            finally:
                self.normalize_advantage_per_mini_batch = False
            self._advantage_scale_stats = self.sapg.compute_advantages(scale)
            return None
        if self.actor_loss_mask is not None:
            if self.normalize_advantage_per_mini_batch:
                raise ValueError("The control mask normalizes the advantages over the rollout's controlled steps; "
                                 "per-minibatch normalization would undo it.")
            # Upstream's raw GAE, then the controlled steps' normalization.
            self.normalize_advantage_per_mini_batch = True
            try:
                super().compute_returns(obs)
            finally:
                self.normalize_advantage_per_mini_batch = False
            group, column = self.actor_loss_mask
            controlled = self.storage.observations[group][..., column] <= 0.5
            if scale is not None:
                # The shared conditional scale (agents/advantage_scale.py) weights the raw advantages first.
                self.storage.advantages, self._advantage_scale_stats = scale.weights(
                    self.scale_rows(), self.storage.advantages, controlled)
            self.storage.advantages, self._control_scale = control_masked_advantages(
                self.storage.advantages, controlled, self.is_multi_gpu)
            return None
        if scale is not None:
            # Raw GAE, the shared conditional scale, then the usual normalization (local or across ranks).
            self.normalize_advantage_per_mini_batch = True
            try:
                super().compute_returns(obs)
            finally:
                self.normalize_advantage_per_mini_batch = False
            controlled = torch.ones_like(self.storage.advantages, dtype=torch.bool)
            self.storage.advantages, self._advantage_scale_stats = scale.weights(
                self.scale_rows(), self.storage.advantages, controlled)
            if self.is_multi_gpu:
                self.storage.advantages = normalize_distributed_advantages(self.storage.advantages)
            else:
                advantages = self.storage.advantages
                self.storage.advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            return None
        if not self.is_multi_gpu or self.normalize_advantage_per_mini_batch:
            return super().compute_returns(obs)
        # Ask upstream for raw GAE, then normalize the combined population.
        self.normalize_advantage_per_mini_batch = True
        try:
            super().compute_returns(obs)
        finally:
            self.normalize_advantage_per_mini_batch = False
        self.storage.advantages = normalize_distributed_advantages(self.storage.advantages)

    def update(self) -> dict[str, float]:
        if self._update_times is None:
            self._update_times = {}
        times = self._update_times
        start = time.perf_counter()
        losses = self._update_policy()
        if self.sapg is not None:
            # Already global across ranks (sums and counts reduced before dividing).
            losses.update(self.sapg.finish_update())
        losses["critic_learning_rate"] = self.critic_learning_rate
        losses["std_learning_rate"] = self.learning_rate if self._std_follows_actor else self.std_learning_rate
        # The rest of the policy update: metric transfers and cross-rank reductions.
        times["metrics"] = time.perf_counter() - start - sum(
            times.get(name, 0.0) for name in ("curriculum_sync", "before_update", "ppo"))
        start = time.perf_counter()
        scale = self.advantage_weighting
        if scale is not None:
            # The rollout's weights were computed before the update; the predictor now fits this rollout.
            if self._advantage_scale_stats is not None:
                losses.update(self._advantage_scale_stats)
            losses.update(scale.fit(self.scale_rows(refresh=True)))
        for observer in self.rollout_observers:
            # Not part of the loss averaging: one process's metrics; with several ranks AdjustOnTable's pool returns none
            # (its rank-local part reaches rank 0 in the log's gather, DistributedLogger), Grasp's already global ones.
            losses.update(observer.after_update())
        times["after_update"] = time.perf_counter() - start
        if self.update_timing:
            names = [name for name in UPDATE_TIME_NAMES if name in times]
            values = [times[name] for name in names]
            if self.is_multi_gpu:
                # The slowest rank sets the pace, like the logged collection and learning times.
                values = torch.tensor(values, device=self.device, dtype=torch.float64)
                torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX)
                values = values.cpu().tolist()
            losses.update({f"update_time/{name}": value for name, value in zip(names, values)})
        self._update_times = {}
        return losses

    def _update_policy(self) -> dict[str, float]:
        times = {} if self._update_times is None else self._update_times
        start = time.perf_counter()
        if self.before_update_callback is not None:
            self.before_update_callback()
        times["curriculum_sync"] = time.perf_counter() - start
        start = time.perf_counter()
        for observer in self.rollout_observers:
            # Merge the rollout candidates after synchronization.
            observer.before_update()
        times["before_update"] = time.perf_counter() - start
        kl_sums: list[torch.Tensor] = []
        original_kl = self.actor.get_kl_divergence
        had_instance_override = "get_kl_divergence" in vars(self.actor)
        instance_override = vars(self.actor).get("get_kl_divergence")
        normalize_per_batch = self.normalize_advantage_per_mini_batch
        generator_overrides = []
        std_measurements: list[torch.Tensor] = []
        original_actor = self.actor
        # core/rl/model/hand_object_attention.py: the readout's diagnostics, gradient norms at every step.
        attention_diagnostics = None
        if getattr(original_actor, "hand_object_attention", None) is not None:
            from .model.hand_object_attention import HandObjectAttentionDiagnostics

            attention_diagnostics = HandObjectAttentionDiagnostics(original_actor)
            gradient_hook = self.optimizer.register_step_pre_hook(
                lambda optimizer, args, kwargs: attention_diagnostics.record_gradients())

        if self.is_multi_gpu and normalize_per_batch:
            # Keep upstream PPO intact while replacing only minibatch moments.
            # All workers use equal environment counts and generator lengths.
            self.normalize_advantage_per_mini_batch = False
            for name in ("mini_batch_generator", "recurrent_mini_batch_generator"):
                original = getattr(self.storage, name)
                generator_overrides.append((name, name in vars(self.storage), vars(self.storage).get(name)))

                def global_batches(*args, _original=original, **kwargs):
                    for batch in _original(*args, **kwargs):
                        batch.advantages = normalize_distributed_advantages(batch.advantages)
                        yield batch

                setattr(self.storage, name, global_batches)

        sapg = self.sapg
        if sapg is not None:
            # SAPG's minibatches (labelled with their blocks); installed first, under any wrapper.
            name = "recurrent_mini_batch_generator" if self.actor.is_recurrent else "mini_batch_generator"
            generator_overrides.append((name, name in vars(self.storage), vars(self.storage).get(name)))
            setattr(self.storage, name,
                    sapg.recurrent_mini_batch_generator if self.actor.is_recurrent else sapg.mini_batch_generator)

        kl_splits: list[torch.Tensor] = []
        # The control mask's minibatch state (None without it): the scheduler's and the logged KL, its group split and
        # tail share are the controlled steps' (frozen samples selected out, never multiplied).
        control = (None if self.actor_loss_mask is None
                   else _ControlWeights(*self.actor_loss_mask, scale=self._control_scale))
        if control is not None:
            # The minibatch's stored log-probabilities, for the frozen samples' ratio of exactly 1.
            for name in ("mini_batch_generator", "recurrent_mini_batch_generator"):
                original = getattr(self.storage, name)
                generator_overrides.append((name, name in vars(self.storage), vars(self.storage).get(name)))

                def stashed_batches(*args, _original=original, **kwargs):
                    for batch in _original(*args, **kwargs):
                        control.old_log_prob = batch.old_actions_log_prob
                        yield batch

                setattr(self.storage, name, stashed_batches)

        # The episode noise scale (mdp/episode_noise.py; gpt-6-astra rounds 57-58): per scale, the controlled samples' KL
        # (and the first minibatch's, before any optimizer step), |log ratio|, clipping and base std, summed across ranks
        # before dividing (reduce_noise_scale_statistics). The scheduler's KL stays the mixed one.
        noise = (_NoiseScaleRecorder(self.clip_param, self.device, self.exploration_scale_group)
                 if self.exploration_scale_group is not None else None)
        if noise is not None:
            # The rollout's controlled transitions per scale, each once (the minibatches repeat them per epoch).
            stored = self.storage.observations
            noise.record_rollout(stored[self.exploration_scale_group],
                                 None if control is None else stored[control.group][..., control.column] <= 0.5)
            for name in ("mini_batch_generator", "recurrent_mini_batch_generator"):
                original = getattr(self.storage, name)
                generator_overrides.append((name, name in vars(self.storage), vars(self.storage).get(name)))

                def noise_batches(*args, _original=original, **kwargs):
                    for batch in _original(*args, **kwargs):
                        noise.observe_batch(batch)
                        yield batch

                setattr(self.storage, name, noise_batches)

        self._epoch_kls, self._epoch_sensitivity = [], []
        if self.kl_schedule == "epoch_mean":
            # Outermost: the epoch boundaries of the minibatches upstream actually consumes.
            for name in ("mini_batch_generator", "recurrent_mini_batch_generator"):
                original = getattr(self.storage, name)
                generator_overrides.append((name, name in vars(self.storage), vars(self.storage).get(name)))

                def epoch_batches(*args, _original=original, **kwargs):
                    yield from self._epoch_scheduled(_original(*args, **kwargs), kl_sums)

                setattr(self.storage, name, epoch_batches)
            self._learning_rate_frozen = True

        def record_kl(*args, **kwargs):
            kl = original_kl(*args, **kwargs)
            if sapg is not None:
                sapg.record_kl(*args, **kwargs)
            if noise is not None:
                noise.record_kl(kl, None if control is None else control.controlled)
            if control is not None:
                kl = control.apply(kl)
            # The epoch schedule's and the readouts' KL (12-20, Codex p2heads1 Low 1): the sum and the count over the
            # minibatch's rows outside SAPG's discarded episodes (a faulted episode's stored distribution moves no
            # rate); upstream's per-minibatch rule (kl_schedule "minibatch") reads the returned KL over every row.
            flat = kl.detach().to(torch.float64).reshape(-1)
            if sapg is None:
                kl_sums.append(torch.stack((flat.sum(), flat.new_tensor(float(flat.numel())))))
            else:
                valid = sapg.current_valid.reshape(-1)
                weight = valid.to(torch.float64).repeat_interleave(flat.numel() // valid.numel())
                kl_sums.append(torch.stack(((flat * weight).sum(), weight.sum())))
            split = kl_group_split(*args, **kwargs, controlled=None if control is None else control.controlled,
                                   top_share=self.search_readouts)
            if split is not None:
                kl_splits.append(split)
            return kl

        # Scope the observer to this actor and this update. Forward passes,
        # random sampling, gradients and upstream scheduling are untouched.
        self.actor.get_kl_divergence = record_kl
        if getattr(original_actor, "conditional_std_enabled", False):
            self.actor = _ConditionalStdActor(original_actor, std_measurements)
        if sapg is not None:
            # Per-sample entropy coefficients by block label (PPO's entropy_coef is 1).
            self.actor = sapg.actor_view(self.actor)
        if self._bounds_loss is not None:
            # Inside the control mask (its weights apply to the bound term too), outside SAPG's block coefficients.
            self._bounds_loss.begin_update()
            self.actor = _BoundsLossActor(self.actor, self._bounds_loss)
        original_critic = self.critic
        if sapg is not None:
            # The discarded episodes' steps out of the entropy, bound and value losses (their advantages are 0 already).
            self.actor = sapg.valid_actor(self.actor)
            self.critic = sapg.valid_critic(self.critic)
        if control is not None:
            # Outermost: each minibatch forward reads its weights; the entropy bonus is weighted by them.
            self.actor = _ControlMaskedActor(self.actor, control)
        if noise is not None:
            # Outside even the control mask: it reads the surrogate's log-probabilities (frozen samples' are excluded).
            self.actor = _NoiseRatioActor(self.actor, noise, control)
        teacher = self.split_teacher
        if teacher is not None:
            original_zero_grad = self.optimizer.zero_grad

            def zero_grad_then_teacher(*args, **kwargs):
                # Upstream zeroes the gradients right before PPO's backward in every minibatch: the D2 teacher steps its
                # own optimizer here, after PPO's forward of this minibatch, and leaves the split head's gradients None.
                original_zero_grad(*args, **kwargs)
                teacher.step_minibatch(None if sapg is None else sapg.current_valid)

            self.optimizer.zero_grad = zero_grad_then_teacher
        start = time.perf_counter()
        raw_returns = self.storage.returns
        value_normalization = self.value_normalization
        if self._diagnostics is None:
            self._diagnostics = UpdateDiagnostics({"actor": original_actor, "critic": original_critic}, self.device)
        diagnostics = self._diagnostics
        diagnostics.begin(self.optimizer, raw_returns, self.storage.values)
        try:
            # The value normalization's statistics take this rollout's stored values, then its GAE returns (every
            # rank's, merged identically everywhere); the minibatch generators read the clipped normalized returns, the
            # value loss the critic's own output.
            valid = None if sapg is None else sapg.valid    # the discarded episodes' steps stay out
            value_normalization.update(self.storage.values, self.is_multi_gpu, valid)
            value_normalization.update(raw_returns, self.is_multi_gpu, valid)
            self.storage.returns, target_clipped = value_normalization.normalize(raw_returns)
            with value_normalization.normalized_output():
                losses = super().update()
            times["ppo"] = time.perf_counter() - start
        finally:
            diagnostics.end()
            self._learning_rate_frozen = False
            self.storage.returns = raw_returns
            if teacher is not None:
                del self.optimizer.zero_grad
            # Restore the real nn.Module before removing instance overrides or
            # synchronizing buffers. Optimizer parameter identities never move.
            self.actor = original_actor
            self.critic = original_critic
            self.normalize_advantage_per_mini_batch = normalize_per_batch
            # Last installed first: a generator wrapped twice (the multi-GPU normalization, the control mask) unwinds.
            for name, had_override, override in reversed(generator_overrides):
                if had_override:
                    setattr(self.storage, name, override)
                else:
                    delattr(self.storage, name)
            if had_instance_override:
                self.actor.get_kl_divergence = instance_override
            else:
                delattr(self.actor, "get_kl_divergence")
            if attention_diagnostics is not None:
                gradient_hook.remove()

        if std_measurements:
            metrics = torch.stack(std_measurements).double().mean(dim=0).cpu().tolist()
            losses.update(zip(("actual_pose_std_latent", "actual_hand_std_latent"), metrics))
        split_names = KL_SPLIT_NAMES if self.search_readouts else KL_SPLIT_NAMES[:-1]
        # Under the control mask a minibatch without a controlled sample has no split, so a rank can have none at all:
        # across ranks its splits are then reduced on their own (below), with the count of ranks that have one, so that
        # every rank enters the same collectives with the same keys.
        rank_local_splits = control is not None and self.is_multi_gpu
        if kl_splits and not rank_local_splits:
            # Same minibatches as the KL above; reduced across ranks with the other losses below.
            losses.update(zip(split_names, torch.stack(kl_splits).double().mean(dim=0).cpu().tolist()))
        if teacher is not None:
            # Rank means, reduced with the other losses below.
            losses.update(teacher.finish_update())
        # Rank means of per-rank rollout summaries (monitoring only).
        losses.update(self._element_std_metrics())
        if attention_diagnostics is not None:
            # Rank means, reduced with the other losses below (every rank of an arm-C run has the same keys).
            losses.update(attention_diagnostics.finish_update(self.storage.observations))
        if control is not None:
            # The rollout's controlled share f (all ranks) and this update's minibatch share of controlled samples.
            losses["control_fraction"] = 1.0 / control.scale if control.scale > 0.0 else 0.0
            losses["control_minibatch_share"] = control.controlled_samples / max(control.samples, 1)

        if self.is_multi_gpu:
            synchronize_batch_norm_buffers(self.actor, self.critic)
            # Equal per-rank environment and minibatch sizes make this the
            # sample-weighted mean. KL below is separately reduced exactly once.
            names = list(losses)
            values = torch.tensor([losses[name] for name in names], device=self.device, dtype=torch.float64)
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
            values /= self.gpu_world_size
            losses.update(zip(names, values.cpu().tolist()))
        # Already global (pooled over the ranks' steps).
        losses.update(self._rollout_std_metrics())

        if rank_local_splits:
            # The mean of the rank means over the ranks that have a split (all ranks: the average above).
            local = torch.zeros(len(split_names) + 1, dtype=torch.float64, device=self.device)
            if kl_splits:
                local[:-1] = torch.stack(kl_splits).double().mean(dim=0)
                local[-1] = 1.0
            torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.SUM)
            ranks = float(local[-1])
            if ranks > 0.0:
                losses.update(zip(split_names, (local[:-1] / ranks).cpu().tolist()))
        if noise is not None:
            # Already global: sums and counts reduced across ranks before dividing (not the rank-mean average above).
            losses.update(reduce_noise_scale_statistics(noise.sums, self.is_multi_gpu))
        # The statistics after this update's merge (identical on every rank) and the clip shares of this update's
        # targets and of the rollout's critic outputs, low / high (counts summed over ranks before dividing).
        readouts = value_normalization.readouts(target_clipped, raw_returns.numel(), self.is_multi_gpu)
        losses.update({f"value_normalization/{name}": value for name, value in readouts.items()})

        if not kl_sums:
            # A fixed schedule / disabled KL check has no measured scheduler KL.
            # Do not publish a misleading zero in that case.
            return losses

        if self._epoch_kls:
            # Already global (all-reduced in _schedule_epoch).
            losses["kl_epoch_first"], losses["kl_epoch_last"] = self._epoch_kls[0], self._epoch_kls[-1]
            losses["kl_per_lr2"] = sum(self._epoch_sensitivity) / len(self._epoch_sensitivity)
            losses["kl_per_lr2_epoch_first"] = self._epoch_sensitivity[0]
        threshold = self.desired_kl if self.kl_schedule == "minibatch" else self.epoch_schedule["kl_threshold"]
        with torch.no_grad():
            pairs = torch.stack(kl_sums)
            # The bound term's rank means and the heads' diagnostics ride the KL's reduction and transfer (no collective
            # or host read of their own).
            bounds = None if self._bounds_loss is None else self._bounds_loss.rank_means()
            extras = ([] if bounds is None else [bounds]) + [diagnostics.extras()]
            values = torch.cat((pairs.reshape(-1), *(part.to(torch.float64) for part in extras)))
            if self.is_multi_gpu:
                # Every rank's minibatch KL sums and counts summed (the scheduler's rule), the carried rank means averaged.
                torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
            pairs, carried = values[:pairs.numel()].reshape(pairs.shape), values[pairs.numel():]
            if self.is_multi_gpu:
                carried = carried / self.gpu_world_size
            # Per minibatch the KL over the valid rows of every rank (0 for a minibatch without one, counted nowhere).
            sums, counts = pairs[:, 0], pairs[:, 1]
            seen = counts > 0.0
            means, used = sums / counts.clamp(min=1.0), seen.sum().clamp(min=1).to(torch.float64)
            metrics = torch.cat(
                (
                    torch.stack((
                        sums.sum() / counts.sum().clamp(min=1.0),
                        means.max(),
                        (seen & (means > 2.0 * threshold)).sum() / used,
                        (seen & (means > 0.0) & (means < 0.5 * threshold)).sum() / used,
                    )).to(torch.float64),
                    carried,
                )
            ).cpu().tolist()
        losses.update(zip(("kl", "kl_max", "kl_high_fraction", "kl_low_fraction"), metrics))
        carried = metrics[4:]
        bound_count = 0 if bounds is None else bounds.numel()
        losses.update(diagnostics.metrics(carried[bound_count:]))
        if bounds is not None:
            losses.update(self._bounds_loss.metrics(carried[:bounds.numel()]))
            # Upstream's logged entropy is the term the loss read (bound term subtracted); report the entropy itself.
            losses["entropy"] += losses["bounds_loss"]
        losses["desired_kl"] = float(threshold)
        return losses

    def save(self) -> dict:
        return super().save()

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        restore_optimizer = load_cfg is None or load_cfg.get("optimizer", False)
        if restore_optimizer:
            # Checked before any model state is installed.
            names = [group.get("name") for group in loaded_dict["optimizer_state_dict"]["param_groups"]]
            if names != list(self.OPTIMIZER_GROUPS):
                raise IncompatibleCheckpoint(f"The optimizer must have the groups {list(self.OPTIMIZER_GROUPS)}; got {names}. "
                                             "Checkpoints with one shared actor+critic group load at tag checkpoint-schema-v1; "
                                             "the actor and critic groups without a std group are schema 20 "
                                             "(core/checkpoint/schema.py).")
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        # The LSTM norm cap holds from the first rollout on: a checkpoint whose matrices lie beyond their ball (a run that
        # decayed them instead) is projected here - inside the first update the jump would enter PPO's ratio and KL.
        self._project_lstm_norm(self.optimizer, (), {})
        if restore_optimizer:
            # Upstream restores Adam's LR but leaves the scheduler's Python
            # scalar at the configured initial LR. The next adaptive update
            # would overwrite Adam's restored LR, confounding a KL-only test.
            self.learning_rate = float(self.optimizer.param_groups[0]["lr"])
            # The critic and the std take the current configuration's rates, not the saved ones.
            self._hold_fixed_learning_rates(self.optimizer, (), {})
            # So does every LSTM group's weight decay (Optimizer.load_state_dict installs the saved group options): a
            # run that caps the actor's matrices resumes a decayed checkpoint without the decay.
            for group in self.optimizer.param_groups:
                if group["name"].endswith("_lstm"):
                    group["weight_decay"] = self.lstm_weight_decay[group["name"].removesuffix("_lstm")]
            print(
                f"[INFO] PPO restored the actor's learning_rate={self.learning_rate:.6g}; "
                f"schedule={self.schedule}, desired_kl={self.desired_kl}, kl_schedule={self.kl_schedule_contract()} "
                f"from the current configuration; "
                f"critic learning_rate={self.critic_learning_rate:.6g} (configured, fixed); "
                f"{self._std_rate_text()}."
            )
        return load_iteration


__all__ = ["SCALE_FEATURES_KEY", "AdvantageWeighting", "FunctionalGraspingPPO", "RolloutObserver"]
