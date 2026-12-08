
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
from .sapg import preserved_buffers
from .sequence_storage import TruncatedRolloutStorage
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

    @property
    def output_entropy(self):
        # Latent Gaussian units, before the bounded action map.
        std = self._actor.distribution.std
        base_dim = action_layout_of_width(std.shape[-1]).base_dim
        self._measurements.append(torch.stack((std.detach()[..., :base_dim].mean(),
                                               std.detach()[..., base_dim:].mean())))
        return self._actor.output_entropy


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
    ``raise_pending()``'s error on every rank together (stages/adjustontable/rank_local.py)."""

    def __init__(self) -> None:
        self.flags: torch.Tensor | None = None
        self.columns: list[tuple[str, int]] = []
        self.deferred = False
        self._pending: torch.Tensor | None = None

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
        if self.deferred:
            self._pending = self.flags if self._pending is None else self._pending | self.flags
            self.flags = None
            return
        flags, self.flags = self.flags.cpu().tolist(), None
        self._raise_flags(flags)

    def pending_failed(self) -> torch.Tensor | None:
        """Whether a deferred rollout's outputs held a NaN: a device bool, no host read (None: nothing pending)."""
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


class FunctionalGraspingPPO(PPO):

    before_update_callback: Callable[[], None] | None = None
    # The control mask (the place search's frozen-command verification, mdp/place_verification.py): (observation group,
    # column) of the acting observation's flag that the environment freezes that step's action. The actor's
    # surrogate, entropy and KL leave those steps out (control_masked_advantages, _ControlMaskedActor), the hand mean
    # high-pass treats each as its own episode; their rewards and values stay in the returns and the value loss.
    actor_loss_mask: tuple[str, int] | None = None
    # The place search's std readouts (the KL's top-1 % share, the element-level acting log std); the runner sets it for
    # that task only, so the other stages keep their metric set and per-step cost.
    search_readouts: bool = False
    # The learning-phase wall times (Loss/update_time/*, UPDATE_TIME_NAMES); the runner turns them off in the place
    # search, which keeps its metric set and per-update collectives.
    update_timing: bool = True
    # Bound during the runner's construction, None where the run has none: the smoothness lanes (core/rl/
    # smoothness_lanes.py; the last environments, outside the storage, acting with the mean), the hand mean high-pass
    # that reads only them, and the shared advantage scale.
    smoothness_lanes = None
    # rsl_rl's per-step NaN check, deferred to the rollout's end (StageRunner installs it in place of check_nan).
    rollout_nan_check: RolloutNanCheck | None = None
    hand_command_smoothness = None
    # D2's ownership teacher of the actor's split head (core/rl/split_teacher.py), bound by the runner; None otherwise.
    split_teacher = None
    advantage_weighting = None
    # SAPG's leader-follower update (core/rl/sapg.py LeaderFollowerUpdate), bound by the runner.
    sapg = None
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

    def __init__(self, *args, learning_rate_ceiling: float | None = None, std_learning_rate: float = 3e-4,
                 use_clipped_value_loss: bool = False, **kwargs) -> None:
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
        # Upstream's schedule writes its rate into every group before each step.
        self.optimizer.register_step_pre_hook(self._hold_fixed_learning_rates)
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
        value = float(value)
        ceiling = self.learning_rate_ceiling
        self._learning_rate = value if ceiling is None else min(value, ceiling)

    def learning_rate_summary(self) -> str:
        """The three groups' rates, for the runner's start-up line."""
        return (f"Adam groups {list(self.OPTIMIZER_GROUPS)}: "
                f"actor learning_rate={self.learning_rate:.6g} (schedule={self.schedule}, desired_kl={self.desired_kl}, "
                f"ceiling={self.learning_rate_ceiling}); critic learning_rate={self.critic_learning_rate:.6g} "
                f"(configured, fixed); std learning_rate={self.std_learning_rate:.6g} (configured, fixed)")

    def _hold_fixed_learning_rates(self, optimizer, args, kwargs) -> None:
        # The critic and the std keep their configured rates. Every rank's configuration gives the same values, so these
        # groups agree across ranks without a broadcast; only the actor's adaptive rate is broadcast (upstream, rank 0).
        fixed = {"critic": self.critic_learning_rate, "std": self.std_learning_rate}
        for group in optimizer.param_groups:
            if group["name"] in fixed:
                group["lr"] = fixed[group["name"]]

    def act(self, obs):
        lanes = self.smoothness_lanes
        recurrent = self.actor.is_recurrent
        if recurrent:
            for model in (self.actor, self.critic):
                model.ensure_memory(self.storage.num_envs)
            if self.paired_memory is not None:
                # Restores of a reset outside env.step (the first observation): burned in from this observation.
                self.paired_memory.apply_pending(obs if lanes is None else obs[lanes.training])
            self._begin_scale_capture()
        # PPO acts, stores and normalizes on the training lanes only (environments 0 .. first - 1).
        actions = super().act(obs if lanes is None else obs[lanes.training])
        if recurrent:
            self._finish_scale_capture()
        self._record_rollout_std()
        highpass = self.hand_command_smoothness
        if lanes is not None:
            actions = lanes.actions(obs, actions)
            if highpass is not None:
                # A recurrent high-pass replays the smoothness lanes from their own memory before this observation, and
                # every window's command filter from the lanes' filter state before this step's requests.
                highpass.record_observations(obs, lanes.prestate if recurrent else None,
                                             command_state=lanes.command_state())
        elif highpass is not None:
            raise RuntimeError("The hand mean high-pass reads only the smoothness lanes, and this run has none")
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
            if self.smoothness_lanes is not None:
                pool = pool[self.smoothness_lanes.training]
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
        element = self._element_std_metrics()
        samples = self._rollout_std_samples
        if not samples:
            return element
        stacked = torch.stack(samples).double()
        samples.clear()
        quantiles = torch.nanmean(stacked[..., :-1], dim=0)
        minimum = stacked[..., -1].amin(dim=0)
        values = torch.cat((quantiles, torch.where(torch.isfinite(minimum), minimum, torch.nan)[:, None]), -1)
        names = [f"rollout_log_std_q{round(100 * q):02d}" for q in self.ROLLOUT_STD_QUANTILES] + ["rollout_log_std_min"]
        return {**element, **{f"{name}_{lane}": value for lane, row in zip(("original", "pool"), values.cpu().tolist())
                              for name, value in zip(names, row)}}

    def process_env_step(self, obs, rewards, dones, extras):
        if self.rollout_nan_check is not None:
            self.rollout_nan_check.record(obs, rewards, dones)
        lanes = self.smoothness_lanes
        if lanes is not None and self.actor.is_recurrent:
            # The smoothness lanes' own memory restarts with their episodes.
            lanes.reset_memory(dones)
        highpass = self.hand_command_smoothness
        if highpass is not None:
            # The smoothness lanes' episode boundaries, before the slice drops them; under the control mask a step whose
            # next action is frozen ends a high-pass episode too, so no window reaches into a hold.
            boundaries = dones
            if self.actor_loss_mask is not None:
                group, column = self.actor_loss_mask
                boundaries = dones.to(torch.bool) | (obs[group][..., column] > 0.5).reshape(dones.shape)
            highpass.record_dones(boundaries)
        if lanes is not None:
            # Storage, normalizers and every readout below see the training lanes only.
            obs, rewards, dones = obs[lanes.training], rewards[lanes.training], dones[lanes.training]
            extras = dict(extras)
            if "time_outs" in extras:
                extras["time_outs"] = extras["time_outs"][lanes.training]
        if self.sapg is not None:
            # The per-block reward readouts of the training lanes.
            self.sapg.record_step(rewards)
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
        if self.smoothness_lanes is not None:
            obs = obs[self.smoothness_lanes.training]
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
        losses["std_learning_rate"] = self.std_learning_rate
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
        kl_means: list[torch.Tensor] = []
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

        def record_kl(*args, **kwargs):
            kl = original_kl(*args, **kwargs)
            if sapg is not None:
                sapg.record_kl(*args, **kwargs)
            if noise is not None:
                noise.record_kl(kl, None if control is None else control.controlled)
            if control is not None:
                kl = control.apply(kl)
            kl_means.append(kl.detach().mean())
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
        if control is not None:
            # Outermost: each minibatch forward reads its weights; the entropy bonus is weighted by them.
            self.actor = _ControlMaskedActor(self.actor, control)
        if noise is not None:
            # Outside even the control mask: it reads the surrogate's log-probabilities (frozen samples' are excluded).
            self.actor = _NoiseRatioActor(self.actor, noise, control)
        highpass = self.hand_command_smoothness
        teacher = self.split_teacher
        if highpass is not None or teacher is not None:
            if highpass is not None:
                highpass.prepare()
            original_zero_grad = self.optimizer.zero_grad

            def zero_grad_then_extras(*args, **kwargs):
                # Upstream zeroes the gradients right before PPO's backward in every minibatch: F's gradient enters
                # here, so the multi-GPU average and the clipping act on both. The D2 teacher steps its own optimizer
                # here, after PPO's forward of this minibatch, and leaves the split head's gradients None.
                original_zero_grad(*args, **kwargs)
                if teacher is not None:
                    teacher.step_minibatch()
                if highpass is not None:
                    highpass.backward_minibatch()

            self.optimizer.zero_grad = zero_grad_then_extras
        start = time.perf_counter()
        raw_returns = self.storage.returns
        value_normalization = self.value_normalization
        try:
            # The value normalization's statistics take this rollout's stored values, then its GAE returns (every
            # rank's, merged identically everywhere); the minibatch generators read the clipped normalized returns, the
            # value loss the critic's own output.
            value_normalization.update(self.storage.values, self.is_multi_gpu)
            value_normalization.update(raw_returns, self.is_multi_gpu)
            self.storage.returns, target_clipped = value_normalization.normalize(raw_returns)
            with value_normalization.normalized_output():
                losses = super().update()
            times["ppo"] = time.perf_counter() - start
        finally:
            self.storage.returns = raw_returns
            if highpass is not None or teacher is not None:
                del self.optimizer.zero_grad
            # Restore the real nn.Module before removing instance overrides or
            # synchronizing buffers. Optimizer parameter identities never move.
            self.actor = original_actor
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
        if highpass is not None:
            # Rank means, reduced with the other losses below; also keeps the next rollout's window history.
            losses.update(highpass.finish_update())
        if teacher is not None:
            # Rank means, reduced with the other losses below.
            losses.update(teacher.finish_update())
        # Rank means of per-rank rollout summaries (monitoring only).
        losses.update(self._rollout_std_metrics())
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

        if not kl_means:
            # A fixed schedule / disabled KL check has no measured scheduler KL.
            # Do not publish a misleading zero in that case.
            return losses

        with torch.no_grad():
            values = torch.stack(kl_means)
            if self.is_multi_gpu:
                # Match the scheduler's globally averaged minibatch KL.
                torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
                values /= self.gpu_world_size
            metrics = torch.stack(
                (
                    values.mean(),
                    values.max(),
                    (values > 2.0 * self.desired_kl).float().mean(),
                    ((values > 0.0) & (values < 0.5 * self.desired_kl)).float().mean(),
                )
            ).cpu().tolist()
        losses.update(zip(("kl", "kl_max", "kl_high_fraction", "kl_low_fraction"), metrics))
        losses["desired_kl"] = float(self.desired_kl)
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
        if restore_optimizer:
            # Upstream restores Adam's LR but leaves the scheduler's Python
            # scalar at the configured initial LR. The next adaptive update
            # would overwrite Adam's restored LR, confounding a KL-only test.
            self.learning_rate = float(self.optimizer.param_groups[0]["lr"])
            # The critic and the std take the current configuration's rates, not the saved ones.
            self._hold_fixed_learning_rates(self.optimizer, (), {})
            print(
                f"[INFO] PPO restored the actor's learning_rate={self.learning_rate:.6g}; "
                f"schedule={self.schedule}, desired_kl={self.desired_kl} from the current configuration; "
                f"critic learning_rate={self.critic_learning_rate:.6g} (configured, fixed); "
                f"std learning_rate={self.std_learning_rate:.6g} (configured, fixed)."
            )
        return load_iteration


__all__ = ["SCALE_FEATURES_KEY", "AdvantageWeighting", "FunctionalGraspingPPO", "RolloutObserver"]
