
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import Tensor, nn

from ...mdp.observations import (
    ABSOLUTE_ERROR_MAGNITUDE_DIM,
    FEEDFORWARD_COMMAND_DIM,
    FEEDFORWARD_COMMAND_KEY,
    FINAL_GRASP_TARGET_DIM,
    GOAL_ERROR_DIM,
    OBJECT_INDEX_DIM,
    POLICY_OBSERVATION_DIM,
    POLICY_STATE_DIMS,
    POLICY_TAIL_DIM,
    STATE_OBSERVATION_DIM,
)
from ..distributed_normalization import GoalErrorAwareNormalization
from .action_distribution import SqrtGaussianDistribution
from .action_mapping import ACTION_LAYOUTS
from .heads import RESIDUAL_LAYOUT, build_head, head_contract, validate_head

OBJECT_INDEX_COLUMN = STATE_OBSERVATION_DIM + GOAL_ERROR_DIM
FINAL_TARGET_START = OBJECT_INDEX_COLUMN + OBJECT_INDEX_DIM
FINAL_TARGET_END = FINAL_TARGET_START + FINAL_GRASP_TARGET_DIM
MAGNITUDE_START = FINAL_TARGET_END
MAGNITUDE_END = MAGNITUDE_START + ABSOLUTE_ERROR_MAGNITUDE_DIM
# The policy group's model columns: every column but the object index (an identifier, never a network input).
NON_POINT_DIM = POLICY_OBSERVATION_DIM - OBJECT_INDEX_DIM

assert MAGNITUDE_END == POLICY_OBSERVATION_DIM

# The actor's exploration std (the checkpoint contract's shared.exploration): one state-independent log std vector per
# SAPG block (one vector without SAPG), the parameter itself is the log std (no input, no map), starting at the
# configured log init_std (an init donor's table is not taken, core/rl/init_donor.py); the critic has none. The std is
# capped at 1 (user 12-11): after every optimizer step PPO projects the table onto log std <= LOG_STD_CAP in place
# (core/rl/ppo.py; the forward reads the parameter as it is, the gradient and the Adam moments are untouched).
# STD_VECTOR_KEY is its actor state-dict entry.
LOG_STD_CAP = 0.0
STD_CONTRACT = {
    "kind": "state_independent_log_std",
    "parameter": "one_log_std_vector_per_policy_block",
    "log_std_bounds": {"upper": LOG_STD_CAP, "lower": None},
    "bound": "in_place_projection_of_the_parameter_after_every_optimizer_step_no_forward_clamp_adam_moments_untouched",
    "map": "identity_unit_slope",
    "initialization": "configured_log_init_std_every_block_not_the_init_donors",
    "input": "none",
    "encoder_gradient": False,
}
STD_VECTOR_KEY = "block_log_std"
# Raw tail groups that are live in every stage (never zero-initialized by zero_goal_progress_inputs): the frozen object
# shape and the hand-object geometry (the actor's measured snapshot, the critic's simulated one).
LIVE_GEOMETRY_GROUPS = ("object_shape", "hand_object_geometry", "hand_object_geometry_true")


class FusedBlock(NamedTuple):
    """One block of a model's fused input columns [start, end): ``group``'s columns ``ranges`` (ascending [start, end)
    ranges of the group's own columns; None: the policy-role group's whole tensor, its object index dropped by the
    compaction, or the attention's outputs) and how they enter - ``policy`` (the policy-role group's goal-error-aware
    segment), ``selection`` (a normalized selection's own segment), ``plain`` (the running normalizer's general
    statistics), ``raw`` (the unnormalized tail) or ``attention`` (the attention readout's outputs)."""

    group: str
    ranges: tuple | None
    start: int
    end: int
    normalization: str


def _column_ranges(columns) -> tuple:
    """Ascending column indices as ascending disjoint [start, end) ranges."""
    ranges = []
    for column in columns:
        if ranges and ranges[-1][1] == column:
            ranges[-1][1] = column + 1
        else:
            ranges.append([column, column + 1])
    return tuple((start, end) for start, end in ranges)


class GoalConditionedPointNetModel(MLPModel):
    """The goal-conditioned actor / critic: the running-normalized policy columns (without the object index), the
    normalized selections and the ``normalized_columns``, then every further read column raw (the unnormalized tail:
    the stage's progress and context columns gated by the course or a latch and the outputs of the model's own
    attention readout of its hand-object snapshot, the actor's ``hand_object_geometry`` or the critic's
    ``hand_object_geometry_true``), fused into the first layer (or a recurrent subclass's recurrence) in the order of
    ``fused_blocks``. Since 2026-11-18 there is no point-cloud encoder: the object's geometry is the frozen v2 table's
    global code (core/mdp/object_shape.py); the class name is kept for the checkpoint class paths."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        zero_goal_progress_inputs: bool = False,
        exploration_scale_group: str | None = None,
        policy_block_group: str | None = None,
        policy_blocks: int = 0,
        policy_block_embedding_dim: int = 0,
        policy_group: str = "policy",
        column_selections: dict | None = None,
        normalized_selections: list | tuple = (),
        normalized_columns: dict | None = None,
        hand_object_attention: dict | None = None,
        head: str = "plain",
        residual_layout: tuple[int, int, int] = RESIDUAL_LAYOUT,
        readout_gain: float = 1.0,
    ) -> None:
        # The MLP head (heads.py; agent.actor_mlp_head / agent.critic_mlp_head write each role's structure): "plain"
        # rsl_rl's MLP, "layernorm" Linear -> LayerNorm -> ELU per hidden layer, "residual" the pre-LN residual head of
        # ``residual_layout`` (heads.RESIDUAL_LAYOUT; another layout only in tests), "resnet" the staged pre-LN residual
        # stream and "postln" the post-LN residual stream from the recurrent output over hidden_dims (a recurrent
        # model); the output layer's initial weight times ``readout_gain`` (agent.actor_readout_gain /
        # agent.critic_readout_gain).
        validate_head(head, residual_layout, readout_gain)
        self.head_kind, self.head_hidden_dims = str(head), tuple(int(width) for width in hidden_dims)
        self.readout_gain = float(readout_gain)
        self.residual_layout = tuple(int(value) for value in residual_layout)
        # MLPModel calls _get_latent_dim() during its constructor, so these
        # scalar dimensions must exist before calling super().__init__().
        self.zero_goal_progress_inputs = bool(zero_goal_progress_inputs)
        # The group in the policy role (first): the actor's measured ``policy``; the critic reads its simulated-state
        # copy ``policy_true`` (core/rl/runner_cfg.configure_true_state_critic).
        self.policy_group = str(policy_group)
        # The shared Contact/Grasp input layout of every stage: the policy group's robot-specific state block (the
        # floating hand's or the FR3-mounted hand's), then the shared tail ending with the current tolerances.
        policy_width = int(obs[self.policy_group].shape[-1])
        self.policy_state_dim = policy_width - POLICY_TAIL_DIM
        if self.policy_state_dim not in POLICY_STATE_DIMS:
            raise ValueError("The policy observation has an incompatible width.")
        self.object_index_column = self.policy_state_dim + GOAL_ERROR_DIM
        self.raw_observation_dim = policy_width
        self.non_point_dim = policy_width - OBJECT_INDEX_DIM
        self.normalized_non_point_dim = self.non_point_dim
        core_groups = list(obs_groups[obs_set])
        self.exploration_scale_group = exploration_scale_group
        self.exploration_scale_role = None
        if exploration_scale_group is not None and exploration_scale_group in core_groups:
            if core_groups[-1] != exploration_scale_group or core_groups.count(exploration_scale_group) != 1:
                raise ValueError("The exploration scale must be the last observation group, once.")
            if tuple(obs[exploration_scale_group].shape[1:]) != (1,):
                raise ValueError("The exploration scale observation must have one column.")
            core_groups = core_groups[:-1]
            self.exploration_scale_role = "actor" if obs_set == "actor" else "critic"
        elif exploration_scale_group is not None:
            raise ValueError("The configured exploration scale observation group is absent.")
        # SAPG (core/rl/sapg.py): the block id selects a learned embedding appended to the latent (a recurrent model's
        # after its recurrence, core/rl/model/recurrent.py); it is neither normalized nor fused with the other inputs.
        self.policy_block_group = policy_block_group
        self.policy_blocks = int(policy_blocks)
        self.policy_block_embedding_dim = int(policy_block_embedding_dim) if policy_block_group is not None else 0
        if policy_block_group is not None:
            if exploration_scale_group is not None:
                raise ValueError("The policy block and the exploration scale cannot share one model.")
            if core_groups.count(policy_block_group) != 1 or core_groups[-1] != policy_block_group:
                raise ValueError("The policy block must be the last observation group, once.")
            if tuple(obs[policy_block_group].shape[1:]) != (1,):
                raise ValueError("The policy block observation must have one column.")
            if self.policy_blocks < 2 or self.policy_block_embedding_dim < 1:
                raise ValueError("The policy block embedding needs at least two blocks and a positive width.")
            core_groups = core_groups[:-1]
        elif self.policy_blocks or policy_block_embedding_dim:
            raise ValueError("Policy block sizes need a policy block observation group.")
        if not core_groups or core_groups[0] != self.policy_group or len(set(core_groups)) != len(core_groups):
            raise ValueError(f"Model observation groups must start with {self.policy_group} and occur once.")
        # hand_object_attention.py: the role's hand-object snapshot group (the actor's measured
        # ``hand_object_geometry``, the critic's simulated ``hand_object_geometry_true``) holds a token snapshot that the
        # model's own attention module reads; its fused columns are the module's outputs. None: no module.
        self.attention_group = None
        self.attention_dim = 0
        self.hand_object_attention_config = None
        if hand_object_attention is not None:
            from ....shape.point_tokens import SNAPSHOT_WIDTH
            from ...mdp.hand_object_geometry import HAND_OBJECT_SNAPSHOT_GROUPS
            from .hand_object_attention import HAND_OBJECT_ATTENTION_CONFIG

            config = dict(hand_object_attention)
            if set(config) != set(HAND_OBJECT_ATTENTION_CONFIG):
                raise ValueError(f"hand_object_attention needs exactly the keys {sorted(HAND_OBJECT_ATTENTION_CONFIG)}.")
            group = HAND_OBJECT_SNAPSHOT_GROUPS[obs_set]
            if core_groups[-1] != group or core_groups.count(group) != 1:
                raise ValueError(f"The {obs_set}'s attention reads {group!r}, the last fused group, once.")
            if tuple(obs[group].shape[1:]) != (SNAPSHOT_WIDTH,):
                raise ValueError(f"The attention's snapshot group must have {SNAPSHOT_WIDTH} columns.")
            self.attention_group = group
            self.attention_dim = int(config["output"])
            self.hand_object_attention_config = config
        self.feedforward_command_dim = (
            FEEDFORWARD_COMMAND_DIM if FEEDFORWARD_COMMAND_KEY in core_groups else 0
        )
        if self.feedforward_command_dim and core_groups[1] != FEEDFORWARD_COMMAND_KEY:
            raise ValueError("The feedforward command group must directly follow policy.")
        # Groups read in part (group -> ascending disjoint [start, end) column ranges): the critic's copy of the actor's
        # sensing-dependent inputs as the actor reads them (core/rl/runner_cfg.configure_measured_critic). The ranges
        # are views of the group's tensor, concatenated with the other inputs in the same copy.
        self.column_selections = {str(group): tuple((int(start), int(end)) for start, end in ranges)
                                  for group, ranges in dict(column_selections or {}).items()}
        for group, ranges in self.column_selections.items():
            if group not in core_groups[1:] or group == FEEDFORWARD_COMMAND_KEY:
                raise ValueError(f"A column selection needs a non-policy group this model reads; got {group!r}.")
            previous = 0
            for start, end in ranges:
                if not previous <= start < end <= int(obs[group].shape[-1]):
                    raise ValueError(f"The column selection of {group!r} needs ascending disjoint ranges in its width.")
                previous = end
        # Selected copies of the policy-role group's quantities (the actor's measured policy group for the critic): their
        # columns follow the policy-role group's and pass the same running normalizer, each copy its own segment with
        # its own statistics, ending like the policy-role group with the goal error magnitude columns.
        self.normalized_selections = tuple(str(group) for group in normalized_selections)
        for group in self.normalized_selections:
            ranges = self.column_selections.get(group)
            if (ranges is None or int(obs[group].shape[-1]) != policy_width
                    or ranges[-1][1] != policy_width
                    or ranges[-1][1] - ranges[-1][0] < ABSOLUTE_ERROR_MAGNITUDE_DIM):
                raise ValueError(f"A normalized selection needs a selected policy-shaped group ending with the goal "
                                 f"error magnitude; got {group!r}.")
        blocks = [FusedBlock(self.policy_group, None, 0, self.non_point_dim, "policy")]
        segment_widths = [self.non_point_dim]
        for group in self.normalized_selections:
            width = sum(end - start for start, end in self.column_selections[group])
            blocks.append(FusedBlock(group, self.column_selections[group], self.non_point_dim,
                                     self.non_point_dim + width, "selection"))
            segment_widths.append(width)
            self.non_point_dim += width
            self.raw_observation_dim += width
        self.normalized_segment_widths = tuple(segment_widths)
        # The columns each further group contributes: its column selection or the whole group.
        read = {}
        for group in core_groups[1:]:
            if obs[group].ndim != 2:
                raise ValueError(f"Observation group {group!r} must be two-dimensional.")
            read[group] = self.column_selections.get(group, ((0, int(obs[group].shape[-1])),))
            width = sum(end - start for start, end in read[group])
            if group == FEEDFORWARD_COMMAND_KEY and width != FEEDFORWARD_COMMAND_DIM:
                raise ValueError("The feedforward command observation has an incompatible width.")
        # The plain normalized columns (group -> ascending disjoint [start, end) ranges of the group's own columns,
        # among those it contributes) pass the running normalizer's general statistics - the general count, every
        # column its own mean and variance, like the palm position - after the normalized selections, group by group in
        # the model's group order; the group's other columns stay in the raw tail at the group's place.
        normalized = {str(group): tuple((int(start), int(end)) for start, end in ranges)
                      for group, ranges in dict(normalized_columns or {}).items()}
        for group, ranges in normalized.items():
            columns = [column for start, end in ranges for column in range(start, end)]
            if (group not in read or group in (self.attention_group, *self.normalized_selections) or not columns
                    or columns != sorted(set(columns))
                    or not set(columns) <= {column for start, end in read[group] for column in range(start, end)}):
                raise ValueError(f"Normalized columns need ascending disjoint ranges of the columns that a non-policy "
                                 f"group of this model contributes; got {group!r}: {ranges}.")
        self.normalized_columns = {group: normalized[group] for group in core_groups[1:] if group in normalized}
        self.normalized_plain_dim = 0
        for group, ranges in self.normalized_columns.items():
            width = sum(end - start for start, end in ranges)
            blocks.append(FusedBlock(group, ranges, self.non_point_dim, self.non_point_dim + width, "plain"))
            self.non_point_dim += width
            self.raw_observation_dim += width
            self.normalized_plain_dim += width
        self.normalized_non_point_dim = self.non_point_dim
        for group in core_groups[1:]:
            if group in self.normalized_selections:
                continue
            if group == self.attention_group:
                # The module's outputs take the group's place, the last fused group; its snapshot columns are not fused.
                blocks.append(FusedBlock(group, None, self.non_point_dim, self.non_point_dim + self.attention_dim,
                                         "attention"))
                self.non_point_dim += self.attention_dim
                continue
            plain = {column for start, end in self.normalized_columns.get(group, ()) for column in range(start, end)}
            ranges = _column_ranges([column for start, end in read[group] for column in range(start, end)
                                     if column not in plain])
            if not ranges:
                continue
            width = sum(end - start for start, end in ranges)
            blocks.append(FusedBlock(group, ranges, self.non_point_dim, self.non_point_dim + width, "raw"))
            self.non_point_dim += width
            self.raw_observation_dim += width
        self.fused_blocks = tuple(blocks)
        # Every group's fused columns where they form one block (a group split between the normalized and the raw
        # columns has two blocks: fused_blocks).
        spans = {}
        for block in self.fused_blocks:
            spans.setdefault(block.group, []).append((block.start, block.end))
        self.group_columns = {group: found[0] for group, found in spans.items() if len(found) == 1}
        self.unnormalized_tail_dim = self.non_point_dim - self.normalized_non_point_dim
        # The actor (the model with the action distribution) explores with the std this model holds in every stage: one
        # state-independent log std vector per SAPG block (STD_CONTRACT); the critic has none.
        self.conditional_std_enabled = distribution_cfg is not None
        requested_obs_normalization = bool(obs_normalization)

        # The policy group's raw columns (173 on the floating hand) enter normalized without the object index, and so do
        # the normalized selections and the normalized columns (AdjustOnTable: every input live from stage 0's first
        # step - raw, an uncentred live column trains its first-layer weights as a copy of the bias; centred, it no
        # longer couples to it). The other columns (the stage's progress and context columns gated by the course or a
        # latch, which a normalizer fit while they were constant would inflate when they activate, and the attention's
        # outputs) bypass running normalization. Build the base MLP for that fused width and replace its
        # raw-observation normalizer below.
        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=False,
            distribution_cfg=distribution_cfg,
        )
        if self.head_kind != "plain":
            # The base built rsl_rl's MLP; a normalized head replaces it (same input and output widths). The resnet /
            # postln stream starts at the recurrent output, the head input's leading columns (a recurrent model only).
            # The head draws its weights from its own CPU stream, seeded by a number drawn from the global one, which
            # then continues as after the plain head (Codex p2heads1 Medium 1): every other parameter - the LSTM, the
            # block embedding, the attention, the split head, the critic built after the actor - draws what it draws
            # with the plain head at the same seed, so a head comparison compares the heads only.
            plain = self.mlp
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(int(torch.randint(2 ** 62, ())))
                self.mlp = build_head(self.head_kind, plain[0].in_features, plain[-1].out_features, hidden_dims,
                                      activation, self.residual_layout,
                                      stream_dim=getattr(self, "recurrent_hidden_size", None))
                if self.distribution is not None:
                    self.distribution.init_mlp_weights(self.mlp)
        if self.readout_gain != 1.0:
            with torch.no_grad():
                self.mlp[-1].weight.mul_(self.readout_gain)

        # A recurrent subclass inserts its recurrence between the fused inputs and the heads here.
        self._build_trunk()
        if self.zero_goal_progress_inputs:
            # Zero inputs have zero weight gradients during Contact. These
            # columns start neutral when Grasp activates the real context.
            # The feed-forward command and the object geometry columns are live in Contact and keep their
            # initialization; every other group after the policy-role group is zeroed.
            weight = self._fused_input_weight()
            with torch.no_grad():
                for block in self.fused_blocks[1:]:
                    if block.group not in (FEEDFORWARD_COMMAND_KEY, *LIVE_GEOMETRY_GROUPS):
                        weight[:, block.start:block.end].zero_()
        layouts = {layout.action_dim: layout for layout in ACTION_LAYOUTS}
        if self.distribution is not None and output_dim in layouts:
            # A new actuation channel starts neutral: zero feed-forward mean in every state (the default init
            # gave a random static torque of ~0.3 of the effort limit). Loaded checkpoints overwrite it.
            position_dim = layouts[output_dim].position_dim
            output_layer = [module for module in self.mlp if isinstance(module, nn.Linear)][-1]
            with torch.no_grad():
                output_layer.weight[position_dim:].zero_()
                output_layer.bias[position_dim:].zero_()
        # The critic's view of the episode noise scale (gpt-6-astra round 57: future exploration changes the value):
        # log b projected into the value MLP's first hidden pre-activation, zero-initialized (log 1 = 0, so full-noise
        # episodes start exactly as without the scale; trainable). The actor gets no projection - b only multiplies its
        # std outside the network, so it cannot condition its std on b.
        self.noise_projection: nn.Linear | None = None
        if self.exploration_scale_role == "critic":
            first = self.mlp[0]
            if not isinstance(first, nn.Linear):
                raise TypeError("The episode noise scale needs a linear first layer in the value MLP.")
            self.noise_projection = nn.Linear(1, first.out_features, bias=False)
            with torch.no_grad():
                self.noise_projection.weight.zero_()
        self.obs_normalization = requested_obs_normalization
        self.obs_normalizer = (
            GoalErrorAwareNormalization(
                self.normalized_non_point_dim, ABSOLUTE_ERROR_MAGNITUDE_DIM,
                segment_widths=self.normalized_segment_widths,
                plain_dim=self.normalized_plain_dim,
            )
            if self.obs_normalization
            else nn.Identity()
        )
        # The (blocks, action dim) log std table of the actor, one row per SAPG block (one row without SAPG); None for the
        # critic. Every row starts at the configured log std (log init_std; D2's net drives log net_init_std) and IS its
        # log std: no input, no map, capped at LOG_STD_CAP by PPO's projection (SAPG's and SimToolReal's sigma). Each
        # row reads its own block's row of the full table, so the table has a gradient on every rank, and std PPO and
        # entropy reach only the rows' own blocks.
        self.block_log_std: nn.Parameter | None = None
        if self.conditional_std_enabled:
            if not isinstance(self.distribution, SqrtGaussianDistribution):
                raise ValueError("The actor's std vectors require a SqrtGaussian actor")
            # Retain the initialization value in checkpoints, but remove the unused global noise parameter from
            # optimization. Sampling uses the block vectors only.
            initial = self.distribution.log_std_param.detach().clone()
            rows = self.policy_blocks if self.policy_block_group is not None else 1
            self.block_log_std = nn.Parameter(initial.expand(rows, -1).clone())
            del self.distribution.log_std_param
            self.distribution.register_buffer("log_std_param", initial)
        self.block_embedding: nn.Parameter | None = None
        if self.policy_block_group is not None:
            like = self.mlp[-1].weight                          # the output Linear: every head ends with one
            self.block_embedding = nn.Parameter(
                torch.randn(self.policy_blocks, self.policy_block_embedding_dim).to(like))
        # Built last: the other layers draw the same initial weights as without it.
        self.hand_object_attention = None
        if self.hand_object_attention_config is not None:
            from .hand_object_attention import HandObjectAttention

            self.hand_object_attention = HandObjectAttention(**self.hand_object_attention_config).to(self.mlp[-1].weight)

    def head_contract(self) -> dict:
        """The MLP head's kind, widths and readout gain (heads.py)."""
        return head_contract(self.head_kind, self.head_hidden_dims, self.residual_layout, self.mlp, self.readout_gain)

    def _build_trunk(self) -> None:
        """Feed-forward: the fused inputs enter the heads directly."""

    def _fused_input_weight(self) -> Tensor:
        """The weight whose input columns are the fused observation."""
        return self.mlp[0].weight

    def policy_stats(self, obs):
        latent = self.get_latent(obs)
        return self.mean_output(latent, obs), self._log_std(latent, obs)

    @property
    def has_block_std(self) -> bool:
        """One std vector per SAPG block."""
        return self.block_log_std is not None and self.policy_block_group is not None

    def exploration_std_parameters(self) -> tuple[nn.Parameter, ...]:
        """The trainable state-independent exploration std: the actor's log std table; none for the critic. PPO steps
        it in its own Adam group at a fixed rate (core/rl/ppo.py OPTIMIZER_GROUPS)."""
        return () if self.block_log_std is None else (self.block_log_std,)

    def _log_std(self, latent: Tensor, obs: TensorDict) -> Tensor:
        """The log std of ``latent``'s rows: the row's own block's vector, the same in every state (capped by PPO's
        projection, not here; and the episode noise scale's log b where the actor reads one)."""
        # Indexing the full (blocks, dim) table gives the whole table a gradient (zero rows for absent blocks) on every
        # rank, so the distributed reduction packs the same tensors everywhere.
        ids = (self._policy_block_ids(obs) if self.policy_block_group is not None
               else torch.zeros(latent.shape[:-1], dtype=torch.long, device=latent.device))
        log_std = self.block_log_std[ids]
        if self.exploration_scale_role == "actor":
            # The episode's scale b multiplies the std outside the network (mdp/episode_noise.py): the stored b gives
            # the act-time and the update-time likelihood, entropy and KL of the same scaled distribution.
            log_std = log_std + self._log_noise_scale(obs, latent)
        # The entropy (output_entropy) reads this log std; its gradient reaches each row's own block vector only, the
        # mean is detached in the entropy. (SAPG blocks never carry an episode noise scale.)
        self._entropy_log_std = log_std if self.has_block_std else None
        return log_std

    @property
    def output_entropy(self) -> Tensor:
        """With SAPG block stds: the entropy of the last forward's distribution with the mean detached; its gradient
        reaches each row's own std vector only."""
        return self.output_entropy_per_group.sum(dim=-1)

    @property
    def output_entropy_per_group(self) -> Tensor:
        """output_entropy per action group (the distribution's entropy_per_group order: the base's groups, then the
        hand's one-dimensional latents), for SAPG's per-channel coefficients (core/rl/sapg.py)."""
        block_log_std = getattr(self, "_entropy_log_std", None)
        if not self.has_block_std or block_log_std is None:
            return self.distribution.entropy_per_group
        mean = self.distribution.mean
        if block_log_std.shape != mean.shape:
            raise RuntimeError("The block std does not belong to the last forward's distribution.")
        return self.distribution.entropy_per_group_of(mean.detach(), block_log_std.exp())

    def _policy_block_ids(self, obs: TensorDict) -> Tensor:
        ids = obs[self.policy_block_group][..., 0].long()
        torch._assert_async(((ids >= 0) & (ids < self.policy_blocks)).all(), "Policy block id out of range")
        return ids

    def _log_noise_scale(self, obs: TensorDict, latent: Tensor) -> Tensor:
        scale = obs[self.exploration_scale_group].to(latent)
        if scale.shape != (*latent.shape[:-1], 1):
            raise ValueError(f"The episode noise scale must have shape {(*latent.shape[:-1], 1)}; got "
                             f"{tuple(scale.shape)}.")
        if not bool((scale > 0.0).all()):
            raise ValueError("The episode noise scale must be positive.")
        return scale.log()

    def mean_output(self, latent: Tensor, obs: TensorDict) -> Tensor:
        if self.noise_projection is None:
            return self.mlp(latent)
        hidden = self.mlp[0](latent)
        hidden = hidden + self.noise_projection(self._log_noise_scale(obs, latent))
        for layer in list(self.mlp)[1:]:
            hidden = layer(hidden)
        return hidden

    def hidden_output(self, obs: TensorDict) -> Tensor:
        latent = self.get_latent(obs)
        layers = list(self.mlp)
        if not isinstance(layers[-1], nn.Linear):
            raise TypeError("The MLP must end with its output layer.")
        hidden = layers[0](latent)
        if self.noise_projection is not None:
            hidden = hidden + self.noise_projection(self._log_noise_scale(obs, latent))
        for layer in layers[1:-1]:
            hidden = layer(hidden)
        return hidden

    def hidden_output_dim(self) -> int:
        return [module for module in self.mlp if isinstance(module, nn.Linear)][-1].in_features

    def _fused_dim(self) -> int:
        return self.non_point_dim

    def _get_latent_dim(self) -> int:

        return self._fused_dim() + self.policy_block_embedding_dim

    def forward(
        self,
        obs: TensorDict,
        masks: Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        latent = self.get_latent(obs, masks, hidden_state)
        mlp_output = self.mean_output(latent, obs)
        if self.distribution is None:
            return mlp_output
        if not stochastic_output:
            return self.distribution.deterministic_output(mlp_output)
        self.distribution.update(mlp_output, conditional_log_std=self._log_std(latent, obs))
        return self.distribution.sample()

    def _fused_groups(self) -> list[str]:
        return [name for name in self.obs_groups if name not in (self.exploration_scale_group, self.policy_block_group)]

    def _group_pieces(self, obs: TensorDict) -> list[Tensor]:
        """The raw fused columns' tensors in the fused order (fused_blocks, without the attention's outputs): the
        policy-role group whole, every other block as views of its columns."""
        pieces = []
        for block in self.fused_blocks:
            if block.normalization == "attention":
                continue
            value = obs[block.group]
            pieces.extend([value] if block.ranges is None else [value[..., start:end] for start, end in block.ranges])
        return pieces

    def _concatenate_observations(self, obs: TensorDict) -> Tensor:
        raw_observation = torch.cat(self._group_pieces(obs), dim=-1)
        if raw_observation.ndim != 2:
            raise ValueError(
                "GoalConditionedPointNetModel expects a 2-D observation; "
                f"got {tuple(raw_observation.shape)}."
            )
        if raw_observation.shape[-1] != self.raw_observation_dim:
            raise ValueError(
                "GoalConditionedPointNetModel expects observation width "
                f"{self.raw_observation_dim}; got "
                f"{raw_observation.shape[-1]}."
            )
        return raw_observation

    def _compact_observations(self, obs: TensorDict) -> Tensor:
        """The raw fused columns without the policy-role group's object index column."""
        groups = self._group_pieces(obs)
        if any(group.ndim != 2 for group in groups):
            raise ValueError("GoalConditionedPointNetModel expects a 2-D observation.")
        width = sum(group.shape[1] for group in groups)
        if width != self.raw_observation_dim:
            raise ValueError(f"GoalConditionedPointNetModel expects observation width {self.raw_observation_dim}; got {width}.")

        def columns(start, end):
            pieces, offset = [], 0
            for group in groups:
                left, right = max(start - offset, 0), min(end - offset, group.shape[1])
                if left < right:
                    pieces.append(group[:, left:right])
                offset += group.shape[1]
            return pieces

        index = self.object_index_column
        return torch.cat(columns(0, index) + columns(index + OBJECT_INDEX_DIM, width), dim=-1)

    def get_latent(
        self,
        obs: TensorDict,
        masks: Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> Tensor:

        del masks, hidden_state
        latent = self._fused_features(obs)
        if self.block_embedding is None:
            return latent
        return torch.cat((latent, self.block_embedding[self._policy_block_ids(obs)].to(latent)), dim=-1)

    def _fused_features(self, obs: TensorDict) -> Tensor:
        """The normalized columns and the raw tail groups, one row per observation (then the attention's outputs
        in the hand-object geometry group's place, the last fused group)."""
        observation = self._compact_observations(obs)
        tail = self.unnormalized_tail_dim - self.attention_dim
        if tail:
            latent = torch.cat((self.obs_normalizer(observation[:, :-tail]), observation[:, -tail:]), dim=-1)
        else:
            latent = self.obs_normalizer(observation)
        if self.hand_object_attention is not None:
            latent = torch.cat((latent, self.hand_object_attention(obs[self.attention_group])), dim=-1)
        expected = self._fused_dim()
        if latent.shape[-1] != expected:
            raise RuntimeError(f"Fused latent must be {expected}-D; got {latent.shape[-1]}.")
        return latent

    def zeroed_input_columns(self) -> tuple[int, ...]:
        """The fused input columns _fused_features zeroes after normalization (core/rl/init_donor.py): none here."""
        return ()

    def update_normalization(self, obs: TensorDict) -> None:

        if not self.obs_normalization:
            return
        non_point_observation = self._compact_observations(obs)
        if not isinstance(self.obs_normalizer, EmpiricalNormalization):
            raise RuntimeError("Expected EmpiricalNormalization for non-point input.")
        tail = self.unnormalized_tail_dim - self.attention_dim
        self.obs_normalizer.update(non_point_observation[:, :-tail] if tail else non_point_observation)

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("The functional grasping models have no TorchScript export wrapper.")

    def as_onnx(self, verbose: bool) -> nn.Module:
        del verbose
        raise NotImplementedError("The functional grasping models have no ONNX export wrapper.")


__all__ = [
    "FINAL_TARGET_END",
    "FINAL_TARGET_START",
    "LOG_STD_CAP",
    "MAGNITUDE_END",
    "MAGNITUDE_START",
    "NON_POINT_DIM",
    "OBJECT_INDEX_COLUMN",
    "STD_CONTRACT",
    "STD_VECTOR_KEY",
    "FusedBlock",
    "GoalConditionedPointNetModel",
    "LIVE_GEOMETRY_GROUPS",
]
