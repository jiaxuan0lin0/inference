

import dataclasses

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from ..constants import DISCOUNT


@configclass
class PointNetPlusPlusModelCfg(RslRlMLPModelCfg):
    class_name: str = "manipulation.tasks.functional_grasping.core.rl.model.model:GoalConditionedPointNetModel"
    zero_goal_progress_inputs: bool = False        # old inactive_goal_context (same polarity: True in P / C)
    exploration_scale_group: str | None = None     # new (spec 2.6): P "episode_noise_scale" (actor and critic)
    # SAPG (core/rl/sapg.py): the block observation group and its embedding; set together with RunnerCfg.sapg.
    policy_block_group: str | None = None
    policy_blocks: int = 0
    policy_block_embedding_dim: int = 0
    # The observation group in the policy role: the actor's "policy" (the measured reading) or the critic's simulated
    # state copy "policy_true" (configure_true_state_critic).
    policy_group: str = "policy"
    # Groups read in part: group -> [[start, end), ...] column ranges (configure_measured_critic).
    column_selections: dict = {}  # noqa: RUF012 - configclass copies instance defaults
    # Selected copies of the policy-role group's quantities normalized with it (each its own segment of statistics).
    normalized_selections: list = []  # noqa: RUF012 - configclass copies instance defaults
    # Columns passing the running normalizer's general mean / std statistics: group -> [[start, end), ...] ranges of the
    # group's own columns (among those the model reads); the group's other columns stay raw.
    normalized_columns: dict = {}  # noqa: RUF012 - configclass copies instance defaults


@configclass
class RecurrentPointNetModelCfg(PointNetPlusPlusModelCfg):
    """Fused inputs -> LSTM -> heads (core/rl/model/recurrent.py); the bypass groups enter the heads after the LSTM."""
    class_name: str = "manipulation.tasks.functional_grasping.core.rl.model.recurrent:RecurrentPointNetModel"
    recurrent_hidden_size: int = 1024
    recurrent_num_layers: int = 1
    recurrent_sequence_length: int = 16
    recurrent_bypass_groups: list = []  # noqa: RUF012 - configclass copies instance defaults
    # The heads read LayerNorm(h_t) with an elementwise affine (rl_games' recurrent layer_norm; 12-09); False: raw h_t.
    recurrent_output_layer_norm: bool = True


@configclass
class FunctionalGraspingPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    # Upper bound of the KL-adaptive actor learning rate; None keeps rsl_rl's 1e-2.
    learning_rate_ceiling: float | None = None
    # The fixed Adam step size of the actor's state-independent exploration std (its own optimizer group). The KL the
    # adaptive schedule measures barely sees the std's drift, so a std stepped at the adaptive rate moved as fast as the
    # mean network's KL allowed, which grows with the GPU count.
    std_learning_rate: float = 3e-4
    # When the actor's KL-adaptive rate moves (FunctionalGraspingPPO, ppo.KL_SCHEDULES; 12-10): "minibatch" = rsl_rl's
    # rule before every minibatch's step (desired_kl, x1.5 / 1.5); "epoch_mean" = rl_games' AdaptiveScheduler as
    # SimToolReal uses it - once per epoch on the ranks' mean epoch KL against epoch_kl_threshold, from
    # epoch_start_learning_rate within [epoch_min_learning_rate, epoch_max_learning_rate] (rl_games' values; the
    # learning_rate_ceiling still caps it); the critic keeps learning_rate.
    kl_schedule: str = "minibatch"
    epoch_kl_threshold: float = 0.016
    epoch_start_learning_rate: float = 1e-4
    epoch_min_learning_rate: float = 1e-6
    epoch_max_learning_rate: float = 1e-2
    # The bounds loss on the FR3 D2 policy mean (core/rl/ppo.py _BoundsLoss; 12-11, with the clipped action map), in the
    # actor loss as a batch mean per sample of: global, bounds_loss_coef * sum over the 7 arm and 22 hand net-drive
    # latents of relu(|mu| - bounds_loss_soft_bound)^2 (rl_games' bound loss); state, bounds_loss_state_coef * sum over
    # the arm's 7 and the hand's 2 x 22 channels of relu(discard - bounds_loss_state_allowance)^2, the discard the
    # executable chain would cut [full steps] for the clipped mean in the stored state (core/control/command_chain.py).
    # Both coefficients 0: off.
    bounds_loss_coef: float = 0.0
    bounds_loss_soft_bound: float = 1.1
    bounds_loss_state_coef: float = 0.0
    bounds_loss_state_allowance: float = 0.1


@configclass
class SqrtGaussianDistributionCfg:
    class_name: str = "manipulation.tasks.functional_grasping.core.rl.model.action_distribution:SqrtGaussianDistribution"
    init_std: float = 0.35


@configclass
class RunnerCfg(RslRlOnPolicyRunnerCfg):

    seed: int = 42
    # exp/pair-20261209: a run's init_parameters.pt to start from instead of this run's own seeded draw (core/rl/
    # init_donor.py: parameters by name, the fused-input weight by input name, then every RNG reseeded with ``seed``);
    # empty: the own draw.
    init_donor: str = ""
    # 12-10: decoupled (AdamW) weight decay of the actor's / the critic's LSTM matrices only, at their groups' current
    # rates (FunctionalGraspingPPO.configure_lstm_weight_decay); 0: none, that role's optimizer group as before.
    actor_lstm_weight_decay: float = 0.0
    critic_lstm_weight_decay: float = 0.0
    # 12-12: the size cap of the actor's LSTM matrices as a multiple of their nominal initialization norm - each matrix
    # is projected back onto its Frobenius ball after every optimizer step, in place of the weight decay
    # (FunctionalGraspingPPO.configure_lstm_norm_cap); 0: none.
    actor_lstm_norm_cap: float = 0.0
    # 12-13: the actor's LSTM matrices step at this fraction of the actor's adaptive rate
    # (FunctionalGraspingPPO.configure_lstm_rate_ratio; recorded with the cap, so it needs one); 1: the actor's rate.
    actor_lstm_rate_ratio: float = 1.0
    # 12-13: the actor's LSTM matrices shrink by kappa * (rate / r0)^2 per optimizer step, r0 the rms entry of their
    # initialization - the size at which that balances Adam's growth does not move with the rate
    # (FunctionalGraspingPPO.configure_lstm_square_decay; 0.114: about twice the initialization); 0: none.
    actor_lstm_square_decay: float = 0.0
    # 12-20 (user): the critic's LSTM matrices under the same square decay, kappa * (rate / r0)^2 per optimizer step at
    # the critic's fixed rate and r0 of the critic's LSTM (FunctionalGraspingPPO.configure_lstm_square_decay); not with
    # critic_lstm_weight_decay; 0: none.
    critic_lstm_square_decay: float = 0.0
    # 12-20 (user, step 6): each hidden Linear weight of the actor's / the critic's MLP head (the resnet head's branch
    # Linears and its projection; not the output Linear, biases, LayerNorms, embedding, attention or std) shrinks by
    # kappa * (rate / r0)^2 per optimizer step, r0 that tensor's initialization rms, at the actor's adaptive / the
    # critic's fixed rate (FunctionalGraspingPPO.configure_head_square_decay; 0.5: about the initialization); 0: none.
    actor_head_square_decay: float = 0.0
    critic_head_square_decay: float = 0.0
    # 12-20 (user): each role's MLP head structure (core/rl/model/heads.py, written into that role's model arguments by
    # heads.apply_mlp_heads; until the 12-20 head diagnosis one agent.mlp_head for both roles): "plain" (rsl_rl's MLP
    # over the role's hidden_dims), "layernorm" (Linear -> LayerNorm -> ELU per hidden layer), "residual"
    # (heads.RESIDUAL_LAYOUT: a 512-wide pre-LN residual stream, 2 blocks of inner width 1152, the big plain head's
    # parameter count; hidden_dims do not apply), "resnet" (a staged pre-LN residual stream from LayerNorm(h_t) over
    # hidden_dims without an input Linear: identity skips within a run of equal widths, a bias-free projection at a width
    # change, the block embedding into layer 1's branch, a final LayerNorm before the output Linear) or "postln" (the
    # resnet head's stages and shortcuts with an affine LayerNorm after every addition, no extra final LayerNorm).
    actor_mlp_head: str = "plain"
    critic_mlp_head: str = "plain"
    # 12-20 (user): each role's readout gain - the output Linear's initial weight (not its bias) times this value
    # (heads.apply_mlp_heads writes it into the role's model arguments; the role's head contract records it). The gains
    # at which a head starts at the plain head's initial output scale (heads.py): plain 1.0, layernorm 0.10, residual /
    # resnet / postln 0.08; the defaults are the plain heads' 1.0 - a run that sets a normalized head sets its gain.
    actor_readout_gain: float = 1.0
    critic_readout_gain: float = 1.0
    # 12-14 (experiment): the exploration std parameters step at the actor's KL-adaptive rate (rl_games, rsl_rl: one
    # rate for the policy and its sigma) in place of the fixed algorithm.std_learning_rate
    # (FunctionalGraspingPPO.configure_std_rate_follows_actor).
    std_rate_follows_actor: bool = False
    num_steps_per_env = 32
    max_iterations = 5000
    save_interval = 100
    clip_actions = None
    actor = PointNetPlusPlusModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
                                     distribution_cfg=SqrtGaussianDistributionCfg())
    critic = PointNetPlusPlusModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = FunctionalGraspingPpoAlgorithmCfg(
        class_name="manipulation.tasks.functional_grasping.core.rl.ppo:FunctionalGraspingPPO",
        clip_param=0.2, value_loss_coef=1.0, use_clipped_value_loss=False, entropy_coef=0.005, num_learning_epochs=5,
        num_mini_batches=4, learning_rate=3e-4, schedule="adaptive", gamma=DISCOUNT, lam=0.95, desired_kl=0.02,
        max_grad_norm=1.0,
    )
    # SAPG leader-follower blocks (core/rl/sapg.py SapgConfig fields); None trains one policy.
    sapg: dict | None = None


# The LSTM line (exp/aot-contact81-20261031, aot_contact81_r1only_r16e2): fused inputs -> LSTM1024 x 1, 16-step TBPTT, the
# 512/256/128 heads, KL-adaptive actor learning rate capped at 1e-3.
RECURRENT_LEARNING_RATE_CEILING = 1e-3


# The actor's measured groups and the critic's simulated-state copies (core/sensing/sensor_model.py).
TRUE_STATE_GROUPS = {"policy": "policy_true", "lift_command": "lift_command_true"}


def configure_true_state_critic(cfg) -> None:
    """The critic reads the simulated state: every measured group it shares with the actor becomes its simulated-state
    copy (TRUE_STATE_GROUPS; the policy role's group ``policy_true``), and it also reads the episode's sensing draws
    (``sensor_context``) and the environment's randomized physics (``physics_context``). Call first in a stage runner
    configuration's ``__post_init__``, before the SAPG and recurrent configuration."""
    from ..scene.physics_context import PHYSICS_CONTEXT_KEY
    from ..sensing.sensor_model import SENSOR_CONTEXT_KEY

    groups = [TRUE_STATE_GROUPS.get(group, group) for group in cfg.obs_groups["critic"]]
    cfg.obs_groups = {**cfg.obs_groups, "critic": [*groups, SENSOR_CONTEXT_KEY, PHYSICS_CONTEXT_KEY]}
    cfg.critic.policy_group = TRUE_STATE_GROUPS["policy"]


def configure_measured_critic(cfg, selections: dict[str, list[list[int]]], *, normalized: tuple[str, ...] = ()) -> None:
    """The critic also reads the actor's sensing-dependent inputs exactly as the actor reads them (a history-state
    critic: Baisero & Amato 2022; OpenAI 2019's value network and DeXtreme's central value read the noisy and the clean
    observations): ``selections`` maps each of the actor's measured groups to its sensing-dependent column ranges. The
    groups join the critic's inputs before the sensing context, read in part as views of the tensors the actor's
    groups already computed (no recomputation). Each one is encoded like its simulated copy: the ``normalized`` ones
    (the measured policy group) pass the critic's own running normalizer with the policy-role group (each its own
    segment of statistics); the others enter raw at their fixed scales, or as plain normalized columns where the stage
    lists them in the critic's ``normalized_columns`` with their copies (AdjustOnTable). Call after
    configure_true_state_critic."""
    from ..sensing.sensor_model import SENSOR_CONTEXT_KEY

    groups = list(cfg.obs_groups["critic"])
    if SENSOR_CONTEXT_KEY not in groups or set(selections) & set(groups):
        raise ValueError("configure_measured_critic follows configure_true_state_critic, once")
    position = groups.index(SENSOR_CONTEXT_KEY)
    cfg.obs_groups = {**cfg.obs_groups, "critic": groups[:position] + list(selections) + groups[position:]}
    cfg.critic.column_selections = {group: [list(r) for r in ranges] for group, ranges in selections.items()}
    cfg.critic.normalized_selections = list(normalized)


def configure_recurrent_runner_cfg(cfg, *, critic_bypass_groups=()) -> None:
    """A stage runner configuration with the recurrent actor and critic, every other model setting kept."""
    for role, bypass in (("actor", ()), ("critic", tuple(critic_bypass_groups))):
        model = getattr(cfg, role)
        values = {field.name: getattr(model, field.name) for field in dataclasses.fields(PointNetPlusPlusModelCfg)
                  if field.name != "class_name"}
        setattr(cfg, role, RecurrentPointNetModelCfg(**values, recurrent_bypass_groups=list(bypass)))
    cfg.algorithm.learning_rate_ceiling = RECURRENT_LEARNING_RATE_CEILING


@configclass
class D2NetSqrtGaussianDistributionCfg:
    """PPO's sqrt-mapped Gaussian over the palm latents and one net drive per hand joint (core/rl/model/d2.py)."""
    class_name: str = "manipulation.tasks.functional_grasping.core.rl.model.d2:D2NetSqrtGaussianDistribution"
    # The main recipe's initial std (user 12-11, every SAPG block; an init donor's std table is not taken): 0.6 on the
    # base latents (the FR3 arm joints) and on the hand's net drives. Until 12-11 1 on every sampled latent (11-16,
    # SimToolReal's).
    init_std: float = 0.6
    net_init_std: float = 0.6


@configclass
class D2RecurrentPointNetModelCfg(RecurrentPointNetModelCfg):
    """The recurrent actor whose split head turns PPO's net drives into joint-target and feed-forward commands."""
    class_name: str = "manipulation.tasks.functional_grasping.core.rl.model.d2:D2RecurrentPointNetModel"
    # core/rl/split_head.py SplitHeadConfig fields; recorded in the checkpoint contract.
    split_head: dict = {}  # noqa: RUF012 - configclass copies instance defaults
    # The grip-scale and per-finger pad-force terms of the net drives' mean (core/rl/model/d2.py; the split redesign's
    # verification arms, 12-12).
    force_heads: bool = False


def configure_d2_runner_cfg(cfg) -> None:
    """A recurrent stage runner configuration with the D2 actor (design: logs/analysis/fight_20261105/c15_root/
    DESIGN_null_space_split_head.md): the actor reads the hand_split group outside its trunk, its distribution samples
    the 28 palm / net-drive latents. Call after configure_recurrent_runner_cfg (and SAPG's configure_runner_cfg)."""
    from .model.d2 import SPLIT_GROUP

    model = cfg.actor
    if not isinstance(model, RecurrentPointNetModelCfg):
        raise ValueError("The D2 actor is recurrent: configure the recurrent runner first")
    values = {field.name: getattr(model, field.name) for field in dataclasses.fields(RecurrentPointNetModelCfg)
              if field.name not in ("class_name", "distribution_cfg")}
    cfg.actor = D2RecurrentPointNetModelCfg(**values, distribution_cfg=D2NetSqrtGaussianDistributionCfg())
    groups = list(cfg.obs_groups["actor"])
    if SPLIT_GROUP in groups:
        raise ValueError(f"The actor already reads {SPLIT_GROUP!r}")
    # Before a trailing SAPG block group (the model requires the block group last).
    position = len(groups) - 1 if groups and groups[-1] == "policy_block" else len(groups)
    groups.insert(position, SPLIT_GROUP)
    cfg.obs_groups = {**cfg.obs_groups, "actor": groups}


__all__ = ["D2NetSqrtGaussianDistributionCfg", "D2RecurrentPointNetModelCfg", "FunctionalGraspingPpoAlgorithmCfg",
           "PointNetPlusPlusModelCfg", "RECURRENT_LEARNING_RATE_CEILING", "RecurrentPointNetModelCfg", "RunnerCfg",
           "SqrtGaussianDistributionCfg", "TRUE_STATE_GROUPS", "configure_d2_runner_cfg", "configure_measured_critic",
           "configure_recurrent_runner_cfg", "configure_true_state_critic"]
