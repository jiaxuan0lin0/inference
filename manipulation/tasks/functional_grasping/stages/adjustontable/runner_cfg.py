"""PPO configuration for AdjustOnTable (the in-episode band ladder) and its continuation pool."""

from __future__ import annotations
from dataclasses import asdict
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.rl.runner_cfg import (
    TRUE_STATE_GROUPS,
    RunnerCfg,
    configure_d2_runner_cfg,
    configure_measured_critic,
    configure_recurrent_runner_cfg,
    configure_true_state_critic,
)
from manipulation.tasks.functional_grasping.core.rl.sapg import configure_runner_cfg
from .advantage_scale import AdvantageScaleConfig
from .continuation_pool.core import ContinuationPoolConfig


def measured_policy_columns() -> list[list[int]]:
    """The FR3-mounted hand's policy group (observations.ArmPolicyObservationCfg) columns that depend on the sensing
    model (core/sensing/sensor_model.py) and differ between the actor's reading and the simulated state: every term but
    the target condition (the object index and the final target) and the arm proprioception's executed arm velocity (the
    PC's limiter state) - those two are the same for the actor and the critic and enter once, through policy_true. In:
    the palm pose and twist in the base frame, the arm joints, their velocities and target errors, the hand's joints,
    velocities and target errors, the object in the palm and in the base frame, the goal error and its magnitude."""
    from manipulation.tasks.functional_grasping.core.mdp.observations import (
        ARM_EXECUTED_VELOCITY_COLUMNS, ARM_STATE_OBSERVATION_DIM, FINAL_GRASP_TARGET_DIM, GOAL_ERROR_DIM,
        OBJECT_INDEX_DIM, POLICY_TAIL_DIM)

    object_index = ARM_STATE_OBSERVATION_DIM + GOAL_ERROR_DIM
    command_start, command_end = ARM_EXECUTED_VELOCITY_COLUMNS
    return [[0, command_start], [command_end, object_index],
            [object_index + OBJECT_INDEX_DIM + FINAL_GRASP_TARGET_DIM, ARM_STATE_OBSERVATION_DIM + POLICY_TAIL_DIM]]


def normalized_columns() -> tuple[dict, dict]:
    """The actor's and the critic's columns that pass the running normalizer's general statistics (every column its own
    mean and std, like the palm position), beyond the policy groups (group -> [[start, end), ...] of its own columns):
    every input live from the episode's first step whose distribution no band or latch switches. Raw, such a column
    is uncentred (the lift command's H_abs 0.261 +- 0.067 m, mean^2 / var 15) and its first-layer weights train as
    copies of the bias (the lift command's: cos 0.93 / 0.96 with the bias drift; the actor never formed H_abs - z_ee);
    centred, it no longer couples to the bias. In: the critic's reference progress (goal_progress, live from the first
    running tick, which sets the prelift latch; normalized with the policy group until 12-08, when it left the actor),
    the lift command (the object's remaining height to the target T, (T - z_obj) / 0.30 m; the actor's from its
    measured object height and both critic copies), the held hand
    feed-forward command, the frozen object shape, the critic's remaining-time fraction, the episode's rise dH and the
    object's remaining height to the target (lift_context, both every tick from the start), the unclamped hand joint
    reading, the episode's sensing draws and events with the delivered object pose's age (sensor_context) and its
    physics draws (physics_context). Raw: the
    columns a band or a latch gates or switches - the ladder's band thermometer, the final-band progress, the contact
    stage and contact memory context, lift_context's carried share, object-off-table flag, lift row counts, slip and LIFTED
    (until 12-02 also C and P's window; until 12-11 the hold-window runs and the put-back's run) (zero or
    constant until their row or the lift-off; a normalizer
    fit while they were constant would inflate them when they activate, its count in the billions adapting slowly) -
    and the critic
    context's table and object contact forces
    (zero without contact, so mean^2 / var is small and the bias coupling absent, while their scale changes from the
    touch to the squeeze and the carry)."""
    from manipulation.tasks.functional_grasping.core.mdp.hand_object_geometry import (
        HAND_JOINT_READING_KEY, HandJointReadingObservation)
    from manipulation.tasks.functional_grasping.core.mdp.object_shape import OBJECT_SHAPE_COLUMNS, OBJECT_SHAPE_KEY
    from manipulation.tasks.functional_grasping.core.mdp.observations import (
        FEEDFORWARD_COMMAND_DIM, FEEDFORWARD_COMMAND_KEY, GOAL_PROGRESS_DIM, GOAL_PROGRESS_KEY)
    from manipulation.tasks.functional_grasping.core.scene.physics_context import (
        PHYSICS_CONTEXT_DIM, PHYSICS_CONTEXT_KEY)
    from manipulation.tasks.functional_grasping.core.sensing.sensor_model import SENSOR_CONTEXT_DIM, SENSOR_CONTEXT_KEY

    from .observations import (
        GRASP_CRITIC_CONTEXT_KEY, LIFT_COMMAND_KEY, LIFT_CONTEXT_KEY, AdjustOnTableCriticContextObservation,
        LiftCommand, LiftContext)

    def column(columns, name):
        index = columns.index(name)
        return [index, index + 1]

    shared = {FEEDFORWARD_COMMAND_KEY: [[0, FEEDFORWARD_COMMAND_DIM]],
              OBJECT_SHAPE_KEY: [[0, len(OBJECT_SHAPE_COLUMNS)]]}
    actor = {LIFT_COMMAND_KEY: [[0, LiftCommand.feature_dim]], **shared}
    critic = {GOAL_PROGRESS_KEY: [[0, GOAL_PROGRESS_DIM]],
              TRUE_STATE_GROUPS[LIFT_COMMAND_KEY]: [[0, LiftCommand.feature_dim]],
              LIFT_COMMAND_KEY: [list(r) for r in LiftCommand.MEASURED_COLUMNS], **shared,
              GRASP_CRITIC_CONTEXT_KEY: [column(AdjustOnTableCriticContextObservation.COLUMNS,
                                                "remaining_time_fraction")],
              LIFT_CONTEXT_KEY: [column(LiftContext.COLUMNS, "episode_rise_over_full"),
                                 column(LiftContext.COLUMNS, "object_remaining_over_full")],
              HAND_JOINT_READING_KEY: [[0, HandJointReadingObservation.feature_dim]],
              SENSOR_CONTEXT_KEY: [[0, SENSOR_CONTEXT_DIM]], PHYSICS_CONTEXT_KEY: [[0, PHYSICS_CONTEXT_DIM]]}
    return actor, critic


@configclass
class AdjustOnTableRunnerCfg(RunnerCfg):
    """The main recipe's AdjustOnTable (group HR, 11-09): SAPG blocks (core/rl/sapg.RECIPE), the recurrent actor and
    critic (the critic's contact memory enters its value head after the LSTM), the D2 actor, 16-step rollouts (one
    TBPTT window), 2 PPO epochs, trained from scratch. Every environment is a PPO training lane (the target sampler
    pools every SAPG block's stochastic hover-start episodes, the balanced tail is per block)."""
    experiment_name = "adjustontable"
    max_iterations = 2300
    num_steps_per_env = 16
    obs_groups = {
        # lift_command (observations.LiftCommand): the object's remaining height to the target T over 0.30 m, clamped to
        # [-1, 2] - T = the robot base's z + H, H ~ U(0.25, 0.35) m drawn at every native start and fixed for the episode
        # (the actor reads its measured object height; running-normalized with the other inputs live from the episode
        # start: normalized_columns).
        # object_shape: the frozen object shape (actor and critic); hand_object_geometry: the actor's per-step
        # keypoint-to-surface geometry of the measured state (core/mdp/hand_object_geometry.py); the critic reads its
        # simulated-state copy hand_object_geometry_true through its own attention readout (__post_init__).
        "actor": ["policy", "lift_command", "object_shape", "hand_object_geometry"],
        "critic": [
            "policy",
            # The reference progress of the simulated state (critic only since 12-08; normalized_columns).
            "goal_progress",
            "lift_command",
            "grasp_critic_context",
            "contact_stage_context",
            # The ladder (the row thermometer, hold progress, start block and the auxiliary ledgers; raw).
            "ladder_context",
            "contact_memory_context",
            # Arm B's claw-back balance S / 100 (raw, post-LSTM; 0 in the other arms; rewards.FallClawback).
            "fall_clawback_context",
            # The best-so-far ledger's per-quantity regress behind the best (raw; best_progress.py).
            "best_progress_gap",
            "lift_context",
            # The progress against the final band (palm and worst pad).
            "final_band_pose_progress",
            "final_band_hand_progress",
            "object_shape",
        ],
    }
    continuation_pool: dict = asdict(ContinuationPoolConfig())
    # enabled False (12-09 ablation; the default since the Newton line, user 12-19): no conditional advantage scale
    # (advantage_scale.py).
    advantage_scale: dict = {"enabled": False, **asdict(AdvantageScaleConfig())}  # noqa: RUF012 - configclass copies it
    # The big-net recipe (the PhysX runs' launch overrides from 12-17; the Newton training's default, user
    # 12-19): the actor's LSTM matrices shrink with kappa 0.04, its exploration std steps at its adaptive rate.
    actor_lstm_square_decay = 0.04
    std_rate_follows_actor = True

    def __post_init__(self) -> None:
        configure_true_state_critic(self)
        # User 11-20: the critic also reads the actor's sensing-dependent inputs as the actor reads them - the policy
        # group without its target condition and the executed arm velocity (those two enter once, through policy_true;
        # measured_policy_columns; running-normalized like policy_true, its own statistics)
        # and the lift command as the actor reads it, from its measured object height (normalized_columns:
        # running-normalized like the actor's lift_command and the critic's lift_command_true, the rules' target). The
        # D2 split state is not added: it is computed from the measured hand joints (in the measured proprioception),
        # the held commands (the proprioception's target error, feedforward_command) and constants. The actor's
        # hand-object tokens are a function of the measured hand joints, the measured object pose in the palm frame
        # (policy) and the object (object_shape); the hand joints enter the policy group clamped to their range, so the
        # critic also reads the unclamped reading the tokens' forward kinematics reads (hand_joint_reading, rad, the
        # whole group).
        from manipulation.tasks.functional_grasping.core.mdp.hand_object_geometry import (
            HAND_JOINT_READING_KEY,
            HAND_OBJECT_GEOMETRY_TRUE_KEY,
            HandJointReadingObservation,
        )

        from .observations import LiftCommand

        configure_measured_critic(self, {"policy": measured_policy_columns(),
                                         "lift_command": LiftCommand.MEASURED_COLUMNS,
                                         HAND_JOINT_READING_KEY: [[0, HandJointReadingObservation.feature_dim]]},
                                  normalized=("policy",))
        # Every input live from the episode's first step passes the running normalizer (normalized_columns).
        self.actor.normalized_columns, self.critic.normalized_columns = normalized_columns()
        # User 11-20/21 ("全部都加上这个仿真几何"): the critic also reads the hand-object token snapshot of the simulated
        # state (hand_object_geometry_true: the actor's snapshot from the articulation's joints and palm link and the
        # object's root pose) through its own attention readout (core/rl/model/hand_object_attention.py; separate
        # weights, the critic's optimizer group); its 126 outputs are the critic LSTM input's last fused columns.
        self.obs_groups = {**self.obs_groups, "critic": [*self.obs_groups["critic"], HAND_OBJECT_GEOMETRY_TRUE_KEY]}
        configure_runner_cfg(self)
        configure_recurrent_runner_cfg(self, critic_bypass_groups=("contact_memory_context", "fall_clawback_context"))
        # The big-net recipe (user 12-19, see above): 1024-1024-512-512 heads on the actor and the critic, the actor's
        # rate moved once per epoch on the ranks' mean epoch KL (rl_games' rule, threshold 0.016), capped at 1e-2.
        self.actor.hidden_dims = [1024, 1024, 512, 512]
        self.critic.hidden_dims = [1024, 1024, 512, 512]
        self.algorithm.kl_schedule = "epoch_mean"
        self.algorithm.epoch_kl_threshold = 0.016
        self.algorithm.learning_rate_ceiling = 0.01
        self.algorithm.num_learning_epochs = 2
        # The bounds loss (12-11, the user: c1 1e-4 over the arm and hand net-drive mean latents beyond 1.1, c2 1e-3 on
        # each channel's discard beyond 0.1 full steps; core/rl/ppo.py _BoundsLoss).
        self.algorithm.bounds_loss_coef = 1.0e-4
        self.algorithm.bounds_loss_soft_bound = 1.1
        self.algorithm.bounds_loss_state_coef = 1.0e-3
        self.algorithm.bounds_loss_state_allowance = 0.1
        configure_d2_runner_cfg(self)
