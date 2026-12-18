from __future__ import annotations

import copy
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils.logger import Logger

from ..checkpoint import provenance, store
from ..checkpoint.schema import (
    CHECKPOINT_SCHEMA_VERSION,
    CORE_STATE_SECTIONS,
    INFOS_KEY,
    IncompatibleCheckpoint,
    json_compatible,
    read_header,
)
from ..checkpoint.shared_contract import (
    Built,
    apply_hand_feedforward_observation_groups,
    final_band_model_input_encodings,
    shared_contract,
    validate_action_configuration,
    validate_actor_distribution,
    validate_hand_feedforward_discard_term,
    validate_hand_feedforward_fight_term,
)
from .model.action_mapping import ARM_ACTION_LAYOUT, FLOATING_ACTION_LAYOUT
from .hand_command_smoothness import (
    HandCommandSmoothnessLoss,
    HandCommandSmoothnessLossConfig,
)
from .model.model import STD_CONTRACT, STD_VECTOR_KEY
from .sapg import BlockLayout, LeaderFollowerUpdate, bind_policy_blocks, check_block_objects, sapg_config
from .smoothness_lanes import SmoothnessLanes
from .sapg import validate_train_cfg as validate_sapg_train_cfg

if TYPE_CHECKING:
    from .distributed_state import DistributedPart


def check_conditional_std_load(loaded: dict, algorithm, contract: dict) -> dict:
    actor = algorithm.actor
    if not isinstance(actor, torch.nn.Module):
        return loaded
    source = loaded.get("actor_state_dict", {})
    # The saved actor's std (its block log std vectors) and its exploration contract must agree. The contract's entry is
    # STD_CONTRACT with the configured initial std next to it (core/checkpoint/shared_contract.py).
    declared = {name: value for name, value in contract["shared"]["exploration"].items()
                if name != "initial_std"} == STD_CONTRACT
    if (STD_VECTOR_KEY in source) != declared:
        raise IncompatibleCheckpoint("The checkpoint's std vectors and exploration contract disagree")
    if not getattr(actor, "conditional_std_enabled", False):
        if declared:
            raise IncompatibleCheckpoint("A checkpoint with std vectors requires an actor with std vectors")
        return loaded
    if not declared:
        raise IncompatibleCheckpoint("An actor with std vectors loads only a checkpoint with std vectors")
    live = actor.state_dict()
    if set(source) != set(live):
        raise IncompatibleCheckpoint("Actor features differ from the checkpoint's")
    for name, value in source.items():
        if not isinstance(value, torch.Tensor) or value.shape != live[name].shape:
            raise IncompatibleCheckpoint(f"Actor feature shape differs: {name}")
    return loaded


def prepare_model_load(loaded: dict, algorithm, contract: dict) -> dict:
    prepared = check_conditional_std_load(loaded, algorithm, contract)
    if not isinstance(prepared.get("actor_state_dict"), dict):
        raise IncompatibleCheckpoint("Checkpoint actor_state_dict is missing")
    return prepared


def _validate_smoothness_state(state, configured) -> None:
    if not isinstance(state, dict) or set(state) != {"config", "updates"} or not isinstance(state["config"], dict):
        raise IncompatibleCheckpoint("Invalid hand_command_smoothness state")
    try:
        saved = HandCommandSmoothnessLossConfig(**state["config"])
    except (TypeError, ValueError) as error:
        raise IncompatibleCheckpoint("Invalid hand_command_smoothness config") from error
    if asdict(saved) != asdict(configured):
        raise IncompatibleCheckpoint("Saved hand_command_smoothness differs from the configured one")
    if type(state["updates"]) is not int or state["updates"] < 0:
        raise IncompatibleCheckpoint("Saved hand_command_smoothness has no valid update count")


def _readonly_contract(value):
    """Detach the JSON contract into recursively immutable mappings and sequences."""
    if isinstance(value, dict):
        return MappingProxyType({key: _readonly_contract(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_readonly_contract(item) for item in value)
    return value



def _validate_balanced_failure_updates(task_env, train_cfg) -> None:
    """The balanced failure settlement's update_steps must be the PPO rollout length (its EMAs and ramp are per
    update)."""
    from ..mdp.balanced_failure import TERM_NAME

    rewards = getattr(task_env.cfg, "rewards", None)
    term = getattr(rewards, TERM_NAME, None) if rewards is not None else None
    if term is None:
        return
    steps = int(term.params["update_steps"])
    if steps != int(train_cfg["num_steps_per_env"]):
        raise ValueError(f"balanced_failure_tail.update_steps ({steps}) must equal num_steps_per_env "
                         f"({train_cfg['num_steps_per_env']}).")

class StageRunner(OnPolicyRunner):
    STAGE_ID: ClassVar[str]
    TASK_LOGGER: ClassVar[bool] = True
    SEARCH_READOUTS: ClassVar[bool] = False
    RESUME_AMENDMENTS: ClassVar[Mapping[str, Callable]] = {}
    STATE_SECTIONS: ClassVar[Sequence[str]] = ()
    # The run's SAPG configuration (train_cfg["sapg"]), None for a single policy.
    _sapg = None
    # Whether current_learning_iteration came from a loaded checkpoint: its "iter", the last iteration it completed.
    _loaded_iteration_completed = False
    # The model file being loaded: its "iter" while load() runs, and the sha256 of the bytes load() read.
    _loading_iteration = None
    _loaded_sha256 = None

    def __init__(self, env, train_cfg: dict, log_dir: str | None=None, device: str="cpu", *, log_dir_override: str | None=None,
                 amendments: Mapping[str, str] | None=None) -> None:
        self._loading_contract: Mapping[str, Any] | None = None
        self._continue_log = log_dir_override is not None
        if log_dir_override is not None:
            log_dir = log_dir_override
            env.unwrapped.cfg.log_dir = log_dir
        self._amendments = self._parse_amendments(amendments)
        self._amendment_details: dict = {}
        validate_action_configuration(train_cfg, env)
        self._task_env = env.unwrapped
        apply_hand_feedforward_observation_groups(train_cfg, self._task_env.cfg.actions.task_state)
        from .model.hand_object_attention import apply_hand_object_attention, attach_hand_object_tokens

        apply_hand_object_attention(train_cfg)
        self.validate_train_cfg(train_cfg)
        validate_hand_feedforward_discard_term(self._task_env)
        validate_hand_feedforward_fight_term(self._task_env)
        _validate_balanced_failure_updates(self._task_env, train_cfg)
        self._sapg = sapg_config(train_cfg)
        if self._sapg is not None:
            validate_sapg_train_cfg(train_cfg, self._task_env, self._sapg)
        self._target_ids = tuple(self._task_env.cfg.events.reset_scene.params["selected_target_ids"])
        self._reset_sampler = self._task_env.event_manager.get_term_cfg("reset_scene").func
        from ..mdp.reset import ResetScene

        if not isinstance(self._reset_sampler, ResetScene):
            raise TypeError("Expected the functional grasping reset term")
        self.before_algorithm(train_cfg)
        self._initial_reset_state = copy.deepcopy(self._reset_sampler.state_dict())
        self._initial_stage_state = copy.deepcopy(self.stage_state())
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        from .ppo import FunctionalGraspingPPO, RolloutNanCheck

        if self.cfg.get("check_for_nan", True) and isinstance(self.alg, FunctionalGraspingPPO):
            # rsl_rl's check_nan synchronizes once per environment output every step; the algorithm checks the same
            # outputs with one synchronization per rollout (ppo.RolloutNanCheck).
            self.cfg["check_for_nan"] = False
            self.alg.rollout_nan_check = RolloutNanCheck()
        attach_hand_object_tokens(self.alg, self._task_env)
        if isinstance(self.alg, FunctionalGraspingPPO):
            self.alg.configure_lstm_weight_decay(actor=self.cfg.get("actor_lstm_weight_decay", 0.0),
                                                 critic=self.cfg.get("critic_lstm_weight_decay", 0.0))
            self.alg.configure_lstm_norm_cap(self.cfg.get("actor_lstm_norm_cap", 0.0))
            self.alg.configure_lstm_rate_ratio(self.cfg.get("actor_lstm_rate_ratio", 1.0))
            self.alg.configure_lstm_square_decay(self.cfg.get("actor_lstm_square_decay", 0.0))
            self.alg.configure_std_rate_follows_actor(self.cfg.get("std_rate_follows_actor", False))
        # exp/pair-20261209 (core/rl/init_donor.py): the optional donor parameters (then every RNG reseeded), and the
        # record of the parameters this run starts from, before anything else draws from the RNG.
        from .init_donor import INIT_PARAMETERS_FILE, load_init_donor, snapshot

        self._initialization = ({"init_donor": None} if not self.cfg.get("init_donor")
                                else load_init_donor(self, self.cfg["init_donor"]))
        if log_dir is not None and (not self.is_distributed or self.gpu_global_rank == 0):
            os.makedirs(log_dir, exist_ok=True)
            torch.save(snapshot(self), os.path.join(log_dir, INIT_PARAMETERS_FILE))
        validate_actor_distribution(self.alg.actor)
        actor = self.alg.actor
        self.alg.exploration_scale_group = actor.exploration_scale_group if actor.exploration_scale_role == "actor" else None
        self._distributed_state = None
        self.alg.search_readouts = self.SEARCH_READOUTS
        self.alg.update_timing = not self.alg.search_readouts
        if self.is_distributed:
            from .distributed_logger import DistributedLogger
            shared_log_dir = [log_dir]
            torch.distributed.broadcast_object_list(shared_log_dir, src=0)
            self._task_env.cfg.log_dir = shared_log_dir[0]
            self.logger = DistributedLogger(
                log_dir=shared_log_dir[0], cfg=self.cfg, env_cfg=self.env.cfg, num_envs=self.env.num_envs,
                is_distributed=True, gpu_world_size=self.gpu_world_size, gpu_global_rank=self.gpu_global_rank,
                device=self.device,
            )
            self._distributed_state = self.distributed_task_state()
            # The replicated task state rebases from rank 0 here; a rank-local one only reserves its control words and
            # meets the other ranks at the setup agreement below, once everything rank-local is built.
            self._distributed_state.initialize()
            self.alg.before_update_callback = self._distributed_state.synchronize
        elif self.TASK_LOGGER:
            from .task_logger import TaskLogger

            if isinstance(self.logger, Logger):
                task_logger = TaskLogger.__new__(TaskLogger)
                task_logger.__dict__.update(self.logger.__dict__)
                self.logger = task_logger
        lanes = self._build_and_agree(train_cfg)
        self._provenance = [provenance.started(0)]
        if not self.is_distributed or self.gpu_global_rank == 0:
            world_size = self.gpu_world_size if self.is_distributed else 1
            num_envs = env.num_envs
            rollout_steps = train_cfg.get("num_steps_per_env", 32)
            print(f"[INFO] Training scale: {world_size} GPU process(es), "
                  f"{num_envs} environments per process, {num_envs * world_size} total environments, "
                  f"{lanes.first * world_size * rollout_steps} training samples per PPO iteration.")
            print(f"[INFO] PPO {self.alg.learning_rate_summary()}.")
            print(f"[SMOOTHNESS LANES] {lanes.count} of {num_envs} environments per GPU (requested {lanes.requested}, "
                  f"at most one eighth of the environments) act with the policy mean for the hand mean high-pass only "
                  f"(split equally over the SAPG blocks, each with its block's identity); "
                  f"{lanes.first} PPO training lanes per GPU.")
            self.print_lanes()

    def _build_and_agree(self, train_cfg: dict):
        """_build_runtime, then (several ranks) the setup agreement: a rank-local stage's one fixed all_gather of every
        rank's plan with this rank's setup failure folded in, so no rank goes on or raises alone (the replicated task
        state raises this rank's failure). Returns the smoothness lanes."""
        setup_failure, lanes = None, None
        try:
            lanes = self._build_runtime(train_cfg)
        except Exception as error:
            if self._distributed_state is None:
                raise
            setup_failure = error
        if self._distributed_state is not None:
            self._distributed_state.agree_setup(setup_failure)
        return lanes

    def _build_runtime(self, train_cfg: dict):
        """Everything after the logger a rank builds on its own - the ladder boundary of one process, the stage's
        logger configuration, the smoothness lanes, SAPG's blocks, the hand mean high-pass, the stage's own parts
        (after_smoothness), the split teacher, the contract. A rank-local stage builds them with no collective, so a
        failure here meets the other ranks at the setup agreement (StageRunner.__init__). Returns the smoothness
        lanes."""
        from ..mdp.reset import LadderTargetSampling

        if not self.is_distributed and isinstance(self._reset_sampler, LadderTargetSampling):
            # The ladder sampler's update boundary on one rank (DistributedTaskState.synchronize on N ranks): the
            # endings queued at the resets are applied and the new probabilities published before each PPO update.
            self.alg.before_update_callback = self._reset_sampler.synchronize_target_outcomes
        self.configure_logger()
        self._configure_target_logging()
        # The rank's smoothness lanes (the last environments): noise-free, acting with the policy mean (under SAPG split
        # equally over the blocks, each with its block's id: sapg.BlockLayout), the hand mean high-pass's only data and
        # nothing else's; every other environment is a PPO training lane.
        lanes = SmoothnessLanes(self._task_env, self.alg,
                                HandCommandSmoothnessLossConfig(**train_cfg["hand_command_smoothness"]).lanes)
        self._smoothness_lanes = lanes
        if self._sapg is not None:
            layout = BlockLayout(self._task_env.num_envs, self._sapg, self.device, training=lanes.first)
            check_block_objects(layout, self._task_env)
            bind_policy_blocks(self._task_env, layout.env_block)
            self.alg.sapg = LeaderFollowerUpdate(self.alg, layout, distributed=self.is_distributed)
            # The reset term's sampler evidence and the stages' promotion evidence read the leader's training lanes.
            self._task_env.sapg = self.alg.sapg
        # The environments' clone placed every object on a training lane its configuration declared (core/env.py:
        # env.smoothness_lanes, bound from this agent configuration by train.py): the same lanes. Checked from the
        # configuration on every rank (a rank of one object slot has no clone), so all ranks agree.
        from ..scene.clone_strategy import scene_training_lanes

        reserved = scene_training_lanes(self._task_env.cfg)
        if reserved != (0, lanes.first):
            raise ValueError(f"The scene reserved the training lanes {reserved} (env.smoothness_lanes "
                             f"{self._task_env.cfg.smoothness_lanes}), the runner trains (0, {lanes.first}): build the "
                             f"environment through train.py (clone_strategy.bind_smoothness_lanes) or set "
                             f"env.smoothness_lanes to agent.hand_command_smoothness.lanes.")
        # The episode reward and length history the console reports: the training lanes' episodes.
        self.logger.training_lanes = lanes.first
        # The scored requests pass the action terms' command filter (core/control/command_filter.py) with the
        # environment's weight.
        self.alg.hand_command_smoothness = HandCommandSmoothnessLoss(
            self.alg.actor, lanes.lane_ids, train_cfg["hand_command_smoothness"],
            command_ema_weight=self._task_env.cfg.command_ema_weight,
            hand_smoothness_basis=train_cfg.get("hand_smoothness_basis", "actuator_channels"),
            rank=self.gpu_global_rank if self.is_distributed else 0,
            world_size=self.gpu_world_size if self.is_distributed else 1,
            lanes=lanes, action_dim=(ARM_ACTION_LAYOUT if hasattr(self._task_env.cfg.actions, "arm")
                                     else FLOATING_ACTION_LAYOUT).action_dim,
            lane_blocks=None if self._sapg is None else self.alg.sapg.layout.env_block[lanes.lane_ids],
            blocks=1 if self._sapg is None else self._sapg.blocks,
        )
        self.after_smoothness(train_cfg)
        if getattr(self.alg.actor, "split_head", None) is not None:
            # D2: the split routes the net drive through the command filter with the environment's weight.
            if self.alg.actor.split_config.command_ema_weight != self._task_env.cfg.command_ema_weight:
                raise ValueError("agent.actor.split_head.command_ema_weight must equal env.command_ema_weight")
            if self.alg.actor.force_head is not None:
                # The force heads turn pad forces into increments with the URDF's rated torques over the split state's
                # bound: they must be the hand's own feed-forward bound.
                bound = self._task_env.action_manager.get_term("hand").feedforward_bound[0]
                if not torch.allclose(bound, self.alg.actor.pad_jacobian.rated.to(bound), rtol=1.0e-4, atol=0.0):
                    raise ValueError("The URDF's rated torques differ from the hand's feed-forward bound.")
            # D2: the split head's ownership teacher (its own optimizer; core/rl/split_teacher.py).
            from .split_teacher import SplitTeacher

            self.alg.split_teacher = SplitTeacher(self.alg.actor, distributed=self.is_distributed,
                                                  world_size=self.gpu_world_size if self.is_distributed else 1)
        # The bounds loss's state term reads the environment's command chain (core/control/command_chain.py).
        self.alg.bind_bounds_loss(self._task_env)
        self._contract, self._contract_sources = self.build_contract()
        return lanes

    def _configure_target_logging(self) -> None:
        """The writer's targets are the run's whole selection (cfg.global_target_ids: a rank-local stage's rank 0
        writes every rank's targets - the per-target files above the TensorBoard limit hold them all); the episode
        accumulator counts this rank's own (the reset's selected targets)."""
        self.logger.target_ids = tuple(self._task_env.cfg.global_target_ids)
        from .task_logger import TaskLogger
        if isinstance(self.logger, TaskLogger):
            self._configure_episode_metrics()

    def _parse_amendments(self, amendments: Mapping[str, str] | None) -> dict[str, Any]:
        values = {} if amendments is None else dict(amendments)
        unknown = set(values) - set(self.RESUME_AMENDMENTS)
        if unknown:
            raise ValueError(f"Unsupported amendments {sorted(unknown)}; accepted: {sorted(self.RESUME_AMENDMENTS)}")
        return {name: self.RESUME_AMENDMENTS[name](value) for name, value in values.items()}

    def resume_contract_skip(self) -> tuple[str, ...]:
        """Contract paths this resume's amendments let the checkpoint's contract differ in (none by default); the
        stage's load_state records their saved and live values in the amendment's provenance."""
        return ()

    def validate_train_cfg(self, train_cfg: dict) -> None:
        pass

    def before_algorithm(self, train_cfg: dict) -> None:
        pass

    def stage_state(self) -> dict | None:
        return None

    def configure_logger(self) -> None:
        pass

    def _configure_episode_metrics(self) -> None:
        from .episode_metrics import TargetEpisodeMetrics
        from ..task_state.tracker import get_task_state

        accumulator = TargetEpisodeMetrics(self._target_ids, self.device)
        get_task_state(self._task_env).episode_metric_accumulator = accumulator
        self.logger.target_metric_accumulator = accumulator
        self._reset_sampler.defer_sampling_metrics = True
        self.logger.sampling_metrics_provider = self._reset_sampler.sampling_metric_totals

    def after_smoothness(self, train_cfg: dict) -> None:
        pass

    def distributed_parts(self) -> tuple[DistributedPart, ...]:
        return ()

    def distributed_task_state(self):
        """Several ranks: the task state synchronized at every PPO boundary - the replicated DistributedTaskState over
        the stage's parts (a rank-local stage returns its own, AdjustOnTable's rank_local.LocalLadderTaskState)."""
        from .distributed_state import DistributedTaskState

        return DistributedTaskState(self._reset_sampler, self.distributed_parts(), device=self.device)

    # A failure a rank recorded instead of raising alone (a log or a checkpoint write of a rank-local stage): raised on
    # every rank together at the next fail-together reduction (take_pending_failure), or after learn.
    _pending_failure: BaseException | None = None

    def record_failure(self, error: BaseException) -> None:
        if self._pending_failure is None:
            self._pending_failure = error

    def take_pending_failure(self) -> BaseException | None:
        error, self._pending_failure = self._pending_failure, None
        return error

    def print_lanes(self) -> None:
        pass

    def build_contract(self) -> tuple[dict, dict[str, str]]:
        from ..targets.object_sharding import sharding_contract
        training = self.training_contract()
        sharding = sharding_contract(self._task_env.cfg, type(self._reset_sampler).TARGET_DRAW)
        if sharding is not None:
            training = Built({**training.value, "object_sharding": sharding},
                             {**training.sources, "object_sharding": "env.shard_objects_across_ranks"})
        from ..scene.clone_strategy import cloning_contract
        cloning = cloning_contract(self._task_env.cfg)
        if cloning is not None:
            training = Built({**training.value, "object_cloning": cloning},
                             {**training.sources, "object_cloning": "core.scene.clone_strategy"})
        if self._sapg is not None:
            training = Built({**training.value, "sapg": self.alg.sapg.contract()},
                             {**training.sources, "sapg": "agent.sapg"})
        if getattr(self.alg, "split_teacher", None) is not None:
            split = {"actor": self.alg.actor.split_contract(), "teacher": self.alg.split_teacher.contract()}
            training = Built({**training.value, "split_head": split},
                             {**training.sources, "split_head": "agent.actor.split_head; agent.actor.distribution_cfg"})
        if self.alg.actor.is_recurrent:
            # A recurrent run's PPO shape (the LSTM line records it: rollout, epochs and the learning-rate ceiling).
            recurrent = {"num_steps_per_env": int(self.cfg["num_steps_per_env"]),
                         "num_learning_epochs": int(self.alg.num_learning_epochs),
                         "num_mini_batches": int(self.alg.num_mini_batches),
                         "learning_rate_ceiling": self.alg.learning_rate_ceiling,
                         "lstm_weight_decay": self.alg.lstm_weight_decay_contract(),
                         "kl_schedule": self.alg.kl_schedule_contract(),
                         "bounds_loss": self.alg.bounds_loss_contract(),
                         "optimizer_groups": list(self.alg.OPTIMIZER_GROUPS),
                         "storage": "truncated_16_step_windows_saved_start_memory"}
            if self.alg.lstm_norm_cap_contract() is not None:
                recurrent["lstm_norm_cap"] = self.alg.lstm_norm_cap_contract()
            if self.alg.lstm_square_decay_contract() is not None:
                recurrent["lstm_square_decay"] = self.alg.lstm_square_decay_contract()
            training = Built({**training.value, "recurrent_ppo": recurrent},
                             {**training.sources,
                              "recurrent_ppo": "agent.num_steps_per_env; agent.algorithm; "
                                                "agent.actor_lstm_weight_decay; agent.critic_lstm_weight_decay; "
                                                "agent.actor_lstm_norm_cap; agent.actor_lstm_rate_ratio; "
                                                "agent.actor_lstm_square_decay"})
        # The critic's value normalization (FunctionalGraspingPPO, every stage; core/rl/value_normalization.py).
        training = Built({**training.value, "value_normalization": self.alg.value_normalization.contract()},
                         {**training.sources, "value_normalization": "agent.algorithm.class_name"})
        # exp/pair-20261209: the parameters a fresh run started from (a donor's, or its own draw).
        training = Built({**training.value, "initialization": self._initialization},
                         {**training.sources, "initialization": "agent.init_donor"})
        parts = {"shared": shared_contract(self), "stage": type(self).build_stage_contract(self),
                 "training": training}
        contract = {name: part.value for name, part in parts.items()}
        sources = {f"{name}.{key}": value for name, part in parts.items() for key, value in part.sources.items()}
        if not json_compatible(contract):
            raise IncompatibleCheckpoint("Contract contains a non-JSON value")
        return copy.deepcopy(contract), sources

    @classmethod
    def build_stage_contract(cls, runner) -> Built:
        raise NotImplementedError

    @classmethod
    def build_model_input_contract(cls, runner) -> Built:
        built = final_band_model_input_encodings(runner)
        return Built({"encodings": built.value}, {f"encodings.{key}": value for key, value in built.sources.items()})

    def training_contract(self) -> Built:
        raise NotImplementedError

    @property
    def task_env(self):
        return self._task_env

    def state_dict(self) -> dict:
        state = {"target_sampler": self._reset_sampler.state_dict(),
                 "hand_command_smoothness": self.alg.hand_command_smoothness.state_dict()}
        if self._sapg is not None:
            state["sapg"] = self.alg.sapg.state_dict()
        if getattr(self.alg, "split_teacher", None) is not None:
            state["split_teacher"] = self.alg.split_teacher.state_dict()
        return state

    def _state_sections(self) -> set[str]:
        return (set(CORE_STATE_SECTIONS) | set(self.STATE_SECTIONS) | ({"sapg"} if self._sapg is not None else set())
                | ({"split_teacher"} if getattr(self.alg, "split_teacher", None) is not None else set()))

    def validate_state(self, state: dict, amendments: Mapping[str, Any]) -> None:
        expected = self._state_sections()
        if not isinstance(state, dict) or set(state) != expected:
            raise IncompatibleCheckpoint(f"Checkpoint state sections differ: expected {sorted(expected)}, got {sorted(state) if isinstance(state, dict) else type(state).__name__}")
        self._reset_sampler.validate_state_dict(state["target_sampler"])
        _validate_smoothness_state(state["hand_command_smoothness"], self.alg.hand_command_smoothness.cfg)

    def load_state(self, state: dict, amendments: Mapping[str, Any]) -> None:
        self._reset_sampler.load_state_dict(state["target_sampler"])

    def fresh_state(self) -> dict:
        self._reset_sampler.validate_state_dict(self._initial_reset_state)
        return {"target_sampler": copy.deepcopy(self._initial_reset_state)}

    def validate_before_save(self) -> None:
        pass

    def _checkpoint_information(self, infos: dict | None = None) -> dict:
        """Capture the same validated live metadata used by native saves. The contract is the one built once at setup
        (_build_runtime); a save does not rebuild it: its file, table and TargetSet digests cost seconds per save at
        5030 targets and grow with the targets, and the setup contract is what a resume checks against the disk."""
        self.validate_before_save()
        state = self.state_dict()
        information = copy.deepcopy(infos) if infos is not None else {}
        information[INFOS_KEY] = {"schema_version": CHECKPOINT_SCHEMA_VERSION, "stage": self.STAGE_ID,
                                 "contract": copy.deepcopy(self._contract), "state": state,
                                 "provenance": copy.deepcopy(self._provenance)}
        return information

    def save(self, path: str, infos: dict | None = None) -> None:
        if self.is_distributed and self.gpu_global_rank != 0:
            return
        self._write_model(path, infos)
        self.logger.save_model(path, self.current_learning_iteration)

    def _write_model(self, path: str, infos: dict | None = None) -> None:
        """OnPolicyRunner.save's model file with this runner's checkpoint information, written atomically in page-sized
        pieces (store.write); the logger's hand-off is save()'s."""
        information = self._checkpoint_information(infos)
        saved_dict = self.alg.save()
        saved_dict["iter"] = self.current_learning_iteration
        saved_dict["infos"] = information
        store.write(saved_dict, path)

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None) -> dict:
        self._loading_contract = None
        self._amendment_details = {}
        try:
            # Hashed and read through one open descriptor: the digest is of the bytes loaded, even if the path is
            # replaced meanwhile (the resume's agreement compares it across ranks).
            loaded, digest = store.load_hashed(path, map_location or "cpu")
            header = read_header(loaded)
            self._loaded_sha256 = digest
            self._loading_iteration = loaded.get("iter")
            self._loading_contract = _readonly_contract(header.contract)
            store.require_stage(header, self.STAGE_ID)
            # A resumed run takes the checkpoint's parameters: how its fresh run started is not a resume condition.
            store.require_equal(header.contract, self._contract, self._contract_sources, what="contract",
                                skip=self.resume_contract_skip() + ("training.initialization",))
            self.validate_state(header.state, self._amendments)
            prepared = prepare_model_load(loaded, self.alg, header.contract)
            if self.alg.load(prepared, load_cfg, strict):
                self.current_learning_iteration = loaded["iter"]
                self._loaded_iteration_completed = True
            self.alg.hand_command_smoothness.load_state_dict(header.state["hand_command_smoothness"])
            if self._sapg is not None:
                self.alg.sapg.load_state_dict(header.state["sapg"])
            if getattr(self.alg, "split_teacher", None) is not None:
                self.alg.split_teacher.load_state_dict(header.state["split_teacher"])
            self._amendment_details = {}
            self.load_state(header.state, self._amendments)
            self._provenance = copy.deepcopy(header.provenance) + [provenance.resumed(path, digest, header.stage, loaded["iter"])]
            if self._amendments:
                if (set(self._amendment_details) != set(self._amendments) or not json_compatible(self._amendment_details)
                        or any(not isinstance(detail, dict) or set(detail) != {"from", "to"}
                               for detail in self._amendment_details.values())):
                    raise RuntimeError("Applied amendments must provide JSON provenance details")
                self._provenance.append(provenance.amended(path, digest, loaded["iter"], self._amendment_details))
            if self._distributed_state is not None:
                self._distributed_state.rebase()
            print(f"[INFO] {header.stage} -> {self.STAGE_ID}: restored checkpoint curricula.")
            return loaded["infos"]
        except BaseException:
            self._amendment_details = {}
            raise
        finally:
            self._loading_contract = None
            self._loading_iteration = None

    @classmethod
    def prepare_playback_state(cls, playback, state: dict, course_level: float | None) -> Any:
        return None

    @classmethod
    def apply_playback_state(cls, playback, prepared: Any) -> None:
        pass

    def save_point(self, iteration: int) -> None:
        """The work a checkpoint needs from every rank (AdjustOnTable: every rank writes its own shard, rank 0 publishes
        the model file and every rank learns the outcome). Called on every rank, with the same ``iteration``, at each of
        OnPolicyRunner's save points (its save_interval and its last iteration) of a run that saves (a log directory)
        before rank 0 alone calls save() of the model file."""

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if self._loaded_iteration_completed:
            # A checkpoint's "iter" is the last iteration it completed, and OnPolicyRunner.learn starts at
            # current_learning_iteration: it would run that iteration's label again (and at a save interval save over the
            # checkpoint it resumed from after one update). The run goes on with the next iteration.
            self.current_learning_iteration += 1
            self._loaded_iteration_completed = False
        if self._continue_log:
            # The writer's TensorBoard file drops the steps the resumed checkpoint's run logged after it.
            self.logger.purge_step = self.current_learning_iteration
        try:
            if not self.is_distributed:
                return super().learn(num_learning_iterations, init_at_random_ep_len)
            # Every rank runs the same iterations (so the same save points and the same last one).
            self._distributed_state.agree_learn(int(self.current_learning_iteration),
                                                int(self.current_learning_iteration) + int(num_learning_iterations))
            log = self.logger.log

            def log_then_save_point(*args, **kwargs):
                log(*args, **kwargs)
                # OnPolicyRunner saves on rank 0 alone right after this log: every save_interval-th iteration and
                # after the last one - when the run has a log directory (rank 0's, shared with every rank at setup).
                if self.logger.log_dir is not None and (kwargs["it"] % self.cfg["save_interval"] == 0
                                                        or kwargs["it"] == kwargs["total_it"] - 1):
                    self.save_point(kwargs["it"])
            self.logger.log = log_then_save_point
            try:
                super().learn(num_learning_iterations, init_at_random_ep_len)
            finally:
                self.logger.log = log
            # A failure recorded after the last fail-together point (the last log or save) raises here - on every rank
            # together for a rank-local stage (one reduction).
            self._distributed_state.agree_end(self.take_pending_failure())
        finally:
            # Every queued report is written before learn returns or its exception propagates (TaskLogger's writer
            # process; idempotent after OnPolicyRunner's own stop at the end).
            self.logger.stop_logging_writer()

    def _configure_multi_gpu(self) -> None:
        if int(os.getenv("WORLD_SIZE", "1")) <= 1 or self.device != "cuda:0" or torch.cuda.device_count() != 1:
            return super()._configure_multi_gpu()
        local_rank = os.environ["LOCAL_RANK"]
        os.environ["LOCAL_RANK"] = "0"
        try:
            super()._configure_multi_gpu()
        finally:
            os.environ["LOCAL_RANK"] = local_rank
        self.gpu_local_rank = self.cfg["multi_gpu"]["local_rank"] = int(local_rank)


__all__ = ["StageRunner", "check_conditional_std_load", "prepare_model_load"]
