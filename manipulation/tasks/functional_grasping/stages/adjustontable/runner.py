"""AdjustOnTable runner: the continuation pool, the conditional advantage scale and the ladder's logs (no curriculum
state: every episode climbs the in-episode ladder of its arm's layout, ladder.py; until 11-25 a per-target course with
its snapshot, amendments and synchronization)."""

from __future__ import annotations
import copy
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
import torch
from manipulation.tasks.functional_grasping.core.checkpoint import store
from manipulation.tasks.functional_grasping.core.rl.runner import StageRunner
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from . import contract
from .continuation_pool.runtime import ContinuationPool
from .continuation_pool.state_codec import ERROR_COLUMNS
from .best_progress import ResetSlackLog, best_progress_of
from .ladder import LadderEpisodeLog
from .lift import LiftEventLog
from .advantage_scale import AdvantageScale, advantage_scale_config


def _say(message):
    """A report that never raises (after a fail-together agreement no rank may raise alone, even on a broken stdout)."""
    try:
        print(message)
    except Exception:
        pass


def _file_identity(path):
    """(inode, mtime) of the file at ``path``, None without one: whether a write made a new file visible there."""
    import os

    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_ino, stat.st_mtime_ns


HAND_BUDGET_PATH = "training.hand_command_smoothness.hand_budget_input"


def _net_drive_budget(value: str) -> str:
    if value != "d2_net_drive":
        raise ValueError("hand_smoothness accepts only 'd2_net_drive'")
    return value


LSTM_DECAY_PATH = "training.recurrent_ppo.lstm_weight_decay"
LSTM_CAP_PATH = "training.recurrent_ppo.lstm_norm_cap"


def _cap_replaces_decay(value: str) -> str:
    if value != "replaces_weight_decay":
        raise ValueError("lstm_norm_cap accepts only 'replaces_weight_decay'")
    return value


def _contract_value(contract, path: str):
    """The JSON value at ``path`` of a (read-only) contract; None where it is absent."""
    for key in path.split("."):
        if not isinstance(contract, Mapping) or key not in contract:
            return None
        contract = contract[key]
    return json.loads(json.dumps(contract, default=dict))


def _require_cap_replaces_decay(saved, live) -> None:
    """The lstm_norm_cap amendment's condition: the checkpoint decayed the actor's LSTM matrices and had no cap; the
    run caps them, without that decay, and keeps the critic's."""
    decayed, current = (_contract_value(contract, LSTM_DECAY_PATH) or {} for contract in (saved, live))
    if (not decayed.get("actor") or _contract_value(saved, LSTM_CAP_PATH) is not None or current.get("actor")
            or current.get("critic") != decayed.get("critic") or _contract_value(live, LSTM_CAP_PATH) is None):
        raise ValueError("The lstm_norm_cap amendment requires a checkpoint with the actor's LSTM weight decay "
                         "and no cap, and a configured cap without that decay")


KL_SCHEDULE_PATH = "training.recurrent_ppo.kl_schedule"


def _kl_threshold_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("kl_threshold accepts only 'changed'")
    return value


def _require_kl_threshold_alone(saved, live) -> None:
    """The kl_threshold amendment's condition: two epoch-mean schedules that differ in their KL threshold alone."""
    before, after = (_contract_value(contract, KL_SCHEDULE_PATH) or {} for contract in (saved, live))
    if (before.get("kind") != "epoch_mean" or before.keys() != after.keys()
            or before["kl_threshold"] == after["kl_threshold"]
            or any(before[key] != after[key] for key in before if key != "kl_threshold")):
        raise ValueError("The kl_threshold amendment requires two epoch_mean schedules that differ in kl_threshold alone")


LSTM_RATE_KEY = "actor_lstm_rate_as_a_fraction_of_the_actor_adaptive_rate"


def _lstm_rate_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("lstm_rate_ratio accepts only 'changed'")
    return value


def _require_lstm_rate_alone(saved, live) -> None:
    """The lstm_rate_ratio amendment's condition: two capped runs whose cap entries differ in the LSTM rate fraction
    alone (an entry without the fraction steps the matrices at the actor's rate)."""
    before, after = (_contract_value(contract, LSTM_CAP_PATH) for contract in (saved, live))
    if (before is None or after is None or before.get(LSTM_RATE_KEY, 1.0) == after.get(LSTM_RATE_KEY, 1.0)
            or any(before.get(key) != after.get(key) for key in before.keys() | after.keys() if key != LSTM_RATE_KEY)):
        raise ValueError("The lstm_rate_ratio amendment requires two capped runs that differ in the actor LSTM's "
                         "rate fraction alone")


BOUNDS_LOSS_PATH = "training.recurrent_ppo.bounds_loss"
# The contract entries a run's rank layout determines (the rank_layout amendment).
RANK_LAYOUT_PATHS = ("training.object_cloning", "training.object_sharding", "training.rank_local")
WORLD_SIZE_PATH = "training.rank_local.world_size"


def _bounds_loss_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("bounds_loss accepts only 'changed'")
    return value


def _rank_layout_fresh(value: str) -> str:
    if value != "fresh":
        raise ValueError("rank_layout accepts only 'fresh'")
    return value


# The command-smoothness loss's arm part (its "wrist" settings) and its contract entry (the arm_smoothness amendment).
ARM_SMOOTHNESS_PATH = "training.hand_command_smoothness.wrist"
ARM_SMOOTHNESS_FIELDS = ("wrist_weight", "wrist_tolerance", "wrist_translation_cutoff_hz", "wrist_rotation_cutoff_hz")


def _arm_smoothness_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("arm_smoothness accepts only 'changed'")
    return value


# The arm command's joint speed limits and the contract entries they determine (the arm_speed amendment): the limits
# and the bounds loss's copy of them with the windup bound built on them.
ARM_SPEED_PATH = "shared.base_actuation.command.max_joint_speed_rad_s"
ARM_SPEED_PATHS = (ARM_SPEED_PATH, "training.recurrent_ppo.bounds_loss.chain.arm.max_speed_rad_s",
                   "training.recurrent_ppo.bounds_loss.chain.arm.windup_rad")


def _arm_speed_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("arm_speed accepts only 'changed'")
    return value


LSTM_CAP_SIZE_KEYS = ("actor_multiple_of_the_nominal_initialization_norm", "actor_frobenius_radius")


def _lstm_cap_size_changed(value: str) -> str:
    if value != "changed":
        raise ValueError("lstm_cap_size accepts only 'changed'")
    return value


def _require_lstm_cap_size_alone(saved, live) -> None:
    """The lstm_cap_size amendment's condition: two capped runs whose cap entries differ in the cap's size alone (its
    multiple of the nominal initialization norm and the radii that follow from it)."""
    before, after = (_contract_value(contract, LSTM_CAP_PATH) for contract in (saved, live))
    if (before is None or after is None or before.get(LSTM_CAP_SIZE_KEYS[0]) == after.get(LSTM_CAP_SIZE_KEYS[0])
            or any(before.get(key) != after.get(key) for key in before.keys() | after.keys()
                   if key not in LSTM_CAP_SIZE_KEYS)):
        raise ValueError("The lstm_cap_size amendment requires two capped runs that differ in the cap's size alone")


class AdjustOnTableRunner(StageRunner):
    """The model file holds the run's shared sections (the weights, the smoothness and SAPG states, the advantage scale)
    and, in place of the target sampler's state, the reference to every rank's checkpoint shard (rank_local.py): each
    rank's own targets' sampler and pool sections, its generator states and the reference to its rows file of that
    save point live in its shard - one process writes the same with world size 1."""
    STAGE_ID = "adjustontable"
    TASK_LOGGER = True
    STATE_SECTIONS = ("advantage_scale",)
    # lstm_norm_cap (12-12): a run that caps the actor's LSTM matrices (agent.actor_lstm_norm_cap) continues a
    # checkpoint that decayed them - the weights, Adam's moments and the optimizer groups are the checkpoint's.
    # kl_threshold (12-13, experiment): a run continues a checkpoint with another epoch-mean KL threshold; the actor's
    # rate is the checkpoint's and the schedule moves it from there.
    # lstm_rate_ratio (12-13, experiment): a capped run continues a capped checkpoint with another fraction of the
    # actor's rate on the LSTM matrices (agent.actor_lstm_rate_ratio); Adam's moments are the checkpoint's.
    # bounds_loss (12-13, experiment): a run continues a checkpoint with other bounds-loss settings (agent.algorithm.
    # bounds_loss_*). rank_layout (12-13, experiment): a run of another rank layout (e.g. one rank) continues a
    # checkpoint's shared sections only - the weights, the optimizer, the smoothness and SAPG states - with its own
    # fresh target sampler, continuation pool and RNG streams in place of the checkpoint's rank shards.
    # arm_smoothness (12-13, experiment): a run continues a checkpoint with other arm ("wrist") settings of the command
    # smoothness loss (agent.hand_command_smoothness.wrist_*), e.g. without the arm part; its update count is kept.
    # arm_speed (12-13, experiment): a run continues a checkpoint under other joint speed limits of the arm command
    # (env.actions.arm.max_joint_speed_rad_s): the same request then means another joint speed.
    RESUME_AMENDMENTS = {"hand_smoothness": _net_drive_budget, "lstm_norm_cap": _cap_replaces_decay,
                         "kl_threshold": _kl_threshold_changed, "lstm_rate_ratio": _lstm_rate_changed,
                         "bounds_loss": _bounds_loss_changed, "rank_layout": _rank_layout_fresh,
                         "arm_smoothness": _arm_smoothness_changed, "arm_speed": _arm_speed_changed,
                         "lstm_cap_size": _lstm_cap_size_changed}
    # The shard references of the current save point (iteration, every rank's {rank, file, sha256}); rank 0 writes them
    # into the model file.
    _shard_refs = None
    # The (model file, iteration) the last save point published (save() of it does nothing more) and this rank's (rows
    # file, iteration) of it (removed once a later model file of its directory is published: the latest one is kept).
    _published = None
    _own_rows = None
    # This rank's files of the save point being written (shard, rows), reclaimed if it fails.
    _attempt = None
    # The loaded shard's rows reference iteration (the adopted rows file's, _loaded_rows_to_adopt).
    _loading_rows_iteration = None
    # The seed whose generator streams a resumed run continues (the loaded shard's): later shards record it.
    _rng_origin_seed = None
    # A load refused or failed after it began installing: the runner takes no further save, load or training.
    _refused_load = None

    def validate_train_cfg(self, train_cfg):
        contract.validate_adjustontable_training_configuration(train_cfg, self._task_env)

    def configure_logger(self):
        self.logger.compact_grasp_metrics = True
        # The ladder's summaries per row and start source (ladder.LadderEpisodeLog; [sum, count] pairs pooled over the
        # ranks), fed by the task state at every ending, and the FR3 arm/bracket contact rates (arm_contacts.py; the
        # wrap-start IK outcomes ride on the reset's sampling_metric_totals).
        tracker = get_task_state(self._task_env)
        # The target sampler was built before the task state, from the configuration's layout (reset.AdjustOnTableReset
        # _ladder_row_labels): its rows must be the live ladder's.
        sampler_rows = self._reset_sampler._target_sampler.row_labels
        if sampler_rows != tracker.ladder.layout.labels():
            raise ValueError(f"The ladder target sampler's rows {sampler_rows} differ from the task state's ladder "
                             f"layout {tracker.ladder.layout.name} rows {tracker.ladder.layout.labels()}")
        tracker.ladder_log = LadderEpisodeLog(tracker.ladder, self._task_env.step_dt)
        # The money the best-so-far record resets reopened per term (best_progress.ResetSlackLog: LadderReset/*).
        ledger = best_progress_of(self._task_env)
        ledger.slack_log = ResetSlackLog(ledger)
        # The first 0.5 s per start kind (start_window.py: Reset/start_window/<kind>/*).
        # The hand/object and hand/table overload triggers (object_safety.py: SafetyDiag/*).
        # The table force cost (table_force_cost.TableForceExcess: Metrics/table_force_excess/*) and the out-of-bounds
        # endings' causes (out_of_bounds.OutOfBoundsLog: Metrics/out_of_bounds/*).
        from .out_of_bounds import OutOfBoundsLog

        # The episodes' charged RETURNs / DROPs by phase (lift.LiftEventLog: Metrics/lift_events/*; the user 12-07).
        tracker.lift_event_log = LiftEventLog(tracker.lift, tracker.ladder)
        self.logger.episode_total_accumulators = (tracker.ladder_log, ledger.slack_log, tracker.arm_contacts,
                                                  tracker.start_window, tracker.safety, tracker.table_force_excess,
                                                  OutOfBoundsLog(self._task_env), tracker.lift_event_log)
        from . import metrics

        self.logger.console = metrics.log_console
        if self.is_distributed:
            # Rank-local (rank_local.py): the per-target sampler and pool parts ride in the log's one gather_object
            # (fixed shapes: padded to the largest local target count); rank 0 merges them by global id. A log failure
            # is raised on every rank at the next fail-together reduction (the PPO boundary or the save point).
            self.logger.rank_part_provider = self._rank_part
            self.logger.rank_part_merger = self._merge_rank_parts
            self.logger.failure_sink = self.record_failure
            # The rollout's NaN check raises at the PPO boundary, on every rank together (its device flags ride in the
            # boundary's reduction, LocalLadderTaskState.synchronize), instead of on its own rank at the rollout's end.
            if self.alg.rollout_nan_check is not None:
                self.alg.rollout_nan_check.deferred = True

    def after_smoothness(self, train_cfg):
        # Inside _build_runtime (no collective): a rank's failure here meets the other ranks at the setup agreement
        # (stage 2's rank-local task state holds this rank's targets only). PLAN_D D3: every target of the rank with two
        # validated reference fingers; the finger-node and reference-depth tables built now (hand_node_way: the
        # reference hand's per-grasp points of this rank's targets, their range checks), not at a later first use.
        tracker = get_task_state(self._task_env)
        tracker.require_reference_fingers()
        tracker.hand_node_way()
        self._continuation_pool = ContinuationPool(
            self._task_env,
            self.alg,
            self._reset_sampler,
            train_cfg.get("continuation_pool", {}),
        )
        self.alg.rollout_observers = (self._continuation_pool,)
        # The same initial predictor on every rank by construction (its fixed seed; the setup agreement compares its
        # digest, LocalLadderTaskState.plan); none with agent.advantage_scale.enabled False.
        scale_config = advantage_scale_config(train_cfg["advantage_scale"])
        self._advantage_scale = (None if scale_config is None else AdvantageScale(
            self.alg.critic, scale_config, self.device, distributed=self.is_distributed))
        self.alg.advantage_weighting = self._advantage_scale
        self._initial_scale_state = (None if self._advantage_scale is None
                                     else copy.deepcopy(self._advantage_scale.state_dict()))
        self.alg.rollout_lane_kind = lambda: self._continuation_pool.kind
        # The pool's per-update metric part is padded to the run's largest local target count (the log's fixed block).
        self._continuation_pool.max_local_targets = int(self.rank_layout["max_local_targets"])
        if self.is_distributed:
            # The pool merges its candidates at the PPO boundary, under the boundary's guard (rank_local.py).
            self._continuation_pool.boundary_merge = True
        from .rank_local import PUBLISH_STATUS_WORDS, SHARD_STATUS_WORDS

        # The save point's host status words (filled in place under the guard).
        self._shard_host_word = torch.zeros(SHARD_STATUS_WORDS, dtype=torch.long)
        self._publish_host_word = torch.zeros(PUBLISH_STATUS_WORDS, dtype=torch.long)

    def metric_schema(self):
        """The fixed layout of this rank's part of the log's per-target block (rank 0 decodes every rank's part with
        its own): the sampler's rows and table width, the pool's table columns, scalars and episode-group cells."""
        pool = self._continuation_pool
        return (tuple(self._reset_sampler._target_sampler.row_labels), pool.metric_schema())

    def save_schedule(self):
        """When the save points come (OnPolicyRunner: every save_interval-th iteration and the last one) and whether
        the run saves at all (a run without a log directory saves nothing)."""
        return int(self.cfg["save_interval"]), self.logger.log_dir is not None

    def boundary_flags(self):
        """The device flag the PPO boundary folds into its failure word (rank_local.LocalLadderTaskState.synchronize):
        the rollout's NaN flags (the deferred check) or the pool's exact-capture flags - no host read."""
        flags = self._continuation_pool.capture_failed()
        check = self.alg.rollout_nan_check
        pending = None if check is None else check.pending_failed()
        return flags if pending is None else flags | pending

    def boundary_flag_error(self):
        """The error a raised boundary flag stands for (after the boundary's reduction, where reading is free)."""
        check = self.alg.rollout_nan_check
        for raise_pending in ((check.raise_pending,) if check is not None else ()) + (
                lambda: self._continuation_pool.state_codec.check_exact_capture(),):
            try:
                raise_pending()
            except Exception as error:
                return error
        return None

    def print_lanes(self):
        sapg = self.alg.sapg
        blocks = "" if sapg is None else (f" (SAPG blocks {sapg.layout.sizes}, smoothness lanes per block "
                                          f"{sapg.layout.lane_sizes})")
        print(
            f"[LADDER] {self.alg.storage.num_envs} of {self._task_env.num_envs} environments per GPU are PPO training "
            f"lanes{blocks}; the target sampler pools every block's stochastic hover-start episodes, the balanced tail "
            f"keeps each block's own; the hand mean high-pass replays the "
            f"{len(self.alg.hand_command_smoothness.lane_ids)} smoothness lanes only."
        )

    @classmethod
    def build_stage_contract(cls, runner):
        return contract.build_stage_contract(runner)

    @classmethod
    def build_model_input_contract(cls, runner):
        return contract.build_model_input_contract(runner)

    def training_contract(self):
        return contract.build_training_contract(self)

    def validate_before_save(self):
        contract.validate_adjustontable_success_hold_configuration(
            self._task_env.cfg.actions.task_state
        )

    @property
    def rank_selection(self):
        """The run's whole target selection (rank_local.run_selection; every rank's targets), loaded once."""
        selection = self.__dict__.get("_rank_selection")
        if selection is None:
            from .rank_local import run_selection

            selection = self._rank_selection = run_selection(self._task_env.cfg)
        return selection

    @property
    def rank_layout(self):
        """The run's rank-local layout (rank_local.rank_layout: world size, local target counts, padding), from the
        configuration alone, cached."""
        layout = self.__dict__.get("_rank_layout")
        if layout is None:
            from .rank_local import rank_layout

            layout = self._rank_layout = rank_layout(self._task_env.cfg, self.rank_selection)
        return layout

    def distributed_task_state(self):
        """Several ranks: the rank-local task state (rank_local.LocalLadderTaskState) - no replicated sampler, no event
        gather; every rank's own sampler at its boundary, one fail-together reduction."""
        from .rank_local import LocalLadderTaskState

        return LocalLadderTaskState(self, self.device)

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self._require_usable()
        return super().learn(num_learning_iterations, init_at_random_ep_len)

    def _require_usable(self):
        if self._refused_load is not None:
            raise RuntimeError(f"This runner refused a checkpoint load and may hold partial state: {self._refused_load}")

    def _rank(self):
        return (self.gpu_global_rank, self.gpu_world_size) if self.is_distributed else (0, 1)

    def _rank_part(self):
        """This rank's part of the log's per-target block (fixed shapes for the run, padded to the largest local target
        count and, for the sampler's per-grasp table, the largest local grasp count): the ladder sampler's and the
        continuation pool's, both in ONE host transfer."""
        padded, padded_grasps = int(self.rank_layout["max_local_targets"]), int(self.rank_layout["max_local_grasps"])
        sampler, finish_sampler = self._reset_sampler._target_sampler.metric_device_part(padded, padded_grasps)
        pool = self._continuation_pool.take_metric_device_part()
        values = sampler if pool is None else torch.cat((sampler, pool[0]))
        host = values.cpu().numpy()
        return {"sampler": finish_sampler(host[:len(sampler)]),
                "pool": None if pool is None else pool[1](host[len(sampler):])}

    def _merge_rank_parts(self, parts):
        """Rank 0: every rank's per-target parts merged by global id - (the sampler's metrics as extras values, the
        pool's as loss values): the metrics one process over every target logs."""
        from manipulation.tasks.functional_grasping.core.targets.target_sampling import LadderTargetSampler

        sampler = LadderTargetSampler.merge_metric_parts([part["sampler"] for part in parts],
                                                          self._reset_sampler._target_sampler.row_labels)
        pools = [part["pool"] for part in parts]
        pool = {} if any(part is None for part in pools) else self._continuation_pool.merge_metric_parts(pools)
        return sampler, pool

    def _write_shard(self, model_path, iteration):
        """This rank's checkpoint shard and rows file of the save point of ``model_path`` and ``iteration``
        (rank_local.py; both named for this save point, in rank_shards/ next to the model file): the rows first (with
        this save point's token and iteration), then the shard - rank, world size, the object sharding, the paddings,
        the local target and grasp ids, the sampler and pool sections, the generator states with their origin seed and the rows
        file's reference. ``_attempt`` keeps the files written (reclaimed if the save point fails). Returns (the
        shard's name relative to the model's directory, its sha256, the rows, the rows file, the save point's token as
        its status word)."""
        import secrets

        from .rank_local import SHARD_SCHEMA, SHARD_VERSION, rng_state, rows_path, shard_path, token_word

        rank, world_size = self._rank()
        if int(iteration) != int(self.current_learning_iteration):
            raise RuntimeError(f"A save point of iteration {iteration} on a runner at iteration "
                               f"{self.current_learning_iteration}")
        # A token whose names no file holds yet (64 random bits: a collision is only ever a retry's): the attempt's
        # files are this save point's alone, so reclaiming them never touches another model's.
        while True:
            token = secrets.token_hex(8)
            rows_file = rows_path(model_path, iteration, token, rank)
            path = shard_path(model_path, iteration, token, rank, world_size)
            if not rows_file.exists() and not path.exists():
                break
        pool = self._continuation_pool
        rows_content = dict(pool.rows_state(), iteration=int(iteration), token=token, rank=rank, world_size=world_size)
        self._attempt = (rows_file, path)
        rows_file.parent.mkdir(parents=True, exist_ok=True)
        rows_sha = store.write(rows_content, rows_file)
        section = pool.state_dict()
        directory = Path(model_path).parent
        # The rows file this save point retires once published (_retire_rows: this rank's previous one in this
        # directory, of an earlier iteration): the evidence an older checkpoint's empty resume needs (superseded).
        previous = self._own_rows
        supersedes = (previous[0].relative_to(directory).as_posix()
                      if previous is not None and previous[0].parent == rows_file.parent and previous[1] < int(iteration)
                      else None)
        # The generator states' origin: the configured (per-rank) seed of the run that started the stream, kept across
        # resumes (a resumed run restores the stream, whatever seed it was configured with).
        seed = self._rng_origin_seed if self._rng_origin_seed is not None else int(
            getattr(self._task_env.cfg, "seed", 0) or 0)
        shard = dict(schema=SHARD_SCHEMA, version=SHARD_VERSION, rank=rank, world_size=world_size,
                     iteration=int(iteration), object_shards=[list(shard) for shard in self._task_env.cfg.object_shards],
                     max_local_targets=int(self.rank_layout["max_local_targets"]),
                     max_local_grasps=int(self.rank_layout["max_local_grasps"]),
                     target_ids=list(self._reset_sampler._selected_target_ids),
                     grasp_ids=list(self._reset_sampler._target_sampler.grasp_ids),
                     target_sampler=self._reset_sampler.state_dict(), continuation_pool=section,
                     rows=dict(file=rows_file.relative_to(directory).as_posix(), sha256=rows_sha,
                               iteration=int(iteration), token=token, count=section["rows"]["count"]),
                     supersedes=supersedes, seed=seed, rng=rng_state(self.device))
        sha256 = store.write(shard, path)
        return path.relative_to(directory).as_posix(), sha256, section["rows"]["count"], rows_file, token_word(token)

    def _reclaim_attempt(self):
        """The save point failed on some rank: this rank's files of it (its shard and rows file, if written) go - no
        model names them. A removal failure is only reported (cleanup)."""
        attempt, self._attempt = self._attempt, None
        for path in attempt or ():
            try:
                Path(path).unlink(missing_ok=True)
            except OSError as error:
                _say(f"[WARN] Could not remove {path} of a failed save point: {error}")

    def _retire_rows(self, rows_file, iteration):
        """The model file of the save point (``iteration``) whose rows file is ``rows_file`` is published: this rank's
        rows file of its previous save point in the SAME directory and of an EARLIER iteration (the rows of a now
        superseded checkpoint; the new shard names it, rank_local.superseded) goes. A rows file of another directory, or
        of the same iteration (another file name of that iteration's model), stays. A removal failure is only reported
        (cleanup: the published checkpoint stands, and no rank may raise alone after the save point's agreement)."""
        self._attempt = None
        previous, self._own_rows = self._own_rows, (Path(rows_file), int(iteration))
        if (previous is None or previous[0] == self._own_rows[0] or previous[0].parent != self._own_rows[0].parent
                or previous[1] >= int(iteration)):
            return
        try:
            previous[0].unlink(missing_ok=True)
        except OSError as error:
            _say(f"[WARN] Could not remove the superseded rows file {previous[0]}: {error}")

    def save_point(self, iteration):
        """The save point (several ranks; at OnPolicyRunner's save iterations on every rank, rank_local.py): every rank
        writes its own shard and rows file under a guard, then one fixed all_gather of int64[8] per rank = [failed,
        iteration, rows, the save point's token, the shard's sha256 in 4 words] - a failure on any rank, or ranks at
        different iterations, raise on every rank together (each reclaiming its files of the attempt); rank 0 then names
        every rank's shard from its token and writes the model file (atomically; it names every shard and its digest)
        under a guard, and one broadcast of its outcome follows: every rank raises together if it failed (reclaiming its
        files), else retires its previous save point's rows file. The model file is then published: rank 0 hands it to
        the logger (an upload failure is only reported), and its save() of the same path does nothing more."""
        import os

        from manipulation.tasks.functional_grasping.core.rl.guarded_collectives import control, describe
        from .rank_local import (PUBLISH_STATUS_WORDS, SHARD_STATUS_WORDS, digest_words, sha256_of_words, shard_path,
                                 word_token)

        self._require_usable()
        rank, world_size = self._rank()
        model_path = os.path.join(self.logger.log_dir, f"model_{iteration}.pt")
        # Reserved at setup (LocalLadderTaskState.initialize): no allocation between the guard and the collective.
        words = control(self.device)
        mine = words.reserve("shard_status", (SHARD_STATUS_WORDS,))
        every = words.reserve("shard_statuses", (world_size, SHARD_STATUS_WORDS))
        published = words.reserve("publish_status", (PUBLISH_STATUS_WORDS,))
        host = self._shard_host_word
        error, rows_file = None, None
        try:
            _, sha256, count, rows_file, token = self._write_shard(model_path, iteration)
            for slot, value in enumerate((0, int(iteration), count, token, *digest_words(sha256))):
                host[slot] = value
        except Exception as caught:
            error = caught
            host.zero_()
            host[0] = 1
        pending = self.take_pending_failure()
        if pending is not None and error is None:
            error = pending
            host[0] = 1
        mine.copy_(host)
        torch.distributed.all_gather(list(every.unbind(0)), mine)
        statuses = every.tolist()
        failed = [r for r, row in enumerate(statuses) if row[0]]
        if failed or len({row[1] for row in statuses}) != 1:
            self._reclaim_attempt()
            if failed:
                raise RuntimeError(f"The checkpoint {model_path} failed on rank(s) {failed}"
                                   + (f": {describe(error)}" if error is not None else ""))
            raise RuntimeError(f"The ranks reached their save points at different iterations "
                               f"{[row[1] for row in statuses]} (this rank: {iteration})")
        publish = self._publish_host_word
        publish.zero_()
        if rank == 0:
            before = _file_identity(model_path)
            try:
                directory = Path(model_path).parent
                self._shard_refs = (int(iteration), [
                    dict(rank=r, rows=int(row[2]), sha256=sha256_of_words(row[4:]),
                         file=shard_path(model_path, iteration, word_token(row[3]), r, world_size)
                         .relative_to(directory).as_posix())
                    for r, row in enumerate(statuses)])
                self._write_model(model_path)
            except Exception as caught:
                error = caught
                # 1: no new model file is visible (its shards and rows are reclaimed); 2: the new model file is visible
                # but its write failed after the rename (its durability is unknown: every file it names stays).
                publish[0] = 2 if _file_identity(model_path) not in (None, before) else 1
        published.copy_(publish)
        torch.distributed.broadcast(published, src=0)
        outcome = int(published.tolist()[0])
        if outcome:
            if outcome == 1:
                self._reclaim_attempt()
            raise RuntimeError(f"The model file {model_path} could not be published by rank 0"
                               + (" (it is visible, its files are kept)" if outcome == 2 else "")
                               + (f": {describe(error)}" if error is not None else ""))
        self._published = (model_path, int(iteration))
        self._retire_rows(rows_file, iteration)
        if rank == 0:
            try:
                self.logger.save_model(model_path, int(iteration))
            except Exception as caught:
                _say(f"[WARN] The published model file {model_path} could not be handed to the logger: "
                      f"{describe(caught)}")

    def save(self, path, infos=None):
        """Rank 0 (several ranks): nothing - the save point published this model file on every rank's behalf
        (save_point); any other path is refused (recorded, raised on every rank at the next fail-together point). One
        process: its shard and rows file, then the model file, then its previous rows file retired. A path already
        published (OnPolicyRunner's final save repeats the last save point's) is not written again."""
        self._require_usable()
        if self._published == (path, int(self.current_learning_iteration)):
            return
        if self.is_distributed:
            if self.gpu_global_rank != 0:
                return
            self.record_failure(RuntimeError(f"A multi-rank AdjustOnTable checkpoint is written at its save point on "
                                             f"every rank (save_point); {path} was not"))
            return
        iteration = int(self.current_learning_iteration)
        before = _file_identity(path)
        try:
            name, sha256, count, rows_file, _ = self._write_shard(path, iteration)
            self._shard_refs = (iteration, [dict(rank=0, file=name, rows=count, sha256=sha256)])
            self._write_model(path, infos)
        except BaseException:
            if _file_identity(path) in (None, before):
                self._reclaim_attempt()
            raise
        self._published = (path, iteration)
        self._retire_rows(rows_file, iteration)
        self.logger.save_model(path, self.current_learning_iteration)

    def state_dict(self):
        """The model file's state: the shared sections, the advantage scale and - in the target sampler's place - the
        reference to every rank's shard of this checkpoint (the save point's names and digests)."""
        state = super().state_dict()
        if self._shard_refs is None:
            raise RuntimeError("An AdjustOnTable checkpoint's state names its rank shards: write them first "
                               "(save_point / save)")
        iteration, shards = self._shard_refs
        layout = self.rank_layout
        state.update(target_sampler=dict(schema="adjustontable_rank_shards", world_size=int(layout["world_size"]),
                                         max_local_targets=int(layout["max_local_targets"]),
                                         max_local_grasps=int(layout["max_local_grasps"]), iteration=iteration,
                                         shards=copy.deepcopy(shards)))
        if self._advantage_scale is not None:
            state.update(advantage_scale=self._advantage_scale.state_dict())
        return state

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        """Resume ``path``: every rank reads the model file and its own shard (its digest checked against the model's
        entry for the rank; rank, world size, object sharding and padding against the run's), installs them, then
        (several ranks) one fixed status exchange - any failure or disagreement raises on every rank and the runner
        takes nothing further (_refused_load)."""
        self._require_usable()
        self._model_path, self._shard, self._loaded_rows, self._restored_rows = Path(path), None, None, 0
        # No rows until a shard's are read (_shard_rows); a fresh rank layout (the rank_layout amendment) reads none.
        self._rows_disposition = 0
        if not self.is_distributed:
            try:
                result = super().load(path, load_cfg, strict, map_location)
                adopted = self._loaded_rows_to_adopt()
            finally:
                self._shard = None
            self._own_rows = adopted
            self._report_restored_rows()
            return result
        from manipulation.tasks.functional_grasping.core.rl.distributed_state import LOAD_STATUS_WORDS
        from .rank_local import digest_words

        status = self._distributed_state.load_status
        error, result = None, None
        try:
            result = super().load(path, load_cfg, strict, map_location)
            adopted = self._loaded_rows_to_adopt()
            # The model file's digest from the one descriptor it was read through (StageRunner.load).
            words = [0, int(self.current_learning_iteration), *digest_words(self._loaded_sha256),
                     int(self._rows_disposition)]
            words += [0] * (LOAD_STATUS_WORDS - len(words))
            for slot, word in enumerate(words):
                status[slot] = word
        except Exception as caught:
            error = caught
            status.zero_()
            status[0] = 1
        finally:
            self._shard = None
        try:
            failed, statuses = self._distributed_state.exchange_load_status(status)
            if error is not None:
                raise error
            if failed:
                raise RuntimeError(f"Checkpoint load failed on rank(s) {failed} (this rank loaded {path}).")
            if any(row[:5] != statuses[0][:5] for row in statuses):
                raise RuntimeError(f"The ranks loaded different checkpoints: status words per rank {statuses}.")
            # The rows: every rank restored its own (1) or had none (0), or every rank with rows fell back to the empty
            # pool (2, an older checkpoint: the latest-only files hold a later save's rows) - never a mix.
            dispositions = {row[5] for row in statuses} - {0}
            if len(dispositions) > 1:
                raise RuntimeError(f"Some ranks restored their continuation-pool rows and others fell back to an empty "
                                   f"pool (rows disposition per rank {[row[5] for row in statuses]}): refusing a mixed "
                                   f"resume.")
            self._distributed_state.after_load()
        except Exception as refusal:
            from manipulation.tasks.functional_grasping.core.rl.guarded_collectives import describe

            self._refused_load = describe(refusal)
            raise
        # After the agreement only assignments and a report: no rank raises alone.
        self._own_rows = adopted
        self._report_restored_rows()
        return result

    def _loaded_rows_to_adopt(self):
        """Inside the load's guard: a resume continuing in the checkpoint's own directory adopts the loaded rows file as
        this rank's rows of the latest save point there (retired once the run publishes its next model file,
        _retire_rows); None otherwise."""
        rows, self._loaded_rows = self._loaded_rows, None
        log_dir = getattr(self.logger, "log_dir", None)
        same = log_dir is not None and rows is not None and Path(log_dir).resolve() == self._model_path.parent.resolve()
        return (Path(rows), int(self._loading_rows_iteration)) if same else None

    def _report_restored_rows(self):
        if self._restored_rows:
            _say(f"[INFO] Rank {self._rank()[0]}: {self._restored_rows} continuation-pool rows restored from the "
                 f"checkpoint {self._model_path}.")

    def _read_shard(self, state):
        """This rank's shard of the checkpoint whose model state is ``state`` (read once per load): its digest must be
        the model's entry for the rank; its rank, world size, object sharding, padding, iteration and local targets the
        run's."""
        if getattr(self, "_shard", None) is not None:
            return self._shard
        from .rank_local import SHARD_SCHEMA, SHARD_VERSION

        reference = state["target_sampler"]
        rank, world_size = self._rank()
        layout = self.rank_layout
        if (not isinstance(reference, dict) or reference.get("schema") != "adjustontable_rank_shards"
                or reference.get("world_size") != world_size
                or reference.get("max_local_targets") != int(layout["max_local_targets"])
                or reference.get("max_local_grasps") != int(layout["max_local_grasps"])
                or not isinstance(reference.get("shards"), list) or len(reference["shards"]) != world_size):
            names = ("schema", "world_size", "max_local_targets", "max_local_grasps")
            shown = reference if not isinstance(reference, dict) else {name: reference.get(name) for name in names}
            raise ValueError(f"The checkpoint's rank shards {shown} are not this run's (world size {world_size}, "
                             f"padding {layout['max_local_targets']})")
        if reference.get("iteration") != self._loading_iteration:
            raise ValueError(f"The checkpoint's rank shards are of iteration {reference.get('iteration')}, its model of "
                             f"iteration {self._loading_iteration}")
        entry = reference["shards"][rank]
        if entry.get("rank") != rank:
            raise ValueError(f"The checkpoint's shard entry {rank} names rank {entry.get('rank')}")
        content, sha256 = store.load_hashed(self._model_path.parent / entry["file"])
        if sha256 != entry["sha256"]:
            raise ValueError(f"The rank-{rank} shard {entry['file']} is not the checkpoint's (sha256 {sha256}, the model "
                             f"names {entry['sha256']})")
        cfg = self._task_env.cfg
        if (not isinstance(content, dict) or content.get("schema") != SHARD_SCHEMA
                or content.get("version") != SHARD_VERSION or content.get("rank") != rank
                or content.get("world_size") != world_size or content.get("iteration") != reference.get("iteration")
                or content.get("object_shards") != [list(shard) for shard in cfg.object_shards]
                or content.get("max_local_targets") != int(layout["max_local_targets"])
                or content.get("max_local_grasps") != int(layout["max_local_grasps"])
                or content.get("target_ids") != list(self._reset_sampler._selected_target_ids)
                or content.get("grasp_ids") != list(self._reset_sampler._target_sampler.grasp_ids)):
            raise ValueError(f"The rank-{rank} shard {entry['file']} was written for another rank, world size, object "
                             f"sharding, padding, iteration, target set or grasps than this run's")
        # One save point's references agree with one another: the model's entry, the shard's rows reference and its
        # pool section count the same rows; the rows reference is of the shard's iteration; both files carry the names
        # their save point's (iteration, token, rank, world size) give them (rank_local.shard_path / rows_path).
        from .rank_local import rows_path, shard_path

        import re

        rows, section = content.get("rows"), content.get("continuation_pool")
        directory = self._model_path.parent
        if (not isinstance(rows, dict) or not isinstance(section, dict) or not isinstance(section.get("rows"), dict)
                or type(rows.get("count")) is not int or rows.get("iteration") != content["iteration"]
                or not isinstance(rows.get("token"), str) or re.fullmatch(r"[0-9a-f]{16}", rows["token"]) is None
                or entry.get("rows") != rows["count"] or section["rows"].get("count") != rows["count"]
                or entry["file"] != shard_path(self._model_path, content["iteration"], rows["token"], rank,
                                               world_size).relative_to(directory).as_posix()
                or rows.get("file") != rows_path(self._model_path, content["iteration"], rows["token"],
                                                 rank).relative_to(directory).as_posix()):
            raise ValueError(f"The rank-{rank} shard {entry['file']}'s references disagree (the model's row count "
                             f"{entry.get('rows')}, the shard's rows reference or pool section, or their file names)")
        self._shard = content
        return content

    def _shard_rows(self, shard):
        """The pool rows the shard refers to (``_rows_disposition``: 1 rows restored, 2 the empty fallback, 0 no rows).
        The shard names its save point's own rows file (rank_local.rows_path): when it is there its digest, iteration,
        token, rank and world size must be the shard's and its rows the count the shard records (also none), else the
        load fails. A rank keeps its latest published save point's rows only, so the file may be gone only when a later
        published save point of this directory retired it - its shard names this rows file (rank_local.superseded):
        that older checkpoint resumes with an EMPTY pool, and says so (plan C's rule); any other missing rows file with
        rows fails the load."""
        from .rank_local import superseded

        reference = shard["rows"]
        if getattr(self, "_rows", None) is None:
            path = self._model_path.parent / reference["file"]
            self._loading_rows_iteration = int(reference["iteration"])
            rank, world_size = self._rank()
            if path.exists():
                content, sha256 = store.load_hashed(path)
                if (sha256 != reference["sha256"] or content.get("iteration") != reference["iteration"]
                        or content.get("token") != reference["token"] or content.get("rank") != rank
                        or content.get("world_size") != world_size
                        or not self._continuation_pool.validate_rows_state(shard["continuation_pool"], content)):
                    raise ValueError(f"The rows file {path} is not the one the rank's shard names (sha256, iteration, "
                                     f"token, rank, world size or rows)")
                self._rows, self._loaded_rows = content, path
                self._rows_disposition = 1 if reference["count"] else 0
                self._restored_rows = int(reference["count"])
            elif not reference["count"]:
                self._rows, self._rows_disposition = False, 0
            elif superseded(self._model_path, reference, rank, world_size):
                _say(f"[WARN] The checkpoint's continuation-pool rows (iteration {reference['iteration']}, "
                     f"{reference['count']} rows) are gone ({path}: a later checkpoint of this directory replaced them; "
                     f"a rank keeps its latest checkpoint's rows only): the run resumes with an EMPTY continuation pool.")
                self._rows, self._rows_disposition = False, 2
            else:
                raise FileNotFoundError(f"The rows file {path} of the checkpoint {self._model_path} is missing, and no "
                                        f"later published checkpoint of its directory retired it")
        return self._rows["pool"] if self._rows and reference["count"] else None

    def validate_state(self, state, amendments):
        if "hand_smoothness" in amendments:
            saved = self._loading_contract["training"]["hand_command_smoothness"]
            if "hand_budget_input" in saved or _contract_value(self._contract, HAND_BUDGET_PATH) != amendments["hand_smoothness"]:
                raise ValueError("The hand_smoothness amendment requires an original actuator-channel checkpoint "
                                 "and a configured D2 net-drive budget")
        if "lstm_norm_cap" in amendments:
            _require_cap_replaces_decay(self._loading_contract, self._contract)
        if "kl_threshold" in amendments:
            _require_kl_threshold_alone(self._loading_contract, self._contract)
        if "lstm_rate_ratio" in amendments:
            _require_lstm_rate_alone(self._loading_contract, self._contract)
        if "lstm_cap_size" in amendments:
            _require_lstm_cap_size_alone(self._loading_contract, self._contract)
        expected = self._state_sections()
        if not isinstance(state, dict) or set(state) != expected:
            raise ValueError(f"Checkpoint state sections differ: expected {sorted(expected)}, got "
                             f"{sorted(state) if isinstance(state, dict) else type(state).__name__}")
        from manipulation.tasks.functional_grasping.core.rl.runner import _validate_smoothness_state

        if "arm_smoothness" in amendments:
            # The checkpoint's smoothness section under the run's arm settings (the section loaded after this check).
            saved, live = state["hand_command_smoothness"], asdict(self.alg.hand_command_smoothness.cfg)
            state["hand_command_smoothness"] = {
                **saved, "config": {**saved["config"], **{name: live[name] for name in ARM_SMOOTHNESS_FIELDS}}}
        _validate_smoothness_state(state["hand_command_smoothness"], self.alg.hand_command_smoothness.cfg)
        if "rank_layout" in amendments:
            # The shards are another rank layout's: none is read.
            if self._advantage_scale is not None:
                self._advantage_scale.validate_state_dict(state["advantage_scale"])
            return
        shard = self._read_shard(state)
        self._reset_sampler.validate_state_dict(shard["target_sampler"])
        saved = shard["continuation_pool"]
        pool = self._continuation_pool
        if (
            not isinstance(saved, dict)
            or saved.get("version") != pool.VERSION
            or tuple(saved.get("target_ids", ())) != pool.target_ids
        ):
            raise ValueError("Incompatible continuation-pool checkpoint")
        if saved.get("config") != asdict(pool.cfg):
            raise ValueError("Continuation-pool configuration differs")
        # The rows' donor_h count the saved layout's rows, their scores its palm metric (the stage contract records the
        # layout too; the pool refuses another arm's rows by itself).
        if saved.get("ladder") != pool.ladder_identity:
            raise ValueError(f"Continuation-pool ladder layout differs: saved {saved.get('ladder')}, this run "
                             f"{pool.ladder_identity}")
        pool.state_codec.validate_state_dict(saved["simulator"])
        if self._advantage_scale is not None:
            self._advantage_scale.validate_state_dict(state["advantage_scale"])
        # Checked where the rows file holds the rows (no device copy of the full pool).
        self._rows = None
        trial = self._shard_rows(shard)
        if trial is not None:
            count = len(trial["uid"])
            shapes = {
                "states": (count, pool.state_codec.width),
                "errors": (count, len(ERROR_COLUMNS)),
                "target": (count,),
                "uid": (count,),
                "fingerprint": (count, 2),
                "recorded": (count,),
                "score": (count,),
                "donor_h": (count,),
                "milestone": (count,),
            }
            if pool.pool.window_shape is not None:
                shapes["window"] = (count, *pool.pool.window_shape)
            for name, shape in shapes.items():
                if tuple(trial[name].shape) != shape:
                    raise ValueError(f"Continuation-pool {name} shape differs")
        for name in ("serial", "updates"):
            if type(saved[name]) is not int or saved[name] < 0:
                raise ValueError("Invalid continuation-pool counter")
        if saved["yield_total"].shape != pool._yield_total.shape:
            raise ValueError("Continuation-pool yield shape differs")

    def resume_contract_skip(self):
        return ((HAND_BUDGET_PATH,) if "hand_smoothness" in self._amendments else ()) + (
            (LSTM_DECAY_PATH, LSTM_CAP_PATH) if "lstm_norm_cap" in self._amendments else ()) + (
            (KL_SCHEDULE_PATH,) if "kl_threshold" in self._amendments else ()) + (
            (LSTM_CAP_PATH,) if "lstm_rate_ratio" in self._amendments else ()) + (
            (BOUNDS_LOSS_PATH,) if "bounds_loss" in self._amendments else ()) + (
            RANK_LAYOUT_PATHS if "rank_layout" in self._amendments else ()) + (
            (ARM_SMOOTHNESS_PATH,) if "arm_smoothness" in self._amendments else ()) + (
            ARM_SPEED_PATHS if "arm_speed" in self._amendments else ()) + (
            (LSTM_CAP_PATH,) if "lstm_cap_size" in self._amendments else ())

    def _state_sections(self) -> set[str]:
        # Without the scale (agent.advantage_scale.enabled False) the checkpoint has no advantage_scale section.
        sections = super()._state_sections()
        return sections if self._advantage_scale is not None else sections - {"advantage_scale"}

    def load_state(self, state, amendments):
        from .rank_local import restore_rng

        if "hand_smoothness" in amendments:
            self._amendment_details["hand_smoothness"] = {
                "from": {HAND_BUDGET_PATH: "actuator_channels"}, "to": {HAND_BUDGET_PATH: amendments["hand_smoothness"]}}
        if "lstm_norm_cap" in amendments:
            self._amendment_details["lstm_norm_cap"] = {
                "from": {LSTM_DECAY_PATH: _contract_value(self._loading_contract, LSTM_DECAY_PATH), LSTM_CAP_PATH: None},
                "to": {path: _contract_value(self._contract, path) for path in (LSTM_DECAY_PATH, LSTM_CAP_PATH)}}
        if "kl_threshold" in amendments:
            self._amendment_details["kl_threshold"] = {
                "from": {KL_SCHEDULE_PATH: _contract_value(self._loading_contract, KL_SCHEDULE_PATH)},
                "to": {KL_SCHEDULE_PATH: _contract_value(self._contract, KL_SCHEDULE_PATH)}}
        if "lstm_rate_ratio" in amendments:
            self._amendment_details["lstm_rate_ratio"] = {
                "from": {LSTM_CAP_PATH: _contract_value(self._loading_contract, LSTM_CAP_PATH)},
                "to": {LSTM_CAP_PATH: _contract_value(self._contract, LSTM_CAP_PATH)}}
        if "bounds_loss" in amendments:
            self._amendment_details["bounds_loss"] = {
                "from": {BOUNDS_LOSS_PATH: _contract_value(self._loading_contract, BOUNDS_LOSS_PATH)},
                "to": {BOUNDS_LOSS_PATH: _contract_value(self._contract, BOUNDS_LOSS_PATH)}}
        if "arm_smoothness" in amendments:
            self._amendment_details["arm_smoothness"] = {
                "from": {ARM_SMOOTHNESS_PATH: _contract_value(self._loading_contract, ARM_SMOOTHNESS_PATH)},
                "to": {ARM_SMOOTHNESS_PATH: _contract_value(self._contract, ARM_SMOOTHNESS_PATH)}}
        if "lstm_cap_size" in amendments:
            self._amendment_details["lstm_cap_size"] = {
                "from": {LSTM_CAP_PATH: _contract_value(self._loading_contract, LSTM_CAP_PATH)},
                "to": {LSTM_CAP_PATH: _contract_value(self._contract, LSTM_CAP_PATH)}}
        if "arm_speed" in amendments:
            self._amendment_details["arm_speed"] = {
                "from": {ARM_SPEED_PATH: _contract_value(self._loading_contract, ARM_SPEED_PATH)},
                "to": {ARM_SPEED_PATH: _contract_value(self._contract, ARM_SPEED_PATH)}}
        if "rank_layout" in amendments:
            self._amendment_details["rank_layout"] = {
                "from": {WORLD_SIZE_PATH: _contract_value(self._loading_contract, WORLD_SIZE_PATH)},
                "to": {WORLD_SIZE_PATH: _contract_value(self._contract, WORLD_SIZE_PATH)}}
            if self._advantage_scale is not None:
                self._advantage_scale.load_state_dict(state["advantage_scale"])
            return
        shard = self._read_shard(state)
        try:
            self._reset_sampler.load_state_dict(shard["target_sampler"])
            self._continuation_pool.load_state_dict(shard["continuation_pool"], rows=self._shard_rows(shard))
            if self._advantage_scale is not None:
                self._advantage_scale.load_state_dict(state["advantage_scale"])
            restore_rng(shard["rng"], self.device)
            self._rng_origin_seed = int(shard["seed"])
        except Exception as error:
            from manipulation.tasks.functional_grasping.core.rl.guarded_collectives import describe

            self._refused_load = f"a failed install: {describe(error)}"
            raise
        finally:
            self._rows = None

    def fresh_state(self):
        state = super().fresh_state()
        if self._advantage_scale is not None:
            state.update(advantage_scale=copy.deepcopy(self._initial_scale_state))
        return state

    @classmethod
    def prepare_playback_state(cls, playback, state, course_level):
        """A playback episode climbs the ladder of its arm's layout from its own start like a training episode (no course
        level: train.py refuses --course-level for this stage)."""
        tracker = get_task_state(playback.task_env)
        if tracker.best_progress is None:
            raise ValueError("AdjustOnTable playback requires its best-so-far ledger (best_progress.py)")
        contract.validate_tabletop_goal_configuration(tracker.cfg)
        contract.validate_adjustontable_success_hold_configuration(tracker.cfg)
        contract.validate_adjustontable_observation_configuration(tracker.cfg)
        return None

    @classmethod
    def apply_playback_state(cls, playback, prepared):
        contract.validate_reward_configuration(playback.task_env)
        tracker = get_task_state(playback.task_env)
        layout = tracker.ladder.layout
        print(
            f"[INFO] Playback AdjustOnTable: shaping arm {tracker.cfg.shaping_arm} (support rule "
            f"{'on' if tracker.support_rule else 'off'}); every episode climbs layout {layout.name}'s ladder of "
            f"{layout.K} rows from the "
            "row after its start's scanned top (the rows up to it passed unpaid at the reset; A0 the thumb pad and another "
            "pad held 0.2 s, its confirmation passing the depth rows it meets unpaid; A1 .. A9 and the switch A10 on the "
            "effective reference depth, the switch passing B0 and the B rows it meets unpaid): the nested hold rows of a "
            "segment held 12 full control "
            "intervals in parallel and paid at once up to the final-hold row, whose confirmation starts the lift rows "
            "11 ... 11.8 and 12 one after the other, each 12 qualifying control intervals counted over the episode (a "
            "break keeps the count) with the hand off the table (the object may rest on it) within its height "
            "tolerance (5.0 ... 2.2 cm; row 12 1.5 cm at the final band, the success) and the object centre steady; "
            "15 s episodes."
        )
