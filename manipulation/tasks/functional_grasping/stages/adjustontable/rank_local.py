"""AdjustOnTable's rank-local runs on plan C (exp/fr3-b2-merge-20261126 stage 2; fr3-ladder's review 11-26).

With several ranks every rank owns the targets of its own objects (env_cfg.RANK_LOCAL_TARGETS, one owner rank per
physical object): its reset, ladder target sampler, continuation pool and tables hold them alone, in ascending id order,
and nothing about a target is exchanged between ranks. The ranks meet only at fixed collectives:

- the setup agreement (LocalLadderTaskState.agree_setup, after the runner built everything rank-local): one all_gather of
  [failed, *plan] - the world size, the selection with the TargetSet's digest, the ownership, the object keys, the
  padding, the target -> parent grasp map (the sampler's state rows), the ladder sampler's rows, the pool's ladder identity (layout, rows, palm metric), the log's per-target
  metric schema, the save schedule, the advantage scale's initial parameters and the run's whole contract; a rank
  whose setup failed enters it with its failure; learn()'s range is agreed at its start (agree_learn: one all_reduce);
- the PPO boundary (LocalLadderTaskState.synchronize): every rank applies its own queued endings to its own sampler and
  merges its own continuation-pool candidates, then ONE all_reduce(MAX) of int64[3] = [update, -update, failing rank +
  1] - the update's single host read - whose failure word also carries the device flags of the rollout's NaN check and
  the pool's exact-capture check, so any rank's failure there, or one recorded since (a log or a checkpoint write,
  pending_failure), raises on every rank;
- the log (core/rl/distributed_logger.py): ONE gather_object per update of each rank's payload, pickled under its guard
  (its status, its times, plan C's unchanged extras snapshot and its per-target block: the sampler's and the pool's
  parts of fixed shapes, padded to the largest local target count - layout max_local_targets, recorded in the
  training contract - with the sampler's per-grasp table padded to the largest local grasp count, max_local_grasps,
  and the episode groups' variable-length sparse cells), one host transfer for both parts;
- the save point (AdjustOnTableRunner.save_point, at OnPolicyRunner's save iterations on every rank): every rank writes
  its own shard and rows file of this save point (rank_shards/, outside the model_*.pt names Isaac Lab's --resume
  resolves; generation-specific names), then one all_gather of int64[8] per rank = [failed, iteration, rows, the
  save point's token, shard sha256 in 4 words] (a failure or another iteration on any rank: every rank reclaims its
  files of the attempt and raises); rank 0 writes the model file (atomically), which records every shard's name and
  digest, and one broadcast of its outcome follows (a failed publication: reclaimed and raised everywhere); only then
  every rank removes its rows file of the previous save point in the same directory (a removal failure is reported,
  never raised: no rank may raise alone after the agreement);
- the resume (AdjustOnTableRunner.load): every rank reads the model file (hashed and read through one descriptor) and
  its own shard (its digest the model's entry), then one all_gather of the fixed load status.

One process takes the same shard and rows files with world size 1 (no collective)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from manipulation.tasks.functional_grasping.core.rl.distributed_state import LOAD_STATUS_WORDS, exchange_load_status
from manipulation.tasks.functional_grasping.core.rl.guarded_collectives import control, describe
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.runtime import ROWS_FILE_STEM

# 3 (11-26): the shard records the sampler's grasps (its state rows: the ladder sampler keyed by the parent grasp) and
# the grasp padding; a version-2 shard is refused.
SHARD_SCHEMA, SHARD_VERSION = "adjustontable_rank_shard", 3
# The save point's status per rank: [failed, iteration, rows, the save point's token, the shard's sha256 in 4 words].
SHARD_STATUS_WORDS = 8
# The save point's publication outcome, rank 0's: [failed].
PUBLISH_STATUS_WORDS = 1
# The sub-directory of the model files that holds every save point's shards and rows files: Isaac Lab's --resume lists
# the model directory's own entries against model_.*.pt, so neither is ever taken for a model.
SHARD_DIRECTORY = "rank_shards"


def digest(value) -> int:
    """A signed 64-bit digest of ``value``'s repr (the setup plan's identity words)."""
    return int.from_bytes(hashlib.blake2b(repr(value).encode(), digest_size=8).digest(), "little", signed=True)


def local_target_counts(cfg, selection) -> tuple[int, ...]:
    """Per rank the number of the selection's targets whose object is in that rank's shard (cfg.object_shards; one
    process: every target): the same tuple on every rank, from the configuration alone."""
    shards = tuple(tuple(shard) for shard in getattr(cfg, "object_shards", ()))
    if len(shards) <= 1:
        return (len(selection.target_ids),)
    catalog_slot = {slot: k for k, slot in enumerate(selection.object_slots)}
    objects = selection.target_set.arrays["object_slot"]
    owner = {slot: rank for rank, shard in enumerate(shards) for slot in shard}
    counts = [0] * len(shards)
    for slot in selection.slots:
        counts[owner[catalog_slot[int(objects[slot])]]] += 1
    return tuple(counts)


def local_grasp_counts(cfg, selection) -> tuple[int, ...]:
    """Per rank the number of parent grasps (TargetSet.grasp_ids) of the selection's targets in that rank's shard (one
    process: every grasp): a grasp's rows share one object, so each grasp is counted on its owner rank alone."""
    grasp_of = selection.target_set.grasp_ids()
    shards = tuple(tuple(shard) for shard in getattr(cfg, "object_shards", ()))
    if len(shards) <= 1:
        return (len({grasp_of[int(target)] for target in selection.target_ids}),)
    catalog_slot = {slot: k for k, slot in enumerate(selection.object_slots)}
    objects = selection.target_set.arrays["object_slot"]
    owner = {slot: rank for rank, shard in enumerate(shards) for slot in shard}
    grasps = [set() for _ in shards]
    for target, slot in zip(selection.target_ids, selection.slots):
        grasps[owner[catalog_slot[int(objects[slot])]]].add(grasp_of[int(target)])
    return tuple(len(own) for own in grasps)


def grasp_map(selection) -> tuple[tuple[int, int], ...]:
    """The run's target -> parent grasp map (TargetSet.grasp_ids over the selection, in its order)."""
    grasp_of = selection.target_set.grasp_ids()
    return tuple((int(target), int(grasp_of[int(target)])) for target in selection.target_ids)


def run_selection(cfg):
    """The run's whole target selection (every rank's targets) from the configuration's TargetSet."""
    from manipulation.tasks.functional_grasping.core.targets.target_set import load

    return load(cfg.events.reset_scene.params["target_set_path"]).select(cfg.global_target_ids)


def rank_layout(cfg, selection) -> dict:
    """The run's rank-local layout, the same on every rank: the world size, every rank's local target and grasp
    counts and their maxima (the paddings of the log's per-target and per-grasp blocks), recorded in the training
    contract and checked on resume. ``selection``: run_selection(cfg)."""
    counts, grasps = local_target_counts(cfg, selection), local_grasp_counts(cfg, selection)
    return {"world_size": len(counts), "local_target_counts": list(counts), "max_local_targets": max(counts),
            "local_grasp_counts": list(grasps), "max_local_grasps": max(grasps)}


def shard_path(model_path, iteration: int, token: str, rank: int, world_size: int) -> Path:
    """The rank's checkpoint shard of one save point: rank_shards/it<iteration>_<token>.rank<r>of<W>.shard.pt next to
    the model file (its own name per save point: a retried or later save never replaces a file a model names)."""
    return Path(model_path).parent / SHARD_DIRECTORY / f"it{int(iteration)}_{token}.rank{rank}of{world_size}.shard.pt"


def rows_path(model_path, iteration: int, token: str, rank: int) -> Path:
    """The rank's rows file of one save point: rank_shards/<ROWS_FILE_STEM>_it<iteration>_<token>.rank<r>.pt next to
    the model file. A rank keeps the rows of its latest published save point only: it removes the previous one's after
    the next model file is published (AdjustOnTableRunner._retire_rows)."""
    return Path(model_path).parent / SHARD_DIRECTORY / f"{ROWS_FILE_STEM}_it{int(iteration)}_{token}.rank{rank}.pt"


def superseded(model_path, reference: dict, rank: int, world_size: int) -> bool:
    """Whether a later PUBLISHED save point of this directory retired the rows file ``reference`` names (a shard's rows
    reference): the first later model file (model_<N>.pt, N above the reference's iteration, a non-empty file) must
    register, for this rank, a shard (its sha256 the model's entry) that names that rows file as the one it supersedes.
    The only case in which a save point's rows file may be gone."""
    import re

    from manipulation.tasks.functional_grasping.core.checkpoint import store
    from manipulation.tasks.functional_grasping.core.checkpoint.schema import INFOS_KEY

    directory = Path(model_path).parent
    pattern = re.compile(r"model_(\d+)\.pt")
    later = sorted((int(match.group(1)), entry) for entry in directory.iterdir()
                   if (match := pattern.fullmatch(entry.name)) is not None and int(match.group(1)) > reference["iteration"]
                   and entry.is_file() and entry.stat().st_size > 0)
    if not later:
        return False
    try:
        # The model's own registration of this rank's shard (its tensors memory-mapped, not read).
        model = torch.load(later[0][1], weights_only=True, map_location="cpu", mmap=True)
        shards = model["infos"][INFOS_KEY]["state"]["target_sampler"]["shards"]
        entry = shards[int(rank)]
        if (len(shards) != int(world_size) or entry.get("rank") != int(rank)
                or model["iter"] != later[0][0]):
            return False
        successor, sha256 = store.load_hashed(directory / entry["file"])
    except Exception:
        return False
    return sha256 == entry["sha256"] and successor.get("supersedes") == reference["file"]


def digest_words(sha256: str) -> list[int]:
    """A sha256 hex digest (32 bytes) as four signed 64-bit words (the fixed status words)."""
    raw = bytes.fromhex(sha256)
    return [int.from_bytes(raw[8 * k:8 * k + 8], "little", signed=True) for k in range(4)]


def sha256_of_words(words) -> str:
    """digest_words' inverse."""
    return b"".join(int(word).to_bytes(8, "little", signed=True) for word in words).hex()


def token_word(token: str) -> int:
    """A save point's token (8 bytes, 16 hex digits) as one signed 64-bit status word."""
    return int.from_bytes(bytes.fromhex(token), "little", signed=True)


def word_token(word) -> str:
    """token_word's inverse."""
    return int(word).to_bytes(8, "little", signed=True).hex()


def rng_state(device) -> dict:
    """This rank's generator states (torch CPU, the CUDA device's): restored on resume, so the rank's streams go on."""
    state = {"torch_cpu": torch.get_rng_state()}
    device = torch.device(device)
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict, device) -> None:
    torch.set_rng_state(state["torch_cpu"])
    device = torch.device(device)
    if device.type == "cuda":
        if "torch_cuda" not in state:
            raise ValueError("The shard has no CUDA generator state for this CUDA run")
        torch.cuda.set_rng_state(state["torch_cuda"], device)


class LocalLadderTaskState:
    """The rank-local task state of an AdjustOnTable run on several ranks (module docstring): the setup agreement, the
    PPO boundary's own-sampler update and own-pool merge with one fixed fail-together reduction, and the resume's fixed
    status exchange. ``runner``: the AdjustOnTableRunner (its reset term, pool, configuration and pending failures)."""

    # The setup plan's words, in order (the message of a disagreement names them).
    PLAN_FIELDS = ("world_size", "selection", "ownership", "objects", "padding", "grasps", "sampler_rows",
                   "pool_ladder", "metric_schema", "save_schedule", "advantage_scale", "contract", "algorithm")
    PLAN_WORDS = len(PLAN_FIELDS)

    def __init__(self, runner, device) -> None:
        self.runner = runner
        self.device = torch.device(device)
        self._initialized = False
        self._agreed = False
        self.updates = 0
        # A resume's host status word (StageRunner.load), reserved with the task state.
        self.load_status = torch.zeros(LOAD_STATUS_WORDS, dtype=torch.long)
        self._host_word = torch.zeros(3, dtype=torch.long)

    def plan(self, rank: int) -> tuple[int, ...]:
        """The rank's own state checked against the run's partition - exact slot coverage with one owner per physical
        object, its spawned slots its shard, its reset's targets exactly its objects' targets of the selection
        (ascending), its sampler's grasps the TargetSet's parent grasps of them - then the words of PLAN_FIELDS (the
        grasps word: the run's whole target -> grasp map): what every rank must share for the boundary, the log's per-target
        merge (rank 0 decodes every rank's part with its own row labels and layouts), the save points, the shared
        advantage scale, the run's whole contract (every collective's layout and count - the advantage scale's
        diagnostics and fit passes among them - follows from it) and the PPO algorithm's configuration (an adaptive
        schedule's per-minibatch reductions)."""
        from manipulation.tasks.functional_grasping.core.env_cfg import _run_target_ids, disjoint_object_shards

        runner = self.runner
        cfg = runner.task_env.cfg
        shards = tuple(tuple(shard) for shard in cfg.object_shards)
        if not disjoint_object_shards(cfg):
            raise ValueError(f"The object partition {shards} is not one owner rank per physical object")
        if tuple(cfg.object_spawn_slots) != shards[rank]:
            raise ValueError(f"Rank {rank} spawns slots {tuple(cfg.object_spawn_slots)}, its shard is {shards[rank]}")
        selection = runner.rank_selection
        expected = _run_target_ids(cfg, selection)
        if tuple(runner._reset_sampler._selected_target_ids) != expected:
            raise ValueError(f"Rank {rank}'s targets are not its objects' targets of the selection")
        layout = runner.rank_layout
        sampler, pool = runner._reset_sampler._target_sampler, runner._continuation_pool
        grasps = grasp_map(selection)
        grasp_of = dict(grasps)
        if tuple(sampler.grasp_of_target) != tuple(grasp_of[int(target)] for target in expected):
            raise ValueError(f"Rank {rank}'s ladder sampler keys its targets by other grasps than the TargetSet's")
        return (len(shards), digest((tuple(cfg.global_target_ids), selection.target_set.digest)), digest(shards),
                digest(tuple(cfg.object_keys)), int(layout["max_local_targets"]), digest(grasps),
                digest(tuple(sampler.row_labels)),
                digest(sorted(pool.ladder_identity.items())), digest(runner.metric_schema()),
                digest(runner.save_schedule()), digest("none" if runner._advantage_scale is None else runner._advantage_scale.parameter_digest()),
                digest(json.dumps(runner._contract, sort_keys=True)),
                digest(json.dumps({"algorithm": runner.cfg["algorithm"], "steps": runner.cfg["num_steps_per_env"]},
                                  sort_keys=True)))

    def initialize(self) -> None:
        """Reserve the protocols' control words (no collective): the runner builds everything rank-local after this,
        then meets the other ranks at agree_setup."""
        if not dist.is_initialized() or dist.get_world_size() < 2:
            raise RuntimeError("The rank-local task state needs a multi-rank process group.")
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        words = control(self.device)
        words.reserve("load_status", (LOAD_STATUS_WORDS,))
        words.reserve("load_statuses", (self.world_size, LOAD_STATUS_WORDS))
        words.reserve("shard_status", (SHARD_STATUS_WORDS,))
        words.reserve("shard_statuses", (self.world_size, SHARD_STATUS_WORDS))
        words.reserve("publish_status", (PUBLISH_STATUS_WORDS,))
        self._word = words.reserve("rank_local_boundary", (3,))
        self._learn_word = words.reserve("rank_local_learn", (5,))
        self._end_word = words.reserve("rank_local_end", (1,))
        self._plan_word = words.reserve("rank_local_plan", (1 + self.PLAN_WORDS,))
        # The host words, reserved with them (no allocation between a guard and its collective).
        self._plan_host = torch.zeros(1 + self.PLAN_WORDS, dtype=torch.long)
        self._learn_host = torch.zeros(5, dtype=torch.long)
        self._end_host = torch.zeros(1, dtype=torch.long)
        self._plan_rows = words.reserve("rank_local_plans", (self.world_size, 1 + self.PLAN_WORDS))
        self._initialized = True

    def agree_setup(self, setup_failure: BaseException | None) -> None:
        """The setup agreement, once the runner built everything rank-local (StageRunner.__init__): one fixed all_gather
        of int64[1 + PLAN_WORDS] = [failed, *plan] from every rank - a rank whose setup failed (``setup_failure``) or
        whose plan fails enters it with failed = 1 - so every rank raises together on a failure, a different plan or a
        plan of another world size."""
        if not self._initialized:
            raise RuntimeError("Initialize the rank-local task state before its setup agreement.")
        host = self._plan_host
        error = setup_failure
        if error is None:
            try:
                values = [int(value) for value in self.plan(self.rank)]
                if len(values) != self.PLAN_WORDS:
                    raise ValueError(f"A plan has {self.PLAN_WORDS} words, this one {len(values)}")
                for slot, value in enumerate(values, start=1):
                    host[slot] = value
            except Exception as caught:
                error = caught
        if error is not None:
            host.zero_()
            host[0] = 1
        self._plan_word.copy_(host)
        dist.all_gather(list(self._plan_rows.unbind(0)), self._plan_word)
        plans = self._plan_rows.tolist()
        failed = [rank for rank, row in enumerate(plans) if row[0]]
        if failed:
            message = f"The rank-local setup failed on rank(s) {failed}" + (
                f": {describe(error)}" if error is not None else "")
            raise RuntimeError(message) from error
        differing = [name for slot, name in enumerate(self.PLAN_FIELDS, start=1)
                     if any(row[slot] != plans[0][slot] for row in plans)]
        if differing or plans[0][1] != self.world_size:
            raise RuntimeError(f"The ranks' setup plans differ ({differing}) or do not match the world size "
                               f"{self.world_size}: (failed, {', '.join(self.PLAN_FIELDS)}) per rank {plans}.")
        self._agreed = True

    def synchronize(self) -> None:
        """The PPO boundary (the algorithm's before-update callback): under a guard this rank's queued endings applied
        to its own sampler (no host synchronization: the packet keeps the uncounted rows, LadderTargetSampler.apply
        skips them) and its own continuation-pool candidates merged (ContinuationPool.merge_rollout), any failure
        recorded since the last boundary (pending_failure: a log or a checkpoint write) added; then the reserved word is
        filled - its failure slot also takes, on the device, the rollout's NaN flags and the pool's exact-capture flags
        (no read of their own) - and reduced once, the boundary's single host read, so every rank raises together."""
        if not self._agreed:
            raise RuntimeError("Agree on the rank-local setup before synchronizing.")
        runner = self.runner
        error, flags = None, None
        try:
            runner._reset_sampler.synchronize_target_outcomes()
            runner._continuation_pool.merge_rollout(check_capture=False)
            flags = runner.boundary_flags()
        except Exception as caught:
            error = caught
        if error is None:
            error = runner.take_pending_failure()
        host = self._host_word
        for slot, value in enumerate((self.updates, -self.updates, 0 if error is None else self.rank + 1)):
            host[slot] = value
        word = self._word
        word.copy_(host)
        if flags is not None:
            try:
                torch.maximum(word[2:], flags.to(word.dtype).view(1) * (self.rank + 1), out=word[2:])
            except Exception as caught:
                error, flags = caught, None
                host[2] = self.rank + 1
                word.copy_(host)
        dist.all_reduce(word, op=dist.ReduceOp.MAX)
        update, negative_update, failing = word.tolist()
        if failing:
            if error is None and flags is not None and bool(flags):
                error = runner.boundary_flag_error()
            raise RuntimeError(f"Rank-local task synchronization failed on rank {failing - 1}"
                               + (f": {describe(error)}" if error is not None else ""))
        if update != -negative_update:
            raise RuntimeError(f"The ranks entered the task synchronization at different updates (this rank: "
                               f"{self.updates}).")
        self.updates += 1

    def agree_learn(self, start: int, end: int) -> None:
        """learn()'s range, before its first update: one all_reduce(MAX) of [failed, start, -start, end, -end] - ranks
        that would run different iterations (and so reach different save points and a different last one), an empty
        range (no update and no save point: the upstream final save would be rank 0's alone) or a rank that could not
        pack its range raise together."""
        host, error = self._learn_host, None
        try:
            if int(end) <= int(start):
                raise ValueError(f"learn() runs no iteration ({start}..{end})")
            for slot, value in enumerate((0, int(start), -int(start), int(end), -int(end))):
                host[slot] = value
        except Exception as caught:
            error = caught
            host.zero_()
            host[0] = 1
        word = self._learn_word
        word.copy_(host)
        dist.all_reduce(word, op=dist.ReduceOp.MAX)
        failed, high_start, low_start, high_end, low_end = word.tolist()
        if failed:
            raise RuntimeError("learn()'s range failed on a rank" + (f": {describe(error)}" if error is not None else ""))
        if high_start != -low_start or high_end != -low_end:
            raise RuntimeError(f"The ranks would train different iterations (this rank: {start}..{end}; starts "
                               f"{-low_start}..{high_start}, ends {-low_end}..{high_end}).")

    def agree_end(self, pending: BaseException | None) -> None:
        """learn()'s end: a failure recorded since the last fail-together point (e.g. the last log of a run without a
        save point) raises on every rank together - one all_reduce(MAX) of [failing rank + 1]."""
        host = self._end_host
        host[0] = 0 if pending is None else self.rank + 1
        self._end_word.copy_(host)
        dist.all_reduce(self._end_word, op=dist.ReduceOp.MAX)
        failing = int(self._end_word.tolist()[0])
        if failing:
            raise RuntimeError(f"The run failed on rank {failing - 1} after its last fail-together point"
                               + (f": {describe(pending)}" if pending is not None else "")) from pending

    def rebase(self) -> None:
        """Nothing is replicated: a load installs each rank's own shard (AdjustOnTableRunner.load)."""

    def exchange_load_status(self, status: torch.Tensor) -> tuple[list[int], list[list[int]]]:
        return exchange_load_status(self.device, status)

    def after_load(self) -> None:
        """Every rank loaded its own shard (and agreed): the boundary count restarts."""
        self.updates = 0


__all__ = ["LocalLadderTaskState", "PUBLISH_STATUS_WORDS", "SHARD_DIRECTORY", "SHARD_SCHEMA", "SHARD_STATUS_WORDS",
           "SHARD_VERSION", "digest", "digest_words", "grasp_map", "local_grasp_counts", "local_target_counts",
           "rank_layout", "restore_rng", "rng_state", "rows_path", "run_selection", "sha256_of_words", "shard_path",
           "superseded", "token_word", "word_token"]
