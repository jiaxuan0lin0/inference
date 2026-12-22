from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import time
import torch
import numpy as np
import torch.distributed as dist
from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.core import UID_RANK_MODULUS, ContinuationPoolConfig, endpoint_hold_steps, lexsort, make_uid, uniform_keys
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.sampling import ContinuationStates, EpisodeGroups
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.state_codec import ContinuationStateCodec
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.paired_memory import PairedMemoryCodec, WINDOW_LENGTH_KEY
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.burn_in import BurnIn
from manipulation.tasks.functional_grasping.core.kernels.launch import KernelLaunch
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.record_kernel import (
    COPY_BEST, COUNT_UNRETAINED, ERRORS, FINGERPRINT_QUANTUM, FINISH_FRAME, FINISH_PRE, FINISH_STATES, RECORD_FRAME,
    SPLITMIX)
from manipulation.tasks.functional_grasping.core.scene import physics_draws
from manipulation.tasks.functional_grasping.core.scene.object_catalog import object_catalog
from manipulation.tasks.functional_grasping.core.rl.episode_metrics import MetricTable
from manipulation.tasks.functional_grasping.core.newton.solver_health import counted_episodes, fault_mask
from manipulation.tasks.functional_grasping.stages.adjustontable.ladder import COUNTING_POLICY, START_SOURCE_POOL
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.state_codec import (
    ERROR_COLUMNS, OBJECT_SLOT_KEY, PALM_POSITION_COLUMN)
SOURCES = ('original', 'pool')
# Each rank's file of its pool's rows per save point (ContinuationPool.rows_state; the latest published one kept): named
# from ROWS_FILE_STEM (stages/adjustontable/rank_local.rows_path).
ROWS_FILE_STEM = 'continuation_pool_rows'


class TensorRows:
    """Staged rows, contiguous from row 0: ``cursor`` (a device count) rows in use, ``bound`` a host upper bound of it
    (the appends' batch sizes since the last clear; no host read while it stays within ``capacity``). Every field holds
    one dump row past the rows in use: a masked append writes its unselected rows there. ``grown``: fields allocated for
    the rows the bound allows only (a few times the largest bound so far, at most ``capacity``) instead of all
    ``capacity`` rows - the burn-in windows (~50 KB a row)."""

    def __init__(self, capacity, fields, device, grown=()):
        self.capacity, self.device = (int(capacity), torch.device(device))
        self.grown = frozenset(grown) & set(fields)
        self.data = {name: torch.zeros(1 if name in self.grown else self.capacity + 1, *shape, dtype=dtype,
                                       device=self.device) for name, (shape, dtype) in fields.items()}
        self.cursor = torch.zeros((), dtype=torch.long, device=self.device)
        self.bound = 0

    def _reserve(self, rows):
        """The grown fields hold at least ``rows`` rows and the dump row."""
        for name in self.grown:
            value = self.data[name]
            if len(value) < rows + 1:
                size = min(self.capacity, max(rows, 2 * (len(value) - 1))) + 1
                grown = value.new_zeros((size, *value.shape[1:]))
                grown[:len(value) - 1] = value[:-1]
                self.data[name] = grown

    def __len__(self):
        return int(self.cursor)

    def rows(self):
        """The rows in use (one host read)."""
        return torch.arange(len(self), device=self.device)

    def select(self, rows):
        return {name: value[rows] for name, value in self.data.items()}

    def append_masked(self, batch, mask):
        """The rows of ``batch`` where ``mask`` (k,) bool, after the rows in use, in batch order; no host read. The caller
        keeps ``bound + k`` within ``capacity``."""
        count = len(mask)
        if self.bound + count > self.capacity:
            raise RuntimeError('Replay staging overflow')
        self.bound += count
        self._reserve(self.bound)
        position = self.cursor + torch.cumsum(mask.long(), 0) - 1
        for name, value in batch.items():
            destination = self.data[name]
            rows = torch.where(mask, position, len(destination) - 1)
            destination[rows] = value.to(destination.dtype)
        self.cursor += mask.sum()

    def append(self, batch):
        self.append_masked(batch, torch.ones(len(next(iter(batch.values()))), dtype=torch.bool, device=self.device))

    def clear(self):
        self.cursor.zero_()
        self.bound = 0

class ContinuationPool:
    # v9 (11-11, N8): codec v5 (direction data, H), the stage-11 stored-state gate with the direction condition and R,
    # no terminal frame from C on. v10 (T): the stage-11 gate at the preparation bands; the episode groups' final-band
    # successes. v11 (exp/side-lift-20261115): codec v6 (the stored side-realized bits); the stored-state gates count the
    # configured witnesses (task_state.possession_semantics).
    # exp/hz60-baseline-scale1000-20261117 numbered its own 9: every environment is a training lane; the yields and
    # outcomes count the original and the pool lanes.
    # v12 (the merge of both, 11-17): codec v7 (v6's columns without the target id), both v11's gates and v9's lanes.
    # v13 (11-17): a row passing every on-table gate through stage 11 is bound to the first lift level (12.0; 11.1 since
    # 11-19, next_gates)
    # instead of being deleted.
    # v14 (11-21): a recurrent policy's rows carry the burn-in window (its start memory and length in the frame, its
    # inputs in ``window``), replayed at a restore; the rows live in the run's latest-only rows file, not the checkpoint.
    # v15 (11-22): the 11-22 ladder - a row passing every on-table gate (stages 1-10) is bound to the final stage 11
    # (no stage-11.0 C0 gate); no frame after the episode's first lift-off.
    # v16 (11-25, the in-episode ladder, plan B A6): a recording lane's candidate is its episode's last qualified
    # policy-paid milestone frame (bands 1-10 acknowledged at a boundary; the frame at that boundary, paired with its
    # reward baselines and burn-in window), the best supported frame only when the episode paid none; a row's band is
    # cached at admission (row_bands), its donor's active band kept (donor_band); a restore starts at its own
    # forward-kinematics band; no per-target course, no PASSED rows, no lift-bound class.
    # v17 (11-25, plan B v2): a milestone is a geometric band's 0.2 s hold completed (the frame at its boundary); every
    # row records its candidate type (milestone or fallback), and the audits count the candidates per donor band and
    # type, the milestones the carry (lifted_off) excluded, and the restores per donor band and type.
    # v18 (11-25, plan C, PLAN_C_v2.md 4.5 and appendix R2 (3) / (8)): the ladder's K layout rows. A candidate is a
    # frame whose boundary PAID a row (step_delta_paid > 0; ordinary and terminal frames alike), the best supported frame
    # only when the episode paid none; every row stores THAT frame's donor_h (the donor's confirmed rows after the
    # frame's event; a fallback its capture's) - never the donor's ended h -, and its band (the row a restore climbs) is
    # donor_h + 1 (no cached geometric band); a restore continues the donor (h0 = donor_h: the rows it passed stay passed,
    # unpaid; a final-hold donor restores at the lift row) and installs the recall / K baselines unpaid; the stored
    # errors gain the palm's six-point error m6, and the fallback's score reads the arm's palm metric.
    # v19 (11-26, exp/fr3-b2-merge-20261126 stage 2): rank-local - each rank's pool holds its own objects' targets only,
    # its section saved in the rank's checkpoint shard and its rows in the rank's latest-only rows file (no gather to rank
    # 0, no candidate exchange); a load restores the rows as saved (no merge); the codec (v18) and the rows' identity
    # (layout, row names, palm_points) unchanged.
    # v20 (11-26, exp/fr3-pland-int-20261126: stage 2's v19 + PLAN_D): the ladder layouts with the reference-reachable
    # row and P (B 15 rows, A 24); a candidate is a boundary that paid (one frame
    # however many rows it paid at once), donor_h at most the final hold, so a restore can start at P. 12-02 (codec v33,
    # no C): no frame from B10's confirmation on, so donor_h lies below the final hold.
    # v21 (port-p2d, user 12-18): every always-original training lane records (no recording_envs subset); the staging
    # holds one candidate per recording lane (no candidates_per_update).
    # v22 (port-p2d, user 12-19): the pool's capacity (young_row_reserve): the large fields in an arena allocated at
    # construction, a merge beyond the capacity drops the oldest rows beyond the targets' floors (the rows file's rows
    # unchanged).
    VERSION = 22
    # A reset of at most this many lanes stages its candidates without a host read (_finish_recordings).
    STAGE_MASKED_ROWS = 256
    YIELDS = ('final_successes', 'candidates', 'milestone_candidates', 'staging_rejected', 'admitted')
    # A recurrent policy's burn-in history and replay (burn_in.BurnIn, _allocate_recorder); None for a feed-forward one.
    burn_in = None
    OUTCOMES = ('completed_episodes', 'certified_episodes', 'postcert_table_contact_episodes', 'failed_episodes',
                'failure_candidates', 'failure_unretained_candidates', 'failure_admitted', 'faulted_candidates')

    def __init__(self, env, alg, reset_sampler, configuration):
        self.cfg = ContinuationPoolConfig(**configuration)
        # The endpoint hold in this run's control steps (15 at 60 Hz).
        self.endpoint_hold_steps = endpoint_hold_steps(self.cfg.endpoint_hold_s, float(env.step_dt))
        self.env, self.alg, self.reset_sampler = (env, alg, reset_sampler)
        self.target_ids = tuple(int(t) for t in reset_sampler._selected_target_ids)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.device = torch.device(env.device)
        # The scene's object catalog: a restore checks each row's object slot against the environment's live one.
        self._catalog = object_catalog(env)
        physical = ContinuationStateCodec(env)
        # A recurrent policy's frames carry the actor's and the critic's memory at the start of their burn-in window and
        # the window's inputs (burn_in.py), replayed through the current networks at a restore.
        self.state_codec = PairedMemoryCodec(physical, alg, env.num_envs) if alg.actor.is_recurrent else physical
        # The ladder layout (its K rows, the final-hold row, the row labels) and the arm's palm metric (the fallback
        # score's position column).
        self._set_layout(self.state_codec.tracker)
        self._allocate_recorder()
        window = None if self.burn_in is None else self.burn_in.window_shape
        # The pool's capacity (ContinuationPoolConfig.young_row_reserve, user 12-19): every target's floor and the reserve.
        arena = self.cfg.min_states_per_target * len(self.target_ids) + self.cfg.young_row_reserve
        self.pool = ContinuationStates(self.cfg.states_per_target, self.target_ids, state_width=self.state_codec.width,
                                       arena_rows=arena, window_shape=window, device=self.device)
        # The rows the pool's capacity dropped since the last update's metrics (a device count).
        self._evicted = torch.zeros(1, dtype=torch.float64, device=self.device)
        self._target_index = self.pool.index
        size = len(self._target_index)
        # Rank-local (stage 2 of exp/fr3-b2-merge-20261126): the reset's targets are this rank's own objects' targets
        # (env_cfg.RANK_LOCAL_TARGETS; every target in one process), so every frame, row, count and restore of a target
        # lives on its owner rank alone - no candidate exchange, no ownership election, no reduction. The per-update
        # metrics are this rank's part (after_update; with several ranks the logger merges every rank's on rank 0,
        # merge_metric_parts), padded to the run's largest local target count (``max_local_targets``: the stage
        # runner sets it from the contract's rank-local layout; one process: its own count).
        self.max_local_targets = len(self.target_ids)
        self._metric_part = None
        self._groups_rows = None
        # Several ranks: the PPO boundary merges the rollout's candidates under its guard (merge_rollout from
        # rank_local.LocalLadderTaskState.synchronize, its exact-capture flags in the boundary's reduction), and the
        # algorithm's before_update leaves them alone.
        self.boundary_merge = False
        self.episode_groups = EpisodeGroups(self.target_ids, self.rows, device=self.device)
        n = env.num_envs
        self.kind = torch.zeros(n, dtype=torch.long, device=self.device)
        self.restore_row = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.serial = 0
        self.updates = 0
        self.source_steps = torch.zeros(2, device=self.device)
        self.source_outcomes = torch.zeros(2, 2, device=self.device)
        # The restores' audit: per restore row (donor_h + 1, the row the restored episode climbs) the restores and the
        # restores of milestone rows, this update (the restore's start row is the donor row by construction).
        self._restore_audit = torch.zeros(self.rows, 2, dtype=torch.float64, device=self.device)
        # The candidates' audit (v2 B8 (6)): per donor row (the donor's current row at the frame) the milestone and
        # fallback candidates staged and the paid milestones of recording lanes that the carry (lifted_off) kept out,
        # this update.
        self._candidate_audit = torch.zeros(self.rows, 3, dtype=torch.float64, device=self.device)
        self.timings = defaultdict(float)
        self.pool_metrics = {}
        self._yield_local = torch.zeros(size, len(SOURCES), len(self.YIELDS), dtype=torch.long, device=self.device)
        self._yield_step = torch.zeros_like(self._yield_local)
        self._yield_total = torch.zeros_like(self._yield_local)
        self._outcome_local = torch.zeros(size, len(SOURCES), len(self.OUTCOMES), dtype=torch.long, device=self.device)
        self._outcome_step = torch.zeros_like(self._outcome_local)
        width = next((start for name, _, start, _ in self.state_codec.layout if name.startswith('tracker.')))
        # The fingerprint: the physical state (until 11-24 also the per-episode reference errors, always 0.2 m / pi).
        self._fingerprint_columns = torch.arange(width, device=self.device)
        fields = dict(states=((self.state_codec.width,), torch.float32), errors=((len(ERROR_COLUMNS),), torch.float32), target=((), torch.int64), uid=((), torch.int64), fingerprint=((2,), torch.int64), recorded=((), torch.int64), score=((), torch.float32), donor_h=((), torch.int64), milestone=((), torch.bool), source=((), torch.int64), failed=((), torch.bool))
        if window is not None:
            fields['window'] = (window, torch.float32)
        # One candidate per recording lane and rollout: a lane stages at most one per ended episode, and two recorded
        # episodes ending in one 16-step rollout are rare (_stage drops the excess uniformly, counted as staging_rejected).
        self.candidates = TensorRows(len(self.record_ids), fields, self.device, grown=('window',))
        self._original_reset = env._reset_idx
        env._reset_idx = self.reset
        reset_sampler.continuation_pool = self
        self.state_codec.tracker.continuation_pool = self
        alg.continuation_pool = self

    def _set_layout(self, tracker):
        """The task state's ladder layout (tracker.ladder.layout: K rows, the final-hold row, the row labels and the
        final-hold row's regime level of the stored-possession audit) and its palm metric (``palm_points``: the
        fallback score's position column)."""
        layout = tracker.ladder.layout
        self.rows, self.final_hold_row, self.row_labels = layout.K, layout.final_hold_row, layout.labels()
        self.final_hold_level = layout.rows[layout.final_hold_row - 1].level
        palm_points = tracker.cfg.palm_points
        self._score_position = PALM_POSITION_COLUMN[palm_points]
        # The rows' meaning (their donor_h counts this layout's rows under its counting policy - which rows a frame paid,
        # hence admitted; their scores this palm metric): part of the pool's identity in the checkpoint and the rows file
        # (Codex PLAN_D code review 3, item 3: a rows file admitted under another hold rule is refused).
        # The arm's support rule too (11-30, Codex): arm B counts and pays rows without it, so its frames' donor_h
        # mean something else than arm R's.
        self.ladder_identity = dict(layout=layout.name, rows=list(self.row_labels), palm_points=palm_points,
                                    counting=COUNTING_POLICY, support_rule=bool(tracker.support_rule))

    def _lane_hash(self, ids):
        return ((ids * 2654435761 + self.rank * 97531) % 10000).double() / 10000.0

    def _allocate_recorder(self):
        n = self.env.num_envs
        lanes = torch.arange(n, device=self.device)
        # Every always-original training lane records (user 12-18).
        self.record_ids = (self._lane_hash(lanes) < self.cfg.original_reset_share).nonzero().flatten()
        rows = len(self.record_ids)
        self.record_slot = torch.full((n,), rows, dtype=torch.long, device=self.device)
        self.record_slot[self.record_ids] = torch.arange(rows, device=self.device)
        ring, width = (self.endpoint_hold_steps + 1, self.state_codec.width)
        self.ring_states = torch.zeros(ring, rows + 1, width, device=self.device)
        self.ring_errors = torch.zeros(ring, rows + 1, len(ERROR_COLUMNS), device=self.device)
        self.ring_restorable = torch.zeros(ring, rows + 1, dtype=torch.bool, device=self.device)
        # The confirmed rows h at each ring frame's capture: a fallback frame's donor_h (A15 (4), appendix R2 (3); it is
        # adopted hold steps later, when h may have moved).
        self.ring_h = torch.zeros(ring, rows + 1, dtype=torch.int64, device=self.device)
        self.record_frame = torch.zeros(rows + 1, dtype=torch.long, device=self.device)
        self.record_run = torch.zeros(rows + 1, dtype=torch.long, device=self.device)
        self.record_ready = torch.zeros(rows + 1, dtype=torch.bool, device=self.device)
        self.best_states = torch.zeros(rows + 1, width, device=self.device)
        self.best_errors = torch.zeros(rows + 1, len(ERROR_COLUMNS), device=self.device)
        self.best_score = torch.full((rows + 1,), torch.inf, device=self.device)
        # The score's weights on the device (a host tuple per call would copy and synchronize at every scored frame).
        self._score_weights = torch.tensor(self.SCORE_WEIGHTS, dtype=self.best_score.dtype, device=self.device)
        # Whether a lane's best slot holds a policy-paid milestone frame of its episode (A6: the last qualified one wins;
        # the best supported frame only fills it while the episode paid none), and the donor's h at THAT frame.
        self.best_milestone = torch.zeros(rows + 1, dtype=torch.bool, device=self.device)
        self.best_h = torch.zeros(rows + 1, dtype=torch.int64, device=self.device)
        # The recording lanes' burn-in history (a recurrent policy; burn_in.py): their per-step network inputs, the h/c
        # of their last rollout boundaries and their best frames' windows.
        self.burn_in = None
        if isinstance(self.state_codec, PairedMemoryCodec):
            self.burn_in = BurnIn(self.state_codec.models, self.alg.storage.observations[0], self.record_ids,
                                  steps=self.cfg.burn_in_steps, cadence=self.alg.storage.num_transitions_per_env,
                                  hold=self.endpoint_hold_steps, env=self.env)
            self.state_codec.burn_in, self.state_codec.record_slot = self.burn_in, self.record_slot
        self._bind_record_kernel()

    def _bind_record_kernel(self):
        """The frame bookkeeping (record_kernel) on the recorder's buffers: its launches, each ring frame's non-finite
        column count (its capture's; the finiteness test of a decided fallback), the window length's column (-1: no
        burn-in) and the per-lane outputs (sliced to the lanes of a call)."""
        n = self.env.num_envs
        self.ring_nonfinite = torch.zeros(self.ring_states.shape[:2], dtype=torch.int32, device=self.device)
        self._record_launch = KernelLaunch(RECORD_FRAME, self.device)
        self._copy_launch = KernelLaunch(COPY_BEST, self.device)
        self._window_column = -1
        windows = (torch.zeros(1, dtype=torch.long, device=self.device),) * 3
        if self.burn_in is not None:
            self._window_column = self.state_codec.columns[WINDOW_LENGTH_KEY].start
            windows = (self.burn_in.episode_start, self.burn_in.best_start, self.burn_in.best_length)
        self._windows = windows
        empty = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype, device=self.device)  # noqa: E731
        self._frame_out = (empty(n, dtype=torch.long), empty(n, dtype=torch.long), empty(n, dtype=torch.int32),
                           empty(n, ERRORS, dtype=torch.float32), empty(n, dtype=torch.bool),
                           empty(n, dtype=torch.float32), empty(n, dtype=torch.bool))
        # An ending episode's candidate (_finish_recordings): the lanes' slots and recordable flags, the candidate's values
        # and fingerprint; the fingerprint's splitmix constants (core.condition_keys) and quantum inverse.
        self._finish_pre_launch = KernelLaunch(FINISH_PRE, self.device)
        self._finish_launch = KernelLaunch(FINISH_FRAME, self.device)
        self._finish_states_launch = KernelLaunch(FINISH_STATES, self.device)
        self._unretained_launch = KernelLaunch(COUNT_UNRETAINED, self.device)
        self._finish_pre_out = (empty(n, dtype=torch.long), empty(n, dtype=torch.bool))
        self._finish_out = (empty(n, dtype=torch.bool), empty(n, dtype=torch.bool), empty(n, ERRORS, dtype=torch.float32),
                            empty(n, dtype=torch.float32), empty(n, dtype=torch.long), empty(n, dtype=torch.bool),
                            empty(n, dtype=torch.bool), empty(n, dtype=torch.long), empty(n, 2, dtype=torch.long))
        self._no_milestone = empty(n, dtype=torch.bool)
        self._splitmix = torch.tensor(np.array(SPLITMIX, dtype=np.uint64).view(np.int64), device=self.device)
        self._quantum_inverse = float(np.float32(1.0) / np.float32(FINGERPRINT_QUANTUM))

    @contextmanager
    def _timed(self, name):
        """The host time of the block (no device synchronization: GPU work it queued may finish later)."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] += time.perf_counter() - start

    def _new_uids(self, count):
        first = self.serial + 1
        self.serial += count
        return make_uid(torch.arange(first, first + count, dtype=torch.int64, device=self.device), self.rank)

    def _count_yield(self, name, targets, sources, mask):
        slots = self._target_index.slots(targets.long())
        index = (slots.clamp_min(0) * len(SOURCES) + sources.long()) * len(self.YIELDS) + self.YIELDS.index(name)
        self._yield_local.view(-1).index_add_(0, index, (mask & (slots >= 0)).long())

    def _count_outcome(self, name, targets, sources, mask):
        slots = self._target_index.slots(targets.long())
        index = (slots.clamp_min(0) * len(SOURCES) + sources.long()) * len(self.OUTCOMES) + self.OUTCOMES.index(name)
        self._outcome_local.view(-1).index_add_(0, index, (mask & (slots >= 0)).long())

    def _count_episode_outcomes(self, tracker, ids, source, completed):
        target = tracker.episode_goal_index[ids]
        self._count_outcome('completed_episodes', target, source, completed)
        self._count_outcome('certified_episodes', target, source, completed & tracker.lifecycle.prelift_latched[ids])
        self._count_outcome('postcert_table_contact_episodes', target, source, completed & (tracker.post_lift_object_table_contact[ids] | tracker.post_lift_hand_table_contact[ids]))
        self._count_outcome('failed_episodes', target, source, completed & tracker.ladder.ended_failed[ids])


    def _begin_rollout(self):
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                if torch.cuda.mem_get_info(self.device)[0] < 1 << 30:
                    torch.cuda.empty_cache()

    # A frame's score (the best supported fallback's order, a row's diagnostic): the palm position by the arm's palm
    # metric (the wrist or m6, appendix R2 (8)), the palm rotation and the worst pad's way and angle (codec.errors) at
    # the palm's weights (record_kernel). One finiteness test admits every candidate kind (milestone, terminal and
    # fallback frames) before it may replace a lane's candidate and its burn-in window: a finite stored state, all five
    # stored errors and the score (Codex round 3 item 2: row 0 and arm A's palm rows pass with NaN pad errors - such a
    # frame must not overwrite a valid earlier candidate only to be dropped at the merge).
    SCORE_WEIGHTS = (100.0, 5.0, 100.0, 5.0)

    def _milestone(self, ids):
        """(k,) whether these lanes' latest control boundary paid a row up to the final-hold row without a failure (the
        ladder's step fields; plan C 4.5: a row the start passes or a restore inherits is no candidate; layout T: nor a
        row passed unpaid - A0 held from the start, the anchors -, Codex round 5; the rows paid for the first time, since
        12-07 the step payment also pays the hold steps before a confirmation)."""
        ladder = self.state_codec.tracker.ladder
        return ((ladder.step_fresh_paid[ids] > 0) & (ladder.h[ids] <= self.final_hold_row)
                & ~ladder.step_failed[ids])

    def _record_frames(self, ids, slots, active, milestone):
        """One pre-step frame of the recording lanes: the ring and the best supported fallback (decided ``hold`` steps
        after its capture, while the episode holds no milestone frame), and - where ``milestone`` - this frame itself
        as the lane's candidate (the boundary state of a paid milestone, after the rewards settled it: the next act's
        pre-step frame, its window ending before this act's observation). A milestone frame's donor_h is this frame's,
        an adopted fallback's its own capture's; the decided frame's window starts at the episode's frame index after
        its start, a milestone's at this act's observation index (begin_step has counted it).

        Three launches: the capture writes each lane's frame into its ring page, record_kernel.RECORD_FRAME keeps the
        books of every lane and COPY_BEST copies the adopted frames into the best slots (the torch steps' semantics and
        bits; record_kernel). Returns (ring page, errors, paid, the frame's score, its finiteness test) per lane, views
        of buffers the next call overwrites."""
        codec, k = self.state_codec, len(ids)
        codec.capture(ids, into=(self.ring_states, slots, self.record_frame, self.endpoint_hold_steps + 1))
        fields = codec.frame_fields()
        out = tuple(buffer[:k] for buffer in self._frame_out)
        self._record_launch(k, (
            ids, slots, active, milestone, self.endpoint_hold_steps, codec.captured_nonfinite, *fields[:5],
            self._score_position, self._score_weights, *fields[5:], self.ring_states, self._window_column,
            *self._windows, self.record_frame, self.record_run, self.ring_errors, self.ring_restorable, self.ring_h,
            self.ring_nonfinite, self.best_errors, self.best_score, self.best_h, self.best_milestone, *out))
        ring, past, choice, errors, paid, frame_score, frame_ok = out
        self._copy_launch((k, self.ring_states.shape[-1]), (slots, ring, past, choice, self.ring_states,
                                                             self.best_states))
        return (ring, errors, paid, frame_score, frame_ok)

    def record_step(self):
        if self.alg.storage.step == 0:
            self._begin_rollout()
        pool = self.kind.sum()
        self.source_steps += torch.stack((self.kind.shape[0] - pool, pool)).float()
        rows = len(self.record_ids)
        slots = torch.arange(rows, device=self.device)
        # No frame from B10's confirmation on (the lift's rise is bound there and is no codec column; until 12-02 from
        # C on), none after the episode's first lift-off (the carry: no stored state is airborne) or while LIFTED.
        burn_in = self.burn_in
        if burn_in is not None:
            burn_in.begin_step(self.alg.transition.hidden_states, self.alg.storage.step == 0)
        ids = self.record_ids
        milestone = self._milestone(ids)
        ready = self.record_ready[:rows]
        self._count_carried(ids, ready & milestone & (self.record_frame[slots] >= 1))
        paid = self._record_frames(ids, slots, ready & self._frame_allowed(ids), milestone)[2]
        self._count_yield('milestone_candidates', self.state_codec.tracker.episode_goal_index[ids],
                          torch.zeros_like(ids), paid)
        if burn_in is not None:
            # This act's observation (as PPO stores it) after the frames paired with the memory before it.
            burn_in.push(self.alg.transition.observations)

    def _count_carried(self, ids, milestone):
        """Audit the paid ``milestone`` frames (k,) of these recording lanes that the carry excludes (lifted_off), at
        their current row."""
        tracker = self.state_codec.tracker
        row = tracker.ladder.band[ids] - 1
        self._candidate_audit[:, 2].index_add_(0, row, (milestone & tracker.lift.lifted_off[ids]).to(torch.float64))

    def _frame_allowed(self, ids):
        """(k,) whether these episodes' current state may be recorded: before B10's confirmation (h below the final-hold
        row: the lift has not started - its rise is bound there, so a restore never starts in the lift; h never falls
        back below a lift row, so a resting post-B10 frame stays out; until 12-02 before the episode's first C, Codex
        review 3 #2), not after the first lift-off and not while the return / drop charge's LIFTED latch is set (the
        lift state restarts at a restore: lift.py)."""
        tracker = self.state_codec.tracker
        lift = tracker.lift
        return (tracker.ladder.h[ids] < self.final_hold_row) & ~(lift.lifted_off[ids] | lift.lifted[ids])

    def _success(self, ids):
        """The ending episodes' final success (the strict row confirmed without a failure; the ladder's snapshot), never
        an episode the solver fault ended (core/newton/solver_health.py: no outcome)."""
        return self.state_codec.tracker.ladder.ended_final[ids] & counted_episodes(self.env, ids)

    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # The pool's statistics and recordings: the ending episodes (masks, no host read; the recording lanes record:
        # record_slot).
        success = self._success(ids)
        completed = counted_episodes(self.env, ids)
        tracker = self.state_codec.tracker
        source = self.kind[ids]
        self._count_yield('final_successes', tracker.episode_goal_index[ids], source, success)
        self._count_episode_outcomes(tracker, ids, source, completed)
        self._record_episode_groups(ids, source, success, completed)
        self.source_outcomes.index_add_(0, source, torch.stack((completed, success), -1).float())
        terminal = self.state_codec.terminal_frames() if isinstance(self.state_codec, PairedMemoryCodec) else nullcontext()
        with self._timed('finish_recordings'), terminal:
            self._finish_recordings(ids)
        self._original_reset(env_ids)
        with self._timed('restore'):
            self._apply_restores(ids)
        slots = self.record_slot[ids]
        fill_rows(self.record_frame, slots, 0)
        fill_rows(self.record_run, slots, 0)
        fill_rows(self.best_score, slots, torch.inf)
        fill_rows(self.best_milestone, slots, False)
        fill_rows(self.record_ready, slots, True)
        self.record_ready[-1:].fill_(False)
        if self.burn_in is not None:
            self.burn_in.begin_episodes(slots)

    def _record_episode_groups(self, ids, source, success, completed):
        tracker = self.state_codec.tracker
        ladder = tracker.ladder
        # The ended episode's current row's limits (the reset event has not rebound the lanes yet).
        limits = torch.stack((tracker.episode_position_tolerance_m[ids], tracker.episode_rotation_tolerance_rad[ids],
                              tracker.episode_node_position_tolerance_m[ids],
                              tracker.episode_node_rotation_tolerance_rad[ids]), -1)
        self.episode_groups.add(tracker.episode_goal_index[ids], ladder.ended_h0[ids], source,
                                self.state_codec.errors(ids), limits, success, tracker.ended_fixed_final[ids],
                                self.env.episode_length_buf[ids], ladder.ended_h[ids], ladder.ended_paid[ids],
                                mask=completed)

    def _finish_recordings(self, ids):
        """Stage the ending episodes' candidates (``ids`` (k,) the resetting lanes; a lane that does not record maps to
        the dummy slot, never ready): masks over all k, no host read (_stage).

        record_kernel's launches (the torch steps' semantics and bits): FINISH_PRE the lanes' slots and whether the
        ending step's frame may be recorded (_frame_allowed); the frame's bookkeeping (_record_frames); FINISH_FRAME the
        candidate - the ending step's own frame (after its act's observation) when this very boundary paid a qualified
        milestone (A6 / A14 (1): its window ends at step + 1; its donor_h this boundary's h), else the lane's best slot
        (the episode's last milestone frame or, without one, its best supported frame, each with its own frame's donor_h;
        appendix R2 (3): never the episode's ended h) - its validity, flags, fingerprint and counts: the carried
        milestones (_count_carried), no candidate of an episode the solver fault ended (its frames before the fault may
        already diverge: counted as faulted_candidates, then dropped), the candidates, the milestone candidates, the
        candidate audit per donor row and the failure candidates ("the donor later failed" - its episode ended in a
        failure termination -, not "the candidate frame is unsafe": no unsafe frame is recorded, codec.restorable; a
        pure time-out is no failure); FINISH_STATES the candidate's states; COUNT_UNRETAINED a failed donor's candidate
        without reference possession at the final-hold row's witnesses (the only stored hold gate)."""
        k = len(ids)
        tracker = self.state_codec.tracker
        ladder, lift = tracker.ladder, tracker.lift
        slots, active = (buffer[:k] for buffer in self._finish_pre_out)
        self._finish_pre_launch(k, (ids, self.record_slot, self.record_ready, ladder.h, lift.lifted_off, lift.lifted,
                                    self.final_hold_row, slots, active))
        ring, terminal_errors, _, terminal_score, admissible = self._record_frames(ids, slots, active,
                                                                                 self._no_milestone[:k])
        out = tuple(buffer[:k] for buffer in self._finish_out)
        index = self._target_index
        self._finish_launch(k, (
            ids, slots, ring, terminal_errors, terminal_score, admissible, self.record_ready, self.record_frame,
            self.ring_restorable, self.ring_states, self.best_states, self.best_errors, self.best_score, self.best_h,
            self.best_milestone, ladder.h, ladder.band, ladder.step_fresh_paid, ladder.step_failed, ladder.ended_target,
            ladder.ended_failed, lift.lifted_off, lift.lifted, tracker.episode_goal_index, fault_mask(self.env),
            index._sorted_labels, index._sorted_slots, self.final_hold_row, self.rows, self._yield_local.view(-1),
            self._outcome_local.view(-1), self._candidate_audit, len(SOURCES), len(self.YIELDS), len(self.OUTCOMES),
            self.YIELDS.index('candidates'), self.YIELDS.index('milestone_candidates'),
            self.OUTCOMES.index('faulted_candidates'), self.OUTCOMES.index('failure_candidates'),
            len(self._fingerprint_columns), self._quantum_inverse, self._splitmix, *out))
        terminal_frame, valid, errors, score, donor_h, milestone_row, failed, target, fingerprint = out
        states = torch.empty(k, self.ring_states.shape[-1], device=self.device)    # the staged rows copy it
        self._finish_states_launch((k, states.shape[1]), (terminal_frame, ring, slots, self.ring_states,
                                                          self.best_states, states))
        retained = self.state_codec.stored_possession(states, target, torch.full_like(score, self.final_hold_level))
        self._unretained_launch(k, (target, failed, retained, index._sorted_labels, index._sorted_slots,
                                    self._outcome_local.view(-1), len(SOURCES), len(self.OUTCOMES),
                                    self.OUTCOMES.index('failure_unretained_candidates')))
        # A reset of at most STAGE_MASKED_ROWS lanes whose rows fit the staging's host bound stages every lane's row
        # masked at the device cursor (no host read; unused uids leave gaps); otherwise the valid rows are selected first
        # (one host read) and only theirs are built - the windows are ~50 KB a row.
        masked = k <= self.STAGE_MASKED_ROWS and self.candidates.bound + k <= self.candidates.capacity
        keep = slice(None) if masked else valid.nonzero().flatten()
        states = states[keep]
        count = len(states)
        batch = dict(states=states, errors=errors[keep], target=target[keep], uid=self._new_uids(count),
                     fingerprint=fingerprint[keep],
                     recorded=torch.full((count,), self.updates, dtype=torch.long, device=self.device),
                     score=score[keep], donor_h=donor_h[keep], milestone=milestone_row[keep],
                     source=torch.zeros_like(target[keep]), failed=failed[keep])
        if self.burn_in is not None:
            # The candidate's burn-in window: the terminal frame's ends after this act's observation, a best slot's
            # (milestone or fallback) was kept when it was adopted.
            batch['window'] = self.burn_in.windows(slots[keep], self.state_codec.window_length(states),
                                                   ~terminal_frame[keep])
        if masked:
            self.candidates.append_masked(batch, valid)
        else:
            self._stage(batch)

    def _stage(self, batch):
        """The rows of ``batch`` after the staged ones (the staging's bound set to its exact count, a host read); past
        the capacity the lowest uid hashes of both are kept, the excess counted as staging_rejected."""
        self.candidates.bound = len(self.candidates)
        if self.candidates.bound + len(batch['uid']) <= self.candidates.capacity:
            self.candidates.append(batch)
            return
        staged = self.candidates.select(self.candidates.rows())
        union = {name: torch.cat((staged[name], batch[name].to(staged[name].dtype))) for name in staged}
        order = lexsort(uniform_keys(union['uid']))
        kept, dropped = (order[:self.candidates.capacity], order[self.candidates.capacity:])
        self._count_yield('staging_rejected', union['target'][dropped], union['source'][dropped], torch.ones_like(dropped))
        self.candidates.clear()
        self.candidates.append({name: value[kept] for name, value in union.items()})

    def plan_reset(self, ids, targets):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        targets = torch.as_tensor(targets, device=self.device, dtype=torch.long)
        continuation = (self._lane_hash(ids) >= self.cfg.original_reset_share) & (targets > 0)
        rows = self.pool.sample(targets)
        use = continuation & (rows >= 0)
        self.restore_row[ids] = torch.where(use, rows, torch.full_like(rows, -1))
        self.kind[ids] = use.long()

    def _apply_restores(self, ids):
        rows = self.restore_row[ids]
        restore = rows >= 0
        # A recurrent policy's rows also bring their burn-in window lengths to the host in the same transfer (the
        # packed replay needs them there; every window holds at least one step).
        carry = restore
        if self.burn_in is not None and len(self.pool):
            length = self.pool.gather('states', rows.clamp_min(0), self.state_codec.columns[WINDOW_LENGTH_KEY].start)
            carry = torch.where(restore, length, 0.0)
        # Codex final review #10: a native episode whose environment holds a donor's physics (an earlier restore) gets
        # the environment's own startup draws back. The reset's one host transfer brings the carry (in place of the
        # nonzero's synchronization) and whether any environment reverts (the model is written only then).
        donors = physics_draws.donors(self.env)
        revert = torch.zeros_like(restore) if donors is None else ~restore & donors[ids]
        host = torch.stack((carry.to(torch.float32), revert.to(torch.float32))).cpu()
        carry = host[0].to(carry.dtype)
        reverting = bool(host[1].any())
        if reverting:
            physics_draws.revert(self.env, ids, revert)
        chosen = (carry > 0).nonzero().flatten()
        if not chosen.numel():
            if reverting:
                physics_draws.write(self.env, ids)
            return
        lengths = carry[chosen].long()
        # From pinned memory without a synchronization (a pageable copy would wait for the stream).
        chosen = chosen.pin_memory().to(ids.device, non_blocking=True)
        selected, rows = (ids[chosen], rows[chosen])
        states = self.pool.gather('states', rows)
        tracker = self.state_codec.tracker
        # The rows' exact int64 targets (the float state carries no id). plan_reset drew each row among the rows of
        # the target the reset had just given the episode: a row of another target is refused before anything moves.
        targets = self.pool.target[rows]
        require(targets == tracker.episode_goal_index[selected], RuntimeError,
                'A continuation-pool row would restore into an episode of another target')
        # The rows' object (codec v37): the configured catalog slot the environment held at the capture (never written
        # back) is the one the reset's swap installed for the episode's target.
        slot = self.state_codec.columns[OBJECT_SLOT_KEY].start
        require(states[:, slot] == self._catalog.global_env_object_index[selected].to(states.dtype), RuntimeError,
                'A continuation-pool row would restore into an environment holding another object')
        if self.burn_in is None:
            self.state_codec.restore(selected, states)
        else:
            self.state_codec.restore(selected, states, self.pool.gather('window', rows), lengths)
        # The reverts' and the restores' physics records into the simulator in one pass.
        physics_draws.write(self.env, ids if reverting else selected)
        # The restored episode keeps its own lift command H (the actor read it all along); the native start drew one.
        self.state_codec.restore_lift_command(selected, states)
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        # A new 15 s practice episode continuing the donor (plan C 3.3): h0 = the frame's donor_h - every row the donor
        # passed stays passed and is not paid again; a donor lies below B10's confirmation (_frame_allowed), so a
        # restore never starts in the lift -, bound before the node terms and the best-so-far install below read the
        # row.
        donor_h = self.pool.donor_h[rows]
        tracker.start_ladder(selected, START_SOURCE_POOL, donor_h=donor_h)
        tracker.refresh_target_cache(selected)
        # The restored pose's clearance and seated depth (the critic and the install read them before the first tick).
        tracker.refresh_seated(selected)
        # The best-so-far ledger (best_progress.py): the restored state's values as the episode's bests, unpaid; a state
        # the codec cannot support stays pending (its first boundary's values, unpaid).
        ledger = tracker.best_progress
        if ledger is not None:
            ledger.install(selected, self.state_codec.progress_supported(selected))
        # The audit: per restore row (donor_h + 1) the restores and their milestone rows.
        row = (donor_h + 1).clamp_max(self.rows) - 1
        milestone = self.pool.milestone[rows].to(self._restore_audit.dtype)
        self._restore_audit.index_add_(0, row, torch.stack((torch.ones_like(milestone), milestone), -1))
        fill_rows(self.restore_row, selected, -1)

    def _merge_pool(self, candidates):
        with self._timed('merge'):
            admitted = self.pool.merge(candidates, update=self.updates, max_age=self.cfg.max_state_age_updates,
                                       min_rows=self.cfg.min_states_per_target)
        # The rows the pool's capacity dropped (user 12-19; logged with the update's metrics).
        if self.pool.evicted:
            self._evicted.add_(self.pool.evicted)
        return admitted

    def before_update(self):
        """The algorithm's before-update hook: the rollout's candidates merged (merge_rollout) - unless the PPO boundary
        merges them (``boundary_merge``, several ranks)."""
        if not self.boundary_merge:
            self.merge_rollout()

    def capture_failed(self):
        """Whether a state captured since construction lost an integer field to float32 (a device bool, no host read;
        the codec's check_exact_capture raises its error)."""
        return self.state_codec.capture_failed()

    def merge_rollout(self, check_capture=True):
        """The rollout's candidates into the pool. ``check_capture``: every state captured since the last merge checked
        before any of them can enter the pool (check_exact_capture, a host read); the PPO boundary of several ranks
        passes False and reduces capture_failed() with its own failure word instead - a capture failure raises there on
        every rank, before any later use of the pool."""
        if check_capture:
            self.state_codec.check_exact_capture()
        # This rank's own frames (every frame is of a target it owns: no exchange).
        candidates = self.candidates.select(self.candidates.rows())
        self._yield_step.copy_(self._yield_local)
        self._outcome_step.copy_(self._outcome_local)
        self._yield_local.zero_()
        self._outcome_local.zero_()
        self.candidates.clear()
        admitted = self._merge_pool(candidates)
        slots = self._target_index.slots(candidates['target'])
        row = slots.clamp_min(0) * len(SOURCES) + candidates['source']
        self._yield_step.view(-1).index_add_(0, row * len(self.YIELDS) + self.YIELDS.index('admitted'), admitted.long())
        self._outcome_step.view(-1).index_add_(0, row * len(self.OUTCOMES) + self.OUTCOMES.index('failure_admitted'), (admitted & candidates['failed']).long())
        self._yield_total += self._yield_step
        # This update's finished episodes' group rows (device; reduced on the host with the update's metric transfer).
        self._groups_rows = self.episode_groups.take()

    def _target_table_layout(self):
        """The per-target table's columns (heads, tails: the tags continuation_pool_pool/<id>/states, mean_band,
        best_band (a row's band: donor_h + 1, the ladder row a restore climbs), mean_age, ...,
        continuation_pool_yield[_total]/<id>/<source>/<yield>, continuation_pool_outcome/<id>/<source>/<outcome>) in
        after_update's column order. Built once (fixed sets)."""
        layout = getattr(self, '_table_layout', None)
        if layout is None:
            columns = [('continuation_pool_pool', name) for name in ('states', 'mean_band', 'best_band', 'mean_age')]
            for head, names in (('continuation_pool_yield', self.YIELDS), ('continuation_pool_yield_total', self.YIELDS),
                                ('continuation_pool_outcome', self.OUTCOMES)):
                columns += [(head, f'{source}/{name}') for source in SOURCES for name in names]
            layout = self._table_layout = tuple(tuple(column) for column in zip(*columns))
        return layout

    def after_update(self):
        """The update's pool metrics. One process: returned (merge_metric_parts of this rank's part, one host transfer).
        Several ranks: this rank's part stays on the device for the logger (take_metric_device_part: the stage runner
        moves it to the host with the sampler's part in one transfer), which gathers every rank's to rank 0 and merges
        them there; nothing is returned here."""
        self.updates += 1
        if self.world_size > 1:
            # Built by the log's guarded provider (take_metric_device_part), where a failure reaches every rank.
            self._metric_part = True
            return {}
        values, finish = self._update_device_part()
        return self.merge_metric_parts([finish(values.cpu().numpy())])

    def metric_schema(self):
        """The fixed layout of this rank's metric part (rank 0 decodes every rank's with its own): the per-target
        table's columns, the sources, the scalars' width and the episode-group cells' span and width."""
        return (self._target_table_layout(), SOURCES, self.YIELDS, self.OUTCOMES, self.rows,
                self.episode_groups.SPAN, EpisodeGroups.WIDTH)

    def _update_device_part(self):
        """This rank's part of the update's pool metrics (the rank-local log's per-target block) as (one float64 device
        vector, its host decoder): the decoder turns the vector's host copy into ``targets`` (P,) int64 the local target
        ids in the pool's slot order, -1 beyond them, and ``table`` (P, columns) float64 the raw per-target sums (rows,
        band sum, best band, age sum, then the yields, totals and outcomes) - fixed shapes for the run (P: its largest
        local target count) -, ``scalars`` the source steps, the source outcomes and the restore / candidate audit
        (fixed), ``groups`` the episode groups' sparse cells {"cells": (n,) keys, "sums": (n, WIDTH)}
        (EpisodeGroups.reduce: only the (target, h0, source) cells with episodes, n at most this update's endings - a
        fixed field layout of varying length), and the timings. No host synchronization here."""
        padded = self.max_local_targets
        steps, outcomes = (self.source_steps.clone(), self.source_outcomes.clone())
        audit = torch.cat((self._restore_audit, self._candidate_audit), -1)
        self.source_steps.zero_()
        self.source_outcomes.zero_()
        self._restore_audit.zero_()
        self._candidate_audit.zero_()
        size = len(self.pool.count)
        pool = self.pool
        pool_slots = self._target_index.slots(pool.target)
        age = (self.updates - pool.recorded).double()
        band = (pool.donor_h + 1).double()
        sums = torch.zeros(size, 3, dtype=torch.float64, device=self.device).index_add_(
            0, pool_slots, torch.stack((torch.ones_like(age), band, age), -1))
        best = torch.zeros(size, dtype=torch.float64, device=self.device).scatter_reduce(
            0, pool_slots, band, reduce='amax')
        table = torch.cat((sums[:, :2], best[:, None], sums[:, 2:], self._yield_step.flatten(1).double(),
                           self._yield_total.flatten(1).double(), self._outcome_step.flatten(1).double()), -1)
        padded_table = table.new_zeros(padded, table.shape[1])
        padded_table[:size] = table
        keys, values = self._groups_rows if self._groups_rows is not None else self.episode_groups.take()
        self._groups_rows = None
        evicted = self._evicted.clone()
        self._evicted.zero_()
        scalars = torch.cat((steps.double(), outcomes.double().flatten(), audit.flatten(), evicted))
        # The group keys travel as float64 (exact: below 2^53).
        device = torch.cat((padded_table.flatten(), scalars, keys.double(), values.flatten()))
        cut = np.cumsum((padded_table.numel(), scalars.numel(), len(keys)))
        width = padded_table.shape[1]
        timings = dict(self.timings)
        self.timings.clear()
        target_ids = self._target_index.target_ids

        def finish(host):
            cells, group_sums = EpisodeGroups.reduce(host[cut[1]:cut[2]].astype(np.int64), host[cut[2]:])
            targets = np.full(padded, -1, dtype=np.int64)
            targets[:size] = target_ids
            return dict(targets=targets, table=host[:cut[0]].reshape(padded, width), scalars=host[cut[0]:cut[1]],
                        groups=dict(cells=cells, sums=group_sums), timings=timings)

        return device, finish

    def take_metric_device_part(self):
        """This rank's part of the last update's pool metrics (after_update, several ranks) as (device vector, host
        decoder), built here - inside the log's guard - once; None before the first update or when taken already."""
        pending, self._metric_part = self._metric_part, None
        return self._update_device_part() if pending else None

    def merge_metric_parts(self, parts):
        """The run's pool metrics of an update from every rank's part (_update_device_part; rank order): the per-target table
        over every rank's own targets in ascending id order (each target on its owner alone), the sums and the audit
        summed, the source shares from the summed steps, the slowest rank's timings and the episode groups' table -
        the metrics one process over every target logs."""
        targets = np.concatenate([part['targets'] for part in parts])
        raw = np.concatenate([part['table'] for part in parts])
        present = targets >= 0
        order = np.argsort(targets[present], kind='stable')
        ids, raw = targets[present][order], raw[present][order]
        count, band_sum, best, age_sum = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        values = np.concatenate((np.stack((count, band_sum / np.maximum(count, 1.0), best,
                                           age_sum / np.maximum(count, 1.0)), -1), raw[:, 4:]), -1)
        heads, tails = self._target_table_layout()
        scalars = sum(part['scalars'] for part in parts)
        steps, outcomes, audit, evicted = np.split(scalars, np.cumsum((len(SOURCES), 2 * len(SOURCES), 5 * self.rows)))
        fractions = steps / max(float(steps.sum()), 1.0)
        metrics = dict(continuation_pool_pool_states=float(count.sum()),
                       continuation_pool_capacity_evicted=float(evicted[0]),
                       continuation_pool_targets=MetricTable(rows=ids.astype(np.str_), heads=heads, tails=tails,
                                                             values=values))
        for name, fraction, (episodes, successes) in zip(SOURCES, fractions.tolist(), outcomes.reshape(-1, 2).tolist()):
            metrics[f'continuation_pool_source_{name}'] = fraction
            metrics[f'continuation_pool_outcomes/{name}/episodes'] = episodes
            if episodes:
                metrics[f'continuation_pool_outcomes/{name}/success'] = successes / episodes
        # Per restore row (donor_h + 1): the restores and their milestone share; per donor row the candidates staged by
        # type and the paid milestones the carry kept out.
        for label, (restores, milestone_restores, milestones, fallbacks, carried) in zip(
                self.row_labels, audit.reshape(self.rows, 5).tolist(), strict=True):
            if restores:
                metrics[f'continuation_pool_restore/row_{label}/restores'] = restores
                metrics[f'continuation_pool_restore/row_{label}/milestone_share'] = milestone_restores / restores
            for name, value in (('milestone', milestones), ('fallback', fallbacks), ('carry_excluded', carried)):
                if value:
                    metrics[f'continuation_pool_candidates/row_{label}/{name}'] = value
        timings = {}
        for part in parts:
            for name, value in part['timings'].items():
                timings[name] = max(timings.get(name, 0.0), value)
        metrics.update({f'continuation_pool_time/{name}': value for name, value in timings.items()})
        metrics.update(self.episode_groups.metrics([(part['targets'], part['groups']['cells'], part['groups']['sums'])
                                                    for part in parts]))
        return metrics

    def memory_contract(self):
        """How a restored frame gets its LSTM memory (the training contract): burned in through the current networks
        (burn_in.py), or none (a feed-forward policy); the rows' persistence."""
        memory = None if self.burn_in is None else self.burn_in.contract()
        return {"burn_in": memory,
                "rows": f"per_rank_{ROWS_FILE_STEM}_file_per_save_point_in_rank_shards_latest_published_kept"}

    def state_dict(self):
        """This rank's pool section - everything but the rows (user 11-21: with the burn-in windows the pool is several
        GB, kept out of every checkpoint file): the rows' reference - the update they belong to and their count - and
        the counters, over this rank's own targets. The stage runner writes it into the rank's checkpoint shard and the
        rows into the rank's latest-only rows file (rows_state)."""
        uid = self.pool.uid
        serial = self.serial
        if len(uid):
            serial = max(serial, int(uid.max()) // UID_RANK_MODULUS)
        return dict(version=self.VERSION, config={**asdict(self.cfg)}, target_ids=list(self.target_ids),
                    ladder=dict(self.ladder_identity),
                    simulator=self.state_codec.state_dict(),
                    rows=dict(update=self.updates, count=len(uid)), serial=serial,
                    updates=self.updates, yield_total=self._yield_total.cpu().clone())

    def rows_state(self):
        """The rank's rows file content: its own pool rows with the identity of the layout they hold."""
        return dict(version=self.VERSION, update=self.updates, target_ids=list(self.target_ids),
                    ladder=dict(self.ladder_identity),
                    simulator=self.state_codec.state_dict(), pool=self.pool.state_dict())

    def validate_rows_state(self, saved, rows):
        """Whether ``rows`` (a rows file's content) holds the rows ``saved`` (a checkpoint's pool section) refers to;
        raises if they do but their layout differs from this run's."""
        reference = saved['rows']
        if rows is None or rows.get('update') != reference['update'] or len(rows['pool']['uid']) != reference['count']:
            return False
        if (rows.get('version') != self.VERSION or tuple(rows.get('target_ids', ())) != self.target_ids
                or rows.get('ladder') != self.ladder_identity):
            raise ValueError('Incompatible continuation-pool rows file')
        self.state_codec.validate_state_dict(rows['simulator'])
        self.pool.validate_rows(rows['pool'], self.rank)
        if self.burn_in is not None and len(rows['pool']['uid']):
            # A recurrent row's burn-in window length (the packed replay's): an integer in [1, the window's length] (a
            # zero length would skip the row's restore and keep the lane's physics as they were).
            length = rows['pool']['states'][:, self.state_codec.columns[WINDOW_LENGTH_KEY].start].double()
            if not bool((torch.isfinite(length) & (length == length.round()) & (length >= 1)
                         & (length <= self.burn_in.length)).all()):
                raise ValueError('Continuation-pool rows hold burn-in window lengths outside the integers '
                                 f'1 .. {self.burn_in.length}')
        # Every row's uid was issued before the saved counter (make_uid's serial): a restored pool issues new ones above.
        uid = rows['pool']['uid']
        serial = uid // UID_RANK_MODULUS
        if len(uid) and (int(serial.min()) < 1 or int(serial.max()) > int(saved['serial'])):
            raise ValueError('Continuation-pool rows hold uids outside the saved serial counter [1, serial]')
        return True

    def load_state_dict(self, state, *, rows=None):
        """``state``: this rank's pool section; ``rows``: its rows file's pool (ContinuationStates.state_dict) the
        section refers to, None for an empty pool. The rows are restored as saved - members and order, no merge or
        aging at the load (their age is judged at the next scheduled merge, as without the checkpoint)."""
        if (state.get('version') != self.VERSION or tuple(state.get('target_ids', ())) != self.target_ids
                or state.get('ladder') != self.ladder_identity):
            raise ValueError('Incompatible AdjustOnTable replay checkpoint')
        self.state_codec.validate_state_dict(state["simulator"])
        if rows is None:
            rows = self.pool.empty_state_dict()
        self.pool.load_state_dict(rows)
        self._metric_part = self._groups_rows = None
        self.serial, self.updates = (state['serial'], state['updates'])
        self._yield_total.copy_(state['yield_total'].to(self.device))
        self.kind.zero_()
        self.restore_row.fill_(-1)
        self.record_ready.zero_()
        self.record_frame.zero_()
        self.record_run.zero_()
        self.best_score.fill_(torch.inf)
        self.best_milestone.zero_()
        self.candidates.clear()
        self.episode_groups.clear()
        self.source_steps.zero_()
        self.source_outcomes.zero_()
        self._yield_local.zero_()
        self._yield_step.zero_()
        self._outcome_local.zero_()
        self._outcome_step.zero_()
        self._restore_audit.zero_()
        self._candidate_audit.zero_()
        self._evicted.zero_()
        self.timings.clear()
__all__ = ['ContinuationStates', 'ROWS_FILE_STEM', 'SOURCES']
