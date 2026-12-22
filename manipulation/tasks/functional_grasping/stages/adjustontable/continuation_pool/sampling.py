from __future__ import annotations
from manipulation.tasks.functional_grasping.core.rl.episode_metrics import MetricTable
from manipulation.tasks.functional_grasping.core.targets.index import TargetIndex
import numpy as np
import torch
import warp as wp
from manipulation.tasks.functional_grasping.core.kernels.launch import KernelLaunch
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.core import cpu_tree, lexsort, segment_positions, uniform_keys
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.state_codec import ERROR_COLUMNS

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _live_nonfinite(states: wp.array2d(dtype=wp.float32), slot: wp.array(dtype=wp.int64), bad: wp.array(dtype=wp.int32)):
    """bad[row] = 1 if any element of the live row's state (its arena slot) is not finite (every writer writes 1)."""
    row, column = wp.tid()
    if not wp.isfinite(states[int(slot[row]), column]):
        bad[row] = 1


class ContinuationStates:
    """The pool's rows. A row's position (``rows``: sample, the restores' indices) is its place in the pool's order -
    grouped by target in the index's slot order, newest first within a target - and the small fields are tensors in that
    order. The large fields (the states and the burn-in windows, ~97 KB a row) live in an arena allocated at
    construction (``arena_rows`` slots, the pool's capacity; slot[row] a row's slot): a merge leaves a surviving row in
    its slot, writes an admitted row into a free slot and frees the dropped rows' slots - no copy of the stored rows,
    the pool's memory known from the start."""
    # donor_h: the donor's confirmed rows after the frame's event (a fallback frame: at its capture) - a restore's h0
    # (plan C 3.3), the row it climbs donor_h + 1; milestone: the frame is a policy-paid milestone frame, not a best
    # supported fallback (the candidate type, plan B v2 B8 (2)).
    BASE_FIELDS = ('states', 'errors', 'target', 'uid', 'fingerprint', 'recorded', 'score', 'donor_h', 'milestone')
    # The fields of a pool without windows; a pool with them adds 'window' (its own FIELDS).
    FIELDS = BASE_FIELDS
    # The per-row fields in the arena (a few to ~70 KB per row); the others are a few tens of bytes.
    LARGE_FIELDS = ('states', 'window')
    # Rows per block of a large field's host transfer (the rows file): the device transient one block.
    BLOCK_ROWS = 2048

    def __init__(self, capacity, target_ids, *, state_width, arena_rows, window_shape=None, device='cpu'):
        """``capacity``: the rows per target at most; ``arena_rows``: the rows of the pool at most (the large fields'
        slots; ContinuationPool: the targets' floors and the young-row reserve); ``window_shape``: (steps, width) of each
        row's burn-in window inputs (burn_in.py; a recurrent policy's pool), None without."""
        self.capacity, self.target_ids = (int(capacity), tuple((int(t) for t in target_ids)))
        self.state_width = int(state_width)
        self.window_shape = None if window_shape is None else tuple(int(v) for v in window_shape)
        self.FIELDS = self.BASE_FIELDS + (() if self.window_shape is None else ('window',))
        self.large = tuple(name for name in self.FIELDS if name in self.LARGE_FIELDS)
        self.small = tuple(name for name in self.FIELDS if name not in self.LARGE_FIELDS)
        self.device = torch.device(device)
        self.index = TargetIndex(sorted(self.target_ids), device=self.device)
        self.size = len(self.index)
        d = self.device
        self.arena = {'states': torch.zeros(int(arena_rows), self.state_width, device=d)}
        if self.window_shape is not None:
            self.arena['window'] = torch.zeros(int(arena_rows), *self.window_shape, device=d)
        self.slot = torch.zeros(0, dtype=torch.int64, device=d)
        self._nonfinite = KernelLaunch(_live_nonfinite, self.device)
        self.errors = torch.zeros(0, len(ERROR_COLUMNS), device=d)
        self.target = torch.zeros(0, dtype=torch.int64, device=d)
        self.uid = torch.zeros(0, dtype=torch.int64, device=d)
        self.fingerprint = torch.zeros(0, 2, dtype=torch.int64, device=d)
        self.recorded = torch.zeros(0, dtype=torch.int64, device=d)
        self.score = torch.zeros(0, device=d)
        self.donor_h = torch.zeros(0, dtype=torch.int64, device=d)
        self.milestone = torch.zeros(0, dtype=torch.bool, device=d)
        self.start = torch.zeros(self.size, dtype=torch.int64, device=d)
        self.count = torch.zeros(self.size, dtype=torch.int64, device=d)
        # The rows the latest merge's capacity rule dropped (a host count: the merge reads its row counts).
        self.evicted = 0

    def __len__(self):
        return len(self.uid)

    @property
    def arena_rows(self):
        return len(self.arena['states'])

    def gather(self, name, rows, column=None):
        """Field ``name`` of the pool rows ``rows`` (a large field through the rows' slots), only its ``column`` if
        given."""
        value, index = ((self.arena[name], self.slot[rows]) if name in self.LARGE_FIELDS else (getattr(self, name), rows))
        return value[index] if column is None else value[index, column]

    def rows_of(self, name):
        """Field ``name`` of every row in the pool's order (a large field: a copy of the pool's rows)."""
        return self.gather(name, slice(None)) if name in self.LARGE_FIELDS else getattr(self, name)

    def _finite_rows(self):
        """(rows,) whether each live row's state is finite: one launch over the live rows through their slots (no
        gather of the states, nothing read beyond the live rows)."""
        bad = torch.zeros(len(self), dtype=torch.int32, device=self.device)
        self._nonfinite((len(self), self.state_width), (self.arena['states'], self.slot, bad))
        return bad == 0

    def merge(self, candidates, *, update, max_age, min_rows):
        """Admit one update's ``candidates`` (this rank's frames, of its own targets) to the stored rows: drop the
        non-finite and unknown-target rows, order by (target, newest first, uid key), keep each (target, fingerprint)'s
        first row and at most ``capacity`` rows per target, and drop a row older than ``max_age`` updates unless it is
        among its target's ``min_rows`` newest (user 11-20: the floor of a slowly admitting target). Beyond the pool's
        capacity (``arena_rows``; user 12-19) the oldest rows beyond their targets' floors go first: the earliest
        recorded update, then the larger uid key - the reverse of the newest-first order; never a floor row (the
        capacity holds every target's floor). The rows are addressed as one index into [stored | incoming]
        (the small fields gathered once); the surviving stored rows keep their slots, the admitted incoming rows are
        written into the free slots (the lowest first). Within the capacity the result - rows, order and the admitted
        mask - is the concatenate-and-filter merge's bit for bit (11-18: its concatenated copy and three filtered copies
        of the whole pool ran a rank out of memory; 12-19: the one-gather merge's new copy of each large field, ~3 GB,
        too). ``evicted``: the rows the capacity dropped."""
        n_old, n_new = (len(self), len(candidates['uid']))
        self.evicted = 0
        admitted = torch.zeros(n_new, dtype=torch.bool, device=self.device)
        stored = {name: getattr(self, name) for name in self.small}
        incoming = {name: candidates[name].to(device=self.device, dtype=self.arena[name].dtype if name in self.large
                                              else stored[name].dtype) for name in self.FIELDS}
        finite_old = self._finite_rows()
        finite_new = torch.isfinite(incoming['states']).all(-1)

        def kept(part, finite):
            return (self.index.slots(part['target']) >= 0) & finite & torch.isfinite(part['errors']).all(-1)

        kept_old, kept_new = (kept(stored, finite_old).nonzero().flatten(), kept(incoming, finite_new).nonzero().flatten())
        source = torch.cat((kept_old, kept_new + n_old))
        # The small fields of the open rows ([stored | incoming] concatenated: a few tens of bytes per row).
        small = {name: torch.cat((stored[name], incoming[name]))[source] for name in self.small}
        if len(source):
            order = lexsort(small['target'], -small['recorded'], uniform_keys(small['uid']))
            keys = torch.cat((small['target'][order, None], small['fingerprint'][order]), 1)
            _, group = torch.unique(keys, dim=0, return_inverse=True)
            position = torch.arange(len(order), device=self.device)
            first = torch.full((len(order),), len(order), dtype=torch.int64, device=self.device)
            first.scatter_reduce_(0, group, position, reduce='amin')
            order = order[first[group] == position]
            counts = torch.bincount(self.index.slots(small['target'][order]), minlength=self.size)
            # The rank of each row within its target, newest first: the capacity, and the age limit beyond the floor.
            rank = segment_positions(counts, len(order))
            young = small['recorded'][order] > update - max_age
            kept = ((rank < self.capacity) & (young | (rank < min_rows))).nonzero().flatten()
            order = order[kept]
            excess = len(order) - self.arena_rows
            if excess > 0:
                # The capacity: the oldest rows beyond the floors first (stable sorts: the uid key descending, the
                # recorded update ascending, the floor rows last); the survivors' count is the capacity.
                rank = rank[kept]
                victims = torch.argsort(uniform_keys(small['uid'][order]), descending=True, stable=True)
                victims = victims[torch.argsort(small['recorded'][order[victims]], stable=True)]
                victims = victims[torch.argsort((rank[victims] < min_rows).to(torch.int8), stable=True)]
                survive = torch.ones(len(order), dtype=torch.bool, device=self.device)
                survive.index_fill_(0, victims[:excess], False)
                order = order[torch.nonzero_static(survive, size=self.arena_rows).flatten()]
                self.evicted = excess
            source = source[order]
            small = {name: value[order] for name, value in small.items()}
        # The slots: a surviving stored row keeps its own, an admitted row takes a free one.
        from_incoming = (source >= n_old).nonzero().flatten()
        slot = (self.slot[source.clamp_max(n_old - 1)] if n_old
                else torch.zeros(len(source), dtype=torch.int64, device=self.device))
        # The free slots, the lowest first (a fixed-size selection: no host read).
        size = self.arena_rows
        used = torch.zeros(size + 1, dtype=torch.bool, device=self.device)
        used.index_fill_(0, torch.where(source < n_old, slot, size), True)
        free = torch.nonzero_static(~used[:size], size=len(from_incoming)).flatten()
        slot[from_incoming] = free
        rows = source[from_incoming] - n_old
        for name in self.large:
            self.arena[name].index_copy_(0, free, incoming[name].index_select(0, rows))
        self.slot = slot
        for name, value in small.items():
            setattr(self, name, value.contiguous())
        self._index()
        admitted.index_fill_(0, rows, True)
        return admitted

    def _index(self):
        self.count = torch.bincount(self.index.slots(self.target), minlength=self.size)
        self.start = torch.cumsum(self.count, 0) - self.count

    def sample(self, targets, generator=None):
        targets = self.index.slots(targets)
        known = targets >= 0
        targets = targets.clamp_min(0)
        count = torch.where(known, self.count[targets], torch.zeros_like(targets))
        draw = torch.rand(len(targets), device=self.device, generator=generator)
        offset = (draw * count).long().clamp_max((count - 1).clamp_min(0))
        return torch.where(count > 0, self.start[targets] + offset, torch.full_like(targets, -1))

    def _header(self):
        header = dict(capacity=self.capacity, targets=list(self.target_ids), state_width=self.state_width)
        if self.window_shape is not None:
            header['window_shape'] = list(self.window_shape)
        return header

    def _host_rows(self, name):
        """A large field's rows in the pool's order on the host, block by block (no device copy of the pool)."""
        field = self.arena[name]
        host = torch.empty((len(self), *field.shape[1:]), dtype=field.dtype)
        for start in range(0, len(self), self.BLOCK_ROWS):
            host[start:start + self.BLOCK_ROWS].copy_(field[self.slot[start:start + self.BLOCK_ROWS]])
        return host

    def state_dict(self):
        payload = self._header()
        payload.update({name: getattr(self, name) for name in self.small})
        payload = cpu_tree(payload)
        payload.update({name: self._host_rows(name) for name in self.large})
        return payload

    def empty_state_dict(self):
        """``state_dict`` of a pool of this layout without rows."""
        payload = self._header()
        payload.update({name: getattr(self, name)[:0] for name in self.small})
        payload.update({name: self.arena[name][:0] for name in self.large})
        return cpu_tree(payload)

    def validate_state_dict(self, state):
        if {key: state.get(key) for key in self._header()} != self._header() or set(self.FIELDS) - set(state):
            raise ValueError('Continuation pool configuration changed')
        if len(state['uid']) > self.arena_rows:
            raise ValueError(f'Continuation pool rows exceed the capacity of {self.arena_rows}')

    def validate_rows(self, state, rank):
        """Raise unless ``state``'s rows (a state_dict's) are rows this pool can index exactly as saved: every field
        one row per uid, the targets and uids int64, every row's target one of the pool's, the rows grouped by target in
        the index's slot order (_index's segments: start = cumsum(count) - count), at most ``capacity`` rows per target,
        at most ``arena_rows`` rows, and every uid unique and of this ``rank`` (make_uid). Reads the two id columns only
        (on the CPU)."""
        from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.core import UID_RANK_MODULUS

        self.validate_state_dict(state)
        target, uid = state['target'], state['uid']
        if not (isinstance(target, torch.Tensor) and isinstance(uid, torch.Tensor) and target.dtype == torch.int64
                and uid.dtype == torch.int64 and target.ndim == 1 and uid.shape == target.shape):
            raise ValueError('Continuation pool rows need int64 target and uid columns of one length')
        count = len(uid)
        if any(not isinstance(state[name], torch.Tensor) or len(state[name]) != count for name in self.FIELDS):
            raise ValueError('Continuation pool rows have fields of different lengths')
        if not count:
            return
        ids = torch.tensor(self.index.target_ids, dtype=torch.int64)
        slots = torch.searchsorted(ids, target.cpu()).clamp_max(len(ids) - 1)
        if not bool((ids[slots] == target.cpu()).all()):
            raise ValueError('Continuation pool rows hold targets this pool does not own')
        if not bool((slots[1:] >= slots[:-1]).all()):
            raise ValueError('Continuation pool rows are not grouped by target in the pool\'s slot order')
        if int(torch.bincount(slots, minlength=len(ids)).max()) > self.capacity:
            raise ValueError(f'Continuation pool rows exceed {self.capacity} per target')
        uid = uid.cpu()
        if not bool((uid % UID_RANK_MODULUS == int(rank)).all()) or len(torch.unique(uid)) != count:
            raise ValueError(f'Continuation pool rows have uids that are not unique or not of rank {rank}')

    def load_state_dict(self, state):
        """The rows of ``state`` (a state_dict) as saved: members and order (validate_rows checked them), in slots
        0 .. rows - 1 (a large field block by block)."""
        self.validate_state_dict(state)
        count = len(state['uid'])
        for name in self.small:
            setattr(self, name, state[name].to(device=self.device, dtype=getattr(self, name).dtype).contiguous())
        for name in self.large:
            for start in range(0, count, self.BLOCK_ROWS):
                end = min(start + self.BLOCK_ROWS, count)
                self.arena[name][start:end].copy_(state[name][start:end])
        self.slot = torch.arange(count, dtype=torch.int64, device=self.device)
        self._index()
        self.evicted = 0

class EpisodeGroups:
    """Sums of the finished episodes per (target, start rows h0, source) for the replay tables (h0: the confirmed rows
    at the start - 0 for a native episode, the donor's donor_h for a restore; PLAN_C_v2 4.5's group key). ``add`` keeps each
    finished episode's key and value row (no host sync); ``collect`` (one process) or the rank-local log (the pool's
    metric part: ``take``, one host transfer, ``reduce``; rank 0's ``metrics`` of every rank's cells) reduces them by
    key. Memory and the ranks' exchange follow the episodes of one update instead of a
    dense targets x (ticks + 1) x sources table (1.77 GB per GPU and its all-reduce at 1000 targets). The groups come
    out in ascending key order, as the dense table's nonzero rows did, and each key's rows are summed in the order
    they were added, as index_add_ into the dense table summed them (on the CPU in that order; CUDA index_add_ adds
    float64 rows with atomics in either form); across ranks each rank's sum is added in rank order."""
    SOURCES = ('original', 'pool')
    # The ending's errors (codec.errors: the wrist palm, the worst pad's way and angle, the palm's six-point error), its
    # current row's limits, the episode length, the confirmed rows h and the paid rows (the start row h0 is the key).
    NAMES = ('pos', 'rot', 'node_way', 'node_angle', 'palm6_pos', 'pos_limit', 'rot_limit', 'node_way_limit',
             'node_angle_limit', 'length', 'highest_row', 'paid_rows')
    # Columns: episodes, final successes, fixed-final certificates, then NAMES.
    WIDTH = 3 + len(NAMES)

    def __init__(self, target_ids, rows, device='cpu'):
        """``rows``: the ladder layout's row count K (a group's h0 in 0 .. K - 1)."""
        self.index = TargetIndex(sorted(target_ids), device=device)
        self.target_size = len(self.index)
        if type(rows) is not int or rows < 1:
            raise ValueError(f"rows must be a positive integer, got {rows!r}")
        self.SPAN = rows
        self.device = torch.device(device)
        self._keys, self._values = [], []

    def add(self, targets, start, sources, errors, limits, successes, finals, lengths, highest, paid, mask=None):
        """``start``: the episodes' start rows h0 (the group key); ``successes`` their final successes, ``finals`` the
        fixed-final certificates at their endings, ``highest`` / ``paid`` their confirmed rows h and paid rows."""
        if not len(targets):
            return
        column = start.long().clamp(0, self.SPAN - 1)
        slots = self.index.slots(targets.long())
        index = (slots.clamp_min(0) * self.SPAN + column) * len(self.SOURCES) + sources.long()
        values = torch.cat((torch.ones_like(errors[:, :1]), successes.float()[:, None], finals.float()[:, None], errors,
                            limits, lengths.float()[:, None], highest.float()[:, None], paid.float()[:, None]),
                           -1).to(torch.float64)
        valid = slots >= 0
        if mask is not None:
            valid = valid & mask
        # A row that does not count keeps its key with zero values: its group exists only if a counted row has it.
        self._keys.append(index)
        self._values.append(torch.where(valid[:, None], values, torch.zeros_like(values)))

    def take(self):
        """This update's added rows, cleared: keys (M,) int64 and values (M, WIDTH) float64 on the device, in the order
        they were added (no host synchronization)."""
        if not self._keys:
            return (torch.zeros(0, dtype=torch.long, device=self.device),
                    torch.zeros(0, self.WIDTH, dtype=torch.float64, device=self.device))
        keys, values = torch.cat(self._keys), torch.cat(self._values)
        self.clear()
        return keys, values

    @staticmethod
    def reduce(keys, values):
        """The groups of added rows (host arrays): per distinct key with an episode its sums, keys ascending, each key's
        rows summed in the order they were added (np.add.at is unbuffered and adds in index order, as index_add_ into a
        dense table on the CPU did) - the sparse cells the rank-local log sends (only the (target, h0, source) cells with
        episodes: at most this update's endings)."""
        unique, inverse = np.unique(np.asarray(keys, dtype=np.int64), return_inverse=True)
        sums = np.zeros((len(unique), EpisodeGroups.WIDTH), dtype=np.float64)
        np.add.at(sums, inverse.reshape(-1), np.asarray(values, dtype=np.float64).reshape(-1, EpisodeGroups.WIDTH))
        present = sums[:, 0] != 0
        return unique[present], sums[present]

    def collect(self):
        """This update's groups (cleared) as the replay table (metrics of this process's cells; one host transfer)."""
        keys, values = self.take()
        host = torch.cat((keys.double()[:, None], values), -1).cpu().numpy()
        cells, sums = self.reduce(host[:, 0].astype(np.int64), host[:, 1:])
        return self.metrics([(self.index.target_ids, cells, sums)])

    def metrics(self, parts):
        """The replay table of every rank's cells (``parts``: per rank (its target ids in slot order - padded slots
        beyond -, its cells' keys, their sums), reduce): the groups with an episode, as one MetricTable (tags
        ContinuationPool/<target>/<h0>/<source>/<name>; Codex final review #12), in ascending (target, h0, source)
        order, the row labels by vectorized string ufuncs. Each key lives on one rank."""
        targets, start, source, host = [], [], [], []
        for target_ids, cells, sums in parts:
            key, origin = np.divmod(np.asarray(cells, dtype=np.int64), len(self.SOURCES))
            slot, row = np.divmod(key, self.SPAN)
            targets.append(np.asarray(target_ids, dtype=np.int64)[slot])
            start.append(row)
            source.append(origin)
            host.append(np.asarray(sums, dtype=np.float64).reshape(-1, self.WIDTH))
        targets, start, source, host = (np.concatenate(values) for values in (targets, start, source, host))
        order = np.lexsort((source, start, targets))
        targets, start, source, host = targets[order], start[order], source[order], host[order]
        rows = np.strings.add(np.strings.add(np.strings.add(np.strings.add(targets.astype(np.str_), '/'),
                                                            start.astype(np.str_)), '/'), np.asarray(self.SOURCES)[source])
        count = host[:, 0:1]
        values = np.concatenate((host[:, 0:3], host[:, 3:] / count), -1)
        tails = ('episodes', 'successes', 'finals', *self.NAMES)
        return {'ContinuationPool/updated': 1.0,
                'ContinuationPool/groups': MetricTable(rows=rows, heads=('ContinuationPool',) * len(tails), tails=tails,
                                                       values=values)}

    def clear(self):
        self._keys, self._values = ([], [])
__all__ = ['ContinuationStates', 'EpisodeGroups']
