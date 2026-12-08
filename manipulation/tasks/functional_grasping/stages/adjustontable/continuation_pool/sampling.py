from __future__ import annotations
from manipulation.tasks.functional_grasping.core.rl.episode_metrics import MetricTable
from manipulation.tasks.functional_grasping.core.targets.index import TargetIndex
import numpy as np
import torch
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.core import cpu_tree, lexsort, segment_positions, uniform_keys
from manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.state_codec import ERROR_COLUMNS

class ContinuationStates:
    # donor_h: the donor's confirmed rows after the frame's event (a fallback frame: at its capture) - a restore's h0
    # (plan C 3.3), the row it climbs donor_h + 1; milestone: the frame is a policy-paid milestone frame, not a best
    # supported fallback (the candidate type, plan B v2 B8 (2)).
    BASE_FIELDS = ('states', 'errors', 'target', 'uid', 'fingerprint', 'recorded', 'score', 'donor_h', 'milestone')
    # The fields of a pool without windows; a pool with them adds 'window' (its own FIELDS).
    FIELDS = BASE_FIELDS
    # The per-row fields the merge gathers once (a few to ~50 KB per row); the others are a few tens of bytes.
    LARGE_FIELDS = ('states', 'window')

    def __init__(self, capacity, target_ids, *, state_width, window_shape=None, device='cpu'):
        """``window_shape``: (steps, width) of each row's burn-in window inputs (burn_in.py; a recurrent policy's pool),
        None without."""
        self.capacity, self.target_ids = (int(capacity), tuple((int(t) for t in target_ids)))
        self.state_width = int(state_width)
        self.window_shape = None if window_shape is None else tuple(int(v) for v in window_shape)
        self.FIELDS = self.BASE_FIELDS + (() if self.window_shape is None else ('window',))
        self.device = torch.device(device)
        self.index = TargetIndex(sorted(self.target_ids), device=self.device)
        self.size = len(self.index)
        d = self.device
        self.states = torch.zeros(0, self.state_width, device=d)
        if self.window_shape is not None:
            self.window = torch.zeros(0, *self.window_shape, device=d)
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

    def __len__(self):
        return len(self.uid)

    # Rows per block of the merge's row-wise finite test over the stored states: each row's result is its own, so the
    # blocks give the same values with a transient of one block instead of one of the whole pool.
    MERGE_BLOCK_ROWS = 32768

    def merge(self, candidates, *, update, max_age, min_rows):
        """Admit one update's ``candidates`` (every rank's frames) to the stored rows: drop the non-finite and
        unknown-target rows, order by (target, newest first, uid key), keep
        each (target, fingerprint)'s first row and at most ``capacity`` rows per target, and drop a row older than
        ``max_age`` updates unless it is among its target's ``min_rows`` newest (user 11-20: the floor of a slowly
        admitting target). The rows are addressed as one
        index into [stored | incoming] and every field is gathered once at the end (11-18: the concatenated copy and
        the three filtered copies of the whole pool reached 3x its 18 KB-per-row states and ran a rank out of memory);
        the result - rows, order and the admitted mask - is the concatenate-and-filter merge's bit for bit."""
        n_old, n_new = (len(self), len(candidates['uid']))
        admitted = torch.zeros(n_new, dtype=torch.bool, device=self.device)
        block = self.MERGE_BLOCK_ROWS
        stored = {name: getattr(self, name) for name in self.FIELDS}
        incoming = {name: candidates[name].to(device=self.device, dtype=stored[name].dtype) for name in self.FIELDS}

        def kept(part):
            finite = [torch.isfinite(rows).all(-1) for rows in part['states'].split(block)]
            finite = torch.cat(finite) if finite else torch.zeros(0, dtype=torch.bool, device=self.device)
            return (self.index.slots(part['target']) >= 0) & finite & torch.isfinite(part['errors']).all(-1)

        kept_old, kept_new = (kept(stored).nonzero().flatten(), kept(incoming).nonzero().flatten())
        source = torch.cat((kept_old, kept_new + n_old))
        # The small fields of the open rows ([stored | incoming] concatenated: a few tens of bytes per row).
        small = {name: torch.cat((stored[name], incoming[name]))[source] for name in self.FIELDS
                 if name not in self.LARGE_FIELDS}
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
            order = order[(rank < self.capacity) & (young | (rank < min_rows))]
            source = source[order]
            small = {name: value[order] for name, value in small.items()}
        # The large fields: the surviving stored rows gathered once, the surviving incoming rows written over their
        # places (one field at a time: the transient is one field's new copy).
        from_incoming = (source >= n_old).nonzero().flatten()
        for name in self.FIELDS:
            if name not in self.LARGE_FIELDS:
                continue
            if n_old:
                value = stored[name].index_select(0, source.clamp_max(n_old - 1))
                value.index_copy_(0, from_incoming, incoming[name].index_select(0, source[from_incoming] - n_old))
            else:
                value = incoming[name].index_select(0, source)
            stored[name] = None
            setattr(self, name, value)
        del stored
        for name, value in small.items():
            setattr(self, name, value.contiguous())
        self._index()
        admitted[source[from_incoming] - n_old] = True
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

    def state_dict(self):
        payload = self._header()
        payload.update({name: getattr(self, name) for name in self.FIELDS})
        return cpu_tree(payload)

    def empty_state_dict(self):
        """``state_dict`` of a pool of this layout without rows."""
        payload = self._header()
        payload.update({name: getattr(self, name)[:0] for name in self.FIELDS})
        return cpu_tree(payload)

    def validate_state_dict(self, state):
        if {key: state.get(key) for key in self._header()} != self._header() or set(self.FIELDS) - set(state):
            raise ValueError('Continuation pool configuration changed')

    def validate_rows(self, state, rank):
        """Raise unless ``state``'s rows (a state_dict's) are rows this pool can index exactly as saved: every field
        one row per uid, the targets and uids int64, every row's target one of the pool's, the rows grouped by target in
        the index's slot order (_index's segments: start = cumsum(count) - count), at most ``capacity`` rows per target,
        and every uid unique and of this ``rank`` (make_uid). Reads the two id columns only (on the CPU)."""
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
        """The rows of ``state`` (a state_dict) as saved: members and order (validate_rows checked them)."""
        self.validate_state_dict(state)
        for name in self.FIELDS:
            setattr(self, name, state[name].to(device=self.device, dtype=getattr(self, name).dtype).contiguous())
        self._index()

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
