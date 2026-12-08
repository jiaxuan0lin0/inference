from __future__ import annotations
from manipulation.tasks.functional_grasping.core.targets.index import TargetIndex
import torch
import torch.distributed as dist
from manipulation.tasks.functional_grasping.stages.grasp.course.course import TICKS_PER_LEVEL
from manipulation.tasks.functional_grasping.stages.grasp.continuation_pool.core import PASSED_LEVEL, cpu_tree, lexsort, segment_positions, uniform_keys

class ContinuationStates:
    FIELDS = ('states', 'errors', 'target', 'uid', 'fingerprint', 'recorded', 'score')

    def __init__(self, capacity, target_ids, *, state_width, device='cpu'):
        self.capacity, self.target_ids = (int(capacity), tuple((int(t) for t in target_ids)))
        self.state_width = int(state_width)
        self.device = torch.device(device)
        self.index = TargetIndex(sorted(self.target_ids), device=self.device)
        self.size = len(self.index)
        d = self.device
        self.states = torch.zeros(0, self.state_width, device=d)
        self.errors = torch.zeros(0, 4, device=d)
        self.target = torch.zeros(0, dtype=torch.int64, device=d)
        self.uid = torch.zeros(0, dtype=torch.int64, device=d)
        self.fingerprint = torch.zeros(0, 2, dtype=torch.int64, device=d)
        self.recorded = torch.zeros(0, dtype=torch.int64, device=d)
        self.score = torch.zeros(0, device=d)
        self.level = torch.zeros(0, dtype=torch.float64, device=d)
        self.start = torch.zeros(self.size, dtype=torch.int64, device=d)
        self.count = torch.zeros(self.size, dtype=torch.int64, device=d)

    def __len__(self):
        return len(self.uid)

    def merge(self, candidates, *, update, max_age, levels):
        n_old, n_new = (len(self), len(candidates['uid']))
        admitted = torch.zeros(n_new, dtype=torch.bool, device=self.device)
        rows = {name: torch.cat((getattr(self, name), candidates[name].to(device=self.device, dtype=getattr(self, name).dtype))) for name in self.FIELDS}
        target = rows['target']
        slots = self.index.slots(target)
        keep = (rows['recorded'] > update - max_age) & (slots >= 0) & torch.isfinite(rows['states']).all(-1) & torch.isfinite(rows['errors']).all(-1)
        rows = {name: value[keep] for name, value in rows.items()}
        source = keep.nonzero().flatten()
        level = levels(rows['target'], rows['states'], rows['errors']).to(torch.float64) if len(source) else torch.zeros(0, dtype=torch.float64, device=self.device)
        open_ = level < PASSED_LEVEL
        rows = {name: value[open_] for name, value in rows.items()}
        source, level = (source[open_], level[open_])
        if not len(source):
            for name in self.FIELDS:
                setattr(self, name, rows[name])
            self.level = level
            self._index()
            return admitted
        order = lexsort(rows['target'], -rows['recorded'], uniform_keys(rows['uid']))
        keys = torch.cat((rows['target'][order, None], rows['fingerprint'][order]), 1)
        _, group = torch.unique(keys, dim=0, return_inverse=True)
        position = torch.arange(len(order), device=self.device)
        first = torch.full((len(order),), len(order), dtype=torch.int64, device=self.device)
        first.scatter_reduce_(0, group, position, reduce='amin')
        order = order[first[group] == position]
        counts = torch.bincount(self.index.slots(rows['target'][order]), minlength=self.size)
        order = order[segment_positions(counts) < self.capacity]
        for name in self.FIELDS:
            setattr(self, name, rows[name][order].contiguous())
        self.level = level[order].contiguous()
        self._index()
        survivors = source[order]
        admitted[survivors[survivors >= n_old] - n_old] = True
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

    def state_dict(self):
        payload = dict(capacity=self.capacity, targets=list(self.target_ids), state_width=self.state_width)
        payload.update({name: getattr(self, name) for name in self.FIELDS})
        return cpu_tree(payload)

    def load_state_dict(self, state):
        if state['capacity'] != self.capacity or tuple(state['targets']) != self.target_ids or state['state_width'] != self.state_width:
            raise ValueError('Continuation pool configuration changed')
        for name in self.FIELDS:
            setattr(self, name, state[name].to(device=self.device, dtype=getattr(self, name).dtype).contiguous())
        self.level = torch.zeros(len(self.uid), dtype=torch.float64, device=self.device)
        self._index()

class EpisodeGroups:
    SOURCES = ('original', 'pool')
    TICKS = TICKS_PER_LEVEL
    NAMES = ('pos', 'rot', 'hand_rms', 'hand_max', 'pos_limit', 'rot_limit', 'hand_rms_limit', 'hand_max_limit', 'length')

    def __init__(self, target_ids, device='cpu'):
        self.index = TargetIndex(sorted(target_ids), device=device)
        self.target_size = len(self.index)
        self.sums = torch.zeros(self.target_size * (self.TICKS + 1) * len(self.SOURCES), 3 + len(self.NAMES), dtype=torch.float64, device=device)

    def add(self, targets, gates, sources, errors, limits, successes, finals, lengths, mask=None):
        if not len(targets):
            return
        ticks = (gates * TICKS_PER_LEVEL).round().long().clamp(0, self.TICKS)
        slots = self.index.slots(targets.long())
        index = (slots.clamp_min(0) * (self.TICKS + 1) + ticks) * len(self.SOURCES) + sources.long()
        values = torch.cat((torch.ones_like(gates)[:, None], successes.float()[:, None], finals.float()[:, None], errors, limits, lengths.float()[:, None]), -1).to(torch.float64)
        valid = slots >= 0
        if mask is not None:
            valid = valid & mask
        values = torch.where(valid[:, None], values, torch.zeros_like(values))
        self.sums.index_add_(0, index, values)

    def collect(self, distributed=False):
        if distributed:
            dist.all_reduce(self.sums)
        groups = self.sums[:, 0].nonzero().flatten()
        keys, rows = (groups.cpu().tolist(), self.sums[groups].cpu().tolist())
        self.sums.zero_()
        metrics = {'ContinuationPool/updated': 1.0}
        for key, (count, success, final, *sums) in zip(keys, rows):
            key, source = divmod(key, len(self.SOURCES))
            slot, tick = divmod(key, self.TICKS + 1)
            target = self.index.target_ids[slot]
            prefix = f'ContinuationPool/{target}/{tick}/{self.SOURCES[source]}/'
            metrics.update({prefix + 'episodes': count, prefix + 'successes': success, prefix + 'finals': final})
            for name, value in zip(self.NAMES, sums):
                metrics[prefix + name] = value / count
        return metrics

    def clear(self):
        self.sums.zero_()
__all__ = ['ContinuationStates', 'EpisodeGroups']
