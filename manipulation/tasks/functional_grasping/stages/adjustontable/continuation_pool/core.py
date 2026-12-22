from __future__ import annotations
import copy
import math
from dataclasses import dataclass
import torch
UID_RANK_BITS = 16
UID_RANK_MODULUS = 1 << UID_RANK_BITS

@dataclass
class ContinuationPoolConfig:
    # Every always-original training lane records candidates (user 12-18: in place of a random 2048-lane subset, the
    # recording_envs knob; with 2048 lanes per rank a run staged ~32 candidates per rank and update, never
    # near the 4096 staging cap, now gone: the staging holds one candidate per recording lane, ContinuationPool).
    # 12-21 (user): 0.7 - 30 % continuation lanes (0.8 with the unified start pool from its first launch until the
    # B9-cap run, 0.7 before).
    original_reset_share: float = 0.7
    # User 11-21: 256 (until then 1024) - with the 50-update age rule the busiest target held ~170 rows; the cap bounds
    # the worst case of the burn-in windows' memory.
    states_per_target: int = 256
    # A row older than max_state_age_updates is dropped unless it is among its target's min_states_per_target newest
    # rows (user 11-20, from aot_s8_B3 updates 8427-8927: admission is slow - a median 0.56 rows per target and update -
    # so with 100 updates a target held a median of 55 rows of mean age ~50; with 50 and the floor of 16, no target drops
    # below 16 rows and the mean row age is ~28 updates). The restored rows keep their paired LSTM memory.
    max_state_age_updates: int = 50
    min_states_per_target: int = 16
    # The pool's capacity (user 2026-12-19, a global cap added to the rules above): min_states_per_target rows per
    # target of the rank plus young_row_reserve rows, preallocated for the large fields at construction
    # (sampling.ContinuationStates). Within the rules a target holds at most max(its floor, its rows admitted in the
    # last max_state_age_updates updates), so the pool holds at most the floors plus the young rows beyond them; the
    # rules alone bound the young rows only by the age limit times the staged candidates per update (one per recording
    # lane: ~287k rows, ~28 GB at 8192 environments per rank) and by states_per_target per target. The PhysX
    # line held ~4-4.5k young rows per rank (8192 environments). A merge beyond the capacity drops the oldest rows
    # beyond their targets' floors first (never a floor row), counted per update (continuation_pool_capacity_evicted).
    young_row_reserve: int = 10000
    # How long a recorded frame's support must last after it to become a candidate [s] (endpoint_hold_steps(): a whole
    # number of control steps). 5 control steps at 20 Hz until the 60 Hz line (2026-11-15), 15 at 60 Hz.
    endpoint_hold_s: float = 0.25
    # The burn-in of a restored frame's LSTM memory (burn_in.py; user 11-21): at least this many of the frame's preceding
    # steps are replayed through the current actor and critic from the h/c at the window start (16 .. 31 steps with
    # 16-step rollouts; fewer from the episode start, then exactly).
    burn_in_steps: int = 16

    def __post_init__(self):
        for name in ('states_per_target', 'max_state_age_updates', 'min_states_per_target', 'burn_in_steps'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        # No reserve still holds every floor (the capacity is the floors).
        if type(self.young_row_reserve) is not int or self.young_row_reserve < 0:
            raise ValueError('young_row_reserve must be a non-negative integer')
        if self.min_states_per_target > self.states_per_target:
            raise ValueError('min_states_per_target must not exceed states_per_target')
        hold = self.endpoint_hold_s
        if isinstance(hold, bool) or not isinstance(hold, (int, float)) or not math.isfinite(hold) or hold < 0:
            raise ValueError('endpoint_hold_s must be a non-negative number of seconds')
        if not (isinstance(self.original_reset_share, float) and math.isfinite(self.original_reset_share) and (0 < self.original_reset_share < 1)):
            raise ValueError('original_reset_share must be in (0, 1)')


def endpoint_hold_steps(hold_s, step_dt):
    """The endpoint hold in control steps of ``step_dt``; raises unless ``hold_s`` is a whole number of them."""
    if not (math.isfinite(step_dt) and step_dt > 0):
        raise ValueError('The control step must be positive')
    steps = hold_s / step_dt
    count = round(steps)
    if count < 0 or abs(steps - count) > 1e-6:
        raise ValueError(f'endpoint_hold_s ({hold_s} s) must be a whole number of {step_dt} s control steps')
    return count

def make_uid(serial, rank):
    return serial * UID_RANK_MODULUS + rank

def lexsort(*keys):
    order = torch.arange(len(keys[0]), device=keys[0].device)
    for key in reversed(keys):
        order = order[torch.argsort(key[order], stable=True)]
    return order

def segment_positions(counts, total):
    """Each row's position within its segment of the rows sorted by segment (``counts`` per segment, ``total`` their
    sum, known to the caller: no host read)."""
    starts = torch.cumsum(counts, 0) - counts
    return torch.arange(total, device=counts.device) - torch.repeat_interleave(starts, counts, output_size=total)

def _logical_shift_right(value, bits):
    return value >> bits & (1 << 64 - bits) - 1

def _splitmix(value):
    value = value * -7046029254386353131
    value = (value ^ _logical_shift_right(value, 30)) * -4658895280553007687
    value = (value ^ _logical_shift_right(value, 27)) * -7723592293110705685
    return value ^ _logical_shift_right(value, 31)

def uniform_keys(values):
    return _splitmix(values.to(torch.int64))

def condition_keys(quantized, *, chunk=65536):
    quantized = quantized.to(torch.int64)
    width = quantized.shape[-1]
    columns = torch.arange(width, device=quantized.device, dtype=torch.int64)
    result = torch.empty(quantized.shape[0], 2, dtype=torch.int64, device=quantized.device)
    for seed, target in ((1, 0), (2, 1)):
        multipliers = _splitmix(columns + seed * 1000003) | 1
        for start in range(0, quantized.shape[0], chunk):
            rows = quantized[start:start + chunk]
            result[start:start + chunk, target] = _splitmix((rows * multipliers).sum(-1) + seed)
    return result

def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)((cpu_tree(item) for item in value))
    return copy.deepcopy(value)
__all__ = ['ContinuationPoolConfig', 'UID_RANK_BITS', 'UID_RANK_MODULUS', 'condition_keys', 'cpu_tree', 'lexsort', 'make_uid', 'segment_positions', 'uniform_keys']
