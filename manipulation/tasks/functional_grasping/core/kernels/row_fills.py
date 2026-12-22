"""Whole-row fills of many buffers at a reset in one Warp launch (2026-12-18).

A reset writes ``buffer[ids] = value`` into a few dozen task buffers per component (fill_rows: one ``index_fill_``
launch each). ``RowFills`` writes a list of (buffer, value) in one launch: a pointer table of the buffers (storage,
dtype, row width, row count and value; rebuilt only when a buffer's storage, dtype, shape or value changes) and one
thread per (reset row, buffer) filling that row. The value is converted to the buffer's dtype as ``index_fill_``
converts a Python number (c10::Scalar: a bool, an integer, a double rounded to float32), so the buffers end up bit
for bit the same. Other index types (None / slices / masks), non-CUDA devices and buffers outside the table (other
dtypes, non-contiguous) take fill_rows.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp

from manipulation.tensor_rows import fill_rows

from .launch import CachedLaunch

wp.set_module_options({"enable_backward": False})

_KINDS = {torch.float32: 0, torch.bool: 1, torch.uint8: 1, torch.int32: 2, torch.int64: 3, torch.float64: 4}


@wp.kernel
def _fill_rows(
    ids: wp.array(dtype=wp.int64), pointers: wp.array(dtype=wp.uint64), kinds: wp.array(dtype=wp.int32),
    widths: wp.array(dtype=wp.int64), rows: wp.array(dtype=wp.int64), floats: wp.array(dtype=wp.float64),
    ints: wp.array(dtype=wp.int64),
):
    i, b = wp.tid()
    width = int(widths[b])
    start = int(ids[i]) * width
    size = int(rows[b]) * width
    kind = kinds[b]
    if kind == 0:
        a32 = wp.array(ptr=pointers[b], shape=(size,), dtype=wp.float32)
        v32 = wp.float32(floats[b])
        for k in range(width):
            a32[start + k] = v32
    elif kind == 1:
        a8 = wp.array(ptr=pointers[b], shape=(size,), dtype=wp.uint8)
        v8 = wp.uint8(ints[b])
        for k in range(width):
            a8[start + k] = v8
    elif kind == 2:
        ai = wp.array(ptr=pointers[b], shape=(size,), dtype=wp.int32)
        vi = wp.int32(ints[b])
        for k in range(width):
            ai[start + k] = vi
    elif kind == 3:
        al = wp.array(ptr=pointers[b], shape=(size,), dtype=wp.int64)
        vl = ints[b]
        for k in range(width):
            al[start + k] = vl
    else:
        ad = wp.array(ptr=pointers[b], shape=(size,), dtype=wp.float64)
        vd = floats[b]
        for k in range(width):
            ad[start + k] = vd


def _value_key(value):
    # Floats by their hex form: a NaN fill keeps its key, -0.0 and 0.0 differ.
    return value.hex() if isinstance(value, float) else value


class RowFills:
    """``fills(ids, entries)`` = ``fill_rows(buffer, ids, value)`` for every (buffer, value) of ``entries`` (Python
    bool / int / float values), the table's buffers in one launch."""

    def __init__(self, device) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            # The buffers' device carries its index (cuda:0 != cuda).
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._launch = CachedLaunch(_fill_rows, self.device) if self.device.type == "cuda" else None
        self._key = None
        self._table = None
        self._host_table = None
        self._count = 0
        self._rest: tuple[int, ...] = ()

    def _plan(self, entries) -> None:
        fused, rest = [], []
        for index, (buffer, value) in enumerate(entries):
            ok = (buffer.device == self.device and buffer.ndim >= 1 and buffer.dtype in _KINDS
                  and buffer.is_contiguous() and isinstance(value, (bool, int, float)))
            (fused if ok else rest).append(index)
        self._rest, self._count, self._table = tuple(rest), len(fused), None
        if not fused:
            return
        chosen = [entries[index] for index in fused]
        floats = [float(value) if buffer.dtype.is_floating_point else 0.0 for buffer, value in chosen]
        ints = [0 if buffer.dtype.is_floating_point else int(bool(value) if buffer.dtype == torch.bool else value)
                for buffer, value in chosen]
        table = (torch.tensor([buffer.data_ptr() for buffer, _ in chosen], dtype=torch.int64),
                 torch.tensor([_KINDS[buffer.dtype] for buffer, _ in chosen], dtype=torch.int32),
                 torch.tensor([buffer[0].numel() if buffer.shape[0] else 0 for buffer, _ in chosen], dtype=torch.int64),
                 torch.tensor([buffer.shape[0] for buffer, _ in chosen], dtype=torch.int64),
                 torch.tensor(floats, dtype=torch.float64), torch.tensor(ints, dtype=torch.int64))
        # Pinned and asynchronous: a rebuild does not synchronize either (the host copies stay alive with the table).
        self._host_table = tuple(part.pin_memory() for part in table)
        self._table = tuple(part.to(self.device, non_blocking=True) for part in self._host_table)

    def __call__(self, ids, entries: Sequence[tuple[torch.Tensor, bool | int | float]]) -> None:
        if (self._launch is None or not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64 or ids.ndim != 1
                or ids.device != self.device):
            for buffer, value in entries:
                fill_rows(buffer, ids, value)
            return
        key = tuple((buffer.data_ptr(), buffer.dtype, buffer.shape, _value_key(value)) for buffer, value in entries)
        if key != self._key:
            self._plan(entries)
            self._key = key
        for index in self._rest:
            fill_rows(entries[index][0], ids, entries[index][1])
        if self._table is not None:
            self._launch((ids.shape[0], self._count), (ids, *self._table))


__all__ = ["RowFills"]
