"""Per-row scalar writes without a host-to-device copy.

``buffer[ids] = value`` with an index tensor and a Python number wraps the number in a CPU scalar tensor, copies it to
the device from pageable memory and synchronizes the stream before the indexed write: one copy and one stream
synchronization per statement. ``buffer.index_fill_(0, ids, value)`` passes the number to the kernel as an argument.
Both convert the number to the buffer's dtype with the same ``c10::Scalar`` conversion and write it to every element
of the selected rows (trailing dimensions included), so the buffer ends up bit for bit the same.
"""

from __future__ import annotations

import torch


def row_index(env_ids):
    """The rows a reset addresses: every row for ``None``; an int32 index tensor as int64, the index dtype
    ``index_fill_`` takes (converted once per reset instead of once per indexed write); anything else (int64 indices,
    boolean masks, slices, sequences) as given."""
    if env_ids is None:
        return slice(None)
    if isinstance(env_ids, torch.Tensor) and env_ids.dtype == torch.int32:
        return env_ids.long()
    return env_ids


def fill_rows(buffer: torch.Tensor, ids, value) -> None:
    """``buffer[ids] = value`` for a Python bool or number ``value``: ``index_fill_`` along the first dimension for a
    zero- or one-dimensional integer index tensor on the buffer's device; the indexed assignment for every other index
    (slices and boolean masks already write without a copy) or value, and for float16 buffers (the assignment rounds a
    value beyond float16's range to infinity, ``index_fill_`` rejects it)."""
    if (isinstance(ids, torch.Tensor) and ids.dtype in (torch.int64, torch.int32) and ids.dim() <= 1
            and ids.device == buffer.device and isinstance(value, (bool, int, float))
            and buffer.dtype != torch.float16):
        buffer.index_fill_(0, ids if ids.dtype == torch.int64 else ids.long(), value)
    else:
        buffer[ids] = value


__all__ = ["fill_rows", "row_index"]
