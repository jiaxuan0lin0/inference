"""Fixed small tables on the device without a per-call host-to-device copy.

``reference.new_tensor(values)`` (or ``torch.tensor(values, device=...)``) of a fixed Python sequence builds the tensor
on the host and copies it to the device from pageable memory, which synchronizes the stream, at every call.
``constant_like`` builds it once per (values, dtype, device) and returns that tensor afterwards: the same values (the
same conversion of the Python numbers), without the copy. The tensor is shared, so callers only read it.
"""

from __future__ import annotations

import functools

import torch


@functools.lru_cache(maxsize=None)
def _constant(values: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    # A normal tensor even when first asked for inside inference mode: it is read in and outside it.
    with torch.inference_mode(False):
        return torch.tensor(values, dtype=dtype, device=device)


def constant(values, *, dtype: torch.dtype, device) -> torch.Tensor:
    """``torch.tensor(values, dtype=dtype, device=device)`` for a fixed flat sequence, built once."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        # The tensor's own device, so that "cuda" and "cuda:<current>" share one table.
        device = torch.device("cuda", torch.cuda.current_device())
    return _constant(tuple(values), dtype, device)


def constant_like(reference: torch.Tensor, values) -> torch.Tensor:
    """``reference.new_tensor(values)`` for a fixed flat sequence, built once."""
    return _constant(tuple(values), reference.dtype, reference.device)


__all__ = ["constant", "constant_like"]
