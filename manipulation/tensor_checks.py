"""Invariant checks without a host synchronization.

``if not bool(condition.all()): raise Error(message)`` copies the condition to the host and synchronizes the stream at
every call. ``require(condition, Error, message)`` raises the same error on CPU tensors; on CUDA tensors the device checks
it (``torch._assert_async``): a violated condition stops the process with a device-side assertion that the next
synchronization reports, a satisfied one costs two small launches and no synchronization. For invariants that never
fail in a correct run (finite inputs, values within their ranges, matching identities); a condition whose outcome steers
the computation stays an explicit branch.
"""

from __future__ import annotations

import torch


def require(condition: torch.Tensor, error: type[Exception], message: str) -> None:
    """Every element of the bool tensor ``condition`` holds, else ``error(message)`` (CPU) / a device assertion (CUDA)."""
    if condition.is_cuda:
        torch._assert_async(condition.all(), message)
    elif not bool(condition.all()):
        raise error(message)


__all__ = ["require"]
