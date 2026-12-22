"""A Warp kernel launch packed once and replayed on PyTorch's current CUDA stream.

``wp.launch`` converts every argument on every call: a ``wp.from_torch`` wrapper per tensor, a ctypes descriptor per
array and a Warp stream object per call - for the physics-tick kernels with 30 to 100 arguments that costs more host
time than the torch operations they replace. ``CachedLaunch`` records the launch once (``wp.launch(record_cmd=True)``)
and re-packs an argument only when it changes: a tensor when its storage address, shape, strides, dtype or device differ
from the packed descriptor (a zero-copy descriptor, ``wp.from_torch(..., return_ctype=True)``), a scalar when its value
does. The kernel, its arguments and its stream are the ones ``wp.launch`` would use; only the host-side conversion is
skipped.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp
from warp._src.types import is_array


def _tensor_key(tensor: torch.Tensor):
    # The dtype and the device too: a tensor of another dtype (or device) at the same address, shape and strides is
    # re-packed, and wp.from_torch refuses it when it does not match the kernel argument.
    return (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device)


class CachedLaunch:
    """``launch(*args)`` = ``wp.launch(kernel, dim, inputs=args, stream=<PyTorch's current stream>)`` on a CUDA
    device. Array arguments are tensors of the kernel argument's dtype (vector dtypes from their trailing dimension),
    the others Python scalars."""

    def __init__(self, kernel, device: torch.device | str) -> None:
        self.kernel = kernel
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CachedLaunch replays CUDA launches only.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._warp_device = str(self.device)
        self._array_dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in kernel.adj.args]
        self._launch = None
        self._keys: list = []
        self._dim = None
        self._stream_handle = None
        self._stream = None

    def _pack(self, index: int, value):
        dtype = self._array_dtypes[index]
        if dtype is None:
            return value
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Argument {index} of {self.kernel.key} must be a tensor.")
        return wp.from_torch(value, dtype=dtype, requires_grad=False, return_ctype=True)

    def _current_stream(self):
        stream = torch.cuda.current_stream(self.device)
        handle = stream.cuda_stream
        if handle != self._stream_handle:
            self._stream = wp.stream_from_torch(stream)
            self._stream_handle = handle
        return self._stream

    def __call__(self, dim: int | tuple[int, ...], args: Sequence) -> None:
        if len(args) != len(self._array_dtypes):
            raise ValueError(f"{self.kernel.key} takes {len(self._array_dtypes)} arguments, got {len(args)}.")
        if (dim if isinstance(dim, int) else min(dim)) <= 0:
            return
        dtypes = self._array_dtypes
        keys = [_tensor_key(value) if dtype is not None else value for value, dtype in zip(args, dtypes)]
        launch = self._launch
        if launch is None:
            launch = wp.launch(self.kernel, dim=dim, inputs=[self._pack(i, value) for i, value in enumerate(args)],
                               device=self._warp_device, record_cmd=True)
            self._launch, self._keys, self._dim = launch, keys, dim
        else:
            if dim != self._dim:
                launch.set_dim(dim)
                self._dim = dim
            previous = self._keys
            if keys != previous:
                for index, key in enumerate(keys):
                    if key != previous[index]:
                        launch.set_param_at_index(index, self._pack(index, args[index]))
                self._keys = keys
        launch.launch(self._current_stream())


class KernelLaunch:
    """``launch(dim, args)`` on the tensors' device: a CachedLaunch on CUDA, ``wp.launch`` (converting every argument)
    on the CPU - for code that also runs on CPU tensors (the test fakes)."""

    def __init__(self, kernel, device: torch.device | str) -> None:
        self.kernel, self.device = kernel, torch.device(device)
        self._cached = CachedLaunch(kernel, self.device) if self.device.type == "cuda" else None
        self._array_dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in kernel.adj.args]

    def __call__(self, dim: int | tuple[int, ...], args: Sequence) -> None:
        if self._cached is not None:
            self._cached(dim, args)
            return
        if (dim if isinstance(dim, int) else min(dim)) <= 0:
            return
        inputs = [value if dtype is None else wp.from_torch(value, dtype=dtype, requires_grad=False)
                  for value, dtype in zip(args, self._array_dtypes)]
        wp.launch(self.kernel, dim=dim, inputs=inputs, device=str(self.device))


__all__ = ["CachedLaunch", "KernelLaunch"]
