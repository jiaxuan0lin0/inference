"""A continuation frame's capture and restore as one launch each (state_codec.ContinuationStateCodec and
paired_memory.PairedMemoryCodec).

A packed frame (state_codec.py) is ~180 per-environment fields side by side: the physical state, the task state's
bindings, the lift command, the physics draws, the sensing episode state (attributes, ticks, rings in episode order)
and, on the recurrent line, the burn-in window's start memory and length. The torch form gathers, converts and
concatenates them field by field: ~150 launches and a concatenation of ~130 tensors per capture, the host time of a
recorder step. Here a column table built once maps every packed column to its field (storage address, element type,
strides) and to the element it reads; one kernel reads every column of every row there and converts it as the torch form
does, and one kernel writes a restore back:

* an integer or boolean element to float32 as torch's conversion rounds it, back by truncation (a boolean: nonzero);
* a tick (``TICK``) relative to the episode's start (int64 arithmetic, then the conversion), back relative to the
  restoring environment's start; the episode tick (``EPISODE_TICK``: count - start, back: start = count - tick);
* a world-frame coordinate (``ORIGIN``) minus the environment origin's axis (float32), back plus it;
* a ring ((rows, N, width), row = tick % rows) in episode order: packed row j is the ring row (count + j) % rows;
* the burn-in window's start memory (``MEMORY``: the latest usable boundary snapshot of the lane, 0 for a lane whose
  episode started at or after it or without one) and its length (``WINDOW``: frame - max(start, snapshot step)).

The values are the torch form's bits (the module compiles without floating-point contraction). The capture also counts
each row's non-finite columns (the candidates' finiteness test, no reduction over the row) and flags each exact column
(an integer field the codec stores) whose float32 value differs from its integer.

A field is a tensor or a getter (an attribute of a task object, a simulator data property) read again at every call:
the table follows a field whose tensor changed (a new address, shape or strides), so nothing is rebound or aliased.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import KernelLaunch

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

F32, I32, I64, BOOL, F64 = 0, 1, 2, 3, 4
DTYPE_CODES = {torch.float32: F32, torch.int32: I32, torch.int64: I64, torch.bool: BOOL, torch.float64: F64}
PLAIN, ORIGIN, TICK, EPISODE_TICK, MEMORY, WINDOW = 0, 1, 2, 3, 4, 5


@wp.func
def _field_offset(field: int, element: int, env: wp.int64, count: wp.int64, env_stride: wp.array(dtype=wp.int64),
                  ring_rows: wp.array(dtype=wp.int32), ring_stride: wp.array(dtype=wp.int64),
                  ring_width: wp.array(dtype=wp.int32)):
    rows = ring_rows[field]
    offset = env * env_stride[field]
    if rows > 0:
        width = ring_width[field]
        j = element // width
        row = (count + wp.int64(j)) % wp.int64(rows)
        offset = offset + row * ring_stride[field] + wp.int64(element - j * width)
    else:
        offset = offset + wp.int64(element)
    return offset


@wp.kernel
def _capture(
    ids: wp.array(dtype=wp.int64),
    column_field: wp.array(dtype=wp.int32),
    column_element: wp.array(dtype=wp.int32),
    column_mode: wp.array(dtype=wp.int32),
    column_axis: wp.array(dtype=wp.int32),
    column_exact: wp.array(dtype=wp.int32),
    field_address: wp.array(dtype=wp.int64),
    field_dtype: wp.array(dtype=wp.int32),
    field_size: wp.array(dtype=wp.int64),
    env_stride: wp.array(dtype=wp.int64),
    ring_rows: wp.array(dtype=wp.int32),
    ring_stride: wp.array(dtype=wp.int64),
    ring_width: wp.array(dtype=wp.int32),
    origins: wp.array2d(dtype=float),
    start: wp.array(dtype=wp.int64),
    count: wp.int64,
    lanes: wp.array(dtype=wp.int64),
    snapshots: wp.array3d(dtype=float),
    snapshot: int,
    snapshot_step: wp.int64,
    episode_start: wp.array(dtype=wp.int64),
    frame: wp.int64,
    paged: int,
    out_rows: wp.array(dtype=wp.int64),
    page_counter: wp.array(dtype=wp.int64),
    pages: wp.int64,
    out: wp.array3d(dtype=float),
    nonfinite: wp.array(dtype=wp.int32),
    inexact: wp.array(dtype=wp.int32),
):
    i, c = wp.tid()
    env = ids[i]
    mode = column_mode[c]
    element = column_element[c]
    value = float(0.0)
    if mode == MEMORY:
        lane = lanes[i]
        if snapshot >= 0:
            if episode_start[lane] < snapshot_step:
                value = snapshots[snapshot, lane, element]
    elif mode == WINDOW:
        lane = lanes[i]
        first = episode_start[lane]
        if snapshot >= 0:
            first = wp.max(first, snapshot_step)
        value = float(frame - first)
    elif mode == EPISODE_TICK:
        value = float(count - start[env])
    else:
        f = int(column_field[c])
        offset = _field_offset(f, element, env, count, env_stride, ring_rows, ring_stride, ring_width)
        dtype = field_dtype[f]
        size = int(field_size[f])
        if dtype == F32:
            value = wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.float32)[offset]
        elif dtype == F64:
            value = float(wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.float64)[offset])
        else:
            integer = wp.int64(0)
            if dtype == I32:
                integer = wp.int64(wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.int32)[offset])
            elif dtype == I64:
                integer = wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.int64)[offset]
            else:
                integer = wp.int64(wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.uint8)[offset])
            if mode == TICK:
                integer = integer - start[env]
            value = float(integer)
            if column_exact[c] != 0:
                if wp.float64(value) != wp.float64(integer):
                    inexact[c] = 1
        if mode == ORIGIN:
            value = value - origins[env, column_axis[c]]
    if not wp.isfinite(value):
        wp.atomic_add(nonfinite, i, 1)
    if paged != 0:
        row = out_rows[i]
        out[int(page_counter[row] % pages), int(row), c] = value
    else:
        out[0, i, c] = value


@wp.kernel
def _restore(
    ids: wp.array(dtype=wp.int64),
    packed: wp.array2d(dtype=float),
    column_field: wp.array(dtype=wp.int32),
    column_element: wp.array(dtype=wp.int32),
    column_mode: wp.array(dtype=wp.int32),
    column_axis: wp.array(dtype=wp.int32),
    column_restore: wp.array(dtype=wp.int32),
    field_address: wp.array(dtype=wp.int64),
    field_dtype: wp.array(dtype=wp.int32),
    field_size: wp.array(dtype=wp.int64),
    env_stride: wp.array(dtype=wp.int64),
    ring_rows: wp.array(dtype=wp.int32),
    ring_stride: wp.array(dtype=wp.int64),
    ring_width: wp.array(dtype=wp.int32),
    origins: wp.array2d(dtype=float),
    start: wp.array(dtype=wp.int64),
    count: wp.int64,
    episode_tick: int,
):
    i, c = wp.tid()
    if column_restore[c] == 0:
        return
    env = ids[i]
    mode = column_mode[c]
    value = packed[i, c]
    if mode == EPISODE_TICK:
        start[env] = count - wp.int64(value)
        return
    if mode == ORIGIN:
        value = value + origins[env, column_axis[c]]
    f = int(column_field[c])
    offset = _field_offset(f, column_element[c], env, count, env_stride, ring_rows, ring_stride, ring_width)
    dtype = field_dtype[f]
    size = int(field_size[f])
    if dtype == F32:
        wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.float32)[offset] = value
    elif dtype == F64:
        wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.float64)[offset] = wp.float64(value)
    elif dtype == BOOL:
        flag = wp.uint8(0)
        if value != 0.0:
            flag = wp.uint8(1)
        wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.uint8)[offset] = flag
    else:
        integer = wp.int64(value)
        if mode == TICK:
            integer = integer + (count - wp.int64(packed[i, episode_tick]))
        if dtype == I32:
            wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.int32)[offset] = wp.int32(integer)
        else:
            wp.array(ptr=wp.uint64(field_address[f]), shape=(size,), dtype=wp.int64)[offset] = integer


@wp.kernel
def _zero_rows(
    ids: wp.array(dtype=wp.int64),
    field_address: wp.array(dtype=wp.int64),
    field_dtype: wp.array(dtype=wp.int32),
    field_size: wp.array(dtype=wp.int64),
    env_stride: wp.array(dtype=wp.int64),
    field_width: wp.array(dtype=wp.int32),
):
    i, f = wp.tid()
    base = ids[i] * env_stride[f]
    size = int(field_size[f])
    dtype = field_dtype[f]
    address = wp.uint64(field_address[f])
    for e in range(field_width[f]):
        offset = base + wp.int64(e)
        if dtype == F32:
            wp.array(ptr=address, shape=(size,), dtype=wp.float32)[offset] = 0.0
        elif dtype == F64:
            wp.array(ptr=address, shape=(size,), dtype=wp.float64)[offset] = wp.float64(0.0)
        elif dtype == BOOL:
            wp.array(ptr=address, shape=(size,), dtype=wp.uint8)[offset] = wp.uint8(0)
        elif dtype == I32:
            wp.array(ptr=address, shape=(size,), dtype=wp.int32)[offset] = wp.int32(0)
        else:
            wp.array(ptr=address, shape=(size,), dtype=wp.int64)[offset] = wp.int64(0)


class RowZero:
    """Rows ``ids`` of a fixed set of per-environment tensors set to zero (False) in one launch: a restore's rebased
    task state (state_codec.ContinuationStateCodec.rebase_task), ~35 index fills before. ``getters`` return the
    (N, ...) tensors (contiguous rows) at every call; a changed tensor (address, shape, strides) rebuilds the table."""

    def __init__(self, getters: list, device):
        self.getters, self.device = list(getters), torch.empty(0, device=device).device     # with its index
        self._keys = None
        self._launch = KernelLaunch(_zero_rows, self.device)

    def _build(self, tensors: list) -> None:
        for tensor in tensors:
            if tensor.device != self.device or tensor.dtype not in DTYPE_CODES or not tensor[0].is_contiguous():
                raise ValueError("A zeroed field must be a tensor with contiguous rows of a supported dtype on "
                                 f"{self.device}; got {tensor.dtype} on {tensor.device}.")
        columns = (
            ([tensor.data_ptr() for tensor in tensors], torch.int64),
            ([DTYPE_CODES[tensor.dtype] for tensor in tensors], torch.int32),
            ([1 + sum((extent - 1) * stride for extent, stride in zip(tensor.shape, tensor.stride()))
              for tensor in tensors], torch.int64),
            ([tensor.stride(0) for tensor in tensors], torch.int64),
            ([tensor[0].numel() for tensor in tensors], torch.int32))
        host = [torch.tensor(values, dtype=dtype) for values, dtype in columns]
        self._tables = [values.pin_memory().to(self.device, non_blocking=True) if self.device.type == "cuda"
                        else values for values in host]

    def __call__(self, ids: torch.Tensor) -> None:
        tensors = [getter() for getter in self.getters]
        keys = [FrameGather._key(tensor) for tensor in tensors]
        if keys != self._keys:
            self._build(tensors)
            self._keys = keys
        if len(ids):
            self._launch((len(ids), len(tensors)), (ids, *self._tables))


@dataclass
class _Field:
    source: torch.Tensor | Callable[[], torch.Tensor]
    ring: bool
    width: int
    tensor: torch.Tensor | None = None


@dataclass
class FrameGather:
    """The column table of a packed frame (module docstring). Columns are added in packed order: ``add`` (a field's
    elements), ``add_episode_tick``, ``add_memory`` / ``add_window`` (capture only, after every restored column).
    ``origins`` (N, 3) the environment origins, ``start`` (N,) int64 the sensing episodes' start ticks (TICK,
    EPISODE_TICK), ``count`` a getter of the current tick count."""

    device: torch.device
    origins: torch.Tensor
    start: torch.Tensor | None = None
    count: Callable[[], int] = lambda: 0
    _fields: list = field(default_factory=list)
    _columns: list = field(default_factory=list)
    _tables: dict | None = None
    _keys: list | None = None
    _no_snapshots: torch.Tensor | None = None
    _dynamic: list = field(default_factory=list)
    _getters: list = field(default_factory=list)
    _seen: list = field(default_factory=list)

    def add(self, source, *, ring: bool = False, mode: int = PLAIN, origin_axes: dict | None = None,
            exact: bool = False, restore: bool = True) -> None:
        """The elements of a field (a tensor or a getter of one): (N, ...) per-environment rows, or with ``ring`` a
        (rows, N, width) ring stored in episode order; ``mode`` PLAIN or TICK for every element, ``origin_axes``
        {element: axis} the world-frame coordinates (ORIGIN); ``exact`` flags its columns for the exactness check;
        ``restore`` whether a restore writes it back."""
        tensor = source() if callable(source) else source
        index = len(self._fields)
        width = (tensor.shape[0] * tensor.shape[2]) if ring else int(np.prod(tensor.shape[1:], dtype=np.int64))
        self._fields.append(_Field(source, ring, width))
        origin_axes = origin_axes or {}
        for element in range(width):
            axis = origin_axes.get(element, -1)
            self._columns.append((index, element, ORIGIN if axis >= 0 else mode, max(axis, 0), int(exact),
                                  int(restore)))
        self._tables = None

    def add_episode_tick(self, restore: bool = True) -> None:
        self._columns.append((0, 0, EPISODE_TICK, 0, 0, int(restore)))
        self._tables = None

    def add_memory(self, width: int) -> None:
        self._columns += [(0, element, MEMORY, 0, 0, 0) for element in range(width)]
        self._tables = None

    def add_window(self) -> None:
        self._columns.append((0, 0, WINDOW, 0, 0, 0))
        self._tables = None

    @property
    def width(self) -> int:
        return len(self._columns)

    def episode_tick_column(self) -> int:
        modes = [mode for _, _, mode, _, _, _ in self._columns]
        return modes.index(EPISODE_TICK) if EPISODE_TICK in modes else 0

    # -- the tables ---------------------------------------------------------------------------------------------------

    def _current(self) -> list:
        """The getters' tensors now (a simulator property brings its buffer up to date)."""
        return [source() for source in self._getters]

    @staticmethod
    def _key(tensor: torch.Tensor):
        return (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype)

    def _build(self, tensors: list) -> None:
        count = max(len(tensors), 1)
        address = np.zeros(count, np.uint64)
        dtype = np.zeros(count, np.int32)
        size = np.zeros(count, np.int64)
        env_stride = np.zeros(count, np.int64)
        ring_rows = np.zeros(count, np.int32)
        ring_stride = np.zeros(count, np.int64)
        ring_width = np.zeros(count, np.int32)
        for index, (item, tensor) in enumerate(zip(self._fields, tensors)):
            if tensor.device != self.device or tensor.dtype not in DTYPE_CODES:
                raise ValueError(f"A frame field must be a {tuple(DTYPE_CODES)} tensor on {self.device}; got "
                                 f"{tensor.dtype} on {tensor.device}.")
            row = tensor[0, 0] if item.ring else tensor[0]
            if not row.is_contiguous():
                raise ValueError("A frame field's per-environment row must be contiguous.")
            if item.ring:
                ring_rows[index], ring_width[index] = tensor.shape[0], tensor.shape[2]
                ring_stride[index], env_stride[index] = tensor.stride(0), tensor.stride(1)
            else:
                env_stride[index] = tensor.stride(0)
            address[index] = tensor.data_ptr()
            dtype[index] = DTYPE_CODES[tensor.dtype]
            # The element span from the address (a strided field's last element included).
            size[index] = 1 + sum((extent - 1) * stride for extent, stride in zip(tensor.shape, tensor.stride()))
        columns = np.asarray(self._columns, dtype=np.int64).reshape(-1, 6)

        def device_array(values, torch_dtype):
            host = torch.as_tensor(values).to(torch_dtype)
            if self.device.type != "cuda":
                return host.to(self.device)
            return host.pin_memory().to(self.device, non_blocking=True)    # no synchronization

        self._tables = dict(
            column_field=device_array(columns[:, 0], torch.int32),
            column_element=device_array(columns[:, 1], torch.int32),
            column_mode=device_array(columns[:, 2], torch.int32),
            column_axis=device_array(columns[:, 3], torch.int32),
            column_exact=device_array(columns[:, 4], torch.int32),
            column_restore=device_array(columns[:, 5], torch.int32),
            field_address=device_array(address.view(np.int64), torch.int64),
            field_dtype=device_array(dtype, torch.int32),
            field_size=device_array(size, torch.int64),
            env_stride=device_array(env_stride, torch.int64),
            ring_rows=device_array(ring_rows, torch.int32),
            ring_stride=device_array(ring_stride, torch.int64),
            ring_width=device_array(ring_width, torch.int32))
        # The pinned sources stay alive until the copies are done (the next rebuild replaces them).
        self._keys = [self._key(tensor) for tensor in tensors]
        self._seen = [tensors[index] for index in self._dynamic]

    def _ensure(self) -> dict:
        """The tables of the fields' current tensors: a getter's tensor object seen at the last build passes at once
        (host identity), another one by its storage key; a changed key rebuilds the tables."""
        if self._tables is None:
            self._dynamic = [index for index, item in enumerate(self._fields) if callable(item.source)]
            self._getters = [self._fields[index].source for index in self._dynamic]
            self._build([item.source() if callable(item.source) else item.source for item in self._fields])
            return self._tables
        current = self._current()
        for position, (tensor, seen) in enumerate(zip(current, self._seen)):
            if tensor is seen:
                continue
            index = self._dynamic[position]
            if self._key(tensor) != self._keys[index]:
                tensors = [item.source for item in self._fields]
                for slot, value in zip(self._dynamic, current):
                    tensors[slot] = value
                self._build(tensors)
                return self._tables
            self._seen[position] = tensor
        return self._tables

    def _launcher(self, kernel):
        name = "_launch_" + kernel.key
        launch = self.__dict__.get(name)
        if launch is None:
            launch = self.__dict__[name] = KernelLaunch(kernel, self.device)
        return launch

    # -- capture and restore ------------------------------------------------------------------------------------------

    def capture(self, ids: torch.Tensor, columns: int, out: torch.Tensor, nonfinite: torch.Tensor,
                inexact: torch.Tensor, memory: tuple | None = None, pages: tuple | None = None) -> None:
        """Rows ``ids`` (k,) int64 of the first ``columns`` columns into ``out`` (k, columns) float32 - or, with
        ``pages`` = (rows (k,) int64, counter (R,) int64, modulo), into ``out`` (modulo, R, >= columns) at
        [counter[rows[i]] % modulo, rows[i]] (a ring of frames); ``nonfinite`` (k,) int32 zeroed here, each row's
        non-finite column count; ``inexact`` (width,) int32 set where an exact column's value is no float32 integer.
        ``memory``: (lanes (k,) int64, snapshots (B, lanes + 1, width), snapshot slot or -1, its step, the lanes'
        episode starts, the frame) for MEMORY / WINDOW columns."""
        tables = self._ensure()
        nonfinite.zero_()
        rows = len(ids)
        if not rows or not columns:
            return
        if memory is None:
            if self._no_snapshots is None:
                self._no_snapshots = torch.zeros(1, 1, 1, device=self.device)
            memory = (ids, self._no_snapshots, -1, 0, ids, 0)
        lanes, snapshots, snapshot, snapshot_step, episode_start, frame = memory
        start = self.start if self.start is not None else ids
        if pages is None:
            out, pages = out.unsqueeze(0), (ids, ids, 1)
            paged = 0
        else:
            paged = 1
        t = tables
        self._launcher(_capture)((rows, columns), (
            ids, t["column_field"], t["column_element"], t["column_mode"], t["column_axis"], t["column_exact"],
            t["field_address"], t["field_dtype"],
            t["field_size"], t["env_stride"], t["ring_rows"], t["ring_stride"], t["ring_width"], self.origins, start,
            int(self.count()), lanes, snapshots, int(snapshot), int(snapshot_step), episode_start, int(frame), paged,
            pages[0], pages[1], int(pages[2]), out, nonfinite, inexact))

    def restore(self, ids: torch.Tensor, packed: torch.Tensor) -> None:
        """Write the restored columns of ``packed`` (k, columns) float32 back into rows ``ids`` (k,) int64."""
        tables = self._ensure()
        rows, columns = packed.shape
        if not rows or not columns:
            return
        start = self.start if self.start is not None else ids
        t = tables
        self._launcher(_restore)((rows, columns), (
            ids, packed, t["column_field"], t["column_element"], t["column_mode"], t["column_axis"],
            t["column_restore"], t["field_address"], t["field_dtype"], t["field_size"], t["env_stride"], t["ring_rows"], t["ring_stride"],
            t["ring_width"], self.origins, start, int(self.count()), self.episode_tick_column()))


__all__ = ["BOOL", "DTYPE_CODES", "EPISODE_TICK", "F32", "F64", "FrameGather", "I32", "I64", "MEMORY", "ORIGIN",
           "PLAIN", "RowZero", "TICK", "WINDOW"]
