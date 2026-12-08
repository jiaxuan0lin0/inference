"""The continuation-pool state codec's packing of rows (ContinuationStateCodec.capture): a registered fused unit
(core/kernels/fused_units.py).

``pieces`` are the codec's ~130 per-environment fields in its column order (leading dimension = every environment,
any dtype); a packed row is each field's row flattened, converted to ``dtype``, side by side. The specification gathers
and converts every field and concatenates the results (two launches per field, ~260 per capture); the batched form
concatenates the whole fields once - ``torch.cat`` promotes the mixed dtypes to the widest one, which holds every value
of every field exactly (bool, integer and float32 fields to float32 or float64), so the final conversion rounds each
value once, as the per-field conversion does - and gathers the rows once (three launches).
"""

from __future__ import annotations

import torch

from manipulation.tasks.functional_grasping.core.kernels.fused_units import FusedUnit, register


def pack_rows_reference(pieces: list[torch.Tensor], ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    count = len(ids)
    return torch.cat([piece[ids].reshape(count, -1).to(dtype) for piece in pieces], -1)


def pack_rows_batched(pieces: list[torch.Tensor], ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    rows = pieces[0].shape[0]
    return torch.cat([piece.reshape(rows, -1) for piece in pieces], -1)[ids].to(dtype)


PACK_ROWS = register(FusedUnit("continuation_state_pack", pack_rows_reference, pack_rows_batched))

__all__ = ["PACK_ROWS", "pack_rows_batched", "pack_rows_reference"]
