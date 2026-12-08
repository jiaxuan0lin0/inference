"""Batched (fused) semantic units of the collection path, each beside its readable torch specification.

Every unit registered in ``FUSED_UNITS`` has two implementations of one pure function of tensors and plain numbers:

* ``reference``: the readable torch steps - the specification. Changes to the unit's semantics are made here first.
* ``fused``: the same values from fewer launches (one Warp kernel, or a few large torch operations); this is what runs.

Both take the same arguments: tensors (inputs, and the buffers a unit writes in place) and plain numbers. Every design
constant a unit uses (weights, thresholds, rates, time steps) is such an argument, read from the configuration by the
caller - never written into a kernel's source - so changing a weight, a threshold or a level needs no kernel edit.

Registered units (UNIT_MODULES below):

* ``continuation_state_pack`` (stages/adjustontable/continuation_pool/state_pack.py): the continuation-pool codec's row
  packing - one concatenation of the ~130 whole fields and one row gather instead of a gather and a conversion per field
  (~260 -> 3 launches per capture, two captures per control step). Plain torch: no kernel to maintain.
* ``feedforward_bias_parts`` (core/sensing/feedforward_bias_kernel.py): the hand over-limit meter's per-joint feed-forward
  bias parts - one Warp launch per physics tick instead of 29 torch launches.

The physics tick's earlier fused kernels (tick_kernel.py, potential_kernel.py, lift_kernel.py, ...) keep their own
recorded-tick tests (tests/functional_grasping/adjustontable/test_tick_kernels.py and siblings). Design logic (reward
formulas, gates, promotion rules, course levels, stage definitions) is not fused: it stays readable torch.

Maintenance
-----------
After a change to a fused unit (here or one of the physics tick's kernels) or to the code whose inputs the recordings
capture (the tracker's tick state, the lift, the potentials, the codec's fields), two commands from the checkout, each
one job on one GPU of a compute node (srun from the login node only submits it):

1. Re-record the inputs of both replay suites (one short job, about 10 minutes: four 512-environment runs)::

      srun -p Students -A stu --qos=qos_stu_large --gres=gpu:RTX5090:1 -c 12 --mem=96G -t 1:00:00 --cpu-bind=none \
          /home/scc/pb24261876/ws/env_isaaclab/bin/python scripts/functional_grasping/record_replays.py

   It writes ``<records>/<commit>/ticks/stage{0,8,lift,mix}/`` (the recorded-tick replays, ~28 GB) and
   ``<records>/<commit>/fused/<unit>/`` (every unit's calls) and points ``<records>/current`` there.
   ``<records>`` = ``logs/fused_units/records`` of the repository's main checkout (``replay_records_root()``), one
   directory for every worktree. Commit first: an uncommitted tree records under ``<commit>-dirty``.

2. Run both replay suites (a few minutes)::

      srun -p Students -A stu --qos=qos_stu_large --gres=gpu:RTX5090:1 -c 12 --mem=96G -t 1:00:00 --cpu-bind=none \
          env PYTHONPATH=.:third_party OMNI_KIT_ACCEPT_EULA=YES /home/scc/pb24261876/ws/env_isaaclab/bin/python \
          -m pytest -p no:cacheprovider tests/functional_grasping/core/test_fused_units.py \
          tests/functional_grasping/adjustontable/test_tick_kernels.py \
          tests/functional_grasping/adjustontable/test_lift_tick_kernel.py \
          tests/functional_grasping/adjustontable/test_tick_potential_kernel.py \
          tests/functional_grasping/adjustontable/test_target_metrics_kernel.py \
          tests/functional_grasping/adjustontable/test_preparation_record_kernel.py \
          tests/functional_grasping/adjustontable/test_tick_reference_possession.py

   They replay ``<records>/current`` (``FG_FUSED_UNIT_RECORDS`` / ``TICK_CAPTURE_DIR`` choose other record sets): every
   fused unit against its torch reference, every recorded tick through the fused kernels and the torch steps, on copies
   of the recorded inputs, every output and in-place write bit for bit. A suite without records skips.

Changing a fused unit: edit ``reference`` and ``fused`` the same way; adding one: write both functions, then one line
``register(FusedUnit("name", reference, fused))`` (in a module listed in ``UNIT_MODULES``) and call the unit where the
steps ran. Recording by hand: ``FG_FUSED_UNIT_RECORD=<dir>`` during any run saves ``FG_FUSED_UNIT_RECORD_CALLS``
(default 6) calls of every unit, every ``FG_FUSED_UNIT_RECORD_EVERY``-th (default each), as
``<dir>/<unit>/<FG_FUSED_UNIT_RECORD_TAG>rank<r>_<n>.pt``. The Warp kernels of these units sit in this package's modules
with ``fuse_fp=False`` (no contraction, IEEE float32 as PyTorch computes it); Warp caches each module by its source
hash, so an edited kernel recompiles its module once at the next start (3.2 s for feedforward_bias_kernel).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class FusedUnit:
    name: str
    reference: Callable
    fused: Callable

    def __call__(self, *args, **kwargs):
        if _RECORD_DIR is not None:
            _record(self.name, args, kwargs)
        return self.fused(*args, **kwargs)


FUSED_UNITS: dict[str, FusedUnit] = {}

# The modules that register units (imported by load_units, e.g. by the equivalence test). One line per module.
UNIT_MODULES = (
    "manipulation.tasks.functional_grasping.stages.adjustontable.continuation_pool.state_pack",
    "manipulation.tasks.functional_grasping.core.sensing.feedforward_bias_kernel",
)


def register(unit: FusedUnit) -> FusedUnit:
    FUSED_UNITS[unit.name] = unit
    return unit


def load_units() -> dict[str, FusedUnit]:
    import importlib

    for module in UNIT_MODULES:
        importlib.import_module(module)
    return FUSED_UNITS


def replay_records_root() -> Path:
    """``logs/fused_units/records`` of the repository's main checkout - from a worktree too (its ``.git`` file names
    ``<main>/.git/worktrees/<name>``): the one directory of the replay suites' record sets (``<commit>/``, ``current``)."""
    checkout = Path(__file__).resolve().parents[5]
    git = checkout / ".git"
    if git.is_file():
        checkout = Path(git.read_text().split("gitdir:", 1)[1].strip()).parents[2]
    return checkout / "logs" / "fused_units" / "records"


_RECORD_DIR = os.environ.get("FG_FUSED_UNIT_RECORD")
_RECORD_CALLS = int(os.environ.get("FG_FUSED_UNIT_RECORD_CALLS", "6"))
_RECORD_EVERY = int(os.environ.get("FG_FUSED_UNIT_RECORD_EVERY", "1"))
_RECORD_TAG = os.environ.get("FG_FUSED_UNIT_RECORD_TAG", "")
_RECORDED: dict[str, int] = {}
_CALLS: dict[str, int] = {}


def _snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(item) for item in value)
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    return value


def _record(name: str, args, kwargs) -> None:
    call = _CALLS[name] = _CALLS.get(name, 0) + 1
    count = _RECORDED.get(name, 0)
    if count >= _RECORD_CALLS or (call - 1) % _RECORD_EVERY:
        return
    _RECORDED[name] = count + 1
    directory = Path(_RECORD_DIR) / name
    directory.mkdir(parents=True, exist_ok=True)
    rank = os.environ.get("RANK", "0")
    torch.save({"args": _snapshot(args), "kwargs": _snapshot(kwargs)}, directory / f"{_RECORD_TAG}rank{rank}_{count}.pt")


__all__ = ["FUSED_UNITS", "FusedUnit", "load_units", "register", "replay_records_root"]
