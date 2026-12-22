"""Batch diagnostic reductions without a host/device round trip per target."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch


@dataclass(frozen=True, eq=False)
class MetricTable:
    """Per-row scalars of one metric family as one log entry (Codex final review #12: the continuation pool's
    per-target metrics, built from indexed tensors with one host transfer per update instead of a key per value).
    Value (r, c) has the tag ``heads[c]/rows[r]/tails[c]`` (``rows``: e.g. target ids, or target/tick/source). A run
    that writes per-target scalars to TensorBoard expands it (scalars); a run above PER_TARGET_TENSORBOARD_LIMIT writes
    it whole to its target_metrics file under the same tags."""

    rows: np.ndarray
    """(R,) str."""
    heads: tuple[str, ...]
    tails: tuple[str, ...]
    values: np.ndarray
    """(R, C) float64."""
    present: np.ndarray | None = None
    """None (every cell), or (R, C) bool: the cells that have a value (a pooled [sum, count] table's cells with a
    non-zero count, PairTable); the others have no tag, as a dropped scalar."""

    def tags(self, prefix: str = "") -> np.ndarray:
        """(R, C) str: the tags, ``prefix`` first (vectorized string ufuncs)."""
        heads = np.asarray([prefix + head + "/" for head in self.heads])
        tails = np.asarray(["/" + tail for tail in self.tails])
        return np.strings.add(np.strings.add(heads[None, :], np.asarray(self.rows, dtype=np.str_)[:, None]),
                              tails[None, :])

    def cells(self, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
        """((N,) str tags, (N,) float64 values) of the cells that have a value, row-major."""
        tags, values = self.tags(prefix), np.asarray(self.values, dtype=np.float64)
        if self.present is None:
            return tags.ravel(), values.ravel()
        return tags[self.present], values[self.present]

    def encoded_cells(self, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
        """cells() with UTF-8 bytes tags (the target_metrics files'), joined as bytes over the cells that have a value
        only (12-20, fix 4: the (R, C) unicode tags of a large run's report, then encoded, took ~2 s per report)."""
        def encoded(strings):
            return np.strings.encode(np.asarray(strings, dtype=np.str_), "utf-8")

        heads, tails = encoded([prefix + head + "/" for head in self.heads]), encoded(["/" + tail for tail in self.tails])
        rows, values = encoded(self.rows), np.asarray(self.values, dtype=np.float64)
        if self.present is None:
            return (np.strings.add(np.strings.add(heads[None, :], rows[:, None]), tails[None, :]).ravel(),
                    values.ravel())
        row, column = np.nonzero(self.present)
        return np.strings.add(np.strings.add(heads[column], rows[row]), tails[column]), values[row, column]

    def column(self, head: str, tail: str) -> np.ndarray:
        """(R,) the values of the column (head, tail)."""
        return self.values[:, list(zip(self.heads, self.tails)).index((head, tail))]

    def scalars(self, prefix: str = "") -> dict[str, float]:
        tags, values = self.cells(prefix)
        return dict(zip(tags.tolist(), values.tolist()))


class EpisodePair(NamedTuple):
    """One step log's contribution to an episode metric as a device-side [sum, count] pair (0-d tensors), for a value
    that exists only for some batches (e.g. a rate over sampled seconds): ``count`` 0 adds nothing, so the logged
    mean is over the batches that had it and the tag is dropped when no batch did (metric_totals) - without the host
    read a Python ``if`` on the value would need."""

    sum: torch.Tensor
    count: torch.Tensor


@dataclass(frozen=True, eq=False)
class PairTable:
    """Per-target [sum, count] pairs of one metric family as arrays: the pairs ``{f"{head}/{id}/{tails[c]}": [sums[r, c],
    counts[r, c]]}`` (``ids`` (R,) int64 target ids, ``sums`` / ``counts`` (R, C) float64) of an episode-totals entry
    (local_episode_totals; its key names the family). Pooled over the ranks as those pairs are (pool_episode_totals: by
    target id, sums and counts added in rank order) and turned into a MetricTable of the means, a cell whose (pooled)
    count is 0 without a value - the scalar pairs' semantics, without a key per pair."""

    head: str
    tails: tuple[str, ...]
    ids: np.ndarray
    sums: np.ndarray
    counts: np.ndarray

    def means(self) -> MetricTable:
        """The table's means (``sums / counts``) where the count is non-zero."""
        present = self.counts != 0
        values = np.divide(self.sums, self.counts, out=np.zeros_like(self.sums), where=present)
        return MetricTable(rows=np.asarray(self.ids, dtype=np.int64).astype(np.str_), heads=(self.head,) * len(self.tails),
                           tails=self.tails, values=values, present=present)

    @staticmethod
    def pooled(tables: list["PairTable"]) -> "PairTable":
        """Every rank's table of one family (rank order) pooled by target id (ascending): per id and column the sums
        and the counts added from 0.0 in rank order - the by-key pooling of the scalar pairs, value for value."""
        first = tables[0]
        if any(table.head != first.head or table.tails != first.tails for table in tables):
            raise ValueError(f"The ranks' {first.head} tables have different columns")
        ids = np.concatenate([np.asarray(table.ids, dtype=np.int64) for table in tables])
        unique, inverse = np.unique(ids, return_inverse=True)
        sums = np.zeros((len(unique), len(first.tails)), dtype=np.float64)
        counts = np.zeros_like(sums)
        # np.add.at is unbuffered: the rows are added in their (rank) order.
        np.add.at(sums, inverse.reshape(-1), np.concatenate([table.sums for table in tables]))
        np.add.at(counts, inverse.reshape(-1), np.concatenate([table.counts for table in tables]))
        return PairTable(head=first.head, tails=first.tails, ids=unique, sums=sums, counts=counts)


def expand_tables(metrics):
    """``metrics`` with every MetricTable entry replaced by its scalars (the console's view)."""
    if not any(isinstance(value, MetricTable) for value in metrics.values()):
        return metrics
    expanded = {}
    for key, value in metrics.items():
        if isinstance(value, MetricTable):
            expanded.update(value.scalars())
        else:
            expanded[key] = value
    return expanded


def writer_means_view(logger, means):
    """The writer process's episode means of one report: every MetricTable expanded into its scalars (a run within
    PER_TARGET_TENSORBOARD_LIMIT); above it, only the per-target episode family's tables (TARGET_EPISODE_FAMILY: the
    cells a stage's readable names rename one by one, AdjustOnTable's ``Targets/<id>/...``), every other table whole
    (12-20, fix 4: in a large run the expanded tables cost ~3 s of Python per report
    in the writer, which then fell behind the updates and dropped reports). A whole table's cells go to the
    target_metrics file as arrays (divert_target_metrics) and to the console as their families' sums from its columns
    (console_tables): the tags and the sums the expanded cells gave. A console that reads the cells one by one expands
    them itself (expand_tables)."""
    if not diverts_target_metrics(logger):
        return expand_tables(means)
    view = {}
    for key, value in means.items():
        if isinstance(value, MetricTable) and TARGET_EPISODE_FAMILY in value.heads:
            view.update(value.scalars())
        else:
            view[key] = value
    return view


def metric_totals(entries):
    """Return host sums/counts; copy tensor values once per device, never upload host scalars. A tensor adds its elements
    and their number; an EpisodePair adds its sum and its count (a tag whose pairs all had count 0 keeps count 0: the
    means drop it)."""
    totals, tensors = {}, {}
    for entry in entries:
        for key, value in entry.items():
            if isinstance(value, MetricTable):
                # Already means (a writer's report, writer_means_view): as it is.
                totals[key] = value
                continue
            totals.setdefault(key, [0.0, 0])
            if isinstance(value, EpisodePair):
                parts = tensors.setdefault(value.sum.device, [])
                parts.append((key, value.sum.detach().reshape(1), 0))
                parts.append((key, value.count.detach().reshape(1), 1))
            elif isinstance(value, torch.Tensor):
                tensors.setdefault(value.device, []).append((key, value.detach().reshape(-1), None))
            elif isinstance(value, (int, float)):
                totals[key][0] += float(value)
                totals[key][1] += 1
            else:
                tensors.setdefault(torch.device("cpu"), []).append((key, torch.as_tensor(value).reshape(-1), None))
    for entries in tensors.values():
        values = torch.cat([value for _, value, _ in entries]).to(torch.float64).cpu().tolist()
        offset = 0
        for key, tensor, part in entries:
            count = tensor.numel()
            if part is None:
                totals[key][0] += sum(values[offset:offset + count])
                totals[key][1] += count
            else:
                totals[key][part] += values[offset]
            offset += count
    return totals


PER_TARGET_TENSORBOARD_LIMIT = 64
"""A run with more than this many targets (``logger.target_ids``) keeps every scalar whose tag names a target (a path
segment ``<id>``, ``target_<id>`` or a parent grasp's ``grasp_<id>``) out of TensorBoard: per log call those values
go, under the same tag, to ``<log_dir>/target_metrics/it_<iteration:06d>.npz`` (``tags``: UTF-8 bytes, ``values``:
float64; read_target_metrics). A run with at most this many targets writes everything to TensorBoard."""


def diverts_target_metrics(logger) -> bool:
    """Whether this run keeps its per-target scalars out of TensorBoard (more than PER_TARGET_TENSORBOARD_LIMIT)."""
    return len(getattr(logger, "target_ids", None) or ()) > PER_TARGET_TENSORBOARD_LIMIT


def names_a_target(tag: str, ids: frozenset) -> bool:
    """Whether a tag is per target: a part is a target id (or ``target_<id>``), or a parent grasp's ``grasp_<id>``
    (the ladder sampler's grasp-level columns, as many as the grasps)."""
    return any(part in ids or (part.startswith("target_") and part[7:] in ids)
               or (part.startswith("grasp_") and part[6:].isdigit()) for part in tag.split("/"))


def _target_tags(logger):
    """None, or (target id strings, {tag: names a target}) for a run that keeps per-target scalars out of TensorBoard.
    The answers are memoized on the logger (the same tags at every log call) and rebuilt when target_ids changes."""
    if not diverts_target_metrics(logger):
        return None
    ids = tuple(logger.target_ids)
    cached = logger.__dict__.get("_target_tag_answers")
    if cached is None or cached[0] != ids:
        cached = logger.__dict__["_target_tag_answers"] = (ids, frozenset(str(int(t)) for t in ids), {})
    return cached[1], cached[2]


def divert_target_metrics(logger, metrics, *, loss: bool = False):
    """``metrics`` without its per-target entries when the run has more than PER_TARGET_TENSORBOARD_LIMIT targets
    (the same mapping otherwise). The per-target values are buffered on the logger under their TensorBoard tag
    (``Loss/<key>`` for loss entries, ``Episode/<key>`` for plain episode keys) for flush_target_metrics. The caller's
    mapping is not modified."""
    diverted = _target_tags(logger)
    if diverted is None or not metrics:
        # MetricTable entries become their scalars (a run that writes per-target scalars to TensorBoard).
        return expand_tables(metrics) if metrics else metrics
    ids, answers = diverted
    buffer = logger.__dict__.setdefault("_target_metric_buffer", {})
    kept = {}
    for key, value in metrics.items():
        if isinstance(value, MetricTable):
            # Whole: its tags and values go to the file as arrays.
            logger.__dict__.setdefault("_target_metric_tables", []).append(("Loss/" if loss else "", value))
            continue
        tag = "Loss/" + key if loss else (key if "/" in key else "Episode/" + key)
        per_target = answers.get(tag)
        if per_target is None:
            per_target = answers[tag] = names_a_target(tag, ids)
        if per_target:
            buffer[tag] = float(value)
        else:
            kept[key] = value
    return kept


# The prefix of the console's family sums (console_view, console_tables).
CONSOLE_SUM = "Console/sum/"


def console_view(logger, metrics):
    """The console's view of ``metrics`` (scalars, MetricTable entries already expanded): for a run above
    PER_TARGET_TENSORBOARD_LIMIT targets, without the entries that name a target - the console then prints the
    aggregates only, as TensorBoard does, the per-target values going to the target_metrics files - plus, per family of
    dropped entries, their sum under ``Console/sum/<tag with its target field replaced by *>`` (e.g.
    ``Console/sum/ContinuationPool/*/0/original/episodes``) for the console's totals; the same mapping otherwise. The
    per-tag answers are memoized on the logger (divert_target_metrics' memo, under ("console", tag) keys). An entry
    already a family sum (``Console/sum/...``, console_tables' reduction of a table) adds to its family unchanged (Codex
    r13: scanned again, a ladder row equal to some target id became a second target field under a doubled prefix, and
    the console's totals read 0)."""
    diverted = _target_tags(logger)
    if diverted is None or not metrics:
        return metrics
    ids, answers = diverted
    kept, sums = {}, {}
    for key, value in metrics.items():
        family = answers.get(("console", key))
        if family is None and key.startswith(CONSOLE_SUM):
            family = answers[("console", key)] = key
        elif family is None:
            # The first segment naming a target is the target field (a later tick or row may equal some target id).
            parts = key.split("/")
            hit = next((k for k, part in enumerate(parts)
                        if part in ids or (part.startswith("target_") and part[7:] in ids)), None)
            family = answers[("console", key)] = (
                "" if hit is None else CONSOLE_SUM + "/".join(parts[:hit] + ["*"] + parts[hit + 1:]))
        if family:
            sums[family] = sums.get(family, 0.0) + float(value)
        else:
            kept[key] = value
    kept.update(sums)
    return kept


def console_tables(logger, metrics):
    """``metrics`` for the console: every MetricTable entry expanded into its scalars (a run within the per-target
    limit), or - above it, where console_view keeps only the families' sums - reduced to those sums straight from the
    table's columns (Codex r11: four columns over 5,030 targets made 20,120 keys for four sums each update): per table
    column and per row tail after the row's first (target) segment, ``Console/sum/<head>/*/<row tail>/<tail>``, the
    keys console_view gives the expanded cells. The tables themselves go to the target_metrics files elsewhere."""
    if _target_tags(logger) is None:
        return expand_tables(metrics)
    reduced = {}
    for key, value in metrics.items():
        if not isinstance(value, MetricTable):
            reduced[key] = value
            continue
        rows = np.asarray(value.rows, dtype=np.str_)
        tails = np.strings.partition(rows, "/")[2] if len(rows) else rows
        unique, inverse = np.unique(tails, return_inverse=True)
        sums = np.zeros((len(unique), len(value.heads)), dtype=np.float64)
        cells = np.asarray(value.values, dtype=np.float64)
        present = np.ones(cells.shape, dtype=bool) if value.present is None else value.present
        np.add.at(sums, inverse.reshape(-1), np.where(present, cells, 0.0))
        # A family exists where one of its cells has a value (the expanded scalars' families).
        found = np.zeros(sums.shape, dtype=bool)
        np.logical_or.at(found, inverse.reshape(-1), present)
        for row, has, tail_row in zip(sums.tolist(), found.tolist(), unique.tolist()):
            for total, kept, head, tail in zip(row, has, value.heads, value.tails):
                if not kept:
                    continue
                tag = CONSOLE_SUM + "/".join(part for part in (head, "*", tail_row, tail) if part)
                reduced[tag] = reduced.get(tag, 0.0) + total
    return reduced


def flush_target_metrics(logger, iteration) -> None:
    """Write the per-target scalars buffered during this log call (the rank with a writer); nothing is written for a
    log call without any."""
    buffer = logger.__dict__.pop("_target_metric_buffer", None) or {}
    tables = logger.__dict__.pop("_target_metric_tables", None) or []
    if (not buffer and not tables) or getattr(logger, "writer", None) is None or getattr(logger, "log_dir", None) is None:
        return
    from pathlib import Path

    # The writer process's node-local copy of the run directory (LogWriter), else the run directory.
    folder = Path(getattr(logger, "staging_dir", None) or logger.log_dir) / "target_metrics"
    folder.mkdir(parents=True, exist_ok=True)
    # UTF-8 bytes, not a unicode array: a quarter of the data to deflate.
    tags = [np.strings.encode(np.asarray(list(buffer), dtype=np.str_), "utf-8")]
    values = [np.fromiter(buffer.values(), dtype=np.float64, count=len(buffer))]
    for prefix, table in tables:
        table_tags, table_values = table.encoded_cells(prefix)
        tags.append(table_tags)
        values.append(table_values)
    write_npz(folder / f"it_{int(iteration):06d}.npz", tags=np.concatenate(tags), values=np.concatenate(values))


TARGET_METRICS_COMPRESSLEVEL = 3
"""The target_metrics files' deflate level (12-20, fix 4; a large run's report on one core: numpy's
savez_compressed 1.0 s for 6.9 MB, level 3 0.33 s for 8.3 MB, level 1 0.28 s for 9.0 MB)."""


def write_npz(path, **arrays) -> None:
    """np.savez_compressed's file (a zip of .npy members, np.load reads it) at TARGET_METRICS_COMPRESSLEVEL."""
    import zipfile

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=TARGET_METRICS_COMPRESSLEVEL) as archive:
        for name, array in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.asanyarray(array), allow_pickle=False)


def read_target_metrics(run_dir, prefixes=("",)) -> dict:
    """{tag: {iteration: value}} from a run's target_metrics/it_*.npz, the tags starting with any of ``prefixes``."""
    import numpy as np
    from pathlib import Path

    result = {}
    prefixes = tuple(prefixes)
    for path in sorted((Path(run_dir) / "target_metrics").glob("it_*.npz")):
        iteration = int(path.stem.removeprefix("it_"))
        with np.load(path) as data:
            tags = data["tags"]
            tags = [tag.decode() for tag in tags.tolist()] if tags.dtype.kind == "S" else tags.tolist()
            for tag, value in zip(tags, data["values"].tolist()):
                if tag.startswith(prefixes):
                    result.setdefault(tag, {})[iteration] = value
    return result


def write_scalar_metrics(logger, metrics, iteration):
    """TensorBoard accepts one summary containing all tags, avoiding one queued event per tag. Returns the metrics
    written there (a run with more than PER_TARGET_TENSORBOARD_LIMIT targets keeps its per-target ones for
    flush_target_metrics)."""
    metrics = divert_target_metrics(logger, metrics)
    if logger.logger_type == "tensorboard" and getattr(logger.writer, "file_writer", None) is not None:
        from tensorboard.compat.proto.summary_pb2 import Summary
        summary = Summary(value=[Summary.Value(tag=key if "/" in key else "Episode/" + key,
                                               simple_value=value) for key, value in metrics.items()])
        logger.writer.file_writer.add_summary(summary, iteration)
    else:
        for key, value in metrics.items():
            logger.writer.add_scalar(key if "/" in key else "Episode/" + key, value, iteration)
    return metrics


class _ScalarEvents:
    """Stands in for the SummaryWriter's ``add_scalar``: each value is built by TensorBoard's own ``scalar`` (the
    conversion ``add_scalar`` applies), and consecutive values of one step are kept together for one event."""

    def __init__(self):
        self.events = []

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False,
                   double_precision=False) -> None:
        from torch.utils.tensorboard.summary import scalar

        summary = scalar(tag, scalar_value, new_style=new_style, double_precision=double_precision)
        key = (None if global_step is None else int(global_step), walltime)
        if self.events and self.events[-1][0] == key:
            self.events[-1][1].extend(summary.value)
        else:
            self.events.append((key, list(summary.value)))


@contextmanager
def one_event_per_step(logger):
    """While the block runs, ``logger.writer.add_scalar`` collects its values; on leaving, each run of consecutive
    values with the same step is written as one TensorBoard event (instead of one event per value). The logged
    (tag, step, value) sequence is the same; only the event packaging and wall-time stamps differ. Writers without a
    TensorBoard event file (tests' doubles, other logger types) receive their ``add_scalar`` calls unchanged."""
    writer = logger.writer
    file_writer = getattr(writer, "file_writer", None) if getattr(logger, "logger_type", None) == "tensorboard" else None
    if file_writer is None:
        yield
        return
    from tensorboard.compat.proto.summary_pb2 import Summary

    events = _ScalarEvents()
    logger.writer = events
    try:
        yield
    finally:
        logger.writer = writer
        for (step, walltime), values in events.events:
            file_writer.add_summary(Summary(value=values), step, walltime)


def local_episode_totals(logger):
    """This rank's episode totals of the update: {tag: [sum, count]} pairs (the non-target summaries in their fixed
    layouts, every tag every update) and {family: PairTable} entries (per-target families as arrays); a MetricTable entry
    (one process: a sampler's per-target means, ResetScene.sampling_metric_totals) is already a mean."""
    totals = metric_totals(logger.ep_extras)
    provider = getattr(logger, "sampling_metrics_provider", None)
    if provider is not None:
        # [sum, count] pairs (ResetScene.sampling_metric_totals): a rank without a target's episodes adds count 0.
        _update_totals(totals, {key: value if isinstance(value, (PairTable, MetricTable))
                                else [float(value[0]), float(value[1])] for key, value in provider().items()})
    accumulator = getattr(logger, "target_metric_accumulator", None)
    if accumulator is not None:
        _update_totals(totals, accumulator.drain())
    # A stage's own [sum, count] accumulators (drain() -> {tag: [sum, count]}, e.g. AdjustOnTable's K11 per-target log,
    # core/mdp/reference_contact.KeptEndpointLog): pooled over the ranks like every pair above.
    for extra in getattr(logger, "episode_total_accumulators", ()):
        _update_totals(totals, extra.drain())
    return totals


def _cell_tags(table) -> np.ndarray:
    """Every cell's tag of a PairTable or MetricTable (with or without a value)."""
    if isinstance(table, MetricTable):
        return table.tags().ravel()
    return MetricTable(rows=np.asarray(table.ids, dtype=np.int64).astype(np.str_), heads=(table.head,) * len(table.tails),
                       tails=table.tails, values=table.sums).tags().ravel()


def _update_totals(totals, entries) -> None:
    """``totals.update(entries)`` with a table entry replacing, as the scalar pairs it stands for did, an earlier
    source's pair whose tag is one of its cells (e.g. a reset's per-target scalars left in the step extras before the
    logger deferred them: the table's cell wins, and has no value where its count is 0). The scan touches the earlier
    pairs under the table's heads only; the cells' tags are built only when one is there."""
    for key, value in entries.items():
        if isinstance(value, (PairTable, MetricTable)):
            heads = tuple({head + "/" for head in (value.heads if isinstance(value, MetricTable) else (value.head,))})
            earlier = [tag for tag, pair in totals.items()
                       if not isinstance(pair, (PairTable, MetricTable)) and tag.startswith(heads)]
            if earlier:
                cells = set(_cell_tags(value).tolist())
                for tag in earlier:
                    if tag in cells:
                        del totals[tag]
        totals[key] = value


def totals_means(totals):
    """The means of one process's episode totals: a pair's ``sum / count`` (dropped at count 0), a PairTable's means
    table, a MetricTable as it is."""
    means = {}
    for key, value in totals.items():
        if isinstance(value, PairTable):
            means[key] = value.means()
        elif isinstance(value, MetricTable):
            means[key] = value
        elif value[1]:
            means[key] = value[0] / value[1]
    return means


def pool_episode_totals(every_rank):
    """Every rank's local_episode_totals (rank order) pooled: a pair's sums and counts added by key from 0.0 in rank
    order, a tag dropped only when its POOLED count is 0 (never per rank before pooling); a family's PairTables pooled
    by target id (PairTable.pooled) - then the means (the pairs' ``sum / count``, the tables' means tables)."""
    sums: dict[str, list[float]] = {}
    tables: dict[str, list[PairTable]] = {}
    for totals in every_rank:
        for key, value in totals.items():
            if isinstance(value, PairTable):
                tables.setdefault(key, []).append(value)
                continue
            total, count = value
            aggregate = sums.setdefault(key, [0.0, 0.0])
            aggregate[0] += total
            aggregate[1] += count
    means = {key: total / count for key, (total, count) in sums.items() if count}
    means.update({key: PairTable.pooled(parts).means() for key, parts in tables.items()})
    return means


def episode_means(logger):
    # DistributedLogger has already drained every rank and pooled sums/counts (the writer's logger: its pooled means,
    # writer_means_view's MetricTables as they are, TaskLogger.write_log).
    if logger.gpu_world_size == 1:
        return totals_means(local_episode_totals(logger))
    return totals_means(metric_totals(logger.ep_extras))


TARGET_EPISODE_FAMILY = "Metrics/target"
"""TargetEpisodeMetrics' family: its tags ``Metrics/target/<id>/<name>``."""

TARGET_FAULT_FAMILY = "Metrics/target_solver_fault"
"""TargetEpisodeMetrics' solver-fault family: ``Metrics/target_solver_fault/<id>/episode_rate`` - the target's ending
episodes the solver fault ended (core/newton/solver_health.py), which every other statistic leaves out: a target whose
episodes fault systematically (e.g. an object's own table contacts overflowing the constraint rows) shows here."""


class TargetEpisodeMetrics:
    """Mean of per-reset target means, matching the previous logger's weighting; and per target its ending episodes
    and those the solver fault ended (``ended`` / ``faults``, counted episodes or not).

    Accumulate on the simulation device. Only the rollout boundary exports the
    small target/metric table; labels stay int64 throughout.
    """
    def __init__(self, target_ids, device):
        self.host_labels = sorted(target_ids)
        self.host_label_array = np.asarray(self.host_labels, dtype=np.int64)
        self.labels = torch.tensor(self.host_labels, device=device, dtype=torch.long)
        self.names = None
        self.sums = None
        self.counts = torch.zeros(len(target_ids), device=device, dtype=torch.float64)
        self.ended = torch.zeros(len(target_ids), device=device, dtype=torch.float64)
        self.faults = torch.zeros_like(self.ended)

    def bind_names(self, names) -> None:
        """The metric columns' names: the first add's (or a fused add's, core/rl/target_episode_kernel.py, before its
        first launch); the same names at every later add."""
        names = tuple(names)
        if self.names is None:
            self.names = names
            self.sums = torch.zeros((len(self.labels), len(names)), device=self.labels.device, dtype=torch.float64)
        elif self.names != names:
            raise ValueError("Target episode metric columns changed during training")

    def add(self, labels, values):
        self.bind_names(values)
        labels = labels.detach().long()
        slots = torch.searchsorted(self.labels, labels).clamp_max(len(self.labels) - 1)
        valid = (labels >= 0) & (self.labels[slots] == labels)
        rows = torch.stack(tuple(values.values()), dim=1).detach().to(torch.float64)
        counts = torch.zeros_like(self.counts).scatter_add_(0, slots, valid.to(torch.float64))
        sums = torch.zeros_like(self.sums).index_add_(0, slots, rows.masked_fill(~valid[:, None], 0))
        self.sums.add_(sums / counts.clamp_min(1)[:, None])
        self.counts.add_(counts > 0)

    def count_ended(self, labels, faulted):
        """The torch path's ending episodes (``labels`` (E,) their targets, ``faulted`` (E,) bool: ended by the solver
        fault) into ``ended`` / ``faults`` (the fused path: core/rl/target_episode_kernel.py)."""
        labels = labels.detach().long()
        slots = torch.searchsorted(self.labels, labels).clamp_max(len(self.labels) - 1)
        valid = (labels >= 0) & (self.labels[slots] == labels)
        self.ended.index_add_(0, slots, valid.to(torch.float64))
        self.faults.index_add_(0, slots, (valid & faulted).to(torch.float64))

    @torch.inference_mode()
    def drain(self):
        """One host transfer: {"Metrics/target": PairTable} - per target with a counted episode since the last drain
        (count != 0) its column sums and its count (the pairs ``Metrics/target/<id>/<name>``: [sum, count]), none before
        the first add -; {TARGET_FAULT_FAMILY: PairTable} - per target with an ending episode its solver faults over its
        ending episodes -; and the pairs ``Metrics/solver/fault_target_share`` (the targets with an ending episode that
        had a fault) and ``Metrics/solver/fault_episode_rate`` (faulted over ending episodes)."""
        parts = (self.counts[:, None], self.ended[:, None], self.faults[:, None])
        rows = torch.cat(parts if self.sums is None else (*parts, self.sums), dim=1).cpu().numpy()
        self.clear()
        ended, faults = rows[:, 1], rows[:, 2]
        present = ended != 0
        out = {}
        if present.any():   # a host array
            out[TARGET_FAULT_FAMILY] = PairTable(
                head=TARGET_FAULT_FAMILY, tails=("episode_rate",), ids=self.host_label_array[present],
                sums=faults[present, None], counts=ended[present, None])
            out["Metrics/solver/fault_target_share"] = [float(np.count_nonzero(faults[present])), float(present.sum())]
            out["Metrics/solver/fault_episode_rate"] = [float(faults.sum()), float(ended.sum())]
        if self.names is not None:
            seen = rows[:, 0] != 0
            out[TARGET_EPISODE_FAMILY] = PairTable(
                head=TARGET_EPISODE_FAMILY, tails=self.names, ids=self.host_label_array[seen], sums=rows[seen, 3:],
                counts=np.repeat(rows[seen, :1], len(self.names), axis=1))
        return out

    @torch.inference_mode()
    def clear(self):
        if self.sums is not None:
            self.sums.zero_()
        self.counts.zero_()
        self.ended.zero_()
        self.faults.zero_()
