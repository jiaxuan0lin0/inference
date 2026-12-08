"""Rank 0's log writer: a spawned process that writes what TaskLogger.log hands it.

The training process keeps every read of live state (the cross-rank gathers, the drains of the episode accumulators,
the course's metrics, the one copy of the action std) and puts the resulting plain host values - per-target data as
MetricTables (arrays), not a key per value - on a queue without waiting; the writer process formats the console report,
writes the TensorBoard events and the per-target metric files (TaskLogger.write_log, the same code that ran
synchronously before). While the writer runs, the training process's ``sys.stdout`` forwards its text through the same
queue, so the console keeps the order of the training process's own prints and the reports.

At most MAX_PENDING_UPDATES reports wait for the writer; a further one is dropped (never waited for): ``dropped_updates``
counts them, and the writer logs the count with every report it writes (``Perf/log_writer_dropped_updates``).

The writer runs on the last WRITER_CPUS CPUs of the training process's affinity (the run's CPU set; the trainer keeps
them too: its thread budgets leave them mostly idle) and writes its files - the TensorBoard events and target_metrics/ -
into node-local RAM (a directory of its own under /dev/shm); it copies them into the run directory (the events files
by appending their new bytes, each target_metrics file whole under a temporary name, then renamed and removed from
RAM) every FLUSH_UPDATES written reports or FLUSH_SECONDS, at every checkpoint (``request_flush``: TaskLogger.save_model,
after the reports queued before it), and when it stops - ``close`` (TaskLogger.stop_logging_writer, StageRunner.learn
on every exit, an exit handler), the training process's death, its own failure - then removes its RAM directory.
``close`` waits until everything queued is written and copied.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import io
import multiprocessing
import os
from pathlib import Path
import queue as queue_module
import shutil
import signal
import sys
import tempfile
import time

MAX_PENDING_UPDATES = 4
"""Reports the writer may be behind before a further one is dropped."""
WRITER_CPUS = 2
"""The writer's CPUs: the last ones of the training process's affinity (all of it when it has no more)."""
FLUSH_UPDATES = 10
FLUSH_SECONDS = 60.0
"""The writer copies its files into the run directory after this many written reports or seconds, whichever first."""

_POLL_S = 1.0


def writer_cpus(affinity) -> tuple[int, ...]:
    """The writer's CPUs: the last WRITER_CPUS of ``affinity`` (the training process's), all of them when it has no
    more."""
    cpus = sorted(int(cpu) for cpu in affinity)
    return tuple(cpus[-WRITER_CPUS:]) if len(cpus) > WRITER_CPUS else tuple(cpus)


class LogWriter:
    """The training process's handle on the writer process (``TaskLogger.writer`` on the rank that writes)."""

    def __init__(self, state: dict):
        context = multiprocessing.get_context("spawn")
        self._queue = context.Queue()
        self._slots = context.Semaphore(MAX_PENDING_UPDATES)
        self.cpus = writer_cpus(os.sched_getaffinity(0))
        self._process = context.Process(target=_serve, args=(self._queue, self._slots, state, os.getpid(), self.cpus),
                                        name="log-writer")
        with _spawned_as_this_python():
            self._process.start()
        self.updates = self.dropped_updates = 0
        self._closed = False
        self._stdout = sys.stdout
        sys.stdout = _ForwardedStdout(self, self._stdout)
        atexit.register(self.close)

    def submit(self, payload: dict) -> None:
        """Queue one report (TaskLogger.submit_report) without waiting; while MAX_PENDING_UPDATES reports are unwritten
        it is dropped and counted (``dropped_updates``, sent with every queued report as ``payload["dropped_updates"]``).
        A writer that exited raises."""
        self.updates += 1
        self._check_alive()
        if not self._slots.acquire(block=False):
            self.dropped_updates += 1
            return
        payload["dropped_updates"] = self.dropped_updates
        self._queue.put(("log", payload))

    def request_flush(self) -> None:
        """The writer copies its files into the run directory once it has written the reports queued before (a
        checkpoint: TaskLogger.save_model). Never waits; a closed writer copied everything already."""
        if not self._closed:
            self._queue.put(("flush", None))

    def write_text(self, text: str) -> None:
        self._queue.put(("text", text))

    def close(self) -> None:
        """Write everything queued, stop the writer and give the training process its own stdout back."""
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        process, queue = self._process, self._queue
        try:
            if process.is_alive():
                queue.put(None)
                process.join()
            if process.exitcode:
                # Nobody reads the queue any more: do not wait for its unsent items.
                queue.cancel_join_thread()
            queue.close()
            queue.join_thread()
        finally:
            if isinstance(sys.stdout, _ForwardedStdout) and sys.stdout._writer is self:
                sys.stdout = self._stdout
        exitcode = process.exitcode
        # The queue's and the semaphore's named semaphores are unlinked as their last references go, here: the simulator
        # ends the training process without multiprocessing's exit handlers (the resource tracker would warn).
        process.close()
        del self._process, self._queue, self._slots, process, queue
        if exitcode:
            raise RuntimeError(f"The log writer process exited with code {exitcode}")

    def _check_alive(self) -> None:
        if not self._process.is_alive():
            raise RuntimeError(f"The log writer process exited with code {self._process.exitcode}")


class _ForwardedStdout(io.TextIOBase):
    """The training process's ``sys.stdout`` while its writer runs: text goes through the writer's queue."""

    def __init__(self, writer: LogWriter, stream):
        self._writer, self._stream = writer, stream

    def write(self, text: str) -> int:
        if text:
            self._writer.write_text(text)
        return len(text)

    def flush(self) -> None:
        pass

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()

    @property
    def encoding(self):
        return self._stream.encoding


@contextmanager
def _spawned_as_this_python():
    """The writer imports the copies of the packages this process imported (the simulator puts its own bundled copies
    on ``sys.path``) and none of this process's ``__main__`` (the IsaacLab train script, which launches the
    simulator): the spawn start reads both here."""
    import manipulation
    import torch

    first = [os.path.dirname(os.path.dirname(os.path.abspath(module.__file__))) for module in (manipulation, torch)]
    path = sys.path[:]
    sys.path[:] = first + [entry for entry in path if entry not in first]
    main = sys.modules["__main__"]
    saved = {name: main.__dict__.pop(name) for name in ("__file__",) if name in main.__dict__}
    spec = main.__dict__.get("__spec__")
    main.__spec__ = None
    try:
        yield
    finally:
        sys.path[:] = path
        main.__dict__.update(saved)
        main.__spec__ = spec


class _RunDirectoryCopy:
    """The writer's files (``staging``: its RAM directory) copied into the run directory ``run_dir``: each TensorBoard
    events file by appending the bytes written since the last copy (the whole file again when the run directory's copy
    is not the bytes copied so far), each target_metrics file whole under a temporary name, renamed into place and
    removed from RAM - the run directory only ever holds complete target_metrics files."""

    def __init__(self, staging: Path, run_dir: Path):
        self.staging, self.run_dir = staging, run_dir
        self.copied: dict[str, int] = {}
        self.reports, self.last = 0, time.monotonic()

    def written(self, writer) -> None:
        """One report written: a copy every FLUSH_UPDATES reports or FLUSH_SECONDS."""
        self.reports += 1
        self.due(writer)

    def due(self, writer) -> None:
        if self.reports >= FLUSH_UPDATES or (self.reports and time.monotonic() - self.last >= FLUSH_SECONDS):
            self.flush(writer)

    def flush(self, writer) -> bool:
        """Copy now; whether every file reached the run directory. A failed copy (the run directory's file system) is
        reported and retried at the next one - the files stay in RAM meanwhile - never raised."""
        if writer is not None:
            writer.flush()
        self.reports, self.last = 0, time.monotonic()
        try:
            for source in sorted(self.staging.glob("events.out.tfevents.*")):
                self._append(source)
            folder = self.staging / "target_metrics"
            files = sorted(folder.glob("it_*.npz")) if folder.is_dir() else []
            if files:
                destination = self.run_dir / "target_metrics"
                destination.mkdir(parents=True, exist_ok=True)
                for source in files:
                    partial = destination / f".{source.name}.partial"
                    shutil.copyfile(source, partial)
                    os.replace(partial, destination / source.name)
                    source.unlink()
        except OSError as error:
            print(f"[WARN] The log writer could not copy {self.staging} into {self.run_dir} (retried at its next "
                  f"copy): {error}", flush=True)
            return False
        return True

    def _append(self, source: Path) -> None:
        destination = self.run_dir / source.name
        done = self.copied.get(source.name, 0)
        whole = not destination.is_file() or destination.stat().st_size != done
        if not whole and source.stat().st_size == done:
            return
        with open(source, "rb") as reader, open(destination, "wb" if whole else "ab") as stream:
            reader.seek(0 if whole else done)
            shutil.copyfileobj(reader, stream)
            self.copied[source.name] = stream.tell()


def _pin(cpus) -> None:
    """Every thread of this process on ``cpus`` (threads started later inherit their creator's)."""
    for thread in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(thread), cpus)
        except OSError:
            pass


def _serve(queue, slots, state: dict, parent: int, cpus) -> None:
    # The training process ends the writer (close, or its own death); signals for the job reach both processes.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _pin(cpus)
    import torch

    torch.set_num_threads(1)
    from .task_logger import TaskLogger

    shared = "/dev/shm" if os.path.isdir("/dev/shm") else None
    staging = Path(tempfile.mkdtemp(prefix=f"fg_log_writer_{Path(state['log_dir']).name}_{os.getpid()}_", dir=shared))
    copy = _RunDirectoryCopy(staging, Path(state["log_dir"]))
    logger = None
    try:
        logger = TaskLogger.writer_process_logger(state, staging_dir=str(staging))
        while True:
            try:
                item = queue.get(timeout=_POLL_S)
            except queue_module.Empty:
                if os.getppid() != parent:
                    break
                copy.due(logger.writer)
                continue
            if item is None:
                break
            kind, value = item
            if kind == "text":
                sys.stdout.write(value)
            elif kind == "flush":
                copy.flush(logger.writer)
            else:
                logger.write_log(value)
                slots.release()
                copy.written(logger.writer)
            sys.stdout.flush()
    finally:
        sys.stdout.flush()
        try:
            if logger is not None:
                logger.writer.close()
        finally:
            # A failed last copy keeps the files in RAM for a manual one (flush reported it).
            if copy.flush(None):
                shutil.rmtree(staging, ignore_errors=True)


__all__ = ["FLUSH_SECONDS", "FLUSH_UPDATES", "MAX_PENDING_UPDATES", "WRITER_CPUS", "LogWriter", "writer_cpus"]
