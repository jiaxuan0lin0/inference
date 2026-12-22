"""Per-rank CPU budget and optional startup timers of the kit-less (Isaac Lab 3.1 + Newton) launcher."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import wraps
import json
import os
from pathlib import Path
import time
from unittest.mock import patch


def cpu_budget(requested: int | None = None) -> int:
    """Divide this allocation's affinity across local workers, not the whole host."""
    if requested is not None:
        if requested < 1:
            raise ValueError("CPU threads must be positive")
        return requested
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    local_workers = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1")))
    if local_workers < 1:
        raise ValueError("LOCAL_WORLD_SIZE must be positive")
    return max(1, min(32, available // local_workers))


@contextmanager
def cpu_thread_budget(requested: int | None = None):
    """Limit torch's and the math libraries' (and USD's) thread pools to this rank's share of the allocation."""
    import torch

    count = cpu_budget(requested)
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PXR_WORK_THREAD_LIMIT")
    previous = {name: os.environ.get(name) for name in names}
    previous_torch = torch.get_num_threads()
    try:
        for name in names:
            os.environ[name] = str(count)
        torch.set_num_threads(count)
        print(f"[PERF] CPU threads per rank: {count}; affinity CPUs: "
              f"{len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()}", flush=True)
        yield count
    finally:
        torch.set_num_threads(previous_torch)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class StartupMeasurements:
    """Wall-time spans of the environment's construction (no CUDA synchronization, nothing per step)."""

    def __init__(self, output: str | Path):
        self.output = Path(output)
        self.rows = []
        self.started = time.perf_counter()
        self.stack = ExitStack()

    @contextmanager
    def measure(self, name, detail=""):
        start = time.perf_counter()
        try:
            yield
        finally:
            row = dict(name=name, detail=detail, start_s=start - self.started, seconds=time.perf_counter() - start)
            self.rows.append(row)
            print(f"[STARTUP rank={os.environ.get('RANK', '0')}] {name} {detail}: {row['seconds']:.3f}s", flush=True)

    def wrap(self, owner, name, label=None):
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            with self.measure(label or name):
                return original(*args, **kwargs)

        self.stack.enter_context(patch.object(owner, name, measured))

    def __enter__(self):
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        for owner, method, label in ((InteractiveScene, "__init__", "scene"),
                                     (SimulationContext, "reset", "simulation_reset")):
            self.wrap(owner, method, label)
        return self

    def __exit__(self, *exc):
        self.stack.close()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(dict(rank=int(os.environ.get("RANK", "0")), spans=self.rows), indent=2) + "\n")


@contextmanager
def profile_gym_startup(directory: str | Path | None):
    """With a directory, time the environment's construction (gym.make: the scene, the simulation reset) per rank into
    ``startup_rank<RANK>.json`` there."""
    if directory is None:
        yield
        return
    import gymnasium as gym

    original = gym.make

    @wraps(original)
    def make(*args, **kwargs):
        timing = StartupMeasurements(Path(directory) / f"startup_rank{os.environ.get('RANK', '0')}.json")
        with timing, timing.measure("environment"):
            return original(*args, **kwargs)

    with patch.object(gym, "make", make):
        yield
