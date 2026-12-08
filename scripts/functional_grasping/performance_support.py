"""Scoped CPU budgets, startup measurements and exit status for the local Isaac Lab launchers."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial, wraps
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch


@contextmanager
def preserve_failure_exit_status():
    """Exit nonzero before Kit's fast shutdown can replace the status.

    ``launch_simulation`` calls ``SimulationApp.close(exit_code=0)`` even while unwinding an exception. Enter this guard
    after the simulator context so an incomplete run cannot report process success. The environment's own finally block
    still closes it before an exception reaches this guard.
    """
    try:
        yield
    except BaseException as error:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130 if isinstance(error, KeyboardInterrupt) else 1)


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
    """Set both Kit and math-library budgets before AppLauncher starts Kit.

    SimulationApp otherwise overwrites PXR/OpenBLAS limits with its own default.
    Keep this workaround local to our invocation; the installed dependency is not
    edited. Explicit --kit_args thread settings take precedence over these defaults.
    """
    from isaaclab.app import AppLauncher
    import torch

    count = cpu_budget(requested)
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PXR_WORK_THREAD_LIMIT")
    previous = {name: os.environ.get(name) for name in names}
    previous_torch = torch.get_num_threads()
    original = AppLauncher._config_resolution
    original_init = AppLauncher.__init__

    @wraps(original)
    def resolve(launcher, arguments):
        original(launcher, arguments)
        launcher._sim_app_config["limit_cpu_threads"] = count
        # Upstream distributed setup adds a host-sized override to argv. Remove
        # only that automatically generated setting; preserve explicit kit_args.
        explicit = getattr(launcher, "_kit_args", ())
        sys.argv[:] = [arg for arg in sys.argv if not (
            arg.startswith("--/plugins/carb.tasking.plugin/threadCount=") and arg not in explicit
        )]
        for name in names:
            os.environ[name] = str(count)

    @wraps(original_init)
    def initialize(launcher, *args, **kwargs):
        original_init(launcher, *args, **kwargs)
        # Kit extensions can reset these environment variables during loading.
        # USD is now loaded, so set its actual scheduler limit as well.
        from pxr import Work
        Work.SetConcurrencyLimit(count)
        for name in names:
            os.environ[name] = str(count)

    try:
        for name in names:
            os.environ[name] = str(count)
        torch.set_num_threads(count)
        print(f"[PERF] CPU threads per rank: {count}; affinity CPUs: "
              f"{len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()}", flush=True)
        with patch.object(AppLauncher, "_config_resolution", resolve), patch.object(AppLauncher, "__init__", initialize):
            yield count
    finally:
        torch.set_num_threads(previous_torch)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def single_physics_load(enabled: bool):
    """Opt-in experiment: reuse the objects parsed by a successful GPU attach.

    This changes initial contact numerics in fixed-seed tests and stays disabled
    by default. CPU initialization and failed attachments still load from USD.
    """
    state = {"skipped": 0, "successful_attach": False}
    if not enabled:
        yield state
        return
    from isaaclab_physx.physics.physx_manager import PhysxManager
    original = PhysxManager._warmup_and_create_views

    def warmup(cls):
        attached = False
        physics, simulation = cls._physx, cls._physx_sim

        class Simulation:
            def __getattr__(self, name):
                return getattr(simulation, name)

            def attach_stage(self, stage_id):
                nonlocal attached
                attached = bool(simulation.attach_stage(stage_id))
                state["successful_attach"] = attached
                return attached

        class Physics:
            def __getattr__(self, name):
                return getattr(physics, name)

            def force_load_physics_from_usd(self):
                if not attached:
                    return physics.force_load_physics_from_usd()
                state["skipped"] += 1
                print("[PERF EXPERIMENT] Successful attach_stage; skipping second USD physics load.", flush=True)

        with patch.object(cls, "_physx", Physics()), patch.object(cls, "_physx_sim", Simulation()):
            return original()

    with patch.object(PhysxManager, "_warmup_and_create_views", classmethod(warmup)):
        yield state


@contextmanager
def forward_fabric_clone_setting(enabled: bool):
    """Forward the scene's opt-in flag to the PhysX replicator.

    This Isaac Lab version stores clone_in_fabric on CloneCfg but omits it when
    calling physics_clone_fn. Apply the adapter only during scene construction,
    without changing the installed dependency or other physics backends.
    """
    if not enabled:
        yield
        return
    from isaaclab.scene import InteractiveScene
    original = InteractiveScene.clone_environments

    @wraps(original)
    def clone(scene, *args, **kwargs):
        fn = scene.cloner_cfg.physics_clone_fn
        if not scene.cfg.clone_in_fabric or not scene.physics_backend.startswith("physx") or fn is None:
            return original(scene, *args, **kwargs)
        print("[PERF] Forwarding clone_in_fabric=True to PhysX replication.", flush=True)
        with patch.object(scene.cloner_cfg, "physics_clone_fn", partial(fn, use_fabric=True)):
            return original(scene, *args, **kwargs)

    with patch.object(InteractiveScene, "clone_environments", clone):
        yield


class StartupMeasurements:
    """Wall-time spans only: no CUDA synchronization or steady-state wrappers."""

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
            row = dict(name=name, detail=detail, start_s=start - self.started,
                       seconds=time.perf_counter() - start)
            self.rows.append(row)
            print(f"[STARTUP rank={os.environ.get('RANK', '0')}] {name} {detail}: {row['seconds']:.3f}s", flush=True)

    def wrap(self, owner, name, label=None):
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            detail = getattr(getattr(args[0], "cfg", None), "prim_path", "") if args else ""
            if not detail and len(args) > 1 and isinstance(args[1], str):
                detail = args[1]
            with self.measure(label or name, detail):
                return original(*args, **kwargs)

        self.stack.enter_context(patch.object(owner, name, measured))

    def __enter__(self):
        # These backend imports are valid only after Kit is running.
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext
        from isaaclab_physx.physics.physx_manager import PhysxManager
        from isaaclab_physx.assets.articulation.articulation import Articulation
        from isaaclab_physx.assets.rigid_object.rigid_object import RigidObject
        from isaaclab_physx.sensors.contact_sensor.contact_sensor import ContactSensor
        import omni.physics.tensors
        from omni.physics.tensors.api import SimulationView

        for owner, method, label in (
            (InteractiveScene, "__init__", "scene"),
            (SimulationContext, "reset", "simulation_reset"),
            (Articulation, "_initialize_impl", "articulation"),
            (RigidObject, "_initialize_impl", "rigid_object"),
            (ContactSensor, "_initialize_impl", "contact_sensor"),
            (omni.physics.tensors, "create_simulation_view", "simulation_view"),
            (SimulationView, "create_articulation_view", "articulation_view"),
            (SimulationView, "create_rigid_body_view", "rigid_body_view"),
            (SimulationView, "create_rigid_contact_view", "rigid_contact_view"),
        ):
            self.wrap(owner, method, label)

        recorder = self
        original = PhysxManager._warmup_and_create_views

        class TimedInterface:
            def __init__(self, interface, prefix):
                self.interface, self.prefix = interface, prefix

            def __getattr__(self, name):
                value = getattr(self.interface, name)
                if not callable(value):
                    return value

                def call(*args, **kwargs):
                    with recorder.measure(self.prefix + "." + name):
                        return value(*args, **kwargs)
                return call

        def warmup(cls):
            with ExitStack() as stack, recorder.measure("physics_warmup_and_views"):
                for name in ("_physx", "_physx_sim"):
                    stack.enter_context(patch.object(cls, name, TimedInterface(getattr(cls, name), name)))
                return original()

        self.stack.enter_context(patch.object(PhysxManager, "_warmup_and_create_views", classmethod(warmup)))
        return self

    def __exit__(self, *exc):
        self.stack.close()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(dict(rank=int(os.environ.get("RANK", "0")), spans=self.rows), indent=2) + "\n")


@contextmanager
def profile_gym_startup(directory: str | Path | None, *, single_load: bool = False):
    """Apply scene options and optional timers after the simulator has launched."""
    import gymnasium as gym
    original = gym.make

    @wraps(original)
    def make(*args, **kwargs):
        scene_cfg = getattr(kwargs.get("cfg"), "scene", None)
        timing = nullcontext() if directory is None else StartupMeasurements(
            Path(directory) / f"startup_rank{os.environ.get('RANK', '0')}.json"
        )
        with single_physics_load(single_load), forward_fabric_clone_setting(
            getattr(scene_cfg, "clone_in_fabric", False)
        ), timing:
            return original(*args, **kwargs)

    with patch.object(gym, "make", make):
        yield
