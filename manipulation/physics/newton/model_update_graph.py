# SPDX-FileCopyrightText: Copyright (c) 2026, Jiaxuan Lin
# SPDX-License-Identifier: BSD-3-Clause
"""The solver's reset-time model updates, replayed from CUDA graphs (user approval 2026-12-18, AGENTS.md).

A model-property write (an object's mass and inertia, drive gains, joint friction, a fixed base's anchor, an object
variant selected at reset) is followed by ``SolverMuJoCo.notify_model_changed``, which derives MuJoCo Warp's arrays from
the Newton model. For masses this includes ``set_const`` over all worlds. Run eagerly, the update is bound by kernel
launches: about 7 ms whatever the world count (measured from 16 to 4096 worlds), and continuation-pool restores, the
per-reset mass writes and the per-reset object swaps need it on nearly every control step. The update reads and writes
only buffers the solver allocated at construction, so each combination of flags is recorded once into a graph and
replayed from then on. The first call of a combination runs eagerly, which covers lazy initialization and Newton's
host-side checks (the authored solreflimit validation and the compiled-mesh scale check, which capture skips), and is
then recorded.

The object swap (``RigidObject.write_mesh_variant_to_sim`` -> ``Model.select_body_variants``) raises
``SHAPE_TYPE_AND_SOURCE | SHAPE_PROPERTIES | BODY_INERTIAL_PROPERTIES``. On MuJoCo Warp with Newton's collision
pipeline the solver's part of it is fixed-shape launches over all worlds and geoms (``_update_geom_properties``, the
site and pair updates, the static geom and site poses, the contact fast-path reset, the inertial update and
``set_const``): its Python branches read only the compiled model's structure (geom / site / pair counts, which custom
attributes exist), nothing reads device data on the host, nothing allocates. ``SHAPE_TYPE_AND_SOURCE`` has no solver
work (Newton's collision pipeline reads the shape arrays the selection wrote at every step). The compiled-mesh scale
check (``_validate_compiled_mesh_scales``) has no rows to check here: with Newton contacts only cones are pinned, and
variant rows are excluded (``SolverMuJoCo.__init__``); capture skips it anyway. Isaac Lab's
``geometry_change_version`` bump of a shape change happens in ``add_model_change`` (eager, at every selection), not in
the update.
"""

from __future__ import annotations

from functools import partial

import warp as wp
from newton import ModelFlags

GRAPHED_MODEL_CHANGES = int(
    ModelFlags.BODY_INERTIAL_PROPERTIES
    | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
    | ModelFlags.JOINT_PROPERTIES
    | ModelFlags.SHAPE_TYPE_AND_SOURCE
    | ModelFlags.SHAPE_PROPERTIES
)
"""Model changes written at resets: masses / inertias, drive gains and joint friction, joint anchors, the object variant
(its shapes and their properties)."""


class GraphedModelUpdates:
    """Mixin of a ``SolverMuJoCo`` subclass: :meth:`notify_model_changed` replays a graph per combination of flags."""

    model_update_backend = None
    """The Isaac Lab Newton backend whose ``capture`` (``capture_graph``, or ``None`` while the physics step is not
    captured) records the updates; ``None`` runs every update eagerly. Bound by :func:`graph_model_updates`."""

    def notify_model_changed(self, flags) -> None:
        flags = int(flags)
        backend = self.model_update_backend
        capture = None if backend is None else backend.capture
        if capture is None or flags & ~GRAPHED_MODEL_CHANGES or self.model.device.is_capturing:
            super().notify_model_changed(flags)
            return
        graphs = self.__dict__.setdefault("_model_update_graphs", {})
        graph = graphs.get(flags)
        if graph is not None:
            wp.capture_launch(graph)
            return
        super().notify_model_changed(flags)
        graphs[flags] = capture(partial(super().notify_model_changed, flags))


def graph_model_updates(sim) -> None:
    """Replay the solver's reset-time model updates from graphs exactly when Isaac Lab captures the physics step
    (``NewtonCfg.use_cuda_graph`` on a solver that supports capture; the backend decides it at the end of
    ``init_solver``, so the solver reads ``backend.capture`` at each update). Before the solver exists (event terms
    are built at Isaac Lab's PHYSICS_READY, before ``init_solver``) the binding waits in the backend's solver-init
    callbacks. Idempotent."""
    backend = sim.backend_manager.backend

    def bind() -> None:
        backend.solver.model_update_backend = backend

    if backend.solver is None:
        backend.solver_init_callbacks.append(bind)
    else:
        bind()
