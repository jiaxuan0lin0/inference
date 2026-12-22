"""Health of the Newton physics step, accumulated on the device inside the captured step and read once per update.

Every solver substep one Warp kernel (``_accumulate``, one thread per world, a post-substep callback of the Isaac Lab
Newton backend, so the physics step's CUDA graph records it) folds into one int32 counter vector:

* MuJoCo Warp's per-world overflow bits (Newton's ``OVERFLOW`` observable: its own ``NEFC`` (njmax), ``NJMAX_NNZ``,
  ``BROADPHASE``, ``NARROWPHASE``, ``EPA_HORIZON``, ``ITERATIONS`` / ``LS_ITERATIONS`` (iteration caps), ``BADQACC``, and
  Newton's ``CONTACT_PIPELINE`` (rigid_contact_max) and ``SOLVER_NCONMAX``): world-substeps per bit;
* the constraint solver's iterations (``SOLVER_ITERATIONS``): a histogram over ``ITERATION_EDGES`` and the maximum;
* the capacity peaks no bit reports: the collision pipeline's broad-phase candidate pairs against ``shape_pairs_max``
  (its overflow drops pairs, so contacts, silently: ``pair_overflow_substeps`` counts the substeps above it), its rigid
  contacts against ``rigid_contact_max``, MuJoCo Warp's contacts (all worlds) against ``naconmax`` and the most
  constraint rows of one world against ``njmax``.

The same kernel latches, per world, a substep whose MuJoCo Warp bits dropped that world's own constraint rows or flagged
its acceleration (``FAULT_BITS``: ``NEFC``, ``NJMAX_NNZ``, ``BADQACC``): that step's physics is not the model's (fingers
may pass into the object), so the solver_fault termination ends such a world like a non-finite one (P1 / P2, 12-18).
The shared buffers' overflows (``CONTACT_PIPELINE``, ``SOLVER_NCONMAX``: Newton sets them in every world when the pooled
buffer overflows; the broad-phase pairs above ``shape_pairs_max``: no bit, ``pair_overflow_substeps``) name no world,
so no world can be ended for them: their capacities are sized above the measured peaks, and any of them in an update
stops the run at the PPO boundary (``pool_overflowed``, ``POOL_OVERFLOW_COUNTERS``; main, 12-18: never silent).
Iteration caps and ``EPA_HORIZON`` are no fault.

``drain()`` reads the vector (one device-to-host copy per update) and clears it. Capacities are host constants recorded
once (``capacities``).
"""

from __future__ import annotations

import torch
import warp as wp
from isaaclab.managers.manager_base import ManagerTermBase

wp.set_module_options({"enable_backward": False})

ITERATION_EDGES = (1, 2, 4, 8, 16, 32)
"""Upper edges of the iteration histogram's bins (inclusive), then one bin to the cap - 1 and one at the cap."""

FAULT_RATE_LIMIT = 1.0e-4
"""Solver faults (environments ended by a non-finite physics state, the solver_fault termination) per env-step above
which the run stops at the next PPO boundary: an occasional blow-up is ended and reset, a rate like this is a bug."""

FAULT_MIN_COUNT = 8
"""Solver faults since the last drain below which the rate never stops the run: one fault in a 64-128 environment smoke
already exceeds FAULT_RATE_LIMIT of its update's env-steps; with 8192 environments and 16 steps per update the rate's
own count (13 per rank) is above it."""

PREFIX = "Metrics/solver/"

# Counter layout: substeps, the overflow bits, the iteration bins, the maximum and peaks, the faults (last).
_FIRST_BIT = 1


def overflow_bits() -> tuple[tuple[str, int], ...]:
    """(name, mask) of every overflow bit counted: MuJoCo Warp's, then Newton's."""
    import mujoco_warp
    from newton.solvers import SolverMuJoCo

    kinds = mujoco_warp.OverflowType
    names = ("NEFC", "NJMAX_NNZ", "BROADPHASE", "NARROWPHASE", "EPA_HORIZON", "ITERATIONS", "LS_ITERATIONS", "BADQACC")
    bits = [(name.lower(), int(getattr(kinds, name))) for name in names]
    bits += [(flag.name.lower(), int(flag)) for flag in SolverMuJoCo.OverflowBits]
    return tuple(bits)


POOL_OVERFLOW_COUNTERS = ("overflow_contact_pipeline_world_substeps", "overflow_solver_nconmax_world_substeps",
                          "pair_overflow_substeps")
"""The counters of the shared buffers' overflows (``rigid_contact_max``, ``naconmax``, ``shape_pairs_max``): contacts or
pairs dropped in worlds no bit names; any of them since the last drain stops the run (``SolverHealth.pool_overflowed``)."""

FAULT_BITS = ("NEFC", "NJMAX_NNZ", "BADQACC")
"""MuJoCo Warp's per-world bits that fault their world (see the module docstring)."""


def fault_mask_bits() -> int:
    import mujoco_warp

    mask = 0
    for name in FAULT_BITS:
        mask |= int(getattr(mujoco_warp.OverflowType, name))
    return mask


def counter_names(bit_names: tuple[str, ...]) -> tuple[str, ...]:
    """The counters; the last three are the faults that had a failure ending in the same step, those whose state was
    finite (overflow only) and all faults."""
    bins = [f"iterations_le_{edge}" for edge in ITERATION_EDGES] + ["iterations_below_cap", "iterations_at_cap"]
    return ("substeps", *(f"overflow_{name}_world_substeps" for name in bit_names), *bins, "iterations_max",
            "pairs_peak", "pair_overflow_substeps", "rigid_contacts_peak", "solver_contacts_peak", "rows_per_world_peak",
            "fault_with_failure_env_steps", "fault_overflow_env_steps", "fault_env_steps")


@wp.kernel
def _accumulate(overflow: wp.array(dtype=wp.int32), iterations: wp.array(dtype=wp.int32),
                nefc: wp.array(dtype=wp.int32), pair_count: wp.array(dtype=wp.int32),
                rigid_count: wp.array(dtype=wp.int32), solver_count: wp.array(dtype=wp.int32),
                bit_masks: wp.array(dtype=wp.int32), edges: wp.array(dtype=wp.int32), iteration_cap: wp.int32,
                pair_capacity: wp.int32, fault_bits: wp.int32, counters: wp.array(dtype=wp.int32),
                fault_latch: wp.array(dtype=wp.int32)):
    w = wp.tid()
    bits = overflow[w]
    n_bits = bit_masks.shape[0]
    if bits != 0:
        for k in range(n_bits):
            if (bits & bit_masks[k]) != 0:
                wp.atomic_add(counters, _FIRST_BIT + k, 1)
        if (bits & fault_bits) != 0:
            fault_latch[w] = 1
    hist = _FIRST_BIT + n_bits
    n_edges = edges.shape[0]
    it = iterations[w]
    b = n_edges
    if it >= iteration_cap:
        b = n_edges + 1
    else:
        for e in range(n_edges):
            if b == n_edges and it <= edges[e]:
                b = e
    wp.atomic_add(counters, hist + b, 1)
    peaks = hist + n_edges + 2
    wp.atomic_max(counters, peaks, it)
    wp.atomic_max(counters, peaks + 5, nefc[w])
    if w == 0:
        wp.atomic_add(counters, 0, 1)
        pairs = pair_count[0]
        wp.atomic_max(counters, peaks + 1, pairs)
        if pairs > pair_capacity:
            wp.atomic_add(counters, peaks + 2, 1)
        wp.atomic_max(counters, peaks + 3, rigid_count[0])
        wp.atomic_max(counters, peaks + 4, solver_count[0])


class SolverHealth:
    """The physics step's health counters of one Newton backend (see the module docstring)."""

    def __init__(self, backend, observables, device) -> None:
        solver = backend.solver
        pipeline = backend.collision_pipeline
        data, model = solver.mjw_data, solver.mjw_model
        bits = overflow_bits()
        self.names = counter_names(tuple(name for name, _ in bits))
        self.counters = torch.zeros(len(self.names), dtype=torch.int32, device=device)
        self._counters_wp = wp.from_torch(self.counters)
        self._masks = wp.array([mask for _, mask in bits], dtype=wp.int32, device=str(device))
        self._edges = wp.array(ITERATION_EDGES, dtype=wp.int32, device=str(device))
        self.num_worlds = int(data.nworld)
        iteration_cap = model.opt.iterations
        self.iteration_cap = int(iteration_cap.numpy().ravel()[0]) if hasattr(iteration_cap, "numpy") else int(iteration_cap)
        self.capacities = {
            "shape_pairs_max": int(pipeline.shape_pairs_max),
            "rigid_contact_max": int(backend.contacts.rigid_contact_max),
            "naconmax": int(data.naconmax),
            "njmax": int(data.njmax),
            "iterations": self.iteration_cap,
        }
        self._inputs = (observables.overflow[: self.num_worlds], observables.solver_iterations[: self.num_worlds],
                        data.nefc, pipeline.broad_phase_pair_count, backend.contacts.rigid_contact_count, data.nacon,
                        self._masks, self._edges, self.iteration_cap, self.capacities["shape_pairs_max"],
                        fault_mask_bits())
        # (worlds,) 1 where a substep since the last take_faults dropped the world's rows (FAULT_BITS): every substep
        # since then, also one outside an env step (none on the training path: resets and pool restores write state
        # without the solver); a fixed buffer the captured step writes in place.
        self.overflow_latch = torch.zeros(self.num_worlds, dtype=torch.int32, device=device)
        self._outputs = [self._counters_wp, wp.from_torch(self.overflow_latch)]
        self._device = str(device)
        self._fault_counts = self.counters[-2:]
        self._faults = self.counters[-1:]
        self._faults_with_failure = self.counters[-3:-2]
        self._pool_index = torch.tensor([self.names.index(name) for name in POOL_OVERFLOW_COUNTERS], device=device)
        self.env_steps = 0

    def sample(self, contacts, observables, state, dt) -> None:
        """Post-substep callback: fold this substep's solve into the counters and the fault latch (one launch; captured
        with the step)."""
        wp.launch(_accumulate, dim=self.num_worlds, inputs=self._inputs, outputs=self._outputs, device=self._device)

    def take_faults(self, non_finite: torch.Tensor) -> torch.Tensor:
        """(N,) bool faults of this env step: the worlds whose state is not finite (``non_finite``) or whose fault
        latch a substep of the step set; counted on the device (the overflow-only ones and all, no host read), the
        env-steps on the host; the latch cleared for the next step."""
        overflow = self.overflow_latch.bool()
        faults = non_finite | overflow
        self._fault_counts.add_(torch.stack((overflow & ~non_finite, faults)).sum(1, dtype=torch.int32))
        self.env_steps += faults.numel()
        self.overflow_latch.zero_()
        return faults

    def count_faults_with_failure(self, faults: torch.Tensor, failed: torch.Tensor) -> None:
        """The faults of this env step that a failure termination (an overload among them) ended too, before the
        discard drops that failure: their count on the device (one add, no host read). The discarded episode leaves
        every loss (user 12-20), so squeezing into an overflow earns nothing either way; the coincidence is watched
        here."""
        self._faults_with_failure.add_((faults & failed).sum(dtype=torch.int32))

    def fault_rate_exceeded(self) -> torch.Tensor:
        """(1,) device bool: the faults since the last drain above FAULT_RATE_LIMIT of their env-steps and at least
        FAULT_MIN_COUNT (no host read)."""
        return self._faults > max(FAULT_RATE_LIMIT * self.env_steps, FAULT_MIN_COUNT - 1)

    def pool_overflowed(self) -> torch.Tensor:
        """(1,) device bool: a shared buffer overflowed since the last drain (POOL_OVERFLOW_COUNTERS; no host read)."""
        return self.counters.index_select(0, self._pool_index).sum().gt(0).reshape(1)

    def values(self) -> dict[str, int]:
        """The counters (one device-to-host copy), not cleared."""
        return dict(zip(self.names, self.counters.cpu().tolist()))

    def metrics(self, values: list[int]) -> dict[str, list[float]]:
        """The update's {tag: [sum, count]} from the counters' host ``values`` (the contact sensing's health copy): the
        overflow bits and iteration bins per world-substep, the peaks as shares of their capacities, the pair overflows
        per substep, the solver faults per env-step; pooled over the ranks like every [sum, count] pair (a peak share:
        the ranks' mean)."""
        v = dict(zip(self.names, values))
        substeps = float(v["substeps"])
        world_substeps = substeps * self.num_worlds
        capacity = self.capacities
        out = {}
        for name in self.names:
            if name.startswith("overflow_"):
                out[f"{PREFIX}{name.removesuffix('_world_substeps')}_rate"] = [float(v[name]), world_substeps]
            elif name.startswith("iterations_") and name != "iterations_max":
                out[f"{PREFIX}{name}_share"] = [float(v[name]), world_substeps]
        out[f"{PREFIX}iterations_max"] = [float(v["iterations_max"]), 1.0]
        for name, cap in (("pairs_peak", "shape_pairs_max"), ("rigid_contacts_peak", "rigid_contact_max"),
                          ("solver_contacts_peak", "naconmax"), ("rows_per_world_peak", "njmax")):
            out[f"{PREFIX}{name}_share"] = [float(v[name]), float(capacity[cap])]
        out[f"{PREFIX}pair_overflow_substep_rate"] = [float(v["pair_overflow_substeps"]), substeps]
        # All faults (the stop rule's), then split: a non-finite state, else a dropped-rows step (FAULT_BITS).
        env_steps = float(self.env_steps)
        overflow = float(v["fault_overflow_env_steps"])
        out[f"{PREFIX}fault_rate"] = [float(v["fault_env_steps"]), env_steps]
        # The discarded env-steps (every fault is one) of the update, per rank (their share: fault_rate).
        out[f"{PREFIX}discards_per_rank"] = [float(v["fault_env_steps"]), 1.0]
        out[f"{PREFIX}fault_nonfinite_rate"] = [float(v["fault_env_steps"]) - overflow, env_steps]
        out[f"{PREFIX}fault_overflow_rate"] = [overflow, env_steps]
        # The faults' share that had a failure ending in the same step.
        out[f"{PREFIX}fault_with_failure_share"] = [float(v["fault_with_failure_env_steps"]),
                                                    float(v["fault_env_steps"])]
        return out

    def clear(self) -> None:
        self.counters.zero_()
        self.env_steps = 0


SOLVER_FAULT_TERM = "solver_fault"
"""The termination ending an environment whose physics state turned non-finite or whose step dropped constraint rows
(``solver_fault``)."""

SOLVER_FAULT_REWARD = "zero_reward_on_solver_fault"
"""The last reward term, zeroing the solver-faulted environments' rewards of the step."""


def solver_fault(env) -> torch.Tensor:
    """Termination (N,) bool: the environments whose Newton state or MuJoCo Warp's persistent buffers hold a non-finite
    value (Isaac Lab's ``get_non_finite_worlds``, one scan per state, shared with the reward and final-observation
    zeroing), and the worlds a substep of this env step dropped constraint rows of (FAULT_BITS, the solver health's
    latch, cleared here). MuJoCo Warp only flags a bad acceleration and keeps stepping such a world; here it ends and is
    reset.

    A discard (user 12-20, "故障终止了这个不计入这一个环境不就行了", "故障直接结束这个环境的都不要了啊"): the step's
    physics is not the model's, so the episode has no task outcome. Every ending computed before this term in this step
    (the failures, a time-out) is dropped for the faulted environments, after the ones with a failure are counted
    (``count_faults_with_failure``); ``success`` comes after and is masked by it. Neither a failure nor a time-out
    (potential.failure_term_names): an ending whose episode's steps in the rollout leave every PPO loss (the
    environment's ``extras["discards"]``, core/rl/sapg.py discarded_episodes), its reward zeroed
    (zero_reward_on_solver_fault) and its episode counted by no statistic (``counted_episodes``). Counted in the solver
    health, whose rate above FAULT_RATE_LIMIT stops the run at the PPO boundary."""
    faults = env.solver_health.take_faults(wp.to_torch(env.sim.backend_manager.get_non_finite_worlds()))
    manager = env.termination_manager
    names = list(manager.active_terms)
    index = names.index(SOLVER_FAULT_TERM)
    from manipulation.tasks.functional_grasping.core.mdp.potential import failure_term_names  # imports this module

    failures = [names.index(name) for name in failure_term_names(manager) if names.index(name) < index]
    if failures:
        env.solver_health.count_faults_with_failure(faults, manager._term_dones[:, failures].any(dim=1))
    # Isaac Lab's TerminationManager.compute has stored the earlier terms' values and or-ed them into its buffers: the
    # faulted environments' are cleared (they stay terminated by this term; a time-out no longer truncates them).
    manager._term_dones[:, :index].masked_fill_(faults[:, None], False)
    manager._truncated_buf.masked_fill_(faults, False)
    return faults


def fault_mask(env) -> torch.Tensor:
    """(N,) bool: the environments the solver fault ended this step (the termination's value, no new scan; all False
    without the termination)."""
    manager = env.termination_manager
    if SOLVER_FAULT_TERM not in manager.active_terms:
        return torch.zeros_like(manager.dones)
    return manager.get_term(SOLVER_FAULT_TERM).to(torch.bool)


def faulted(env, env_ids) -> torch.Tensor:
    """(len(env_ids),) bool: the ending episodes the solver fault ended this step (all False without the term)."""
    return fault_mask(env)[env_ids]


def zero_reward_on_solver_fault(env) -> float:
    """Reward term (the last one, weight 1): zero every term's reward of the environments the solver fault ended this
    step, before the reward manager sums the step and the episode (Isaac Lab's zero_reward_on_solver_fault, reading the
    termination's mask instead of a new scan): the discarded episode leaves the losses (core/rl/sapg.py), and a
    non-finite value never reaches the episode sums, the logs, the GAE or the rollout check."""
    env.reward_manager._step_reward.masked_fill_(fault_mask(env)[:, None], 0.0)
    return 0.0


def counted_episodes(env, env_ids) -> torch.Tensor:
    """(len(env_ids),) bool: the ending episodes a statistic counts - completed (ended at this reset after at least one
    step) and not ended by a solver fault (no task outcome; its last step's state is not finite)."""
    return env.reset_buf[env_ids] & (env.episode_length_buf[env_ids] > 0) & ~faulted(env, env_ids)


class SolverHealthEvent(ManagerTermBase):
    """Startup event whose construction (the event manager builds class terms once the physics backend exists, before
    the solver) requests the OVERFLOW and SOLVER_ITERATIONS observables and binds ``env.solver_health`` when the solver
    is built, its sampler on every substep (before any step graph is captured). The term owns the request (a request
    replaces its owner's earlier one, so the owner cannot be the environment, which owns the contact forces')."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        from newton.solvers import SolverBase, SolverMuJoCo

        manager = env.sim.backend_manager
        manager.request_solver_observables(SolverMuJoCo.ObservableKind.OVERFLOW,
                                           SolverBase.ObservableKind.SOLVER_ITERATIONS, owner=self)
        backend = manager.backend

        def bind() -> None:
            health = SolverHealth(backend, backend.solver_observables, env.device)
            backend.post_solver_substep_callbacks.append(health.sample)
            env.solver_health = health

        if backend.solver is not None:
            raise RuntimeError("The solver health must be requested before the Newton solver is built.")
        backend.solver_init_callbacks.append(bind)
        # A health source of the task's contact sensing (its drain reads ``counters`` in the update's one copy, then
        # ``metrics`` and ``clear``), registered by the task state, which exists before the solver.
        env.solver_health_source = self

    @property
    def counters(self) -> torch.Tensor:
        return self._env.solver_health.counters

    def metrics(self, values: list[int]) -> dict[str, list[float]]:
        return self._env.solver_health.metrics(values)

    def clear(self) -> None:
        self._env.solver_health.clear()

    def __call__(self, env, env_ids) -> None:
        pass


__all__ = ["FAULT_BITS", "FAULT_MIN_COUNT", "FAULT_RATE_LIMIT", "ITERATION_EDGES", "POOL_OVERFLOW_COUNTERS",
           "SOLVER_FAULT_REWARD", "SOLVER_FAULT_TERM", "SolverHealth", "SolverHealthEvent", "counted_episodes",
           "counter_names", "fault_mask", "fault_mask_bits", "faulted", "overflow_bits", "solver_fault",
           "zero_reward_on_solver_fault"]
