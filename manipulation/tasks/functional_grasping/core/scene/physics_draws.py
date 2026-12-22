from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from manipulation.physics.newton.model_update_graph import graph_model_updates

"""The per-environment physics draws a continuation-pool restore carries (user 11-20: "对于恢复出来的，他们是做一半的，这时候你让
前后物理参数不一致我认为是一个严重的不可接受的问题").

The startup draw terms (core/scene/object_density.py, friction.py, pd_gains.py, arm_friction.py) and the per-episode
table height (core/mdp/arm_reset.py) register themselves with the environment (``register``). Each term has

* ``draw_key``: its name in a frame's columns;
* ``draw_fields``: name -> its per-environment record of the draw ((N, ...) float32, the critic's physics context and
  the frame's columns read it);
* ``write(ids)``: after the records of ``ids`` are set, write them into the simulator: Newton model arrays (written in
  place, the solver notified through Isaac Lab's model-change flags) or device tensors the physics step reads. Device
  work only: no host access, no allocation of a buffer the physics graph captured;
* ``draw_per_episode`` (optional, default False): the term draws anew at every reset (the table height), so a native
  episode keeps its reset's draw.

``restore`` and ``revert`` set the records, ``write`` puts the records of a reset's environments into the simulator once
(the reverts and the restores of one reset in one pass); all device work, no host synchronization (the PhysX line
needed one per call, because PhysX took masses, inertias, materials and drive gains on the CPU). A restored
environment keeps the donor's physics only for the continued episode (Codex final review #10: a native episode with the
donor's physics - a pool row's, possibly easier, dynamics - would count toward promotion): its next native episode gets
the environment's own startup draws back (``revert``; the pool's own host transfer tells the host whether any reset
environment reverts, so the model is not written on resets without one or a restore). The startup draws are kept
from before the first restore. The critic's physics context is recomputed after a write (``version``).
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def register(env: ManagerBasedEnv, term) -> None:
    """Register a draw term (at its construction: the event manager's term order, the same on every rank). The
    first registration lets the solver replay the model updates of the terms' writes from CUDA graphs
    (:func:`~manipulation.physics.newton.model_update_graph.graph_model_updates`)."""
    if not hasattr(env, "_physics_draw_terms"):
        env._physics_draw_terms = []
        env._physics_draws_version = 0
        graph_model_updates(env.sim)
    env._physics_draw_terms.append(term)


def terms(env: ManagerBasedEnv) -> list:
    return list(getattr(env, "_physics_draw_terms", ()))


def version(env: ManagerBasedEnv) -> int:
    """Bumped by every restore and revert: the records changed."""
    return int(getattr(env, "_physics_draws_version", 0))


def layout(env: ManagerBasedEnv) -> list[tuple[str, tuple[int, ...]]]:
    """(``<draw_key>.<field>``, per-row shape) of every registered term's fields, in order."""
    return [(f"{term.draw_key}.{name}", tuple(value.shape[1:]))
            for term in terms(env) for name, value in term.draw_fields.items()]


def fields(env: ManagerBasedEnv) -> list[torch.Tensor]:
    """The records in ``layout`` order."""
    return [value for term in terms(env) for value in term.draw_fields.values()]


def donors(env: ManagerBasedEnv) -> torch.Tensor | None:
    """(N,) bool: the environments whose physics a restore replaced since their last native episode (None before the
    first restore)."""
    return getattr(env, "_physics_draws_donor", None)


def _keep_startup(env: ManagerBasedEnv, registered: list) -> None:
    """Before the first restore: every environment's startup draws (the terms drawn once), and no donor yet."""
    if getattr(env, "_physics_draws_startup", None) is not None:
        return
    env._physics_draws_startup = [None if getattr(term, "draw_per_episode", False) else
                                  {name: value.clone() for name, value in term.draw_fields.items()}
                                  for term in registered]
    first = fields(env)[0]
    env._physics_draws_donor = torch.zeros(first.shape[0], dtype=torch.bool, device=first.device)


def restore(env: ManagerBasedEnv, ids: torch.Tensor, packed: torch.Tensor) -> None:
    """The stored draws ``packed`` ((len(ids), width) in ``layout`` order) into the records of the environments ``ids``
    (device), which become donors. The simulator takes them at the reset's one ``write``."""
    registered = terms(env)
    if not registered:
        return
    _keep_startup(env, registered)
    rows, column = len(ids), 0
    for term in registered:
        for value in term.draw_fields.values():
            width = value[0].numel()
            value[ids] = packed[:, column:column + width].reshape(rows, *value.shape[1:]).to(value.dtype)
            column += width
    env._physics_draws_donor.index_fill_(0, ids, True)


def revert(env: ManagerBasedEnv, ids: torch.Tensor, mask: torch.Tensor) -> None:
    """The reset environments ``ids[mask]`` (native episodes of donor environments) get their own startup draws back in
    their records (their per-episode draws stay the reset's); masked device work over every environment of ``ids``. The
    simulator takes them at the reset's one ``write``."""
    registered = terms(env)
    rows = len(ids)
    for term, startup in zip(registered, env._physics_draws_startup):
        if startup is not None:
            for name, value in term.draw_fields.items():
                value[ids] = torch.where(mask.view(rows, *(1,) * (value.dim() - 1)), startup[name][ids], value[ids])
    env._physics_draws_donor[ids] &= ~mask


def write(env: ManagerBasedEnv, ids: torch.Tensor) -> None:
    """The records of the environments ``ids`` (device) into the simulator: every term's write once - a reset's
    reverts and restores in one pass (an unchanged record is written back as it is)."""
    for term in terms(env):
        term.write(ids)
    env._physics_draws_version = version(env) + 1


def changed(env: ManagerBasedEnv) -> None:
    """The records changed outside a restore (playback's nominal physics): the critic's physics context is
    recomputed."""
    env._physics_draws_version = version(env) + 1


def own(env: ManagerBasedEnv, term, name: str, ids: torch.Tensor) -> torch.Tensor:
    """(len(ids), ...) the environments' own value of ``term``'s record ``name``: a donor environment's startup draw
    (a restore's donor record stays until the next reset's revert, which follows that reset's start draw), else the
    record (its own draw, a per-episode term's this reset's). Device work, no host read."""
    value = term.draw_fields[name][ids]
    startup = getattr(env, "_physics_draws_startup", None)
    kept = None if startup is None else startup[terms(env).index(term)]
    if kept is None:
        return value
    donor = env._physics_draws_donor[ids].view(len(ids), *(1,) * (value.dim() - 1))
    return torch.where(donor, kept[name][ids], value)


__all__ = ["changed", "donors", "fields", "layout", "own", "register", "restore", "revert", "terms", "version",
           "write"]
