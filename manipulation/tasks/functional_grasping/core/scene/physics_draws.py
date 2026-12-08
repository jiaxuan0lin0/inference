from __future__ import annotations

from typing import TYPE_CHECKING

import torch

"""The per-environment physics draws a continuation-pool restore carries (user 11-20: "对于恢复出来的，他们是做一半的，这时候你让
前后物理参数不一致我认为是一个严重的不可接受的问题").

The startup draw terms (core/scene/object_density.py, core/scene/friction.py) register themselves with the environment
(``register``). Each term has

* ``draw_key``: its name in a frame's columns;
* ``draw_fields``: name -> its per-environment record of the draw ((N, ...) float32, the critic's physics context and
  the frame's columns read it);
* ``restore_device(ids) -> (len(ids), w)``: after the records of ``ids`` are set, write them into the simulator's
  device-side buffers and return the values its host-side write needs;
* ``restore_host(ids, values)``: the host-side write (PhysX takes model properties - masses, inertias, shape materials
  - on the CPU), with ``ids`` and ``values`` on the CPU;
* ``draw_per_episode`` (optional, default False): the term draws anew at every reset (the table height), so a native
  episode keeps its reset's draw.

A restore call (``restore``) moves every term's values to the host at once: one host synchronization per call, whatever
the number of terms, rows or fields. A restored environment keeps the donor's physics only for the continued episode
(Codex final review #10: a native episode with the donor's physics - a pool row's, possibly easier, dynamics - would
count toward promotion): its next native episode gets the environment's own startup draws back (``revert``, in the
host transfer the pool's reset makes anyway; the startup draws are kept from before the first restore). The critic's physics context is recomputed after a restore
(``version``).
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def register(env: ManagerBasedEnv, term) -> None:
    """Register a startup draw term (at its construction: the event manager's term order, the same on every rank)."""
    if not hasattr(env, "_physics_draw_terms"):
        env._physics_draw_terms = []
        env._physics_draws_version = 0
    env._physics_draw_terms.append(term)


def terms(env: ManagerBasedEnv) -> list:
    return list(getattr(env, "_physics_draw_terms", ()))


def version(env: ManagerBasedEnv) -> int:
    """Bumped by every restore: the records changed."""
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
    """Install the stored draws ``packed`` ((len(ids), width) in ``layout`` order) in the environments ``ids``: the
    records, the simulator's device buffers, then - after one host transfer of the ids and every term's values - its
    host-side properties."""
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
    env._physics_draws_donor[ids] = True
    payload = [ids.to(torch.float32)[:, None]] + [term.restore_device(ids).reshape(rows, -1) for term in registered]
    host = torch.cat(payload, -1).cpu()
    host_ids, column = host[:, 0].to(torch.int64), 1
    for term, part in zip(registered, payload[1:]):
        width = part.shape[1]
        term.restore_host(host_ids, host[:, column:column + width])
        column += width
    env._physics_draws_version = version(env) + 1


def revert(env: ManagerBasedEnv, ids: torch.Tensor, mask: torch.Tensor, carry: torch.Tensor) -> torch.Tensor:
    """The reset environments ``ids[mask]`` (native episodes of donor environments) get their own startup draws back
    (their per-episode draws stay the reset's). Masked device work over every reset environment, then one host
    transfer that also brings ``carry`` ((len(ids),) bool, or values float32 holds exactly) to the host - the caller's
    own transfer (no extra host synchronization); returns ``carry`` on the host, in its dtype."""
    registered = terms(env)
    rows = len(ids)
    for term, startup in zip(registered, env._physics_draws_startup):
        if startup is not None:
            for name, value in term.draw_fields.items():
                value[ids] = torch.where(mask.view(rows, *(1,) * (value.dim() - 1)), startup[name][ids], value[ids])
    env._physics_draws_donor[ids] &= ~mask
    payload = [ids.to(torch.float32)[:, None], mask.to(torch.float32)[:, None], carry.to(torch.float32)[:, None]]
    payload += [term.restore_device(ids).reshape(rows, -1) for term in registered]
    host = torch.cat(payload, -1).cpu()
    reverted = host[:, 1] > 0.5
    if bool(reverted.any()):
        host_ids, column = host[reverted, 0].to(torch.int64), 3
        for term, part in zip(registered, payload[3:]):
            width = part.shape[1]
            term.restore_host(host_ids, host[reverted, column:column + width])
            column += width
        env._physics_draws_version = version(env) + 1
    return host[:, 2].to(carry.dtype)


def changed(env: ManagerBasedEnv) -> None:
    """The records changed outside a restore (playback's nominal physics): the critic's physics context is
    recomputed."""
    env._physics_draws_version = version(env) + 1


__all__ = ["changed", "donors", "fields", "layout", "register", "restore", "revert", "terms", "version"]
