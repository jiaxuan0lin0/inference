"""Reuse Isaac Lab's link-local center-of-mass buffer instead of re-reading PhysX.

Isaac Lab marks ``data.body_com_pose_b`` stale after every physics step and
every joint-state write, and then copies the CoMs of all environments from the
CPU-side PhysX model: about 50 ms per read at 16384 environments, once for the
palm Jacobian after resets and once for link velocities in the observations.
Link-local CoMs are model constants. They change only through
``set_coms_index``, which writes this same buffer, so after one read the buffer
is always current and Isaac Lab's derived quantities stay bitwise identical.
Use it only for assets whose CoMs no event randomizes (the Sharpa hand here).
"""

from __future__ import annotations


def mark_static_com_fresh(data) -> None:
    """Let the next ``body_com_pose_b``-derived read use the buffered CoMs.

    Reads PhysX once per data object; afterwards only the buffer timestamp is
    advanced. Objects without Isaac Lab's timestamped buffer are left alone.
    """
    buffer = getattr(data, "_body_com_pose_b", None)
    if buffer is None or not hasattr(buffer, "timestamp") or not hasattr(data, "_sim_timestamp"):
        return
    if not getattr(data, "_static_com_loaded", False):
        data.body_com_pose_b  # the one PhysX read
        data._static_com_loaded = True
    buffer.timestamp = data._sim_timestamp


__all__ = ["mark_static_com_fresh"]
