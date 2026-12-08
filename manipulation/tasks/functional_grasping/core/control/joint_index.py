from __future__ import annotations

import torch

"""Column gathers by a stored joint-id list without a per-call upload."""


def select_joints(values: torch.Tensor, owner, ids_attr: str) -> torch.Tensor:
    """Return ``values[:, owner.<ids_attr>]`` using a cached device index.

    Indexing a CUDA tensor with a Python list uploads the list, a synchronizing
    copy, on every physics tick. The device copy is rebuilt whenever the list
    changes. The ``_fixed`` prefix keeps it out of replay state snapshots.
    """
    ids = getattr(owner, ids_attr)
    if isinstance(ids, (slice, torch.Tensor)):
        return values[:, ids]
    key = tuple(ids)
    cache_name = f"_fixed{ids_attr}_index"
    cached = owner.__dict__.get(cache_name)
    if cached is None or cached[0] != key or cached[1].device != values.device:
        cached = (key, torch.tensor(key, dtype=torch.long, device=values.device))
        setattr(owner, cache_name, cached)
    return values.index_select(1, cached[1])


def setter_joint_ids(owner, ids_attr: str, device):
    """Joint ids for Isaac Lab ``set_joint_*_target_index`` calls.

    Isaac Lab converts a Python list into a new int32 Warp array (an
    allocation and host upload) on every call. Return the same array, built
    once per list and device, instead; other id forms pass through unchanged.
    """
    ids = getattr(owner, ids_attr)
    if not isinstance(ids, list):
        return ids
    key = (tuple(ids), str(device))
    cache_name = f"_fixed{ids_attr}_warp"
    cached = owner.__dict__.get(cache_name)
    if cached is None or cached[0] != key:
        import warp as wp

        cached = (key, wp.array(ids, dtype=wp.int32, device=str(device)))
        setattr(owner, cache_name, cached)
    return cached[1]


def joint_effort_limits(robot, *, explicit_only: bool = False) -> torch.Tensor:
    """Per-joint actuator effort limits (N, num_joints) gathered from the articulation's actuator models.

    Joints without an actuator model stay NaN. With ``explicit_only`` the joints of implicit actuator
    models also stay NaN: only an explicit model adds a feed-forward effort to its PD torque before
    one effort clip.
    """
    limits = torch.full_like(robot.data.joint_pos.torch, float("nan"))
    for actuator in robot.actuators.values():
        if explicit_only and actuator.is_implicit_model:
            continue
        effort = actuator.effort_limit
        effort = effort.torch if hasattr(effort, "torch") else torch.as_tensor(effort, device=limits.device)
        limits[:, actuator.joint_indices] = effort.to(limits).expand(limits.shape[0], -1)
    return limits


def drive_actuator(robot, joint_names) -> tuple[object, list[int]]:
    """The robot's one implicit actuator group (PhysX's joint drive) holding ``joint_names`` and their columns in its
    joint order."""
    groups = [actuator for actuator in robot.actuators.values() if set(joint_names) <= set(actuator.joint_names)]
    if len(groups) != 1 or not groups[0].is_implicit_model:
        raise ValueError(f"Expected one implicit (PhysX joint drive) actuator group holding {tuple(joint_names)}.")
    names = list(groups[0].joint_names)
    return groups[0], [names.index(name) for name in joint_names]


__all__ = ['drive_actuator', 'joint_effort_limits', 'select_joints', 'setter_joint_ids']

