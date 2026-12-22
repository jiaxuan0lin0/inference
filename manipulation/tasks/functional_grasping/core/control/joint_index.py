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


class NewtonPDGroup:
    """An explicit PD group Newton executes (an ``IdealPDActuatorCfg`` group on Newton: one Newton actuator per joint,
    PD control plus a max-effort clamp on PD + feed-forward, the gains from the asset's NewtonActuator prims).

    The Isaac Lab actuator collection maps such a group to the Newton actuator objects, which have no ``joint_names`` or
    torque buffers; this view gives the task the group's joint names and indices (articulation order), its live gains
    and effort limit (N, J) in that order, and its unclipped PD + feed-forward effort from the articulation's torque
    telemetry. ``stiffness`` / ``damping`` / ``effort_limit`` are copies read at construction and refreshed by
    :meth:`write_gains` (the gain randomization); they never change otherwise.
    """

    is_implicit_model = False

    def __init__(self, robot, name: str) -> None:
        from isaaclab.actuators.newton import read_group_parameter

        self.name = name
        self._robot = robot
        ids, names = robot.find_joints(robot.cfg.actuators[name].joint_names_expr)
        self.joint_names = list(names)
        self.joint_indices = torch.as_tensor(list(ids), dtype=torch.long, device=robot.device)
        collection = robot.actuators
        self.stiffness = read_group_parameter(collection, name, "drive", "kp").float()
        self.damping = read_group_parameter(collection, name, "drive", "kd").float()
        self.effort_limit = read_group_parameter(collection, name, "clamping", "max_effort").float()

    @property
    def effort_telemetry(self) -> torch.Tensor:
        """The articulation's unclipped PD + feed-forward effort of the last physics step [N m], (N, num_joints): the
        group's columns are ``joint_indices`` (a fused reader gathers them itself)."""
        return self._robot.actuators.computed_effort.torch

    @property
    def computed_effort(self) -> torch.Tensor:
        """The group's unclipped PD + feed-forward effort of the last physics step [N m], (N, J)."""
        return self.effort_telemetry.index_select(1, self.joint_indices)

    def write_gains(self, stiffness: torch.Tensor, damping: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Write Kp / Kd (n, J) in the group's joint order into Newton's actuator storage (device-side, in place) and
        refresh the copies."""
        from isaaclab.actuators.newton import write_group_parameter

        collection = self._robot.actuators
        write_group_parameter(collection, self.name, "drive", "kp", stiffness, env_ids=env_ids)
        write_group_parameter(collection, self.name, "drive", "kd", damping, env_ids=env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self.stiffness[rows] = stiffness.to(self.stiffness)
        self.damping[rows] = damping.to(self.damping)


def actuator_groups(robot) -> dict[str, object]:
    """The robot's actuator groups by name: Isaac Lab actuator models as they are, Newton-executed groups as one
    :class:`NewtonPDGroup` view each (built once per robot)."""
    groups = robot.__dict__.get("_task_actuator_groups")
    if groups is None:
        native = set(getattr(robot.actuators, "_native_group_names", ()))
        groups = {name: NewtonPDGroup(robot, name) if name in native else group
                  for name, group in robot.actuators.items()}
        robot._task_actuator_groups = groups
    return groups


def joint_effort_limits(robot, *, explicit_only: bool = False) -> torch.Tensor:
    """Per-joint actuator effort limits (N, num_joints) gathered from the articulation's actuator groups.

    Joints without an actuator group stay NaN. With ``explicit_only`` the joints of implicit groups also stay NaN:
    only an explicit group adds a feed-forward effort to its PD torque before one effort clip.
    """
    limits = torch.full_like(robot.data.joint_pos.torch, float("nan"))
    for actuator in actuator_groups(robot).values():
        if actuator.is_implicit_model:
            if explicit_only:
                continue
            effort = robot.data.joint_effort_limits.torch[:, actuator.joint_indices]
        else:
            effort = getattr(actuator, "effort_limit", None)
            effort = getattr(actuator, "actuator_effort_limit", None) if effort is None else effort
            effort = effort.torch if hasattr(effort, "torch") else torch.as_tensor(effort, device=limits.device)
        limits[:, actuator.joint_indices] = effort.to(limits).expand(limits.shape[0], -1)
    return limits


def drive_actuator(robot, joint_names) -> tuple[object, list[int]]:
    """The robot's one implicit actuator group (the solver's joint drive) holding ``joint_names`` and their columns in
    its joint order."""
    groups = [actuator for actuator in actuator_groups(robot).values() if set(joint_names) <= set(actuator.joint_names)]
    if len(groups) != 1 or not groups[0].is_implicit_model:
        raise ValueError(f"Expected one implicit (solver joint drive) actuator group holding {tuple(joint_names)}.")
    names = list(groups[0].joint_names)
    return groups[0], [names.index(name) for name in joint_names]


def explicit_hand_group(robot, joint_names, device, purpose: str) -> tuple[NewtonPDGroup, torch.Tensor]:
    """The one Newton-executed explicit PD group driving every joint of ``joint_names`` and their columns in that
    order: its PD law and its clamp on PD + feed-forward define the summed motor command."""
    names = list(joint_names)
    groups = [group for group in actuator_groups(robot).values() if set(names) <= set(group.joint_names)]
    if len(groups) != 1 or not isinstance(groups[0], NewtonPDGroup):
        raise ValueError(f"{purpose} needs one explicit PD group (IdealPDActuatorCfg, executed by Newton) driving "
                         "every Sharpa joint.")
    group = groups[0]
    return group, torch.tensor([group.joint_names.index(name) for name in names], device=device)


__all__ = ['NewtonPDGroup', 'actuator_groups', 'drive_actuator', 'explicit_hand_group', 'joint_effort_limits',
           'select_joints', 'setter_joint_ids']

