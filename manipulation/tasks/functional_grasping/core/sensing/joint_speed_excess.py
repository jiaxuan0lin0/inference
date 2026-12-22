"""How often the joints exceed their velocity limits on Newton (a measurement; the Codex review 12-18, finding 4).

PhysX enforced each joint's maximum velocity (the USD / actuator configuration's ``joint_vel_limits``) inside its solver;
MuJoCo Warp has no velocity limit, so a joint may run faster than the limit that still scales its observations and
command increments. Every physics tick (a tick observer of the task-state tracker) one Warp launch compares each
environment's |joint velocity| with its limit and counts, per group (FR3 arm, hand), the joint-ticks above 1x, 1.5x and
2x the limit on the device; the counts cross to the host once per update (``drain``: Metrics/joint_speed_over_limit/*,
each a share of the group's joint-ticks).
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.robots.fr3_sharpa_geometry import FR3_JOINT_NAMES

THRESHOLDS = (1.0, 1.5, 2.0)
GROUPS = ("arm", "hand")


@wp.kernel
def _count_over_limit(joint_vel: wp.array2d(dtype=wp.float32), limit: wp.array(dtype=wp.float32),
                      group: wp.array(dtype=wp.int32), counts: wp.array2d(dtype=wp.int32)):
    env, joint = wp.tid()
    ratio = wp.abs(joint_vel[env, joint]) / limit[joint]
    if ratio > 1.0:
        wp.atomic_add(counts, group[joint], 0, 1)
        if ratio > 1.5:
            wp.atomic_add(counts, group[joint], 1, 1)
            if ratio > 2.0:
                wp.atomic_add(counts, group[joint], 2, 1)


class JointSpeedExcess:
    """Tick observer (``tracker.add_tick_observer``) and update accumulator (``drain``) of the robot's joint-ticks
    above its velocity limits."""

    def __init__(self, robot) -> None:
        self._robot = robot
        device = robot.device
        # The limits PhysX enforced (finite and positive for every joint, the configuration's; read once).
        limit = robot.data.joint_vel_limits.torch[0].to(torch.float32).contiguous()
        if not bool(torch.isfinite(limit).all()) or bool((limit <= 0.0).any()):
            raise ValueError("JointSpeedExcess needs a finite positive velocity limit for every joint.")
        self._limit = wp.from_torch(limit)
        arm = set(FR3_JOINT_NAMES)
        group = torch.tensor([0 if name in arm else 1 for name in robot.joint_names], dtype=torch.int32, device=device)
        self._group = wp.from_torch(group)
        self._joints = torch.bincount(group.long(), minlength=len(GROUPS)).tolist()
        self._counts = torch.zeros(len(GROUPS), len(THRESHOLDS), dtype=torch.int32, device=device)
        self._counts_wp = wp.from_torch(self._counts)
        self._ticks = 0

    def __call__(self, tracker, sample, step) -> None:
        joint_vel = self._robot.data.joint_vel.torch
        wp.launch(_count_over_limit, dim=joint_vel.shape, inputs=[wp.from_torch(joint_vel), self._limit, self._group],
                  outputs=[self._counts_wp], device=str(joint_vel.device),
                  stream=wp.stream_from_torch(torch.cuda.current_stream(joint_vel.device)))
        self._ticks += 1

    def clear(self) -> None:
        self._counts.zero_()
        self._ticks = 0

    def drain(self) -> dict[str, list[float]]:
        counts = self._counts.cpu().tolist()
        envs = self._robot.num_instances
        totals = {f"Metrics/joint_speed_over_limit/{group}_{threshold:g}x": [float(counts[g][t]),
                                                                            float(self._ticks * envs * self._joints[g])]
                  for g, group in enumerate(GROUPS) for t, threshold in enumerate(THRESHOLDS)}
        self.clear()
        return totals


__all__ = ["JointSpeedExcess"]
