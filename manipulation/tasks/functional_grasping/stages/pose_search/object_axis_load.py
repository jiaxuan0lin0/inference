"""The object's load about every hand joint axis (the support measure of the place search's range-legality rule; made
for the place search's support-excluding over-range penalty, since removed: user 10-19
"我觉得应该改成排除支撑。你和codex 6 astra max进一步讨论下怎么精准'对症惩罚'", gpt-6-astra rounds 42-43).

For hand joint j with axis a_j through o_j (its child link's frame, the URDF axis on the simulated link pose) the object's
contacts on the links distal to j exert the moment

    T_j = sum_c a_j . ((x_c - o_j) x f_c)        and its cancellation-proof magnitude    M_j = sum_c |a_j . ((x_c - o_j) x f_c)|

over every Object contact of those links: the normal contacts (raw PhysX contact data: f = signed normal force x the raw
normal, the force on the hand link) and the friction anchors (PhysX friction data, read from a second contact view so the
two reads never share count / start buffers). Self contacts, the table, gravity and inertia are not in it. One Warp kernel
over (env, link) with the hand's topology (each sensed link's ancestor joints) as constants; the link poses are the ones
captured before the tick whose contacts are read (the contacts' poses).
"""

from __future__ import annotations


import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import torch
import warp as wp

# The range-legality rule's support floor (set for the removed over-range penalty; gpt-6-astra round 43): a joint whose
# axis carries at least this fraction of its effort limit in absolute object moments M is loaded by the object - any real
# load counts as support (user: "要是用于发力形成支撑，完全不应该受罚"); a numerical floor, two orders of magnitude below the
# stapler grasps' smallest support quartile (0.02 E) and three above the posed-hand leakage of the unit tests.
OBJECT_SUPPORT_FLOOR = 1.0e-3
# The health flags of a measurement (sticky; check_health raises on any): 1 normal buffer indices out of range, 2 friction
# buffer indices out of range, 4 a non-finite or degenerate link pose, 8 a non-finite contact moment, 16 the normal buffer
# full (PhysX may have truncated it), 32 the friction buffer full. Incomplete data never pass as "no load".
OBJECT_AXIS_LOAD_FLAGS = {1: "normal contact range", 2: "friction anchor range", 4: "link pose", 8: "non-finite moment",
                          16: "normal buffer saturated", 32: "friction buffer saturated"}


def hand_axis_topology(link_names: Sequence[str], body_names: Sequence[str], joint_names: Sequence[str],
                       urdf_path: str | Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The constants of the measurement from the hand's URDF: ``ancestors`` (L, K) the columns (in ``joint_names``) of the
    revolute joints between the root and each sensed link (-1 padded), ``joint_body`` (J,) the simulated body index of each
    joint's child link (its frame is the joint frame) and ``joint_axis`` (J, 3) each joint's unit axis in that frame. Every
    link with collision geometry distal to a hand joint must be sensed: an unsensed one would hide its contacts."""
    root = ET.parse(urdf_path).getroot()
    colliding = {link.attrib["name"] for link in root.findall("link") if link.find("collision") is not None}
    joints, child_to_joint, parents = {}, {}, set()
    for element in root.findall("joint"):
        axis = element.find("axis")
        entry = {"name": element.attrib["name"], "parent": element.find("parent").attrib["link"],
                 "child": element.find("child").attrib["link"],
                 "axis": tuple(float(v) for v in (axis.attrib.get("xyz") if axis is not None else "1 0 0").split())}
        joints[entry["name"]] = entry
        child_to_joint[entry["child"]] = entry
        parents.add(entry["parent"])
    column = {name: k for k, name in enumerate(joint_names)}
    missing = [name for name in joint_names if name not in joints]
    if missing:
        raise ValueError(f"Hand joints missing from the URDF: {missing}")
    body_index = {name: k for k, name in enumerate(body_names)}

    def chain_of(link: str) -> list[int]:
        chain = []
        while link in child_to_joint:
            entry = child_to_joint[link]
            if entry["name"] in column:
                chain.append(column[entry["name"]])
            link = entry["parent"]
        return chain

    unsensed = sorted(link for link in colliding if link not in link_names and chain_of(link))
    if unsensed:
        raise ValueError(f"Links with collision geometry distal to hand joints are not sensed: {unsensed}")
    chains = []
    for link in link_names:
        if link not in child_to_joint and link not in parents:
            raise ValueError(f"Sensed link {link!r} is not a link of the hand URDF")
        chains.append(chain_of(link))
    depth = max(1, max(len(chain) for chain in chains))
    ancestors = torch.full((len(link_names), depth), -1, dtype=torch.int32)
    for k, chain in enumerate(chains):
        if chain:
            ancestors[k, :len(chain)] = torch.tensor(chain, dtype=torch.int32)
    joint_body, joint_axis = [], []
    for name in joint_names:
        child = joints[name]["child"]
        if child not in body_index:
            raise ValueError(f"Joint {name!r}'s child link {child!r} is not a simulated body")
        joint_body.append(body_index[child])
        axis = torch.tensor(joints[name]["axis"], dtype=torch.float32)
        if not bool(torch.isfinite(axis).all()) or float(axis.norm()) <= 0.0:
            raise ValueError(f"Joint {name!r} has no valid axis")
        joint_axis.append(axis / axis.norm())
    return ancestors, torch.tensor(joint_body, dtype=torch.int32), torch.stack(joint_axis)


@wp.kernel
def _object_axis_moments_kernel(
    normal_force: wp.array2d(dtype=wp.float32), normal_points: wp.array2d(dtype=wp.float32),
    normal_dirs: wp.array2d(dtype=wp.float32), normal_counts: wp.array2d(dtype=wp.uint32),
    normal_starts: wp.array2d(dtype=wp.uint32), normal_capacity: int,
    friction_force: wp.array2d(dtype=wp.float32), friction_points: wp.array2d(dtype=wp.float32),
    friction_counts: wp.array2d(dtype=wp.uint32), friction_starts: wp.array2d(dtype=wp.uint32),
    friction_capacity: int,
    row_offsets: wp.array(dtype=wp.int32), ancestors: wp.array2d(dtype=wp.int32),
    joint_body: wp.array(dtype=wp.int32), joint_axis: wp.array(dtype=wp.vec3),
    poses: wp.array3d(dtype=wp.float32),
    moment_sum: wp.array2d(dtype=wp.float32), moment_magnitude: wp.array2d(dtype=wp.float32),
    health: wp.array(dtype=wp.int32),
):
    env, link = wp.tid()
    row = row_offsets[link] + env
    # Filter 0 is the Object (HandContactView checks the filter order).
    n_count = int(normal_counts[row, 0])
    n_start = int(normal_starts[row, 0])
    if n_count < 0 or n_start < 0 or n_start + n_count > normal_capacity:
        wp.atomic_or(health, 0, 1)
        n_count = 0
    t_count = int(friction_counts[row, 0])
    t_start = int(friction_starts[row, 0])
    if t_count < 0 or t_start < 0 or t_start + t_count > friction_capacity:
        wp.atomic_or(health, 0, 2)
        t_count = 0
    if n_count == 0 and t_count == 0:
        return
    for k in range(ancestors.shape[1]):
        joint = ancestors[link, k]
        if joint < 0:
            continue
        body = joint_body[joint]
        origin = wp.vec3(poses[env, body, 0], poses[env, body, 1], poses[env, body, 2])
        rotation = wp.quat(poses[env, body, 3], poses[env, body, 4], poses[env, body, 5], poses[env, body, 6])
        norm = wp.length(rotation)
        if not (wp.isfinite(norm) and norm > 1.0e-12 and wp.isfinite(origin[0] + origin[1] + origin[2])):
            wp.atomic_or(health, 0, 4)
            continue
        axis = wp.quat_rotate(rotation / norm, joint_axis[joint])
        total = float(0.0)
        absolute = float(0.0)
        for c in range(n_start, n_start + n_count):
            force = normal_force[c, 0] * wp.vec3(normal_dirs[c, 0], normal_dirs[c, 1], normal_dirs[c, 2])
            point = wp.vec3(normal_points[c, 0], normal_points[c, 1], normal_points[c, 2])
            moment = wp.dot(axis, wp.cross(point - origin, force))
            if wp.isfinite(moment):
                total += moment
                absolute += wp.abs(moment)
            else:
                wp.atomic_or(health, 0, 8)
        for c in range(t_start, t_start + t_count):
            force = wp.vec3(friction_force[c, 0], friction_force[c, 1], friction_force[c, 2])
            point = wp.vec3(friction_points[c, 0], friction_points[c, 1], friction_points[c, 2])
            moment = wp.dot(axis, wp.cross(point - origin, force))
            if wp.isfinite(moment):
                total += moment
                absolute += wp.abs(moment)
            else:
                wp.atomic_or(health, 0, 8)
        wp.atomic_add(moment_sum, env, joint, total)
        wp.atomic_add(moment_magnitude, env, joint, absolute)


def object_axis_moments(normal: Sequence, friction: Sequence, row_offsets: torch.Tensor, ancestors: torch.Tensor,
                        joint_body: torch.Tensor, joint_axis: torch.Tensor, poses: torch.Tensor,
                        out_signed: torch.Tensor, out_magnitude: torch.Tensor, health: torch.Tensor) -> None:
    """Fill ``out_signed`` / ``out_magnitude`` (N, J) with T_j / M_j [Nm] (the module docstring) from the raw normal
    buffers ``(force, points, normals, separation, counts, starts)`` and the friction buffers ``(forces, points, counts,
    starts)`` of one tick, the first view row of each sensed link ``row_offsets`` (L,), the topology of
    hand_axis_topology and the link poses (N, bodies, 7; x, y, z, qx, qy, qz, qw) captured before that tick. ``health``
    (1,) int32 collects OBJECT_AXIS_LOAD_FLAGS."""
    n_force, n_points, n_dirs, _separation, n_counts, n_starts = normal
    t_force, t_points, t_counts, t_starts = friction
    device = str(out_signed.device)
    out_signed.zero_()
    out_magnitude.zero_()
    # A full buffer may have been truncated by PhysX for any body or filter: fail closed (no host synchronization).
    for counts, capacity, bit in ((n_counts, int(n_force.shape[0]), 16), (t_counts, int(t_force.shape[0]), 32)):
        total = wp.to_torch(counts).view(torch.int32).sum()
        health.bitwise_or_((total >= capacity).to(torch.int32) * bit)
    num_envs, num_links = out_signed.shape[0], int(row_offsets.shape[0])
    wp.launch(_object_axis_moments_kernel, dim=(num_envs, num_links), inputs=[
        n_force, n_points, n_dirs, n_counts, n_starts, int(n_force.shape[0]),
        t_force, t_points, t_counts, t_starts, int(t_force.shape[0]),
        wp.from_torch(row_offsets.to(torch.int32).contiguous()), wp.from_torch(ancestors.to(torch.int32).contiguous()),
        wp.from_torch(joint_body.to(torch.int32).contiguous()),
        wp.from_torch(joint_axis.to(torch.float32).contiguous(), dtype=wp.vec3),
        wp.from_torch(poses.to(torch.float32).contiguous())],
        outputs=[wp.from_torch(out_signed), wp.from_torch(out_magnitude), wp.from_torch(health)], device=device)


class ObjectAxisLoad:
    """T_j and M_j (the module docstring) of every hand joint for a combined hand contact view (``contact_view``) and a
    second view over the same sensors used only for friction (``friction_view``, both HandContactView).
    ``measure(poses, tick)`` reads tick ``tick``'s normal contacts and friction anchors with the link poses captured before
    that tick and returns (T, M) [Nm], each (N, J) in ``joint_names`` order - once per tick: repeated calls for the same
    tick return the cached sample. ``check_health`` raises on any flag (out-of-range or saturated buffers, degenerate
    poses, non-finite moments)."""

    def __init__(self, contact_view, friction_view, link_names: Sequence[str], body_names: Sequence[str],
                 joint_names: Sequence[str], urdf_path: str | Path, num_envs: int, device: str | torch.device) -> None:
        if friction_view is contact_view:
            raise ValueError("Friction needs its own contact view: the two reads share count / start buffers.")
        if tuple(contact_view.sensor_names) != tuple(friction_view.sensor_names):
            raise ValueError("The friction view must cover the contact view's sensors in the same order.")
        self._contact_view, self._friction_view = contact_view, friction_view
        self.device = torch.device(device)
        ancestors, joint_body, joint_axis = hand_axis_topology(link_names, body_names, joint_names, urdf_path)
        self._ancestors, self._joint_body = ancestors.to(self.device), joint_body.to(self.device)
        self._joint_axis = joint_axis.to(self.device)
        self._row_offsets = torch.tensor([contact_view.row_offset(name) for name in contact_view.sensor_names],
                                         dtype=torch.int32, device=self.device)
        if len(link_names) != len(contact_view.sensor_names):
            raise ValueError("One sensed link per contact view sensor.")
        self.signed = torch.zeros((num_envs, len(joint_names)), device=self.device)
        self.magnitude = torch.zeros_like(self.signed)
        self._health = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._tick = None

    def measure(self, poses: torch.Tensor, tick: int) -> tuple[torch.Tensor, torch.Tensor]:
        if tick != self._tick:
            object_axis_moments(self._contact_view.contact_data(), self._friction_view.friction_data(),
                                self._row_offsets, self._ancestors, self._joint_body, self._joint_axis, poses,
                                self.signed, self.magnitude, self._health)
            self._tick = tick
        return self.signed, self.magnitude

    def check_health(self) -> None:
        flags = int(self._health.item())
        if flags:
            problems = [label for bit, label in OBJECT_AXIS_LOAD_FLAGS.items() if flags & bit]
            raise RuntimeError(f"Object axis load data invalid: {', '.join(problems)}")


__all__ = ["OBJECT_AXIS_LOAD_FLAGS", "OBJECT_SUPPORT_FLOOR", "ObjectAxisLoad", "hand_axis_topology", "object_axis_moments"]
