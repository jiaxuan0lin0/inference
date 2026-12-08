"""The force-closure contact set of every environment (mdp/force_closure.py) from the hand's raw PhysX contacts.

The combined hand contact view (mdp/hand_contact_view.py) gives every hand/object contact point of a physics tick with
its signed normal force: ``fn * raw_normal`` is the force on the hand body, so the force the hand applies to the object
points along the hand surface's outward normal ``-fn * raw_normal / |fn raw_normal|``. A point is classified in its
body's frame at the pose the body had when PhysX generated the tick's contacts - captured before the physics step, as
the S2 classification does (mdp/palmar_contacts.PalmarContactTracker.capture_poses). It is accepted on a finger's
reviewed inner or side surface (the S2 contract's surfaces: label PALMAR) or on the palm's grasping side (the agreed
palm surface: the outward normal's palmar component, palm +x, above CONTACT_DISTANCE_PALM_NORMAL_MIN - the palmar face
and its bevels, not the lateral sides); dorsal and unknown points are
left out (unknown ones counted). The fingers' floor is S2's: a finger counts with at least ``finger_floor_n`` of
accepted load over its bodies (the palm alike); its points then all count, whatever each one carries (the measured force
selects contacts, it never weighs the wrenches). A full contact buffer (PhysX may have truncated it) gives no contact at
all, as S2 fails closed on it; the S2 tracker's health check raises on it at the policy boundary.

The slots: every body that can carry accepted contacts has one slot per direction of ``directions`` (unit vectors in the
body's frame, default SLOT_DIRECTIONS: the 6 axes, then the 8 diagonals of a cube, turned by a fixed generic rotation),
each holding the body's accepted point farthest along its direction - a tie goes to the point farthest along
TIE_POSITION, then to the normal farthest along TIE_NORMAL, then by the point's and the normal's coordinates in the
body frame (x, y, z, nx, ny, nz, the largest first), so that only identical points with identical normals (identical
wrenches) are left to the report order: the corners of the body's contact patch. The GPU reports a body's points in an
order that changes from tick to tick; a slot keeps its meaning, so the certificate's coefficients, solved at a control
step's end, are verified slot by slot on the next ticks' points (a patch that shrinks moves its corners together and
loses the certificate with them). The corners are a subset of the accepted points, so a certificate on them is one on
all of them. They are a measured, conservative sample of the patch: where every vertex of a planar patch's hull is a
corner, the other points add nothing (their wrenches are convex combinations of the corners'), but fixed directions can
miss a vertex whose normal cone is narrow (6, 14 and 26 directions gave the same certificates in the simulator checks).

Points and normals come in the object's frame, relative to its centre of mass: the certificate's 12 axis wrenches are
the object's axes, so it does not change when the hand and the object turn together.
"""

from __future__ import annotations


import itertools

import torch
import warp as wp

from manipulation.robots.sharpa_common import SHARPA_PALM_BODY_NAME

from manipulation.tasks.functional_grasping.core.sensing.palmar_contacts import PALMAR, UNKNOWN, PalmarSurfaceClassifier, load_annotation_geometry

PALM_SENSOR_NAME = "palm_object_contact"
# The palm's grasping side: a palm point counts when its outward normal's palmar component (palm +x) exceeds this. The
# palm hull's lateral sides have |n_x| < 0.1 (57 of its 224 cm2 within 0.02), its bevels toward the palmar face 0.1-0.9
# (Codex 10-14: the palmar face and its bevels, not the sides, until reviewed palm labels exist).
CONTACT_DISTANCE_PALM_NORMAL_MIN = 0.1


def _generic_rotation() -> torch.Tensor:
    """The slot directions' fixed turn: 0.1 rad about (1, 2, 3)."""
    axis = torch.nn.functional.normalize(torch.tensor([1.0, 2.0, 3.0]), dim=0)
    skew = torch.tensor([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return torch.linalg.matrix_exp(0.1 * skew)


def slot_directions(kind: str = "axes+diagonals") -> torch.Tensor:
    """Unit slot directions (D, 3) in a body's frame, in this order: the 6 axes (+x, -x, +y, -y, +z, -z), with
    "axes+diagonals" (14) the 8 cube diagonals, with "dense" (26) also the 12 edge midpoints; turned by a fixed generic
    rotation (0.1 rad about (1, 2, 3))."""
    groups = {"axes": (1,), "axes+diagonals": (1, 3), "dense": (1, 3, 2)}
    if kind not in groups:
        raise ValueError(f"Unknown slot directions {kind!r}.")
    vectors = []
    for nonzero in groups[kind]:
        if nonzero == 1:
            vectors += [sign * axis for axis in torch.eye(3) for sign in (1.0, -1.0)]
        else:
            vectors += [torch.tensor(v) for v in itertools.product((1.0, 0.0, -1.0), repeat=3)
                        if sum(c != 0.0 for c in v) == nonzero]
    chosen = torch.nn.functional.normalize(torch.stack(vectors), dim=-1)
    return chosen @ _generic_rotation().T


SLOT_DIRECTIONS = slot_directions()
# The ties' directions (body frame): generic, none of the slot directions.
TIE_POSITION = torch.nn.functional.normalize(torch.tensor([0.37, -0.58, 0.73]), dim=0)
TIE_NORMAL = torch.nn.functional.normalize(torch.tensor([-0.61, 0.29, 0.74]), dim=0)


def corner_slots(env_index: torch.Tensor, body_slot: torch.Tensor, local_points: torch.Tensor,
                 local_normals: torch.Tensor, directions: torch.Tensor, num_envs: int, num_bodies: int, *,
                 tie_position: torch.Tensor = TIE_POSITION,
                 tie_normal: torch.Tensor = TIE_NORMAL) -> tuple[torch.Tensor, torch.Tensor]:
    """The corner slots of contact points (module docstring): points (N,) of environment ``env_index`` on the body with
    slot block ``body_slot`` (0 .. num_bodies - 1) at ``local_points`` (N, 3) with outward ``local_normals`` (N, 3) in
    that body's frame, ``directions`` (D, 3), ties as the module docstring says (``tie_position`` and ``tie_normal``
    replace TIE_POSITION and TIE_NORMAL). Returns the filled slots as flat indices into (num_envs, num_bodies * D) and,
    per filled slot, the index of its point."""
    count, per_body = local_points.shape[0], directions.shape[0]
    slots = num_envs * num_bodies * per_body
    device, dtype = local_points.device, local_points.dtype
    flat = (env_index * (num_bodies * per_body) + body_slot * per_body)[:, None] + torch.arange(per_body, device=device)
    # The reach, then the two generic projections, then the point's and the normal's coordinates in order: a slot is
    # left to the report order only among identical points with identical normals.
    keys = [local_points @ directions.to(local_points).T,
            (local_points @ tie_position.to(local_points))[:, None].expand(-1, per_body),
            (local_normals @ tie_normal.to(local_points))[:, None].expand(-1, per_body)]
    keys += [column[:, None].expand(-1, per_body) for column in torch.cat((local_points, local_normals), dim=-1).T]
    winner = torch.ones_like(flat, dtype=torch.bool)
    for key in keys:
        candidate = torch.where(winner, key, torch.full_like(key, -torch.inf))
        best = torch.full((slots,), -torch.inf, dtype=dtype, device=device).scatter_reduce(
            0, flat.flatten(), candidate.flatten(), "amax")
        winner &= candidate == best[flat]
    order = torch.arange(count, device=device)[:, None].expand_as(flat)
    first = torch.full((slots,), count, dtype=torch.long, device=device).scatter_reduce(
        0, flat[winner], order[winner], "amin")
    filled = torch.nonzero(first < count, as_tuple=False).flatten()
    return filled, first[filled]


class ClosureContactReader:
    """Accepted hand/object contact points per environment in corner slots (module docstring) from ``view`` (a
    HandContactView over the finger sensors and the palm's); ``object_filter`` is the object's column among the view's
    filters."""

    def __init__(self, env, view, *, object_filter: int = 0, finger_floor_n: float = 0.1,
                 directions: torch.Tensor = SLOT_DIRECTIONS):
        self.env, self.view = env, view
        self.num_envs = int(env.num_envs)
        self.device = torch.device(env.device)
        self.object_filter = int(object_filter)
        self.finger_floor_n = float(finger_floor_n)
        robot = env.scene["robot"]
        bindings = {binding.sensor_name: binding for binding in load_annotation_geometry().bodies}
        body_ids, fingers, meshes = [], [], []
        for name in view.sensor_names:
            if name == PALM_SENSOR_NAME:
                body_ids.append(robot.body_names.index(SHARPA_PALM_BODY_NAME))
                fingers.append(5)
                meshes.append(None)
            elif name in bindings:
                body_ids.append(robot.body_names.index(bindings[name].body_name))
                fingers.append(bindings[name].finger_index)
                meshes.append(bindings[name].mesh)
            else:
                body_ids.append(-1)  # a sensor outside the hand's grasping surfaces (never accepted)
                fingers.append(-1)
                meshes.append(None)
        self.body_ids = torch.tensor(body_ids, dtype=torch.long, device=self.device)
        self.fingers = torch.tensor(fingers, dtype=torch.long, device=self.device)
        self.meshes = meshes
        self.classifier = PalmarSurfaceClassifier(self.device)
        # Per sensor: its annotation faces (none for the palm and the sensors outside the grasping surfaces) and whether
        # it is the palm, so that one launch classifies every point of a tick.
        ranges = [self.classifier.geometry.mesh_ranges[mesh] if mesh is not None else (0, 0) for mesh in meshes]
        self.sensor_face_start = torch.tensor([start for start, _ in ranges], dtype=torch.int32, device=self.device)
        self.sensor_face_count = torch.tensor([count for _, count in ranges], dtype=torch.int32, device=self.device)
        self.sensor_has_mesh = torch.tensor([mesh is not None for mesh in meshes], device=self.device)
        self.sensor_is_palm = torch.tensor([name == PALM_SENSOR_NAME for name in view.sensor_names], device=self.device)
        self._flags = torch.tensor([False, True], device=self.device)
        accepting = [s for s, body in enumerate(body_ids) if body >= 0]
        self.sensor_block = torch.full((len(body_ids),), -1, dtype=torch.long, device=self.device)
        self.sensor_block[accepting] = torch.arange(len(accepting), device=self.device)
        self.directions = directions.to(self.device, torch.float32)
        self.num_bodies = len(accepting)
        self.num_slots = self.num_bodies * self.directions.shape[0]
        # Per slot: its sensor, its finger (0..4 thumb..pinky, 5 the palm) and its body block.
        self.slot_sensor = torch.tensor(accepting, dtype=torch.long, device=self.device).repeat_interleave(
            self.directions.shape[0])
        self.slot_finger = self.fingers[self.slot_sensor]
        self.slot_block = self.sensor_block[self.slot_sensor]

    def read(self, body_pose_w: torch.Tensor, frame_pose_w: torch.Tensor) -> dict[str, torch.Tensor]:
        """The corner slots of this tick: ``points`` (E, S, 3) relative to the object's centre of mass and ``normals``
        (E, S, 3) the unit direction of the hand's push on the object, both in the object's frame; ``valid`` (E, S),
        ``load_n`` (E, S) of the slot's point, ``source`` (E, S) its index among the tick's contact points (-1 empty;
        slots holding the same point share it) and ``local_points`` (E, S, 3) its position in its body's frame, with
        ``slot_block`` (S,) each slot's body block; per environment the accepted load ``finger_load_n`` (E, 6:
        thumb..pinky, palm), the accepted points ``finger_points`` (E, 6), ``point_count`` (E,) and the finger points of
        unknown surface ``unknown_points`` (E,); ``saturated`` () a full contact buffer (then no contact at all).
        ``body_pose_w`` (E, B, 7): the robot's body poses the tick's contacts were generated at (captured before the
        physics step); ``frame_pose_w`` (E, 7): the object's centre of mass and orientation (world)."""
        from isaaclab.utils.math import quat_apply_inverse

        force, points, normals, _separation, counts, starts = (wp.to_torch(x) for x in self.view.contact_data())
        n, rows, k = self.num_envs, counts.shape[0], self.num_slots
        result = {"points": torch.zeros(n, k, 3, device=self.device),
                  "normals": torch.zeros(n, k, 3, device=self.device),
                  "valid": torch.zeros(n, k, dtype=torch.bool, device=self.device),
                  "load_n": torch.zeros(n, k, device=self.device),
                  "source": torch.full((n, k), -1, dtype=torch.long, device=self.device),
                  "local_points": torch.zeros(n, k, 3, device=self.device), "slot_block": self.slot_block,
                  "finger_load_n": torch.zeros(n, 6, device=self.device),
                  "finger_points": torch.zeros(n, 6, dtype=torch.long, device=self.device),
                  "point_count": torch.zeros(n, dtype=torch.long, device=self.device),
                  "unknown_points": torch.zeros(n, dtype=torch.long, device=self.device),
                  "saturated": self._flags[0]}
        count = counts[:, self.object_filter].to(torch.long)
        start = starts[:, self.object_filter].to(torch.long)
        # One host read per tick: the buffer's occupancy (a full buffer may be truncated) and the object's points.
        occupied, total = torch.stack((counts.to(torch.long).sum(), count.sum())).tolist()
        if occupied >= int(self.view.capacity):
            result["saturated"] = self._flags[1]
            return result
        if total == 0:
            return result
        row = torch.repeat_interleave(torch.arange(rows, device=self.device), count, output_size=total)
        offset = torch.arange(total, device=self.device) - torch.repeat_interleave(
            torch.cumsum(count, 0) - count, count, output_size=total)
        index = start[row] + offset
        fn = force.reshape(force.shape[0], -1)[index, 0]
        raw = normals[index]
        point = points[index]
        load = fn.abs() * torch.linalg.vector_norm(raw, dim=-1)
        ok = torch.isfinite(load) & (load > 1.0e-6)
        push = raw * (-fn / load.clamp_min(1.0e-12))[:, None]
        sensor = row // n
        env_index = row % n
        body = self.body_ids[sensor]
        ok &= body >= 0
        pose = body_pose_w[env_index, body.clamp_min(0)]
        local_point = quat_apply_inverse(pose[:, 3:7], point - pose[:, :3])
        local_push = quat_apply_inverse(pose[:, 3:7], push)
        labels = self.classifier.classify_points(local_point, local_push, self.sensor_face_start[sensor],
                                                 self.sensor_face_count[sensor])
        palm = self.sensor_is_palm[sensor]
        accepted = ok & torch.where(palm, local_push[:, 0] > CONTACT_DISTANCE_PALM_NORMAL_MIN, labels == PALMAR)
        unknown = ok & self.sensor_has_mesh[sensor] & (labels == UNKNOWN)
        result["unknown_points"].index_add_(0, env_index, unknown.long())
        finger = self.fingers[sensor].clamp_min(0)
        finger_load = result["finger_load_n"].index_put_(
            (env_index, finger), torch.where(accepted, load, torch.zeros_like(load)), accumulate=True)
        accepted &= finger_load[env_index, finger] >= self.finger_floor_n
        result["finger_points"].index_put_((env_index, finger), accepted.long(), accumulate=True)
        result["point_count"].index_add_(0, env_index, accepted.long())
        keep = torch.nonzero(accepted, as_tuple=False).flatten()
        if keep.numel() == 0:
            return result
        filled, chosen = corner_slots(env_index[keep], self.sensor_block[sensor[keep]], local_point[keep],
                                      local_push[keep], self.directions, n, self.num_bodies)
        chosen = keep[chosen]
        env_slot, slot = filled // k, filled % k
        frame = frame_pose_w[env_index[chosen]]
        result["points"][env_slot, slot] = quat_apply_inverse(frame[:, 3:7], point[chosen] - frame[:, :3])
        result["normals"][env_slot, slot] = torch.nn.functional.normalize(
            quat_apply_inverse(frame[:, 3:7], push[chosen]), dim=-1)
        result["valid"][env_slot, slot] = True
        result["load_n"][env_slot, slot] = load[chosen]
        result["source"][env_slot, slot] = chosen
        result["local_points"][env_slot, slot] = local_point[chosen]
        return result


__all__ = ["CONTACT_DISTANCE_PALM_NORMAL_MIN", "ClosureContactReader", "PALM_SENSOR_NAME", "SLOT_DIRECTIONS",
           "TIE_NORMAL", "TIE_POSITION", "corner_slots", "slot_directions"]
