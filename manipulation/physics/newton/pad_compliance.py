"""Pad contact compliance per contact patch: the soft pads' stiffness in N/m, split over a patch's contact points.

Newton's force-space contact law (``mujoco:solref_mode = 0``: ``ke`` [N/m], ``kd`` [N s/m], scaled by the pair's
inverse weight) applies only when both shapes of a contact are force-space; against a shape with a raw MuJoCo
``solref`` (objects, table, rigid hand surfaces) the pad's own ``solref`` would be read as a mass-normalized time
constant, so the pad's stiffness would depend on the object's mass. And the law is per contact point: a patch that
switches between one and two points doubles its stiffness. Right after Newton's conversion to MuJoCo Warp, two batched
kernels therefore write the ``solref`` of every pad contact:

1. Per (pad, counterpart class), the sum and the maximum of the penetration depths of its contact points
   (``d = max(-dist, 0)``), pooled as integer nanometres so that neither depends on the order of the atomic
   operations (deterministic).
2. Every point of the patch gets the stiffness ``ke * d_max / sum d`` and the damping ``kd * d_max / sum d`` (the full
   ``ke`` / ``kd`` while the patch has no penetration), so the patch force is ``sum k d = ke * d_max``: one spring on
   the deepest penetration however many points carry it, continuous when a point enters or leaves. (A depth-weighted
   share ``ke * d / sum d`` per point flattens the force curve to zero slope where a second, shallower point enters.)
   The stiffness becomes a ``solref`` with Newton's own force-space formula and the inverse weight of both bodies.

The kernels are graph-capturable (fixed launch size, device arrays, no host synchronization). The pad stiffness and
damping are per world and finger (:attr:`PadPatchCompliance.pad_ke`, :attr:`PadPatchCompliance.pad_kd`), written in
place for domain randomization. Contacts on the DP shell (also under the pad) keep the shell's rigid ``solref``.
"""

from __future__ import annotations

import numpy as np
import warp as wp

import newton

from .contact_materials import FINGERS, NUM_SURFACE_CLASSES, ShapeClassTable

vec5 = wp.types.vector(length=5, dtype=wp.float32)

_NUM_FINGERS = wp.constant(len(FINGERS))
_DEPTH_SCALE = wp.constant(1.0e9)  # depths are pooled as integer nanometres: an order-independent (deterministic) sum
_EPS = wp.constant(1.0e-12)


@wp.func
def _pad_side(shape_a: int, shape_b: int, pad_slot: wp.array(dtype=wp.int32), shape_key: wp.array(dtype=wp.int32),
              num_keys: int):
    """Patch index ``slot * num_keys + counterpart key`` of a contact with a pad, else -1; and the pad slot."""
    slot = pad_slot[shape_a]
    other = shape_b
    if slot < 0:
        slot = pad_slot[shape_b]
        other = shape_a
    if slot < 0:
        return -1, -1
    return slot * num_keys + shape_key[other], slot


@wp.func
def _quantized_depth(dist: float) -> wp.int64:
    """Penetration depth ``max(-dist, 0)`` in integer nanometres (capped at 1 m)."""
    return wp.int64(wp.min(wp.max(-dist, 0.0), 1.0) * _DEPTH_SCALE + 0.5)


@wp.kernel(enable_backward=False)
def pad_patch_depth_kernel(
    rigid_contact_count: wp.array(dtype=wp.int32),
    rigid_contact_shape0: wp.array(dtype=wp.int32),
    rigid_contact_shape1: wp.array(dtype=wp.int32),
    tid_to_cid: wp.array(dtype=wp.int32),
    nacon: wp.array(dtype=wp.int32),
    contact_dist: wp.array(dtype=wp.float32),
    pad_slot: wp.array(dtype=wp.int32),
    shape_key: wp.array(dtype=wp.int32),
    num_keys: int,
    patch_depth: wp.array2d(dtype=wp.int64),
):
    tid = wp.tid()
    if tid >= rigid_contact_count[0]:
        return
    cid = tid_to_cid[tid]
    if cid < 0 or cid >= nacon[0] or cid >= contact_dist.shape[0]:
        return
    shape_a = rigid_contact_shape0[tid]
    shape_b = rigid_contact_shape1[tid]
    if shape_a < 0 or shape_b < 0:
        return
    patch, slot = _pad_side(shape_a, shape_b, pad_slot, shape_key, num_keys)
    if patch < 0:
        return
    depth = _quantized_depth(contact_dist[cid])
    wp.atomic_add(patch_depth, patch, 0, depth)
    wp.atomic_max(patch_depth, patch, 1, depth)


@wp.kernel(enable_backward=False)
def pad_patch_solref_kernel(
    rigid_contact_count: wp.array(dtype=wp.int32),
    rigid_contact_shape0: wp.array(dtype=wp.int32),
    rigid_contact_shape1: wp.array(dtype=wp.int32),
    tid_to_cid: wp.array(dtype=wp.int32),
    nacon: wp.array(dtype=wp.int32),
    contact_dist: wp.array(dtype=wp.float32),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_worldid: wp.array(dtype=wp.int32),
    contact_dim: wp.array(dtype=wp.int32),
    contact_friction: wp.array(dtype=vec5),
    contact_solimp: wp.array(dtype=vec5),
    geom_bodyid: wp.array(dtype=wp.int32),
    body_invweight0: wp.array2d(dtype=wp.vec2),
    impratio_invsqrt: wp.array(dtype=wp.float32),
    is_elliptic: bool,
    world_timestep: wp.array(dtype=wp.float32),
    refsafe: bool,
    pad_slot: wp.array(dtype=wp.int32),
    shape_key: wp.array(dtype=wp.int32),
    num_keys: int,
    patch_depth: wp.array2d(dtype=wp.int64),
    pad_ke: wp.array2d(dtype=wp.float32),
    pad_kd: wp.array2d(dtype=wp.float32),
    contact_solref: wp.array(dtype=wp.vec2),
):
    tid = wp.tid()
    if tid >= rigid_contact_count[0]:
        return
    cid = tid_to_cid[tid]
    if cid < 0 or cid >= nacon[0] or cid >= contact_solref.shape[0]:
        return
    shape_a = rigid_contact_shape0[tid]
    shape_b = rigid_contact_shape1[tid]
    if shape_a < 0 or shape_b < 0:
        return
    patch, slot = _pad_side(shape_a, shape_b, pad_slot, shape_key, num_keys)
    if patch < 0:
        return
    total = patch_depth[patch, 0]
    weight = float(1.0)
    if total > wp.int64(0):
        weight = float(patch_depth[patch, 1]) / float(total)
    world = slot // _NUM_FINGERS
    finger = slot - world * _NUM_FINGERS
    ke = pad_ke[world, finger] * weight
    kd = pad_kd[world, finger] * weight

    # Newton's per-contact stiffness conversion (SolverMuJoCo contact conversion, ``_normal_contact_gain_factor``)
    # with the inverse weight of both bodies. It keeps the stiffness when MuJoCo's refsafe floor (time constant >= 2 dt)
    # binds, also where the stiffness alone needs a time constant below 2 dt (light objects, stiff pads): the floor
    # is applied here to the damping, else MuJoCo would apply it to the stiffness too, cutting it by (critical / 2 dt)^2.
    geoms = contact_geom[cid]
    mj_world = contact_worldid[cid] % body_invweight0.shape[0]
    invweight = body_invweight0[mj_world, geom_bodyid[geoms[0]]][0] + body_invweight0[mj_world, geom_bodyid[geoms[1]]][0]
    dmax = contact_solimp[cid][1]
    if invweight <= 0.0 or dmax >= 1.0:
        return
    gain = 1.0 - dmax
    condim = contact_dim[cid]
    if not is_elliptic and condim > 1:
        mu = contact_friction[cid][0]
        ir = impratio_invsqrt[contact_worldid[cid] % impratio_invsqrt.shape[0]]
        gain = gain * mu * mu * (1.0 + mu * mu) * ir * ir / float(condim - 1)
    k = wp.max(ke * invweight * gain, _EPS)
    critical = wp.sqrt(1.0 / k)
    timeconst = critical
    if kd > 0.0:
        # Newton's force-space damping: ``kd`` is the damping of a single contact, compensated for the impedance's
        # added inertia (SolverMuJoCo's shape-material force-space override).
        timeconst = 2.0 / wp.max(kd * invweight * wp.sqrt(gain * (dmax + gain)), _EPS)
    if refsafe:
        # MuJoCo's floor (time constant >= 2 dt) acts on the damping only: with the damping ratio critical / timeconst
        # (below 1 where the floor binds) the stiffness 1 / (dmax critical)^2 stays the requested one.
        dt = world_timestep[contact_worldid[cid] % world_timestep.shape[0]]
        timeconst = wp.max(timeconst, 2.0 * dt)
    contact_solref[cid] = wp.vec2(timeconst, critical / timeconst)


class PadPatchCompliance:
    """Device-side state of the per-patch pad compliance for one model.

    Args:
        model: The finalized model. The initial ``ke`` / ``kd`` of each pad are its ``shape_material_ke`` /
            ``shape_material_kd`` (written by :func:`~.contact_materials.apply_contact_materials`).
        pad_ids: ``int32 (world_count, 5)`` pad shape of each finger per world.
        shape_key: ``int32 (shape_count,)`` counterpart key of every shape in ``[0, num_keys)``: the depths of a
            pad's contacts are pooled per key (one patch per counterpart surface).
        num_keys: Number of counterpart keys.
    """

    def __init__(self, model: newton.Model, pad_ids: np.ndarray, shape_key: np.ndarray, num_keys: int):
        device = model.device
        worlds, fingers = pad_ids.shape
        if fingers != len(FINGERS) or (pad_ids < 0).any():
            raise ValueError("pad_ids must hold one pad shape per finger and world")
        slot = np.full(model.shape_count, -1, dtype=np.int32)
        slot[pad_ids.reshape(-1)] = np.arange(worlds * fingers, dtype=np.int32)
        self.num_keys = int(num_keys)
        self.pad_slot = wp.array(slot, dtype=wp.int32, device=device)
        self.shape_key = wp.array(np.asarray(shape_key, dtype=np.int32), dtype=wp.int32, device=device)
        self.patch_depth = wp.zeros((worlds * fingers * self.num_keys, 2), dtype=wp.int64, device=device)
        """Per patch: sum and maximum penetration depth [nm] of the current step."""
        self.pad_ke = wp.array(model.shape_material_ke.numpy()[pad_ids], dtype=wp.float32, device=device)
        """``(world_count, 5)`` pad stiffness [N/m] per world and finger; write in place (fixed address under the
        CUDA graph) through ``wp.to_torch(pad_ke)``."""
        self.pad_kd = wp.array(model.shape_material_kd.numpy()[pad_ids], dtype=wp.float32, device=device)
        """``(world_count, 5)`` pad damping [N s/m] per world and finger; written in place like :attr:`pad_ke`."""

    @classmethod
    def from_table(cls, model: newton.Model, table: ShapeClassTable) -> PadPatchCompliance:
        """Patches per (pad, counterpart surface class); unclassified counterparts share one key."""
        return cls(model, table.pad_ids, table.shape_class + 1, NUM_SURFACE_CLASSES + 1)

    def launch(self, contacts: newton.Contacts, tid_to_cid: wp.array, mjw_model, mjw_data, is_elliptic: bool,
               refsafe: bool, launch_dim: int) -> None:
        """Pool the patch depths, then write the pad contacts' ``solref`` (one memset, two kernels)."""
        self.launch_depth(contacts, tid_to_cid, mjw_data, launch_dim)
        self.launch_solref(contacts, tid_to_cid, mjw_model, mjw_data, is_elliptic, refsafe, launch_dim)

    @staticmethod
    def _head(contacts: newton.Contacts, tid_to_cid: wp.array, mjw_data) -> list:
        return [contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1, tid_to_cid,
                mjw_data.nacon, mjw_data.contact.dist]

    def launch_depth(self, contacts: newton.Contacts, tid_to_cid: wp.array, mjw_data, launch_dim: int) -> None:
        """Pool this step's patch depths into :attr:`patch_depth` (one memset, one kernel)."""
        self.patch_depth.zero_()
        wp.launch(pad_patch_depth_kernel, dim=launch_dim,
                  inputs=[*self._head(contacts, tid_to_cid, mjw_data), self.pad_slot, self.shape_key, self.num_keys,
                          self.patch_depth], device=contacts.rigid_contact_count.device)

    def launch_solref(self, contacts: newton.Contacts, tid_to_cid: wp.array, mjw_model, mjw_data, is_elliptic: bool,
                      refsafe: bool, launch_dim: int) -> None:
        """Write the pad contacts' ``solref`` from the pooled patch depths (one kernel)."""
        device = contacts.rigid_contact_count.device
        contact = mjw_data.contact
        head = self._head(contacts, tid_to_cid, mjw_data)
        wp.launch(pad_patch_solref_kernel, dim=launch_dim,
                  inputs=[*head, contact.geom, contact.worldid, contact.dim, contact.friction, contact.solimp,
                          mjw_model.geom_bodyid, mjw_model.body_invweight0, mjw_model.opt.impratio_invsqrt,
                          bool(is_elliptic), mjw_model.opt.timestep, bool(refsafe), self.pad_slot, self.shape_key,
                          self.num_keys, self.patch_depth, self.pad_ke, self.pad_kd, contact.solref],
                  device=device)
