"""The tracker's object clearance sample of a tick (TaskStateTracker._sample_object_clearance) in one Warp launch
(TickSample fusion, group 4).

Per environment: the dataset object's lowest hull point above the table top at its current pose (object_clearance.
hull_table_clearance: the origin's height plus the catalog's support value in -Z, hull_support.object_minimum_t with the
catalog's fixed-orientation cache where it has one, minus the table top; -inf for a non-finite pose, table or
clearance or a degenerate quaternion), the table's summed normal force on the object (contact_sensing.
object_table_force_n, +inf if not finite) and its contact flag, and the airborne flags at the post-lift and prelift
clearances with neither the object nor the hand on the table. The module keeps Warp's default options, those of
hull_support.py, so the support value is the bits object_minimum (and so object_clearance_now between ticks)
gives; the rest is one float32 sum, one difference and comparisons with the configured numbers rounded to float32 as
PyTorch converts them: the five buffers are bit-identical to the torch steps
(tests/functional_grasping/core/test_object_clearance_tick.py; the degenerate-quaternion test at norm 1e-12 may
round its norm differently from torch's).

One launch per sampled tick in place of about 32 torch launches and copies; the buffers are written in place.
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import f32
from manipulation.tasks.functional_grasping.core.scene.hull_support import object_minimum_t

wp.init()


@wp.kernel(enable_backward=False)
def object_clearance_tick_kernel(
    pose: wp.array2d(dtype=wp.float32), origins: wp.array2d(dtype=wp.float32), table_height: float,
    objects: wp.array(dtype=wp.int64), points: wp.array3d(dtype=wp.float32), sizes: wp.array(dtype=wp.int32),
    cached_q: wp.array2d(dtype=wp.float32), cached_min: wp.array(dtype=wp.float32), use_cache: int,
    table_force: wp.array(dtype=wp.float32), hand_on_table: wp.array(dtype=wp.bool), contact_force: float,
    post_lift_clearance: float, prelift_clearance: float,
    clearance_out: wp.array(dtype=wp.float32), force_out: wp.array(dtype=wp.float32),
    contacting_out: wp.array(dtype=wp.bool), airborne_out: wp.array(dtype=wp.bool),
    prelift_out: wp.array(dtype=wp.bool),
):
    n = wp.tid()
    x, y, z, w = pose[n, 3], pose[n, 4], pose[n, 5], pose[n, 6]
    # The catalog's support value (hull_support._object_minimum: the cached value at an unchanged orientation).
    lowest = float(0.0)
    hit = int(0)
    if use_cache != 0:
        if x == cached_q[n, 0] and y == cached_q[n, 1] and z == cached_q[n, 2] and w == cached_q[n, 3]:
            lowest = cached_min[n]
            hit = 1
        else:
            cached_q[n, 0] = x
            cached_q[n, 1] = y
            cached_q[n, 2] = z
            cached_q[n, 3] = w
    if hit == 0:
        lowest = object_minimum_t(x, y, z, w, int(objects[n]), points, sizes)
        if use_cache != 0:
            cached_min[n] = lowest
    table_z = origins[n, 2] + table_height
    clearance = pose[n, 2] + lowest - table_z
    finite = wp.isfinite(table_z) and wp.isfinite(clearance)
    for k in range(7):
        if not wp.isfinite(pose[n, k]):
            finite = False
    # torch.linalg.vector_norm's lanes (warp_math.torch_norm4_t); only a degenerate quaternion meets the bound.
    if not (wp.sqrt((x * x + z * z) + (y * y + w * w)) > 1.0e-12):
        finite = False
    if not finite:
        clearance = -wp.inf
    force = table_force[n]
    contacting = force > contact_force
    clear = (not contacting) and (not hand_on_table[n])
    clearance_out[n] = clearance
    force_out[n] = force
    contacting_out[n] = contacting
    airborne_out[n] = clear and clearance >= post_lift_clearance
    prelift_out[n] = clear and clearance >= prelift_clearance


class ObjectClearanceTick:
    """The fused clearance sample of a tracker with a dataset-object catalog on CUDA (module docstring); ``applies``
    names the layouts it reads (a box object or another device takes the torch steps)."""

    def __init__(self, tracker) -> None:
        cfg = tracker.cfg
        self.tracker = tracker
        self._constants = (f32(cfg.object_table_contact_force_n), f32(cfg.post_lift_clearance_m),
                           f32(cfg.prelift_clearance_m))
        self._table_height = f32(cfg.table_surface_height_m)
        self._launch = None

    def applies(self) -> bool:
        t = self.tracker
        catalog = t._object_catalog
        pose = t._asset.data.root_link_pose_w.torch
        return (catalog is not None and pose.is_cuda and pose.dtype == torch.float32
                and catalog.hull_points_m.dtype == torch.float32 and catalog.hull_points_m.device == pose.device
                and t.object_clearance_m.dtype == torch.float32 and t.object_clearance_m.device == pose.device)

    def __call__(self) -> None:
        t = self.tracker
        catalog = t._object_catalog
        pose = t._asset.data.root_link_pose_w.torch
        if self._launch is None:
            self._launch = CachedLaunch(object_clearance_tick_kernel, pose.device)
        cache = catalog._fixed_orientation_cache
        cached_q, cached_min, use_cache = (pose, t.object_clearance_m, 0) if cache is None else (*cache, 1)
        self._launch(pose.shape[0], (
            pose, t._env.scene.env_origins, self._table_height, catalog.env_object_index, catalog.hull_points_m,
            catalog._hull_sizes_device, cached_q, cached_min, use_cache, t.contact_sensing.object_table_force_n,
            t.safety.current_table_contacting, *self._constants, t.object_clearance_m, t.object_table_contact_force_n,
            t.object_table_contacting, t.airborne_ready, t.prelift_airborne_ready))


__all__ = ["ObjectClearanceTick", "object_clearance_tick_kernel"]
