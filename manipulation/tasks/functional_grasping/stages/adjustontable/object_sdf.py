"""The objects' signed distance for the finger chains' bead depth charge (hand_rope.py: C_f = sum_k (|x_k - x_ref,k| +
depth_k); the user 11-26, the rope counterpart of the D1 way tables' fill, commit 86474710d).

Every chain bead k (a PP / MP / DP node ball, hand_nodes.py) is charged its intrusion depth

    depth_k = max(0, r_k - sd(x_k))        r_k the node radius (hand_nodes_usd.json), x_k its centre in the object frame

with sd the object's signed distance - the one the D1 tables were built from (logs/analysis/way_resolution_20261125,
wr_dfill.py: wayfield2.mesh_sdf, Warp closest point + ray-parity sign on the learned-potential pack's object mesh), here
its 1.5 mm grid (the pack's out/sdf/obj<o>_15.npz, var_lib.ObjSDF: mesh_sdf at the cell centres lo + i 1.5 mm over the
mesh box + 7 cm) read trilinearly at x_k. Only the cells that can charge a bead are kept: per object the box of the
cells with sd < ``clearance_m`` (at least every node radius), grown by one cell - every cell outside it has
sd >= clearance_m, so a trilinear read outside the box would give sd >= r_k and depth 0, which is what the lookup returns
there; inside the box the values are the pack grid's, unchanged.

The data file (format object_sdf/v1, scripts/functional_grasping/adjustontable/build_object_sdf.py; the task state's
hand_rope_sdf_path, its sha256 in the stage contract): ``spacing`` 1.5 mm, ``clearance_m``, per object (the pack's object
ids ``object_slot``, the rope field lookup's) the cropped box's ``origin`` (its first cell's centre), ``shape`` (cells
per axis) and ``offset`` into ``data`` (float32, C order), and the source grids' sha256. A rank loads only the objects of
its rows (hand_rope.HandRopeField.object_slot), read in place through a memory map.
"""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
import warp as wp

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

OBJECT_SDF_FORMAT = "object_sdf/v1"
# The SDF file: a prop-mass target set binds its own (core/env_cfg._configure_set_inputs); no default for other sets.
OBJECT_SDF_PATH = ""
OBJECT_SDF_KEYS = ("format", "spacing", "clearance_m", "object_slot", "origin", "shape", "offset", "source",
                   "source_sha256")
BEAD_DEPTH_RULE = {
    "depth": ("depth_k=max(0,r_k-sd(x_k)), r_k_the_node_radius_of_hand_nodes_usd_json, x_k_the_node_centre_in_the_object_"
              "frame, sd_the_d1_tables_signed_distance_wayfield2_mesh_sdf_on_the_pack_mesh_its_1p5mm_grid_read_"
              "trilinearly_in_the_node_kernel, cropped_to_the_cells_below_the_clearance_grown_one_cell_0_outside"),
    "charge": ("C_f=sum_over_the_chains_valid_points_of_(|x_k-x_ref_k|+depth_k)_per_bead_the_roots_and_fingertips_"
               "with_their_own_radii, S_f_charge_free, D_f=a_f*(C_f+kappa*E_f), Xc=max_f(D_f-a_f*S_f)_includes_the_"
               "charge"),
}


def stored_array(path, name: str) -> np.memmap:
    """A read-only memory map of the array ``name`` of the npz file ``path``, stored uncompressed (np.savez): nothing
    is read until it is indexed."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(f"{name}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"The file {path} stores {name} compressed; it is read in place (np.savez).")
    with open(path, "rb") as handle:
        handle.seek(info.header_offset)
        local = handle.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"The file {path} has no local header for {name}.")
        name_length, extra_length = struct.unpack("<HH", local[26:30])
        handle.seek(info.header_offset + 30 + name_length + extra_length)
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"The file {path} stores {name} in npy format {version}.")
        offset = handle.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


@wp.func
def bead_depth(o: int, x: wp.vec3, radius: float, origin: wp.array(dtype=wp.vec3), shape: wp.array2d(dtype=int),
               offset: wp.array(dtype=wp.int64), spacing: float, data: wp.array(dtype=float)):
    """max(0, radius - sd(x)) of object row ``o``: the trilinear read of its cropped grid where x lies in its box
    (cell centres origin + i spacing), 0 outside the box or at a non-finite x."""
    g = (x - origin[o]) / spacing
    nx = shape[o, 0]
    ny = shape[o, 1]
    nz = shape[o, 2]
    depth = float(0.0)
    if (g[0] >= 0.0 and g[0] <= float(nx - 1) and g[1] >= 0.0 and g[1] <= float(ny - 1) and g[2] >= 0.0
            and g[2] <= float(nz - 1)):
        ix = wp.min(int(wp.floor(g[0])), nx - 2)
        iy = wp.min(int(wp.floor(g[1])), ny - 2)
        iz = wp.min(int(wp.floor(g[2])), nz - 2)
        tx = g[0] - float(ix)
        ty = g[1] - float(iy)
        tz = g[2] - float(iz)
        base = offset[o] + wp.int64((ix * ny + iy) * nz + iz)
        sy = wp.int64(nz)
        sx = wp.int64(ny * nz)
        c00 = data[base] * (1.0 - tz) + data[base + wp.int64(1)] * tz
        c01 = data[base + sy] * (1.0 - tz) + data[base + sy + wp.int64(1)] * tz
        c10 = data[base + sx] * (1.0 - tz) + data[base + sx + wp.int64(1)] * tz
        c11 = data[base + sx + sy] * (1.0 - tz) + data[base + sx + sy + wp.int64(1)] * tz
        c0 = c00 * (1.0 - ty) + c01 * ty
        c1 = c10 * (1.0 - ty) + c11 * ty
        sd = c0 * (1.0 - tx) + c1 * tx
        depth = wp.max(0.0, radius - sd)
    return depth


class ObjectSDF:
    """The cropped signed-distance grids of the objects ``object_slot`` (the pack's object ids, in the caller's local
    object-row order) on the device: ``origin`` (O, 3), ``shape`` (O, 3) int32, ``offset`` (O,) int64 into ``data``
    (float32), one ``spacing`` [m]; ``clearance_m`` the crop's clearance. Refused unless the file holds every object."""

    def __init__(self, path, object_slot, device):
        self.path = str(path)
        self.device = torch.device(device)
        with np.load(path, allow_pickle=False) as payload:
            missing = [key for key in OBJECT_SDF_KEYS if key not in payload.files]
            if missing:
                raise ValueError(f"The object SDF file {path} lacks {missing}.")
            meta = {key: payload[key] for key in OBJECT_SDF_KEYS}
        if str(meta["format"]) != OBJECT_SDF_FORMAT:
            raise ValueError(f"{path} is a {meta['format']} file, not {OBJECT_SDF_FORMAT}.")
        self.spacing, self.clearance_m = float(meta["spacing"]), float(meta["clearance_m"])
        stored = np.asarray(meta["object_slot"], dtype=np.int64)
        wanted = np.asarray(object_slot, dtype=np.int64).reshape(-1)
        rows = {int(slot): row for row, slot in enumerate(stored.tolist())}
        absent = [int(slot) for slot in wanted.tolist() if int(slot) not in rows]
        if absent:
            raise ValueError(f"The object SDF file {path} has no grid for the objects {absent[:8]} "
                             f"({len(absent)} objects).")
        pick = [rows[int(slot)] for slot in wanted.tolist()]
        shapes = np.asarray(meta["shape"], dtype=np.int64)[pick].reshape(-1, 3)
        if (shapes < 2).any():
            raise ValueError("Every object SDF grid needs at least two cells per axis.")
        data = stored_array(path, "data")
        starts = np.asarray(meta["offset"], dtype=np.int64)[pick]
        sizes = shapes.prod(1)
        if ((starts < 0) | (starts + sizes > len(data))).any():
            raise ValueError(f"An object SDF grid of {path} lies outside its data.")
        pieces = [np.asarray(data[start:start + size], dtype=np.float32) for start, size in zip(starts, sizes)]
        del data
        self.object_slot = wanted
        self.origin = torch.as_tensor(np.asarray(meta["origin"], dtype=np.float32)[pick].reshape(-1, 3),
                                      device=self.device).contiguous()
        self.shape = torch.as_tensor(shapes.astype(np.int32), device=self.device).contiguous()
        self.offset = torch.as_tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64),
                                      device=self.device).contiguous()
        self.data = torch.as_tensor(np.concatenate(pieces) if pieces else np.zeros(0, np.float32),
                                    device=self.device).contiguous()
        if not (bool(torch.isfinite(self.origin).all()) and bool(torch.isfinite(self.data).all())
                and np.isfinite(self.spacing) and self.spacing > 0):
            raise ValueError(f"The object SDF file {path} needs finite grids and a positive spacing.")

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.origin, self.shape, self.offset, self.data))


def build_object_sdf(source_dir, out, clearance_m: float, spacing: float = 0.0015) -> dict:
    """The object_sdf/v1 file ``out`` from the pack's 1.5 mm grids ``source_dir``/obj<o>_15.npz (every object there):
    per object the box of the cells with sd < ``clearance_m`` grown by one cell, the values unchanged. Returns a
    summary (objects, cells of the full and the cropped grids)."""
    import hashlib

    paths = sorted(Path(source_dir).glob("obj*_15.npz"), key=lambda p: int(p.name[3:-7]))
    if not paths:
        raise ValueError(f"No obj<o>_15.npz grids in {source_dir}.")
    slots, origins, shapes, offsets, digests, pieces = [], [], [], [], [], []
    at, full = 0, 0
    for path in paths:
        with np.load(path, allow_pickle=False) as grid:
            sd, lo = np.asarray(grid["sd"], dtype=np.float32), np.asarray(grid["lo"], dtype=np.float64)
        low = np.argwhere(sd < clearance_m)
        if not len(low):
            raise ValueError(f"{path}: no cell below the clearance {clearance_m}.")
        first = np.maximum(low.min(0) - 1, 0)
        stop = np.minimum(low.max(0) + 2, sd.shape)
        crop = np.ascontiguousarray(sd[first[0]:stop[0], first[1]:stop[1], first[2]:stop[2]])
        slots.append(int(path.name[3:-7]))
        origins.append(lo + first * spacing)
        shapes.append(crop.shape)
        offsets.append(at)
        digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
        pieces.append(crop.ravel())
        at += crop.size
        full += sd.size
    np.savez(out, format=np.array(OBJECT_SDF_FORMAT), spacing=np.float64(spacing), clearance_m=np.float64(clearance_m),
             object_slot=np.asarray(slots, np.int64), origin=np.asarray(origins, np.float64),
             shape=np.asarray(shapes, np.int64), offset=np.asarray(offsets, np.int64), data=np.concatenate(pieces),
             source=np.array(str(Path(source_dir).resolve())), source_sha256=np.asarray(digests))
    return {"objects": len(slots), "full_cells": full, "cells": at}


__all__ = ["BEAD_DEPTH_RULE", "OBJECT_SDF_FORMAT", "OBJECT_SDF_KEYS", "OBJECT_SDF_PATH", "ObjectSDF", "bead_depth",
           "build_object_sdf"]
