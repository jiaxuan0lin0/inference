"""Uncompressed .npz files read in place: a training start maps every member read-only and copies only the rows it
uses (np.load reads a member whole; a compressed member must be inflated whole).

The writer streams each member into the archive (ZIP_STORED, ZIP64 where needed, sorted names, fixed dates): the same
arrays give the same bytes.
"""
from __future__ import annotations

import struct
import zipfile
from pathlib import Path
from typing import Mapping

import numpy as np

_LOCAL_HEADER = struct.Struct("<4s5H3L2H")
_LOCAL_SIGNATURE = b"PK\x03\x04"
# Members below this size are read, larger ones mapped.
_MAP_BYTES = 1 << 20


def write_stored_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    """``arrays`` as an uncompressed .npz at ``path`` (C order, no pickles), written in sorted name order."""
    path = Path(path)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in sorted(arrays):
            value = np.asarray(arrays[name])
            if value.dtype.hasobject:
                raise ValueError(f"Member {name} holds Python objects")
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            with archive.open(info, "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value, order="C"), allow_pickle=False)


def map_stored_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Every member of the uncompressed .npz ``path`` by name (without ``.npy``): the large ones read-only memory maps
    (a slice reads only its pages), the small ones read. Refused for a compressed or non-array member."""
    path = Path(path)
    members = {}
    with zipfile.ZipFile(path) as archive, path.open("rb") as handle:
        for info in archive.infolist():
            if info.compress_type != zipfile.ZIP_STORED or not info.filename.endswith(".npy"):
                raise ValueError(f"{path}: member {info.filename} is not an uncompressed .npy")
            handle.seek(info.header_offset)
            fields = _LOCAL_HEADER.unpack(handle.read(_LOCAL_HEADER.size))
            if fields[0] != _LOCAL_SIGNATURE:
                raise ValueError(f"{path}: member {info.filename} has no local header")
            start = info.header_offset + _LOCAL_HEADER.size + fields[-2] + fields[-1]
            handle.seek(start)
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                raise ValueError(f"{path}: member {info.filename} has .npy version {version}")
            if dtype.hasobject:
                raise ValueError(f"{path}: member {info.filename} holds Python objects")
            offset = handle.tell()
            count = int(np.prod(shape, dtype=np.int64))
            size = count * dtype.itemsize
            if offset - start + size != info.file_size:
                raise ValueError(f"{path}: member {info.filename} is not its array's length")
            order = "F" if fortran else "C"
            if size < _MAP_BYTES:
                value = np.frombuffer(handle.read(size), dtype=dtype, count=count).reshape(shape, order=order)
            else:
                value = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order=order)
            members[info.filename.removesuffix(".npy")] = value
    return members


def stored_arrays_equal(path: str | Path, arrays: Mapping[str, np.ndarray]) -> bool:
    """Whether the uncompressed .npz ``path`` holds exactly ``arrays``: the same member names and, per member, the same
    dtype, shape and bytes."""
    members = map_stored_npz(path)
    if set(members) != set(arrays):
        return False
    for name, value in arrays.items():
        value, stored = np.asarray(value), members[name]
        if stored.dtype != value.dtype or stored.shape != value.shape:
            return False
        if np.asarray(stored, order="C").tobytes() != np.asarray(value, order="C").tobytes():
            return False
    return True


__all__ = ["map_stored_npz", "stored_arrays_equal", "write_stored_npz"]
