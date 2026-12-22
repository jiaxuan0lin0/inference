"""The policy's native core: one control step of the trained policy in C++ (geometry.cpp the observations and commands,
network.cpp the actor network, api.cpp the C interface) and an object's surface samples (surface.cpp), the tracker's depth-image checks (depth_view.cpp), and the camera's frames (camera.cpp).

:func:`load_library` compiles the sources with the machine's C++ compiler (``CXX``, default ``c++``) on first use, for
its own processor, into ``_build/`` under a key of the sources, the flags and the processor's features; ``python -m
inference.core`` does it ahead of time.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMMON = ("-std=c++17", "-O3", "-march=native", "-fPIC", "-Wall")
# The geometry keeps the float32 arithmetic as written; the network's sums may be reordered to vectorize.
SOURCES = {"geometry.cpp": ("-ffp-contract=off", "-fno-math-errno"), "network.cpp": ("-ffast-math",), "api.cpp": (),
           "surface.cpp": ("-ffp-contract=off", "-fno-math-errno"),
           "depth_view.cpp": ("-ffp-contract=off", "-fno-math-errno"),
           "camera.cpp": ("-ffast-math", "-fno-finite-math-only", "-pthread")}
READING, COMMAND = 65, 51
_floats, _doubles = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)


def _processor() -> str:
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    return "\n".join(next((line for line in lines if line.startswith(key)), "") for key in ("model name", "flags", "Features"))


def build() -> Path:
    """The compiled library's path (compiled now if this machine has none for these sources)."""
    compiler = os.environ.get("CXX", "c++")
    text = "".join((HERE / name).read_text() for name in ("core.h", *SOURCES))
    key = hashlib.sha256(repr((text, COMMON, SOURCES, compiler, _processor())).encode()).hexdigest()[:16]
    target = HERE / "_build" / f"policy_core_{key}.so"
    if target.is_file():
        return target
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        objects = [str(Path(folder) / f"{name}.o") for name in SOURCES]
        jobs = [subprocess.Popen([compiler, *COMMON, *flags, "-c", str(HERE / name), "-o", output])
                for (name, flags), output in zip(SOURCES.items(), objects)]
        if any([job.wait() for job in jobs]):
            raise RuntimeError("The policy core did not compile (the compiler's messages are above).")
        library = Path(folder) / "core.so"
        subprocess.run([compiler, "-shared", "-pthread", "-o", str(library), *objects], check=True)
        os.replace(library, target)
    return target


@functools.cache
def load_library() -> ctypes.CDLL:
    """The compiled library, its functions declared."""
    library = ctypes.CDLL(str(build()))
    handle, name = ctypes.c_void_p, ctypes.c_char_p
    for function, result, arguments in (
            ("fg_create", handle, ()), ("fg_destroy", None, (handle,)), ("fg_message", name, (handle,)),
            ("fg_set", ctypes.c_int, (handle, name, _floats, ctypes.c_long)),
            ("fg_add_layer", ctypes.c_int, (handle, name, _floats, _floats, ctypes.c_int, ctypes.c_int)),
            ("fg_finalize", ctypes.c_int, (handle,)), ("fg_reset", None, (handle, _floats, _floats, _floats)),
            ("fg_step", None, (handle, _floats, _floats)),
            ("fg_view", _floats, (handle, name, ctypes.POINTER(ctypes.c_long))),
            ("fg_farthest", None, (_floats, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.POINTER(ctypes.c_long))),
            ("fg_surface_normals", None, (_floats, ctypes.c_long, _floats, ctypes.POINTER(ctypes.c_int), ctypes.c_long, _floats)),
            ("fg_nearest_depth", None, (_doubles, ctypes.c_long, _doubles, ctypes.c_int, ctypes.c_int, ctypes.c_int, _doubles)),
            ("fg_rectifier_create", handle, (ctypes.POINTER(ctypes.c_int), _floats, _floats, _floats, ctypes.c_int)),
            ("fg_rectifier_destroy", None, (handle,)),
            ("fg_rectify", None, (handle, handle, handle, handle, handle)),
            ("fg_without_robot", None, (_floats, ctypes.c_int, ctypes.c_int, _doubles, ctypes.c_int, ctypes.c_float,
                                       ctypes.c_float, _floats))):
        entry = getattr(library, function)
        entry.restype, entry.argtypes = result, arguments
    return library


def _array(value) -> np.ndarray:
    return np.ascontiguousarray(value, dtype=np.float32)


class PolicyCore:
    """One lane of the policy: ``arrays`` the named constants and weights, ``layers`` the (network, weight, bias) rows of
    the ``lstm`` (gates x [inputs, hidden]), the ``mlp`` and the ``split`` head in order."""

    def __init__(self, arrays: dict, layers) -> None:
        self._library = load_library()
        self._handle = self._library.fg_create()
        for name, value in arrays.items():
            self.set(name, value)
        for net, weight, bias in layers:
            weight, bias = _array(weight), _array(bias)
            if weight.shape != (len(bias), weight.shape[1]):
                raise ValueError(f"{net}: weight {weight.shape} and bias {bias.shape} do not match.")
            self._check(self._library.fg_add_layer(self._handle, net.encode(), _pointer(weight), _pointer(bias), *weight.shape))
        self._check(self._library.fg_finalize(self._handle))
        self._command = np.zeros(COMMAND, dtype=np.float32)

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._library.fg_destroy(self._handle)

    def _check(self, status: int) -> None:
        if status:
            raise ValueError(f"Policy core: {self._library.fg_message(self._handle).decode()}.")

    def set(self, name: str, value) -> None:
        value = _array(value).reshape(-1)
        if not np.isfinite(value).all():
            raise ValueError(f"Policy core: {name} has a value that is not finite.")
        self._check(self._library.fg_set(self._handle, name.encode(), _pointer(value), value.size))

    def reset(self, goal, arm_q, hand_q) -> None:
        goal, arm_q, hand_q = _array(goal), _array(arm_q), _array(hand_q)
        if (goal.shape, arm_q.shape, hand_q.shape) != ((30,), (7,), (22,)):
            raise ValueError("Policy core: a reset takes a goal (30), the arm (7) and the hand joints (22).")
        self._library.fg_reset(self._handle, _pointer(goal), _pointer(arm_q), _pointer(hand_q))

    def step(self, reading) -> np.ndarray:
        """One control step; the interpreter lock is released while it computes."""
        reading = _array(reading)
        if reading.shape != (READING,) or not np.isfinite(reading).all():
            raise ValueError("Policy core: a reading has 65 finite values.")
        self._library.fg_step(self._handle, _pointer(reading), _pointer(self._command))
        return self._command.copy()

    def view(self, name: str) -> np.ndarray:
        """The live array ``name`` of the state or the last step (api.cpp fg_view), writable."""
        count = ctypes.c_long()
        pointer = self._library.fg_view(self._handle, name.encode(), ctypes.byref(count))
        if not pointer:
            raise KeyError(name)
        return np.ctypeslib.as_array(pointer, shape=(count.value,))


def _pointer(value: np.ndarray):
    return value.ctypes.data_as(_floats)


def farthest_points(points, count: int, start: int) -> np.ndarray:
    """The indices of ``count`` of the ``points`` (N, 3) in farthest-point order from the index ``start``."""
    points = _array(points)
    if points.ndim != 2 or points.shape[1] != 3 or not 0 < count <= len(points) or not 0 <= start < len(points):
        raise ValueError("Farthest points need (N, 3) points, a count within them and a start among them.")
    order = np.empty(count, dtype=np.int64)
    load_library().fg_farthest(_pointer(points), len(points), count, start, order.ctypes.data_as(ctypes.POINTER(ctypes.c_long)))
    return order


def surface_normals(points, vertices, faces) -> np.ndarray:
    """Per point (N, 3) the unit normal of the mesh's nearest triangle."""
    points, vertices, faces = _array(points), _array(vertices), np.ascontiguousarray(faces, dtype=np.int32)
    if not len(faces) or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("The mesh's faces do not index its vertices.")
    normals = np.empty_like(points)
    load_library().fg_surface_normals(_pointer(points), len(points), _pointer(vertices),
                                      faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(faces), _pointer(normals))
    return normals


class Rectifier:
    """An RGB-D camera's frames as one pinhole camera: the color image undistorted, the depth drawn into it as depth [m]
    along the color camera's axis (0: none).

    Args:
        depth_size: The raw depth image's (width, height).
        size: The color image's (width, height).
        depth_K: The depth camera's (fx, fy, cx, cy), without distortion.
        rotation: (3, 3) of the depth camera's frame in the color camera's.
        translation: The same [m].
        K: The color camera's (3, 3) matrix, kept for the undistorted image.
        maps: Each undistorted pixel's column and row in the raw color image (``cv2.initUndistortRectifyMap``).
        depth_unit: One raw depth step [m].
        threads: The threads that share a frame (default: up to 4 of the process's own processors).
    """

    def __init__(self, *, depth_size, size, depth_K, rotation, translation, K, maps, depth_unit: float,
                 threads: int | None = None) -> None:
        threads = min(4, len(os.sched_getaffinity(0))) if threads is None else threads
        self.shapes = (*depth_size[::-1],), (*size[::-1], 3)
        geometry = _array(np.concatenate((depth_K, np.ravel(rotation), translation,
                                          (K[0, 0], K[1, 1], K[0, 2], K[1, 2], depth_unit))))
        columns, rows = (_array(values) for values in maps)
        if geometry.size != 21 or columns.shape != self.shapes[1][:2] or rows.shape != self.shapes[1][:2]:
            raise ValueError("The camera's description is incomplete.")
        self._library = load_library()
        self._handle = self._library.fg_rectifier_create((ctypes.c_int * 4)(*depth_size, *size), _pointer(geometry),
                                                         _pointer(columns), _pointer(rows), threads)

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._library.fg_rectifier_destroy(self._handle)

    def __call__(self, color: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        color, depth = np.ascontiguousarray(color), np.ascontiguousarray(depth)
        if (depth.shape, color.shape, depth.dtype, color.dtype) != (*self.shapes, np.uint16, np.uint8):
            raise ValueError(f"Expected {self.shapes} uint16 depth and uint8 color, got {depth.shape} and {color.shape}.")
        rectified, aligned = np.empty_like(color), np.empty(self.shapes[1][:2], dtype=np.float32)
        self._library.fg_rectify(self._handle, *(image.ctypes.data for image in (color, depth, rectified, aligned)))
        return rectified, aligned


def nearest_depth(points, K, stride: int, shape: tuple[int, int]) -> np.ndarray:
    """The nearest depth of camera-frame ``points`` (N, 3) in each cell of a ``shape`` grid of ``stride`` pixels (inf:
    none)."""
    points, K, nearest = np.ascontiguousarray(points, np.float64), np.ascontiguousarray(K, np.float64), np.empty(shape)
    load_library().fg_nearest_depth(points.ctypes.data_as(_doubles), len(points), K.ctypes.data_as(_doubles), stride,
                                    *shape, nearest.ctypes.data_as(_doubles))
    return nearest


def without_robot(depth, robot, stride: int, band: tuple[float, float]) -> np.ndarray:
    """``depth`` with the pixels whose distance behind the ``robot`` grid's depth lies in ``band`` set to zero."""
    depth, robot = _array(depth), np.ascontiguousarray(robot, np.float64)
    if robot.shape != tuple(-(-size // stride) for size in depth.shape):
        raise ValueError("The robot's grid does not match the depth image.")
    result = np.empty_like(depth)
    load_library().fg_without_robot(_pointer(depth), *depth.shape, robot.ctypes.data_as(_doubles), stride, *band,
                                    _pointer(result))
    return result


__all__ = ["PolicyCore", "Rectifier", "build", "farthest_points", "load_library", "nearest_depth", "surface_normals",
           "without_robot"]
