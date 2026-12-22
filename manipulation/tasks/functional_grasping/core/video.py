"""Kit-less videos: the Newton GL visualizer, headless on EGL, framing one environment (the user's choice, 2026-12-18).

The environment configuration declares one visualizer template (:func:`video_visualizer_cfg`: no backend, so it stays
off unless ``--viz newton`` or a ``--video`` recording selects it; Isaac Lab's launch then adds it as a headless Newton
GL visualizer). Its first camera is a :class:`TrackingCameraCfg`, the recorded view (source :data:`VIDEO_SOURCE`).
Before the environment is built (after the ``--num_envs`` override) :func:`frame_video_env` points that camera at one
environment and draws only that one, and :func:`use_egl_device` opens the EGL display on this process's simulation GPU:
NVIDIA's EGL lists every GPU of the node whatever CUDA_VISIBLE_DEVICES says, and pyglet's default device 0 is in general
another rank's (or another job's) GPU.
"""

from __future__ import annotations

import ctypes
import os
import sys

from isaaclab.visualizers import VisualizerCfg
from isaaclab.visualizers.visualizer_cfg import TrackingCameraCfg, WindowCfg

# The recorded view: the visualizer's first tracking camera (VideoRecorderCfg's "viz:<type>:tracking").
VIDEO_SOURCE = "viz:newton:tracking"
VIDEO_SIZE = (1280, 720)
# The environment-fixed camera [m], offsets from the environment origin (the FR3 at the box table).
VIDEO_EYE = (2.0, -2.0, 1.5)
VIDEO_LOOKAT = (0.35, 0.0, 0.35)

_EGL_CUDA_DEVICE_NV = 0x323A
_EGL_DRM_DEVICE_FILE_EXT = 0x3233


def video_visualizer_cfg(camera: TrackingCameraCfg | None = None) -> VisualizerCfg:
    """The task's visualizer template: no backend (off unless selected), one window size, ``camera`` (default: the
    environment-fixed view) as its first tracking camera, one environment drawn (:func:`frame_video_env` picks it)."""
    return VisualizerCfg(
        window=WindowCfg(size=VIDEO_SIZE),
        cameras=[camera if camera is not None else TrackingCameraCfg(eye=VIDEO_EYE, lookat=VIDEO_LOOKAT)],
        visible_env_indices=[0], max_visible_envs=1, randomly_sample_visible_envs=False, enable_live_plots=False)


def resolve_video_env_index(num_envs: int, env_spacing: float, requested_index: int) -> int:
    """``requested_index``, or for -1 the environment nearest the world origin in Isaac Lab's grid layout."""
    if requested_index == -1:
        from isaaclab.cloner.clone_plan import grid_transforms

        positions, _ = grid_transforms(num_envs, env_spacing)
        return int((positions[:, :2] ** 2).sum(-1).argmin())
    if not 0 <= requested_index < num_envs:
        raise ValueError(f"Video env_index {requested_index} is outside [0, {num_envs}).")
    return requested_index


def frame_video_env(env_cfg, requested_index: int = -1) -> int:
    """Point every Newton visualizer of ``env_cfg`` at one environment, in place: its tracking cameras frame it, and it
    is the only one drawn. Call after the ``--num_envs`` override, before the environment is built.

    Returns:
        The framed environment index.
    """
    env_index = resolve_video_env_index(int(env_cfg.scene.num_envs), float(env_cfg.scene.env_spacing), requested_index)
    for viewer in env_cfg.sim.visualizer_cfgs:
        backend = viewer.backend
        if isinstance(backend, list) or backend.visualizer_type != "newton":
            continue
        viewer.visible_env_indices, viewer.max_visible_envs = [env_index], 1
        viewer.randomly_sample_visible_envs = False
        for camera in viewer.cameras or ():
            if isinstance(camera, TrackingCameraCfg):
                camera.env_index = env_index
    return env_index


def follow_env(visualizer, env_index: int) -> None:
    """Move a built Newton visualizer to environment ``env_index``: its tracking cameras frame it (their heading
    filters restart) and it is the only one drawn. Isaac Lab 3.1 has no public call for this; its HUD's environment
    picker uses the same members."""
    for follower in visualizer._followers.values():
        follower.set_env(env_index)
    visualizer._cfg_visible_env_ids = [env_index]
    visualizer._apply_visible_worlds()


def egl_devices() -> list[dict]:
    """The node's EGL devices: index, CUDA ordinal in this process (EGL_NV_device_cuda; None for a GPU this process
    does not see) and DRM device file."""
    lib = ctypes.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = ctypes.c_void_p
    lib.eglGetProcAddress.argtypes = [ctypes.c_char_p]

    def proc(name, restype, argtypes):
        address = lib.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(f"libEGL has no {name}: the NVIDIA EGL device extensions are required.")
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)

    query_devices = proc("eglQueryDevicesEXT", ctypes.c_uint,
                         [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)])
    query_attrib = proc("eglQueryDeviceAttribEXT", ctypes.c_uint,
                        [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)])
    query_string = proc("eglQueryDeviceStringEXT", ctypes.c_char_p, [ctypes.c_void_p, ctypes.c_int])
    count = ctypes.c_int(0)
    query_devices(0, None, ctypes.byref(count))
    handles = (ctypes.c_void_p * count.value)()
    query_devices(count.value, handles, ctypes.byref(count))
    devices = []
    for index in range(count.value):
        cuda = ctypes.c_ssize_t(-1)
        found = query_attrib(handles[index], _EGL_CUDA_DEVICE_NV, ctypes.byref(cuda))
        drm = query_string(handles[index], _EGL_DRM_DEVICE_FILE_EXT)
        devices.append({"egl": index, "cuda": int(cuda.value) if found else None,
                        "drm": drm.decode() if drm else None})
    return devices


def use_egl_device(device: str) -> int | None:
    """Open pyglet's headless EGL display on the GPU of ``device`` (``cuda:N`` in this process's CUDA numbering, so
    right under CUDA_VISIBLE_DEVICES and on every rank). Call before the visualizer is created. Nothing to do with a
    display (an X server: the GL context follows it) or a CPU device.

    Returns:
        The EGL device index, or None when no headless display is used.
    """
    if sys.platform in ("win32", "darwin") or os.environ.get("DISPLAY") or not device.startswith("cuda"):
        return None
    ordinal = int(device.split(":")[1]) if ":" in device else 0
    devices = egl_devices()
    match = [entry["egl"] for entry in devices if entry["cuda"] == ordinal]
    if len(match) != 1:
        raise RuntimeError(f"No single EGL device renders on {device} (EGL devices: {devices}).")
    import pyglet

    pyglet.options["headless"] = True
    pyglet.options["headless_device"] = match[0]
    return match[0]


__all__ = ["VIDEO_SOURCE", "egl_devices", "follow_env", "frame_video_env", "resolve_video_env_index", "use_egl_device",
           "video_visualizer_cfg"]
