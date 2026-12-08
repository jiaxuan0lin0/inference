"""Per-episode observers of the loop: per-tick traces for a chosen subset, MuJoCo EGL videos (an overview view and a
target close-up), and the blind-review export.

- ``TraceHook``: every tick the engine's ``trace_fields(state)`` (A's engine defines them; arrays per field), every
  control step the method's command and the observation summary; one compressed ``<episode>.trace.npz``.
- ``VideoHook``: renders the engine's ``mj_model`` / ``mj_data`` offscreen (``MUJOCO_GL=egl``) at ``fps`` - the
  ``overview`` camera of the scene (or a fixed free camera over the table) and a free camera tracking
  ``engine.object_body`` from ``close_distance_m``; no overlay, so the same files serve the blind review.
- ``export_blind_review``: samples result rows at known rates per (method, outcome) plus forced ids, copies their
  renders under random clip ids with method / condition / outcome stripped, writes ``review_sheet.csv`` (clip id +
  empty label columns for two independent reviewers) and the private ``review_key.csv`` (clip id -> episode, method,
  condition, outcome, sampling stratum and rate).
"""
from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from .interfaces import TICK_HZ


class TraceHook:
    def __init__(self, directory: str | Path, episode_ids: set[str] | None = None) -> None:
        self.directory = Path(directory)
        self.ids = episode_ids
        self.active = False

    def on_reset(self, spec, stack) -> None:
        self.active = self.ids is None or spec.episode_id in self.ids
        self.spec_id = spec.episode_id
        self.ticks, self.steps = defaultdict(list), defaultdict(list)
        self.fields = getattr(stack.engine, "trace_fields", None)

    def on_tick(self, tick, state, stack) -> None:
        if self.active and self.fields is not None:
            for key, value in self.fields(state).items():
                self.ticks[key].append(np.asarray(value))

    def on_step(self, step, obs, command, stack) -> None:
        if not self.active:
            return
        self.steps["step"].append(step)
        self.steps["arm_q_target"].append(np.asarray(command.arm_q_target))
        self.steps["hand_q_target"].append(np.asarray(command.hand_q_target))
        self.steps["hand_tau_ff"].append(np.asarray(command.hand_tau_ff))
        self.steps["object_pose_estimate"].append(
            np.asarray(obs.object_pose) if obs.object_pose is not None else np.full(7, np.nan))
        self.steps["lift_target_m"].append(np.nan if obs.lift_target_m is None else obs.lift_target_m)

    def on_end(self, result, stack) -> dict:
        if not self.active:
            return {}
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{self.spec_id}.trace.npz"
        arrays = {f"tick.{k}": np.stack(v) for k, v in self.ticks.items()}
        arrays.update({f"step.{k}": np.stack([np.asarray(x) for x in v]) for k, v in self.steps.items()})
        np.savez_compressed(path, **arrays)
        return {"trace_path": str(path)}


class VideoHook:
    """Overview + target close-up videos (module docstring)."""

    def __init__(self, directory: str | Path, episode_ids: set[str] | None = None, *, fps: int = 30,
                 width: int = 640, height: int = 480, close_distance_m: float = 0.35) -> None:
        self.directory = Path(directory)
        self.ids = episode_ids
        self.fps, self.width, self.height, self.close = fps, width, height, close_distance_m
        self.every = max(1, int(round(TICK_HZ / fps)))
        self.renderer = None

    def _cameras(self, engine):
        import mujoco

        model = engine.mj_model
        overview = mujoco.MjvCamera()
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overview") >= 0:
            overview.type = mujoco.mjtCamera.mjCAMERA_FIXED
            overview.fixedcamid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
        else:
            overview.type = mujoco.mjtCamera.mjCAMERA_FREE
            overview.lookat[:] = (0.0, 0.0, 0.1)
            overview.distance, overview.azimuth, overview.elevation = 1.4, 135.0, -30.0
        close = mujoco.MjvCamera()
        close.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        close.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, engine.object_body)
        close.distance, close.azimuth, close.elevation = self.close, 150.0, -25.0
        return {"overview": overview, "target": close}

    def on_reset(self, spec, stack) -> None:
        import mujoco

        self.active = self.ids is None or spec.episode_id in self.ids
        self.spec_id = spec.episode_id
        if not self.active:
            return
        engine = stack.engine
        if self.renderer is None or self._model is not engine.mj_model:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = mujoco.Renderer(engine.mj_model, self.height, self.width)
            self._model = engine.mj_model
        self.cameras = self._cameras(engine)
        self.frames = {name: [] for name in self.cameras}
        self._render(engine)

    def _render(self, engine) -> None:
        for name, camera in self.cameras.items():
            self.renderer.update_scene(engine.mj_data, camera=camera)
            self.frames[name].append(self.renderer.render().copy())

    def on_tick(self, tick, state, stack) -> None:
        if self.active and (tick + 1) % self.every == 0:
            self._render(stack.engine)

    def on_end(self, result, stack) -> dict:
        if not self.active:
            return {}
        import imageio.v2 as imageio

        self.directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, frames in self.frames.items():
            path = self.directory / f"{self.spec_id}.{name}.mp4"
            imageio.mimwrite(path, frames, fps=self.fps, macro_block_size=8)
            paths.append(str(path))
        return {"video_paths": paths}


def outcome(row: dict, primary: str = "endpoint") -> str:
    judge = row["judge"]
    success = judge["success_endpoint"] if primary == "endpoint" else judge["success_native"]
    return "success" if success else f"fail_{judge['done_reason']}"


def export_blind_review(rows: list[dict], out: str | Path, *, rates: dict | None = None, default_rate: float = 0.1,
                        forced: set[str] | None = None, seed: int = 20261129, primary: str = "endpoint") -> dict:
    """The blind-review package (module docstring). ``rates``: (method, outcome) -> sampling rate; ``forced``: episode
    ids always included (threshold cases, judge disagreements, the seven thin-wall cases), double-reviewed."""
    out = Path(out)
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rates, forced = rates or {}, forced or set()
    chosen = []
    for row in rows:
        if not row.get("video_paths"):
            continue
        stratum = (row["method"], outcome(row, primary))
        rate = rates.get(stratum, default_rate)
        reason = "forced" if row["spec_id"] in forced else ("sampled" if rng.random() < rate else None)
        if reason:
            chosen.append((row, stratum, rate, reason))
    order = rng.permutation(len(chosen))
    key_rows, sheet_rows = [], []
    for clip_index, k in enumerate(order):
        row, stratum, rate, reason = chosen[k]
        clip = f"clip_{clip_index:05d}"
        files = []
        for path in row["video_paths"]:
            view = Path(path).stem.rsplit(".", 1)[-1]
            target = clips / f"{clip}.{view}.mp4"
            shutil.copyfile(path, target)
            files.append(target.name)
        sheet_rows.append({"clip_id": clip, "files": ";".join(files), "reviewer": "", "functional_grasp_held": "",
                           "wrong_side_finger": "", "through_hole": "", "object_damaged_or_penetrated": "",
                           "uncertain": "", "notes": ""})
        key_rows.append({"clip_id": clip, "episode_id": row["spec_id"], "method": row["method"],
                         "condition": str(row["condition"]), "outcome": stratum[1], "sampling": reason,
                         "rate": rate, "double_review": reason == "forced"})
    for name, table in (("review_sheet.csv", sheet_rows), ("review_key.csv", key_rows)):
        with (out / name).open("w", newline="") as handle:
            if table:
                writer = csv.DictWriter(handle, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    return {"clips": len(sheet_rows), "forced": sum(r["sampling"] == "forced" for r in key_rows),
            "sheet": str(out / "review_sheet.csv"), "key": str(out / "review_key.csv")}
