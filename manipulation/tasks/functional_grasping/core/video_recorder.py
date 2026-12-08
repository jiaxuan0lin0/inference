from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from isaaclab.envs.utils.video_recorder import VideoRecorder
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.utils.configclass import configclass

"""Environment-relative video recorder for cloned floating-hand scenes."""


if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene


class EnvRelativeVideoRecorder(VideoRecorder):
    cfg: EnvRelativeVideoRecorderCfg

    @staticmethod
    def _resolve_env_index(scene: InteractiveScene, requested_index: int) -> int:
        if requested_index == -1:
            planar_distance_sq = scene.env_origins[:, :2].square().sum(dim=-1)
            return int(planar_distance_sq.argmin().item())
        if not 0 <= requested_index < scene.num_envs:
            raise ValueError(
                f"Video env_index {requested_index} is outside [0, {scene.num_envs})."
            )
        return requested_index

    @staticmethod
    def _show_only_environment(scene: InteractiveScene, env_index: int) -> None:
        from pxr import UsdGeom

        for index, env_path in enumerate(scene.env_prim_paths):
            prim = scene.stage.GetPrimAtPath(env_path)
            if not prim.IsValid():
                continue
            imageable = UsdGeom.Imageable(prim)
            if not imageable:
                continue
            imageable.GetVisibilityAttr().Set(
                UsdGeom.Tokens.inherited
                if index == env_index
                else UsdGeom.Tokens.invisible
            )

    def __init__(self, cfg: EnvRelativeVideoRecorderCfg, scene: InteractiveScene) -> None:
        env_index = self._resolve_env_index(scene, cfg.env_index)
        cfg.env_index = env_index
        if cfg.origin_type == "env":
            origin = scene.env_origins[env_index].detach().cpu().tolist()
            cfg.eye = tuple(
                float(value + offset) for value, offset in zip(cfg.eye, origin)
            )
            cfg.lookat = tuple(
                float(value + offset) for value, offset in zip(cfg.lookat, origin)
            )
        elif cfg.origin_type != "world":
            raise ValueError(
                f"Unsupported video camera origin_type: {cfg.origin_type!r}."
            )
        if cfg.env_render_mode == "rgb_array" and cfg.show_only_recorded_env:
            self._show_only_environment(scene, env_index)
        super().__init__(cfg, scene)


@configclass
class EnvRelativeVideoRecorderCfg(VideoRecorderCfg):
    class_type: type = EnvRelativeVideoRecorder
    origin_type: Literal["world", "env"] = "env"
    env_index: int = -1
    show_only_recorded_env: bool = True


__all__ = ['EnvRelativeVideoRecorder', 'EnvRelativeVideoRecorderCfg']

