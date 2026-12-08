from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ArtifactSlot:
    name: str
    kind: str
    required: bool = True


@dataclass(frozen=True)
class ArtifactTool:
    """A native artifact command, without importing its simulator dependencies."""
    name: str
    script: str
    arguments: tuple[str, ...] = ()
    consumes: tuple[ArtifactSlot, ...] = ()
    produces: tuple[ArtifactSlot, ...] = ()

@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    task_id: str | None
    env_cfg_entry_point: str | None
    runner_cfg_entry_point: str | None
    runner_entry_point: str | None
    consumes: tuple[ArtifactSlot, ...] = ()
    produces: tuple[ArtifactSlot, ...] = ()
    summary: str = ''
    # Further named agent configurations of the task (IsaacLab --agent), e.g. the recurrent runner configuration.
    agent_cfg_entry_points: Mapping[str, str] = field(default_factory=dict)
    # Hydra overrides of the stage's playback (train.py --play), applied before the environment is built.
    play_overrides: tuple[str, ...] = ()
__all__ = ['ArtifactSlot', 'ArtifactTool', 'StageSpec']
