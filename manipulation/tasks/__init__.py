"""Manipulation task definitions."""

import sys


def register_tasks() -> list[str]:
    from .functional_grasping.registry import register_gym_tasks

    return list(register_gym_tasks())


def register_tasks_for_isaaclab() -> list[str]:
    """Register local tasks and preserve Hydra overrides in Isaac Lab CLIs."""

    register_tasks()
    return sys.argv[1:]


__all__ = ["register_tasks", "register_tasks_for_isaaclab"]
