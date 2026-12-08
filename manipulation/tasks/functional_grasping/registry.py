"""Lightweight stage lookup and explicit, idempotent task registration."""
from __future__ import annotations

from .core.stage import ArtifactSlot, ArtifactTool, StageSpec
from .stages import contact_sapg, grasp, pose_search, adjustontable

STAGES: tuple[StageSpec, ...] = (pose_search.STAGE, contact_sapg.STAGE, grasp.STAGE, adjustontable.STAGE)
PIPELINE: tuple[str, ...] = ("pose_search", "contact_sapg", "adjustontable", "grasp")
ENV_ENTRY_POINT = "manipulation.tasks.functional_grasping.core.env:FunctionalGraspingEnv"

_TARGET_SCRIPT = "scripts/functional_grasping/target_set.py"
_TARGET_INPUT = (ArtifactSlot("targets", "target_set"),)
ARTIFACT_TOOLS: tuple[ArtifactTool, ...] = (
    ArtifactTool("target_set_import", _TARGET_SCRIPT, ("import-manifest",),
                 produces=(ArtifactSlot("targets", "target_set"),)),
    ArtifactTool("target_set_subset", _TARGET_SCRIPT, ("subset",), _TARGET_INPUT,
                 (ArtifactSlot("targets", "target_set"),)),
    *(ArtifactTool("target_set_derive_" + name, _TARGET_SCRIPT,
                   ("derive", "--kind", "derived_input/" + name), _TARGET_INPUT,
                   (ArtifactSlot("derived", "derived_input/" + name),))
      for name in ("settled_pose_bank", "wrap_start_table", "search_start_table")),
    ArtifactTool("calibrate_starts", "scripts/functional_grasping/pose_search/calibrate_starts.py",
                 consumes=_TARGET_INPUT, produces=(ArtifactSlot("starts", "derived_input/search_start_table"),)),
    ArtifactTool("build_wrap_starts", "scripts/functional_grasping/contact/build_wrap_starts.py",
                 consumes=(*_TARGET_INPUT, ArtifactSlot("settled_poses", "derived_input/settled_pose_bank")),
                 produces=(ArtifactSlot("wrap_starts", "derived_input/wrap_start_table"),)),
    ArtifactTool("merge_wrap_starts", "scripts/functional_grasping/contact/merge_wrap_starts.py",
                 consumes=(*_TARGET_INPUT, ArtifactSlot("shards", "derived_input/wrap_start_table")),
                 produces=(ArtifactSlot("wrap_starts", "derived_input/wrap_start_table"),)),
    ArtifactTool("validate_pose_pool", "scripts/functional_grasping/pose_search/validate_pose_pool.py",
                 consumes=(*_TARGET_INPUT, ArtifactSlot("raw_poses", "pose_pool/raw")),
                 produces=(ArtifactSlot("pose_pool", "pose_pool"),)),
    ArtifactTool("validate_continuation_pool", "scripts/functional_grasping/grasp/validate_continuation_pool.py",
                 consumes=(*_TARGET_INPUT, ArtifactSlot("policy", "policy_checkpoint"))),
    ArtifactTool("validate_adjustontable_checkpoint", "scripts/functional_grasping/adjustontable/validate_checkpoint.py",
                 consumes=(*_TARGET_INPUT, ArtifactSlot("policy", "policy_checkpoint"))),
    ArtifactTool("target_set_build", _TARGET_SCRIPT, ("build",),
                 produces=(ArtifactSlot("targets", "target_set"),)),
    *(ArtifactTool("target_set_derive_" + name, _TARGET_SCRIPT,
                   ("derive", "--kind", "derived_input/" + name), _TARGET_INPUT,
                   (ArtifactSlot("derived", "derived_input/" + name),))
      for name in ("geometry", "table_feasibility")),
    ArtifactTool("target_set_from_pose_pool", _TARGET_SCRIPT, ("derive", "--from-pose-pool"),
                 consumes=(*_TARGET_INPUT, ArtifactSlot("pose_pool", "pose_pool")),
                 produces=(ArtifactSlot("targets", "target_set"),
                           ArtifactSlot("starts", "derived_input/search_start_table"))),
)


def register_gym_tasks() -> tuple[str, ...]:
    import gymnasium as gym

    ids = []
    for spec in STAGES:
        if spec.task_id is None:
            continue
        kwargs = {"env_cfg_entry_point": spec.env_cfg_entry_point,
                  "rsl_rl_cfg_entry_point": spec.runner_cfg_entry_point, **spec.agent_cfg_entry_points}
        registered = gym.registry.get(spec.task_id)
        if registered is not None:
            if registered.entry_point != ENV_ENTRY_POINT or registered.disable_env_checker is not True or registered.kwargs != kwargs:
                raise ValueError(f"Conflicting registration for {spec.task_id}: {registered.entry_point!r} versus {ENV_ENTRY_POINT!r}; kwargs={registered.kwargs!r} versus {kwargs!r}")
        else:
            gym.register(id=spec.task_id, entry_point=ENV_ENTRY_POINT, disable_env_checker=True, kwargs=kwargs)
        ids.append(spec.task_id)
    return tuple(ids)


def stage_spec(stage_or_task_id: str) -> StageSpec:
    for spec in STAGES:
        if stage_or_task_id in (spec.stage_id, spec.task_id):
            return spec
    known = [value for spec in STAGES for value in (spec.stage_id, spec.task_id) if value is not None]
    raise KeyError(f"Unknown stage or task {stage_or_task_id!r}; known: {', '.join(known)}")


__all__ = ["ARTIFACT_TOOLS", "ENV_ENTRY_POINT", "PIPELINE", "STAGES", "register_gym_tasks", "stage_spec"]
