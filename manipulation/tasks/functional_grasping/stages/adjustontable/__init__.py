"""Tabletop adjustment stage; importing it never registers Gym tasks."""
from ...core.stage import ArtifactSlot, StageSpec
_PACKAGE = "manipulation.tasks.functional_grasping.stages.adjustontable"
STAGE = StageSpec(
    stage_id="adjustontable", task_id="Isaac-FunctionalGrasping-AdjustOnTable-v0",
    env_cfg_entry_point=f"{_PACKAGE}.env_cfg:AdjustOnTableEnvCfg",
    runner_cfg_entry_point=f"{_PACKAGE}.runner_cfg:AdjustOnTableRunnerCfg",
    runner_entry_point=f"{_PACKAGE}.runner:AdjustOnTableRunner",
    consumes=(ArtifactSlot("targets", "target_set"), ArtifactSlot("settled_poses", "derived_input/settled_pose_bank"),
              ArtifactSlot("wrap_starts", "derived_input/wrap_start_table")),
    produces=(ArtifactSlot("policy", "policy_checkpoint"),),
    summary=("Grasp the object on the table and lift it to the commanded height; an in-episode row ladder (arm A 22 "
             "rows, arm B 13) from a 0.2 s reference contact to the held lift, paying 15 per paid row once, trained "
             "from scratch."),
    # The nominal table height from the first reset on (the FR3 table-height draw off).
    play_overrides=("env.events.reset_scene.params.table_height_dr_m=0.0",),
)
__all__ = ["STAGE"]
