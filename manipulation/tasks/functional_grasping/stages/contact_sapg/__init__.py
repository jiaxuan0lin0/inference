from ...core.stage import ArtifactSlot, StageSpec
_PACKAGE = 'manipulation.tasks.functional_grasping.stages.contact_sapg'
STAGE = StageSpec(stage_id='contact_sapg', task_id='Isaac-FunctionalGrasping-ContactSapg-v0', env_cfg_entry_point=f'{_PACKAGE}.env_cfg:ContactSapgEnvCfg', runner_cfg_entry_point=f'{_PACKAGE}.runner_cfg:ContactSapgRunnerCfg', runner_entry_point=f'{_PACKAGE}.runner:ContactSapgRunner', consumes=(ArtifactSlot('targets', 'target_set'), ArtifactSlot('settled_poses', 'derived_input/settled_pose_bank'), ArtifactSlot('wrap_starts', 'derived_input/wrap_start_table')), produces=(ArtifactSlot('policy', 'policy_checkpoint'),), summary="Contact trained with SAPG leader-follower blocks until every target's leader success EMA holds 99 %.")
__all__ = ['STAGE']
