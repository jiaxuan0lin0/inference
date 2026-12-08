from ...core.stage import ArtifactSlot, StageSpec
_PACKAGE = 'manipulation.tasks.functional_grasping.stages.pose_search'
STAGE = StageSpec(stage_id='pose_search', task_id='Isaac-FunctionalGrasping-PoseSearch-v0', env_cfg_entry_point=f'{_PACKAGE}.env_cfg:PoseSearchEnvCfg', runner_cfg_entry_point=f'{_PACKAGE}.runner_cfg:PoseSearchRunnerCfg', runner_entry_point=f'{_PACKAGE}.runner:PoseSearchRunner', consumes=(ArtifactSlot('targets', 'target_set'), ArtifactSlot('starts', 'derived_input/search_start_table')), produces=(ArtifactSlot('raw_poses', 'pose_pool/raw'), ArtifactSlot('policy', 'policy_checkpoint')), summary='From the exact reference grasp on the fixed object: search a certified held pose per target.')
__all__ = ['STAGE']
