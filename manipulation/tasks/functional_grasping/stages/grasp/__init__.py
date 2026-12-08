from ...core.stage import ArtifactSlot, StageSpec
_PACKAGE = 'manipulation.tasks.functional_grasping.stages.grasp'
STAGE = StageSpec(stage_id='grasp', task_id='Isaac-FunctionalGrasping-Grasp-v0', env_cfg_entry_point=f'{_PACKAGE}.env_cfg:GraspEnvCfg', runner_cfg_entry_point=f'{_PACKAGE}.runner_cfg:GraspRunnerCfg', runner_entry_point=f'{_PACKAGE}.runner:GraspRunner', consumes=(ArtifactSlot('targets', 'target_set'),), produces=(ArtifactSlot('policy', 'policy_checkpoint'),), summary='From the open hand: grasp, lift and reach the final target grasp; the tolerance course tightens per target.')
__all__ = ['STAGE']
