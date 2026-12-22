from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import torch
from rsl_rl.runners import OnPolicyRunner

from ..checkpoint import store
from ..checkpoint.schema import IncompatibleCheckpoint
from ..checkpoint.shared_contract import (
    CATALOG_ENTRIES,
    apply_hand_feedforward_observation_groups,
    contract_diff,
    playback_catalog_diff,
    shared_contract,
    validate_action_configuration,
    validate_actor_distribution,
)
from .runner import prepare_model_load

if TYPE_CHECKING:
    from .runner import StageRunner


class EnvActionPolicy(torch.nn.Module):
    """The inference policy of an actor whose stored actions are not the environment's format (D2).

    A D2 actor returns ``[mean latents 28, load estimates 22]``; the environment executes ``env_actions`` of them
    (the split commands), exactly as training does with its sampled actions (``PPO.act``). Without this wrapper a playback
    loop that calls ``env.step(policy(obs))`` would execute the load estimates as feed-forward latents.
    """

    def __init__(self, actor: torch.nn.Module) -> None:
        super().__init__()
        if getattr(actor, "env_actions", None) is None:
            raise TypeError("EnvActionPolicy wraps actors that define env_actions.")
        self.actor = actor

    def forward(self, obs):
        return self.actor.env_actions(self.actor(obs), obs)

    def reset(self, *args, **kwargs):
        return self.actor.reset(*args, **kwargs)


class PlaybackRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", *, stage_runner: type[StageRunner],
                 course_level: float | None = None, actuation_probe: bool = False,
                 policy_block: int | None = None) -> None:
        validate_action_configuration(train_cfg, env)
        self._stage_runner = stage_runner
        self._course_level = course_level
        self._actuation_probe = actuation_probe
        self.actuation_probe = None
        self._task_env = env.unwrapped
        apply_hand_feedforward_observation_groups(train_cfg, self._task_env.cfg.actions.task_state)
        from .model.hand_object_attention import apply_hand_object_attention, attach_hand_object_tokens

        apply_hand_object_attention(train_cfg)
        from .model.heads import apply_mlp_heads

        apply_mlp_heads(train_cfg)
        if self._task_env.curriculum_manager.active_terms:
            raise ValueError("Playback requires env.curriculum=null to freeze difficulty.")
        if self._task_env.cfg.events.reset_scene.params["update_statistics"]:
            raise ValueError("Playback requires update_statistics=false to keep the target sampling unchanged.")
        # Playback runs the nominal physics (user 11-20): the training run's startup draws of the PD gains, the arm
        # joint friction, the contact friction, the object density and the pad stiffness are undone (core/scene/
        # pd_gains.py, arm_friction.py, friction.py, object_density.py, pad_stiffness.py). The sensing model (delays,
        # estimator errors, command events, tracking loss, joint reading noise) stays as configured.
        from ..scene.arm_friction import restore_nominal_arm_friction
        from ..scene.friction import restore_nominal_friction
        from ..scene.object_density import restore_nominal_density
        from ..scene.pad_stiffness import restore_nominal_pad_stiffness
        from ..scene.pd_gains import restore_nominal_pd_gains

        from ..scene import physics_draws

        for restore in (restore_nominal_pd_gains, restore_nominal_arm_friction, restore_nominal_friction,
                        restore_nominal_density, restore_nominal_pad_stiffness):
            restore(self._task_env)
        # The critic's physics context reads the nominal values from here on (Codex final review #13: its cache held
        # the startup draws).
        physics_draws.changed(self._task_env)
        super().__init__(env, train_cfg, log_dir=None, device=device)
        attach_hand_object_tokens(self.alg, self._task_env)
        validate_actor_distribution(self.alg.actor)
        self._bind_policy_block(train_cfg, policy_block)

    def _bind_policy_block(self, train_cfg: dict, policy_block: int | None) -> None:
        """A SAPG checkpoint plays one block in every environment, the leader unless policy_block names another."""
        from .sapg import bind_policy_blocks, sapg_config

        config = sapg_config(train_cfg)
        if config is None:
            if policy_block is not None:
                raise ValueError("policy_block applies to SAPG checkpoints only")
            return
        block = config.leader if policy_block is None else policy_block
        if type(block) is not int or not 0 <= block < config.blocks:
            raise ValueError(f"policy_block must be 0..{config.blocks - 1}")
        bind_policy_blocks(self._task_env, torch.full((self._task_env.num_envs,), block, dtype=torch.long))
        self.policy_block = block

    @property
    def task_env(self):
        return self._task_env

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        loaded, header = store.read(path, map_location=map_location or self.device)
        store.require_stage(header, self._stage_runner.STAGE_ID)
        common = shared_contract(self)
        stage = self._stage_runner.build_stage_contract(self)
        live = {"shared": common.value, "stage": stage.value}
        saved = {"shared": header.contract["shared"], "stage": header.contract["stage"]}
        sources = {**{f"shared.{key}": value for key, value in common.sources.items()},
                   **{f"stage.{key}": value for key, value in stage.sources.items()}}
        missing = set(live["shared"]["targets"]["ids"]) - set(saved["shared"]["targets"]["ids"])
        if missing:
            raise IncompatibleCheckpoint(f"Playback target IDs are absent from the checkpoint: {sorted(missing)}")
        # Playback runs dh = 0 (the stage's play override); the checkpoint records the training run's range. The object
        # catalog is compared per object key (playback_catalog_diff): a playback plays any of the training objects.
        skipped = ["shared.targets", "shared.base_actuation.cell.table_height_shift_m.uniform_half_range",
                   *(f"shared.{key}" for key in CATALOG_ENTRIES)]
        differences = {}
        for key in ("hand_actuation", "base_actuation"):
            trained, played = saved["shared"][key], live["shared"][key]
            # A group differs only by a field outside the comparison's own skips (a change of the table-height range
            # alone - playback's dh = 0 - is no intervention).
            if contract_diff({"shared": {key: trained}}, {"shared": {key: played}}, {}, skip=skipped):
                differences[key] = {"trained": copy.deepcopy(trained), "played": copy.deepcopy(played)}
            if self._actuation_probe:
                skipped.append(f"shared.{key}")
        tables, objects = playback_catalog_diff(saved["shared"], live["shared"])
        if objects:
            differences["objects"] = objects
        refused = tables + ([] if self._actuation_probe else objects)
        if refused:
            raise IncompatibleCheckpoint("playback contract differs:\n" + "\n".join(refused))
        store.require_equal(saved, live, sources, what="playback contract", skip=skipped)
        self.actuation_probe = differences or None
        for group, change in differences.items():
            print(f"[PLAYBACK] Intervention probe, {group} differs from training: {change}")
        prepared_state = self._stage_runner.prepare_playback_state(self, header.state, self._course_level)
        prepared = prepare_model_load(loaded, self.alg, header.contract)
        self.alg.load(prepared, {"actor": True}, strict)
        self._stage_runner.apply_playback_state(self, prepared_state)
        return loaded["infos"]

    @staticmethod
    def _validate_playback_level(level, *, maximum=1.0, minimum=0.0) -> None:
        if (isinstance(level, bool) or not isinstance(level, (int, float)) or not math.isfinite(level)
                or not minimum - 1e-12 <= level <= maximum):
            raise ValueError(f"Playback curriculum level must be between {minimum:g} and {maximum:g}.")

    def get_inference_policy(self, device: str | None = None):
        """The actor as an ``obs -> environment action`` callable: D2 actors go through their env_actions."""
        policy = super().get_inference_policy(device=device)
        if getattr(policy, "env_actions", None) is None:
            return policy
        return EnvActionPolicy(policy)

    def export_policy_to_jit(self, *args, **kwargs) -> None:
        print("[INFO] Skipping JIT export: the functional grasping models have no export wrapper.")

    def export_policy_to_onnx(self, *args, **kwargs) -> None:
        print("[INFO] Skipping ONNX export: the functional grasping models have no export wrapper.")

    def save(self, *args, **kwargs) -> None:
        raise RuntimeError("Playback does not save training checkpoints.")


__all__ = ["EnvActionPolicy", "PlaybackRunner"]
