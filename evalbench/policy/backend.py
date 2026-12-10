"""The RL method's backend (methods/rl.py ``PolicyBackend`` seam): a checkpoint's CheckpointPolicy for a batch of lanes.

``load_policy(checkpoint, device=..., lift=...)`` returns a ``PolicyBackend``; a batched stack (evalbench/stack) binds
it to its lanes once it knows the run's targets (``bind``) and drives it with ``reset_lanes`` / ``act_lanes`` on its
batched readings. The policy's own environment configuration is the checkpoint's training target set (its object
catalog: the actor's object slot, shape feature and point tokens are the training's; module checkpoint.py).

The run's object catalog (``bind``) is the training catalog with the run's other objects appended: a training object
keeps its training slot and its rows of the checkpoint's own shape and point-token tables in every run (G0, G1, a mixed
set such as R1), so its actor inputs are the training's whatever else the run holds; an object training never saw (G2,
R1's unseen objects, the challenge sets) takes the next free slot, its rows from the run's asset index files. The slot is
only these rows' index - the network drops the slot column from its policy features (core/rl/model/model.py
object_index_column) and the hand-object attention gathers the token rows by the snapshot's registration -, so one
catalog's slots must be distinct over every object of a run, which a run-local numbering of the new objects (until
11-30 a held-out run's slots were its own catalog's, 0 ..) cannot give beside the training objects.
"""
from __future__ import annotations

import torch

from evalbench.core.types import LiftCommandSource, RobotCommand

from .checkpoint import environment_cfg, read_contract


class PolicyBackend:
    def __init__(self, checkpoint, *, device: str = "cuda:0", target_set: str | None = None,
                 block: int | None = None, shape_table: str | None = None, point_tokens: str | None = None) -> None:
        """``block``: the SAPG block whose policy is evaluated (its ``policy_block`` input); None = the leader.
        ``target_set`` (a name or a directory), ``shape_table``, ``point_tokens``: the training's target set and its
        objects' shape-feature and point-token tables; None = this tree's (the stage's default target set, the
        environment configuration's tables)."""
        from manipulation.tasks.functional_grasping.core.targets.defaults import ADJUSTONTABLE_TARGET_SET
        from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set

        self.checkpoint = str(checkpoint)
        self.device = device
        self.contract, _ = read_contract(self.checkpoint)
        self.block = self.contract.leader_block if block is None else int(block)
        if not 0 <= self.block < self.contract.blocks:
            raise ValueError(f"SAPG block {self.block} is outside the checkpoint's {self.contract.blocks} blocks.")
        name = target_set or ADJUSTONTABLE_TARGET_SET
        ids = load_target_set(name).target_ids
        self.cfg = environment_cfg(self.contract, name, ids)
        if shape_table is not None:
            self.cfg.shape_table_path = str(shape_table)
        if point_tokens is not None:
            self.cfg.point_token_table_path = str(point_tokens)
        # The training catalog: slots 0 .. of every run's catalog (bind).
        self.training_specs = tuple(self.cfg.actions.task_state.object_catalog)
        self.object_keys = tuple(spec.object_key for spec in self.training_specs)
        # The checkpoint's shaping arm: the native judge's rules (methods/rl.RLPolicyMethod.native_arm).
        self.native_arm = self.contract.shaping_arm
        self.policy = None

    def bind(self, layout, num_lanes: int, lift_source: LiftCommandSource, *, index: dict | None = None,
             target_ids=()) -> None:
        """The batched policy of ``num_lanes`` lanes (built once per stack). ``index`` / ``target_ids``: the run's asset
        index (evalbench.data.read_index) and targets. The run's catalog (module docstring): the training catalog,
        then the run's objects outside it in its own target set's catalog order, their encoding rows from the index's
        ``shape_table`` / ``point_tokens``."""
        from manipulation.tasks.functional_grasping.core.scene.object_catalog import ObjectCatalog

        from evalbench.data import data_path

        from .observations import EncodingFiles
        from .policy import CheckpointPolicy

        specs = self.training_specs
        encodings = [EncodingFiles(len(specs), self.cfg.shape_table_path, self.cfg.point_token_table_path)]
        if index is not None:
            trained = {spec.object_key for spec in specs}
            keys = {index["targets"][str(int(t))]["object_key"] for t in target_ids}
            if not keys <= trained:
                # The run's own configuration checks its targets (their palm targets within the target input's range).
                run = environment_cfg(self.contract, str(data_path(index["target_set"]["rest_set"])),
                                      sorted(int(t) for t in target_ids), target_artifacts={})
                appended = tuple(spec for spec in run.actions.task_state.object_catalog if spec.object_key not in trained)
                files = index["files"]
                specs = specs + appended
                encodings.append(EncodingFiles(len(appended), str(data_path(files["shape_table"])),
                                               str(data_path(files["point_tokens"]))))
        self.object_keys = tuple(spec.object_key for spec in specs)
        catalog = ObjectCatalog(specs, torch.zeros(num_lanes, dtype=torch.long), device=self.device)
        self.policy = CheckpointPolicy(self.checkpoint, self.cfg, layout, catalog, num_lanes, lift_source=lift_source,
                                       device=self.device, encodings=encodings, block=self.block)

    def object_slot(self, object_key: str) -> int:
        """The object's slot in the run's catalog (the actor's object input; a training object's training slot)."""
        if object_key not in self.object_keys:
            raise KeyError(f"{object_key!r} is not an object of the run's catalog.")
        return self.object_keys.index(object_key)

    def reset_lanes(self, lanes, targets, start_joint_pos: torch.Tensor, lift_target_m: torch.Tensor) -> None:
        """New episodes on ``lanes``: ``targets`` their TargetSet targets, the start joints (canonical), T [m]."""
        slots = [self.object_slot(t.object_key) for t in targets]
        self.policy.reset(lanes, targets, slots, start_joint_pos.to(self.device), lift_target_m.to(self.device))

    def act_lanes(self, sensed, root_pose, root_vel, native_target=None):
        """Every lane's command of this control step (PolicyStep: arm q*, hand q*, tau_ff, the lift command used)."""
        return self.policy.act(sensed, root_pose, root_vel, native_target=native_target)

    @staticmethod
    def commands(step, lanes) -> list[RobotCommand]:
        arm, hand, ff = (x.detach().double().cpu().numpy() for x in (step.arm_q_target, step.hand_q_target,
                                                                       step.hand_tau_ff))
        return [RobotCommand(arm_q_target=arm[k], hand_q_target=hand[k], hand_tau_ff=ff[k]) for k in lanes]

    # The per-episode seam of runner/loop.py (one Observation per call) is served by the batched stacks only.
    def reset(self, spec, task) -> None:
        raise NotImplementedError("The checkpoint policy runs in a batched stack (evalbench.stack.batched:make_stack).")

    def act(self, obs):
        raise NotImplementedError("The checkpoint policy runs in a batched stack (evalbench.stack.batched:make_stack).")

    def close(self) -> None:
        self.policy = None


__all__ = ["PolicyBackend"]
