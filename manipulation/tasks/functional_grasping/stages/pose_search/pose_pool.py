"""Successful search endpoints saved independently of policy checkpoints."""
from __future__ import annotations
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from manipulation.tasks.functional_grasping.core.artifacts import ArtifactHeader, content_digest, write_artifact, read_artifact
from manipulation.tasks.functional_grasping.core.checkpoint.provenance import git_revision
from manipulation.tasks.functional_grasping.core.targets.target_set import load, selection_digests
from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state
from . import source_checkpoint

def write_raw_poses(path: str | Path, poses: dict, *, target_set: str, provenance=()) -> Path:
    header = ArtifactHeader(kind="pose_pool/raw", digest=content_digest(poses), target_set=target_set,
                            provenance=tuple(provenance))
    return write_artifact(path, poses, header)

def read_raw_poses(path: str | Path, *, target_set: str) -> tuple[ArtifactHeader, dict]:
    return read_artifact(path, "pose_pool/raw", target_set=target_set)

class RawHarvest:
    def __init__(self, runner):
        self.runner = runner
        self.log = runner.logger.log
        self.tracker = get_task_state(runner._task_env)
        params = runner._task_env.cfg.events.reset_scene.params
        self.digests = selection_digests(load(params["target_set_path"]), params["selected_target_ids"])
        self.pending = None
        self.next_iteration = None
        self.active = False

    @contextmanager
    def rollouts(self):
        if self.active:
            raise RuntimeError("Raw harvest rollout capture is already active")
        runner = self.runner
        self.active = True
        self.next_iteration = runner.current_learning_iteration
        original_act = runner.alg.act
        had_instance_act = "act" in vars(runner.alg)

        def act(*args, **kwargs):
            if self.pending is None and runner.logger.log_dir is not None:
                self.pending = source_checkpoint.capture(runner)
            return original_act(*args, **kwargs)

        runner.alg.act = act
        try:
            yield
        finally:
            if had_instance_act:
                runner.alg.act = original_act
            else:
                del runner.alg.act
            self.pending = None
            self.next_iteration = None
            self.active = False

    def log_and_harvest(self, *args, **kwargs):
        runner = self.runner
        rank = runner.gpu_global_rank if runner.is_distributed else 0
        directory = runner.logger.log_dir
        iteration = kwargs.get("it", runner.current_learning_iteration)
        checkpoint_path, created = None, False
        try:
            found = self.tracker.search_state.take_discoveries()
            if found is not None and len(found["target_ids"]) and directory is not None:
                if not self.active or self.pending is None or iteration != self.next_iteration:
                    raise RuntimeError("Discovery has no matching before-first-action checkpoint")
                proof, checkpoint_path, created = source_checkpoint.persist(
                    self.pending, directory, rank=rank, rollout_iteration=iteration)
                path = Path(directory) / "pose_pool" / "raw" / f"rank{rank}_iteration{iteration:05d}.pt"
                provenance = ({"producer": "PoseSearchRunner", "git": git_revision(),
                    "created": datetime.now(timezone.utc).isoformat(),
                    "inputs": {"run": Path(directory).name,
                               "targets": {str(k): v for k, v in self.digests.targets.items()},
                               "source_checkpoint": proof},
                    "parameters": {"rank": rank, "iteration": iteration}},)
                try:
                    write_raw_poses(path, found, target_set=self.digests.target_set, provenance=provenance)
                except BaseException:
                    if created:
                        checkpoint_path.unlink(missing_ok=True)
                    raise
            return self.log(*args, **kwargs)
        finally:
            self.pending = None
            if self.active:
                self.next_iteration = iteration + 1


def harvest_raw(runner) -> None:
    """Explicit collection only; normal PPO training never installs this hook."""
    runner._raw_harvest = RawHarvest(runner)
    runner._raw_harvest.tracker.collect_endpoints = True
    runner.logger.log = runner._raw_harvest.log_and_harvest
