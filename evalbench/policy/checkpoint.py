"""An AdjustOnTable checkpoint as the benchmark runs it: its policy family, its environment configuration and its actor.

A checkpoint's ACTOR SIDE decides whether the benchmark can run it: the contract sections that fix what the actor reads
and what its outputs mean (``actor_side``: ``shared`` - the action, control, command filter, sensor model, actuation,
objects and model inputs - without the critic's inputs and the encodings no actor group uses, and the SAPG leader /
block count) and the code that computes them. A policy FAMILY is one actor side (its digest) whose code this tree's
adapter (observations.py, actions.py) restates; ``families.json`` lists the known families and, per family, the commits
whose actor-side code was gated equal (gates/obs_capture_isaaclab.py + gates/obs_compare.py). The judge, the ladder,
the rewards and the checkpoint schema number are not the policy's: the benchmark's judge is its own fixed version.
``read_contract`` refuses a checkpoint of an unknown family and names the actor-side sections that differ
(``python -m evalbench.policy.onboard <model.pt>``: the whole onboarding verdict).

The environment configuration is the stage's own (``AdjustOnTableEnvCfg``) at this tree's code; ``check_environment``
requires that its live records of the actor-side environment (the sensor model, the command filter weight, the control
step) equal the checkpoint's.

The actor is built as rsl_rl's PPO builds it for playback (core/rl/playback.PlaybackRunner: the stage's runner
configuration with the feed-forward groups and the hand-object attention applied), its weights loaded strictly, the
token table attached, evaluated in eval mode with the deterministic D2 mean (``[mean latents, load estimates]`` ->
``env_actions``) and the SAPG leader block's embedding (the user's rule: evaluate the leader).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from tensordict import TensorDict

from manipulation.tasks.functional_grasping.core.checkpoint.schema import IncompatibleCheckpoint

FAMILIES_PATH = Path(__file__).resolve().parent / "families.json"
# The actor's observation groups in the model's order (the checkpoint's model_inputs.actor.groups).
ACTOR_GROUPS = ("policy", "feedforward_command", "lift_command", "object_shape", "hand_object_geometry", "hand_split",
                "policy_block")


def _get(tree: dict, path: str):
    for key in path.split("."):
        if not isinstance(tree, dict) or key not in tree:
            raise IncompatibleCheckpoint(f"The checkpoint contract has no {path!r}.")
        tree = tree[key]
    return tree


def actor_side(contract: dict, stage: str) -> dict:
    """The contract's actor side (module docstring): {section name: value}."""
    shared = dict(_get(contract, "shared"))
    inputs = dict(shared.pop("model_inputs"))
    groups = tuple(inputs["actor"]["groups"])
    encodings = {k: v for k, v in inputs.get("encodings", {}).items() if k in groups}
    sections = {f"shared.{k}": v for k, v in shared.items()}
    sections["shared.model_inputs.actor"] = inputs["actor"]
    sections.update({f"shared.model_inputs.encodings.{k}": v for k, v in encodings.items()})
    sections["training.sapg"] = {k: _get(contract, f"training.sapg.{k}") for k in ("leader", "blocks")}
    sections["stage"] = stage
    return sections


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def section_digests(contract: dict, stage: str) -> dict:
    return {name: _digest(value) for name, value in actor_side(contract, stage).items()}


def family_digest(contract: dict, stage: str) -> str:
    return _digest(section_digests(contract, stage))


def read_header(path: str | Path) -> tuple[dict, dict]:
    """(the loaded model file, its functional-grasping header) for any checkpoint schema: the schema number belongs to
    the training code, not to the actor side."""
    loaded = torch.load(Path(path), map_location="cpu", weights_only=False)
    header = (loaded.get("infos") or {}).get("functional_grasping")
    if not isinstance(header, dict) or "contract" not in header:
        raise IncompatibleCheckpoint(f"{path} carries no functional-grasping contract.")
    return loaded, header


def known_families() -> dict:
    return json.loads(FAMILIES_PATH.read_text())["families"] if FAMILIES_PATH.exists() else {}


@dataclass(frozen=True)
class CheckpointContract:
    """A checkpoint of a known family: the raw contract and the values the benchmark reads from it."""

    path: Path
    contract: dict
    iteration: int
    leader_block: int
    blocks: int
    family: str
    schema: int

    @property
    def stage(self) -> dict:
        return self.contract["stage"]

    @property
    def shared(self) -> dict:
        return self.contract["shared"]

    @property
    def shaping_arm(self) -> str:
        """The training's shaping arm (stage.reward.shaping_arm; best_progress.ARMS: "T" since schema 144, "R",
        "R-noobj", "B" before): the task-state rules the checkpoint's native judge runs."""
        return str(_get(self.contract, "stage.reward.shaping_arm.name"))


def read_contract(path: str | Path, *, require_known: bool = True) -> tuple[CheckpointContract, dict]:
    """(the contract, the loaded payload) of a model file; a checkpoint of an unknown family raises
    IncompatibleCheckpoint naming the actor-side sections that differ from the nearest known family (``require_known``
    False: the gates, which admit a candidate)."""
    path = Path(path)
    loaded, header = read_header(path)
    contract, stage = header["contract"], header.get("stage")
    digest = family_digest(contract, stage)
    families = known_families()
    if digest not in families and require_known:
        mine = section_digests(contract, stage)
        nearest = min(families.values(), key=lambda f: sum(f["sections"].get(k) != v for k, v in mine.items()),
                      default={"name": "none", "sections": {}})
        differ = sorted(k for k in set(mine) | set(nearest["sections"]) if mine.get(k) != nearest["sections"].get(k))
        raise IncompatibleCheckpoint(f"{path}: unknown policy family {digest} (nearest {nearest['name']}; actor-side "
                                     f"sections that differ: {differ}).")
    groups = tuple(_get(contract, "shared.model_inputs.actor.groups"))
    if groups != ACTOR_GROUPS:
        raise IncompatibleCheckpoint(f"Unknown actor groups {groups}.")
    return CheckpointContract(path, contract, int(loaded.get("iter", -1)), int(_get(contract, "training.sapg.leader")),
                              int(_get(contract, "training.sapg.blocks")),
                              families[digest]["name"] if digest in families else f"candidate-{digest}",
                              int(header.get("schema_version", -1))), loaded


def environment_cfg(contract: CheckpointContract, target_set: str, target_ids, *, episode_s: float | None = None,
                    target_artifacts: dict | None = None):
    """The stage's environment configuration for the evaluated targets (this tree's AdjustOnTableEnvCfg with the
    checkpoint's shaping arm; the targets' TargetSet must carry their derived tables), checked against the checkpoint
    (check_environment). ``episode_s``: a shortened episode (the IsaacLab golden traces only); None keeps the stage's
    15 s."""
    from manipulation.tasks.functional_grasping.stages.adjustontable.env_cfg import AdjustOnTableEnvCfg

    extra = {} if target_artifacts is None else {"target_artifacts": target_artifacts}
    cfg = AdjustOnTableEnvCfg(target_set=str(target_set), targets=[int(t) for t in target_ids], **extra)
    cfg.actions.task_state.shaping_arm = contract.shaping_arm
    if episode_s is not None:
        cfg.episode_length_s = float(episode_s)
    check_environment(contract, cfg)
    return cfg


def check_environment(contract: CheckpointContract, cfg) -> None:
    """The live records of the actor-side environment equal the checkpoint's: the sensor model (its readings and command
    events), the command filter weight, the control step."""
    from manipulation.tasks.functional_grasping.core.sensing.sensor_model import sensor_model_contract

    live = {
        "shared.sensor_model": sensor_model_contract(cfg.actions.sensors, float(cfg.sim.dt)),
        "shared.command_filter.weight": float(cfg.command_ema_weight),
        "shared.control.physics_dt_s": float(cfg.sim.dt),
        "shared.control.decimation": int(cfg.decimation),
    }
    for key, value in live.items():
        saved = _get(contract.contract, key)
        if json.loads(json.dumps(value)) != json.loads(json.dumps(saved)):
            raise IncompatibleCheckpoint(f"The environment's {key} differs from the checkpoint's.")


def build_actor(contract: CheckpointContract, loaded: dict, cfg, widths: dict, device="cpu"):
    """The checkpoint's actor (D2RecurrentPointNetModel) as playback builds it, its weights loaded strictly, the
    hand-object token table attached (``cfg``'s catalog), in eval mode. ``widths``: each actor group's width. The head
    MLP's widths are the checkpoint's own (a run's ``agent.actor.hidden_dims``, which the contract does not record)."""
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from rsl_rl.utils import resolve_callable

    from inference.runtime.checkpoint import actor_hidden_dims
    from manipulation.tasks.functional_grasping.core.checkpoint.shared_contract import (
        apply_hand_feedforward_observation_groups, validate_action_configuration)
    from manipulation.tasks.functional_grasping.core.rl.model.hand_object_attention import apply_hand_object_attention
    from manipulation.tasks.functional_grasping.stages.adjustontable.runner_cfg import AdjustOnTableRunnerCfg

    train = handle_deprecated_rsl_rl_cfg(AdjustOnTableRunnerCfg(), importlib.metadata.version("rsl-rl-lib")).to_dict()
    validate_action_configuration(train)
    apply_hand_feedforward_observation_groups(train, cfg.actions.task_state)
    apply_hand_object_attention(train)
    groups = train["obs_groups"]["actor"]
    if tuple(groups) != ACTOR_GROUPS:
        raise IncompatibleCheckpoint(f"The runner configuration's actor groups {groups} are not the checkpoint's.")
    actor_cfg = copy.deepcopy(train["actor"])
    actor_cfg["hidden_dims"] = actor_hidden_dims(loaded["actor_state_dict"])
    actor_class = resolve_callable(actor_cfg.pop("class_name"))
    obs = TensorDict({g: torch.zeros(1, int(widths[g]), device=device) for g in groups}, batch_size=[1], device=device)
    action_dim = int(_get(contract.contract, "training.split_head.actor.sampled_latents")) + 22
    actor = actor_class(obs, train["obs_groups"], "actor", action_dim, **actor_cfg).to(device)
    actor.load_state_dict(loaded["actor_state_dict"], strict=True)
    actor.eval()
    return actor


def attach_token_table(actor, table) -> None:
    """The actor's hand-object attention reads the catalog's point / normal table (hand_object_attention
    .attach_hand_object_tokens' step for the actor)."""
    module = getattr(actor, "hand_object_attention", None)
    if module is None:
        raise IncompatibleCheckpoint("The actor has no hand-object attention readout.")
    module.set_token_table(table.points, table.normals, table.scales)


__all__ = ["ACTOR_GROUPS", "CheckpointContract", "actor_side", "family_digest", "known_families", "read_header",
           "section_digests", "attach_token_table", "build_actor", "check_environment",
           "environment_cfg", "read_contract"]
