"""The parameters a run starts training from, and a run started from another run's (exp/pair-20261209).

The actorin B10-lag pair (user 12-09, "只需要给我排查出来"): the compact arm T1 (403590072's layout) and the padded arm Z
(e6828bc9a's widths with T1's live inputs, the others zero after normalization) start from ONE shared parameter set, so
their only difference is the layout, not the initial draw.

Every run records the parameters it starts from - after construction and the optional donor load, before the first
rollout and any optimizer step - in ``init_parameters.pt`` of its log directory (rank 0): both models' state dicts,
each model's fused input column names (``group|term:column``) and the columns it zeroes after normalization.

``agent.init_donor`` (RunnerCfg) names such a file: the run then starts from the donor's parameters instead of its own
seeded draw. Every parameter is copied by name and must have the donor's shape, except the fused-input weight (the
LSTM's input matrix), copied column by column by input name (ALIASES: the same quantity in another group of the other
layout). A column without a donor counterpart must be one this model zeroes after normalization and gets weight zero
(it has no effect, and as its input stays zero it gets no gradient); a donor column without a counterpart must be one
the donor zeroed. A donor without the recurrent output norm (from before schema 162) leaves the norm at its
construction values (weight 1, bias 0); no other entry may be missing or extra. The actor's exploration std (its
per-block log std table and the distribution's recorded initial log std, CONFIGURED_ENTRIES) keeps the run's configured
initialization (user 12-11: the per-channel initial std, agent.actor.distribution_cfg), not the donor's. Both running
normalizers must still be fresh (no statistics to map). Then every global RNG is
reseeded with the run's seed (isaaclab configure_seed: torch CPU and CUDA, numpy, random, warp), so layouts whose
construction consumed the RNG differently meet the rest of the setup and the rollouts with the same RNG state.
Startup only: nothing here runs per step or per update.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

INIT_PARAMETERS_FILE = "init_parameters.pt"
# Entries every donor load leaves at the run's construction values, per role: the actor's exploration std (user 12-11).
CONFIGURED_ENTRIES = {"actor": ("block_log_std", "distribution.log_std_param"), "critic": ()}
INITIALIZATION_CONTRACT_PATH = "training.initialization"
# The critic reads these quantities in different groups in the two layouts (97fe30643, ce06820be): the same values,
# normalized with the same counts. Keys: e6828bc9a's names; values: 403590072's.
ALIASES = {
    "policy_true|goal_progress:[0]": "goal_progress|progress:reference_position_progress",
    "policy_true|goal_progress:[1]": "goal_progress|progress:reference_rotation_progress",
    "policy_true|object_pose_age:object_pose_age_s": "sensor_context|context:object_pose_age_s",
}


def canonical(name: str) -> str:
    return ALIASES.get(name, name)


def observation_column_names(task_env) -> dict[str, list[str]]:
    """Every observation group's column names, ``term:column`` (``term:[k]`` for a term without named columns)."""
    manager = task_env.observation_manager
    result = {}
    for group, terms in manager.active_terms.items():
        names = []
        for term, cfg, dims in zip(terms, manager._group_obs_term_cfgs[group], manager._group_obs_term_dim[group]):
            width = math.prod(dims)
            columns = getattr(cfg.func, "COLUMNS", None)
            columns = list(columns) if columns is not None and len(columns) == width else [f"[{k}]" for k in range(width)]
            names += [f"{term}:{column}" for column in columns]
        result[group] = names
    return result


def fused_input_names(model, columns: dict[str, list[str]]) -> list[str]:
    """The model's fused input columns (model.fused_blocks order) as canonical ``group|term:column`` names."""
    names = []
    for block in model.fused_blocks:
        if block.normalization == "attention":
            names += [f"{block.group}|attention_out[{k}]" for k in range(block.end - block.start)]
            continue
        group = columns[block.group]
        if block.ranges is None:  # the policy-role group whole, without its object index
            read = [name for k, name in enumerate(group) if k != model.object_index_column]
        else:
            read = [group[k] for start, end in block.ranges for k in range(start, end)]
        names += [canonical(f"{block.group}|{name}") for name in read]
    if len(names) != model._fused_dim() or len(set(names)) != len(names):
        raise RuntimeError(f"Fused input names ({len(names)}, {len(set(names))} distinct) do not match the fused "
                           f"width {model._fused_dim()}.")
    return names


def _weight_key(model) -> str:
    weight = model._fused_input_weight()
    keys = [key for key, value in model.state_dict(keep_vars=True).items() if value is weight]
    if len(keys) != 1:
        raise RuntimeError("The fused-input weight must be exactly one state-dict entry.")
    return keys[0]


def _fresh_normalizer(model) -> bool:
    normalizer = model.obs_normalizer
    counts = [value for key, value in normalizer.state_dict().items() if "count" in key]
    return (all(int(count) == 0 for count in counts) and bool(torch.all(normalizer._mean == 0))
            and bool(torch.all(normalizer._var == 1)))


def snapshot(runner) -> dict:
    """The run's initial parameters with their input names (written to init_parameters.pt)."""
    columns = observation_column_names(runner.task_env)
    record = {"seed": int(runner.cfg["seed"]), "init_donor": runner.cfg.get("init_donor") or None}
    for role in ("actor", "critic"):
        model = getattr(runner.alg, role)
        names = fused_input_names(model, columns)
        record[role] = {"state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                        "fused_input_names": names, "weight_key": _weight_key(model),
                        "zeroed_input_names": [names[k] for k in model.zeroed_input_columns()]}
    return record


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def _learned(keys) -> set[str]:
    """State-dict entries without the running normalizers' (fresh in both; their buffers may differ: e6828bc9a's
    progress count)."""
    return {key for key in keys if not key.startswith("obs_normalizer.")}


def default_initialized_entries(model, state, donor_state) -> set[str]:
    """The model's entries the donor lacks, which keep their construction values: the recurrent output norm's (all of
    them or none). Any other missing or extra entry is an error."""
    norm = getattr(model, "recurrent_output_norm", None)
    norm_keys = set() if norm is None else {f"recurrent_output_norm.{name}" for name, _ in norm.named_parameters()}
    missing, extra = _learned(state) - _learned(donor_state), _learned(donor_state) - _learned(state)
    if extra or missing not in (set(), norm_keys):
        raise RuntimeError(f"The state-dict entries differ from the donor's: missing {sorted(missing)}, extra "
                           f"{sorted(extra)}.")
    return missing


def load_init_donor(runner, path) -> dict:
    """Install the donor's parameters in both models by name (module docstring), then reseed every global RNG with the
    run's seed. Returns the load's record (the contract's initialization entry)."""
    from isaaclab.utils.seed import configure_seed

    path = Path(path).expanduser().resolve(strict=True)
    donor = torch.load(path, map_location="cpu", weights_only=False)
    columns = observation_column_names(runner.task_env)
    record = {"init_donor": str(path), "sha256": file_sha256(path), "donor_seed": int(donor["seed"]),
              "rng": "configure_seed(agent.seed) after the load", "padded_columns": {}, "default_initialized": {},
              "configured": {}}
    for role in ("actor", "critic"):
        model, source = getattr(runner.alg, role), donor[role]
        if not _fresh_normalizer(model):
            raise RuntimeError(f"The {role}'s running normalizer must be fresh for a donor load.")
        names, donor_names = fused_input_names(model, columns), source["fused_input_names"]
        zeroed, donor_zeroed = {names[k] for k in model.zeroed_input_columns()}, set(source["zeroed_input_names"])
        index = {name: k for k, name in enumerate(donor_names)}
        unmatched = [name for name in names if name not in index]
        dropped = [name for name in donor_names if name not in set(names)]
        if not set(unmatched) <= zeroed or not set(dropped) <= donor_zeroed:
            raise RuntimeError(f"The {role}'s live inputs differ from the donor's: unmatched {sorted(set(unmatched) - zeroed)}"
                               f", dropped {sorted(set(dropped) - donor_zeroed)}.")
        weight_key, state = _weight_key(model), model.state_dict()
        donor_state = source["state_dict"]
        if weight_key != source["weight_key"]:
            raise RuntimeError(f"The {role}'s fused-input weight is {weight_key}; the donor's {source['weight_key']}.")
        kept = default_initialized_entries(model, state, donor_state)
        configured = [key for key in CONFIGURED_ENTRIES[role] if key in state]
        for key, value in state.items():
            if key.startswith("obs_normalizer.") or key in kept or key in configured:
                continue  # fresh in both (checked above and at the donor's snapshot) / construction values
            donated = donor_state[key].to(value)
            if key == weight_key:
                live = [k for k, name in enumerate(names) if name in index]
                value.zero_()
                value[:, live] = donated[:, [index[names[k]] for k in live]]
            elif donated.shape != value.shape:
                raise RuntimeError(f"The {role}'s {key} has shape {tuple(value.shape)}; the donor's "
                                   f"{tuple(donated.shape)}.")
            else:
                value.copy_(donated)
        record["padded_columns"][role] = unmatched
        record["default_initialized"][role] = sorted(kept)
        record["configured"][role] = configured
    configure_seed(int(runner.cfg["seed"]))
    return record


__all__ = ["ALIASES", "CONFIGURED_ENTRIES", "INITIALIZATION_CONTRACT_PATH", "INIT_PARAMETERS_FILE", "canonical",
           "default_initialized_entries",
           "fused_input_names",
           "load_init_donor", "observation_column_names", "snapshot"]
