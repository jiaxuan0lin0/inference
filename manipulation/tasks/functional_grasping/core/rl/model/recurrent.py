"""PPO's fused inputs -> LSTM -> mean/std or value heads (the LSTM line, exp/aot-contact81-20261031
experiments/aot_contact81_r1only_r16e2/recurrent_model.py, on the current model).

The LSTM reads the fused observation (core/rl/model/model.py: the normalized policy columns and the raw tail groups,
the frozen object shape and the actor's hand-object geometry among them). Its output h_t through a LayerNorm with an
elementwise affine (recurrent_output_layer_norm; rl_games' recurrent ``layer_norm: True``, the DeXtreme / DexPBT / SAPG
lineage; the carried memory h, c stays the LSTM's own), then the bypass groups (inputs that skip the
recurrence: AdjustOnTable's critic-only contact memory) and, under SAPG (core/rl/sapg.py), the policy block embedding
form the heads' input. The actor and the critic each append their own block table after the recurrence, so the encoder
and the memory are shared by every block and depend on the observation history only: every lane carries one memory
stream, and a continuation-pool frame restored into a lane of any block carries exactly the memory that block would have.
The smoothness lanes (core/rl/smoothness_lanes.py) act with the policy mean from a memory of their own (mean_step); the
hand high-pass replays their windows from that saved memory (policy_stats_sequence).
"""
from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import Tensor, nn

from ..sequence_storage import SEQUENCE_LENGTH, unpad
from .model import GoalConditionedPointNetModel

RECURRENT_KIND = "fused_inputs_lstm_before_heads"


class RecurrentPointNetModel(GoalConditionedPointNetModel):
    is_recurrent = True

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int, *,
                 recurrent_hidden_size: int = 1024, recurrent_num_layers: int = 1,
                 recurrent_sequence_length: int = SEQUENCE_LENGTH, recurrent_bypass_groups=(),
                 recurrent_output_layer_norm: bool = True, **kwargs) -> None:
        if type(recurrent_hidden_size) is not int or recurrent_hidden_size < 1:
            raise ValueError("recurrent_hidden_size must be a positive integer")
        if recurrent_num_layers != 1 or recurrent_sequence_length != SEQUENCE_LENGTH:
            raise ValueError(f"The recurrent model uses one LSTM layer and {SEQUENCE_LENGTH}-step TBPTT")
        if kwargs.get("exploration_scale_group") is not None:
            raise ValueError("The recurrent model does not implement episode exploration scaling")
        groups = list(obs_groups[obs_set])
        bypass = tuple(recurrent_bypass_groups)
        if len(set(bypass)) != len(bypass) or any(
                group not in groups or group in (kwargs.get("policy_group", "policy"), "feedforward_command",
                                                 kwargs.get("policy_block_group"))
                for group in bypass):
            raise ValueError(f"Recurrent bypass groups {bypass} must be distinct non-policy groups of {groups}")
        if any(obs[group].ndim != 2 for group in bypass):
            raise ValueError("Recurrent bypass groups must be two-dimensional")
        self.recurrent_hidden_size = recurrent_hidden_size
        self.recurrent_num_layers = recurrent_num_layers
        self.recurrent_sequence_length = recurrent_sequence_length
        self.recurrent_bypass_groups = bypass
        self.recurrent_bypass_dim = sum(int(obs[group].shape[-1]) for group in bypass)
        self.recurrent_output_layer_norm = recurrent_output_layer_norm
        # The base sees only the recurrence's inputs (and strips the block group itself).
        super().__init__(obs, {**obs_groups, obs_set: [group for group in groups if group not in bypass]}, obs_set,
                         output_dim, **kwargs)
        # Every group this model reads, including the bypass groups (the actor's input allowlist and the high-pass).
        self.obs_groups = groups
        # Live episode memory of the training lanes: never a parameter or a checkpoint buffer.
        self._memory: tuple[Tensor, Tensor] | None = None

    # -- construction ------------------------------------------------------------------------------------------------
    def _build_trunk(self) -> None:
        self.lstm = nn.LSTM(self._fused_dim(), self.recurrent_hidden_size, self.recurrent_num_layers)
        # The heads read LayerNorm(h_t) (12-09). Its construction draws no random numbers (weight 1, bias 0), so every
        # other parameter's draw is the same with and without it.
        self.recurrent_output_norm = (nn.LayerNorm(self.recurrent_hidden_size) if self.recurrent_output_layer_norm
                                      else None)

    def _fused_input_weight(self) -> Tensor:
        # Contact starts the inactive context columns neutral; with recurrence they belong to the LSTM input.
        return self.lstm.weight_ih_l0

    def _get_latent_dim(self) -> int:
        return self.recurrent_hidden_size + self.recurrent_bypass_dim + self.policy_block_embedding_dim

    def _fused_groups(self) -> list[str]:
        return [group for group in super()._fused_groups() if group not in self.recurrent_bypass_groups]

    def recurrent_contract(self) -> dict:
        # The actor's std vectors read no input; the critic has no std.
        contract = {"kind": RECURRENT_KIND, "hidden_size": self.recurrent_hidden_size,
                    "layers": self.recurrent_num_layers, "tbptt_steps": self.recurrent_sequence_length,
                    "bypass_groups": list(self.recurrent_bypass_groups),
                    "std": "none_state_independent_block_vector" if self.conditional_std_enabled else None,
                    "output_norm": None if self.recurrent_output_norm is None else "layer_norm_affine"}
        if self.policy_block_group is not None:
            contract["policy_block_embedding"] = "after_recurrence"
        return contract

    # -- memory --------------------------------------------------------------------------------------------------------
    def initial_state(self, count: int) -> tuple[Tensor, Tensor]:
        """Zero memory, (layers, count, hidden) h and c."""
        like = self.lstm.weight_ih_l0
        shape = (self.recurrent_num_layers, count, self.recurrent_hidden_size)
        return tuple(torch.zeros(shape, dtype=like.dtype, device=like.device) for _ in range(2))

    def ensure_memory(self, count: int) -> None:
        if self._memory is None:
            self._memory = self.initial_state(count)
        elif self._memory[0].shape[1] != count:
            raise ValueError("Recurrent lane count changed without an explicit memory reset")

    def get_hidden_state(self) -> tuple[Tensor, Tensor] | None:
        return self._memory

    def set_hidden_state(self, state) -> None:
        if (len(state) != 2 or state[0].shape != state[1].shape or state[0].ndim != 3
                or state[0].shape[0] != self.recurrent_num_layers or state[0].shape[2] != self.recurrent_hidden_size):
            raise ValueError(f"Invalid LSTM hidden/cell state shape: expected ({self.recurrent_num_layers}, lanes, "
                             f"{self.recurrent_hidden_size})")
        self._memory = tuple(state)

    def reset(self, dones: Tensor | None = None, hidden_state=None) -> None:
        if hidden_state is not None:
            if dones is not None:
                raise ValueError("Use restore_memory for selected lanes")
            self.set_hidden_state(hidden_state)
        elif self._memory is None:
            return
        elif dones is None:
            self._memory = self.initial_state(self._memory[0].shape[1])
        else:
            keep = ~dones.reshape(1, -1, 1).bool()
            self._memory = tuple(torch.where(keep, value, 0.0) for value in self._memory)

    def detach_hidden_state(self, dones: Tensor | None = None) -> None:
        if self._memory is not None:
            self._memory = tuple(value.detach() for value in self._memory)

    @torch.no_grad()
    def restore_memory(self, ids: Tensor, state) -> None:
        """Install (layers, len(ids), hidden) h and c into the lanes ``ids``."""
        if len(state) != 2 or any(value.shape != (self.recurrent_num_layers, len(ids), self.recurrent_hidden_size)
                                  for value in state):
            raise ValueError("Restored memory must hold the h and c of the selected lanes")
        # Copy-on-write: stored rollout starting states must not alias a later reset or restore.
        current = tuple(value.clone() for value in self._memory)
        for destination, source in zip(current, state):
            destination[:, ids] = source.detach().to(destination)
        self._memory = current

    # -- forward -------------------------------------------------------------------------------------------------------
    def _features(self, obs: TensorDict) -> Tensor:
        shape = tuple(obs.batch_size)
        fused = self._fused_features(obs.reshape(-1))
        return fused.reshape(*shape, fused.shape[-1])

    def _run_lstm(self, features: Tensor, state):
        # The high-pass runs the actor in eval(), but cuDNN must reserve its backward workspace when gradients are
        # enabled. A single LSTM layer without dropout has identical train/eval equations.
        training = self.lstm.training
        self.lstm.training = training or torch.is_grad_enabled()
        try:
            return self.lstm(features, state)
        finally:
            self.lstm.training = training

    def _recurrent_output(self, out: Tensor) -> Tensor:
        """The heads' view of the LSTM output h_t: LayerNorm(h_t), or h_t itself without the norm. The memory carried to
        the next step (h, c) is never normalized."""
        return out if self.recurrent_output_norm is None else self.recurrent_output_norm(out)

    def _head_latent(self, hidden: Tensor, obs: TensorDict) -> Tensor:
        parts = [hidden]
        parts += [obs[group].detach().to(hidden) for group in self.recurrent_bypass_groups]
        if self.block_embedding is not None:
            parts.append(self.block_embedding[self._policy_block_ids(obs)].to(hidden))
        return torch.cat(parts, -1) if len(parts) > 1 else hidden

    def _head_observations(self, obs: TensorDict, masks: Tensor) -> TensorDict:
        """The groups the heads read, unpadded to (steps, lanes) like the recurrent output."""
        keys = list(self.recurrent_bypass_groups)
        if self.policy_block_group is not None:
            keys.append(self.policy_block_group)
        steps = masks.T.nonzero(as_tuple=True)
        values = {key: unpad(obs[key], steps, len(masks)) for key in keys}
        lanes = steps[0].numel() // len(masks)
        return TensorDict(values, batch_size=[len(masks), lanes], device=masks.device)

    def _sequence_output(self, obs: TensorDict, masks: Tensor, hidden_state) -> Tensor:
        """The padded LSTM output (steps, trajectories, hidden) from the trajectories' saved starting memory."""
        if hidden_state is None:
            raise ValueError("Sequence updates require saved LSTM memory")
        if len(obs.batch_size) != 2 or obs.batch_size[0] > self.recurrent_sequence_length:
            raise ValueError(f"PPO LSTM sequences must have at most {self.recurrent_sequence_length} steps")
        # Featurize the valid steps only (padding rows carry no observation), with one index per layout and only the
        # groups this model fuses: every step's stored observation, as recorded at act time.
        index = masks.nonzero(as_tuple=True)
        valid = self._fused_features(obs.select(*self._fused_groups())[index])
        fused = valid.new_zeros(*masks.shape, valid.shape[-1])
        fused[index] = valid
        out, _ = self._run_lstm(fused, tuple(value.detach() for value in hidden_state))
        return self._recurrent_output(out)

    def get_latent(self, obs: TensorDict, masks: Tensor | None = None, hidden_state=None) -> Tensor:
        if masks is not None:
            out = self._sequence_output(obs, masks, hidden_state)
            steps = masks.T.nonzero(as_tuple=True)
            return self._head_latent(unpad(out, steps, len(masks)), self._head_observations(obs, masks))
        if len(obs.batch_size) != 1:
            raise ValueError("Rollout inference expects one observation per lane")
        if hidden_state is None:
            self.ensure_memory(obs.batch_size[0])
            state = self._memory
        else:
            state = hidden_state
        out, next_state = self._run_lstm(self._features(obs).unsqueeze(0), state)
        if hidden_state is None:
            self._memory = next_state
        return self._head_latent(self._recurrent_output(out.squeeze(0)), obs)

    def forward(self, obs: TensorDict, masks: Tensor | None = None, hidden_state=None,
                stochastic_output: bool = False) -> Tensor:
        latent = self.get_latent(obs, masks, hidden_state)
        head_obs = obs if masks is None else self._head_observations(obs, masks)
        mlp_output = self.mean_output(latent, head_obs)
        if self.distribution is None:
            return mlp_output
        if not stochastic_output:
            return self.distribution.deterministic_output(mlp_output)
        self.distribution.update(mlp_output, conditional_log_std=self._log_std(latent, head_obs))
        return self.distribution.sample()

    def policy_stats(self, obs):
        raise RuntimeError("A recurrent policy's statistics need its memory: use the sequence forward (masks and saved "
                           "memory), policy_stats_sequence or mean_step")

    def hidden_output(self, obs):
        raise RuntimeError("A recurrent critic's features come from its saved sequences (sequence_head)")

    def sequence_head(self, obs: TensorDict, masks: Tensor, hidden_state) -> tuple[Tensor, Tensor]:
        """A value head's final-linear input and output over padded sequences, (steps, lanes, .); no side effects."""
        latent = self.get_latent(obs, masks, hidden_state)
        layers = list(self.mlp)
        hidden = latent
        for layer in layers[:-1]:
            hidden = layer(hidden)
        return hidden, layers[-1](hidden)

    def mean_step(self, obs: TensorDict, state) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """One step of the policy mean from the memory ``state`` (the smoothness lanes' own, independent of the training
        lanes'): the deterministic action and the next memory; never advances the rollout memory."""
        out, next_state = self._run_lstm(self._features(obs).unsqueeze(0), state)
        mean = self.mean_output(self._head_latent(self._recurrent_output(out.squeeze(0)), obs), obs)
        return self.distribution.deterministic_output(mean), next_state

    def policy_stats_sequence(self, obs: TensorDict, hidden_state, valid: Tensor | None = None):
        """Mean and log std of (steps, lanes) observations from their starting memory, for the hand high-pass; never
        advances rollout memory. Steps where ``valid`` is false keep the previous memory and give a zero latent; the
        recurrence restarts its gradient every 16 steps."""
        latent = self.sequence_latent(obs, hidden_state, valid)
        return self.mean_output(latent, obs), self._log_std(latent, obs)

    def sequence_latent(self, obs: TensorDict, hidden_state, valid: Tensor | None = None) -> Tensor:
        """The heads' input over (steps, lanes) observations from their starting memory (policy_stats_sequence)."""
        features = self._features(obs)
        state = tuple(value.detach() for value in hidden_state)
        outputs = []
        for start in range(0, len(features), self.recurrent_sequence_length):
            state = tuple(value.detach() for value in state)
            end = min(start + self.recurrent_sequence_length, len(features))
            if valid is None:
                out, state = self._run_lstm(features[start:end], state)
                outputs.append(out)
            else:
                for step in range(start, end):
                    out, proposed = self._run_lstm(features[step:step + 1], state)
                    mask = valid[step].reshape(1, -1, 1)
                    state = tuple(torch.where(mask, new, old) for new, old in zip(proposed, state))
                    outputs.append(out)
        # The output norm once over all steps; an invalid step's output is zero (after the norm, which maps zero to its bias).
        out = self._recurrent_output(torch.cat(outputs))
        if valid is not None:
            out = torch.where(valid.reshape(len(features), -1, 1), out, 0.0)
        return self._head_latent(out, obs)


__all__ = ["RECURRENT_KIND", "RecurrentPointNetModel"]
