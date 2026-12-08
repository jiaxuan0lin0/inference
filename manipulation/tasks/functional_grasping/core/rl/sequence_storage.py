"""Rollout storage for the recurrent actor and critic: 16-step truncated sequences and their saved starting memory.

Ported from the LSTM line (exp/aot-contact81-20261031, experiments/aot_contact81_r1only_r16e2/sequence_storage.py).
PPO reads memory only where a 16-step window starts and where an episode starts inside one; the storage keeps the exact
pre-observation actor and critic h/c at those places, including memory a continuation-pool restore installed.
"""
from __future__ import annotations

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

SEQUENCE_LENGTH = 16


def split_and_pad_trajectories(tensor, dones):
    """rsl_rl.utils.split_and_pad_trajectories with one scatter per tensor.

    Upstream splits every key into one tensor per trajectory and pads them with ``pad_sequence``: a copy kernel per
    trajectory. This writes each step straight to its (position, trajectory) slot instead: the same trajectories in the
    same lane-major order, zero padding, dtypes and masks, bitwise.
    """
    steps, lanes = dones.shape[:2]
    ends = dones.reshape(steps, lanes).transpose(0, 1) != 0
    ends[:, -1] = True
    counts = ends.sum(1)
    trajectory = (counts.cumsum(0) - counts)[:, None] + ends.cumsum(1) - ends.long()
    time = torch.arange(steps, device=dones.device)
    last_end = torch.where(ends, time, -1).cummax(1).values
    start = torch.cat((last_end.new_full((lanes, 1), -1), last_end[:, :-1]), 1) + 1
    total = int(counts.sum())
    flat = trajectory.flatten()
    lengths = torch.zeros(total, dtype=torch.long, device=dones.device).index_add_(0, flat, torch.ones_like(flat))
    masks = lengths > time[:, None]
    index = ((time - start).T, trajectory.T)

    def pad(value):
        padded = value.new_zeros((steps, total, *value.shape[2:]))
        padded[index] = value
        return padded

    if isinstance(tensor, TensorDict):
        return TensorDict({key: pad(value) for key, value in tensor.items()}, batch_size=[steps, total],
                          device=tensor.device), masks
    return pad(tensor), masks


def unpad(padded, steps, length):
    """rsl_rl.utils.unpad_trajectories for one tensor, given ``steps = masks.T.nonzero(as_tuple=True)``.

    Index tensors select the same elements in the same order as the boolean mask, without a host synchronization.
    """
    return padded.transpose(1, 0)[steps].view(-1, length, *padded.shape[2:]).transpose(1, 0)


def sequence_starts(dones):
    """(steps, lanes) flags of every trajectory start in a window: its first step and every step after a done."""
    starts = torch.ones_like(dones.reshape(dones.shape[:2]), dtype=torch.bool)
    starts[1:] = dones[:-1].reshape(starts[1:].shape).bool()
    return starts


class TruncatedRolloutStorage(RolloutStorage):
    """rsl_rl's storage with explicit 16-step sequence batches; installed by FunctionalGraspingPPO for recurrent models."""

    sequence_length = SEQUENCE_LENGTH

    def _save_hidden_states(self, hidden_states):
        # PPO only reads memory at the 16-step boundaries and after episode resets. Preserve the exact pre-observation
        # state at those locations, including nonzero h/c installed by continuation-pool restoration.
        if self.step == 0:
            self._memory_index = torch.full((self.num_transitions_per_env, self.num_envs), -1,
                                            device=self.device, dtype=torch.long)
            self._memory_pieces = [[], []]
            self._memory_rows = 0
            self.saved_hidden_state_a = self.saved_hidden_state_c = None
        ids = (torch.arange(self.num_envs, device=self.device) if self.step % self.sequence_length == 0
               else self.dones[self.step - 1].flatten().nonzero().flatten())
        if not len(ids):
            return
        self._memory_index[self.step, ids] = self._memory_rows + torch.arange(len(ids), device=self.device)
        self._memory_rows += len(ids)
        for pieces, state in zip(self._memory_pieces, hidden_states):
            if state is None:
                raise RuntimeError("Missing recurrent rollout starting states")
            pieces.append(tuple(value[:, ids].transpose(0, 1).contiguous().detach() for value in state))

    def prepare_memory(self):
        """Concatenate the saved starting states once per rollout (kept until the next rollout's first step)."""
        if self.saved_hidden_state_a is None:
            self.saved_hidden_state_a, self.saved_hidden_state_c = [
                tuple(torch.cat(values, 0) for values in zip(*pieces)) for pieces in self._memory_pieces]
            self._memory_pieces = None

    def start_states(self, times, lanes, dones):
        """Actor and critic h/c (layers, sequences, hidden) of the trajectories starting in the windows ``times`` x
        ``lanes`` (both (steps, n)), in split_and_pad_trajectories' lane-major order."""
        self.prepare_memory()
        start_lane, start_step = sequence_starts(dones).T.nonzero(as_tuple=True)
        rows = self._memory_index[times[start_step, start_lane], lanes[start_lane]]

        def memory(saved):
            if saved is None:
                raise RuntimeError("Missing recurrent rollout starting states")
            # Gather first: the rollout's h/c are inference tensors; the gathered copies are ordinary tensors.
            return tuple(value[rows].transpose(0, 1).contiguous().detach() for value in saved)

        return memory(self.saved_hidden_state_a), memory(self.saved_hidden_state_c)

    def window(self, start, lanes):
        """One stored 16-step window of the storage lanes ``lanes``: padded observations, masks and starting states."""
        length = self.sequence_length
        times = torch.arange(start, start + length, device=self.device)[:, None].expand(-1, len(lanes))
        obs = self.observations[times, lanes]
        dones = self.dones[times, lanes]
        padded, masks = split_and_pad_trajectories(obs, dones)
        return padded, masks, self.start_states(times, lanes, dones)

    def check_sequences(self, num_mini_batches):
        length, steps = self.sequence_length, self.num_transitions_per_env
        if steps % length:
            raise ValueError("Rollout length must be divisible by the 16-step truncation length")
        chunks = self.num_envs * (steps // length)
        if not 0 < num_mini_batches <= chunks:
            raise ValueError("Each recurrent minibatch needs at least one sequence")
        return chunks

    def recurrent_mini_batch_generator(self, num_mini_batches, num_epochs=8):
        length, envs = self.sequence_length, self.num_envs
        chunks = self.check_sequences(num_mini_batches)
        self.prepare_memory()
        for _ in range(num_epochs):
            order = torch.randperm(chunks, device=self.device)
            for chosen in torch.tensor_split(order, num_mini_batches):
                lanes = chosen % envs
                times = (chosen // envs * length)[None] + torch.arange(length, device=self.device)[:, None]
                observations = self.observations[times, lanes]
                dones = self.dones[times, lanes]
                padded, masks = split_and_pad_trajectories(observations, dones)
                yield RolloutStorage.Batch(
                    observations=padded, actions=self.actions[times, lanes], values=self.values[times, lanes],
                    advantages=self.advantages[times, lanes], returns=self.returns[times, lanes],
                    old_actions_log_prob=self.actions_log_prob[times, lanes],
                    old_distribution_params=tuple(p[times, lanes] for p in self.distribution_params),
                    hidden_states=self.start_states(times, lanes, dones), masks=masks)


__all__ = ["SEQUENCE_LENGTH", "TruncatedRolloutStorage", "sequence_starts", "split_and_pad_trajectories", "unpad"]
