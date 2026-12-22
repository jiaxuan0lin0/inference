"""Continuation-pool frames of a recurrent policy: the physical frame paired with the actor's and the critic's memory
before observing it (the LSTM line, exp/aot-contact81-20261031 experiments/aot_contact81_r1only_r16e2/paired_memory.py),
burned in at the restore (burn_in.py, user 11-21).

The frame's memory is the one before its own observation: an ordinary frame is recorded in PPO's act, before env.step
(the memory before this act's observation); a terminal frame inside env.step (the reset finishing the episode), after
the simulator advanced (the memory after it). The frame stores the h/c at the START of its burn-in window (zero where
the window reaches the episode start) and the window's length; the pool row carries the window's inputs
(ContinuationStates' ``window``). A restored frame installs its physics at once; after PPO's reset of the finished lanes
(FunctionalGraspingPPO.paired_memory.apply_pending) the window is replayed through the current actor and critic from the
start memory and the result installed, and the restored frame's observation is then consumed once.

Each model has one memory stream per lane, shared by every SAPG block (the block identity enters the heads after the
recurrence, core/rl/model/recurrent.py): a frame restored into a lane of any block installs the memory that block would
have had along the frame's history.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from manipulation.tensor_checks import require

CAPTURE_CONTRACT = "pre_step_and_terminal_frames_with_their_burn_in_window_start_hc_and_length"
CODEC_KIND = "physics_lstm_window_start_memory_burned_in_at_restore"
WINDOW_LENGTH_KEY = "memory.window_length"


class PairedMemoryCodec:
    def __init__(self, physical, alg, num_envs: int):
        self.physical, self.alg = physical, alg
        self.physical_width = physical.width
        self.layout, self.columns = list(physical.layout), dict(physical.columns)
        self.width = physical.width
        self.models = (alg.actor, alg.critic)
        # Every environment is a training lane: the memory's lane index is the environment index.
        for role, model in zip(("actor", "critic"), self.models):
            model.ensure_memory(num_envs)
            for part in ("h", "c"):
                name = f"memory.{role}.{part}"
                end = self.width + model.recurrent_hidden_size
                self.layout.append((name, [1, model.recurrent_hidden_size], self.width, end))
                self.columns[name] = slice(self.width, end)
                self.width = end
        self.memory_width = self.width - self.physical_width
        physical.attach_memory(self.memory_width)
        self.layout.append((WINDOW_LENGTH_KEY, [], self.width, self.width + 1))
        self.columns[WINDOW_LENGTH_KEY] = slice(self.width, self.width + 1)
        self.width += 1
        # The recording lanes' window history and the replay (burn_in.BurnIn; bound by the pool) and their slot of
        # each environment.
        self.burn_in = None
        self.record_slot = None
        self.pending = []
        self._terminal_capture = False
        self.capture_counts = {"pre_step": 0, "terminal": 0}
        alg.paired_memory = self

    def __getattr__(self, key):
        return getattr(self.physical, key)

    @contextmanager
    def terminal_frames(self):
        """The simulator advanced; the live h/c now belong to its terminal frame."""
        if self._terminal_capture:
            raise RuntimeError("Nested terminal frame capture")
        self._terminal_capture = True
        try:
            yield
        finally:
            self._terminal_capture = False

    def capture(self, ids, into=None):
        """The frames of the recording lanes ``ids``: physics, the burn-in window's start memory and its length
        (``into``: ContinuationStateCodec.capture's ring destination)."""
        self.capture_counts["terminal" if self._terminal_capture else "pre_step"] += 1
        return self.physical.capture(ids, self.burn_in.frame_source(self.record_slot[ids], self._terminal_capture),
                                     into)

    def window_length(self, packed):
        """(rows,) int64 the burn-in window lengths of packed frames."""
        return packed[:, self.columns[WINDOW_LENGTH_KEY]].flatten().long()

    def restore(self, ids, packed, windows, lengths):
        """The physics now; the memory after PPO's done-reset (apply_pending): the windows (rows, length, width) replayed
        from the frames' start memory. ``lengths``: the window lengths on the host (the restore's one transfer)."""
        if packed.shape != (len(ids), self.width):
            raise ValueError("Invalid paired physics/LSTM frame")
        require(torch.isfinite(packed), ValueError, "Invalid paired physics/LSTM frame")
        self.physical.restore(ids, packed[:, :self.physical_width])
        memory = packed[:, self.physical_width:self.physical_width + self.memory_width].clone().detach()
        self.pending.append((ids.clone(), memory, windows, self.window_length(packed), lengths))

    @torch.no_grad()
    def apply_pending(self, obs):
        """Burn in every pending restore (``obs``: the training lanes' current observation, the restored frames') and
        install the memory into its lanes."""
        for ids, memory, windows, lengths, host_lengths in self.pending:
            states = self.burn_in.replay(ids, memory, windows, lengths, host_lengths, obs)
            for model, state in zip(self.models, states):
                model.restore_memory(ids, state)
        self.pending.clear()

    def state_dict(self):
        return {"kind": CODEC_KIND, "capture": CAPTURE_CONTRACT, "physical": self.physical.state_dict(),
                "layout": self.layout, "models": [model.recurrent_contract() for model in self.models],
                "burn_in": self.burn_in.contract()}

    def validate_state_dict(self, value):
        if value != self.state_dict():
            raise ValueError("Only burned-in paired-memory checkpoints of this model and window layout can resume")


__all__ = ["CAPTURE_CONTRACT", "CODEC_KIND", "PairedMemoryCodec", "WINDOW_LENGTH_KEY"]
