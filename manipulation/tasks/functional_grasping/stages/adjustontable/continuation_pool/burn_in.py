"""Burn-in of a restored continuation-pool frame's LSTM memory (user 11-21; K = 16 steps).

A pool row is restored up to ~100 PPO updates after its capture, so the actor's and the critic's memory paired with its
frame (paired_memory.py) was written by older weights. Instead of installing that memory, a frame carries

* the actor's and the critic's h/c at the START of its burn-in window - zero when the window reaches the episode start
  (then the replay is exact), else the h/c a rollout boundary stored;
* the window's per-step network inputs: every observation consumed from the window start up to the frame (the frame's
  own observation excluded - the pre-observation pairing of paired_memory.py defines the window's end), at least
  ``steps`` = K of them where the episode is that long: the window starts at the latest rollout boundary at or before
  t - K, so it holds K .. K + C - 1 steps (C = the rollout length), padded to K + C - 1 with a length column.

At a restore the window is replayed through the CURRENT actor and critic (their running normalizers as they are, no
update) from the stored start memory - one packed LSTM call per model and reset - and the result is installed where
PPO's done-reset left zeros (FunctionalGraspingPPO.paired_memory.apply_pending). The SAPG block enters after the
recurrence (core/rl/model/recurrent.py), so the replay is block-independent.

The stored inputs are what the two models fuse into their LSTMs (``_fused_groups()``, so a group added to either model
is stored without a change here), as the rollout storage holds them at act time (raw, before normalization):

* each group once, with the union of the columns either model reads (the critic's column selections of the actor's
  measured groups are part of the actor's full groups);
* the episode-constant per-target columns are not stored: the frozen object shape (STATIC_GROUPS) and the target
  condition of every policy-layout group (the object index and the final grasp target). The replay takes them from the
  restored episode's own observation - the restore installed the same target, object and final target;
* a group with a compact form (COMPACT_PROVIDERS) stores its few inputs instead and is recomputed at the replay by the
  same batched kernels, bit for bit: the actor's hand-object token snapshot (275 columns) from the measured hand joints,
  palm pose and perceived object pose (36 columns) and the restored environment's object registration (a critic's
  simulated copy of the snapshot from the simulated joints and poses alike).

The recording lanes (the pool's record slots) keep a device ring of their last D = K + C - 1 + hold + 1 input rows (a
frame's window is decided ``hold`` steps after its capture, ContinuationPool._record_frames), the h/c of their last
ceil((K + C) / C) rollout boundaries, and each lane's best frame's window: its steps are copied out of the ring as they
leave it. No step loops over lanes, steps or groups; the per-step work is a fixed handful of launches and no host
synchronization.
"""
from __future__ import annotations

import copy
import math

import torch
from tensordict import TensorDict
from torch.nn.utils.rnn import pack_padded_sequence

from manipulation.tasks.functional_grasping.core.mdp.observations import FINAL_GRASP_TARGET_CONDITION_DIM
from manipulation.tensor_rows import fill_rows

# Groups constant per object (the frozen object shape): rebuilt from the restored episode's observation.
STATIC_GROUPS = ("object_shape",)
REPLAY = "packed_lstm_of_the_current_actor_and_critic_from_the_window_start_hc_normalizers_frozen_one_call_per_reset"


def observation_term(env, group: str):
    """The (single) observation term configuration of ``group`` (its ``func``: the term instance)."""
    (term,) = env.observation_manager._group_obs_term_cfgs[group]
    return term


class GeometryInputs:
    """The compact form of a hand-object token snapshot group (core/mdp/hand_object_geometry.py: the actor's
    ``hand_object_geometry``; a term with ``measured=False`` - a critic's simulated copy - likewise): its forward
    kinematics' inputs - the readings of the hand joints the keypoint chains turn, the palm pose and the object pose
    (the sensor model's measured or simulated state, the reads the term made) - recomputed into the 275-column snapshot
    by the term's own two kernels (the links' forward kinematics, the snapshot) with the restored environment's object
    registration."""

    def __init__(self, env, group: str):
        from manipulation.tasks.functional_grasping.core.sensing.hand_kinematics import HandLinkKinematics

        cfg = observation_term(env, group)
        self.term = cfg.func
        self.measured = bool((cfg.params or {}).get("measured", True))
        source = "measured_hand_joints_palm_pose_perceived_object_pose" if self.measured else \
            "simulated_hand_joints_palm_pose_object_pose"
        self.NAME = f"{source}_fk_and_snapshot_kernels"
        kinematics = self.term.kinematics
        if not isinstance(kinematics, HandLinkKinematics):
            raise TypeError(f"{group!r} has no hand-link forward kinematics")
        self.joints = torch.unique(kinematics._joint[kinematics._joint >= 0]).long()
        self.joint_count = int(env.scene["robot"].num_joints)
        self.width = len(self.joints) + 14
        # The replay's own kinematics: the term's chain tables, an output buffer per call.
        self.kinematics = copy.copy(kinematics)
        if kinematics.device.type == "cuda":
            from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
            from manipulation.tasks.functional_grasping.core.sensing.hand_kinematics import _link_poses

            self.kinematics._launch = CachedLaunch(_link_poses, kinematics.device)

    def capture(self, ids: torch.Tensor) -> torch.Tensor:
        """(len(ids), width) the inputs the term's last call read (the sensor model's cached readings of this step)."""
        sensors = self.term._sensors
        state = sensors.robot_state(self.measured)
        return torch.cat((state.joint_pos[:, self.joints], state.palm_pose_w, sensors.object_pose_w(self.measured)),
                         -1)[ids]

    def rebuild(self, inputs: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        """(M, 275) the snapshot of stored inputs (M, width), registered as the environments ``env_ids`` (M,)."""
        from manipulation.tasks.functional_grasping.shape.point_tokens import SNAPSHOT_WIDTH, launch_snapshot

        rows, count = len(inputs), len(self.joints)
        joint_pos = inputs.new_zeros(rows, self.joint_count)
        joint_pos[:, self.joints] = inputs[:, :count]
        kinematics = self.kinematics
        kinematics.out = inputs.new_zeros(rows, len(kinematics.links), 7)
        body = kinematics(joint_pos, inputs[:, count:count + 7])
        out = inputs.new_zeros(rows, SNAPSHOT_WIDTH)
        term = self.term
        launch_snapshot(body, inputs[:, count + 7:count + 14].contiguous(), term._registration[env_ids].contiguous(),
                        term._keypoint_body, term._keypoint_offset, term._palm_body, term.tokens, out)
        return out


# The token snapshot groups a model's attention readout reads: the actor's measured one; a critic's simulated copy.
COMPACT_GROUPS = {"hand_object_geometry": GeometryInputs, "hand_object_geometry_true": GeometryInputs}


def _compact_providers():
    return dict(COMPACT_GROUPS)


class BurnInLayout:
    """Which columns of which observation groups one window step stores, and how a replay rebuilds every group the two
    models fuse (module docstring). ``obs``: a TensorDict of the observation groups (any batch)."""

    def __init__(self, models, obs, env=None, providers=None):
        providers = _compact_providers() if providers is None else providers
        self.groups: list[str] = []
        read: dict[str, set] = {}
        static: dict[str, set] = {}
        self.compact = {}
        for model in models:
            policy_layout = {model.policy_group, *model.normalized_selections}
            for group in model._fused_groups():
                width = int(obs[group].shape[-1])
                if group not in read:
                    self.groups.append(group)
                    read[group], static[group] = set(), set()
                if group == model.attention_group and group in providers:
                    self.compact.setdefault(group, None)
                    continue
                ranges = model.column_selections.get(group, ((0, width),))
                columns = {column for start, end in ranges for column in range(start, end)}
                if group == model.policy_group:
                    columns.discard(model.object_index_column)
                read[group] |= columns
                if group in STATIC_GROUPS:
                    static[group] |= set(range(width))
                if group in policy_layout:
                    start = model.object_index_column
                    static[group] |= set(range(start, start + FINAL_GRASP_TARGET_CONDITION_DIM))
        self.widths = {group: int(obs[group].shape[-1]) for group in self.groups}
        device = next(iter(obs.values())).device
        # The window row: every stored group's stored columns (groups in model order, columns ascending), then the
        # compact groups' inputs.
        self.stored, self.static = {}, {}
        offset = 0
        for group in self.groups:
            if group in self.compact:
                continue
            self.stored[group] = sorted(read[group] - static[group])
            self.static[group] = sorted(read[group] & static[group])
            offset += len(self.stored[group])
        self.stored_width = offset
        self.compact_offsets = {}
        for group in self.compact:
            provider = providers[group](env, group)
            self.compact[group] = provider
            self.compact_offsets[group] = (offset, offset + provider.width)
            offset += provider.width
        self.width = offset
        self.static_width = sum(len(columns) for columns in self.static.values())
        # Capture: one concatenation of the stored groups' tensors, one gather of their stored columns.
        self.stored_groups = [group for group in self.stored if self.stored[group]]
        bases, base = {}, 0
        for group in self.stored_groups:
            bases[group] = base
            base += self.widths[group]
        self.capture_columns = torch.tensor([bases[group] + column for group in self.stored_groups
                                             for column in self.stored[group]], dtype=torch.long, device=device)
        self.static_groups = [group for group in self.static if self.static[group]]
        self.static_columns = {group: torch.tensor(self.static[group], dtype=torch.long, device=device)
                               for group in self.static_groups}
        # Replay: every non-compact group's full width from [window row | static row | 0] by one index.
        zero = self.width + self.static_width
        index, stored_at, static_at = [], 0, self.width
        offsets = {}
        for group in self.stored:
            source = torch.full((self.widths[group],), zero, dtype=torch.long)
            stored = torch.tensor(self.stored[group], dtype=torch.long)
            source[stored] = stored_at + torch.arange(len(stored))
            stored_at += len(stored)
            static_columns = torch.tensor(self.static[group], dtype=torch.long)
            source[static_columns] = static_at + torch.arange(len(static_columns))
            static_at += len(static_columns)
            offsets[group] = (sum(len(piece) for piece in index), sum(len(piece) for piece in index) + len(source))
            index.append(source)
        self.replay_index = torch.cat(index).to(device) if index else torch.zeros(0, dtype=torch.long, device=device)
        self.replay_offsets = offsets

    def capture(self, obs, ids: torch.Tensor) -> torch.Tensor:
        """(len(ids), width) one step's window row of the lanes ``ids`` from the observation PPO stores (``obs``)."""
        pieces = []
        if self.stored_groups:
            stored = torch.cat([obs[group] for group in self.stored_groups], -1)
            pieces.append(stored[ids[:, None], self.capture_columns[None, :]])
        pieces += [provider.capture(ids) for provider in self.compact.values()]
        return torch.cat(pieces, -1) if len(pieces) > 1 else pieces[0]

    def static_rows(self, obs, ids: torch.Tensor) -> torch.Tensor:
        """(len(ids), static_width) the episode-constant columns of the lanes' current observation."""
        if not self.static_groups:
            return torch.zeros(len(ids), 0, device=ids.device)
        return torch.cat([obs[group][ids][:, self.static_columns[group]] for group in self.static_groups], -1)

    def groups_of(self, rows: torch.Tensor, static: torch.Tensor, env_ids: torch.Tensor) -> TensorDict:
        """Every fused group (M rows) from window rows (M, width), static rows (M, static_width) and the rows'
        environments (the compact groups' registration)."""
        source = torch.cat((rows, static, rows.new_zeros(len(rows), 1)), -1)
        full = source[:, self.replay_index]
        values = {group: full[:, start:end] for group, (start, end) in self.replay_offsets.items()}
        for group, provider in self.compact.items():
            start, end = self.compact_offsets[group]
            values[group] = provider.rebuild(rows[:, start:end].contiguous(), env_ids)
        return TensorDict(values, batch_size=[len(rows)], device=rows.device)

    def contract(self) -> dict:
        return {"groups": {group: {"width": self.widths[group],
                                   "stored": len(self.stored.get(group, ())), "static": len(self.static.get(group, ())),
                                   "compact": None if group not in self.compact else self.compact[group].NAME}
                           for group in self.groups},
                "row_width": self.width, "static": "object_shape_and_policy_layout_target_condition_from_the_restored_"
                                                  "episodes_observation"}


class BurnIn:
    """The recording lanes' window history and the replay (module docstring). ``models``: the actor and the critic;
    ``lanes``: the recording lanes' environment ids (slot = position); ``steps``: K; ``cadence``: the rollout length C;
    ``hold``: the pool's endpoint hold in control steps."""

    def __init__(self, models, obs, lanes: torch.Tensor, *, steps: int, cadence: int, hold: int, env=None,
                 providers=None):
        self.models = tuple(models)
        self.layout = BurnInLayout(self.models, obs, env, providers)
        self.steps, self.cadence, self.hold = int(steps), int(cadence), int(hold)
        self.length = self.steps + self.cadence - 1
        self.depth = self.length + self.hold + 1
        self.boundaries = -(-(self.steps + self.cadence) // self.cadence)
        self.lanes = lanes
        self.device = lanes.device
        count = len(lanes) + 1                              # the last slot: a dummy row
        self.memory_width = sum(2 * model.recurrent_hidden_size for model in self.models)
        zeros = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=self.device)  # noqa: E731
        self.inputs = zeros(self.depth, count, self.layout.width)
        self.snapshots = zeros(self.boundaries, count, self.memory_width)
        self.snapshot_steps = [None] * self.boundaries
        self.boundary = 0
        self.episode_start = zeros(count, dtype=torch.long)
        self.best_start = zeros(count, dtype=torch.long)
        self.best_length = zeros(count, dtype=torch.long)
        self.best_inputs = zeros(count, self.length, self.layout.width)
        self._lane_rows = torch.arange(count, device=self.device)
        self._positions = torch.arange(self.length, device=self.device)
        # The global index of the latest observation pushed (one per act; -1 before the first).
        self.step = -1

    @property
    def window_shape(self) -> tuple[int, int]:
        return (self.length, self.layout.width)

    def nbytes(self) -> dict[str, int]:
        return {"ring": self.inputs.numel() * 4, "boundary_hc": self.snapshots.numel() * 4,
                "best_windows": self.best_inputs.numel() * 4}

    # -- recording ------------------------------------------------------------------------------------------------------
    def begin_step(self, hidden_states, boundary: bool) -> None:
        """An act's observation is next: at a rollout boundary keep the lanes' pre-observation h/c."""
        self.step += 1
        if boundary:
            slot = self.boundary % self.boundaries
            self.snapshots[slot, :len(self.lanes)] = torch.cat(
                [value[0, self.lanes] for state in hidden_states for value in state], -1)
            self.snapshot_steps[slot] = self.step
            self.boundary += 1

    def push(self, obs) -> None:
        """This act's observation into the ring; the step leaving the ring goes to each lane's best window first."""
        slot = self.step % self.depth
        evicted = self.step - self.depth
        if evicted >= 0:
            position = evicted - self.best_start
            inside = (self.best_length > 0) & (position >= 0) & (position < self.best_length)
            rows = torch.where(inside, self._lane_rows, len(self.lanes))
            self.best_inputs[rows, position.clamp(0, self.length - 1)] = self.inputs[slot]
        self.inputs[slot, :len(self.lanes)] = self.layout.capture(obs, self.lanes)

    def frame_source(self, slots: torch.Tensor, terminal: bool) -> tuple:
        """The frames of the lanes ``slots`` as the codec's capture reads them (state_gather MEMORY / WINDOW columns):
        (slots, the boundary snapshots, the latest usable snapshot's slot - -1: none - and its step, the lanes' episode
        starts, the frame index) for a pre-step frame (its memory before this act's observation) or a terminal one
        (after it); frame_memory evaluates the same in torch. The snapshot is chosen on the host (its steps are host
        ints)."""
        frame = self.step + int(terminal)
        latest = (-1, 0)
        for slot, step in enumerate(self.snapshot_steps):
            if step is not None and step <= frame - self.steps and (latest[0] < 0 or step > latest[1]):
                latest = (slot, step)
        return slots, self.snapshots, latest[0], latest[1], self.episode_start, frame

    def frame_memory(self, slots: torch.Tensor, terminal: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """The window start h/c (k, memory_width) and the window length (k,) of frames of the lanes ``slots``: a
        pre-step frame (its memory before this act's observation) or a terminal one (after it) - frame_source's
        columns."""
        _, _, slot, step, _, frame = self.frame_source(slots, terminal)
        start = self.episode_start[slots]
        if slot < 0:
            return start.new_zeros(len(slots), self.memory_width, dtype=torch.float32), frame - start
        memory = torch.where((start >= step)[:, None], 0.0, self.snapshots[slot, slots])
        return memory, frame - start.clamp_min(step)

    def adopt(self, slots: torch.Tensor, better: torch.Tensor, frame_step: torch.Tensor, length: torch.Tensor) -> None:
        """A lane's new best frame (decided ``hold`` steps after its capture): its window, still whole in the ring."""
        self.best_start[slots] = torch.where(better, frame_step - length, self.best_start[slots])
        self.best_length[slots] = torch.where(better, length, self.best_length[slots])

    def begin_episodes(self, slots: torch.Tensor) -> None:
        """The lanes' next observation starts an episode (at a reset, after the ending episode's recordings)."""
        fill_rows(self.episode_start, slots, self.step + 1)
        fill_rows(self.best_length, slots, 0)

    def windows(self, slots: torch.Tensor, length: torch.Tensor, best: torch.Tensor) -> torch.Tensor:
        """(k, length, width) the windows of terminal frames (``best`` false: the window ends after this act's
        observation) or of the lanes' best frames, zero beyond each length."""
        end = torch.where(best, self.best_start[slots] + self.best_length[slots], self.step + 1)
        steps = (end - length)[:, None] + self._positions[None]
        ring = self.inputs[steps % self.depth, slots[:, None]]
        kept = self.best_inputs[slots[:, None], (steps - self.best_start[slots][:, None]).clamp(0, self.length - 1)]
        window = torch.where((steps > self.step - self.depth)[..., None], ring, kept)
        return torch.where((self._positions[None] < length[:, None])[..., None], window, 0.0)

    # -- replay ---------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def replay(self, ids: torch.Tensor, memory: torch.Tensor, windows: torch.Tensor, lengths: torch.Tensor,
               host_lengths: torch.Tensor, obs) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The (h, c) of each model after the windows (n, length, width) of the lanes ``ids``, from their start memory
        (n, memory_width), through the current networks: one packed LSTM call per model. ``lengths`` (n,) on the
        device and ``host_lengths`` (n,) the same values on the host (the restore's one transfer); ``obs`` the lanes'
        current (restore frame) observation, the source of the episode-constant columns."""
        count = len(ids)
        total = int(host_lengths.sum())
        lanes = torch.arange(count, device=ids.device)
        lane = torch.repeat_interleave(lanes, lengths, output_size=total)
        position = torch.arange(total, device=ids.device) - torch.repeat_interleave(
            torch.cumsum(lengths, 0) - lengths, lengths, output_size=total)
        rows = windows[lane, position]
        groups = self.layout.groups_of(rows, self.layout.static_rows(obs, ids)[lane], ids[lane])
        # Lanes by descending length (stable, the same order on the host and the device): a packed batch.
        order = torch.sort(lengths, descending=True, stable=True).indices
        inverse = torch.empty_like(order)
        inverse[order] = lanes
        sorted_lengths = torch.sort(host_lengths.long(), descending=True, stable=True).values
        states, start = [], 0
        for model in self.models:
            width = model.recurrent_hidden_size
            initial = tuple(memory[order, start + k * width:start + (k + 1) * width].unsqueeze(0).contiguous()
                            for k in range(2))
            start += 2 * width
            features = model._fused_features(groups.select(*model._fused_groups()))
            padded = features.new_zeros(self.length, count, features.shape[-1])
            padded[position, inverse[lane]] = features
            packed = pack_padded_sequence(padded[:int(sorted_lengths[0])], sorted_lengths, enforce_sorted=True)
            _, (h, c) = model._run_lstm(packed, initial)
            states.append((h[:, inverse].contiguous(), c[:, inverse].contiguous()))
        return states

    def contract(self) -> dict:
        return {"steps": self.steps, "window": f"latest_rollout_boundary_at_or_before_t_minus_{self.steps}_or_the_"
                                               f"episode_start_{self.steps}_to_{self.length}_steps",
                "max_length": self.length, "boundary_cadence": self.cadence,
                "start_memory": "boundary_hc_or_zero_at_the_episode_start", "replay": REPLAY,
                "inputs": self.layout.contract()}


__all__ = ["BurnIn", "BurnInLayout", "COMPACT_GROUPS", "GeometryInputs", "REPLAY", "STATIC_GROUPS", "observation_term"]
