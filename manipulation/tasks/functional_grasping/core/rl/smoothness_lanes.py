"""The hand mean high-pass's smoothness lanes (owner's decision 2026-11-17): a small fixed set of noise-free lanes per
rank whose only use is the hand / wrist mean high-pass smoothness loss (core/rl/hand_command_smoothness.py).

On stochastic training lanes the mean requests' high-pass residual measures the mean's legitimate reaction to the
exploration noise (4-10 x the noise-free residual, 40-63 % of the windows over the tolerance), so the loss replays
trajectories of the policy mean instead. The smoothness lanes act with the actor's mean from their own memory - under
SAPG split equally over the blocks, each lane with its own block's identity (core/rl/sapg.BlockLayout; 12-07, before:
every lane the leader's), so the loss trains every block's mean - start every episode from the stage's original starts
at their target's current course difficulty (targets spread evenly over the lanes), and feed nothing else: they are
not in the PPO storage, the observation normalizers, the SAPG blocks' rows and statistics, the course's promotion rows
and hand calibrations, the target sampler, the balanced-failure statistics (a lane's failure pays its block's rate),
the continuation pools, the stop rules or any episode metric.

They are the last ``count`` environments of every rank: the training lanes keep the indices 0 .. first - 1, so a
training lane's storage index is its environment index. ``count`` is the loss's own need - it samples
``endpoints_per_minibatch`` (256) endpoint lanes per minibatch - capped at one eighth of the rank's environments (at
least one) for small runs.
"""
from __future__ import annotations

import torch
from rsl_rl.storage import RolloutStorage

SMOOTHNESS_LANES_KIND = "noise_free_mean_policy_lanes_for_the_hand_mean_highpass_only"
# A small run keeps at most this share of its environments for the loss (one eighth), at least one lane.
SMALL_RUN_DIVISOR = 8


def smoothness_lane_count(requested: int, num_envs: int) -> int:
    """The smoothness lanes of a rank with ``num_envs`` environments: the requested count, at most one eighth of the
    environments and at least one."""
    if type(requested) is not int or requested < 1:
        raise ValueError("hand_command_smoothness.lanes must be a positive integer")
    return min(requested, max(1, num_envs // SMALL_RUN_DIVISOR))


def training_lanes(env) -> torch.Tensor:
    """(num_envs,) bool: the environments that are PPO training lanes (every environment without smoothness lanes)."""
    lanes = getattr(env, "smoothness_lanes", None)
    if lanes is None:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    return ~lanes.mask


def training_ids(env, ids):
    """The training lanes among the environment indices ``ids`` (a slice, a sequence or an index tensor)."""
    lanes = getattr(env, "smoothness_lanes", None)
    if lanes is None:
        return ids
    if isinstance(ids, slice):
        ids = torch.arange(env.num_envs, device=lanes.mask.device)[ids]
    ids = torch.as_tensor(ids, device=lanes.mask.device)
    return ids[ids < lanes.first]


def training_episode_logs(log: dict, sums: dict, episode_length_s: float, last_dones: torch.Tensor,
                          term_names) -> None:
    """Isaac Lab's reward and termination episode logs of a reset, over the training lanes only (in place):
    ``Episode_Reward/<term>`` the mean of the training lanes' episode sums ``sums`` (their rows among the reset
    environments, read before the reset cleared them) per second of episode, absent when no training lane ended;
    ``Episode_Termination/<term>`` the share of the training lanes' last episodes ``last_dones`` (training lanes x
    terms) that the term ended."""
    for key, value in sums.items():
        name = "Episode_Reward/" + key
        if value.numel():
            log[name] = torch.mean(value) / episode_length_s
        else:
            log.pop(name, None)
    # 0-dim tensors: the float32 shares, read on the host once per update (episode_metrics.metric_totals).
    shares = last_dones.float().mean(dim=0)
    for index, name in enumerate(term_names):
        log["Episode_Termination/" + name] = shares[index]


class SmoothnessLanes:
    """The rank's smoothness lanes, installed into the algorithm and the environment during the runner's construction
    (before the SAPG layout, the high-pass and the stage's pools): the PPO storage keeps the training lanes only."""

    def __init__(self, env, alg, requested: int) -> None:
        count = smoothness_lane_count(requested, env.num_envs)
        if alg.actor.is_recurrent != alg.critic.is_recurrent or alg.rnd is not None or alg.symmetry is not None:
            raise ValueError("Smoothness lanes require PPO without RND or symmetry and a matching actor and critic")
        if env.num_envs - count < 2:
            raise ValueError("Need at least two training lanes in addition to the smoothness lanes")
        self.requested, self.count = requested, count
        # Training lanes 0 .. first - 1, smoothness lanes first .. num_envs - 1.
        self.first = env.num_envs - count
        self.training = slice(0, self.first)
        self.mask = torch.arange(env.num_envs, device=env.device) >= self.first
        self.lane_ids = torch.arange(self.first, env.num_envs, device=env.device)
        self.env, self.alg = env, alg
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        storage = alg.storage
        if storage.step:
            raise ValueError("Install the smoothness lanes before collecting a rollout")
        # Reinitialize the existing storage object in place: other objects keep references to it, and a replacement
        # would leave the whole original allocation alive next to the training lanes' buffer.
        RolloutStorage.__init__(storage, storage.training_type, self.first, storage.num_transitions_per_env,
                                storage.observations[0, : self.first], storage.actions_shape, storage.device)
        # A recurrent actor's memory of these lanes (one stream per lane, independent of the training lanes') and that
        # memory before the latest observation (the high-pass replays its windows from it).
        self.memory = alg.actor.initial_state(count) if alg.actor.is_recurrent else None
        self.prestate = None
        # The action terms' command filter states (core/control/command_filter.py), bound at the first read.
        self._command_channels = None
        env.smoothness_lanes = self
        alg.smoothness_lanes = self

    @torch.no_grad()
    def actions(self, obs, training_actions: torch.Tensor) -> torch.Tensor:
        """Every lane's stored-format action: the training lanes' sampled ``training_actions``, then the smoothness
        lanes' mean actions (the actor in eval mode, from their own memory, each lane's block id in ``obs``)."""
        actor = self.alg.actor
        training = actor.training
        actor.eval()
        try:
            lanes_obs = obs[self.first:]
            if self.memory is None:
                mean = actor(lanes_obs, stochastic_output=False)
            else:
                # The recurrence returns new tensors: the previous memory stays intact as this step's prestate.
                self.prestate = self.memory
                mean, self.memory = actor.mean_step(lanes_obs, self.memory)
        finally:
            actor.train(training)
        return torch.cat((training_actions, mean.to(training_actions.dtype)), dim=0)

    def command_state(self) -> torch.Tensor:
        """The lanes' command filter state before this step's requests (core/control/command_filter.py: the previous
        executed requests, at rest at an episode start, a restored frame's after a restore) in the hand mean high-pass's
        request columns: the hand's joint-target and feed-forward channels (22 + 22), then the FR3 arm's seven
        joint-speed channels (the floating base is unfiltered); (lanes, 44 [+ 7]), a copy (one concatenation)."""
        channels = self._command_channels
        if channels is None:
            manager = self.env.action_manager
            hand = manager.get_term("hand").command_filter
            channels = [hand.position, hand.feedforward]
            if hasattr(self.env.cfg.actions, "arm"):
                channels.append(manager.get_term("arm").command_filter.speed)
            self._command_channels = channels
        return torch.cat([value[self.first:] for value in channels], dim=-1)

    def reset_memory(self, dones: torch.Tensor) -> None:
        """A recurrent actor's smoothness-lane memory restarts with each lane's episode (``dones`` of every lane)."""
        if self.memory is not None:
            keep = ~dones[self.first:].reshape(1, -1, 1).bool()
            self.memory = tuple(torch.where(keep, value, 0.0) for value in self.memory)

    def target_slots(self, ids: torch.Tensor, sampled: torch.Tensor, target_count: int) -> torch.Tensor:
        """The target slots of a reset's environments ``ids``: the sampled ones for training lanes, a fixed slot per
        smoothness lane (spread evenly over the targets, offset by the rank) otherwise."""
        fixed = (ids - self.first + self.rank * self.count) % target_count
        return torch.where(self.mask[ids], fixed, sampled)

    def contract(self) -> dict:
        return {"kind": SMOOTHNESS_LANES_KIND, "lanes_per_rank": self.count, "requested_per_rank": self.requested,
                "cap": "at_most_one_eighth_of_the_rank_environments_at_least_one",
                "actions": "actor_mean_own_sapg_block_identity_lanes_split_equally_over_the_blocks_own_memory",
                "starts": "original_starts_at_the_target_current_course_difficulty_fixed_targets_spread_evenly",
                "feeds": "hand_command_smoothness_only"}


__all__ = ["SMALL_RUN_DIVISOR", "SMOOTHNESS_LANES_KIND", "SmoothnessLanes", "smoothness_lane_count",
           "training_episode_logs", "training_ids", "training_lanes"]
