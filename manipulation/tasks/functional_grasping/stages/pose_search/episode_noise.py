"""The episode noise scale: an episode-level mixture of two exploration scales for the place search (gpt-6-astra round 57,
2026-10-20).

The joint-training investigation found a grasp family the mean policy completes but its stochastic rollouts never do
(logs/training/place_search_20261014/scripts/noise_curve.py, lane_collector.py: the verified-utility arm's 112 / 114 at
update 1000 verify ~70 % with mean actions and 0 % with the acting noise, so their only successes came from the
mean-action lanes that run kept outside PPO - no successful stochastic trajectory ever reached the policy update). The
deterministic successes cannot enter ordinary PPO (their behaviour is not the recorded Gaussian); instead every episode
draws a scale b, held for the episode, and the policy acts with latent actions u = mu(s) + b sigma(s) eps - strictly
stochastic at both scales, so successful reduced-noise trajectories enter PPO with their true likelihood.

b is EPISODE_NOISE_SCALES[0] with probability EPISODE_NOISE_PROBABILITIES[0], else EPISODE_NOISE_SCALES[1] - fixed
constants for every pair, independent of the target, the object, success and history, drawn at the reset only (a
counter-based hash of (seed, rank, environment index, that environment's episode count), on its own stream - no draw from
the action or reset streams), in every environment (all are PPO training lanes). The scale multiplies the actor's
std vector outside the networks (model/model.py): the actor never reads it, so it cannot condition its std on b and
cancel it; the critic reads log b (future exploration changes the value). PPO stores the group with every transition, so
the ratio's old and new likelihoods, the entropy and the KL are the actual b-scaled distribution's.
"""

from __future__ import annotations


import torch

EPISODE_NOISE_KEY = "episode_noise_scale"
EPISODE_NOISE_SCALES = (0.25, 1.0)
EPISODE_NOISE_PROBABILITIES = (0.25, 0.75)
EPISODE_NOISE_KIND = 'episode_level_two_scale_gaussian_noise_mixture'


def _signed(value: int) -> int:
    """A 64-bit constant as the signed integer torch's int64 holds."""
    return value - (1 << 64) if value >= (1 << 63) else value


_GOLDEN = _signed(0x9E3779B97F4A7C15)
_MIX_1 = _signed(0xBF58476D1CE4E5B9)
_MIX_2 = _signed(0x94D049BB133111EB)
# The hash's streams.
_STREAMS = (_signed(0x8EBC6AF09C88C6E3), _signed(0x589965CC75374CC3), _signed(0x1D8E4E27C47D124F))


def _mix(x: torch.Tensor) -> torch.Tensor:
    """A splitmix64-style finalizer on int64 tensors (wrapping arithmetic; the arithmetic shift still mixes every bit
    into the low bits)."""
    x = x + _GOLDEN
    x = (x ^ (x >> 30)) * _MIX_1
    x = (x ^ (x >> 27)) * _MIX_2
    return x ^ (x >> 31)


def episode_noise_contract() -> dict:
    """What the checkpoints record of the episode noise scale (the stream's seed is the run's environment seed)."""
    return {"kind": EPISODE_NOISE_KIND, "scales": list(EPISODE_NOISE_SCALES),
            "probabilities": list(EPISODE_NOISE_PROBABILITIES), "drawn": "at_reset_only_held_for_the_episode",
            "stream": "splitmix64_of_env_seed_rank_environment_episode_count_since_process_start",
            "action": "latent_mean_plus_scale_times_state_independent_std_times_standard_normal",
            "actor": "scale_multiplies_the_std_outside_the_network_never_an_input",
            "critic": "log_scale_projected_into_the_first_hidden_layer_zero_initialized",
            "likelihood": "stored_scale_old_and_new", "lanes": "every_environment_draws",
            "harvest": "scale_recorded_as_provenance_only"}


class EpisodeNoiseScales:
    """Per-environment episode noise scales (N,) and episode counts for ``num_envs`` environments."""

    def __init__(self, num_envs: int, device, *, seed: int, rank: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or isinstance(rank, bool) or not isinstance(rank, int) \
                or rank < 0:
            raise ValueError("The episode noise scales need an integer seed and a non-negative integer rank.")
        self.num_envs, self.device = int(num_envs), torch.device(device)
        self.seed, self.rank = int(seed), int(rank)
        self.scales = torch.ones(num_envs, device=device)
        self.episodes = torch.zeros(num_envs, dtype=torch.long, device=device)

    def draw(self, ids: torch.Tensor) -> None:
        """New scales for the environments ``ids`` (starting an episode): the hash's low 32 bits as a uniform u in [0, 1)
        (the finalizer's arithmetic shifts leave its high bits sign-correlated; its low bits are fully mixed),
        EPISODE_NOISE_SCALES[0] where u < EPISODE_NOISE_PROBABILITIES[0], else EPISODE_NOISE_SCALES[1]. Advances the
        environments' episode counts."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(-1)
        if not len(ids):
            return
        episodes = self.episodes[ids]
        key = _mix(_mix(_mix(torch.full_like(ids, self.seed) * _STREAMS[0] + self.rank) * _STREAMS[1] + ids)
                   * _STREAMS[2] + episodes)
        uniform = (key & 0xFFFFFFFF).to(torch.float64) / 4294967296.0
        scales = torch.where(uniform < EPISODE_NOISE_PROBABILITIES[0], EPISODE_NOISE_SCALES[0], EPISODE_NOISE_SCALES[1])
        self.scales[ids] = scales.to(self.scales.dtype)
        self.episodes[ids] = episodes + 1


__all__ = [
    "EPISODE_NOISE_KEY",
    "EPISODE_NOISE_KIND",
    "EPISODE_NOISE_PROBABILITIES",
    "EPISODE_NOISE_SCALES",
    "EpisodeNoiseScales",
    "episode_noise_contract",
]
