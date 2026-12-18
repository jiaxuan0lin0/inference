"""D2 actor (2026-11-07): PPO samples the palm command and one NET drive per hand joint; a private split head's load
estimate and the analytic split (core/rl/split_head.py; rule B and the fixed unit since 12-12) turn each net drive into
the joint-target and feed-forward commands the environment executes.

Stored policy action (50 floating / 51 FR3 arm, the environment's action width): the sampled latents (palm translation
3 and rotation 3, or the arm's 7 joint-speed latents; then the 22 net-drive latents b_v), then the 22 load estimates lam
in (0, 1) (deterministic, detached). PPO's likelihood, entropy and KL use the sampled latents only
(D2NetSqrtGaussianDistribution: the latent Gaussian's, the clipped net drives and arm latents scored unclipped); the load
estimates never enter them, and the split head's parameters are outside PPO's optimizer (core/rl/ppo.py). The
environment receives its usual action format ``[base, u_q 22, u_f 22]`` (env_actions; the commands are in [-1, 1], where
the environment's clip is the identity), so the action term, its two accumulators and their meanings are unchanged: the
split happens inside the actor from real-readable inputs (the hand_split group), not in the environment.

The force heads (``force_heads``, the split redesign 12-12; off by default): two terms added to the 22 net drives' MEAN,
nothing else sampled - with ``f`` the held feed-forward and ``F`` its bound in increments, ``q`` the joint reading:

* the grip scale: ``c = clip(g f / max(1, |f|_inf), -F - f, F - f)`` per joint, ``g = tanh(.)`` one scalar - every
  joint's held feed-forward grows or shrinks in proportion (the held pattern as a whole), a joint at its rated torque
  stops alone;
* per finger a force ``a_i`` [N per step, palm frame] at its pad: ``b_i = J_pad,i(q)^T a_i`` over the torque of one
  increment, the finger's whole term scaled so that no joint exceeds one increment - the outermost phalanx presses,
  every joint of the finger carries its lever arm's share (core/control/pad_jacobian.py).

Their last layer starts at zero (the actor then equals the one without them) and their construction leaves the random
stream untouched.

Why sequential sampling (design discussion 11-07, c15_root/d2gain.txt; then with the sqrt map g): with per-dimension
noise on (u_q, u_f) and mu = g^-1(m_v +- m_n), the split pushed one command to the diamond edge on 4.5-6 % of
joint-steps and the gain d mu / d h_v exceeded 10 on 7-9 % of them (p99 ~1.6e4); here PPO's gain on the net latent is 1
everywhere and the exploration noise goes to the channel that owns the drive (free: q*, loaded: tau_ff).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from rsl_rl.modules import GaussianDistribution
from tensordict import TensorDict
from torch import Tensor, nn
from torch.distributions import Normal

from ..sequence_storage import unpad
from ..split_head import HEAD_FEATURES, SplitHead, SplitHeadConfig, split_commands, split_features
from .action_distribution import SqrtGaussianDistribution, normal_sample
from .action_mapping import ActionLayout, _log_one_plus_squared_norm, action_layout, action_layout_of_width
from .recurrent import RecurrentPointNetModel

D2_ACTION_DISTRIBUTION_ID = "d2_net_clipped_scalar_gaussian"
D2_HAND_JOINTS = 22
# The floating hand's widths; the FR3-mounted hand samples 29 latents (7 arm joints, 22 net drives) and stores 51.
D2_GAUSSIAN_DIM = 28
D2_ACTION_DIM = D2_GAUSSIAN_DIM + D2_HAND_JOINTS


def d2_group_sizes(layout: ActionLayout) -> tuple[int, ...]:
    """The sampled latents' action groups: the base groups, then one per hand net drive."""
    return layout.base_groups + (1,) * D2_HAND_JOINTS
# The net latent's initial std when none is configured (the recipe's is agent.actor.distribution_cfg.net_init_std): since
# 12-12 the net drive is clip(b_v), one increment of the static drive per unit.
D2_NET_INIT_STD = 0.35 / math.sqrt(2.0)
# The force heads' outputs: the grip scale, then one palm-frame force per finger.
FORCE_FINGERS = 5
FORCE_HEAD_DIM = 1 + 3 * FORCE_FINGERS
SPLIT_GROUP = "hand_split"
TEACHER_GROUP = "split_teacher"


def d2_log_abs_det_jacobian(latent: Tensor) -> Tensor:
    """log|det| of the action map of the sampled latents per action group: 28 (the floating palm's 2 sqrt balls, then 22
    clipped net drives: zero) or 29 (7 arm joints and 22 net drives, all clipped: zero)."""
    width = latent.shape[-1]
    if width == 28:
        translation = -2.5 * _log_one_plus_squared_norm(latent[..., :3])
        rotation = -2.5 * _log_one_plus_squared_norm(latent[..., 3:6])
        return torch.cat((translation.unsqueeze(-1), rotation.unsqueeze(-1), torch.zeros_like(latent[..., 6:])), dim=-1)
    if width == 29:
        return torch.zeros_like(latent)
    raise ValueError(f"The D2 sampled latent has 28 (floating) or 29 (FR3 arm) dimensions; got {width}.")


class D2NetSqrtGaussianDistribution(SqrtGaussianDistribution):
    """The Gaussian over the sampled latents (28 floating / 29 FR3 arm), every one-dimensional latent clipped to [-1, 1]
    by its command (the class keeps its name; the sqrt map until 12-11); the stored action appends the 22 load
    estimates."""

    # Recorded by the shared checkpoint contract (shared.action).
    CONTRACT_ID = D2_ACTION_DISTRIBUTION_ID
    ENTROPY_CONTRACT = "plain_latent_gaussian_entropy_of_the_clipped_latents_sqrt_ball_entropy_of_a_floating_palm"

    def __init__(self, output_dim: int, init_std: float = 0.35, net_init_std: float = D2_NET_INIT_STD,
                 entropy_quadrature_points: int = 128, entropy_quadrature_chunk_size: int = 8) -> None:
        self.layout = action_layout_of_width(output_dim)
        if output_dim != self.layout.position_dim:
            raise ValueError(f"The D2 distribution samples {self.layout.position_dim} latents; got {output_dim}.")
        for name, value in (("init_std", init_std), ("net_init_std", net_init_std)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if isinstance(entropy_quadrature_points, bool) or not isinstance(entropy_quadrature_points, int) \
                or entropy_quadrature_points < 32:
            raise ValueError("entropy_quadrature_points must be an integer of at least 32.")
        GaussianDistribution.__init__(self, output_dim, init_std=init_std, std_type="log")
        with torch.no_grad():
            self.log_std_param[self.layout.base_dim:] = math.log(net_init_std)
        # The configured net-drive init std (the split contract records it; agent.actor.distribution_cfg.net_init_std).
        self.net_init_std = float(net_init_std)
        self.entropy_quadrature_points = entropy_quadrature_points
        self.entropy_quadrature_chunk_size = int(entropy_quadrature_chunk_size)
        self.register_buffer("action_group_sizes", torch.tensor(d2_group_sizes(self.layout), dtype=torch.int64))
        nodes, weights = np.polynomial.legendre.leggauss(entropy_quadrature_points)
        self.register_buffer("_entropy_nodes", torch.from_numpy(nodes), persistent=False)
        self.register_buffer("_entropy_weights", torch.from_numpy(weights), persistent=False)
        self._load: Tensor | None = None

    @property
    def gaussian_dim(self) -> int:
        return self.layout.position_dim

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        key = prefix + "action_group_sizes"
        groups = state_dict.get(key)
        expected = torch.tensor(d2_group_sizes(self.layout), dtype=torch.int64)
        if not (isinstance(groups, torch.Tensor) and groups.dtype == expected.dtype and groups.shape == expected.shape
                and torch.equal(groups.detach().cpu(), expected)):
            error_msgs.append(f"{key}: checkpoint must contain the D2 net-drive action group contract "
                              f"{expected.tolist()}; other policies cannot be loaded.")
            return
        GaussianDistribution._load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys,
                                                   unexpected_keys, error_msgs)

    def transform_actions(self, latent_actions: Tensor) -> Tensor:
        raise RuntimeError("D2 actions reach the environment through the actor's env_actions (the split needs state).")

    def log_abs_det_jacobian(self, latent_actions: Tensor) -> Tensor:
        return d2_log_abs_det_jacobian(latent_actions[..., :self.layout.position_dim])

    def update(self, mlp_output: Tensor, *, conditional_log_std: Tensor | None = None, load: Tensor | None = None) -> None:
        if conditional_log_std is None:
            GaussianDistribution.update(self, mlp_output)
        else:
            if conditional_log_std.shape != mlp_output.shape:
                raise ValueError("Conditional log std must have the same shape as the mean")
            self._distribution = Normal(mlp_output, conditional_log_std.exp())
        self._load = load

    def sample(self) -> Tensor:
        if self._load is None:
            raise RuntimeError("A D2 sample needs the load estimates of the same forward pass.")
        return torch.cat((normal_sample(self._distribution), self._load), dim=-1)

    def deterministic_action(self, mlp_output: Tensor) -> Tensor:
        raise RuntimeError("D2 deterministic actions come from the actor (they need the load estimates).")

    def log_prob(self, outputs: Tensor) -> Tensor:
        # The unclipped sampled latents' Gaussian density (rl_games), the floating palm's sqrt balls with their log|det|.
        sampled = outputs[..., :self.layout.position_dim]
        log_prob = self._distribution.log_prob(sampled).sum(dim=-1)
        if not self.layout.vector_groups:
            return log_prob
        return log_prob - d2_log_abs_det_jacobian(sampled).sum(dim=-1)


class D2RecurrentPointNetModel(RecurrentPointNetModel):
    """The recurrent actor with PPO's sampled latents (28 floating / 29 FR3 arm) and the private load-estimating split
    head.

    The split head reads the acting row's own head latent (the recurrent output, the bypass groups and, under SAPG, the
    row's block embedding) with the split state's p and f (split_head.HEAD_FEATURES); its supervised teacher trains on
    the same latent. The analytic split reads the whole split state.
    """

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int, *,
                 split_head: dict | None = None, force_heads: bool = False, **kwargs) -> None:
        if obs_set != "actor" or kwargs.get("distribution_cfg") is None:
            raise ValueError("The D2 model is the actor (it needs its action distribution).")
        self.layout = action_layout(output_dim)
        groups = list(obs_groups[obs_set])
        if groups.count(SPLIT_GROUP) != 1:
            raise ValueError(f"The D2 actor reads the {SPLIT_GROUP!r} observation group once.")
        if TEACHER_GROUP in groups:
            raise ValueError(f"The {TEACHER_GROUP!r} group is simulation truth for the teacher, never an actor input.")
        self.split_group = SPLIT_GROUP
        # The trunk never sees the split state: the base builds its fused inputs without the group.
        super().__init__(obs, {**obs_groups, obs_set: [group for group in groups if group != SPLIT_GROUP]}, obs_set,
                         self.layout.position_dim, **kwargs)
        if not isinstance(self.distribution, D2NetSqrtGaussianDistribution):
            raise TypeError("The D2 actor needs D2NetSqrtGaussianDistribution.")
        self.obs_groups = groups
        self.split_config = SplitHeadConfig(**(split_head or {}))
        self.split_head = SplitHead(self._get_latent_dim(), D2_HAND_JOINTS, self.split_config)
        # The force heads (module docstring): one zero linear layer on the head latent, built without drawing from the
        # random stream (the actor's other parameters start as without them).
        self.force_head = self.pad_jacobian = None
        if force_heads:
            from ...control.pad_jacobian import PadJacobian

            stream = torch.get_rng_state()
            self.force_head = nn.Linear(self._get_latent_dim(), FORCE_HEAD_DIM)
            torch.set_rng_state(stream)
            with torch.no_grad():
                self.force_head.weight.zero_()
                self.force_head.bias.zero_()
            self.pad_jacobian = PadJacobian()
        # The PPO update's forward leaves its latent, head inputs and masks here for the teacher (SplitTeacher).
        self.update_cache: dict | None = None

    # -- groups --------------------------------------------------------------------------------------------------------
    def _fused_groups(self) -> list[str]:
        return [group for group in super()._fused_groups() if group != self.split_group]

    def _head_observations(self, obs: TensorDict, masks: Tensor) -> TensorDict:
        heads = super()._head_observations(obs, masks)
        steps = masks.T.nonzero(as_tuple=True)
        heads[self.split_group] = unpad(obs[self.split_group], steps, len(masks))
        return heads

    # -- outputs -------------------------------------------------------------------------------------------------------
    def mean_output(self, latent: Tensor, obs: TensorDict) -> Tensor:
        mean = super().mean_output(latent, obs)
        if self.force_head is None:
            return mean
        base = self.layout.base_dim
        return torch.cat((mean[..., :base], mean[..., base:] + self.force_terms(latent, obs[self.split_group].to(latent))),
                         dim=-1)

    def force_terms(self, latent: Tensor, state: Tensor) -> Tensor:
        """The force heads' addition to the 22 net-drive means [increments per step] in the split state (..., 8 x 22)."""
        _, f, _, _, f_max, _, _, q = split_features(state)
        out = self.force_head(latent)
        grip = torch.tanh(out[..., :1]) * f / f.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        grip = torch.minimum(torch.maximum(grip, -f_max - f), f_max - f)
        force = out[..., 1:].unflatten(-1, (FORCE_FINGERS, 3))
        torque = torch.einsum("...fkj,...fk->...fj", self.pad_jacobian(q).to(latent), force)
        # One increment's torque is Kp s = E / f_max.
        finger = torque * (f_max / self.pad_jacobian.rated.to(latent)).unsqueeze(-2)
        finger = finger / finger.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        return grip + finger.sum(dim=-2)

    def load_estimate(self, latent: Tensor, head_obs: TensorDict) -> Tensor:
        """The split head's load estimates from the detached latent (no gradient reaches the trunk or PPO)."""
        with torch.no_grad():
            return self.split_head(latent.detach(), head_obs[self.split_group].to(latent))

    def forward(self, obs: TensorDict, masks: Tensor | None = None, hidden_state=None,
                stochastic_output: bool = False) -> Tensor:
        if masks is not None:
            # PPO's update: the distribution of the stored sampled latents; the teacher reads the cache with the latent
            # the split head acts on.
            latent = self.get_latent(obs, masks, hidden_state)
            head_obs = self._head_observations(obs, masks)
            mean = self.mean_output(latent, head_obs)
            self.update_cache = {"latent": latent, "head_obs": head_obs, "obs": obs, "masks": masks}
            self.distribution.update(mean, conditional_log_std=self._log_std(latent, head_obs))
            return mean
        latent = self.get_latent(obs, None, hidden_state)
        mean = self.mean_output(latent, obs)
        load = self.load_estimate(latent, obs)
        if not stochastic_output:
            return torch.cat((mean, load), dim=-1)
        self.distribution.update(mean, conditional_log_std=self._log_std(latent, obs), load=load)
        return self.distribution.sample()

    def mean_step(self, obs: TensorDict, state) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """One step of the deterministic D2 action ``[mean latents, load estimates]`` from the memory ``state`` (the
        smoothness lanes' own); the split head reads the same latent as the mean."""
        out, next_state = self._run_lstm(self._features(obs).unsqueeze(0), state)
        latent = self._head_latent(self._recurrent_output(out.squeeze(0)), obs)
        return torch.cat((self.mean_output(latent, obs), self.load_estimate(latent, obs)), dim=-1), next_state

    def policy_stats_sequence(self, obs: TensorDict, hidden_state, valid: Tensor | None = None):
        """The hand high-pass's view: the deterministic D2 action (mean latents with the gradient, the load estimates
        detached) and the log std of (steps, lanes) observations."""
        latent = self.sequence_latent(obs, hidden_state, valid)
        mean = torch.cat((self.mean_output(latent, obs), self.load_estimate(latent, obs)), dim=-1)
        return mean, self._log_std(latent, obs)

    def drive_requests(self, actions: Tensor, obs: TensorDict) -> Tensor:
        """The hand high-pass's drive requests of deterministic D2 actions: the executed bounded commands (u_q, u_f),
        through the analytic split (the load estimates are detached in the actions)."""
        u_q, u_f = self.commands(actions, obs)
        return torch.cat((u_q, u_f), dim=-1)

    def env_actions(self, actions: Tensor, obs: TensorDict) -> Tensor:
        """The environment's action format of stored D2 actions: the base latents, then the split commands themselves
        (in [-1, 1], where the environment's clip, the action map's inverse there, is the identity)."""
        layout = self.layout
        if actions.shape[-1] != layout.action_dim:
            raise ValueError(f"D2 actions have {layout.action_dim} columns; got {actions.shape[-1]}.")
        u_q, u_f = self.commands(actions, obs)
        return torch.cat((actions[..., :layout.base_dim], u_q, u_f), dim=-1)

    def commands(self, actions: Tensor, obs: TensorDict) -> tuple[Tensor, Tensor]:
        """The bounded joint-target and feed-forward commands (u_q, u_f) of D2 actions in their observations' state."""
        state = obs[self.split_group].to(actions)
        layout = self.layout
        return split_commands(actions[..., layout.base_dim:layout.position_dim], actions[..., layout.position_dim:],
                              state, self.split_config.command_ema_weight)

    def split_contract(self) -> dict:
        return {"group": self.split_group, "teacher_group": TEACHER_GROUP, "sampled_latents": self.layout.position_dim,
                "stored_action": "sampled_latents_then_load_estimates", "net_init_std": self.distribution.net_init_std,
                "head": self.split_config.contract(),
                "force_heads": None if self.force_head is None else {
                    "mean_terms": "grip_scale_tanh_g_x_f_over_max_1_inf_norm_f_clipped_per_joint_to_the_rated_room_and_"
                                  "per_finger_pad_jacobian_transpose_force_over_one_increments_torque_scaled_to_one_"
                                  "increment_per_joint",
                    "outputs": FORCE_HEAD_DIM, "initial": "zero", "sampled": False,
                    "pad_points": "stages.adjustontable.object_reach.pad_points",
                    "frame": "palm_right_hand_C_MC", "joint_reading": "split_state_q"},
                "head_input": {"latent": "detached_actor_head_latent", "split_features": list(HEAD_FEATURES),
                               "split_columns": [0, len(HEAD_FEATURES) * D2_HAND_JOINTS],
                               "encoding": "bounded_increments_over_feature_scale"}}


__all__ = [
    "D2_ACTION_DIM",
    "D2_ACTION_DISTRIBUTION_ID",
    "D2_GAUSSIAN_DIM",
    "D2_NET_INIT_STD",
    "D2NetSqrtGaussianDistribution",
    "D2RecurrentPointNetModel",
    "SPLIT_GROUP",
    "TEACHER_GROUP",
    "d2_group_sizes",
    "d2_log_abs_det_jacobian",
]
