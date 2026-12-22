"""The actor's and the critic's MLP heads (agent.actor_mlp_head / agent.critic_mlp_head, each role's own structure since
the 12-20 head diagnosis - until then one agent.mlp_head for both roles; user 12-20, after the big-net plateau study
logs/analysis/bignet_plateau_20261220/REPORT.md section 5):

- "plain": rsl_rl's MLP, Linear -> ELU per hidden layer of the role's ``hidden_dims``, then the output Linear;
- "layernorm": Linear -> LayerNorm -> ELU per hidden layer of ``hidden_dims`` (no LayerNorm on the output layer), then
  the output Linear;
- "residual": the SimBa-style pre-LN residual head (Lee et al. 2024) the study evaluated (REPORT sections 5.2 / 5.3):
  RESIDUAL_LAYOUT = (width 512, inner width 1152, 2 blocks) - the input Linear to the width, the blocks
  x + W2 ELU(W1 LayerNorm(x)) of the inner width (an expansion), a final LayerNorm, then the output Linear; 2.92 M
  parameters, the plain [1024, 1024, 512, 512] head's count. The role's ``hidden_dims`` do not apply to it;
- "resnet" (user 12-20, approved for the next launch): a ResNet-style staged pre-LN residual stream over ``hidden_dims``
  that starts AT the recurrent output (no input Linear): s0 = LN(h_t) (the recurrent model's LayerNorm(h_t), width H),
  then per hidden layer i (width w_{i-1} -> w_i, w_0 = H) s_i = skip(s_{i-1}) + L_i(ELU(LN(s_{i-1}))), the skip the
  identity within a stage (a run of equal widths) and a bias-free projection P (ResNet option B) where the width
  changes, then out = L_out(LN(s_n)) (a final LayerNorm, no activation before the output). The head's other input
  columns (the SAPG block embedding; any recurrent bypass columns) enter layer 1's branch: L_1 reads
  [ELU(LN(s0)), e_block] - the same as L_1(ELU(LN(s0))) + W_e e_block, a learned per-block offset of layer 1's output,
  i.e. the old concat + first Linear's W_e e term, with the embedding table and its initialization unchanged. For
  [1024, 1024, 512, 512] and H = 1024 the skips are [identity, identity, P 1024 -> 512, identity].
- "postln" (user 12-20, the head diagnosis' round 2): the resnet head's stages and shortcuts with an affine LayerNorm
  after every addition (post-LN) instead of before every branch: x0 = LN(h_t) (the recurrent model's), then per hidden
  layer x_i = LN_i(skip(x_{i-1}) + L_i(ELU(x_{i-1}))), the skip the identity within a stage and a bias-free projection
  P x_{i-1} where the width changes; the block embedding (and any bypass columns) concatenated into layer 1's branch
  input as in the resnet head; no extra final LayerNorm - the last layer's LayerNorm output is the readout's input.

The model's observation normalization and the recurrent model's LayerNorm(h_t) before the head stay as they are. Every
head ends with its output Linear; the role's readout gain (agent.actor_readout_gain / agent.critic_readout_gain, user
12-20: an explicit value per role, written into the role's model arguments with its head) multiplies that layer's
initial weight (not its bias). The gains at which a normalized head starts at the plain head's initial output scale
(its hidden activations are O(1) where the plain head's shrink layer by layer under torch's default initialization):
plain 1.0, layernorm 0.10, residual / resnet / postln 0.08 - measured on the AdjustOnTable big-net actor and critic
(recurrent 1024, LayerNorm(h_t), SAPG embedding; 16 seeds on random observations: plain initial output rms 0.054; at
gain 1 the layernorm head 0.47 / 0.47, the residual head 0.58 / 0.58, the resnet head 0.58 / 0.57; the gain that
matches the plain head's rms with the output bias as drawn: actor 0.104 / critic 0.103, actor 0.084 / critic 0.075,
actor 0.084 / critic 0.079; logs/analysis/newton_migration_20261218/p2/heads/gain_probe.py; the postln head takes the
resnet head's 0.08, user 12-20). A run that sets a normalized head sets its gain with it.
``activation_inputs`` lists the modules whose outputs enter the head's ELUs (the saturation readout of
core/rl/update_diagnostics.py)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from rsl_rl.utils import resolve_nn_activation

HEADS = ("plain", "layernorm", "residual", "resnet", "postln")
# The heads whose stream starts at the recurrent output (a recurrent model's leading head input columns).
STREAM_HEADS = ("resnet", "postln")
RESIDUAL_LAYOUT = (512, 1152, 2)
ROLES = ("actor", "critic")


class ResidualBlock(nn.Module):
    """x + down(ELU(up(LayerNorm(x)))): the pre-LN residual block of width ``width`` and inner width ``inner``."""

    def __init__(self, width: int, inner: int, activation: str) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, inner)
        self.activation = resolve_nn_activation(activation)
        self.down = nn.Linear(inner, width)

    def forward(self, x):
        return x + self.down(self.activation(self.up(self.norm(x))))


class StreamLayer(nn.Module):
    """One layer of the resnet head's stream: skip(s) + linear([ELU(LayerNorm(s)), e]) from width ``width_in`` to
    ``width_out`` - ``skip`` the identity when the widths agree, else ``projection`` (Linear without bias); ``extra``
    trailing input columns e (layer 1: the block embedding) enter the branch's Linear only, not the stream."""

    def __init__(self, width_in: int, width_out: int, activation: str, extra: int = 0) -> None:
        super().__init__()
        self.width_in, self.extra = int(width_in), int(extra)
        self.norm = nn.LayerNorm(width_in)
        self.activation = resolve_nn_activation(activation)
        self.linear = nn.Linear(width_in + extra, width_out)
        self.projection = None if width_in == width_out else nn.Linear(width_in, width_out, bias=False)

    def forward(self, x):
        stream = x[..., :self.width_in] if self.extra else x
        branch = self.activation(self.norm(stream))
        if self.extra:
            branch = torch.cat((branch, x[..., self.width_in:]), dim=-1)
        skip = stream if self.projection is None else self.projection(stream)
        return skip + self.linear(branch)


class PostLNLayer(nn.Module):
    """One layer of the postln head: LayerNorm(skip + linear([ELU(x), e])) from width ``width_in`` to ``width_out`` (an
    affine LayerNorm after the addition) - ``skip`` x itself when the widths agree, else ``projection`` (Linear without
    bias) of x; ``extra`` trailing input columns e (layer 1: the block embedding) enter the branch's Linear only, not the
    stream. ``tap`` (an identity) carries the stream x into the ELU: the saturation readout's hook point."""

    def __init__(self, width_in: int, width_out: int, activation: str, extra: int = 0) -> None:
        super().__init__()
        self.width_in, self.extra = int(width_in), int(extra)
        self.tap = nn.Identity()
        self.activation = resolve_nn_activation(activation)
        self.linear = nn.Linear(width_in + extra, width_out)
        self.projection = None if width_in == width_out else nn.Linear(width_in, width_out, bias=False)
        self.norm = nn.LayerNorm(width_out)

    def forward(self, x):
        stream = self.tap(x[..., :self.width_in] if self.extra else x)
        branch = self.activation(stream)
        if self.extra:
            branch = torch.cat((branch, x[..., self.width_in:]), dim=-1)
        skip = stream if self.projection is None else self.projection(stream)
        return self.norm(skip + self.linear(branch))


def validate_head(kind: str, residual_layout=RESIDUAL_LAYOUT, readout_gain: float = 1.0) -> None:
    """Refuse an unknown head, a residual layout without a positive width, inner width and block count, or a readout gain
    that is not a finite number >= 0."""
    if kind not in HEADS:
        raise ValueError(f"The MLP head must be one of {HEADS}; got {kind!r}")
    if kind == "residual" and (len(residual_layout) != 3 or any(type(v) is not int or v < 1 for v in residual_layout)):
        raise ValueError(f"The residual layout is (width, inner width, blocks); got {residual_layout!r}")
    if isinstance(readout_gain, bool) or not isinstance(readout_gain, (int, float)) or not (
            math.isfinite(readout_gain) and readout_gain >= 0):
        raise ValueError(f"The readout gain must be a finite number >= 0; got {readout_gain!r}")


def apply_mlp_heads(train_cfg: dict) -> None:
    """agent.actor_mlp_head / agent.critic_mlp_head and agent.actor_readout_gain / agent.critic_readout_gain: each role's
    head structure and readout gain, written into that role's model arguments (before the runner or the playback builds
    them)."""
    for role in ROLES:
        kind = train_cfg.get(f"{role}_mlp_head", "plain")
        gain = train_cfg.get(f"{role}_readout_gain", 1.0)
        if kind not in HEADS:
            raise ValueError(f"agent.{role}_mlp_head must be one of {HEADS}; got {kind!r}")
        for key, source in (("head", "mlp_head"), ("readout_gain", "readout_gain")):
            if key in train_cfg[role]:
                raise ValueError(f"agent.{role}.{key} is set by agent.{role}_{source}")
        validate_head(kind, readout_gain=gain)
        train_cfg[role]["head"], train_cfg[role]["readout_gain"] = kind, float(gain)


def build_head(kind: str, input_dim: int, output_dim: int, hidden_dims, activation: str,
               residual_layout=RESIDUAL_LAYOUT, stream_dim: int | None = None) -> nn.Sequential:
    """The "layernorm", "residual", "resnet" or "postln" head (the "plain" head is rsl_rl's MLP, built by the model's base
    class); ``stream_dim``: the resnet / postln stream's start width, the leading columns of the head's input (the
    recurrent output)."""
    if kind == "layernorm":
        layers, width = [], input_dim
        for hidden in (int(width) for width in hidden_dims):
            layers += [nn.Linear(width, hidden), nn.LayerNorm(hidden), resolve_nn_activation(activation)]
            width = hidden
    elif kind == "residual":
        width, inner, blocks = residual_layout
        layers = [nn.Linear(input_dim, width), *(ResidualBlock(width, inner, activation) for _ in range(blocks)),
                  nn.LayerNorm(width)]
    elif kind in STREAM_HEADS:
        if stream_dim is None or not 0 < stream_dim <= input_dim:
            raise ValueError(f"The {kind} head starts its stream at the recurrent output (a recurrent model's leading "
                             f"input columns); got stream width {stream_dim} of input {input_dim}")
        widths = [int(stream_dim), *(int(width) for width in hidden_dims)]
        layer = StreamLayer if kind == "resnet" else PostLNLayer
        layers = [layer(a, b, activation, extra=input_dim - stream_dim if index == 0 else 0)
                  for index, (a, b) in enumerate(zip(widths[:-1], widths[1:]))]
        width = widths[-1]
        if kind == "resnet":                                  # the postln stream ends in its last layer's LayerNorm
            layers.append(nn.LayerNorm(width))
    else:
        raise ValueError(f"build_head builds the layernorm, residual, resnet and postln heads, not {kind!r}")
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


def activation_inputs(mlp: nn.Sequential) -> list[nn.Module]:
    """The modules whose outputs enter the head's ELUs, in order: the Linear (plain) or LayerNorm (layernorm) before each
    activation, each residual block's inner Linear, each resnet stream layer's LayerNorm, each postln layer's tap."""
    layers = list(mlp)
    found = []
    for index, layer in enumerate(layers):
        if isinstance(layer, ResidualBlock):
            found.append(layer.up)
        elif isinstance(layer, StreamLayer):
            found.append(layer.norm)
        elif isinstance(layer, PostLNLayer):
            found.append(layer.tap)
        elif isinstance(layer, nn.ELU):
            found.append(layers[index - 1])
    return found


def hidden_linear_weights(mlp: nn.Sequential) -> list[nn.Parameter]:
    """The head's hidden Linear weights, in module order: every Linear's weight but the output layer's (rsl_rl's hidden
    layers; the residual head's input Linear and block Linears; the resnet / postln stream's branch Linears and
    projections) -
    no bias, LayerNorm, embedding or attention parameter (the PPO's head square decay)."""
    output = mlp[-1]
    return [module.weight for module in mlp.modules() if isinstance(module, nn.Linear) and module is not output]


def head_contract(kind: str, hidden_dims, residual_layout=RESIDUAL_LAYOUT, mlp: nn.Sequential | None = None,
                  readout_gain: float = 1.0) -> dict:
    """The stage contract's record of a model's head (``mlp``: the built head, for the resnet stream's start width and
    skips; ``readout_gain``: the role's configured gain)."""
    contract = {"kind": kind, "readout_gain": float(readout_gain)}
    if kind == "residual":
        width, inner, blocks = residual_layout
        contract.update(width=int(width), inner_width=int(inner), blocks=int(blocks),
                        form="input_linear_then_blocks_x_plus_w2_elu_w1_layernorm_x_then_layernorm_then_output_linear")
    else:
        contract["hidden_dims"] = [int(width) for width in hidden_dims]
        if kind == "layernorm":
            contract["form"] = "linear_layernorm_elu_per_hidden_layer_then_output_linear"
        elif kind == "resnet":
            stream = [layer for layer in mlp if isinstance(layer, StreamLayer)]
            contract.update(
                stream_start=stream[0].width_in, branch_extra_columns=stream[0].extra,
                skips=["identity" if layer.projection is None else "projection" for layer in stream],
                form=("s0_layernorm_h_t_then_per_hidden_layer_s_plus_linear_elu_layernorm_s_skip_identity_in_a_stage_"
                      "bias_free_projection_at_a_width_change_extra_columns_into_the_first_branch_linear_then_output_"
                      "linear_layernorm_s"))
        elif kind == "postln":
            stream = [layer for layer in mlp if isinstance(layer, PostLNLayer)]
            contract.update(
                stream_start=stream[0].width_in, branch_extra_columns=stream[0].extra,
                skips=["identity" if layer.projection is None else "projection" for layer in stream],
                form=("x0_layernorm_h_t_then_per_hidden_layer_x_layernorm_affine_of_skip_plus_linear_elu_x_skip_"
                      "identity_x_in_a_stage_bias_free_projection_of_x_at_a_width_change_extra_columns_into_the_first_"
                      "branch_linear_then_output_linear_of_the_last_layers_layernorm"))
    return contract
