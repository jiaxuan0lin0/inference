"""The actor's local hand-object readout: each of the 18 hand keypoints attends over its 24 exact surface tokens
(shape/point_tokens.py: 8 nearest points at each of three FPS prefixes), and the module's 126 outputs are the actor's
local-geometry columns in its fused input.

* tokens (per keypoint 24 x 8, palm frame: r / 0.05 m, the normal, |r| / 0.05 m and arm B's distance code u of the
  keypoint's signed distance to the token's tangent plane, -r . n): rebuilt from the stored snapshot and the resident
  point / normal table by one kernel, the same in the rollout and the PPO update (bit-identical), no gradient;
* token embedding: [8 features, learned level embedding] -> Linear 32 -> ELU -> Linear 64 -> LayerNorm (pre-LN);
* query: a learned keypoint-identity embedding (18 x 64, N(0, 0.02)) -> LayerNorm; nothing else enters the query;
* one cross-attention layer, 4 heads x 16, softmax over the keypoint's 24 tokens, logits / sqrt(16); the output is the
  attention-weighted sum of the values (no query residual) -> Linear 64 -> 64 -> LayerNorm per keypoint;
* flatten 18 x 64 = 1152 (keypoint order) -> Linear 1152 -> 126.

Default PyTorch initialization of every Linear, the two embeddings N(0, 0.02), no zero initialization, gating, dropout or
train / eval difference. The actor's module is trained by the actor's PPO loss only (the actor's optimizer group and
learning rate). The critic has its own module of the same configuration (user 11-20/21): it reads the critic's simulated
snapshot ``hand_object_geometry_true`` (core/mdp/hand_object_geometry.py), its 126 outputs enter the critic's LSTM input,
and it is a critic submodule - the critic's optimizer group at the critic's fixed rate, trained by the value loss only.
The two modules share no parameter; the value loss never reaches the actor's.

On CUDA the token embedding, the attention and the value projection run as fused Warp kernels with a hand-written
backward (hand_object_attention_kernels.py: between the forward and the backward only the logits and LayerNorm moments
per token and the heads' accumulators are kept, the backward recomputes the token MLP and holds one row chunk's
per-token gradients at a time); the queries, the output projection, the output LayerNorm and the final Linear stay
torch operations.
Elsewhere (and for the diagnostics' attention weights) the eager implementation below runs over row chunks of
``chunk_rows``, with gradients each chunk an exact activation checkpoint (torch.utils.checkpoint, non-reentrant). Both
compute the same math; their sums run in different orders.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....shape.point_tokens import LEVELS, NEIGHBOURS, TOKEN_FEATURES, TOKENS, reconstruct_tokens
from .hand_object_attention_kernels import FusedTokenAttention

HAND_OBJECT_ATTENTION_KIND = "hand_object_attention/v1"
HAND_OBJECT_ATTENTION_CONFIG = {
    "kind": HAND_OBJECT_ATTENTION_KIND, "keypoints": 18, "levels": LEVELS, "neighbours": NEIGHBOURS,
    "token_features": TOKEN_FEATURES, "level_embedding_dim": 8, "hidden": 32, "width": 64, "heads": 4, "output": 126,
    "embedding_init_std": 0.02, "chunk_rows": 4096, "activation_checkpoint": True,
}


class HandObjectAttention(nn.Module):
    """The keypoint-token cross-attention readout (module docstring); ``forward`` maps snapshots (M, 275) to (M, 126)."""

    def __init__(self, *, kind: str = HAND_OBJECT_ATTENTION_KIND, keypoints: int = 18, levels: int = LEVELS,
                 neighbours: int = NEIGHBOURS, token_features: int = TOKEN_FEATURES, level_embedding_dim: int = 8,
                 hidden: int = 32, width: int = 64, heads: int = 4, output: int = 126,
                 embedding_init_std: float = 0.02, chunk_rows: int = 4096, activation_checkpoint: bool = True) -> None:
        super().__init__()
        if kind != HAND_OBJECT_ATTENTION_KIND:
            raise ValueError(f"Unknown hand-object attention kind {kind!r}.")
        if levels * neighbours != TOKENS or token_features != TOKEN_FEATURES or width % heads:
            raise ValueError("The attention layout differs from the point-token layout.")
        if type(chunk_rows) is not int or chunk_rows < 1:
            raise ValueError("chunk_rows must be a positive integer.")
        self.keypoints, self.levels, self.neighbours = keypoints, levels, neighbours
        self.width, self.heads, self.head_dim, self.output_dim = width, heads, width // heads, output
        self.chunk_rows, self.activation_checkpoint = chunk_rows, bool(activation_checkpoint)
        self.level_embedding = nn.Parameter(torch.randn(levels, level_embedding_dim) * embedding_init_std)
        self.token_in = nn.Linear(token_features + level_embedding_dim, hidden)
        self.token_out = nn.Linear(hidden, width)
        self.token_norm = nn.LayerNorm(width)
        self.keypoint_query = nn.Parameter(torch.randn(keypoints, width) * embedding_init_std)
        self.query_norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output_projection = nn.Linear(width, width)
        self.output_norm = nn.LayerNorm(width)
        self.project = nn.Linear(keypoints * width, output)
        # Environment data, never a parameter or a checkpoint entry (set_token_table).
        self.register_buffer("points", torch.empty(0, 2048, 3), persistent=False)
        self.register_buffer("normals", torch.empty(0, 2048, 3), persistent=False)
        self.register_buffer("scales", torch.empty(0), persistent=False)

    @torch.no_grad()
    def set_token_table(self, points: Tensor, normals: Tensor, scales: Tensor) -> None:
        """The resident table every snapshot's registration indexes (the environment's catalog, unit points)."""
        if points.ndim != 3 or points.shape[1:] != (2048, 3) or normals.shape != points.shape \
                or scales.shape != points.shape[:1]:
            raise ValueError("The token table must be (objects, 2048, 3) points and normals and (objects,) scales.")
        like = self.project.weight
        self.points = points.to(device=like.device, dtype=torch.float32).contiguous()
        self.normals = normals.to(device=like.device, dtype=torch.float32).contiguous()
        self.scales = scales.to(device=like.device, dtype=torch.float32).contiguous()

    def tokens(self, snapshot: Tensor) -> Tensor:
        if not len(self.points):
            raise RuntimeError("The token table is unset; attach the environment's (attach_hand_object_tokens).")
        return reconstruct_tokens(snapshot, self.scales, self.points, self.normals)

    def _attend(self, snapshot: Tensor) -> tuple[Tensor, Tensor]:
        """Per keypoint the normalized attention output (M, 18, 64) and the weights (M, 18, heads, 24).

        Standard multi-head cross-attention with K = Linear_k(x), V = Linear_v(x), evaluated without materializing K
        and V per token: q . (W_k x + b_k) = (W_k^T q) . x + q . b_k, and, the weights of a head summing to one,
        sum_t a_t (W_v x_t + b_v) = W_v (sum_t a_t x_t) + b_v (the heads' W_v as one block-diagonal product)."""
        tokens = self.tokens(snapshot)
        rows = tokens.shape[0]
        heads, dim, width = self.heads, self.head_dim, self.width
        # token_in([features, level embedding]) = W_f features + (W_e level + b): the level part is one bias per level.
        weight = self.token_in.weight
        level = F.linear(self.level_embedding, weight[:, TOKEN_FEATURES:], self.token_in.bias)
        hidden = F.linear(tokens, weight[:, :TOKEN_FEATURES]) + level.repeat_interleave(self.neighbours, dim=0)
        embedded = self.token_norm(self.token_out(F.elu(hidden, inplace=True)))                 # (M, K, T, C)
        folded, offset = self._queries()                                                       # (K, C, H), (K, H)
        logits = (torch.matmul(embedded, folded) + offset[:, None, :]) / math.sqrt(dim)         # (M, K, T, H)
        weights = torch.softmax(logits, dim=-2).transpose(-1, -2)                               # (M, K, H, T)
        pooled = torch.matmul(weights, embedded)                                                # (M, K, H, C)
        value = torch.block_diag(*self.value.weight.view(heads, dim, width).transpose(1, 2))    # (H C, H D)
        attended = torch.matmul(pooled.reshape(rows, self.keypoints, heads * width), value) + self.value.bias
        return self.output_norm(self.output_projection(attended)), weights

    def _pooled(self, snapshot: Tensor) -> Tensor:
        return self._attend(snapshot)[0].flatten(1)

    def _queries(self) -> tuple[Tensor, Tensor]:
        """The keys folded with each keypoint's query: (K, C, H) weights and (K, H) offsets."""
        heads, dim, width = self.heads, self.head_dim, self.width
        query = self.query(self.query_norm(self.keypoint_query)).view(self.keypoints, heads, dim)
        folded = torch.einsum("khd,hdc->kch", query, self.key.weight.view(heads, dim, width))
        return folded, torch.einsum("khd,hd->kh", query, self.key.bias.view(heads, dim))

    def _fused(self, snapshot: Tensor) -> Tensor:
        weight = self.token_in.weight
        level = F.linear(self.level_embedding, weight[:, TOKEN_FEATURES:], self.token_in.bias)
        w_in = torch.cat((weight[:, :TOKEN_FEATURES].t(), level)).contiguous()
        folded, offset = self._queries()
        attended = FusedTokenAttention.apply(
            snapshot.detach().contiguous(), self.points, self.normals, self.scales, w_in, self.token_out.weight,
            self.token_out.bias, self.token_norm.weight, self.token_norm.bias, self.token_norm.eps,
            folded.contiguous(), offset.contiguous(), self.value.weight) + self.value.bias
        return self.output_norm(self.output_projection(attended)).flatten(1)

    def forward(self, snapshot: Tensor) -> Tensor:
        if snapshot.is_cuda:
            return self.project(self._fused(snapshot))
        return self._eager(snapshot)

    def _eager(self, snapshot: Tensor) -> Tensor:
        chunks = snapshot.split(self.chunk_rows)
        if torch.is_grad_enabled() and self.activation_checkpoint:
            pooled = [checkpoint(self._pooled, chunk, use_reentrant=False) for chunk in chunks]
        else:
            pooled = [self._pooled(chunk) for chunk in chunks]
        return self.project(torch.cat(pooled) if len(pooled) > 1 else pooled[0])

    @torch.no_grad()
    def attention_statistics(self, snapshot: Tensor) -> Tensor:
        """Means over rows, keypoints and heads (one tensor, no host read): entropy over the 24 tokens / ln 24, per level
        the mass and the entropy within the level / ln 8, the largest weight, the weight on the nearest point (the fine
        level's first token)."""
        weights = self._attend(snapshot)[1]
        tiny = torch.finfo(weights.dtype).tiny
        entropy = -(weights * weights.clamp_min(tiny).log()).sum(-1) / math.log(TOKENS)
        levels = weights.unflatten(-1, (self.levels, self.neighbours))
        mass = levels.sum(-1)
        within = levels / mass.clamp_min(tiny)[..., None]
        level_entropy = -(within * within.clamp_min(tiny).log()).sum(-1) / math.log(self.neighbours)
        values = [entropy.mean(), *mass.mean(dim=(0, 1, 2)).unbind(), *level_entropy.mean(dim=(0, 1, 2)).unbind(),
                  weights.amax(-1).mean(), weights[..., 0].mean()]
        return torch.stack(values)


STATISTIC_NAMES = ("entropy_over_ln24", "mass_level0", "mass_level1", "mass_level2", "entropy_level0_over_ln8",
                   "entropy_level1_over_ln8", "entropy_level2_over_ln8", "max_weight", "nearest_token_weight")


class HandObjectAttentionDiagnostics:
    """Once per PPO update (FunctionalGraspingPPO): the attention's statistics on a fixed slice of the rollout, the
    module output's per-dimension variance against the actor's other fused inputs', the module's and the LSTM's
    gradient norms (every optimizer step) and the LSTM input weight norms of the module's 126 columns against the rest;
    one host read at the end, keys ``hoa/...`` (TensorBoard ``Loss/hoa/...``)."""

    ROWS = 4096

    def __init__(self, actor) -> None:
        self.actor = actor
        self.module = actor.hand_object_attention
        self._grads: list[Tensor] = []

    def record_gradients(self) -> None:
        def norm(parameters):
            grads = [p.grad for p in parameters if p.grad is not None]
            if not grads:
                return torch.zeros((), device=self.module.project.weight.device)
            return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))

        self._grads.append(torch.stack((norm(self.module.parameters()), norm(self.actor.lstm.parameters()))))

    @torch.no_grad()
    def finish_update(self, observations) -> dict[str, float]:
        """``observations``: the rollout storage's (steps, lanes) observations; the first lanes fill ROWS rows."""
        actor, group = self.actor, self.actor.attention_group
        steps = observations.batch_size[0]
        lanes = max(1, min(observations.batch_size[1], self.ROWS // steps))
        rows = observations[:, :lanes].reshape(-1)
        statistics = self.module.attention_statistics(rows[group])
        fused = actor._fused_features(rows.select(*actor._fused_groups()))
        start, end = actor.group_columns[group]
        variance = fused.var(dim=0, unbiased=False)
        mine, other = variance[start:end].mean(), torch.cat((variance[:start], variance[end:])).mean()
        weight = actor.lstm.weight_ih_l0
        columns = weight.norm(dim=0)
        own, rest = columns[start:end].mean(), torch.cat((columns[:start], columns[end:])).mean()
        grads = torch.stack(self._grads).mean(0) if self._grads else torch.zeros(2, device=weight.device)
        self._grads = []
        values = torch.cat((statistics, torch.stack((mine, other, mine / other.clamp_min(1e-12), grads[0], grads[1],
                                                     grads[0] / grads[1].clamp_min(1e-12), own, rest,
                                                     own / rest.clamp_min(1e-12)))))
        names = [f"hoa/attention_{name}" for name in STATISTIC_NAMES] + [
            "hoa/output_variance", "hoa/other_input_variance", "hoa/output_to_other_variance",
            "hoa/grad_norm_module", "hoa/grad_norm_lstm", "hoa/grad_norm_module_to_lstm",
            "hoa/lstm_column_norm_module", "hoa/lstm_column_norm_other", "hoa/lstm_column_norm_module_to_other"]
        return dict(zip(names, values.double().cpu().tolist()))


def apply_hand_object_attention(train_cfg: dict) -> None:
    """Before the models are built: a model that reads its role's hand-object snapshot group (the actor's measured
    ``hand_object_geometry``, the critic's simulated ``hand_object_geometry_true``) reads it through its own attention
    readout."""
    from ...mdp.hand_object_geometry import HAND_OBJECT_SNAPSHOT_GROUPS

    for role, group in HAND_OBJECT_SNAPSHOT_GROUPS.items():
        if group in train_cfg.get("obs_groups", {}).get(role, []):
            train_cfg[role]["hand_object_attention"] = dict(HAND_OBJECT_ATTENTION_CONFIG)


def attach_hand_object_tokens(algorithm, env) -> None:
    """After the models are built: the actor's and the critic's attention read the environment's resident point /
    normal table."""
    from ...mdp.hand_object_geometry import hand_object_token_table

    for role in ("actor", "critic"):
        module = getattr(getattr(algorithm, role), "hand_object_attention", None)
        if module is None:
            continue
        table = hand_object_token_table(env)
        module.set_token_table(table.points, table.normals, table.scales)
        print(f"[HAND-OBJECT ATTENTION] {role}: {sum(p.numel() for p in module.parameters())} parameters; token table "
              f"of {len(table.names)} objects attached.")


__all__ = ["HAND_OBJECT_ATTENTION_CONFIG", "HAND_OBJECT_ATTENTION_KIND", "HandObjectAttention",
           "HandObjectAttentionDiagnostics", "STATISTIC_NAMES", "apply_hand_object_attention",
           "attach_hand_object_tokens"]
