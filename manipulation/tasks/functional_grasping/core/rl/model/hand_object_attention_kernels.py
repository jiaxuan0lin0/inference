"""Fused Warp forward and backward of the hand-object attention's token readout (hand_object_attention.py).

Per (row, keypoint) the module embeds the keypoint's 24 tokens (8 features + level embedding -> Linear 32 -> ELU ->
Linear 64 -> LayerNorm), attends over them with 4 heads of 16 (logits (e . W_k^T q + q . b_k) / 4, softmax over the 24
tokens) and returns the heads' value projections of the weighted sums. These kernels compute that without any per-token
hidden activation kept from the forward: the tokens are rebuilt from the snapshot inside every kernel and the token MLP
is recomputed where it is needed; the forward keeps the logits and the LayerNorm moments (6 floats per token) and each
head's accumulators and softmax normalizer (36 floats per keypoint and head).

* forward: ``_token_stats`` (row, keypoint, token): the logits and the moments; ``_attend`` (keypoint, head, row): the
  softmax and, since the weighted sum of the normalized embeddings is linear in the hidden activations,
  sum_t w_t xhat_t = W2 (sum_t w_t rstd_t a_t) + (sum_t w_t rstd_t) b2 - (sum_t w_t rstd_t mu_t) (xhat_t = rstd_t (W2 a_t +
  b2 - mu_t)), the weighted sum from 34 accumulators per head; then the head's 16 value outputs (no value bias).
* backward: ``_pair_backward`` (keypoint, head, row): the gradients of a head's accumulators and its softmax term
  D = sum_t w_t dL/dw_t; ``_token_backward`` (keypoint, row, token; in row chunks of CHUNK_TOKENS tokens): every token's gradients
  through its logits, LayerNorm, Linear 64, ELU and Linear 32. The weight gradients are the sums over rows, keypoints
  and tokens of products of these per-head and per-token vectors: cuBLAS products in a fixed order (deterministic, no
  atomics); the per-token vectors of one chunk are the only per-token memory of the backward.

The math is the module's; sums run in other orders (fp32, contraction to FMA allowed as cuBLAS does, no fast math).
"""
from __future__ import annotations

import torch
import warp as wp

from ....shape.point_tokens import RELATIVE_GAIN, token_geometry

wp.init()
wp.set_module_options({"fuse_fp": True, "enable_backward": False, "fast_math": False, "max_unroll": 64,
                       "block_dim": 64, "enable_mathdx_gemm": False})

KEYPOINTS, TOKENS, HEADS, HEAD_DIM, WIDTH, HIDDEN = 18, 24, 4, 16, 64, 32
FEATURES = 8                    # the token features (point_tokens.TOKEN_FEATURES)
INPUTS = FEATURES + 3           # + the level's one-hot: the rows of w_in
BLOCK = 64                      # threads per block of every launch (the module option block_dim)
CHUNK_TOKENS = 1 << 20          # tokens per backward chunk (the per-token gradients of one chunk are kept)

_vec11 = wp.types.vector(length=INPUTS, dtype=wp.float32)
_vec16 = wp.types.vector(length=16, dtype=wp.float32)
_vec32 = wp.types.vector(length=32, dtype=wp.float32)
_vec64 = wp.types.vector(length=64, dtype=wp.float32)
_vec34 = wp.types.vector(length=34, dtype=wp.float32)


@wp.func
def _features(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
              scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
              normals: wp.array2d(dtype=wp.vec3), gain: float, row: int, k: int, t: int):
    """The token's 8 features and its level's one-hot (columns 8-10)."""
    r, n, delta, code = token_geometry(snapshot_int, snapshot_float, scale, points, normals, row, k, t)
    x = _vec11()
    x[0] = r[0] * gain
    x[1] = r[1] * gain
    x[2] = r[2] * gain
    x[3] = n[0]
    x[4] = n[1]
    x[5] = n[2]
    x[6] = wp.length(delta) * gain
    x[7] = code
    level = t // 8
    x[8] = wp.where(level == 0, 1.0, 0.0)
    x[9] = wp.where(level == 1, 1.0, 0.0)
    x[10] = wp.where(level == 2, 1.0, 0.0)
    return x


@wp.func
def _hidden(x: _vec11, level: int, w_in: wp.array2d(dtype=wp.float32)):
    """ELU(W_f x + c_level): w_in rows 0-6 = W_f^T, rows 7-9 = the level biases."""
    a = _vec32()
    for i in range(32):
        s = float(0.0)
        for f in range(8):
            s = s + x[f] * w_in[f, i]
        h = s + w_in[8 + level, i]
        a[i] = wp.where(h > 0.0, h, wp.exp(h) - 1.0)
    return a


@wp.func
def _embed(a: _vec32, w2: wp.array(dtype=_vec32), b2: wp.array(dtype=wp.float32)):
    h2 = _vec64()
    for j in range(64):
        h2[j] = wp.dot(w2[j], a) + b2[j]
    return h2


@wp.func
def _moments(h2: _vec64, eps: float):
    mu = float(0.0)
    for j in range(64):
        mu = mu + h2[j]
    mu = mu / 64.0
    var = float(0.0)
    for j in range(64):
        d = h2[j] - mu
        var = var + d * d
    var = var / 64.0
    return mu, 1.0 / wp.sqrt(var + eps)


@wp.kernel
def _token_stats(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
                 scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
                 normals: wp.array2d(dtype=wp.vec3), gain: float, eps: float,
                 w_in: wp.array2d(dtype=wp.float32), w2: wp.array(dtype=_vec32), b2: wp.array(dtype=wp.float32),
                 g1: wp.array(dtype=wp.float32), be1: wp.array(dtype=wp.float32),
                 folded: wp.array2d(dtype=wp.vec4), offset: wp.array(dtype=wp.vec4),
                 logits: wp.array3d(dtype=wp.vec4), moments: wp.array3d(dtype=wp.vec2)):
    k, m, t = wp.tid()
    x = _features(snapshot_int, snapshot_float, scale, points, normals, gain, m, k, t)
    h2 = _embed(_hidden(x, t // 8, w_in), w2, b2)
    mu, rstd = _moments(h2, eps)
    score = wp.vec4(0.0)
    for j in range(64):
        score = score + ((h2[j] - mu) * rstd * g1[j] + be1[j]) * folded[k, j]
    logits[k, m, t] = (score + offset[k]) * 0.25
    moments[k, m, t] = wp.vec2(mu, rstd)


@wp.func
def _pool(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
          scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
          normals: wp.array2d(dtype=wp.vec3), gain: float, w_in: wp.array2d(dtype=wp.float32),
          logits: wp.array3d(dtype=wp.vec4), moments: wp.array3d(dtype=wp.vec2), tokens: int, k: int, h: int,
          m: int):
    """Head h's softmax (max, sum) and accumulators U = sum w rstd a, R = sum w rstd, Mu = sum w rstd mu."""
    top = logits[k, m, 0][h]
    for t in range(1, tokens):
        top = wp.max(top, logits[k, m, t][h])
    total = float(0.0)
    for t in range(tokens):
        total = total + wp.exp(logits[k, m, t][h] - top)
    u = _vec32()
    r = float(0.0)
    mean = float(0.0)
    for t in range(tokens):
        w = wp.exp(logits[k, m, t][h] - top) / total
        a = _hidden(_features(snapshot_int, snapshot_float, scale, points, normals, gain, m, k, t), t // 8, w_in)
        mo = moments[k, m, t]
        wr = w * mo[1]
        u = u + wr * a
        r = r + wr
        mean = mean + wr * mo[0]
    return u, r, mean, top, total


@wp.func
def _xbar(u: _vec32, r: float, mean: float, w2: wp.array(dtype=_vec32), b2: wp.array(dtype=wp.float32)):
    """sum_t w_t xhat_t of a head."""
    xb = _vec64()
    for j in range(64):
        xb[j] = wp.dot(w2[j], u) + r * b2[j] - mean
    return xb


@wp.kernel
def _attend(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
            scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
            normals: wp.array2d(dtype=wp.vec3), gain: float, tokens: int,
            w_in: wp.array2d(dtype=wp.float32), w2: wp.array(dtype=_vec32), b2: wp.array(dtype=wp.float32),
            g1: wp.array(dtype=wp.float32), be1: wp.array(dtype=wp.float32), wv: wp.array(dtype=_vec64),
            logits: wp.array3d(dtype=wp.vec4), moments: wp.array3d(dtype=wp.vec2), store: int,
            out: wp.array3d(dtype=wp.float32), accumulators: wp.array3d(dtype=_vec34),
            softmax: wp.array3d(dtype=wp.vec2)):
    """Per (keypoint, head, row): the head's 16 value outputs; with ``store`` also its accumulators [U, R, Mu] and its
    softmax's (max, sum) for the backward."""
    k, h, m = wp.tid()
    u, r, mean, top, total = _pool(snapshot_int, snapshot_float, scale, points, normals, gain, w_in, logits, moments,
                                   tokens, k, h, m)
    if store != 0:
        acc = _vec34()
        for i in range(32):
            acc[i] = u[i]
        acc[32] = r
        acc[33] = mean
        accumulators[k, h, m] = acc
        softmax[k, h, m] = wp.vec2(top, total)
    xb = _xbar(u, r, mean, w2, b2)
    pooled = _vec64()
    for j in range(64):
        pooled[j] = g1[j] * xb[j] + be1[j]
    for d in range(16):
        out[m, k, 16 * h + d] = wp.dot(wv[16 * h + d], pooled)


@wp.kernel
def _pair_backward(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
                   scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
                   normals: wp.array2d(dtype=wp.vec3), gain: float, tokens: int,
                   w_in: wp.array2d(dtype=wp.float32), mix: wp.array2d(dtype=_vec16),
                   logits: wp.array3d(dtype=wp.vec4), moments: wp.array3d(dtype=wp.vec2),
                   softmax: wp.array3d(dtype=wp.vec2), grad: wp.array3d(dtype=wp.float32),
                   head_u: wp.array3d(dtype=_vec32), head_s: wp.array3d(dtype=wp.vec4)):
    """Per (keypoint, head, row), from the output gradient g (16): the gradients of the head's accumulators
    g_U = W2^T diag(g1) W_v,h^T g, g_R, g_Mu (rows of ``mix``) and D = sum_t w_t dL/dw_t."""
    k, h, m = wp.tid()
    sm = softmax[k, h, m]
    top = sm[0]
    total = sm[1]
    g = _vec16()
    for d in range(16):
        g[d] = grad[m, k, 16 * h + d]
    g_u = _vec32()
    for i in range(32):
        g_u[i] = wp.dot(mix[h, i], g)
    g_r = wp.dot(mix[h, 32], g)
    g_mean = wp.dot(mix[h, 33], g)
    dsum = float(0.0)
    for t in range(tokens):
        w = wp.exp(logits[k, m, t][h] - top) / total
        a = _hidden(_features(snapshot_int, snapshot_float, scale, points, normals, gain, m, k, t), t // 8, w_in)
        mo = moments[k, m, t]
        dsum = dsum + w * (mo[1] * (wp.dot(g_u, a) + g_r + g_mean * mo[0]))
    head_u[k, h, m] = g_u
    head_s[k, h, m] = wp.vec4(g_r, g_mean, dsum, 0.0)


@wp.kernel
def _token_backward(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
                    scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
                    normals: wp.array2d(dtype=wp.vec3), gain: float, start: int,
                    w_in: wp.array2d(dtype=wp.float32), w2: wp.array(dtype=_vec32), b2: wp.array(dtype=wp.float32),
                    g1: wp.array(dtype=wp.float32), folded: wp.array2d(dtype=wp.vec4),
                    logits: wp.array3d(dtype=wp.vec4), moments: wp.array3d(dtype=wp.vec2),
                    head_u: wp.array3d(dtype=_vec32), head_s: wp.array3d(dtype=wp.vec4),
                    softmax: wp.array3d(dtype=wp.vec2), g_h2_out: wp.array4d(dtype=wp.float32),
                    a_out: wp.array4d(dtype=wp.float32), g_h1_out: wp.array4d(dtype=wp.float32),
                    factor_out: wp.array4d(dtype=wp.float32), x_out: wp.array4d(dtype=wp.float32),
                    score_out: wp.array4d(dtype=wp.float32)):
    """Per token of rows start.. (chunk row c = m - start; outputs feature-major at [feature, k, t, c], so a warp's stores
    are contiguous): the gradient at the Linear 64's output (g_h2), the pooled path's direct gradient at the hidden
    activation (sum_h w_h rstd g_U,h; the caller adds W2^T g_h2 and multiplies by the ELU derivative, also written),
    [a, 1, mu] (a the hidden activation), the inputs x and [rstd g_s, g_s] (g_s the gradients of the 4 logits / 4)."""
    k, t, c = wp.tid()
    m = start + c
    x = _features(snapshot_int, snapshot_float, scale, points, normals, gain, m, k, t)
    a = _hidden(x, t // 8, w_in)
    mo = moments[k, m, t]
    mu = mo[0]
    rstd = mo[1]
    xh = _embed(a, w2, b2)
    for j in range(64):
        xh[j] = (xh[j] - mu) * rstd
    score = logits[k, m, t]
    g_score = wp.vec4(0.0)
    q_rstd = float(0.0)
    g_mu = float(0.0)
    g_a = _vec32()
    for hh in range(4):
        g_u = head_u[k, hh, m]
        hs = head_s[k, hh, m]        # g_R, g_Mu, D
        sm = softmax[k, hh, m]       # max, sum
        w = wp.exp(score[hh] - sm[0]) / sm[1]
        inner = wp.dot(g_u, a) + hs[0] + hs[1] * mu
        g_score[hh] = 0.25 * w * (rstd * inner - hs[2])
        q_rstd = q_rstd + w * inner
        g_mu = g_mu + w * rstd * hs[1]
        g_a = g_a + (w * rstd) * g_u
    # The per-token vectors that need no LayerNorm backward first (a, x and g_a are dead afterwards).
    for i in range(32):
        g_h1_out[i, k, t, c] = g_a[i]
        a_out[i, k, t, c] = a[i]
        factor_out[i, k, t, c] = wp.where(a[i] > 0.0, 1.0, a[i] + 1.0)
    a_out[32, k, t, c] = 1.0
    a_out[33, k, t, c] = mu
    for f in range(11):
        x_out[f, k, t, c] = x[f]
    for hh in range(4):
        score_out[hh, k, t, c] = rstd * g_score[hh]
        score_out[4 + hh, k, t, c] = g_score[hh]
    # LayerNorm backward of the logits path, plus the pooled path's explicit mean and rstd.
    m1 = float(0.0)
    m2 = float(0.0)
    for j in range(64):
        g_x = wp.dot(folded[k, j], g_score) * g1[j]
        m1 = m1 + g_x
        m2 = m2 + g_x * xh[j]
    m1 = m1 / 64.0
    m2 = m2 / 64.0
    for j in range(64):
        g_x = wp.dot(folded[k, j], g_score) * g1[j]
        g_h2 = rstd * (g_x - m1 - xh[j] * m2) - q_rstd * rstd * rstd * xh[j] / 64.0 + g_mu / 64.0
        g_h2_out[j, k, t, c] = g_h2


def _stream(device: torch.device):
    return wp.stream_from_torch(torch.cuda.current_stream(device))


def _wp(tensor: torch.Tensor, dtype=None):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False) if dtype is not None else \
        wp.from_torch(tensor, requires_grad=False)


def _table_args(snapshot: torch.Tensor, scales: torch.Tensor, points: torch.Tensor, normals: torch.Tensor):
    return [_wp(snapshot.view(torch.int32)), _wp(snapshot), _wp(scales), _wp(points, wp.vec3), _wp(normals, wp.vec3),
            RELATIVE_GAIN]


def _per_token(features: torch.Tensor, rows: int) -> torch.Tensor:
    """(features, keypoint x token x rows) -> (keypoint x token, features, rows), a view."""
    return features.view(features.shape[0], KEYPOINTS * TOKENS, rows).transpose(0, 1)


class FusedTokenAttention(torch.autograd.Function):
    """(snapshot (M, 275), table points / normals / scales, w_in (11, 32), W2 (64, 32), b2, LN gamma, LN beta, eps,
    folded keys (18, 64, 4), key offsets (18, 4), W_v (64, 64)) -> the heads' value projections (M, 18, 64), no bias."""

    @staticmethod
    def forward(ctx, snapshot, points, normals, scales, w_in, w2, b2, g1, be1, eps, folded, offset, wv):
        rows, device = snapshot.shape[0], snapshot.device
        out = torch.empty(rows, KEYPOINTS, WIDTH, dtype=torch.float32, device=device)
        logits = torch.empty(KEYPOINTS, rows, TOKENS, 4, dtype=torch.float32, device=device)
        moments = torch.empty(KEYPOINTS, rows, TOKENS, 2, dtype=torch.float32, device=device)
        # The heads' accumulators and softmax normalizers, kept only when a backward follows (per head, not per token).
        store = any(ctx.needs_input_grad)
        kept = rows if store else 1
        accumulators = torch.empty(KEYPOINTS, HEADS, kept, 34, dtype=torch.float32, device=device)
        softmax = torch.empty(KEYPOINTS, HEADS, kept, 2, dtype=torch.float32, device=device)
        if rows:
            table = _table_args(snapshot, scales, points, normals)
            stream, name = _stream(device), str(device)
            wp.launch(_token_stats, dim=(KEYPOINTS, rows, TOKENS),
                      inputs=[*table, eps, _wp(w_in), _wp(w2, _vec32), _wp(b2), _wp(g1), _wp(be1),
                              _wp(folded, wp.vec4), _wp(offset, wp.vec4)],
                      outputs=[_wp(logits, wp.vec4), _wp(moments, wp.vec2)], device=name, stream=stream,
                      block_dim=BLOCK)
            wp.launch(_attend, dim=(KEYPOINTS, HEADS, rows),
                      inputs=[*table, TOKENS, _wp(w_in), _wp(w2, _vec32), _wp(b2), _wp(g1), _wp(be1), _wp(wv, _vec64),
                              _wp(logits, wp.vec4), _wp(moments, wp.vec2), int(store)],
                      outputs=[_wp(out), _wp(accumulators, _vec34), _wp(softmax, wp.vec2)], device=name,
                      stream=stream, block_dim=BLOCK)
        ctx.save_for_backward(snapshot, points, normals, scales, w_in, w2, b2, g1, be1, folded, offset, wv, logits,
                              moments, accumulators, softmax)
        return out

    @staticmethod
    def backward(ctx, grad):
        (snapshot, points, normals, scales, w_in, w2, b2, g1, be1, folded, offset, wv, logits, moments, accumulators,
         softmax) = ctx.saved_tensors
        rows, device = snapshot.shape[0], snapshot.device
        grad = grad.contiguous()
        wv_heads = wv.view(HEADS, HEAD_DIM, WIDTH)
        # g_U = W2^T diag(g1) W_v,h^T g, g_R = b2 . diag(g1) W_v,h^T g, g_Mu = -1 . diag(g1) W_v,h^T g (per head).
        projected = g1[None, :, None] * wv_heads.transpose(1, 2)                                 # (H, C, D)
        mix = torch.cat((torch.matmul(w2.t(), projected), torch.matmul(b2, projected)[:, None],
                         -projected.sum(1, keepdim=True)), 1).contiguous()                       # (H, 34, D)
        head_u = torch.empty(KEYPOINTS, HEADS, rows, HIDDEN, dtype=torch.float32, device=device)
        head_s = torch.empty(KEYPOINTS, HEADS, rows, 4, dtype=torch.float32, device=device)
        table = _table_args(snapshot, scales, points, normals)
        stream, name = _stream(device), str(device)
        if rows:
            wp.launch(_pair_backward, dim=(KEYPOINTS, HEADS, rows),
                      inputs=[*table, TOKENS, _wp(w_in), _wp(mix, _vec16), _wp(logits, wp.vec4),
                              _wp(moments, wp.vec2), _wp(softmax, wp.vec2), _wp(grad)],
                      outputs=[_wp(head_u, _vec32), _wp(head_s, wp.vec4)], device=name, stream=stream,
                      block_dim=BLOCK)
        # The pooled path's weight sums: S_h = sum over rows and keypoints of g_h [U, R, Mu]^T (H, D, 34), one product
        # per (keypoint, head) over the rows (the batches keep cuBLAS parallel), then the sum over keypoints.
        heads = torch.bmm(grad.view(rows, KEYPOINTS * HEADS, HEAD_DIM).permute(1, 2, 0),
                          accumulators.view(KEYPOINTS * HEADS, rows, 34)).view(KEYPOINTS, HEADS, HEAD_DIM, 34).sum(0)
        g_att_sum = grad.sum((0, 1))
        # V[j, c] = sum g_j xbar_c with xbar = W2 U + R b2 - Mu (pooled = g1 xbar + be1).
        value = (torch.matmul(heads[..., :HIDDEN], w2.t()) + heads[..., HIDDEN:HIDDEN + 1] * b2
                 - heads[..., HIDDEN + 1:]).reshape(WIDTH, WIDTH)
        d_wv = value * g1 + g_att_sum[:, None] * be1
        d_g1 = (wv * value).sum(0)
        d_be1 = torch.matmul(g_att_sum, wv)
        d_w2_b2 = torch.einsum("hcd,hdu->cu", projected, heads[..., :HIDDEN + 1])                # (C, 33)
        # The token path, in row chunks: the per-token gradients, then their weight products, one per (keypoint, token)
        # over the chunk's rows, summed afterwards.
        d_w_in = torch.zeros(INPUTS, HIDDEN, dtype=torch.float32, device=device)
        scores = torch.zeros(KEYPOINTS, 34, 4, dtype=torch.float32, device=device)
        d_offset = torch.zeros(KEYPOINTS, 4, dtype=torch.float32, device=device)
        batches = KEYPOINTS * TOKENS
        chunk = max(1, min(rows, CHUNK_TOKENS // batches))
        # One buffer holds a chunk's per-token vectors: g_h2 (64), [a, 1, mu] (34), g_h1 (32), x (11), [rstd g_s, g_s] (8),
        # the ELU derivative (32).
        buffer = torch.empty(batches * chunk * (WIDTH + 34 + 2 * HIDDEN + INPUTS + 8), dtype=torch.float32, device=device)
        for start in range(0, rows, chunk):
            n = min(chunk, rows - start)
            size = batches * n
            g_h2 = buffer[:size * WIDTH].view(WIDTH, size)
            a = buffer[size * WIDTH:size * (WIDTH + 34)].view(34, size)
            g_h1 = buffer[size * (WIDTH + 34):size * (WIDTH + 34 + HIDDEN)].view(HIDDEN, size)
            x = buffer[size * (WIDTH + 34 + HIDDEN):size * (WIDTH + 34 + HIDDEN + INPUTS)].view(INPUTS, size)
            sc = buffer[size * (WIDTH + 34 + HIDDEN + INPUTS):size * (WIDTH + 42 + HIDDEN + INPUTS)].view(8, size)
            factor = buffer[size * (WIDTH + 42 + HIDDEN + INPUTS):size * (WIDTH + 42 + 2 * HIDDEN + INPUTS)].view(
                HIDDEN, size)
            wp.launch(_token_backward, dim=(KEYPOINTS, TOKENS, n),
                      inputs=[*table, start, _wp(w_in), _wp(w2, _vec32), _wp(b2), _wp(g1), _wp(folded, wp.vec4),
                              _wp(logits, wp.vec4), _wp(moments, wp.vec2), _wp(head_u, _vec32),
                              _wp(head_s, wp.vec4), _wp(softmax, wp.vec2)],
                      outputs=[_wp(g_h2.view(WIDTH, KEYPOINTS, TOKENS, n)), _wp(a.view(34, KEYPOINTS, TOKENS, n)),
                               _wp(g_h1.view(HIDDEN, KEYPOINTS, TOKENS, n)),
                               _wp(factor.view(HIDDEN, KEYPOINTS, TOKENS, n)), _wp(x.view(INPUTS, KEYPOINTS, TOKENS, n)),
                               _wp(sc.view(8, KEYPOINTS, TOKENS, n))],
                      device=name, stream=stream, block_dim=BLOCK)
            d_w2_b2 += torch.bmm(_per_token(g_h2, n), _per_token(a[:HIDDEN + 1], n).transpose(1, 2)).sum(0)
            scores += torch.bmm(_per_token(a, n), _per_token(sc[:4], n).transpose(1, 2)).view(
                KEYPOINTS, TOKENS, 34, 4).sum(1)
            d_offset += sc[4:].view(4, KEYPOINTS, TOKENS * n).sum(2).t()
            # The hidden activation's gradient W2^T g_h2 + the pooled path's, through the ELU's derivative.
            g_h1.addmm_(w2.t(), g_h2)
            g_h1.mul_(factor)
            d_w_in += torch.bmm(_per_token(x, n), _per_token(g_h1, n).transpose(1, 2)).sum(0)
        # The logits' sums Z[k, c, h] = sum g_s,h xhat_c with xhat = rstd (W2 a + b2 - mu): [a, 1, mu] x rstd g_s.
        score_x = (torch.matmul(w2, scores[:, :HIDDEN]) + b2[None, :, None] * scores[:, None, HIDDEN]
                   - scores[:, None, HIDDEN + 1])
        d_folded = g1[None, :, None] * score_x + be1[None, :, None] * d_offset[:, None, :]
        d_g1 = d_g1 + (folded * score_x).sum((0, 2))
        d_be1 = d_be1 + torch.einsum("kch,kh->c", folded, d_offset)
        return (None, None, None, None, d_w_in, d_w2_b2[:, :HIDDEN], d_w2_b2[:, HIDDEN], d_g1, d_be1, None, d_folded,
                d_offset, d_wv)


__all__ = ["FusedTokenAttention"]
