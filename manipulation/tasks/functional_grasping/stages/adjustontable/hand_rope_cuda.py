"""The fused CUDA forward of the rope value's chain query (hand_rope.py), compiled once per process with NVRTC.

The kernel is the learned-potential line's lp_fusedq4.py (logs/analysis/learned_potential_20261124/scripts, 11-25,
sha256 750c9eec of that file: lp_fusedq.py's kernel with the segment samples) without its NS = 0 branch (the query
without samples), grown to the rope v3 chains (11-29: NPT chain nodes - root, PP, MP, DP, TIP - and LF interior points
per link, NQ = NPT + (NPT - 1) LF query points; the rope v3 file's 5 nodes x 2 link points = 13): ``film_table`` (FiLM
scale / shift per object from its latent, run once at load: the latents are constant) and ``fused_query`` (one CTA =
128 rows = BC chains x TPC token slots, TPC the power of two >= NQ + 1 - 16 for the v3 chains, 8 chains a CTA; the
query points, the trilinear read of the cached object volume, the Fourier features, the token MLP's first accumulation
pass; the segment samples - NS trilinear reads along each point's straight segment to its reference point at t = k /
(NS + 1), the per-sample MLP [lookup, t] -> 32 -> 32, max and mean pooled - as its second pass (W1 rows KIN .. KIN +
64), so the shared region stays 144 rows; the radius / length embeddings, FiLM, the self-attention blocks with the
padded-point key mask - the attention probabilities staged in shared memory, 4 heads x 128 rows x TPC keys - the
output LayerNorm and the head on every node token) - the reference's forward (hand_rope.chain_query) from its inputs
to raw (B, NPT) per node (rope v3: the per-node excess), float32 with IEEE products (FFMA; no TF32 / fp16), no CUDA
graphs, no torch.compile, no host syncs; only the schedule and the order of reassociated sums differ from the torch
steps. Slots beyond the NQ points (and the CLS slot's
own point) are computed like a node and masked. Launched with cuLaunchKernel on PyTorch's current stream (the stream
the Warp kernels of the tick use). Compile-time constants: the grid, the query width d in {64, 96}, the number of
blocks, the volume channels CV (16, or 20 with the explicit SDF channels), the samples per point NS (even), the sample
width DS (32), the chain nodes NPT, the link points LF (0, 1 or 2) and the link samples NLS (the node layout). Every
d 96 module goes through PTX and the driver's JIT (NVRTC 12.9's ptxas segfaults on some).
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
import torch

DZ_, KPAD_ = 128, 144                                          # latent, padded token-MLP inputs of the first GEMM pass
FINGERS_ = 5                                                   # the identity embeddings' fingers (layout "nodes")
NT_, ROWS_, S_, KC_ = 256, 128, 132, 16                        # threads, rows (token slots) per CTA, shared row stride, weight-chunk rows
SAMPLE_WIDTH = 32                                              # the per-sample MLP's width (DS)
# The link points' fractions along their link (float32, as the reference's buffers), per number of points per link.
LINK_POINT_FRACTIONS = {0: (), 1: (0.5,), 2: (float(np.float32(1.0 / 3.0)), float(np.float32(2.0 / 3.0)))}


def kin_(CV):
    """Token-MLP inputs of a chain point without the samples' pooled features (134 / 138)."""
    return 9 + 3 * 36 + CV + 1


def query_points(nodes: int, link_points: int) -> int:
    """The query points of a chain of ``nodes`` nodes with ``link_points`` interior points per link."""
    return nodes + (nodes - 1) * link_points


def token_slots(nodes: int, link_points: int) -> int:
    """The token slots per chain of the CTA tile: the power of two (8 or 16) holding the CLS token and the points."""
    tokens = 1 + query_points(nodes, link_points)
    if tokens > 16:
        raise ValueError(f"The fused chain query holds at most 15 points a chain, got {tokens - 1}.")
    return 8 if tokens <= 8 else 16


def chains_per_block(nodes: int, link_points: int) -> int:
    return ROWS_ // token_slots(nodes, link_points)


def _layout(D, NL, CV, NS, DS, NQ, NPT):
    """Flat weight buffer: name -> float offset (multiples of 4). Matrices are W^T (in, out) row-major. The generic
    layout's point / radius / length embeddings (PT, RW, RB, LW, LB) and the node layout's identity embeddings (ID, per
    finger and node), link-sample MLP (LWA .. LBB) and its pooled rows of the token MLP (W1C) are both allocated; the
    other layout's stay zero."""
    HD = 2 * D
    items = [("W1", KPAD_ * D), ("B1", D), ("W2", D * D), ("B2", D), ("PT", NQ * D), ("RW", D), ("RB", D),
             ("LW", D), ("LB", D), ("CLS", D), ("WF", DZ_ * 2 * D), ("BF", 2 * D),
             ("W1B", 2 * DS * D), ("SWA", (CV + 2) * DS), ("SBA", DS), ("SWB", DS * DS), ("SBB", DS),
             ("W1C", 2 * DS * D), ("LWA", (CV + 2) * DS), ("LBA", DS), ("LWB", DS * DS), ("LBB", DS),
             ("ID", FINGERS_ * NPT * D)]
    blk = [("N1G", D), ("N1B", D), ("WQ", D * D), ("BQ", D), ("WK", D * D), ("BK", D), ("WV", D * D), ("BV", D),
           ("WO", D * D), ("BO", D), ("N2G", D), ("N2B", D), ("WM1", D * HD), ("BM1", HD), ("WM2", HD * D), ("BM2", D)]
    off, o = {}, 0
    for n, s in items:
        off[n] = o; o += s
    boff, bo = {}, 0
    for n, s in blk:
        boff[n] = bo; bo += s
    off["BLK"] = o; o += bo * NL
    for n, s in [("ONG", D), ("ONB", D), ("WH1", D * D), ("BH1", D), ("WH2", D), ("BH2", 4)]:
        off[n] = o; o += s
    assert all(v % 4 == 0 for v in list(off.values()) + list(boff.values()) + [bo])
    return off, boff, bo, o


def _headperm(D):
    """Physical q / k / v column p = q4 * 32 + cg * 4 + e holds dim cg * (D / 8) + q4 * 4 + e (column group cg = half a head)."""
    nc = D // 8
    perm = [((p % 32) // 4) * nc + (p // 32) * 4 + p % 4 for p in range(D)]
    assert sorted(perm) == list(range(D))
    return perm


def smem_bytes(D):
    return (max(KPAD_, D + 64) * S_ + 2 * KC_ * max(D, 64)) * 4    # region A (features | A + H tiles) + weight double buffer


def _src(G, D, NL, CV, NS, DS, NPT, LF, NLS):
    NQ, TPC = query_points(NPT, LF), token_slots(NPT, LF)
    off, boff, bstride, _ = _layout(D, NL, CV, NS, DS, NQ, NPT)
    assert NLS == 0 or (LF == 0 and NLS % 2 == 0)
    assert CV % 2 == 0 and kin_(CV) <= KPAD_ and NS > 0 and NS % 2 == 0 and 2 * DS <= 64 and DS % 4 == 0 and (
        (CV + 2) * DS + DS * DS + 2 * DS <= 2 * KC_ * max(D, 64)) and 2 <= NPT and LF in LINK_POINT_FRACTIONS
    assert 4 * ROWS_ * TPC <= 64 * S_                                 # the attention probabilities fit the H tile
    fr = list(LINK_POINT_FRACTIONS[LF]) + [0.0, 0.0]
    dh = D // 4
    att = float(np.float32(1.0) / np.float32(math.sqrt(dh)))       # torch: (q k^T) / python float = q k^T * fp32(1 / fp32(.))
    defs = "\n".join([f"#define O_{k} {v}" for k, v in off.items()] + [f"#define R_{k} {v}" for k, v in boff.items()]
                     + [f"#define BSTRIDE {bstride}", f"constexpr int G = {G};", f"constexpr int D = {D};", f"constexpr int NL = {NL};",
                        f"constexpr float FR0 = {fr[0]!r}f;", f"constexpr float FR1 = {fr[1]!r}f;", f"constexpr float ATT_SCALE = {att!r}f;",
                        f"constexpr int NT = {NT_};", f"constexpr int R = {ROWS_};", f"constexpr int TPC = {TPC};",
                        f"constexpr int NPT = {NPT};", f"constexpr int LF = {LF};", f"constexpr int NQ = {NQ};",
                        f"constexpr int S = {S_};", f"constexpr int KC = {KC_};", f"constexpr int REGION = {max(KPAD_, D + 64)};",
                        f"constexpr int WB = {KC_ * max(D, 64)};", f"constexpr int CV = {CV};", f"constexpr int NS = {NS};",
                        f"constexpr int DS = {DS};", f"constexpr int KIN = {kin_(CV)};",
                        f"constexpr bool NODES = {'true' if NLS else 'false'};", f"constexpr int NLS = {max(NLS, 2)};"])
    return defs + r"""
constexpr int NC = D / 8;               // columns per thread of a d-wide output
constexpr int HD = 2 * D;               // MLP hidden
constexpr int NHP = HD / 64;            // MLP hidden passes of 64
constexpr int BC = R / TPC;             // chains per CTA
constexpr int RG = TPC / 4;             // row groups (of 4 rows) per chain
constexpr int LFD = LF > 0 ? LF : 1;    // the link-point divisor (unused without link points)

// the attention probability of head h, row (block-local token slot) row and key j in the H tile, keys swizzled per
// (head, row group) so the 16 (head, row group) writers of a warp hit distinct banks
__device__ __forceinline__ int sidx(int h, int row, int j) {
    return (h * R + row) * TPC + ((j + 4 * h + ((row >> 2) & 3)) & (TPC - 1));
}

#ifdef STAMPS
__device__ long long g_stamps[16384 * 16];
#define STAMP(i) do { if (threadIdx.x == 0) g_stamps[blockIdx.x * 16 + (i)] = clock64(); } while (0)
#else
#define STAMP(i) do { } while (0)
#endif

__device__ __forceinline__ float gelu_(float x) { return x * 0.5f * (1.0f + erff(x * 0.70710678118654752440f)); }
__device__ __forceinline__ int colx(int cg, int j) { return (j >> 2) * 32 + cg * 4 + (j & 3); }

// the GEMM that runs next: its first weight chunk is prefetched into L1 during the current GEMM's last chunk
struct Nxt { const float* w0; const float* w1; int ldw; int n4; int rows; };
__device__ __forceinline__ Nxt nxt(const float* w0, int ldw, int n, int rows, const float* w1 = nullptr) { return Nxt{w0, w1, ldw, n / 4, rows}; }
__device__ __forceinline__ void prefetch_next(const Nxt& nx, int tid) {
    if (nx.w0 == nullptr) return;
    const int lines_row = nx.n4 / 8;                        // 128-byte lines per weight row of the chunk
    const int nl = nx.rows * lines_row;
    for (int e = tid; e < nl * (nx.w1 ? 2 : 1); e += NT) {
        const int m = e / nl, r = e - m * nl, kk = r / lines_row, li = r - kk * lines_row;
        const float* p = (m ? nx.w1 : nx.w0) + (size_t)kk * nx.ldw + li * 32;
        asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
    }
}

// acc[m][4 rows][NC_] += A[K x 128] (shared, feature-major, row stride S) @ W_m[K x 8 NC_] (global, row stride ldw), for
// NMAT weight matrices sharing the A reads; chunks of KCH rows of every matrix staged through wbuf (2 x WB floats), next
// chunk prefetched in registers. Starts with a barrier (A written before the call becomes visible) and ends with one.
template <int K, int NC_, int NMAT, int KCH>
__device__ __forceinline__ void gemm(const float* As, const float* __restrict__ W0, const float* __restrict__ W1, int ldw,
                                     float* wbuf, float (&acc0)[4][NC_], float (&acc1)[4][NC_], const Nxt& nx, int tid) {
    constexpr int N = 8 * NC_, N4 = N / 4, NCH = K / KCH, NV4 = NMAT * KCH * N4, PER = (NV4 + NT - 1) / NT;
    static_assert(NMAT * KCH * N <= WB, "weight chunk exceeds the buffer");
    const int rg = tid >> 3, cg = tid & 7;
    float4 pf[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int e = tid + p * NT;
        if (NV4 % NT == 0 || e < NV4) {
            const int m = e / (KCH * N4), r = e - m * (KCH * N4), kk = r / N4, c4 = r - kk * N4;
            pf[p] = __ldg(reinterpret_cast<const float4*>((m ? W1 : W0) + (size_t)kk * ldw) + c4);
            reinterpret_cast<float4*>(wbuf)[e] = pf[p];
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
        if (c + 1 < NCH) {
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = tid + p * NT;
                if (NV4 % NT == 0 || e < NV4) {
                    const int m = e / (KCH * N4), r = e - m * (KCH * N4), kk = r / N4, c4 = r - kk * N4;
                    pf[p] = __ldg(reinterpret_cast<const float4*>((m ? W1 : W0) + (size_t)((c + 1) * KCH + kk) * ldw) + c4);
                }
            }
        } else {
            prefetch_next(nx, tid);
        }
        const float* wc = wbuf + (c & 1) * WB;
        const float* a = As + (c * KCH) * S + rg * 4;
#pragma unroll
        for (int kk = 0; kk < KCH; ++kk) {
            const float4 av = *reinterpret_cast<const float4*>(a + kk * S);
#pragma unroll
            for (int m = 0; m < NMAT; ++m) {
                float wv[NC_];
#pragma unroll
                for (int q4 = 0; q4 < NC_ / 4; ++q4) {
                    const float4 t = *reinterpret_cast<const float4*>(wc + (m * KCH + kk) * N + q4 * 32 + cg * 4);
                    wv[q4 * 4 + 0] = t.x; wv[q4 * 4 + 1] = t.y; wv[q4 * 4 + 2] = t.z; wv[q4 * 4 + 3] = t.w;
                }
                float (&acc)[4][NC_] = m ? acc1 : acc0;
#pragma unroll
                for (int j = 0; j < NC_; ++j) {
                    acc[0][j] = fmaf(av.x, wv[j], acc[0][j]);
                    acc[1][j] = fmaf(av.y, wv[j], acc[1][j]);
                    acc[2][j] = fmaf(av.z, wv[j], acc[2][j]);
                    acc[3][j] = fmaf(av.w, wv[j], acc[3][j]);
                }
            }
        }
        if (c + 1 < NCH) {
            float* wn = wbuf + ((c + 1) & 1) * WB;
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = tid + p * NT;
                if (NV4 % NT == 0 || e < NV4) reinterpret_cast<float4*>(wn)[e] = pf[p];
            }
        }
        __syncthreads();
    }
}

template <int K, int NC_>
__device__ __forceinline__ void gemm1(const float* As, const float* __restrict__ W, int ldw, float* wbuf, float (&acc)[4][NC_],
                                      const Nxt& nx, int tid) {
    gemm<K, NC_, 1, KC>(As, W, W, ldw, wbuf, acc, acc, nx, tid);
}

// thread tile (4 rows x NC_ columns) -> shared feature-major [col][row]; CONTIG: column cg * NC_ + j, else colx
template <int NC_, bool CONTIG>
__device__ __forceinline__ void store_t(float* Ds, const float (&v)[4][NC_], int rg, int cg) {
#pragma unroll
    for (int j = 0; j < NC_; ++j) {
        const int c = CONTIG ? cg * NC_ + j : colx(cg, j);
        *reinterpret_cast<float4*>(Ds + c * S + rg * 4) = make_float4(v[0][j], v[1][j], v[2][j], v[3][j]);
    }
}

template <int NC_>
__device__ __forceinline__ void zero_t(float (&a)[4][NC_]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < NC_; ++j) a[i][j] = 0.0f;
}

// LayerNorm over the D columns of each row: a row's columns live in the 8 lanes cg = 0..7 of one warp
__device__ __forceinline__ void layer_norm(const float (&x)[4][NC], const float* __restrict__ g, const float* __restrict__ b,
                                           int cg, float (&y)[4][NC]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < NC; ++j) s += x[i][j];
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        const float mean = s / (float)D;
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < NC; ++j) { const float d = x[i][j] - mean; v = fmaf(d, d, v); }
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        const float rstd = rsqrtf(v / (float)D + 1e-5f);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int c = colx(cg, j);
            y[i][j] = __ldg(g + c) * (rstd * (x[i][j] - mean)) + __ldg(b + c);
        }
    }
}


// NSMP samples per row (half hf of them each) at t = k / (NSMP + 1) along the segment P -> Q of row r, read trilinearly from
// the object's volume vbase (box l, h), through the per-sample MLP whose weights wsrc (WA | BA | WB | BB) are staged into
// wbuf here (the caller's last GEMM ended with a barrier and P, Q are in registers), max and mean pooled into rows
// 0 .. 2 DS of RA (0 where keep is false). Ends with RA written by the half-0 threads (a barrier follows in the next GEMM).
template <int NSMP>
__device__ __forceinline__ void sample_pool(float* RA, float* wbuf, const float* __restrict__ wsrc,
                                            const float* __restrict__ vbase, const float (&P)[3], const float (&Q)[3],
                                            const float (&l)[3], const float (&h)[3], bool keep, int r, int hf, int tid) {
    constexpr int NSW = (CV + 2) * DS + DS + DS * DS + DS;
    for (int e = tid; e < NSW; e += NT) wbuf[e] = __ldg(wsrc + e);
    __syncthreads();                                        // weights staged; the rows' P, Q were read before
    const float* Wa = wbuf;
    const float* ba = Wa + (CV + 2) * DS;
    const float* Wb2 = ba + DS;
    const float* bb = Wb2 + DS * DS;
        float mx[DS], sm[DS];
#pragma unroll
        for (int j = 0; j < DS; ++j) { mx[j] = __int_as_float(0xff800000); sm[j] = 0.0f; }
#pragma unroll 1
        for (int k = hf * (NSMP / 2); k < (hf + 1) * (NSMP / 2); ++k) {
            const float t = __fdiv_rn((float)(k + 1), (float)(NSMP + 1));
            float x[CV + 2];
            float fq[3], e2 = 0.0f;
            int i0[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float sp = __fadd_rn(P[c], __fmul_rn(t, __fsub_rn(Q[c], P[c])));
                const float cq = fminf(fmaxf(sp, l[c]), h[c]);
                const float e = __fsub_rn(sp, cq);
                e2 = __fadd_rn(e2, __fmul_rn(e, e));
                const float gp = __fmul_rn(__fdiv_rn(__fsub_rn(cq, l[c]), __fsub_rn(h[c], l[c])), (float)(G - 1));
                i0[c] = min(max((int)floorf(gp), 0), G - 2);
                fq[c] = __fsub_rn(gp, (float)i0[c]);
            }
#pragma unroll
            for (int c = 0; c < CV; ++c) x[c] = 0.0f;
#pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const float wx = dx ? fq[0] : __fsub_rn(1.0f, fq[0]);
#pragma unroll
                for (int dy = 0; dy < 2; ++dy) {
                    const float wy = dy ? fq[1] : __fsub_rn(1.0f, fq[1]);
#pragma unroll
                    for (int dz = 0; dz < 2; ++dz) {
                        const float wz = dz ? fq[2] : __fsub_rn(1.0f, fq[2]);
                        const int vi = ((i0[0] + dx) * G + (i0[1] + dy)) * G + (i0[2] + dz);
                        const float w = __fmul_rn(__fmul_rn(wx, wy), wz);
#pragma unroll
                        for (int c4 = 0; c4 < CV / 4; ++c4) {
                            const float4 v = __ldg(reinterpret_cast<const float4*>(vbase + (size_t)vi * CV) + c4);
                            x[4 * c4 + 0] = __fadd_rn(x[4 * c4 + 0], __fmul_rn(w, v.x)); x[4 * c4 + 1] = __fadd_rn(x[4 * c4 + 1], __fmul_rn(w, v.y));
                            x[4 * c4 + 2] = __fadd_rn(x[4 * c4 + 2], __fmul_rn(w, v.z)); x[4 * c4 + 3] = __fadd_rn(x[4 * c4 + 3], __fmul_rn(w, v.w));
                        }
                    }
                }
            }
            x[CV] = __fmul_rn(__fsqrt_rn(e2), 10.0f);
            x[CV + 1] = t;
            float hh[DS];
#pragma unroll
            for (int j = 0; j < DS; ++j) hh[j] = 0.0f;
#pragma unroll
            for (int i = 0; i < CV + 2; ++i) {
                const float xi = x[i];
#pragma unroll
                for (int j4 = 0; j4 < DS / 4; ++j4) {
                    const float4 w4 = reinterpret_cast<const float4*>(Wa + i * DS)[j4];
                    hh[4 * j4 + 0] = fmaf(xi, w4.x, hh[4 * j4 + 0]); hh[4 * j4 + 1] = fmaf(xi, w4.y, hh[4 * j4 + 1]);
                    hh[4 * j4 + 2] = fmaf(xi, w4.z, hh[4 * j4 + 2]); hh[4 * j4 + 3] = fmaf(xi, w4.w, hh[4 * j4 + 3]);
                }
            }
#pragma unroll
            for (int j = 0; j < DS; ++j) hh[j] = gelu_(hh[j] + ba[j]);
            float ee[DS];
#pragma unroll
            for (int j = 0; j < DS; ++j) ee[j] = 0.0f;
#pragma unroll
            for (int i = 0; i < DS; ++i) {
                const float hi_ = hh[i];
#pragma unroll
                for (int j4 = 0; j4 < DS / 4; ++j4) {
                    const float4 w4 = reinterpret_cast<const float4*>(Wb2 + i * DS)[j4];
                    ee[4 * j4 + 0] = fmaf(hi_, w4.x, ee[4 * j4 + 0]); ee[4 * j4 + 1] = fmaf(hi_, w4.y, ee[4 * j4 + 1]);
                    ee[4 * j4 + 2] = fmaf(hi_, w4.z, ee[4 * j4 + 2]); ee[4 * j4 + 3] = fmaf(hi_, w4.w, ee[4 * j4 + 3]);
                }
            }
#pragma unroll
            for (int j = 0; j < DS; ++j) { const float v = ee[j] + bb[j]; mx[j] = fmaxf(mx[j], v); sm[j] += v; }
        }
        float* Sc = RA + 64 * S;                            // half 1's partial pools (rows 64 .. 64 + 2 DS)
        if (hf) {
#pragma unroll
            for (int j = 0; j < DS; ++j) { Sc[j * S + r] = mx[j]; Sc[(DS + j) * S + r] = sm[j]; }
        }
        __syncthreads();
        if (!hf) {
#pragma unroll
            for (int j = 0; j < DS; ++j) {
                RA[j * S + r] = keep ? fmaxf(mx[j], Sc[j * S + r]) : 0.0f;
                RA[(DS + j) * S + r] = keep ? __fdiv_rn(sm[j] + Sc[(DS + j) * S + r], (float)NSMP) : 0.0f;
            }
        }
}

extern "C" __global__ void film_table(const float* __restrict__ z, const float* __restrict__ wb, float* __restrict__ sb) {
    const int o = blockIdx.x, n = threadIdx.x;              // 2 D threads
    const float* zr = z + (size_t)o * 128;
    const float* w = wb + O_WF + n;
    float acc = 0.0f;
#pragma unroll 8
    for (int k = 0; k < 128; ++k) acc = fmaf(__ldg(zr + k), __ldg(w + k * (2 * D)), acc);
    sb[(size_t)o * (2 * D) + n] = acc + __ldg(wb + O_BF + n);
}

extern "C" __global__ void __launch_bounds__(NT, 1)
fused_query(const float* __restrict__ vol, const float* __restrict__ lo, const float* __restrict__ hi,
            const float* __restrict__ sb, const long long* __restrict__ obj, const float* __restrict__ Y,
            const float* __restrict__ Yr, const unsigned char* __restrict__ valid, const float* __restrict__ geov,
            const int* __restrict__ fid,
            const float* __restrict__ wb, float* __restrict__ out, int B, int s_val, int s_geo) {
    extern __shared__ float4 smem4[];
    float* RA = reinterpret_cast<float*>(smem4);           // [REGION][S]: features [144][S] | A [D][S] + H [64][S]
    float* As = RA;
    float* Hs = RA + D * S;
    float* wbuf = RA + REGION * S;                         // 2 x WB
    const int tid = threadIdx.x;
    const int c0 = blockIdx.x * BC;
    STAMP(0);
    // ---------------- features (thread = row r, half hf of the channels / Fourier arguments) ----------------
    {
        const int r = tid & (R - 1), hf = tid >= R;
        const int tk = r & (TPC - 1);
        const int chain = min(c0 + r / TPC, B - 1);
        // slot tk: 1 .. NPT the nodes, NPT + 1 .. NQ the link points (link (tk - NPT - 1) / LF), else (the CLS slot and
        // the padding) node 0, unused
        const bool link = tk > NPT && tk <= NQ;
        const bool node = !link;
        const int lnk = link ? (tk - NPT - 1) / LFD : 0;
        const float fr = (link && ((tk - NPT - 1) % LFD)) ? FR1 : FR0;
        const int ia = link ? lnk : ((tk >= 1 && tk <= NPT) ? tk - 1 : 0), ib = link ? lnk + 1 : ia;
        const float* y = Y + (size_t)chain * (3 * NPT);
        const float* yr = Yr + (size_t)chain * (3 * NPT);
        float P[3], Q[3], Dd[3], cq[3], gp[3], fq[3];
        int i0[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float a = __ldg(y + ia * 3 + c), b = __ldg(y + ib * 3 + c);
            P[c] = node ? a : __fadd_rn(a, __fmul_rn(fr, __fsub_rn(b, a)));
            const float ar = __ldg(yr + ia * 3 + c), br = __ldg(yr + ib * 3 + c);
            Q[c] = node ? ar : __fadd_rn(ar, __fmul_rn(fr, __fsub_rn(br, ar)));
            Dd[c] = __fsub_rn(P[c], Q[c]);
        }
        const long long ob = obj[chain];
        float e2 = 0.0f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float l = __ldg(lo + ob * 3 + c), h = __ldg(hi + ob * 3 + c);
            cq[c] = fminf(fmaxf(P[c], l), h);
            const float e = __fsub_rn(P[c], cq[c]);
            e2 = __fadd_rn(e2, __fmul_rn(e, e));
            gp[c] = __fmul_rn(__fdiv_rn(__fsub_rn(cq[c], l), __fsub_rn(h, l)), (float)(G - 1));
            i0[c] = min(max((int)floorf(gp[c]), 0), G - 2);
            fq[c] = __fsub_rn(gp[c], (float)i0[c]);
        }
        const float out_d = __fmul_rn(__fsqrt_rn(e2), 10.0f);
        constexpr int CH = CV / 2;                          // channels of this half
        float acc[CH];
#pragma unroll
        for (int c = 0; c < CH; ++c) acc[c] = 0.0f;
        const float* vb = vol + (size_t)ob * (G * G * G) * CV + hf * CH;
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const float wx = dx ? fq[0] : __fsub_rn(1.0f, fq[0]);
#pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
                const float wy = dy ? fq[1] : __fsub_rn(1.0f, fq[1]);
#pragma unroll
                for (int dz = 0; dz < 2; ++dz) {
                    const float wz = dz ? fq[2] : __fsub_rn(1.0f, fq[2]);
                    const int vi = ((i0[0] + dx) * G + (i0[1] + dy)) * G + (i0[2] + dz);
                    const float w = __fmul_rn(__fmul_rn(wx, wy), wz);
                    if constexpr (CH % 4 == 0) {
#pragma unroll
                        for (int c4 = 0; c4 < CH / 4; ++c4) {
                            const float4 v = __ldg(reinterpret_cast<const float4*>(vb + (size_t)vi * CV) + c4);
                            acc[4 * c4 + 0] = __fadd_rn(acc[4 * c4 + 0], __fmul_rn(w, v.x)); acc[4 * c4 + 1] = __fadd_rn(acc[4 * c4 + 1], __fmul_rn(w, v.y));
                            acc[4 * c4 + 2] = __fadd_rn(acc[4 * c4 + 2], __fmul_rn(w, v.z)); acc[4 * c4 + 3] = __fadd_rn(acc[4 * c4 + 3], __fmul_rn(w, v.w));
                        }
                    } else {
#pragma unroll
                        for (int c2 = 0; c2 < CH / 2; ++c2) {
                            const float2 v = __ldg(reinterpret_cast<const float2*>(vb + (size_t)vi * CV) + c2);
                            acc[2 * c2 + 0] = __fadd_rn(acc[2 * c2 + 0], __fmul_rn(w, v.x)); acc[2 * c2 + 1] = __fadd_rn(acc[2 * c2 + 1], __fmul_rn(w, v.y));
                        }
                    }
                }
            }
        }
        float* F = RA;
#pragma unroll
        for (int c = 0; c < CH; ++c) F[(117 + hf * CH + c) * S + r] = acc[c];
        if (hf == 0) {
#pragma unroll
            for (int c = 0; c < 3; ++c) { F[c * S + r] = P[c]; F[(3 + c) * S + r] = Q[c]; F[(6 + c) * S + r] = Dd[c]; }
            F[(117 + CV) * S + r] = out_d;
        } else {
#pragma unroll
            for (int c = KIN; c < 144; ++c) F[c * S + r] = 0.0f;
        }
        // Fourier: the 54 (set, coordinate, octave) arguments, 27 per half; sin block then cos block per coordinate
#pragma unroll
        for (int st = 0; st < 3; ++st) {
            const float* V = st == 0 ? P : (st == 1 ? Q : Dd);
            const float sc = st == 2 ? 10.0f : 40.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    const int a = st * 18 + c * 6 + k;
                    if ((a < 27) == (hf == 0)) {
                        const float arg = __fmul_rn(V[c], sc * (float)(1 << k));
                        const int base = 9 + st * 36 + c * 12 + k;
                        float sv, cv;
                        sincosf(arg, &sv, &cv);
                        F[base * S + r] = sv;
                        F[(base + 6) * S + r] = cv;
                    }
                }
            }
        }
    }
    const int rg = tid >> 3, cg = tid & 7;
    const int cl = rg / RG;                                 // chain of this thread's rows (block-local)
    const int chain = min(c0 + cl, B - 1);
    const int tk0 = (rg % RG) * 4;                         // token of row i = tk0 + i
    // ---------------- token MLP 134 -> D -> D, embeddings, CLS, FiLM ----------------
    float X[4][NC];
    STAMP(1);
    {
        float acc[4][NC];
        zero_t(acc);
        gemm1<144, NC>(RA, wb + O_W1, D, wbuf, acc, nxt(wb + O_W1B, D, D, KC), tid);
        // ---------------- segment samples: NS lookups along each point's segment to its reference, per-sample MLP, pooled ----------------
        const int r = tid & (R - 1), hf = tid >= R;
        const int chs = min(c0 + r / TPC, B - 1);
        float P[3], Q[3], Pn[3], l[3], h[3];
        const long long obs = obj[chs];
        const int tks = r & (TPC - 1);
        const bool has_next = NODES && tks >= 1 && tks < NPT;    // a node with a next node (the link samples)
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            P[c] = RA[c * S + r]; Q[c] = RA[(3 + c) * S + r];
            Pn[c] = has_next ? RA[c * S + r + 1] : P[c];
            l[c] = __ldg(lo + obs * 3 + c); h[c] = __ldg(hi + obs * 3 + c);
        }
        const float* vbase = vol + (size_t)obs * (G * G * G) * CV;
        sample_pool<NS>(RA, wbuf, wb + O_SWA, vbase, P, Q, l, h, true, r, hf, tid);
        if constexpr (NODES) {
            gemm1<2 * DS, NC>(RA, wb + O_W1B, D, wbuf, acc, nxt(wb + O_W1C, D, D, KC), tid);
            // ---------------- link samples: NLS lookups along each node's segment to the next node ----------------
            const unsigned char* vs = valid + (size_t)chs * s_val;
            const bool keep = has_next && vs[tks - 1] != 0 && vs[tks] != 0;
            sample_pool<NLS>(RA, wbuf, wb + O_LWA, vbase, P, Pn, l, h, keep, r, hf, tid);
            gemm1<2 * DS, NC>(RA, wb + O_W1C, D, wbuf, acc, nxt(wb + O_W2, D, D, KC), tid);
        } else {
            gemm1<2 * DS, NC>(RA, wb + O_W1B, D, wbuf, acc, nxt(wb + O_W2, D, D, KC), tid);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[i][j] = gelu_(acc[i][j] + __ldg(wb + O_B1 + colx(cg, j)));
        store_t<NC, false>(As, acc, rg, cg);
        zero_t(acc);
        gemm1<D, NC>(As, wb + O_W2, D, wbuf, acc, nxt(wb + O_BLK + R_WK, D, D, KC / 2, wb + O_BLK + R_WQ), tid);
        const long long ob = obj[chain];
        const float* gv = geov + (size_t)chain * s_geo;
        const float* sbr = sb + (size_t)ob * (2 * D);
        const int fg = fid[chain];                          // the chain's finger (the identity embeddings)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tk = tk0 + i;
            const bool cls = tk == 0 || tk > NQ;            // the CLS slot (and the masked padding: its embedding)
            const bool node = tk <= NPT;
            const float ein = cls ? 0.0f : (node ? __fmul_rn(__ldg(gv + tk - 1), 100.0f)
                                                 : __fmul_rn(__ldg(gv + NPT + (tk - NPT - 1) / LFD), 10.0f));
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int c = colx(cg, j);
                float x;
                if (cls) {
                    x = __ldg(wb + O_CLS + c);
                } else {
                    x = __fadd_rn(acc[i][j], __ldg(wb + O_B2 + c));
                    if constexpr (NODES) {
                        x = __fadd_rn(x, __ldg(wb + O_ID + (fg * NPT + tk - 1) * D + c));
                    } else {
                        x = __fadd_rn(x, __ldg(wb + O_PT + (tk - 1) * D + c));
                        const float e = node ? fmaf(ein, __ldg(wb + O_RW + c), __ldg(wb + O_RB + c)) : fmaf(ein, __ldg(wb + O_LW + c), __ldg(wb + O_LB + c));
                        x = __fadd_rn(x, e);
                    }
                }
                X[i][j] = __fadd_rn(__fmul_rn(x, __fadd_rn(1.0f, __ldg(sbr + c))), __ldg(sbr + D + c));
            }
        }
    }
    STAMP(2);
    // chain validity: key bias of key slot j, row validity of the thread's rows (a link point is valid where both of its
    // link's nodes are; the padding never)
    const unsigned char* vb = valid + (size_t)chain * s_val;
    bool vn[NPT];
#pragma unroll
    for (int k = 0; k < NPT; ++k) vn[k] = vb[k] != 0;
    bool kv[TPC];
#pragma unroll
    for (int t = 0; t < TPC; ++t) {
        if (t == 0) kv[t] = true;
        else if (t <= NPT) kv[t] = vn[t - 1];
        else if (t <= NQ) kv[t] = vn[(t - NPT - 1) / LFD] && vn[(t - NPT - 1) / LFD + 1];
        else kv[t] = false;
    }
    const int src0 = ((rg & ~(RG - 1)) & 3) * 8 + cg;        // lane holding keys 0-3 of this chain (same column group);
    float* Ps_att = Hs;                                       // keys 4j' .. 4j' + 3 at lane src0 + 8 j'
    const int hh = cg >> 1;                                   // this thread's head
    // ---------------- self-attention blocks ----------------
#pragma unroll 1
    for (int L = 0; L < NL; ++L) {
        const float* wl = wb + O_BLK + L * BSTRIDE;
        STAMP(3 + 3 * L);
        {
            float y[4][NC];
            layer_norm(X, wl + R_N1G, wl + R_N1B, cg, y);
            store_t<NC, false>(As, y, rg, cg);
        }
        // q, k, v columns are packed head-contiguous: output j of column group cg = dim cg * NC + j (head cg / 2). The
        // scores go to the H tile (free until the MLP; the even lane of each head pair writes), the softmax runs per
        // (head, row) there (the even lane rows 0-1, the odd lane rows 2-3 of the row group), all within the warp.
        {
            float kk[4][NC], qq[4][NC];
            zero_t(kk);
            zero_t(qq);
            gemm<D, NC, 2, KC / 2>(As, wl + R_WK, wl + R_WQ, D, wbuf, kk, qq, nxt(wl + R_WV, D, D, KC), tid);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    kk[i][j] += __ldg(wl + R_BK + colx(cg, j));
                    qq[i][j] += __ldg(wl + R_BQ + colx(cg, j));
                }
#pragma unroll
            for (int j = 0; j < TPC; ++j) {
                float kj[NC];
#pragma unroll
                for (int d = 0; d < NC; ++d) kj[d] = __shfl_sync(0xffffffffu, kk[j & 3][d], src0 + (j >> 2) * 8);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float p = 0.0f;
#pragma unroll
                    for (int d = 0; d < NC; ++d) p = fmaf(qq[i][d], kj[d], p);
                    p += __shfl_xor_sync(0xffffffffu, p, 1);
                    if ((cg & 1) == 0) Ps_att[sidx(hh, rg * 4 + i, j)] = __fadd_rn(__fmul_rn(p, ATT_SCALE), kv[j] ? 0.0f : -1e9f);
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int row = rg * 4 + (cg & 1) * 2 + ii;
            float sc[TPC];
#pragma unroll
            for (int j = 0; j < TPC; ++j) sc[j] = Ps_att[sidx(hh, row, j)];
            float m = sc[0];
#pragma unroll
            for (int j = 1; j < TPC; ++j) m = fmaxf(m, sc[j]);
            float l = 0.0f;
#pragma unroll
            for (int j = 0; j < TPC; ++j) { sc[j] = expf(sc[j] - m); l += sc[j]; }
#pragma unroll
            for (int j = 0; j < TPC; ++j) Ps_att[sidx(hh, row, j)] = sc[j] / l;
        }
        __syncwarp();
        STAMP(4 + 3 * L);
        {
            float vv[4][NC], o[4][NC];
            zero_t(vv);
            gemm1<D, NC>(As, wl + R_WV, D, wbuf, vv, nxt(wl + R_WO, D, D, KC), tid);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < NC; ++j) vv[i][j] += __ldg(wl + R_BV + colx(cg, j));
            zero_t(o);
#pragma unroll
            for (int j = 0; j < TPC; ++j) {
                float pj[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) pj[i] = Ps_att[sidx(hh, rg * 4 + i, j)];
#pragma unroll
                for (int d = 0; d < NC; ++d) {
                    const float vjd = __shfl_sync(0xffffffffu, vv[j & 3][d], src0 + (j >> 2) * 8);
#pragma unroll
                    for (int i = 0; i < 4; ++i) o[i][d] = fmaf(pj[i], vjd, o[i][d]);
                }
            }
            store_t<NC, true>(As, o, rg, cg);              // rows = attention dims cg * NC + d (natural Wo rows)
            zero_t(vv);
            gemm1<D, NC>(As, wl + R_WO, D, wbuf, vv, nxt(wl + R_WM1, HD, 64, KC), tid);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < NC; ++j) X[i][j] = X[i][j] + (vv[i][j] + __ldg(wl + R_BO + colx(cg, j)));
        }
        STAMP(5 + 3 * L);
        // MLP D -> 2 D -> D, hidden in passes of 64
        {
            float y[4][NC];
            layer_norm(X, wl + R_N2G, wl + R_N2B, cg, y);
            store_t<NC, false>(As, y, rg, cg);
        }
        float acc2[4][NC];
        zero_t(acc2);
#pragma unroll 1
        for (int hp = 0; hp < NHP; ++hp) {
            float hh[4][8];
            zero_t(hh);
            gemm1<D, 8>(As, wl + R_WM1 + hp * 64, HD, wbuf, hh, nxt(wl + R_WM2 + hp * 64 * D, D, D, KC), tid);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) hh[i][j] = gelu_(hh[i][j] + __ldg(wl + R_BM1 + hp * 64 + colx(cg, j)));
            store_t<8, false>(Hs, hh, rg, cg);
            const Nxt nx = hp + 1 < NHP ? nxt(wl + R_WM1 + (hp + 1) * 64, HD, 64, KC)
                         : (L + 1 < NL ? nxt(wl + BSTRIDE + R_WK, D, D, KC / 2, wl + BSTRIDE + R_WQ) : nxt(nullptr, 0, 0, 0));
            gemm1<64, NC>(Hs, wl + R_WM2 + hp * 64 * D, D, wbuf, acc2, nx, tid);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < NC; ++j) X[i][j] = X[i][j] + (acc2[i][j] + __ldg(wl + R_BM2 + colx(cg, j)));
    }
    STAMP(9);
    // ---------------- output LayerNorm, the head on every node token: raw per node ----------------
    {
        float y[4][NC];
        layer_norm(X, wb + O_ONG, wb + O_ONB, cg, y);
        store_t<NC, false>(As, y, rg, cg);                  // (A free: the last GEMM ended with a barrier)
        float hh[4][NC];
        zero_t(hh);
        gemm1<D, NC>(As, wb + O_WH1, D, wbuf, hh, nxt(nullptr, 0, 0, 0), tid);
        float part[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            part[i] = 0.0f;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int c = colx(cg, j);
                part[i] = fmaf(gelu_(hh[i][j] + __ldg(wb + O_BH1 + c)), __ldg(wb + O_WH2 + c), part[i]);
            }
            part[i] += __shfl_xor_sync(0xffffffffu, part[i], 1);   // the row's D columns: the 8 column groups
            part[i] += __shfl_xor_sync(0xffffffffu, part[i], 2);
            part[i] += __shfl_xor_sync(0xffffffffu, part[i], 4);
        }
        if (cg == 0 && c0 + cl < B) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tk = tk0 + i;
                if (tk >= 1 && tk <= NPT) out[(size_t)(c0 + cl) * NPT + tk - 1] = part[i] + __ldg(wb + O_BH2);
            }
        }
    }
    STAMP(10);
}
"""


def _ok(res, what):
    from cuda.bindings import driver as cu, nvrtc
    err = res[0]
    good = (err == cu.CUresult.CUDA_SUCCESS) if isinstance(err, cu.CUresult) else (err == nvrtc.nvrtcResult.NVRTC_SUCCESS)
    if not good:
        raise RuntimeError(f"{what}: {err}")
    return res[1] if len(res) == 2 else res[1:]


class _Module:
    """NVRTC-compiled module (once per process and (grid, d, layers, volume channels, samples, sample width, chain
    nodes, link points, link samples))."""
    _cache = {}

    def __init__(self, G, D, NL, CV, NS, DS, NPT, LF, NLS, dev):
        from cuda.bindings import driver as cu, nvrtc
        torch.cuda.init()
        torch.empty(1, device=dev)                               # the primary context is current on this thread
        major, minor = torch.cuda.get_device_capability(dev)
        self.G, self.D, self.NL, self.smem = G, D, NL, smem_bytes(D)
        src = _src(G, D, NL, CV, NS, DS, NPT, LF, NLS)
        prog = _ok(nvrtc.nvrtcCreateProgram(src.encode(), b"lp_fusedq.cu", 0, [], []), "nvrtcCreateProgram")
        # NVRTC 12.9's built-in ptxas segfaults on the d 96 / 3-block / segment-sample module (lp_fusedq4.py, 11-25,
        # reproducible, any CV, with or without -lineinfo) and on the d 96 / 2-block node layout (11-29): every d 96
        # module is compiled to PTX and assembled by the driver's JIT at cuModuleLoadData.
        self.ptx_jit = D >= 96
        arch = f"--gpu-architecture=compute_{major}{minor}" if self.ptx_jit else f"--gpu-architecture=sm_{major}{minor}"
        opts = [arch.encode(), b"-std=c++17", b"--fmad=true", b"-lineinfo"]
        res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if res[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            n = _ok(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        if self.ptx_jit:
            n = _ok(nvrtc.nvrtcGetPTXSize(prog), "ptx size")
            image = b" " * n
            _ok(nvrtc.nvrtcGetPTX(prog, image), "ptx")
        else:
            n = _ok(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
            image = b" " * n
            _ok(nvrtc.nvrtcGetCUBIN(prog, image), "cubin")
        self.cubin = image
        self.mod = _ok(cu.cuModuleLoadData(image), "cuModuleLoadData")
        self.fq = _ok(cu.cuModuleGetFunction(self.mod, b"fused_query"), "fused_query")
        self.ft = _ok(cu.cuModuleGetFunction(self.mod, b"film_table"), "film_table")
        _ok(cu.cuFuncSetAttribute(self.fq, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem), "smem attr")
        A = cu.CUfunction_attribute
        self.regs = _ok(cu.cuFuncGetAttribute(A.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fq), "regs")
        self.local = _ok(cu.cuFuncGetAttribute(A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fq), "local")

    @classmethod
    def get(cls, G, D, NL, CV, NS, DS, NPT, LF, NLS, dev):
        key = (G, D, NL, CV, NS, DS, NPT, LF, NLS, str(dev))
        if key not in cls._cache:
            cls._cache[key] = cls(G, D, NL, CV, NS, DS, NPT, LF, NLS, dev)
        return cls._cache[key]


def _argument_array(args):
    """The cuLaunchKernel parameter array of ``args`` (tensors by their data pointer, Python ints as int): (array,
    keep-alive list)."""
    cargs = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a) for a in args]
    return (ctypes.c_void_p * len(cargs))(*[ctypes.addressof(c) for c in cargs]), cargs


def _launch(func, grid, block, smem, params) -> None:
    from cuda.bindings import driver as cu

    _ok(cu.cuLaunchKernel(func, grid, 1, 1, block, 1, 1, smem, cu.CUstream(torch.cuda.current_stream().cuda_stream),
                          ctypes.addressof(params), 0), "cuLaunchKernel")


def pack_weights(weights: dict, d: int, layers: int, channels: int, samples: int, nodes: int, link_points: int,
                 link_samples: int, device) -> torch.Tensor:
    """The kernel's flat weight buffer (_layout; matrices W^T, the q / k / v columns head-permuted, the token MLP's
    first layer split into its point rows W1, its pooled-sample rows W1B and - the node layout, ``link_samples`` > 0 -
    its pooled link-sample rows W1C) from the chain query's parameters ``weights`` (name -> tensor, the state_dict
    names of the rope v3 line's lp_ropenet5.ChainQuery5) of a query with ``channels`` volume channels, ``samples``
    segment samples per point, ``nodes`` chain nodes and ``link_points`` points per link."""
    off, boff, bstride, total = _layout(d, layers, channels, samples, SAMPLE_WIDTH, query_points(nodes, link_points),
                                        nodes)
    perm = torch.as_tensor(_headperm(d), device=device)
    buf = torch.zeros(total, dtype=torch.float32, device=device)
    inputs = kin_(channels)

    def w(name):
        return weights[name].to(device=device, dtype=torch.float32)

    def put(offset, value):
        value = value.reshape(-1)
        buf[offset:offset + value.numel()] = value

    token = w("tok.0.weight").t()
    first = torch.zeros(KPAD_, d, device=device)
    first[:inputs] = token[:inputs]
    put(off["W1"], first)
    put(off["B1"], w("tok.0.bias"))
    put(off["W1B"], token[inputs:inputs + 2 * SAMPLE_WIDTH])
    put(off["SWA"], w("smp.0.weight").t())
    put(off["SBA"], w("smp.0.bias"))
    put(off["SWB"], w("smp.2.weight").t())
    put(off["SBB"], w("smp.2.bias"))
    put(off["W2"], w("tok.2.weight").t())
    put(off["B2"], w("tok.2.bias"))
    if link_samples:
        put(off["W1C"], token[inputs + 2 * SAMPLE_WIDTH:inputs + 4 * SAMPLE_WIDTH])
        put(off["LWA"], w("lnk.0.weight").t())
        put(off["LBA"], w("lnk.0.bias"))
        put(off["LWB"], w("lnk.2.weight").t())
        put(off["LBB"], w("lnk.2.bias"))
        put(off["ID"], w("id_emb"))
    else:
        put(off["PT"], w("pt_emb"))
        put(off["RW"], w("rad_emb.weight")[:, 0])
        put(off["RB"], w("rad_emb.bias"))
        put(off["LW"], w("len_emb.weight")[:, 0])
        put(off["LB"], w("len_emb.bias"))
    put(off["CLS"], w("cls"))
    put(off["WF"], w("film.weight").t())
    put(off["BF"], w("film.bias"))
    for block in range(layers):
        base = off["BLK"] + block * bstride
        p = f"blocks.{block}."
        qkv, qkv_bias = w(p + "qkv.weight"), w(p + "qkv.bias")
        for name, value in (("N1G", w(p + "n1.weight")), ("N1B", w(p + "n1.bias")),
                            ("WQ", qkv[:d].t()[:, perm]), ("BQ", qkv_bias[:d][perm]),
                            ("WK", qkv[d:2 * d].t()[:, perm]), ("BK", qkv_bias[d:2 * d][perm]),
                            ("WV", qkv[2 * d:].t()[:, perm]), ("BV", qkv_bias[2 * d:][perm]),
                            ("WO", w(p + "o.weight").t()), ("BO", w(p + "o.bias")),
                            ("N2G", w(p + "n2.weight")), ("N2B", w(p + "n2.bias")),
                            ("WM1", w(p + "mlp.0.weight").t()), ("BM1", w(p + "mlp.0.bias")),
                            ("WM2", w(p + "mlp.2.weight").t()), ("BM2", w(p + "mlp.2.bias"))):
            put(base + boff[name], value)
    put(off["ONG"], w("out_n.weight"))
    put(off["ONB"], w("out_n.bias"))
    put(off["WH1"], w("head.0.weight").t())
    put(off["BH1"], w("head.0.bias"))
    put(off["WH2"], w("head.2.weight")[0])
    put(off["BH2"], w("head.2.bias"))
    return buf


class FusedChainQuery:
    """The chain query of a fixed set of objects on one CUDA device: the weights packed once, the FiLM table computed
    once (film_table, one launch at construction), then ``bind(...)`` fixes the per-chain buffers of a batch (all
    persistent: their pointers are packed once) and ``__call__()`` is one launch of fused_query writing raw (B, n)
    per node."""

    def __init__(self, weights: dict, grid: int, d: int, layers: int, samples: int, nodes: int, link_points: int,
                 link_samples: int, volume: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, latent: torch.Tensor):
        if d not in (64, 96) or layers < 1:
            raise ValueError(f"The fused chain query supports d 64 / 96 and at least one block, got d {d}, {layers}.")
        self.device = volume.device
        self.grid, self.d, self.layers = int(grid), int(d), int(layers)
        self.nodes, self.link_points, self.link_samples = int(nodes), int(link_points), int(link_samples)
        self.chains_per_block = chains_per_block(self.nodes, self.link_points)
        self.channels, self.samples = int(volume.shape[-1]), int(samples)
        self.weights = pack_weights(weights, self.d, self.layers, self.channels, self.samples, self.nodes,
                                    self.link_points, self.link_samples, self.device)
        self.volume, self.lo, self.hi = volume.contiguous(), lo.contiguous(), hi.contiguous()
        self.module = _Module.get(self.grid, self.d, self.layers, self.channels, self.samples, SAMPLE_WIDTH,
                                  self.nodes, self.link_points, self.link_samples, self.device)
        self.latent = latent.contiguous()
        self.film = torch.empty(latent.shape[0], 2 * self.d, dtype=torch.float32, device=self.device)
        self._film_params = _argument_array([self.latent, self.weights, self.film])
        _launch(self.module.ft, latent.shape[0], 2 * self.d, 0, self._film_params[0])
        self._params = None

    def bind(self, obj: torch.Tensor, points: torch.Tensor, reference: torch.Tensor, valid: torch.Tensor,
             geometry: torch.Tensor, finger: torch.Tensor, out: torch.Tensor) -> None:
        """The batch: ``obj`` (B,) int64 object rows, ``points`` / ``reference`` (B, n, 3) float32 contiguous chain
        nodes and their reference (n the query's nodes), ``valid`` (B, n) uint8, ``geometry`` (B, 3 n - 1) float32
        (node radii, link bounds x 10, validity), ``finger`` (B,) int32 each chain's finger 0 .. 4 (the node layout's
        identity embeddings), ``out`` (B, n) float32 raw per node - persistent buffers (their storage is packed
        once)."""
        count, n = int(points.shape[0]), self.nodes
        if not (obj.dtype == torch.int64 and points.dtype == reference.dtype == geometry.dtype == out.dtype
                == torch.float32 and valid.dtype == torch.uint8 and points.is_contiguous() and reference.is_contiguous()
                and valid.stride(-1) == 1 and geometry.stride(-1) == 1 and tuple(points.shape) == (count, n, 3)
                and tuple(reference.shape) == (count, n, 3) and valid.shape[-1] == n and geometry.shape[-1] == 3 * n - 1
                and finger.dtype == torch.int32 and finger.is_contiguous() and tuple(finger.shape) == (count,)
                and out.is_contiguous() and out.numel() == count * n):
            raise ValueError("The fused chain query's batch buffers have the wrong dtype or layout.")
        self.count = count
        self._params = _argument_array([self.volume, self.lo, self.hi, self.film, obj, points, reference, valid,
                                        geometry, finger, self.weights, out, count, valid.stride(0), geometry.stride(0)])

    def __call__(self) -> None:
        params, _ = self._params
        per = self.chains_per_block
        _launch(self.module.fq, (self.count + per - 1) // per, NT_, self.module.smem, params)


__all__ = ["LINK_POINT_FRACTIONS", "SAMPLE_WIDTH", "FusedChainQuery", "chains_per_block", "pack_weights", "query_points",
           "token_slots"]
