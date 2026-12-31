#include "attention.cuh"
// Fused scaled dot-product attention. Twin of crates/reference/src/attention.rs: equal, op for
// op, to softmax((q @ k^T) * scale + mask) @ v built from the unfused kernels, including
// the dtype rounding of every intermediate (R = T::load(T::store(.))).
// One (256 threads) per query row; q/o row-major [B, H, Tq, D]; k/v [B, Hkv, Tk, D]
// with rows contiguous and heads kv_hs elements apart (views of a cache buffer); D <= 512.
// KV: the storage type of K and V (T, or f16/bf16 under f32 T: a 16-bit KV cache store,
// docs/FP_CONTRACT_KV_DTYPE.md), widened exactly by KV::load where T would load them.
// Three passes over keys (rx_imax, sum, output) recompute scores: same inputs and ops -> same
// bits, so there is no context-length limit from memory.

#define RX_WRAP_attention(NAME, T, KV)                                                                                 \
    RX_KERNEL void NAME(const typename T::bits *Q, const typename KV::bits *K, const typename KV::bits *V,             \
                        typename T::bits *O, const RxAttnParams P) {                                                   \
        attention<T, KV>(Q, K, V, O, P, blockIdx.x, threadIdx.x, rx_lane(), threadIdx.x / 32u);                        \
    }
template <typename T, typename KV>
RX_DEVICE void attention(const typename T::bits *Q, const typename KV::bits *K, const typename KV::bits *V,
                         typename T::bits *O, const RxAttnParams &P, u32 row, u32 t, u32 lane, u32 sg) {
    __shared__ float partial[RX_TG / RX_SIMD];
    __shared__ float pblk[RX_TG];
    const u32 i = row % P.tq;
    const u32 h = (row / P.tq) % P.h;
    const u32 b = row / (P.tq * P.h);
    const u32 hk = h / (P.h / P.hkv);
    const typename T::bits *q = Q + u64(row) * P.d;
    const typename KV::bits *k = K + (u64(b) * P.hkv + hk) * u64(P.kv_hs);
    const typename KV::bits *v = V + (u64(b) * P.hkv + hk) * u64(P.kv_hs);

    float m = -rx_inf();
    for (u64 j = t; j < P.tk; j += RX_TG)
        m = rx_max(m, rx_flush(rx_attn_score<T, KV>(q, k, u32(j), i, P)));
    m = rx_tg_max(m, partial, lane, sg);

    float s = 0.0f;
    for (u64 j = t; j < P.tk; j += RX_TG)
        s = rx_add(s, rx_exp(rx_sub(rx_attn_score<T, KV>(q, k, u32(j), i, P), m)));
    s = rx_tg_sum(s, partial, lane, sg);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (u64 j0 = 0; j0 < P.tk; j0 += RX_TG) {
        u64 j = j0 + t;
        pblk[t] = j < P.tk ? rx_round<T>(rx_div(rx_exp(rx_sub(rx_attn_score<T, KV>(q, k, u32(j), i, P), m)), s)) : 0.0f;
        __syncthreads();
        u32 jmax = rx_imin(RX_TG, P.tk - u32(j0)); // never rx_fma against padding
        if (t < P.d) {
            for (u32 jj = 0; jj < jmax; ++jj)
                acc0 = rx_fma(pblk[jj], KV::load(v[u64(j0 + jj) * P.d + t]), acc0);
        }
        if (t + RX_TG < P.d) {
            for (u32 jj = 0; jj < jmax; ++jj)
                acc1 = rx_fma(pblk[jj], KV::load(v[u64(j0 + jj) * P.d + t + RX_TG]), acc1);
        }
        __syncthreads();
    }
    if (t < P.d) O[u64(row) * P.d + t] = T::store(acc0);
    if (t + RX_TG < P.d) O[u64(row) * P.d + t + RX_TG] = T::store(acc1);
}

RX_WRAP_attention(attention_f32, RxF32, RxF32) RX_WRAP_attention(attention_f16, RxF16, RxF16)
    RX_WRAP_attention(attention_bf16, RxBF16, RxBF16) RX_WRAP_attention(attention_f32_kvf16, RxF32, RxF16)
        RX_WRAP_attention(attention_f32_kvbf16, RxF32, RxBF16)

// ---------------------------------------------------------------------------------------
// Decode schedule (few query rows): the same computation as `attention` in three stages,
// with the dtype-rounded scores and probabilities stored as dtype bits in a scratch
// buffer [rows, Tk]. Storing an already-rounded value is exact, and every stage repeats
// the fused kernel's ops in the same order, so the result is bit-identical; only the
// parallelism differs: scores use rows * Tk threads instead of one per row,
// and P @ V one serial chain per output element.
// Row passes: a dispatch covers rows r0 .. r0 + n (row = (b * H + h) * Tq + i), scratch row
// r - r0, so the scratch stays under the decode cap (docs/FP_CONTRACT_ATTENTION_SCRATCH.md).
// Rows never interact, so the passes change no bit; a row past the cap runs `attention`.

// Stage 1: S[row, j] = score (the full rounding sequence of rx_attn_score). One per
// (key, query row): Tk * rows-way parallel. (Sharing each key across a GQA group's rows in
// one was measured slower: parallelism matters more than the repeated reads, which
// the cache absorbs.) Grid (Tk, rows).
#define RX_WRAP_attn_scores(NAME, T, KV)                                                                               \
    RX_KERNEL void NAME(const typename T::bits *Q, const typename KV::bits *K, typename T::bits *S,                    \
                        const RxAttnParams P, const u32 r0) {                                                          \
        attn_scores<T, KV>(                                                                                            \
            Q, K, S, P, r0,                                                                                            \
            RxU3(u32(rx_tid()), blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z),         \
            RxU3(threadIdx.x, threadIdx.y, threadIdx.z), RxU3(blockDim.x, blockDim.y, blockDim.z));                    \
    }
            template <typename T, typename KV>
            RX_DEVICE void attn_scores(const typename T::bits *Q, const typename KV::bits *K, typename T::bits *S,
                                       const RxAttnParams &P, const u32 &r0, RxU3 gid, RxU3 lt, RxU3 tpg) {
    __shared__ typename T::bits qs[RX_ATTN_MAX_D];
    const u32 j = gid.x, row = r0 + gid.y;
    for (u32 dd = lt.x; dd < P.d; dd += tpg.x)
        qs[dd] = Q[u64(row) * P.d + dd];
    __syncthreads();
    if (j >= P.tk) return;
    const u32 i = row % P.tq, h = (row / P.tq) % P.h, b = row / (P.tq * P.h);
    const u32 hk = h / (P.h / P.hkv);
    const typename KV::bits *k = K + (u64(b) * P.hkv + hk) * u64(P.kv_hs) + u64(j) * P.d;
    float acc = 0.0f;
    for (u32 dd = 0; dd < P.d; ++dd)
        acc = rx_fma(T::load(qs[dd]), KV::load(k[dd]), acc);
    float s = rx_round<T>(acc);
    s = rx_round<T>(rx_mul(s, P.scale));
    if (P.masked != 0u) {
        bool vis = rx_attn_visible(i, j, P);
        s = rx_round<T>(rx_add(s, (vis ? 0.0f : -rx_inf())));
    }
    S[u64(gid.y) * P.tk + j] = T::store(s);
}

// Stage 2: per row, the fused kernel's rx_imax and sum (same per-strided order, same
// tree), then S[row, j] <- R(exp(s - m) / sum) in place. One (RX_TG) per row.
// KV (here and in attn_softmax_mm) is unused: one pipeline name per (T, KV) for every stage.
#define RX_WRAP_attn_softmax(NAME, T, KV)                                                                              \
    RX_KERNEL void NAME(typename T::bits *S, const RxAttnParams P) {                                                   \
        attn_softmax<T, KV>(S, P, blockIdx.x, threadIdx.x, rx_lane(), threadIdx.x / 32u);                              \
    }
template <typename T, typename KV>
RX_DEVICE void attn_softmax(typename T::bits *S, const RxAttnParams &P, u32 row, u32 t, u32 lane, u32 sg) {
    __shared__ float partial[RX_TG / RX_SIMD];
    typename T::bits *s_row = S + u64(row) * P.tk;
    float m = -rx_inf();
    for (u64 j = t; j < P.tk; j += RX_TG)
        m = rx_max(m, rx_flush(T::load(s_row[j])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (u64 j = t; j < P.tk; j += RX_TG)
        s = rx_add(s, rx_exp(rx_sub(T::load(s_row[j]), m)));
    s = rx_tg_sum(s, partial, lane, sg);
    for (u64 j = t; j < P.tk; j += RX_TG)
        s_row[j] = T::store(rx_div(rx_exp(rx_sub(T::load(s_row[j]), m)), s));
}

// Stage 3: O[row, dd] = chain over j of rx_fma(p_j, v[j, dd], acc), j order as in the fused
// kernel. One per (row, dd). Few rows means few chains, each Tk i64 and bound by
// memory round trips, so each step issues RX_PV_U key loads before the FMAs that use them.
// Grid (d, rows).
#define RX_PV_U 32 // measured on M3 Ultra: 16 / 32 / 64 -> 536 / 473 / 1330 us at 8k keys (64 spills)
#define RX_WRAP_attn_pv(NAME, T, KV)                                                                                   \
    RX_KERNEL void NAME(const typename T::bits *S, const typename KV::bits *V, typename T::bits *O,                    \
                        const RxAttnParams P, const u32 r0) {                                                          \
        attn_pv<T, KV>(                                                                                                \
            S, V, O, P, r0,                                                                                            \
            RxU3(u32(rx_tid()), blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z));        \
    }
template <typename T, typename KV>
RX_DEVICE void attn_pv(const typename T::bits *S, const typename KV::bits *V, typename T::bits *O,
                       const RxAttnParams &P, const u32 &r0, RxU3 gid) {
    const u32 dd = gid.x, row = r0 + gid.y;
    if (dd >= P.d) return;
    const u32 h = (row / P.tq) % P.h, b = row / (P.tq * P.h);
    const u32 hk = h / (P.h / P.hkv);
    const typename T::bits *p = S + u64(gid.y) * P.tk;
    const typename KV::bits *v = V + (u64(b) * P.hkv + hk) * u64(P.kv_hs) + dd;
    float acc = 0.0f;
    u32 j = 0;
    for (; P.tk - j >= RX_PV_U; j += RX_PV_U) {
        float pv[RX_PV_U], vv[RX_PV_U];
        for (u32 u = 0; u < RX_PV_U; ++u) {
            pv[u] = T::load(p[j + u]);
            vv[u] = KV::load(v[u64(j + u) * P.d]);
        }
        for (u32 u = 0; u < RX_PV_U; ++u)
            acc = rx_fma(pv[u], vv[u], acc);
    }
    for (; j < P.tk; ++j)
        acc = rx_fma(T::load(p[j]), KV::load(v[u64(j) * P.d]), acc);
    O[u64(row) * P.d + dd] = T::store(acc);
}

// ---------------------------------------------------------------------------------------

#define RX_ATTN_STAGE(DT, T, KV)                                                                                       \
    RX_WRAP_attn_scores(attn_scores_##DT, T, KV) RX_WRAP_attn_softmax(attn_softmax_##DT, T, KV)                        \
        RX_WRAP_attn_pv(attn_pv_##DT, T, KV)
RX_ATTN_STAGE(f32, RxF32, RxF32)
RX_ATTN_STAGE(f16, RxF16, RxF16)
RX_ATTN_STAGE(bf16, RxBF16, RxBF16)
RX_ATTN_STAGE(f32_kvf16, RxF32, RxF16)
RX_ATTN_STAGE(f32_kvbf16, RxF32, RxBF16)

RX_KERNEL void attn_params_size(u32 *out, u32 n) {
    if (n != 0 && rx_tid() == 0) out[0] = sizeof(RxAttnParams);
}
RX_KERNEL void cuda_echo_attention(RxAttnParams p, u32 *out) {
    if (rx_tid() != 0) return;
    out[0] = p.b;
    out[1] = p.h;
    out[2] = p.hkv;
    out[3] = p.tq;
    out[4] = p.tk;
    out[5] = p.d;
    out[6] = p.offset;
    out[7] = p.window;
    out[8] = p.masked;
    out[9] = __float_as_uint(p.scale);
    out[10] = p.kv_hs;
}
