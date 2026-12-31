#include "gguf_blocks.cuh"
#include "gguf_tiles.cuh"
#include "math.cuh"
#include "reduce.cuh"

struct RxGatherParams {
    i64 x_ts, x_js, x_cs, x_off;
    i64 w_es, w_ns, w_ks, w_off;
    u32 t, kk, n, k;
    u32 e, idx_off, max_items, aux;
};
static_assert(sizeof(RxGatherParams) == 96 && alignof(RxGatherParams) == 8);
static_assert(__builtin_offsetof(RxGatherParams, w_es) == 32 && __builtin_offsetof(RxGatherParams, aux) == 92);

struct alignas(16) RxMoeGrid {
    u32 x[4];
};
static_assert(sizeof(RxMoeGrid) == 16);

RX_DEVICE i64 rx_gather_a(const RxGatherParams &p, u32 row) {
    return p.x_off + i64(row / p.kk) * p.x_ts + i64(row % p.kk) * p.x_js;
}
RX_DEVICE u64 rx_gather_expert(const RxGatherParams &p, u32 expert, u32 rows) {
    return u64(expert) * (p.w_es != 0 ? u64(p.w_es) : rows);
}

struct RxGatherRows {
    const RxGatherParams &p;
    const u32 *rows;
    RX_DEVICE u64 output(u32 row) const { return rows[row]; }
    RX_DEVICE i64 input(u32 row, u32 k) const { return rx_gather_a(p, rows[row]) + i64(k) * p.x_cs; }
};

template <class T, RxGguf F, bool Transpose, u32 Rows>
RX_DEVICE void rx_gguf_gather_tile(const typename T::bits *a, RxGgufPlanes planes, typename T::bits *out,
                                   const RxGatherParams &p, const u32 *scratch) {
    const u32 item = blockIdx.y;
    if (item >= scratch[0]) return;
    const u32 *record = scratch + 1u + 3u * item;
    const u32 expert = record[0], len = record[2];
    const u32 *rows = scratch + 1u + 3u * p.max_items + record[1];
    if (expert >= p.e) {
        for (u32 t = rx_block_thread(); t < len * 64u; t += rx_block_threads()) {
            const u32 col = blockIdx.x * 64u + t % 64u;
            if (col < p.n) out[u64(rows[t / 64]) * p.n + col] = T::store(rx_nan());
        }
        return;
    }
    constexpr u32 row_items = Transpose && Rows == 64 ? 8 : 4;
    const u64 weight_row = rx_gather_expert(p, expert, Transpose ? p.k : p.n);
    rx_qtile<T, Rows, row_items, !Transpose>(a, out, RxGatherRows{p, rows},
                                             RxGgufWeight<F, T, Transpose>{planes, weight_row}, len, p.n, p.k);
}

RX_DEVICE float rx_moe_tanh(float x) {
    const float a = rx_abs(x);
    if (rx_flush(a) < 0.625f) {
        const float z = rx_mul(x, x);
        float p = rx_add(rx_mul(z, -5.7049887e-3f), 2.063909e-2f);
        p = rx_add(rx_mul(p, z), -5.3739716e-2f);
        p = rx_add(rx_mul(p, z), 1.3331442e-1f);
        p = rx_add(rx_mul(p, z), -3.333328e-1f);
        return rx_add(x, rx_mul(x, rx_mul(z, p)));
    }
    const float e = rx_exp(rx_mul(a, -2.0f));
    const float magnitude = rx_div(rx_sub(1.0f, e), rx_add(1.0f, e));
    return rx_flush(x) < 0.0f ? -magnitude : magnitude;
}

RX_DEVICE float rx_moe_activation(float g, float u, u32 aux) {
    if (aux == 1) {
        const float poly = rx_add(1.0f, rx_mul(0.044715f, rx_mul(g, g)));
        const float arg = rx_mul(rx_mul(0.7978846f, g), poly);
        return rx_mul(rx_mul(rx_mul(0.5f, g), rx_add(1.0f, rx_moe_tanh(arg))), u);
    }
    const float neg = rx_canon(rx_mul(g, __uint_as_float(aux)));
    const float d = rx_canon(rx_add(1.0f, rx_exp(neg)));
    return rx_mul(rx_canon(rx_div(g, d)), u);
}

template <class T, RxGguf F, u32 Cols, bool Fused>
RX_DEVICE void rx_gguf_gather_vec(const typename T::bits *a, RxGgufPlanes gate, RxGgufPlanes up, typename T::bits *out,
                                  const RxGatherParams &p, const u32 *idx) {
    const u32 row = blockIdx.y, n0 = blockIdx.x * Cols, col = n0 + threadIdx.x;
    const u32 expert = idx[u64(p.idx_off) + row];
    const bool writes = threadIdx.x < Cols && col < p.n;
    if (expert >= p.e) {
        if (writes) out[u64(row) * p.n + col] = T::store(rx_nan());
        return;
    }
    const u64 weight_row = rx_gather_expert(p, expert, p.n);
    a += rx_gather_a(p, row);
    float result = rx_qmv<T, Cols>(a, p.x_cs, RxGgufWeight<F, T, false>{gate, weight_row}, n0, p.n, p.k);
    if constexpr (Fused) {
        const float u = rx_qmv<T, Cols>(a, p.x_cs, RxGgufWeight<F, T, false>{up, weight_row}, n0, p.n, p.k);
        result = rx_moe_activation(T::load(T::store(result)), T::load(T::store(u)), p.aux);
    }
    if (writes) out[u64(row) * p.n + col] = T::store(result);
}

#define RX_GATHER_TILE(NAME, F, T, TR, R)                                                                              \
    RX_KERNEL void NAME(const T::bits *a, const void *qs, const void *meta, const void *, T::bits *out,                \
                        RxGatherParams p, const void *, const u32 *scratch) {                                          \
        rx_gguf_gather_tile<T, F, TR, R>(a, {qs, meta, TR ? p.n : p.k}, out, p, scratch);                              \
    }
#define RX_GATHER_VEC(NAME, F, T, C)                                                                                   \
    RX_KERNEL void NAME(const T::bits *a, const void *qs, const void *meta, const void *, T::bits *out,                \
                        RxGatherParams p, const u32 *idx) {                                                            \
        rx_gguf_gather_vec<T, F, C, false>(a, {qs, meta, p.k}, {}, out, p, idx);                                       \
    }
#define RX_GATHER_FUSED(NAME, F, T, C)                                                                                 \
    RX_KERNEL void NAME(const T::bits *a, const void *gq, const void *gm, const void *uq, T::bits *out,                \
                        RxGatherParams p, const u32 *idx, const void *um) {                                            \
        rx_gguf_gather_vec<T, F, C, true>(a, {gq, gm, p.k}, {uq, um, p.k}, out, p, idx);                               \
    }
#define RX_GGUF_MOE(FN, F, DT, T)                                                                                      \
    RX_GATHER_TILE(gather_gguf_qmatmul_##FN##_##DT, F, T, false, 64)                                                   \
    RX_GATHER_TILE(gather_gguf_qmatmul_small_##FN##_##DT, F, T, false, 32)                                             \
    RX_GATHER_TILE(gather_gguf_qmatmul_t_##FN##_##DT, F, T, true, 64)                                                  \
    RX_GATHER_TILE(gather_gguf_qmatmul_t_small_##FN##_##DT, F, T, true, 32)                                            \
    RX_GATHER_VEC(gather_gguf_qmatvec_##FN##_##DT, F, T, 32)                                                           \
    RX_GATHER_VEC(gather_gguf_qmatvec_n8_##FN##_##DT, F, T, 8)                                                         \
    RX_GATHER_FUSED(gather_gguf_qmatvec_swiglu_##FN##_##DT, F, T, 32)                                                  \
    RX_GATHER_FUSED(gather_gguf_qmatvec_swiglu_n8_##FN##_##DT, F, T, 8)
#define RX_GGUF_MOE_TYPES(FN, F)                                                                                       \
    RX_GGUF_MOE(FN, F, f32, RxF32)                                                                                     \
    RX_GGUF_MOE(FN, F, f16, RxF16)                                                                                     \
    RX_GGUF_MOE(FN, F, bf16, RxBF16)
RX_GGUF_FORMATS(RX_GGUF_MOE_TYPES)

// Deterministic expert-bucketing kernels (`moe_bucket` and `moe_bucket_sram`).
// Depends on `RxGatherParams` (moe.metal) and `rx_tg_excl_scan_u32` (sort.metal).
//
// Scratch layout (u32): [0] item count; items (expert, start, len) x max_items; order [R]
// (row ids grouped by expert, ascending within each); counts [E + 1] (bucket E: indices >= E);
// then RX_TG / 32 per-simdgroup histograms [E + 1] (working space); then 4 x
// MTLDispatchThreadgroupsIndirectArguments (`ind`, 12 u32s). One of RX_TG threads;
// deterministic, no atomics. Simdgroup s owns the s-th contiguous range of rows and walks it 32
// rows at a time: a lane's rank among the step's lanes with the same bucket comes from 32 shuffles,
// and only the last such lane adds to the bucket's count, so every count and position is a plain
// sum. Then a prefix over the simdgroups per bucket, bucket starts and items are written, and each
// simdgroup places its rows in order.

RX_DEVICE void rx_bucket_step(u32 b, u32 lane, u32 &before, u32 &same) {
    before = 0;
    same = 0;
    for (u16 j = 0; j < RX_SIMD; ++j) {
        if (rx_shuffle(b, j) == b) {
            ++same;
            before += j < lane ? 1u : 0u;
        }
    }
}

#define RX_WRAP_rx_moe_bucket(NAME, Grid)                                                                              \
    RX_KERNEL void NAME(const u32 *idx, u32 *sc, const RxGatherParams P, const u32 BM, const Grid gx) {                \
        rx_moe_bucket<Grid>(idx, sc, P, BM, gx, threadIdx.x, rx_lane(), threadIdx.x / 32u);                            \
    }
template <typename Grid>
RX_DEVICE void rx_moe_bucket(const u32 *idx, u32 *sc, const RxGatherParams &P, const u32 &BM, const Grid &gx, u32 tid,
                             u32 lane, u32 sg) {
    const u32 R = P.t * P.kk, E = P.e, NB = E + 1u, NSG = RX_TG / RX_SIMD;
    u32 *items = sc + 1;
    u32 *order = items + 3u * P.max_items;
    u32 *cnt = order + R;
    u32 *hist = cnt + NB + sg * NB;   // this simdgroup's counts, then its running starts
    u32 *ind = cnt + NB * (1u + NSG); // 4 x MTLDispatchThreadgroupsIndirectArguments
    const u32 span = (R + NSG - 1u) / NSG, lo = rx_imin(sg * span, R), hi = rx_imin(lo + span, R);
    for (u32 b = lane; b < NB; b += RX_SIMD)
        hist[b] = 0;
    __syncwarp(RX_WARP_MASK);
    for (u32 r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const u32 r = r0 + lane;
        const u32 b = r < hi ? rx_imin(idx[u64(P.idx_off) + r], E) : 0xffffffffu;
        u32 before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi && before + 1u == same) hist[b] += same;
        __syncwarp(RX_WARP_MASK);
    }
    __syncthreads();
    for (u32 b = tid; b < NB; b += RX_TG) { // exclusive prefix over the simdgroups
        u32 c = 0;
        for (u32 s = 0; s < NSG; ++s) {
            const u32 v = cnt[NB + s * NB + b];
            cnt[NB + s * NB + b] = c;
            c += v;
        }
        cnt[b] = c;
    }
    __syncthreads();
    if (tid == 0) {
        u32 off = 0, n = 0;
        for (u32 b = 0; b <= E; ++b) {
            const u32 c = cnt[b];
            for (u32 s = 0; s < c; s += BM) {
                items[3u * n] = b;
                items[3u * n + 1u] = off + s;
                items[3u * n + 2u] = rx_imin(BM, c - s);
                ++n;
            }
            cnt[b] = off;
            off += c;
        }
        sc[0] = n;
        for (u32 j = 0; j < 4u; ++j) {
            ind[3u * j + 0u] = gx.x[j];
            ind[3u * j + 1u] = n;
            ind[3u * j + 2u] = 1u;
        }
    }
    __syncthreads();
    for (u32 r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const u32 r = r0 + lane;
        const u32 b = r < hi ? rx_imin(idx[u64(P.idx_off) + r], E) : 0xffffffffu;
        u32 before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi) order[cnt[b] + hist[b] + before] = r;
        __syncwarp(RX_WARP_MASK);
        if (r < hi && before + 1u == same) hist[b] += same;
        __syncwarp(RX_WARP_MASK);
    }
}

RX_WRAP_rx_moe_bucket(moe_bucket, RxMoeGrid) RX_WRAP_rx_moe_bucket(moe_bucket_sram, RxMoeGrid)

    RX_KERNEL void cuda_echo_gather(RxGatherParams p, u64 *out) {
    if (rx_tid() != 0) return;
    out[0] = u64(p.x_ts);
    out[1] = u64(p.x_js);
    out[2] = u64(p.x_cs);
    out[3] = u64(p.x_off);
    out[4] = u64(p.w_es);
    out[5] = u64(p.w_ns);
    out[6] = u64(p.w_ks);
    out[7] = u64(p.w_off);
    out[8] = p.t;
    out[9] = p.kk;
    out[10] = p.n;
    out[11] = p.k;
    out[12] = p.e;
    out[13] = p.idx_off;
    out[14] = p.max_items;
    out[15] = p.aux;
}
