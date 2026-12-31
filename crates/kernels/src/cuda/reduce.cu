#include "reduce.cuh"
#include "dtype.cuh"
// Deterministic row reductions. Twin of crates/reference/src/reduce.rs.
// Fixed shape: 256 threads/threadgroup, 32-lane warps, xor butterflies. No atomics.
// Accumulation is always f32 (inputs widened exactly); the result is stored as T.

template <typename T, bool Max, bool Mean = false>
RX_DEVICE void reduce_row(const typename T::bits *x, typename T::bits *y, u32 n, u32 x_off, float divisor) {
    __shared__ float partial[RX_TG / RX_SIMD];
    const u32 row = blockIdx.x, t = threadIdx.x, lane = rx_lane(), sg = t / RX_SIMD;
    x += u64(x_off) + u64(row) * n;
    float acc = Max ? -rx_inf() : 0.0f;
    for (u32 i = t; i < n; i += RX_TG) {
        const float v = T::load(x[i]);
        if constexpr (Max)
            acc = rx_max(acc, rx_flush(v));
        else
            acc = rx_add(acc, v);
    }
    const float total = Max ? rx_tg_max(acc, partial, lane, sg) : rx_tg_sum(acc, partial, lane, sg);
    if (t == 0) y[row] = T::store(Mean ? rx_div(total, divisor) : total);
}

// ---- selections (max / argmax): twin of reference::reduce::{max_combine, argmax_combine} ----

// (v, i) <- argmax_combine((v, i), (v2, i2))
RX_DEVICE void rx_argmax_combine(float &v, u32 &i, float v2, u32 i2) {
    bool an = rx_isnan(v), bn = rx_isnan(v2);
    bool b_lower = i2 < i;
    bool take_b;
    if (an && bn)
        take_b = b_lower;
    else if (an)
        take_b = false;
    else if (bn)
        take_b = true;
    else if (v > v2)
        take_b = false;
    else if (v2 > v)
        take_b = true;
    else
        take_b = b_lower;
    if (take_b) {
        v = v2;
        i = i2;
    }
}

RX_DEVICE void rx_butterfly_argmax(float &v, u32 &i) {
    for (u16 off = 16; off > 0; off >>= 1) {
        float v2 = rx_shuffle_xor(v, off);
        u32 i2 = rx_shuffle_xor(i, off);
        rx_argmax_combine(v, i, v2, i2);
    }
}

// Threadgroup argmax over each thread's (v, i): the fixed tree (butterfly, partials, butterfly).
// Every thread must call it; all threads receive the selected (v, i).
RX_DEVICE void rx_tg_argmax(float &v, u32 &i, float *pv, u32 *pi, u32 lane, u32 sg) {
    rx_butterfly_argmax(v, i);
    if (lane == 0) {
        pv[sg] = v;
        pi[sg] = i;
    }
    __syncthreads();
    v = lane < (RX_TG / RX_SIMD) ? pv[lane] : -rx_inf();
    i = lane < (RX_TG / RX_SIMD) ? pi[lane] : 0xffffffffu;
    rx_butterfly_argmax(v, i);
}

#define RX_WRAP_argmax_rows(NAME, T)                                                                                   \
    RX_KERNEL void NAME(const typename T::bits *x, u32 *y, const u32 n, const u32 x_off) {                             \
        argmax_rows<T>(x, y, n, x_off, blockIdx.x, threadIdx.x, rx_lane(), threadIdx.x / 32u);                         \
    }
template <typename T>
RX_DEVICE void argmax_rows(const typename T::bits *x, u32 *y, const u32 &n, const u32 &x_off, u32 row, u32 t, u32 lane,
                           u32 sg) {
    __shared__ float pv[RX_TG / RX_SIMD];
    __shared__ u32 pi[RX_TG / RX_SIMD];
    const typename T::bits *xr = x + x_off + u64(row) * u64(n);
    float v = -rx_inf();
    u32 idx = 0xffffffffu;
    for (u32 i = t; i < n; i += RX_TG)
        rx_argmax_combine(v, idx, rx_flush(T::load(xr[i])), i);
    rx_tg_argmax(v, idx, pv, pi, lane, sg);
    if (t == 0) y[row] = idx;
}

// Multi-block argmax for long rows (decode's pick over the vocabulary). The combine is
// a selection under a strict total order on (flushed value, index), so it is commutative and
// associative and any grouping selects the same element as the single-block tree.
// Stage 1: g = row * nb + b selects over elements [b * block, rx_imin(n, (b + 1) * block))
// of its row and writes its (value bits, index) to cand[g]. Stage 2 (argmax_merge): one
// block per row selects over its nb candidates with the same combine.
#define RX_WRAP_argmax_blocks(NAME, T)                                                                                 \
    RX_KERNEL void NAME(const typename T::bits *x, RxU2 *cand, const u32 n, const u32 x_off, const u32 block,          \
                        const u32 nb) {                                                                                \
        argmax_blocks<T>(x, cand, n, x_off, block, nb, blockIdx.x, threadIdx.x, rx_lane(), threadIdx.x / 32u);         \
    }
template <typename T>
RX_DEVICE void argmax_blocks(const typename T::bits *x, RxU2 *cand, const u32 &n, const u32 &x_off, const u32 &block,
                             const u32 &nb, u32 g, u32 t, u32 lane, u32 sg) {
    __shared__ float pv[RX_TG / RX_SIMD];
    __shared__ u32 pi[RX_TG / RX_SIMD];
    u32 row = g / nb;
    const typename T::bits *xr = x + x_off + u64(row) * u64(n);
    u32 lo = (g - row * nb) * block;
    u32 hi = lo + rx_imin(block, n - lo); // lo < n: no overflow
    float v = -rx_inf();
    u32 idx = 0xffffffffu;
    for (u32 i = lo + t; i < hi; i += RX_TG)
        rx_argmax_combine(v, idx, rx_flush(T::load(xr[i])), i);
    rx_tg_argmax(v, idx, pv, pi, lane, sg);
    if (t == 0) cand[g] = RxU2(rx_as<u32>(v), idx);
}

RX_KERNEL void argmax_merge(const RxU2 *cand, u32 *y, const u32 nb) {
    const u32 row = blockIdx.x;
    const u32 t = threadIdx.x;
    const u32 lane = rx_lane();
    const u32 sg = threadIdx.x / 32u;

    __shared__ float pv[RX_TG / RX_SIMD];
    __shared__ u32 pi[RX_TG / RX_SIMD];
    const RxU2 *cr = cand + u64(row) * u64(nb);
    float v = -rx_inf();
    u32 idx = 0xffffffffu;
    for (u32 j = t; j < nb; j += RX_TG)
        rx_argmax_combine(v, idx, rx_as<float>(cr[j].x), cr[j].y);
    rx_tg_argmax(v, idx, pv, pi, lane, sg);
    if (t == 0) y[row] = idx;
}

#define RX_INST_REDUCE(DT, T)                                                                                          \
    RX_KERNEL void sum_rows_##DT(const T::bits *x, T::bits *y, u32 n, u32 x_off) {                                     \
        reduce_row<T, false>(x, y, n, x_off, 1.0f);                                                                    \
    }                                                                                                                  \
    RX_KERNEL void mean_rows_##DT(const T::bits *x, T::bits *y, u32 n, u32 x_off, float nf) {                          \
        reduce_row<T, false, true>(x, y, n, x_off, nf);                                                                \
    }                                                                                                                  \
    RX_KERNEL void max_rows_##DT(const T::bits *x, T::bits *y, u32 n, u32 x_off) {                                     \
        reduce_row<T, true>(x, y, n, x_off, 1.0f);                                                                     \
    }                                                                                                                  \
    RX_WRAP_argmax_rows(argmax_rows_##DT, T) RX_WRAP_argmax_blocks(argmax_blocks_##DT, T)

RX_INST_REDUCE(f32, RxF32)
RX_INST_REDUCE(f16, RxF16)
RX_INST_REDUCE(bf16, RxBF16)
