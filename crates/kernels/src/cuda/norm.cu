#include "dtype.cuh"
#include "reduce.cuh"
#include "math.cuh"
// Row-wise softmax and normalisations. Twin of crates/reference/src/norm.rs.
// One block per row of a row-major [rows, n] input starting at element x_off.
// All sums use the fixed tree (rx_tg_sum); contraction is off, so every * and + is a
// separate correctly rounded primitive exactly as written.

#define RX_WRAP_softmax_rows(NAME, T)                                                                                  \
    RX_KERNEL void NAME(const typename T::bits *x, typename T::bits *y, const u32 n, const u32 x_off) {                \
        softmax_rows<T>(x, y, n, x_off, blockIdx.x, threadIdx.x, rx_lane(), threadIdx.x / 32u);                        \
    }
template <typename T>
RX_DEVICE void softmax_rows(const typename T::bits *x, typename T::bits *y, const u32 &n, const u32 &x_off, u32 row,
                            u32 t, u32 lane, u32 sg) {
    __shared__ float partial[RX_TG / RX_SIMD];
    const typename T::bits *xr = x + x_off + u64(row) * u64(n);
    typename T::bits *yr = y + u64(row) * u64(n);

    float m = -rx_inf();
    for (u32 i = t; i < n; i += RX_TG)
        m = rx_max(m, rx_flush(T::load(xr[i])));
    m = rx_tg_max(m, partial, lane, sg);

    float s = 0.0f;
    for (u32 i = t; i < n; i += RX_TG)
        s = rx_add(s, rx_exp(rx_sub(T::load(xr[i]), m)));
    s = rx_tg_sum(s, partial, lane, sg);

    // exp recomputed (same inputs, same ops: identical value) rather than stored.
    for (u32 i = t; i < n; i += RX_TG)
        yr[i] = T::store(rx_div(rx_exp(rx_sub(T::load(xr[i]), m)), s));
}

#define RX_WRAP_rms_norm_rows(NAME, T)                                                                                 \
    RX_KERNEL void NAME(const typename T::bits *x, typename T::bits *y, const u32 n, const u32 x_off,                  \
                        const typename T::bits *w, const u32 w_off, const float nf, const float eps) {                 \
        rms_norm_rows<T>(x, y, n, x_off, w, w_off, nf, eps, blockIdx.x, threadIdx.x, rx_lane(), threadIdx.x / 32u);    \
    }
template <typename T>
RX_DEVICE void rms_norm_rows(const typename T::bits *x, typename T::bits *y, const u32 &n, const u32 &x_off,
                             const typename T::bits *w, const u32 &w_off, const float &nf, const float &eps, u32 row,
                             u32 t, u32 lane, u32 sg) {
    __shared__ float partial[RX_TG / RX_SIMD];
    const u64 base = u64(row) * n;
    const typename T::bits *xr = x + u64(x_off) + base;
    float acc = 0.0f;
    for (u32 i = t; i < n; i += RX_TG) {
        const float v = T::load(xr[i]);
        acc = rx_add(acc, rx_mul(v, v));
    }
    const float r = rx_rsqrt(rx_add(rx_div(rx_tg_sum(acc, partial, lane, sg), nf), eps));
    for (u32 i = t; i < n; i += RX_TG) {
        const float scaled = rx_mul(T::load(xr[i]), r);
        y[base + i] = T::store(rx_mul(scaled, T::load(w[u64(w_off) + i])));
    }
}

#define RX_WRAP_layer_norm_rows(NAME, T)                                                                               \
    RX_KERNEL void NAME(const typename T::bits *x, typename T::bits *y, const u32 n, const u32 x_off,                  \
                        const typename T::bits *w, const u32 w_off, const float nf, const float eps,                   \
                        const typename T::bits *b, const u32 b_off) {                                                  \
        layer_norm_rows<T>(x, y, n, x_off, w, w_off, nf, eps, b, b_off, blockIdx.x, threadIdx.x, rx_lane(),            \
                           threadIdx.x / 32u);                                                                         \
    }
template <typename T>
RX_DEVICE void layer_norm_rows(const typename T::bits *x, typename T::bits *y, const u32 &n, const u32 &x_off,
                               const typename T::bits *w, const u32 &w_off, const float &nf, const float &eps,
                               const typename T::bits *b, const u32 &b_off, u32 row, u32 t, u32 lane, u32 sg) {
    __shared__ float partial[RX_TG / RX_SIMD];
    const typename T::bits *xr = x + x_off + u64(row) * u64(n);
    typename T::bits *yr = y + u64(row) * u64(n);

    float acc = 0.0f;
    for (u32 i = t; i < n; i += RX_TG)
        acc = rx_add(acc, T::load(xr[i]));
    float mu = rx_div(rx_tg_sum(acc, partial, lane, sg), nf);

    float acc2 = 0.0f;
    for (u32 i = t; i < n; i += RX_TG) {
        float d = rx_sub(T::load(xr[i]), mu);
        acc2 = rx_add(acc2, rx_mul(d, d));
    }
    float var = rx_div(rx_tg_sum(acc2, partial, lane, sg), nf);
    float r = rx_rsqrt(rx_add(var, eps));

    for (u32 i = t; i < n; i += RX_TG) {
        const float centered = rx_sub(T::load(xr[i]), mu);
        const float scaled = rx_mul(rx_mul(centered, r), T::load(w[u64(w_off) + i]));
        yr[i] = T::store(rx_add(scaled, T::load(b[u64(b_off) + i])));
    }
}

#define RX_INST_NORM(TN, T)                                                                                            \
    RX_WRAP_softmax_rows(softmax_rows_##TN, T) RX_WRAP_rms_norm_rows(rms_norm_rows_##TN, T)                            \
        RX_WRAP_layer_norm_rows(layer_norm_rows_##TN, T)

RX_INST_NORM(f32, RxF32)
RX_INST_NORM(f16, RxF16)
RX_INST_NORM(bf16, RxBF16)
