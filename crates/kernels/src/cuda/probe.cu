#include "dtype.cuh"
#include "math.cuh"

#define RX_BINARY(NAME, EXPR)                                                                                          \
    RX_KERNEL void NAME(const float *a, const float *b, float *y, u32 n) {                                             \
        const u64 i = rx_tid();                                                                                        \
        if (i < n) {                                                                                                   \
            const float x = a[i], z = b[i];                                                                            \
            y[i] = rx_canon(EXPR);                                                                                     \
        }                                                                                                              \
    }
RX_BINARY(probe_add, rx_add(x, z))
RX_BINARY(probe_sub, rx_sub(x, z))
RX_BINARY(probe_mul, rx_mul(x, z))
RX_BINARY(probe_div, rx_div(x, z))
RX_BINARY(probe_sqrt, rx_sqrt(x))
RX_BINARY(probe_rsqrt, rx_rsqrt(x))
RX_BINARY(probe_fma, rx_fma(x, z, x))
// Inputs to this compiler probe are ordinary finite values. Test the flag itself.
RX_BINARY(probe_mul_add_unfused, x *z + x)
RX_BINARY(probe_cmp_eq_raw, rx_flush(x) == rx_flush(z) ? 1.0f : 0.0f)

RX_KERNEL void probe_fma3(const float *a, const float *b, const float *c, float *y, u32 n) {
    const u64 i = rx_tid();
    if (i < n) y[i] = rx_canon(rx_fma(a[i], b[i], c[i]));
}

RX_KERNEL void probe_f32_to_f16_hw(const float *x, u16 *out, u32 n) {
    const u64 i = rx_tid();
    if (i < n) out[i] = rx_f32_to_f16(x[i]);
}
RX_KERNEL void cuda_probe_f32_to_bf16(const float *x, u16 *out, u32 n) {
    const u64 i = rx_tid();
    if (i < n) out[i] = rx_f32_to_bf16(x[i]);
}

#define RX_SWEEP(NAME, OP)                                                                                             \
    RX_KERNEL void NAME(u32 *y, u32 base, u32 n) {                                                                     \
        const u64 i = rx_tid();                                                                                        \
        if (i < n) y[i] = RxF32::store(OP(__uint_as_float(base + u32(i))));                                            \
    }
RX_SWEEP(probe_sqrt_bits_from_index, rx_sqrt)
RX_SWEEP(probe_rsqrt_bits_from_index, rx_rsqrt)
RX_SWEEP(exp_f32_bits_from_index, rx_exp)
RX_SWEEP(log_f32_bits_from_index, rx_log)

RX_KERNEL void probe_div_f16pairs_from_index(u32 *out, u32 base, u32 n) {
    const u64 i = rx_tid();
    if (i < n) {
        const u32 index = base + u32(i);
        const float a = rx_f16_to_f32(u16(index >> 16)), b = rx_f16_to_f32(u16(index));
        out[i] = RxF32::store(rx_div(a, b));
    }
}

#define RX_PROBE_HALF(NAME, T, OP)                                                                                     \
    RX_KERNEL void NAME(const u16 *x, u16 *y, u32 n) {                                                                 \
        const u64 i = rx_tid();                                                                                        \
        if (i < n) y[i] = T::store(OP(T::load(x[i])));                                                                 \
    }
RX_PROBE_HALF(exp_f16, RxF16, rx_exp)
RX_PROBE_HALF(exp_bf16, RxBF16, rx_exp)
RX_PROBE_HALF(log_f16, RxF16, rx_log)
RX_PROBE_HALF(log_bf16, RxBF16, rx_log)
