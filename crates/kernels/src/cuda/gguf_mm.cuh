#pragma once
#include "gguf_blocks.cuh"
#include "gguf_tiles.cuh"

template <RxGguf F, class T, bool Transpose, u32 Rows>
RX_DEVICE void rx_gguf_matmul(const typename T::bits *a, RxGgufPlanes planes, typename T::bits *out,
                              const RxMatmulParams &p) {
    const u32 row0 = blockIdx.y * Rows;
    constexpr u32 row_items = Transpose && Rows == 64 ? 8 : 4;
    rx_qtile<T, Rows, row_items, !Transpose>(a, out, RxDenseRows{p, blockIdx.z, row0},
                                             RxGgufWeight<F, T, Transpose>{planes, 0}, rx_imin(p.m - row0, Rows), p.n,
                                             p.k);
}

template <RxGguf F, class T> RX_DEVICE void rx_gguf_dequantize(RxGgufPlanes planes, typename T::bits *out, u32 rows) {
    const u64 i = rx_tid();
    if (i < u64(rows) * planes.k) out[i] = T::store(rx_gguf_value<F>(planes, i / planes.k, i % planes.k));
}

#define RX_GGUF_TILE(NAME, F, T, TR, ROWS)                                                                             \
    RX_KERNEL void NAME(const T::bits *a, const void *qs, const void *meta, T::bits *y, RxMatmulParams p) {            \
        rx_gguf_matmul<F, T, TR, ROWS>(a, {qs, meta, TR ? p.n : p.k}, y, p);                                           \
    }
#define RX_GGUF_MM(FN, F, DT, T)                                                                                       \
    RX_GGUF_TILE(gguf_qmatmul_##FN##_##DT, F, T, false, 64)                                                            \
    RX_GGUF_TILE(gguf_qmatmul_small_##FN##_##DT, F, T, false, 32)                                                      \
    RX_GGUF_TILE(gguf_qmatmul_t_##FN##_##DT, F, T, true, 64)                                                           \
    RX_GGUF_TILE(gguf_qmatmul_t_small_##FN##_##DT, F, T, true, 32)                                                     \
    RX_KERNEL void gguf_dequantize_##FN##_##DT(const void *qs, const void *meta, T::bits *y, u32 n, u32 k) {           \
        rx_gguf_dequantize<F, T>({qs, meta, k}, y, n);                                                                 \
    }
#define RX_GGUF_MM_TYPES(FN, F)                                                                                        \
    RX_GGUF_MM(FN, F, f32, RxF32)                                                                                      \
    RX_GGUF_MM(FN, F, f16, RxF16)                                                                                      \
    RX_GGUF_MM(FN, F, bf16, RxBF16)                                                                                    \
    RX_KERNEL void gguf_dequantize_seg16_##FN##_f32(const void *qs, const void *meta, u32 *y, u32 n, u32 k) {          \
        const u64 i = rx_tid() * 16u;                                                                                  \
        if (i >= u64(n) * k) return;                                                                                   \
        for (u32 j = 0; j < 16u; ++j)                                                                                  \
            y[i + j] = RxF32::store(rx_gguf_value<F>({qs, meta, k}, i / k, i % k + j));                                \
    }
