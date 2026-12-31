#include "gguf_blocks.cuh"
#include "gguf_fold.cuh"
#include "matmul.cuh"

template <class T, u32 Rows, u32 Cols, class Weight>
RX_DEVICE void rx_gguf_qmv(const typename T::bits *a, typename T::bits *y, const RxMatmulParams &p, Weight weight) {
    const u32 first = blockIdx.y * Rows, n0 = blockIdx.x * Cols;
    const u32 col = n0 + threadIdx.x;
    for (u32 row = first; u64(row) < u64(p.m) * p.batch && row - first < Rows; ++row) {
        const u32 batch = row / p.m;
        const float value = rx_qmv<T, Cols>(a + rx_a_row(p, batch, row % p.m), p.a_cs, weight, n0, p.n, p.k);
        if (threadIdx.x < Cols && col < p.n) y[u64(row) * p.n + col] = T::store(value);
    }
}

#define RX_GGUF_VEC(NAME, F, T, R, C)                                                                                  \
    RX_KERNEL void NAME(const T::bits *a, const void *qs, const void *meta, T::bits *y, RxMatmulParams p) {            \
        rx_gguf_qmv<T, R, C>(a, y, p, RxGgufWeight<F, T, false>{{qs, meta, p.k}, 0});                                  \
    }
#define RX_GGUF_MV(FN, F, DT, T)                                                                                       \
    RX_GGUF_VEC(gguf_qmatvec_##FN##_##DT, F, T, 1, 32)                                                                 \
    RX_GGUF_VEC(gguf_qmatvec_n8_##FN##_##DT, F, T, 1, 8)                                                               \
    RX_GGUF_VEC(gguf_qmatvec_mr2_##FN##_##DT, F, T, 2, 32)                                                             \
    RX_GGUF_VEC(gguf_qmatvec_mr4_##FN##_##DT, F, T, 4, 32)
#define RX_GGUF_MV_TYPES(FN, F)                                                                                        \
    RX_GGUF_MV(FN, F, f32, RxF32)                                                                                      \
    RX_GGUF_MV(FN, F, f16, RxF16)                                                                                      \
    RX_GGUF_MV(FN, F, bf16, RxBF16)
RX_GGUF_FORMATS(RX_GGUF_MV_TYPES)
