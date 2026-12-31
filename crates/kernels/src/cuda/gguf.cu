#include "gguf_mm.cuh"

RX_GGUF_BLOCK_FORMATS(RX_GGUF_MM_TYPES)

struct RxStagedWeight {
    const u32 *b;
    const RxMatmulParams &p;
    u32 batch;
    RX_DEVICE float operator()(u32 col, u32 k) const {
        return RxF32::load(b[rx_b_col(p, batch, col) + i64(k) * p.b_rs]);
    }
};
template <u32 Rows> RX_DEVICE void rx_staged_tile(const u32 *a, const u32 *b, u32 *out, const RxMatmulParams &p) {
    const u32 batch = blockIdx.z, row0 = blockIdx.y * Rows;
    rx_qtile<RxF32, Rows, 4, true>(a, out, RxDenseRows{p, batch, row0}, RxStagedWeight{b, p, batch},
                                   rx_imin(p.m - row0, Rows), p.n, p.k);
}
RX_KERNEL void cuda_gguf_seg_matmul_f32(const u32 *a, const u32 *b, u32 *out, RxMatmulParams p) {
    rx_staged_tile<64>(a, b, out, p);
}
RX_KERNEL void cuda_gguf_seg_matmul_small_f32(const u32 *a, const u32 *b, u32 *out, RxMatmulParams p) {
    rx_staged_tile<32>(a, b, out, p);
}

template <u32 Rows> RX_DEVICE void rx_staged_vec(const u32 *a, const u32 *b, u32 *out, const RxMatmulParams &p) {
    const u32 batch = blockIdx.z, col0 = blockIdx.x * 32u, col = col0 + threadIdx.x;
    for (u32 row = 0; row < Rows && row < p.m; ++row) {
        const float value =
            rx_qmv<RxF32, 32>(a + rx_a_row(p, batch, row), p.a_cs, RxStagedWeight{b, p, batch}, col0, p.n, p.k);
        if (threadIdx.x < 32 && col < p.n) out[rx_mm_output(p, batch, row, col)] = RxF32::store(value);
    }
}
RX_KERNEL void cuda_gguf_seg_matvec1_f32(const u32 *a, const u32 *b, u32 *out, RxMatmulParams p) {
    rx_staged_vec<1>(a, b, out, p);
}
RX_KERNEL void cuda_gguf_seg_matvec4_f32(const u32 *a, const u32 *b, u32 *out, RxMatmulParams p) {
    rx_staged_vec<4>(a, b, out, p);
}
