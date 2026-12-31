#pragma once
#include "dtype.cuh"

struct RxMatmulParams {
    i64 a_rs, a_cs, a_bs, a_off;
    i64 b_rs, b_cs, b_bs, b_off;
    u32 m, n, k, batch;
};
static_assert(sizeof(RxMatmulParams) == 80 && alignof(RxMatmulParams) == 8);
static_assert(__builtin_offsetof(RxMatmulParams, a_off) == 24);
static_assert(__builtin_offsetof(RxMatmulParams, b_off) == 56);
static_assert(__builtin_offsetof(RxMatmulParams, m) == 64);
static_assert(__builtin_offsetof(RxMatmulParams, batch) == 76);

RX_DEVICE u32 rx_block_thread() { return threadIdx.y * blockDim.x + threadIdx.x; }
RX_DEVICE u32 rx_block_threads() { return blockDim.x * blockDim.y; }
RX_DEVICE i64 rx_a_row(const RxMatmulParams &p, u32 batch, u32 row) {
    return p.a_off + i64(batch) * p.a_bs + i64(row) * p.a_rs;
}
RX_DEVICE i64 rx_b_col(const RxMatmulParams &p, u32 batch, u32 col) {
    return p.b_off + i64(batch) * p.b_bs + i64(col) * p.b_cs;
}
RX_DEVICE u64 rx_mm_output(const RxMatmulParams &p, u32 batch, u32 row, u32 col) {
    return (u64(batch) * p.m + row) * p.n + col;
}
