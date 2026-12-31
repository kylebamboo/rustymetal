#pragma once
#include "gguf_fold.cuh"
#include "matmul.cuh"

struct RxDenseRows {
    const RxMatmulParams &p;
    u32 batch, row0;
    RX_DEVICE u64 output(u32 row) const { return u64(batch) * p.m + row0 + row; }
    RX_DEVICE i64 input(u32 row, u32 k) const { return rx_a_row(p, batch, row0 + row) + i64(k) * p.a_cs; }
};

template <class T, u32 Rows, u32 RowsPerThread, bool Segmented, class Input, class Weight>
RX_DEVICE void rx_qtile(const typename T::bits *a, typename T::bits *out, Input input, Weight weight, u32 rows, u32 n,
                        u32 k) {
    constexpr u32 cols = 64, col_items = 4, depth = 16;
    __shared__ float left[depth][Rows];
    __shared__ float right[depth][cols];
    const u32 col0 = blockIdx.x * cols;
    const u32 tx = threadIdx.x * col_items, ty = threadIdx.y * RowsPerThread;
    const u32 row_live = ty < rows ? rx_imin(rows - ty, RowsPerThread) : 0u;
    const u32 col_live = col0 + tx < n ? rx_imin(n - col0 - tx, col_items) : 0u;
    const u32 segments = k / RX_QSEG + (k % RX_QSEG != 0);
    float partial[RowsPerThread][col_items] = {};
    RxFold<T> folded[RowsPerThread][col_items];

    for (u64 k0 = 0; k0 < k; k0 += depth) {
        const u32 dk = rx_imin(depth, k - u32(k0));
        for (u32 t = rx_block_thread(); t < dk * Rows; t += rx_block_threads()) {
            u32 row = t % Rows, kk = t / Rows;
            if (row < rows) left[kk][row] = T::load(a[input.input(row, u32(k0) + kk)]);
        }
        for (u32 t = rx_block_thread(); t < dk * cols; t += rx_block_threads()) {
            u32 col = t % cols, kk = t / cols;
            if (col0 + col < n) right[kk][col] = weight(col0 + col, u32(k0) + kk);
        }
        __syncthreads();
        for (u32 kk = 0; kk < dk; ++kk) {
            for (u32 i = 0; i < row_live; ++i) {
                for (u32 j = 0; j < col_live; ++j) {
                    partial[i][j] = rx_fma(left[kk][ty + i], right[kk][tx + j], partial[i][j]);
                }
            }
        }
        if constexpr (Segmented) {
            if ((k0 + dk) % RX_QSEG == 0 || k0 + dk == k) {
                for (u32 i = 0; i < row_live; ++i) {
                    for (u32 j = 0; j < col_live; ++j) {
                        folded[i][j].push(partial[i][j], u32(k0) / RX_QSEG, segments);
                        if constexpr (RX_MUTANT != 6) partial[i][j] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();
    }
    for (u32 i = 0; i < row_live; ++i) {
        for (u32 j = 0; j < col_live; ++j) {
            const float result = Segmented && k != 0 ? folded[i][j].total : partial[i][j];
            out[input.output(ty + i) * n + col0 + tx + j] = T::store(result);
        }
    }
}
