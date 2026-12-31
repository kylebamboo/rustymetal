#include "matmul.cuh"

template <class T, class Out, u32 Rows>
RX_DEVICE void rx_dense_tile(const typename T::bits *a, const typename T::bits *b, typename Out::bits *out,
                             const RxMatmulParams &p) {
    constexpr u32 cols = 64, depth = 16, col_items = 4;
    constexpr u32 row_items = Rows / 8;
    __shared__ float at[depth][Rows];
    __shared__ float bt[depth][cols];
    const u32 base_row = blockIdx.y * Rows;
    const u32 base_col = blockIdx.x * cols;
    const u32 batch = blockIdx.z;
    const u32 row0 = threadIdx.y * row_items;
    const u32 col0 = threadIdx.x * col_items;
    const u32 t = rx_block_thread();
    float acc[row_items][col_items] = {};

    for (u64 k0 = 0; k0 < p.k; k0 += depth) {
        for (u32 i = t; i < depth * Rows; i += rx_block_threads()) {
            u32 row = base_row + i % Rows;
            u64 k = k0 + i / Rows;
            if (row < p.m && k < p.k) at[i / Rows][i % Rows] = T::load(a[rx_a_row(p, batch, row) + i64(k) * p.a_cs]);
        }
        for (u32 i = t; i < depth * cols; i += rx_block_threads()) {
            u32 col = base_col + i % cols;
            u64 k = k0 + i / cols;
            if (col < p.n && k < p.k) bt[i / cols][i % cols] = T::load(b[rx_b_col(p, batch, col) + i64(k) * p.b_rs]);
        }
        __syncthreads();
        u32 live_k = rx_imin(depth, p.k - u32(k0));
        for (u32 k = 0; k < live_k; ++k) {
            for (u32 i = 0; i < row_items && base_row + row0 + i < p.m; ++i) {
                for (u32 j = 0; j < col_items && base_col + col0 + j < p.n; ++j) {
                    acc[i][j] = rx_fma(at[k][row0 + i], bt[k][col0 + j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
    for (u32 i = 0; i < row_items && base_row + row0 + i < p.m; ++i) {
        for (u32 j = 0; j < col_items && base_col + col0 + j < p.n; ++j) {
            out[rx_mm_output(p, batch, base_row + row0 + i, base_col + col0 + j)] = Out::store(acc[i][j]);
        }
    }
}

template <class T, class Out, u32 Rows, u32 Cols>
RX_DEVICE void rx_dense_vec(const typename T::bits *a, const typename T::bits *b, typename Out::bits *out,
                            const RxMatmulParams &p) {
    for (u32 i = threadIdx.x; i < Rows * Cols; i += blockDim.x) {
        const u32 row = i / Cols;
        const u32 col = blockIdx.x * Cols + i % Cols;
        if (row >= p.m || col >= p.n) continue;
        const i64 ao = rx_a_row(p, blockIdx.z, row);
        const i64 bo = rx_b_col(p, blockIdx.z, col);
        float acc = 0.0f;
        for (u32 k = 0; k < p.k; ++k) {
            acc = rx_fma(T::load(a[ao + i64(k) * p.a_cs]), T::load(b[bo + i64(k) * p.b_rs]), acc);
        }
        out[rx_mm_output(p, blockIdx.z, row, col)] = Out::store(acc);
    }
}

#define RX_DENSE(NAME, T, OUT, ...)                                                                                    \
    RX_KERNEL void NAME(const T::bits *a, const T::bits *b, OUT::bits *out, RxMatmulParams p) {                        \
        __VA_ARGS__(a, b, out, p);                                                                                     \
    }
#define RX_DENSE_DTYPE(DT, T, OUT)                                                                                     \
    RX_DENSE(matmul_##DT, T, OUT, rx_dense_tile<T, OUT, 64>)                                                           \
    RX_DENSE(matmul_small_##DT, T, OUT, rx_dense_tile<T, OUT, 32>)                                                     \
    RX_DENSE(matvec1_##DT, T, OUT, rx_dense_vec<T, OUT, 1, 32>)                                                        \
    RX_DENSE(matvec1n_##DT, T, OUT, rx_dense_vec<T, OUT, 1, 8>)                                                        \
    RX_DENSE(matvec4_##DT, T, OUT, rx_dense_vec<T, OUT, 4, 32>)                                                        \
    RX_DENSE(matvec8_##DT, T, OUT, rx_dense_vec<T, OUT, 8, 32>)                                                        \
    RX_DENSE(matvec16_##DT, T, OUT, rx_dense_vec<T, OUT, 16, 32>)
RX_DENSE_DTYPE(f32, RxF32, RxF32)
RX_DENSE_DTYPE(f16, RxF16, RxF16)
RX_DENSE_DTYPE(bf16, RxBF16, RxBF16)
RX_DENSE_DTYPE(f16_f32, RxF16, RxF32)
RX_DENSE_DTYPE(bf16_f32, RxBF16, RxF32)

RX_KERNEL void matmul_params_size(u32 *out, u32 n) {
    if (n != 0 && rx_tid() == 0) out[0] = sizeof(RxMatmulParams);
}
RX_KERNEL void cuda_echo_matmul(RxMatmulParams p, u64 *out) {
    if (rx_tid() != 0) return;
    out[0] = u64(p.a_rs);
    out[1] = u64(p.a_cs);
    out[2] = u64(p.a_bs);
    out[3] = u64(p.a_off);
    out[4] = u64(p.b_rs);
    out[5] = u64(p.b_cs);
    out[6] = u64(p.b_bs);
    out[7] = u64(p.b_off);
    out[8] = p.m;
    out[9] = p.n;
    out[10] = p.k;
    out[11] = p.batch;
}
