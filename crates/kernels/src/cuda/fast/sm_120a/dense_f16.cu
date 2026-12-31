#include "fast_dense_abi.cuh"

#if !defined(RX_CUDA_FAST) || !defined(RX_CUDA_FAST_SM120A)
#error "sm_120a/dense_f16.cu requires -DRX_CUDA_FAST=1 -DRX_CUDA_FAST_SM120A=1"
#endif

// Pack two binary16 elements into one 32-bit register for warp mma.sync.m16n8k16.
RX_FAST_DEVICE u32 rx_pack_f16x2(u16 lo, u16 hi) {
    return u32(lo) | (u32(hi) << 16);
}

// Contiguous single-batch row-major F16 x F16 -> F16 GEMM on SM 12.0a using warp mma.sync ONLY.
// Strict single CTA (cluster = 1), multicast OFF, baseline swizzle OFF, zero wgmma/tcgen05.
// Tile: BM = 32, BN = 32, BK = 16; 128 threads (4 warps arranged 2x2; each warp computes 16x16
// via two 16x8x16 warp mma.sync instructions per K tile).
RX_FAST_KERNEL void rx_fast_sm120a_dense_f16_v1(
    const u16 *a,
    const u16 *b,
    u16 *c,
    RxFastDenseF16Params p
) {
    constexpr u32 BM = 32u;
    constexpr u32 BN = 32u;
    constexpr u32 BK = 16u;

    if (p.abi_rev != RX_FAST_DENSE_F16_ABI_REV || p.flags != RX_FAST_FLAG_NONE) {
        return;
    }

    __shared__ alignas(16) u16 as_tile[BM][BK];
    __shared__ alignas(16) u16 bs_tile[BK][BN];

    const u64 tile_m = u64(blockIdx.y) * u64(BM);
    const u64 tile_n = u64(blockIdx.x) * u64(BN);
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 warp_m = (warp >> 1) * 16u;
    const u32 warp_n = (warp & 1u) * 16u;

    const u32 group_id = lane >> 2;
    const u32 lane_in_group = lane & 3u;

    // Two 16x8 accumulator sub-tiles per warp (left 8 cols and right 8 cols).
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u64 k0 = 0ull; k0 < u64(p.k); k0 += u64(BK)) {
        // Explicit +0.0h zero fill for all M/N/K tail lanes before converged __syncthreads.
        for (u32 idx = tid; idx < BM * BK; idx += 128u) {
            const u32 r = idx / BK;
            const u32 k = idx % BK;
            as_tile[r][k] = rx_fast_load_f16_zero(a, tile_m + u64(r), k0 + u64(k), p.m, p.k, p.a_rs);
        }
        for (u32 idx = tid; idx < BK * BN; idx += 128u) {
            const u32 k = idx / BN;
            const u32 col = idx % BN;
            bs_tile[k][col] = rx_fast_load_f16_zero(b, k0 + u64(k), tile_n + u64(col), p.k, p.n, p.b_rs);
        }
        __syncthreads();

        // Load A fragment (16x16 row-major) per PTX ISA m16n8k16.row.col register layout.
        const u32 r0 = warp_m + group_id;
        const u32 r1 = warp_m + group_id + 8u;
        const u32 k_lo = lane_in_group * 2u;
        const u32 k_hi = k_lo + 8u;
        const u32 a0 = rx_pack_f16x2(as_tile[r0][k_lo], as_tile[r0][k_lo + 1u]);
        const u32 a1 = rx_pack_f16x2(as_tile[r1][k_lo], as_tile[r1][k_lo + 1u]);
        const u32 a2 = rx_pack_f16x2(as_tile[r0][k_hi], as_tile[r0][k_hi + 1u]);
        const u32 a3 = rx_pack_f16x2(as_tile[r1][k_hi], as_tile[r1][k_hi + 1u]);

        // Left 8 columns of this warp's 16x16 tile.
        const u32 b_col0 = warp_n + group_id;
        const u32 b0_l = rx_pack_f16x2(bs_tile[k_lo][b_col0], bs_tile[k_lo + 1u][b_col0]);
        const u32 b1_l = rx_pack_f16x2(bs_tile[k_hi][b_col0], bs_tile[k_hi + 1u][b_col0]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_l), "r"(b1_l)
        );

        // Right 8 columns of this warp's 16x16 tile.
        const u32 b_col1 = warp_n + 8u + group_id;
        const u32 b0_r = rx_pack_f16x2(bs_tile[k_lo][b_col1], bs_tile[k_lo + 1u][b_col1]);
        const u32 b1_r = rx_pack_f16x2(bs_tile[k_hi][b_col1], bs_tile[k_hi + 1u][b_col1]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_r), "r"(b1_r)
        );

        __syncthreads();
    }

    // Checked RN F16 output stores for both 16x8 sub-tiles.
    const u64 out_r0 = tile_m + u64(warp_m + group_id);
    const u64 out_r1 = out_r0 + 8ull;
    const u64 out_c0 = tile_n + u64(warp_n + lane_in_group * 2u);
    rx_fast_store_f16_checked(c, out_r0, out_c0 + 0ull, p.m, p.n, p.c_rs, d0[0]);
    rx_fast_store_f16_checked(c, out_r0, out_c0 + 1ull, p.m, p.n, p.c_rs, d0[1]);
    rx_fast_store_f16_checked(c, out_r1, out_c0 + 0ull, p.m, p.n, p.c_rs, d0[2]);
    rx_fast_store_f16_checked(c, out_r1, out_c0 + 1ull, p.m, p.n, p.c_rs, d0[3]);

    const u64 out_c1 = out_c0 + 8ull;
    rx_fast_store_f16_checked(c, out_r0, out_c1 + 0ull, p.m, p.n, p.c_rs, d1[0]);
    rx_fast_store_f16_checked(c, out_r0, out_c1 + 1ull, p.m, p.n, p.c_rs, d1[1]);
    rx_fast_store_f16_checked(c, out_r1, out_c1 + 0ull, p.m, p.n, p.c_rs, d1[2]);
    rx_fast_store_f16_checked(c, out_r1, out_c1 + 1ull, p.m, p.n, p.c_rs, d1[3]);
}
