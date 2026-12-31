#include "fast_dense_abi.cuh"

#if !defined(RX_CUDA_FAST) || !defined(RX_CUDA_FAST_SM90A)
#error "sm_90a/dense_f16.cu requires -DRX_CUDA_FAST=1 -DRX_CUDA_FAST_SM90A=1"
#endif

// Hopper SM 9.0a WGMMA descriptor encoding (non-swizzled canonical 16-byte K-major layout).
RX_FAST_DEVICE u64 rx_sm90a_make_desc(const void *smem_ptr, u32 lbo_bytes, u32 sbo_bytes) {
    const u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    const u64 start = (u64(addr) & 0x3ffffull) >> 4;
    const u64 lbo = (u64(lbo_bytes) & 0x3ffffull) >> 4;
    const u64 sbo = (u64(sbo_bytes) & 0x3ffffull) >> 4;
    return start | (lbo << 16) | (sbo << 32);
}

// Contiguous single-batch row-major F16 x F16 -> F16 GEMM (cluster = 1, multicast OFF,
// swizzle OFF in baseline, F32 accumulation, increasing K tile order, single final RN F16 cast).
// Tile: BM = 64, BN = 64, BK = 16; 128 threads (1 warpgroup).
RX_FAST_KERNEL void rx_fast_sm90a_dense_f16_v1(
    const u16 *a,
    const u16 *b,
    u16 *c,
    RxFastDenseF16Params p
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 16u;

    if (p.abi_rev != RX_FAST_DENSE_F16_ABI_REV || p.flags != RX_FAST_FLAG_NONE) {
        return;
    }

    // 128-byte aligned shared memory tiles (explicitly zero-filled on every K tile for tails).
    __shared__ alignas(128) u16 as_tile[BM * BK];
    __shared__ alignas(128) u16 bs_tile[BN * BK];

    const u64 tile_m = u64(blockIdx.y) * u64(BM);
    const u64 tile_n = u64(blockIdx.x) * u64(BN);
    const u32 tid = threadIdx.x;

    // 32 FP32 accumulators per thread for m64n64k16 WGMMA across 128 threads (64 * 64 / 128 = 32).
    float d[32];
    #pragma unroll
    for (u32 i = 0; i < 32u; ++i) {
        d[i] = 0.0f;
    }

    const u64 desc_a = rx_sm90a_make_desc(as_tile, 128u, 256u);
    const u64 desc_b = rx_sm90a_make_desc(bs_tile, 128u, 256u);

    for (u64 k0 = 0ull; k0 < u64(p.k); k0 += u64(BK)) {
        // Stage A[tile_m + row, k0 + col] in K-major 8x8 core-matrix order with explicit +0.0h tail fill.
        for (u32 idx = tid; idx < BM * BK; idx += 128u) {
            const u32 core_m = idx / 128u;
            const u32 rem = idx % 128u;
            const u32 k_blk = rem / 64u;
            const u32 in_core = rem % 64u;
            const u32 r = core_m * 8u + (in_core / 8u);
            const u32 k = k_blk * 8u + (in_core % 8u);
            as_tile[idx] = rx_fast_load_f16_zero(a, tile_m + u64(r), k0 + u64(k), p.m, p.k, p.a_rs);
        }
        // Stage B[k0 + k, tile_n + col] transposed into N-major core-matrix tiles with +0.0h tail fill.
        for (u32 idx = tid; idx < BN * BK; idx += 128u) {
            const u32 core_n = idx / 128u;
            const u32 rem = idx % 128u;
            const u32 k_blk = rem / 64u;
            const u32 in_core = rem % 64u;
            const u32 n = core_n * 8u + (in_core / 8u);
            const u32 k = k_blk * 8u + (in_core % 8u);
            bs_tile[idx] = rx_fast_load_f16_zero(b, k0 + u64(k), tile_n + u64(n), p.k, p.n, p.b_rs);
        }
        // Order every writing lane's generic shared stores before async-proxy WGMMA reads (PTX ISA 8.7 §9.7.15.6.1).
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        // Keep wgmma.fence, wgmma.mma_async, commit_group, and wait_group 0 in ONE inline asm
        // block binding all 32 accumulator registers so nvcc/ptxas cannot move/spill d[] early.
        asm volatile(
            "wgmma.fence.sync.aligned;\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, "
            " %8, %9, %10, %11, %12, %13, %14, %15, "
            " %16, %17, %18, %19, %20, %21, %22, %23, "
            " %24, %25, %26, %27, %28, %29, %30, %31}, "
            "%32, %33, 1, 1, 1, 0, 0;\n"
            "wgmma.commit_group.sync.aligned;\n"
            "wgmma.wait_group.sync.aligned 0;\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
              "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
              "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
              "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
              "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
              "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
              "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
              "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
            : "l"(desc_a), "l"(desc_b)
            : "memory"
        );
        __syncthreads();
    }

    // Store m64n64 accumulator fragments (PTX WGMMA D-fragment layout: 4 warps x 16 rows).
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u64 row0 = tile_m + u64(warp * 16u + (lane >> 2));
    const u64 row1 = row0 + 8ull;
    const u64 col_base = tile_n + u64((lane & 3u) * 2u);
    #pragma unroll
    for (u32 g = 0; g < 8u; ++g) {
        const u64 col = col_base + u64(g * 8u);
        rx_fast_store_f16_checked(c, row0, col + 0ull, p.m, p.n, p.c_rs, d[g * 4u + 0u]);
        rx_fast_store_f16_checked(c, row0, col + 1ull, p.m, p.n, p.c_rs, d[g * 4u + 1u]);
        rx_fast_store_f16_checked(c, row1, col + 0ull, p.m, p.n, p.c_rs, d[g * 4u + 2u]);
        rx_fast_store_f16_checked(c, row1, col + 1ull, p.m, p.n, p.c_rs, d[g * 4u + 3u]);
    }
}
