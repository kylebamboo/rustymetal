#include "fast_dense_abi.cuh"

#if !defined(RX_CUDA_FAST) || !defined(RX_CUDA_FAST_SM100A)
#error "sm_100a/dense_f16.cu requires -DRX_CUDA_FAST=1 -DRX_CUDA_FAST_SM100A=1"
#endif

// Blackwell datacenter SM 10.0a shared-memory matrix descriptor (non-swizzled canonical layout).
RX_FAST_DEVICE u64 rx_sm100a_make_desc(const void *smem_ptr, u32 lbo_bytes, u32 sbo_bytes) {
    const u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    const u64 start = (u64(addr) & 0x3ffffull) >> 4;
    const u64 lbo = (u64(lbo_bytes) & 0x3ffffull) >> 4;
    const u64 sbo = (u64(sbo_bytes) & 0x3ffffull) >> 4;
    return start | (lbo << 16) | (sbo << 32) | (1ull << 46);
}

// Construct tcgen05 instruction descriptor for F16 x F16 -> F32, M=64, N=64, K=16, no transpose.
RX_FAST_DEVICE u32 rx_sm100a_idesc_f16_m64n64() {
    // Bit layout per PTX ISA 8.7 tcgen05.mma.kind::f16 instruction descriptor:
    // D=F32 (1 << 4), A=F16 (0 << 7), B=F16 (0 << 10), N=(64>>3) << 17, M=(64>>4) << 24.
    return (1u << 4) | ((64u >> 3) << 17) | ((64u >> 4) << 24);
}

// Contiguous single-batch row-major F16 x F16 -> F16 GEMM on SM 10.0a using tcgen05 + TMEM.
// Strict single CTA (cta_group::1, cluster = 1, multicast OFF, swizzle OFF in baseline, no wgmma).
// Collective TMEM allocation/free (64 columns = power-of-two multiple of 32 <= 512 cols / 256 KiB).
RX_FAST_KERNEL void rx_fast_sm100a_dense_f16_v1(
    const u16 *a,
    const u16 *b,
    u16 *c,
    RxFastDenseF16Params p
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 16u;
    constexpr u32 TMEM_COLS = 64u;

    if (p.abi_rev != RX_FAST_DENSE_F16_ABI_REV || p.flags != RX_FAST_FLAG_NONE) {
        return;
    }

    __shared__ alignas(128) u16 as_tile[BM * BK];
    __shared__ alignas(128) u16 bs_tile[BN * BK];
    __shared__ alignas(8) u64 mbarrier_state;
    __shared__ alignas(4) u32 tmem_base_addr;

    const u32 tile_m = blockIdx.y * BM;
    const u32 tile_n = blockIdx.x * BN;
    const u32 tid = threadIdx.x;
    const u32 mbar_smem = static_cast<u32>(__cvta_generic_to_shared(&mbarrier_state));
    const u32 tmem_smem = static_cast<u32>(__cvta_generic_to_shared(&tmem_base_addr));

    if (tid == 0u) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar_smem) : "memory");
    }
    __syncthreads();

    // Collective TMEM allocation across warp 0 (cta_group::1, 64 columns).
    if ((tid >> 5) == 0u) {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :: "r"(tmem_smem), "r"(TMEM_COLS)
            : "memory"
        );
    }
    __syncthreads();

    const u32 tmem_addr = tmem_base_addr;
    const u64 desc_a = rx_sm100a_make_desc(as_tile, 128u, 256u);
    const u64 desc_b = rx_sm100a_make_desc(bs_tile, 128u, 256u);
    const u32 idesc = rx_sm100a_idesc_f16_m64n64();
    u32 phase = 0u;

    for (u32 k0 = 0; k0 < p.k; k0 += BK) {
        for (u32 idx = tid; idx < BM * BK; idx += 128u) {
            const u32 r = idx / BK;
            const u32 k = idx % BK;
            as_tile[idx] = rx_fast_load_f16_zero(a, tile_m + r, k0 + k, p.m, p.k, p.a_rs);
        }
        for (u32 idx = tid; idx < BN * BK; idx += 128u) {
            const u32 n = idx / BK;
            const u32 k = idx % BK;
            bs_tile[idx] = rx_fast_load_f16_zero(b, k0 + k, tile_n + n, p.k, p.n, p.b_rs);
        }
        __syncthreads();

        // Elected single thread issues tcgen05.mma and commits completion to mbarrier.
        if (tid == 0u) {
            const u32 enable_acc = (k0 == 0u) ? 0u : 1u;
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            asm volatile(
                "{\n"
                "  .reg .pred p_acc;\n"
                "  setp.ne.u32 p_acc, %4, 0;\n"
                "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p_acc;\n"
                "}\n"
                :: "r"(tmem_addr), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_acc)
                : "memory"
            );
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                :: "r"(mbar_smem)
                : "memory"
            );
        }

        // Wait for mbarrier phase completion before staging reuse or TMEM read.
        if (tid == 0u) {
            asm volatile(
                "{\n"
                "  .reg .pred p_done;\n"
                "WAIT_LOOP:\n"
                "  mbarrier.try_wait.parity.shared::cta.b64 p_done, [%0], %1;\n"
                "  @!p_done bra WAIT_LOOP;\n"
                "}\n"
                :: "r"(mbar_smem), "r"(phase)
                : "memory"
            );
        }
        phase ^= 1u;
        __syncthreads();
    }

    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    // Read completed F32 accumulators from TMEM (32x32b loads per warp) and store checked F16.
    const u32 row = tile_m + (tid & 63u);
    const u32 half_col = (tid >> 6) * 32u;
    for (u32 c_off = 0; c_off < 32u; c_off += 16u) {
        u32 vals[16];
        const u32 col_addr = tmem_addr + half_col + c_off;
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, "
            " %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
            : "=r"(vals[0]), "=r"(vals[1]), "=r"(vals[2]), "=r"(vals[3]),
              "=r"(vals[4]), "=r"(vals[5]), "=r"(vals[6]), "=r"(vals[7]),
              "=r"(vals[8]), "=r"(vals[9]), "=r"(vals[10]), "=r"(vals[11]),
              "=r"(vals[12]), "=r"(vals[13]), "=r"(vals[14]), "=r"(vals[15])
            : "r"(col_addr)
        );
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
        #pragma unroll
        for (u32 i = 0; i < 16u; ++i) {
            const float f = __uint_as_float(vals[i]);
            rx_fast_store_f16_checked(c, row, tile_n + half_col + c_off + i, p.m, p.n, p.c_rs, f);
        }
    }

    __syncthreads();
    if ((tid >> 5) == 0u) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :: "r"(tmem_addr), "r"(TMEM_COLS)
            : "memory"
        );
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
}
