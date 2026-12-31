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

    const u64 tile_m = u64(blockIdx.y) * u64(BM);
    const u64 tile_n = u64(blockIdx.x) * u64(BN);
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

    for (u64 k0 = 0ull; k0 < u64(p.k); k0 += u64(BK)) {
        // Stage A in K-major 8x8 core-matrix atom order (LBO = 128 B, SBO = 256 B) with +0.0h tail fill.
        for (u32 idx = tid; idx < BM * BK; idx += 128u) {
            const u32 core_m = idx / 128u;
            const u32 rem = idx % 128u;
            const u32 k_blk = rem / 64u;
            const u32 in_core = rem % 64u;
            const u32 r = core_m * 8u + (in_core / 8u);
            const u32 k = k_blk * 8u + (in_core % 8u);
            as_tile[idx] = rx_fast_load_f16_zero(a, tile_m + u64(r), k0 + u64(k), p.m, p.k, p.a_rs);
        }
        // Stage B in K-major 8x8 core-matrix atom order (LBO = 128 B, SBO = 256 B) with +0.0h tail fill.
        for (u32 idx = tid; idx < BN * BK; idx += 128u) {
            const u32 core_n = idx / 128u;
            const u32 rem = idx % 128u;
            const u32 k_blk = rem / 64u;
            const u32 in_core = rem % 64u;
            const u32 n = core_n * 8u + (in_core / 8u);
            const u32 k = k_blk * 8u + (in_core % 8u);
            bs_tile[idx] = rx_fast_load_f16_zero(b, k0 + u64(k), tile_n + u64(n), p.k, p.n, p.b_rs);
        }
        // Order every writing lane's generic shared stores before async-proxy tcgen05.mma reads (PTX ISA 8.7 §9.7.16.5.5).
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        // Elected single thread issues PTX 8.7 tcgen05.mma (with 4-register zero disable-output-lane mask)
        // and commits completion to mbarrier.
        if (tid == 0u) {
            const u32 enable_acc = (k0 == 0ull) ? 0u : 1u;
            const u32 mask0 = 0u;
            const u32 mask1 = 0u;
            const u32 mask2 = 0u;
            const u32 mask3 = 0u;
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            asm volatile(
                "{\n"
                "  .reg .pred p_acc;\n"
                "  setp.ne.u32 p_acc, %8, 0;\n"
                "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%4, %5, %6, %7}, p_acc;\n"
                "}\n"
                :: "r"(tmem_addr), "l"(desc_a), "l"(desc_b), "r"(idesc),
                   "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3), "r"(enable_acc)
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

    // Read completed F32 accumulators from TMEM per PTX ISA 8.7 Layout F (M=64, cta_group::1, non-.ws):
    // each warp w accesses ONLY its own 32-lane datapath partition ((w * 32) << 16); lanes 0..15 hold
    // logical rows (w * 16 + lane) across all N = 64 columns while lanes 16..31 are unused padding.
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 warp_tmem_base = tmem_addr + ((warp * 32u) << 16);
    for (u32 c_off = 0u; c_off < BN; c_off += 16u) {
        u32 vals[16];
        const u32 col_addr = warp_tmem_base + c_off;
        // Keep tcgen05.ld and tcgen05.wait::ld in ONE inline asm block binding vals[] outputs.
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, "
            " %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=r"(vals[0]), "=r"(vals[1]), "=r"(vals[2]), "=r"(vals[3]),
              "=r"(vals[4]), "=r"(vals[5]), "=r"(vals[6]), "=r"(vals[7]),
              "=r"(vals[8]), "=r"(vals[9]), "=r"(vals[10]), "=r"(vals[11]),
              "=r"(vals[12]), "=r"(vals[13]), "=r"(vals[14]), "=r"(vals[15])
            : "r"(col_addr)
            : "memory"
        );
        if (lane < 16u) {
            const u64 row = tile_m + u64(warp * 16u + lane);
            #pragma unroll
            for (u32 i = 0; i < 16u; ++i) {
                const float f = __uint_as_float(vals[i]);
                rx_fast_store_f16_checked(c, row, tile_n + u64(c_off + i), p.m, p.n, p.c_rs, f);
            }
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
