// Tier T1 Metal 4.0 GGUF prefill GEMM (`Domain::FastM5Tensor`, `ExecMode::Fast`).
// Computes `C [batch, M, N] = A [batch, M, K] @ dequant(W [N, K])^T` via homogeneous `half`
// staging (`As[64][40]` + `Bs[64][40]` = `10,240 B` -> 3 TGs/core), `T1DeqDispatch` (reusing
// `gguf_policies_t1.metal`, `gguf_fp4_t1.metal`, `gguf_deq_tile_t1.metal` unmodified), and
// `mpp::tensor_ops::matmul2d` (`64 x 64 x 32`, `execution_simdgroups<4>`, `relaxed_precision = false`,
// `mode::multiply_accumulate`) with 0 B extra epilogue threadgroup memory.
//
// Host preconditions enforced by `eval/fast_m5_tensor.rs`:
//   - Always dispatched with exact grid `(ceil(N/64), ceil(M/64), batch)` and 128 threads/TG.
//   - `M >= 32`, `N >= 1`, `K >= 32`, `K % 32 == 0`, `M, N, K <= INT_MAX`, `batch >= 1`.
//   - Output buffer `C` is contiguous `[batch, M, N]` and does not alias `A`, `QS`, or `MT`.

struct T1M5GgufParams {
    uint m, n, k, batch;
    long a_bs, a_rs, a_cs, a_off;
};

template <typename T, typename F>
[[kernel]] void t1_m5_gguf_mm64_bk32(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T* __restrict     C  [[buffer(3)]],
    constant T1M5GgufParams& p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u; // 40 halves = 80 B (16B-aligned, 0 bank conflicts)
    constexpr uint BK4 = BK >> 2u;   // 8
    constexpr uint BK4_SHIFT = 3u;
    constexpr uint BK_SHIFT = 5u;

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    const uint bz = tg.z;
    const uint m_rem = (m0 < p.m) ? min(BM, p.m - m0) : 0u;
    const uint n_rem = (n0 < p.n) ? min(BN, p.n - n0) : 0u;

    const long a_base = p.a_off + long(bz) * p.a_bs;
    const ulong c_base = (ulong(bz) * ulong(p.m)) * ulong(p.n);
    const bool a_contig = (p.a_cs == 1);
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    alignas(16) threadgroup half As[BM][STRIDE]; // 5,120 B
    alignas(16) threadgroup half Bs[BN][STRIDE]; // 5,120 B -> total 10,240 B (3 TGs/core)

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tAs = tensor(&As[0][0], extents<int, int(BK), int(BM)>(), array<int, 2>{1, int(STRIDE)});
    auto tBs = tensor(&Bs[0][0], extents<int, int(BK), int(BN)>(), array<int, 2>{1, int(STRIDE)});
    auto cT = op.get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tAs)>,
        remove_addrspace_t<decltype(tBs)>,
        float
    >();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&As[r][c4]) = half4(float4(av));
            }
        } else if (full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
                const uint gm = m0 + r;
                half4 hv = half4(0.0h);
                if (gm < p.m) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(k0 + c4));
                    hv = half4(float4(av));
                }
                *(threadgroup half4*)(&As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m && gk < p.k) {
                    const long idx_a = a_contig
                        ? (a_base + long(gm) * p.a_rs + long(gk))
                        : (a_base + long(gm) * p.a_rs + long(gk) * p.a_cs);
                    v = half(t1_to_f32(A[idx_a]));
                }
                As[r][c] = v;
            }
        }

        // `T1DeqDispatch` zero-fills all tail lanes (`n >= p.n` or `k >= p.k`) via `t1_zero_half16`.
        T1DeqDispatch<F, BN, BK, NT, STRIDE>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready before collective run
        op.run(tAs, tBs, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup); // collective run complete before next K-tile overwrites As & Bs
    }

    if constexpr (is_same_v<T, float>) {
        device float* c_ptr = C + c_base + ulong(m0) * ulong(p.n) + ulong(n0);
        auto tC = tensor(
            c_ptr,
            dextents<int, 2>(int(n_rem), int(m_rem)),
            array<int, 2>{1, int(p.n)}
        );
        cT.store(tC);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const uint r = m0 + uint(idx[1]);
                const uint c = n0 + uint(idx[0]);
                if (r < p.m && c < p.n) {
                    C[c_base + ulong(r) * ulong(p.n) + ulong(c)] = t1_from_f32<T>(cT[i]);
                }
            }
        }
    }
}

#define RX_T1_M5_GGUF_MM64_DT(NAME, F, T, DTAG)                                                    \
    template [[host_name("t1_m5_gguf_mm64_" #NAME "_" #DTAG)]]                                     \
    [[kernel]] void t1_m5_gguf_mm64_bk32<T, F>(                                                    \
        device const T*, device const uint*, device const uint*, device T* __restrict,             \
        constant T1M5GgufParams&, uint3, uint);

#define RX_T1_M5_GGUF_MM64_INST(NAME, F)                                                           \
    RX_T1_M5_GGUF_MM64_DT(NAME, F, half,   f16)                                                    \
    RX_T1_M5_GGUF_MM64_DT(NAME, F, bfloat, bf16)                                                   \
    RX_T1_M5_GGUF_MM64_DT(NAME, F, float,  f32)

RX_T1_M5_GGUF_MM64_INST(q4_0, T1GgufQ4_0)
RX_T1_M5_GGUF_MM64_INST(q4_k, T1GgufQ4K)
RX_T1_M5_GGUF_MM64_INST(q5_k, T1GgufQ5K)
RX_T1_M5_GGUF_MM64_INST(q6_k, T1GgufQ6K)
RX_T1_M5_GGUF_MM64_INST(q8_0, T1GgufQ8_0)
