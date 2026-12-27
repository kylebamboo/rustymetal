// Tier T1 fused transposed GGUF simdgroup_matrix backward GEMM (`--fast-train` `dX = dY @ W`).
// Computes `C [batch, M, K_w] = A [batch, M, N_w] @ dequant(W [N_w, K_w])` directly from packed
// GGUF planes (`Q4_K`, `Q4_0`, `MXFP4`) with zero transpose and `8,192 B` SRAM:
//   - `BM = 32` (M rows), `BN_step = 32` (contraction along `N_w`), `BK_out = 64` (output along `K_w`)
//   - `NSG = 4` (128 threads, 2x2 simdgroup layout, `TM = 2`, `TK = 4`)
//   - `As[32][40]` half (`2,560 B`) + `Bs[32][72]` half (`4,608 B`) unioned with `Cs[32][64]`
//     float (`8,192 B`), zero divergent barriers, tail zero-fill on non-multiple `(M, N_w, K_w)`.
// Parameter mapping (`T1GgufParams`): `p.m = M`, `p.n = K_w` (output cols), `p.k = N_w` (contract).

template <typename T, typename F>
[[kernel]] void t1_gguf_mm_t(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN_STEP = 32u;
    constexpr uint BK_OUT = 64u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint A_STRIDE = BN_STEP + 8u; // 40 halfs (bank-conflict-free)
    constexpr uint B_STRIDE = BK_OUT + 8u;  // 72 halfs (bank-conflict-free)
    constexpr uint TM = 2u;                 // 16 rows / SG
    constexpr uint TK = 4u;                 // 32 cols / SG
    constexpr uint BN4 = BN_STEP >> 2u;     // 8

    const uint k0 = tg.x * BK_OUT;
    const uint m0 = tg.y * BM;
    const uint b = tg.z;
    if (m0 >= p.m || k0 >= p.n || b >= p.batch) return;

    const long a_base = p.a_off + long(b) * p.a_bs;
    const ulong c_base = (ulong(b) * p.m) * p.n;
    const bool a_contig = (p.a_cs == 1);
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    threadgroup union {
        struct {
            alignas(16) half As[BM][A_STRIDE];      // 2,560 B
            alignas(16) half Bs[BN_STEP][B_STRIDE]; // 4,608 B
        } ab;
        alignas(16) float Cs[BM][BK_OUT];           // 8,192 B
    } smem;

    const uint sg_m = (sg_id >> 1u) * (TM * 8u);
    const uint sg_k = (sg_id & 1u) * (TK * 8u);
    const uint b_n = tid >> 2u;   // 0..31 contraction row within BN_STEP
    const uint b_sh = tid & 3u;   // 0..3  16-elem horizontal chunk within BK_OUT

    simdgroup_float8x8 acc[TM][TK];
    _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TK; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint n0 = 0u; n0 < p.k; n0 += BN_STEP) {
        const bool full_n = (n0 + BN_STEP <= p.k);
        if (full_m && full_n && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
                const uint r = vidx >> 3u;
                const uint c4 = (vidx & 7u) << 2u;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(n0 + c4));
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = half4(float4(av));
            }
        } else if (full_n && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
                const uint r = vidx >> 3u;
                const uint c4 = (vidx & 7u) << 2u;
                const uint gm = m0 + r;
                half4 hv = half4(0.0h);
                if (gm < p.m) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(n0 + c4));
                    hv = half4(float4(av));
                }
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BN_STEP; idx += NT) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint gm = m0 + r;
                const uint gn = n0 + c;
                half v = half(0.0h);
                if (gm < p.m && gn < p.k) {
                    const long idx_a = a_contig
                        ? (a_base + long(gm) * p.a_rs + long(gn))
                        : (a_base + long(gm) * p.a_rs + long(gn) * p.a_cs);
                    v = half(t1_to_f32(A[idx_a]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        const uint row_w = n0 + b_n;
        T1DeqRowT64<F>::step(QS, MT, ulong(row_w), row_w < p.k, k0, b_sh, p.n, &smem.ab.Bs[b_n][0]);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Row-major As[m, n] @ row-major Bs[n, k] -> zero transpose on both operands.
        _Pragma("unroll") for (uint ns = 0u; ns < BN_STEP; ns += 8u) {
            simdgroup_half8x8 ma[TM];
            _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][ns], A_STRIDE);
            }
            _Pragma("unroll") for (uint j = 0u; j < TK; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[ns][sg_k + j * 8u], B_STRIDE);
                _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb, acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TK; ++j) {
            simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8u][sg_k + j * 8u], BK_OUT);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (full_m && (k0 + BK_OUT <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u)) {
        constexpr uint BK4 = BK_OUT >> 2u; // 16
        _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
            const uint r = vidx >> 4u;
            const uint c = (vidx & 15u) << 2u;
            const float4 fv = *(threadgroup const float4*)(&smem.Cs[r][c]);
            *(device vec<T, 4>*)(C + c_base + ulong(m0 + r) * p.n + k0 + c) = vec<T, 4>(fv);
        }
    } else {
        _Pragma("unroll") for (uint idx = tid; idx < BM * BK_OUT; idx += NT) {
            const uint r = idx >> 6u;
            const uint c = idx & 63u;
            const uint gm = m0 + r;
            const uint gk = k0 + c;
            if (gm < p.m && gk < p.n) {
                C[c_base + ulong(gm) * p.n + gk] = t1_from_f32<T>(smem.Cs[r][c]);
            }
        }
    }
}

#define RX_T1_GGUF_MM_T_DT(NAME, F, T, DTAG)                                                       \
    template [[host_name("t1_gguf_mm_t_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm_t<T, F>(                                                            \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_GGUF_MM_T_INST(NAME, F)                                                              \
    RX_T1_GGUF_MM_T_DT(NAME, F, float, f32)                                                        \
    RX_T1_GGUF_MM_T_DT(NAME, F, half, f16)                                                         \
    RX_T1_GGUF_MM_T_DT(NAME, F, bfloat, bf16)

RX_T1_GGUF_MM_T_INST(q4_k,  T1GgufQ4K)
RX_T1_GGUF_MM_T_INST(q4_0,  T1GgufQ4_0)
RX_T1_GGUF_MM_T_INST(mxfp4, T1GgufMXFP4)
