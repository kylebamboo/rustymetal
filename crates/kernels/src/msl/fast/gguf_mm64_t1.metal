// Tier T1 dense GGUF GEMM and fused gate+up prefill (ExecMode::Fast).
// Both stage BM=64, BK=32 and 64 weight rows in 10,240 B of unioned SRAM.
// 256 threads (4x2 SG layout), 8 float8x8 accumulators per SG. SG 0..3 dequantize
// Bs while SG 4..7 load As. The fused kernel's 64 weight rows cover 32 gate and
// 32 up columns, with SwiGLU (p.batch == 0) or GeGLU (p.batch != 0).
// Depends on gguf_mm_t1.metal (T1GgufParams and shared epilogue) and
// gguf_deq_tile_t1.metal (T1DeqTile<F, 32u> and T1DeqDispatch).

template <typename T, uint BM, uint BK, uint STRIDE, uint LOAD_THREADS>
static inline void t1_gguf_mm64_stage_a(
    device const T* A,
    constant T1GgufParams& p,
    long a_base,
    uint m0,
    uint k0,
    bool a_vec4,
    uint load_tid,
    threadgroup half As[BM][STRIDE]
) {
    if (a_vec4 && BK <= p.k - k0) {
        const bool full_m = (m0 + BM <= p.m);
        _Pragma("unroll") for (uint v = load_tid; v < BM * (BK / 4u); v += LOAD_THREADS) {
            const uint gm = m0 + v / (BK / 4u);
            const uint c4 = (v % (BK / 4u)) * 4u;
            half4 hv = half4(0.0h);
            if (full_m || gm < p.m) {
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(k0 + c4));
                hv = half4(float4(av));
            }
            *(threadgroup half4*)(&As[v / (BK / 4u)][c4]) = hv;
        }
    } else {
        _Pragma("unroll") for (uint idx = load_tid; idx < BM * BK; idx += LOAD_THREADS) {
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gm = m0 + r;
            const uint gk = k0 + c;
            half v = half(0.0h);
            if (gm < p.m && gk < p.k) {
                v = half(t1_to_f32(A[a_base + long(gm) * p.a_rs + long(gk) * p.a_cs]));
            }
            As[r][c] = v;
        }
    }
}

template <typename T, typename F>
[[kernel]] void t1_gguf_mm64_bk32(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint NSG = 8u;
    constexpr uint LOAD_THREADS = (NSG / 2u) * 32u;
    constexpr uint STRIDE = BK + 8u;   // 40 halves = 80 B (16B-aligned, 0 bank conflicts)

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    const uint b = tg.z;
    if (m0 >= p.m || n0 >= p.n || b >= p.batch) return;

    const long a_base = p.a_off + long(b) * p.a_bs;
    const ulong c_base = (ulong(b) * p.m) * p.n;
    const bool a_contig = (p.a_cs == 1);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];          // 5,120 B
            alignas(16) half Bs[BN][STRIDE];          // 5,120 B -> 10,240 B
        } ab;
        alignas(16) float Cs_sg[NSG][8][T1_GGUF_CS_STRIDE];  // 9,216 B <= 10,240 B
    } smem;

    const uint sg_m = (sg_id >> 1u) * 16u;
    const uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    typename T1DeqDispatch<F, BN, BK, LOAD_THREADS, STRIDE>::State deq_st;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        if (tid < LOAD_THREADS) {
            T1DeqDispatch<F, BN, BK, LOAD_THREADS, STRIDE>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, smem.ab.Bs);
        } else {
            t1_gguf_mm64_stage_a<T, BM, BK, STRIDE, LOAD_THREADS>(A, p, a_base, m0, k0, a_vec4, tid - LOAD_THREADS, smem.ab.As);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // Stream `mb` one `j` at a time to keep VGPR pressure below the spill threshold across all formats.
        _Pragma("unroll") for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma[2];
            _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_n + j * 8u][ks], STRIDE, ulong2(0, 0), true);
                _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb, acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_sg
    }

    // Two SIMD-local 8x32 passes reuse each SG's scratch without a TG-wide epilogue barrier.
    const uint col_base = n0 + sg_n;
    if (col_base >= p.n) return;
    const bool n_vec4 = (n0 + BN <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u);
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        const uint row_base = m0 + sg_m + i * 8u;
        if (row_base >= p.m) break;
        if (i != 0u) simdgroup_barrier(mem_flags::mem_threadgroup); // Previous drain is done.
        _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], &smem.Cs_sg[sg_id][0][j * 8u], T1_GGUF_CS_STRIDE);
        }
        t1_gguf_drain_sg_rows<T>(C, p, c_base, row_base, col_base, n_vec4, lane, smem.Cs_sg[sg_id]);
    }
}

template <typename T, typename F>
[[kernel]] void t1_gguf_mm64_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint NSG = 8u;
    constexpr uint LOAD_THREADS = (NSG / 2u) * 32u;
    constexpr uint STRIDE = BK + 8u;   // 40 halves = 80 B (16B-aligned, 0 bank conflicts)
    constexpr uint CS_STRIDE = 20u;    // 16 columns + 4 floats of padding

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    if (m0 >= p.m || n0 >= p.n) return;

    const bool is_geglu = (p.batch != 0u);
    const long a_base = p.a_off;
    const bool a_vec4 = ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];              // 5,120 B
            alignas(16) half Bs[2u * BN][STRIDE];         // 5,120 B -> 10,240 B
        } ab;
        struct {
            alignas(16) float g[NSG][8][CS_STRIDE];       // 5,120 B
            alignas(16) float u[NSG][8][CS_STRIDE];       // 5,120 B -> 10,240 B
        } c_sg;
    } smem;

    // Each SG computes 16x16 gate and up tiles (four accumulators each).
    const uint sg_m = (sg_id >> 1u) * 16u;
    const uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc_g[2][2];
    simdgroup_float8x8 acc_u[2][2];
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < 2u; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Cooperative gate + up dequant: b_row 0..31 = W_gate (SG 0..1), 32..63 = W_up (SG 2..3).
    const uint b_row = tid >> 1u;
    const uint b_sh = tid & 1u;
    const bool is_up = (b_row >= BN);
    const uint col_local = n0 + (b_row & (BN - 1u));
    const bool valid_col = (col_local < p.n);
    const ulong col_w = ulong(col_local) + (is_up ? ulong(p.n) : 0ul);

    typename T1DeqTile<F, BK>::State deq_st;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        if (tid < LOAD_THREADS) {
            T1DeqTile<F, BK>::step(QS, MT, col_w, valid_col, k0, b_sh, p.k, deq_st, &smem.ab.Bs[b_row][0]);
        } else {
            t1_gguf_mm64_stage_a<T, BM, BK, STRIDE, LOAD_THREADS>(A, p, a_base, m0, k0, a_vec4, tid - LOAD_THREADS, smem.ab.As);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // Stream `mb` one `j` at a time for gate then up (only 3 half8x8 regs live across MMA).
        _Pragma("unroll") for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, &smem.ab.As[sg_m][ks], STRIDE);
            simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][ks], STRIDE);
            _Pragma("unroll") for (uint j = 0u; j < 2u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_n + j * 8u][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g[0][j], ma0, mb, acc_g[0][j]);
                simdgroup_multiply_accumulate(acc_g[1][j], ma1, mb, acc_g[1][j]);
                simdgroup_load(mb, &smem.ab.Bs[BN + sg_n + j * 8u][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_u[0][j], ma0, mb, acc_u[0][j]);
                simdgroup_multiply_accumulate(acc_u[1][j], ma1, mb, acc_u[1][j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased c_sg
    }

    // 2 warp-local 8x16 fused activation passes via smem.c_sg.{g,u}[sg_id] (0 cross-SG barriers).
    const uint col_base = n0 + sg_n;
    if (col_base >= p.n) return;
    const bool n_vec4 = (n0 + BN <= p.n) && ((p.n & 3u) == 0u);

    _Pragma("unroll") for (uint pass = 0u; pass < 2u; ++pass) {
        const uint row_base = m0 + sg_m + pass * 8u;
        if (row_base >= p.m) break;
        if (pass == 1u) {
            simdgroup_barrier(mem_flags::mem_threadgroup); // Pass 0 drain complete before Pass 1 simdgroup_store
        }
        _Pragma("unroll") for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc_g[pass][j], &smem.c_sg.g[sg_id][0][j * 8u], CS_STRIDE);
            simdgroup_store(acc_u[pass][j], &smem.c_sg.u[sg_id][0][j * 8u], CS_STRIDE);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup); // c_sg.{g,u}[sg_id] visible to all 32 lanes
        if (n_vec4 && (row_base + 8u <= p.m)) {
            const uint r = lane >> 2u;
            const uint c4 = (lane & 3u) << 2u;
            const float4 gv = *(threadgroup const float4*)(&smem.c_sg.g[sg_id][r][c4]);
            const float4 uv = *(threadgroup const float4*)(&smem.c_sg.u[sg_id][r][c4]);
            float4 act;
            if (is_geglu) {
                const float4 inner = 0.7978845608028654f * (gv + 0.044715f * gv * gv * gv);
                act = 0.5f * gv * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
            } else {
                act = select(gv / (1.0f + fast::exp(-gv)), float4(0.0f), gv < -80.0f);
            }
            *(device vec<T, 4>*)(C + ulong(row_base + r) * p.n + col_base + c4) = vec<T, 4>(act * uv);
        } else {
            _Pragma("unroll") for (uint idx = lane; idx < 128u; idx += 32u) {
                const uint r = idx >> 4u;
                const uint c = idx & 15u;
                const uint gm = row_base + r;
                const uint gn = col_base + c;
                if (gm < p.m && gn < p.n) {
                    const float g = smem.c_sg.g[sg_id][r][c];
                    const float u = smem.c_sg.u[sg_id][r][c];
                    float act;
                    if (is_geglu) {
                        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                        act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                    } else {
                        act = (g < -80.0f) ? 0.0f : (g / (1.0f + fast::exp(-g)));
                    }
                    C[ulong(gm) * p.n + gn] = t1_from_f32<T>(act * u);
                }
            }
        }
    }
}

#define RX_T1_GGUF_MM64_DT(NAME, F, T, DTAG)                                                       \
    template [[host_name("t1_gguf_mm64_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm64_bk32<T, F>(                                                       \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm64_act_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_gguf_mm64_act<T, F>(                                                        \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);

#define RX_T1_GGUF_MM64_INST(NAME, F)                                                              \
    RX_T1_GGUF_MM64_DT(NAME, F, float, f32)                                                        \
    RX_T1_GGUF_MM64_DT(NAME, F, half, f16)                                                         \
    RX_T1_GGUF_MM64_DT(NAME, F, bfloat, bf16)

RX_T1_GGUF_MM64_INST(q8_0,    T1GgufQ8_0)
RX_T1_GGUF_MM64_INST(q4_k,    T1GgufQ4K)
RX_T1_GGUF_MM64_INST(q6_k,    T1GgufQ6K)
RX_T1_GGUF_MM64_INST(q4_0,    T1GgufQ4_0)
RX_T1_GGUF_MM64_INST(q4_1,    T1GgufQ4_1)
RX_T1_GGUF_MM64_INST(q5_0,    T1GgufQ5L<false>)
RX_T1_GGUF_MM64_INST(q5_1,    T1GgufQ5L<true>)
RX_T1_GGUF_MM64_INST(q2_k,    T1GgufQ2K)
RX_T1_GGUF_MM64_INST(q3_k,    T1GgufQ3K)
RX_T1_GGUF_MM64_INST(q5_k,    T1GgufQ5K)
RX_T1_GGUF_MM64_INST(iq4_nl,  T1GgufIQ4NL)
RX_T1_GGUF_MM64_INST(iq4_xs,  T1GgufIQ4XS)
RX_T1_GGUF_MM64_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_GGUF_MM64_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_GGUF_MM64_INST(iq2_s,   T1GgufIQ2S)
RX_T1_GGUF_MM64_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_GGUF_MM64_INST(iq3_s,   T1GgufIQ3S)
RX_T1_GGUF_MM64_INST(mxfp4,   T1GgufMXFP4)
RX_T1_GGUF_MM64_INST(nvfp4,   T1GgufNVFP4)
RX_T1_GGUF_MM64_INST(q1_0,    T1GgufQ1_0)
RX_T1_GGUF_MM64_INST(q2_0,    T1GgufQ2_0)
RX_T1_GGUF_MM64_INST(ptq1_0,  T1GgufPTQ1_0)
