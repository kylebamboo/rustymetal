// Tier T1 `BM = 16` batched MoE GGUF `simdgroup_matrix` kernels (`ExecMode::Fast`, Lock 3a):
//   - `t1_moe_gguf_mm16_<fmt>_<dt>`: `BM=16, BN=64, BK=32, NSG=4` (`1x4` along `N`, `TM=2, TN=2`,
//     4 accs/SG, `As[16][40] + Bs[64][40] = 6,400 B` unioned with single-pass `Cs[16][68] + row_id[16]`,
//     `6,528 B` static SRAM = 4 TGs/core; preserves `len < 4` zero-barrier register-dot fast path).
//   - `t1_moe_gguf_mm16_act_<fmt>_<dt>`: fused `gate + up + SwiGLU (aux==0) | GeGLU (aux==1)` with
//     `BM=16, BN=32, BK=32, NSG=4` (`1x4` along `N`, `TM=2, TN=1`, 4 accs/SG, `As[16][40] + Bs[64][40]`
//     unioned with single-pass `Cs_g[16][36] + Cs_u[16][36] + row_id[16]`, `6,528 B` static SRAM = 4 TGs/core).
// Depends on `moe_mm_t1.metal` (`T1MoeGatherParams`, `t1_gg_exp_rows`, `t1_moe_load_item`,
// `t1_moe_fill_nan`) and `gguf_deq_tile_t1.metal` (`T1DeqTile<F, 32u>`, `T1DeqDispatch`).

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_mm16(
    device const T*             A  [[buffer(0)]],
    device const uint*          QS [[buffer(1)]],
    device const uint*          MT [[buffer(2)]],
    device T*                   Y  [[buffer(4)]],
    constant T1MoeGatherParams& P  [[buffer(5)]],
    device const uint*          sc [[buffer(7)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint CS_STRIDE = BN + 4u; // 68 floats = 272 B (16B-aligned, 0 bank conflicts)
    constexpr uint TN = 2u;

    uint e, len;
    device const uint* rows;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan<T, BN>(Y, rows, len, n0, P.n, tid, NT);
        return;
    }

    const ulong e_col_base = ulong(e) * ulong(t1_gg_exp_rows(P, P.n));

    // Preserved `len < 4` zero-barrier register-dot fast path (16 cols/SG across 4 SGs).
    if (len < 4u) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint COLS_PER_SG = BN / NSG;
        const uint n_segs = P.k >> 4;
        const bool contig = (P.x_cs == 1);
        long a_base[3];
        uint out_row[3];
        _Pragma("unroll") for (uint r = 0u; r < 3u; ++r) {
            if (r < len) {
                const uint rid = rows[r];
                out_row[r] = rid;
                a_base[r] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
            } else {
                out_row[r] = 0u;
                a_base[r] = 0;
            }
        }
        const uint sg_c0 = n0 + sg_id * COLS_PER_SG;
        for (uint c_off = 0u; c_off < COLS_PER_SG; ++c_off) {
            const uint col_l = sg_c0 + c_off;
            if (col_l >= P.n) break;
            const ulong wrow = e_col_base + ulong(col_l);
            float acc_s[3] = {0.0f, 0.0f, 0.0f};
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta ms = F::seg(MT, wrow, k0, P.k);
                const ulong qbase = T1QL<F>::at(wrow, k0, P.k);
                uint ws[W_PER_SEG];
                t1_load_seg_words_shared<F, W_PER_SEG>(QS, qbase, ws);
                float wv[16];
                _Pragma("unroll") for (uint j = 0u; j < W_PER_SEG; ++j) {
                    const uint w = ws[j];
                    const typename F::Meta mw = F::word(ms, j);
                    _Pragma("unroll") for (uint q = 0u; q < F::PER; ++q) {
                        wv[j * F::PER + q] = F::deq(w, q, mw);
                    }
                }
                _Pragma("unroll") for (uint r = 0u; r < 3u; ++r) {
                    if (r < len) {
                        float s = acc_s[r];
                        if (contig && ((a_base[r] & 3l) == 0l)) {
                            device const vec<T, 4>* vp = reinterpret_cast<device const vec<T, 4>*>(A + a_base[r] + k0);
                            _Pragma("unroll") for (uint q = 0u; q < 4u; ++q) {
                                const float4 fv = float4(vp[q]);
                                const float4 w4 = float4(wv[q * 4u + 0u], wv[q * 4u + 1u], wv[q * 4u + 2u], wv[q * 4u + 3u]);
                                s += dot(fv, w4);
                            }
                        } else if (contig) {
                            device const T* ap = A + a_base[r] + k0;
                            _Pragma("unroll") for (uint i = 0u; i < 16u; ++i) s = fma(t1_to_f32(ap[i]), wv[i], s);
                        } else {
                            _Pragma("unroll") for (uint i = 0u; i < 16u; ++i) {
                                s = fma(t1_to_f32(A[a_base[r] + long(k0 + i) * P.x_cs]), wv[i], s);
                            }
                        }
                        acc_s[r] = s;
                    }
                }
            }
            const bool is_crelu2 = (P.aux == 2u);
            const float clamp_c = is_crelu2 ? as_type<float>(uint(P.w_ns)) : 0.0f;
            _Pragma("unroll") for (uint r = 0u; r < 3u; ++r) {
                if (r < len) {
                    float tot = simd_sum(acc_s[r]);
                    if (lane == 0u) {
                        if (is_crelu2) tot = t1_moe_clamped_relu2(tot, clamp_c);
                        Y[ulong(out_row[r]) * P.n + col_l] = t1_from_f32<T>(tot);
                    }
                }
            }
        }
        return;
    }

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];     // 1,280 B
            alignas(16) half Bs[BN][STRIDE];     // 5,120 B -> 6,400 B
        } ab;
        struct {
            alignas(16) float Cs[BM][CS_STRIDE]; // 4,352 B
            uint row_id[BM];                     //    64 B -> 4,416 B <= 6,400 B
        } epi;
    } smem;
    threadgroup long row_base[BM];               // 128 B -> 6,528 B total static SRAM

    if (tid < len) {
        const uint rid = rows[tid];
        row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1 x 4 SG layout along N: each SG owns all 16 M-rows (TM=2) and 16 N-cols (TN=2) -> 4 accs/SG.
    const uint sg_n = sg_id * 16u;
    const bool a_contig = (P.x_cs == 1);

    simdgroup_float8x8 acc[2][TN];
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
    for (uint k0 = 0u; k0 < P.k; k0 += BK) {
        const bool full_k = (k0 + BK <= P.k);
        if (full_k && a_contig) {
            // BM * (BK / 4) = 16 * 8 = 128 == NT: one half4 per thread.
            const uint r = tid >> 3u;
            const uint c4 = (tid & 7u) << 2u;
            half4 hv = half4(0.0h);
            if (r < len) {
                const long rb = row_base[r];
                if ((rb & 3l) == 0l) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + rb + long(k0 + c4));
                    hv = half4(float4(av));
                } else {
                    device const T* ap = A + rb + long(k0 + c4);
                    hv = half4(half(t1_to_f32(ap[0])), half(t1_to_f32(ap[1])),
                               half(t1_to_f32(ap[2])), half(t1_to_f32(ap[3])));
                }
            }
            *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (r < len && gk < P.k) {
                    v = half(t1_to_f32(A[row_base[r] + long(gk) * P.x_cs]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        T1DeqDispatch<F, BN, BK, NT, STRIDE>::run(QS, MT, n0, P.n, e_col_base, k0, P.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, &smem.ab.As[0][ks], STRIDE);
            simdgroup_load(ma1, &smem.ab.As[8][ks], STRIDE);
            _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_n + j * 8u][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs
    }

    // Single-pass Cs[16][68] epilogue (own path, not `t1_moe_store_tile`).
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
            simdgroup_store(acc[i][j], &smem.epi.Cs[i * 8u][sg_n + j * 8u], CS_STRIDE);
        }
    }
    if (tid < len) smem.epi.row_id[tid] = rows[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_crelu2 = (P.aux == 2u);
    const float clamp_c = is_crelu2 ? as_type<float>(uint(P.w_ns)) : 0.0f;
    if ((P.n & 3u) == 0u) {
        constexpr uint BN4 = BN >> 2u; // 16 vec4s/row -> 256 total -> 2 iters/thread
        _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
            const uint r = vidx >> 4u;
            const uint c4 = (vidx & 15u) << 2u;
            const uint gn = n0 + c4;
            if (r < len && gn < P.n) {
                float4 fv = *reinterpret_cast<threadgroup const float4*>(&smem.epi.Cs[r][c4]);
                if (is_crelu2) {
                    fv = float4(
                        t1_moe_clamped_relu2(fv.x, clamp_c),
                        t1_moe_clamped_relu2(fv.y, clamp_c),
                        t1_moe_clamped_relu2(fv.z, clamp_c),
                        t1_moe_clamped_relu2(fv.w, clamp_c));
                }
                *reinterpret_cast<device vec<T, 4>*>(Y + ulong(smem.epi.row_id[r]) * P.n + gn) = vec<T, 4>(fv);
            }
        }
    } else {
        for (uint idx = tid; idx < BM * BN; idx += NT) {
            const uint r = idx >> 6u;
            const uint c = idx & 63u;
            const uint gn = n0 + c;
            if (r < len && gn < P.n) {
                float v = smem.epi.Cs[r][c];
                if (is_crelu2) v = t1_moe_clamped_relu2(v, clamp_c);
                Y[ulong(smem.epi.row_id[r]) * P.n + gn] = t1_from_f32<T>(v);
            }
        }
    }
}

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_mm16_act(
    device const T*             A    [[buffer(0)]],
    device const uint*          G_QS [[buffer(1)]],
    device const uint*          G_MT [[buffer(2)]],
    device const uint*          U_QS [[buffer(3)]],
    device const uint*          U_MT [[buffer(4)]],
    device T*                   Y    [[buffer(5)]],
    constant T1MoeGatherParams& P    [[buffer(6)]],
    device const uint*          sc   [[buffer(7)]],
    uint3                       tg   [[threadgroup_position_in_grid]],
    uint                        tid  [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u; // 32 output cols (Bs[0..31] = W_gate, Bs[32..63] = W_up)
    constexpr uint BK = 32u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint CS_STRIDE = BN + 4u; // 36 floats = 144 B (16B-aligned, 0 bank conflicts)

    uint e, len;
    device const uint* rows;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan<T, BN>(Y, rows, len, n0, P.n, tid, NT);
        return;
    }

    const ulong e_col_base = ulong(e) * ulong(t1_gg_exp_rows(P, P.n));
    const bool is_geglu = (P.aux != 0u);

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];       // 1,280 B
            alignas(16) half Bs[2u * BN][STRIDE];  // 5,120 B -> 6,400 B
        } ab;
        struct {
            alignas(16) float Cs_g[BM][CS_STRIDE]; // 2,304 B
            alignas(16) float Cs_u[BM][CS_STRIDE]; // 2,304 B -> 4,608 B
            uint row_id[BM];                       //    64 B -> 4,672 B <= 6,400 B
        } epi;
    } smem;
    threadgroup long row_base[BM];                 // 128 B -> 6,528 B total static SRAM

    if (tid < len) {
        const uint rid = rows[tid];
        row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Locked 1 x 4 SG layout along N (SG_M=1, SG_N=4, TM=2, TN=1 -> 4 accs/SG: acc_g[2] + acc_u[2]).
    const uint sg_n = sg_id * 8u;
    const bool a_contig = (P.x_cs == 1);

    simdgroup_float8x8 acc_g[2];
    simdgroup_float8x8 acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Parallel gate/up dequant (SG 0..1 -> W_gate, SG 2..3 -> W_up; zero warp divergence).
    const uint b_row = tid >> 1u;
    const uint b_sh = tid & 1u;
    const bool is_up = (b_row >= BN);
    const uint col_local = n0 + (b_row & (BN - 1u));
    const bool col_ok = (col_local < P.n);
    const ulong col_w = e_col_base + ulong(col_local);
    device const uint* my_qs = is_up ? U_QS : G_QS;
    device const uint* my_mt = is_up ? U_MT : G_MT;

    typename T1DeqTile<F, BK>::State deq_st;
    for (uint k0 = 0u; k0 < P.k; k0 += BK) {
        const bool full_k = (k0 + BK <= P.k);
        if (full_k && a_contig) {
            const uint r = tid >> 3u;
            const uint c4 = (tid & 7u) << 2u;
            half4 hv = half4(0.0h);
            if (r < len) {
                const long rb = row_base[r];
                if ((rb & 3l) == 0l) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + rb + long(k0 + c4));
                    hv = half4(float4(av));
                } else {
                    device const T* ap = A + rb + long(k0 + c4);
                    hv = half4(half(t1_to_f32(ap[0])), half(t1_to_f32(ap[1])),
                               half(t1_to_f32(ap[2])), half(t1_to_f32(ap[3])));
                }
            }
            *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (r < len && gk < P.k) {
                    v = half(t1_to_f32(A[row_base[r] + long(gk) * P.x_cs]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        T1DeqTile<F, BK>::step(my_qs, my_mt, col_w, col_ok, k0, b_sh, P.k, deq_st, &smem.ab.Bs[b_row][0]);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb;
            simdgroup_load(ma0, &smem.ab.As[0][ks], STRIDE);
            simdgroup_load(ma1, &smem.ab.As[8][ks], STRIDE);
            simdgroup_load(mb, &smem.ab.Bs[sg_n][ks], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g[0], ma0, mb, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], ma1, mb, acc_g[1]);
            simdgroup_load(mb, &smem.ab.Bs[BN + sg_n][ks], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_u[0], ma0, mb, acc_u[0]);
            simdgroup_multiply_accumulate(acc_u[1], ma1, mb, acc_u[1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_{g,u}
    }

    // Single-pass fused SwiGLU / GeGLU epilogue via Cs_g[16][36] + Cs_u[16][36].
    simdgroup_store(acc_g[0], &smem.epi.Cs_g[0][sg_n], CS_STRIDE);
    simdgroup_store(acc_g[1], &smem.epi.Cs_g[8][sg_n], CS_STRIDE);
    simdgroup_store(acc_u[0], &smem.epi.Cs_u[0][sg_n], CS_STRIDE);
    simdgroup_store(acc_u[1], &smem.epi.Cs_u[8][sg_n], CS_STRIDE);
    if (tid < len) smem.epi.row_id[tid] = rows[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((P.n & 3u) == 0u) {
        // BM * (BN / 4) = 16 * 8 = 128 == NT: one vec<T, 4> per thread.
        const uint r = tid >> 3u;
        const uint c4 = (tid & 7u) << 2u;
        const uint gn = n0 + c4;
        if (r < len && gn < P.n) {
            const float4 gv = *reinterpret_cast<threadgroup const float4*>(&smem.epi.Cs_g[r][c4]);
            const float4 uv = *reinterpret_cast<threadgroup const float4*>(&smem.epi.Cs_u[r][c4]);
            float4 act;
            if (is_geglu) {
                const float4 inner = 0.7978845608028654f * (gv + 0.044715f * gv * gv * gv);
                act = 0.5f * gv * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
            } else {
                act = select(gv / (1.0f + fast::exp(-gv)), float4(0.0f), gv < -80.0f);
            }
            *reinterpret_cast<device vec<T, 4>*>(Y + ulong(smem.epi.row_id[r]) * P.n + gn) = vec<T, 4>(act * uv);
        }
    } else {
        for (uint idx = tid; idx < BM * BN; idx += NT) {
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            const uint gn = n0 + c;
            if (r < len && gn < P.n) {
                const float g = smem.epi.Cs_g[r][c];
                const float u = smem.epi.Cs_u[r][c];
                float act;
                if (is_geglu) {
                    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                    act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                } else {
                    act = (g < -80.0f) ? 0.0f : (g / (1.0f + fast::exp(-g)));
                }
                Y[ulong(smem.epi.row_id[r]) * P.n + gn] = t1_from_f32<T>(act * u);
            }
        }
    }
}

#define RX_T1_MOE_GGUF_MM16_DT(NAME, F, T, DTAG)                                                   \
    template [[host_name("t1_moe_gguf_mm16_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_moe_gguf_mm16<T, F>(                                                        \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);                 \
    template [[host_name("t1_moe_gguf_mm16_act_" #NAME "_" #DTAG)]]                                \
    [[kernel]] void t1_moe_gguf_mm16_act<T, F>(                                                    \
        device const T*, device const uint*, device const uint*,                                   \
        device const uint*, device const uint*, device T*,                                         \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);

#define RX_T1_MOE_GGUF_MM16_INST(NAME, F)                                                          \
    RX_T1_MOE_GGUF_MM16_DT(NAME, F, float, f32)                                                    \
    RX_T1_MOE_GGUF_MM16_DT(NAME, F, half, f16)                                                     \
    RX_T1_MOE_GGUF_MM16_DT(NAME, F, bfloat, bf16)

RX_T1_MOE_GGUF_MM16_INST(q8_0,   T1GgufQ8_0)
RX_T1_MOE_GGUF_MM16_INST(q4_k,   T1GgufQ4K)
RX_T1_MOE_GGUF_MM16_INST(q6_k,   T1GgufQ6K)
RX_T1_MOE_GGUF_MM16_INST(q4_0,   T1GgufQ4_0)
RX_T1_MOE_GGUF_MM16_INST(q4_1,   T1GgufQ4_1)
RX_T1_MOE_GGUF_MM16_INST(q5_0,   T1GgufQ5L<false>)
RX_T1_MOE_GGUF_MM16_INST(q5_1,   T1GgufQ5L<true>)
RX_T1_MOE_GGUF_MM16_INST(q2_k,   T1GgufQ2K)
RX_T1_MOE_GGUF_MM16_INST(q3_k,   T1GgufQ3K)
RX_T1_MOE_GGUF_MM16_INST(q5_k,   T1GgufQ5K)
RX_T1_MOE_GGUF_MM16_INST(iq4_nl, T1GgufIQ4NL)
RX_T1_MOE_GGUF_MM16_INST(iq4_xs, T1GgufIQ4XS)
RX_T1_MOE_GGUF_MM16_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_GGUF_MM16_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_MOE_GGUF_MM16_INST(iq2_s,   T1GgufIQ2S)
RX_T1_MOE_GGUF_MM16_INST(iq1_s,   T1GgufIQ1S)
RX_T1_MOE_GGUF_MM16_INST(iq1_m,   T1GgufIQ1M)
RX_T1_MOE_GGUF_MM16_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_GGUF_MM16_INST(iq3_s,   T1GgufIQ3S)
RX_T1_MOE_GGUF_MM16_INST(mxfp4, T1GgufMXFP4)
RX_T1_MOE_GGUF_MM16_INST(nvfp4, T1GgufNVFP4)
RX_T1_MOE_GGUF_MM16_INST(q1_0, T1GgufQ1_0)
RX_T1_MOE_GGUF_MM16_INST(q2_0, T1GgufQ2_0)
RX_T1_MOE_GGUF_MM16_INST(ptq1_0, T1GgufPTQ1_0)
RX_T1_MOE_GGUF_MM16_INST(tq1_0,  T1GgufTQ1_0)
RX_T1_MOE_GGUF_MM16_INST(tq2_0,  T1GgufTQ2_0)
