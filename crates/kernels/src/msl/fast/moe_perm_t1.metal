// Tier T1 permuted bucketed MoE GGUF prefill kernels (`ExecMode::Fast`, Lock 3b):
//   - `t1_moe_perm_gather_<dt>`: gathers `H [T, D]` once into bucket-contiguous `half`
//     `X_PERM [R, D]` and writes `INV_PERM[order[p]] = p` into a separate T1 scratch buffer
//     (leaving `moe_bucket` / `moe_bucket_sram` layout untouched for T2 `gather_matmul_dw`).
//   - `t1_moe_gguf_mm16_act_perm_<fmt>`: `BM=16, BN=32, BK=32, NSG=4` (`6,400 B` static SRAM =
//     4 TGs/core), contiguous `half4` reads from `X_PERM` -> contiguous `half4` stores to `A_PERM`.
//   - `t1_moe_gguf_mm16_perm_<fmt>_<dt>`: `BM=16, BN=64, BK=32, NSG=4` (`6,400 B` static SRAM =
//     4 TGs/core), contiguous `half4` reads from `A_PERM` (`len < 4` register-dot + `4..=16` MMA)
//     -> contiguous `vec<T, 4>` stores to `Y_PERM`.
//   - `t1_moe_combine_perm_<dt>` & `t1_moe_combine_perm_sigmoid_<lt>_<dt>`: coalesced `inv_perm`
//     weighted combine fusing Gemma 4 `w_route * down_exps_scale` or v3 sigmoid weights + optional
//     `+ sh` / `+ res`, preserving canonical OOB qNaN (`e >= P.e`).
// Depends on `moe_mm_t1.metal` (`T1MoeGatherParams`, `t1_gg_exp_rows`) and `gguf_deq_tile_t1.metal`.

struct T1MoePermGatherParams { uint r, top_k, d, max_items, vec4_ok, _p0, _p1, _p2; };
struct T1MoeCombinePermParams { uint t, top_k, d, e, has_down_scale, has_sh, has_res, vec4_ok; };
struct T1MoeCombinePermSigParams {
    uint t, top_k, d, e, l_stride, norm_topk_prob, has_scale;
    float scale;
    uint has_sh, has_res, vec4_ok, _pad;
};

static inline bool t1_moe_load_item_perm(
    device const uint* sc, uint it, thread uint& e_out, thread uint& start_out, thread uint& len_out
) {
    if (it >= sc[0]) return false;
    device const uint* items = sc + 1;
    e_out = items[3u * it];
    start_out = items[3u * it + 1u];
    len_out = items[3u * it + 2u];
    return len_out > 0u;
}

template <typename OutT, uint BN>
static inline void t1_moe_fill_nan_perm(
    device OutT* Y, uint start, uint len, uint n0, uint n_total, uint tid, uint nt
) {
    const OutT qnan = t1_store_exact<OutT>(as_type<float>(0x7fc00000u));
    for (uint r = 0u; r < len; ++r) {
        const ulong base = ulong(start + r) * ulong(n_total);
        for (uint c = tid; c < BN; c += nt) {
            if (n0 + c < n_total) Y[base + ulong(n0 + c)] = qnan;
        }
    }
}

template <typename T>
[[kernel]] void t1_moe_perm_gather(
    device const T*                 H        [[buffer(0)]],
    device const uint*              sc       [[buffer(1)]],
    device half*                    X_PERM   [[buffer(2)]],
    device uint*                    INV_PERM [[buffer(3)]],
    constant T1MoePermGatherParams& P        [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tg >= P.r) return;
    const uint rid = (sc + 1u + 3u * P.max_items)[tg];
    if (tid == 0u) INV_PERM[rid] = tg;
    device const T* src = H + ulong(rid / P.top_k) * ulong(P.d);
    device half* dst = X_PERM + ulong(tg) * ulong(P.d);
    if (P.vec4_ok != 0u) {
        const uint d4 = P.d >> 2u;
        device const vec<T, 4>* src4 = reinterpret_cast<device const vec<T, 4>*>(src);
        device half4* dst4 = reinterpret_cast<device half4*>(dst);
        for (uint i = tid; i < d4; i += 128u) dst4[i] = half4(float4(src4[i]));
    } else {
        for (uint i = tid; i < P.d; i += 128u) dst[i] = half(t1_to_f32(src[i]));
    }
}

template <typename F>
[[kernel]] void t1_moe_gguf_mm16_act_perm(
    device const half*          X_PERM [[buffer(0)]],
    device const uint*          G_QS   [[buffer(1)]],
    device const uint*          G_MT   [[buffer(2)]],
    device const uint*          U_QS   [[buffer(3)]],
    device const uint*          U_MT   [[buffer(4)]],
    device half*                A_PERM [[buffer(5)]],
    constant T1MoeGatherParams& P      [[buffer(6)]],
    device const uint*          sc     [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 32u, BK = 32u, NSG = 4u, NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u, CS_STRIDE = BN + 4u;

    uint e, start, len;
    if (!t1_moe_load_item_perm(sc, tg.y, e, start, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan_perm<half, BN>(A_PERM, start, len, n0, P.n, tid, NT);
        return;
    }

    const ulong e_col_base = ulong(e) * ulong(t1_gg_exp_rows(P, P.n));
    const bool is_geglu = (P.aux != 0u);
    const bool k_vec4 = ((P.k & 3u) == 0u);

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];      // 1,280 B
            alignas(16) half Bs[2u * BN][STRIDE]; // 5,120 B -> 6,400 B total static SRAM
        } ab;
        struct {
            alignas(16) float Cs_g[BM][CS_STRIDE]; // 2,304 B
            alignas(16) float Cs_u[BM][CS_STRIDE]; // 2,304 B -> 4,608 B <= 6,400 B
        } epi;
    } smem;

    const uint sg_n = sg_id * 8u;
    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint b_row = tid >> 1u, b_sh = tid & 1u;
    const bool is_up = (b_row >= BN);
    const uint col_local = n0 + (b_row & (BN - 1u));
    const bool col_ok = (col_local < P.n);
    const ulong col_w = e_col_base + ulong(col_local);
    device const uint* my_qs = is_up ? U_QS : G_QS;
    device const uint* my_mt = is_up ? U_MT : G_MT;

    typename T1DeqTile<F, BK>::State deq_st;
    for (uint k0 = 0u; k0 < P.k; k0 += BK) {
        if ((k0 + BK <= P.k) && k_vec4) {
            const uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            half4 hv = half4(0.0h);
            if (r < len) {
                hv = *reinterpret_cast<device const half4*>(
                    X_PERM + ulong(start + r) * ulong(P.k) + ulong(k0 + c4));
            }
            *reinterpret_cast<threadgroup half4*>(&smem.ab.As[r][c4]) = hv;
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 5u, c = idx & 31u, gk = k0 + c;
                smem.ab.As[r][c] = (r < len && gk < P.k)
                    ? X_PERM[ulong(start + r) * ulong(P.k) + ulong(gk)] : half(0.0h);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g[0], &smem.epi.Cs_g[0][sg_n], CS_STRIDE);
    simdgroup_store(acc_g[1], &smem.epi.Cs_g[8][sg_n], CS_STRIDE);
    simdgroup_store(acc_u[0], &smem.epi.Cs_u[0][sg_n], CS_STRIDE);
    simdgroup_store(acc_u[1], &smem.epi.Cs_u[8][sg_n], CS_STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((P.n & 3u) == 0u) {
        const uint r = tid >> 3u, c4 = (tid & 7u) << 2u, gn = n0 + c4;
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
            *reinterpret_cast<device half4*>(
                A_PERM + ulong(start + r) * ulong(P.n) + ulong(gn)) = half4(act * uv);
        }
    } else {
        for (uint idx = tid; idx < BM * BN; idx += NT) {
            const uint r = idx >> 5u, c = idx & 31u, gn = n0 + c;
            if (r < len && gn < P.n) {
                const float g = smem.epi.Cs_g[r][c], u = smem.epi.Cs_u[r][c];
                const float act = is_geglu
                    ? (0.5f * g * (1.0f + fast::tanh(clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f))))
                    : ((g < -80.0f) ? 0.0f : (g / (1.0f + fast::exp(-g))));
                A_PERM[ulong(start + r) * ulong(P.n) + ulong(gn)] = half(act * u);
            }
        }
    }
}

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_mm16_perm(
    device const half*          A_PERM [[buffer(0)]],
    device const uint*          QS     [[buffer(1)]],
    device const uint*          MT     [[buffer(2)]],
    device T*                   Y_PERM [[buffer(4)]],
    constant T1MoeGatherParams& P      [[buffer(5)]],
    device const uint*          sc     [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u, BN = 64u, BK = 32u, NSG = 4u, NT = NSG * 32u, TN = 2u;
    constexpr uint STRIDE = BK + 8u, CS_STRIDE = BN + 4u;

    uint e, start, len;
    if (!t1_moe_load_item_perm(sc, tg.y, e, start, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan_perm<T, BN>(Y_PERM, start, len, n0, P.n, tid, NT);
        return;
    }

    const ulong e_col_base = ulong(e) * ulong(t1_gg_exp_rows(P, P.n));
    const bool k_vec4 = ((P.k & 3u) == 0u);

    if (len < 4u) {
        constexpr uint W_PER_SEG = 16u / F::PER, COLS_PER_SG = BN / NSG;
        const uint n_segs = P.k >> 4, sg_c0 = n0 + sg_id * COLS_PER_SG;
        for (uint c_off = 0u; c_off < COLS_PER_SG; ++c_off) {
            const uint col_l = sg_c0 + c_off;
            if (col_l >= P.n) break;
            const ulong wrow = e_col_base + ulong(col_l);
            float acc_s[3] = {0.0f, 0.0f, 0.0f};
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta ms = F::seg(MT, wrow, k0, P.k);
                uint ws[W_PER_SEG];
                t1_load_seg_words_shared<F, W_PER_SEG>(QS, T1QL<F>::at(wrow, k0, P.k), ws);
                float wv[16];
                _Pragma("unroll") for (uint j = 0u; j < W_PER_SEG; ++j) {
                    const uint w = ws[j];
                    const typename F::Meta mw = F::word(ms, j);
                    _Pragma("unroll") for (uint q = 0u; q < F::PER; ++q) wv[j * F::PER + q] = F::deq(w, q, mw);
                }
                _Pragma("unroll") for (uint r = 0u; r < 3u; ++r) {
                    if (r < len) {
                        float s = acc_s[r];
                        const ulong row_off = ulong(start + r) * ulong(P.k) + ulong(k0);
                        if (k_vec4) {
                            device const half4* vp = reinterpret_cast<device const half4*>(A_PERM + row_off);
                            _Pragma("unroll") for (uint q = 0u; q < 4u; ++q) {
                                s += dot(float4(vp[q]), float4(wv[q * 4u], wv[q * 4u + 1u], wv[q * 4u + 2u], wv[q * 4u + 3u]));
                            }
                        } else {
                            device const half* ap = A_PERM + row_off;
                            _Pragma("unroll") for (uint i = 0u; i < 16u; ++i) s = fma(float(ap[i]), wv[i], s);
                        }
                        acc_s[r] = s;
                    }
                }
            }
            _Pragma("unroll") for (uint r = 0u; r < 3u; ++r) {
                if (r < len) {
                    const float tot = simd_sum(acc_s[r]);
                    if (lane == 0u) Y_PERM[ulong(start + r) * ulong(P.n) + ulong(col_l)] = t1_from_f32<T>(tot);
                }
            }
        }
        return;
    }

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE]; // 1,280 B
            alignas(16) half Bs[BN][STRIDE]; // 5,120 B -> 6,400 B total static SRAM
        } ab;
        alignas(16) float Cs[BM][CS_STRIDE]; // 4,352 B <= 6,400 B
    } smem;

    const uint sg_n = sg_id * 16u;
    simdgroup_float8x8 acc[2][TN];
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
    for (uint k0 = 0u; k0 < P.k; k0 += BK) {
        if ((k0 + BK <= P.k) && k_vec4) {
            const uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            half4 hv = half4(0.0h);
            if (r < len) {
                hv = *reinterpret_cast<device const half4*>(
                    A_PERM + ulong(start + r) * ulong(P.k) + ulong(k0 + c4));
            }
            *reinterpret_cast<threadgroup half4*>(&smem.ab.As[r][c4]) = hv;
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 5u, c = idx & 31u, gk = k0 + c;
                smem.ab.As[r][c] = (r < len && gk < P.k)
                    ? A_PERM[ulong(start + r) * ulong(P.k) + ulong(gk)] : half(0.0h);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
            simdgroup_store(acc[i][j], &smem.Cs[i * 8u][sg_n + j * 8u], CS_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((P.n & 3u) == 0u) {
        constexpr uint BN4 = BN >> 2u;
        _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
            const uint r = vidx >> 4u, c4 = (vidx & 15u) << 2u, gn = n0 + c4;
            if (r < len && gn < P.n) {
                const float4 fv = *reinterpret_cast<threadgroup const float4*>(&smem.Cs[r][c4]);
                *reinterpret_cast<device vec<T, 4>*>(
                    Y_PERM + ulong(start + r) * ulong(P.n) + ulong(gn)) = vec<T, 4>(fv);
            }
        }
    } else {
        for (uint idx = tid; idx < BM * BN; idx += NT) {
            const uint r = idx >> 6u, c = idx & 63u, gn = n0 + c;
            if (r < len && gn < P.n) Y_PERM[ulong(start + r) * ulong(P.n) + ulong(gn)] = t1_from_f32<T>(smem.Cs[r][c]);
        }
    }
}

template <typename T>
static inline vec<T, 4> t1_perm_store_vec4_exact(float4 v) {
    return vec<T, 4>(t1_store_exact<T>(v.x), t1_store_exact<T>(v.y), t1_store_exact<T>(v.z), t1_store_exact<T>(v.w));
}

template <typename T>
static inline void t1_perm_write_out_vec4(
    device T* OUT, device const T* SH, device const T* RES,
    ulong off, float4 acc, bool bad, uint has_sh, uint has_res
) {
    vec<T, 4> ov = bad ? vec<T, 4>(t1_store_exact<T>(as_type<float>(0x7fc00000u))) : t1_perm_store_vec4_exact<T>(acc);
    if (!bad) {
        if (has_sh != 0u) {
            const vec<T, 4> s = *reinterpret_cast<device const vec<T, 4>*>(SH + off);
            ov = t1_perm_store_vec4_exact<T>(float4(t1_to_f32(ov.x) + t1_to_f32(s.x), t1_to_f32(ov.y) + t1_to_f32(s.y),
                                                    t1_to_f32(ov.z) + t1_to_f32(s.z), t1_to_f32(ov.w) + t1_to_f32(s.w)));
        }
        if (has_res != 0u) {
            const vec<T, 4> r = *reinterpret_cast<device const vec<T, 4>*>(RES + off);
            ov = t1_perm_store_vec4_exact<T>(float4(t1_to_f32(ov.x) + t1_to_f32(r.x), t1_to_f32(ov.y) + t1_to_f32(r.y),
                                                    t1_to_f32(ov.z) + t1_to_f32(r.z), t1_to_f32(ov.w) + t1_to_f32(r.w)));
        }
    }
    *reinterpret_cast<device vec<T, 4>*>(OUT + off) = ov;
}

template <typename T>
static inline void t1_perm_write_out_scalar(
    device T* OUT, device const T* SH, device const T* RES,
    ulong off, float acc, bool bad, uint has_sh, uint has_res
) {
    T v = bad ? t1_store_exact<T>(as_type<float>(0x7fc00000u)) : t1_store_exact<T>(acc);
    if (!bad) {
        if (has_sh != 0u) v = t1_store_exact<T>(t1_to_f32(v) + t1_to_f32(SH[off]));
        if (has_res != 0u) v = t1_store_exact<T>(t1_to_f32(v) + t1_to_f32(RES[off]));
    }
    OUT[off] = v;
}

template <typename T>
[[kernel]] void t1_moe_combine_perm(
    device const T*                  Y_PERM     [[buffer(0)]],
    device const uint*               INV_PERM   [[buffer(1)]],
    device const T*                  W          [[buffer(2)]],
    device const uint*               IDX        [[buffer(3)]],
    device const float*              DOWN_SCALE [[buffer(4)]],
    device const T*                  SH         [[buffer(5)]],
    device const T*                  RES        [[buffer(6)]],
    device T*                        OUT        [[buffer(7)]],
    constant T1MoeCombinePermParams& P          [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg.y;
    if (row >= P.t) return;
    const ulong k_base = ulong(row) * ulong(P.top_k), out_base = ulong(row) * ulong(P.d);

    if (P.vec4_ok != 0u) {
        const uint c4 = (tg.x * 128u + tid) << 2u;
        if (c4 >= P.d) return;
        float4 acc = float4(0.0f);
        bool bad_e = false;
        for (uint j = 0u; j < P.top_k; ++j) {
            const uint ex = IDX[k_base + ulong(j)];
            if (ex >= P.e) { bad_e = true; break; }
            float wj = t1_to_f32(W[k_base + ulong(j)]);
            if (P.has_down_scale != 0u) wj *= DOWN_SCALE[ex];
            const uint p = INV_PERM[k_base + ulong(j)];
            const float4 y4 = float4(*reinterpret_cast<device const vec<T, 4>*>(
                Y_PERM + ulong(p) * ulong(P.d) + ulong(c4)));
            acc = fma(float4(wj), y4, acc);
        }
        t1_perm_write_out_vec4<T>(OUT, SH, RES, out_base + ulong(c4), acc, bad_e, P.has_sh, P.has_res);
    } else {
        const uint d_idx = tg.x * 128u + tid;
        if (d_idx >= P.d) return;
        float acc = 0.0f;
        bool bad_e = false;
        for (uint j = 0u; j < P.top_k; ++j) {
            const uint ex = IDX[k_base + ulong(j)];
            if (ex >= P.e) { bad_e = true; break; }
            float wj = t1_to_f32(W[k_base + ulong(j)]);
            if (P.has_down_scale != 0u) wj *= DOWN_SCALE[ex];
            const uint p = INV_PERM[k_base + ulong(j)];
            acc = fma(wj, t1_to_f32(Y_PERM[ulong(p) * ulong(P.d) + ulong(d_idx)]), acc);
        }
        t1_perm_write_out_scalar<T>(OUT, SH, RES, out_base + ulong(d_idx), acc, bad_e, P.has_sh, P.has_res);
    }
}

template <typename LT, typename T>
[[kernel]] void t1_moe_combine_perm_sigmoid(
    device const T*                     Y_PERM   [[buffer(0)]],
    device const uint*                  INV_PERM [[buffer(1)]],
    device const LT*                    LOGITS   [[buffer(2)]],
    device const uint*                  IDX      [[buffer(3)]],
    device const T*                     SH       [[buffer(4)]],
    device const T*                     RES      [[buffer(5)]],
    device T*                           OUT      [[buffer(6)]],
    constant T1MoeCombinePermSigParams& P        [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.y;
    if (row >= P.t) return;

    const ulong k_base = ulong(row) * ulong(P.top_k), l_base = ulong(row) * ulong(P.l_stride);
    float s_lane = 0.0f;
    uint p_lane = 0u;
    bool bad_w = false;
    if (lane < P.top_k) {
        const uint ex = IDX[k_base + ulong(lane)];
        p_lane = INV_PERM[k_base + ulong(lane)];
        if (ex >= P.e) {
            bad_w = true;
        } else {
            const float l = t1_to_f32(LOGITS[l_base + ulong(ex)]);
            if ((as_type<uint>(l) & 0x7fffffffu) > 0x7f800000u) bad_w = true;
            else s_lane = 1.0f / (1.0f + precise::exp(-l));
        }
    }

    const ulong out_base = ulong(row) * ulong(P.d);
    if (simd_any(bad_w)) {
        if (P.vec4_ok != 0u) {
            const uint c4 = (tg.x * 128u + tid) << 2u;
            if (c4 < P.d) t1_perm_write_out_vec4<T>(OUT, SH, RES, out_base + ulong(c4), float4(0.0f), true, 0u, 0u);
        } else {
            const uint d_idx = tg.x * 128u + tid;
            if (d_idx < P.d) t1_perm_write_out_scalar<T>(OUT, SH, RES, out_base + ulong(d_idx), 0.0f, true, 0u, 0u);
        }
        return;
    }

    float tree_sum = (lane < P.top_k) ? (0.0f + s_lane) : 0.0f;
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(16));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(8));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(4));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(2));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(1));

    float w_lane = s_lane;
    if (lane < P.top_k) {
        if (P.norm_topk_prob != 0u) w_lane = w_lane / (tree_sum + 1e-20f);
        if (P.has_scale != 0u) w_lane = w_lane * P.scale;
        w_lane = t1_to_f32(t1_store_exact<T>(w_lane));
    }

    if (P.vec4_ok != 0u) {
        const uint c4 = (tg.x * 128u + tid) << 2u;
        const bool active = (c4 < P.d);
        float4 acc = float4(0.0f);
        for (uint j = 0u; j < P.top_k; ++j) {
            const float wj = simd_shuffle(w_lane, ushort(j));
            const uint pj = simd_shuffle(p_lane, ushort(j));
            if (active) {
                const float4 y4 = float4(*reinterpret_cast<device const vec<T, 4>*>(
                    Y_PERM + ulong(pj) * ulong(P.d) + ulong(c4)));
                acc = fma(float4(wj), y4, acc);
            }
        }
        if (active) t1_perm_write_out_vec4<T>(OUT, SH, RES, out_base + ulong(c4), acc, false, P.has_sh, P.has_res);
    } else {
        const uint d_idx = tg.x * 128u + tid;
        const bool active = (d_idx < P.d);
        float acc = 0.0f;
        for (uint j = 0u; j < P.top_k; ++j) {
            const float wj = simd_shuffle(w_lane, ushort(j));
            const uint pj = simd_shuffle(p_lane, ushort(j));
            if (active) acc = fma(wj, t1_to_f32(Y_PERM[ulong(pj) * ulong(P.d) + ulong(d_idx)]), acc);
        }
        if (active) t1_perm_write_out_scalar<T>(OUT, SH, RES, out_base + ulong(d_idx), acc, false, P.has_sh, P.has_res);
    }
}

#define RX_T1_MOE_PERM_AUX_DT(T, DTAG)                                                             \
    template [[host_name("t1_moe_perm_gather_" #DTAG)]]                                            \
    [[kernel]] void t1_moe_perm_gather<T>(                                                         \
        device const T*, device const uint*, device half*, device uint*,                           \
        constant T1MoePermGatherParams&, uint, uint);                                              \
    template [[host_name("t1_moe_combine_perm_" #DTAG)]]                                           \
    [[kernel]] void t1_moe_combine_perm<T>(                                                        \
        device const T*, device const uint*, device const T*, device const uint*,                  \
        device const float*, device const T*, device const T*, device T*,                          \
        constant T1MoeCombinePermParams&, uint3, uint);

RX_T1_MOE_PERM_AUX_DT(float, f32)
RX_T1_MOE_PERM_AUX_DT(half, f16)
RX_T1_MOE_PERM_AUX_DT(bfloat, bf16)

#define RX_T1_MOE_COMBINE_PERM_SIG(LTAG, LTYPE, DTAG, DTYPE)                                       \
    template [[host_name("t1_moe_combine_perm_sigmoid_" #LTAG "_" #DTAG)]]                         \
    [[kernel]] void t1_moe_combine_perm_sigmoid<LTYPE, DTYPE>(                                     \
        device const DTYPE*, device const uint*, device const LTYPE*, device const uint*,          \
        device const DTYPE*, device const DTYPE*, device DTYPE*,                                   \
        constant T1MoeCombinePermSigParams&, uint3, uint, uint);

RX_T1_MOE_COMBINE_PERM_SIG(f32, float, f32, float)
RX_T1_MOE_COMBINE_PERM_SIG(f16, half, f16, half)
RX_T1_MOE_COMBINE_PERM_SIG(bf16, bfloat, bf16, bfloat)
RX_T1_MOE_COMBINE_PERM_SIG(f32, float, f16, half)
RX_T1_MOE_COMBINE_PERM_SIG(f32, float, bf16, bfloat)

#define RX_T1_MOE_GGUF_MM16_PERM_DT(NAME, F, T, DTAG)                                              \
    template [[host_name("t1_moe_gguf_mm16_perm_" #NAME "_" #DTAG)]]                               \
    [[kernel]] void t1_moe_gguf_mm16_perm<T, F>(                                                   \
        device const half*, device const uint*, device const uint*, device T*,                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);

#define RX_T1_MOE_GGUF_MM16_PERM_INST(NAME, F)                                                     \
    template [[host_name("t1_moe_gguf_mm16_act_perm_" #NAME)]]                                     \
    [[kernel]] void t1_moe_gguf_mm16_act_perm<F>(                                                  \
        device const half*, device const uint*, device const uint*,                                \
        device const uint*, device const uint*, device half*,                                      \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);                       \
    RX_T1_MOE_GGUF_MM16_PERM_DT(NAME, F, float, f32)                                               \
    RX_T1_MOE_GGUF_MM16_PERM_DT(NAME, F, half, f16)                                                \
    RX_T1_MOE_GGUF_MM16_PERM_DT(NAME, F, bfloat, bf16)

RX_T1_MOE_GGUF_MM16_PERM_INST(q8_0,    T1GgufQ8_0)
RX_T1_MOE_GGUF_MM16_PERM_INST(q4_k,    T1GgufQ4K)
RX_T1_MOE_GGUF_MM16_PERM_INST(q6_k,    T1GgufQ6K)
RX_T1_MOE_GGUF_MM16_PERM_INST(q4_0,    T1GgufQ4_0)
RX_T1_MOE_GGUF_MM16_PERM_INST(q4_1,    T1GgufQ4_1)
RX_T1_MOE_GGUF_MM16_PERM_INST(q5_0,    T1GgufQ5L<false>)
RX_T1_MOE_GGUF_MM16_PERM_INST(q5_1,    T1GgufQ5L<true>)
RX_T1_MOE_GGUF_MM16_PERM_INST(q2_k,    T1GgufQ2K)
RX_T1_MOE_GGUF_MM16_PERM_INST(q3_k,    T1GgufQ3K)
RX_T1_MOE_GGUF_MM16_PERM_INST(q5_k,    T1GgufQ5K)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq4_nl,  T1GgufIQ4NL)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq4_xs,  T1GgufIQ4XS)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq2_s,   T1GgufIQ2S)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq1_s,   T1GgufIQ1S)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq1_m,   T1GgufIQ1M)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_GGUF_MM16_PERM_INST(iq3_s,   T1GgufIQ3S)
RX_T1_MOE_GGUF_MM16_PERM_INST(mxfp4,   T1GgufMXFP4)
RX_T1_MOE_GGUF_MM16_PERM_INST(nvfp4,   T1GgufNVFP4)
RX_T1_MOE_GGUF_MM16_PERM_INST(q1_0,    T1GgufQ1_0)
RX_T1_MOE_GGUF_MM16_PERM_INST(q2_0,    T1GgufQ2_0)
RX_T1_MOE_GGUF_MM16_PERM_INST(ptq1_0,  T1GgufPTQ1_0)
RX_T1_MOE_GGUF_MM16_PERM_INST(tq1_0,   T1GgufTQ1_0)
RX_T1_MOE_GGUF_MM16_PERM_INST(tq2_0,   T1GgufTQ2_0)
