// Tier T1 batched MoE simdgroup_matrix GEMM (`ExecMode::Fast`).
// Consumes the existing deterministic `moe_bucket` tile list (`sc`) with zero extra sorting:
//   - `t1_moe_gguf_mm{32,64}_<fmt>_<dt>`: fused GGUF expert dequant -> padded half SRAM -> simdgroup_half8x8
//   - `t1_moe_dense_mm{32,64}_<tag>`: dense expert weights -> padded half SRAM -> simdgroup_half8x8
// Geometry: flat bank-conflict-free `STRIDE = BK + 8u` unioned with `Cs_sg[NSG][256] + row_id[BM]` (+ `row_base[BM]`
// outside the union): `mm64` (`BM=64, BN=64, BK=64, NSG=8` GGUF `18,944 B` / `BM=64, BN=64, BK=32, NSG=8`
// dense `10,752 B`, 256 threads) and `mm32` (`BM=32, BN=64, BK=32, NSG=4`, `7,936 B`, 128 threads).

struct T1MoeGatherParams {
    long x_ts, x_js, x_cs, x_off;
    long w_es, w_ns, w_ks, w_off;
    uint t, kk, n, k;
    uint e, idx_off, max_items, aux;
};

// Stored rows between consecutive experts of a GGUF weight: `w_es` (set by the host from the weight's strides) when
// it is a view that skips rows (the gate or up half of a fused gate_up stack), else the expert's own `own_rows`.
static inline uint t1_gg_exp_rows(constant T1MoeGatherParams& P, uint own_rows) {
    return P.w_es != 0 ? uint(P.w_es) : own_rows;
}

static inline bool t1_moe_load_item(
    device const uint* sc,
    constant T1MoeGatherParams& P,
    uint it,
    thread uint& e_out,
    thread device const uint*& rows_out,
    thread uint& len_out
) {
    if (it >= sc[0]) return false;
    device const uint* items = sc + 1;
    e_out = items[3u * it];
    const uint start = items[3u * it + 1u];
    len_out = items[3u * it + 2u];
    rows_out = items + 3u * P.max_items + start;
    return len_out > 0u;
}

template <typename OutT, uint BN>
static inline void t1_moe_fill_nan(
    device OutT* Y,
    device const uint* rows,
    uint len,
    uint n0,
    uint n_total,
    uint tid,
    uint nt
) {
    const float qnan = as_type<float>(0x7fc00000u);
    for (uint r = 0; r < len; ++r) {
        const ulong base = ulong(rows[r]) * n_total;
        for (uint c = tid; c < BN; c += nt) {
            if (n0 + c < n_total) Y[base + n0 + c] = t1_from_f32<OutT>(qnan);
        }
    }
}

// Tier T1 `ClampedReLU2(c)` epilogue (`P.aux == 2u`, `c = as_type<float>(uint(P.w_ns))`):
// NaN-safe (`isnan -> canonical qNaN`), `+inf -> c^2`, `-inf/-0/<=0 -> +0.0`.
// Uses the `x < 0.625f` minimax polynomial to avoid `fast::tanh` cancellation near zero (`<= 8 ULP`).
static inline float t1_moe_clamped_relu2(float s, float c) {
    if ((as_type<uint>(s) & 0x7fffffffu) > 0x7f800000u) return as_type<float>(0x7fc00000u);
    if (s <= 0.0f) return 0.0f;
    const float x = s / c;
    float th;
    if (x < 0.625f) {
        const float z = x * x;
        float p = fma(z, -5.7049887e-3f, 2.063909e-2f);
        p = fma(z, p, -5.3739716e-2f);
        p = fma(z, p, 1.3331442e-1f);
        p = fma(z, p, -3.333328e-1f);
        th = fma(x * z, p, x);
    } else {
        th = fast::tanh(clamp(x, -15.0f, 15.0f));
    }
    const float t = c * th;
    return t * t;
}

// Drain one `8 x STRIP_N` staged row-strip (`Cs_sg[sg_id]`) to `Y` using SRAM-cached `row_id[BM]`
// and coalesced `vec<OutT, 4>` writes whenever `n_total % 4 == 0` (scalar fallback otherwise).
template <typename OutT, uint STRIP_N>
static inline void t1_moe_store_tile(
    device OutT* Y,
    threadgroup const uint* row_id,
    uint tile_r,
    uint tile_n,
    uint len,
    uint n_total,
    threadgroup const float* cs,
    uint lane,
    bool is_crelu2 = false,
    float clamp_c = 0.0f
) {
    constexpr uint STRIP_N4 = STRIP_N >> 2;
    static_assert(STRIP_N == 32u && STRIP_N4 == 8u, "t1_moe_store_tile: expected 32 cols");
    if ((n_total & 3u) == 0u) {
        _Pragma("unroll") for (uint vidx = lane; vidx < 8u * STRIP_N4; vidx += 32u) {
            const uint lr = vidx >> 3;
            const uint lc = (vidx & 7u) << 2;
            const uint r = tile_r + lr;
            const uint gn = tile_n + lc;
            if (r < len && gn < n_total) {
                float4 fv = *reinterpret_cast<threadgroup const float4*>(cs + lr * STRIP_N + lc);
                if (is_crelu2) {
                    fv = float4(
                        t1_moe_clamped_relu2(fv.x, clamp_c),
                        t1_moe_clamped_relu2(fv.y, clamp_c),
                        t1_moe_clamped_relu2(fv.z, clamp_c),
                        t1_moe_clamped_relu2(fv.w, clamp_c));
                }
                *reinterpret_cast<device vec<OutT, 4>*>(Y + ulong(row_id[r]) * n_total + gn) = vec<OutT, 4>(fv);
            }
        }
    } else {
        for (uint idx = lane; idx < 8u * STRIP_N; idx += 32u) {
            const uint lr = idx >> 5;
            const uint lc = idx & 31u;
            const uint r = tile_r + lr;
            const uint gn = tile_n + lc;
            if (r < len && gn < n_total) {
                float v = cs[idx];
                if (is_crelu2) v = t1_moe_clamped_relu2(v, clamp_c);
                Y[ulong(row_id[r]) * n_total + gn] = t1_from_f32<OutT>(v);
            }
        }
    }
}

template <typename T, typename F, uint BM, uint BN, uint BK, uint NSG>
[[kernel]] void t1_moe_gguf_mm(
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
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint SG_N = (BN >= 64u) ? 2u : 1u;
    constexpr uint SG_M = NSG / SG_N;
    constexpr uint TM = (BM / SG_M) >> 3;
    constexpr uint TN = (BN / SG_N) >> 3;
    static_assert(SG_M * SG_N == NSG && TM == 2u && TN == 4u, "t1_moe_gguf_mm: expected 8 accs/SG");
    static_assert(SG_M * TM * 8u == BM && SG_N * TN * 8u == BN, "t1_moe_gguf_mm: tile mismatch");
    constexpr uint BK4 = BK >> 2;
    constexpr uint BK4_SHIFT = (BK == 64u) ? 4u : 3u;
    constexpr uint BK_SHIFT = (BK == 64u) ? 6u : 5u;
    static_assert(BM <= NT && (1u << BK4_SHIFT) == BK4 && (1u << BK_SHIFT) == BK, "t1_moe_gguf_mm: BK/NT mismatch");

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

    // Hybrid len < 4 coalesced K-streaming micro-path (e.g. M=4..8 MTP/SpecDec verify):
    // NSG SGs split the BN output cols (`BN / NSG`: 8 cols/SG for mm64, 16 cols/SG for mm32).
    if (len < 4u) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint COLS_PER_SG = BN / NSG;
        static_assert(COLS_PER_SG * NSG == BN, "t1_moe_gguf_mm: BN must divide by NSG");
        const uint n_segs = P.k >> 4;
        const bool contig = (P.x_cs == 1);
        long a_base[3];
        uint out_row[3];
        _Pragma("unroll") for (uint r = 0; r < 3u; ++r) {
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
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint w = ws[j];
                    const typename F::Meta mw = F::word(ms, j);
                    _Pragma("unroll") for (uint q = 0; q < F::PER; ++q) {
                        wv[j * F::PER + q] = F::deq(w, q, mw);
                    }
                }
                _Pragma("unroll") for (uint r = 0; r < 3u; ++r) {
                    if (r < len) {
                        float s = acc_s[r];
                        if (contig && ((a_base[r] & 3l) == 0l)) {
                            device const vec<T, 4>* vp = reinterpret_cast<device const vec<T, 4>*>(A + a_base[r] + k0);
                            _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
                                const float4 fv = float4(vp[q]);
                                const float4 w4 = float4(wv[q * 4u + 0u], wv[q * 4u + 1u], wv[q * 4u + 2u], wv[q * 4u + 3u]);
                                s += dot(fv, w4);
                            }
                        } else if (contig) {
                            device const T* ap = A + a_base[r] + k0;
                            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) s = fma(t1_to_f32(ap[i]), wv[i], s);
                        } else {
                            _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
                                s = fma(t1_to_f32(A[a_base[r] + long(k0 + i) * P.x_cs]), wv[i], s);
                            }
                        }
                        acc_s[r] = s;
                    }
                }
            }
            const bool is_crelu2 = (P.aux == 2u);
            const float clamp_c = is_crelu2 ? as_type<float>(uint(P.w_ns)) : 0.0f;
            _Pragma("unroll") for (uint r = 0; r < 3u; ++r) {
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
            alignas(16) half As[BM][STRIDE];
            alignas(16) half Bs[BN][STRIDE];
        } ab;
        struct {
            alignas(16) float Cs_sg[NSG][8u * TN * 8u];
            uint row_id[BM];
        } epi;
    } smem;
    threadgroup long row_base[BM];

    // Precompute A row base offsets once (avoids rid/kk div/mod inside the K-loop)
    if (tid < len) {
        const uint rid = rows[tid];
        row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // row_base ready

    const uint sg_m = ((SG_N == 2u) ? (sg_id >> 1) : sg_id) * (TM * 8u);
    const uint sg_n = ((SG_N == 2u) ? (sg_id & 1u) : 0u) * (TN * 8u);
    const bool a_contig = (P.x_cs == 1);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
    for (uint k0 = 0; k0 < P.k; k0 += BK) {
        const bool full_k = (k0 + BK <= P.k);
        if (full_k && a_contig) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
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
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (r < len && gk < P.k) {
                    v = half(t1_to_f32(A[row_base[r] + long(gk) * P.x_cs]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        T1DeqDispatch<F, BN, BK, NT, STRIDE>::run(QS, MT, n0, P.n, e_col_base, k0, P.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[TM];
            simdgroup_half8x8 mb[TN];
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8][ks], STRIDE, ulong2(0, 0), true);
            }
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_sg
    }

    if (tid < len) smem.epi.row_id[tid] = rows[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup); // epi.row_id ready

    const bool is_crelu2 = (P.aux == 2u);
    const float clamp_c = is_crelu2 ? as_type<float>(uint(P.w_ns)) : 0.0f;
    const uint tile_n = n0 + sg_n;
    if (tile_n < P.n) {
        _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
            const uint tile_r = sg_m + i * 8u;
            if (tile_r >= len) break;
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_store(acc[i][j], &smem.epi.Cs_sg[sg_id][j * 8u], TN * 8u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            t1_moe_store_tile<T, TN * 8u>(
                Y, smem.epi.row_id, tile_r, tile_n, len, P.n, &smem.epi.Cs_sg[sg_id][0], lane,
                is_crelu2, clamp_c);
            if (i + 1u < TM) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <typename InT, typename OutT, uint BM, uint BN, uint BK, uint NSG>
[[kernel]] void t1_moe_dense_mm(
    device const InT*           A  [[buffer(0)]],
    device const InT*           W  [[buffer(1)]],
    device OutT*                Y  [[buffer(4)]],
    constant T1MoeGatherParams& P  [[buffer(5)]],
    device const uint*          sc [[buffer(7)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;
    constexpr uint SG_N = (BN >= 64u) ? 2u : 1u;
    constexpr uint SG_M = NSG / SG_N;
    constexpr uint TM = (BM / SG_M) >> 3;
    constexpr uint TN = (BN / SG_N) >> 3;
    static_assert(SG_M * SG_N == NSG && TM == 2u && TN == 4u, "t1_moe_dense_mm: expected 8 accs/SG");
    static_assert(SG_M * TM * 8u == BM && SG_N * TN * 8u == BN, "t1_moe_dense_mm: tile mismatch");
    constexpr uint BK4 = BK >> 2;
    constexpr uint BK4_SHIFT = (BK == 64u) ? 4u : 3u;
    constexpr uint BK_SHIFT = (BK == 64u) ? 6u : 5u;
    static_assert(BM <= NT && (1u << BK4_SHIFT) == BK4 && (1u << BK_SHIFT) == BK, "t1_moe_dense_mm: BK/NT mismatch");

    uint e, len;
    device const uint* rows;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan<OutT, BN>(Y, rows, len, n0, P.n, tid, NT);
        return;
    }

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];
            alignas(16) half Bs[BN][STRIDE];
        } ab;
        struct {
            alignas(16) float Cs_sg[NSG][8u * TN * 8u];
            uint row_id[BM];
        } epi;
    } smem;
    threadgroup long row_base[BM];

    if (tid < len) {
        const uint rid = rows[tid];
        row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = ((SG_N == 2u) ? (sg_id >> 1) : sg_id) * (TM * 8u);
    const uint sg_n = ((SG_N == 2u) ? (sg_id & 1u) : 0u) * (TN * 8u);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const long w_ebase = P.w_off + long(e) * P.w_es;
    const bool a_contig = (P.x_cs == 1);
    const bool w_contig = (P.w_ks == 1);
    const bool w_vec4 = w_contig && ((w_ebase & 3l) == 0l) && ((P.w_ns & 3l) == 0l);
    const bool full_n = (n0 + BN <= P.n);

    for (uint k0 = 0; k0 < P.k; k0 += BK) {
        const bool full_k = (k0 + BK <= P.k);
        if (full_k && a_contig) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                half4 hv = half4(0.0h);
                if (r < len) {
                    const long rb = row_base[r];
                    if ((rb & 3l) == 0l) {
                        const vec<InT, 4> av = *(device const vec<InT, 4>*)(A + rb + long(k0 + c4));
                        hv = half4(float4(av));
                    } else {
                        device const InT* ap = A + rb + long(k0 + c4);
                        hv = half4(half(t1_to_f32(ap[0])), half(t1_to_f32(ap[1])),
                                   half(t1_to_f32(ap[2])), half(t1_to_f32(ap[3])));
                    }
                }
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (r < len && gk < P.k) {
                    v = half(t1_to_f32(A[row_base[r] + long(gk) * P.x_cs]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        if (full_k && full_n && w_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BN * BK4; vidx += NT) {
                const uint bn = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const vec<InT, 4> wv = *(device const vec<InT, 4>*)(W + w_ebase + long(n0 + bn) * P.w_ns + long(k0 + c4));
                *(threadgroup half4*)(&smem.ab.Bs[bn][c4]) = half4(float4(wv));
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BN * BK; idx += NT) {
                const uint bn = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gn = n0 + bn;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gn < P.n && gk < P.k) {
                    v = half(t1_to_f32(W[w_ebase + long(gn) * P.w_ns + long(gk) * P.w_ks]));
                }
                smem.ab.Bs[bn][c] = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[TM];
            simdgroup_half8x8 mb[TN];
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8][ks], STRIDE, ulong2(0, 0), true);
            }
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_sg
    }

    if (tid < len) smem.epi.row_id[tid] = rows[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup); // epi.row_id ready

    const uint tile_n = n0 + sg_n;
    if (tile_n < P.n) {
        _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
            const uint tile_r = sg_m + i * 8u;
            if (tile_r >= len) break;
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_store(acc[i][j], &smem.epi.Cs_sg[sg_id][j * 8u], TN * 8u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            t1_moe_store_tile<OutT, TN * 8u>(
                Y, smem.epi.row_id, tile_r, tile_n, len, P.n, &smem.epi.Cs_sg[sg_id][0], lane);
            if (i + 1u < TM) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

#define RX_T1_MOE_GGUF_DT(NAME, F, T, DTAG)                                                        \
    template [[host_name("t1_moe_gguf_mm64_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_moe_gguf_mm<T, F, 64, 64, 64, 8>(                                           \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);                 \
    template [[host_name("t1_moe_gguf_mm32_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_moe_gguf_mm<T, F, 32, 64, 32, 4>(                                           \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);

#define RX_T1_MOE_GGUF_INST(NAME, F)                                                               \
    RX_T1_MOE_GGUF_DT(NAME, F, float, f32)                                                         \
    RX_T1_MOE_GGUF_DT(NAME, F, half, f16)                                                          \
    RX_T1_MOE_GGUF_DT(NAME, F, bfloat, bf16)

RX_T1_MOE_GGUF_INST(q8_0,   T1GgufQ8_0)
RX_T1_MOE_GGUF_INST(q4_k,   T1GgufQ4K)
RX_T1_MOE_GGUF_INST(q6_k,   T1GgufQ6K)
RX_T1_MOE_GGUF_INST(q4_0,   T1GgufQ4_0)
RX_T1_MOE_GGUF_INST(q4_1,   T1GgufQ4_1)
RX_T1_MOE_GGUF_INST(q5_0,   T1GgufQ5L<false>)
RX_T1_MOE_GGUF_INST(q5_1,   T1GgufQ5L<true>)
RX_T1_MOE_GGUF_INST(q2_k,   T1GgufQ2K)
RX_T1_MOE_GGUF_INST(q3_k,   T1GgufQ3K)
RX_T1_MOE_GGUF_INST(q5_k,   T1GgufQ5K)
RX_T1_MOE_GGUF_INST(iq4_nl, T1GgufIQ4NL)
RX_T1_MOE_GGUF_INST(iq4_xs, T1GgufIQ4XS)
RX_T1_MOE_GGUF_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_GGUF_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_MOE_GGUF_INST(iq2_s,   T1GgufIQ2S)
RX_T1_MOE_GGUF_INST(iq1_s,   T1GgufIQ1S)
RX_T1_MOE_GGUF_INST(iq1_m,   T1GgufIQ1M)
RX_T1_MOE_GGUF_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_GGUF_INST(iq3_s,   T1GgufIQ3S)
RX_T1_MOE_GGUF_INST(mxfp4, T1GgufMXFP4)
RX_T1_MOE_GGUF_INST(nvfp4, T1GgufNVFP4)
RX_T1_MOE_GGUF_INST(q1_0, T1GgufQ1_0)
RX_T1_MOE_GGUF_INST(q2_0, T1GgufQ2_0)
RX_T1_MOE_GGUF_INST(ptq1_0, T1GgufPTQ1_0)
RX_T1_MOE_GGUF_INST(tq1_0,  T1GgufTQ1_0)
RX_T1_MOE_GGUF_INST(tq2_0,  T1GgufTQ2_0)

#define RX_T1_MOE_DENSE_INST(TAG, IN_T, OUT_T)                                                     \
    template [[host_name("t1_moe_dense_mm64_" #TAG)]]                                              \
    [[kernel]] void t1_moe_dense_mm<IN_T, OUT_T, 64, 64, 32, 8>(                                   \
        device const IN_T*, device const IN_T*, device OUT_T*,                                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);                 \
    template [[host_name("t1_moe_dense_mm32_" #TAG)]]                                              \
    [[kernel]] void t1_moe_dense_mm<IN_T, OUT_T, 32, 64, 32, 4>(                                   \
        device const IN_T*, device const IN_T*, device OUT_T*,                                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);

RX_T1_MOE_DENSE_INST(f32, float, float)
RX_T1_MOE_DENSE_INST(f16, half, half)
RX_T1_MOE_DENSE_INST(bf16, bfloat, bfloat)
RX_T1_MOE_DENSE_INST(f16_f32, half, float)
RX_T1_MOE_DENSE_INST(bf16_f32, bfloat, float)
