// Tier T1 coalesced K-parallel MoE GGUF QMV (`ExecMode::Fast`, decode `rows < 32`):
//   - `t1_moe_gguf_qmv_<fmt>_<dt>`: single gathered GGUF expert matvec (`down_proj`, optional expert bias when `aux==1`)
//   - `t1_moe_gguf_qmv_act_<fmt>_<dt>`: fused `gate + up + SwiGLU (aux==0) | GeGLU (aux==1) | biased swiglu_oai (aux==2)`
// 128 threads (4 SGs), NR = 2 output columns/SG = 8 columns/TG, 0 SRAM, 0 TG barriers.
// Grid: `(ceil(N / 8), rows, 1)`.

template <typename T>
inline float4 t1_moe_qmv_load4(device const T* X, long base, uint off, long cs, bool aligned4, bool contig) {
    if (aligned4) {
        return float4(*reinterpret_cast<device const vec<T, 4>*>(X + base + long(off)));
    }
    if (contig) {
        device const T* p = X + base + long(off);
        return float4(t1_to_f32(p[0]), t1_to_f32(p[1]), t1_to_f32(p[2]), t1_to_f32(p[3])); // lint: allow-scalar-cast
    }
    return float4(
        t1_to_f32(X[base + long(off) * cs]),
        t1_to_f32(X[base + long(off + 1u) * cs]),
        t1_to_f32(X[base + long(off + 2u) * cs]),
        t1_to_f32(X[base + long(off + 3u) * cs])
    );
}

template <typename F, uint W_PER_SEG>
static inline void t1_moe_load_seg_words(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
    T1QRead<F>::template seg_words<W_PER_SEG>(QS, qbase, out);
}

template <typename T>
static inline void t1_moe_qmv_load_x16(
    device const T* X, long base, uint k0, long cs, bool aligned4, bool contig, thread float4* xe
) {
    if (aligned4) {
        device const vec<T, 4>* xp = reinterpret_cast<device const vec<T, 4>*>(X + base + long(k0));
        t1_fp4_pack_x16(float4(xp[0]), float4(xp[1]), float4(xp[2]), float4(xp[3]), xe);
    } else {
        t1_fp4_pack_x16(
            t1_moe_qmv_load4(X, base, k0 + 0u,  cs, false, contig),
            t1_moe_qmv_load4(X, base, k0 + 4u,  cs, false, contig),
            t1_moe_qmv_load4(X, base, k0 + 8u,  cs, false, contig),
            t1_moe_qmv_load4(X, base, k0 + 12u, cs, false, contig),
            xe);
    }
}

template <typename T, typename F, bool FP4 = T1Fp4Qmv<F>::ENABLED>
struct T1MoeQmvLoop {
    static inline void run(
        device const T* X, device const uint* QS, device const uint* MT,
        ulong wrow0, ulong wrow1, bool has1, uint n_segs, uint K,
        long x_row, long x_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc)[2]
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            const typename F::Meta ms0 = F::seg(MT, wrow0, k0, K);
            const typename F::Meta ms1 = F::seg(MT, wrow1, k0, K);
            const ulong qbase0 = T1QL<F>::at(wrow0, seg * 16u, K);
            const ulong qbase1 = T1QL<F>::at(wrow1, seg * 16u, K);
            uint ws0[W_PER_SEG], ws1[W_PER_SEG];
            t1_moe_load_seg_words<F, W_PER_SEG>(QS, qbase0, ws0);
            if (has1) t1_moe_load_seg_words<F, W_PER_SEG>(QS, qbase1, ws1);
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint w0 = ws0[j];
                const uint w1 = has1 ? ws1[j] : 0u;
                const typename F::Meta mw0 = F::word(ms0, j);
                const typename F::Meta mw1 = F::word(ms1, j);
                _Pragma("unroll") for (uint ex = 0; ex < F::PER; ex += 4u) {
                    const float4 xv = t1_moe_qmv_load4(X, x_row, k0 + j * F::PER + ex, x_cs, aligned4, contig);
                    const float4 dw0 = float4(
                        F::deq(w0, ex, mw0), F::deq(w0, ex + 1u, mw0),
                        F::deq(w0, ex + 2u, mw0), F::deq(w0, ex + 3u, mw0));
                    acc[0] += dot(xv, dw0);
                    if (has1) {
                        const float4 dw1 = float4(
                            F::deq(w1, ex, mw1), F::deq(w1, ex + 1u, mw1),
                            F::deq(w1, ex + 2u, mw1), F::deq(w1, ex + 3u, mw1));
                        acc[1] += dot(xv, dw1);
                    }
                }
            }
        }
    }
};

template <typename T, typename F>
struct T1MoeQmvLoop<T, F, true> {
    static inline void run(
        device const T* X, device const uint* QS, device const uint* MT,
        ulong wrow0, ulong wrow1, bool has1, uint n_segs, uint K,
        long x_row, long x_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc)[2]
    ) {
        const typename T1Fp4Qmv<F>::RowState rs0 = T1Fp4Qmv<F>::init_row(MT, wrow0, K);
        const typename T1Fp4Qmv<F>::RowState rs1 = has1 ? T1Fp4Qmv<F>::init_row(MT, wrow1, K) : rs0;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            float4 xe[4];
            t1_moe_qmv_load_x16(X, x_row, seg << 4, x_cs, aligned4, contig, xe);
            acc[0] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, wrow0, seg, K, rs0), xe);
            if (has1) {
                acc[1] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, wrow1, seg, K, rs1), xe);
            }
        }
    }
};

template <typename T>
struct T1MoeQmvLoop<T, T1GgufQ5K, false> {
    static inline void run(
        device const T* X, device const uint* QS, device const uint* MT,
        ulong wrow0, ulong wrow1, bool has1, uint n_segs, uint K,
        long x_row, long x_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc)[2]
    ) {
        (void)MT;
        const ulong nsb = ulong(K >> 8);
        const ulong row_stride = nsb * 44ul;
        device const uint* r0 = QS + wrow0 * row_stride;
        device const uint* r1 = QS + wrow1 * row_stride;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            const ulong sb_off = ulong(seg >> 4) * 44ul;
            const uint sb_j = (seg & 15u) >> 1;
            const uint sh_nib = (sb_j & 1u) << 2;
            const ulong l0 = ulong((seg & 1u) << 2);
            const ulong qh_off = 4ul + l0;
            const ulong qs_off = 12ul + ulong((sb_j >> 1) << 3) + l0;
            device const uint* b0 = r0 + sb_off;
            device const uint* b1 = r1 + sb_off;
            const float2 dm0 = t1_q5k_dm_8lane(b0, sb_j);
            const float2 dm1 = has1 ? t1_q5k_dm_8lane(b1, sb_j) : float2(0.0f);
            const packed_uint4 qs0 = *reinterpret_cast<device const packed_uint4*>(b0 + qs_off);
            const packed_uint4 qh0 = *reinterpret_cast<device const packed_uint4*>(b0 + qh_off);
            const packed_uint4 qs1 = has1 ? *reinterpret_cast<device const packed_uint4*>(b1 + qs_off) : packed_uint4(0u);
            const packed_uint4 qh1 = has1 ? *reinterpret_cast<device const packed_uint4*>(b1 + qh_off) : packed_uint4(0u);
            _Pragma("unroll") for (uint w = 0u; w < 4u; ++w) {
                const float4 xv = t1_moe_qmv_load4(X, x_row, k0 + (w << 2), x_cs, aligned4, contig);
                const uint q0 = ((qs0[w] >> sh_nib) & 0x0f0f0f0fu) | (((qh0[w] >> sb_j) & 0x01010101u) << 4u);
                acc[0] += dot(xv, fma(float4(as_type<uchar4>(q0)), dm0.x, dm0.y));
                if (has1) {
                    const uint q1 = ((qs1[w] >> sh_nib) & 0x0f0f0f0fu) | (((qh1[w] >> sb_j) & 0x01010101u) << 4u);
                    acc[1] += dot(xv, fma(float4(as_type<uchar4>(q1)), dm1.x, dm1.y));
                }
            }
        }
    }
};

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_qmv(
    device const T*               X    [[buffer(0)]],
    device const uint*            QS   [[buffer(1)]],
    device const uint*            MT   [[buffer(2)]],
    device const T*               BIAS [[buffer(3)]],
    device T*                     Y    [[buffer(4)]],
    constant T1MoeGatherParams&   P    [[buffer(5)]],
    device const uint*            IDX  [[buffer(6)]],
    uint3                         tg   [[threadgroup_position_in_grid]],
    uint                          sg_id [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint row = tg.y;
    const uint rows = P.t * P.kk;
    if (n_base >= P.n || row >= rows) return;

    const uint e = IDX[P.idx_off + row];
    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u); // lint:allow
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);

    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;

    const bool has1 = (n_base + 1u) < P.n;
    const ulong wrow0 = e_col_base + n_base;
    const ulong wrow1 = has1 ? (e_col_base + n_base + 1u) : wrow0;
    const bool aligned4 = contig && ((x_row & 3l) == 0l);
    T1MoeQmvLoop<T, F>::run(X, QS, MT, wrow0, wrow1, has1, n_segs, P.k, x_row, P.x_cs, aligned4, contig, lane, acc);

    const bool has_bias = (P.aux == 1u);
    const bool is_crelu2 = (P.aux == 2u);
    const float clamp_c = is_crelu2 ? as_type<float>(uint(P.w_ns)) : 0.0f;
    const ulong b_base = has_bias ? (ulong(e) * P.n) : 0ul;
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        float sum = simd_sum(acc[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < P.n) {
            if (has_bias) sum += t1_to_f32(BIAS[b_base + col]);
            else if (is_crelu2) sum = t1_moe_clamped_relu2(sum, clamp_c);
            Y[ulong(row) * P.n + col] = t1_from_f32<T>(sum);
        }
    }
}

template <typename T, typename F, bool FP4 = T1Fp4Qmv<F>::ENABLED>
struct T1MoeQmvActLoop {
    static inline void run(
        device const T* X,
        device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has1, uint n_segs, uint K,
        long x_row, long x_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc_g)[2], thread float (&acc_u)[2]
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            const typename F::Meta mg0 = F::seg(G_MT, wrow0, k0, K);
            const typename F::Meta mu0 = F::seg(U_MT, wrow0, k0, K);
            const typename F::Meta mg1 = F::seg(G_MT, wrow1, k0, K);
            const typename F::Meta mu1 = F::seg(U_MT, wrow1, k0, K);
            const ulong qbase0 = T1QL<F>::at(wrow0, seg * 16u, K);
            const ulong qbase1 = T1QL<F>::at(wrow1, seg * 16u, K);
            uint wgs0[W_PER_SEG], wus0[W_PER_SEG], wgs1[W_PER_SEG], wus1[W_PER_SEG];
            t1_moe_load_seg_words<F, W_PER_SEG>(G_QS, qbase0, wgs0);
            t1_moe_load_seg_words<F, W_PER_SEG>(U_QS, qbase0, wus0);
            if (has1) {
                t1_moe_load_seg_words<F, W_PER_SEG>(G_QS, qbase1, wgs1);
                t1_moe_load_seg_words<F, W_PER_SEG>(U_QS, qbase1, wus1);
            }
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint wg0 = wgs0[j], wu0 = wus0[j];
                const uint wg1 = has1 ? wgs1[j] : 0u, wu1 = has1 ? wus1[j] : 0u;
                const typename F::Meta mwg0 = F::word(mg0, j), mwu0 = F::word(mu0, j);
                const typename F::Meta mwg1 = F::word(mg1, j), mwu1 = F::word(mu1, j);
                _Pragma("unroll") for (uint ex = 0; ex < F::PER; ex += 4u) {
                    const float4 xv = t1_moe_qmv_load4(X, x_row, k0 + j * F::PER + ex, x_cs, aligned4, contig);
                    const float4 dg0 = float4(
                        F::deq(wg0, ex, mwg0), F::deq(wg0, ex + 1u, mwg0),
                        F::deq(wg0, ex + 2u, mwg0), F::deq(wg0, ex + 3u, mwg0));
                    const float4 du0 = float4(
                        F::deq(wu0, ex, mwu0), F::deq(wu0, ex + 1u, mwu0),
                        F::deq(wu0, ex + 2u, mwu0), F::deq(wu0, ex + 3u, mwu0));
                    acc_g[0] += dot(xv, dg0);
                    acc_u[0] += dot(xv, du0);
                    if (has1) {
                        const float4 dg1 = float4(
                            F::deq(wg1, ex, mwg1), F::deq(wg1, ex + 1u, mwg1),
                            F::deq(wg1, ex + 2u, mwg1), F::deq(wg1, ex + 3u, mwg1));
                        const float4 du1 = float4(
                            F::deq(wu1, ex, mwu1), F::deq(wu1, ex + 1u, mwu1),
                            F::deq(wu1, ex + 2u, mwu1), F::deq(wu1, ex + 3u, mwu1));
                        acc_g[1] += dot(xv, dg1);
                        acc_u[1] += dot(xv, du1);
                    }
                }
            }
        }
    }
};

template <typename T, typename F>
struct T1MoeQmvActLoop<T, F, true> {
    static inline void run(
        device const T* X,
        device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has1, uint n_segs, uint K,
        long x_row, long x_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc_g)[2], thread float (&acc_u)[2]
    ) {
        const typename T1Fp4Qmv<F>::RowState rsg0 = T1Fp4Qmv<F>::init_row(G_MT, wrow0, K);
        const typename T1Fp4Qmv<F>::RowState rsu0 = T1Fp4Qmv<F>::init_row(U_MT, wrow0, K);
        const typename T1Fp4Qmv<F>::RowState rsg1 = has1 ? T1Fp4Qmv<F>::init_row(G_MT, wrow1, K) : rsg0;
        const typename T1Fp4Qmv<F>::RowState rsu1 = has1 ? T1Fp4Qmv<F>::init_row(U_MT, wrow1, K) : rsu0;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            float4 xe[4];
            t1_moe_qmv_load_x16(X, x_row, seg << 4, x_cs, aligned4, contig, xe);
            acc_g[0] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(G_QS, G_MT, wrow0, seg, K, rsg0), xe);
            acc_u[0] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(U_QS, U_MT, wrow0, seg, K, rsu0), xe);
            if (has1) {
                acc_g[1] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(G_QS, G_MT, wrow1, seg, K, rsg1), xe);
                acc_u[1] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(U_QS, U_MT, wrow1, seg, K, rsu1), xe);
            }
        }
    }
};

// Verbatim Q6_K segments contain 16 consecutive elements and may start at 2 B alignment.
struct T1MoeQ6KSegment {
    uint blk, s, lo, hi, sh4, sh2;

    explicit T1MoeQ6KSegment(uint seg) {
        blk = (seg >> 4) * 105u;
        s = seg & 15u;
        const uint h = s >> 3, t = (s >> 1) & 3u, l = (s & 1u) << 3;
        lo = (h << 5) + ((t & 1u) << 4) + l;
        hi = 64u + (h << 4) + l;
        sh4 = (t >> 1) << 2;
        sh2 = t << 1;
    }

    inline float scale(device const ushort* p) const {
        const float d = float(as_type<half>(p[blk + 104u]));
        const uint sw = uint(p[blk + 96u + (s >> 1)]);
        return d * float(as_type<char>(uchar(sw >> ((s & 1u) << 3))));
    }

    inline float4 deq(device const ushort* p, uint j, float a) const {
        const uint ql = t1_q6k_u32(p + blk + lo + (j << 1));
        const uint qh = t1_q6k_u32(p + blk + hi + (j << 1));
        const uint q = ((ql >> sh4) & 0x0f0f0f0fu) | (((qh >> sh2) & 0x03030303u) << 4);
        return (float4(as_type<uchar4>(q)) - 32.0f) * a;
    }
};

template <>
struct T1MoeQmvActLoop<float, T1GgufQ6K, false> {
    static inline void run(
        device const float* X,
        device const uint* G_QS, device const uint*,
        device const uint* U_QS, device const uint*,
        ulong wrow0, ulong wrow1, bool has1, uint n_segs, uint K,
        long x_row, long x_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc_g)[2], thread float (&acc_u)[2]
    ) {
        const ulong stride = ulong(K >> 8) * 105ul;
        device const ushort* g0 = (device const ushort*)G_QS + wrow0 * stride;
        device const ushort* u0 = (device const ushort*)U_QS + wrow0 * stride;
        device const ushort* g1 = (device const ushort*)G_QS + wrow1 * stride;
        device const ushort* u1 = (device const ushort*)U_QS + wrow1 * stride;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const T1MoeQ6KSegment sb(seg);
            const float ag0 = sb.scale(g0), au0 = sb.scale(u0);
            const float ag1 = has1 ? sb.scale(g1) : 0.0f, au1 = has1 ? sb.scale(u1) : 0.0f;
            #pragma clang loop unroll(disable)
            for (uint j = 0u; j < 4u; ++j) {
                const float4 xv = t1_moe_qmv_load4(X, x_row, (seg << 4) + (j << 2), x_cs, aligned4, contig);
                acc_g[0] += dot(xv, sb.deq(g0, j, ag0));
                acc_u[0] += dot(xv, sb.deq(u0, j, au0));
                if (has1) {
                    acc_g[1] += dot(xv, sb.deq(g1, j, ag1));
                    acc_u[1] += dot(xv, sb.deq(u1, j, au1));
                }
            }
        }
    }
};

template <typename T>
struct T1MoeQmvActLoop<T, T1GgufQ5K, false> {
    static inline void run(
        device const T* X,
        device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has1, uint n_segs, uint K,
        long x_row, long x_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc_g)[2], thread float (&acc_u)[2]
    ) {
        (void)G_MT;
        (void)U_MT;
        const ulong nsb = ulong(K >> 8);
        const ulong row_stride = nsb * 44ul;
        device const uint* g0 = G_QS + wrow0 * row_stride;
        device const uint* u0 = U_QS + wrow0 * row_stride;
        device const uint* g1 = G_QS + wrow1 * row_stride;
        device const uint* u1 = U_QS + wrow1 * row_stride;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            const ulong sb_off = ulong(seg >> 4) * 44ul;
            const uint sb_j = (seg & 15u) >> 1;
            const uint sh_nib = (sb_j & 1u) << 2;
            const ulong l0 = ulong((seg & 1u) << 2);
            const ulong qh_off = 4ul + l0;
            const ulong qs_off = 12ul + ulong((sb_j >> 1) << 3) + l0;
            device const uint* bg0 = g0 + sb_off;
            device const uint* bu0 = u0 + sb_off;
            device const uint* bg1 = g1 + sb_off;
            device const uint* bu1 = u1 + sb_off;
            const float2 dmg0 = t1_q5k_dm_8lane(bg0, sb_j);
            const float2 dmu0 = t1_q5k_dm_8lane(bu0, sb_j);
            const float2 dmg1 = has1 ? t1_q5k_dm_8lane(bg1, sb_j) : float2(0.0f);
            const float2 dmu1 = has1 ? t1_q5k_dm_8lane(bu1, sb_j) : float2(0.0f);
            _Pragma("unroll") for (uint w = 0u; w < 4u; ++w) {
                const float4 xv = t1_moe_qmv_load4(X, x_row, k0 + (w << 2), x_cs, aligned4, contig);
                const uint qg0 = ((bg0[qs_off + w] >> sh_nib) & 0x0f0f0f0fu) | (((bg0[qh_off + w] >> sb_j) & 0x01010101u) << 4u);
                const uint qu0 = ((bu0[qs_off + w] >> sh_nib) & 0x0f0f0f0fu) | (((bu0[qh_off + w] >> sb_j) & 0x01010101u) << 4u);
                acc_g[0] += dot(xv, fma(float4(as_type<uchar4>(qg0)), dmg0.x, dmg0.y));
                acc_u[0] += dot(xv, fma(float4(as_type<uchar4>(qu0)), dmu0.x, dmu0.y));
                if (has1) {
                    const uint qg1 = ((bg1[qs_off + w] >> sh_nib) & 0x0f0f0f0fu) | (((bg1[qh_off + w] >> sb_j) & 0x01010101u) << 4u);
                    const uint qu1 = ((bu1[qs_off + w] >> sh_nib) & 0x0f0f0f0fu) | (((bu1[qh_off + w] >> sb_j) & 0x01010101u) << 4u);
                    acc_g[1] += dot(xv, fma(float4(as_type<uchar4>(qg1)), dmg1.x, dmg1.y));
                    acc_u[1] += dot(xv, fma(float4(as_type<uchar4>(qu1)), dmu1.x, dmu1.y));
                }
            }
        }
    }
};

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_qmv_act(
    device const T*               X      [[buffer(0)]],
    device const uint*            G_QS   [[buffer(1)]],
    device const uint*            G_MT   [[buffer(2)]],
    device const uint*            U_QS   [[buffer(3)]],
    device const uint*            U_MT   [[buffer(4)]],
    device T*                     Y      [[buffer(5)]],
    constant T1MoeGatherParams&   P      [[buffer(6)]],
    device const uint*            IDX    [[buffer(7)]],
    device const T*               G_BIAS [[buffer(8)]],
    device const T*               U_BIAS [[buffer(9)]],
    uint3                         tg     [[threadgroup_position_in_grid]],
    uint                          sg_id  [[simdgroup_index_in_threadgroup]],
    uint                          lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint row = tg.y;
    const uint rows = P.t * P.kk;
    if (n_base >= P.n || row >= rows) return;

    const uint e = IDX[P.idx_off + row];
    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u); // lint:allow
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);

    float acc_g[NR];
    float acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    const bool has1 = (n_base + 1u) < P.n;
    const ulong wrow0 = e_col_base + n_base;
    const ulong wrow1 = has1 ? (e_col_base + n_base + 1u) : wrow0;
    const bool aligned4 = contig && ((x_row & 3l) == 0l);
    T1MoeQmvActLoop<T, F>::run(
        X, G_QS, G_MT, U_QS, U_MT, wrow0, wrow1, has1, n_segs, P.k,
        x_row, P.x_cs, aligned4, contig, lane, acc_g, acc_u);

    const bool is_oai = (P.aux == 2u);
    const ulong b_base = is_oai ? (ulong(e) * P.n) : 0ul;
    const float oai_alpha = is_oai ? as_type<float>(uint(P.w_ns)) : 0.0f;
    const float oai_limit = is_oai ? as_type<float>(uint(P.w_ks)) : 0.0f;
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < P.n) {
            float out_v;
            if (is_oai) {
                const float x = min(g + t1_to_f32(G_BIAS[b_base + col]), oai_limit);
                const float y = clamp(u + t1_to_f32(U_BIAS[b_base + col]), -oai_limit, oai_limit);
                const float ax = oai_alpha * x;
                const float glu = (ax < -80.0f) ? 0.0f : (x / (1.0f + fast::exp(-ax)));
                out_v = glu * (y + 1.0f);
            } else {
                float act;
                if (P.aux != 0u) {
                    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                    act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                } else {
                    act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
                }
                out_v = act * u;
            }
            Y[ulong(row) * P.n + col] = t1_from_f32<T>(out_v);
        }
    }
}

#define RX_T1_MOE_QMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                               \
    template [[host_name("t1_moe_gguf_qmv_" #FTAG "_" #DTAG)]]                                     \
    [[kernel]] void t1_moe_gguf_qmv<DTYPE, FTYPE>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device const DTYPE*,          \
        device DTYPE*, constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);        \
    template [[host_name("t1_moe_gguf_qmv_act_" #FTAG "_" #DTAG)]]                                 \
    [[kernel]] void t1_moe_gguf_qmv_act<DTYPE, FTYPE>(                                             \
        device const DTYPE*, device const uint*, device const uint*,                               \
        device const uint*, device const uint*, device DTYPE*,                                     \
        constant T1MoeGatherParams&, device const uint*,                                           \
        device const DTYPE*, device const DTYPE*, uint3, uint, uint);

#define RX_T1_MOE_QMV_FMT(FTAG, FTYPE)                                                             \
    RX_T1_MOE_QMV_INST(FTAG, FTYPE, f32, float)                                                    \
    RX_T1_MOE_QMV_INST(FTAG, FTYPE, f16, half)                                                     \
    RX_T1_MOE_QMV_INST(FTAG, FTYPE, bf16, bfloat)

RX_T1_MOE_QMV_FMT(q8_0, T1GgufQ8_0)
RX_T1_MOE_QMV_FMT(q4_k, T1GgufQ4K)
RX_T1_MOE_QMV_FMT(q6_k, T1GgufQ6K)
RX_T1_MOE_QMV_FMT(q4_0, T1GgufQ4_0)
RX_T1_MOE_QMV_FMT(q4_1, T1GgufQ4_1)
RX_T1_MOE_QMV_FMT(q5_0, T1GgufQ5L<false>)
RX_T1_MOE_QMV_FMT(q5_1, T1GgufQ5L<true>)
RX_T1_MOE_QMV_FMT(q2_k, T1GgufQ2K)
RX_T1_MOE_QMV_FMT(q3_k, T1GgufQ3K)
RX_T1_MOE_QMV_FMT(q5_k, T1GgufQ5K)
RX_T1_MOE_QMV_FMT(iq4_nl, T1GgufIQ4NL)
RX_T1_MOE_QMV_FMT(iq4_xs, T1GgufIQ4XS)
RX_T1_MOE_QMV_FMT(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_QMV_FMT(iq2_xs, T1GgufIQ2XS)
RX_T1_MOE_QMV_FMT(iq2_s, T1GgufIQ2S)
RX_T1_MOE_QMV_FMT(iq1_s, T1GgufIQ1S)
RX_T1_MOE_QMV_FMT(iq1_m, T1GgufIQ1M)
RX_T1_MOE_QMV_FMT(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_QMV_FMT(iq3_s, T1GgufIQ3S)
RX_T1_MOE_QMV_FMT(mxfp4, T1GgufMXFP4)
RX_T1_MOE_QMV_FMT(nvfp4, T1GgufNVFP4)
RX_T1_MOE_QMV_FMT(q1_0, T1GgufQ1_0)
RX_T1_MOE_QMV_FMT(q2_0, T1GgufQ2_0)
RX_T1_MOE_QMV_FMT(ptq1_0, T1GgufPTQ1_0)
RX_T1_MOE_QMV_FMT(tq1_0,  T1GgufTQ1_0)
RX_T1_MOE_QMV_FMT(tq2_0,  T1GgufTQ2_0)
