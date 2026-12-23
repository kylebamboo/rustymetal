// Tier T1 Split-K Radix-Trunk MMA + Segment + Merge attention kernels (`ExecMode::Fast`,
// `Domain::FastAttn`, native-`F16` full-cache GQA `D in {64, 128, 256}`, Q in `{F16, F32}`).
//
// All partials use base-e unnormalized `f32 (m, l, O[0..D])` layout `[rows, splits_total, D + 2]`.
// Raw-bit NaN checks replace `isnan()` under `#pragma METAL fp math_mode(fast)` (`prelude_t1.metal`),
// and `t1_attn_radix_trunk_merge` ends with one exact `t1_store_exact<QT>` conversion.

struct T1RadixTrunkParams {
    uint  h;
    uint  hkv;
    uint  m_tot;
    uint  d;
    uint  trunk_len;
    uint  trunk_splits;
    uint  splits_total;
    uint  seg_splits;
    uint  split_base;
    uint  seg_mode;   // 0 = trunk [0..trunk_len), 1 = per-slot tail [trunk_len..k_end)
    uint  vec4;       // 1 when Q/trunk K/V offsets and strides are 4-aligned
    uint  num_slots;
    float scale;
    float _pad;
    ulong q_off;
    ulong trunk_kv_hs;
    ulong trunk_k_off;
    ulong trunk_v_off;
};

inline bool t1_rt_is_nan(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }
inline bool t1_rt_is_nonfinite(float x) { return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u; }
inline bool t1_rt_is_pos_inf(float x) { return as_type<uint>(x) == 0x7f800000u; }
inline bool t1_rt_is_neg_inf(float x) { return as_type<uint>(x) == 0xff800000u; }
inline bool t1_rt_is_pos_zero(float x) { return as_type<uint>(x) == 0u; }
inline bool t1_rt_is_neg_zero(float x) { return as_type<uint>(x) == 0x80000000u; }
inline float t1_rt_neg_zero() { return as_type<float>(0x80000000u); }
inline float t1_rt_qnan() { return as_type<float>(0x7fc00000u); }
inline float t1_rt_max(float a, float b) { return (a > b) ? a : b; }

template <typename QT, uint D, uint NT>
inline void t1_rt_stage_q(
    threadgroup QT (*qs)[D + 8],
    device const QT* Q,
    constant T1RadixTrunkParams& P,
    uint kv_h,
    uint g0,
    uint gqa,
    uint G,
    uint tid
) {
    constexpr uint D4 = D >> 2;
    const bool vec4 = P.vec4 != 0u;
    for (uint idx = tid; idx < 16u * D4; idx += NT) {
        const uint r = idx / D4;
        const uint c = (idx % D4) << 2;
        const uint g = g0 + r;
        if (g < G) {
            const uint m = g / gqa;
            const uint h = kv_h * gqa + (g % gqa);
            device const QT* qp = Q + P.q_off + (ulong(h) * P.m_tot + ulong(m)) * D + c;
            if (vec4) {
                *(threadgroup vec<QT, 4>*)&qs[r][c] = *(device const vec<QT, 4>*)qp;
            } else {
                qs[r][c] = qp[0];
                qs[r][c + 1u] = qp[1];
                qs[r][c + 2u] = qp[2];
                qs[r][c + 3u] = qp[3];
            }
        } else {
            *(threadgroup vec<QT, 4>*)&qs[r][c] = vec<QT, 4>(QT(0));
        }
    }
}

template <uint D, uint NT>
inline void t1_rt_stage_kv64(
    threadgroup half (*dst)[72],
    device const half* src,
    uint k0,
    uint k_hi,
    uint d_off,
    uint tid,
    bool vec4
) {
    for (uint idx = tid; idx < 32u * 16u; idx += NT) {
        const uint r = idx >> 4;
        const uint c = (idx & 15u) << 2;
        const uint k = k0 + r;
        if (k < k_hi) {
            device const half* kp = src + ulong(k) * D + d_off + c;
            *(threadgroup half4*)&dst[r][c] = vec4
                ? *(device const half4*)kp
                : half4(kp[0], kp[1], kp[2], kp[3]);
        } else {
            *(threadgroup half4*)&dst[r][c] = half4(0.0h);
        }
    }
}

// Unified Split-K Radix-Trunk MMA for D in {64, 128, 256}:
// BR = 16 (2 Q-blocks of 8 rows), BC = 32 keys, DC = 64 cols per K/V chunk, NSG_D = D / 64.
// Each simdgroup owns 8 Q rows, KT = 4 / NSG_D key tiles of S, and 64 output dims (`o_acc[8]`).
// Grid: (trunk_splits, hkv, ceil(G / 16)), TG: (64 * NSG_D, 1, 1).
template <typename QT, uint D, uint NSG_D>
[[kernel]] void t1_attn_radix_trunk_mm(
    device const QT*             Q        [[buffer(0)]],
    device const half*           K        [[buffer(1)]],
    device const half*           V        [[buffer(2)]],
    device float*                partials [[buffer(3)]],
    constant T1RadixTrunkParams& P        [[buffer(4)]],
    uint3                        tg       [[threadgroup_position_in_grid]],
    uint                         tid      [[thread_index_in_threadgroup]],
    uint                         sg_id    [[simdgroup_index_in_threadgroup]],
    uint                         lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 16;
    constexpr uint BC = 32;
    constexpr uint DC = 64;
    constexpr uint KT = 4u / NSG_D;
    constexpr uint NT = 64u * NSG_D;
    constexpr uint Q_STRIDE = D + 8;

    const uint sp = tg.x;
    const uint kv_h = tg.y;
    const uint g0 = tg.z * BR;
    const uint gqa = P.h / P.hkv;
    const uint G = P.m_tot * gqa;
    if (sp >= P.trunk_splits || kv_h >= P.hkv || g0 >= G) return;

    const uint chunk = (((P.trunk_len + P.trunk_splits - 1u) / P.trunk_splits) + (BC - 1u)) & ~(BC - 1u);
    const uint k_lo = sp * chunk;
    const uint k_hi = min(P.trunk_len, k_lo + chunk);
    const ulong part_stride = ulong(D) + 2ul;

    if (k_lo >= k_hi) {
        if (tid < BR && g0 + tid < G) {
            const uint g = g0 + tid;
            const ulong row = ulong(g / gqa) * P.h + ulong(kv_h * gqa + (g % gqa));
            device float* dst = partials + (row * P.splits_total + sp) * part_stride;
            dst[0] = -INFINITY;
            dst[1] = 0.0f;
        }
        return;
    }

    alignas(16) threadgroup QT Qs[BR][Q_STRIDE];
    alignas(16) threadgroup half KVs[BC][72];
    alignas(16) threadgroup float Ps[BR][BC + 8];
    threadgroup float xs[2][NSG_D][8];
    threadgroup uint xpoison[2][NSG_D][8];

    t1_rt_stage_q<QT, D, NT>(Qs, Q, P, kv_h, g0, gqa, G, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool vec4 = P.vec4 != 0u;
    device const half* kb = K + P.trunk_k_off + ulong(kv_h) * P.trunk_kv_hs;
    device const half* vb = V + P.trunk_v_off + ulong(kv_h) * P.trunk_kv_hs;

    const uint sg_m = sg_id / NSG_D;
    const uint sg_g = sg_id % NSG_D;
    const uint sg_r0 = sg_m << 3;
    const uint kt0 = sg_g * KT;
    const uint d_off = sg_g * DC;

    const ushort2 fc = t1_fa_frag_coord(ushort(lane));
    const uint fm = fc.x;
    const uint fn = fc.y;
    const uint g_row = g0 + sg_r0 + fm;

    float m_row = -INFINITY;
    float l_row = 0.0f;
    bool has_valid = false;
    bool row_poison = false;

    simdgroup_float8x8 o_acc[8];
    _Pragma("unroll") for (uint db = 0; db < 8u; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = k_lo; k0 < k_hi; k0 += BC) {
        simdgroup_float8x8 s_acc[KT];
        _Pragma("unroll") for (uint j = 0; j < KT; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        _Pragma("unroll") for (uint dc = 0; dc < D; dc += DC) {
            t1_rt_stage_kv64<D, NT>(KVs, kb, k0, k_hi, dc, tid, vec4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll") for (uint db = 0; db < 8u; ++db) {
                simdgroup_matrix<QT, 8, 8> mq;
                simdgroup_load(mq, &Qs[sg_r0][dc + db * 8u], Q_STRIDE);
                _Pragma("unroll") for (uint j = 0; j < KT; ++j) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, &KVs[(kt0 + j) * 8u][db * 8u], 72u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float rmax = -INFINITY;
        _Pragma("unroll") for (uint j = 0; j < KT; ++j) {
            const uint k_base = k0 + (kt0 + j) * 8u + fn;
            const bool ok0 = (k_base < k_hi) && (g_row < G);
            const bool ok1 = (k_base + 1u < k_hi) && (g_row < G);
            const float r0 = s_acc[j].thread_elements()[0] * P.scale;
            const float r1 = s_acc[j].thread_elements()[1] * P.scale;
            if (ok0 && (t1_rt_is_nan(r0) || t1_rt_is_pos_inf(r0))) row_poison = true;
            if (ok1 && (t1_rt_is_nan(r1) || t1_rt_is_pos_inf(r1))) row_poison = true;
            const float sc0 = ok0 ? r0 : -INFINITY;
            const float sc1 = ok1 ? r1 : -INFINITY;
            Ps[sg_r0 + fm][(kt0 + j) * 8u + fn] = sc0;
            Ps[sg_r0 + fm][(kt0 + j) * 8u + fn + 1u] = sc1;
            rmax = t1_rt_max(rmax, t1_rt_max(sc0, sc1));
        }
        rmax = t1_rt_max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = t1_rt_max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        uint pb = row_poison ? 1u : 0u;
        pb |= simd_shuffle_xor(pb, ushort(1));
        pb |= simd_shuffle_xor(pb, ushort(8));
        if (NSG_D > 1u) {
            if (fn == 0u) {
                xs[sg_m][sg_g][fm] = rmax;
                xpoison[sg_m][sg_g][fm] = pb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            rmax = xs[sg_m][0][fm];
            pb = xpoison[sg_m][0][fm];
            _Pragma("unroll") for (uint g = 1u; g < NSG_D; ++g) {
                rmax = t1_rt_max(rmax, xs[sg_m][g][fm]);
                pb |= xpoison[sg_m][g][fm];
            }
        }
        row_poison = (pb != 0u);

        float alpha = 1.0f;
        float psum = 0.0f;
        const bool tile_ok = !row_poison && !t1_rt_is_neg_inf(rmax);
        if (tile_ok) {
            const float new_m = has_valid ? t1_rt_max(m_row, rmax) : rmax;
            alpha = (!has_valid || m_row == new_m) ? 1.0f : fast::exp(m_row - new_m);
            _Pragma("unroll") for (uint j = 0; j < KT; ++j) {
                const uint col = (kt0 + j) * 8u + fn;
                const uint k_base = k0 + col;
                const float sc0 = Ps[sg_r0 + fm][col];
                const float sc1 = Ps[sg_r0 + fm][col + 1u];
                const float p0 = ((k_base < k_hi) && (g_row < G)) ? fast::exp(sc0 - new_m) : 0.0f;
                const float p1 = ((k_base + 1u < k_hi) && (g_row < G)) ? fast::exp(sc1 - new_m) : 0.0f;
                psum += p0 + p1;
                Ps[sg_r0 + fm][col] = p0;
                Ps[sg_r0 + fm][col + 1u] = p1;
            }
            l_row = has_valid ? fma(l_row, alpha, psum) : psum;
            m_row = new_m;
            has_valid = true;
        } else {
            _Pragma("unroll") for (uint j = 0; j < KT; ++j) {
                const uint col = (kt0 + j) * 8u + fn;
                Ps[sg_r0 + fm][col] = 0.0f;
                Ps[sg_r0 + fm][col + 1u] = 0.0f;
            }
        }
        if (simd_any(alpha != 1.0f)) {
            simdgroup_float8x8 dg;
            dg.thread_elements()[0] = (fm == fn) ? alpha : 0.0f;
            dg.thread_elements()[1] = (fm == fn + 1u) ? alpha : 0.0f;
            const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll") for (uint db = 0; db < 8u; ++db) {
                simdgroup_multiply_accumulate(o_acc[db], dg, o_acc[db], zero);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint vc = 0; vc < NSG_D; ++vc) {
            t1_rt_stage_kv64<D, NT>(KVs, vb, k0, k_hi, vc * DC, tid, vec4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_g == vc) {
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_float8x8 mp;
                    simdgroup_load(mp, &Ps[sg_r0][j * 8u], BC + 8);
                    _Pragma("unroll") for (uint db = 0; db < 8u; ++db) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, &KVs[j * 8u][db * 8u], 72u);
                        simdgroup_multiply_accumulate(o_acc[db], mp, mv, o_acc[db]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    l_row += simd_shuffle_xor(l_row, ushort(1));
    l_row += simd_shuffle_xor(l_row, ushort(8));
    if (NSG_D > 1u) {
        if (fn == 0u) xs[sg_m][sg_g][fm] = l_row;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_g == 0u && fn == 0u) {
            float ltot = xs[sg_m][0][fm];
            _Pragma("unroll") for (uint g = 1u; g < NSG_D; ++g) ltot += xs[sg_m][g][fm];
            l_row = ltot;
        }
    }
    const ulong row = (g_row < G) ? (ulong(g_row / gqa) * P.h + ulong(kv_h * gqa + (g_row % gqa))) : 0ul;
    device float* dst = partials + (row * P.splits_total + sp) * part_stride;
    if (g_row < G && sg_g == 0u && fn == 0u) {
        if (row_poison) {
            dst[0] = t1_rt_qnan();
            dst[1] = t1_rt_qnan();
        } else if (!has_valid) {
            // Non-empty split (`k_lo < k_hi`) where all visible keys scored -Inf: mark l = -0.0
            // so merge inspects initialized O[col] for visible 0*NaN / 0*Inf poison.
            dst[0] = -INFINITY;
            dst[1] = t1_rt_neg_zero();
        } else {
            dst[0] = m_row;
            dst[1] = l_row;
        }
    }
    threadgroup float* cs = (threadgroup float*)&KVs[0][0] + sg_id * 64u;
    _Pragma("unroll") for (uint db = 0; db < 8u; ++db) {
        simdgroup_store(o_acc[db], cs, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (g_row < G) {
            dst[2ul + d_off + db * 8u + fn] = cs[fm * 8u + fn];
            dst[2ul + d_off + db * 8u + fn + 1u] = cs[fm * 8u + fn + 1u];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Split-K segment kernel for both private tails (`seg_mode == 1`) and zero-copy 2-segment fallback
// trunk passes (`seg_mode == 0`). Always writes base-e unnormalized `f32 (m, l, O)` partials even
// for 1 split. Grid: (seg_splits, m_tot * h, 1), TG: (128, 1, 1).
template <typename QT, uint D>
[[kernel]] void t1_attn_radix_trunk_seg(
    device const QT*             Q        [[buffer(0)]],
    device const half*           trunk_K  [[buffer(1)]],
    device const half*           trunk_V  [[buffer(2)]],
    constant ulong*              tail_K   [[buffer(3)]],
    constant ulong*              tail_V   [[buffer(4)]],
    constant ulong*              tail_hs  [[buffer(5)]],
    device const uint*           meta     [[buffer(6)]],
    device float*                partials [[buffer(7)]],
    constant T1RadixTrunkParams& P        [[buffer(8)]],
    uint3                        tg       [[threadgroup_position_in_grid]],
    uint                         tid      [[thread_index_in_threadgroup]],
    uint                         sg_id    [[simdgroup_index_in_threadgroup]],
    uint                         lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint EPT = D >> 5;
    const uint sp = tg.x;
    const uint row = tg.y;
    if (sp >= P.seg_splits || row >= P.m_tot * P.h) return;

    const uint m = row / P.h;
    const uint h = row % P.h;
    const uint kv_h = h / (P.h / P.hkv);
    const uint s_idx = meta[m * 4u + 0u];
    const uint k_start = meta[m * 4u + 1u];
    const uint k_end = meta[m * 4u + 2u];
    const uint t_len = meta[m * 4u + 3u];

    const uint vis_lo = (P.seg_mode == 0u) ? k_start : max(k_start, t_len);
    const uint vis_hi = (P.seg_mode == 0u) ? min(k_end, t_len) : k_end;
    const uint origin = (P.seg_mode == 0u) ? 0u : t_len;
    const ulong part_stride = ulong(D) + 2ul;
    device float* dst = partials + (ulong(row) * P.splits_total + ulong(P.split_base + sp)) * part_stride;

    if (vis_lo >= vis_hi || (P.seg_mode == 1u && s_idx >= P.num_slots)) {
        if (tid == 0u) {
            dst[0] = -INFINITY;
            dst[1] = 0.0f;
        }
        return;
    }

    const uint vis_len = vis_hi - vis_lo;
    const uint chunk = (vis_len + P.seg_splits - 1u) / P.seg_splits;
    const uint k_lo = vis_lo + sp * chunk;
    const uint k_hi = min(vis_hi, k_lo + chunk);
    if (k_lo >= k_hi) {
        if (tid == 0u) {
            dst[0] = -INFINITY;
            dst[1] = 0.0f;
        }
        return;
    }

    device const QT* qp = Q + P.q_off + (ulong(h) * P.m_tot + ulong(m)) * D;
    float q_reg[EPT];
    float o_reg[EPT];
    _Pragma("unroll") for (uint e = 0; e < EPT; ++e) {
        q_reg[e] = t1_to_f32(qp[e * 32u + lane]);
        o_reg[e] = 0.0f;
    }

    device const half* kb = (P.seg_mode == 0u)
        ? (trunk_K + P.trunk_k_off + ulong(kv_h) * P.trunk_kv_hs)
        : (reinterpret_cast<device const half*>(tail_K[s_idx]) + ulong(kv_h) * tail_hs[s_idx]);
    device const half* vb = (P.seg_mode == 0u)
        ? (trunk_V + P.trunk_v_off + ulong(kv_h) * P.trunk_kv_hs)
        : (reinterpret_cast<device const half*>(tail_V[s_idx]) + ulong(kv_h) * tail_hs[s_idx]);

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    bool has_valid = false;
    bool poison = false;

    for (uint k = k_lo + sg_id; k < k_hi; k += 4u) {
        const ulong row_off = ulong(k - origin) * D;
        float dot = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < EPT; ++e) {
            dot = fma(q_reg[e], float(kb[row_off + e * 32u + lane]), dot);
        }
        const float sc = simd_sum(dot) * P.scale;
        if (t1_rt_is_nan(sc) || t1_rt_is_pos_inf(sc)) {
            poison = true;
            continue;
        }
        if (poison) continue;
        if (t1_rt_is_neg_inf(sc)) {
            // Visible key with -Inf score still has weight 0 * V in MMA: check V non-finiteness
            // so visible V NaN / +/-Inf propagates identically on segment and MMA paths.
            _Pragma("unroll") for (uint e = 0; e < EPT; ++e) {
                const float vv = float(vb[row_off + e * 32u + lane]);
                if (t1_rt_is_nonfinite(vv)) {
                    o_reg[e] = t1_rt_qnan();
                }
            }
            continue;
        }

        const float new_m = has_valid ? t1_rt_max(m_sg, sc) : sc;
        const float alpha = (!has_valid || m_sg == new_m) ? 1.0f : fast::exp(m_sg - new_m);
        const float p = (sc == new_m) ? 1.0f : fast::exp(sc - new_m);
        l_sg = has_valid ? fma(l_sg, alpha, p) : p;
        m_sg = new_m;
        _Pragma("unroll") for (uint e = 0; e < EPT; ++e) {
            const float vv = float(vb[row_off + e * 32u + lane]);
            if (t1_rt_is_nonfinite(vv) || t1_rt_is_nonfinite(o_reg[e])) {
                o_reg[e] = t1_rt_qnan();
            } else {
                o_reg[e] = has_valid ? fma(o_reg[e], alpha, p * vv) : (p * vv);
            }
        }
        has_valid = true;
    }

    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup uint sp_p[4];
    threadgroup float so[4][D];

    if (lane == 0u) {
        sm[sg_id] = m_sg;
        sl[sg_id] = has_valid ? l_sg : 0.0f;
        sp_p[sg_id] = poison ? 1u : 0u;
    }
    _Pragma("unroll") for (uint e = 0; e < EPT; ++e) {
        so[sg_id][e * 32u + lane] = o_reg[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sp_p[0] | sp_p[1] | sp_p[2] | sp_p[3]) != 0u) {
        if (tid == 0u) {
            dst[0] = t1_rt_qnan();
            dst[1] = t1_rt_qnan();
        }
        return;
    }
    for (uint col = tid; col < D; col += 128u) {
        bool hv = false;
        bool col_p = false;
        float ma = -INFINITY;
        float la = 0.0f;
        float oa = 0.0f;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            const float os = so[s][col];
            if (t1_rt_is_nonfinite(os)) col_p = true;
            const float ms = sm[s];
            const float ls = sl[s];
            if (t1_rt_is_neg_inf(ms) && ls == 0.0f) continue;
            if (!hv) {
                ma = ms;
                la = ls;
                oa = col_p ? 0.0f : os;
                hv = true;
            } else {
                const float mn = t1_rt_max(ma, ms);
                const float a = (ma == mn) ? 1.0f : fast::exp(ma - mn);
                const float b = (ms == mn) ? 1.0f : fast::exp(ms - mn);
                la = fma(la, a, ls * b);
                if (!col_p) {
                    oa = fma(oa, a, os * b);
                }
                ma = mn;
            }
        }
        if (col == 0u) {
            dst[0] = hv ? ma : -INFINITY;
            dst[1] = hv ? la : t1_rt_neg_zero();
        }
        dst[2ul + col] = col_p ? t1_rt_qnan() : oa;
    }
}

// Deterministic ascending base-e LSE merge over `[0 .. splits_total)` unnormalized `(m, l, O)` partials.
// Checks poison & explicit empty state before rescaling; skips empty operands without reading O;
// emits canonical qNaN (`0x7fc00000`) via raw-bit checks; ends with one `t1_store_exact<QT>` store.
// Grid: (ceil(D / 32), m_tot * h, 1), TG: (32, 1, 1).
template <typename QT>
[[kernel]] void t1_attn_radix_trunk_merge(
    device const float*          partials [[buffer(0)]],
    device QT*                   O        [[buffer(1)]],
    constant T1RadixTrunkParams& P        [[buffer(2)]],
    uint3                        tg       [[threadgroup_position_in_grid]],
    uint                         tid      [[thread_index_in_threadgroup]]
) {
    const uint col = tg.x * 32u + tid;
    const uint row = tg.y;
    if (col >= P.d || row >= P.m_tot * P.h) return;

    const ulong part_stride = ulong(P.d) + 2ul;
    device const float* base = partials + ulong(row) * ulong(P.splits_total) * part_stride;

    bool has_valid = false;
    bool poison = false;
    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_acc = 0.0f;

    for (uint sp = 0u; sp < P.splits_total; ++sp) {
        device const float* p = base + ulong(sp) * part_stride;
        const float ms = p[0];
        const float ls = p[1];
        if (t1_rt_is_nan(ms) || t1_rt_is_nan(ls)) {
            poison = true;
            break;
        }
        if (t1_rt_is_neg_inf(ms) && t1_rt_is_pos_zero(ls)) continue;
        if (t1_rt_is_neg_inf(ms) && t1_rt_is_neg_zero(ls)) {
            if (t1_rt_is_nonfinite(p[2ul + col])) {
                poison = true;
                break;
            }
            continue;
        }
        if (t1_rt_is_pos_inf(ms) || ls < 0.0f) {
            poison = true;
            break;
        }
        const float os = p[2ul + col];
        if (t1_rt_is_nonfinite(os)) {
            poison = true;
            break;
        }
        if (!has_valid) {
            m_acc = ms;
            l_acc = ls;
            o_acc = os;
            has_valid = true;
        } else {
            const float m_new = t1_rt_max(m_acc, ms);
            const float alpha = (m_acc == m_new) ? 1.0f : fast::exp(m_acc - m_new);
            const float beta  = (ms    == m_new) ? 1.0f : fast::exp(ms    - m_new);
            l_acc = fma(l_acc, alpha, ls * beta);
            o_acc = fma(o_acc, alpha, os * beta);
            m_acc = m_new;
        }
    }

    float out_v = t1_rt_qnan();
    if (!poison && has_valid && l_acc > 0.0f && !t1_rt_is_nonfinite(l_acc) && !t1_rt_is_nonfinite(o_acc)) {
        const float q = o_acc / l_acc;
        if (!t1_rt_is_nonfinite(q)) out_v = q;
    }
    O[ulong(row) * P.d + col] = t1_store_exact<QT>(out_v);
}

#define RX_T1_RT_MM_INST(DTAG, QT, D, NSG_D)                                                       \
    template [[host_name("t1_attn_radix_trunk_mm_d" #D "_" #DTAG)]]                                \
    [[kernel]] void t1_attn_radix_trunk_mm<QT, D, NSG_D>(                                          \
        device const QT*, device const half*, device const half*, device float*,                   \
        constant T1RadixTrunkParams&, uint3, uint, uint, uint);

#define RX_T1_RT_SEG_INST(DTAG, QT, D)                                                             \
    template [[host_name("t1_attn_radix_trunk_seg_d" #D "_" #DTAG)]]                               \
    [[kernel]] void t1_attn_radix_trunk_seg<QT, D>(                                                \
        device const QT*, device const half*, device const half*,                                  \
        constant ulong*, constant ulong*, constant ulong*, device const uint*,                     \
        device float*, constant T1RadixTrunkParams&, uint3, uint, uint, uint);

#define RX_T1_RT_MERGE_INST(DTAG, QT)                                                              \
    template [[host_name("t1_attn_radix_trunk_merge_" #DTAG)]]                                     \
    [[kernel]] void t1_attn_radix_trunk_merge<QT>(                                                 \
        device const float*, device QT*, constant T1RadixTrunkParams&, uint3, uint);

RX_T1_RT_MM_INST(f16, half, 64, 1)
RX_T1_RT_MM_INST(f16, half, 128, 2)
RX_T1_RT_MM_INST(f16, half, 256, 4)
RX_T1_RT_MM_INST(f32_kvf16, float, 64, 1)
RX_T1_RT_MM_INST(f32_kvf16, float, 128, 2)
RX_T1_RT_MM_INST(f32_kvf16, float, 256, 4)

RX_T1_RT_SEG_INST(f16, half, 64)
RX_T1_RT_SEG_INST(f16, half, 128)
RX_T1_RT_SEG_INST(f16, half, 256)
RX_T1_RT_SEG_INST(f32_kvf16, float, 64)
RX_T1_RT_SEG_INST(f32_kvf16, float, 128)
RX_T1_RT_SEG_INST(f32_kvf16, float, 256)

RX_T1_RT_MERGE_INST(f16, half)
RX_T1_RT_MERGE_INST(f32, float)
