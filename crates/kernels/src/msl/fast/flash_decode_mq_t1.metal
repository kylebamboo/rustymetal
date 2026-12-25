// Tier T1 register-resident multi-query Split-K FlashDecoding (`ExecMode::Fast`, dense KV,
// `tq in 2..=15`, `D in {64, 128, 256, 512}`): shares one K/V read across `RT` contiguous
// `(g, qi)` query rows per KV head (`RT = 4` for `D in {64, 128, 256}`, `RT = 2` for `D = 512`),
// aliasing `Smem[4][D]` across Q staging and 4-SG output merge (0 B added SRAM vs `flash_decode_t1.metal`).
// Depends on `struct T1FlashDecodeParams` declared earlier in `flash_decode_t1.metal` (`Domain::FastAttn`)
// and writes the same split partials layout so `t1_attn_flash_decode_reduce` merges them unchanged.

static inline bool t1_fdmq_is_nan(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}

static inline void t1_fdmq_row_bounds(
    uint tr,
    constant T1FlashDecodeParams& P,
    thread uint& rs,
    thread uint& re
) {
    const uint qi = tr % P.tq;
    const ulong q_end = ulong(P.offset) + ulong(qi) + 1ul;
    re = (P.causal != 0u) ? uint(min(ulong(P.tk), q_end)) : P.tk;
    rs = 0u;
    if (P.causal != 0u && P.window > 0u && q_end > ulong(P.window)) {
        rs = uint(min(ulong(P.tk), q_end - ulong(P.window)));
    }
}

static inline bool t1_fdmq_row_vis(uint kp, uint r, uint nr, uint tr0, constant T1FlashDecodeParams& P) {
    if (r >= nr) return false;
    uint rs, re;
    t1_fdmq_row_bounds(tr0 + r, P, rs, re);
    return kp >= rs && kp < re;
}

template <typename KVT>
static inline float4 t1_fdmq_load4(device const KVT* base, uint idx, bool vec4_ok) {
    if (vec4_ok) {
        return float4(reinterpret_cast<device const vec<KVT, 4>*>(base)[idx]);
    }
    const uint off = idx << 2u;
    return float4(
        t1_to_f32(base[off]),
        t1_to_f32(base[off + 1u]),
        t1_to_f32(base[off + 2u]),
        t1_to_f32(base[off + 3u])
    );
}

template <>
inline float4 t1_fdmq_load4<float>(device const float* base, uint idx, bool) {
    return float4(*reinterpret_cast<device const packed_float4*>(base + (idx << 2u)));
}

template <>
inline float4 t1_fdmq_load4<half>(device const half* base, uint idx, bool) {
    return float4(*reinterpret_cast<device const packed_half4*>(base + (idx << 2u)));
}

template <typename QT, uint D>
static inline void t1_fdmq_merge_row_sg0(
    uint r,
    uint sp,
    uint bkv,
    uint tr0,
    uint lane,
    constant T1FlashDecodeParams& P,
    threadgroup const float M_s[4],
    threadgroup const float L_s[4],
    threadgroup const float Smem[4][D],
    device float* partials,
    device QT* O
) {
    constexpr uint EPT = D / 32u;
    constexpr ulong PART_STRIDE = ulong(D) + 2ul;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;
    const float qnan = as_type<float>(0x7fc00000u);

    const uint g = P.h / P.hkv;
    const uint b = bkv / P.hkv;
    const uint kv_h = bkv % P.hkv;
    const ulong row = (ulong(b) * ulong(P.h) + ulong(kv_h) * ulong(g)) * ulong(P.tq) + ulong(tr0 + r);

    const float m0 = M_s[0], m1 = M_s[1], m2 = M_s[2], m3 = M_s[3];
    const float l0 = L_s[0], l1 = L_s[1], l2 = L_s[2], l3 = L_s[3];
    bool any_nan = t1_fdmq_is_nan(m0) || t1_fdmq_is_nan(l0)
        || t1_fdmq_is_nan(m1) || t1_fdmq_is_nan(l1)
        || t1_fdmq_is_nan(m2) || t1_fdmq_is_nan(l2)
        || t1_fdmq_is_nan(m3) || t1_fdmq_is_nan(l3);
    float m_tot = NEG_LARGE;
    if (l0 > 0.0f) m_tot = max(m_tot, m0);
    if (l1 > 0.0f) m_tot = max(m_tot, m1);
    if (l2 > 0.0f) m_tot = max(m_tot, m2);
    if (l3 > 0.0f) m_tot = max(m_tot, m3);
    const float w0 = (!any_nan && l0 > 0.0f) ? fast::exp2((m0 - m_tot) * LOG2E) : 0.0f;
    const float w1 = (!any_nan && l1 > 0.0f) ? fast::exp2((m1 - m_tot) * LOG2E) : 0.0f;
    const float w2 = (!any_nan && l2 > 0.0f) ? fast::exp2((m2 - m_tot) * LOG2E) : 0.0f;
    const float w3 = (!any_nan && l3 > 0.0f) ? fast::exp2((m3 - m_tot) * LOG2E) : 0.0f;
    const float l_tot = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
    if (t1_fdmq_is_nan(l_tot)) any_nan = true;

    if (P.direct_out != 0u) {
        const bool bad = any_nan || !(l_tot > 0.0f);
        const ulong o_row = row * ulong(D);
        for (uint i = 0u; i < EPT; ++i) {
            const uint dd = lane + i * 32u;
            float acc = fma(w0, Smem[0][dd], 0.0f);
            acc = fma(w1, Smem[1][dd], acc);
            acc = fma(w2, Smem[2][dd], acc);
            acc = fma(w3, Smem[3][dd], acc);
            const float out_v = (bad || t1_fdmq_is_nan(acc)) ? qnan : (acc / l_tot);
            O[o_row + dd] = t1_store_exact<QT>(t1_fdmq_is_nan(out_v) ? qnan : out_v);
        }
    } else {
        device float* p_out = partials + (row * P.splits + sp) * PART_STRIDE;
        if (lane == 0u) {
            p_out[0] = any_nan ? qnan : m_tot;
            p_out[1] = any_nan ? qnan : l_tot;
        }
        for (uint i = 0u; i < EPT; ++i) {
            const uint dd = lane + i * 32u;
            float acc = fma(w0, Smem[0][dd], 0.0f);
            acc = fma(w1, Smem[1][dd], acc);
            acc = fma(w2, Smem[2][dd], acc);
            acc = fma(w3, Smem[3][dd], acc);
            p_out[2u + dd] = (any_nan || t1_fdmq_is_nan(acc)) ? qnan : acc;
        }
    }
}

#define RX_FDMQ_V4_SCORE_ROW(R, OARR)                                                              \
    do {                                                                                           \
        threadgroup const float4* q_s4 = reinterpret_cast<threadgroup const float4*>(Smem[R]);     \
        float d = 0.0f;                                                                            \
        _Pragma("clang loop unroll(disable)") for (uint i = 0u; i < V4; ++i) {                     \
            d += dot(q_s4[lane + i * 32u], t1_fdmq_load4(kr_p, lane + i * 32u, vec4_ok));          \
        }                                                                                          \
        const bool d_nan = simd_any(t1_fdmq_is_nan(d));                                            \
        const float score = simd_sum(d) * P.scale;                                                 \
        if (d_nan || t1_fdmq_is_nan(score)) nan_mask |= (1u << (R));                               \
        const float new_m = (l_sg[R] > 0.0f) ? max(m_sg[R], score) : score;                        \
        const float a = (l_sg[R] > 0.0f) ? fast::exp2((m_sg[R] - new_m) * LOG2E) : 0.0f;           \
        const float p = fast::exp2((score - new_m) * LOG2E);                                       \
        l_sg[R] = l_sg[R] * a + p;                                                                 \
        m_sg[R] = new_m;                                                                           \
        _Pragma("unroll") for (uint i = 0u; i < V4; ++i) (OARR)[i] *= a;                           \
        p_r[R] = p;                                                                                \
    } while (0)

#define RX_FDMQ_V4_MERGE_ROW(R, OARR)                                                              \
    if ((R) < nr_m) {                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                           \
        const bool row_nan = ((nan_mask & (1u << (R))) != 0u) || t1_fdmq_is_nan(m_sg[R]) || t1_fdmq_is_nan(l_sg[R]); \
        if (lane == 0u) {                                                                          \
            M_s[sg_id] = row_nan ? qnan : m_sg[R];                                                 \
            L_s[sg_id] = row_nan ? qnan : l_sg[R];                                                 \
        }                                                                                          \
        threadgroup float4* os4 = reinterpret_cast<threadgroup float4*>(Smem[sg_id]);              \
        _Pragma("unroll") for (uint i = 0u; i < V4; ++i) os4[lane + i * 32u] = (OARR)[i];          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                           \
        if (sg_id == 0u) {                                                                         \
            t1_fdmq_merge_row_sg0<QT, D>((R), tg.y, tg.z, tg.x * RT, lane, P, M_s, L_s, Smem, partials, O); \
        }                                                                                          \
    }

template <typename QT, typename KVT, uint D, uint RT>
[[kernel]] void t1_attn_flash_decode_mq_impl(
    device const QT*              Q        [[buffer(0)]],
    device const KVT*             K        [[buffer(1)]],
    device const KVT*             V        [[buffer(2)]],
    device float*                 partials [[buffer(3)]],
    constant T1FlashDecodeParams& P        [[buffer(4)]],
    device QT*                    O        [[buffer(5)]],
    uint3                         tg       [[threadgroup_position_in_grid]],
    uint                          sg_id    [[simdgroup_index_in_threadgroup]],
    uint                          lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint EPT = D / 32u; // elements per lane (2, 4, 8, 16)
    constexpr ulong PART_STRIDE = ulong(D) + 2ul;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;
    const float qnan = as_type<float>(0x7fc00000u);

    const uint sp = tg.y;
    const uint bkv = tg.z;
    const uint g = P.h / P.hkv;
    const uint g_rows = g * P.tq;
    const uint tr0 = tg.x * RT;
    if (sp >= P.splits || bkv >= P.b * P.hkv || tr0 >= g_rows) return;
    const uint nr = min(RT, g_rows - tr0);

    uint u_start = P.tk;
    uint u_end = 0u;
    uint c_start = 0u;
    uint c_end = P.tk;
    _Pragma("unroll") for (uint r = 0u; r < RT; ++r) {
        if (r < nr) {
            uint rs, re;
            t1_fdmq_row_bounds(tr0 + r, P, rs, re);
            if (rs < re) {
                u_start = min(u_start, rs);
                u_end = max(u_end, re);
            }
            c_start = max(c_start, rs);
            c_end = min(c_end, re);
        }
    }

    const uint vis = (u_end > u_start) ? (u_end - u_start) : 0u;
    const uint chunk = (vis + P.splits - 1u) / P.splits;
    const uint retained = P.group != 0u && P.tk > P.group ? P.tk - P.group : 0u;
    const uint split_lo = u_start + sp * chunk;
    const uint k_lo = max(split_lo, retained);
    const uint k_hi = min(u_end, split_lo + chunk);

    if (k_lo >= k_hi) {
        const uint b = bkv / P.hkv;
        const uint kv_h = bkv % P.hkv;
        const ulong row0 = (ulong(b) * ulong(P.h) + ulong(kv_h) * ulong(g)) * ulong(P.tq) + ulong(tr0);
        if (P.direct_out != 0u) {
            if (sg_id == 0u) {
                const QT qnan_t = t1_store_exact<QT>(qnan);
                for (uint r = 0u; r < nr; ++r) {
                    const ulong o_row = (row0 + ulong(r)) * ulong(D);
                    for (uint i = 0u; i < EPT; ++i) {
                        O[o_row + lane + i * 32u] = qnan_t;
                    }
                }
            }
        } else if (sg_id == 0u && lane < nr) {
            device float* p_out = partials + ((row0 + ulong(lane)) * P.splits + sp) * PART_STRIDE;
            p_out[0] = NEG_LARGE;
            p_out[1] = 0.0f;
        }
        return;
    }

    const uint core_lo = min(k_hi, max(k_lo, c_start));
    const uint core_hi = max(core_lo, min(k_hi, c_end));

    // Aliased SRAM: holds staged Q[RT][D] during K/V loop, then O_s[4][D] during per-row 4-SG merge.
    threadgroup float M_s[4];
    threadgroup float L_s[4];
    alignas(16) threadgroup float Smem[4][D];

    if (sg_id == 0u && lane == 0u) {
        M_s[0] = as_type<float>(k_lo);
        M_s[1] = as_type<float>(core_lo);
        M_s[2] = as_type<float>(core_hi);
        M_s[3] = as_type<float>(k_hi);
    }
    if (sg_id < RT) {
        const uint b = bkv / P.hkv;
        const uint kv_h = bkv % P.hkv;
        const ulong row_sg = (ulong(b) * ulong(P.h) + ulong(kv_h) * ulong(g)) * ulong(P.tq) + ulong(tr0 + sg_id);
        device const QT* q_ptr = Q + P.q_off + row_sg * ulong(D);
        for (uint i = 0u; i < EPT; ++i) {
            const uint dd = lane + i * 32u;
            Smem[sg_id][dd] = (sg_id < nr) ? t1_to_f32(q_ptr[dd]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong k_base = P.k_off + ulong(tg.z) * P.kv_hs;
    const ulong v_base = P.v_off + ulong(tg.z) * P.kv_hs;
    device const KVT* K_head = K + k_base;
    device const KVT* V_head = V + v_base;
    const bool vec4_ok = ((k_base & 3ul) == 0ul) && ((v_base & 3ul) == 0ul);

    float m_sg[RT];
    float l_sg[RT];
    uint nan_mask = 0u;
    _Pragma("unroll") for (uint r = 0u; r < RT; ++r) {
        m_sg[r] = NEG_LARGE;
        l_sg[r] = 0.0f;
    }

    if (EPT >= 4u) {
        constexpr uint V4 = (EPT >= 4u) ? (EPT / 4u) : 1u;
        constexpr uint V4_HI = (RT > 2u) ? V4 : 1u;
        float4 o0[V4];
        float4 o1[V4];
        float4 o2[V4_HI];
        float4 o3[V4_HI];
        _Pragma("unroll") for (uint i = 0u; i < V4; ++i) { o0[i] = float4(0.0f); o1[i] = float4(0.0f); }
        if (RT > 2u) {
            _Pragma("unroll") for (uint i = 0u; i < V4_HI; ++i) { o2[i] = float4(0.0f); o3[i] = float4(0.0f); }
        }

        for (uint4 run = t1_decode_runs(as_type<uint>(M_s[1]), as_type<uint>(M_s[2]), P.tk, P.group, sg_id); any(run.xz < run.yw); run = uint4(run.zw, 0u, 0u)) {
            for (uint kp = run.x; kp < run.y; kp += 4u) {
                device const KVT* kr_p = K_head + ulong(kp) * ulong(D);
                float p_r[RT];
                RX_FDMQ_V4_SCORE_ROW(0u, o0);
                RX_FDMQ_V4_SCORE_ROW(1u, o1);
                if (RT > 2u) {
                    RX_FDMQ_V4_SCORE_ROW(2u, o2);
                    RX_FDMQ_V4_SCORE_ROW(3u, o3);
                }
                device const KVT* vr_p = V_head + ulong(kp) * ulong(D);
                _Pragma("clang loop unroll(disable)") for (uint i = 0u; i < V4; ++i) {
                    const float4 vv = t1_fdmq_load4(vr_p, lane + i * 32u, vec4_ok);
                    o0[i] = fma(float4(p_r[0]), vv, o0[i]);
                    o1[i] = fma(float4(p_r[1]), vv, o1[i]);
                    if (RT > 2u) {
                        o2[i] = fma(float4(p_r[2]), vv, o2[i]);
                        o3[i] = fma(float4(p_r[3]), vv, o3[i]);
                    }
                }
            }
        }

        for (uint z = 0u; z < 2u; ++z) {
            const uint b_lo = as_type<uint>(M_s[(z == 0u) ? 0u : 2u]);
            const uint b_hi = as_type<uint>(M_s[(z == 0u) ? 1u : 3u]);
            for (uint kp = b_lo + sg_id; kp < b_hi; kp += 4u) {
                const uint pk = (P.group == 0u) ? kp : (kp % P.group);
                const uint tr0_b = tg.x * RT;
                const uint nr_b = min(RT, (P.h / P.hkv) * P.tq - tr0_b);
                device const KVT* kr_p = K_head + ulong(pk) * ulong(D);
                float p_r[RT];
                uint vis_mask = 0u;
                if (t1_fdmq_row_vis(kp, 0u, nr_b, tr0_b, P)) { vis_mask |= 1u; RX_FDMQ_V4_SCORE_ROW(0u, o0); }
                if (t1_fdmq_row_vis(kp, 1u, nr_b, tr0_b, P)) { vis_mask |= 2u; RX_FDMQ_V4_SCORE_ROW(1u, o1); }
                if (RT > 2u) {
                    if (t1_fdmq_row_vis(kp, 2u, nr_b, tr0_b, P)) { vis_mask |= 4u; RX_FDMQ_V4_SCORE_ROW(2u, o2); }
                    if (t1_fdmq_row_vis(kp, 3u, nr_b, tr0_b, P)) { vis_mask |= 8u; RX_FDMQ_V4_SCORE_ROW(3u, o3); }
                }
                device const KVT* vr_p = V_head + ulong(pk) * ulong(D);
                _Pragma("clang loop unroll(disable)") for (uint i = 0u; i < V4; ++i) {
                    const float4 vv = t1_fdmq_load4(vr_p, lane + i * 32u, vec4_ok);
                    if ((vis_mask & 1u) != 0u) o0[i] = fma(float4(p_r[0]), vv, o0[i]);
                    if ((vis_mask & 2u) != 0u) o1[i] = fma(float4(p_r[1]), vv, o1[i]);
                    if (RT > 2u) {
                        if ((vis_mask & 4u) != 0u) o2[i] = fma(float4(p_r[2]), vv, o2[i]);
                        if ((vis_mask & 8u) != 0u) o3[i] = fma(float4(p_r[3]), vv, o3[i]);
                    }
                }
            }
        }

        const uint nr_m = min(RT, (P.h / P.hkv) * P.tq - tg.x * RT);
        RX_FDMQ_V4_MERGE_ROW(0u, o0);
        RX_FDMQ_V4_MERGE_ROW(1u, o1);
        if (RT > 2u) {
            RX_FDMQ_V4_MERGE_ROW(2u, o2);
            RX_FDMQ_V4_MERGE_ROW(3u, o3);
        }
    } else {
        // D == 64 (EPT == 2, RT == 4)
        float2 o_s[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
        for (uint4 run = t1_decode_runs(core_lo, core_hi, P.tk, P.group, sg_id); any(run.xz < run.yw); run = uint4(run.zw, 0u, 0u)) {
            for (uint kp = run.x; kp < run.y; kp += 4u) {
                device const KVT* kr_p = K_head + ulong(kp) * ulong(D);
                device const KVT* vr_p = V_head + ulong(kp) * ulong(D);
                const float2 kv = float2(t1_to_f32(kr_p[lane]), t1_to_f32(kr_p[lane + 32u]));
                float p_r[4];
                _Pragma("unroll") for (uint r = 0u; r < 4u; ++r) {
                    const float d = fma(Smem[r][lane], kv.x, Smem[r][lane + 32u] * kv.y);
                    const bool d_nan = simd_any(t1_fdmq_is_nan(d));
                    const float score = simd_sum(d) * P.scale;
                    if (d_nan || t1_fdmq_is_nan(score)) nan_mask |= (1u << r);
                    const float new_m = (l_sg[r] > 0.0f) ? max(m_sg[r], score) : score;
                    const float a = (l_sg[r] > 0.0f) ? fast::exp2((m_sg[r] - new_m) * LOG2E) : 0.0f;
                    const float p = fast::exp2((score - new_m) * LOG2E);
                    l_sg[r] = l_sg[r] * a + p;
                    m_sg[r] = new_m;
                    o_s[r] *= a;
                    p_r[r] = p;
                }
                const float2 vv = float2(t1_to_f32(vr_p[lane]), t1_to_f32(vr_p[lane + 32u]));
                _Pragma("unroll") for (uint r = 0u; r < 4u; ++r) o_s[r] = fma(float2(p_r[r]), vv, o_s[r]);
            }
        }
        for (uint z = 0u; z < 2u; ++z) {
            const uint b_lo = (z == 0u) ? k_lo : core_hi;
            const uint b_hi = (z == 0u) ? core_lo : k_hi;
            for (uint kp = b_lo + sg_id; kp < b_hi; kp += 4u) {
                const uint pk = (P.group == 0u) ? kp : (kp % P.group);
                device const KVT* kr_p = K_head + ulong(pk) * ulong(D);
                device const KVT* vr_p = V_head + ulong(pk) * ulong(D);
                const float2 kv = float2(t1_to_f32(kr_p[lane]), t1_to_f32(kr_p[lane + 32u]));
                float p_r[4];
                uint vis_mask = 0u;
                _Pragma("unroll") for (uint r = 0u; r < 4u; ++r) {
                    if (t1_fdmq_row_vis(kp, r, nr, tr0, P)) {
                        vis_mask |= (1u << r);
                        const float d = fma(Smem[r][lane], kv.x, Smem[r][lane + 32u] * kv.y);
                        const bool d_nan = simd_any(t1_fdmq_is_nan(d));
                        const float score = simd_sum(d) * P.scale;
                        if (d_nan || t1_fdmq_is_nan(score)) nan_mask |= (1u << r);
                        const float new_m = (l_sg[r] > 0.0f) ? max(m_sg[r], score) : score;
                        const float a = (l_sg[r] > 0.0f) ? fast::exp2((m_sg[r] - new_m) * LOG2E) : 0.0f;
                        const float p = fast::exp2((score - new_m) * LOG2E);
                        l_sg[r] = l_sg[r] * a + p;
                        m_sg[r] = new_m;
                        o_s[r] *= a;
                        p_r[r] = p;
                    }
                }
                const float2 vv = float2(t1_to_f32(vr_p[lane]), t1_to_f32(vr_p[lane + 32u]));
                _Pragma("unroll") for (uint r = 0u; r < 4u; ++r) {
                    if ((vis_mask & (1u << r)) != 0u) o_s[r] = fma(float2(p_r[r]), vv, o_s[r]);
                }
            }
        }
        _Pragma("unroll") for (uint r = 0u; r < 4u; ++r) {
            if (r < nr) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const bool row_nan = ((nan_mask & (1u << r)) != 0u) || t1_fdmq_is_nan(m_sg[r]) || t1_fdmq_is_nan(l_sg[r]);
                if (lane == 0u) {
                    M_s[sg_id] = row_nan ? qnan : m_sg[r];
                    L_s[sg_id] = row_nan ? qnan : l_sg[r];
                }
                Smem[sg_id][lane] = o_s[r].x;
                Smem[sg_id][lane + 32u] = o_s[r].y;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_id == 0u) {
                    t1_fdmq_merge_row_sg0<QT, D>(r, sp, bkv, tr0, lane, P, M_s, L_s, Smem, partials, O);
                }
            }
        }
    }
}

#undef RX_FDMQ_V4_SCORE_ROW
#undef RX_FDMQ_V4_MERGE_ROW

#define RX_T1_FDMQ_INST(DTAG, QT, KVT, D, RT)                                                      \
    template [[host_name("t1_attn_flash_decode_mq_d" #D "_" #DTAG)]]                               \
    [[kernel]] void t1_attn_flash_decode_mq_impl<QT, KVT, D, RT>(                                  \
        device const QT*, device const KVT*, device const KVT*, device float*,                     \
        constant T1FlashDecodeParams&, device QT*, uint3, uint, uint);

#define RX_T1_FDMQ_ALL_D(DTAG, QT, KVT)                                                            \
    RX_T1_FDMQ_INST(DTAG, QT, KVT, 64, 4)                                                          \
    RX_T1_FDMQ_INST(DTAG, QT, KVT, 128, 4)                                                         \
    RX_T1_FDMQ_INST(DTAG, QT, KVT, 256, 4)                                                         \
    RX_T1_FDMQ_INST(DTAG, QT, KVT, 512, 2)

RX_T1_FDMQ_ALL_D(f32, float, float)
RX_T1_FDMQ_ALL_D(f16, half, half)
RX_T1_FDMQ_ALL_D(bf16, bfloat, bfloat)
RX_T1_FDMQ_ALL_D(f32_kvf16, float, half)
RX_T1_FDMQ_ALL_D(f32_kvbf16, float, bfloat)
