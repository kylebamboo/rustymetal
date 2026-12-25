// Decode (`Tq <= 4`), row-granular (`G_BLK = 1`) `BK=2` split-K pass 1 for relative-position +
// dynamic zero-sink attention (`ExecMode::Fast`, `D in {64, 128, 256}`).
// Depends on `struct T1RelSinkParams` declared earlier in `rel_sink_attn_t1.metal` (`FAST_SOURCES`
// order) and writes partials in the exact layout consumed by untouched pass 2
// `t1_attn_rel_sink_decode_reduce_*`.
//
// Selected when the head-grouped kernel (`t1_attn_rel_sink_decode_*`) would under-subscribe the
// GPU (`g_ratio == 1` or `groups * grouped_splits < 256`, e.g. short context `ctx=64` or SWA-128).
// Uses 128 threads (4 SGs), uniform `m_sg`/`l_sg`/`rt_tail`, 0 `simd_shuffle`, and `O_s[4][D]`
// merge SRAM (1/2/4 KiB for `D = 64/128/256`).
template <typename KVT, uint D, bool RING>
inline __attribute__((always_inline)) void t1_rel_sink_row_keys(
    device const KVT* K, device const KVT* V, device const float* RT, constant T1RelSinkParams& P,
    uint k_lo, uint k_hi, uint q_abs, uint sg_id, uint lane, ulong k_base, ulong v_base,
    ulong rt_base, float rt_tail, thread float* qv, thread float* o_sg,
    thread float& m_sg, thread float& l_sg
) {
    constexpr uint EPT = D / 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;
    uint kp = k_lo + sg_id * 2u;
    uint row = RING ? kp % P.ring : 0u;
    const uint step = RING ? 8u % P.ring : 0u;
    for (; kp + 1u < k_hi; kp += 8u) {
        const uint pk = RING ? row : kp;
        const uint pk1 = RING && pk + 1u == P.ring ? 0u : pk + 1u;
        const vec<KVT, EPT> k0 = reinterpret_cast<device const vec<KVT, EPT>*>(K + k_base + ulong(pk) * D)[lane];
        const vec<KVT, EPT> k1 = reinterpret_cast<device const vec<KVT, EPT>*>(K + k_base + ulong(pk1) * D)[lane];
        float d0 = 0.0f;
        float d1 = 0.0f;
        _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
            d0 = fma(qv[i], float(k0[i]), d0);
            d1 = fma(qv[i], float(k1[i]), d1);
        }
        const uint dist0 = q_abs - kp;
        const uint dist1 = dist0 - 1u;
        const float b0 = (dist0 < P.extent) ? RT[rt_base + dist0] : rt_tail;
        const float b1 = (dist1 < P.extent) ? RT[rt_base + dist1] : rt_tail;
        const float s0 = simd_sum(d0) * P.scale + b0;
        const float s1 = simd_sum(d1) * P.scale + b1;

        const vec<KVT, EPT> v0 = reinterpret_cast<device const vec<KVT, EPT>*>(V + v_base + ulong(pk) * D)[lane];
        const vec<KVT, EPT> v1 = reinterpret_cast<device const vec<KVT, EPT>*>(V + v_base + ulong(pk1) * D)[lane];

        const float m_tile = max(s0, s1);
        if (l_sg > 0.0f && m_tile <= m_sg) {
            const float p0 = fast::exp2((s0 - m_sg) * LOG2E);
            const float p1 = fast::exp2((s1 - m_sg) * LOG2E);
            l_sg += p0 + p1;
            _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                o_sg[i] = fma(p1, float(v1[i]), fma(p0, float(v0[i]), o_sg[i]));
            }
        } else {
            const float new_m = (l_sg > 0.0f) ? max(m_sg, m_tile) : m_tile;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p0 = fast::exp2((s0 - new_m) * LOG2E);
            const float p1 = fast::exp2((s1 - new_m) * LOG2E);
            l_sg = fma(l_sg, a, p0 + p1);
            m_sg = new_m;
            _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                o_sg[i] = fma(p1, float(v1[i]), fma(p0, float(v0[i]), o_sg[i] * a));
            }
        }
        if (RING) {
            row = row >= P.ring - step ? row - (P.ring - step) : row + step;
        }
    }

    if (kp < k_hi) {
        const uint pk = RING ? row : kp;
        const vec<KVT, EPT> kr = reinterpret_cast<device const vec<KVT, EPT>*>(K + k_base + ulong(pk) * D)[lane];
        float d = 0.0f;
        _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
            d = fma(qv[i], float(kr[i]), d);
        }
        const uint dist = q_abs - kp;
        const float bias = (dist < P.extent) ? RT[rt_base + dist] : rt_tail;
        const float sc = simd_sum(d) * P.scale + bias;

        const vec<KVT, EPT> vr = reinterpret_cast<device const vec<KVT, EPT>*>(V + v_base + ulong(pk) * D)[lane];

        if (l_sg > 0.0f && sc <= m_sg) {
            const float p = fast::exp2((sc - m_sg) * LOG2E);
            l_sg += p;
            _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                o_sg[i] = fma(p, float(vr[i]), o_sg[i]);
            }
        } else {
            const float new_m = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
            const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
            const float p = fast::exp2((sc - new_m) * LOG2E);
            l_sg = fma(l_sg, a, p);
            m_sg = new_m;
            _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                o_sg[i] = fma(p, float(vr[i]), o_sg[i] * a);
            }
        }
    }
}

template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_rel_sink_decode_row(
    device const QT*          Q        [[buffer(0)]],
    device const KVT*         K        [[buffer(1)]],
    device const KVT*         V        [[buffer(2)]],
    device const float*       RT       [[buffer(3)]],
    device float*             partials [[buffer(4)]],
    constant T1RelSinkParams& P        [[buffer(5)]],
    constant uint&            splits   [[buffer(6)]],
    uint3                     tg       [[threadgroup_position_in_grid]],
    uint                      sg_id    [[simdgroup_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint EPT = D / 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (sp >= splits || row >= rows) return;

    const uint qi = row % P.tq;
    const uint bh = row / P.tq;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    const uint kv_h = h / (P.h / P.hkv);

    const uint q_abs = P.offset + qi;
    const uint k_end = min(P.tk, q_abs + 1u);
    const uint k_start = (P.window > 0u && q_abs + 1u > P.window) ? (q_abs + 1u - P.window) : 0u;
    const uint vis = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint chunk = (vis + splits - 1u) / splits;
    const uint k_lo = k_start + sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(D) + 2ul;
    device float* po = partials + (ulong(row) * splits + sp) * part_stride;
    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane == 0u) {
            po[0] = NEG_LARGE;
            po[1] = 0.0f;
        }
        return;
    }

    const ulong kv_idx = ulong(b * P.hkv + kv_h);
    const ulong k_base = P.k_off + kv_idx * P.kv_hs;
    const ulong v_base = P.v_off + kv_idx * P.kv_hs;
    const ulong rt_stride = ulong(P.extent) + 1ul;
    const ulong rt_base = P.rt_off + ulong(row) * rt_stride;

    float qv[EPT];
    float o_sg[EPT];
    const ulong q_base = ulong(row) * D;
    _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
        qv[i] = t1_to_f32(Q[q_base + lane * EPT + i]);
        o_sg[i] = 0.0f;
    }

    float m_sg = NEG_LARGE;
    float l_sg = 0.0f;
    const float rt_tail = RT[rt_base + P.extent];

    if (P.ring == 0u) {
        t1_rel_sink_row_keys<KVT, D, false>(K, V, RT, P, k_lo, k_hi, q_abs, sg_id, lane, k_base, v_base, rt_base, rt_tail, qv, o_sg, m_sg, l_sg);
    } else {
        t1_rel_sink_row_keys<KVT, D, true>(K, V, RT, P, k_lo, k_hi, q_abs, sg_id, lane, k_base, v_base, rt_base, rt_tail, qv, o_sg, m_sg, l_sg);
    }

    threadgroup float M_s[4];
    threadgroup float L_s[4];
    threadgroup float O_s[4][D];
    if (lane == 0u) {
        M_s[sg_id] = m_sg;
        L_s[sg_id] = l_sg;
    }
    _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
        O_s[sg_id][lane * EPT + i] = o_sg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = NEG_LARGE;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            if (L_s[s] > 0.0f) m_tot = max(m_tot, M_s[s]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            w_s[s] = (L_s[s] > 0.0f) ? fast::exp2((M_s[s] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s] * w_s[s];
        }
        if (lane == 0u) {
            po[0] = m_tot;
            po[1] = l_tot;
        }
        _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
            const uint dd = lane * EPT + i;
            float acc = 0.0f;
            _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
                acc = fma(w_s[s], O_s[s][dd], acc);
            }
            po[2u + dd] = acc;
        }
    }
}

#define RX_T1_RELSINK_DEC_ROW_INST(DTAG, QT, KVT, D)                                               \
    template [[host_name("t1_attn_rel_sink_decode_row_d" #D "_" #DTAG)]]                           \
    [[kernel]] void t1_attn_rel_sink_decode_row<QT, KVT, D>(                                       \
        device const QT*, device const KVT*, device const KVT*, device const float*,               \
        device float*, constant T1RelSinkParams&, constant uint&, uint3, uint, uint);

#define RX_T1_RELSINK_DEC_ROW_ALL_D(DTAG, QT, KVT)                                                 \
    RX_T1_RELSINK_DEC_ROW_INST(DTAG, QT, KVT, 64)                                                  \
    RX_T1_RELSINK_DEC_ROW_INST(DTAG, QT, KVT, 128)                                                 \
    RX_T1_RELSINK_DEC_ROW_INST(DTAG, QT, KVT, 256)

RX_T1_RELSINK_DEC_ROW_ALL_D(f32, float, float)
RX_T1_RELSINK_DEC_ROW_ALL_D(f16, half, half)
RX_T1_RELSINK_DEC_ROW_ALL_D(bf16, bfloat, bfloat)
RX_T1_RELSINK_DEC_ROW_ALL_D(f32_kvf16, float, half)
RX_T1_RELSINK_DEC_ROW_ALL_D(f32_kvbf16, float, bfloat)
