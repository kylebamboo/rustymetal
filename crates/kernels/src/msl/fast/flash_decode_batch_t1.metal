// Zero-copy pointer-array batched Split-K FlashDecoding across B <= 16 independent slots.
// Reads Q directly from contiguous [1, H, M_tot, D] (no per-slot Copy), writes partials indexed
// by `row = qi * H + h` so `t1_attn_flash_decode_reduce` writes directly into [1, M_tot, H * D]
// (zero per-slot Transpose, zero Concat).
template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_flash_decode_batch_impl(
    device const QT*              Q         [[buffer(0)]],
    constant ulong*               k_ptrs    [[buffer(1)]],
    constant ulong*               v_ptrs    [[buffer(2)]],
    constant ulong*               kv_hs_arr [[buffer(3)]],
    device const uint4*           meta      [[buffer(4)]],
    device float*                 partials  [[buffer(5)]],
    constant T1FlashDecodeParams& P         [[buffer(6)]],
    device QT*                    O         [[buffer(7)]],
    uint3                         tg        [[threadgroup_position_in_grid]],
    uint                          sg_id     [[simdgroup_index_in_threadgroup]],
    uint                          lane      [[thread_index_in_simdgroup]]
) {
    constexpr uint EPT = D / 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint row = tg.y;
    const uint rows = P.tq * P.h;
    if (sp >= P.splits || row >= rows) return;

    const uint qi = row / P.h;
    const uint h = row % P.h;
    const uint kv_h = h / (P.h / P.hkv);

    const uint4 m = meta[qi];
    const uint s_idx = m.x;
    const uint k_start = m.z;
    const uint k_end = m.w;

    const uint vis = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint chunk = (vis + P.splits - 1u) / P.splits;
    const uint k_lo = k_start + sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(D) + 2ul;
    device float* p_out = partials + (ulong(row) * P.splits + sp) * part_stride;

    if (k_lo >= k_hi) {
        if (P.direct_out != 0u) {
            if (sg_id == 0u) {
                const QT qnan = t1_from_f32<QT>(as_type<float>(0x7fc00000u));
                const ulong o_row = ulong(row) * D;
                _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                    O[o_row + lane + i * 32u] = qnan;
                }
            }
        } else if (sg_id == 0u && lane == 0u) {
            p_out[0] = NEG_LARGE;
            p_out[1] = 0.0f;
        }
        return;
    }

    const ulong q_base = P.q_off + (ulong(h) * P.tq + qi) * D;
    const ulong k_addr = k_ptrs[s_idx];
    const ulong v_addr = v_ptrs[s_idx];
    const ulong kv_hs = kv_hs_arr[s_idx];
    device const KVT* K = reinterpret_cast<device const KVT*>(k_addr);
    device const KVT* V = reinterpret_cast<device const KVT*>(v_addr);
    const ulong k_base = ulong(kv_h) * kv_hs;
    const ulong v_base = ulong(kv_h) * kv_hs;

    float m_sg = NEG_LARGE;
    float l_sg = 0.0f;

    threadgroup float M_s[4];
    threadgroup float L_s[4];
    alignas(16) threadgroup float O_s[4][D];

    constexpr ulong KV4_MASK = ulong(sizeof(vec<KVT, 4>)) - 1ul;
    const bool vec4_ok = (EPT >= 4u) && ((q_base & 3ul) == 0ul)
        && ((k_base & 3ul) == 0ul) && ((v_base & 3ul) == 0ul)
        && (((k_addr | v_addr) & KV4_MASK) == 0ul);
    if (vec4_ok) {
        constexpr uint V4 = (EPT >= 4u) ? (EPT / 4u) : 1u;
        device const vec<QT, 4>* q_ptr4 = reinterpret_cast<device const vec<QT, 4>*>(Q + q_base);
        float4 q4[V4];
        float4 o4[V4];
        _Pragma("unroll") for (uint i = 0; i < V4; ++i) {
            q4[i] = float4(q_ptr4[lane + i * 32u]);
            o4[i] = float4(0.0f);
        }
        for (uint4 run = t1_decode_runs(k_lo, k_hi, m.w, m.y, sg_id); any(run.xz < run.yw); run = uint4(run.zw, 0u, 0u)) {
            for (uint kp = run.x; kp < run.y; kp += 4u) {
                device const vec<KVT, 4>* k4 =
                    reinterpret_cast<device const vec<KVT, 4>*>(K + k_base + ulong(kp) * D);
                device const vec<KVT, 4>* v4 =
                    reinterpret_cast<device const vec<KVT, 4>*>(V + v_base + ulong(kp) * D);
                vec<KVT, 4> kr[V4];
                _Pragma("unroll") for (uint i = 0; i < V4; ++i) kr[i] = k4[lane + i * 32u];
                float d = 0.0f;
                _Pragma("unroll") for (uint i = 0; i < V4; ++i) d += dot(q4[i], float4(kr[i]));
                const float score = simd_sum(d) * P.scale;
                const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
                const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
                const float p = fast::exp2((score - new_m) * LOG2E);
                l_sg = l_sg * a + p;
                m_sg = new_m;
                vec<KVT, 4> vr[V4];
                _Pragma("unroll") for (uint i = 0; i < V4; ++i) vr[i] = v4[lane + i * 32u];
                const float4 pv = float4(p);
                _Pragma("unroll") for (uint i = 0; i < V4; ++i) o4[i] = fma(pv, float4(vr[i]), o4[i] * a);
            }
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        threadgroup float4* os4 = reinterpret_cast<threadgroup float4*>(O_s[sg_id]);
        _Pragma("unroll") for (uint i = 0; i < V4; ++i) os4[lane + i * 32u] = o4[i];
    } else {
        float qv[EPT];
        float o_sg[EPT];
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            qv[i] = t1_to_f32(Q[q_base + lane + i * 32u]);
            o_sg[i] = 0.0f;
        }
        for (uint4 run = t1_decode_runs(k_lo, k_hi, m.w, m.y, sg_id); any(run.xz < run.yw); run = uint4(run.zw, 0u, 0u)) {
            for (uint kp = run.x; kp < run.y; kp += 4u) {
                const ulong k_row = k_base + ulong(kp) * D;
                const ulong v_row = v_base + ulong(kp) * D;
                float dot_v = 0.0f;
                _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                    dot_v = fma(qv[i], t1_to_f32(K[k_row + lane + i * 32u]), dot_v);
                }
                const float score = simd_sum(dot_v) * P.scale;
                const float new_m = (l_sg > 0.0f) ? max(m_sg, score) : score;
                const float a = (l_sg > 0.0f) ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
                const float p = fast::exp2((score - new_m) * LOG2E);
                l_sg = l_sg * a + p;
                m_sg = new_m;
                _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                    o_sg[i] = fma(p, t1_to_f32(V[v_row + lane + i * 32u]), o_sg[i] * a);
                }
            }
        }
        if (lane == 0u) {
            M_s[sg_id] = m_sg;
            L_s[sg_id] = l_sg;
        }
        _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
            O_s[sg_id][lane + i * 32u] = o_sg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = NEG_LARGE;
        bool any_nan = false;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            if (isnan(M_s[s]) || isnan(L_s[s])) any_nan = true;
            if (L_s[s] > 0.0f) m_tot = max(m_tot, M_s[s]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            w_s[s] = (L_s[s] > 0.0f) ? fast::exp2((M_s[s] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s] * w_s[s];
        }
        if (P.direct_out != 0u) {
            const bool bad = any_nan || !(l_tot > 0.0f);
            const ulong o_row = ulong(row) * D;
            _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                const uint dd = lane + i * 32u;
                float acc = 0.0f;
                _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
                    acc = fma(w_s[s], O_s[s][dd], acc);
                }
                O[o_row + dd] = t1_from_f32<QT>(bad ? as_type<float>(0x7fc00000u) : (acc / l_tot));
            }
        } else {
            if (lane == 0u) {
                p_out[0] = any_nan ? as_type<float>(0x7fc00000u) : m_tot;
                p_out[1] = any_nan ? as_type<float>(0x7fc00000u) : l_tot;
            }
            _Pragma("unroll") for (uint i = 0; i < EPT; ++i) {
                const uint dd = lane + i * 32u;
                float acc = 0.0f;
                _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
                    acc = fma(w_s[s], O_s[s][dd], acc);
                }
                p_out[2u + dd] = acc;
            }
        }
    }
}

#define RX_T1_FDB_INST(DTAG, QT, KVT, D)                                                           \
    template [[host_name("t1_attn_flash_decode_batch_d" #D "_" #DTAG)]]                            \
    [[kernel]] void t1_attn_flash_decode_batch_impl<QT, KVT, D>(                                   \
        device const QT*, constant ulong*, constant ulong*, constant ulong*,                       \
        device const uint4*, device float*, constant T1FlashDecodeParams&, device QT*, uint3, uint, uint);

#define RX_T1_FDB_ALL_D(DTAG, QT, KVT)                                                             \
    RX_T1_FDB_INST(DTAG, QT, KVT, 64)                                                              \
    RX_T1_FDB_INST(DTAG, QT, KVT, 128)                                                             \
    RX_T1_FDB_INST(DTAG, QT, KVT, 256)                                                             \
    RX_T1_FDB_INST(DTAG, QT, KVT, 512)

RX_T1_FDB_ALL_D(f32, float, float)
RX_T1_FDB_ALL_D(f16, half, half)
RX_T1_FDB_ALL_D(bf16, bfloat, bfloat)
RX_T1_FDB_ALL_D(f32_kvf16, float, half)
RX_T1_FDB_ALL_D(f32_kvbf16, float, bfloat)
