// Tier T1 NVFP4 matvec for M == 1 decode (contiguous 4-aligned activations, K multiple of 64).
// QS: U32 [N, K/8]; MT: U32 [N, 1 + K/64], with f32 row_scale_2 followed by words
// of four UE4M3 scale bytes in little-endian order, one byte per 16 weights.
// E2M1 pairs widen from half2 with a 2^-15 factor so each finite 16-weight dot stays in
// range. Restore that factor only after flushing a subnormal UE4M3 * row_scale_2 to zero.
// The Fast tier regroups the dot and reduces lane contributions with simd_sum.

template <typename T>
static inline void t1_nvfp4_load_x(device const vec<T, 4>* xp, thread float4* xe) {
    _Pragma("unroll") for (uint w = 0u; w < 2u; ++w) {
        const float4 lo = float4(xp[2u * w]), hi = float4(xp[2u * w + 1u]);
        xe[2u * w] = float4(lo.x, hi.x, lo.y, hi.y);
        xe[2u * w + 1u] = float4(lo.z, hi.z, lo.w, hi.w);
    }
}

// Packed nibble pairs (0,4), (1,5), (2,6), (3,7) in a word become signed FP16 bit pairs.
static inline float t1_nvfp4_word_dot(uint w, const thread float4* xe) {
    const half2 h04 = as_type<half2>(((w & 0x00080008u) << 12u) | ((w & 0x00070007u) << 9u));
    const half2 h15 = as_type<half2>(((w & 0x00800080u) << 8u) | ((w & 0x00700070u) << 5u));
    const half2 h26 = as_type<half2>(((w & 0x08000800u) << 4u) | ((w & 0x07000700u) << 1u));
    const half2 h37 = as_type<half2>((w & 0x80008000u) | ((w & 0x70007000u) >> 3u));
    return dot(xe[0], float4(float2(h04), float2(h15)))
         + dot(xe[1], float4(float2(h26), float2(h37)));
}

static inline float t1_nvfp4_scale_byte(uint d) {
    const uint b7 = d == 0x7fu ? 0u : d & 0x7fu;
    return float(as_type<half>(ushort(b7 << 7u))) * 128.0f;
}

static inline float t1_nvfp4_apply_scale(float dot16, float ue4m3, float row_s2) {
#pragma METAL fp math_mode(safe)
    const uint bits = as_type<uint>(ue4m3 * row_s2);
    const float sc = as_type<float>((bits & 0x7f800000u) == 0u ? bits & 0x80000000u : bits);
    return dot16 * (sc * 32768.0f);
}

static inline float t1_nvfp4_dot16(uint q0, uint q1, uint d, float row_s2, const thread float4* xe) {
    const float dot16 = t1_nvfp4_word_dot(q0, xe) + t1_nvfp4_word_dot(q1, xe + 2);
    return t1_nvfp4_apply_scale(dot16, t1_nvfp4_scale_byte(d), row_s2);
}

static inline float t1_nvfp4_row_dot(
    device const uint* qs, device const uint* mt, uint sub16, const thread float4* xe
) {
    const packed_uint2 q = *reinterpret_cast<device const packed_uint2*>(qs + ulong(sub16) * 2ul);
    const uint d = (mt[1ul + ulong(sub16 >> 2u)] >> ((sub16 & 3u) << 3u)) & 0xffu;
    return t1_nvfp4_dot16(q.x, q.y, d, as_type<float>(mt[0]), xe);
}

template <typename T, uint NR, uint NSG, bool ADD_RES>
static inline void t1_nvfp4_qmv_body(
    device const T*          A,
    device const uint*       QS,
    device const uint*       MT,
    device T*                C,
    device const T*          RES,
    constant T1GgufParams&   p,
    uint3                    tg,
    uint                     sg_id,
    uint                     lane
) {
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint n_sub16 = p.k >> 4u;
    const ulong q_row_w = ulong(p.k >> 3u);
    const ulong m_row_w = 1ul + ulong(p.k >> 6u);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;
    if (n_base + NR <= p.n) {
        device const uint* qs_base = QS + ulong(n_base) * q_row_w;
        device const uint* mt_base = MT + ulong(n_base) * m_row_w;
        for (uint sub16 = lane; sub16 < n_sub16; sub16 += 32u) {
            float4 xe[4];
            t1_nvfp4_load_x<T>(a4 + ulong(sub16) * 4ul, xe);
            device const uint* qs = qs_base;
            device const uint* mt = mt_base;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc[r] += t1_nvfp4_row_dot(qs, mt, sub16, xe);
                qs += q_row_w;
                mt += m_row_w;
            }
        }
    } else {
        for (uint sub16 = lane; sub16 < n_sub16; sub16 += 32u) {
            float4 xe[4];
            t1_nvfp4_load_x<T>(a4 + ulong(sub16) * 4ul, xe);
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const ulong row = ulong(min(n_base + r, p.n - 1u));
                acc[r] += t1_nvfp4_row_dot(QS + row * q_row_w, MT + row * m_row_w, sub16, xe);
            }
        }
    }
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) {
            const ulong idx = ulong(b) * p.n + n_base + r;
            C[idx] = ADD_RES ? t1_matmul_add_store<T>(s, RES[idx]) : t1_from_f32<T>(s);
        }
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_nvfp4_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_nvfp4_qmv_body<T, NR, NSG, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_nvfp4_qmv_add(
    device const T*          A   [[buffer(0)]],
    device const uint*       QS  [[buffer(1)]],
    device const uint*       MT  [[buffer(2)]],
    device T*                C   [[buffer(3)]],
    constant T1GgufParams&   p   [[buffer(4)]],
    device const T*          RES [[buffer(5)]],
    uint3                    tg  [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_nvfp4_qmv_body<T, NR, NSG, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` are gate,
// rows `p.n..2 * p.n` are up (each carries its own per-row `row_scale_2` in `MT[row * m_row_w]`).
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_nvfp4_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint n_sub16 = p.k >> 4u;
    const ulong q_row_w = ulong(p.k >> 3u);
    const ulong m_row_w = 1ul + ulong(p.k >> 6u);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint sub16 = lane; sub16 < n_sub16; sub16 += 32u) {
        float4 xe[4];
        t1_nvfp4_load_x<T>(a4 + ulong(sub16) * 4ul, xe);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong gate = ulong(min(n_base + r, p.n - 1u));
            const ulong up = gate + ulong(p.n);
            acc_g[r] += t1_nvfp4_row_dot(QS + gate * q_row_w, MT + gate * m_row_w, sub16, xe);
            acc_u[r] += t1_nvfp4_row_dot(QS + up * q_row_w, MT + up * m_row_w, sub16, xe);
        }
    }
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < p.n) {
            float act;
            if (p.m != 0u) {
                const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
            } else {
                act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
            }
            C[ulong(b) * p.n + col] = t1_from_f32<T>(act * u);
        }
    }
}

#define RX_T1_NVFP4_INST(KIND, NR, NSG, DTAG, DTYPE)                                               \
    template [[host_name("t1_gguf_nvfp4_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                  \
    [[kernel]] void t1_nvfp4_##KIND<DTYPE, NR, NSG>(                                               \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_NVFP4_QMV_DT(NR, NSG)                                                                \
    RX_T1_NVFP4_INST(qmv, NR, NSG, f32, float)                                                     \
    RX_T1_NVFP4_INST(qmv, NR, NSG, f16, half)                                                      \
    RX_T1_NVFP4_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_NVFP4_ACT_DT(NR, NSG)                                                                \
    RX_T1_NVFP4_INST(act, NR, NSG, f32, float)                                                     \
    RX_T1_NVFP4_INST(act, NR, NSG, f16, half)                                                      \
    RX_T1_NVFP4_INST(act, NR, NSG, bf16, bfloat)

#define RX_T1_NVFP4_ADD_INST(NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_nvfp4_qmv_add_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_nvfp4_qmv_add<DTYPE, NR, NSG>(                                              \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);

#define RX_T1_NVFP4_QMV_ADD_DT(NR, NSG)                                                            \
    RX_T1_NVFP4_ADD_INST(NR, NSG, f32, float)                                                      \
    RX_T1_NVFP4_ADD_INST(NR, NSG, f16, half)                                                       \
    RX_T1_NVFP4_ADD_INST(NR, NSG, bf16, bfloat)

// Schedules selected by `nvfp4_schedule` (`eval/fast_quant.rs`)
RX_T1_NVFP4_QMV_DT(2, 2)
RX_T1_NVFP4_QMV_ADD_DT(2, 2)
RX_T1_NVFP4_QMV_DT(4, 2)
RX_T1_NVFP4_QMV_ADD_DT(4, 2)
RX_T1_NVFP4_QMV_DT(3, 4)
RX_T1_NVFP4_QMV_ADD_DT(3, 4)
RX_T1_NVFP4_ACT_DT(2, 4)
