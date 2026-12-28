// Tier T1 Q8_0 matvec for M == 1 decode (`ExecMode::Fast`, contiguous 4-aligned activations) over
// verbatim interleaved rows of `reference::gguf` (`QS: F16/U16 [N, 17 * (K/32)]`, 34 bytes per
// 32-weight block: `d` (`half` at `bp[0]`) followed by 32 signed `i8` weights in `bp[1..17]`).
//   - Lane `l` (`0..31`) owns 32-weight blocks `blk = lane, lane + 32, ...`: streams `float4 x[4]`
//     for each 16-weight half into registers and reuses across `NR` rows (`2 * NR` rows in `act`)
//     for 0 register spills across all schedules.
//   - Per 16-weight half: two 2-byte-aligned `packed_ushort4` loads (16 `i8` weights) + `bp[0]`
//     `half` scale `d`, pre-scaling `float4(as_type<char4>(q.i)) * d` in `math_mode(safe)` BEFORE
//     `dot` with `x` so large finite activations never overflow on unscaled `q * x`.
//   - NR rows per simdgroup, NSG simdgroups per threadgroup (`0` B threadgroup SRAM, `0` barriers).
// Not the exact tier: regroups per-16-weight pre-scaled dots across a 32-lane fixed `simd_sum`.

template <typename T>
static inline void t1_q80_load_x4(device const vec<T, 4>* xp, thread float4 (&x)[4]) {
    x[0] = float4(xp[0]);
    x[1] = float4(xp[1]);
    x[2] = float4(xp[2]);
    x[3] = float4(xp[3]);
}

static inline float t1_q80_half_dot(device const ushort* qp, float d, const thread float4 (&x)[4]) {
#pragma METAL fp math_mode(safe)
    const uint2 lo = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(qp)));
    const uint2 hi = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(qp + 4u)));
    return dot(x[0], float4(as_type<char4>(lo.x)) * d)
         + dot(x[1], float4(as_type<char4>(lo.y)) * d)
         + dot(x[2], float4(as_type<char4>(hi.x)) * d)
         + dot(x[3], float4(as_type<char4>(hi.y)) * d);
}

template <typename T, uint NR, uint NSG, bool ADD_RES>
static inline void t1_q80_qmv_body(
    device const T*          A,
    device const uint*       QS,
    device const uint*,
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
    const uint nb = p.k >> 5u;
    const ulong row_u16 = ulong(nb) * 17ul;
    device const ushort* q16 = reinterpret_cast<device const ushort*>(QS);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;
    for (uint blk = lane; blk < nb; blk += 32u) {
        device const vec<T, 4>* xp = a4 + ulong(blk) * 8ul;
        const ulong bo = ulong(blk) * 17ul;
        float4 x[4];
        t1_q80_load_x4<T>(xp, x);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong row = ulong(min(n_base + r, p.n - 1u));
            device const ushort* bp = q16 + row * row_u16 + bo;
            acc[r] += t1_q80_half_dot(bp + 1u, float(as_type<half>(bp[0])), x);
        }
        t1_q80_load_x4<T>(xp + 4u, x);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong row = ulong(min(n_base + r, p.n - 1u));
            device const ushort* bp = q16 + row * row_u16 + bo;
            acc[r] += t1_q80_half_dot(bp + 9u, float(as_type<half>(bp[0])), x);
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
[[kernel]] void t1_q80_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_q80_qmv_body<T, NR, NSG, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q80_qmv_add(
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
    t1_q80_qmv_body<T, NR, NSG, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` are gate,
// rows `p.n..2 * p.n` are up.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q80_act(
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
    const uint nhb = p.k >> 4u;
    const ulong row_u16 = ulong(p.k >> 5u) * 17ul;
    device const ushort* q16 = reinterpret_cast<device const ushort*>(QS);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint hb = lane; hb < nhb; hb += 32u) {
        const ulong qb = ulong(hb) * 4ul;
        const ulong bo = ulong(hb >> 1u) * 17ul;
        const uint half_off = 1u + ((hb & 1u) << 3u);
        float4 x[4];
        t1_q80_load_x4<T>(a4 + qb, x);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong row = ulong(min(n_base + r, p.n - 1u));
            const ulong row_u = row + ulong(p.n);
            device const ushort* bpg = q16 + row * row_u16 + bo;
            acc_g[r] += t1_q80_half_dot(bpg + half_off, float(as_type<half>(bpg[0])), x);
            device const ushort* bpu = q16 + row_u * row_u16 + bo;
            acc_u[r] += t1_q80_half_dot(bpu + half_off, float(as_type<half>(bpu[0])), x);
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

#define RX_T1_Q80_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q80_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q80_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q80_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q80_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q80_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q80_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_Q80_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q80_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q80_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q80_INST(act, NR, NSG, bf16, bfloat)

#define RX_T1_Q80_ADD_INST(NR, NSG, DTAG, DTYPE)                                                   \
    template [[host_name("t1_gguf_q80_qmv_add_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_q80_qmv_add<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);

#define RX_T1_Q80_QMV_ADD_DT(NR, NSG)                                                              \
    RX_T1_Q80_ADD_INST(NR, NSG, f32, float)                                                        \
    RX_T1_Q80_ADD_INST(NR, NSG, f16, half)                                                         \
    RX_T1_Q80_ADD_INST(NR, NSG, bf16, bfloat)

// Schedules selected by `q80_schedule` (`eval/fast_quant.rs`)
RX_T1_Q80_QMV_DT(2, 2)
RX_T1_Q80_QMV_ADD_DT(2, 2)
RX_T1_Q80_QMV_DT(4, 2)
RX_T1_Q80_QMV_ADD_DT(4, 2)
RX_T1_Q80_QMV_DT(3, 4)
RX_T1_Q80_QMV_ADD_DT(3, 4)
RX_T1_Q80_ACT_DT(2, 4)
