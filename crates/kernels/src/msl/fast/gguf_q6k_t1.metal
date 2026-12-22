// Tier T1 Q6_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the verbatim 210-byte / 105-ushort super-blocks of `reference::gguf` (one F16 raw-16-bit-carrier
// array per row: `ql[0..64]`, `qh[64..96]`, `scales[96..104]`, `d[104]`; bound as both QS and META).
//   - Quarter-per-lane zero-shuffle schedule: lane `j = lane & 7` owns half `h = j >> 2` and
//     8-element group `l_grp = j & 3` across all 4 quarters `{0, 32, 64, 96}` (32 elements/lane,
//     8 lanes/super-block, 4 super-blocks/simdgroup). Each row loads `ql_c0`, `ql_c1`, `qh`, and
//     `scales` via 2-byte-aligned `packed_ushort4` plus `d` (210 B/super-block, zero overlap, zero
//     `simd_shuffle`).
//   - Per 8-element quarter slice a row computes `sum((q - 32) * x)` using unsigned byte assembly
//     with offset -32 before multiplication (avoiding cancellation on `q = 32` zero weights), then
//     combines all 4 quarters with their int8 scales and f16 `d`.
//   - NR rows per simdgroup reuse the 8 `float4` activation registers; NSG simdgroups per threadgroup.
// Not the exact tier: the f32 sums regroup the per-element `d * sc * (q - 32)` of the T2 kernel.

// One row's contribution of the lane's 32 elements (8 elements x 4 quarters in half `h`).
static inline float t1_q6k_row_dot(device const ushort* blk, uint j, const thread float4 (&xe)[4][2]) {
    const uint h = j >> 2;
    const uint l_grp = j & 3u;
    const uint l_shift = (l_grp >> 1) << 3; // 0 for l0 in {0, 8}, 8 for l0 in {16, 24}

    const uint2 qh = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(blk + 64u + h * 16u + l_grp * 4u)));
    const packed_ushort4 sc = *reinterpret_cast<device const packed_ushort4*>(blk + 96u + h * 4u);

    const uint2 ql0 = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(blk + h * 32u + l_grp * 4u)));
    const float4 q0a = float4(as_type<uchar4>((ql0.x & 0x0f0f0f0fu) | ((qh.x & 0x03030303u) << 4))) - 32.0f;
    const float4 q0b = float4(as_type<uchar4>((ql0.y & 0x0f0f0f0fu) | ((qh.y & 0x03030303u) << 4))) - 32.0f;
    const float v0 = dot(xe[0][0], q0a) + dot(xe[0][1], q0b);

    const float4 q2a = float4(as_type<uchar4>(((ql0.x >> 4) & 0x0f0f0f0fu) | (qh.x & 0x30303030u))) - 32.0f;
    const float4 q2b = float4(as_type<uchar4>(((ql0.y >> 4) & 0x0f0f0f0fu) | (qh.y & 0x30303030u))) - 32.0f;
    const float v2 = dot(xe[2][0], q2a) + dot(xe[2][1], q2b);

    const float s0 = float(as_type<char>(uchar((sc[0] >> l_shift) & 0xffu)));
    const float s2 = float(as_type<char>(uchar((sc[2] >> l_shift) & 0xffu)));
    const float acc = fma(s0, v0, s2 * v2);

    const uint2 ql1 = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(blk + h * 32u + 16u + l_grp * 4u)));
    const float4 q1a = float4(as_type<uchar4>((ql1.x & 0x0f0f0f0fu) | ((qh.x & 0x0c0c0c0cu) << 2))) - 32.0f;
    const float4 q1b = float4(as_type<uchar4>((ql1.y & 0x0f0f0f0fu) | ((qh.y & 0x0c0c0c0cu) << 2))) - 32.0f;
    const float v1 = dot(xe[1][0], q1a) + dot(xe[1][1], q1b);

    const float4 q3a = float4(as_type<uchar4>(((ql1.x >> 4) & 0x0f0f0f0fu) | ((qh.x >> 2) & 0x30303030u))) - 32.0f;
    const float4 q3b = float4(as_type<uchar4>(((ql1.y >> 4) & 0x0f0f0f0fu) | ((qh.y >> 2) & 0x30303030u))) - 32.0f;
    const float v3 = dot(xe[3][0], q3a) + dot(xe[3][1], q3b);

    const float s1 = float(as_type<char>(uchar((sc[1] >> l_shift) & 0xffu)));
    const float s3 = float(as_type<char>(uchar((sc[3] >> l_shift) & 0xffu)));
    const float d = float(as_type<half>(blk[104u]));
    return d * fma(s1, v1, fma(s3, v3, acc));
}

// The lane's 32 activations: 8 elements from each of the 4 quarters in half `h = j >> 2`.
template <typename T>
static inline void t1_q6k_load_x(device const vec<T, 4>* a4, uint sb, uint j, thread float4 (&xe)[4][2]) {
    const uint h = j >> 2;
    const uint l_grp = j & 3u;
    device const vec<T, 4>* base = a4 + (ulong(sb) * 64ul + ulong(h * 32u + l_grp * 2u));
    _Pragma("unroll") for (uint t = 0u; t < 4u; ++t) {
        xe[t][0] = float4(base[t * 8u]);
        xe[t][1] = float4(base[t * 8u + 1u]);
    }
}

template <typename T, uint NR, uint NSG, bool ADD_RES>
static inline void t1_q6k_qmv_body(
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
    (void)MT;
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    device const ushort* qs16 = reinterpret_cast<device const ushort*>(QS);
    device const ushort* rows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        rows[r] = qs16 + ulong(min(n_base + r, p.n - 1u)) * (ulong(nsb) * 105ul);
    }
    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 xe[4][2];
        t1_q6k_load_x<T>(a4, sb, j, xe);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] += t1_q6k_row_dot(rows[r] + ulong(sb) * 105ul, j, xe);
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) {
            const ulong idx = ulong(b) * p.n + n_base + r;
            C[idx] = ADD_RES ? t1_matmul_add_store<T>(s, RES[idx]) : t1_from_f32<T>(s);
        }
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q6k_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_q6k_qmv_body<T, NR, NSG, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q6k_qmv_add(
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
    t1_q6k_qmv_body<T, NR, NSG, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; as `t1_gguf_qmv_act` with the Q6_K row schedule.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q6k_act(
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
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    device const ushort* qs16 = reinterpret_cast<device const ushort*>(QS);
    const ulong sb_stride = ulong(nsb) * 105ul;
    const ulong row_stride_u = ulong(p.n) * sb_stride;
    device const ushort* g_rows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const ulong row = ulong(min(n_base + r, p.n - 1u));
        g_rows[r] = qs16 + row * sb_stride;
    }
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 xe[4][2];
        t1_q6k_load_x<T>(a4, sb, j, xe);
        const ulong sb_off = ulong(sb) * 105ul;
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            device const ushort* g_blk = g_rows[r] + sb_off;
            acc_g[r] += t1_q6k_row_dot(g_blk, j, xe);
            acc_u[r] += t1_q6k_row_dot(g_blk + row_stride_u, j, xe);
        }
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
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

#define RX_T1_Q6K_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q6k_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q6k_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q6K_ADD_INST(NR, NSG, DTAG, DTYPE)                                                   \
    template [[host_name("t1_gguf_q6k_qmv_add_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_q6k_qmv_add<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);

#define RX_T1_Q6K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q6K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q6K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q6K_INST(qmv, NR, NSG, bf16, bfloat)                                                     \
    RX_T1_Q6K_ADD_INST(NR, NSG, f32, float)                                                        \
    RX_T1_Q6K_ADD_INST(NR, NSG, f16, half)                                                         \
    RX_T1_Q6K_ADD_INST(NR, NSG, bf16, bfloat)

#define RX_T1_Q6K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q6K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q6K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q6K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q6k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q6K_QMV_DT(2, 2)
RX_T1_Q6K_ACT_DT(2, 4)
