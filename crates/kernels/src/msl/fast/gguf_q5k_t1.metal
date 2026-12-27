// Tier T1 Q5_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the verbatim interleaved rows of `reference::gguf` (one u32 array per row: per 256-element
// super-block 44 words = 176 bytes, the 4 header words `[d | dmin << 16, s0, s1, s2]`, 8 verbatim
// `qh` words (`qh[32]`: bit `s` of byte `l` is the 5th bit of element `32*s + l`), then 32 verbatim
// `qs` words in Q4_K nibble order; bound as both QS and META). Lane `l` (`j = l & 7`) owns byte
// group `4*j..4*j+3` across all 8 sub-blocks of super-block `l >> 3` (32 weights/lane, 100% coalesced
// `qh`, `qs`, and `x` loads, 8-lane `simd_shuffle` header share via `t1_q5k_row_dot_8lane`, single
// fused `sb` loop in `t1_q5k_act`); each element evaluates `fma(q, d1, -m1)` before `dot` (avoiding
// massive-activation cancellation on zero weights).
// Not the exact tier: the f32 sums reassociate the 256-element chains of the T2 kernel.

// The lane's 32 activations: 4 contiguous elements (`float4`) from each of the 8 sub-blocks of
// super-block `sb` at byte group `j = lane & 7` (8 coalesced `vec<T, 4>` loads across lanes `0..7`).
template <typename T>
static inline void t1_q5k_load_x(
    device const vec<T, 4>* a4,
    uint sb,
    uint j,
    thread float4 (&x)[8]
) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j));
    _Pragma("unroll") for (uint s = 0u; s < 8u; ++s) {
        x[s] = float4(xp[s * 8u]);
    }
}

template <typename T, uint NR, uint NSG, bool ADD_RES>
static inline void t1_q5k_qmv_body(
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
    const ulong sb_stride = ulong(nsb) * 44ul;
    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;
    if (n_base + NR <= p.n) {
        device const uint* base = QS + ulong(n_base) * sb_stride;
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            t1_q5k_load_x<T>(a4, sb, j, x);
            device const uint* blk = base + ulong(sb) * 44ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc[r] += t1_q5k_row_dot_8lane(blk, lane, x);
                blk += sb_stride;
            }
        }
    } else {
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            t1_q5k_load_x<T>(a4, sb, j, x);
            const ulong sb_off = ulong(sb) * 44ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const ulong row_off = ulong(min(n_base + r, p.n - 1u)) * sb_stride + sb_off;
                acc[r] += t1_q5k_row_dot_8lane(QS + row_off, lane, x);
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
[[kernel]] void t1_q5k_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_q5k_qmv_body<T, NR, NSG, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q5k_qmv_add(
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
    t1_q5k_qmv_body<T, NR, NSG, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; single fused `sb` loop sharing `x[8]` across gate+up.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q5k_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    (void)MT;
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    const ulong sb_stride = ulong(nsb) * 44ul;
    const ulong row_stride_u = ulong(p.n) * sb_stride;
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    if (n_base + NR <= p.n) {
        device const uint* base = QS + ulong(n_base) * sb_stride;
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            t1_q5k_load_x<T>(a4, sb, j, x);
            device const uint* g_blk = base + ulong(sb) * 44ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc_g[r] += t1_q5k_row_dot_8lane(g_blk, lane, x);
                acc_u[r] += t1_q5k_row_dot_8lane(g_blk + row_stride_u, lane, x);
                g_blk += sb_stride;
            }
        }
    } else {
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            t1_q5k_load_x<T>(a4, sb, j, x);
            const ulong sb_off = ulong(sb) * 44ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                device const uint* g_blk = QS + ulong(min(n_base + r, p.n - 1u)) * sb_stride + sb_off;
                acc_g[r] += t1_q5k_row_dot_8lane(g_blk, lane, x);
                acc_u[r] += t1_q5k_row_dot_8lane(g_blk + row_stride_u, lane, x);
            }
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


#define RX_T1_Q5K_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q5k_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q5k_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q5K_ADD_INST(NR, NSG, DTAG, DTYPE)                                                   \
    template [[host_name("t1_gguf_q5k_qmv_add_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_q5k_qmv_add<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);

#define RX_T1_Q5K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q5K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q5K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q5K_INST(qmv, NR, NSG, bf16, bfloat)                                                     \
    RX_T1_Q5K_ADD_INST(NR, NSG, f32, float)                                                        \
    RX_T1_Q5K_ADD_INST(NR, NSG, f16, half)                                                         \
    RX_T1_Q5K_ADD_INST(NR, NSG, bf16, bfloat)

#define RX_T1_Q5K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q5K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q5K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q5K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q5k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q5K_QMV_DT(2, 2)
RX_T1_Q5K_ACT_DT(2, 2)
