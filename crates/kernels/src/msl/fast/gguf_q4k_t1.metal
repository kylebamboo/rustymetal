// Tier T1 Q4_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous
// 16-byte-aligned activations) over the verbatim interleaved rows of `reference::gguf`
// (one `u32` array per row: per 256-element super-block the 4 header words `[d | dmin << 16, s0, s1, s2]`,
// then the 32 quant words, 144 bytes = 36 words; the array is bound as both QS and META).
//   - 8 lanes per super-block (`sb = lane >> 3; sb < nsb; sb += 4u`, 4 SBs/iter, 32 elems/lane):
//     lane `l` owns half of one 64-element chunk (`j = lane & 7`, `c = j >> 1`, `h = j & 1`), issuing
//     one 16-byte `uint4` quant load (16 low-nibble + 16 high-nibble elements, max byte 143 < 144)
//     and one 16-byte `uint4` header load with branchless scale/min unpacking.
//   - `t1_q4k_load_x` loads `float4 x[8]` and precomputes pairwise 16-element sums `x_sum_lo/hi`
//     once per super-block, reused across all `NR` rows (and gate + up in `act`).
//   - Localized per-super-block regrouped formula (`docs/fp-contract/fast_q4k.md`): pairwise 16-elem
//     `dot_lo/dot_hi` and `x_sum_lo/x_sum_hi`, `c_l = d*(sc.x*dot_lo + sc.y*dot_hi) - dmin*(mn.x*x_sum_lo + mn.y*x_sum_hi)`
//     in `f32` (never hoisted or folded across `sb`), ascending `sb`, fixed 32-lane `simd_sum`,
//     single `t1_from_f32<T>`.
// Not the exact tier: bounded within `|Δ_row| <= 8 * 2^-23 * ΣM_g` against T2 Exact.

#ifndef RX_T1_Q4K_HELPERS_H
#define RX_T1_Q4K_HELPERS_H

static inline float t1_q4k_sum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

// The lane's 32 activations (16 low-nibble + 16 high-nibble elements of chunk `c = j >> 1`,
// half `h = j & 1`) and their pairwise 16-element sums, computed once per super-block and
// reused across all `NR` rows (and gate + up in `act`).
template <typename T>
static inline void t1_q4k_load_x(
    device const vec<T, 4>* a4,
    uint sb,
    uint j,
    thread float4 (&x)[8],
    thread float& x_sum_lo,
    thread float& x_sum_hi
) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j >> 1) * 16ul + ulong(j & 1u) * 4ul);
    _Pragma("unroll") for (uint i = 0u; i < 4u; ++i) {
        x[i] = float4(xp[i]);
        x[4u + i] = float4(xp[8u + i]);
    }
    x_sum_lo = (t1_q4k_sum4(x[0]) + t1_q4k_sum4(x[1])) + (t1_q4k_sum4(x[2]) + t1_q4k_sum4(x[3]));
    x_sum_hi = (t1_q4k_sum4(x[4]) + t1_q4k_sum4(x[5])) + (t1_q4k_sum4(x[6]) + t1_q4k_sum4(x[7]));
}

// One row's localized per-super-block contribution for the lane's 16-byte chunk half (`c = j >> 1`,
// `h = j & 1`): 16-byte `uint4` quant and header loads (max offset 143 < 144 bytes), 2-lane
// `simd_shuffle_xor(1)` scale/min header share (`h == 0` unpacks `sc`, `h == 1` unpacks `mn`; both
// lanes always share identical `sb` and `c` inside the loop), high-nibble `0xf0f0f0f0u` + exact
// `sc.y * 0.0625f` scaling (0-ULP identical to `(q >> 4) & 0x0f0f0f0fu`), and pairwise 16-element
// regrouped `f32` dots.
static inline float t1_q4k_row_dot(
    device const uint* blk,
    uint j,
    const thread float4 (&x)[8],
    float x_sum_lo,
    float x_sum_hi
) {
    const uint c = j >> 1;
    const uint h = j & 1u;
    const uint4 q = *reinterpret_cast<device const uint4*>(blk + 4u + c * 8u + h * 4u);
    const uint4 hdr = *reinterpret_cast<device const uint4*>(blk);
    const half2 dd = as_type<half2>(hdr.x);
    const uint s_base = (h != 0u) ? hdr.z : hdr.y;
    const uint s2 = (h != 0u) ? (hdr.w >> 4u) : hdr.w;
    const uint w = (c >= 2u) ? ((s2 & 0x0f0f0f0fu) | ((s_base & 0xc0c0c0c0u) >> 2u)) : (s_base & 0x3f3f3f3fu);
    const uint sc_sh = (c & 1u) << 4;
    const float2 mine = float2(as_type<uchar2>(ushort(w >> sc_sh)));
    const float2 other = simd_shuffle_xor(mine, 1u);
    const float2 sc = (h == 0u) ? mine : other;
    const float2 mn = (h == 0u) ? other : mine;
    const float dot_lo = (dot(x[0], float4(as_type<uchar4>(q.x & 0x0f0f0f0fu)))
                        + dot(x[1], float4(as_type<uchar4>(q.y & 0x0f0f0f0fu))))
                       + (dot(x[2], float4(as_type<uchar4>(q.z & 0x0f0f0f0fu)))
                        + dot(x[3], float4(as_type<uchar4>(q.w & 0x0f0f0f0fu))));
    const float dot_hi = (dot(x[4], float4(as_type<uchar4>(q.x & 0xf0f0f0f0u)))
                        + dot(x[5], float4(as_type<uchar4>(q.y & 0xf0f0f0f0u))))
                       + (dot(x[6], float4(as_type<uchar4>(q.z & 0xf0f0f0f0u)))
                        + dot(x[7], float4(as_type<uchar4>(q.w & 0xf0f0f0f0u))));
    const float d = float(dd.x);
    const float dmin = float(dd.y);
    return d * (sc.x * dot_lo + (sc.y * 0.0625f) * dot_hi)
         - dmin * (mn.x * x_sum_lo + mn.y * x_sum_hi);
}

#endif // RX_T1_Q4K_HELPERS_H

template <typename T, uint NR, uint NSG, bool ADD_RES>
static inline void t1_q4k_qmv_body(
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
    const ulong sb_stride = ulong(nsb) * 36ul;
    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;
    if (n_base + NR <= p.n) {
        device const uint* base = QS + ulong(n_base) * sb_stride;
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, sb, j, x, x_sum_lo, x_sum_hi);
            device const uint* blk = base + ulong(sb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc[r] += t1_q4k_row_dot(blk, j, x, x_sum_lo, x_sum_hi);
                blk += sb_stride;
            }
        }
    } else {
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, sb, j, x, x_sum_lo, x_sum_hi);
            const ulong sb_off = ulong(sb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const ulong row_off = ulong(min(n_base + r, p.n - 1u)) * sb_stride + sb_off;
                acc[r] += t1_q4k_row_dot(QS + row_off, j, x, x_sum_lo, x_sum_hi);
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
[[kernel]] void t1_q4k_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_q4k_qmv_body<T, NR, NSG, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q4k_qmv_add(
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
    t1_q4k_qmv_body<T, NR, NSG, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; uses `row_stride_u` to avoid holding `u_rows[NR]`.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q4k_act(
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
    const ulong sb_stride = ulong(nsb) * 36ul;
    const ulong row_stride_u = ulong(p.n) * sb_stride;
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    if (n_base + NR <= p.n) {
        device const uint* base = QS + ulong(n_base) * sb_stride;
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, sb, j, x, x_sum_lo, x_sum_hi);
            device const uint* g_blk = base + ulong(sb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc_g[r] += t1_q4k_row_dot(g_blk, j, x, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(g_blk + row_stride_u, j, x, x_sum_lo, x_sum_hi);
                g_blk += sb_stride;
            }
        }
    } else {
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, sb, j, x, x_sum_lo, x_sum_hi);
            const ulong sb_off = ulong(sb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                device const uint* g_blk = QS + ulong(min(n_base + r, p.n - 1u)) * sb_stride + sb_off;
                acc_g[r] += t1_q4k_row_dot(g_blk, j, x, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(g_blk + row_stride_u, j, x, x_sum_lo, x_sum_hi);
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

#define RX_T1_Q4K_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q4k_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q4k_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q4K_ADD_INST(NR, NSG, DTAG, DTYPE)                                                   \
    template [[host_name("t1_gguf_q4k_qmv_add_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_q4k_qmv_add<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);

#define RX_T1_Q4K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q4K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q4K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q4K_INST(qmv, NR, NSG, bf16, bfloat)                                                     \
    RX_T1_Q4K_ADD_INST(NR, NSG, f32, float)                                                        \
    RX_T1_Q4K_ADD_INST(NR, NSG, f16, half)                                                         \
    RX_T1_Q4K_ADD_INST(NR, NSG, bf16, bfloat)

#define RX_T1_Q4K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q4K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q4K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q4K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q4k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q4K_QMV_DT(2, 2)
RX_T1_Q4K_QMV_DT(4, 2)
RX_T1_Q4K_QMV_DT(6, 1)
RX_T1_Q4K_QMV_DT(6, 2)
RX_T1_Q4K_ACT_DT(4, 2)
