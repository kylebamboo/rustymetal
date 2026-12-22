// Tier T1 coalesced 32-lane Q4_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`,
// contiguous 16-byte-aligned activations) over the verbatim interleaved rows of `reference::gguf`
// (one `u32` array per row: per 256-element super-block the 4 header words `[d | dmin << 16, s0, s1, s2]`,
// then the 32 quant words, 144 bytes = 36 words; the array is bound as both QS and META).
//   - All 32 lanes of a simdgroup cooperate on one 256-element super-block `kb = 0..nsb` in ascending
//     order (`chunk = lane >> 3`, `sub = lane & 7`): lane `l` loads one 4-byte quant word
//     `*(device const uint*)(blk + 4u + lane)` (coalesced 128 B across the simdgroup, max byte 143 < 144)
//     and broadcasts the 4-byte-aligned header via `packed_uint4` (branchless uniform scale/min unpack).
//   - Activations occupy 10 VGPRs (`float4 x_lo, x_hi`, pairwise `x_sum_lo, x_sum_hi`), reused across
//     all `NR` rows per simdgroup (`NSG = 2` simdgroups per threadgroup).
//   - Localized per-super-block regrouped formula (`docs/fp-contract/fast_q4k.md`): pairwise 4-elem
//     `dot_lo/dot_hi` and `x_sum_lo/x_sum_hi`, `c_l = d*(sc0*dot_lo + sc1*dot_hi) - dmin*(mn0*x_sum_lo + mn1*x_sum_hi)`
//     in `f32` (never hoisted or folded across `kb`), fixed 32-lane `simd_sum`, single `t1_from_f32<T>`.
// Not the exact tier: bounded within `|Δ_row| <= 4 * 2^-23 * ΣM_g` against T2 Exact.

#ifndef RX_T1_Q4K_HELPERS_H
#define RX_T1_Q4K_HELPERS_H

// Load the lane's 8 activations (4 low-nibble + 4 high-nibble elements of chunk `chunk`, group `sub`)
// and their pairwise 4-element sums into 10 VGPRs, reused across all `NR` output rows.
template <typename T>
static inline void t1_q4k_load_x(
    device const vec<T, 4>* a4,
    uint kb,
    uint chunk,
    uint sub,
    thread float4& x_lo,
    thread float4& x_hi,
    thread float& x_sum_lo,
    thread float& x_sum_hi
) {
    const ulong base = ulong(kb) * 64ul + ulong(chunk) * 16ul + ulong(sub);
    x_lo = float4(a4[base]);
    x_hi = float4(a4[base + 8ul]);
    x_sum_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
    x_sum_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);
}

// One row's localized per-super-block contribution for lane `lane` (`chunk = lane >> 3`, `sub = lane & 7`).
// Uses 4-byte-aligned quant and `packed_uint4` header loads (max offset 143 < 144 bytes) with
// branchless simdgroup-uniform scale/min unpacking.
static inline float t1_q4k_row_dot(
    device const uint* blk,
    uint lane,
    bool hi_chunk,
    uint sc_sh,
    float4 x_lo,
    float4 x_hi,
    float x_sum_lo,
    float x_sum_hi
) {
    const uint q = *(device const uint*)(blk + 4u + lane);
    const packed_uint4 hdr = *reinterpret_cast<device const packed_uint4*>(blk);
    const half2 dd = as_type<half2>(hdr.x);
    const uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    const uint sc_lo = s0 & 0x3f3f3f3fu;
    const uint mn_lo = s1 & 0x3f3f3f3fu;
    const uint sc_hi = (s2 & 0x0f0f0f0fu) | ((s0 & 0xc0c0c0c0u) >> 2u);
    const uint mn_hi = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 & 0xc0c0c0c0u) >> 2u);
    const ushort sc_pair = ushort((hi_chunk ? sc_hi : sc_lo) >> sc_sh);
    const ushort mn_pair = ushort((hi_chunk ? mn_hi : mn_lo) >> sc_sh);
    const float2 sc = float2(as_type<uchar2>(sc_pair));
    const float2 mn = float2(as_type<uchar2>(mn_pair));
    const float4 q_lo = float4(as_type<uchar4>(q & 0x0f0f0f0fu));
    const float4 q_hi = float4(as_type<uchar4>((q >> 4u) & 0x0f0f0f0fu));
    const float dot_lo = (q_lo.x * x_lo.x + q_lo.y * x_lo.y) + (q_lo.z * x_lo.z + q_lo.w * x_lo.w);
    const float dot_hi = (q_hi.x * x_hi.x + q_hi.y * x_hi.y) + (q_hi.z * x_hi.z + q_hi.w * x_hi.w);
    const float d = float(dd.x);
    const float dmin = float(dd.y);
    return d * (sc.x * dot_lo + sc.y * dot_hi)
         - dmin * (mn.x * x_sum_lo + mn.y * x_sum_hi);
}

#endif // RX_T1_Q4K_HELPERS_H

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
    (void)MT;
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nsb = p.k >> 8;
    const uint chunk = lane >> 3;
    const uint sub = lane & 7u;
    const bool hi_chunk = (chunk >= 2u);
    const uint sc_sh = (chunk & 1u) << 4;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    const ulong sb_stride = ulong(nsb) * 36ul;
    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;
    if (n_base + NR <= p.n) {
        device const uint* base = QS + ulong(n_base) * sb_stride;
        for (uint kb = 0u; kb < nsb; ++kb) {
            float4 x_lo, x_hi;
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, kb, chunk, sub, x_lo, x_hi, x_sum_lo, x_sum_hi);
            device const uint* blk = base + ulong(kb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc[r] += t1_q4k_row_dot(blk, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
                blk += sb_stride;
            }
        }
    } else {
        for (uint kb = 0u; kb < nsb; ++kb) {
            float4 x_lo, x_hi;
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, kb, chunk, sub, x_lo, x_hi, x_sum_lo, x_sum_hi);
            const ulong kb_off = ulong(kb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const ulong row_off = ulong(min(n_base + r, p.n - 1u)) * sb_stride + kb_off;
                acc[r] += t1_q4k_row_dot(QS + row_off, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
            }
        }
    }
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) C[ulong(b) * p.n + n_base + r] = t1_from_f32<T>(s);
    }
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; uses `g_rows[NR] + row_stride_u` (and uniform
// `blk += sb_stride` on interior tiles) to keep VGPR pressure minimal.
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
    const uint chunk = lane >> 3;
    const uint sub = lane & 7u;
    const bool hi_chunk = (chunk >= 2u);
    const uint sc_sh = (chunk & 1u) << 4;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    const ulong sb_stride = ulong(nsb) * 36ul;
    const ulong row_stride_u = ulong(p.n) * sb_stride;
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    if (n_base + NR <= p.n) {
        device const uint* base = QS + ulong(n_base) * sb_stride;
        for (uint kb = 0u; kb < nsb; ++kb) {
            float4 x_lo, x_hi;
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, kb, chunk, sub, x_lo, x_hi, x_sum_lo, x_sum_hi);
            device const uint* g_blk = base + ulong(kb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc_g[r] += t1_q4k_row_dot(g_blk, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(g_blk + row_stride_u, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
                g_blk += sb_stride;
            }
        }
    } else {
        device const uint* g_rows[NR];
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            g_rows[r] = QS + ulong(min(n_base + r, p.n - 1u)) * sb_stride;
        }
        for (uint kb = 0u; kb < nsb; ++kb) {
            float4 x_lo, x_hi;
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, kb, chunk, sub, x_lo, x_hi, x_sum_lo, x_sum_hi);
            const ulong kb_off = ulong(kb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                device const uint* g_blk = g_rows[r] + kb_off;
                acc_g[r] += t1_q4k_row_dot(g_blk, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(g_blk + row_stride_u, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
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

#define RX_T1_Q4K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q4K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q4K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q4K_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_Q4K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q4K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q4K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q4K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q4k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q4K_QMV_DT(4, 2)
RX_T1_Q4K_QMV_DT(6, 2)
RX_T1_Q4K_QMV_DT(8, 2)
RX_T1_Q4K_ACT_DT(4, 2)
