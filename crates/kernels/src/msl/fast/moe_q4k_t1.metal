// Tier T1 coalesced 32-lane Q4_K MoE GGUF QMV (`ExecMode::Fast`, unbucketed decode `rows < 32`,
// `K % 256 == 0`, 16-byte-aligned contiguous activation rows, 4-byte-aligned QS, `aux` in `{0, 1}`):
//   - `t1_moe_gguf_q4k_qmv_nr4_sg2_<dt>`: gathered Q4_K expert matvec (`NR = 4, NSG = 2`, 64 threads,
//     8 columns/TG; optional expert bias when `P.aux == 1`).
//   - `t1_moe_gguf_q4k_act_nr4_sg2_<dt>`: fused `gate + up + SwiGLU (P.aux == 0) | GeGLU (P.aux == 1)`
//     (`NR = 4, NSG = 2`, 64 threads, 8 columns/TG).
// Mirrors the pinned numerical sequence of `gguf_q4k_t1.metal` (`docs/fp-contract/fast_q4k.md`) for
// 0-ULP dense-vs-MoE invariance on matching rows.

#ifndef RX_T1_Q4K_HELPERS_H
#define RX_T1_Q4K_HELPERS_H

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
[[kernel]] void t1_moe_q4k_qmv(
    device const T*             X    [[buffer(0)]],
    device const uint*          QS   [[buffer(1)]],
    device const uint*          MT   [[buffer(2)]],
    device const T*             BIAS [[buffer(3)]],
    device T*                   Y    [[buffer(4)]],
    constant T1MoeGatherParams& P    [[buffer(5)]],
    device const uint*          IDX  [[buffer(6)]],
    uint3                       tg   [[threadgroup_position_in_grid]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane  [[thread_index_in_simdgroup]]
) {
    (void)MT;
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint row = tg.y;
    const uint rows = P.t * P.kk;
    if (n_base >= P.n || row >= rows) return;

    const uint e = IDX[P.idx_off + row];
    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u);
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const uint nsb = P.k >> 8;
    const uint chunk = lane >> 3;
    const uint sub = lane & 7u;
    const bool hi_chunk = (chunk >= 2u);
    const uint sc_sh = (chunk & 1u) << 4;
    const ulong sb_stride = ulong(nsb) * 36ul;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(X + x_row);

    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;

    if (n_base + NR <= P.n) {
        device const uint* base = QS + (e_col_base + ulong(n_base)) * sb_stride;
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
                const ulong wrow_off = (e_col_base + ulong(min(n_base + r, P.n - 1u))) * sb_stride + kb_off;
                acc[r] += t1_q4k_row_dot(QS + wrow_off, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
            }
        }
    }

    const bool has_bias = (P.aux != 0u);
    const ulong b_base = has_bias ? (ulong(e) * P.n) : 0ul;
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        float sum = simd_sum(acc[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < P.n) {
            if (has_bias) sum += t1_to_f32(BIAS[b_base + col]);
            Y[ulong(row) * P.n + col] = t1_from_f32<T>(sum);
        }
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_moe_q4k_act(
    device const T*             X    [[buffer(0)]],
    device const uint*          G_QS [[buffer(1)]],
    device const uint*          G_MT [[buffer(2)]],
    device const uint*          U_QS [[buffer(3)]],
    device const uint*          U_MT [[buffer(4)]],
    device T*                   Y    [[buffer(5)]],
    constant T1MoeGatherParams& P    [[buffer(6)]],
    device const uint*          IDX  [[buffer(7)]],
    uint3                       tg   [[threadgroup_position_in_grid]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane  [[thread_index_in_simdgroup]]
) {
    (void)G_MT;
    (void)U_MT;
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint row = tg.y;
    const uint rows = P.t * P.kk;
    if (n_base >= P.n || row >= rows) return;

    const uint e = IDX[P.idx_off + row];
    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u);
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const uint nsb = P.k >> 8;
    const uint chunk = lane >> 3;
    const uint sub = lane & 7u;
    const bool hi_chunk = (chunk >= 2u);
    const uint sc_sh = (chunk & 1u) << 4;
    const ulong sb_stride = ulong(nsb) * 36ul;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(X + x_row);

    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    if (n_base + NR <= P.n) {
        const ulong base_off = (e_col_base + ulong(n_base)) * sb_stride;
        device const uint* g_base = G_QS + base_off;
        device const uint* u_base = U_QS + base_off;
        for (uint kb = 0u; kb < nsb; ++kb) {
            float4 x_lo, x_hi;
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, kb, chunk, sub, x_lo, x_hi, x_sum_lo, x_sum_hi);
            const ulong kb_off = ulong(kb) * 36ul;
            device const uint* g_blk = g_base + kb_off;
            device const uint* u_blk = u_base + kb_off;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc_g[r] += t1_q4k_row_dot(g_blk, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(u_blk, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
                g_blk += sb_stride;
                u_blk += sb_stride;
            }
        }
    } else {
        for (uint kb = 0u; kb < nsb; ++kb) {
            float4 x_lo, x_hi;
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, kb, chunk, sub, x_lo, x_hi, x_sum_lo, x_sum_hi);
            const ulong kb_off = ulong(kb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const ulong wrow_off = (e_col_base + ulong(min(n_base + r, P.n - 1u))) * sb_stride + kb_off;
                acc_g[r] += t1_q4k_row_dot(G_QS + wrow_off, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(U_QS + wrow_off, lane, hi_chunk, sc_sh, x_lo, x_hi, x_sum_lo, x_sum_hi);
            }
        }
    }

    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < P.n) {
            float act;
            if (P.aux != 0u) {
                const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
            } else {
                act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
            }
            Y[ulong(row) * P.n + col] = t1_from_f32<T>(act * u);
        }
    }
}

#define RX_T1_MOE_Q4K_QMV_INST(NR, NSG, DTAG, DTYPE)                                               \
    template [[host_name("t1_moe_gguf_q4k_qmv_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_moe_q4k_qmv<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*, device const DTYPE*,          \
        device DTYPE*, constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);

#define RX_T1_MOE_Q4K_ACT_INST(NR, NSG, DTAG, DTYPE)                                               \
    template [[host_name("t1_moe_gguf_q4k_act_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_moe_q4k_act<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*,                               \
        device const uint*, device const uint*, device DTYPE*,                                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);

RX_T1_MOE_Q4K_QMV_INST(4, 2, f32, float)
RX_T1_MOE_Q4K_QMV_INST(4, 2, f16, half)
RX_T1_MOE_Q4K_QMV_INST(4, 2, bf16, bfloat)

RX_T1_MOE_Q4K_ACT_INST(4, 2, f32, float)
RX_T1_MOE_Q4K_ACT_INST(4, 2, f16, half)
RX_T1_MOE_Q4K_ACT_INST(4, 2, bf16, bfloat)
