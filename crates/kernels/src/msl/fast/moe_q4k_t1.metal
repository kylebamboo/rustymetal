// Tier T1 8-lanes-per-super-block Q4_K MoE GGUF QMV (`ExecMode::Fast`, unbucketed decode
// `rows < 32`, `K % 256 == 0`, 16-byte-aligned contiguous activation rows, 16-byte-aligned QS,
// `aux` in `{0, 1}`):
//   - `t1_moe_gguf_q4k_qmv_nr{2,4}_sg2_<dt>`: gathered Q4_K expert matvec (`NR = 2, NSG = 2`,
//     64 threads, 4 columns/TG for `N < 2048`; `NR = 4, NSG = 2`, 64 threads, 8 columns/TG for
//     `N >= 2048`; optional expert bias when `P.aux == 1`).
//   - `t1_moe_gguf_q4k_act_nr4_sg2_<dt>`: fused `gate + up + SwiGLU (P.aux == 0) | GeGLU (P.aux == 1)`
//     (`NR = 4, NSG = 2`, 64 threads, 8 columns/TG).
// Mirrors the pinned numerical sequence of `gguf_q4k_t1.metal` (`docs/fp-contract/fast_q4k.md`) for
// 0-ULP dense-vs-MoE invariance on matching rows.

#ifndef RX_T1_Q4K_HELPERS_H
#define RX_T1_Q4K_HELPERS_H

static inline float t1_q4k_sum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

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
    const float dot_hi = (dot(x[4], float4(as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu)))
                        + dot(x[5], float4(as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu))))
                       + (dot(x[6], float4(as_type<uchar4>((q.z >> 4u) & 0x0f0f0f0fu)))
                        + dot(x[7], float4(as_type<uchar4>((q.w >> 4u) & 0x0f0f0f0fu))));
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
    const uint j = lane & 7u;
    const ulong sb_stride = ulong(nsb) * 36ul;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(X + x_row);

    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;

    if (n_base + NR <= P.n) {
        device const uint* base = QS + (e_col_base + ulong(n_base)) * sb_stride;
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
                const ulong wrow_off = (e_col_base + ulong(min(n_base + r, P.n - 1u))) * sb_stride + sb_off;
                acc[r] += t1_q4k_row_dot(QS + wrow_off, j, x, x_sum_lo, x_sum_hi);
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
    const uint j = lane & 7u;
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
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, sb, j, x, x_sum_lo, x_sum_hi);
            const ulong sb_off = ulong(sb) * 36ul;
            device const uint* g_blk = g_base + sb_off;
            device const uint* u_blk = u_base + sb_off;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc_g[r] += t1_q4k_row_dot(g_blk, j, x, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(u_blk, j, x, x_sum_lo, x_sum_hi);
                g_blk += sb_stride;
                u_blk += sb_stride;
            }
        }
    } else {
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x[8];
            float x_sum_lo, x_sum_hi;
            t1_q4k_load_x<T>(a4, sb, j, x, x_sum_lo, x_sum_hi);
            const ulong sb_off = ulong(sb) * 36ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const ulong wrow_off = (e_col_base + ulong(min(n_base + r, P.n - 1u))) * sb_stride + sb_off;
                acc_g[r] += t1_q4k_row_dot(G_QS + wrow_off, j, x, x_sum_lo, x_sum_hi);
                acc_u[r] += t1_q4k_row_dot(U_QS + wrow_off, j, x, x_sum_lo, x_sum_hi);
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

RX_T1_MOE_Q4K_QMV_INST(2, 2, f32, float)
RX_T1_MOE_Q4K_QMV_INST(2, 2, f16, half)
RX_T1_MOE_Q4K_QMV_INST(2, 2, bf16, bfloat)

RX_T1_MOE_Q4K_QMV_INST(4, 2, f32, float)
RX_T1_MOE_Q4K_QMV_INST(4, 2, f16, half)
RX_T1_MOE_Q4K_QMV_INST(4, 2, bf16, bfloat)

RX_T1_MOE_Q4K_ACT_INST(4, 2, f32, float)
RX_T1_MOE_Q4K_ACT_INST(4, 2, f16, half)
RX_T1_MOE_Q4K_ACT_INST(4, 2, bf16, bfloat)
