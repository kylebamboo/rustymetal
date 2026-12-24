// Tier T1 zero-SRAM, zero-barrier fused per-head QK-RMSNorm (+ optional weightless unit V-RMSNorm)
// + RoPE + [B, T, H, D] -> [B, H, T, D] layout transpose (`ExecMode::Fast`, `Domain::FastAttn`).
//
// Grid:  (H_q + H_k + H_v, T, B), threadgroup: 32 threads (1 simdgroup).
// Reads `yq`, `yk`, `yv` directly with per-tensor (batch_stride, token_stride) so stacked QKV
// slices from `Projections::Fused` require zero `try_contiguous()` copies at both T = 1 and T > 1.
// Supports any even `D` in `2..=512`, partial `rope_dim <= D` (`half_r = rope_dim / 2`), both
// split-half (`(p, p + half_r)`) and interleaved (`(2p, 2p + 1)`) pairs in-register (0 B SRAM,
// 0 threadgroup barriers, 0 register spills across all 9 `(dt, wt) in {f32, f16, bf16}^2`).

struct T1QkvNormRopeParams {
    uint b;
    uint t;
    uint hq;
    uint hk;
    uint hv;
    uint d;
    uint half_r;
    uint flags;      // bit 0: traditional, bit 1: emit_v, bit 2: v_unit_norm
    float q_eps;
    float k_eps;
    float v_eps;
    uint _pad;
    ulong q_bs;
    ulong q_ts;
    ulong k_bs;
    ulong k_ts;
    ulong v_bs;
    ulong v_ts;
};

static inline bool t1_qkv_is_nan(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}

static inline bool t1_qkv_is_inf(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) == 0x7f800000u;
}

static inline float t1_qkv_ftz(float x) {
    return ((as_type<uint>(x) & 0x7f800000u) == 0u) ? 0.0f : x;
}

template <typename QT, typename WT>
[[kernel]] void t1_qkv_rms_norm_rope_impl(
    device const QT*              yq       [[buffer(0)]],
    device const QT*              yk       [[buffer(1)]],
    device const QT*              yv       [[buffer(2)]],
    device const WT*              q_norm_w [[buffer(3)]],
    device const WT*              k_norm_w [[buffer(4)]],
    device const float*           cos_tab  [[buffer(5)]],
    device const float*           sin_tab  [[buffer(6)]],
    device QT*                    out      [[buffer(7)]],
    constant T1QkvNormRopeParams& P        [[buffer(8)]],
    uint3                         tg       [[threadgroup_position_in_grid]],
    uint                          lane     [[thread_index_in_simdgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const uint head_idx = tg.x;
    const uint ti = tg.y;
    const uint bi = tg.z;
    const uint total_heads = P.hq + P.hk + P.hv;
    if (head_idx >= total_heads || ti >= P.t || bi >= P.b) return;

    const bool is_q = head_idx < P.hq;
    const bool is_k = !is_q && (head_idx < P.hq + P.hk);
    const bool is_v = !is_q && !is_k;
    const bool v_unit_norm = (P.flags & 4u) != 0u;

    device const QT* in_head;
    device const WT* w_norm = q_norm_w;
    float eps = P.q_eps;
    if (is_q) {
        in_head = yq + ulong(bi) * P.q_bs + ulong(ti) * P.q_ts + ulong(head_idx) * ulong(P.d);
    } else if (is_k) {
        const uint kh = head_idx - P.hq;
        in_head = yk + ulong(bi) * P.k_bs + ulong(ti) * P.k_ts + ulong(kh) * ulong(P.d);
        w_norm = k_norm_w;
        eps = P.k_eps;
    } else {
        const uint vh = head_idx - (P.hq + P.hk);
        in_head = yv + ulong(bi) * P.v_bs + ulong(ti) * P.v_ts + ulong(vh) * ulong(P.d);
        eps = P.v_eps;
    }

    const ulong out_off = ((ulong(bi) * ulong(total_heads) + ulong(head_idx)) * ulong(P.t) + ulong(ti)) * ulong(P.d);
    device QT* out_head = out + out_off;

    // Raw V layout transpose without v_norm (Qwen3 / standard GQA): 0-ULP bit-exact, zero math.
    if (is_v && !v_unit_norm) {
        for (uint elem = lane; elem < P.d; elem += 32u) {
            out_head[elem] = in_head[elem];
        }
        return;
    }

    const uint half_d = P.d >> 1;
    const uint half_r = is_v ? 0u : P.half_r;
    const uint rope_dim = half_r << 1;
    const bool trad = (P.flags & 1u) != 0u;

    float x0[8];
    float x1[8];
    float local_sq = 0.0f;
    bool lane_nan = false;
    bool lane_inf = false;

    _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) {
        const uint p = lane + k * 32u;
        if (p < half_d) {
            const bool in_rot = p < half_r;
            const uint i0 = in_rot
                ? (trad ? (p << 1) : p)
                : (rope_dim + ((p - half_r) << 1));
            const uint i1 = in_rot
                ? (trad ? ((p << 1) + 1u) : (p + half_r))
                : (i0 + 1u);
            const float v0 = t1_to_f32(in_head[i0]);
            const float v1 = t1_to_f32(in_head[i1]);
            x0[k] = v0;
            x1[k] = v1;
            if (t1_qkv_is_nan(v0) || t1_qkv_is_nan(v1)) lane_nan = true;
            if (t1_qkv_is_inf(v0) || t1_qkv_is_inf(v1)) lane_inf = true;
            // Separately rounded squares with explicit subnormal FTZ (no FMA contraction, matching T2 norm.metal).
            const float sq0 = t1_qkv_ftz(v0 * v0);
            const float sq1 = t1_qkv_ftz(v1 * v1);
            local_sq = local_sq + sq0;
            local_sq = local_sq + sq1;
        }
    }

    const float qnan = as_type<float>(0x7fc00000u);
    const bool head_nan = simd_any(lane_nan);
    const bool head_inf = simd_any(lane_inf);
    const float ss = simd_sum(local_sq);
    const bool ss_nan = head_nan || t1_qkv_is_nan(ss);
    const bool ss_inf = !ss_nan && (head_inf || t1_qkv_is_inf(ss));
    const float inv = ss_nan ? qnan : (ss_inf ? 0.0f : rsqrt(ss / float(P.d) + eps));
    device const float* cos_row = cos_tab + ulong(ti) * ulong(P.half_r);
    device const float* sin_row = sin_tab + ulong(ti) * ulong(P.half_r);

    _Pragma("unroll") for (uint k = 0u; k < 8u; ++k) {
        const uint p = lane + k * 32u;
        if (p < half_d) {
            const bool in_rot = p < half_r;
            const uint i0 = in_rot
                ? (trad ? (p << 1) : p)
                : (rope_dim + ((p - half_r) << 1));
            const uint i1 = in_rot
                ? (trad ? ((p << 1) + 1u) : (p + half_r))
                : (i0 + 1u);
            const float w0 = is_v ? 1.0f : t1_to_f32(w_norm[i0]);
            const float w1 = is_v ? 1.0f : t1_to_f32(w_norm[i1]);
            const bool bad0 = ss_nan || t1_qkv_is_nan(w0) || (ss_inf && t1_qkv_is_inf(x0[k]));
            const bool bad1 = ss_nan || t1_qkv_is_nan(w1) || (ss_inf && t1_qkv_is_inf(x1[k]));
            float o0 = bad0 ? qnan : ((x0[k] * inv) * w0);
            float o1 = bad1 ? qnan : ((x1[k] * inv) * w1);
            if (t1_qkv_is_nan(o0)) o0 = qnan;
            if (t1_qkv_is_nan(o1)) o1 = qnan;
            if (in_rot) {
                // Preserve the exact R_dt(rms_norm) boundary before RoPE (matching unfused Fast/Exact).
                const float n0 = t1_to_f32(t1_store_exact<QT>(o0));
                const float n1 = t1_to_f32(t1_store_exact<QT>(o1));
                const float c = cos_row[p];
                const float s = sin_row[p];
                const bool rot_nan = t1_qkv_is_nan(n0) || t1_qkv_is_nan(n1)
                    || t1_qkv_is_nan(c) || t1_qkv_is_nan(s);
                o0 = rot_nan ? qnan : (n0 * c - n1 * s);
                o1 = rot_nan ? qnan : (n1 * c + n0 * s);
                if (t1_qkv_is_nan(o0)) o0 = qnan;
                if (t1_qkv_is_nan(o1)) o1 = qnan;
            }
            out_head[i0] = t1_store_exact<QT>(o0);
            out_head[i1] = t1_store_exact<QT>(o1);
        }
    }
}

#define RX_T1_QKV_NR_INST(DTAG, QT, WTAG, WT)                                                      \
    template [[host_name("t1_qkv_rms_norm_rope_" #DTAG "_" #WTAG)]]                                \
    [[kernel]] void t1_qkv_rms_norm_rope_impl<QT, WT>(                                             \
        device const QT*, device const QT*, device const QT*,                                      \
        device const WT*, device const WT*,                                                        \
        device const float*, device const float*,                                                  \
        device QT*, constant T1QkvNormRopeParams&, uint3, uint);

#define RX_T1_QKV_NR_ALL_W(DTAG, QT)                                                               \
    RX_T1_QKV_NR_INST(DTAG, QT, f32, float)                                                        \
    RX_T1_QKV_NR_INST(DTAG, QT, f16, half)                                                         \
    RX_T1_QKV_NR_INST(DTAG, QT, bf16, bfloat)

RX_T1_QKV_NR_ALL_W(f32, float)
RX_T1_QKV_NR_ALL_W(f16, half)
RX_T1_QKV_NR_ALL_W(bf16, bfloat)

#undef RX_T1_QKV_NR_ALL_W
#undef RX_T1_QKV_NR_INST
