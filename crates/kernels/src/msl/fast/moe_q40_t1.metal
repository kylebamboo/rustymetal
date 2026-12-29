// Tier T1 verbatim Q4_0 MoE GGUF QMV (`ExecMode::Fast`, decode `rows < 32`, `K % 32 == 0`,
// 16-byte-aligned contiguous activation rows, `aux` in `{0, 1}`):
//   - `t1_moe_gguf_q40_qmv_nr{2,4}_sg{2,4}_<dt>`: gathered Q4_0 expert matvec (`NR = 2, NSG = 2`, 64 threads,
//     4 columns/TG for `N < 2048`; `NR = 4, NSG = 2`, 64 threads, 8 columns/TG for `N >= 2048, K <= 1024`;
//     `NR = 2, NSG = 4`, 128 threads, 8 columns/TG for `N >= 2048, K > 1024`; optional expert bias when `P.aux == 1`).
//   - `t1_moe_gguf_q40_act_nr2_sg4_<dt>`: fused `gate + up + SwiGLU (P.aux == 0) | GeGLU (P.aux == 1)`
//     (`NR = 2, NSG = 4`, 128 threads, 8 columns/TG).
// Reuses `t1_q40_load_x` and `t1_q40_row_dot` (1 lane per 32-element block, `d * sum((q - 8) * x)`
// non-cancelling order per `docs/QUANT_LAYOUT.md`; `nb = 22` eliminates the second-iteration warp
// tail on Gemma 4 `K = 704` `down_exps`).

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_moe_q40_qmv(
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
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const uint nb = P.k >> 5;
    const ulong row_w = 9ul * nb;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(X + x_row);

    device const ushort* wrows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const ulong col = ulong(min(n_base + r, P.n - 1u));
        wrows[r] = (device const ushort*)QS + (e_col_base + col) * row_w;
    }
    float acc[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;

    for (uint b = lane; b < nb; b += 32u) {
        float4 xe[4][2];
        t1_q40_load_x<T>(a4, b, xe);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            acc[r] += t1_q40_row_dot(wrows[r], b, xe);
        }
    }

    const bool has_bias = (P.aux != 0u);
    const ulong b_base = has_bias ? (ulong(e) * P.n) : 0ul;
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        float sum = simd_sum(acc[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < P.n) {
            if (has_bias) sum += t1_to_f32(BIAS[b_base + col]);
            Y[ulong(row) * P.n + col] = t1_from_f32<T>(sum);
        }
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_moe_q40_act(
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
            _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                const uint col = n_base + r;
                if (col < P.n) Y[ulong(row) * P.n + col] = t1_from_f32<T>(qnan);
            }
        }
        return;
    }

    const uint tok = row / P.kk;
    const uint slot = row % P.kk;
    const long x_row = P.x_off + long(tok) * P.x_ts + long(slot) * P.x_js;
    const uint nb = P.k >> 5;
    const ulong row_w = 9ul * nb;
    const ulong e_col_base = ulong(e) * t1_gg_exp_rows(P, P.n);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(X + x_row);

    device const ushort* g_rows[NR];
    device const ushort* u_rows[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const ulong wrow = e_col_base + ulong(min(n_base + r, P.n - 1u));
        g_rows[r] = (device const ushort*)G_QS + wrow * row_w;
        u_rows[r] = (device const ushort*)U_QS + wrow * row_w;
    }
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    for (uint b = lane; b < nb; b += 32u) {
        float4 xe[4][2];
        t1_q40_load_x<T>(a4, b, xe);
        _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
            acc_g[r] += t1_q40_row_dot(g_rows[r], b, xe);
            acc_u[r] += t1_q40_row_dot(u_rows[r], b, xe);
        }
    }

    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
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

#define RX_T1_MOE_Q40_QMV_INST(NR, NSG, DTAG, DTYPE)                                               \
    template [[host_name("t1_moe_gguf_q40_qmv_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_moe_q40_qmv<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*, device const DTYPE*,          \
        device DTYPE*, constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);

#define RX_T1_MOE_Q40_ACT_INST(NR, NSG, DTAG, DTYPE)                                               \
    template [[host_name("t1_moe_gguf_q40_act_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_moe_q40_act<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*,                               \
        device const uint*, device const uint*, device DTYPE*,                                     \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);

RX_T1_MOE_Q40_QMV_INST(2, 2, f32, float)
RX_T1_MOE_Q40_QMV_INST(2, 2, f16, half)
RX_T1_MOE_Q40_QMV_INST(2, 2, bf16, bfloat)

RX_T1_MOE_Q40_QMV_INST(2, 4, f32, float)
RX_T1_MOE_Q40_QMV_INST(2, 4, f16, half)
RX_T1_MOE_Q40_QMV_INST(2, 4, bf16, bfloat)

RX_T1_MOE_Q40_QMV_INST(4, 2, f32, float)
RX_T1_MOE_Q40_QMV_INST(4, 2, f16, half)
RX_T1_MOE_Q40_QMV_INST(4, 2, bf16, bfloat)

RX_T1_MOE_Q40_ACT_INST(2, 4, f32, float)
RX_T1_MOE_Q40_ACT_INST(2, 4, f16, half)
RX_T1_MOE_Q40_ACT_INST(2, 4, bf16, bfloat)
