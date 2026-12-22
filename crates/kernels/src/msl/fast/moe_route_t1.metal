// Tier T1 fused MoE `route_v3` sigmoid top-k selection + weight-in-registers combine (`ExecMode::Fast`,
// `n_group == 1`, `sigmoid_routing == true`, `E <= 512`, `top_k <= 16`; `docs/FP_CONTRACT_LFM2.md` §5.2):
//   - `t1_moe_route_v3_topk_<lt>`: 1 simdgroup (32 lanes) per token row (4 SGs = 128 threads/TG),
//     `s[e] = 1 / (1 + precise::exp(-f32(logits[e])))` (never `fast::exp`), `sel[e] = s[e] + bias[e]`,
//     deterministic `(desc_key(sel[e]), e)` selection with ascending-ID tie-break, sorted into ascending
//     expert IDs `OUT_IDX: U32 [T, top_k]`. 0 SRAM, 0 barriers.
//   - `t1_moe_combine_sigmoid_<lt>_<dt>`: recomputes the `top_k` sigmoid scores in registers (0 intermediate
//     `w` buffer), reduces `sum` via the 32-lane XOR butterfly of `sum_axes(-1)`, divides by `sum + 1e-20`
//     when `norm_topk_prob`, applies `routed_scaling_factor` only when `!= 1.0`, rounds `w_j` once to `T`,
//     and accumulates `acc = fma(w_j, f32(y[j, d]), acc)` from `+0.0f` in ascending slot order `j = 0..top_k-1`.

struct T1MoeRouteV3Params {
    uint t;
    uint e;
    uint top_k;
    uint l_stride;
    uint has_bias;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct T1MoeCombineSigmoidParams {
    uint t;
    uint top_k;
    uint d;
    uint e;
    uint l_stride;
    uint norm_topk_prob;
    uint has_scale;
    float scale;
};

// Descending total-order key matching `reference::moe::desc_key`: NaN last (`0xffffffffu`),
// subnormals flushed so `-0 == +0 == subnormal` (`0x80000000u`), larger values -> smaller keys.
static inline uint t1_route_desc_key(float x) {
    const uint b = as_type<uint>(x) ^ 0x80000000u;
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
    if ((b & 0x7f800000u) == 0u) return 0x80000000u;
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

template <typename T> inline T t1_route_store_exact(float x);
template <> inline float t1_route_store_exact<float>(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ? as_type<float>(0x7fc00000u) : x;
}
template <> inline half t1_route_store_exact<half>(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ? as_type<half>(ushort(0x7e00u)) : half(x);
}
template <> inline bfloat t1_route_store_exact<bfloat>(float x) {
    const uint b = as_type<uint>(x);
    const ushort h = ((b & 0x7fffffffu) > 0x7f800000u)
        ? ushort(0x7fc0u)
        : ushort((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
    return as_type<bfloat>(h);
}

template <typename LT>
[[kernel]] void t1_moe_route_v3_topk(
    device const LT*                 LOGITS  [[buffer(0)]],
    device const float*              BIAS    [[buffer(1)]],
    device uint*                     OUT_IDX [[buffer(2)]],
    constant T1MoeRouteV3Params&     p       [[buffer(3)]],
    uint                             tg      [[threadgroup_position_in_grid]],
    uint                             sg      [[simdgroup_index_in_threadgroup]],
    uint                             lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg * 4u + sg;
    if (row >= p.t) return;

    const ulong l_base = ulong(row) * ulong(p.l_stride);
    ulong my_keys[16];
    _Pragma("unroll") for (uint c = 0u; c < 16u; ++c) {
        const uint e = c * 32u + lane;
        if (e < p.e) {
            const float l = t1_to_f32(LOGITS[l_base + ulong(e)]);
            const float s = 1.0f / (1.0f + precise::exp(-l));
            const float sel = (p.has_bias != 0u) ? (s + BIAS[e]) : s;
            my_keys[c] = (ulong(t1_route_desc_key(sel)) << 32) | ulong(e);
        } else {
            my_keys[c] = ~ulong(0);
        }
    }

    uint my_sel = 0xffffffffu;
    for (uint r = 0u; r < p.top_k; ++r) {
        ulong best = my_keys[0];
        _Pragma("unroll") for (uint c = 1u; c < 16u; ++c) {
            best = min(best, my_keys[c]);
        }
        uint hi = uint(best >> 32);
        uint lo = uint(best);
        _Pragma("unroll") for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
            const uint o_hi = simd_shuffle_xor(hi, ushort(mask));
            const uint o_lo = simd_shuffle_xor(lo, ushort(mask));
            if (o_hi < hi || (o_hi == hi && o_lo < lo)) {
                hi = o_hi;
                lo = o_lo;
            }
        }
        const ulong win_pair = (ulong(hi) << 32) | ulong(lo);
        _Pragma("unroll") for (uint c = 0u; c < 16u; ++c) {
            if (my_keys[c] == win_pair) {
                my_keys[c] = ~ulong(0);
            }
        }
        if (lane == r) {
            my_sel = lo;
        }
    }

    // Sort the `top_k <= 16` selected expert IDs (held in lanes 0..top_k-1, padded with 0xffffffffu)
    // into ascending expert-ID order matching `Array::try_top_k`.
    _Pragma("unroll") for (uint k = 2u; k <= 16u; k <<= 1u) {
        _Pragma("unroll") for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint other = simd_shuffle_xor(my_sel, ushort(j));
            const bool dir_asc = ((lane & k) == 0u);
            const bool take_min = ((lane & j) == 0u) ? dir_asc : !dir_asc;
            if (lane < 16u) {
                my_sel = take_min ? min(my_sel, other) : max(my_sel, other);
            }
        }
    }

    if (lane < p.top_k) {
        OUT_IDX[ulong(row) * ulong(p.top_k) + ulong(lane)] = my_sel;
    }
}

template <typename LT, typename T>
[[kernel]] void t1_moe_combine_sigmoid(
    device const T*                      Y      [[buffer(0)]],
    device const LT*                     LOGITS [[buffer(1)]],
    device const uint*                   IDX    [[buffer(2)]],
    device T*                            OUT    [[buffer(3)]],
    constant T1MoeCombineSigmoidParams&  p      [[buffer(4)]],
    uint3                                tg     [[threadgroup_position_in_grid]],
    uint                                 tid    [[thread_index_in_threadgroup]],
    uint                                 lane   [[thread_index_in_simdgroup]]
) {
    const uint row = tg.y;
    if (row >= p.t) return;

    const ulong k_base = ulong(row) * ulong(p.top_k);
    const ulong l_base = ulong(row) * ulong(p.l_stride);
    float s_lane = 0.0f;
    bool bad_w = false;
    if (lane < p.top_k) {
        const uint ex = IDX[k_base + ulong(lane)];
        if (ex >= p.e) {
            bad_w = true;
        } else {
            const float l = t1_to_f32(LOGITS[l_base + ulong(ex)]);
            if ((as_type<uint>(l) & 0x7fffffffu) > 0x7f800000u) {
                bad_w = true;
            } else {
                s_lane = 1.0f / (1.0f + precise::exp(-l));
            }
        }
    }

    const uint d_idx = tg.x * 256u + tid;
    const bool active_d = (d_idx < p.d);
    if (simd_any(bad_w)) {
        if (active_d) {
            OUT[ulong(row) * ulong(p.d) + ulong(d_idx)] =
                t1_route_store_exact<T>(as_type<float>(0x7fc00000u));
        }
        return;
    }

    // Fixed 32-lane XOR butterfly of `sum_axes(-1)` (`reduce.metal` `rx_butterfly_sum`).
    float tree_sum = (lane < p.top_k) ? (0.0f + s_lane) : 0.0f;
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(16));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(8));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(4));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(2));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(1));

    float w_lane = s_lane;
    if (lane < p.top_k) {
        if (p.norm_topk_prob != 0u) {
            const float denom = tree_sum + 1e-20f;
            w_lane = w_lane / denom;
        }
        if (p.has_scale != 0u) {
            w_lane = w_lane * p.scale;
        }
        w_lane = t1_to_f32(t1_route_store_exact<T>(w_lane));
    }

    const ulong y_row_base = k_base * ulong(p.d);
    float acc = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        const float wj = simd_shuffle(w_lane, ushort(j));
        if (active_d) {
            const float yj = t1_to_f32(Y[y_row_base + ulong(j) * ulong(p.d) + ulong(d_idx)]);
            acc = fma(wj, yj, acc);
        }
    }
    if (active_d) {
        OUT[ulong(row) * ulong(p.d) + ulong(d_idx)] = t1_route_store_exact<T>(acc);
    }
}

#define RX_T1_MOE_ROUTE_INST(LTAG, LTYPE)                                                          \
    template [[host_name("t1_moe_route_v3_topk_" #LTAG)]]                                          \
    [[kernel]] void t1_moe_route_v3_topk<LTYPE>(                                                   \
        device const LTYPE*, device const float*, device uint*,                                    \
        constant T1MoeRouteV3Params&, uint, uint, uint);

RX_T1_MOE_ROUTE_INST(f32, float)
RX_T1_MOE_ROUTE_INST(f16, half)
RX_T1_MOE_ROUTE_INST(bf16, bfloat)

#define RX_T1_MOE_COMBINE_SIGMOID_INST(LTAG, LTYPE, DTAG, DTYPE)                                   \
    template [[host_name("t1_moe_combine_sigmoid_" #LTAG "_" #DTAG)]]                              \
    [[kernel]] void t1_moe_combine_sigmoid<LTYPE, DTYPE>(                                          \
        device const DTYPE*, device const LTYPE*, device const uint*, device DTYPE*,               \
        constant T1MoeCombineSigmoidParams&, uint3, uint, uint);

RX_T1_MOE_COMBINE_SIGMOID_INST(f32, float, f32, float)
RX_T1_MOE_COMBINE_SIGMOID_INST(f16, half, f16, half)
RX_T1_MOE_COMBINE_SIGMOID_INST(bf16, bfloat, bf16, bfloat)
RX_T1_MOE_COMBINE_SIGMOID_INST(f32, float, f16, half)
RX_T1_MOE_COMBINE_SIGMOID_INST(f32, float, bf16, bfloat)
