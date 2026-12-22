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

struct T1MoeCombineSigmoidAddParams {
    uint t;
    uint top_k;
    uint d;
    uint e;
    uint l_stride;
    uint norm_topk_prob;
    uint has_scale;
    float scale;
    uint has_sh;
    uint has_res;
    uint _pad0;
    uint _pad1;
};

struct T1MoeRouteSoftmaxParams {
    uint t;
    uint e;
    uint top_k;
    uint l_stride;
    uint norm;
    uint _pad0;
    uint _pad1;
    uint _pad2;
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

template <typename LT, typename T, bool HAS_ADD>
static inline void t1_moe_combine_sigmoid_body(
    device const T*                      Y,
    device const LT*                     LOGITS,
    device const uint*                   IDX,
    device const T*                      SH,
    device const T*                      RES,
    device T*                            OUT,
    uint                                 t,
    uint                                 top_k,
    uint                                 d,
    uint                                 e,
    uint                                 l_stride,
    uint                                 norm_topk_prob,
    uint                                 has_scale,
    float                                scale,
    uint                                 has_sh,
    uint                                 has_res,
    uint3                                tg,
    uint                                 tid,
    uint                                 lane
) {
    const uint row = tg.y;
    if (row >= t) return;

    const ulong k_base = ulong(row) * ulong(top_k);
    const ulong l_base = ulong(row) * ulong(l_stride);
    float s_lane = 0.0f;
    bool bad_w = false;
    if (lane < top_k) {
        const uint ex = IDX[k_base + ulong(lane)];
        if (ex >= e) {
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
    const bool active_d = (d_idx < d);
    if (simd_any(bad_w)) {
        if (active_d) {
            OUT[ulong(row) * ulong(d) + ulong(d_idx)] =
                t1_route_store_exact<T>(as_type<float>(0x7fc00000u));
        }
        return;
    }

    // Fixed 32-lane XOR butterfly of `sum_axes(-1)` (`reduce.metal` `rx_butterfly_sum`).
    float tree_sum = (lane < top_k) ? (0.0f + s_lane) : 0.0f;
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(16));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(8));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(4));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(2));
    tree_sum = tree_sum + simd_shuffle_xor(tree_sum, ushort(1));

    float w_lane = s_lane;
    if (lane < top_k) {
        if (norm_topk_prob != 0u) {
            const float denom = tree_sum + 1e-20f;
            w_lane = w_lane / denom;
        }
        if (has_scale != 0u) {
            w_lane = w_lane * scale;
        }
        w_lane = t1_to_f32(t1_route_store_exact<T>(w_lane));
    }

    const ulong y_row_base = k_base * ulong(d);
    float acc = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        const float wj = simd_shuffle(w_lane, ushort(j));
        if (active_d) {
            const float yj = t1_to_f32(Y[y_row_base + ulong(j) * ulong(d) + ulong(d_idx)]);
            acc = fma(wj, yj, acc);
        }
    }
    if (active_d) {
        const ulong out_idx = ulong(row) * ulong(d) + ulong(d_idx);
        T v = t1_route_store_exact<T>(acc);
        if (HAS_ADD) {
            if (has_sh != 0u) {
                v = t1_route_store_exact<T>(t1_to_f32(v) + t1_to_f32(SH[out_idx]));
            }
            if (has_res != 0u) {
                v = t1_route_store_exact<T>(t1_to_f32(v) + t1_to_f32(RES[out_idx]));
            }
        }
        OUT[out_idx] = v;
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
    t1_moe_combine_sigmoid_body<LT, T, false>(
        Y, LOGITS, IDX, Y, Y, OUT,
        p.t, p.top_k, p.d, p.e, p.l_stride, p.norm_topk_prob, p.has_scale, p.scale,
        0u, 0u, tg, tid, lane);
}

template <typename LT, typename T>
[[kernel]] void t1_moe_combine_sigmoid_add(
    device const T*                         Y      [[buffer(0)]],
    device const LT*                        LOGITS [[buffer(1)]],
    device const uint*                      IDX    [[buffer(2)]],
    device const T*                         SH     [[buffer(3)]],
    device const T*                         RES    [[buffer(4)]],
    device T*                               OUT    [[buffer(5)]],
    constant T1MoeCombineSigmoidAddParams&  p      [[buffer(6)]],
    uint3                                   tg     [[threadgroup_position_in_grid]],
    uint                                    tid    [[thread_index_in_threadgroup]],
    uint                                    lane   [[thread_index_in_simdgroup]]
) {
    t1_moe_combine_sigmoid_body<LT, T, true>(
        Y, LOGITS, IDX, SH, RES, OUT,
        p.t, p.top_k, p.d, p.e, p.l_stride, p.norm_topk_prob, p.has_scale, p.scale,
        p.has_sh, p.has_res, tg, tid, lane);
}

// Tier T1 fused MoE softmax top-k routing (`ExecMode::Fast`, `E <= 512`, `top_k <= 16`):
// 1 simdgroup (32 lanes) per token row (4 SGs = 128 threads/TG), `precise::exp` (never `fast::exp`),
// `t1_route_desc_key` with ascending-ID tie-break, ascending expert IDs `OUT_IDX: U32 [T, top_k]`,
// optional fixed-tree renormalization, and exact RNE store `OUT_W: T [T, top_k]` in one packed buffer
// `[OUT_IDX (T * top_k * 4 B) | OUT_W (T * top_k * sizeof(T))]`. 0 SRAM, 0 barriers.
template <typename LT, typename T>
[[kernel]] void t1_moe_route_softmax(
    device const LT*                   LOGITS     [[buffer(0)]],
    device uint*                       OUT_PACKED [[buffer(1)]],
    constant T1MoeRouteSoftmaxParams&  p          [[buffer(2)]],
    uint                               tg         [[threadgroup_position_in_grid]],
    uint                               sg         [[simdgroup_index_in_threadgroup]],
    uint                               lane       [[thread_index_in_simdgroup]]
) {
    const uint row = tg * 4u + sg;
    if (row >= p.t) return;

    const ulong l_base = ulong(row) * ulong(p.l_stride);
    float m_local = -INFINITY;
    bool nan_local = false;
    for (uint e = lane; e < p.e; e += 32u) {
        const float l = t1_to_f32(LOGITS[l_base + ulong(e)]);
        if (isnan(l)) {
            nan_local = true;
        } else {
            m_local = max(m_local, l);
        }
    }
    const bool any_nan = simd_any(nan_local);
    const float m = any_nan ? as_type<float>(0x7fc00000u) : simd_max(m_local);

    float my_exp[16];
    float s_local = 0.0f;
    _Pragma("unroll") for (uint c = 0u; c < 16u; ++c) {
        const uint e = c * 32u + lane;
        if (e < p.e) {
            const float l = t1_to_f32(LOGITS[l_base + ulong(e)]);
            const float ex = precise::exp(l - m);
            my_exp[c] = ex;
            s_local += ex;
        } else {
            my_exp[c] = 0.0f;
        }
    }
    float s = s_local;
    s = s + simd_shuffle_xor(s, ushort(16));
    s = s + simd_shuffle_xor(s, ushort(8));
    s = s + simd_shuffle_xor(s, ushort(4));
    s = s + simd_shuffle_xor(s, ushort(2));
    s = s + simd_shuffle_xor(s, ushort(1));

    uint my_key[16];
    uint avail_mask = 0u;
    _Pragma("unroll") for (uint c = 0u; c < 16u; ++c) {
        const uint e = c * 32u + lane;
        if (e < p.e) {
            my_key[c] = t1_route_desc_key(my_exp[c] / s);
            avail_mask |= (1u << c);
        } else {
            my_key[c] = 0xffffffffu;
        }
    }

    uint my_sel = 0xffffffffu;
    for (uint r = 0u; r < p.top_k; ++r) {
        uint best_k = 0xffffffffu;
        uint best_e = 0xffffffffu;
        _Pragma("unroll") for (uint c = 0u; c < 16u; ++c) {
            if ((avail_mask & (1u << c)) != 0u) {
                const uint k = my_key[c];
                const uint e = c * 32u + lane;
                if (best_e == 0xffffffffu || k < best_k) {
                    best_k = k;
                    best_e = e;
                }
            }
        }
        _Pragma("unroll") for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
            const uint ok = simd_shuffle_xor(best_k, ushort(mask));
            const uint oe = simd_shuffle_xor(best_e, ushort(mask));
            if (oe != 0xffffffffu && (best_e == 0xffffffffu || ok < best_k || (ok == best_k && oe < best_e))) {
                best_k = ok;
                best_e = oe;
            }
        }
        if ((best_e & 31u) == lane) {
            avail_mask &= ~(1u << (best_e >> 5));
        }
        if (lane == r) {
            my_sel = best_e;
        }
    }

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

    float w_lane = 0.0f;
    if (lane < p.top_k) {
        const float l = t1_to_f32(LOGITS[l_base + ulong(my_sel)]);
        w_lane = precise::exp(l - m) / s;
    }
    if (p.norm != 0u) {
        float sw = (lane < p.top_k) ? (0.0f + w_lane) : 0.0f;
        sw = sw + simd_shuffle_xor(sw, ushort(16));
        sw = sw + simd_shuffle_xor(sw, ushort(8));
        sw = sw + simd_shuffle_xor(sw, ushort(4));
        sw = sw + simd_shuffle_xor(sw, ushort(2));
        sw = sw + simd_shuffle_xor(sw, ushort(1));
        if (lane < p.top_k) {
            w_lane = w_lane / sw;
        }
    }
    if (lane < p.top_k) {
        const ulong total_k = ulong(p.t) * ulong(p.top_k);
        const ulong out_i = ulong(row) * ulong(p.top_k) + ulong(lane);
        device T* OUT_W = reinterpret_cast<device T*>(OUT_PACKED + total_k);
        OUT_PACKED[out_i] = my_sel;
        OUT_W[out_i] = t1_route_store_exact<T>(w_lane);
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
        constant T1MoeCombineSigmoidParams&, uint3, uint, uint);                                   \
    template [[host_name("t1_moe_combine_sigmoid_add_" #LTAG "_" #DTAG)]]                          \
    [[kernel]] void t1_moe_combine_sigmoid_add<LTYPE, DTYPE>(                                      \
        device const DTYPE*, device const LTYPE*, device const uint*, device const DTYPE*,         \
        device const DTYPE*, device DTYPE*, constant T1MoeCombineSigmoidAddParams&,                \
        uint3, uint, uint);

RX_T1_MOE_COMBINE_SIGMOID_INST(f32, float, f32, float)
RX_T1_MOE_COMBINE_SIGMOID_INST(f16, half, f16, half)
RX_T1_MOE_COMBINE_SIGMOID_INST(bf16, bfloat, bf16, bfloat)
RX_T1_MOE_COMBINE_SIGMOID_INST(f32, float, f16, half)
RX_T1_MOE_COMBINE_SIGMOID_INST(f32, float, bf16, bfloat)

#define RX_T1_MOE_ROUTE_SOFTMAX_INST(LTAG, LTYPE, DTAG, DTYPE)                                     \
    template [[host_name("t1_moe_route_softmax_" #LTAG "_" #DTAG)]]                                \
    [[kernel]] void t1_moe_route_softmax<LTYPE, DTYPE>(                                            \
        device const LTYPE*, device uint*, constant T1MoeRouteSoftmaxParams&, uint, uint, uint);

RX_T1_MOE_ROUTE_SOFTMAX_INST(f32, float, f32, float)
RX_T1_MOE_ROUTE_SOFTMAX_INST(f16, half, f16, half)
RX_T1_MOE_ROUTE_SOFTMAX_INST(bf16, bfloat, bf16, bfloat)
RX_T1_MOE_ROUTE_SOFTMAX_INST(f32, float, f16, half)
RX_T1_MOE_ROUTE_SOFTMAX_INST(f32, float, bf16, bfloat)
