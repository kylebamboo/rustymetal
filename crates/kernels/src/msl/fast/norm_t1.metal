// Tier T1 fused residual RMSNorm pair for single-token decode (`ExecMode::Fast`):
//   s = R(x + R(rms_norm(yo, w1)))      (post-sublayer norm and residual add)
//   h = R(rms_norm(s, w2))              (the next sublayer's pre-norm)
// R rounds to T after every step as the three separate ops would, so a row's values equal the unfused
// chain's up to the order of the two f32 sums of squares. One threadgroup of 1024 threads per row
// (the generic row kernel runs 256), a simd_sum plus one cross-simdgroup step per reduction, and
// a single dispatch for what was two norms and an add. Output `[2, rows, n]`: `s`, then `h`.

struct T1NormPairParams {
    uint rows;
    uint n;
    float eps1;
    float eps2;
};

constant constexpr uint T1_NORM_TG = 1024;

static inline float t1_norm_tg_sum(float v, threadgroup float* partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0u) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = lane < (T1_NORM_TG / 32u) ? partial[lane] : 0.0f;
    w = simd_sum(w);
    threadgroup_barrier(mem_flags::mem_threadgroup); // `partial` is reused by the next reduction
    return w;
}

static inline float2 t1_norm_tg_sum2(float a, float b, threadgroup float* partial, uint lane, uint sg) {
    a = simd_sum(a);
    b = simd_sum(b);
    if (lane == 0u) {
        partial[sg] = a;
        partial[sg + (T1_NORM_TG / 32u)] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float wa = lane < (T1_NORM_TG / 32u) ? partial[lane] : 0.0f;
    float wb = lane < (T1_NORM_TG / 32u) ? partial[lane + (T1_NORM_TG / 32u)] : 0.0f;
    wa = simd_sum(wa);
    wb = simd_sum(wb);
    threadgroup_barrier(mem_flags::mem_threadgroup); // `partial` is reused by the next reduction
    return float2(wa, wb);
}

template <typename T, typename WT>
[[kernel, max_total_threads_per_threadgroup(T1_NORM_TG)]] void t1_attn_norm_add_norm(
    device const T*           YO [[buffer(0)]],
    device const WT*          W1 [[buffer(1)]],
    device const T*           X  [[buffer(2)]],
    device const WT*          W2 [[buffer(3)]],
    device T*                 OUT [[buffer(4)]],
    constant T1NormPairParams& p [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[T1_NORM_TG / 32u];
    const ulong base = ulong(row) * ulong(p.n);
    float acc = 0.0f;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const float v = t1_to_f32(YO[base + i]);
        acc += v * v;
    }
    const float r1 = rsqrt(t1_norm_tg_sum(acc, partial, lane, sg) / float(p.n) + p.eps1);
    float acc2 = 0.0f;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const float nv = t1_to_f32(t1_from_f32<T>((t1_to_f32(YO[base + i]) * r1) * t1_to_f32(W1[i])));
        const T s = t1_from_f32<T>(t1_to_f32(X[base + i]) + nv);
        OUT[base + i] = s;
        const float sv = t1_to_f32(s);
        acc2 += sv * sv;
    }
    const float r2 = rsqrt(t1_norm_tg_sum(acc2, partial, lane, sg) / float(p.n) + p.eps2);
    const ulong h_base = ulong(p.rows) * ulong(p.n) + base;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        OUT[h_base + i] = t1_from_f32<T>((t1_to_f32(OUT[base + i]) * r2) * t1_to_f32(W2[i]));
    }
}

struct T1MoeCombineNormParams {
    uint rows;
    uint top_k;
    uint d;
    uint num_experts;
    uint has_scale;
    float eps;
};

// Tier T1 fused MoE per-expert down-scale + route-weighted combine + post-FFN RMSNorm (`ExecMode::Fast`,
// `rows <= 4096, top_k <= 16, D <= 4096`): one 1024-thread threadgroup per row, 0 intermediate memory writes.
// Out-of-range expert index `e >= num_experts` when `has_scale != 0` emits canonical quiet NaN (`0x7fc00000u`).
template <typename T, typename WT>
[[kernel, max_total_threads_per_threadgroup(T1_NORM_TG)]] void t1_moe_combine_rms_norm(
    device const T*                     D_EXP      [[buffer(0)]],
    device const T*                     W_ROUTE    [[buffer(1)]],
    device const uint*                  IDX        [[buffer(2)]],
    device const WT*                    W_NORM     [[buffer(3)]],
    device const float*                 DOWN_SCALE [[buffer(4)]],
    device T*                           OUT        [[buffer(5)]],
    constant T1MoeCombineNormParams&    p          [[buffer(6)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[T1_NORM_TG / 32u];
    const ulong k_base = ulong(row) * ulong(p.top_k);
    const ulong out_base = ulong(row) * ulong(p.d);
    const uint i0 = t;
    const uint i1 = t + T1_NORM_TG;
    const uint i2 = t + 2u * T1_NORM_TG;
    const uint i3 = t + 3u * T1_NORM_TG;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    bool bad_e = false;
    for (uint k = 0; k < p.top_k; ++k) {
        float wk = t1_to_f32(W_ROUTE[k_base + k]);
        if (p.has_scale != 0u) {
            const uint e = IDX[k_base + k];
            if (e >= p.num_experts) {
                bad_e = true;
            } else {
                wk *= DOWN_SCALE[e];
            }
        }
        const ulong d_base = (k_base + ulong(k)) * ulong(p.d);
        if (i0 < p.d) sum0 += wk * t1_to_f32(D_EXP[d_base + i0]);
        if (i1 < p.d) sum1 += wk * t1_to_f32(D_EXP[d_base + i1]);
        if (i2 < p.d) sum2 += wk * t1_to_f32(D_EXP[d_base + i2]);
        if (i3 < p.d) sum3 += wk * t1_to_f32(D_EXP[d_base + i3]);
    }
    if (bad_e) {
        const T qnan = t1_from_f32<T>(as_type<float>(0x7fc00000u));
        if (i0 < p.d) OUT[out_base + i0] = qnan;
        if (i1 < p.d) OUT[out_base + i1] = qnan;
        if (i2 < p.d) OUT[out_base + i2] = qnan;
        if (i3 < p.d) OUT[out_base + i3] = qnan;
        return;
    }

    const float v0 = (i0 < p.d) ? t1_to_f32(t1_from_f32<T>(sum0)) : 0.0f;
    const float v1 = (i1 < p.d) ? t1_to_f32(t1_from_f32<T>(sum1)) : 0.0f;
    const float v2 = (i2 < p.d) ? t1_to_f32(t1_from_f32<T>(sum2)) : 0.0f;
    const float v3 = (i3 < p.d) ? t1_to_f32(t1_from_f32<T>(sum3)) : 0.0f;
    const float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    const float r = rsqrt(t1_norm_tg_sum(sq, partial, lane, sg) / float(p.d) + p.eps);

    if (i0 < p.d) OUT[out_base + i0] = t1_from_f32<T>((v0 * r) * t1_to_f32(W_NORM[i0]));
    if (i1 < p.d) OUT[out_base + i1] = t1_from_f32<T>((v1 * r) * t1_to_f32(W_NORM[i1]));
    if (i2 < p.d) OUT[out_base + i2] = t1_from_f32<T>((v2 * r) * t1_to_f32(W_NORM[i2]));
    if (i3 < p.d) OUT[out_base + i3] = t1_from_f32<T>((v3 * r) * t1_to_f32(W_NORM[i3]));
}

struct T1Gemma4PostAttnParams {
    uint rows;
    uint n;
    float eps1;
    float eps2;
    float inv_sqrt_n;
};

// Tier T1 fused Gemma 4 post-attention norm + residual add + 3 shared-`u` pre-norms (`ExecMode::Fast`):
//   u    = R(x + R(rms_norm(yo, w1, eps1)))
//   r2   = rsqrt(mean(u^2) + eps2)           (computed once)
//   h1   = R((u * r2) * w2)                  (dense MLP pre-norm `h_mlp`)
//   h2   = R((u * r2) * w3)                  (MoE `pre_ffw_norm_2`)
//   r_in = ((f32(u) * r2) * inv_sqrt_n) * router_scale   (`F32`, on-the-fly scaling, zero weight mutation)
// Packed output buffer: `[r_in (F32 [rows, n]) | u (T [rows, n]) | h1 (T [rows, n]) | h2 (T [rows, n])]`.
template <typename T, typename WT>
[[kernel, max_total_threads_per_threadgroup(T1_NORM_TG)]] void t1_gemma4_post_attn_norms(
    device const T*                  YO      [[buffer(0)]],
    device const WT*                 W1      [[buffer(1)]],
    device const T*                  X       [[buffer(2)]],
    device const WT*                 W2      [[buffer(3)]],
    device const WT*                 W3      [[buffer(4)]],
    device const float*              R_SCALE [[buffer(5)]],
    device float*                    OUT_F32 [[buffer(6)]],
    constant T1Gemma4PostAttnParams& p       [[buffer(7)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[T1_NORM_TG / 32u];
    const ulong total = ulong(p.rows) * ulong(p.n);
    const ulong base = ulong(row) * ulong(p.n);
    device T* U_OUT = reinterpret_cast<device T*>(OUT_F32 + total);
    device T* H1_OUT = U_OUT + total;
    device T* H2_OUT = U_OUT + 2ul * total;

    float acc = 0.0f;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const float v = t1_to_f32(YO[base + i]);
        acc += v * v;
    }
    const float r1 = rsqrt(t1_norm_tg_sum(acc, partial, lane, sg) / float(p.n) + p.eps1);

    float acc2 = 0.0f;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const float nv = t1_to_f32(t1_from_f32<T>((t1_to_f32(YO[base + i]) * r1) * t1_to_f32(W1[i])));
        const T u_val = t1_from_f32<T>(t1_to_f32(X[base + i]) + nv);
        U_OUT[base + i] = u_val;
        const float uv = t1_to_f32(u_val);
        acc2 += uv * uv;
    }
    const float r2 = rsqrt(t1_norm_tg_sum(acc2, partial, lane, sg) / float(p.n) + p.eps2);

    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const float ur = t1_to_f32(U_OUT[base + i]) * r2;
        H1_OUT[base + i] = t1_from_f32<T>(ur * t1_to_f32(W2[i]));
        H2_OUT[base + i] = t1_from_f32<T>(ur * t1_to_f32(W3[i]));
        OUT_F32[base + i] = (ur * p.inv_sqrt_n) * R_SCALE[i];
    }
}

struct T1AddNormParams {
    uint rows;
    uint n;
    float eps;
    uint _pad;
};

// Bit-exact RNE + canonical-NaN rounding matching T2 elementwise store (`RxF32`, `RxF16`, `RxBF16`),
// so `s = R(x + out)` in `t1_attn_add_rms_norm` is 0-ULP bit-identical to unfused `BinaryOp::Add`.
template <typename T> inline T t1_norm_store_exact(float x);
template <> inline float t1_norm_store_exact<float>(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ? as_type<float>(0x7fc00000u) : x;
}
template <> inline half t1_norm_store_exact<half>(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ? as_type<half>(ushort(0x7e00u)) : half(x);
}
template <> inline bfloat t1_norm_store_exact<bfloat>(float x) {
    const uint b = as_type<uint>(x);
    const ushort h = ((b & 0x7fffffffu) > 0x7f800000u)
        ? ushort(0x7fc0u)
        : ushort((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
    return as_type<bfloat>(h);
}

// Tier T1 fused inter-block residual add + pre-RMSNorm (`ExecMode::Fast`, Nemotron-H / LFM2):
//   s = R(x + out)                      (0-ULP bit-identical to unfused `x + out`)
//   h = R(rms_norm(s, w, eps))          (1024-thread group reduction, <= 8 ULP f32)
// Packed single output `[2, rows, n]`: `[0]` = `s`, `[1]` = `h`.
template <typename T, typename WT>
[[kernel, max_total_threads_per_threadgroup(T1_NORM_TG)]] void t1_attn_add_rms_norm(
    device const T*           X   [[buffer(0)]],
    device const T*           YO  [[buffer(1)]],
    device const WT*          W   [[buffer(2)]],
    device T*                 OUT [[buffer(3)]],
    constant T1AddNormParams& p   [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[T1_NORM_TG / 32u];
    const ulong base = ulong(row) * ulong(p.n);
    float acc = 0.0f;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const T s = t1_norm_store_exact<T>(t1_to_f32(X[base + i]) + t1_to_f32(YO[base + i]));
        OUT[base + i] = s;
        const float sv = t1_to_f32(s);
        acc += sv * sv;
    }
    const float r = rsqrt(t1_norm_tg_sum(acc, partial, lane, sg) / float(p.n) + p.eps);
    const ulong h_base = ulong(p.rows) * ulong(p.n) + base;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        OUT[h_base + i] = t1_norm_store_exact<T>((t1_to_f32(OUT[base + i]) * r) * t1_to_f32(W[i]));
    }
}

struct T1Gemma4PostFfnParams {
    uint rows;
    uint n;
    float eps1;
    float eps2;
    float eps3;
    uint has_scale;
    uint has_next;
    uint has_combine;
    uint top_k;
    uint num_experts;
    uint has_down_scale;
    float eps_y2;
};

// Tier T1 fused Gemma 4 closing MoE FFN norm chain (`ExecMode::Fast`, `rows <= 4096, D <= 4096`):
//   when `has_combine != 0` (`top_k <= 16`, `Y2` holds `d_exp [rows, top_k, n]`):
//     comb  = R(sum_k (w_route[row, k] * (has_down_scale ? down_scale[idx[row, k]] : 1)) * d_exp[row, k, :])
//     y2    = R((comb * r_m) * w_norm2)       (`post_ffw_norm_2`, `eps_y2`; `e >= num_experts` -> qNaN)
//   y1    = R((yd1 * r1) * w1)              (`post_ffw_norm_1`, `eps1`)
//   y12   = R(y1 + y2)
//   y_ffn = R((y12 * r2) * w2)              (`post_ffn_norm`, `eps2`)
//   z     = R(u + y_ffn)
//   x     = has_scale ? R(f32(z) * scale[0]) : z
//   h_nxt = R((x * r3) * w_next)            (optional next-layer `input_norm`, `eps3`)
// Exact RNE + canonical-NaN `T`-rounding at every boundary (`t1_norm_store_exact<T>`).
// Output: `[rows, n]` (`x`) when `!has_next`, or packed `[2, rows, n]` (`x`, then `h_nxt`) when `has_next`.
template <typename T, typename WT>
[[kernel, max_total_threads_per_threadgroup(T1_NORM_TG)]] void t1_gemma4_post_ffn_norms(
    device const T*                  YD1        [[buffer(0)]],
    device const WT*                 W1         [[buffer(1)]],
    device const T*                  Y2         [[buffer(2)]],
    device const WT*                 W2         [[buffer(3)]],
    device const T*                  U          [[buffer(4)]],
    device const float*              SCALE      [[buffer(5)]],
    device const WT*                 W_NEXT     [[buffer(6)]],
    device const T*                  W_ROUTE    [[buffer(7)]],
    device const uint*               IDX        [[buffer(8)]],
    device const WT*                 W_NORM2    [[buffer(9)]],
    device const float*              DOWN_SCALE [[buffer(10)]],
    device T*                        OUT        [[buffer(11)]],
    constant T1Gemma4PostFfnParams&  p          [[buffer(12)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[2u * (T1_NORM_TG / 32u)];
    const ulong base = ulong(row) * ulong(p.n);
    const uint i0 = t;
    const uint i1 = t + T1_NORM_TG;
    const uint i2 = t + 2u * T1_NORM_TG;
    const uint i3 = t + 3u * T1_NORM_TG;

    float m0 = 0.0f;
    float m1 = 0.0f;
    float m2 = 0.0f;
    float m3 = 0.0f;
    if (p.has_combine != 0u) {
        const ulong k_base = ulong(row) * ulong(p.top_k);
        bool bad_e = false;
        for (uint k = 0; k < p.top_k; ++k) {
            float wk = t1_to_f32(W_ROUTE[k_base + k]);
            if (p.has_down_scale != 0u) {
                const uint e = IDX[k_base + k];
                if (e >= p.num_experts) {
                    bad_e = true;
                } else {
                    wk *= DOWN_SCALE[e];
                }
            }
            const ulong d_base = (k_base + ulong(k)) * ulong(p.n);
            if (i0 < p.n) m0 += wk * t1_to_f32(Y2[d_base + i0]);
            if (i1 < p.n) m1 += wk * t1_to_f32(Y2[d_base + i1]);
            if (i2 < p.n) m2 += wk * t1_to_f32(Y2[d_base + i2]);
            if (i3 < p.n) m3 += wk * t1_to_f32(Y2[d_base + i3]);
        }
        if (bad_e) {
            const T qnan = t1_norm_store_exact<T>(as_type<float>(0x7fc00000u));
            if (i0 < p.n) OUT[base + i0] = qnan;
            if (i1 < p.n) OUT[base + i1] = qnan;
            if (i2 < p.n) OUT[base + i2] = qnan;
            if (i3 < p.n) OUT[base + i3] = qnan;
            if (p.has_next != 0u) {
                const ulong h_base = ulong(p.rows) * ulong(p.n) + base;
                if (i0 < p.n) OUT[h_base + i0] = qnan;
                if (i1 < p.n) OUT[h_base + i1] = qnan;
                if (i2 < p.n) OUT[h_base + i2] = qnan;
                if (i3 < p.n) OUT[h_base + i3] = qnan;
            }
            return;
        }
        m0 = (i0 < p.n) ? t1_to_f32(t1_norm_store_exact<T>(m0)) : 0.0f;
        m1 = (i1 < p.n) ? t1_to_f32(t1_norm_store_exact<T>(m1)) : 0.0f;
        m2 = (i2 < p.n) ? t1_to_f32(t1_norm_store_exact<T>(m2)) : 0.0f;
        m3 = (i3 < p.n) ? t1_to_f32(t1_norm_store_exact<T>(m3)) : 0.0f;
    }

    float v0 = (i0 < p.n) ? t1_to_f32(YD1[base + i0]) : 0.0f;
    float v1 = (i1 < p.n) ? t1_to_f32(YD1[base + i1]) : 0.0f;
    float v2 = (i2 < p.n) ? t1_to_f32(YD1[base + i2]) : 0.0f;
    float v3 = (i3 < p.n) ? t1_to_f32(YD1[base + i3]) : 0.0f;
    const float sq1 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    if (p.has_combine != 0u) {
        const float sq_m = m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
        const float2 sums = t1_norm_tg_sum2(sq1, sq_m, partial, lane, sg);
        const float r1 = rsqrt(sums.x / float(p.n) + p.eps1);
        const float r_m = rsqrt(sums.y / float(p.n) + p.eps_y2);
        if (i0 < p.n) {
            const float y1 = t1_to_f32(t1_norm_store_exact<T>((v0 * r1) * t1_to_f32(W1[i0])));
            const float y2 = t1_to_f32(t1_norm_store_exact<T>((m0 * r_m) * t1_to_f32(W_NORM2[i0])));
            v0 = t1_to_f32(t1_norm_store_exact<T>(y1 + y2));
        }
        if (i1 < p.n) {
            const float y1 = t1_to_f32(t1_norm_store_exact<T>((v1 * r1) * t1_to_f32(W1[i1])));
            const float y2 = t1_to_f32(t1_norm_store_exact<T>((m1 * r_m) * t1_to_f32(W_NORM2[i1])));
            v1 = t1_to_f32(t1_norm_store_exact<T>(y1 + y2));
        }
        if (i2 < p.n) {
            const float y1 = t1_to_f32(t1_norm_store_exact<T>((v2 * r1) * t1_to_f32(W1[i2])));
            const float y2 = t1_to_f32(t1_norm_store_exact<T>((m2 * r_m) * t1_to_f32(W_NORM2[i2])));
            v2 = t1_to_f32(t1_norm_store_exact<T>(y1 + y2));
        }
        if (i3 < p.n) {
            const float y1 = t1_to_f32(t1_norm_store_exact<T>((v3 * r1) * t1_to_f32(W1[i3])));
            const float y2 = t1_to_f32(t1_norm_store_exact<T>((m3 * r_m) * t1_to_f32(W_NORM2[i3])));
            v3 = t1_to_f32(t1_norm_store_exact<T>(y1 + y2));
        }
    } else {
        const float r1 = rsqrt(t1_norm_tg_sum(sq1, partial, lane, sg) / float(p.n) + p.eps1);
        if (i0 < p.n) v0 = t1_to_f32(t1_norm_store_exact<T>(t1_to_f32(t1_norm_store_exact<T>((v0 * r1) * t1_to_f32(W1[i0]))) + t1_to_f32(Y2[base + i0])));
        if (i1 < p.n) v1 = t1_to_f32(t1_norm_store_exact<T>(t1_to_f32(t1_norm_store_exact<T>((v1 * r1) * t1_to_f32(W1[i1]))) + t1_to_f32(Y2[base + i1])));
        if (i2 < p.n) v2 = t1_to_f32(t1_norm_store_exact<T>(t1_to_f32(t1_norm_store_exact<T>((v2 * r1) * t1_to_f32(W1[i2]))) + t1_to_f32(Y2[base + i2])));
        if (i3 < p.n) v3 = t1_to_f32(t1_norm_store_exact<T>(t1_to_f32(t1_norm_store_exact<T>((v3 * r1) * t1_to_f32(W1[i3]))) + t1_to_f32(Y2[base + i3])));
    }
    const float sq2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    const float r2 = rsqrt(t1_norm_tg_sum(sq2, partial, lane, sg) / float(p.n) + p.eps2);

    const float sc = (p.has_scale != 0u) ? SCALE[0] : 1.0f;
    if (i0 < p.n) {
        T zt = t1_norm_store_exact<T>(t1_to_f32(U[base + i0]) + t1_to_f32(t1_norm_store_exact<T>((v0 * r2) * t1_to_f32(W2[i0]))));
        if (p.has_scale != 0u) zt = t1_norm_store_exact<T>(t1_to_f32(zt) * sc);
        OUT[base + i0] = zt;
        v0 = t1_to_f32(zt);
    }
    if (i1 < p.n) {
        T zt = t1_norm_store_exact<T>(t1_to_f32(U[base + i1]) + t1_to_f32(t1_norm_store_exact<T>((v1 * r2) * t1_to_f32(W2[i1]))));
        if (p.has_scale != 0u) zt = t1_norm_store_exact<T>(t1_to_f32(zt) * sc);
        OUT[base + i1] = zt;
        v1 = t1_to_f32(zt);
    }
    if (i2 < p.n) {
        T zt = t1_norm_store_exact<T>(t1_to_f32(U[base + i2]) + t1_to_f32(t1_norm_store_exact<T>((v2 * r2) * t1_to_f32(W2[i2]))));
        if (p.has_scale != 0u) zt = t1_norm_store_exact<T>(t1_to_f32(zt) * sc);
        OUT[base + i2] = zt;
        v2 = t1_to_f32(zt);
    }
    if (i3 < p.n) {
        T zt = t1_norm_store_exact<T>(t1_to_f32(U[base + i3]) + t1_to_f32(t1_norm_store_exact<T>((v3 * r2) * t1_to_f32(W2[i3]))));
        if (p.has_scale != 0u) zt = t1_norm_store_exact<T>(t1_to_f32(zt) * sc);
        OUT[base + i3] = zt;
        v3 = t1_to_f32(zt);
    }

    if (p.has_next != 0u) {
        const float sq3 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        const float r3 = rsqrt(t1_norm_tg_sum(sq3, partial, lane, sg) / float(p.n) + p.eps3);
        const ulong h_base = ulong(p.rows) * ulong(p.n) + base;
        if (i0 < p.n) OUT[h_base + i0] = t1_norm_store_exact<T>((v0 * r3) * t1_to_f32(W_NEXT[i0]));
        if (i1 < p.n) OUT[h_base + i1] = t1_norm_store_exact<T>((v1 * r3) * t1_to_f32(W_NEXT[i1]));
        if (i2 < p.n) OUT[h_base + i2] = t1_norm_store_exact<T>((v2 * r3) * t1_to_f32(W_NEXT[i2]));
        if (i3 < p.n) OUT[h_base + i3] = t1_norm_store_exact<T>((v3 * r3) * t1_to_f32(W_NEXT[i3]));
    }
}

struct T1MlaKvPrepParams {
    uint rows;
    uint t;
    uint d_c;
    uint d_r;
    float eps;
    uint traditional;
    uint _pad0;
    uint _pad1;
};

constant constexpr uint T1_MLA_KV_PREP_TG = 256;

// Tier T1 fused MLA latent KV preparation (`ExecMode::Fast`, `deepseek2.rs`):
//   kv_raw [B, T, d_c + d_r] -> z_new [B, 1, T, d_c + d_r]
//   z_new[..., :d_c] = R(rms_norm(kv_raw[..., :d_c], w_norm, eps))
//   z_new[..., d_c:] = R(rope(kv_raw[..., d_c:], cos[t], sin[t], traditional))
// One 256-thread threadgroup (8 SGs) per (b, t) row: 32 B SRAM, 1 barrier.
template <typename T, typename WT>
[[kernel, max_total_threads_per_threadgroup(T1_MLA_KV_PREP_TG)]] void t1_mla_kv_prep(
    device const T*              KV_RAW [[buffer(0)]],
    device const WT*             W      [[buffer(1)]],
    device const float*          COS    [[buffer(2)]],
    device const float*          SIN    [[buffer(3)]],
    device T*                    OUT    [[buffer(4)]],
    constant T1MlaKvPrepParams&  p      [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float partial[T1_MLA_KV_PREP_TG / 32u];
    const ulong stride = ulong(p.d_c + p.d_r);
    const ulong base = ulong(row) * stride;

    float acc = 0.0f;
    for (uint i = t; i < p.d_c; i += T1_MLA_KV_PREP_TG) {
        const float v = t1_to_f32(KV_RAW[base + i]);
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0u) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = lane < (T1_MLA_KV_PREP_TG / 32u) ? partial[lane] : 0.0f;
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(p.d_c) + p.eps);

    for (uint i = t; i < p.d_c; i += T1_MLA_KV_PREP_TG) {
        OUT[base + i] = t1_norm_store_exact<T>((t1_to_f32(KV_RAW[base + i]) * r) * t1_to_f32(W[i]));
    }

    const uint half_r = p.d_r >> 1;
    const ulong cs_base = ulong(row % p.t) * ulong(half_r);
    const ulong kpe_base = base + ulong(p.d_c);
    for (uint dd = t; dd < p.d_r; dd += T1_MLA_KV_PREP_TG) {
        uint j, partner;
        bool first;
        if (p.traditional != 0u) {
            j = dd >> 1;
            first = (dd & 1u) == 0u;
            partner = first ? (dd + 1u) : (dd - 1u);
        } else {
            first = dd < half_r;
            j = first ? dd : (dd - half_r);
            partner = first ? (dd + half_r) : (dd - half_r);
        }
        const float xv = t1_to_f32(KV_RAW[kpe_base + dd]);
        const float xp = t1_to_f32(KV_RAW[kpe_base + partner]);
        const float c = COS[cs_base + j];
        const float s = SIN[cs_base + j];
        OUT[kpe_base + dd] = t1_norm_store_exact<T>(first ? (xv * c - xp * s) : (xv * c + xp * s));
    }
}

// weights of the activation dtype, or f32 weights on narrower activations (the norm then runs in f32 and
// rounds once, as `RmsNorm::forward` does)
#define RX_T1_NORM_INST(DTAG, DTYPE, WTAG, WTYPE)                                                  \
    template [[host_name("t1_attn_norm_add_norm_" #DTAG "_" #WTAG)]]                               \
    [[kernel]] void t1_attn_norm_add_norm<DTYPE, WTYPE>(                                           \
        device const DTYPE*, device const WTYPE*, device const DTYPE*, device const WTYPE*,        \
        device DTYPE*, constant T1NormPairParams&, uint, uint, uint, uint);                        \
    template [[host_name("t1_attn_add_rms_norm_" #DTAG "_" #WTAG)]]                                \
    [[kernel]] void t1_attn_add_rms_norm<DTYPE, WTYPE>(                                            \
        device const DTYPE*, device const DTYPE*, device const WTYPE*,                             \
        device DTYPE*, constant T1AddNormParams&, uint, uint, uint, uint);                         \
    template [[host_name("t1_moe_combine_rms_norm_" #DTAG "_" #WTAG)]]                             \
    [[kernel]] void t1_moe_combine_rms_norm<DTYPE, WTYPE>(                                         \
        device const DTYPE*, device const DTYPE*, device const uint*, device const WTYPE*,         \
        device const float*, device DTYPE*, constant T1MoeCombineNormParams&,                      \
        uint, uint, uint, uint);                                                                   \
    template [[host_name("t1_gemma4_post_attn_norms_" #DTAG "_" #WTAG)]]                           \
    [[kernel]] void t1_gemma4_post_attn_norms<DTYPE, WTYPE>(                                       \
        device const DTYPE*, device const WTYPE*, device const DTYPE*, device const WTYPE*,        \
        device const WTYPE*, device const float*, device float*, constant T1Gemma4PostAttnParams&, \
        uint, uint, uint, uint);                                                                   \
    template [[host_name("t1_gemma4_post_ffn_norms_" #DTAG "_" #WTAG)]]                            \
    [[kernel]] void t1_gemma4_post_ffn_norms<DTYPE, WTYPE>(                                        \
        device const DTYPE*, device const WTYPE*, device const DTYPE*, device const WTYPE*,        \
        device const DTYPE*, device const float*, device const WTYPE*, device const DTYPE*,        \
        device const uint*, device const WTYPE*, device const float*, device DTYPE*,               \
        constant T1Gemma4PostFfnParams&, uint, uint, uint, uint);                                  \
    template [[host_name("t1_mla_kv_prep_" #DTAG "_" #WTAG)]]                                      \
    [[kernel]] void t1_mla_kv_prep<DTYPE, WTYPE>(                                                  \
        device const DTYPE*, device const WTYPE*, device const float*, device const float*,        \
        device DTYPE*, constant T1MlaKvPrepParams&, uint, uint, uint, uint);

RX_T1_NORM_INST(f32, float, f32, float)
RX_T1_NORM_INST(f16, half, f16, half)
RX_T1_NORM_INST(bf16, bfloat, bf16, bfloat)
RX_T1_NORM_INST(f16, half, f32, float)
RX_T1_NORM_INST(bf16, bfloat, f32, float)
