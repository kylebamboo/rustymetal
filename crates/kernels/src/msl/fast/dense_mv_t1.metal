// Tier T1 decode matvec (`ExecMode::Fast`): `out[b, n] = sum_k A[b, k] * B[b, k, n]` for one activation row
// per batch entry (`M == 1`), f16 / bf16 / f32 operands (plus mixed F32 activation x F16/BF16 weight -> F32),
// f32 accumulation, one rounding to the output type.
// The reduction over K is split across simdgroups and lanes (a fixed order, but not the T2 sequential
// chain), so results differ from the exact tier in the last bits only. Two layouts of B:
//   `nc` / `nc64`: B is N-contiguous (`b_cs == 1`, rows of N elements: the absorbed MLA `W_uk` / `W_uv`).
//                  Both 128-col (`NSG=8`) and 64-col (`NSG=4`) use the exact same 8-way K split and fixed
//                  reduction order, so `nc64` == `nc` and `f32_w{16,bf16}` == F32-widened `f32` at 0 ULP.
//   `kc`: B is K-contiguous (`b_rs == 1`, rows of K elements: a checkpoint `[N, K]` Linear weight); used for
//         narrow outputs (the MoE router), where the exact kernel has too few threadgroups to cover its tiles.

struct T1MvParams {
    uint n, k, batch, pad;
    long a_bs, a_off;
    long b_bs, b_rs, b_cs, b_off;
};

// `COLS_PER_TG == 128`: 8 simdgroups x 32 lanes (256 threads). A threadgroup owns 128 output columns of one
// batch entry; lane `l` holds columns `4 l .. 4 l + 3` and simdgroup `s` accumulates rows `k = s mod 8`.
// `COLS_PER_TG == 64`: 4 simdgroups x 32 lanes (128 threads). A threadgroup owns 64 output columns; half-warp
// `col_lane = lane & 15` holds columns `4 col_lane .. 4 col_lane + 3` and `k_slot = sg_id * 2 + (lane >> 4)`
// accumulates rows `k = k_slot mod 8` (identical 8-way K split and reduction order -> 0-ULP identical to 128-col).
template <typename TA, typename TB, typename OT, uint COLS_PER_TG>
[[kernel]] void t1_dense_mv_nc(
    device const TA*       A [[buffer(0)]],
    device const TB*       B [[buffer(1)]],
    device OT*             C [[buffer(2)]],
    constant T1MvParams&   P [[buffer(3)]],
    uint3                  tg    [[threadgroup_position_in_grid]],
    uint                   tid   [[thread_index_in_threadgroup]],
    uint                   sg_id [[simdgroup_index_in_threadgroup]],
    uint                   lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint K_STRIDE = 8u;
    constexpr uint UNROLL = 4u;
    constexpr uint COL_LANES = COLS_PER_TG / 4u;
    const uint batch = tg.y;
    if (batch >= P.batch) return; // uniform across the threadgroup
    const uint col_lane = (COLS_PER_TG == 128u) ? lane : (lane & 15u);
    const uint k_slot = (COLS_PER_TG == 128u) ? sg_id : (sg_id * 2u + (lane >> 4));
    const uint col0 = tg.x * COLS_PER_TG + col_lane * 4u;
    const bool active = col0 < P.n;
    device const TA* a = A + P.a_off + long(batch) * P.a_bs;
    device const TB* b = B + P.b_off + long(batch) * P.b_bs + col0;

    float4 acc = float4(0.0f);
    uint k = k_slot;
    for (; k + (UNROLL - 1u) * K_STRIDE < P.k; k += UNROLL * K_STRIDE) {
        float av[UNROLL];
        vec<TB, 4> bv[UNROLL];
        _Pragma("unroll") for (uint u = 0u; u < UNROLL; ++u) {
            av[u] = float(a[k + u * K_STRIDE]);
            bv[u] = active ? *reinterpret_cast<device const vec<TB, 4>*>(b + long(k + u * K_STRIDE) * P.b_rs)
                           : vec<TB, 4>(0);
        }
        _Pragma("unroll") for (uint u = 0u; u < UNROLL; ++u) acc = fma(float4(av[u]), float4(bv[u]), acc);
    }
    for (; k < P.k; k += K_STRIDE) {
        const vec<TB, 4> bv = active ? *reinterpret_cast<device const vec<TB, 4>*>(b + long(k) * P.b_rs) : vec<TB, 4>(0);
        acc = fma(float4(float(a[k])), float4(bv), acc);
    }

    threadgroup float4 red[K_STRIDE][COL_LANES];
    red[k_slot][col_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < COL_LANES) {
        float4 s = red[0][tid];
        _Pragma("unroll") for (uint i = 1u; i < K_STRIDE; ++i) s += red[i][tid];
        const uint c = tg.x * COLS_PER_TG + tid * 4u;
        if (c < P.n) {
            device OT* o = C + ulong(batch) * P.n + c;
            o[0] = OT(s.x);
            o[1] = OT(s.y);
            o[2] = OT(s.z);
            o[3] = OT(s.w);
        }
    }
}

// 4 simdgroups x 32 lanes. Simdgroup `s` of threadgroup `x` computes output column `4 x + s`: its lanes stride
// over K in steps of 8 elements (two vector loads of the row and of the activation) and a `simd_sum` merges them.
template <typename T, typename OT>
[[kernel]] void t1_dense_mv_kc(
    device const T*        A [[buffer(0)]],
    device const T*        B [[buffer(1)]],
    device OT*             C [[buffer(2)]],
    constant T1MvParams&   P [[buffer(3)]],
    uint3                  tg    [[threadgroup_position_in_grid]],
    uint                   sg_id [[simdgroup_index_in_threadgroup]],
    uint                   lane  [[thread_index_in_simdgroup]]
) {
    const uint batch = tg.y;
    const uint col = tg.x * 4u + sg_id;
    if (batch >= P.batch || col >= P.n) return;
    device const T* a = A + P.a_off + long(batch) * P.a_bs;
    device const T* b = B + P.b_off + long(batch) * P.b_bs + long(col) * P.b_cs;
    float s = 0.0f;
    for (uint k = lane * 8u; k < P.k; k += 256u) {
        const float4 x0 = float4(*reinterpret_cast<device const vec<T, 4>*>(a + k));
        const float4 x1 = float4(*reinterpret_cast<device const vec<T, 4>*>(a + k + 4u));
        const float4 w0 = float4(*reinterpret_cast<device const vec<T, 4>*>(b + k));
        const float4 w1 = float4(*reinterpret_cast<device const vec<T, 4>*>(b + k + 4u));
        s += dot(x0, w0) + dot(x1, w1);
    }
    s = simd_sum(s);
    if (lane == 0u) C[ulong(batch) * P.n + col] = OT(s);
}

// Multi-row K-contiguous decode GEMV (`M in 2..=8`, `T1DenseParams` defined in `dense_matmul_t1.metal`).
// 4 simdgroups x 32 lanes (128 threads), NR = 2 columns/simdgroup (BN = 8 columns/threadgroup),
// grid `(ceil(N / 8), 1, batch)`. Zero threadgroup memory and zero barriers: each lane strides over K
// in steps of 8 elements, loads weight vec4s once, and reuses them across up to MR activation rows.
template <typename In, typename Out, uint MR>
[[kernel]] void t1_dense_mv_kc_mr(
    device const In*        A [[buffer(0)]],
    device const In*        B [[buffer(1)]],
    device Out*             C [[buffer(2)]],
    constant T1DenseParams& P [[buffer(3)]],
    uint3                   tg    [[threadgroup_position_in_grid]],
    uint                    sg_id [[simdgroup_index_in_threadgroup]],
    uint                    lane  [[thread_index_in_simdgroup]]
) {
    const uint batch = tg.z;
    const uint col0 = tg.x * 8u + sg_id * 2u;
    if (batch >= P.batch || col0 >= P.n) return;
    const bool has1 = (col0 + 1u) < P.n;

    device const In* a_base = A + P.a_off + long(batch) * P.a_bs;
    device const In* b0 = B + P.b_off + long(batch) * P.b_bs + long(col0) * P.b_cs;
    device const In* b1 = has1 ? (b0 + P.b_cs) : b0;

    float acc[2][MR];
    _Pragma("unroll") for (uint m = 0u; m < MR; ++m) {
        acc[0][m] = 0.0f;
        acc[1][m] = 0.0f;
    }

    for (uint k = lane * 8u; k < P.k; k += 256u) {
        const float4 w0a = float4(*reinterpret_cast<device const vec<In, 4>*>(b0 + k));
        const float4 w0b = float4(*reinterpret_cast<device const vec<In, 4>*>(b0 + k + 4u));
        const float4 w1a = has1 ? float4(*reinterpret_cast<device const vec<In, 4>*>(b1 + k)) : float4(0.0f);
        const float4 w1b = has1 ? float4(*reinterpret_cast<device const vec<In, 4>*>(b1 + k + 4u)) : float4(0.0f);
        _Pragma("unroll") for (uint m = 0u; m < MR; ++m) {
            if (m < P.m) {
                device const In* am = a_base + long(m) * P.a_rs;
                const float4 xa = float4(*reinterpret_cast<device const vec<In, 4>*>(am + k));
                const float4 xb = float4(*reinterpret_cast<device const vec<In, 4>*>(am + k + 4u));
                acc[0][m] += dot(xa, w0a) + dot(xb, w0b);
                if (has1) {
                    acc[1][m] += dot(xa, w1a) + dot(xb, w1b);
                }
            }
        }
    }

    device Out* c_batch = C + ulong(batch) * ulong(P.m) * ulong(P.n);
    _Pragma("unroll") for (uint m = 0u; m < MR; ++m) {
        if (m < P.m) {
            const float s0 = simd_sum(acc[0][m]);
            if (lane == 0u) {
                c_batch[ulong(m) * ulong(P.n) + ulong(col0)] = t1_from_f32<Out>(s0);
            }
            if (has1) {
                const float s1 = simd_sum(acc[1][m]);
                if (lane == 0u) {
                    c_batch[ulong(m) * ulong(P.n) + ulong(col0 + 1u)] = t1_from_f32<Out>(s1);
                }
            }
        }
    }
}

RX_INSTANTIATE("t1_dense_mv_nc_f32",         t1_dense_mv_nc, float,  float,  float,  128)
RX_INSTANTIATE("t1_dense_mv_nc_f16",         t1_dense_mv_nc, half,   half,   half,   128)
RX_INSTANTIATE("t1_dense_mv_nc_f16_f32",     t1_dense_mv_nc, half,   half,   float,  128)
RX_INSTANTIATE("t1_dense_mv_nc_bf16",        t1_dense_mv_nc, bfloat, bfloat, bfloat, 128)
RX_INSTANTIATE("t1_dense_mv_nc_bf16_f32",    t1_dense_mv_nc, bfloat, bfloat, float,  128)
RX_INSTANTIATE("t1_dense_mv_nc_f32_w16",     t1_dense_mv_nc, float,  half,   float,  128)
RX_INSTANTIATE("t1_dense_mv_nc_f32_wbf16",   t1_dense_mv_nc, float,  bfloat, float,  128)

RX_INSTANTIATE("t1_dense_mv_nc64_f32",       t1_dense_mv_nc, float,  float,  float,  64)
RX_INSTANTIATE("t1_dense_mv_nc64_f16",       t1_dense_mv_nc, half,   half,   half,   64)
RX_INSTANTIATE("t1_dense_mv_nc64_f16_f32",   t1_dense_mv_nc, half,   half,   float,  64)
RX_INSTANTIATE("t1_dense_mv_nc64_bf16",      t1_dense_mv_nc, bfloat, bfloat, bfloat, 64)
RX_INSTANTIATE("t1_dense_mv_nc64_bf16_f32",  t1_dense_mv_nc, bfloat, bfloat, float,  64)
RX_INSTANTIATE("t1_dense_mv_nc64_f32_w16",   t1_dense_mv_nc, float,  half,   float,  64)
RX_INSTANTIATE("t1_dense_mv_nc64_f32_wbf16", t1_dense_mv_nc, float,  bfloat, float,  64)
RX_INSTANTIATE("t1_dense_mv_kc_f32",      t1_dense_mv_kc, float,  float)
RX_INSTANTIATE("t1_dense_mv_kc_f16",      t1_dense_mv_kc, half,   half)
RX_INSTANTIATE("t1_dense_mv_kc_f16_f32",  t1_dense_mv_kc, half,   float)
RX_INSTANTIATE("t1_dense_mv_kc_bf16",     t1_dense_mv_kc, bfloat, bfloat)
RX_INSTANTIATE("t1_dense_mv_kc_bf16_f32", t1_dense_mv_kc, bfloat, float)

RX_INSTANTIATE("t1_dense_mv_kc_m4_f32",      t1_dense_mv_kc_mr, float,  float,  4)
RX_INSTANTIATE("t1_dense_mv_kc_m4_f16",      t1_dense_mv_kc_mr, half,   half,   4)
RX_INSTANTIATE("t1_dense_mv_kc_m4_f16_f32",  t1_dense_mv_kc_mr, half,   float,  4)
RX_INSTANTIATE("t1_dense_mv_kc_m4_bf16",     t1_dense_mv_kc_mr, bfloat, bfloat, 4)
RX_INSTANTIATE("t1_dense_mv_kc_m4_bf16_f32", t1_dense_mv_kc_mr, bfloat, float,  4)
RX_INSTANTIATE("t1_dense_mv_kc_m8_f32",      t1_dense_mv_kc_mr, float,  float,  8)
RX_INSTANTIATE("t1_dense_mv_kc_m8_f16",      t1_dense_mv_kc_mr, half,   half,   8)
RX_INSTANTIATE("t1_dense_mv_kc_m8_f16_f32",  t1_dense_mv_kc_mr, half,   float,  8)
RX_INSTANTIATE("t1_dense_mv_kc_m8_bf16",     t1_dense_mv_kc_mr, bfloat, bfloat, 8)
RX_INSTANTIATE("t1_dense_mv_kc_m8_bf16_f32", t1_dense_mv_kc_mr, bfloat, float,  8)
