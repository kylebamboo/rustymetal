// Tier T1 fused Gated DeltaProduct (GDP-R) recurrence Metal kernels (`ExecMode::Fast`).
// Isolated in `Domain::FastGdp` (`t1_gdp_` prefix).
//
// Register-resident `float4` coalesced loads/stores + hardware `simd_sum`, 0 SRAM, 0 barriers,
// 0 register spills:
//   - `t1_gdp_f32_vec4_c1_e{1,2}` (`CPS = 1`, `T <= 4` decode/MTP): `Dk = 128` -> `NE4 = 1`
//     (1 `float4`/lane, 12 floats/thr, 384 Nano / 640 Flash TGs).
//   - `t1_gdp_f32_vec4_c2_e{1,2}` (`CPS = 2`, `T > 4` prefill): 2 value cols/SG sharing `k/q/a/b`.
//   - `t1_gdp_f32_e{1..8}`: scalar fallback for arbitrary `Dk` not divisible by 4.
// Native `pad_mask` skips padded tokens (`y = +0.0`) and copies all-pad state as raw bits.

struct T1GdpParams {
    uint b;
    uint t;
    uint r;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint has_pad;
};

constant uint T1_GDP_COLS = 4u;
constant uint T1_GDP_SIMD = 32u;

template <uint NE4, uint CPS>
[[kernel]] void t1_gdp_f32_vec4(device const float4*   q     [[buffer(0)]],
                                device const float4*   k     [[buffer(1)]],
                                device const float*    v     [[buffer(2)]],
                                device const float*    alpha [[buffer(3)]],
                                device const float*    beta  [[buffer(4)]],
                                device const float4*   s_in  [[buffer(5)]],
                                device const uint*     pad   [[buffer(6)]],
                                device float*          out   [[buffer(7)]],
                                constant T1GdpParams&  P     [[buffer(8)]],
                                uint3 tg   [[threadgroup_position_in_grid]],
                                uint  sg   [[simdgroup_index_in_threadgroup]],
                                uint  lane [[thread_index_in_simdgroup]]) {
    const uint j0 = (tg.x * T1_GDP_COLS + sg) * CPS;
    if (j0 >= P.dv) return;
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const uint dk4 = P.dk >> 2;
    const ulong row4 = ((ulong(b) * P.hv + h) * P.dv + j0) * dk4;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float4 s[CPS][NE4];
    _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
        _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
            const uint i4 = lane + T1_GDP_SIMD * e;
            s[c][e] = (i4 < dk4 && j0 + c < P.dv) ? s_in[row4 + ulong(c) * dk4 + i4] : float4(0.0f);
        }
    }

    bool any_active = false;
    for (uint t = 0; t < P.t; ++t) {
        const ulong bt_idx = ulong(b) * P.t + t;
        const ulong y_base = (bt_idx * P.hv + h) * P.dv;
        if (P.has_pad != 0u && pad[bt_idx] != 0u) {
            if (lane < CPS && j0 + lane < P.dv) y[y_base + j0 + lane] = 0.0f;
            continue;
        }
        any_active = true;

        const float a = alpha[bt_idx * P.hv + h];
        for (uint r = 0; r < P.r; ++r) {
            const ulong btr = bt_idx * P.r + r;
            const ulong k4_base = (btr * P.hk + kh) * dk4;
            const ulong g = btr * P.hv + h;
            const float bt = beta[g];

            float4 kk[NE4];
            _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
                const uint i4 = lane + T1_GDP_SIMD * e;
                kk[e] = i4 < dk4 ? k[k4_base + i4] : float4(0.0f);
            }
            _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
                const float vj = j0 + c < P.dv ? v[g * P.dv + j0 + c] : 0.0f;
                float p = 0.0f;
                _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
                    const uint i4 = lane + T1_GDP_SIMD * e;
                    if (i4 < dk4) {
                        if (r == 0u) s[c][e] = s[c][e] * a;
                        p += dot(s[c][e], kk[e]);
                    }
                }
                const float kv = simd_sum(p);
                const float4 dv4 = float4((vj - kv) * bt);
                _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
                    const uint i4 = lane + T1_GDP_SIMD * e;
                    if (i4 < dk4) s[c][e] = fma(kk[e], dv4, s[c][e]);
                }
            }
        }

        const ulong q4_base = (bt_idx * P.hk + kh) * dk4;
        float4 qq[NE4];
        _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
            const uint i4 = lane + T1_GDP_SIMD * e;
            qq[e] = i4 < dk4 ? q[q4_base + i4] : float4(0.0f);
        }
        float mine = 0.0f;
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            float o = 0.0f;
            _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
                const uint i4 = lane + T1_GDP_SIMD * e;
                if (i4 < dk4) o += dot(s[c][e], qq[e]);
            }
            const float oc = simd_sum(o);
            if (lane == c) mine = oc;
        }
        if (lane < CPS && j0 + lane < P.dv) y[y_base + j0 + lane] = mine;
    }

    if (!any_active) {
        // Copy raw bits to preserve NaN payloads, -0.0, and subnormals.
        device const uint4* s_in_u4 = reinterpret_cast<device const uint4*>(s_in);
        device uint4* out_u4 = reinterpret_cast<device uint4*>(out);
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
                const uint i4 = lane + T1_GDP_SIMD * e;
                if (i4 < dk4 && j0 + c < P.dv) {
                    const ulong idx = row4 + ulong(c) * dk4 + i4;
                    out_u4[idx] = s_in_u4[idx];
                }
            }
        }
    } else {
        device float4* s_out4 = (device float4*)out;
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            _Pragma("unroll") for (uint e = 0; e < NE4; ++e) {
                const uint i4 = lane + T1_GDP_SIMD * e;
                if (i4 < dk4 && j0 + c < P.dv) s_out4[row4 + ulong(c) * dk4 + i4] = s[c][e];
            }
        }
    }
}

RX_INSTANTIATE("t1_gdp_f32_vec4_c1_e1", t1_gdp_f32_vec4, 1, 1)
RX_INSTANTIATE("t1_gdp_f32_vec4_c1_e2", t1_gdp_f32_vec4, 2, 1)
RX_INSTANTIATE("t1_gdp_f32_vec4_c2_e1", t1_gdp_f32_vec4, 1, 2)
RX_INSTANTIATE("t1_gdp_f32_vec4_c2_e2", t1_gdp_f32_vec4, 2, 2)

template <uint NE>
[[kernel]] void t1_gdp_f32_scalar(device const float*    q     [[buffer(0)]],
                                  device const float*    k     [[buffer(1)]],
                                  device const float*    v     [[buffer(2)]],
                                  device const float*    alpha [[buffer(3)]],
                                  device const float*    beta  [[buffer(4)]],
                                  device const float*    s_in  [[buffer(5)]],
                                  device const uint*     pad   [[buffer(6)]],
                                  device float*          out   [[buffer(7)]],
                                  constant T1GdpParams&  P     [[buffer(8)]],
                                  uint3 tg   [[threadgroup_position_in_grid]],
                                  uint  sg   [[simdgroup_index_in_threadgroup]],
                                  uint  lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.x * T1_GDP_COLS + sg;
    if (j >= P.dv) return;
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row = ((ulong(b) * P.hv + h) * P.dv + j) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float s[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + T1_GDP_SIMD * e;
        s[e] = i < P.dk ? s_in[row + i] : 0.0f;
    }

    bool any_active = false;
    for (uint t = 0; t < P.t; ++t) {
        const ulong bt_idx = ulong(b) * P.t + t;
        const ulong y_base = (bt_idx * P.hv + h) * P.dv;
        if (P.has_pad != 0u && pad[bt_idx] != 0u) {
            if (lane == 0u) y[y_base + j] = 0.0f;
            continue;
        }
        any_active = true;

        const float a = alpha[bt_idx * P.hv + h];
        for (uint r = 0; r < P.r; ++r) {
            const ulong btr = bt_idx * P.r + r;
            const ulong k_base = (btr * P.hk + kh) * P.dk;
            const ulong g = btr * P.hv + h;
            const float bt = beta[g];
            const float vj = v[g * P.dv + j];

            float kk[NE];
            float p = 0.0f;
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + T1_GDP_SIMD * e;
                if (i < P.dk) {
                    kk[e] = k[k_base + i];
                    if (r == 0u) s[e] = s[e] * a;
                    p = fma(s[e], kk[e], p);
                } else {
                    kk[e] = 0.0f;
                }
            }
            const float d = (vj - simd_sum(p)) * bt;
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + T1_GDP_SIMD * e;
                if (i < P.dk) s[e] = fma(kk[e], d, s[e]);
            }
        }
        const ulong q_base = (bt_idx * P.hk + kh) * P.dk;
        float o = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + T1_GDP_SIMD * e;
            if (i < P.dk) o = fma(s[e], q[q_base + i], o);
        }
        o = simd_sum(o);
        if (lane == 0u) y[y_base + j] = o;
    }

    if (!any_active) {
        device const uint* s_in_u = reinterpret_cast<device const uint*>(s_in);
        device uint* out_u = reinterpret_cast<device uint*>(out);
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + T1_GDP_SIMD * e;
            if (i < P.dk) out_u[row + i] = s_in_u[row + i];
        }
    } else {
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + T1_GDP_SIMD * e;
            if (i < P.dk) out[row + i] = s[e];
        }
    }
}

RX_INSTANTIATE("t1_gdp_f32_e1", t1_gdp_f32_scalar, 1)
RX_INSTANTIATE("t1_gdp_f32_e2", t1_gdp_f32_scalar, 2)
RX_INSTANTIATE("t1_gdp_f32_e3", t1_gdp_f32_scalar, 3)
RX_INSTANTIATE("t1_gdp_f32_e4", t1_gdp_f32_scalar, 4)
RX_INSTANTIATE("t1_gdp_f32_e5", t1_gdp_f32_scalar, 5)
RX_INSTANTIATE("t1_gdp_f32_e6", t1_gdp_f32_scalar, 6)
RX_INSTANTIATE("t1_gdp_f32_e7", t1_gdp_f32_scalar, 7)
RX_INSTANTIATE("t1_gdp_f32_e8", t1_gdp_f32_scalar, 8)
