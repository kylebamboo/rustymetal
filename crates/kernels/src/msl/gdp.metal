// Gated DeltaProduct (GDP-R, R = num_householder >= 1) Tier-2 Exact recurrence.
// Twin of `crates/reference/src/linear_attention.rs::gdp_column` (`docs/FP_CONTRACT_NEMOCHONK.md` §3).
//
// Inputs (f32, row-major, offsets applied at binding):
//   q     [B, T, Hk, Dk]
//   k     [B, T, R, Hk, Dk]
//   v     [B, T, R, Hv, Dv]
//   alpha [B, T, Hv]          (applied once per token at Householder step r == 0)
//   beta  [B, T, R, Hv]
//   s_in  [B, Hv, Dv, Dk]
//   pad   [B, T] (uint, optional when P.has_pad != 0; non-zero leaves state bit-identical & y = +0.0)
// Output: [state (B*Hv*Dv*Dk) | y (B*T*Hv*Dv)]. Never updates `s_in` in place.

#define RX_GDP_COLS 4u
#define RX_GDP_CPS  4u

// Mirrors `kernels::GdpParams` (layout checked by `gdp_params_layout`).
struct RxGdpParams {
    uint b;
    uint t;
    uint r;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint has_pad;
};

template <uint NE, uint CPS>
[[kernel]] void rx_gdp_f32(device const float*      q     [[buffer(0)]],
                           device const float*      k     [[buffer(1)]],
                           device const float*      v     [[buffer(2)]],
                           device const float*      alpha [[buffer(3)]],
                           device const float*      beta  [[buffer(4)]],
                           device const float*      s_in  [[buffer(5)]],
                           device const uint*       pad   [[buffer(6)]],
                           device float*            out   [[buffer(7)]],
                           constant RxGdpParams&    P     [[buffer(8)]],
                           uint3 tg   [[threadgroup_position_in_grid]],
                           uint  sg   [[simdgroup_index_in_threadgroup]],
                           uint  lane [[thread_index_in_simdgroup]]) {
    const uint j0 = (tg.x * RX_GDP_COLS + sg) * CPS;
    if (j0 >= P.dv) return; // uniform per simdgroup; no barriers below
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row0 = ((ulong(b) * P.hv + h) * P.dv + j0) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float s[CPS][NE];
    _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            s[c][e] = (i < P.dk && j0 + c < P.dv) ? s_in[row0 + ulong(c) * P.dk + i] : 0.0f;
        }
    }

    bool any_active = false;
    for (uint t = 0; t < P.t; ++t) {
        const ulong bt_idx = ulong(b) * P.t + t;
        const ulong y_base = (bt_idx * P.hv + h) * P.dv;
        if (P.has_pad != 0u && pad[bt_idx] != 0u) {
            // Bitwise pad invariance: skip all loads/arithmetic on s, emit +0.0 for y.
            if (lane < CPS && j0 + lane < P.dv) y[y_base + j0 + lane] = 0.0f;
            continue;
        }
        any_active = true;

        const float a = alpha[bt_idx * P.hv + h];
        for (uint r = 0; r < P.r; ++r) {
            const ulong btr = bt_idx * P.r + r;
            const ulong k_base = (btr * P.hk + kh) * P.dk;
            const ulong g = btr * P.hv + h;
            const float bt = beta[g];

            float kk[NE];
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + RX_SIMD * e;
                kk[e] = i < P.dk ? k[k_base + i] : 0.0f;
            }
            float vj[CPS];
            _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
                vj[c] = j0 + c < P.dv ? v[g * P.dv + j0 + c] : 0.0f;
            }

            float p[CPS];
            _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
                p[c] = 0.0f;
                _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                    const uint i = lane + RX_SIMD * e;
                    if (i < P.dk) {
                        if (r == 0u) s[c][e] = s[c][e] * a;
                        p[c] = fma(s[c][e], kk[e], p[c]);
                    }
                }
            }
            _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
                const float kv = rx_butterfly_sum(p[c]);
                const float d = (vj[c] - kv) * bt;
                _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                    const uint i = lane + RX_SIMD * e;
                    if (i < P.dk) {
                        s[c][e] = fma(kk[e], d, s[c][e]);
                    }
                }
            }
        }

        // Single readout per token after all R Householder updates (0 wasted s*q on r < R-1).
        const ulong q_base = (bt_idx * P.hk + kh) * P.dk;
        float qq[NE];
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            qq[e] = i < P.dk ? q[q_base + i] : 0.0f;
        }
        float mine = 0.0f;
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            float o = 0.0f;
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + RX_SIMD * e;
                if (i < P.dk) o = fma(s[c][e], qq[e], o);
            }
            const float oc = rx_butterfly_sum(o);
            if (lane == c) mine = oc;
        }
        if (lane < CPS && j0 + lane < P.dv) y[y_base + j0 + lane] = canon(mine);
    }

    if (!any_active) {
        // All-pad row: raw 32-bit copy preserves NaN payloads, -0.0, and subnormals verbatim.
        device const uint* s_in_u = reinterpret_cast<device const uint*>(s_in);
        device uint* out_u = reinterpret_cast<device uint*>(out);
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + RX_SIMD * e;
                if (i < P.dk && j0 + c < P.dv) {
                    const ulong idx = row0 + ulong(c) * P.dk + i;
                    out_u[idx] = s_in_u[idx];
                }
            }
        }
    } else {
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + RX_SIMD * e;
                if (i < P.dk && j0 + c < P.dv) out[row0 + ulong(c) * P.dk + i] = canon(s[c][e]);
            }
        }
    }
}

RX_INSTANTIATE("gdp_f32_e1", rx_gdp_f32, 1, RX_GDP_CPS)
RX_INSTANTIATE("gdp_f32_e2", rx_gdp_f32, 2, RX_GDP_CPS)
RX_INSTANTIATE("gdp_f32_e3", rx_gdp_f32, 3, RX_GDP_CPS)
RX_INSTANTIATE("gdp_f32_e4", rx_gdp_f32, 4, RX_GDP_CPS)
RX_INSTANTIATE("gdp_f32_e5", rx_gdp_f32, 5, RX_GDP_CPS)
RX_INSTANTIATE("gdp_f32_e6", rx_gdp_f32, 6, RX_GDP_CPS)
RX_INSTANTIATE("gdp_f32_e7", rx_gdp_f32, 7, RX_GDP_CPS)
RX_INSTANTIATE("gdp_f32_e8", rx_gdp_f32, 8, RX_GDP_CPS)

RX_INSTANTIATE("gdp_t1_f32_e1", rx_gdp_f32, 1, 1)
RX_INSTANTIATE("gdp_t1_f32_e2", rx_gdp_f32, 2, 1)
RX_INSTANTIATE("gdp_t1_f32_e3", rx_gdp_f32, 3, 1)
RX_INSTANTIATE("gdp_t1_f32_e4", rx_gdp_f32, 4, 1)
RX_INSTANTIATE("gdp_t1_f32_e5", rx_gdp_f32, 5, 1)
RX_INSTANTIATE("gdp_t1_f32_e6", rx_gdp_f32, 6, 1)
RX_INSTANTIATE("gdp_t1_f32_e7", rx_gdp_f32, 7, 1)
RX_INSTANTIATE("gdp_t1_f32_e8", rx_gdp_f32, 8, 1)

// Layout echo checked by `crates/kernels` unit test against `GdpParams::to_bytes`.
kernel void gdp_params_layout(constant RxGdpParams& P [[buffer(0)]], device uint* y [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxGdpParams));
        y[1] = P.b; y[2] = P.t; y[3] = P.r; y[4] = P.hk;
        y[5] = P.hv; y[6] = P.dk; y[7] = P.dv; y[8] = P.has_pad;
    }
}
