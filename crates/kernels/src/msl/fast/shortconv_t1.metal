// Tier T1 fused causal depthwise shortconv for Inkling 2 (`ExecMode::Fast`).
// Computes static K-tap conv + optional global dynamic KV head taps + residual + rsqrt(n_eff)
// in a single Metal dispatch (replacing ~16-24 ops per shortconv call x 192 calls/token).

struct T1ShortConvParams {
    uint b;
    uint t;
    uint c;
    uint k;
    uint h_kv;
    uint has_dyn;
    float scale;
    uint _pad;
};

template <typename T>
[[kernel]] void t1_attn_shortconv(
    device const float*        PAST [[buffer(0)]],
    device const T*            CUR  [[buffer(1)]],
    device const float*        W    [[buffer(2)]],
    device const float*        DYN  [[buffer(3)]],
    device T*                  OUT  [[buffer(4)]],
    constant T1ShortConvParams& p   [[buffer(5)]],
    uint                       gid  [[thread_position_in_grid]]
) {
    const ulong total = ulong(p.b) * ulong(p.t) * ulong(p.c);
    if (ulong(gid) >= total) return;
    const uint c_idx = gid % p.c;
    const uint bt = gid / p.c;
    const uint t_idx = bt % p.t;
    const uint b_idx = bt / p.t;
    const uint km1 = p.k - 1u;

    const ulong past_base = ulong(b_idx) * ulong(km1) * ulong(p.c) + ulong(c_idx);
    const ulong cur_base = ulong(b_idx) * ulong(p.t) * ulong(p.c) + ulong(c_idx);
    const float cur_val = t1_to_f32(CUR[cur_base + ulong(t_idx) * ulong(p.c)]);

    float acc = 0.0f;
    for (uint j = 0u; j < p.k; ++j) {
        const uint pos = j + t_idx;
        const float xv = (pos < km1)
            ? PAST[past_base + ulong(pos) * ulong(p.c)]
            : t1_to_f32(CUR[cur_base + ulong(pos - km1) * ulong(p.c)]);
        acc = fma(xv, W[ulong(j) * ulong(p.c) + ulong(c_idx)], acc);
    }

    if (p.has_dyn != 0u) {
        const uint d_h = p.c / p.h_kv;
        const uint h_idx = c_idx / d_h;
        const ulong dyn_base = (ulong(bt) * ulong(p.h_kv) + ulong(h_idx)) * ulong(p.k);
        for (uint lag = 0u; lag < p.k; ++lag) {
            const uint pos = (km1 - lag) + t_idx;
            const float xv = (pos < km1)
                ? PAST[past_base + ulong(pos) * ulong(p.c)]
                : t1_to_f32(CUR[cur_base + ulong(pos - km1) * ulong(p.c)]);
            acc = fma(xv, DYN[dyn_base + ulong(lag)], acc);
        }
    }

    OUT[cur_base + ulong(t_idx) * ulong(p.c)] = t1_from_f32<T>((cur_val + acc) * p.scale);
}

#define RX_T1_SHORTCONV_INST(DTAG, DTYPE)                                                          \
    template [[host_name("t1_attn_shortconv_" #DTAG)]]                                             \
    [[kernel]] void t1_attn_shortconv<DTYPE>(                                                      \
        device const float*, device const DTYPE*, device const float*, device const float*,        \
        device DTYPE*, constant T1ShortConvParams&, uint);

RX_T1_SHORTCONV_INST(f32, float)
RX_T1_SHORTCONV_INST(f16, half)
RX_T1_SHORTCONV_INST(bf16, bfloat)

// Tier T1 fused LFM2 / LFM2-MoE gated short-convolution (`ExecMode::Fast`,
// `docs/FP_CONTRACT_LFM2.md` §5.1; distinct from Inkling 2 `t1_attn_shortconv` above).
// Inputs: `PROJ [B, T, 3*D]` (`[b | c | x]`, F32), `PAST [B, K-1, D]` (F32), `CONV_W [D, K]` (F32).
// Packed single output `OUT [B * (T + K - 1), D]` (F32):
//   rows `0..B*T` = `y [B, T, D]`, rows `B*T..B*(T+K-1)` = `next [B, K-1, D]`.
struct T1Lfm2ShortConvParams {
    uint b;
    uint d;
    uint k;
    uint t;
};

static inline float t1_lfm2_canon_f32(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u)
        ? as_type<float>(0x7fc00000u)
        : x;
}

[[kernel]] void t1_lfm2_shortconv_decode(
    device const float*             PROJ   [[buffer(0)]],
    device const float*             PAST   [[buffer(1)]],
    device const float*             CONV_W [[buffer(2)]],
    device float*                   OUT    [[buffer(3)]],
    constant T1Lfm2ShortConvParams& p      [[buffer(4)]],
    uint                            gid    [[thread_position_in_grid]]
) {
    const ulong bd = ulong(p.b) * ulong(p.d);
    if (ulong(gid) >= bd) return;
    const uint d_idx = gid % p.d;
    const uint b_idx = gid / p.d;
    const uint km1 = p.k - 1u;

    const ulong proj_base = ulong(b_idx) * (3ul * ulong(p.d));
    const float b_val = PROJ[proj_base + ulong(d_idx)];
    const float c_val = PROJ[proj_base + ulong(p.d) + ulong(d_idx)];
    const float x_val = PROJ[proj_base + 2ul * ulong(p.d) + ulong(d_idx)];
    const float bx = t1_lfm2_canon_f32(b_val * x_val);

    const ulong past_base = ulong(b_idx) * ulong(km1) * ulong(p.d) + ulong(d_idx);
    const ulong next_base = bd + past_base;
    const ulong w_base = ulong(d_idx) * ulong(p.k);

    // Persistent conv-state rows [B, K - 1, D]: bit-exact 32-bit shift of PAST[1..K-1], then R(b * x).
    device const uint* past_u32 = reinterpret_cast<device const uint*>(PAST);
    device uint* out_u32 = reinterpret_cast<device uint*>(OUT);
    for (uint r = 0u; r + 1u < km1; ++r) {
        out_u32[next_base + ulong(r) * ulong(p.d)] =
            past_u32[past_base + ulong(r + 1u) * ulong(p.d)];
    }
    OUT[next_base + ulong(km1 - 1u) * ulong(p.d)] = bx;

    // Causal K-tap depthwise conv in ascending tap order j = 0..K-1, then y = c * conv.
    float acc = PAST[past_base] * CONV_W[w_base];
    for (uint j = 1u; j < km1; ++j) {
        const float tap = PAST[past_base + ulong(j) * ulong(p.d)];
        acc += tap * CONV_W[w_base + ulong(j)];
    }
    acc += bx * CONV_W[w_base + ulong(km1)];
    OUT[ulong(b_idx) * ulong(p.d) + ulong(d_idx)] = t1_lfm2_canon_f32(c_val * acc);
}

// Tier T1 fused multi-token (`T >= 2`) LFM2 / LFM2-MoE gated short-convolution prefill (`ExecMode::Fast`,
// `docs/FP_CONTRACT_LFM2.md` §5.1). Scoped to `math_mode(safe)` + `contract(off)` so prefill matches T2
// `conv_of_rows` + `c * conv` at 0-ULP (`to_bits()`) without affecting `t1_lfm2_shortconv_decode` or
// downstream `Domain::FastAttn` kernels.
// Grid: `(ceil(D / 32), ceil(T / 64), B)`, threadgroup `(32, 8, 1)` = 256 threads.
[[kernel]] void t1_lfm2_shortconv_prefill(
    device const float*             PROJ   [[buffer(0)]],
    device const float*             PAST   [[buffer(1)]],
    device const float*             CONV_W [[buffer(2)]],
    device float*                   OUT    [[buffer(3)]],
    constant T1Lfm2ShortConvParams& p      [[buffer(4)]],
    uint3                           tg_id  [[threadgroup_position_in_grid]],
    uint3                           tid    [[thread_position_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    constexpr uint C_TILE = 32u;
    constexpr uint T_CHUNK = 64u;
    constexpr uint MAX_K_LOCAL = 8u;
    constexpr uint TY = 8u;

    const uint bi = tg_id.z;
    const uint t0 = tg_id.y * T_CHUNK;
    if (bi >= p.b || t0 >= p.t) return;

    const uint lx = tid.x;
    const uint ly = tid.y;
    const uint d_idx = tg_id.x * C_TILE + lx;
    const uint km1 = p.k - 1u;
    const uint n_t = min(T_CHUNK, p.t - t0);
    const bool is_last_chunk = (p.t - t0) <= T_CHUNK;

    const ulong d_ul = ulong(p.d);
    const ulong proj_stride = 3ul * d_ul;
    const ulong b_t_base = ulong(bi) * ulong(p.t);
    const ulong b_past_base = ulong(bi) * ulong(km1);
    const ulong bt_elems = ulong(p.b) * ulong(p.t) * d_ul;

    device const uint* past_u32 = reinterpret_cast<device const uint*>(PAST);
    device uint* out_u32 = reinterpret_cast<device uint*>(OUT);

    threadgroup float s_bx[T_CHUNK + MAX_K_LOCAL - 1u][C_TILE];
    threadgroup float s_w[MAX_K_LOCAL][C_TILE];

    if (p.k <= MAX_K_LOCAL) {
        if (d_idx < p.d) {
            if (ly < p.k) {
                s_w[ly][lx] = CONV_W[ulong(d_idx) * ulong(p.k) + ulong(ly)];
            }
            const uint stage_len = n_t + km1;
            for (uint s = ly; s < stage_len; s += TY) {
                const uint xp_pos = t0 + s;
                float v;
                if (xp_pos < km1) {
                    v = PAST[(b_past_base + ulong(xp_pos)) * d_ul + ulong(d_idx)];
                } else {
                    const ulong prow = (b_t_base + ulong(xp_pos - km1)) * proj_stride;
                    v = t1_lfm2_canon_f32(PROJ[prow + ulong(d_idx)] * PROJ[prow + 2ul * d_ul + ulong(d_idx)]);
                }
                s_bx[s][lx] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_idx < p.d) {
            const float w0 = s_w[0][lx];
            for (uint r = ly; r < n_t; r += TY) {
                float acc = s_bx[r][lx] * w0;
                for (uint j = 1u; j < p.k; ++j) {
                    const float prod = s_bx[r + j][lx] * s_w[j][lx];
                    acc = acc + prod;
                }
                const ulong row_idx = b_t_base + ulong(t0 + r);
                const float cv = PROJ[row_idx * proj_stride + d_ul + ulong(d_idx)];
                OUT[row_idx * d_ul + ulong(d_idx)] = t1_lfm2_canon_f32(cv * acc);
            }
            if (is_last_chunk) {
                for (uint r = ly; r < km1; r += TY) {
                    const ulong next_idx = bt_elems + (b_past_base + ulong(r)) * d_ul + ulong(d_idx);
                    if (p.t + r < km1) {
                        const ulong past_idx = (b_past_base + ulong(p.t + r)) * d_ul + ulong(d_idx);
                        out_u32[next_idx] = past_u32[past_idx];
                    } else {
                        OUT[next_idx] = s_bx[n_t + r][lx];
                    }
                }
            }
        }
        return;
    }

    // Generic global fallback for K > MAX_K_LOCAL (same ascending tap order j = 0..K-1).
    if (d_idx >= p.d) return;
    const ulong w_base = ulong(d_idx) * ulong(p.k);
    for (uint r = ly; r < n_t; r += TY) {
        const uint ti = t0 + r;
        float tap0;
        if (ti < km1) {
            tap0 = PAST[(b_past_base + ulong(ti)) * d_ul + ulong(d_idx)];
        } else {
            const ulong prow = (b_t_base + ulong(ti - km1)) * proj_stride;
            tap0 = t1_lfm2_canon_f32(PROJ[prow + ulong(d_idx)] * PROJ[prow + 2ul * d_ul + ulong(d_idx)]);
        }
        float acc = tap0 * CONV_W[w_base];
        for (uint j = 1u; j < p.k; ++j) {
            const uint pos = ti + j;
            float tap;
            if (pos < km1) {
                tap = PAST[(b_past_base + ulong(pos)) * d_ul + ulong(d_idx)];
            } else {
                const ulong prow = (b_t_base + ulong(pos - km1)) * proj_stride;
                tap = t1_lfm2_canon_f32(PROJ[prow + ulong(d_idx)] * PROJ[prow + 2ul * d_ul + ulong(d_idx)]);
            }
            const float prod = tap * CONV_W[w_base + ulong(j)];
            acc = acc + prod;
        }
        const ulong row_idx = b_t_base + ulong(ti);
        const float cv = PROJ[row_idx * proj_stride + d_ul + ulong(d_idx)];
        OUT[row_idx * d_ul + ulong(d_idx)] = t1_lfm2_canon_f32(cv * acc);
    }
    if (is_last_chunk) {
        for (uint r = ly; r < km1; r += TY) {
            const ulong next_idx = bt_elems + (b_past_base + ulong(r)) * d_ul + ulong(d_idx);
            if (p.t + r < km1) {
                const ulong past_idx = (b_past_base + ulong(p.t + r)) * d_ul + ulong(d_idx);
                out_u32[next_idx] = past_u32[past_idx];
            } else {
                const ulong prow = (b_t_base + ulong(p.t + r - km1)) * proj_stride;
                OUT[next_idx] = t1_lfm2_canon_f32(PROJ[prow + ulong(d_idx)] * PROJ[prow + 2ul * d_ul + ulong(d_idx)]);
            }
        }
    }
}
