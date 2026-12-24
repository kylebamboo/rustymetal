// Tier T1 NVFP4 matvec for M == 1 decode (`ExecMode::Fast`, contiguous 4-aligned activations,
// K multiple of 64) over compact `QS: U32 [N, K/8]` and `MT: U32 [N, 1 + K/64]` (`4.508 bpw` at
// K = 4096): word `0` of each row holds `row_scale_2` (`f32`), words `1..` hold 4 packed LE `u8`
// `UE4M3` block scales per 64-weight block.
//   - Lane `l` (`0..31`) walks 32-weight half-blocks `hblk = lane, lane + 32, ...`: streams
//     `float4 x[4]` per 16-weight sub-block into registers and reuses across `NR` rows (`2 * NR`
//     rows in `act`) for 0 register spills across all schedules.
//   - Per 16-weight sub-block: one `packed_uint2` (16 E2M1 nibbles) + one `u8` `UE4M3` scale from
//     the block's `d4` word, accumulating `sc * dot` via `t1_decode_mxfp4_x4` and
//     `t1_ue4m3_to_f32_half` (0-ULP match to `reference::gguf::nvfp4::ue4m3_to_f32`).
//   - `row_scale_2` is multiplied once at `lane == 0` after `simd_sum` (`0` B SRAM, `0` barriers).
// Not the exact tier: regroups per-16-weight dots and applies `row_scale_2` once after `simd_sum`.

template <typename T>
static inline void t1_nvfp4_load_x4(device const vec<T, 4>* xp, thread float4 (&x)[4]) {
    x[0] = float4(xp[0]);
    x[1] = float4(xp[1]);
    x[2] = float4(xp[2]);
    x[3] = float4(xp[3]);
}

// Pure in-register E2M1 x2 decode (0-ULP match to `T1_MXFP4[16]`, zero constant-table stack spill):
// packs the 8 magnitudes {0,1,2,3,4,6,8,12} in 0xC8643210u; nib == 8 yields +0.0f.
static inline float t1_nvfp4_nib(uint nib) {
    const float mag = float((0xC8643210u >> ((nib & 7u) << 2u)) & 0xfu);
    return (nib > 8u) ? -mag : mag;
}

static inline float4 t1_nvfp4_x4(uint x) {
    return float4(
        t1_nvfp4_nib(x & 0xfu),
        t1_nvfp4_nib((x >> 4u) & 0xfu),
        t1_nvfp4_nib((x >> 8u) & 0xfu),
        t1_nvfp4_nib((x >> 12u) & 0xfu)
    );
}

static inline float t1_nvfp4_sub16_dot(
    device const uint* QS,
    device const uint* MT,
    ulong row,
    ulong q_row_w,
    ulong m_row_w,
    uint sub16,
    const thread float4 (&x)[4]
) {
    const packed_uint2 q = *reinterpret_cast<device const packed_uint2*>(QS + row * q_row_w + ulong(sub16) * 2ul);
    const uint d4 = MT[row * m_row_w + 1ul + ulong(sub16 >> 2u)];
    const float sc = t1_ue4m3_to_f32_half((d4 >> ((sub16 & 3u) << 3u)) & 0xffu);
    const float d = dot(x[0], t1_nvfp4_x4(q.x))
                  + dot(x[1], t1_nvfp4_x4(q.x >> 16u))
                  + dot(x[2], t1_nvfp4_x4(q.y))
                  + dot(x[3], t1_nvfp4_x4(q.y >> 16u));
    return sc * d;
}

template <typename T, uint NR, uint NSG, bool ADD_RES>
static inline void t1_nvfp4_qmv_body(
    device const T*          A,
    device const uint*       QS,
    device const uint*       MT,
    device T*                C,
    device const T*          RES,
    constant T1GgufParams&   p,
    uint3                    tg,
    uint                     sg_id,
    uint                     lane
) {
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint n_hblk = p.k >> 5u;
    const ulong q_row_w = ulong(p.k >> 3u);
    const ulong m_row_w = 1ul + ulong(p.k >> 6u);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;
    for (uint hblk = lane; hblk < n_hblk; hblk += 32u) {
        device const vec<T, 4>* xp = a4 + ulong(hblk) * 8ul;
        const uint sub0 = hblk << 1u;
        float4 x[4];
        t1_nvfp4_load_x4<T>(xp, x);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong row = ulong(min(n_base + r, p.n - 1u));
            acc[r] += t1_nvfp4_sub16_dot(QS, MT, row, q_row_w, m_row_w, sub0, x);
        }
        t1_nvfp4_load_x4<T>(xp + 4u, x);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong row = ulong(min(n_base + r, p.n - 1u));
            acc[r] += t1_nvfp4_sub16_dot(QS, MT, row, q_row_w, m_row_w, sub0 + 1u, x);
        }
    }
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) {
            const float row_s2 = as_type<float>(MT[ulong(n_base + r) * m_row_w]);
            const float val = s * row_s2;
            const ulong idx = ulong(b) * p.n + n_base + r;
            C[idx] = ADD_RES ? t1_matmul_add_store<T>(val, RES[idx]) : t1_from_f32<T>(val);
        }
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_nvfp4_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_nvfp4_qmv_body<T, NR, NSG, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_nvfp4_qmv_add(
    device const T*          A   [[buffer(0)]],
    device const uint*       QS  [[buffer(1)]],
    device const uint*       MT  [[buffer(2)]],
    device T*                C   [[buffer(3)]],
    constant T1GgufParams&   p   [[buffer(4)]],
    device const T*          RES [[buffer(5)]],
    uint3                    tg  [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_nvfp4_qmv_body<T, NR, NSG, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` are gate,
// rows `p.n..2 * p.n` are up (each carries its own per-row `row_scale_2` in `MT[row * m_row_w]`).
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_nvfp4_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint n_hblk = p.k >> 5u;
    const ulong q_row_w = ulong(p.k >> 3u);
    const ulong m_row_w = 1ul + ulong(p.k >> 6u);
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint hblk = lane; hblk < n_hblk; hblk += 32u) {
        device const vec<T, 4>* xp = a4 + ulong(hblk) * 8ul;
        const uint sub0 = hblk << 1u;
        float4 x[4];
        t1_nvfp4_load_x4<T>(xp, x);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong row = ulong(min(n_base + r, p.n - 1u));
            acc_g[r] += t1_nvfp4_sub16_dot(QS, MT, row, q_row_w, m_row_w, sub0, x);
            acc_u[r] += t1_nvfp4_sub16_dot(QS, MT, row + ulong(p.n), q_row_w, m_row_w, sub0, x);
        }
        t1_nvfp4_load_x4<T>(xp + 4u, x);
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            const ulong row = ulong(min(n_base + r, p.n - 1u));
            acc_g[r] += t1_nvfp4_sub16_dot(QS, MT, row, q_row_w, m_row_w, sub0 + 1u, x);
            acc_u[r] += t1_nvfp4_sub16_dot(QS, MT, row + ulong(p.n), q_row_w, m_row_w, sub0 + 1u, x);
        }
    }
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float g_sum = simd_sum(acc_g[r]);
        const float u_sum = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < p.n) {
            const float g = g_sum * as_type<float>(MT[ulong(col) * m_row_w]);
            const float u = u_sum * as_type<float>(MT[(ulong(col) + ulong(p.n)) * m_row_w]);
            float act;
            if (p.m != 0u) {
                const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
            } else {
                act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
            }
            C[ulong(b) * p.n + col] = t1_from_f32<T>(act * u);
        }
    }
}

#define RX_T1_NVFP4_INST(KIND, NR, NSG, DTAG, DTYPE)                                               \
    template [[host_name("t1_gguf_nvfp4_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                  \
    [[kernel]] void t1_nvfp4_##KIND<DTYPE, NR, NSG>(                                               \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_NVFP4_QMV_DT(NR, NSG)                                                                \
    RX_T1_NVFP4_INST(qmv, NR, NSG, f32, float)                                                     \
    RX_T1_NVFP4_INST(qmv, NR, NSG, f16, half)                                                      \
    RX_T1_NVFP4_INST(qmv, NR, NSG, bf16, bfloat)

#define RX_T1_NVFP4_ACT_DT(NR, NSG)                                                                \
    RX_T1_NVFP4_INST(act, NR, NSG, f32, float)                                                     \
    RX_T1_NVFP4_INST(act, NR, NSG, f16, half)                                                      \
    RX_T1_NVFP4_INST(act, NR, NSG, bf16, bfloat)

#define RX_T1_NVFP4_ADD_INST(NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_nvfp4_qmv_add_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_nvfp4_qmv_add<DTYPE, NR, NSG>(                                              \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);

#define RX_T1_NVFP4_QMV_ADD_DT(NR, NSG)                                                            \
    RX_T1_NVFP4_ADD_INST(NR, NSG, f32, float)                                                      \
    RX_T1_NVFP4_ADD_INST(NR, NSG, f16, half)                                                       \
    RX_T1_NVFP4_ADD_INST(NR, NSG, bf16, bfloat)

// Schedules selected by `nvfp4_schedule` (`eval/fast_quant.rs`)
RX_T1_NVFP4_QMV_DT(2, 2)
RX_T1_NVFP4_QMV_ADD_DT(2, 2)
RX_T1_NVFP4_QMV_DT(4, 2)
RX_T1_NVFP4_QMV_ADD_DT(4, 2)
RX_T1_NVFP4_QMV_DT(3, 4)
RX_T1_NVFP4_QMV_ADD_DT(3, 4)
RX_T1_NVFP4_ACT_DT(2, 4)
