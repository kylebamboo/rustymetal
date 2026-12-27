// Tier T1 Q5_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the verbatim interleaved rows of `reference::gguf` (one u32 array per row, 16-byte aligned:
// per 256-element super-block 44 words = 176 bytes, the 4 header words `[d | dmin << 16, s0, s1, s2]`,
// 8 verbatim `qh` words (`qh[32]`: bit `s` of byte `l` is the 5th bit of element `32*s + l`), then
// 32 verbatim `qs` words in Q4_K nibble order; bound as both QS and META). 8 lanes per super-block
// (`j = lane & 7`, `c = j >> 1`, `h = j & 1`, `sb = lane >> 3; sb < nsb; sb += 4`): each lane owns
// 16 low-nibble + 16 high-nibble elements (32 weights/lane, 4 SBs/iter), unpacks `d`/`-dmin` scales
// directly from aligned 16 B `uint4` headers with zero `simd_shuffle` barriers, uses upfront 16 B
// `uint4` pair loads (`t1_q5k_pair_dot_8lane`) in `qmv`/`qmv_add` and 8 B `uint2` half-chunks
// (`t1_q5k_dot2_8lane`) in `t1_q5k_act` (single fused `sb` loop, 0 spills), and evaluates
// `fma(q, d, m)` before `dot` (avoiding massive-activation cancellation on zero weights).
// Not the exact tier: the f32 sums reassociate the 256-element chains of the T2 kernel.

// Unpack `(d*sc_lo, d*sc_hi)` and `(-dmin*mn_lo, -dmin*mn_hi)` for chunk `c = j >> 1` (0..3)
// directly from the 16-byte super-block header with zero cross-lane shuffles/barriers.
static inline void t1_q5k_dm_chunk(
    uint4 hdr,
    uint c,
    thread float2& d1,
    thread float2& neg_m1
) {
    const half2 dd = as_type<half2>(hdr.x);
    const uint sc_w = (c < 2u) ? (hdr.y & 0x3f3f3f3fu)
                               : ((hdr.w & 0x0f0f0f0fu) | ((hdr.y & 0xc0c0c0c0u) >> 2u));
    const uint mn_w = (c < 2u) ? (hdr.z & 0x3f3f3f3fu)
                               : (((hdr.w >> 4u) & 0x0f0f0f0fu) | ((hdr.z & 0xc0c0c0c0u) >> 2u));
    const uint sc_sh = (c & 1u) << 4;
    const float2 sc = float2(as_type<uchar2>(ushort(sc_w >> sc_sh)));
    const float2 mn = float2(as_type<uchar2>(ushort(mn_w >> sc_sh)));
    d1 = float(dd.x) * sc;
    neg_m1 = -(float(dd.y) * mn);
}

// Two-row 8-lane-per-SB verbatim Q5_K dot for `qmv`/`qmv_add`: issues all 6 aligned 16 B `uint4`
// weight loads upfront with zero shuffle barriers and streams `w = 0..3` activations (`xl, xh`).
template <typename T>
static inline void t1_q5k_pair_dot_8lane(
    device const uint* blk0,
    device const uint* blk1,
    device const vec<T, 4>* xp,
    uint c,
    uint qh_sh,
    uint qh_off,
    uint qs_off,
    thread float& acc0,
    thread float& acc1
) {
    const uint4 hdr0 = *reinterpret_cast<device const uint4*>(blk0);
    const uint4 qs0  = *reinterpret_cast<device const uint4*>(blk0 + qs_off);
    const uint4 qh0  = *reinterpret_cast<device const uint4*>(blk0 + qh_off);
    const uint4 hdr1 = *reinterpret_cast<device const uint4*>(blk1);
    const uint4 qs1  = *reinterpret_cast<device const uint4*>(blk1 + qs_off);
    const uint4 qh1  = *reinterpret_cast<device const uint4*>(blk1 + qh_off);
    float2 d0, m0, d1, m1;
    t1_q5k_dm_chunk(hdr0, c, d0, m0);
    t1_q5k_dm_chunk(hdr1, c, d1, m1);
    _Pragma("unroll") for (uint w = 0u; w < 4u; ++w) {
        const float4 xl = float4(xp[w]);
        const float4 xh = float4(xp[8u + w]);
        {
            const uint qw = qs0[w];
            const uint hb = qh0[w] >> qh_sh;
            const uint ql  = (qw & 0x0f0f0f0fu) | ((hb & 0x01010101u) << 4u);
            const uint qhi = ((qw >> 4u) & 0x0f0f0f0fu) | ((hb & 0x02020202u) << 3u);
            acc0 += dot(xl, fma(float4(as_type<uchar4>(ql)), d0.x, m0.x))
                  + dot(xh, fma(float4(as_type<uchar4>(qhi)), d0.y, m0.y));
        }
        {
            const uint qw = qs1[w];
            const uint hb = qh1[w] >> qh_sh;
            const uint ql  = (qw & 0x0f0f0f0fu) | ((hb & 0x01010101u) << 4u);
            const uint qhi = ((qw >> 4u) & 0x0f0f0f0fu) | ((hb & 0x02020202u) << 3u);
            acc1 += dot(xl, fma(float4(as_type<uchar4>(ql)), d1.x, m1.x))
                  + dot(xh, fma(float4(as_type<uchar4>(qhi)), d1.y, m1.y));
        }
    }
}

// Two-word (`uint2` = 8 B aligned) verbatim Q5_K dot helper for `t1_q5k_act`, sharing 16 activations
// (`xl0, xh0, xl1, xh1`) across gate+up rows at low register pressure (0 spills).
static inline float t1_q5k_dot2_8lane(
    device const uint* blk,
    uint qs_off,
    uint qh_off,
    uint qh_sh,
    float2 d,
    float2 m,
    float4 xl0,
    float4 xh0,
    float4 xl1,
    float4 xh1
) {
    const uint2 qs = *reinterpret_cast<device const uint2*>(blk + qs_off);
    const uint2 qh = *reinterpret_cast<device const uint2*>(blk + qh_off);
    const uint hb0 = qh.x >> qh_sh;
    const uint ql0  = (qs.x & 0x0f0f0f0fu) | ((hb0 & 0x01010101u) << 4u);
    const uint qhi0 = ((qs.x >> 4u) & 0x0f0f0f0fu) | ((hb0 & 0x02020202u) << 3u);
    const uint hb1 = qh.y >> qh_sh;
    const uint ql1  = (qs.y & 0x0f0f0f0fu) | ((hb1 & 0x01010101u) << 4u);
    const uint qhi1 = ((qs.y >> 4u) & 0x0f0f0f0fu) | ((hb1 & 0x02020202u) << 3u);
    return (dot(xl0, fma(float4(as_type<uchar4>(ql0)), d.x, m.x))
          + dot(xh0, fma(float4(as_type<uchar4>(qhi0)), d.y, m.y)))
         + (dot(xl1, fma(float4(as_type<uchar4>(ql1)), d.x, m.x))
          + dot(xh1, fma(float4(as_type<uchar4>(qhi1)), d.y, m.y)));
}

template <typename T, uint NR, uint NSG, bool ADD_RES>
static inline void t1_q5k_qmv_body(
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
    (void)MT;
    static_assert(NR == 2u, "t1_q5k_qmv_body pairs NR == 2 rows");
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    const uint c = j >> 1;
    const uint h = j & 1u;
    const uint qh_sh = c << 1;
    const uint qh_off = 4u + (h << 2);
    const uint qs_off = 12u + (c << 3) + (h << 2);
    const uint sb0 = lane >> 3;
    const ulong sb_stride = ulong(nsb) * 44ul;
    const ulong init_off = ulong(sb0) * 44ul;
    device const uint* b0 = QS + ulong(n_base) * sb_stride + init_off;
    device const uint* b1 = QS + ulong(min(n_base + 1u, p.n - 1u)) * sb_stride + init_off;
    device const vec<T, 4>* xp = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs)
                               + (ulong(sb0) * 64ul + ulong((c << 4) + (h << 2)));
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint sb = sb0; sb < nsb; sb += 4u, b0 += 176u, b1 += 176u, xp += 256u) {
        t1_q5k_pair_dot_8lane<T>(b0, b1, xp, c, qh_sh, qh_off, qs_off, acc0, acc1);
    }
    const float acc[2] = { acc0, acc1 };
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && n_base + r < p.n) {
            const ulong idx = ulong(b) * p.n + n_base + r;
            C[idx] = ADD_RES ? t1_matmul_add_store<T>(s, RES[idx]) : t1_from_f32<T>(s);
        }
    }
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q5k_qmv(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_q5k_qmv_body<T, NR, NSG, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q5k_qmv_add(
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
    t1_q5k_qmv_body<T, NR, NSG, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

// Fused dense `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0): rows `0..p.n` of the weight are
// the gate, rows `p.n..2 * p.n` the up projection; single fused `sb` loop sharing `xp` across all
// gate+up rows via 8 B `uint2` half-chunk loads with zero shuffle barriers and zero register spills.
template <typename T, uint NR, uint NSG>
[[kernel]] void t1_q5k_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    (void)MT;
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    const uint c = j >> 1;
    const uint h = j & 1u;
    const uint qh_sh = c << 1;
    const uint qh_off = 4u + (h << 2);
    const uint qs_off = 12u + (c << 3) + (h << 2);
    const uint sb0 = lane >> 3;
    const ulong sb_stride = ulong(nsb) * 44ul;
    const ulong row_stride_u = ulong(p.n) * sb_stride;
    const ulong init_off = ulong(sb0) * 44ul;
    device const uint* bg[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        bg[r] = QS + ulong(min(n_base + r, p.n - 1u)) * sb_stride + init_off;
    }
    device const vec<T, 4>* xp = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs)
                               + (ulong(sb0) * 64ul + ulong((c << 4) + (h << 2)));
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint sb = sb0; sb < nsb; sb += 4u, xp += 256u) {
        device const uint* bu[NR];
        float2 dg[NR], mg[NR], du[NR], mu[NR];
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            bu[r] = bg[r] + row_stride_u;
            t1_q5k_dm_chunk(*reinterpret_cast<device const uint4*>(bg[r]), c, dg[r], mg[r]);
            t1_q5k_dm_chunk(*reinterpret_cast<device const uint4*>(bu[r]), c, du[r], mu[r]);
        }
        _Pragma("unroll") for (uint hw = 0u; hw < 4u; hw += 2u) {
            const float4 xl0 = float4(xp[hw]);
            const float4 xh0 = float4(xp[8u + hw]);
            const float4 xl1 = float4(xp[hw + 1u]);
            const float4 xh1 = float4(xp[8u + hw + 1u]);
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc_g[r] += t1_q5k_dot2_8lane(bg[r], qs_off + hw, qh_off + hw, qh_sh, dg[r], mg[r], xl0, xh0, xl1, xh1);
                acc_u[r] += t1_q5k_dot2_8lane(bu[r], qs_off + hw, qh_off + hw, qh_sh, du[r], mu[r], xl0, xh0, xl1, xh1);
            }
        }
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) bg[r] += 176u;
    }
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        const uint col = n_base + r;
        if (lane == 0u && col < p.n) {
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


#define RX_T1_Q5K_INST(KIND, NR, NSG, DTAG, DTYPE)                                                 \
    template [[host_name("t1_gguf_q5k_" #KIND "_nr" #NR "_sg" #NSG "_" #DTAG)]]                    \
    [[kernel]] void t1_q5k_##KIND<DTYPE, NR, NSG>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_Q5K_ADD_INST(NR, NSG, DTAG, DTYPE)                                                   \
    template [[host_name("t1_gguf_q5k_qmv_add_nr" #NR "_sg" #NSG "_" #DTAG)]]                      \
    [[kernel]] void t1_q5k_qmv_add<DTYPE, NR, NSG>(                                                \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);

#define RX_T1_Q5K_QMV_DT(NR, NSG)                                                                  \
    RX_T1_Q5K_INST(qmv, NR, NSG, f32, float)                                                       \
    RX_T1_Q5K_INST(qmv, NR, NSG, f16, half)                                                        \
    RX_T1_Q5K_INST(qmv, NR, NSG, bf16, bfloat)                                                     \
    RX_T1_Q5K_ADD_INST(NR, NSG, f32, float)                                                        \
    RX_T1_Q5K_ADD_INST(NR, NSG, f16, half)                                                         \
    RX_T1_Q5K_ADD_INST(NR, NSG, bf16, bfloat)

#define RX_T1_Q5K_ACT_DT(NR, NSG)                                                                  \
    RX_T1_Q5K_INST(act, NR, NSG, f32, float)                                                       \
    RX_T1_Q5K_INST(act, NR, NSG, f16, half)                                                        \
    RX_T1_Q5K_INST(act, NR, NSG, bf16, bfloat)

// the schedules `q5k_schedule` (eval/fast_quant.rs) picks
RX_T1_Q5K_QMV_DT(2, 2)
RX_T1_Q5K_ACT_DT(2, 2)
