// Tier T1 Q5_K matvec for M == 1 decode (`ExecMode::Fast`, `K % 256 == 0`, contiguous activations)
// over the verbatim interleaved rows of `reference::gguf` (one u32 array per row: per 256-element
// super-block 44 words = 176 bytes, the 4 header words `[d | dmin << 16, s0, s1, s2]`, 8 verbatim
// `qh` words (`qh[32]`: bit `j` of byte `l` is the 5th bit of element `32*j + l`), then 32 verbatim
// `qs` words in Q4_K nibble order; bound as both QS and META). Lane `l` owns half (`h = j & 1`) of
// 64-element chunk `c = j >> 1` (`j = l & 7`) of super-block `l >> 3` (16 low-nibble + 16 high-nibble
// elements = 32 weights per lane); each element evaluates `fma(q, d1, -m1)` before multiplying by `x`
// (avoiding massive-activation cancellation on zero weights).
// Not the exact tier: the f32 sums reassociate the 256-element chains of the T2 kernel.

// The lane's 32 activations: 16 low-nibble (`x_lo`) + 16 high-nibble (`x_hi`) elements of chunk
// `c = j >> 1`, half `h = j & 1` (contiguous float4 loads, zero shuffle).
template <typename T>
static inline void t1_q5k_load_x(
    device const vec<T, 4>* a4,
    uint sb,
    uint j,
    thread float4 (&x_lo)[4],
    thread float4 (&x_hi)[4]
) {
    device const vec<T, 4>* xp = a4 + (ulong(sb) * 64ul + ulong(j >> 1) * 16ul + ulong(j & 1u) * 4ul);
    _Pragma("unroll") for (uint w = 0u; w < 4u; ++w) {
        x_lo[w] = float4(xp[w]);
        x_hi[w] = float4(xp[8u + w]);
    }
}

static inline float t1_q5k_row_dot(
    device const uint* blk,
    uint j,
    const thread float4 (&x_lo)[4],
    const thread float4 (&x_hi)[4]
) {
    const uint c = j >> 1;
    const uint h = j & 1u;
    const uint4 hdr = *reinterpret_cast<device const uint4*>(blk);
    const half2 dd = as_type<half2>(hdr.x);
    const uint sc_w = (c < 2u) ? (hdr.y & 0x3f3f3f3fu) : ((hdr.w & 0x0f0f0f0fu) | ((hdr.y & 0xc0c0c0c0u) >> 2u));
    const uint mn_w = (c < 2u) ? (hdr.z & 0x3f3f3f3fu) : (((hdr.w >> 4u) & 0x0f0f0f0fu) | ((hdr.z & 0xc0c0c0c0u) >> 2u));
    const uint sc_sh = (c & 1u) << 4u;
    const float d1_lo = float(dd.x) * float((sc_w >> sc_sh) & 0xffu);
    const float d1_hi = float(dd.x) * float((sc_w >> (sc_sh + 8u)) & 0xffu);
    const float neg_m1_lo = -(float(dd.y) * float((mn_w >> sc_sh) & 0xffu));
    const float neg_m1_hi = -(float(dd.y) * float((mn_w >> (sc_sh + 8u)) & 0xffu));
    const uint4 qh  = *reinterpret_cast<device const uint4*>(blk + 4u + h * 4u);
    const uint4 qs  = *reinterpret_cast<device const uint4*>(blk + 12u + c * 8u + h * 4u);
    const uint qh_sh = c << 1u;
    float acc = 0.0f;
    _Pragma("unroll") for (uint w = 0u; w < 4u; ++w) {
        const uint qw = qs[w];
        const uint hw = qh[w];
        const uint ql = (qw & 0x0f0f0f0fu) | (((hw >> qh_sh) & 0x01010101u) << 4u);
        const uint qhi = ((qw >> 4u) & 0x0f0f0f0fu) | (((hw >> (qh_sh + 1u)) & 0x01010101u) << 4u);
        acc += dot(x_lo[w], fma(float4(as_type<uchar4>(ql)), d1_lo, neg_m1_lo))
             + dot(x_hi[w], fma(float4(as_type<uchar4>(qhi)), d1_hi, neg_m1_hi));
    }
    return acc;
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
    const uint n_base = (tg.x * NSG + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;
    const uint nsb = p.k >> 8;
    const uint j = lane & 7u;
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    const ulong sb_stride = ulong(nsb) * 44ul;
    float acc[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) acc[r] = 0.0f;
    if (n_base + NR <= p.n) {
        device const uint* base = QS + ulong(n_base) * sb_stride;
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x_lo[4], x_hi[4];
            t1_q5k_load_x<T>(a4, sb, j, x_lo, x_hi);
            device const uint* blk = base + ulong(sb) * 44ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                acc[r] += t1_q5k_row_dot(blk, j, x_lo, x_hi);
                blk += sb_stride;
            }
        }
    } else {
        for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
            float4 x_lo[4], x_hi[4];
            t1_q5k_load_x<T>(a4, sb, j, x_lo, x_hi);
            const ulong sb_off = ulong(sb) * 44ul;
            _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
                const ulong row_off = ulong(min(n_base + r, p.n - 1u)) * sb_stride + sb_off;
                acc[r] += t1_q5k_row_dot(QS + row_off, j, x_lo, x_hi);
            }
        }
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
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
// the gate, rows `p.n..2 * p.n` the up projection; as `t1_gguf_qmv_act` with the Q5_K row schedule.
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
    device const vec<T, 4>* a4 = reinterpret_cast<device const vec<T, 4>*>(A + p.a_off + long(b) * p.a_bs);
    const ulong sb_stride = ulong(nsb) * 44ul;
    const ulong row_stride_u = ulong(p.n) * sb_stride;
    float acc_g[NR], acc_u[NR];
    _Pragma("unroll") for (uint r = 0u; r < NR; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 x_lo[4], x_hi[4];
        t1_q5k_load_x<T>(a4, sb, j, x_lo, x_hi);
        const ulong sb_off = ulong(sb) * 44ul;
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            device const uint* g_blk = QS + ulong(min(n_base + r, p.n - 1u)) * sb_stride + sb_off;
            acc_g[r] += t1_q5k_row_dot(g_blk, j, x_lo, x_hi);
        }
    }
    for (uint sb = lane >> 3; sb < nsb; sb += 4u) {
        float4 x_lo[4], x_hi[4];
        t1_q5k_load_x<T>(a4, sb, j, x_lo, x_hi);
        const ulong sb_off = ulong(sb) * 44ul;
        _Pragma("unroll") for (uint r = 0u; r < NR; ++r) {
            device const uint* u_blk = QS + ulong(min(n_base + r, p.n - 1u)) * sb_stride + row_stride_u + sb_off;
            acc_u[r] += t1_q5k_row_dot(u_blk, j, x_lo, x_hi);
        }
    }
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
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
