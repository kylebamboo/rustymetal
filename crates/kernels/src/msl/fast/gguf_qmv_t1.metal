// Tier T1 coalesced K-parallel GGUF QMV (`ExecMode::Fast`, `M in 1..7`, `K % 32 == 0`).
// Split into dedicated `m1`, `m4`, and `m7` kernels so `M=1` decode and `M=2..4` MTP verify
// never pay the register-allocation cost of the `M=5..7` accumulator array.
//   - 128 threads (4 SGs), NR = 2 output columns/SG = 8 columns/TG, 0 SRAM, 0 TG barriers
//   - Vectorized `vec<T, 4>` activation loads hoisted outside the NR=2 weight-row loop
//   - Streaming 4 elements at a time (`Q_PER_W = F::PER / 4`) eliminates `float wv[16]`

template <typename T>
static inline float4 t1_load4(device const T* A, long a_row, uint ko, long a_cs, bool aligned4, bool contig) {
    if (aligned4) {
        return float4(*reinterpret_cast<device const vec<T, 4>*>(A + a_row + ko));
    }
    if (contig) {
        device const T* ap = A + a_row + ko;
        return float4(t1_to_f32(ap[0]), t1_to_f32(ap[1]), t1_to_f32(ap[2]), t1_to_f32(ap[3])); // lint: allow-scalar-cast (unaligned fallback)
    }
    return float4(
        t1_to_f32(A[a_row + long(ko + 0u) * a_cs]),
        t1_to_f32(A[a_row + long(ko + 1u) * a_cs]),
        t1_to_f32(A[a_row + long(ko + 2u) * a_cs]),
        t1_to_f32(A[a_row + long(ko + 3u) * a_cs]));
}

template <typename F, uint W_PER_SEG>
static inline void t1_load_seg_words(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
    T1QRead<F>::template seg_words<W_PER_SEG>(QS, qbase, out);
}

template <typename T>
static inline void t1_qmv_load_x16(
    device const T* A, long a_row, uint k0, long a_cs, bool aligned4, bool contig, thread float4* xe
) {
    if (aligned4) {
        device const vec<T, 4>* xp = reinterpret_cast<device const vec<T, 4>*>(A + a_row + long(k0));
        t1_fp4_pack_x16(float4(xp[0]), float4(xp[1]), float4(xp[2]), float4(xp[3]), xe);
    } else {
        t1_fp4_pack_x16(
            t1_load4(A, a_row, k0 + 0u,  a_cs, false, contig),
            t1_load4(A, a_row, k0 + 4u,  a_cs, false, contig),
            t1_load4(A, a_row, k0 + 8u,  a_cs, false, contig),
            t1_load4(A, a_row, k0 + 12u, a_cs, false, contig),
            xe);
    }
}

template <typename T, typename F, bool FP4 = T1Fp4Qmv<F>::ENABLED>
struct T1GgufQmvM1Loop {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, bool has1, uint n_segs, uint K,
        long a_row, long a_cs, bool aligned4, bool contig, uint lane,
        thread float& acc0, thread float& acc1
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint Q_PER_W = F::PER / 4u;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            const typename F::Meta ms0 = F::seg(MT, col0, k0, K);
            const typename F::Meta ms1 = F::seg(MT, col1, k0, K);
            const ulong qbase0 = T1QL<F>::at(col0, seg * 16u, K);
            const ulong qbase1 = T1QL<F>::at(col1, seg * 16u, K);
            uint ws0[W_PER_SEG], ws1[W_PER_SEG];
            t1_load_seg_words<F, W_PER_SEG>(QS, qbase0, ws0);
            if (has1) t1_load_seg_words<F, W_PER_SEG>(QS, qbase1, ws1);
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint w0 = ws0[j];
                const uint w1 = has1 ? ws1[j] : 0u;
                const typename F::Meta mw0 = F::word(ms0, j);
                const typename F::Meta mw1 = F::word(ms1, j);
                _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                    const uint ko = k0 + j * F::PER + q * 4u;
                    const float4 xv = t1_load4(A, a_row, ko, a_cs, aligned4, contig);
                    const float4 dw0 = float4(
                        F::deq(w0, q * 4u + 0u, mw0), F::deq(w0, q * 4u + 1u, mw0),
                        F::deq(w0, q * 4u + 2u, mw0), F::deq(w0, q * 4u + 3u, mw0));
                    acc0 += dot(xv, dw0);
                    if (has1) {
                        const float4 dw1 = float4(
                            F::deq(w1, q * 4u + 0u, mw1), F::deq(w1, q * 4u + 1u, mw1),
                            F::deq(w1, q * 4u + 2u, mw1), F::deq(w1, q * 4u + 3u, mw1));
                        acc1 += dot(xv, dw1);
                    }
                }
            }
        }
    }
};

template <typename T, typename F>
struct T1GgufQmvM1Loop<T, F, true> {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, bool has1, uint n_segs, uint K,
        long a_row, long a_cs, bool aligned4, bool contig, uint lane,
        thread float& acc0, thread float& acc1
    ) {
        const typename T1Fp4Qmv<F>::RowState rs0 = T1Fp4Qmv<F>::init_row(MT, col0, K);
        const typename T1Fp4Qmv<F>::RowState rs1 = has1 ? T1Fp4Qmv<F>::init_row(MT, col1, K) : rs0;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            float4 xe[4];
            t1_qmv_load_x16(A, a_row, seg * 16u, a_cs, aligned4, contig, xe);
            acc0 += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, col0, seg, K, rs0), xe);
            if (has1) {
                acc1 += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, col1, seg, K, rs1), xe);
            }
        }
    }
};

// Dedicated M == 1 QMV body shared by `t1_gguf_qmv_m1` and `t1_gguf_qmv_m1_add`:
// 2 scalar accumulators + 1 float4 activation + 1 float4 weight (~10 live floats).
template <typename T, typename F, bool ADD_RES>
static inline void t1_gguf_qmv_m1_body(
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
    constexpr uint NR = 2;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;

    const bool has1 = (n_base + 1u) < p.n;
    const ulong col0 = ulong(n_base);
    const ulong col1 = has1 ? ulong(n_base + 1u) : col0;
    const uint n_segs = p.k / 16u;
    const long a_row = p.a_off + long(b) * p.a_bs;
    const bool contig = (p.a_cs == 1);
    const bool aligned4 = contig && ((a_row & 3l) == 0l);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    T1GgufQmvM1Loop<T, F>::run(A, QS, MT, col0, col1, has1, n_segs, p.k, a_row, p.a_cs, aligned4, contig, lane, acc0, acc1);
    const float sum0 = simd_sum(acc0);
    const float sum1 = simd_sum(acc1);
    if (lane == 0u) {
        const ulong idx0 = ulong(b) * p.n + col0;
        C[idx0] = ADD_RES ? t1_matmul_add_store<T>(sum0, RES[idx0]) : t1_from_f32<T>(sum0);
        if (has1) {
            const ulong idx1 = ulong(b) * p.n + col1;
            C[idx1] = ADD_RES ? t1_matmul_add_store<T>(sum1, RES[idx1]) : t1_from_f32<T>(sum1);
        }
    }
}

template <typename T, typename F>
[[kernel]] void t1_gguf_qmv_m1(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    t1_gguf_qmv_m1_body<T, F, false>(A, QS, MT, C, A, p, tg, sg_id, lane);
}

template <typename T, typename F>
[[kernel]] void t1_gguf_qmv_m1_add(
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
    t1_gguf_qmv_m1_body<T, F, true>(A, QS, MT, C, RES, p, tg, sg_id, lane);
}

template <typename T, typename F, bool FP4 = T1Fp4Qmv<F>::ENABLED>
struct T1GgufQmvM4Loop {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, bool has1, uint m_cnt, uint n_segs, uint K,
        long r0, long r1, long r2, long r3, long a_cs,
        bool al0, bool al1, bool al2, bool al3, bool contig, uint lane,
        thread float4& acc0, thread float4& acc1
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint Q_PER_W = F::PER / 4u;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            const typename F::Meta ms0 = F::seg(MT, col0, k0, K);
            const typename F::Meta ms1 = F::seg(MT, col1, k0, K);
            const ulong qbase0 = T1QL<F>::at(col0, seg * 16u, K);
            const ulong qbase1 = T1QL<F>::at(col1, seg * 16u, K);
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint w0 = T1QRead<F>::word(QS, qbase0, j);
                const uint w1 = T1QRead<F>::word(QS, qbase1, j);
                const typename F::Meta mw0 = F::word(ms0, j);
                const typename F::Meta mw1 = F::word(ms1, j);
                _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                    const uint ko = k0 + j * F::PER + q * 4u;
                    const float4 a0 = t1_load4(A, r0, ko, a_cs, al0, contig);
                    const float4 a1 = (m_cnt > 1u) ? t1_load4(A, r1, ko, a_cs, al1, contig) : float4(0.0f);
                    const float4 a2 = (m_cnt > 2u) ? t1_load4(A, r2, ko, a_cs, al2, contig) : float4(0.0f);
                    const float4 a3 = (m_cnt > 3u) ? t1_load4(A, r3, ko, a_cs, al3, contig) : float4(0.0f);
                    {
                        const float4 dw0 = float4(
                            F::deq(w0, q * 4u + 0u, mw0), F::deq(w0, q * 4u + 1u, mw0),
                            F::deq(w0, q * 4u + 2u, mw0), F::deq(w0, q * 4u + 3u, mw0));
                        acc0.x += dot(a0, dw0);
                        if (m_cnt > 1u) acc0.y += dot(a1, dw0);
                        if (m_cnt > 2u) acc0.z += dot(a2, dw0);
                        if (m_cnt > 3u) acc0.w += dot(a3, dw0);
                    }
                    if (has1) {
                        const float4 dw1 = float4(
                            F::deq(w1, q * 4u + 0u, mw1), F::deq(w1, q * 4u + 1u, mw1),
                            F::deq(w1, q * 4u + 2u, mw1), F::deq(w1, q * 4u + 3u, mw1));
                        acc1.x += dot(a0, dw1);
                        if (m_cnt > 1u) acc1.y += dot(a1, dw1);
                        if (m_cnt > 2u) acc1.z += dot(a2, dw1);
                        if (m_cnt > 3u) acc1.w += dot(a3, dw1);
                    }
                }
            }
        }
    }
};

template <typename T, typename F>
struct T1GgufQmvM4Loop<T, F, true> {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, bool has1, uint m_cnt, uint n_segs, uint K,
        long r0, long r1, long r2, long r3, long a_cs,
        bool al0, bool al1, bool al2, bool al3, bool contig, uint lane,
        thread float4& acc0, thread float4& acc1
    ) {
        const typename T1Fp4Qmv<F>::RowState rs0 = T1Fp4Qmv<F>::init_row(MT, col0, K);
        const typename T1Fp4Qmv<F>::RowState rs1 = has1 ? T1Fp4Qmv<F>::init_row(MT, col1, K) : rs0;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            const typename T1Fp4Qmv<F>::SegData s0 = T1Fp4Qmv<F>::load_seg(QS, MT, col0, seg, K, rs0);
            const typename T1Fp4Qmv<F>::SegData s1 = has1 ? T1Fp4Qmv<F>::load_seg(QS, MT, col1, seg, K, rs1) : s0;
            float4 xe[4];
            t1_qmv_load_x16(A, r0, k0, a_cs, al0, contig, xe);
            acc0.x += T1Fp4Qmv<F>::dot16(s0, xe);
            if (has1) acc1.x += T1Fp4Qmv<F>::dot16(s1, xe);
            if (m_cnt > 1u) {
                t1_qmv_load_x16(A, r1, k0, a_cs, al1, contig, xe);
                acc0.y += T1Fp4Qmv<F>::dot16(s0, xe);
                if (has1) acc1.y += T1Fp4Qmv<F>::dot16(s1, xe);
            }
            if (m_cnt > 2u) {
                t1_qmv_load_x16(A, r2, k0, a_cs, al2, contig, xe);
                acc0.z += T1Fp4Qmv<F>::dot16(s0, xe);
                if (has1) acc1.z += T1Fp4Qmv<F>::dot16(s1, xe);
            }
            if (m_cnt > 3u) {
                t1_qmv_load_x16(A, r3, k0, a_cs, al3, contig, xe);
                acc0.w += T1Fp4Qmv<F>::dot16(s0, xe);
                if (has1) acc1.w += T1Fp4Qmv<F>::dot16(s1, xe);
            }
        }
    }
};

// Dedicated M in 2..4 QMV (MTP verify): hoisted vectorized float4 A loads reused across NR=2 rows,
// zero `wv[16]` array, ~24 live floats total for high M3 Ultra occupancy.
template <typename T, typename F>
[[kernel]] void t1_gguf_qmv_m4(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;

    const bool has1 = (n_base + 1u) < p.n;
    const ulong col0 = ulong(n_base);
    const ulong col1 = has1 ? ulong(n_base + 1u) : col0;
    const uint m_cnt = p.m;
    const uint n_segs = p.k / 16u;
    const long a_b = p.a_off + long(b) * p.a_bs;
    const long r0 = a_b;
    const long r1 = a_b + p.a_rs;
    const long r2 = a_b + 2l * p.a_rs;
    const long r3 = a_b + 3l * p.a_rs;
    const bool contig = (p.a_cs == 1);
    const bool al0 = contig && ((r0 & 3l) == 0l);
    const bool al1 = contig && ((r1 & 3l) == 0l);
    const bool al2 = contig && ((r2 & 3l) == 0l);
    const bool al3 = contig && ((r3 & 3l) == 0l);

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    T1GgufQmvM4Loop<T, F>::run(
        A, QS, MT, col0, col1, has1, m_cnt, n_segs, p.k,
        r0, r1, r2, r3, p.a_cs, al0, al1, al2, al3, contig, lane, acc0, acc1);
    const ulong cb = ulong(b) * p.m;
    const float s00 = simd_sum(acc0.x), s10 = simd_sum(acc1.x);
    if (lane == 0u) {
        C[(cb + 0u) * p.n + col0] = t1_from_f32<T>(s00);
        if (has1) C[(cb + 0u) * p.n + col1] = t1_from_f32<T>(s10);
    }
    if (m_cnt > 1u) {
        const float s01 = simd_sum(acc0.y), s11 = simd_sum(acc1.y);
        if (lane == 0u) {
            C[(cb + 1u) * p.n + col0] = t1_from_f32<T>(s01);
            if (has1) C[(cb + 1u) * p.n + col1] = t1_from_f32<T>(s11);
        }
    }
    if (m_cnt > 2u) {
        const float s02 = simd_sum(acc0.z), s12 = simd_sum(acc1.z);
        if (lane == 0u) {
            C[(cb + 2u) * p.n + col0] = t1_from_f32<T>(s02);
            if (has1) C[(cb + 2u) * p.n + col1] = t1_from_f32<T>(s12);
        }
    }
    if (m_cnt > 3u) {
        const float s03 = simd_sum(acc0.w), s13 = simd_sum(acc1.w);
        if (lane == 0u) {
            C[(cb + 3u) * p.n + col0] = t1_from_f32<T>(s03);
            if (has1) C[(cb + 3u) * p.n + col1] = t1_from_f32<T>(s13);
        }
    }
}

template <typename T, typename F, bool FP4 = T1Fp4Qmv<F>::ENABLED>
struct T1GgufQmvM7Loop {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, bool has1, uint m_cnt, uint n_segs, uint K,
        long a_b, long a_rs, long a_cs, bool contig, uint lane,
        thread float (&acc)[2][7]
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint Q_PER_W = F::PER / 4u;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            const typename F::Meta ms0 = F::seg(MT, col0, k0, K);
            const typename F::Meta ms1 = F::seg(MT, col1, k0, K);
            const ulong qbase0 = T1QL<F>::at(col0, seg * 16u, K);
            const ulong qbase1 = T1QL<F>::at(col1, seg * 16u, K);
            uint ws0[W_PER_SEG], ws1[W_PER_SEG];
            t1_load_seg_words<F, W_PER_SEG>(QS, qbase0, ws0);
            if (has1) t1_load_seg_words<F, W_PER_SEG>(QS, qbase1, ws1);
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint w0 = ws0[j];
                const uint w1 = has1 ? ws1[j] : 0u;
                const typename F::Meta mw0 = F::word(ms0, j);
                const typename F::Meta mw1 = F::word(ms1, j);
                _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                    const uint ko = k0 + j * F::PER + q * 4u;
                    const float4 dw0 = float4(
                        F::deq(w0, q * 4u + 0u, mw0), F::deq(w0, q * 4u + 1u, mw0),
                        F::deq(w0, q * 4u + 2u, mw0), F::deq(w0, q * 4u + 3u, mw0));
                    const float4 dw1 = has1 ? float4(
                        F::deq(w1, q * 4u + 0u, mw1), F::deq(w1, q * 4u + 1u, mw1),
                        F::deq(w1, q * 4u + 2u, mw1), F::deq(w1, q * 4u + 3u, mw1)) : float4(0.0f);
                    _Pragma("unroll") for (uint m = 0; m < 7u; ++m) {
                        if (m < m_cnt) {
                            const long rm = a_b + long(m) * a_rs;
                            const float4 am = t1_load4(A, rm, ko, a_cs, contig && ((rm & 3l) == 0l), contig);
                            acc[0][m] += dot(am, dw0);
                            if (has1) acc[1][m] += dot(am, dw1);
                        }
                    }
                }
            }
        }
    }
};

template <typename T, typename F>
struct T1GgufQmvM7Loop<T, F, true> {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, bool has1, uint m_cnt, uint n_segs, uint K,
        long a_b, long a_rs, long a_cs, bool contig, uint lane,
        thread float (&acc)[2][7]
    ) {
        const typename T1Fp4Qmv<F>::RowState rs0 = T1Fp4Qmv<F>::init_row(MT, col0, K);
        const typename T1Fp4Qmv<F>::RowState rs1 = has1 ? T1Fp4Qmv<F>::init_row(MT, col1, K) : rs0;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            const typename T1Fp4Qmv<F>::SegData s0 = T1Fp4Qmv<F>::load_seg(QS, MT, col0, seg, K, rs0);
            const typename T1Fp4Qmv<F>::SegData s1 = has1 ? T1Fp4Qmv<F>::load_seg(QS, MT, col1, seg, K, rs1) : s0;
            _Pragma("unroll") for (uint m = 0u; m < 7u; ++m) {
                if (m < m_cnt) {
                    const long rm = a_b + long(m) * a_rs;
                    float4 xe[4];
                    t1_qmv_load_x16(A, rm, k0, a_cs, contig && ((rm & 3l) == 0l), contig, xe);
                    acc[0][m] += T1Fp4Qmv<F>::dot16(s0, xe);
                    if (has1) acc[1][m] += T1Fp4Qmv<F>::dot16(s1, xe);
                }
            }
        }
    }
};

// Dedicated M in 5..7 QMV: isolated from `m1`/`m4` so its larger accumulator footprint never
// affects single-token decode or M<=4 MTP verification occupancy.
template <typename T, typename F>
[[kernel]] void t1_gguf_qmv_m7(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    constexpr uint MAX_M = 7;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;

    const bool has1 = (n_base + 1u) < p.n;
    const ulong col0 = ulong(n_base);
    const ulong col1 = has1 ? ulong(n_base + 1u) : col0;
    const uint m_cnt = min(p.m, MAX_M);
    const uint n_segs = p.k / 16u;
    const long a_b = p.a_off + long(b) * p.a_bs;
    const bool contig = (p.a_cs == 1);

    float acc[NR][MAX_M];
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        _Pragma("unroll") for (uint m = 0; m < MAX_M; ++m) acc[r][m] = 0.0f;
    }
    T1GgufQmvM7Loop<T, F>::run(A, QS, MT, col0, col1, has1, m_cnt, n_segs, p.k, a_b, p.a_rs, p.a_cs, contig, lane, acc);
    _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
        const uint col = n_base + r;
        _Pragma("unroll") for (uint m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float sum = simd_sum(acc[r][m]);
                if (lane == 0u && col < p.n) {
                    C[(ulong(b) * p.m + m) * p.n + col] = t1_from_f32<T>(sum);
                }
            }
        }
    }
}

template <typename T, typename F, bool FP4 = T1Fp4Qmv<F>::ENABLED>
struct T1GgufQmvActLoop {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, ulong n_stride, bool has1, uint n_segs, uint K,
        long a_row, long a_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc_g)[2], thread float (&acc_u)[2]
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint Q_PER_W = F::PER / 4u;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg * 16u;
            const typename F::Meta mg0 = F::seg(MT, col0, k0, K);
            const typename F::Meta mu0 = F::seg(MT, col0 + n_stride, k0, K);
            const typename F::Meta mg1 = F::seg(MT, col1, k0, K);
            const typename F::Meta mu1 = F::seg(MT, col1 + n_stride, k0, K);
            const ulong gb0 = T1QL<F>::at(col0, seg * 16u, K);
            const ulong ub0 = T1QL<F>::at(col0 + n_stride, seg * 16u, K);
            const ulong gb1 = T1QL<F>::at(col1, seg * 16u, K);
            const ulong ub1 = T1QL<F>::at(col1 + n_stride, seg * 16u, K);
            uint wgs0[W_PER_SEG], wus0[W_PER_SEG], wgs1[W_PER_SEG], wus1[W_PER_SEG];
            t1_load_seg_words<F, W_PER_SEG>(QS, gb0, wgs0);
            t1_load_seg_words<F, W_PER_SEG>(QS, ub0, wus0);
            if (has1) {
                t1_load_seg_words<F, W_PER_SEG>(QS, gb1, wgs1);
                t1_load_seg_words<F, W_PER_SEG>(QS, ub1, wus1);
            }
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint wg0 = wgs0[j], wu0 = wus0[j];
                const uint wg1 = has1 ? wgs1[j] : 0u, wu1 = has1 ? wus1[j] : 0u;
                const typename F::Meta mwg0 = F::word(mg0, j), mwu0 = F::word(mu0, j);
                const typename F::Meta mwg1 = F::word(mg1, j), mwu1 = F::word(mu1, j);
                _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                    const uint ko = k0 + j * F::PER + q * 4u;
                    const float4 xv = t1_load4(A, a_row, ko, a_cs, aligned4, contig);
                    const float4 dg0 = float4(
                        F::deq(wg0, q * 4u + 0u, mwg0), F::deq(wg0, q * 4u + 1u, mwg0),
                        F::deq(wg0, q * 4u + 2u, mwg0), F::deq(wg0, q * 4u + 3u, mwg0));
                    const float4 du0 = float4(
                        F::deq(wu0, q * 4u + 0u, mwu0), F::deq(wu0, q * 4u + 1u, mwu0),
                        F::deq(wu0, q * 4u + 2u, mwu0), F::deq(wu0, q * 4u + 3u, mwu0));
                    acc_g[0] += dot(xv, dg0);
                    acc_u[0] += dot(xv, du0);
                    if (has1) {
                        const float4 dg1 = float4(
                            F::deq(wg1, q * 4u + 0u, mwg1), F::deq(wg1, q * 4u + 1u, mwg1),
                            F::deq(wg1, q * 4u + 2u, mwg1), F::deq(wg1, q * 4u + 3u, mwg1));
                        const float4 du1 = float4(
                            F::deq(wu1, q * 4u + 0u, mwu1), F::deq(wu1, q * 4u + 1u, mwu1),
                            F::deq(wu1, q * 4u + 2u, mwu1), F::deq(wu1, q * 4u + 3u, mwu1));
                        acc_g[1] += dot(xv, dg1);
                        acc_u[1] += dot(xv, du1);
                    }
                }
            }
        }
    }
};

template <typename T, typename F>
struct T1GgufQmvActLoop<T, F, true> {
    static inline void run(
        device const T* A, device const uint* QS, device const uint* MT,
        ulong col0, ulong col1, ulong n_stride, bool has1, uint n_segs, uint K,
        long a_row, long a_cs, bool aligned4, bool contig, uint lane,
        thread float (&acc_g)[2], thread float (&acc_u)[2]
    ) {
        const ulong ucol0 = col0 + n_stride;
        const ulong ucol1 = col1 + n_stride;
        const typename T1Fp4Qmv<F>::RowState rsg0 = T1Fp4Qmv<F>::init_row(MT, col0, K);
        const typename T1Fp4Qmv<F>::RowState rsu0 = T1Fp4Qmv<F>::init_row(MT, ucol0, K);
        const typename T1Fp4Qmv<F>::RowState rsg1 = has1 ? T1Fp4Qmv<F>::init_row(MT, col1, K) : rsg0;
        const typename T1Fp4Qmv<F>::RowState rsu1 = has1 ? T1Fp4Qmv<F>::init_row(MT, ucol1, K) : rsu0;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            float4 xe[4];
            t1_qmv_load_x16(A, a_row, seg * 16u, a_cs, aligned4, contig, xe);
            acc_g[0] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, col0,  seg, K, rsg0), xe);
            acc_u[0] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, ucol0, seg, K, rsu0), xe);
            if (has1) {
                acc_g[1] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, col1,  seg, K, rsg1), xe);
                acc_u[1] += T1Fp4Qmv<F>::dot16(T1Fp4Qmv<F>::load_seg(QS, MT, ucol1, seg, K, rsu1), xe);
            }
        }
    }
};

// Fused dense GGUF `[gate; up]` + SwiGLU (p.m == 0) | GeGLU (p.m != 0) for T=1 decode:
// Weight `QS/MT` has `[2 * p.n, p.k]` rows (rows `0..p.n` = gate, rows `p.n..2*p.n` = up).
template <typename T, typename F>
[[kernel]] void t1_gguf_qmv_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    const uint b = tg.z;
    if (n_base >= p.n || b >= p.batch) return;

    const bool has1 = (n_base + 1u) < p.n;
    const ulong col0 = ulong(n_base);
    const ulong col1 = has1 ? ulong(n_base + 1u) : col0;
    const uint n_segs = p.k / 16u;
    const long a_row = p.a_off + long(b) * p.a_bs;
    const bool contig = (p.a_cs == 1);
    const bool aligned4 = contig && ((a_row & 3l) == 0l);

    float acc_g[NR] = {0.0f, 0.0f};
    float acc_u[NR] = {0.0f, 0.0f};

    T1GgufQmvActLoop<T, F>::run(
        A, QS, MT, col0, col1, ulong(p.n), has1, n_segs, p.k,
        a_row, p.a_cs, aligned4, contig, lane, acc_g, acc_u);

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

#define RX_T1_GGUF_QMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                              \
    template [[host_name("t1_gguf_qmv_m1_" #FTAG "_" #DTAG)]]                                      \
    [[kernel]] void t1_gguf_qmv_m1<DTYPE, FTYPE>(                                                  \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);                                                \
    template [[host_name("t1_gguf_qmv_m1_add_" #FTAG "_" #DTAG)]]                                  \
    [[kernel]] void t1_gguf_qmv_m1_add<DTYPE, FTYPE>(                                              \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, device const DTYPE*, uint3, uint, uint);                           \
    template [[host_name("t1_gguf_qmv_m4_" #FTAG "_" #DTAG)]]                                      \
    [[kernel]] void t1_gguf_qmv_m4<DTYPE, FTYPE>(                                                  \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);                                                \
    template [[host_name("t1_gguf_qmv_m7_" #FTAG "_" #DTAG)]]                                      \
    [[kernel]] void t1_gguf_qmv_m7<DTYPE, FTYPE>(                                                  \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);                                                \
    template [[host_name("t1_gguf_qmv_act_" #FTAG "_" #DTAG)]]                                     \
    [[kernel]] void t1_gguf_qmv_act<DTYPE, FTYPE>(                                                 \
        device const DTYPE*, device const uint*, device const uint*, device DTYPE*,                \
        constant T1GgufParams&, uint3, uint, uint);

#define RX_T1_GGUF_QMV_FMT(FTAG, FTYPE)                                                            \
    RX_T1_GGUF_QMV_INST(FTAG, FTYPE, f32, float)                                                   \
    RX_T1_GGUF_QMV_INST(FTAG, FTYPE, f16, half)                                                    \
    RX_T1_GGUF_QMV_INST(FTAG, FTYPE, bf16, bfloat)

RX_T1_GGUF_QMV_FMT(q8_0, T1GgufQ8_0)
RX_T1_GGUF_QMV_FMT(q4_k, T1GgufQ4K)
RX_T1_GGUF_QMV_FMT(q6_k, T1GgufQ6K)
RX_T1_GGUF_QMV_FMT(q4_0, T1GgufQ4_0)
RX_T1_GGUF_QMV_FMT(q4_1, T1GgufQ4_1)
RX_T1_GGUF_QMV_FMT(q5_0, T1GgufQ5L<false>)
RX_T1_GGUF_QMV_FMT(q5_1, T1GgufQ5L<true>)
RX_T1_GGUF_QMV_FMT(q2_k, T1GgufQ2K)
RX_T1_GGUF_QMV_FMT(q3_k, T1GgufQ3K)
RX_T1_GGUF_QMV_FMT(q5_k, T1GgufQ5K)
RX_T1_GGUF_QMV_FMT(iq4_nl, T1GgufIQ4NL)
RX_T1_GGUF_QMV_FMT(iq4_xs, T1GgufIQ4XS)
RX_T1_GGUF_QMV_FMT(iq2_xxs, T1GgufIQ2XXS)
RX_T1_GGUF_QMV_FMT(iq2_xs, T1GgufIQ2XS)
RX_T1_GGUF_QMV_FMT(iq2_s, T1GgufIQ2S)
RX_T1_GGUF_QMV_FMT(iq1_s, T1GgufIQ1S)
RX_T1_GGUF_QMV_FMT(iq1_m, T1GgufIQ1M)
RX_T1_GGUF_QMV_FMT(iq3_xxs, T1GgufIQ3XXS)
RX_T1_GGUF_QMV_FMT(iq3_s, T1GgufIQ3S)
RX_T1_GGUF_QMV_FMT(mxfp4, T1GgufMXFP4)
RX_T1_GGUF_QMV_FMT(nvfp4, T1GgufNVFP4)
RX_T1_GGUF_QMV_FMT(q1_0, T1GgufQ1_0)
RX_T1_GGUF_QMV_FMT(q2_0, T1GgufQ2_0)
RX_T1_GGUF_QMV_FMT(ptq1_0, T1GgufPTQ1_0)
RX_T1_GGUF_QMV_FMT(tq1_0,  T1GgufTQ1_0)
RX_T1_GGUF_QMV_FMT(tq2_0,  T1GgufTQ2_0)
