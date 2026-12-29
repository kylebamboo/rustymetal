// Tier T1 bucketed GGUF MoE matvec for sparse Fast batches. qmv handles down_proj and optional bias.
// qmv_act fuses gate/up with SwiGLU (aux 0), GeGLU (aux 1), or biased SwiGLU OAI (aux 2).
// Each weight pass serves up to four rows. Grid: indirect {ceil(N / 8), n_active_items, 1}, 128 threads.
template <typename T>
static inline float4 t1_moe_load4(
    device const T* X,
    long x_row,
    uint ko,
    long x_cs,
    bool aligned4,
    bool contig
) {
    if (aligned4) {
        return float4(*reinterpret_cast<device const vec<T, 4>*>(X + x_row + ko));
    }
    if (contig) {
        device const T* xp = X + x_row + ko;
        return float4(t1_to_f32(xp[0]), t1_to_f32(xp[1]), t1_to_f32(xp[2]), t1_to_f32(xp[3])); // lint: allow-scalar-cast (unaligned fallback)
    }
    return float4(
        t1_to_f32(X[x_row + long(ko + 0u) * x_cs]),
        t1_to_f32(X[x_row + long(ko + 1u) * x_cs]),
        t1_to_f32(X[x_row + long(ko + 2u) * x_cs]),
        t1_to_f32(X[x_row + long(ko + 3u) * x_cs]));
}

template <typename F>
struct T1BucketActDecode {
    static constant constexpr uint ROW_CHUNK = 4u;

    static inline float4 deq(uint w, uint e, typename F::Meta m) {
        return float4(F::deq(w, e, m), F::deq(w, e + 1u, m), F::deq(w, e + 2u, m), F::deq(w, e + 3u, m));
    }
};

template <>
struct T1BucketActDecode<T1GgufQ8_0> {
    static constant constexpr uint ROW_CHUNK = 2u;

    static inline float4 deq(uint w, uint, T1GgufQ8_0::Meta m) { return float4(as_type<char4>(w)) * m.a; }
};

template <>
struct T1BucketActDecode<T1GgufQ5K> {
    static constant constexpr uint ROW_CHUNK = 2u;

    static inline float4 deq(uint w, uint, T1GgufQ5K::Meta m) { return T1GgufQ5K::deq4(w, m); }
};

// On M3 Ultra, the four-row IQ1 gate/up loop spills for F32 and BF16.
// Decode a quartet together and keep at most two activation rows live per pass.
template <uint TAG>
struct T1BucketActDecode<T1GgufIQ1<TAG>> {
    typedef T1GgufIQ1<TAG> F;
    static constant constexpr uint ROW_CHUNK = 2u;

    static inline float4 deq(uint w, uint e, typename F::Meta m) { return F::deq4(w, e, m); }
};

// The four-row ternary gate/up loop spills lane registers for F32 on M3 Ultra.
template <uint TAG>
struct T1BucketActDecode<T1GgufTQ<TAG>> {
    typedef T1GgufTQ<TAG> F;
    static constant constexpr uint ROW_CHUNK = 2u;

    static inline float4 deq(uint w, uint e, typename F::Meta m) {
        const uint4 codes = (uint4(w >> (2u * e)) >> uint4(0u, 2u, 4u, 6u)) & 3u;
        return float4(int4(codes) - 1) * m.a;
    }
};

template <typename T, typename F>
struct T1BucketQmvRem1 {
    static inline __attribute__((always_inline)) float2 run(
        device const T* X, device const uint* QS, device const uint* MT,
        ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,
        constant T1MoeGatherParams& P, long xr0, bool al0, bool contig, uint lane
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint Q_PER_W = F::PER / 4u;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            const typename F::Meta ms0 = F::seg(MT, wrow0, k0, P.k);
            const typename F::Meta ms1 = F::seg(MT, wrow1, k0, P.k);
            const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
            const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
            uint ws0[W_PER_SEG], ws1[W_PER_SEG];
            t1_load_seg_words_shared<F, W_PER_SEG>(QS, qb0, ws0);
            if (has_c1) t1_load_seg_words_shared<F, W_PER_SEG>(QS, qb1, ws1);
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint w0 = ws0[j];
                const uint w1 = has_c1 ? ws1[j] : 0u;
                const typename F::Meta mw0 = F::word(ms0, j);
                const typename F::Meta mw1 = F::word(ms1, j);
                _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                    const uint ko = k0 + j * F::PER + (q << 2);
                    const float4 xv = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                    const float4 dw0 = T1BucketActDecode<F>::deq(w0, q << 2u, mw0);
                    acc0 += dot(xv, dw0);
                    if (has_c1) {
                        const float4 dw1 = T1BucketActDecode<F>::deq(w1, q << 2u, mw1);
                        acc1 += dot(xv, dw1);
                    }
                }
            }
        }
        return float2(acc0, acc1);
    }
};

template <typename T>
struct T1BucketQmvRem1<T, T1GgufQ5K> {
    static inline __attribute__((always_inline)) float2 run(
        device const T* X, device const uint* QS, device const uint* MT,
        ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,
        constant T1MoeGatherParams& P, long xr0, bool al0, bool contig, uint lane
    ) {
        float acc[2] = {0.0f, 0.0f};
        T1MoeQmvLoop<T, T1GgufQ5K, false>::run(X, QS, MT, wrow0, wrow1, has_c1, n_segs, P.k, xr0, P.x_cs, al0, contig, lane, acc);
        return float2(acc[0], acc[1]);
    }
};

template <typename T, typename F>
struct T1BucketActRem1 {
    static inline __attribute__((always_inline)) float4 run(
        device const T* X, device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,
        constant T1MoeGatherParams& P, long xr0, bool al0, bool contig, uint lane
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint Q_PER_W = F::PER / 4u;
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            const typename F::Meta mg0 = F::seg(G_MT, wrow0, k0, P.k);
            const typename F::Meta mu0 = F::seg(U_MT, wrow0, k0, P.k);
            const typename F::Meta mg1 = F::seg(G_MT, wrow1, k0, P.k);
            const typename F::Meta mu1 = F::seg(U_MT, wrow1, k0, P.k);
            const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
            const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
            uint wgs0[W_PER_SEG], wus0[W_PER_SEG], wgs1[W_PER_SEG], wus1[W_PER_SEG];
            t1_load_seg_words_shared<F, W_PER_SEG>(G_QS, qb0, wgs0);
            t1_load_seg_words_shared<F, W_PER_SEG>(U_QS, qb0, wus0);
            if (has_c1) {
                t1_load_seg_words_shared<F, W_PER_SEG>(G_QS, qb1, wgs1);
                t1_load_seg_words_shared<F, W_PER_SEG>(U_QS, qb1, wus1);
            }
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint wg0 = wgs0[j], wu0 = wus0[j];
                const uint wg1 = has_c1 ? wgs1[j] : 0u, wu1 = has_c1 ? wus1[j] : 0u;
                const typename F::Meta mwg0 = F::word(mg0, j), mwu0 = F::word(mu0, j);
                const typename F::Meta mwg1 = F::word(mg1, j), mwu1 = F::word(mu1, j);
                _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                    const uint ko = k0 + j * F::PER + (q << 2);
                    const float4 xv = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                    const float4 dg0 = T1BucketActDecode<F>::deq(wg0, q << 2u, mwg0);
                    const float4 du0 = T1BucketActDecode<F>::deq(wu0, q << 2u, mwu0);
                    g0 += dot(xv, dg0);
                    u0 += dot(xv, du0);
                    if (has_c1) {
                        const float4 dg1 = T1BucketActDecode<F>::deq(wg1, q << 2u, mwg1);
                        const float4 du1 = T1BucketActDecode<F>::deq(wu1, q << 2u, mwu1);
                        g1 += dot(xv, dg1);
                        u1 += dot(xv, du1);
                    }
                }
            }
        }
        return float4(g0, g1, u0, u1);
    }
};

template <typename T>
struct T1BucketActRem1<T, T1GgufQ5K> {
    static inline __attribute__((always_inline)) float4 run(
        device const T* X, device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,
        constant T1MoeGatherParams& P, long xr0, bool al0, bool contig, uint lane
    ) {
        float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f};
        T1MoeQmvActLoop<T, T1GgufQ5K, false>::run(X, G_QS, G_MT, U_QS, U_MT, wrow0, wrow1, has_c1, n_segs, P.k, xr0, P.x_cs, al0, contig, lane, ag, au);
        return float4(ag[0], ag[1], au[0], au[1]);
    }
};

// Center each nibble before multiplying by the scale or activation.
template <bool HIGH>
static inline float4 t1_bucket_q40_deq(uint w, half scale) {
    if (HIGH) {
        return fma(float4(as_type<uchar4>(w & 0xf0f0f0f0u)), 0.0625f, -8.0f) * float(scale);
    }
    return (float4(as_type<uchar4>(w & 0x0f0f0f0fu)) - 8.0f) * float(scale);
}

template <typename T, typename F>
struct T1BucketActMulti {
    static inline __attribute__((always_inline)) void run(
        device const T* X, device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,
        constant T1MoeGatherParams& P, long xr0, long xr1, long xr2, long xr3,
        bool al0, bool al1, bool al2, bool al3, bool has_r2, bool has_r3, bool contig, uint lane,
        thread float4& g0, thread float4& u0, thread float4& g1, thread float4& u1
    ) {
        constexpr uint W_PER_SEG = 16u / F::PER;
        constexpr uint Q_PER_W = F::PER / 4u;
        for (uint seg = lane; seg < n_segs; seg += 32u) {
            const uint k0 = seg << 4;
            const typename F::Meta mg0 = F::seg(G_MT, wrow0, k0, P.k);
            const typename F::Meta mu0 = F::seg(U_MT, wrow0, k0, P.k);
            const typename F::Meta mg1 = F::seg(G_MT, wrow1, k0, P.k);
            const typename F::Meta mu1 = F::seg(U_MT, wrow1, k0, P.k);
            const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
            const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
            _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                const uint wg0 = T1QRead<F>::word(G_QS, qb0, j), wu0 = T1QRead<F>::word(U_QS, qb0, j);
                const uint wg1 = T1QRead<F>::word(G_QS, qb1, j), wu1 = T1QRead<F>::word(U_QS, qb1, j);
                const typename F::Meta mwg0 = F::word(mg0, j), mwu0 = F::word(mu0, j);
                const typename F::Meta mwg1 = F::word(mg1, j), mwu1 = F::word(mu1, j);
                _Pragma("unroll") for (uint q = 0; q < Q_PER_W; ++q) {
                    const uint ko = k0 + j * F::PER + (q << 2);
                    const float4 x0 = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                    const float4 x1 = t1_moe_load4(X, xr1, ko, P.x_cs, al1, contig);
                    const float4 x2 = (has_r2) ? t1_moe_load4(X, xr2, ko, P.x_cs, al2, contig) : float4(0.0f);
                    const float4 x3 = (has_r3) ? t1_moe_load4(X, xr3, ko, P.x_cs, al3, contig) : float4(0.0f);
                    const float4 dg0 = T1BucketActDecode<F>::deq(wg0, q << 2u, mwg0);
                    const float4 du0 = T1BucketActDecode<F>::deq(wu0, q << 2u, mwu0);
                    g0.x += dot(x0, dg0); u0.x += dot(x0, du0);
                    g0.y += dot(x1, dg0); u0.y += dot(x1, du0);
                    if (has_r2) { g0.z += dot(x2, dg0); u0.z += dot(x2, du0); }
                    if (has_r3) { g0.w += dot(x3, dg0); u0.w += dot(x3, du0); }
                    if (has_c1) {
                        const float4 dg1 = T1BucketActDecode<F>::deq(wg1, q << 2u, mwg1);
                        const float4 du1 = T1BucketActDecode<F>::deq(wu1, q << 2u, mwu1);
                        g1.x += dot(x0, dg1); u1.x += dot(x0, du1);
                        g1.y += dot(x1, dg1); u1.y += dot(x1, du1);
                        if (has_r2) { g1.z += dot(x2, dg1); u1.z += dot(x2, du1); }
                        if (has_r3) { g1.w += dot(x3, dg1); u1.w += dot(x3, du1); }
                    }
                }
            }
        }
    }
};

template <typename T>
static inline float4 t1_bucket_q40_load_x(device const T* X, long xr, uint ko, long stride, bool aligned) {
    device const T* p = X + xr + long(ko) * stride;
    if (aligned) return float4(*reinterpret_cast<device const vec<T, 4>*>(p));
    return float4(t1_to_f32(p[0]), t1_to_f32(p[stride]), // lint: allow-scalar-cast (unaligned or strided input)
                  t1_to_f32(p[2l * stride]), t1_to_f32(p[3l * stride]));
}
template <typename T>
struct T1BucketActMulti<T, T1GgufQ4_0> {
    template <bool SINGLE, bool HIGH>
    static inline __attribute__((always_inline)) void accumulate(
        device const T* X, uint ko, long x_cs, long4 xr, bool4 aligned, bool has_r2, bool has_r3,
        uint wg, uint wu, uint wg1, uint wu1, half sg, half su, half sg1, half su1, bool has_c1,
        thread float4& gate, thread float4& up, thread float4& gate1, thread float4& up1
    ) {
        const float4 dg = t1_bucket_q40_deq<HIGH>(wg, sg), du = t1_bucket_q40_deq<HIGH>(wu, su);
        const float4 dg1 = t1_bucket_q40_deq<HIGH>(wg1, sg1), du1 = t1_bucket_q40_deq<HIGH>(wu1, su1);
        const uint count = SINGLE ? 1u : (has_r3 ? 4u : (has_r2 ? 3u : 2u));
        // Keep a single activation quartet live as the packed word is reused across rows.
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < count; ++r) {
            const float4 xv = t1_bucket_q40_load_x(X, xr[r], ko, x_cs, aligned[r]);
            gate[r] += dot(xv, dg);
            up[r] += dot(xv, du);
            if (has_c1) { gate1[r] += dot(xv, dg1); up1[r] += dot(xv, du1); }
        }
    }

    template <bool SINGLE = false>
    static inline __attribute__((always_inline)) void run(
        device const T* X, device const uint* G_QS, device const uint*,
        device const uint* U_QS, device const uint*,
        ulong wrow0, ulong, bool has_c1, uint,
        constant T1MoeGatherParams& P, long xr0, long xr1, long xr2, long xr3,
        bool al0, bool al1, bool al2, bool al3, bool has_r2, bool has_r3, bool, uint lane,
        thread float4& g0, thread float4& u0, thread float4& g1, thread float4& u1
    ) {
        const long4 xr = long4(xr0, xr1, xr2, xr3);
        const bool4 aligned = bool4(al0, al1, al2, al3);
        const uint nb = P.k >> 5;
        const ulong row_w = 9ul * ulong(nb);
        device const ushort* g0p = (device const ushort*)G_QS + wrow0 * row_w;
        device const ushort* u0p = (device const ushort*)U_QS + wrow0 * row_w;
        device const ushort* g1p = g0p + row_w;
        device const ushort* u1p = u0p + row_w;
        for (uint blk = lane; blk < nb; blk += 32u) {
            const ulong bo = ulong(blk) * 9ul;
            const uint k0 = blk << 5;
            const half sg0 = as_type<half>(g0p[bo]), su0 = as_type<half>(u0p[bo]);
            const half sg1 = has_c1 ? as_type<half>(g1p[bo]) : 0.0h;
            const half su1 = has_c1 ? as_type<half>(u1p[bo]) : 0.0h;
            #pragma clang loop unroll(disable)
            for (uint j = 0u; j < 4u; ++j) {
                const ulong qo = bo + 1ul + ulong(j << 1);
                const uint wg0 = t1_q6k_u32(g0p + qo), wu0 = t1_q6k_u32(u0p + qo);
                const uint wg1 = has_c1 ? t1_q6k_u32(g1p + qo) : 0u;
                const uint wu1 = has_c1 ? t1_q6k_u32(u1p + qo) : 0u;
                const uint ko = k0 + (j << 2);
                accumulate<SINGLE, false>(X, ko, P.x_cs, xr, aligned, has_r2, has_r3,
                                          wg0, wu0, wg1, wu1, sg0, su0, sg1, su1, has_c1, g0, u0, g1, u1);
                accumulate<SINGLE, true>(X, ko + 16u, P.x_cs, xr, aligned, has_r2, has_r3,
                                         wg0, wu0, wg1, wu1, sg0, su0, sg1, su1, has_c1, g0, u0, g1, u1);
            }
        }
    }
};

template <typename T>
struct T1BucketActRem1<T, T1GgufQ4_0> {
    static inline __attribute__((always_inline)) float4 run(
        device const T* X, device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,
        constant T1MoeGatherParams& P, long xr0, bool al0, bool contig, uint lane
    ) {
        float4 g0(0.0f), u0(0.0f), g1(0.0f), u1(0.0f);
        T1BucketActMulti<T, T1GgufQ4_0>::template run<true>(
            X, G_QS, G_MT, U_QS, U_MT, wrow0, wrow1, has_c1, n_segs, P,
            xr0, 0l, 0l, 0l, al0, false, false, false, false, false, contig, lane, g0, u0, g1, u1);
        return float4(g0.x, g1.x, u0.x, u1.x);
    }
};

static inline float t1_moe_bucket_epilogue(float s, float b, uint aux, float clamp_c) {
    if (aux == 2u) return t1_moe_clamped_relu2(s, clamp_c);
    return (aux == 1u) ? (s + b) : s;
}

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_bucket_qmv(
    device const T*               X     [[buffer(0)]],
    device const uint*            QS    [[buffer(1)]],
    device const uint*            MT    [[buffer(2)]],
    device const T*               BIAS  [[buffer(3)]],
    device T*                     Y     [[buffer(4)]],
    constant T1MoeGatherParams&   P     [[buffer(5)]],
    device const uint*            sc    [[buffer(7)]],
    uint3                         tg    [[threadgroup_position_in_grid]],
    uint                          sg_id [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2u;
    constexpr uint W_PER_SEG = 16u / F::PER;
    constexpr uint Q_PER_W = F::PER / 4u;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    if (n_base >= P.n) return;

    uint e = 0u;
    device const uint* rows = nullptr;
    uint len = 0u;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;

    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u);
            for (uint m = 0; m < len; ++m) {
                const ulong y_base = ulong(rows[m]) * P.n;
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) Y[y_base + col] = t1_from_f32<T>(qnan);
                }
            }
        }
        return;
    }

    const bool has_c1 = (n_base + 1u) < P.n;
    const ulong wrow0 = ulong(e) * t1_gg_exp_rows(P, P.n) + ulong(n_base);
    const ulong wrow1 = has_c1 ? (wrow0 + 1ul) : wrow0;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;

    // Stream up to 4 rows per weight pass with zero `xv[16]` arrays (0 stack spills, 1 weight read for M=1..4).
    for (uint m_off = 0u; m_off < len; m_off += 4u) {
        const uint rem = len - m_off;
        const long xr0 = P.x_off + long(rows[m_off] / P.kk) * P.x_ts + long(rows[m_off] % P.kk) * P.x_js;
        const bool al0 = contig && ((xr0 & 3l) == 0l);

        if (rem == 1u) {
            const float2 acc = T1BucketQmvRem1<T, F>::run(X, QS, MT, wrow0, wrow1, has_c1, n_segs, P, xr0, al0, contig, lane);
            const float s0 = simd_sum(acc.x), s1 = simd_sum(acc.y);
            if (lane == 0u) {
                const ulong y0 = ulong(rows[m_off]) * P.n;
                const uint aux = P.aux;
                const float clamp_c = (aux == 2u) ? as_type<float>(uint(P.w_ns)) : 0.0f;
                const float b0 = (aux == 1u) ? t1_to_f32(BIAS[ulong(e) * P.n + n_base]) : 0.0f;
                Y[y0 + n_base] = t1_from_f32<T>(t1_moe_bucket_epilogue(s0, b0, aux, clamp_c));
                if (has_c1) {
                    const float b1 = (aux == 1u) ? t1_to_f32(BIAS[ulong(e) * P.n + n_base + 1u]) : 0.0f;
                    Y[y0 + n_base + 1u] = t1_from_f32<T>(t1_moe_bucket_epilogue(s1, b1, aux, clamp_c));
                }
            }
        } else {
            const uint r1_id = rows[m_off + 1u];
            const long xr1 = P.x_off + long(r1_id / P.kk) * P.x_ts + long(r1_id % P.kk) * P.x_js;
            const bool al1 = contig && ((xr1 & 3l) == 0l);
            const uint r2_id = (rem > 2u) ? rows[m_off + 2u] : 0u;
            const long xr2 = (rem > 2u) ? (P.x_off + long(r2_id / P.kk) * P.x_ts + long(r2_id % P.kk) * P.x_js) : xr0;
            const bool al2 = (rem > 2u) && contig && ((xr2 & 3l) == 0l);
            const uint r3_id = (rem > 3u) ? rows[m_off + 3u] : 0u;
            const long xr3 = (rem > 3u) ? (P.x_off + long(r3_id / P.kk) * P.x_ts + long(r3_id % P.kk) * P.x_js) : xr0;
            const bool al3 = (rem > 3u) && contig && ((xr3 & 3l) == 0l);

            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint seg = lane; seg < n_segs; seg += 32u) {
                const uint k0 = seg << 4;
                const typename F::Meta ms0 = F::seg(MT, wrow0, k0, P.k);
                const typename F::Meta ms1 = F::seg(MT, wrow1, k0, P.k);
                const ulong qb0 = T1QL<F>::at(wrow0, seg * 16u, P.k);
                const ulong qb1 = T1QL<F>::at(wrow1, seg * 16u, P.k);
                _Pragma("unroll") for (uint j = 0; j < W_PER_SEG; ++j) {
                    const uint w0 = T1QRead<F>::word(QS, qb0, j);
                    const uint w1 = T1QRead<F>::word(QS, qb1, j);
                    const typename F::Meta mw0 = F::word(ms0, j);
                    const typename F::Meta mw1 = F::word(ms1, j);
                    _Pragma("clang loop unroll(disable)") for (uint q = 0; q < Q_PER_W; ++q) {
                        const uint ko = k0 + j * F::PER + (q << 2);
                        const float4 x0 = t1_moe_load4(X, xr0, ko, P.x_cs, al0, contig);
                        const float4 x1 = t1_moe_load4(X, xr1, ko, P.x_cs, al1, contig);
                        const float4 x2 = (rem > 2u) ? t1_moe_load4(X, xr2, ko, P.x_cs, al2, contig) : float4(0.0f);
                        const float4 x3 = (rem > 3u) ? t1_moe_load4(X, xr3, ko, P.x_cs, al3, contig) : float4(0.0f);
                        const float4 dw0 = T1BucketActDecode<F>::deq(w0, q << 2u, mw0);
                        acc0.x += dot(x0, dw0);
                        acc0.y += dot(x1, dw0);
                        if (rem > 2u) acc0.z += dot(x2, dw0);
                        if (rem > 3u) acc0.w += dot(x3, dw0);
                        if (has_c1) {
                            const float4 dw1 = T1BucketActDecode<F>::deq(w1, q << 2u, mw1);
                            acc1.x += dot(x0, dw1);
                            acc1.y += dot(x1, dw1);
                            if (rem > 2u) acc1.z += dot(x2, dw1);
                            if (rem > 3u) acc1.w += dot(x3, dw1);
                        }
                    }
                }
            }
            const float s00 = simd_sum(acc0.x), s01 = simd_sum(acc1.x);
            const float s10 = simd_sum(acc0.y), s11 = simd_sum(acc1.y);
            const float s20 = (rem > 2u) ? simd_sum(acc0.z) : 0.0f;
            const float s21 = (rem > 2u) ? simd_sum(acc1.z) : 0.0f;
            const float s30 = (rem > 3u) ? simd_sum(acc0.w) : 0.0f;
            const float s31 = (rem > 3u) ? simd_sum(acc1.w) : 0.0f;
            if (lane == 0u) {
                const uint aux = P.aux;
                const float clamp_c = (aux == 2u) ? as_type<float>(uint(P.w_ns)) : 0.0f;
                const float b0 = (aux == 1u) ? t1_to_f32(BIAS[ulong(e) * P.n + n_base]) : 0.0f;
                const float b1 = (aux == 1u && has_c1) ? t1_to_f32(BIAS[ulong(e) * P.n + n_base + 1u]) : 0.0f;
                const uint cnt = (rem < 4u) ? rem : 4u;
                for (uint k = 0u; k < cnt; ++k) {
                    const float v0 = (k == 0u) ? s00 : ((k == 1u) ? s10 : ((k == 2u) ? s20 : s30));
                    const ulong yk = ulong(rows[m_off + k]) * P.n;
                    Y[yk + n_base] = t1_from_f32<T>(t1_moe_bucket_epilogue(v0, b0, aux, clamp_c));
                    if (has_c1) {
                        const float v1 = (k == 0u) ? s01 : ((k == 1u) ? s11 : ((k == 2u) ? s21 : s31));
                        Y[yk + n_base + 1u] = t1_from_f32<T>(t1_moe_bucket_epilogue(v1, b1, aux, clamp_c));
                    }
                }
            }
        }
    }
}

static inline float t1_moe_apply_act(
    float g, float u, uint aux, float gb, float ub, float alpha, float limit
) {
    if (aux == 2u) {
        const float x = min(g + gb, limit);
        const float y = clamp(u + ub, -limit, limit);
        const float ax = alpha * x;
        const float glu = (ax < -80.0f) ? 0.0f : (x / (1.0f + fast::exp(-ax)));
        return glu * (y + 1.0f);
    }
    float act;
    if (aux != 0u) {
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
    } else {
        act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
    }
    return act * u;
}

struct T1BucketActOai {
    float gb0, ub0, gb1, ub1, alpha, limit;
    template <typename T>
    static inline T1BucketActOai load(
        device const T* G, device const T* U, ulong b, bool has_c1, constant T1MoeGatherParams& P
    ) {
        if (P.aux != 2u) return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        return {t1_to_f32(G[b]), t1_to_f32(U[b]),
                has_c1 ? t1_to_f32(G[b + 1u]) : 0.0f, has_c1 ? t1_to_f32(U[b + 1u]) : 0.0f,
                as_type<float>(uint(P.w_ns)), as_type<float>(uint(P.w_ks))};
    }

    template <typename T>
    inline void store(device T* Y, uint row, uint n, uint col, bool has_c1, uint aux, float4 gu) const {
        const ulong y = ulong(row) * n + col;
        Y[y] = t1_from_f32<T>(t1_moe_apply_act(gu.x, gu.z, aux, gb0, ub0, alpha, limit));
        if (has_c1) Y[y + 1u] = t1_from_f32<T>(t1_moe_apply_act(gu.y, gu.w, aux, gb1, ub1, alpha, limit));
    }
};

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_bucket_qmv_act(
    device const T*               X      [[buffer(0)]],
    device const uint*            G_QS   [[buffer(1)]],
    device const uint*            G_MT   [[buffer(2)]],
    device const uint*            U_QS   [[buffer(3)]],
    device const uint*            U_MT   [[buffer(4)]],
    device T*                     Y      [[buffer(5)]],
    constant T1MoeGatherParams&   P      [[buffer(6)]],
    device const uint*            sc     [[buffer(7)]],
    device const T*               G_BIAS [[buffer(8)]],
    device const T*               U_BIAS [[buffer(9)]],
    uint3                         tg     [[threadgroup_position_in_grid]],
    uint                          sg_id  [[simdgroup_index_in_threadgroup]],
    uint                          lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NR = 2u;
    constexpr uint ROW_CHUNK = T1BucketActDecode<F>::ROW_CHUNK;
    const uint n_base = (tg.x * 4u + sg_id) * NR;
    if (n_base >= P.n) return;

    uint e = 0u;
    device const uint* rows = nullptr;
    uint len = 0u;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;

    if (e >= P.e) {
        if (lane == 0u) {
            const float qnan = as_type<float>(0x7fc00000u);
            for (uint m = 0; m < len; ++m) {
                const ulong y_base = ulong(rows[m]) * P.n;
                _Pragma("unroll") for (uint r = 0; r < NR; ++r) {
                    const uint col = n_base + r;
                    if (col < P.n) Y[y_base + col] = t1_from_f32<T>(qnan);
                }
            }
        }
        return;
    }

    const bool has_c1 = (n_base + 1u) < P.n;
    const ulong wrow0 = ulong(e) * t1_gg_exp_rows(P, P.n) + ulong(n_base);
    const ulong wrow1 = has_c1 ? (wrow0 + 1ul) : wrow0;
    const bool contig = (P.x_cs == 1);
    const uint n_segs = P.k >> 4;
    for (uint m_off = 0u; m_off < len; m_off += ROW_CHUNK) {
        const uint rem = len - m_off;
        const uint r0_id = rows[m_off];
        const long xr0 = P.x_off + long(r0_id / P.kk) * P.x_ts + long(r0_id % P.kk) * P.x_js;
        const bool al0 = contig && ((xr0 & 3l) == 0l);

        if (rem == 1u) {
            const float4 gu = T1BucketActRem1<T, F>::run(X, G_QS, G_MT, U_QS, U_MT, wrow0, wrow1, has_c1, n_segs, P, xr0, al0, contig, lane);
            const float sg0 = simd_sum(gu.x), su0 = simd_sum(gu.z);
            const float sg1 = simd_sum(gu.y), su1 = simd_sum(gu.w);
            if (lane == 0u) {
                const auto oai = T1BucketActOai::load(G_BIAS, U_BIAS, ulong(e) * P.n + n_base, has_c1, P);
                oai.store(Y, rows[m_off], P.n, n_base, has_c1, P.aux, float4(sg0, sg1, su0, su1));
            }
        } else {
            const bool has_r2 = ROW_CHUNK > 2u && rem > 2u;
            const bool has_r3 = ROW_CHUNK > 3u && rem > 3u;
            const uint r1_id = rows[m_off + 1u];
            const long xr1 = P.x_off + long(r1_id / P.kk) * P.x_ts + long(r1_id % P.kk) * P.x_js;
            const bool al1 = contig && ((xr1 & 3l) == 0l);
            const uint r2_id = (has_r2) ? rows[m_off + 2u] : r0_id;
            const long xr2 = (has_r2) ? (P.x_off + long(r2_id / P.kk) * P.x_ts + long(r2_id % P.kk) * P.x_js) : xr0;
            const bool al2 = (has_r2) && contig && ((xr2 & 3l) == 0l);
            const uint r3_id = (has_r3) ? rows[m_off + 3u] : r0_id;
            const long xr3 = (has_r3) ? (P.x_off + long(r3_id / P.kk) * P.x_ts + long(r3_id % P.kk) * P.x_js) : xr0;
            const bool al3 = (has_r3) && contig && ((xr3 & 3l) == 0l);

            float4 g0 = float4(0.0f), u0 = float4(0.0f);
            float4 g1 = float4(0.0f), u1 = float4(0.0f);
            T1BucketActMulti<T, F>::run(
                X, G_QS, G_MT, U_QS, U_MT, wrow0, wrow1, has_c1, n_segs, P,
                xr0, xr1, xr2, xr3, al0, al1, al2, al3, has_r2, has_r3, contig, lane, g0, u0, g1, u1);
            const float sg00 = simd_sum(g0.x), su00 = simd_sum(u0.x), sg01 = simd_sum(g1.x), su01 = simd_sum(u1.x);
            const float sg10 = simd_sum(g0.y), su10 = simd_sum(u0.y), sg11 = simd_sum(g1.y), su11 = simd_sum(u1.y);
            const float sg20 = (has_r2) ? simd_sum(g0.z) : 0.0f, su20 = (has_r2) ? simd_sum(u0.z) : 0.0f;
            const float sg21 = (has_r2) ? simd_sum(g1.z) : 0.0f, su21 = (has_r2) ? simd_sum(u1.z) : 0.0f;
            const float sg30 = (has_r3) ? simd_sum(g0.w) : 0.0f, su30 = (has_r3) ? simd_sum(u0.w) : 0.0f;
            const float sg31 = (has_r3) ? simd_sum(g1.w) : 0.0f, su31 = (has_r3) ? simd_sum(u1.w) : 0.0f;
            if (lane == 0u) {
                const auto oai = T1BucketActOai::load(G_BIAS, U_BIAS, ulong(e) * P.n + n_base, has_c1, P);
                oai.store(Y, rows[m_off], P.n, n_base, has_c1, P.aux, float4(sg00, sg01, su00, su01));
                oai.store(Y, rows[m_off + 1u], P.n, n_base, has_c1, P.aux, float4(sg10, sg11, su10, su11));
                if (has_r2) oai.store(Y, rows[m_off + 2u], P.n, n_base, has_c1, P.aux, float4(sg20, sg21, su20, su21));
                if (has_r3) oai.store(Y, rows[m_off + 3u], P.n, n_base, has_c1, P.aux, float4(sg30, sg31, su30, su31));
            }
        }
    }
}

#define RX_T1_MOE_BQMV_INST(FTAG, FTYPE, DTAG, DTYPE)                                              \
    template [[host_name("t1_moe_gguf_bucket_qmv_" #FTAG "_" #DTAG)]]                              \
    [[kernel]] void t1_moe_gguf_bucket_qmv<DTYPE, FTYPE>(                                          \
        device const DTYPE*, device const uint*, device const uint*, device const DTYPE*,          \
        device DTYPE*, constant T1MoeGatherParams&, device const uint*, uint3, uint, uint);        \
    template [[host_name("t1_moe_gguf_bucket_qmv_act_" #FTAG "_" #DTAG)]]                          \
    [[kernel]] void t1_moe_gguf_bucket_qmv_act<DTYPE, FTYPE>(                                      \
        device const DTYPE*, device const uint*, device const uint*,                               \
        device const uint*, device const uint*, device DTYPE*,                                     \
        constant T1MoeGatherParams&, device const uint*,                                           \
        device const DTYPE*, device const DTYPE*, uint3, uint, uint);

#define RX_T1_MOE_BQMV_FMT(FTAG, FTYPE)                                                            \
    RX_T1_MOE_BQMV_INST(FTAG, FTYPE, f32, float)                                                   \
    RX_T1_MOE_BQMV_INST(FTAG, FTYPE, f16, half)                                                    \
    RX_T1_MOE_BQMV_INST(FTAG, FTYPE, bf16, bfloat)

RX_T1_MOE_BQMV_FMT(q8_0, T1GgufQ8_0)
RX_T1_MOE_BQMV_FMT(q4_k, T1GgufQ4K)
RX_T1_MOE_BQMV_FMT(q6_k, T1GgufQ6K)
RX_T1_MOE_BQMV_FMT(q4_0, T1GgufQ4_0)
RX_T1_MOE_BQMV_FMT(q4_1, T1GgufQ4_1)
RX_T1_MOE_BQMV_FMT(q5_0, T1GgufQ5L<false>)
RX_T1_MOE_BQMV_FMT(q5_1, T1GgufQ5L<true>)
RX_T1_MOE_BQMV_FMT(q2_k, T1GgufQ2K)
RX_T1_MOE_BQMV_FMT(q3_k, T1GgufQ3K)
RX_T1_MOE_BQMV_FMT(q5_k, T1GgufQ5K)
RX_T1_MOE_BQMV_FMT(iq4_nl, T1GgufIQ4NL)
RX_T1_MOE_BQMV_FMT(iq4_xs, T1GgufIQ4XS)
RX_T1_MOE_BQMV_FMT(iq2_xxs, T1GgufIQ2XXS)
RX_T1_MOE_BQMV_FMT(iq2_xs, T1GgufIQ2XS)
RX_T1_MOE_BQMV_FMT(iq2_s, T1GgufIQ2S)
RX_T1_MOE_BQMV_FMT(iq1_s, T1GgufIQ1S)
RX_T1_MOE_BQMV_FMT(iq1_m, T1GgufIQ1M)
RX_T1_MOE_BQMV_FMT(iq3_xxs, T1GgufIQ3XXS)
RX_T1_MOE_BQMV_FMT(iq3_s, T1GgufIQ3S)
RX_T1_MOE_BQMV_FMT(mxfp4, T1GgufMXFP4)
RX_T1_MOE_BQMV_FMT(nvfp4, T1GgufNVFP4)
RX_T1_MOE_BQMV_FMT(q1_0, T1GgufQ1_0)
RX_T1_MOE_BQMV_FMT(q2_0, T1GgufQ2_0)
RX_T1_MOE_BQMV_FMT(ptq1_0, T1GgufPTQ1_0)
RX_T1_MOE_BQMV_FMT(tq1_0,  T1GgufTQ1_0)
RX_T1_MOE_BQMV_FMT(tq2_0,  T1GgufTQ2_0)
