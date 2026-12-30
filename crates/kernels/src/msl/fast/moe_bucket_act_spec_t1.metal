// Four row slots, with compile-time single-row and single-column variants.
// Keep each row's X load and dot products together to limit live vector state.
template <typename T, bool ONE_ROW, bool ONE_COL>
static inline void t1_bucket_act_dot4(
    device const T* X, uint k, long cs, bool contig,
    long xr0, long xr1, long xr2, long xr3, bool al0, bool al1, bool al2, bool al3,
    bool has_r2, bool has_r3, bool has_c1, float4 dg0, float4 du0, float4 dg1, float4 du1,
    thread float4& g0, thread float4& u0, thread float4& g1, thread float4& u1
) {
#define RX_BUCKET_ACT_ROW(R, C)                                                        \
    {                                                                                  \
        const float4 xv = t1_moe_load4(X, xr##R, k, cs, al##R, contig);                 \
        g0.C += dot(xv, dg0); u0.C += dot(xv, du0);                                     \
        if (!ONE_COL && has_c1) { g1.C += dot(xv, dg1); u1.C += dot(xv, du1); }          \
    }
    RX_BUCKET_ACT_ROW(0, x)
    if (!ONE_ROW) {
        RX_BUCKET_ACT_ROW(1, y)
        if (has_r2) RX_BUCKET_ACT_ROW(2, z)
        if (has_r3) RX_BUCKET_ACT_ROW(3, w)
    }
#undef RX_BUCKET_ACT_ROW
}

// The 16-bit Q6_K paths share a four-row schedule with column splitting.
template <typename T>
struct T1BucketActQ6K {
    template <bool ONE_ROW, bool ONE_COL = false>
    static inline __attribute__((always_inline)) void run(
        device const T* X, device const uint* G_QS, device const uint*,
        device const uint* U_QS, device const uint*,
        ulong wrow0, ulong wrow1, bool has_c1, uint,
        constant T1MoeGatherParams& P, long xr0, long xr1, long xr2, long xr3,
        bool al0, bool al1, bool al2, bool al3, bool has_r2, bool has_r3, bool contig, uint lane,
        thread float4& g0, thread float4& u0, thread float4& g1, thread float4& u1
    ) {
        constexpr uint SEG_ELEMS = 16u;
        const ulong stride = ulong(P.k >> 8) * 105ul;
        device const ushort* rg0 = (device const ushort*)G_QS + wrow0 * stride;
        device const ushort* ru0 = (device const ushort*)U_QS + wrow0 * stride;
        device const ushort* rg1 = (device const ushort*)G_QS + wrow1 * stride;
        device const ushort* ru1 = (device const ushort*)U_QS + wrow1 * stride;
        for (uint seg = lane; seg < P.k / SEG_ELEMS; seg += 32u) {
            const T1MoeQ6KSegment sb(seg);
            const auto sg0 = sb.scale(rg0), su0 = sb.scale(ru0);
            const auto sg1 = (!ONE_COL && has_c1) ? sb.scale(rg1) : sg0;
            const auto su1 = (!ONE_COL && has_c1) ? sb.scale(ru1) : su0;
            #pragma clang loop unroll(disable)
            for (uint w = 0u; w < 4u; ++w) {
                const float4 dg0 = sb.deq(rg0, w, sg0), du0 = sb.deq(ru0, w, su0);
                const float4 dg1 = (!ONE_COL && has_c1) ? sb.deq(rg1, w, sg1) : float4(0.0f);
                const float4 du1 = (!ONE_COL && has_c1) ? sb.deq(ru1, w, su1) : float4(0.0f);
                t1_bucket_act_dot4<T, ONE_ROW, ONE_COL>(
                    X, seg * SEG_ELEMS + (w << 2), P.x_cs, contig, xr0, xr1, xr2, xr3,
                    al0, al1, al2, al3, has_r2, has_r3, has_c1, dg0, du0, dg1, du1, g0, u0, g1, u1);
            }
        }
    }
};

template <typename T>
struct T1BucketActQ6KRem1 {
    static inline __attribute__((always_inline)) float4 run(
        device const T* X, device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,
        constant T1MoeGatherParams& P, long xr, bool aligned, bool contig, uint lane
    ) {
        float4 g0(0.0f), u0(0.0f), g1(0.0f), u1(0.0f);
        T1BucketActQ6K<T>::template run<true>(
            X, G_QS, G_MT, U_QS, U_MT, wrow0, wrow1, has_c1, n_segs, P,
            xr, xr, xr, xr, aligned, aligned, aligned, aligned, false, false, contig, lane, g0, u0, g1, u1);
        return float4(g0.x, g1.x, u0.x, u1.x);
    }
};

template <typename T>
struct T1BucketActQ6KSplit {
    static inline __attribute__((always_inline)) void store(
        device const T* X, device const uint* G_QS, device const uint* G_MT,
        device const uint* U_QS, device const uint* U_MT,
        ulong wrow, uint n_segs, constant T1MoeGatherParams& P,
        long xr0, long xr1, long xr2, long xr3,
        bool al0, bool al1, bool al2, bool al3, bool has_r2, bool has_r3, bool contig, uint lane,
        device T* Y, uint n, device const uint* rows,
        device const T* G_BIAS, device const T* U_BIAS, ulong bias
    ) {
        float4 g(0.0f), u(0.0f), unused_g(0.0f), unused_u(0.0f);
        T1BucketActQ6K<T>::template run<false, true>(
            X, G_QS, G_MT, U_QS, U_MT, wrow, wrow, false, n_segs, P,
            xr0, xr1, xr2, xr3, al0, al1, al2, al3, has_r2, has_r3, contig, lane, g, u, unused_g, unused_u);
        const float g0 = simd_sum(g.x), u0 = simd_sum(u.x);
        const float g1 = simd_sum(g.y), u1 = simd_sum(u.y);
        const float g2 = has_r2 ? simd_sum(g.z) : 0.0f, u2 = has_r2 ? simd_sum(u.z) : 0.0f;
        const float g3 = has_r3 ? simd_sum(g.w) : 0.0f, u3 = has_r3 ? simd_sum(u.w) : 0.0f;
        if (lane == 0u) {
            const auto oai = T1BucketActOai::load(G_BIAS, U_BIAS, bias, false, P);
            oai.store(Y, rows[0], P.n, n, false, P.aux, float4(g0, 0.0f, u0, 0.0f));
            oai.store(Y, rows[1], P.n, n, false, P.aux, float4(g1, 0.0f, u1, 0.0f));
            if (has_r2) oai.store(Y, rows[2], P.n, n, false, P.aux, float4(g2, 0.0f, u2, 0.0f));
            if (has_r3) oai.store(Y, rows[3], P.n, n, false, P.aux, float4(g3, 0.0f, u3, 0.0f));
        }
    }
};

#define RX_T1_BUCKET_ACT_Q6K_16(T)                                                                  \
    template <> struct T1BucketActMulti<T, T1GgufQ6K> {                                             \
        using Loop = T1BucketActQ6K<T>;                                                            \
        static constant constexpr bool SPLIT_COLS = true;                                          \
    };                                                                                            \
    template <> struct T1BucketActRem1<T, T1GgufQ6K> {                                              \
        static inline __attribute__((always_inline)) float4 run(                                   \
            device const T* X, device const uint* G_QS, device const uint* G_MT,                    \
            device const uint* U_QS, device const uint* U_MT,                                       \
            ulong wrow0, ulong wrow1, bool has_c1, uint n_segs,                                      \
            constant T1MoeGatherParams& P, long xr, bool aligned, bool contig, uint lane           \
        ) {                                                                                       \
            return T1BucketActQ6KRem1<T>::run(                                                      \
                X, G_QS, G_MT, U_QS, U_MT, wrow0, wrow1, has_c1, n_segs, P, xr, aligned, contig, lane); \
        }                                                                                         \
    };                                                                                            \
    template <> struct T1BucketActSplit<T, T1GgufQ6K> {                                              \
        static inline __attribute__((always_inline)) void store(                                   \
            device const T* X, device const uint* G_QS, device const uint* G_MT,                    \
            device const uint* U_QS, device const uint* U_MT,                                       \
            ulong wrow, uint n_segs, constant T1MoeGatherParams& P,                                 \
            long xr0, long xr1, long xr2, long xr3,                                                 \
            bool al0, bool al1, bool al2, bool al3, bool has_r2, bool has_r3, bool contig, uint lane, \
            device T* Y, uint n, device const uint* rows,                                          \
            device const T* G_BIAS, device const T* U_BIAS, ulong bias                              \
        ) {                                                                                       \
            T1BucketActQ6KSplit<T>::store(                                                         \
                X, G_QS, G_MT, U_QS, U_MT, wrow, n_segs, P,                                         \
                xr0, xr1, xr2, xr3, al0, al1, al2, al3, has_r2, has_r3, contig, lane,                \
                Y, n, rows, G_BIAS, U_BIAS, bias);                                                  \
        }                                                                                         \
    };

RX_T1_BUCKET_ACT_Q6K_16(half)
RX_T1_BUCKET_ACT_Q6K_16(bfloat)
#undef RX_T1_BUCKET_ACT_Q6K_16

RX_T1_MOE_BQMV_ACT_INST(q6_k, T1GgufQ6K, f16, half)
RX_T1_MOE_BQMV_ACT_INST(q6_k, T1GgufQ6K, bf16, bfloat)
