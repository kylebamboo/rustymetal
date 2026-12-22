// Tier T1 cooperative GGUF K-tile dequantizers into contiguous `8x8` block-packed SRAM
// `Bs[NB][KB][64]` (`Bs[nb][kb][lr * 8 + lc]`, stride-8 `simdgroup_load` with zero `+8` padding).
// Shared prerequisite for `gguf_mm_t1.metal` and `moe_mm_t1.metal` (`Domain::FastGguf`,
// `Domain::FastMoe`).
//
// Specializations:
//   - `T1DeqTile<F, BK>` (generic):
//       * `step8` (all 128 threads active when `BN=32, BK=32` and `F::PER <= 8`): 1x8-elem store
//         into `&Bs[nb][b_k8][lr * 8]`.
//       * `step` (16 elements per active thread; `if (tid < 64u)` when `BN=32, BK=32, F::PER==16`):
//         split into 2x8-elem stores `&Bs[nb][kb0][lr * 8]` and `&Bs[nb][kb0 + 1][lr * 8]`,
//         zeroing BOTH halves on tail `!(col_ok && k_seg < K)`.
//   - `T1DeqTile<T1GgufQ6K, 64u>`: 1.0x `210 B/SB` bandwidth over `BK=64` (`mm16*`), 2x8-elem
//     stores at `kb = b_sh` and `kb = b_sh + 4`.
//   - `T1DeqTile<T1GgufQ6K, 32u>`: 1.0x `210 B/SB` bandwidth over `BK=32` (`mm64` 128T `step8` +
//     `mm32` 128T 2x8-elem `step`), zero global loads on `(k0 & 127) in {64, 96}`.
//   - `T1DeqTile<T1GgufQ8_0, 32u>`: caches 4 consecutive `f16` block scales (`128` K-elements)
//     across `BK=32` steps to eliminate per-16 scale reloads (`mm64` 128T `step8` + `mm32` 2x8
//     `step`).

#ifndef RX_T1_GGUF_DEQ_TILE_H
#define RX_T1_GGUF_DEQ_TILE_H

static inline void t1_zero_half8(threadgroup half* dst) {
    *(threadgroup half4*)(dst)      = half4(0.0h);
    *(threadgroup half4*)(dst + 4u) = half4(0.0h);
}

static inline void t1_q6k_store_half4(uint q4, half ha, threadgroup half* dst) {
    *(threadgroup half4*)(dst) = (half4(as_type<uchar4>(q4)) - 32.0h) * ha;
}

template <typename F, uint BK>
struct T1DeqTile {
    typedef typename F::SB State;
    typedef typename F::SB State8;

    static inline void step8(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_k8,
        uint K,
        thread State8& sb,
        threadgroup half* dst
    ) {
        const uint k_seg = k0 + (b_k8 << 3u);
        if (col_ok && k_seg < K) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col, k_seg, K);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col, k_seg, K, sb);
            const ulong wi = T1QL<F>::at(col, k_seg, K);
            constexpr uint W_PER_8 = 8u / F::PER;
            uint ws[W_PER_8];
            t1_load_seg_words_shared<F, W_PER_8>(QS, wi, ws);
            _Pragma("unroll") for (uint jj = 0; jj < W_PER_8; ++jj) {
                const typename F::Meta mw = F::word(seg_m, jj);
                F::deq_word_half4(ws[jj], mw, dst + jj * F::PER);
            }
        } else {
            t1_zero_half8(dst);
        }
    }

    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& sb,
        threadgroup half (*bs_nb)[64],
        uint lr8
    ) {
        const uint kb0 = b_sh << 1u;
        threadgroup half* dst0 = &bs_nb[kb0][lr8];
        threadgroup half* dst1 = &bs_nb[kb0 + 1u][lr8];
        const uint k_seg = k0 + (b_sh << 4u);
        if (col_ok && k_seg < K) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col, k_seg, K);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col, k_seg, K, sb);
            const ulong wi = T1QL<F>::at(col, k_seg, K);
            constexpr uint W_PER_SEG = 16u / F::PER;
            uint ws[W_PER_SEG];
            t1_load_seg_words_shared<F, W_PER_SEG>(QS, wi, ws);
            if (F::PER == 16u) {
                const typename F::Meta mw = F::word(seg_m, 0u);
                const uint w = ws[0];
                *(threadgroup half4*)(dst0)      = half4(half(F::deq(w, 0u,  mw)), half(F::deq(w, 1u,  mw)), half(F::deq(w, 2u,  mw)), half(F::deq(w, 3u,  mw)));
                *(threadgroup half4*)(dst0 + 4u) = half4(half(F::deq(w, 4u,  mw)), half(F::deq(w, 5u,  mw)), half(F::deq(w, 6u,  mw)), half(F::deq(w, 7u,  mw)));
                *(threadgroup half4*)(dst1)      = half4(half(F::deq(w, 8u,  mw)), half(F::deq(w, 9u,  mw)), half(F::deq(w, 10u, mw)), half(F::deq(w, 11u, mw)));
                *(threadgroup half4*)(dst1 + 4u) = half4(half(F::deq(w, 12u, mw)), half(F::deq(w, 13u, mw)), half(F::deq(w, 14u, mw)), half(F::deq(w, 15u, mw)));
            } else {
                _Pragma("unroll") for (uint jj = 0; jj < W_PER_SEG; ++jj) {
                    const typename F::Meta mw = F::word(seg_m, jj);
                    const uint elem_off = jj * F::PER;
                    threadgroup half* dst = (elem_off < 8u) ? (dst0 + elem_off) : (dst1 + (elem_off - 8u));
                    F::deq_word_half4(ws[jj], mw, dst);
                }
            }
        } else {
            t1_zero_half8(dst0);
            t1_zero_half8(dst1);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ6K, 64u> {
    struct State {
        float d;
        half ha2, ha3;
        uint2 ql0, ql1, qh;
    };
    static inline void step(
        device const uint* QS,
        device const uint*,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& st,
        threadgroup half (*bs_nb)[64],
        uint lr8
    ) {
        threadgroup half* dst0 = &bs_nb[b_sh][lr8];
        threadgroup half* dst1 = &bs_nb[b_sh + 4u][lr8];
        if (col_ok && k0 + 64u <= K) {
            if ((k0 & 127u) == 0u) {
                device const ushort* blk = (device const ushort*)QS
                    + (col * ulong(K >> 8) + ulong(k0 >> 8)) * 105ul;
                const uint h = (k0 >> 7) & 1u;
                const uint l_shift = (b_sh >> 1) << 3u;
                if ((k0 & 255u) == 0u) {
                    st.d = float(as_type<half>(blk[104u]));
                }
                const packed_ushort4 sc = *reinterpret_cast<device const packed_ushort4*>(blk + 96u + h * 4u);
                const uint2 ql0 = t1_q6k_u32x2(blk + h * 32u + b_sh * 4u);
                const uint2 ql1 = t1_q6k_u32x2(blk + h * 32u + 16u + b_sh * 4u);
                const uint2 qh  = t1_q6k_u32x2(blk + 64u + h * 16u + b_sh * 4u);

                const half ha0 = half(st.d * float(as_type<char>(uchar((sc[0] >> l_shift) & 0xffu))));
                const half ha1 = half(st.d * float(as_type<char>(uchar((sc[1] >> l_shift) & 0xffu))));
                st.ha2         = half(st.d * float(as_type<char>(uchar((sc[2] >> l_shift) & 0xffu))));
                st.ha3         = half(st.d * float(as_type<char>(uchar((sc[3] >> l_shift) & 0xffu))));
                st.ql0 = ql0;
                st.ql1 = ql1;
                st.qh  = qh;

                t1_q6k_store_half4((ql0.x & 0x0f0f0f0fu) | ((qh.x & 0x03030303u) << 4u), ha0, dst0);
                t1_q6k_store_half4((ql0.y & 0x0f0f0f0fu) | ((qh.y & 0x03030303u) << 4u), ha0, dst0 + 4u);
                t1_q6k_store_half4((ql1.x & 0x0f0f0f0fu) | ((qh.x & 0x0c0c0c0cu) << 2u), ha1, dst1);
                t1_q6k_store_half4((ql1.y & 0x0f0f0f0fu) | ((qh.y & 0x0c0c0c0cu) << 2u), ha1, dst1 + 4u);
            } else {
                t1_q6k_store_half4(((st.ql0.x >> 4u) & 0x0f0f0f0fu) | (st.qh.x & 0x30303030u), st.ha2, dst0);
                t1_q6k_store_half4(((st.ql0.y >> 4u) & 0x0f0f0f0fu) | (st.qh.y & 0x30303030u), st.ha2, dst0 + 4u);
                t1_q6k_store_half4(((st.ql1.x >> 4u) & 0x0f0f0f0fu) | ((st.qh.x >> 2u) & 0x30303030u), st.ha3, dst1);
                t1_q6k_store_half4(((st.ql1.y >> 4u) & 0x0f0f0f0fu) | ((st.qh.y >> 2u) & 0x30303030u), st.ha3, dst1 + 4u);
            }
        } else {
            t1_zero_half8(dst0);
            t1_zero_half8(dst1);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ6K, 32u> {
    struct State8 {
        float d;
        half ha1, ha2, ha3;
        uint2 ql0, ql1, qh;
    };
    struct State {
        float d;
        half ha1, ha2, ha3;
        uint2 ql0_a, ql0_b, ql1_a, ql1_b, qh_a, qh_b;
    };

    static inline void step8(
        device const uint* QS,
        device const uint*,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_k8,
        uint K,
        thread State8& st,
        threadgroup half* dst
    ) {
        if (col_ok && k0 + 32u <= K) {
            const uint sub = k0 & 127u;
            if (sub == 0u) {
                device const ushort* blk = (device const ushort*)QS
                    + (col * ulong(K >> 8) + ulong(k0 >> 8)) * 105ul;
                const uint h = (k0 >> 7) & 1u;
                const uint l_shift = (b_k8 >> 1) << 3u;
                if ((k0 & 255u) == 0u) {
                    st.d = float(as_type<half>(blk[104u]));
                }
                const packed_ushort4 sc = *reinterpret_cast<device const packed_ushort4*>(blk + 96u + h * 4u);
                const uint2 ql0 = t1_q6k_u32x2(blk + h * 32u + b_k8 * 4u);
                const uint2 qh  = t1_q6k_u32x2(blk + 64u + h * 16u + b_k8 * 4u);
                const half ha0  = half(st.d * float(as_type<char>(uchar((sc[0] >> l_shift) & 0xffu))));
                st.ha1          = half(st.d * float(as_type<char>(uchar((sc[1] >> l_shift) & 0xffu))));
                st.ha2          = half(st.d * float(as_type<char>(uchar((sc[2] >> l_shift) & 0xffu))));
                st.ha3          = half(st.d * float(as_type<char>(uchar((sc[3] >> l_shift) & 0xffu))));
                st.ql0 = ql0;
                st.qh  = qh;
                t1_q6k_store_half4((ql0.x & 0x0f0f0f0fu) | ((qh.x & 0x03030303u) << 4u), ha0, dst);
                t1_q6k_store_half4((ql0.y & 0x0f0f0f0fu) | ((qh.y & 0x03030303u) << 4u), ha0, dst + 4u);
            } else if (sub == 32u) {
                device const ushort* blk = (device const ushort*)QS
                    + (col * ulong(K >> 8) + ulong(k0 >> 8)) * 105ul;
                const uint h = (k0 >> 7) & 1u;
                const uint2 ql1 = t1_q6k_u32x2(blk + h * 32u + 16u + b_k8 * 4u);
                st.ql1 = ql1;
                t1_q6k_store_half4((ql1.x & 0x0f0f0f0fu) | ((st.qh.x & 0x0c0c0c0cu) << 2u), st.ha1, dst);
                t1_q6k_store_half4((ql1.y & 0x0f0f0f0fu) | ((st.qh.y & 0x0c0c0c0cu) << 2u), st.ha1, dst + 4u);
            } else if (sub == 64u) {
                t1_q6k_store_half4(((st.ql0.x >> 4u) & 0x0f0f0f0fu) | (st.qh.x & 0x30303030u), st.ha2, dst);
                t1_q6k_store_half4(((st.ql0.y >> 4u) & 0x0f0f0f0fu) | (st.qh.y & 0x30303030u), st.ha2, dst + 4u);
            } else {
                t1_q6k_store_half4(((st.ql1.x >> 4u) & 0x0f0f0f0fu) | ((st.qh.x >> 2u) & 0x30303030u), st.ha3, dst);
                t1_q6k_store_half4(((st.ql1.y >> 4u) & 0x0f0f0f0fu) | ((st.qh.y >> 2u) & 0x30303030u), st.ha3, dst + 4u);
            }
        } else {
            t1_zero_half8(dst);
        }
    }

    static inline void step(
        device const uint* QS,
        device const uint*,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& st,
        threadgroup half (*bs_nb)[64],
        uint lr8
    ) {
        const uint kb0 = b_sh << 1u;
        threadgroup half* dst0 = &bs_nb[kb0][lr8];
        threadgroup half* dst1 = &bs_nb[kb0 + 1u][lr8];
        if (col_ok && k0 + 32u <= K) {
            const uint sub = k0 & 127u;
            if (sub == 0u) {
                device const ushort* blk = (device const ushort*)QS
                    + (col * ulong(K >> 8) + ulong(k0 >> 8)) * 105ul;
                const uint h = (k0 >> 7) & 1u;
                const uint l_shift = b_sh << 3u;
                if ((k0 & 255u) == 0u) {
                    st.d = float(as_type<half>(blk[104u]));
                }
                const packed_ushort4 sc = *reinterpret_cast<device const packed_ushort4*>(blk + 96u + h * 4u);
                const uint off = b_sh * 8u;
                const uint2 ql0_a = t1_q6k_u32x2(blk + h * 32u + off);
                const uint2 ql0_b = t1_q6k_u32x2(blk + h * 32u + off + 4u);
                const uint2 qh_a  = t1_q6k_u32x2(blk + 64u + h * 16u + off);
                const uint2 qh_b  = t1_q6k_u32x2(blk + 64u + h * 16u + off + 4u);
                const half ha0    = half(st.d * float(as_type<char>(uchar((sc[0] >> l_shift) & 0xffu))));
                st.ha1            = half(st.d * float(as_type<char>(uchar((sc[1] >> l_shift) & 0xffu))));
                st.ha2            = half(st.d * float(as_type<char>(uchar((sc[2] >> l_shift) & 0xffu))));
                st.ha3            = half(st.d * float(as_type<char>(uchar((sc[3] >> l_shift) & 0xffu))));
                st.ql0_a = ql0_a; st.ql0_b = ql0_b;
                st.qh_a  = qh_a;  st.qh_b  = qh_b;
                t1_q6k_store_half4((ql0_a.x & 0x0f0f0f0fu) | ((qh_a.x & 0x03030303u) << 4u), ha0, dst0);
                t1_q6k_store_half4((ql0_a.y & 0x0f0f0f0fu) | ((qh_a.y & 0x03030303u) << 4u), ha0, dst0 + 4u);
                t1_q6k_store_half4((ql0_b.x & 0x0f0f0f0fu) | ((qh_b.x & 0x03030303u) << 4u), ha0, dst1);
                t1_q6k_store_half4((ql0_b.y & 0x0f0f0f0fu) | ((qh_b.y & 0x03030303u) << 4u), ha0, dst1 + 4u);
            } else if (sub == 32u) {
                device const ushort* blk = (device const ushort*)QS
                    + (col * ulong(K >> 8) + ulong(k0 >> 8)) * 105ul;
                const uint h = (k0 >> 7) & 1u;
                const uint off = b_sh * 8u;
                const uint2 ql1_a = t1_q6k_u32x2(blk + h * 32u + 16u + off);
                const uint2 ql1_b = t1_q6k_u32x2(blk + h * 32u + 16u + off + 4u);
                st.ql1_a = ql1_a; st.ql1_b = ql1_b;
                t1_q6k_store_half4((ql1_a.x & 0x0f0f0f0fu) | ((st.qh_a.x & 0x0c0c0c0cu) << 2u), st.ha1, dst0);
                t1_q6k_store_half4((ql1_a.y & 0x0f0f0f0fu) | ((st.qh_a.y & 0x0c0c0c0cu) << 2u), st.ha1, dst0 + 4u);
                t1_q6k_store_half4((ql1_b.x & 0x0f0f0f0fu) | ((st.qh_b.x & 0x0c0c0c0cu) << 2u), st.ha1, dst1);
                t1_q6k_store_half4((ql1_b.y & 0x0f0f0f0fu) | ((st.qh_b.y & 0x0c0c0c0cu) << 2u), st.ha1, dst1 + 4u);
            } else if (sub == 64u) {
                t1_q6k_store_half4(((st.ql0_a.x >> 4u) & 0x0f0f0f0fu) | (st.qh_a.x & 0x30303030u), st.ha2, dst0);
                t1_q6k_store_half4(((st.ql0_a.y >> 4u) & 0x0f0f0f0fu) | (st.qh_a.y & 0x30303030u), st.ha2, dst0 + 4u);
                t1_q6k_store_half4(((st.ql0_b.x >> 4u) & 0x0f0f0f0fu) | (st.qh_b.x & 0x30303030u), st.ha2, dst1);
                t1_q6k_store_half4(((st.ql0_b.y >> 4u) & 0x0f0f0f0fu) | (st.qh_b.y & 0x30303030u), st.ha2, dst1 + 4u);
            } else {
                t1_q6k_store_half4(((st.ql1_a.x >> 4u) & 0x0f0f0f0fu) | ((st.qh_a.x >> 2u) & 0x30303030u), st.ha3, dst0);
                t1_q6k_store_half4(((st.ql1_a.y >> 4u) & 0x0f0f0f0fu) | ((st.qh_a.y >> 2u) & 0x30303030u), st.ha3, dst0 + 4u);
                t1_q6k_store_half4(((st.ql1_b.x >> 4u) & 0x0f0f0f0fu) | ((st.qh_b.x >> 2u) & 0x30303030u), st.ha3, dst1);
                t1_q6k_store_half4(((st.ql1_b.y >> 4u) & 0x0f0f0f0fu) | ((st.qh_b.y >> 2u) & 0x30303030u), st.ha3, dst1 + 4u);
            }
        } else {
            t1_zero_half8(dst0);
            t1_zero_half8(dst1);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ8_0, 32u> {
    struct State {
        packed_ushort4 d4;
    };
    typedef State State8;

    static inline float load_d(
        device const uint* MT,
        ulong col,
        uint k0,
        uint K,
        thread State& st
    ) {
        device const ushort* d_row = (device const ushort*)MT + col * ulong(K >> 5);
        const uint blk = k0 >> 5;
        if ((k0 & ~127u) + 128u <= K) {
            if ((k0 & 127u) == 0u) {
                st.d4 = *reinterpret_cast<device const packed_ushort4*>(d_row + blk);
            }
            return float(as_type<half>(st.d4[blk & 3u]));
        }
        return float(as_type<half>(d_row[blk]));
    }

    static inline void step8(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_k8,
        uint K,
        thread State8& st,
        threadgroup half* dst
    ) {
        const uint k_seg = k0 + (b_k8 << 3u);
        if (col_ok && k_seg < K) {
            const float d = load_d(MT, col, k0, K, st);
            const ulong qbase = col * ulong(K >> 2) + ulong(k_seg >> 2);
            const packed_uint2 q2 = *reinterpret_cast<device const packed_uint2*>(QS + qbase);
            *(threadgroup half4*)(dst)      = half4(float4(as_type<char4>(q2.x)) * d);
            *(threadgroup half4*)(dst + 4u) = half4(float4(as_type<char4>(q2.y)) * d);
        } else {
            t1_zero_half8(dst);
        }
    }

    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& st,
        threadgroup half (*bs_nb)[64],
        uint lr8
    ) {
        const uint kb0 = b_sh << 1u;
        threadgroup half* dst0 = &bs_nb[kb0][lr8];
        threadgroup half* dst1 = &bs_nb[kb0 + 1u][lr8];
        const uint k_seg = k0 + (b_sh << 4u);
        if (col_ok && k_seg < K) {
            const float d = load_d(MT, col, k0, K, st);
            const ulong qbase = col * ulong(K >> 2) + ulong(k_seg >> 2);
            const packed_uint4 q4 = *reinterpret_cast<device const packed_uint4*>(QS + qbase);
            *(threadgroup half4*)(dst0)      = half4(float4(as_type<char4>(q4.x)) * d);
            *(threadgroup half4*)(dst0 + 4u) = half4(float4(as_type<char4>(q4.y)) * d);
            *(threadgroup half4*)(dst1)      = half4(float4(as_type<char4>(q4.z)) * d);
            *(threadgroup half4*)(dst1 + 4u) = half4(float4(as_type<char4>(q4.w)) * d);
        } else {
            t1_zero_half8(dst0);
            t1_zero_half8(dst1);
        }
    }
};

template <typename F, uint BN, uint BK, uint NT, bool USE_8 = ((BN * BK == NT * 8u) && (F::PER <= 8u))>
struct T1DeqDispatch;

// 128-thread 8-elements/thread dispatch for `BM=64, BN=32, BK=32, NSG=4` (`F::PER <= 8`).
template <typename F, uint BN, uint BK, uint NT>
struct T1DeqDispatch<F, BN, BK, NT, true> {
    static_assert(BK == 32u && NT == BN * 4u, "T1DeqDispatch<true>: expected BN*32 == NT*8");
    typedef typename T1DeqTile<F, BK>::State8 State;

    static inline void run(
        device const uint* QS,
        device const uint* MT,
        uint n0,
        uint n_total,
        ulong exp_col_base,
        uint k0,
        uint K,
        uint tid,
        thread State& st,
        threadgroup half Bs[BN >> 3][BK >> 3][64]
    ) {
        const uint b_n = tid >> 2u;
        const uint b_k8 = tid & 3u;
        const uint col_local = n0 + b_n;
        T1DeqTile<F, BK>::step8(
            QS, MT,
            exp_col_base + ulong(col_local),
            col_local < n_total,
            k0, b_k8, K, st,
            &Bs[b_n >> 3u][b_k8][(b_n & 7u) << 3u]
        );
    }
};

// 16-elements/thread 2x8-elem dispatch (`if (tid < 64u)` when `BN=32, BK=32, F::PER==16`; all 128T on `mm32`/`mm16`).
template <typename F, uint BN, uint BK, uint NT>
struct T1DeqDispatch<F, BN, BK, NT, false> {
    static constant constexpr uint SEG_SHIFT = (BK == 128u) ? 3u : ((BK == 64u) ? 2u : 1u);
    static constant constexpr uint ACTIVE_T = BN << SEG_SHIFT;
    static_assert((16u << SEG_SHIFT) == BK && ACTIVE_T <= NT, "T1DeqDispatch<false>: invalid tile");
    typedef typename T1DeqTile<F, BK>::State State;

    static inline void run(
        device const uint* QS,
        device const uint* MT,
        uint n0,
        uint n_total,
        ulong exp_col_base,
        uint k0,
        uint K,
        uint tid,
        thread State& st,
        threadgroup half Bs[BN >> 3][BK >> 3][64]
    ) {
        if (ACTIVE_T == NT || tid < ACTIVE_T) {
            const uint b_n = tid >> SEG_SHIFT;
            const uint b_sh = tid & ((1u << SEG_SHIFT) - 1u);
            const uint col_local = n0 + b_n;
            T1DeqTile<F, BK>::step(
                QS, MT,
                exp_col_base + ulong(col_local),
                col_local < n_total,
                k0, b_sh, K, st,
                Bs[b_n >> 3u],
                (b_n & 7u) << 3u
            );
        }
    }
};

#endif // RX_T1_GGUF_DEQ_TILE_H
