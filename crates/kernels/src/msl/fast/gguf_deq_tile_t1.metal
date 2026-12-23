// Tier T1 cooperative GGUF K-tile dequantizers into flat bank-conflict-free padded SRAM
// `Bs[BN][STRIDE]` (`STRIDE = BK + 8u`, writing contiguous 16-element rows at `&Bs[b_n][0]`).
// Shared prerequisite for `gguf_mm_t1.metal` and `moe_mm_t1.metal` (`Domain::FastGguf`,
// `Domain::FastMoe`).
//
// T1 GGUF GEMM tiles (`mm64` 256T `64x64x32`, `mm32` 128T `32x64x32`, `mm16` 128T `16x32x64`,
// `moe_mm64` 256T `64x64x64`, `moe_mm32` 128T `32x64x32`) dispatch 8 elements/thread (`EPT=8`,
// 256 active threads on `mm64` for all `F::PER <= 8` formats) or 16 elements/thread (`EPT=16`):
//   - `T1DeqTile<F, BK, EPT>` (generic): `EPT` elements/thread via `F::load_sb` / `F::seg_sb` /
//     `F::deq_word_half4`, zeroing `EPT` halves on tail.
//   - `T1DeqTile<T1GgufQ4K, 64u, 16u>`: 1.0x `144 B/SB` bandwidth over `BK=64` (`mm16*`, `moe_mm64`),
//     single-read lo+hi nibbles + exact-f32 `d*sc`/`dmin*m` FMA with single `half4` rounding.
//   - `T1DeqTile<T1GgufQ4K, 32u, 16u|8u>`: 1.0x `144 B/SB` bandwidth over `BK=32` (`mm64`, `mm32`,
//     `moe_mm32`), zero global loads on `(k0 & 32u) != 0u` + exact-f32 FMA with single `half4` rounding.
//   - `T1DeqTile<T1GgufQ6K, 64u, 16u>`: 1.0x `210 B/SB` bandwidth over `BK=64` (`mm16*`, `moe_mm64`),
//     zero global loads on `(k0 & 127) == 64`.
//   - `T1DeqTile<T1GgufQ6K, 32u, 16u|8u>`: 1.0x `210 B/SB` bandwidth over `BK=32` (`mm64`, `mm32`,
//     `moe_mm32`), zero global loads on `(k0 & 127) in {64, 96}`.

#ifndef RX_T1_GGUF_DEQ_TILE_H
#define RX_T1_GGUF_DEQ_TILE_H

static inline void t1_zero_half8(threadgroup half* dst) {
    *(threadgroup half4*)(dst)      = half4(0.0h);
    *(threadgroup half4*)(dst + 4u) = half4(0.0h);
}

static inline void t1_zero_half16(threadgroup half* dst) {
    _Pragma("unroll") for (uint i = 0u; i < 16u; i += 4u) {
        *(threadgroup half4*)(dst + i) = half4(0.0h);
    }
}

static inline void t1_q6k_store_half4(uint q4, half ha, threadgroup half* dst) {
    *(threadgroup half4*)(dst) = (half4(as_type<uchar4>(q4)) - 32.0h) * ha;
}

// Q4_K `d1 = d * sc` and `m1 = dmin * m` are exact 17-bit f32 products (11-bit f16 * 6-bit int):
// narrowing them to 11-bit half before FMA causes (1) FP16 overflow/NaN when |d1| or |m1| > 65504,
// (2) FP16 subnormal clipping when 0 < |d1|,|m1| < 2^-14, and (3) correlated sub-block bias exceeding
// the T1-vs-T2 tolerance (`abs_tol=1e-2` in `tests/fast_t1_gguf.rs`). Evaluate FMA in `float4` and
// narrow once to `half4` — branch-free, zero overflow/subnormal clipping, and 0-ULP weight parity
// with `T1GgufQ4K::deq_word_half4`.
static inline void t1_q4k_subblock_dm(T1GgufQ4K::SB sb, uint j, thread float& d1, thread float& m1) {
    const uint shift = (j & 3u) << 3u;
    const uint sc = (((j < 4u) ? sb.sc_lo : sb.sc_hi) >> shift) & 0xffu;
    const uint mn = (((j < 4u) ? sb.mn_lo : sb.mn_hi) >> shift) & 0xffu;
    d1 = float(sb.dd.x) * float(sc);
    m1 = float(sb.dd.y) * float(mn);
}

template <uint SH>
static inline void t1_q4k_store_half8(uint2 q, float d1, float m1, threadgroup half* dst) {
    const uint q0 = (q.x >> SH) & 0x0f0f0f0fu;
    const uint q1 = (q.y >> SH) & 0x0f0f0f0fu;
    *(threadgroup half4*)(dst)      = half4(fma(float4(as_type<uchar4>(q0)), d1, -m1));
    *(threadgroup half4*)(dst + 4u) = half4(fma(float4(as_type<uchar4>(q1)), d1, -m1));
}

template <uint SH>
static inline void t1_q4k_store_half16(uint4 q, float d1, float m1, threadgroup half* dst) {
    const uint q0 = (q.x >> SH) & 0x0f0f0f0fu;
    const uint q1 = (q.y >> SH) & 0x0f0f0f0fu;
    const uint q2 = (q.z >> SH) & 0x0f0f0f0fu;
    const uint q3 = (q.w >> SH) & 0x0f0f0f0fu;
    *(threadgroup half4*)(dst)       = half4(fma(float4(as_type<uchar4>(q0)), d1, -m1));
    *(threadgroup half4*)(dst +  4u) = half4(fma(float4(as_type<uchar4>(q1)), d1, -m1));
    *(threadgroup half4*)(dst +  8u) = half4(fma(float4(as_type<uchar4>(q2)), d1, -m1));
    *(threadgroup half4*)(dst + 12u) = half4(fma(float4(as_type<uchar4>(q3)), d1, -m1));
}

template <typename F, uint BK, uint EPT = 16u>
struct T1DeqTile {
    static_assert((EPT == 8u || EPT == 16u) && (EPT % F::PER == 0u), "T1DeqTile: invalid EPT/PER");
    typedef typename F::SB State;

    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& sb,
        threadgroup half* bs_row
    ) {
        constexpr uint EPT_SHIFT = (EPT == 8u) ? 3u : 4u;
        const uint dst = b_sh << EPT_SHIFT;
        const uint k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col, k_seg, K);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col, k_seg, K, sb);
            const ulong wi = T1QL<F>::at(col, k_seg, K);
            constexpr uint W_PER_SEG = EPT / F::PER;
            uint ws[W_PER_SEG];
            t1_load_seg_words_shared<F, W_PER_SEG>(QS, wi, ws);
            _Pragma("unroll") for (uint jj = 0; jj < W_PER_SEG; ++jj) {
                const typename F::Meta mw = F::word(seg_m, jj);
                F::deq_word_half4(ws[jj], mw, bs_row + dst + jj * F::PER);
            }
        } else if (EPT == 8u) {
            t1_zero_half8(bs_row + dst);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ4K, 64u, 16u> {
    typedef T1GgufQ4K::SB State;

    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& sb,
        threadgroup half* bs_row
    ) {
        if (col_ok && k0 + 64u <= K) {
            if ((k0 & 255u) == 0u) {
                sb = T1GgufQ4K::load_sb(MT, col, k0, K);
            }
            const uint c = (k0 & 255u) >> 6u;
            const ulong sb_base = (col * ulong(K >> 8) + ulong(k0 >> 8)) * 36ul;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + sb_base + 4ul + ulong((c << 3u) + (b_sh << 1u)));
            const uint2 q = uint2(pv.x, pv.y);
            const uint dst0 = b_sh << 3u;
            float d1_lo, m1_lo, d1_hi, m1_hi;
            t1_q4k_subblock_dm(sb, c << 1u, d1_lo, m1_lo);
            t1_q4k_subblock_dm(sb, (c << 1u) | 1u, d1_hi, m1_hi);
            t1_q4k_store_half8<0u>(q, d1_lo, m1_lo, bs_row + dst0);
            t1_q4k_store_half8<4u>(q, d1_hi, m1_hi, bs_row + 32u + dst0);
        } else {
            t1_zero_half16(bs_row + (b_sh << 4u));
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ4K, 32u, 16u> {
    struct State {
        T1GgufQ4K::SB sb;
        uint4 q;
    };

    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& st,
        threadgroup half* bs_row
    ) {
        threadgroup half* dst = bs_row + (b_sh << 4u);
        if (col_ok && k0 + 32u <= K) {
            if ((k0 & 255u) == 0u) {
                st.sb = T1GgufQ4K::load_sb(MT, col, k0, K);
            }
            const uint j = (k0 & 255u) >> 5u;
            float d1, m1;
            t1_q4k_subblock_dm(st.sb, j, d1, m1);
            if ((k0 & 32u) == 0u) {
                const uint c = j >> 1u;
                const ulong sb_base = (col * ulong(K >> 8) + ulong(k0 >> 8)) * 36ul;
                const packed_uint4 pv = *reinterpret_cast<device const packed_uint4*>(
                    QS + sb_base + 4ul + ulong((c << 3u) + (b_sh << 2u)));
                st.q = uint4(pv.x, pv.y, pv.z, pv.w);
                t1_q4k_store_half16<0u>(st.q, d1, m1, dst);
            } else {
                t1_q4k_store_half16<4u>(st.q, d1, m1, dst);
            }
        } else {
            t1_zero_half16(dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ4K, 32u, 8u> {
    struct State {
        T1GgufQ4K::SB sb;
        uint2 q;
    };

    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong col,
        bool col_ok,
        uint k0,
        uint b_sh,
        uint K,
        thread State& st,
        threadgroup half* bs_row
    ) {
        threadgroup half* dst = bs_row + (b_sh << 3u);
        if (col_ok && k0 + 32u <= K) {
            if ((k0 & 255u) == 0u) {
                st.sb = T1GgufQ4K::load_sb(MT, col, k0, K);
            }
            const uint j = (k0 & 255u) >> 5u;
            float d1, m1;
            t1_q4k_subblock_dm(st.sb, j, d1, m1);
            if ((k0 & 32u) == 0u) {
                const uint c = j >> 1u;
                const ulong sb_base = (col * ulong(K >> 8) + ulong(k0 >> 8)) * 36ul;
                const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                    QS + sb_base + 4ul + ulong((c << 3u) + (b_sh << 1u)));
                st.q = uint2(pv.x, pv.y);
                t1_q4k_store_half8<0u>(st.q, d1, m1, dst);
            } else {
                t1_q4k_store_half8<4u>(st.q, d1, m1, dst);
            }
        } else {
            t1_zero_half8(dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ6K, 64u, 16u> {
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
        threadgroup half* bs_row
    ) {
        if (col_ok && k0 + 64u <= K) {
            const uint dst0 = b_sh << 3u;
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

                t1_q6k_store_half4((ql0.x & 0x0f0f0f0fu) | ((qh.x & 0x03030303u) << 4u), ha0, bs_row + dst0);
                t1_q6k_store_half4((ql0.y & 0x0f0f0f0fu) | ((qh.y & 0x03030303u) << 4u), ha0, bs_row + dst0 + 4u);
                t1_q6k_store_half4((ql1.x & 0x0f0f0f0fu) | ((qh.x & 0x0c0c0c0cu) << 2u), ha1, bs_row + 32u + dst0);
                t1_q6k_store_half4((ql1.y & 0x0f0f0f0fu) | ((qh.y & 0x0c0c0c0cu) << 2u), ha1, bs_row + 32u + dst0 + 4u);
            } else {
                t1_q6k_store_half4(((st.ql0.x >> 4u) & 0x0f0f0f0fu) | (st.qh.x & 0x30303030u), st.ha2, bs_row + dst0);
                t1_q6k_store_half4(((st.ql0.y >> 4u) & 0x0f0f0f0fu) | (st.qh.y & 0x30303030u), st.ha2, bs_row + dst0 + 4u);
                t1_q6k_store_half4(((st.ql1.x >> 4u) & 0x0f0f0f0fu) | ((st.qh.x >> 2u) & 0x30303030u), st.ha3, bs_row + 32u + dst0);
                t1_q6k_store_half4(((st.ql1.y >> 4u) & 0x0f0f0f0fu) | ((st.qh.y >> 2u) & 0x30303030u), st.ha3, bs_row + 32u + dst0 + 4u);
            }
        } else {
            t1_zero_half16(bs_row + (b_sh << 4u));
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ6K, 32u, 16u> {
    struct State {
        float d;
        half ha1, ha2, ha3;
        uint2 ql0_a, ql0_b, ql1_a, ql1_b, qh_a, qh_b;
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
        threadgroup half* bs_row
    ) {
        threadgroup half* dst = bs_row + (b_sh << 4u);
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
                t1_q6k_store_half4((ql0_a.x & 0x0f0f0f0fu) | ((qh_a.x & 0x03030303u) << 4u), ha0, dst);
                t1_q6k_store_half4((ql0_a.y & 0x0f0f0f0fu) | ((qh_a.y & 0x03030303u) << 4u), ha0, dst + 4u);
                t1_q6k_store_half4((ql0_b.x & 0x0f0f0f0fu) | ((qh_b.x & 0x03030303u) << 4u), ha0, dst + 8u);
                t1_q6k_store_half4((ql0_b.y & 0x0f0f0f0fu) | ((qh_b.y & 0x03030303u) << 4u), ha0, dst + 12u);
            } else if (sub == 32u) {
                device const ushort* blk = (device const ushort*)QS
                    + (col * ulong(K >> 8) + ulong(k0 >> 8)) * 105ul;
                const uint h = (k0 >> 7) & 1u;
                const uint off = b_sh * 8u;
                const uint2 ql1_a = t1_q6k_u32x2(blk + h * 32u + 16u + off);
                const uint2 ql1_b = t1_q6k_u32x2(blk + h * 32u + 16u + off + 4u);
                st.ql1_a = ql1_a; st.ql1_b = ql1_b;
                t1_q6k_store_half4((ql1_a.x & 0x0f0f0f0fu) | ((st.qh_a.x & 0x0c0c0c0cu) << 2u), st.ha1, dst);
                t1_q6k_store_half4((ql1_a.y & 0x0f0f0f0fu) | ((st.qh_a.y & 0x0c0c0c0cu) << 2u), st.ha1, dst + 4u);
                t1_q6k_store_half4((ql1_b.x & 0x0f0f0f0fu) | ((st.qh_b.x & 0x0c0c0c0cu) << 2u), st.ha1, dst + 8u);
                t1_q6k_store_half4((ql1_b.y & 0x0f0f0f0fu) | ((st.qh_b.y & 0x0c0c0c0cu) << 2u), st.ha1, dst + 12u);
            } else if (sub == 64u) {
                t1_q6k_store_half4(((st.ql0_a.x >> 4u) & 0x0f0f0f0fu) | (st.qh_a.x & 0x30303030u), st.ha2, dst);
                t1_q6k_store_half4(((st.ql0_a.y >> 4u) & 0x0f0f0f0fu) | (st.qh_a.y & 0x30303030u), st.ha2, dst + 4u);
                t1_q6k_store_half4(((st.ql0_b.x >> 4u) & 0x0f0f0f0fu) | (st.qh_b.x & 0x30303030u), st.ha2, dst + 8u);
                t1_q6k_store_half4(((st.ql0_b.y >> 4u) & 0x0f0f0f0fu) | (st.qh_b.y & 0x30303030u), st.ha2, dst + 12u);
            } else {
                t1_q6k_store_half4(((st.ql1_a.x >> 4u) & 0x0f0f0f0fu) | ((st.qh_a.x >> 2u) & 0x30303030u), st.ha3, dst);
                t1_q6k_store_half4(((st.ql1_a.y >> 4u) & 0x0f0f0f0fu) | ((st.qh_a.y >> 2u) & 0x30303030u), st.ha3, dst + 4u);
                t1_q6k_store_half4(((st.ql1_b.x >> 4u) & 0x0f0f0f0fu) | ((st.qh_b.x >> 2u) & 0x30303030u), st.ha3, dst + 8u);
                t1_q6k_store_half4(((st.ql1_b.y >> 4u) & 0x0f0f0f0fu) | ((st.qh_b.y >> 2u) & 0x30303030u), st.ha3, dst + 12u);
            }
        } else {
            t1_zero_half16(dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ6K, 32u, 8u> {
    struct State {
        float d;
        half ha1, ha2, ha3;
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
        threadgroup half* bs_row
    ) {
        threadgroup half* dst = bs_row + (b_sh << 3u);
        if (col_ok && k0 + 32u <= K) {
            const uint sub = k0 & 127u;
            if (sub == 0u) {
                device const ushort* blk = (device const ushort*)QS
                    + (col * ulong(K >> 8) + ulong(k0 >> 8)) * 105ul;
                const uint h = (k0 >> 7) & 1u;
                const uint l_shift = (b_sh >> 1u) << 3u;
                if ((k0 & 255u) == 0u) {
                    st.d = float(as_type<half>(blk[104u]));
                }
                const packed_ushort4 sc = *reinterpret_cast<device const packed_ushort4*>(blk + 96u + h * 4u);
                const uint off = b_sh * 4u;
                const uint2 ql0 = t1_q6k_u32x2(blk + h * 32u + off);
                const uint2 qh  = t1_q6k_u32x2(blk + 64u + h * 16u + off);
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
                const uint2 ql1 = t1_q6k_u32x2(blk + h * 32u + 16u + b_sh * 4u);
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
};

// Cooperative dequant dispatch into flat bank-conflict-free `Bs[BN][STRIDE]`:
// uses 8 elements/thread (`ACTIVE_T = 256 == NT`) on `mm64` (`64x32`, 256T) for all `F::PER <= 8`
// formats (`Q4_K`, `Q4_0`, `Q6_K`, `Q8_0`, `Q5_*`, `Q4_1`, `IQ4_*`, `MXFP4`, `NVFP4`), and 16
// elements/thread everywhere else (`mm32`, `mm16*`, `moe_mm*`, and `PER == 16` formats on `mm64`).
template <typename F, uint BN, uint BK, uint NT, uint STRIDE>
struct T1DeqDispatch {
    static constant constexpr uint EPT = ((BN * BK == NT * 8u) && (F::PER <= 8u)) ? 8u : 16u;
    static constant constexpr uint EPT_SHIFT = (EPT == 8u) ? 3u : 4u;
    static constant constexpr uint BK_LOG2 = (BK == 128u) ? 7u : ((BK == 64u) ? 6u : 5u);
    static constant constexpr uint SEG_SHIFT = BK_LOG2 - EPT_SHIFT;
    static constant constexpr uint ACTIVE_T = BN << SEG_SHIFT;
    static_assert((EPT << SEG_SHIFT) == BK && ACTIVE_T <= NT, "T1DeqDispatch: invalid tile thread mapping");
    static_assert(STRIDE >= BK, "T1DeqDispatch: STRIDE < BK");
    typedef typename T1DeqTile<F, BK, EPT>::State State;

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
        threadgroup half Bs[BN][STRIDE]
    ) {
        if (ACTIVE_T < NT && tid >= ACTIVE_T) return;
        const uint b_n = tid >> SEG_SHIFT;
        const uint b_sh = tid & ((1u << SEG_SHIFT) - 1u);
        const uint col_local = n0 + b_n;
        T1DeqTile<F, BK, EPT>::step(
            QS, MT,
            exp_col_base + ulong(col_local),
            col_local < n_total,
            k0, b_sh, K, st,
            &Bs[b_n][0]
        );
    }
};

#endif // RX_T1_GGUF_DEQ_TILE_H
