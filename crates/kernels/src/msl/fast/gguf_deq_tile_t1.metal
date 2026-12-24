// Tier T1 cooperative GGUF K-tile dequantizers into flat bank-conflict-free padded SRAM
// `Bs[BN][STRIDE]` (`STRIDE = BK + 8u`, writing contiguous 16-element rows at `&Bs[b_n][0]`).
// Shared prerequisite for `gguf_mm_t1.metal` and `moe_mm_t1.metal` (`Domain::FastGguf`,
// `Domain::FastMoe`).
//
// All T1 GGUF GEMM tiles (`mm64` 256T `64x64x64`, `mm32` 128T `32x64x32`, `mm16` 128T `16x32x64`,
// `moe_mm64` 256T `64x64x64`, `moe_mm32` 128T `32x64x32`) satisfy `BN * BK == NT * 16`
// (`ACTIVE_T == NT`, 100% thread utilization across every format):
//   - `T1DeqTile<F, BK>` (generic): 16 elements per thread via `F::load_sb` / `F::seg_sb` /
//     `F::deq_word_half4` into `bs_row + (b_sh << 4u)`, zeroing all 16 halves on tail.
//   - `T1DeqTile<T1GgufQ4K, 64u>`: 1.0x `144 B/SB` bandwidth over `BK=64` (`mm64`, `mm16*`,
//     `moe_mm64`), single-read lo+hi nibbles + exact-f32 `d*sc`/`dmin*m` FMA with single `half4`
//     narrowing.
//   - `T1DeqTile<T1GgufQ4K, 32u>`: 1.0x `144 B/SB` bandwidth over `BK=32` (`mm32`, `moe_mm32`),
//     zero global loads on `(k0 & 32u) != 0u` + exact-f32 FMA with single `half4` narrowing.
//   - `T1DeqTile<T1GgufQ6K, 64u>`: 1.0x `210 B/SB` bandwidth over `BK=64` (`mm64`, `mm16*`,
//     `moe_mm64`), zero global loads on `(k0 & 127) == 64`.
//   - `T1DeqTile<T1GgufQ6K, 32u>`: 1.0x `210 B/SB` bandwidth over `BK=32` (`mm32`, `moe_mm32`),
//     zero global loads on `(k0 & 127) in {64, 96}`.
//   - `T1DeqTile<T1GgufQ5K, 64u|32u>`: cached 16 B super-block header (`44ul` stride) + SWAR
//     nibble/hi-bit unpack + exact-f32 `d*sc`/`dmin*m` FMA with single `half4` narrowing.
//   - `T1DeqTile<T1GgufQ8_0, 64u|32u>`: native `half4(char4) * ha` (0-ULP exact); `BK=32`
//     caches `d1` via `packed_ushort2` (0 `MT` reads on odd `k0`).
//   - `T1DeqTile<T1GgufQ4_0, 64u|32u>`: SWAR nibble unpack + single `t1_q40_pair`; `BK=32`
//     caches `d1` (0 header loads on odd `k0`); `k_seg < K` odd-32 tail guard.
//   - `T1DeqTile<T1GgufMXFP4, 64u|32u>`: `ushort*` `MT` (`BK=32` caches `e1` via `packed_ushort2`),
//     `T1_MXFP4[16]` LUT `t1_decode_mxfp4_x4`, single-scale `t1_mxfp4_scale_half` (0-ULP `half`
//     parity with two-factor `e < 2u` split, no extra `0.5f`).
//   - `T1DeqTile<T1GgufNVFP4, 64u|32u>`: compact `MT` (`U32 [N, 1 + K/64]`), caches `row_s2`
//     (and `d4` on `BK=32`), `t1_ue4m3_to_f32_half(d) * row_s2` + `t1_decode_mxfp4_x4` (no extra `0.5f`).

#ifndef RX_T1_GGUF_DEQ_TILE_H
#define RX_T1_GGUF_DEQ_TILE_H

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
static inline void t1_q4k_store_half4(uint q, float d1, float m1, threadgroup half* dst) {
    const uint q4 = (q >> SH) & 0x0f0f0f0fu;
    *(threadgroup half4*)(dst) = half4(fma(float4(as_type<uchar4>(q4)), d1, -m1));
}

// Unpack a 16-byte Q4_K / Q5_K super-block header at `hdr` (`d|dmin` + 12-byte packed 6-bit scales/mins).
// Factored out so `T1GgufQ5K` indexes at `44ul` stride without touching `T1GgufQ4K::load_sb` (`36ul`).
static inline T1GgufQ4K::SB t1_q4k_unpack_sb(device const uint* hdr) {
    const packed_uint4 v = *reinterpret_cast<device const packed_uint4*>(hdr);
    const half2 dd = as_type<half2>(v.x);
    const uint s0 = v.y, s1 = v.z, s2 = v.w;
    const uint sc_lo = s0 & 0x3f3f3f3fu;
    const uint mn_lo = s1 & 0x3f3f3f3fu;
    const uint sc_hi = (s2 & 0x0f0f0f0fu) | ((s0 & 0xc0c0c0c0u) >> 2u);
    const uint mn_hi = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 & 0xc0c0c0c0u) >> 2u);
    return T1GgufQ4K::SB{dd, sc_lo, sc_hi, mn_lo, mn_hi};
}

// Expand 4 contiguous element-order nibbles in bits 0..15 of `x` -> 4 bytes (`uchar4` in `0..15`).
// MUST mask `x & 0xffffu` first so upper 16 bits of full 32-bit `qs` words never corrupt n2/n3.
static inline uint t1_unpack_nib4_bytes(uint x) {
    const uint lo = x & 0xffffu;
    const uint t = (lo | (lo << 8u)) & 0x00ff00ffu;
    return (t | (t << 4u)) & 0x0f0f0f0fu;
}

// Expand 4 contiguous Q5_K high bits in bits 0..3 of `h4` -> bit 4 (`0x10`) of each byte (carry-free).
static inline uint t1_unpack_q5k_hi4_bytes(uint h4) {
    return ((h4 & 0xfu) * 0x02040810u) & 0x10101010u;
}

// LUT 0-ULP decode via `T1_MXFP4[16]` = 2 * E2M1 (`[0, 1, 2, 3, 4, 6, 8, 12]`,
// with `T1_MXFP4[8] == +0.0f` holding bit-exact `+0.0h` for nibble `0x8` with zero compare+select).
// CRITICAL: DO NOT multiply by 0.5f! MXFP4 already folds 0.5 into 2^(e-128), and NVFP4 folds it in t1_ue4m3_to_f32_half.
static inline float4 t1_decode_mxfp4_x4(uint x) {
    return float4(
        T1_MXFP4[x & 0xfu],
        T1_MXFP4[(x >> 4u) & 0xfu],
        T1_MXFP4[(x >> 8u) & 0xfu],
        T1_MXFP4[(x >> 12u) & 0xfu]
    );
}

static inline void t1_q5k_store_half4(uint nib4, uint hi4, float d1, float m1, threadgroup half* dst) {
    const uint q = t1_unpack_nib4_bytes(nib4) | t1_unpack_q5k_hi4_bytes(hi4);
    *(threadgroup half4*)(dst) = half4(fma(float4(as_type<uchar4>(q)), float4(d1), float4(-m1)));
}

static inline void t1_q80_store_half16(uint4 q, half ha, threadgroup half* dst) {
    *(threadgroup half4*)(dst)       = half4(as_type<char4>(q.x)) * ha;
    *(threadgroup half4*)(dst + 4u)  = half4(as_type<char4>(q.y)) * ha;
    *(threadgroup half4*)(dst + 8u)  = half4(as_type<char4>(q.z)) * ha;
    *(threadgroup half4*)(dst + 12u) = half4(as_type<char4>(q.w)) * ha;
}

static inline void t1_q40_store_half8(uint w, half ha, threadgroup half* dst) {
    *(threadgroup half4*)(dst)      = (half4(as_type<uchar4>(t1_unpack_nib4_bytes(w))) - 8.0h) * ha;
    *(threadgroup half4*)(dst + 4u) = (half4(as_type<uchar4>(t1_unpack_nib4_bytes(w >> 16u))) - 8.0h) * ha;
}

// Single-scale factor for `half` staging: for `e < 2`, `|T1_MXFP4[nib]| * 2^(e - 128) <= 12 * 2^-127`,
// which underflows identically to `±0.0h` (`0x0000` for `kv >= 0`, `0x8000` for `kv < 0`), matching
// `half((T1_MXFP4[nib] * b) * a)` bit-for-bit across all 256 x 16 = 4,096 `(e, nib)` pairs.
static inline float t1_mxfp4_scale_half(uint e) {
    return (e < 2u) ? 0.0f : as_type<float>((e - 1u) << 23u);
}

static inline void t1_mxfp4_store_half8(uint w, float a, threadgroup half* dst) {
    *(threadgroup half4*)(dst)      = half4(t1_decode_mxfp4_x4(w) * a);
    *(threadgroup half4*)(dst + 4u) = half4(t1_decode_mxfp4_x4(w >> 16u) * a);
}

template <typename F, uint BK>
struct T1DeqTile {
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
        const uint dst = b_sh << 4u;
        const uint k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            if ((k0 & 255u) == 0u) {
                sb = F::load_sb(MT, col, k_seg, K);
            }
            const typename F::Meta seg_m = F::seg_sb(MT, col, k_seg, K, sb);
            const ulong wi = T1QL<F>::at(col, k_seg, K);
            constexpr uint W_PER_SEG = 16u / F::PER;
            uint ws[W_PER_SEG];
            t1_load_seg_words_shared<F, W_PER_SEG>(QS, wi, ws);
            _Pragma("unroll") for (uint jj = 0; jj < W_PER_SEG; ++jj) {
                const typename F::Meta mw = F::word(seg_m, jj);
                F::deq_word_half4(ws[jj], mw, bs_row + dst + jj * F::PER);
            }
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ4K, 64u> {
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
            t1_q4k_store_half4<0u>(q.x, d1_lo, m1_lo, bs_row + dst0);
            t1_q4k_store_half4<0u>(q.y, d1_lo, m1_lo, bs_row + dst0 + 4u);
            t1_q4k_store_half4<4u>(q.x, d1_hi, m1_hi, bs_row + 32u + dst0);
            t1_q4k_store_half4<4u>(q.y, d1_hi, m1_hi, bs_row + 32u + dst0 + 4u);
        } else {
            t1_zero_half16(bs_row + (b_sh << 4u));
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ4K, 32u> {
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
                t1_q4k_store_half4<0u>(st.q.x, d1, m1, dst);
                t1_q4k_store_half4<0u>(st.q.y, d1, m1, dst + 4u);
                t1_q4k_store_half4<0u>(st.q.z, d1, m1, dst + 8u);
                t1_q4k_store_half4<0u>(st.q.w, d1, m1, dst + 12u);
            } else {
                t1_q4k_store_half4<4u>(st.q.x, d1, m1, dst);
                t1_q4k_store_half4<4u>(st.q.y, d1, m1, dst + 4u);
                t1_q4k_store_half4<4u>(st.q.z, d1, m1, dst + 8u);
                t1_q4k_store_half4<4u>(st.q.w, d1, m1, dst + 12u);
            }
        } else {
            t1_zero_half16(dst);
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
struct T1DeqTile<T1GgufQ6K, 32u> {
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

template <uint BK>
struct T1DeqTile<T1GgufQ5K, BK> {
    typedef T1GgufQ4K::SB State;
    static inline void step(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& sb, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            const ulong sb_base = (col * ulong(K >> 8) + ulong(k0 >> 8)) * 44ul;
            if ((k0 & 255u) == 0u) sb = t1_q4k_unpack_sb(MT + sb_base);
            const uint j = (k_seg & 255u) >> 5u;
            float d1, m1;
            t1_q4k_subblock_dm(sb, j, d1, m1);
            const uint qh16 = (MT[sb_base + 4ul + j] >> (k_seg & 16u)) & 0xffffu;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + sb_base + 12ul + ulong((k_seg & 255u) >> 3u));
            t1_q5k_store_half4(pv.x,        qh16,        d1, m1, bs_row + dst);
            t1_q5k_store_half4(pv.x >> 16u, qh16 >> 4u,  d1, m1, bs_row + dst + 4u);
            t1_q5k_store_half4(pv.y,        qh16 >> 8u,  d1, m1, bs_row + dst + 8u);
            t1_q5k_store_half4(pv.y >> 16u, qh16 >> 12u, d1, m1, bs_row + dst + 12u);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ8_0, 64u> {
    struct State {};
    static inline void step(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State&, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            const half ha = as_type<half>(((device const ushort*)MT)[col * ulong(K >> 5) + ulong(k_seg >> 5)]);
            const packed_uint4 pv = *reinterpret_cast<device const packed_uint4*>(
                QS + col * ulong(K >> 2) + ulong(k_seg >> 2));
            t1_q80_store_half16(uint4(pv.x, pv.y, pv.z, pv.w), ha, bs_row + dst);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ8_0, 32u> {
    struct State { half d1; };
    static inline void step(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            half ha;
            if ((k0 & 32u) == 0u) {
                device const ushort* mp = (device const ushort*)MT + col * ulong(K >> 5) + ulong(k0 >> 5);
                if (k0 + 64u <= K) {
                    const packed_ushort2 dd = *reinterpret_cast<device const packed_ushort2*>(mp);
                    ha = as_type<half>(dd.x); st.d1 = as_type<half>(dd.y);
                } else {
                    ha = as_type<half>(mp[0]);
                }
            } else {
                ha = st.d1;
            }
            const packed_uint4 pv = *reinterpret_cast<device const packed_uint4*>(
                QS + col * ulong(K >> 2) + ulong(k_seg >> 2));
            t1_q80_store_half16(uint4(pv.x, pv.y, pv.z, pv.w), ha, bs_row + dst);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ4_0, 64u> {
    struct State {};
    static inline void step(
        device const uint* QS, device const uint*, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State&, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            const ulong pair = t1_q40_pair(col, k0, K);
            const uint blk_hi = b_sh >> 1u;
            const half2 dd = as_type<half2>(QS[pair]);
            const half ha = blk_hi ? dd.y : dd.x;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + pair + 1ul + ulong(blk_hi << 2u) + ulong((b_sh & 1u) << 1u));
            t1_q40_store_half8(pv.x, ha, bs_row + dst);
            t1_q40_store_half8(pv.y, ha, bs_row + dst + 8u);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufQ4_0, 32u> {
    struct State { half d1; };
    static inline void step(
        device const uint* QS, device const uint*, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            const ulong pair = t1_q40_pair(col, k0, K);
            half ha;
            ulong q_off;
            if ((k0 & 32u) == 0u) {
                const half2 dd = as_type<half2>(QS[pair]);
                ha = dd.x; st.d1 = dd.y;
                q_off = pair + 1ul + ulong(b_sh << 1u);
            } else {
                ha = st.d1;
                q_off = pair + 5ul + ulong(b_sh << 1u);
            }
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(QS + q_off);
            t1_q40_store_half8(pv.x, ha, bs_row + dst);
            t1_q40_store_half8(pv.y, ha, bs_row + dst + 8u);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufMXFP4, 64u> {
    struct State {};
    static inline void step(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State&, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            const uint e = uint(((device const ushort*)MT)[col * ulong(K >> 5) + ulong(k_seg >> 5)]) & 0xffu;
            const float a = t1_mxfp4_scale_half(e);
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + col * ulong(K >> 3) + ulong(k_seg >> 3));
            t1_mxfp4_store_half8(pv.x, a, bs_row + dst);
            t1_mxfp4_store_half8(pv.y, a, bs_row + dst + 8u);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufMXFP4, 32u> {
    struct State { uchar e1; };
    static inline void step(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            uint e;
            if ((k0 & 32u) == 0u) {
                device const ushort* mp = (device const ushort*)MT + col * ulong(K >> 5) + ulong(k0 >> 5);
                if (k0 + 64u <= K) {
                    const packed_ushort2 ee = *reinterpret_cast<device const packed_ushort2*>(mp);
                    e = uint(ee.x) & 0xffu; st.e1 = uchar(ee.y & 0xffu);
                } else {
                    e = uint(mp[0]) & 0xffu;
                }
            } else {
                e = uint(st.e1);
            }
            const float a = t1_mxfp4_scale_half(e);
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + col * ulong(K >> 3) + ulong(k_seg >> 3));
            t1_mxfp4_store_half8(pv.x, a, bs_row + dst);
            t1_mxfp4_store_half8(pv.y, a, bs_row + dst + 8u);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqTile<T1GgufNVFP4, 64u> {
    struct State { float row_s2; };
    static inline void step(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            const ulong row_base = col * (1ul + ulong(K >> 6u));
            if ((k0 & 255u) == 0u) st.row_s2 = as_type<float>(MT[row_base]);
            const uint d_byte = (MT[row_base + 1ul + ulong(k0 >> 6u)] >> (b_sh << 3u)) & 0xffu;
            const float s = t1_ue4m3_to_f32_half(d_byte) * st.row_s2;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + col * ulong(K >> 3u) + ulong(k_seg >> 3u));
            t1_mxfp4_store_half8(pv.x, s, bs_row + dst);
            t1_mxfp4_store_half8(pv.y, s, bs_row + dst + 8u);
        } else { t1_zero_half16(bs_row + dst); }
    }
};

template <>
struct T1DeqTile<T1GgufNVFP4, 32u> {
    struct State { float row_s2; uint d4; };
    static inline void step(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u, k_seg = k0 + dst;
        if (col_ok && k_seg < K) {
            const ulong row_base = col * (1ul + ulong(K >> 6u));
            if ((k0 & 255u) == 0u) st.row_s2 = as_type<float>(MT[row_base]);
            if ((k0 & 63u) == 0u) st.d4 = MT[row_base + 1ul + ulong(k0 >> 6u)];
            const uint d_byte = (st.d4 >> (((k_seg >> 4u) & 3u) << 3u)) & 0xffu;
            const float s = t1_ue4m3_to_f32_half(d_byte) * st.row_s2;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + col * ulong(K >> 3u) + ulong(k_seg >> 3u));
            t1_mxfp4_store_half8(pv.x, s, bs_row + dst);
            t1_mxfp4_store_half8(pv.y, s, bs_row + dst + 8u);
        } else { t1_zero_half16(bs_row + dst); }
    }
};

// Cooperative 16-elements/thread dispatch into flat bank-conflict-free `Bs[BN][STRIDE]`
// (`mm64` 256T `64x64`, `mm32` 128T `64x32`, `mm16` 128T `32x64`: `BN * BK == NT * 16`,
// 100% active threads on every GGUF format).
template <typename F, uint BN, uint BK, uint NT, uint STRIDE>
struct T1DeqDispatch {
    static constant constexpr uint SEG_SHIFT = (BK == 128u) ? 3u : ((BK == 64u) ? 2u : 1u);
    static constant constexpr uint ACTIVE_T = BN << SEG_SHIFT;
    static_assert((16u << SEG_SHIFT) == BK && ACTIVE_T == NT, "T1DeqDispatch: expected BN*BK == NT*16");
    static_assert(STRIDE >= BK, "T1DeqDispatch: STRIDE < BK");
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
        threadgroup half Bs[BN][STRIDE]
    ) {
        const uint b_n = tid >> SEG_SHIFT;
        const uint b_sh = tid & ((1u << SEG_SHIFT) - 1u);
        const uint col_local = n0 + b_n;
        T1DeqTile<F, BK>::step(
            QS, MT,
            exp_col_base + ulong(col_local),
            col_local < n_total,
            k0, b_sh, K, st,
            &Bs[b_n][0]
        );
    }
};

#endif // RX_T1_GGUF_DEQ_TILE_H
