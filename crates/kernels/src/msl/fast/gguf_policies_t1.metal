// Tier T1 GGUF format dequantization policies for hardware simdgroup_matrix GEMM and MoE.
// Shared prerequisite for `gguf_mm_t1.metal` and `moe_mm_t1.metal` under `msl/fast/`.
// Matches the exact aligned QS/META plane layouts of `reference::gguf::repack` (16-element
// sub-segments per `seg(...)` call).

#ifndef RX_T1_GGUF_POLICIES_H
#define RX_T1_GGUF_POLICIES_H

static inline float t1_gg_half(uint w) {
    return float(as_type<half>(ushort(w & 0xffffu)));
}

constant half T1_IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

constant float T1_IQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

struct T1GgufQ6K;
struct T1GgufQ8_0;

static inline uint t1_q6k_u32(device const ushort* p) {
    return as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(p)));
}

static inline uint2 t1_q6k_u32x2(device const ushort* p) {
    return as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(p)));
}

static inline uint t1_q6k_pack4_hi(uint q, uint sh) {
    return ((q >> sh) & 3u)
         | (((q >> (8u + sh)) & 3u) << 2)
         | (((q >> (16u + sh)) & 3u) << 4)
         | (((q >> (24u + sh)) & 3u) << 6);
}

// Default 4-byte-word reader for QS; shared 2-byte-aligned reader for verbatim Q4_0, Q6_K and Q8_0.
template <typename F>
struct T1QRead {
    static inline uint word(device const uint* QS, ulong qbase, uint j) {
        return QS[qbase + j];
    }
    template <uint W_PER_SEG>
    static inline void seg_words(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
        if (W_PER_SEG == 4u) {
            const packed_uint4 v = *reinterpret_cast<device const packed_uint4*>(QS + qbase);
            out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
        } else if (W_PER_SEG == 2u) {
            const packed_uint2 v = *reinterpret_cast<device const packed_uint2*>(QS + qbase);
            out[0] = v.x; out[1] = v.y;
        } else {
            out[0] = QS[qbase];
        }
    }
};

struct T1QReadU16 {
    static inline uint word(device const uint* QS, ulong qbase, uint j) {
        return t1_q6k_u32((device const ushort*)QS + qbase + ulong(j) * 2ul);
    }
    template <uint W_PER_SEG>
    static inline void seg_words(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
        device const ushort* p = (device const ushort*)QS + qbase;
        if (W_PER_SEG == 4u) {
            const uint2 a = t1_q6k_u32x2(p);
            const uint2 b = t1_q6k_u32x2(p + 4u);
            out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
        } else if (W_PER_SEG == 2u) {
            const uint2 a = t1_q6k_u32x2(p);
            out[0] = a.x; out[1] = a.y;
        } else {
            out[0] = t1_q6k_u32(p);
        }
    }
};
#define T1_QREAD_U16(F)                                                                            \
    template <> struct T1QRead<F> {                                                                \
        static inline uint word(device const uint* QS, ulong qbase, uint j) {                      \
            return T1QReadU16::word(QS, qbase, j);                                                 \
        }                                                                                          \
        template <uint W_PER_SEG>                                                                  \
        static inline void seg_words(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) { \
            T1QReadU16::seg_words<W_PER_SEG>(QS, qbase, out);                                      \
        }                                                                                          \
    };
T1_QREAD_U16(T1GgufQ6K)
T1_QREAD_U16(T1GgufQ8_0)

template <typename F, uint W_PER_SEG>
static inline void t1_load_seg_words_shared(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
    T1QRead<F>::template seg_words<W_PER_SEG>(QS, qbase, out);
}

struct T1GgufAB {
    float a, b;
};

// Q4_K: (d * sc, dmin * m, sh); sh = 0 for the low nibbles of the file's quant bytes, 4 for the high ones
struct T1GgufABS {
    float a, b;
    uint sh;
};

struct T1GgufAH {
    float a;
    uint h;
};

// Q6_K verbatim: (d * sc, packed 2-bit high parts for the 16-element sub-segment, nibble shift 0|4).
struct T1GgufAHS {
    float a;
    uint h;
    uint sh;
};

struct T1GgufABH {
    float a, b;
    uint h;
};

static inline uint t1_q5k_pack4_hi(uint qhw, uint j) {
    return (((qhw >> j) & 0x01010101u) * 0x01020408u) >> 24u;
}

#define T1_GG_SEG_SAME                                                                             \
    static inline Meta word(Meta m, uint) { return m; }

#define T1_GG_SB_DEFAULT                                                                           \
    struct SB {};                                                                                  \
    static inline SB load_sb(device const uint*, ulong, uint, uint) { return SB{}; }               \
    static inline Meta seg_sb(device const uint* M, ulong col, uint k, uint K, SB) {               \
        return seg(M, col, k, K);                                                                  \
    }

#define T1_GG_DEQ_HALF4_DEFAULT                                                                    \
    static inline void deq_word_half4(uint w, Meta mw, threadgroup half* dst) {                    \
        _Pragma("unroll") for (uint e = 0u; e < PER; e += 4u) {                                    \
            *(threadgroup half4*)(dst + e) = half4(                                                \
                half(deq(w, e,      mw)), half(deq(w, e + 1u, mw)),                                \
                half(deq(w, e + 2u, mw)), half(deq(w, e + 3u, mw)));                               \
        }                                                                                          \
    }

struct T1GgufQ8_0 {
    static constant constexpr uint PER = 4;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* M16 = (device const ushort*)M;
        return Meta{float(as_type<half>(M16[(col * (K >> 5) + (k >> 5)) * 17ul])), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta) {
        return float(as_type<char>(uchar((w >> (8u * e)) & 0xffu)));
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        *(threadgroup half4*)(dst) = half4(float4(as_type<char4>(w)) * m.a);
    }
};

struct T1GgufQ4K {
    static constant constexpr uint PER = 4; // quants verbatim from the file: a word is 4 elements at shift Meta::sh
    typedef T1GgufABS Meta;
    T1_GG_SEG_SAME
    static inline uint sbyte(uint s0, uint s1, uint s2, uint i) {
        const uint w = i < 4u ? s0 : (i < 8u ? s1 : s2);
        return (w >> (8u * (i & 3u))) & 0xffu;
    }
    struct SB {
        half2 dd;
        uint sc_lo, sc_hi, mn_lo, mn_hi;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong h = (ulong(col) * (K >> 8) + (k >> 8)) * 36ul; // interleaved super-block: header, then quants
        const packed_uint4 v = *reinterpret_cast<device const packed_uint4*>(M + h);
        const half2 dd = as_type<half2>(v.x);
        const uint s0 = v.y, s1 = v.z, s2 = v.w;
        const uint sc_lo = s0 & 0x3f3f3f3fu;
        const uint mn_lo = s1 & 0x3f3f3f3fu;
        const uint sc_hi = (s2 & 0x0f0f0f0fu) | ((s0 & 0xc0c0c0c0u) >> 2u);
        const uint mn_hi = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 & 0xc0c0c0c0u) >> 2u);
        return SB{dd, sc_lo, sc_hi, mn_lo, mn_hi};
    }
    static inline Meta seg_sb(device const uint*, ulong, uint k, uint, SB sb) {
        const uint j = (k & 255u) >> 5;
        const uint shift = (j & 3u) << 3;
        const uint sc = (((j < 4u) ? sb.sc_lo : sb.sc_hi) >> shift) & 0xffu;
        const uint mn = (((j < 4u) ? sb.mn_lo : sb.mn_hi) >> shift) & 0xffu;
        return Meta{float(sb.dd.x) * float(sc), float(sb.dd.y) * float(mn), (j & 1u) << 2};
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return seg_sb(M, col, k, K, load_sb(M, col, k, K));
    }
    static inline float raw(uint w, uint e, Meta m) {
        return float((w >> (8u * e + m.sh)) & 0xfu);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, -m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(m.a, raw(w, e, m), -m.b);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const float4 q = float4(as_type<uchar4>((w >> m.sh) & 0x0f0f0f0fu));
        *(threadgroup half4*)(dst) = half4(fma(q, m.a, -m.b));
    }
};

// Index in the QS array of the word holding element k of row `col` (k % PER == 0): [N, K / PER] for
// the plane formats; Q4_K rows are interleaved (36 words per super-block: the 4 header words, read
// through the META binding, then the 32 quant words), one array bound as both QS and META.
template <typename F>
struct T1QL {
    static inline ulong at(ulong col, uint k, uint K) { return col * (K / F::PER) + k / F::PER; }
};
template <>
struct T1QL<T1GgufQ8_0> {
    static inline ulong at(ulong col, uint k, uint K) {
        return (col * (K >> 5) + (k >> 5)) * 17ul + 1ul + ((k & 31u) >> 1);
    }
};
template <>
struct T1QL<T1GgufQ4K> {
    static inline ulong at(ulong col, uint k, uint K) {
        const uint kb = k & 255u; // the word of elements kb..kb + 3: 8 words per 64-element chunk
        return col * (36u * (K >> 8)) + 36u * (k >> 8) + 4u + ((kb >> 6) << 3) + ((kb & 31u) >> 2);
    }
};

// Verbatim Q6_K: 210 bytes (105 `ushort`s) per 256-element super-block (ql[64], qh[32], sc[8], d[1]).
// `T1QL<T1GgufQ6K>::at` returns a `ushort` offset; `T1QRead<T1GgufQ6K>` reads 2-byte-aligned words.
template <>
struct T1QL<T1GgufQ6K> {
    static inline ulong at(ulong col, uint k, uint K) {
        const uint kb = k & 255u;
        return (col * (K >> 8) + (k >> 8)) * 105ul + ((kb >> 7) << 5) + (((kb >> 5) & 1u) << 4) + ((kb & 31u) >> 1);
    }
};

struct T1GgufQ6K {
    static constant constexpr uint PER = 4; // verbatim ql bytes: 1 word = 4 elements at nibble shift Meta::sh
    typedef T1GgufAHS Meta;
    static inline uint pack_qh16(device const ushort* M16, ulong blk, uint kb) {
        const uint h = kb >> 7;
        const uint t = (kb >> 5) & 3u;
        const uint l0 = kb & 16u;
        device const ushort* qhp = M16 + blk + 64u + 16u * h + (l0 >> 1);
        const packed_ushort4 qa = *reinterpret_cast<device const packed_ushort4*>(qhp);
        const packed_ushort4 qb = *reinterpret_cast<device const packed_ushort4*>(qhp + 4u);
        const uint sh2 = 2u * t;
        const uint p0 = t1_q6k_pack4_hi(uint(qa.x) | (uint(qa.y) << 16), sh2);
        const uint p1 = t1_q6k_pack4_hi(uint(qa.z) | (uint(qa.w) << 16), sh2);
        const uint p2 = t1_q6k_pack4_hi(uint(qb.x) | (uint(qb.y) << 16), sh2);
        const uint p3 = t1_q6k_pack4_hi(uint(qb.z) | (uint(qb.w) << 16), sh2);
        return p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* M16 = (device const ushort*)M;
        const ulong blk = (ulong(col) * (K >> 8) + (k >> 8)) * 105ul;
        const uint kb = k & 255u;
        const uint s = kb >> 4;
        const float d = float(as_type<half>(M16[blk + 104u]));
        const ushort sw = M16[blk + 96u + (s >> 1)];
        const float sc = float(as_type<char>(uchar((sw >> (8u * (s & 1u))) & 0xffu)));
        return Meta{d * sc, pack_qh16(M16, blk, kb), ((kb >> 6) & 1u) << 2};
    }
    struct SB {
        float d;
        uint sc0, sc1, sc2, sc3;
        ulong blk;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* M16 = (device const ushort*)M;
        const ulong blk = (ulong(col) * (K >> 8) + (k >> 8)) * 105ul;
        const packed_ushort4 slo = *reinterpret_cast<device const packed_ushort4*>(M16 + blk + 96u);
        const packed_ushort4 shi = *reinterpret_cast<device const packed_ushort4*>(M16 + blk + 100u);
        return SB{
            float(as_type<half>(M16[blk + 104u])),
            uint(slo.x) | (uint(slo.y) << 16),
            uint(slo.z) | (uint(slo.w) << 16),
            uint(shi.x) | (uint(shi.y) << 16),
            uint(shi.z) | (uint(shi.w) << 16),
            blk,
        };
    }
    static inline Meta seg_sb(device const uint* M, ulong, uint k, uint, SB sb) {
        device const ushort* M16 = (device const ushort*)M;
        const uint kb = k & 255u;
        const uint s = kb >> 4;
        const uint sw = (s < 4u) ? sb.sc0 : ((s < 8u) ? sb.sc1 : ((s < 12u) ? sb.sc2 : sb.sc3));
        const float sc = float(as_type<char>(uchar((sw >> (8u * (s & 3u))) & 0xffu)));
        return Meta{sb.d * sc, pack_qh16(M16, sb.blk, kb), ((kb >> 6) & 1u) << 2};
    }
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.h >> (8u * j), m.sh}; }
    static inline float raw(uint w, uint e, Meta m) {
        return float(((w >> (8u * e + m.sh)) & 0xfu) | (((m.h >> (2u * e)) & 3u) << 4));
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return m.a * fma(-32.0f, xsum, qdot);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(raw(w, e, m), m.a, -32.0f * m.a);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const uint q = (w >> m.sh) & 0x0f0f0f0fu;
        const uint h = m.h;
        const half4 v = half4(
            half((q & 0xfu) | ((h & 3u) << 4)),
            half(((q >> 8u) & 0xfu) | (((h >> 2u) & 3u) << 4)),
            half(((q >> 16u) & 0xfu) | (((h >> 4u) & 3u) << 4)),
            half(((q >> 24u) & 0xfu) | (((h >> 6u) & 3u) << 4)));
        *(threadgroup half4*)(dst) = (v - 32.0h) * ha;
    }
};

// Verbatim Q4_0 has 9 ushorts per block. Each word holds four codes from each half.
static inline ulong t1_q40_block(ulong col, uint k, uint K) {
    return (col * (K >> 5) + (k >> 5)) * 9ul;
}

struct T1GgufQ4_0;
template <>
struct T1QL<T1GgufQ4_0> {
    static inline ulong at(ulong col, uint k, uint K) {
        return t1_q40_block(col, k, K) + 1ul + ((k & 15u) >> 1);
    }
};
T1_QREAD_U16(T1GgufQ4_0)

struct T1GgufQ4_0 {
    static constant constexpr uint PER = 4;
    typedef T1GgufABS Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* block = (device const ushort*)M + t1_q40_block(col, k, K);
        return Meta{float(as_type<half>(*block)), 0.0f, (k & 16u) >> 2};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta m) {
        return float((w >> (8u * e + m.sh)) & 0xfu);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return m.a * fma(-8.0f, xsum, qdot);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(raw(w, e, m), m.a, -8.0f * m.a);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const uchar4 codes = as_type<uchar4>((w >> m.sh) & 0x0f0f0f0fu);
        *(threadgroup half4*)dst = (half4(codes) - 8.0h) * half(m.a);
    }
};

// the block's 32 activations, regrouped so that a quant word's even and odd elements are float4s
template <typename T>
static inline void t1_q40_load_x(device const vec<T, 4>* a4, uint b, thread float4 (&xe)[4][2]) {
    device const vec<T, 4>* xp = a4 + ulong(b) * 8ul;
    _Pragma("unroll") for (uint w = 0; w < 4u; ++w) {
        const float4 x0 = float4(xp[2u * w]), x1 = float4(xp[2u * w + 1u]);
        xe[w][0] = float4(x0.x, x0.z, x1.x, x1.z);
        xe[w][1] = float4(x0.y, x0.w, x1.y, x1.w);
    }
}

// Extract the alternating byte groups once for both halves of the GGUF block.
static inline uint2 t1_q40_even_odd_bytes(uint2 raw) {
    const uint even = (raw.x & 0x00ff00ffu) | ((raw.y & 0x00ff00ffu) << 8u);
    const uint odd = ((raw.x >> 8u) & 0x00ff00ffu) | (raw.y & 0xff00ff00u);
    return uint2(even, odd);
}

template <bool HIGH>
static inline float4 t1_q40_center_codes(uint bytes) {
    // The byte group interleaves two words. Restore increasing element order before the dot.
    if (HIGH) {
        return fma(float4(as_type<uchar4>(bytes & 0xf0f0f0f0u).xzyw), 0.0625f, -8.0f);
    }
    return float4(as_type<uchar4>(bytes & 0x0f0f0f0fu).xzyw) - 8.0f;
}

static inline float t1_q40_row_dot(device const ushort* row, uint b, const thread float4 (&xe)[4][2]) {
    device const ushort* block = row + 9ul * b;
    const uint2 first = t1_q40_even_odd_bytes(t1_q6k_u32x2(block + 1u));
    const uint2 second = t1_q40_even_odd_bytes(t1_q6k_u32x2(block + 5u));
    float acc = 0.0f;
    acc += dot(xe[0][0], t1_q40_center_codes<false>(first.x)) + dot(xe[0][1], t1_q40_center_codes<false>(first.y));
    acc += dot(xe[1][0], t1_q40_center_codes<false>(second.x)) + dot(xe[1][1], t1_q40_center_codes<false>(second.y));
    acc += dot(xe[2][0], t1_q40_center_codes<true>(first.x)) + dot(xe[2][1], t1_q40_center_codes<true>(first.y));
    acc += dot(xe[3][0], t1_q40_center_codes<true>(second.x)) + dot(xe[3][1], t1_q40_center_codes<true>(second.y));
    return float(as_type<half>(block[0])) * acc;
}

struct T1GgufIQ4NL {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return Meta{float(as_type<half>(((device const ushort*)M)[col * (K / 32u) + k / 32u])), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta) {
        return T1_IQ4NL[(w >> (4u * e)) & 0xfu];
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const half4 lo = half4(T1_IQ4NL_H[w & 0xfu], T1_IQ4NL_H[(w >> 4u) & 0xfu], T1_IQ4NL_H[(w >> 8u) & 0xfu], T1_IQ4NL_H[(w >> 12u) & 0xfu]);
        const half4 hi = half4(T1_IQ4NL_H[(w >> 16u) & 0xfu], T1_IQ4NL_H[(w >> 20u) & 0xfu], T1_IQ4NL_H[(w >> 24u) & 0xfu], T1_IQ4NL_H[(w >> 28u) & 0xfu]);
        *(threadgroup half4*)(dst)      = lo * ha;
        *(threadgroup half4*)(dst + 4u) = hi * ha;
    }
};

struct T1GgufQ4_1 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const uint h0 = M[ulong(col) * (K / 32u) + k / 32u];
        return Meta{t1_gg_half(h0), t1_gg_half(h0 >> 16)};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta) {
        return float((w >> (4u * e)) & 0xfu);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(raw(w, e, m), m.a, m.b);
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

template <bool MIN>
struct T1GgufQ5L {
    static constant constexpr uint PER = 8;
    typedef T1GgufABH Meta;
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (2u * (K / 32u)) + 2u * (k / 32u);
        const uint h0 = M[b];
        return Meta{t1_gg_half(h0), MIN ? t1_gg_half(h0 >> 16) : 0.0f, M[b + 1u] >> (k & 24u)};
    }
    T1_GG_SB_DEFAULT
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.b, m.h >> (8u * j)}; }
    static inline float raw(uint w, uint e, Meta m) {
        return float(((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4));
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return MIN ? fma(m.a, qdot, m.b * xsum) : (m.a * fma(-16.0f, xsum, qdot));
    }
    static inline float deq(uint w, uint e, Meta m) {
        const float q = raw(w, e, m);
        return MIN ? fma(q, m.a, m.b) : fma(q, m.a, -16.0f * m.a);
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

struct T1GgufQ2K {
    static constant constexpr uint PER = 16;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (5u * (K / 256u)) + 5u * (k / 256u);
        const uint i = (k % 256u) / 16u;
        const uint h0 = M[b];
        const uint sc = (M[b + 1u + i / 4u] >> (8u * (i % 4u))) & 0xffu;
        return Meta{t1_gg_half(h0) * float(sc & 0xfu), t1_gg_half(h0 >> 16) * float(sc >> 4)};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta) {
        return float((w >> (2u * e)) & 3u);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, -m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(m.a, raw(w, e, m), -m.b);
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

struct T1GgufQ3K {
    static constant constexpr uint PER = 16;
    typedef T1GgufAH Meta;
    T1_GG_SEG_SAME
    static inline uint sbyte(device const uint* S, uint i) {
        return (S[i / 4u] >> (8u * (i % 4u))) & 0xffu;
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * (12u * (K / 256u)) + 12u * (k / 256u);
        const uint kb = k % 256u, i = kb / 16u;
        device const uint* S = M + b + 1u;
        const uint low4 = i < 8u ? (sbyte(S, i) & 0xfu) : (sbyte(S, i - 8u) >> 4);
        const uint high2 = (sbyte(S, 8u + (i & 3u)) >> (2u * (i / 4u))) & 3u;
        const float dl = t1_gg_half(M[b]) * float(int(low4 | (high2 << 4)) - 32);
        return Meta{dl, (M[b + 4u + kb / 32u] >> (kb & 16u)) & 0xffffu};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta m) {
        return float(int((w >> (2u * e)) & 3u) - (((m.h >> e) & 1u) ? 0 : 4));
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

struct T1GgufQ5K;
template <>
struct T1QL<T1GgufQ5K> {
    static inline ulong at(ulong col, uint k, uint K) {
        const uint kb = k & 255u;
        return (col * (K >> 8) + (k >> 8)) * 44ul + 12ul + ((kb >> 6) << 3) + ((kb & 31u) >> 2);
    }
};

struct T1GgufQ5K {
    static constant constexpr uint PER = 4; // verbatim qs bytes: 1 word = 4 elements; m.h[0..15]=hi bits, m.h[16..]=sh (0|4)
    typedef T1GgufABH Meta;
    struct SB {
        half2 dd;
        uint sc_lo, sc_hi, mn_lo, mn_hi;
        ulong b;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = (ulong(col) * (K >> 8) + (k >> 8)) * 44ul;
        const packed_uint4 hdr = *reinterpret_cast<device const packed_uint4*>(M + b);
        const half2 dd = as_type<half2>(hdr.x);
        const uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
        const uint sc_lo = s0 & 0x3f3f3f3fu;
        const uint mn_lo = s1 & 0x3f3f3f3fu;
        const uint sc_hi = (s2 & 0x0f0f0f0fu) | ((s0 & 0xc0c0c0c0u) >> 2u);
        const uint mn_hi = ((s2 >> 4u) & 0x0f0f0f0fu) | ((s1 & 0xc0c0c0c0u) >> 2u);
        return SB{dd, sc_lo, sc_hi, mn_lo, mn_hi, b};
    }
    static inline Meta seg_sb(device const uint* M, ulong, uint k, uint, SB sb) {
        const uint kb = k & 255u, j = kb >> 5;
        const uint shift = (j & 3u) << 3;
        const uint sc = (((j < 4u) ? sb.sc_lo : sb.sc_hi) >> shift) & 0xffu;
        const uint mn = (((j < 4u) ? sb.mn_lo : sb.mn_hi) >> shift) & 0xffu;
        const packed_uint4 qh4 = *reinterpret_cast<device const packed_uint4*>(M + sb.b + 4ul + ulong((kb & 16u) >> 2));
        const uint h = t1_q5k_pack4_hi(qh4.x, j)
                     | (t1_q5k_pack4_hi(qh4.y, j) << 4)
                     | (t1_q5k_pack4_hi(qh4.z, j) << 8)
                     | (t1_q5k_pack4_hi(qh4.w, j) << 12)
                     | ((j & 1u) << 18);
        return Meta{float(sb.dd.x) * float(sc), float(sb.dd.y) * float(mn), h};
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return seg_sb(M, col, k, K, load_sb(M, col, k, K));
    }
    static inline Meta word(Meta m, uint j) {
        return Meta{m.a, m.b, ((m.h & 0xffffu) >> (4u * j)) | (m.h & 0xffff0000u)};
    }
    static inline float raw(uint w, uint e, Meta m) {
        return float(((w >> (8u * e + (m.h >> 16u))) & 0xfu) | (((m.h >> e) & 1u) << 4));
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, -m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(m.a, raw(w, e, m), -m.b);
    }
    static inline float4 deq4(uint w, Meta m) {
        const uint hi = ((m.h & 0xfu) * 0x02040810u) & 0x10101010u;
        const uint q = ((w >> (m.h >> 16u)) & 0x0f0f0f0fu) | hi;
        return fma(float4(as_type<uchar4>(q)), float4(m.a), float4(-m.b));
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        *(threadgroup half4*)(dst) = half4(deq4(w, m));
    }
};

static inline float2 t1_q5k_dm_8lane(device const uint* blk, uint j) {
    const packed_uint4 hdr = *reinterpret_cast<device const packed_uint4*>(blk);
    const half2 dd = as_type<half2>(hdr.x);
    const uint sh = (j & 3u) << 3;
    const uint sc = (j < 4u) ? ((hdr.y >> sh) & 63u)
                             : (((hdr.w >> sh) & 0x0fu) | (((hdr.y >> sh) & 0xc0u) >> 2));
    const uint mn = (j < 4u) ? ((hdr.z >> sh) & 63u)
                             : ((((hdr.w >> sh) & 0xf0u) >> 4) | (((hdr.z >> sh) & 0xc0u) >> 2));
    return float2(float(dd.x) * float(sc), -(float(dd.y) * float(mn)));
}

struct T1GgufIQ4XS {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    struct SB {
        float d;
        uint h0, h1;
    };
    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = ulong(col) * ((K >> 8) << 1) + ((k >> 8) << 1);
        const uint2 v = *(device const uint2*)(M + b);
        return SB{t1_gg_half(v.x), v.x, v.y};
    }
    static inline Meta seg_sb(device const uint*, ulong, uint k, uint, SB sb) {
        const uint ib = (k & 255u) >> 5;
        const uint ls = ((sb.h1 >> (4u * ib)) & 0xfu) | (((sb.h0 >> (16u + 2u * ib)) & 3u) << 4);
        return Meta{sb.d * float(int(ls) - 32), 0.0f};
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return seg_sb(M, col, k, K, load_sb(M, col, k, K));
    }
    static inline float raw(uint w, uint e, Meta) {
        return T1_IQ4NL[(w >> (4u * e)) & 0xfu];
    }
    static inline float apply(float qdot, float, Meta m) { return m.a * qdot; }
    static inline float deq(uint w, uint e, Meta m) {
        return m.a * raw(w, e, m);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const half4 lo = half4(T1_IQ4NL_H[w & 0xfu], T1_IQ4NL_H[(w >> 4u) & 0xfu], T1_IQ4NL_H[(w >> 8u) & 0xfu], T1_IQ4NL_H[(w >> 12u) & 0xfu]);
        const half4 hi = half4(T1_IQ4NL_H[(w >> 16u) & 0xfu], T1_IQ4NL_H[(w >> 20u) & 0xfu], T1_IQ4NL_H[(w >> 24u) & 0xfu], T1_IQ4NL_H[(w >> 28u) & 0xfu]);
        *(threadgroup half4*)(dst)      = lo * ha;
        *(threadgroup half4*)(dst + 4u) = hi * ha;
    }
};

#endif // RX_T1_GGUF_POLICIES_H
