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

// Default 4-byte-word reader for QS; specialised for 2-byte-aligned verbatim Q6_K (`T1GgufQ6K`).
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

template <>
struct T1QRead<T1GgufQ6K> {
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
        device const ushort* d = (device const ushort*)M;
        return Meta{float(as_type<half>(d[ulong(col) * (K / 32u) + k / 32u])), 0.0f};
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
        const uint4 v = *(device const uint4*)(M + h);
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

// Q4_0 rows are pair-interleaved (as `gguf.metal` `rx_q40_row`): 9 words per two 32-element blocks (both f16 `d`
// in the first word, then 4 quant words per block), 5 words for an odd last block
static inline ulong t1_q40_pair(ulong col, uint k, uint K) {
    return col * (9ul * (K >> 6) + 5ul * ((K >> 5) & 1u)) + 9ul * (k >> 6);
}

struct T1GgufQ4_0;
template <>
struct T1QL<T1GgufQ4_0> {
    static inline ulong at(ulong col, uint k, uint K) {
        return t1_q40_pair(col, k, K) + 1ul + 4ul * ((k >> 5) & 1u) + ((k & 31u) >> 3);
    }
};

struct T1GgufQ4_0 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return Meta{t1_gg_half(M[t1_q40_pair(col, k, K)] >> (16u * ((k >> 5) & 1u))), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float raw(uint w, uint e, Meta) {
        return float((w >> (4u * e)) & 0xfu);
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return m.a * fma(-8.0f, xsum, qdot);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(raw(w, e, m), m.a, -8.0f * m.a);
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const half4 lo = half4(half(w & 0xfu), half((w >> 4u) & 0xfu), half((w >> 8u) & 0xfu), half((w >> 12u) & 0xfu));
        const half4 hi = half4(half((w >> 16u) & 0xfu), half((w >> 20u) & 0xfu), half((w >> 24u) & 0xfu), half((w >> 28u) & 0xfu));
        *(threadgroup half4*)(dst)      = (lo - 8.0h) * ha;
        *(threadgroup half4*)(dst + 4u) = (hi - 8.0h) * ha;
    }
};

struct T1GgufIQ4NL {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return T1GgufQ8_0::seg(M, col, k, K);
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
        return col * (44u * (K >> 8)) + 44u * (k >> 8) + 12u + ((k & 255u) >> 3);
    }
};

struct T1GgufQ5K {
    static constant constexpr uint PER = 8;
    typedef T1GgufABH Meta;
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong b = (ulong(col) * (K / 256u) + (k / 256u)) * 44ul; // interleaved super-block: header + fifth bits, then quants
        const uint h0 = M[b], s0 = M[b + 1u], s1 = M[b + 2u], s2 = M[b + 3u];
        const uint j = (k % 256u) / 32u;
        uint sc, mn;
        if (j < 4u) {
            sc = T1GgufQ4K::sbyte(s0, s1, s2, j) & 63u;
            mn = T1GgufQ4K::sbyte(s0, s1, s2, j + 4u) & 63u;
        } else {
            sc = (T1GgufQ4K::sbyte(s0, s1, s2, j + 4u) & 0xfu) | ((T1GgufQ4K::sbyte(s0, s1, s2, j - 4u) >> 6) << 4);
            mn = (T1GgufQ4K::sbyte(s0, s1, s2, j + 4u) >> 4) | ((T1GgufQ4K::sbyte(s0, s1, s2, j) >> 6) << 4);
        }
        return Meta{
            t1_gg_half(h0) * float(sc),
            t1_gg_half(h0 >> 16) * float(mn),
            M[b + 4u + j] >> (k & 24u),
        };
    }
    T1_GG_SB_DEFAULT
    static inline Meta word(Meta m, uint j) { return Meta{m.a, m.b, m.h >> (8u * j)}; }
    static inline float raw(uint w, uint e, Meta m) {
        return float(((w >> (4u * e)) & 0xfu) | (((m.h >> e) & 1u) << 4));
    }
    static inline float apply(float qdot, float xsum, Meta m) {
        return fma(m.a, qdot, -m.b * xsum);
    }
    static inline float deq(uint w, uint e, Meta m) {
        return fma(m.a, raw(w, e, m), -m.b);
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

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

// Cooperative K-tile dequantizer into `Bs` row `bs_row[0..BK]`: default preserves the per-16-element
// `F::load_sb` / `F::seg_sb` / `T1QL` / `F::deq_word_half4` schedule; `<T1GgufQ6K, 64u>` loads each
// 210-byte super-block at 1.0x bandwidth (`210 B/SB`, 0 global loads on `(k0 & 127u) == 64u`) with
// 0-ULP bit-identical `Bs` values.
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
            _Pragma("unroll") for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup half4*)(bs_row + dst + i) = half4(0.0h);
            }
        }
    }
};

static inline void t1_q6k_store_half4(uint q4, half ha, threadgroup half* dst) {
    *(threadgroup half4*)(dst) = (half4(as_type<uchar4>(q4)) - 32.0h) * ha;
}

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
            const uint dst = b_sh << 4u;
            _Pragma("unroll") for (uint i = 0; i < 16u; i += 4u) {
                *(threadgroup half4*)(bs_row + dst + i) = half4(0.0h);
            }
        }
    }
};

#endif // RX_T1_GGUF_POLICIES_H
