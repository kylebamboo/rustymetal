// Tier T1 GGUF Q1_0 (ggml_type 41), Q2_0 (42) and PTQ1_0 (143) policies for simdgroup_matrix GEMM & coalesced QMV:
// Q1_0 keeps the verbatim sign plane. Q2_0 and PTQ1_0 use planar 2-bit codes and a separate scale.
#ifndef RX_T1_GGUF_LOWBIT_H
#define RX_T1_GGUF_LOWBIT_H

struct T1GgufQ1_0 {
    static constant constexpr uint PER = 16;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline ulong block_at(ulong col, uint k, uint K) {
        return (col * (K >> 7u) + (k >> 7u)) * 9ul;
    }
    static inline half scale(device const uint* M, ulong col, uint k, uint K) {
        return as_type<half>(((device const ushort*)M)[block_at(col, k, K)]);
    }
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return Meta{float(scale(M, col, k, K)), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return (((w >> e) & 1u) ? 1.0f : -1.0f) * m.a;
    }
    static inline void store_half4(uint w, half d, threadgroup half* dst) {
        const half4 neg(-d), pos(d);
        _Pragma("unroll") for (uint i = 0u; i < 16u; i += 4u) {
            const bool4 sign = (uint4(w >> i) & uint4(1u, 2u, 4u, 8u)) != 0u;
            *(threadgroup half4*)(dst + i) = select(neg, pos, sign);
        }
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        store_half4(w, half(m.a), dst);
    }
};

template <>
struct T1QL<T1GgufQ1_0> {
    static inline ulong at(ulong col, uint k, uint K) {
        return T1GgufQ1_0::block_at(col, k, K) + 1ul + ((k & 127u) >> 4u);
    }
};

template <>
struct T1QRead<T1GgufQ1_0> {
    static inline uint word(device const uint* QS, ulong qbase, uint j) {
        return uint(((device const ushort*)QS)[qbase + j]);
    }
    template <uint W_PER_SEG>
    static inline void seg_words(device const uint* QS, ulong qbase, thread uint out[W_PER_SEG]) {
        static_assert(W_PER_SEG == 1u, "Q1_0 has one ushort per 16 weights");
        out[0] = word(QS, qbase, 0u);
    }
};

template <uint BLK, uint TAG>
struct T1GgufLowBit {
    static constant constexpr uint PER = 16;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* d = (device const ushort*)M;
        return Meta{float(as_type<half>(d[ulong(col) * (K / BLK) + k / BLK])), 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return float(int((w >> (2u * e)) & 3u) - 1) * m.a;
    }
    static inline void deq_word_half4(uint w, Meta m, threadgroup half* dst) {
        const half ha = half(m.a);
        const half4 c0 = (half4(as_type<uchar4>(w & 0x03030303u)) - 1.0h) * ha;
        const half4 c1 = (half4(as_type<uchar4>((w >> 2u) & 0x03030303u)) - 1.0h) * ha;
        const half4 c2 = (half4(as_type<uchar4>((w >> 4u) & 0x03030303u)) - 1.0h) * ha;
        const half4 c3 = (half4(as_type<uchar4>((w >> 6u) & 0x03030303u)) - 1.0h) * ha;
        *(threadgroup half4*)(dst)       = half4(c0.x, c1.x, c2.x, c3.x);
        *(threadgroup half4*)(dst + 4u)  = half4(c0.y, c1.y, c2.y, c3.y);
        *(threadgroup half4*)(dst + 8u)  = half4(c0.z, c1.z, c2.z, c3.z);
        *(threadgroup half4*)(dst + 12u) = half4(c0.w, c1.w, c2.w, c3.w);
    }
};

typedef T1GgufLowBit<64, 2> T1GgufQ2_0;
typedef T1GgufLowBit<128, 3> T1GgufPTQ1_0;

#endif // RX_T1_GGUF_LOWBIT_H
