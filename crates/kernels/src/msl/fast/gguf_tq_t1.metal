// T1 ternary GGUF policies for simdgroup GEMM and coalesced QMV.
// Both formats repack to a word of sixteen 2-bit codes and a half scale per 256 weights.
#ifndef RX_T1_GGUF_TQ_H
#define RX_T1_GGUF_TQ_H

template <uint TAG>
struct T1GgufTQ {
    static constant constexpr uint PER = 16u;
    typedef T1GgufAB Meta;
    struct SB { float d; };

    T1_GG_SEG_SAME

    static inline SB load_sb(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* d = (device const ushort*)M;
        return SB{float(as_type<half>(d[col * (K / 256u) + k / 256u]))};
    }

    static inline Meta seg_sb(device const uint*, ulong, uint, uint, SB sb) {
        return Meta{sb.d, 0.0f};
    }

    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        return Meta{load_sb(M, col, k, K).d, 0.0f};
    }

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

typedef T1GgufTQ<1> T1GgufTQ1_0;
typedef T1GgufTQ<2> T1GgufTQ2_0;

#endif // RX_T1_GGUF_TQ_H
