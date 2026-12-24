// Tier T1 GGUF MXFP4 policy (ggml_type 39) for simdgroup_matrix & coalesced QMV. Planes as
// `reference::gguf::repack`: QS U32 [N, K/8] (legacy nibble order), META 16-bit [N, K/32]
// holding the raw E8M0 byte; w = 2^(e - 128) * kvalues_mxfp4[q].
#ifndef RX_T1_GGUF_FP4_H
#define RX_T1_GGUF_FP4_H

constant float T1_MXFP4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

struct T1GgufMXFP4 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        device const ushort* p = (device const ushort*)M;
        const uint e = uint(p[ulong(col) * (K / 32u) + k / 32u]) & 0xffu;
        // a = 2^(e - 128), b = 1; e < 2 (subnormal scale): a = 2^(e - 64), b = 2^-64 (as gguf_fp4.metal)
        return e < 2u ? Meta{as_type<float>((e + 63u) << 23), as_type<float>(63u << 23)}
                      : Meta{as_type<float>((e - 1u) << 23), 1.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return (T1_MXFP4[(w >> (4u * e)) & 0xfu] * m.b) * m.a;
    }
    // f32 product then one half rounding (the scale alone may lie outside the f16 range)
    T1_GG_DEQ_HALF4_DEFAULT
};

// Bit-exact 0-ULP match to `reference::gguf::nvfp4::ue4m3_to_f32` (includes 0.5x for T1_MXFP4 = 2*E2M1;
// handles 0x00/0x7F -> +0.0f, 0x80 -> +0.0f, 0xFF -> 240.0f).
static inline float t1_ue4m3_to_f32_half(uint b) {
    if (b == 0u || b == 0x7Fu) return 0.0f;
    const uint exp = (b >> 3u) & 0xFu;
    const uint man = b & 7u;
    return (exp == 0u)
        ? (float(man) * 0x1.0p-10f)
        : as_type<float>(((exp + 119u) << 23u) | (man << 20u));
}

// NVFP4 (ggml_type 40): QS U32 [N, K/8] (E2M1 nibbles in element order), compact META U32 [N, 1 + K/64]:
// word 0 = row_scale_2 (f32), words 1.. = packed 4-byte LE UE4M3 block scales (1 byte / 16 weights).
struct T1GgufNVFP4 {
    static constant constexpr uint PER = 8;
    typedef T1GgufAB Meta;
    T1_GG_SEG_SAME
    static inline Meta seg(device const uint* M, ulong col, uint k, uint K) {
        const ulong row_base = col * (1ul + ulong(K >> 6u));
        const float row_s2 = as_type<float>(M[row_base]);
        const uint d4 = M[row_base + 1ul + ulong(k >> 6u)];
        const uint d = (d4 >> (((k >> 4u) & 3u) << 3u)) & 0xFFu;
        return Meta{t1_ue4m3_to_f32_half(d) * row_s2, 0.0f};
    }
    T1_GG_SB_DEFAULT
    static inline float deq(uint w, uint e, Meta m) {
        return T1_MXFP4[(w >> (4u * e)) & 0xfu] * m.a;
    }
    T1_GG_DEQ_HALF4_DEFAULT
};

#endif // RX_T1_GGUF_FP4_H
