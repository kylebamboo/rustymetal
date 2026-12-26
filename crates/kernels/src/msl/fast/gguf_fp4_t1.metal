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

// Shared branchless half2 E2M1 decode (2^-15-scaled relative to kvalues_mxfp4) + safe-math scale
// helpers for T1 MXFP4 dense QMV (`gguf_qmv_t1.metal`) and T1 MoE FP4 QMV (`moe_qmv_t1.metal`).
// Widen-before-multiply invariant: always convert `half2` -> `float2` before multiplying `xe` so
// `±0.5` nibbles (`0x0200` = 2^-15) never underflow `half` min subnormal (2^-24) at small `|x|`.
static inline void t1_fp4_pack_x16(
    float4 x0, float4 x1, float4 x2, float4 x3, thread float4* xe
) {
    xe[0] = float4(x0.x, x1.x, x0.y, x1.y);
    xe[1] = float4(x0.z, x1.z, x0.w, x1.w);
    xe[2] = float4(x2.x, x3.x, x2.y, x3.y);
    xe[3] = float4(x2.z, x3.z, x2.w, x3.w);
}

static inline float t1_fp4_word_dot(uint w, const thread float4* xe) {
    const half2 h04 = as_type<half2>(((w & 0x00080008u) << 12u) | ((w & 0x00070007u) << 9u));
    const half2 h15 = as_type<half2>(((w & 0x00800080u) << 8u)  | ((w & 0x00700070u) << 5u));
    const half2 h26 = as_type<half2>(((w & 0x08000800u) << 4u)  | ((w & 0x07000700u) << 1u));
    const half2 h37 = as_type<half2>((w & 0x80008000u)          | ((w & 0x70007000u) >> 3u));
    return dot(xe[0], float4(float2(h04), float2(h15)))
         + dot(xe[1], float4(float2(h26), float2(h37)));
}

// Exact E8M0 * 2^15 scaling across all e in 0..=255:
//   e <= 240: 2^(e - 113) is normal FP32 (including e = 0, 1 -> 2^-113, 2^-112, immune to FTZ).
//   e >  240: apply 2^15 then 2^(e - 128) in two normal steps so (e + 14) never overflows to Inf.
static inline float t1_mxfp4_apply_scale(float dot16, uint e) {
#pragma METAL fp math_mode(safe)
    return (e <= 240u)
        ? (dot16 * as_type<float>((e + 14u) << 23u))
        : ((dot16 * 32768.0f) * as_type<float>((e - 1u) << 23u));
}

static inline float t1_fp4_ue4m3_scale_byte(uint d) {
    const uint b7 = d == 0x7fu ? 0u : d & 0x7fu;
    return float(as_type<half>(ushort(b7 << 7u))) * 128.0f;
}

static inline float t1_fp4_nvfp4_scale(uint d, float row_s2) {
#pragma METAL fp math_mode(safe)
    const uint bits = as_type<uint>(t1_fp4_ue4m3_scale_byte(d) * row_s2);
    const float sc = as_type<float>((bits & 0x7f800000u) == 0u ? bits & 0x80000000u : bits);
    return sc * 32768.0f;
}

static inline float t1_fp4_safe_mul(float a, float b) {
#pragma METAL fp math_mode(safe)
    return a * b;
}

// Compile-time QMV fast-FP4 dot16 trait (`ENABLED = false` leaves all non-FP4 formats untouched).
// Uses 4 B-aligned `packed_uint2` loads (safe for K = 2880) and hoists NVFP4 `row_s2` per row.
template <typename F>
struct T1Fp4Qmv {
    static constant constexpr bool ENABLED = false;
    struct RowState {};
    struct SegData {};
    static inline RowState init_row(device const uint*, ulong, uint) { return RowState{}; }
    static inline SegData load_seg(device const uint*, device const uint*, ulong, uint, uint, RowState) {
        return SegData{};
    }
    static inline float dot16(SegData, const thread float4*) { return 0.0f; }
};

template <>
struct T1Fp4Qmv<T1GgufMXFP4> {
    static constant constexpr bool ENABLED = true;
    struct RowState {};
    struct SegData {
        uint q0, q1, e;
    };
    static inline RowState init_row(device const uint*, ulong, uint) { return RowState{}; }
    static inline SegData load_seg(
        device const uint* QS, device const uint* MT, ulong col, uint seg, uint K, RowState
    ) {
        const packed_uint2 q = *reinterpret_cast<device const packed_uint2*>(
            QS + col * ulong(K >> 3u) + ulong(seg) * 2ul);
        const uint e = uint(((device const ushort*)MT)[col * ulong(K >> 5u) + ulong(seg >> 1u)]) & 0xffu;
        return SegData{q.x, q.y, e};
    }
    static inline float dot16(SegData s, const thread float4* xe) {
        return t1_mxfp4_apply_scale(
            t1_fp4_word_dot(s.q0, xe) + t1_fp4_word_dot(s.q1, xe + 2), s.e);
    }
};

template <>
struct T1Fp4Qmv<T1GgufNVFP4> {
    static constant constexpr bool ENABLED = true;
    struct RowState {
        float row_s2;
    };
    struct SegData {
        uint q0, q1;
        float sc;
    };
    static inline RowState init_row(device const uint* MT, ulong col, uint K) {
        return RowState{as_type<float>(MT[col * (1ul + ulong(K >> 6u))])};
    }
    static inline SegData load_seg(
        device const uint* QS, device const uint* MT, ulong col, uint seg, uint K, RowState rs
    ) {
        const packed_uint2 q = *reinterpret_cast<device const packed_uint2*>(
            QS + col * ulong(K >> 3u) + ulong(seg) * 2ul);
        const uint d4 = MT[col * (1ul + ulong(K >> 6u)) + 1ul + ulong(seg >> 2u)];
        const uint d = (d4 >> ((seg & 3u) << 3u)) & 0xffu;
        return SegData{q.x, q.y, t1_fp4_nvfp4_scale(d, rs.row_s2)};
    }
    static inline float dot16(SegData s, const thread float4* xe) {
        return t1_fp4_safe_mul(
            t1_fp4_word_dot(s.q0, xe) + t1_fp4_word_dot(s.q1, xe + 2), s.sc);
    }
};

#endif // RX_T1_GGUF_FP4_H
