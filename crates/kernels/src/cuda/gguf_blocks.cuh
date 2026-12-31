#pragma once
#include "dtype.cuh"

enum class RxGguf { Q4_0, Q4_K, Q6_K, Q8_0, MXFP4, NVFP4 };

// Byte extraction from 2-byte-aligned blocks. Do not widen these loads:
// successive 18/34/210-byte blocks can begin at 2 mod 4.
RX_DEVICE u32 rx_u16_byte(const u16 *words, u32 byte) { return (u32(words[byte / 2]) >> ((byte & 1u) * 8u)) & 255u; }
RX_DEVICE i8 rx_signed_byte(u32 b) { return i8(i32(b ^ 128u) - 128); }

struct RxK4Dm {
    float d, m;
};
RX_DEVICE RxK4Dm rx_k4_dm(const u32 *hdr, u32 j) {
    const u32 s0 = hdr[1], s1 = hdr[2], s2 = hdr[3], sh = (j & 3u) * 8u;
    const u32 sc = j < 4 ? (s0 >> sh) & 63u : ((s2 >> sh) & 15u) | (((s0 >> sh) & 192u) >> 2);
    const u32 mn = j < 4 ? (s1 >> sh) & 63u : ((s2 >> (sh + 4u)) & 15u) | (((s1 >> sh) & 192u) >> 2);
    const u32 dm = hdr[0];
    return {rx_mul(rx_f16_to_f32(u16(dm)), float(sc)), rx_mul(rx_f16_to_f32(u16(dm >> 16)), float(mn))};
}

struct RxGgufPlanes {
    const void *qs;
    const void *meta;
    u32 k;
};

template <RxGguf F> RX_DEVICE float rx_gguf_value(RxGgufPlanes p, u64 row, u32 k);

template <> RX_DEVICE float rx_gguf_value<RxGguf::Q4_0>(RxGgufPlanes p, u64 row, u32 k) {
    const auto *block = static_cast<const u16 *>(p.qs) + (row * (p.k / 32) + k / 32) * 9;
    const u32 q = rx_u16_byte(block + 1, k & 15u) >> ((k & 16u) >> 2);
    return rx_mul(float(i32(q & 15u) - 8), rx_f16_to_f32(block[0]));
}
template <> RX_DEVICE float rx_gguf_value<RxGguf::Q8_0>(RxGgufPlanes p, u64 row, u32 k) {
    const auto *block = static_cast<const u16 *>(p.qs) + (row * (p.k / 32) + k / 32) * 17;
    return rx_mul(rx_f16_to_f32(block[0]), float(rx_signed_byte(rx_u16_byte(block + 1, k & 31u))));
}
template <> RX_DEVICE float rx_gguf_value<RxGguf::Q4_K>(RxGgufPlanes p, u64 row, u32 k) {
    const auto *block = static_cast<const u32 *>(p.qs) + (row * (p.k / 256) + k / 256) * 36;
    const u32 kb = k & 255u, j = kb / 32u;
    const RxK4Dm dm = rx_k4_dm(block, j);
    const u32 word = block[4 + (kb / 64) * 8 + (kb % 32) / 4];
    const u32 q = (word >> (8 * (kb & 3u) + 4 * (j & 1u))) & 15u;
    return rx_sub(rx_mul(dm.d, float(q)), dm.m);
}
template <> RX_DEVICE float rx_gguf_value<RxGguf::Q6_K>(RxGgufPlanes p, u64 row, u32 k) {
    const auto *block = static_cast<const u16 *>(p.qs) + (row * (p.k / 256) + k / 256) * 105;
    const u32 kb = k & 255u, quarter = (kb / 32u) & 3u, lane = kb & 31u;
    const u32 lo = rx_u16_byte(block, (kb / 128u) * 64u + (quarter & 1u) * 32u + lane);
    const u32 hi = rx_u16_byte(block + 64, (kb / 128u) * 32u + lane);
    const u32 q = ((lo >> ((quarter >> 1) * 4u)) & 15u) | (((hi >> (2u * quarter)) & 3u) << 4);
    const float d = rx_f16_to_f32(block[104]);
    const float scale = float(rx_signed_byte(rx_u16_byte(block + 96, kb / 16)));
    return rx_mul(rx_mul(d, scale), float(i32(q) - 32));
}

__device__ __constant__ i8 RX_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

RX_DEVICE float rx_fp4_code(RxGgufPlanes p, u64 row, u32 k) {
    const auto *qs = static_cast<const u32 *>(p.qs);
    const u32 q = (qs[row * (p.k / 8) + k / 8] >> ((k & 7u) * 4)) & 15u;
    return float(RX_MXFP4[q]);
}
template <> RX_DEVICE float rx_gguf_value<RxGguf::MXFP4>(RxGgufPlanes p, u64 row, u32 k) {
    const auto *meta = static_cast<const u16 *>(p.meta);
    const u32 e = meta[row * (p.k / 32) + k / 32] & 255u;
    const float q = rx_fp4_code(p, row, k);
    if (e < 2) return rx_mul(rx_mul(q, 0x1p-64f), __uint_as_float((e + 63u) << 23));
    return rx_mul(__uint_as_float((e - 1u) << 23), q);
}

RX_DEVICE float rx_ue4m3(u32 d) {
    if (d == 0 || d == 0x7fu) return 0.0f;
    const u32 exponent = (d >> 3) & 15u, mantissa = d & 7u;
    if (exponent == 0) return rx_mul(float(mantissa), 0x1p-10f);
    return __uint_as_float(((exponent + 119u) << 23) | (mantissa << 20));
}
template <> RX_DEVICE float rx_gguf_value<RxGguf::NVFP4>(RxGgufPlanes p, u64 row, u32 k) {
    const auto *meta = static_cast<const u32 *>(p.meta) + row * (1u + p.k / 64u);
    const u32 d = (meta[1 + k / 64] >> (((k / 16u) & 3u) * 8u)) & 255u;
    return rx_mul(rx_fp4_code(p, row, k), rx_mul(rx_ue4m3(d), __uint_as_float(meta[0])));
}

template <RxGguf F, class T, bool Transpose> struct RxGgufWeight {
    RxGgufPlanes planes;
    u64 row0;
    RX_DEVICE float operator()(u32 col, u32 k) const {
        if constexpr (Transpose) return T::load(T::store(rx_gguf_value<F>(planes, row0 + k, col)));
        return rx_gguf_value<F>(planes, row0 + col, k);
    }
};

#define RX_GGUF_BLOCK_FORMATS(EXPORT)                                                                                  \
    EXPORT(q4_0, RxGguf::Q4_0)                                                                                         \
    EXPORT(q4_k, RxGguf::Q4_K)                                                                                         \
    EXPORT(q6_k, RxGguf::Q6_K)                                                                                         \
    EXPORT(q8_0, RxGguf::Q8_0)
#define RX_GGUF_FP4_FORMATS(EXPORT)                                                                                    \
    EXPORT(mxfp4, RxGguf::MXFP4)                                                                                       \
    EXPORT(nvfp4, RxGguf::NVFP4)
#define RX_GGUF_FORMATS(EXPORT)                                                                                        \
    RX_GGUF_BLOCK_FORMATS(EXPORT)                                                                                      \
    RX_GGUF_FP4_FORMATS(EXPORT)
