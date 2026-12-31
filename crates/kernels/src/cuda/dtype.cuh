#pragma once
#include "prelude.cuh"

RX_DEVICE float rx_f16_to_f32(u16 bits) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
    return result;
}

RX_DEVICE u16 rx_f32_to_f16(float x) {
    if (rx_isnan(x)) return 0x7e00u;
    u16 result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}

RX_DEVICE u16 rx_f32_to_bf16(float x) {
    u32 bits = __float_as_uint(x);
    if (rx_isnan(x)) return 0x7fc0u;
    return u16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

struct RxF32 {
    using bits = u32;
    static RX_DEVICE float load(u32 b) { return __uint_as_float(b); }
    static RX_DEVICE u32 store(float x) { return __float_as_uint(rx_canon(x)); }
};

struct RxF16 {
    using bits = u16;
    static RX_DEVICE float load(u16 b) { return rx_f16_to_f32(b); }
    static RX_DEVICE u16 store(float x) { return rx_f32_to_f16(x); }
};

struct RxBF16 {
    using bits = u16;
    static RX_DEVICE float load(u16 b) { return __uint_as_float(u32(b) << 16); }
    static RX_DEVICE u16 store(float x) { return rx_f32_to_bf16(x); }
};
