#pragma once
#include "prelude.cuh"

// Owned transcendentals. Keep constants and arithmetic order with reference::math.
RX_DEVICE float rx_pow2i(i32 k) { return __uint_as_float(u32(k + 127) << 23); }

RX_DEVICE float rx_exp(float x) {
    if (rx_isnan(x)) return rx_nan();
    x = rx_flush(x);
    if (x > 89.0f) return rx_inf();
    if (x < -104.0f) return 0.0f;
    float k = rintf(rx_mul(x, __uint_as_float(0x3fb8aa3bu)));
    float r = rx_fma(-k, __uint_as_float(0x3f317200u), x);
    r = rx_fma(-k, __uint_as_float(0x35bfbe8eu), r);
    float p = __uint_as_float(0x39500d01u);
    p = rx_fma(p, r, __uint_as_float(0x3ab60b61u));
    p = rx_fma(p, r, __uint_as_float(0x3c088889u));
    p = rx_fma(p, r, __uint_as_float(0x3d2aaaabu));
    p = rx_fma(p, r, __uint_as_float(0x3e2aaaabu));
    p = rx_fma(p, r, 0.5f);
    p = rx_fma(p, r, 1.0f);
    p = rx_fma(p, r, 1.0f);
    i32 ki = i32(k);
    return rx_mul(rx_mul(p, rx_pow2i(ki >> 1)), rx_pow2i(ki - (ki >> 1)));
}

RX_DEVICE float rx_log(float x) {
    if (rx_isnan(x)) return rx_nan();
    u32 xb = __float_as_uint(x);
    if ((xb & 0x7f800000u) == 0) return -rx_inf();
    if (xb >> 31) return rx_nan();
    if (xb == 0x7f800000u) return x;
    u32 ix = xb + (0x3f800000u - 0x3f3504f3u);
    float dk = float(i32(ix >> 23) - 127);
    float m = __uint_as_float((ix & 0x007fffffu) + 0x3f3504f3u);
    float f = rx_sub(m, 1.0f);
    float s = rx_div(f, rx_add(2.0f, f));
    float z = rx_mul(s, s);
    float w = rx_mul(z, z);
    float t1 = rx_mul(w, rx_add(__uint_as_float(0x3eccce13u), rx_mul(w, __uint_as_float(0x3e789e26u))));
    float t2 = rx_mul(z, rx_add(__uint_as_float(0x3f2aaaaau), rx_mul(w, __uint_as_float(0x3e91e9eeu))));
    float r = rx_add(t2, t1);
    float hfsq = rx_mul(rx_mul(0.5f, f), f);
    float a = rx_mul(s, rx_add(hfsq, r));
    float b = rx_add(a, rx_mul(dk, __uint_as_float(0x3717f7d1u)));
    float c = rx_sub(b, hfsq);
    float d = rx_add(c, f);
    return rx_add(d, rx_mul(dk, __uint_as_float(0x3f317180u)));
}
