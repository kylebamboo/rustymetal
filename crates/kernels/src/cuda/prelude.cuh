#pragma once

#if defined(RX_CUDA_EXACT) && defined(RX_CUDA_FAST)
#error "Exact CUDA kernels must never be compiled with RX_CUDA_FAST"
#endif

// NVRTC receives no headers. Keep the wire types independent of LP64 and plain char.
using u8 = unsigned char;
using i8 = signed char;
using u16 = unsigned short;
using i16 = short;
using u32 = unsigned int;
using i32 = int;
using u64 = unsigned long long;
using i64 = long long;
static_assert(sizeof(u8) == 1 && sizeof(i8) == 1 && sizeof(u16) == 2);
static_assert(sizeof(u32) == 4 && sizeof(i32) == 4 && sizeof(u64) == 8 && sizeof(i64) == 8);
static_assert(sizeof(float) == 4 && sizeof(double) == 8);

#define RX_DEVICE __device__ __forceinline__
#define RX_KERNEL extern "C" __global__

constexpr u32 RX_WARP_MASK = 0xffffffffu;
constexpr double RX_MIN = 0x1p-126;

RX_DEVICE float rx_inf() { return __uint_as_float(0x7f800000u); }
RX_DEVICE float rx_nan() { return __uint_as_float(0x7fc00000u); }
RX_DEVICE bool rx_isnan(float a) { return (__float_as_uint(a) & 0x7fffffffu) > 0x7f800000u; }
RX_DEVICE bool rx_isfinite(float a) { return (__float_as_uint(a) & 0x7fffffffu) < 0x7f800000u; }
RX_DEVICE float rx_canon(float a) { return rx_isnan(a) ? rx_nan() : a; }
RX_DEVICE float rx_zero(float a) { return __uint_as_float(__float_as_uint(a) & 0x80000000u); }
RX_DEVICE float rx_abs(float a) { return __uint_as_float(__float_as_uint(a) & 0x7fffffffu); }
RX_DEVICE float rx_neg(float a) { return __uint_as_float(__float_as_uint(a) ^ 0x80000000u); }
RX_DEVICE float rx_flush(float a) { return (__float_as_uint(a) & 0x7f800000u) == 0 ? rx_zero(a) : a; }
RX_DEVICE float rx_add(float a, float b) { return rx_flush(__fadd_rn(rx_flush(a), rx_flush(b))); }
RX_DEVICE float rx_sub(float a, float b) { return rx_flush(__fsub_rn(rx_flush(a), rx_flush(b))); }
RX_DEVICE float rx_mul(float a, float b) {
    a = rx_flush(a);
    b = rx_flush(b);
    float r = __fmul_rn(a, b);
    if (__float_as_uint(rx_abs(r)) == 0x00800000u) {
        double p = __dmul_rn(double(a), double(b));
        if (p > -RX_MIN && p < RX_MIN) return rx_zero(r);
    }
    return rx_flush(r);
}
RX_DEVICE float rx_div(float a, float b) {
    a = rx_flush(a);
    b = rx_flush(b);
    float r = __fdiv_rn(a, b);
    if (__float_as_uint(rx_abs(r)) == 0x00800000u && double(rx_abs(a)) < __dmul_rn(RX_MIN, double(rx_abs(b))))
        return rx_zero(r);
    return rx_flush(r);
}
RX_DEVICE float rx_fma(float a, float b, float c) {
    a = rx_flush(a);
    b = rx_flush(b);
    c = rx_flush(c);
    float r = __fmaf_rn(a, b, c);
    if (__float_as_uint(rx_abs(r)) == 0x00800000u) {
        double p = __dmul_rn(double(a), double(b));
        double s = __dadd_rn(p, double(c));
        double bb = __dsub_rn(s, p);
        double e = __dadd_rn(__dsub_rn(p, __dsub_rn(s, bb)), __dsub_rn(double(c), bb));
        if ((s > -RX_MIN && s < RX_MIN) || (s == RX_MIN && e < 0.0) || (s == -RX_MIN && e > 0.0)) return rx_zero(r);
    }
    return rx_flush(r);
}
RX_DEVICE bool rx_invalid_sqrt(float x) {
    u32 bits = __float_as_uint(x);
    return bits > 0x7f800000u && bits != 0x80000000u;
}
RX_DEVICE float rx_sqrt(float a) {
    float x = rx_flush(a);
    return rx_invalid_sqrt(x) ? rx_nan() : __fsqrt_rn(x);
}
RX_DEVICE float rx_rsqrt(float a) {
    float x = rx_flush(a);
    if (x == 0.0f) return __uint_as_float(__float_as_uint(x) | 0x7f800000u);
    if (rx_invalid_sqrt(x)) return rx_nan();
    return __double2float_rn(__ddiv_rn(1.0, __dsqrt_rn(double(x))));
}
RX_DEVICE float rx_max(float a, float b) {
    if (rx_isnan(a) || rx_isnan(b)) return rx_nan();
    if (a > b) return a;
    if (b > a) return b;
    return (__float_as_uint(a) >> 31) ? b : a;
}
RX_DEVICE float rx_min(float a, float b) {
    if (rx_isnan(a) || rx_isnan(b)) return rx_nan();
    return rx_neg(rx_max(rx_neg(a), rx_neg(b)));
}
RX_DEVICE u64 rx_tid() { return u64(blockIdx.x) * blockDim.x + threadIdx.x; }
RX_DEVICE u32 rx_lane() { return threadIdx.x & 31u; }

template <class T> RX_DEVICE T rx_imin(T a, T b) { return a < b ? a : b; }
template <class T> RX_DEVICE T rx_imax(T a, T b) { return a > b ? a : b; }

template <class T> RX_DEVICE T rx_shuffle_xor(T v, int delta) { return __shfl_xor_sync(RX_WARP_MASK, v, delta); }
template <class T> RX_DEVICE T rx_shuffle(T v, int lane) { return __shfl_sync(RX_WARP_MASK, v, lane); }

template <class To> RX_DEVICE To rx_as(float v);
template <> RX_DEVICE u32 rx_as<u32>(float v) { return __float_as_uint(v); }
template <class To> RX_DEVICE To rx_as(u32 v);
template <> RX_DEVICE float rx_as<float>(u32 v) { return __uint_as_float(v); }

struct alignas(8) RxU2 {
    u32 x, y;
    RX_DEVICE RxU2(u32 x_, u32 y_) : x(x_), y(y_) {}
};
struct RxU3 {
    u32 x, y, z;
    RX_DEVICE RxU3() = default;
    RX_DEVICE RxU3(u32 x_, u32 y_, u32 z_) : x(x_), y(y_), z(z_) {}
};
