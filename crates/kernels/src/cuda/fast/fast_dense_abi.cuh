#pragma once

#ifndef RX_CUDA_FAST
#error "fast_dense_abi.cuh requires -DRX_CUDA_FAST=1"
#endif
#ifdef RX_CUDA_EXACT
#error "fast_dense_abi.cuh must never be compiled under RX_CUDA_EXACT"
#endif

// Fixed-width C ABI types (independent of LP64 vs LLP64 and plain char signedness).
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

static_assert(sizeof(u8) == 1 && sizeof(u16) == 2 && sizeof(u32) == 4 && sizeof(u64) == 8);
static_assert(sizeof(float) == 4);

#define RX_FAST_DEVICE __device__ __forceinline__
#define RX_FAST_KERNEL extern "C" __global__

constexpr u32 RX_FAST_DENSE_F16_ABI_REV = 1u;
constexpr u32 RX_FAST_FLAG_NONE = 0u;

// Versioned fixed-width parameter block for contiguous single-batch row-major F16 GEMM.
// Layout matches Rust `FastDenseF16Params` (48 bytes, 8-byte aligned).
struct alignas(8) RxFastDenseF16Params {
    u32 m;
    u32 n;
    u32 k;
    u32 abi_rev;
    u64 a_rs;
    u64 b_rs;
    u64 c_rs;
    u32 flags;
    u32 pad;
};

static_assert(sizeof(RxFastDenseF16Params) == 48);
static_assert(alignof(RxFastDenseF16Params) == 8);
static_assert(__builtin_offsetof(RxFastDenseF16Params, m) == 0);
static_assert(__builtin_offsetof(RxFastDenseF16Params, n) == 4);
static_assert(__builtin_offsetof(RxFastDenseF16Params, k) == 8);
static_assert(__builtin_offsetof(RxFastDenseF16Params, abi_rev) == 12);
static_assert(__builtin_offsetof(RxFastDenseF16Params, a_rs) == 16);
static_assert(__builtin_offsetof(RxFastDenseF16Params, b_rs) == 24);
static_assert(__builtin_offsetof(RxFastDenseF16Params, c_rs) == 32);
static_assert(__builtin_offsetof(RxFastDenseF16Params, flags) == 40);
static_assert(__builtin_offsetof(RxFastDenseF16Params, pad) == 44);

// Single final round-to-nearest-even F32 -> F16 narrowing conversion (binary16 bits).
RX_FAST_DEVICE u16 rx_fast_f32_to_f16_rn(float x) {
    u16 bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}

// Bounds-checked global F16 load returning +0.0h (0x0000) outside [0, rows) x [0, cols).
RX_FAST_DEVICE u16 rx_fast_load_f16_zero(
    const u16 *base,
    u32 row,
    u32 col,
    u32 rows,
    u32 cols,
    u64 row_stride
) {
    if (row < rows && col < cols) {
        return base[u64(row) * row_stride + u64(col)];
    }
    return 0x0000u;
}

// Bounds-checked output store with single final RN F32 -> F16 cast.
RX_FAST_DEVICE void rx_fast_store_f16_checked(
    u16 *c,
    u32 row,
    u32 col,
    u32 m,
    u32 n,
    u64 c_rs,
    float acc
) {
    if (row < m && col < n) {
        c[u64(row) * c_rs + u64(col)] = rx_fast_f32_to_f16_rn(acc);
    }
}
