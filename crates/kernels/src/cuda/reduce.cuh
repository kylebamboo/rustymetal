#pragma once
#include "prelude.cuh"

constexpr u32 RX_TG = 256;
constexpr u32 RX_SIMD = 32;

RX_DEVICE float rx_butterfly_sum(float v) {
    v = rx_add(v, rx_shuffle_xor(v, 16));
    v = rx_add(v, rx_shuffle_xor(v, 8));
    v = rx_add(v, rx_shuffle_xor(v, 4));
    v = rx_add(v, rx_shuffle_xor(v, 2));
    v = rx_add(v, rx_shuffle_xor(v, 1));
    return v;
}

// Row-sum tree shared by every kernel that needs one (sum, mean, norms, softmax).
// Every thread in the block must call it; all threads receive the result.
RX_DEVICE float rx_tg_sum(float acc, float *partial, u32 lane, u32 sg) {
    float v = rx_butterfly_sum(acc);
    if (lane == 0) partial[sg] = v;
    __syncthreads();
    float w = lane < (RX_TG / RX_SIMD) ? partial[lane] : 0.0f;
    w = rx_butterfly_sum(w);
    __syncthreads(); // partial may be reused by the caller
    return w;
}

RX_DEVICE float rx_butterfly_max(float v) {
    v = rx_max(v, rx_shuffle_xor(v, 16));
    v = rx_max(v, rx_shuffle_xor(v, 8));
    v = rx_max(v, rx_shuffle_xor(v, 4));
    v = rx_max(v, rx_shuffle_xor(v, 2));
    v = rx_max(v, rx_shuffle_xor(v, 1));
    return v;
}

RX_DEVICE float rx_tg_max(float acc, float *partial, u32 lane, u32 sg) {
    float v = rx_butterfly_max(acc);
    if (lane == 0) partial[sg] = v;
    __syncthreads();
    float w = lane < (RX_TG / RX_SIMD) ? partial[lane] : -rx_inf();
    w = rx_butterfly_max(w);
    __syncthreads();
    return w;
}
