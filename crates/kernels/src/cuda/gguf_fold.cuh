#pragma once
#include "dtype.cuh"

#ifndef RX_MUTANT
#define RX_MUTANT 0
#endif

constexpr u32 RX_QSEG = 256;

template <class T> struct RxFold {
    float total = -0.0f;
#if RX_MUTANT == 2 || RX_MUTANT == 4
    float pending = 0.0f;
#endif

    RX_DEVICE void push(float part, u32 segment, u32 segments) {
#if RX_MUTANT == 2
        if ((segment & 1u) == 0u && segment + 1u < segments)
            pending = part;
        else
            total = rx_add(total, (segment & 1u) ? rx_add(pending, part) : part);
#elif RX_MUTANT == 3
        if (segment != 1) total = rx_add(total, part);
#elif RX_MUTANT == 4
        if (segment == 1 && segments > 2)
            pending = part;
        else if (segment == 2)
            total = rx_add(rx_add(total, part), pending);
        else
            total = rx_add(total, part);
#elif RX_MUTANT == 5
        total = T::load(T::store(rx_add(total, part)));
#else
        (void)segment;
        (void)segments;
        total = rx_add(total, part);
#endif
    }
};

// One 256-element segment per warp (32 columns) or quarter warp (8 columns).
// Each 128-element staging pass carries the same ascending accumulator.
template <class T, u32 Cols, class Weight>
RX_DEVICE float rx_qmv(const typename T::bits *a, i64 stride, Weight weight, u32 n0, u32 n, u32 k) {
    constexpr u32 chunk = 128;
    constexpr u32 slots_max = 256 / Cols;
    __shared__ float shared[slots_max][chunk];
    const u32 t = threadIdx.x, lane = t % Cols, slot = t / Cols;
    const u32 slots = blockDim.x / Cols, col = n0 + lane;
    const u32 segments = k / RX_QSEG + (k % RX_QSEG != 0);
    RxFold<T> fold;
#if RX_MUTANT == 6
    float carry = 0.0f;
#endif
    for (u32 first = 0; first < segments; first += slots) {
        const u32 segment = first + slot;
        const u64 k0 = u64(segment) * RX_QSEG;
        const u32 len = segment < segments ? rx_imin(k - u32(k0), RX_QSEG) : 0u;
        float part = 0.0f;
#if RX_MUTANT == 6
        part = carry;
#endif
        for (u32 start = 0; start < RX_QSEG; start += chunk) {
            for (u32 e = lane; e < chunk; e += Cols) {
                if (start + e < len) shared[slot][e] = T::load(a[i64(k0 + start + e) * stride]);
            }
            __syncwarp(RX_WARP_MASK);
            if (col < n && start < len) {
                const u32 count = rx_imin(len - start, chunk);
                for (u32 e = 0; e < count; ++e) {
                    part = rx_fma(shared[slot][e], weight(col, u32(k0) + start + e), part);
                }
            }
            __syncwarp(RX_WARP_MASK);
        }
#if RX_MUTANT == 6
        carry = part;
#endif
        shared[slot][lane] = part;
        __syncthreads();
        if (slot == 0) {
            const u32 live = rx_imin(slots, segments - first);
            for (u32 j = 0; j < live; ++j) {
                const u32 index = RX_MUTANT == 1 ? live - 1u - j : j;
                fold.push(shared[index][lane], first + j, segments);
            }
        }
        __syncthreads();
    }
    return k == 0 ? 0.0f : fold.total;
}
