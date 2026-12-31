#pragma once
#include "dtype.cuh"
#include "reduce.cuh"
#include "math.cuh"

// Must match `kernels::AttnParams::to_bytes`.
#define RX_ATTN_MAX_D 512u
struct RxAttnParams {
    u32 b, h, hkv, tq, tk, d, offset, window, masked;
    float scale; // already rounded to the dtype on the host
    u32 kv_hs;   // elements between KV heads (>= tk * d: K/V may be views of a cache buffer)
};

static_assert(sizeof(RxAttnParams) == 44 && __builtin_offsetof(RxAttnParams, scale) == 36);

template <typename T> RX_DEVICE float rx_round(float x) { return T::load(T::store(x)); }

RX_DEVICE bool rx_attn_visible(u32 i, u32 j, const RxAttnParams &P) {
    if (P.masked == 1u) {
        u64 pos = u64(P.offset) + i;
        return j <= pos && (P.window == 0u || pos - j < P.window);
    }
    // P.masked == 2u: symmetric bidirectional sliding window |i - j| <= P.window
    u32 dist = (i >= j) ? (i - j) : (j - i);
    return dist <= P.window;
}

template <typename T, typename KV>
RX_DEVICE float rx_attn_score(const typename T::bits *q, const typename KV::bits *k, u32 j, u32 i,
                              const RxAttnParams &P) {
    float acc = 0.0f;
    for (u32 dd = 0; dd < P.d; ++dd)
        acc = rx_fma(T::load(q[dd]), KV::load(k[u64(j) * P.d + dd]), acc);
    float s = rx_round<T>(acc);
    s = rx_round<T>(rx_mul(s, P.scale));
    if (P.masked != 0u) {
        bool vis = rx_attn_visible(i, j, P);
        s = rx_round<T>(rx_add(s, (vis ? 0.0f : -rx_inf())));
    }
    return s;
}
