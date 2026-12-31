#pragma once
#include "dtype.cuh"

// Block-H64 Stage-1 TurboQuant KV cache (Tier T2 Exact, docs/FP_CONTRACT_TQ4.md).
// Twin of crates/reference/src/tq4.rs (`0-ULP` via `to_bits()`).

// Must match `kernels::KvTq4Params::to_bytes` (120 B, all `u64` fields first).
struct RxKvTq4Params {
    u64 qs_hs;
    u64 meta_hs;
    u64 k_q8_hs;
    u64 src_hs;
    u32 b, h, hkv, tq, d;
    u32 offset, tk, i0, c, r0;
    u32 kv_source_layer, is_v, inverse;
    u32 num_blocks, block_size, max_blocks;
    u32 start_pos, n_write_blks;
    u32 k_q8_row_len, group;
    float scale;
    u32 _pad;
};

static_assert(sizeof(RxKvTq4Params) == 120 && alignof(RxKvTq4Params) == 8);
static_assert(__builtin_offsetof(RxKvTq4Params, b) == 32);
static_assert(__builtin_offsetof(RxKvTq4Params, group) == 108);
static_assert(__builtin_offsetof(RxKvTq4Params, scale) == 112);
static_assert(__builtin_offsetof(RxKvTq4Params, _pad) == 116);

struct RxTq4Vec {
    float x, y, z, w;
    RX_DEVICE RxTq4Vec() = default;
    RX_DEVICE explicit RxTq4Vec(float a) : x(a), y(a), z(a), w(a) {}
    RX_DEVICE RxTq4Vec(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
RX_DEVICE RxTq4Vec operator+(RxTq4Vec a, RxTq4Vec b) {
    return {rx_add(a.x, b.x), rx_add(a.y, b.y), rx_add(a.z, b.z), rx_add(a.w, b.w)};
}
RX_DEVICE RxTq4Vec operator-(RxTq4Vec a, RxTq4Vec b) {
    return {rx_sub(a.x, b.x), rx_sub(a.y, b.y), rx_sub(a.z, b.z), rx_sub(a.w, b.w)};
}
RX_DEVICE RxTq4Vec operator*(RxTq4Vec a, float b) {
    return {rx_mul(a.x, b), rx_mul(a.y, b), rx_mul(a.z, b), rx_mul(a.w, b)};
}
RX_DEVICE RxTq4Vec tq4_shuffle16(u32 hmask, RxTq4Vec v, int m) {
    return {__shfl_xor_sync(hmask, v.x, m, 16), __shfl_xor_sync(hmask, v.y, m, 16), __shfl_xor_sync(hmask, v.z, m, 16),
            __shfl_xor_sync(hmask, v.w, m, 16)};
}

template <bool Paged>
RX_DEVICE u32 tq4_visible(const RxKvTq4Params &p, u32 batch, u32 i, const u32 *seq, const u32 *off) {
    if constexpr (Paged) return u32(rx_imin(u64(off[batch]) + i + 1u, u64(rx_imin(seq[batch], p.tk))));
    return u32(rx_imin(u64(p.offset) + i + 1u, u64(p.tk)));
}

// Pinned Beta(31.5, 31.5) 16-level symmetric Lloyd-Max LUT (never derive T from C).
__device__ __constant__ u32 TQ4_C_BITS[16] = {
    0xbea95e22u, 0xbe817de8u, 0xbe4ba0f2u, 0xbe1ea4ccu, 0xbdee909bu, 0xbda686c9u, 0xbd44f9cbu, 0xbc82689cu,
    0x3c82689cu, 0x3d44f9cbu, 0x3da686c9u, 0x3dee909bu, 0x3e1ea4ccu, 0x3e4ba0f2u, 0x3e817de8u, 0x3ea95e22u,
};
__device__ __constant__ u32 TQ4_T_BITS[7] = {
    0x3d03170cu, 0x3d8481d7u, 0x3dca8bb2u, 0x3e0af68du, 0x3e3522dfu, 0x3e674e61u, 0x3e956e05u,
};

constexpr float TQ4_ZERO_NORM_EPS = 1e-30f;
constexpr float TQ4_H64_SCALE = 0.125f;
constexpr u16 TQ4_CANONICAL_NAN_F16 = 0x7e00u;

RX_DEVICE u64 tq4_splitmix64(u64 key) {
    u64 z = key + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

RX_DEVICE u64 tq4_sign_mask(u32 layer, u32 kv_head, u32 blk64, u32 is_v) {
    u64 key = (u64(layer) << 32) | ((u64(kv_head) & 0xffffull) << 16) | ((u64(blk64) & 0x7fffull) << 1) | u64(is_v & 1u);
    return tq4_splitmix64(key);
}

// Pure bit-31 sign XOR (no flush). Lane `sub` owns dims `4*sub .. +3`.
RX_DEVICE RxTq4Vec tq4_apply_signs4(RxTq4Vec v, u64 mask, u32 sub) {
    u32 bits4 = u32((mask >> (4u * sub)) & 0xfull);
    v.x = rx_as<float>(rx_as<u32>(v.x) ^ ((bits4 & 1u) << 31));
    v.y = rx_as<float>(rx_as<u32>(v.y) ^ (((bits4 >> 1) & 1u) << 31));
    v.z = rx_as<float>(rx_as<u32>(v.z) ^ (((bits4 >> 2) & 1u) << 31));
    v.w = rx_as<float>(rx_as<u32>(v.w) ^ (((bits4 >> 3) & 1u) << 31));
    return v;
}

// 16-lane x RxTq4Vec Block-H64 butterfly (`0.125 * H_64`), 0 B SRAM, 0 barriers.
// Upper FxHalf of each butterfly stage computes `peer - v` (never `v - peer`, preserving H^T == H).
RX_DEVICE RxTq4Vec tq4_h64_butterfly(RxTq4Vec v, u32 sub) {
    float a0 = rx_add(v.x, v.y);
    float a1 = rx_sub(v.x, v.y);
    float a2 = rx_add(v.z, v.w);
    float a3 = rx_sub(v.z, v.w);
    v = RxTq4Vec(rx_add(a0, a2), rx_add(a1, a3), rx_sub(a0, a2), rx_sub(a1, a3));
    const u32 lt = threadIdx.x;
    const u32 hmask = (lt & 16u) ? 0xffff0000u : 0x0000ffffu;
    RxTq4Vec peer;
    peer = tq4_shuffle16(hmask, v, 1);
    v = ((sub & 1u) != 0u) ? (peer - v) : (v + peer);
    peer = tq4_shuffle16(hmask, v, 2);
    v = ((sub & 2u) != 0u) ? (peer - v) : (v + peer);
    peer = tq4_shuffle16(hmask, v, 4);
    v = ((sub & 4u) != 0u) ? (peer - v) : (v + peer);
    peer = tq4_shuffle16(hmask, v, 8);
    v = ((sub & 8u) != 0u) ? (peer - v) : (v + peer);
    return v * TQ4_H64_SCALE;
}

RX_DEVICE RxTq4Vec tq4_h64_forward(RxTq4Vec v, u64 mask, u32 sub) {
    return tq4_h64_butterfly(tq4_apply_signs4(v, mask, sub), sub);
}

RX_DEVICE RxTq4Vec tq4_h64_inverse(RxTq4Vec v, u64 mask, u32 sub) {
    return tq4_apply_signs4(tq4_h64_butterfly(v, sub), mask, sub);
}

// Write-only balanced fold tree (`t2_pairwise_dot4` + 16-lane butterfly sum; never `simd_sum`).
RX_DEVICE float tq4_pairwise_dot4(RxTq4Vec a, RxTq4Vec b) {
    float p0 = rx_mul(a.x, b.x);
    float p1 = rx_mul(a.y, b.y);
    float p2 = rx_mul(a.z, b.z);
    float p3 = rx_mul(a.w, b.w);
    return rx_add((rx_add(p0, p1)), (rx_add(p2, p3)));
}

RX_DEVICE float tq4_sub_sum16(float t) {
    const u32 lt = threadIdx.x;
    const u32 hmask = (lt & 16u) ? 0xffff0000u : 0x0000ffffu;
    t = rx_add(t, __shfl_xor_sync(hmask, t, 1, 16));
    t = rx_add(t, __shfl_xor_sync(hmask, t, 2, 16));
    t = rx_add(t, __shfl_xor_sync(hmask, t, 4, 16));
    t = rx_add(t, __shfl_xor_sync(hmask, t, 8, 16));
    return t;
}

// 3-step branchless Lloyd-Max quantiser: ties `a >= T[i]` -> upper bin; strict `u < 0.0f` (-0 -> 8).
RX_DEVICE u32 tq4_quantize_scalar(float u) {
    u = rx_flush(u);
    float a = rx_abs(u);
    u32 idx = (a >= rx_as<float>(TQ4_T_BITS[3])) ? 4u : 0u;
    idx += (a >= rx_as<float>(TQ4_T_BITS[idx + 1u])) ? 2u : 0u;
    idx += (a >= rx_as<float>(TQ4_T_BITS[idx])) ? 1u : 0u;
    return (u < 0.0f) ? (7u - idx) : (8u + idx);
}

// Encode one 64-dim block across 16 active lanes (`sub in 0..15`), returning `(q16, meta_bits)`.
RX_DEVICE void tq4_encode_block(RxTq4Vec x4, u64 mask, u32 sub, u16 &q16, u16 &meta_bits) {
    const RxTq4Vec rx = tq4_h64_forward(x4, mask, sub);
    const float sq = tq4_sub_sum16(tq4_pairwise_dot4(rx, rx));
    q16 = 0u;
    meta_bits = 0x0000u;
    if (!rx_isfinite(sq)) {
        meta_bits = TQ4_CANONICAL_NAN_F16;
        return;
    }
    if (sq <= TQ4_ZERO_NORM_EPS) {
        return;
    }
    const float inv_norm = rx_div(1.0f, rx_sqrt(sq));
    const u32 q0 = tq4_quantize_scalar(rx_mul(rx.x, inv_norm));
    const u32 q1 = tq4_quantize_scalar(rx_mul(rx.y, inv_norm));
    const u32 q2 = tq4_quantize_scalar(rx_mul(rx.z, inv_norm));
    const u32 q3 = tq4_quantize_scalar(rx_mul(rx.w, inv_norm));
    const RxTq4Vec c4 = RxTq4Vec(rx_as<float>(TQ4_C_BITS[q0]), rx_as<float>(TQ4_C_BITS[q1]),
                                 rx_as<float>(TQ4_C_BITS[q2]), rx_as<float>(TQ4_C_BITS[q3]));
    const float num = tq4_sub_sum16(tq4_pairwise_dot4(rx, c4));
    const float den = tq4_sub_sum16(tq4_pairwise_dot4(c4, c4));
    if (den <= TQ4_ZERO_NORM_EPS || num == 0.0f) {
        return;
    }
    const float denom = (den > TQ4_ZERO_NORM_EPS) ? den : TQ4_ZERO_NORM_EPS;
    const float sigma = rx_div(num, denom);
    if (!rx_isfinite(sigma) || rx_abs(sigma) >= 65520.0f) {
        meta_bits = TQ4_CANONICAL_NAN_F16;
        return;
    }
    q16 = u16(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
    meta_bits = rx_f32_to_f16(sigma);
}

template <typename T> RX_DEVICE float tq4_round(float x) { return T::load(T::store(x)); }

template <typename T> RX_DEVICE void tq4_q8_param(const u32 *row, u32 vw, u32 g, float &s, float &b) {
    if (sizeof(typename T::bits) == 4) {
        s = T::load(typename T::bits(row[vw + 2u * g]));
        b = T::load(typename T::bits(row[vw + 2u * g + 1u]));
    } else {
        u32 w = row[vw + g];
        s = T::load(typename T::bits(w & 0xffffu));
        b = T::load(typename T::bits(w >> 16));
    }
}
