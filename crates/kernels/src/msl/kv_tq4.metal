// Block-H64 Stage-1 TurboQuant KV cache (Tier T2 Exact, docs/FP_CONTRACT_TQ4.md).
// Twin of crates/reference/src/tq4.rs (`0-ULP` via `to_bits()`).
// Compiled under msl/prelude.metal (`math_mode(safe)`, `contract(off)`).
// Bare `sqrt` and `/` only; every buffer offset is `ulong`.

// Must match `kernels::KvTq4Params::to_bytes` (120 B, all `ulong` fields first).
struct RxKvTq4Params {
    ulong qs_hs;
    ulong meta_hs;
    ulong k_q8_hs;
    ulong src_hs;
    uint b, h, hkv, tq, d;
    uint offset, tk, i0, c, r0;
    uint kv_source_layer, is_v, inverse;
    uint num_blocks, block_size, max_blocks;
    uint start_pos, n_write_blks;
    uint k_q8_row_len, group;
    float scale;
    uint _pad;
};

// Pinned Beta(31.5, 31.5) 16-level symmetric Lloyd-Max LUT (never derive T from C).
constant uint TQ4_C_BITS[16] = {
    0xbea95e22u, 0xbe817de8u, 0xbe4ba0f2u, 0xbe1ea4ccu,
    0xbdee909bu, 0xbda686c9u, 0xbd44f9cbu, 0xbc82689cu,
    0x3c82689cu, 0x3d44f9cbu, 0x3da686c9u, 0x3dee909bu,
    0x3e1ea4ccu, 0x3e4ba0f2u, 0x3e817de8u, 0x3ea95e22u,
};
constant uint TQ4_T_BITS[7] = {
    0x3d03170cu, 0x3d8481d7u, 0x3dca8bb2u, 0x3e0af68du,
    0x3e3522dfu, 0x3e674e61u, 0x3e956e05u,
};

constant constexpr float TQ4_ZERO_NORM_EPS = 1e-30f;
constant constexpr float TQ4_H64_SCALE = 0.125f;
constant constexpr ushort TQ4_CANONICAL_NAN_F16 = 0x7e00u;

static inline ulong tq4_splitmix64(ulong key) {
    ulong z = key + 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

static inline ulong tq4_sign_mask(uint layer, uint kv_head, uint blk64, uint is_v) {
    ulong key = (ulong(layer) << 32)
              | ((ulong(kv_head) & 0xfffful) << 16)
              | ((ulong(blk64) & 0x7ffful) << 1)
              | ulong(is_v & 1u);
    return tq4_splitmix64(key);
}

// Pure bit-31 sign XOR (no flush). Lane `sub` owns dims `4*sub .. +3`.
static inline float4 tq4_apply_signs4(float4 v, ulong mask, uint sub) {
    uint bits4 = uint((mask >> (4u * sub)) & 0xful);
    v.x = as_type<float>(as_type<uint>(v.x) ^ ((bits4 & 1u) << 31));
    v.y = as_type<float>(as_type<uint>(v.y) ^ (((bits4 >> 1) & 1u) << 31));
    v.z = as_type<float>(as_type<uint>(v.z) ^ (((bits4 >> 2) & 1u) << 31));
    v.w = as_type<float>(as_type<uint>(v.w) ^ (((bits4 >> 3) & 1u) << 31));
    return v;
}

// 16-lane x float4 Block-H64 butterfly (`0.125 * H_64`), 0 B SRAM, 0 barriers.
// Upper half of each butterfly stage computes `peer - v` (never `v - peer`, preserving H^T == H).
static inline float4 tq4_h64_butterfly(float4 v, uint sub) {
    float a0 = v.x + v.y;
    float a1 = v.x - v.y;
    float a2 = v.z + v.w;
    float a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    float4 peer;
    peer = simd_shuffle_xor(v, 1); v = ((sub & 1u) != 0u) ? (peer - v) : (v + peer);
    peer = simd_shuffle_xor(v, 2); v = ((sub & 2u) != 0u) ? (peer - v) : (v + peer);
    peer = simd_shuffle_xor(v, 4); v = ((sub & 4u) != 0u) ? (peer - v) : (v + peer);
    peer = simd_shuffle_xor(v, 8); v = ((sub & 8u) != 0u) ? (peer - v) : (v + peer);
    return v * TQ4_H64_SCALE;
}

static inline float4 tq4_h64_forward(float4 v, ulong mask, uint sub) {
    return tq4_h64_butterfly(tq4_apply_signs4(v, mask, sub), sub);
}

static inline float4 tq4_h64_inverse(float4 v, ulong mask, uint sub) {
    return tq4_apply_signs4(tq4_h64_butterfly(v, sub), mask, sub);
}

// Write-only balanced fold tree (`t2_pairwise_dot4` + 16-lane butterfly sum; never `simd_sum`).
static inline float tq4_pairwise_dot4(float4 a, float4 b) {
    float p0 = a.x * b.x;
    float p1 = a.y * b.y;
    float p2 = a.z * b.z;
    float p3 = a.w * b.w;
    return (p0 + p1) + (p2 + p3);
}

static inline float tq4_sub_sum16(float t) {
    t = t + simd_shuffle_xor(t, 1);
    t = t + simd_shuffle_xor(t, 2);
    t = t + simd_shuffle_xor(t, 4);
    t = t + simd_shuffle_xor(t, 8);
    return t;
}

// 3-step branchless Lloyd-Max quantiser: ties `a >= T[i]` -> upper bin; strict `u < 0.0f` (-0 -> 8).
static inline uint tq4_quantize_scalar(float u) {
    float a = fabs(u);
    uint idx = (a >= as_type<float>(TQ4_T_BITS[3])) ? 4u : 0u;
    idx += (a >= as_type<float>(TQ4_T_BITS[idx + 1u])) ? 2u : 0u;
    idx += (a >= as_type<float>(TQ4_T_BITS[idx])) ? 1u : 0u;
    return (u < 0.0f) ? (7u - idx) : (8u + idx);
}

// Encode one 64-dim block across 16 active lanes (`sub in 0..15`), returning `(q16, meta_bits)`.
static inline void tq4_encode_block(float4 x4, ulong mask, uint sub, thread ushort& q16, thread ushort& meta_bits) {
    const float4 rx = tq4_h64_forward(x4, mask, sub);
    const float sq = tq4_sub_sum16(tq4_pairwise_dot4(rx, rx));
    q16 = 0u;
    meta_bits = 0x0000u;
    if (!isfinite(sq)) {
        meta_bits = TQ4_CANONICAL_NAN_F16;
        return;
    }
    if (sq <= TQ4_ZERO_NORM_EPS) {
        return;
    }
    const float inv_norm = 1.0f / sqrt(sq);
    const uint q0 = tq4_quantize_scalar(rx.x * inv_norm);
    const uint q1 = tq4_quantize_scalar(rx.y * inv_norm);
    const uint q2 = tq4_quantize_scalar(rx.z * inv_norm);
    const uint q3 = tq4_quantize_scalar(rx.w * inv_norm);
    const float4 c4 = float4(
        as_type<float>(TQ4_C_BITS[q0]),
        as_type<float>(TQ4_C_BITS[q1]),
        as_type<float>(TQ4_C_BITS[q2]),
        as_type<float>(TQ4_C_BITS[q3])
    );
    const float num = tq4_sub_sum16(tq4_pairwise_dot4(rx, c4));
    const float den = tq4_sub_sum16(tq4_pairwise_dot4(c4, c4));
    if (den <= TQ4_ZERO_NORM_EPS || num == 0.0f) {
        return;
    }
    const float denom = (den > TQ4_ZERO_NORM_EPS) ? den : TQ4_ZERO_NORM_EPS;
    const float sigma = num / denom;
    const half h = half(sigma);
    if (!isfinite(float(h))) {
        meta_bits = TQ4_CANONICAL_NAN_F16;
        return;
    }
    q16 = ushort(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
    meta_bits = as_type<ushort>(h);
}

template <typename T>
static inline float tq4_round(float x) { return T::load(T::store(x)); }

template <typename T>
static inline void tq4_q8_param(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    if (sizeof(typename T::bits) == 4) {
        s = T::load(typename T::bits(row[vw + 2u * g]));
        b = T::load(typename T::bits(row[vw + 2u * g + 1u]));
    } else {
        uint w = row[vw + g];
        s = T::load(typename T::bits(w & 0xffffu));
        b = T::load(typename T::bits(w >> 16));
    }
}

// ---- encode / paged_write / decode / rotate (0 B SRAM) --------------------------------------

// Contiguous SoA encode: X [B, Hkv, tq, D] -> Qs [B, Hkv, rows, D/8] + Meta [B, Hkv, rows, D/64],
// writing rows `P.start_pos .. P.start_pos + P.tq`. Uniform 256-thread TGs (16 blocks/TG).
template <typename T>
[[kernel]] void kv_tq4_encode(device const typename T::bits* X    [[buffer(0)]],
                              device uint*                   Qs   [[buffer(1)]],
                              device ushort*                 Meta [[buffer(2)]],
                              constant RxKvTq4Params&        P    [[buffer(3)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint lt [[thread_position_in_threadgroup]]) {
    const uint n_blk = P.d >> 6;
    const ulong total_blks = ulong(P.b) * P.hkv * P.tq * n_blk;
    const ulong blk_global = ulong(tg) * 16ul + ulong(lt >> 4);
    if (blk_global >= total_blks) return;
    const uint sub = lt & 15u;
    const uint blk = uint(blk_global % n_blk);
    const ulong row_id = blk_global / n_blk;
    const uint ti = uint(row_id % P.tq);
    const ulong hd = row_id / P.tq;
    const uint kv_h = uint(hd % P.hkv);
    const ulong src_off = hd * P.src_hs + ulong(ti) * P.d + ulong(blk) * 64ul + ulong(sub) * 4ul;
    const float4 x4 = float4(
        T::load(X[src_off]),
        T::load(X[src_off + 1ul]),
        T::load(X[src_off + 2ul]),
        T::load(X[src_off + 3ul])
    );
    const ulong mask = tq4_sign_mask(P.kv_source_layer, kv_h, blk, P.is_v);
    ushort q16, meta_bits;
    tq4_encode_block(x4, mask, sub, q16, meta_bits);
    const ulong dst_row = ulong(P.start_pos) + ti;
    const ulong qs_off = hd * P.qs_hs + dst_row * (ulong(n_blk) * 8ul) + ulong(blk) * 8ul;
    reinterpret_cast<device ushort*>(Qs + qs_off)[sub] = q16;
    if (sub == 0u) {
        const ulong meta_off = hd * P.meta_hs + dst_row * ulong(n_blk) + ulong(blk);
        Meta[meta_off] = meta_bits;
    }
}

// Fused paged SoA encode + scatter write: X [1, Hkv, tq, D] -> PoolQs + PoolMeta via BlockIds.
// Uniform 256-thread TGs (16 blocks/TG), 0 B SRAM.
template <typename T>
[[kernel]] void kv_tq4_paged_write(device const typename T::bits* X        [[buffer(0)]],
                                   device const uint*             BlockIds [[buffer(1)]],
                                   device uint*                   PoolQs   [[buffer(2)]],
                                   device ushort*                 PoolMeta [[buffer(3)]],
                                   constant RxKvTq4Params&        P        [[buffer(4)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   uint lt [[thread_position_in_threadgroup]]) {
    const uint n_blk = P.d >> 6;
    const ulong total_blks = ulong(P.hkv) * P.tq * n_blk;
    const ulong blk_global = ulong(tg) * 16ul + ulong(lt >> 4);
    if (blk_global >= total_blks || P.block_size == 0u) return;
    const uint sub = lt & 15u;
    const uint blk = uint(blk_global % n_blk);
    const ulong row_id = blk_global / n_blk;
    const uint ti = uint(row_id % P.tq);
    const uint kv_h = uint(row_id / P.tq);
    const uint pos = P.start_pos + ti;
    const uint first_blk = P.start_pos / P.block_size;
    const uint rel_blk = pos / P.block_size - first_blk;
    if (rel_blk >= P.n_write_blks) return;
    const uint phys = BlockIds[rel_blk];
    if (phys >= P.num_blocks) return;
    const ulong src_off = ulong(kv_h) * P.src_hs + ulong(ti) * P.d + ulong(blk) * 64ul + ulong(sub) * 4ul;
    const float4 x4 = float4(
        T::load(X[src_off]),
        T::load(X[src_off + 1ul]),
        T::load(X[src_off + 2ul]),
        T::load(X[src_off + 3ul])
    );
    const ulong mask = tq4_sign_mask(P.kv_source_layer, kv_h, blk, P.is_v);
    ushort q16, meta_bits;
    tq4_encode_block(x4, mask, sub, q16, meta_bits);
    const uint in_blk = pos % P.block_size;
    const ulong slot = (ulong(phys) * P.hkv + kv_h) * P.block_size + in_blk;
    const ulong qs_off = slot * (ulong(n_blk) * 8ul) + ulong(blk) * 8ul;
    reinterpret_cast<device ushort*>(PoolQs + qs_off)[sub] = q16;
    if (sub == 0u) {
        PoolMeta[slot * ulong(n_blk) + ulong(blk)] = meta_bits;
    }
}

// Decode SoA (Qs, Meta) [B, Hkv, tk, D/8 + D/64] -> rotated-space Y [B, Hkv, tk, D].
template <typename T>
[[kernel]] void kv_tq4_decode(device const uint*       Qs   [[buffer(0)]],
                              device const ushort*     Meta [[buffer(1)]],
                              device typename T::bits* Y    [[buffer(2)]],
                              constant RxKvTq4Params&  P    [[buffer(3)]],
                              uint3 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, j = gid.y, hd = gid.z;
    if (dd >= P.d || j >= P.tk || hd >= P.b * P.hkv) return;
    const uint n_blk = P.d >> 6;
    const uint blk = dd >> 6;
    const uint qs_w = dd >> 3;
    const uint sh = (dd & 7u) * 4u;
    const ulong qs_off = ulong(hd) * P.qs_hs + ulong(j) * (ulong(n_blk) * 8ul) + ulong(qs_w);
    const ulong meta_off = ulong(hd) * P.meta_hs + ulong(j) * ulong(n_blk) + ulong(blk);
    const uint qn = (Qs[qs_off] >> sh) & 0xfu;
    const float scale = rx_f16_to_f32(Meta[meta_off]);
    const float v = canon(scale * as_type<float>(TQ4_C_BITS[qn]));
    Y[(ulong(hd) * P.tk + ulong(j)) * P.d + ulong(dd)] = T::store(v);
}

// Forward (`P.inverse == 0`) or inverse (`P.inverse == 1`) Block-H64 rotation on [B, H, tq, D].
// Uses `kv_h = hh / (P.h / P.hkv)`. Uniform 256-thread TGs (16 blocks/TG), 0 B SRAM.
template <typename T>
[[kernel]] void kv_tq4_rotate(device const typename T::bits* X [[buffer(0)]],
                              device typename T::bits*       Y [[buffer(1)]],
                              constant RxKvTq4Params&        P [[buffer(2)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint lt [[thread_position_in_threadgroup]]) {
    const uint n_blk = P.d >> 6;
    const ulong total_blks = ulong(P.b) * P.h * P.tq * n_blk;
    const ulong blk_global = ulong(tg) * 16ul + ulong(lt >> 4);
    if (blk_global >= total_blks) return;
    const uint sub = lt & 15u;
    const uint blk = uint(blk_global % n_blk);
    const ulong row = blk_global / n_blk;
    const uint hh = uint((row / P.tq) % P.h);
    const uint kv_h = hh / (P.h / P.hkv);
    const ulong base = row * P.d + ulong(blk) * 64ul + ulong(sub) * 4ul;
    const float4 x4 = float4(
        T::load(X[base]),
        T::load(X[base + 1ul]),
        T::load(X[base + 2ul]),
        T::load(X[base + 3ul])
    );
    const ulong mask = tq4_sign_mask(P.kv_source_layer, kv_h, blk, P.is_v);
    const float4 y4 = (P.inverse != 0u) ? tq4_h64_inverse(x4, mask, sub) : tq4_h64_forward(x4, mask, sub);
    Y[base] = T::store(y4.x);
    Y[base + 1ul] = T::store(y4.y);
    Y[base + 2ul] = T::store(y4.z);
    Y[base + 3ul] = T::store(y4.w);
}

// ---- T2 Exact attention (contiguous & paged, Tq4 & TqK8V4) ----------------------------------

// Stage 1: scores Sc[y, l] = R(R(R(dot_chain(q_eff, k_j)) * scale) + 0).
// Uniform 256-thread TGs: `tg.x = key chunk`, `tg.y = pass row y`.
// For `K_Q8 == false` (`Tq4`), rotates Q in f32 into `qs[512]` (2 KiB SRAM, 0 extra dispatches).
// For `K_Q8 == true` (`TqK8V4`), loads unrotated Q into `qs[512]` and reads Q8 keys verbatim.
template <typename T, bool PAGED, bool K_Q8>
[[kernel]] void kv_tq4_scores_impl(device const typename T::bits* Q          [[buffer(0)]],
                                   device const uint*             KQs        [[buffer(1)]],
                                   device const ushort*           KMeta      [[buffer(2)]],
                                   device typename T::bits*       Sc         [[buffer(3)]],
                                   constant RxKvTq4Params&        P          [[buffer(4)]],
                                   device const uint*             BlockTable [[buffer(5)]],
                                   device const uint*             SeqLens    [[buffer(6)]],
                                   device const uint*             Offsets    [[buffer(7)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup float qs[512];
    if (P.d > 512u || (PAGED && P.block_size == 0u)) return;
    const uint r = P.r0 + tg.y;
    const uint il = r % P.c;
    const uint hh = (r / P.c) % P.h;
    const uint bb = r / (P.c * P.h);
    if (bb >= P.b) return;
    const uint i = P.i0 + il;
    const uint hk = hh / (P.h / P.hkv);
    const ulong qrow = (ulong(bb) * P.h + hh) * P.tq + i;
    const uint n_blk = P.d >> 6;
    if (!K_Q8) {
        const uint blk = lt.x >> 4;
        const uint sub = lt.x & 15u;
        if (blk < n_blk) {
            const ulong qoff = qrow * P.d + ulong(blk) * 64ul + ulong(sub) * 4ul;
            const float4 qv = float4(
                T::load(Q[qoff]),
                T::load(Q[qoff + 1ul]),
                T::load(Q[qoff + 2ul]),
                T::load(Q[qoff + 3ul])
            );
            const ulong mask_k = tq4_sign_mask(P.kv_source_layer, hk, blk, 0u);
            const float4 qr = tq4_h64_forward(qv, mask_k, sub);
            const uint d0 = blk * 64u + sub * 4u;
            qs[d0] = qr.x;
            qs[d0 + 1u] = qr.y;
            qs[d0 + 2u] = qr.z;
            qs[d0 + 3u] = qr.w;
        }
    } else {
        for (uint dd = lt.x; dd < P.d; dd += RX_TG) {
            qs[dd] = T::load(Q[qrow * P.d + dd]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint l = tg.x * RX_TG + lt.x;
    const uint vis_n = PAGED ? min(min(Offsets[bb] + i + 1u, SeqLens[bb]), P.tk)
                             : min(P.offset + i + 1u, P.tk);
    if (l >= vis_n) return;
    ulong k_qs_off = 0ul;
    ulong k_meta_off = 0ul;
    if (PAGED) {
        const uint blk_idx = l / P.block_size;
        const uint in_blk = l % P.block_size;
        if (blk_idx >= P.max_blocks) {
            Sc[ulong(tg.y) * P.tk + ulong(l)] = T::store(-INFINITY);
            return;
        }
        const uint phys = BlockTable[ulong(bb) * P.max_blocks + blk_idx];
        if (phys >= P.num_blocks) {
            Sc[ulong(tg.y) * P.tk + ulong(l)] = T::store(-INFINITY);
            return;
        }
        const ulong slot = (ulong(phys) * P.hkv + hk) * P.block_size + in_blk;
        k_qs_off = slot * ulong(K_Q8 ? P.k_q8_row_len : (n_blk * 8u));
        k_meta_off = slot * ulong(n_blk);
    } else {
        const ulong hd = ulong(bb) * P.hkv + hk;
        k_qs_off = hd * (K_Q8 ? P.k_q8_hs : P.qs_hs) + ulong(l) * ulong(K_Q8 ? P.k_q8_row_len : (n_blk * 8u));
        k_meta_off = hd * P.meta_hs + ulong(l) * ulong(n_blk);
    }
    float acc = 0.0f;
    if (!K_Q8) {
        device const uint* krow = KQs + k_qs_off;
        device const ushort* mrow = KMeta + k_meta_off;
        for (uint blk = 0u; blk < n_blk; ++blk) {
            const float scale = rx_f16_to_f32(mrow[blk]);
            for (uint w = 0u; w < 8u; ++w) {
                const uint word = krow[blk * 8u + w];
                const uint d0 = blk * 64u + w * 8u;
                for (uint u = 0u; u < 8u; ++u) {
                    const uint qn = (word >> (u * 4u)) & 0xfu;
                    const float kv = canon(scale * as_type<float>(TQ4_C_BITS[qn]));
                    acc = fma(qs[d0 + u], kv, acc);
                }
            }
        }
    } else {
        device const uint* krow = KQs + k_qs_off;
        const uint vw = P.d >> 2;
        for (uint g = 0u; g < P.d / P.group; ++g) {
            float s, b;
            tq4_q8_param<T>(krow, vw, g, s, b);
            for (uint w = (g * P.group) >> 2; w < ((g + 1u) * P.group) >> 2; ++w) {
                const uint word = krow[w];
                for (uint u = 0u; u < 4u; ++u) {
                    const float kv = tq4_round<T>(fma(s, float((word >> (u * 8u)) & 0xffu), b));
                    acc = fma(qs[w * 4u + u], kv, acc);
                }
            }
        }
    }
    float sc = tq4_round<T>(acc);
    sc = tq4_round<T>(sc * P.scale);
    sc = tq4_round<T>(sc + 0.0f);
    Sc[ulong(tg.y) * P.tk + ulong(l)] = T::store(sc);
}

// Stage 2: exact position-slot softmax over `0 .. vis_n` (`RX_TG = 256`).
template <typename T, bool PAGED>
[[kernel]] void kv_tq4_softmax_impl(device typename T::bits* Sc      [[buffer(0)]],
                                    constant RxKvTq4Params&  P       [[buffer(1)]],
                                    device const uint*       SeqLens [[buffer(2)]],
                                    device const uint*       Offsets [[buffer(3)]],
                                    uint y    [[threadgroup_position_in_grid]],
                                    uint t    [[thread_position_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    const uint r = P.r0 + y;
    const uint il = r % P.c;
    const uint bb = r / (P.c * P.h);
    if (bb >= P.b) return;
    const uint vis_n = PAGED ? min(min(Offsets[bb] + P.i0 + il + 1u, SeqLens[bb]), P.tk)
                             : min(P.offset + P.i0 + il + 1u, P.tk);
    device typename T::bits* s_row = Sc + ulong(y) * P.tk;
    float m = -INFINITY;
    for (uint l = t; l < vis_n; l += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[l])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint l = t; l < vis_n; l += RX_TG) s = s + rx_exp(T::load(s_row[l]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint l = t; l < vis_n; l += RX_TG) s_row[l] = T::store(rx_exp(T::load(s_row[l]) - m) / s);
}

// Stage 3: P.V exact sequential FMA chain over SoA TQ4 V + fused `R_V^T` inverse rotation in f32
// before `T::store`. Shared by `Tq4` and `TqK8V4`. Uniform 256-thread TGs (16 blocks/TG), 0 B SRAM.
template <typename T, bool PAGED>
[[kernel]] void kv_tq4_pv_impl(device const typename T::bits* Sc         [[buffer(0)]],
                               device const uint*             VQs        [[buffer(1)]],
                               device const ushort*           VMeta      [[buffer(2)]],
                               device typename T::bits*       O          [[buffer(3)]],
                               constant RxKvTq4Params&        P          [[buffer(4)]],
                               device const uint*             BlockTable [[buffer(5)]],
                               device const uint*             SeqLens    [[buffer(6)]],
                               device const uint*             Offsets    [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint2 lt [[thread_position_in_threadgroup]]) {
    const uint n_blk = P.d >> 6;
    const uint blk = tg.x * 16u + (lt.x >> 4);
    const uint y = tg.y;
    const uint r = P.r0 + y;
    const uint il = r % P.c;
    const uint hh = (r / P.c) % P.h;
    const uint bb = r / (P.c * P.h);
    if (blk >= n_blk || bb >= P.b) return;
    const uint sub = lt.x & 15u;
    const uint i = P.i0 + il;
    const uint hk = hh / (P.h / P.hkv);
    const ulong qrow = (ulong(bb) * P.h + hh) * P.tq + i;
    const uint vis_n = PAGED ? min(min(Offsets[bb] + i + 1u, SeqLens[bb]), P.tk)
                             : min(P.offset + i + 1u, P.tk);
    device const typename T::bits* p = Sc + ulong(y) * P.tk;
    float4 acc = float4(0.0f);
    if (!PAGED) {
        const ulong hd = ulong(bb) * P.hkv + hk;
        const ulong qs_base = hd * P.qs_hs + ulong(blk) * 8ul;
        const ulong meta_base = hd * P.meta_hs + ulong(blk);
        const ulong qs_row_stride = ulong(n_blk) * 8ul;
        const ulong meta_row_stride = ulong(n_blk);
        for (uint l = 0u; l < vis_n; ++l) {
            const float pl = T::load(p[l]);
            const float scale = rx_f16_to_f32(VMeta[meta_base + ulong(l) * meta_row_stride]);
            const ushort q16 = reinterpret_cast<device const ushort*>(VQs + qs_base + ulong(l) * qs_row_stride)[sub];
            acc.x = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[q16 & 0xfu])), acc.x);
            acc.y = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[(q16 >> 4) & 0xfu])), acc.y);
            acc.z = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[(q16 >> 8) & 0xfu])), acc.z);
            acc.w = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[(q16 >> 12) & 0xfu])), acc.w);
        }
    } else {
        uint j = 0u;
        uint blk_idx = 0u;
        const ulong qs_row_stride = ulong(n_blk) * 8ul;
        const ulong meta_row_stride = ulong(n_blk);
        while (j < vis_n && blk_idx < P.max_blocks) {
            const uint phys = BlockTable[ulong(bb) * P.max_blocks + blk_idx];
            const uint take = min(P.block_size, vis_n - j);
            if (phys < P.num_blocks) {
                const ulong slot0 = (ulong(phys) * P.hkv + hk) * P.block_size;
                const ulong qs_base = slot0 * qs_row_stride + ulong(blk) * 8ul;
                const ulong meta_base = slot0 * meta_row_stride + ulong(blk);
                for (uint u = 0u; u < take; ++u) {
                    const float pl = T::load(p[j + u]);
                    const float scale = rx_f16_to_f32(VMeta[meta_base + ulong(u) * meta_row_stride]);
                    const ushort q16 = reinterpret_cast<device const ushort*>(VQs + qs_base + ulong(u) * qs_row_stride)[sub];
                    acc.x = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[q16 & 0xfu])), acc.x);
                    acc.y = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[(q16 >> 4) & 0xfu])), acc.y);
                    acc.z = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[(q16 >> 8) & 0xfu])), acc.z);
                    acc.w = fma(pl, canon(scale * as_type<float>(TQ4_C_BITS[(q16 >> 12) & 0xfu])), acc.w);
                }
            }
            j += take;
            blk_idx += 1u;
        }
    }
    const ulong mask_v = tq4_sign_mask(P.kv_source_layer, hk, blk, 1u);
    const float4 out4 = tq4_h64_inverse(acc, mask_v, sub);
    const ulong o_base = qrow * P.d + ulong(blk) * 64ul + ulong(sub) * 4ul;
    O[o_base] = T::store(out4.x);
    O[o_base + 1ul] = T::store(out4.y);
    O[o_base + 2ul] = T::store(out4.z);
    O[o_base + 3ul] = T::store(out4.w);
}

#define RX_KV_TQ4_DT(TN, T)                                                                     \
    RX_INSTANTIATE("kv_tq4_encode_" #TN, kv_tq4_encode, T)                                      \
    RX_INSTANTIATE("kv_tq4_paged_write_" #TN, kv_tq4_paged_write, T)                            \
    RX_INSTANTIATE("kv_tq4_decode_" #TN, kv_tq4_decode, T)                                      \
    RX_INSTANTIATE("kv_tq4_rotate_" #TN, kv_tq4_rotate, T)                                      \
    RX_INSTANTIATE("kv_tq4_scores_" #TN, kv_tq4_scores_impl, T, false, false)                   \
    RX_INSTANTIATE("kv_tq4_paged_scores_" #TN, kv_tq4_scores_impl, T, true, false)              \
    RX_INSTANTIATE("kv_tq4_scores_k8_" #TN, kv_tq4_scores_impl, T, false, true)                 \
    RX_INSTANTIATE("kv_tq4_paged_scores_k8_" #TN, kv_tq4_scores_impl, T, true, true)            \
    RX_INSTANTIATE("kv_tq4_softmax_" #TN, kv_tq4_softmax_impl, T, false)                        \
    RX_INSTANTIATE("kv_tq4_paged_softmax_" #TN, kv_tq4_softmax_impl, T, true)                   \
    RX_INSTANTIATE("kv_tq4_pv_" #TN, kv_tq4_pv_impl, T, false)                                  \
    RX_INSTANTIATE("kv_tq4_paged_pv_" #TN, kv_tq4_pv_impl, T, true)

RX_KV_TQ4_DT(f32, RxF32)
RX_KV_TQ4_DT(f16, RxF16)
RX_KV_TQ4_DT(bf16, RxBF16)

kernel void kv_tq4_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0u) y[0] = sizeof(RxKvTq4Params);
}
