#include "kv_tq4_codec.cuh"
#include "reduce.cuh"
#include "math.cuh"
// ---- encode / paged_write / decode / rotate (0 B SRAM) --------------------------------------

// Contiguous SoA encode: X [B, Hkv, tq, D] -> Qs [B, Hkv, rows, D/8] + Meta [B, Hkv, rows, D/64],
// writing rows `P.start_pos .. P.start_pos + P.tq`. Uniform 256-TGs (16 blocks/TG).
#define RX_WRAP_kv_tq4_encode(NAME, T)                                                                                 \
    RX_KERNEL void NAME(const typename T::bits *X, u32 *Qs, u16 *Meta, const RxKvTq4Params P) {                        \
        kv_tq4_encode<T>(X, Qs, Meta, P, blockIdx.x, threadIdx.x);                                                     \
    }
template <typename T>
RX_DEVICE void kv_tq4_encode(const typename T::bits *X, u32 *Qs, u16 *Meta, const RxKvTq4Params &P, u32 tg, u32 lt) {
    const u32 n_blk = P.d >> 6;
    const u64 total_blks = u64(P.b) * P.hkv * P.tq * n_blk;
    const u64 blk_global = u64(tg) * 16ul + u64(lt >> 4);
    if (blk_global >= total_blks) return;
    const u32 sub = lt & 15u;
    const u32 blk = u32(blk_global % n_blk);
    const u64 row_id = blk_global / n_blk;
    const u32 ti = u32(row_id % P.tq);
    const u64 hd = row_id / P.tq;
    const u32 kv_h = u32(hd % P.hkv);
    const u64 src_off = hd * P.src_hs + u64(ti) * P.d + u64(blk) * 64ul + u64(sub) * 4ul;
    const RxTq4Vec x4 =
        RxTq4Vec(T::load(X[src_off]), T::load(X[src_off + 1ul]), T::load(X[src_off + 2ul]), T::load(X[src_off + 3ul]));
    const u64 mask = tq4_sign_mask(P.kv_source_layer, kv_h, blk, P.is_v);
    u16 q16, meta_bits;
    tq4_encode_block(x4, mask, sub, q16, meta_bits);
    const u64 dst_row = u64(P.start_pos) + ti;
    const u64 qs_off = hd * P.qs_hs + dst_row * (u64(n_blk) * 8ul) + u64(blk) * 8ul;
    const u32 peer = __shfl_xor_sync((lt & 16u) ? 0xffff0000u : 0x0000ffffu, u32(q16), 1, 16);
    if ((sub & 1u) == 0u) Qs[qs_off + sub / 2u] = u32(q16) | (peer << 16);
    if (sub == 0u) {
        const u64 meta_off = hd * P.meta_hs + dst_row * u64(n_blk) + u64(blk);
        Meta[meta_off] = meta_bits;
    }
}

// Fused paged SoA encode + scatter write: X [1, Hkv, tq, D] -> PoolQs + PoolMeta via BlockIds.
// Uniform 256-TGs (16 blocks/TG), 0 B SRAM.
#define RX_WRAP_kv_tq4_paged_write(NAME, T)                                                                            \
    RX_KERNEL void NAME(const typename T::bits *X, const u32 *BlockIds, u32 *PoolQs, u16 *PoolMeta,                    \
                        const RxKvTq4Params P) {                                                                       \
        kv_tq4_paged_write<T>(X, BlockIds, PoolQs, PoolMeta, P, blockIdx.x, threadIdx.x);                              \
    }
template <typename T>
RX_DEVICE void kv_tq4_paged_write(const typename T::bits *X, const u32 *BlockIds, u32 *PoolQs, u16 *PoolMeta,
                                  const RxKvTq4Params &P, u32 tg, u32 lt) {
    const u32 n_blk = P.d >> 6;
    const u64 total_blks = u64(P.hkv) * P.tq * n_blk;
    const u64 blk_global = u64(tg) * 16ul + u64(lt >> 4);
    if (blk_global >= total_blks || P.block_size == 0u) return;
    const u32 sub = lt & 15u;
    const u32 blk = u32(blk_global % n_blk);
    const u64 row_id = blk_global / n_blk;
    const u32 ti = u32(row_id % P.tq);
    const u32 kv_h = u32(row_id / P.tq);
    const u64 pos = u64(P.start_pos) + ti;
    const u32 first_blk = P.start_pos / P.block_size;
    const u64 rel_blk = pos / P.block_size - first_blk;
    if (rel_blk >= P.n_write_blks) return;
    const u32 phys = BlockIds[rel_blk];
    if (phys >= P.num_blocks) return;
    const u64 src_off = u64(kv_h) * P.src_hs + u64(ti) * P.d + u64(blk) * 64ul + u64(sub) * 4ul;
    const RxTq4Vec x4 =
        RxTq4Vec(T::load(X[src_off]), T::load(X[src_off + 1ul]), T::load(X[src_off + 2ul]), T::load(X[src_off + 3ul]));
    const u64 mask = tq4_sign_mask(P.kv_source_layer, kv_h, blk, P.is_v);
    u16 q16, meta_bits;
    tq4_encode_block(x4, mask, sub, q16, meta_bits);
    const u32 in_blk = pos % P.block_size;
    const u64 slot = (u64(phys) * P.hkv + kv_h) * P.block_size + in_blk;
    const u64 qs_off = slot * (u64(n_blk) * 8ul) + u64(blk) * 8ul;
    const u32 peer = __shfl_xor_sync((lt & 16u) ? 0xffff0000u : 0x0000ffffu, u32(q16), 1, 16);
    if ((sub & 1u) == 0u) PoolQs[qs_off + sub / 2u] = u32(q16) | (peer << 16);
    if (sub == 0u) {
        PoolMeta[slot * u64(n_blk) + u64(blk)] = meta_bits;
    }
}

// Decode SoA (Qs, Meta) [B, Hkv, tk, D/8 + D/64] -> rotated-space Y [B, Hkv, tk, D].
#define RX_WRAP_kv_tq4_decode(NAME, T)                                                                                 \
    RX_KERNEL void NAME(const u32 *Qs, const u16 *Meta, typename T::bits *Y, const RxKvTq4Params P) {                  \
        kv_tq4_decode<T>(                                                                                              \
            Qs, Meta, Y, P,                                                                                            \
            RxU3(u32(rx_tid()), blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z));        \
    }
template <typename T>
RX_DEVICE void kv_tq4_decode(const u32 *Qs, const u16 *Meta, typename T::bits *Y, const RxKvTq4Params &P, RxU3 gid) {
    const u32 dd = gid.x, j = gid.y, hd = gid.z;
    if (dd >= P.d || j >= P.tk || hd >= P.b * P.hkv) return;
    const u32 n_blk = P.d >> 6;
    const u32 blk = dd >> 6;
    const u32 qs_w = dd >> 3;
    const u32 sh = (dd & 7u) * 4u;
    const u64 qs_off = u64(hd) * P.qs_hs + u64(j) * (u64(n_blk) * 8ul) + u64(qs_w);
    const u64 meta_off = u64(hd) * P.meta_hs + u64(j) * u64(n_blk) + u64(blk);
    const u32 qn = (Qs[qs_off] >> sh) & 0xfu;
    const float scale = rx_f16_to_f32(Meta[meta_off]);
    const float v = rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[qn])));
    Y[(u64(hd) * P.tk + u64(j)) * P.d + u64(dd)] = T::store(v);
}

// Forward (`P.inverse == 0`) or inverse (`P.inverse == 1`) Block-H64 rotation on [B, H, tq, D].
// Uses `kv_h = hh / (P.h / P.hkv)`. Uniform 256-TGs (16 blocks/TG), 0 B SRAM.
#define RX_WRAP_kv_tq4_rotate(NAME, T)                                                                                 \
    RX_KERNEL void NAME(const typename T::bits *X, typename T::bits *Y, const RxKvTq4Params P) {                       \
        kv_tq4_rotate<T>(X, Y, P, blockIdx.x, threadIdx.x);                                                            \
    }
template <typename T>
RX_DEVICE void kv_tq4_rotate(const typename T::bits *X, typename T::bits *Y, const RxKvTq4Params &P, u32 tg, u32 lt) {
    const u32 n_blk = P.d >> 6;
    const u64 total_blks = u64(P.b) * P.h * P.tq * n_blk;
    const u64 blk_global = u64(tg) * 16ul + u64(lt >> 4);
    if (blk_global >= total_blks) return;
    const u32 sub = lt & 15u;
    const u32 blk = u32(blk_global % n_blk);
    const u64 row = blk_global / n_blk;
    const u32 hh = u32((row / P.tq) % P.h);
    const u32 kv_h = hh / (P.h / P.hkv);
    const u64 base = row * P.d + u64(blk) * 64ul + u64(sub) * 4ul;
    const RxTq4Vec x4 =
        RxTq4Vec(T::load(X[base]), T::load(X[base + 1ul]), T::load(X[base + 2ul]), T::load(X[base + 3ul]));
    const u64 mask = tq4_sign_mask(P.kv_source_layer, kv_h, blk, P.is_v);
    const RxTq4Vec y4 = (P.inverse != 0u) ? tq4_h64_inverse(x4, mask, sub) : tq4_h64_forward(x4, mask, sub);
    Y[base] = T::store(y4.x);
    Y[base + 1ul] = T::store(y4.y);
    Y[base + 2ul] = T::store(y4.z);
    Y[base + 3ul] = T::store(y4.w);
}

// ---- T2 Exact attention (contiguous & paged, Tq4 & TqK8V4) ----------------------------------

// Stage 1: scores Sc[y, l] = R(R(R(dot_chain(q_eff, k_j)) * scale) + 0).
// Uniform 256-TGs: `tg.x = key chunk`, `tg.y = pass row y`.
// For `K_Q8 == false` (`Tq4`), rotates Q in f32 into `qs[512]` (2 KiB SRAM, 0 extra dispatches).
// For `K_Q8 == true` (`TqK8V4`), loads unrotated Q into `qs[512]` and reads Q8 keys verbatim.
#define RX_WRAP_kv_tq4_scores_impl(NAME, T, PAGED, K_Q8)                                                               \
    RX_KERNEL void NAME(const typename T::bits *Q, const u32 *KQs, const u16 *KMeta, typename T::bits *Sc,             \
                        const RxKvTq4Params P, const u32 *BlockTable, const u32 *SeqLens, const u32 *Offsets) {        \
        kv_tq4_scores_impl<T, PAGED, K_Q8>(Q, KQs, KMeta, Sc, P, BlockTable, SeqLens, Offsets,                         \
                                           RxU3(blockIdx.x, blockIdx.y, blockIdx.z),                                   \
                                           RxU3(threadIdx.x, threadIdx.y, threadIdx.z));                               \
    }
template <typename T, bool PAGED, bool K_Q8>
RX_DEVICE void kv_tq4_scores_impl(const typename T::bits *Q, const u32 *KQs, const u16 *KMeta, typename T::bits *Sc,
                                  const RxKvTq4Params &P, const u32 *BlockTable, const u32 *SeqLens, const u32 *Offsets,
                                  RxU3 tg, RxU3 lt) {
    __shared__ float qs[512];
    if (P.d > 512u || (PAGED && P.block_size == 0u)) return;
    const u32 r = P.r0 + tg.y;
    const u32 il = r % P.c;
    const u32 hh = (r / P.c) % P.h;
    const u32 bb = r / (P.c * P.h);
    if (bb >= P.b) return;
    const u32 i = P.i0 + il;
    const u32 hk = hh / (P.h / P.hkv);
    const u64 qrow = (u64(bb) * P.h + hh) * P.tq + i;
    const u32 n_blk = P.d >> 6;
    if (!K_Q8) {
        const u32 blk = lt.x >> 4;
        const u32 sub = lt.x & 15u;
        if (blk < n_blk) {
            const u64 qoff = qrow * P.d + u64(blk) * 64ul + u64(sub) * 4ul;
            const RxTq4Vec qv =
                RxTq4Vec(T::load(Q[qoff]), T::load(Q[qoff + 1ul]), T::load(Q[qoff + 2ul]), T::load(Q[qoff + 3ul]));
            const u64 mask_k = tq4_sign_mask(P.kv_source_layer, hk, blk, 0u);
            const RxTq4Vec qr = tq4_h64_forward(qv, mask_k, sub);
            const u32 d0 = blk * 64u + sub * 4u;
            qs[d0] = qr.x;
            qs[d0 + 1u] = qr.y;
            qs[d0 + 2u] = qr.z;
            qs[d0 + 3u] = qr.w;
        }
    } else {
        for (u32 dd = lt.x; dd < P.d; dd += RX_TG) {
            qs[dd] = T::load(Q[qrow * P.d + dd]);
        }
    }
    __syncthreads();
    const u32 l = tg.x * RX_TG + lt.x;
    const u32 vis_n = tq4_visible<PAGED>(P, bb, i, SeqLens, Offsets);
    if (l >= vis_n) return;
    u64 k_qs_off = 0ul;
    u64 k_meta_off = 0ul;
    if (PAGED) {
        const u32 blk_idx = l / P.block_size;
        const u32 in_blk = l % P.block_size;
        if (blk_idx >= P.max_blocks) {
            Sc[u64(tg.y) * P.tk + u64(l)] = T::store(-rx_inf());
            return;
        }
        const u32 phys = BlockTable[u64(bb) * P.max_blocks + blk_idx];
        if (phys >= P.num_blocks) {
            Sc[u64(tg.y) * P.tk + u64(l)] = T::store(-rx_inf());
            return;
        }
        const u64 slot = (u64(phys) * P.hkv + hk) * P.block_size + in_blk;
        k_qs_off = slot * u64(K_Q8 ? P.k_q8_row_len : (n_blk * 8u));
        k_meta_off = slot * u64(n_blk);
    } else {
        const u64 hd = u64(bb) * P.hkv + hk;
        k_qs_off = hd * (K_Q8 ? P.k_q8_hs : P.qs_hs) + u64(l) * u64(K_Q8 ? P.k_q8_row_len : (n_blk * 8u));
        k_meta_off = hd * P.meta_hs + u64(l) * u64(n_blk);
    }
    float acc = 0.0f;
    if (!K_Q8) {
        const u32 *krow = KQs + k_qs_off;
        const u16 *mrow = KMeta + k_meta_off;
        for (u32 blk = 0u; blk < n_blk; ++blk) {
            const float scale = rx_f16_to_f32(mrow[blk]);
            for (u32 w = 0u; w < 8u; ++w) {
                const u32 word = krow[blk * 8u + w];
                const u32 d0 = blk * 64u + w * 8u;
                for (u32 u = 0u; u < 8u; ++u) {
                    const u32 qn = (word >> (u * 4u)) & 0xfu;
                    const float kv = rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[qn])));
                    acc = rx_fma(qs[d0 + u], kv, acc);
                }
            }
        }
    } else {
        const u32 *krow = KQs + k_qs_off;
        const u32 vw = P.d >> 2;
        for (u32 g = 0u; g < P.d / P.group; ++g) {
            float s, b;
            tq4_q8_param<T>(krow, vw, g, s, b);
            for (u32 w = (g * P.group) >> 2; w < ((g + 1u) * P.group) >> 2; ++w) {
                const u32 word = krow[w];
                for (u32 u = 0u; u < 4u; ++u) {
                    const float kv = tq4_round<T>(rx_fma(s, float((word >> (u * 8u)) & 0xffu), b));
                    acc = rx_fma(qs[w * 4u + u], kv, acc);
                }
            }
        }
    }
    float sc = tq4_round<T>(acc);
    sc = tq4_round<T>(rx_mul(sc, P.scale));
    sc = tq4_round<T>(rx_add(sc, 0.0f));
    Sc[u64(tg.y) * P.tk + u64(l)] = T::store(sc);
}

// Stage 2: exact position-slot softmax over `0 .. vis_n` (`RX_TG = 256`).
#define RX_WRAP_kv_tq4_softmax_impl(NAME, T, PAGED)                                                                    \
    RX_KERNEL void NAME(typename T::bits *Sc, const RxKvTq4Params P, const u32 *SeqLens, const u32 *Offsets) {         \
        kv_tq4_softmax_impl<T, PAGED>(Sc, P, SeqLens, Offsets, blockIdx.x, threadIdx.x, rx_lane(), threadIdx.x / 32u); \
    }
template <typename T, bool PAGED>
RX_DEVICE void kv_tq4_softmax_impl(typename T::bits *Sc, const RxKvTq4Params &P, const u32 *SeqLens, const u32 *Offsets,
                                   u32 y, u32 t, u32 lane, u32 sg) {
    __shared__ float partial[RX_TG / RX_SIMD];
    const u32 r = P.r0 + y;
    const u32 il = r % P.c;
    const u32 bb = r / (P.c * P.h);
    if (bb >= P.b) return;
    const u32 vis_n = tq4_visible<PAGED>(P, bb, P.i0 + il, SeqLens, Offsets);
    typename T::bits *s_row = Sc + u64(y) * P.tk;
    float m = -rx_inf();
    for (u64 l = t; l < vis_n; l += RX_TG)
        m = rx_max(m, rx_flush(T::load(s_row[l])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (u64 l = t; l < vis_n; l += RX_TG)
        s = rx_add(s, rx_exp(rx_sub(T::load(s_row[l]), m)));
    s = rx_tg_sum(s, partial, lane, sg);
    for (u64 l = t; l < vis_n; l += RX_TG)
        s_row[l] = T::store(rx_div(rx_exp(rx_sub(T::load(s_row[l]), m)), s));
}

// Stage 3: P.V exact sequential FMA chain over SoA TQ4 V + fused `R_V^T` inverse rotation in f32
// before `T::store`. Shared by `Tq4` and `TqK8V4`. Uniform 256-TGs (16 blocks/TG), 0 B SRAM.
#define RX_WRAP_kv_tq4_pv_impl(NAME, T, PAGED)                                                                         \
    RX_KERNEL void NAME(const typename T::bits *Sc, const u32 *VQs, const u16 *VMeta, typename T::bits *O,             \
                        const RxKvTq4Params P, const u32 *BlockTable, const u32 *SeqLens, const u32 *Offsets) {        \
        kv_tq4_pv_impl<T, PAGED>(Sc, VQs, VMeta, O, P, BlockTable, SeqLens, Offsets, RxU2(blockIdx.x, blockIdx.y),     \
                                 RxU2(threadIdx.x, threadIdx.y));                                                      \
    }
template <typename T, bool PAGED>
RX_DEVICE void kv_tq4_pv_impl(const typename T::bits *Sc, const u32 *VQs, const u16 *VMeta, typename T::bits *O,
                              const RxKvTq4Params &P, const u32 *BlockTable, const u32 *SeqLens, const u32 *Offsets,
                              RxU2 tg, RxU2 lt) {
    const u32 n_blk = P.d >> 6;
    const u32 blk = tg.x * 16u + (lt.x >> 4);
    const u32 y = tg.y;
    const u32 r = P.r0 + y;
    const u32 il = r % P.c;
    const u32 hh = (r / P.c) % P.h;
    const u32 bb = r / (P.c * P.h);
    if (blk >= n_blk || bb >= P.b || (PAGED && P.block_size == 0u)) return;
    const u32 sub = lt.x & 15u;
    const u32 i = P.i0 + il;
    const u32 hk = hh / (P.h / P.hkv);
    const u64 qrow = (u64(bb) * P.h + hh) * P.tq + i;
    const u32 vis_n = tq4_visible<PAGED>(P, bb, i, SeqLens, Offsets);
    const typename T::bits *p = Sc + u64(y) * P.tk;
    RxTq4Vec acc = RxTq4Vec(0.0f);
    if (!PAGED) {
        const u64 hd = u64(bb) * P.hkv + hk;
        const u64 qs_base = hd * P.qs_hs + u64(blk) * 8ul;
        const u64 meta_base = hd * P.meta_hs + u64(blk);
        const u64 qs_row_stride = u64(n_blk) * 8ul;
        const u64 meta_row_stride = u64(n_blk);
        for (u32 l = 0u; l < vis_n; ++l) {
            const float pl = T::load(p[l]);
            const float scale = rx_f16_to_f32(VMeta[meta_base + u64(l) * meta_row_stride]);
            const u32 q16 = VQs[qs_base + u64(l) * qs_row_stride + sub / 2u] >> ((sub & 1u) * 16u);
            acc.x = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[q16 & 0xfu]))), acc.x);
            acc.y = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[(q16 >> 4) & 0xfu]))), acc.y);
            acc.z = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[(q16 >> 8) & 0xfu]))), acc.z);
            acc.w = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[(q16 >> 12) & 0xfu]))), acc.w);
        }
    } else {
        u32 j = 0u;
        u32 blk_idx = 0u;
        const u64 qs_row_stride = u64(n_blk) * 8ul;
        const u64 meta_row_stride = u64(n_blk);
        while (j < vis_n && blk_idx < P.max_blocks) {
            const u32 phys = BlockTable[u64(bb) * P.max_blocks + blk_idx];
            const u32 take = rx_imin(P.block_size, vis_n - j);
            if (phys < P.num_blocks) {
                const u64 slot0 = (u64(phys) * P.hkv + hk) * P.block_size;
                const u64 qs_base = slot0 * qs_row_stride + u64(blk) * 8ul;
                const u64 meta_base = slot0 * meta_row_stride + u64(blk);
                for (u32 u = 0u; u < take; ++u) {
                    const float pl = T::load(p[j + u]);
                    const float scale = rx_f16_to_f32(VMeta[meta_base + u64(u) * meta_row_stride]);
                    const u32 q16 = VQs[qs_base + u64(u) * qs_row_stride + sub / 2u] >> ((sub & 1u) * 16u);
                    acc.x = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[q16 & 0xfu]))), acc.x);
                    acc.y = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[(q16 >> 4) & 0xfu]))), acc.y);
                    acc.z = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[(q16 >> 8) & 0xfu]))), acc.z);
                    acc.w = rx_fma(pl, rx_canon(rx_mul(scale, rx_as<float>(TQ4_C_BITS[(q16 >> 12) & 0xfu]))), acc.w);
                }
            }
            j += take;
            blk_idx += 1u;
        }
    }
    const u64 mask_v = tq4_sign_mask(P.kv_source_layer, hk, blk, 1u);
    const RxTq4Vec out4 = tq4_h64_inverse(acc, mask_v, sub);
    const u64 o_base = qrow * P.d + u64(blk) * 64ul + u64(sub) * 4ul;
    O[o_base] = T::store(out4.x);
    O[o_base + 1ul] = T::store(out4.y);
    O[o_base + 2ul] = T::store(out4.z);
    O[o_base + 3ul] = T::store(out4.w);
}

#define RX_KV_TQ4_DT(TN, T)                                                                                            \
    RX_WRAP_kv_tq4_encode(kv_tq4_encode_##TN, T) RX_WRAP_kv_tq4_paged_write(kv_tq4_paged_write_##TN, T)                \
        RX_WRAP_kv_tq4_decode(kv_tq4_decode_##TN, T) RX_WRAP_kv_tq4_rotate(kv_tq4_rotate_##TN, T)                      \
            RX_WRAP_kv_tq4_scores_impl(kv_tq4_scores_##TN, T, false, false)                                            \
                RX_WRAP_kv_tq4_scores_impl(kv_tq4_paged_scores_##TN, T, true, false)                                   \
                    RX_WRAP_kv_tq4_scores_impl(kv_tq4_scores_k8_##TN, T, false, true)                                  \
                        RX_WRAP_kv_tq4_scores_impl(kv_tq4_paged_scores_k8_##TN, T, true, true)                         \
                            RX_WRAP_kv_tq4_softmax_impl(kv_tq4_softmax_##TN, T, false)                                 \
                                RX_WRAP_kv_tq4_softmax_impl(kv_tq4_paged_softmax_##TN, T, true)                        \
                                    RX_WRAP_kv_tq4_pv_impl(kv_tq4_pv_##TN, T, false)                                   \
                                        RX_WRAP_kv_tq4_pv_impl(kv_tq4_paged_pv_##TN, T, true)

RX_KV_TQ4_DT(f32, RxF32)
RX_KV_TQ4_DT(f16, RxF16)
RX_KV_TQ4_DT(bf16, RxBF16)

RX_KERNEL void kv_tq4_params_size(u32 *y, u32 n) {
    const u32 i = rx_tid();

    if (n != 0 && i == 0u) y[0] = sizeof(RxKvTq4Params);
}

RX_KERNEL void cuda_echo_tq4(RxKvTq4Params p, u64 *out) {
    if (rx_tid() != 0) return;
    out[0] = p.qs_hs;
    out[1] = p.meta_hs;
    out[2] = p.k_q8_hs;
    out[3] = p.src_hs;
    out[4] = p.b;
    out[5] = p.h;
    out[6] = p.hkv;
    out[7] = p.tq;
    out[8] = p.d;
    out[9] = p.offset;
    out[10] = p.tk;
    out[11] = p.i0;
    out[12] = p.c;
    out[13] = p.r0;
    out[14] = p.kv_source_layer;
    out[15] = p.is_v;
    out[16] = p.inverse;
    out[17] = p.num_blocks;
    out[18] = p.block_size;
    out[19] = p.max_blocks;
    out[20] = p.start_pos;
    out[21] = p.n_write_blks;
    out[22] = p.k_q8_row_len;
    out[23] = p.group;
    out[24] = __float_as_uint(p.scale);
    out[25] = p._pad;
}
