// Tier T1 cooperative transposed GGUF row dequantizers for `dX = dY @ W` (`--fast-train` VJP).
// Shared prerequisite for `gguf_mm_t_t1.metal` (`Domain::FastGguf`) and `moe_mm_t_t1.metal`
// (`Domain::FastMoe`).
//
// Each threadgroup fixes `k0 = tg.x * 64` (64 output columns along `K`) and sweeps contraction
// rows `n0 = 0, 32, ... < N_w`. Across 128 threads (`b_n = tid >> 2` in `0..32`, `b_sh = tid & 3`
// in `0..4`), each thread dequantizes 16 horizontal `K`-elements into `Bs[b_n][0..64]` (`half`)
// with zero transpose and tail zero-fill. Because `row_w = exp_row_base + n0 + b_n` changes on
// every `n0` iteration, super-block headers are always loaded fresh for the current row (all 4
// threads in a row hit L1 on the same 16 B `Q4_K` header with zero super-block striding).

#ifndef RX_T1_GGUF_DEQ_T_H
#define RX_T1_GGUF_DEQ_T_H

template <typename F>
struct T1DeqRowT64;

template <>
struct T1DeqRowT64<T1GgufQ4K> {
    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong row_w,
        bool row_ok,
        uint k0,
        uint b_sh,
        uint K_w,
        threadgroup half* bs_row
    ) {
        if (row_ok && k0 + 64u <= K_w) {
            const T1GgufQ4K::SB sb = T1GgufQ4K::load_sb(MT, row_w, k0, K_w);
            const uint c = (k0 & 255u) >> 6u;
            const ulong sb_base = (row_w * ulong(K_w >> 8) + ulong(k0 >> 8)) * 36ul;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + sb_base + 4ul + ulong((c << 3u) + (b_sh << 1u)));
            const uint2 q = uint2(pv.x, pv.y);
            const uint dst0 = b_sh << 3u;
            float d1_lo, m1_lo, d1_hi, m1_hi;
            t1_q4k_subblock_dm(sb, c << 1u, d1_lo, m1_lo);
            t1_q4k_subblock_dm(sb, (c << 1u) | 1u, d1_hi, m1_hi);
            t1_q4k_store_half4<0u>(q.x, d1_lo, m1_lo, bs_row + dst0);
            t1_q4k_store_half4<0u>(q.y, d1_lo, m1_lo, bs_row + dst0 + 4u);
            t1_q4k_store_half4<4u>(q.x, d1_hi, m1_hi, bs_row + 32u + dst0);
            t1_q4k_store_half4<4u>(q.y, d1_hi, m1_hi, bs_row + 32u + dst0 + 4u);
        } else {
            t1_zero_half16(bs_row + (b_sh << 4u));
        }
    }
};

template <>
struct T1DeqRowT64<T1GgufQ4_0> {
    static inline void step(
        device const uint* QS,
        device const uint*,
        ulong row_w,
        bool row_ok,
        uint k0,
        uint b_sh,
        uint K_w,
        threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u;
        const uint k_seg = k0 + dst;
        if (row_ok && k_seg < K_w) {
            const ulong pair = t1_q40_pair(row_w, k0, K_w);
            const uint blk_hi = b_sh >> 1u;
            const half2 dd = as_type<half2>(QS[pair]);
            const half ha = blk_hi ? dd.y : dd.x;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + pair + 1ul + ulong(blk_hi << 2u) + ulong((b_sh & 1u) << 1u));
            t1_q40_store_half8(pv.x, ha, bs_row + dst);
            t1_q40_store_half8(pv.y, ha, bs_row + dst + 8u);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

template <>
struct T1DeqRowT64<T1GgufMXFP4> {
    static inline void step(
        device const uint* QS,
        device const uint* MT,
        ulong row_w,
        bool row_ok,
        uint k0,
        uint b_sh,
        uint K_w,
        threadgroup half* bs_row
    ) {
        const uint dst = b_sh << 4u;
        const uint k_seg = k0 + dst;
        if (row_ok && k_seg < K_w) {
            const uint e = uint(((device const ushort*)MT)[row_w * ulong(K_w >> 5) + ulong(k_seg >> 5)]) & 0xffu;
            const float a = t1_mxfp4_scale_half(e);
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + row_w * ulong(K_w >> 3) + ulong(k_seg >> 3));
            t1_mxfp4_store_half8(pv.x, a, bs_row + dst);
            t1_mxfp4_store_half8(pv.y, a, bs_row + dst + 8u);
        } else {
            t1_zero_half16(bs_row + dst);
        }
    }
};

#endif // RX_T1_GGUF_DEQ_T_H
