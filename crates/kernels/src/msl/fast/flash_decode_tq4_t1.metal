// Tier T1 Split-K FlashDecode for Block-H64 Stage-1 TurboQuant KV Cache (`Tq4` & `TqK8V4`).
// Isolated in `Domain::FastTq4` (`msl/fast/`). Every buffer offset is `ulong`.
//   - Pass 1 (contiguous & paged, `Tq4` & `TqK8V4`, `D in {64, 128, 256, 512}`, `{f32, f16, bf16}`):
//       * Fused entry `R_K q` (`TqK8V4` skips `R_K q` and reads Q8 K in registers)
//       * Coalesced `ushort` LUT dot + factored scale (`sk`, `p * sv`)
//       * `D = 64`: 2 keys/SG (`0..15` & `16..31`) merged via `simd_shuffle_xor(..., 16)` (0 idle lanes)
//       * `D = 128/256/512`: `V4 = 1/2/4` blocks of 128 dims/SG streaming 1 block at a time
//       * Static SRAM <= 8224 B (`M_s[4] + L_s[4] + O_s[4][D]`)
//   - Pass 2 (`t1_tq4_flash_decode_reduce_{f32,f16,bf16}`):
//       * 1 SG / 128 dims (`d.div_ceil(128)` TGs of 32 threads), 0 B SRAM, fused `R_V^T` epilogue.

// Must match `kernels::T1Tq4DecodeParams::to_bytes` (88 B, all `ulong` fields first).
struct T1Tq4DecodeParams {
    ulong qs_hs;
    ulong meta_hs;
    ulong k_q8_hs;
    uint b, h, hkv, tq;
    uint tk, d, offset, causal;
    uint splits, kv_source_layer;
    uint k_q8_row_words, k_q8_group_shift;
    uint num_blocks, block_size, max_blocks;
    float scale;
};

constant constexpr uint T1_TQ4_LUT_BITS[16] = {
    0xbea95e22u, 0xbe817de8u, 0xbe4ba0f2u, 0xbe1ea4ccu,
    0xbdee909bu, 0xbda686c9u, 0xbd44f9cbu, 0xbc82689cu,
    0x3c82689cu, 0x3d44f9cbu, 0x3da686c9u, 0x3dee909bu,
    0x3e1ea4ccu, 0x3e4ba0f2u, 0x3e817de8u, 0x3ea95e22u,
};

static inline ulong t1_tq4_splitmix64(ulong key) {
    ulong z = key + 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

static inline ulong t1_tq4_sign_mask(uint layer, uint kv_head, uint blk64, uint is_v) {
    ulong key = (ulong(layer) << 32)
              | ((ulong(kv_head) & 0xfffful) << 16)
              | ((ulong(blk64) & 0x7ffful) << 1)
              | ulong(is_v & 1u);
    return t1_tq4_splitmix64(key);
}

static inline float4 t1_tq4_apply_signs4(float4 v, ulong mask, uint sub) {
    uint bits4 = uint((mask >> (4u * sub)) & 0xful);
    v.x = as_type<float>(as_type<uint>(v.x) ^ ((bits4 & 1u) << 31));
    v.y = as_type<float>(as_type<uint>(v.y) ^ (((bits4 >> 1) & 1u) << 31));
    v.z = as_type<float>(as_type<uint>(v.z) ^ (((bits4 >> 2) & 1u) << 31));
    v.w = as_type<float>(as_type<uint>(v.w) ^ (((bits4 >> 3) & 1u) << 31));
    return v;
}

static inline float4 t1_tq4_h64_butterfly(float4 v, uint sub) {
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
    return v * 0.125f;
}

static inline float t1_tq4_sub_sum16(float t) {
    t += simd_shuffle_xor(t, 1);
    t += simd_shuffle_xor(t, 2);
    t += simd_shuffle_xor(t, 4);
    t += simd_shuffle_xor(t, 8);
    return t;
}

static inline bool t1_is_nan_f16(half h) {
    return (as_type<ushort>(h) & 0x7fffu) > 0x7c00u;
}

static inline bool t1_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}

static inline float4 t1_tq4_lut4(ushort q16) {
    return float4(
        as_type<float>(T1_TQ4_LUT_BITS[q16 & 0xfu]),
        as_type<float>(T1_TQ4_LUT_BITS[(q16 >> 4) & 0xfu]),
        as_type<float>(T1_TQ4_LUT_BITS[(q16 >> 8) & 0xfu]),
        as_type<float>(T1_TQ4_LUT_BITS[(q16 >> 12) & 0xfu])
    );
}

template <typename QT>
static inline void t1_tq4_q8_sb(device const uint* row, uint vw, uint g, thread float& s, thread float& b);

template <>
inline void t1_tq4_q8_sb<float>(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    s = as_type<float>(row[vw + 2u * g]);
    b = as_type<float>(row[vw + 2u * g + 1u]);
}

template <>
inline void t1_tq4_q8_sb<half>(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    const uint pb = row[vw + g];
    s = float(as_type<half>(ushort(pb & 0xffffu)));
    b = float(as_type<half>(ushort(pb >> 16)));
}

template <>
inline void t1_tq4_q8_sb<bfloat>(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    const uint pb = row[vw + g];
    s = float(as_type<bfloat>(ushort(pb & 0xffffu)));
    b = float(as_type<bfloat>(ushort(pb >> 16)));
}

template <typename QT>
static inline float4 t1_tq4_q8_load4(device const uint* row, uint dim0, uint d_total, uint group_shift) {
    const uint vw = d_total >> 2;
    const uint word = row[dim0 >> 2];
    const uint g = dim0 >> group_shift;
    float s, b;
    t1_tq4_q8_sb<QT>(row, vw, g, s, b);
    const float4 qv = float4(
        float(word & 0xffu),
        float((word >> 8) & 0xffu),
        float((word >> 16) & 0xffu),
        float(word >> 24)
    );
    return fma(float4(s), qv, float4(b));
}

// ---- Pass 1: D == 64 (2 keys per simdgroup, 8 streams/TG, 0 idle lanes) ---------------------

template <typename QT, bool PAGED, bool K_Q8>
[[kernel]] void t1_tq4_flash_decode_d64_impl(
    device const QT*           Q          [[buffer(0)]],
    device const uint*         KQs        [[buffer(1)]],
    device const half*         KMeta      [[buffer(2)]],
    device const uint*         VQs        [[buffer(3)]],
    device const half*         VMeta      [[buffer(4)]],
    device float*              partials   [[buffer(5)]],
    constant T1Tq4DecodeParams& P         [[buffer(6)]],
    device const uint*         BlockTable [[buffer(7)]],
    device const uint*         SeqLens    [[buffer(8)]],
    device const uint*         Offsets    [[buffer(9)]],
    uint3                      tg         [[threadgroup_position_in_grid]],
    uint                       sg_id      [[simdgroup_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 64u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (sp >= P.splits || row >= rows || (PAGED && P.block_size == 0u)) return;

    const uint qi = row % P.tq;
    const uint bh = row / P.tq;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    const uint kv_h = h / (P.h / P.hkv);

    const uint k_end = PAGED
        ? uint(min(ulong(Offsets[b]) + qi + 1ul, ulong(SeqLens[b])))
        : ((P.causal != 0u) ? min(P.tk, P.offset + qi + 1u) : P.tk);
    const uint chunk = (k_end + P.splits - 1u) / P.splits;
    const uint k_lo = sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(D) + 2ul;
    device float* p_out = partials + (ulong(row) * P.splits + sp) * part_stride;
    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane == 0u) {
            p_out[0] = NEG_LARGE;
            p_out[1] = 0.0f;
        }
        return;
    }

    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const ulong q_base = ulong(row) * D + ulong(sub) * 4ul;
    float4 q4 = float4(
        t1_to_f32(Q[q_base]),
        t1_to_f32(Q[q_base + 1ul]),
        t1_to_f32(Q[q_base + 2ul]),
        t1_to_f32(Q[q_base + 3ul])
    );
    if (!K_Q8) {
        const ulong mask_k = t1_tq4_sign_mask(P.kv_source_layer, kv_h, 0u, 0u);
        q4 = t1_tq4_h64_butterfly(t1_tq4_apply_signs4(q4, mask_k, sub), sub);
    }

    const ulong hd = ulong(b) * P.hkv + kv_h;
    const ulong k_qs_base = hd * (K_Q8 ? P.k_q8_hs : P.qs_hs);
    const ulong k_meta_base = hd * P.meta_hs;
    const ulong v_qs_base = hd * P.qs_hs;
    const ulong v_meta_base = hd * P.meta_hs;
    const ulong k_qs_stride = K_Q8 ? ulong(P.k_q8_row_words) : 8ul;

    float m_hw = NEG_LARGE;
    float l_hw = 0.0f;
    float4 o4 = float4(0.0f);
    bool has_key = false;
    bool has_nan = false;
    const uint stream_id = sg_id * 2u + half_sg;

    for (uint kp = k_lo + stream_id; kp < k_hi; kp += 8u) {
        ulong k_qs_row, k_meta_row, v_qs_row, v_meta_row;
        if (PAGED) {
            const uint blk_idx = kp / P.block_size;
            const uint in_blk = kp % P.block_size;
            if (blk_idx >= P.max_blocks) continue;
            const uint phys = BlockTable[ulong(b) * P.max_blocks + blk_idx];
            if (phys >= P.num_blocks) continue;
            const ulong slot = (ulong(phys) * P.hkv + kv_h) * P.block_size + in_blk;
            k_qs_row = slot * k_qs_stride;
            k_meta_row = slot;
            v_qs_row = slot * 8ul;
            v_meta_row = slot;
        } else {
            k_qs_row = k_qs_base + ulong(kp) * k_qs_stride;
            k_meta_row = k_meta_base + ulong(kp);
            v_qs_row = v_qs_base + ulong(kp) * 8ul;
            v_meta_row = v_meta_base + ulong(kp);
        }
        float dot_v;
        if (K_Q8) {
            const float4 kv = t1_tq4_q8_load4<QT>(KQs + k_qs_row, sub * 4u, D, P.k_q8_group_shift);
            dot_v = dot(q4, kv);
        } else {
            const ushort qk = reinterpret_cast<device const ushort*>(KQs + k_qs_row)[sub];
            const half km_h = KMeta[k_meta_row];
            if (t1_is_nan_f16(km_h)) has_nan = true;
            const float sk = float(km_h);
            dot_v = sk * dot(q4, t1_tq4_lut4(qk));
        }
        const float score = t1_tq4_sub_sum16(dot_v) * P.scale;
        if (t1_is_nan_f32(score)) has_nan = true;
        const float new_m = has_key ? max(m_hw, score) : score;
        const float a = has_key ? fast::exp2((m_hw - new_m) * LOG2E) : 0.0f;
        const float p = fast::exp2((score - new_m) * LOG2E);
        l_hw = l_hw * a + p;
        m_hw = new_m;
        has_key = true;

        const ushort qv = reinterpret_cast<device const ushort*>(VQs + v_qs_row)[sub];
        const half vm_h = VMeta[v_meta_row];
        if (t1_is_nan_f16(vm_h)) has_nan = true;
        const float sv = float(vm_h);
        o4 = fma(float4(p * sv), t1_tq4_lut4(qv), o4 * a);
    }

    // Merge the 2 half-warp key streams in registers via simd_shuffle_xor(..., 16).
    const float m_peer = simd_shuffle_xor(m_hw, 16);
    const float l_peer = simd_shuffle_xor(l_hw, 16);
    const float4 o_peer = simd_shuffle_xor(o4, 16);
    const uint nan_i = (has_nan || t1_is_nan_f32(m_hw) || t1_is_nan_f32(l_hw)) ? 1u : 0u;
    const bool any_nan_hw = (nan_i | simd_shuffle_xor(nan_i, 16)) != 0u;
    float m_sg = NEG_LARGE;
    if (l_hw > 0.0f) m_sg = max(m_sg, m_hw);
    if (l_peer > 0.0f) m_sg = max(m_sg, m_peer);
    const float w0 = (l_hw > 0.0f) ? fast::exp2((m_hw - m_sg) * LOG2E) : 0.0f;
    const float w1 = (l_peer > 0.0f) ? fast::exp2((m_peer - m_sg) * LOG2E) : 0.0f;
    const float l_sg = l_hw * w0 + l_peer * w1;
    const float4 o_sg = fma(float4(w0), o4, float4(w1) * o_peer);

    threadgroup float M_s[4];
    threadgroup float L_s[4];
    alignas(16) threadgroup float O_s[4][D];
    if (half_sg == 0u) {
        if (sub == 0u) {
            M_s[sg_id] = any_nan_hw ? as_type<float>(0x7fc00000u) : m_sg;
            L_s[sg_id] = any_nan_hw ? as_type<float>(0x7fc00000u) : l_sg;
        }
        reinterpret_cast<threadgroup float4*>(O_s[sg_id])[sub] = o_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u && half_sg == 0u) {
        float m_tot = NEG_LARGE;
        bool any_nan = false;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            if (t1_is_nan_f32(M_s[s]) || t1_is_nan_f32(L_s[s])) any_nan = true;
            if (L_s[s] > 0.0f) m_tot = max(m_tot, M_s[s]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            w_s[s] = (L_s[s] > 0.0f) ? fast::exp2((M_s[s] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s] * w_s[s];
        }
        if (sub == 0u) {
            p_out[0] = any_nan ? as_type<float>(0x7fc00000u) : m_tot;
            p_out[1] = any_nan ? as_type<float>(0x7fc00000u) : l_tot;
        }
        float4 acc = float4(0.0f);
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            const float4 os = reinterpret_cast<threadgroup float4*>(O_s[s])[sub];
            acc = fma(float4(w_s[s]), os, acc);
        }
        const uint d0 = sub * 4u;
        p_out[2u + d0] = acc.x;
        p_out[2u + d0 + 1u] = acc.y;
        p_out[2u + d0 + 2u] = acc.z;
        p_out[2u + d0 + 3u] = acc.w;
    }
}

// ---- Pass 1: D in {128, 256, 512} (V4 = D / 128, 100% lane util, streaming 1 block/step) ----

template <typename QT, uint D, bool PAGED, bool K_Q8>
[[kernel]] void t1_tq4_flash_decode_wide_impl(
    device const QT*           Q          [[buffer(0)]],
    device const uint*         KQs        [[buffer(1)]],
    device const half*         KMeta      [[buffer(2)]],
    device const uint*         VQs        [[buffer(3)]],
    device const half*         VMeta      [[buffer(4)]],
    device float*              partials   [[buffer(5)]],
    constant T1Tq4DecodeParams& P         [[buffer(6)]],
    device const uint*         BlockTable [[buffer(7)]],
    device const uint*         SeqLens    [[buffer(8)]],
    device const uint*         Offsets    [[buffer(9)]],
    uint3                      tg         [[threadgroup_position_in_grid]],
    uint                       sg_id      [[simdgroup_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]]
) {
    constexpr uint V4 = D / 128u;      // 1, 2, 4
    constexpr uint N_BLK = D / 64u;    // 2, 4, 8
    constexpr ulong QS_WORDS = ulong(D / 8u);
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (sp >= P.splits || row >= rows || (PAGED && P.block_size == 0u)) return;

    const uint qi = row % P.tq;
    const uint bh = row / P.tq;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    const uint kv_h = h / (P.h / P.hkv);

    const uint k_end = PAGED
        ? uint(min(ulong(Offsets[b]) + qi + 1ul, ulong(SeqLens[b])))
        : ((P.causal != 0u) ? min(P.tk, P.offset + qi + 1u) : P.tk);
    const uint chunk = (k_end + P.splits - 1u) / P.splits;
    const uint k_lo = sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(D) + 2ul;
    device float* p_out = partials + (ulong(row) * P.splits + sp) * part_stride;
    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane == 0u) {
            p_out[0] = NEG_LARGE;
            p_out[1] = 0.0f;
        }
        return;
    }

    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const ulong q_row_base = ulong(row) * D;
    float4 q4[V4];
    float4 o4[V4];
    _Pragma("unroll") for (uint i = 0u; i < V4; ++i) {
        const ulong q_off = q_row_base + ulong(i * 32u + lane) * 4ul;
        float4 qv = float4(
            t1_to_f32(Q[q_off]),
            t1_to_f32(Q[q_off + 1ul]),
            t1_to_f32(Q[q_off + 2ul]),
            t1_to_f32(Q[q_off + 3ul])
        );
        if (!K_Q8) {
            const uint blk = 2u * i + half_sg;
            const ulong mask_k = t1_tq4_sign_mask(P.kv_source_layer, kv_h, blk, 0u);
            qv = t1_tq4_h64_butterfly(t1_tq4_apply_signs4(qv, mask_k, sub), sub);
        }
        q4[i] = qv;
        o4[i] = float4(0.0f);
    }

    const ulong hd = ulong(b) * P.hkv + kv_h;
    const ulong k_qs_base = hd * (K_Q8 ? P.k_q8_hs : P.qs_hs);
    const ulong k_meta_base = hd * P.meta_hs;
    const ulong v_qs_base = hd * P.qs_hs;
    const ulong v_meta_base = hd * P.meta_hs;
    const ulong k_qs_stride = K_Q8 ? ulong(P.k_q8_row_words) : QS_WORDS;

    float m_sg = NEG_LARGE;
    float l_sg = 0.0f;
    bool has_key = false;
    bool has_nan = false;

    for (uint kp = k_lo + sg_id; kp < k_hi; kp += 4u) {
        ulong slot = 0ul;
        if (PAGED) {
            const uint blk_idx = kp / P.block_size;
            const uint in_blk = kp % P.block_size;
            if (blk_idx >= P.max_blocks) continue;
            const uint phys = BlockTable[ulong(b) * P.max_blocks + blk_idx];
            if (phys >= P.num_blocks) continue;
            slot = (ulong(phys) * P.hkv + kv_h) * P.block_size + in_blk;
        }
        float dot_v = 0.0f;
        if (K_Q8) {
            const ulong k_qs_row = PAGED ? (slot * k_qs_stride) : (k_qs_base + ulong(kp) * k_qs_stride);
            device const uint* krow = KQs + k_qs_row;
            _Pragma("clang loop unroll(disable)")
            for (uint i = 0u; i < V4; ++i) {
                const uint dim0 = (i * 32u + lane) * 4u;
                const float4 kv = t1_tq4_q8_load4<QT>(krow, dim0, D, P.k_q8_group_shift);
                dot_v += dot(q4[i], kv);
            }
        } else {
            const ulong k_qs_row = PAGED ? (slot * QS_WORDS) : (k_qs_base + ulong(kp) * QS_WORDS);
            const ulong k_meta_row = PAGED ? (slot * ulong(N_BLK)) : (k_meta_base + ulong(kp) * ulong(N_BLK));
            device const ushort* k16 = reinterpret_cast<device const ushort*>(KQs + k_qs_row);
            device const half* km = KMeta + k_meta_row;
            _Pragma("unroll") for (uint i = 0u; i < V4; ++i) {
                const ushort qk = k16[i * 32u + lane];
                const half km_h = km[2u * i + half_sg];
                if (t1_is_nan_f16(km_h)) has_nan = true;
                const float sk = float(km_h);
                dot_v = fma(sk, dot(q4[i], t1_tq4_lut4(qk)), dot_v);
            }
        }
        const float score = simd_sum(dot_v) * P.scale;
        if (t1_is_nan_f32(score)) has_nan = true;
        const float new_m = has_key ? max(m_sg, score) : score;
        const float a = has_key ? fast::exp2((m_sg - new_m) * LOG2E) : 0.0f;
        const float p = fast::exp2((score - new_m) * LOG2E);
        l_sg = l_sg * a + p;
        m_sg = new_m;
        has_key = true;

        const ulong v_qs_row = PAGED ? (slot * QS_WORDS) : (v_qs_base + ulong(kp) * QS_WORDS);
        const ulong v_meta_row = PAGED ? (slot * ulong(N_BLK)) : (v_meta_base + ulong(kp) * ulong(N_BLK));
        device const ushort* v16 = reinterpret_cast<device const ushort*>(VQs + v_qs_row);
        device const half* vm = VMeta + v_meta_row;
        _Pragma("unroll") for (uint i = 0u; i < V4; ++i) {
            const ushort qv = v16[i * 32u + lane];
            const half vm_h = vm[2u * i + half_sg];
            if (t1_is_nan_f16(vm_h)) has_nan = true;
            const float sv = float(vm_h);
            o4[i] = fma(float4(p * sv), t1_tq4_lut4(qv), o4[i] * a);
        }
    }

    threadgroup float M_s[4];
    threadgroup float L_s[4];
    alignas(16) threadgroup float O_s[4][D];
    const bool sg_nan = simd_any(has_nan) || t1_is_nan_f32(m_sg) || t1_is_nan_f32(l_sg);
    if (lane == 0u) {
        M_s[sg_id] = sg_nan ? as_type<float>(0x7fc00000u) : m_sg;
        L_s[sg_id] = sg_nan ? as_type<float>(0x7fc00000u) : l_sg;
    }
    threadgroup float4* os4 = reinterpret_cast<threadgroup float4*>(O_s[sg_id]);
    _Pragma("unroll") for (uint i = 0u; i < V4; ++i) os4[i * 32u + lane] = o4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = NEG_LARGE;
        bool any_nan = false;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            if (t1_is_nan_f32(M_s[s]) || t1_is_nan_f32(L_s[s])) any_nan = true;
            if (L_s[s] > 0.0f) m_tot = max(m_tot, M_s[s]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            w_s[s] = (L_s[s] > 0.0f) ? fast::exp2((M_s[s] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s] * w_s[s];
        }
        if (lane == 0u) {
            p_out[0] = any_nan ? as_type<float>(0x7fc00000u) : m_tot;
            p_out[1] = any_nan ? as_type<float>(0x7fc00000u) : l_tot;
        }
        _Pragma("unroll") for (uint i = 0u; i < V4; ++i) {
            const uint idx4 = i * 32u + lane;
            float4 acc = float4(0.0f);
            _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
                const float4 os = reinterpret_cast<threadgroup float4*>(O_s[s])[idx4];
                acc = fma(float4(w_s[s]), os, acc);
            }
            const uint d0 = idx4 * 4u;
            p_out[2u + d0] = acc.x;
            p_out[2u + d0 + 1u] = acc.y;
            p_out[2u + d0 + 2u] = acc.z;
            p_out[2u + d0 + 3u] = acc.w;
        }
    }
}

// ---- Pass 2: 1 SG / 128 dims fused R_V^T epilogue reduce (0 B SRAM, shared Tq4 & TqK8V4) ----

template <typename QT>
[[kernel]] void t1_tq4_flash_decode_reduce(
    device const float*         partials [[buffer(0)]],
    device QT*                  O        [[buffer(1)]],
    constant T1Tq4DecodeParams& P        [[buffer(2)]],
    uint3                       tg       [[threadgroup_position_in_grid]],
    uint                        lane     [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const uint blk = tg.x * 2u + half_sg;
    const uint n_blk = P.d >> 6;
    const uint row = tg.y;
    const uint rows = P.b * P.h * P.tq;
    if (blk >= n_blk || row >= rows) return;

    const uint bh = row / P.tq;
    const uint h = bh % P.h;
    const uint kv_h = h / (P.h / P.hkv);
    const uint d0 = blk * 64u + sub * 4u;

    const ulong part_stride = ulong(P.d) + 2ul;
    const ulong base = ulong(row) * P.splits * part_stride;

    float m_tot = NEG_LARGE;
    bool any_nan = false;
    for (uint s = 0u; s < P.splits; ++s) {
        const ulong po = base + ulong(s) * part_stride;
        const float ms = partials[po];
        const float ls = partials[po + 1ul];
        if (t1_is_nan_f32(ms) || t1_is_nan_f32(ls)) {
            any_nan = true;
            break;
        }
        if (ls > 0.0f) m_tot = max(m_tot, ms);
    }

    float4 o_tilde;
    if (any_nan) {
        o_tilde = float4(as_type<float>(0x7fc00000u));
    } else {
        float l_tot = 0.0f;
        float4 o_tot = float4(0.0f);
        for (uint s = 0u; s < P.splits; ++s) {
            const ulong po = base + ulong(s) * part_stride;
            const float ls = partials[po + 1ul];
            if (ls > 0.0f) {
                const float w = fast::exp2((partials[po] - m_tot) * LOG2E);
                l_tot += ls * w;
                const ulong dpo = po + 2ul + ulong(d0);
                const float4 ov = float4(partials[dpo], partials[dpo + 1ul], partials[dpo + 2ul], partials[dpo + 3ul]);
                o_tot = fma(float4(w), ov, o_tot);
            }
        }
        o_tilde = (l_tot > 0.0f) ? (o_tot / l_tot) : float4(as_type<float>(0x7fc00000u));
    }

    const ulong mask_v = t1_tq4_sign_mask(P.kv_source_layer, kv_h, blk, 1u);
    const float4 rot4 = t1_tq4_apply_signs4(t1_tq4_h64_butterfly(o_tilde, sub), mask_v, sub);
    const float4 out4 = any_nan ? float4(as_type<float>(0x7fc00000u)) : rot4;
    const ulong o_off = ulong(row) * P.d + ulong(d0);
    O[o_off] = t1_store_exact<QT>(out4.x);
    O[o_off + 1ul] = t1_store_exact<QT>(out4.y);
    O[o_off + 2ul] = t1_store_exact<QT>(out4.z);
    O[o_off + 3ul] = t1_store_exact<QT>(out4.w);
}

#define RX_T1_TQ4_D64(NAME, QT, PAGED, K_Q8)                                                        \
    template [[host_name(NAME)]]                                                                    \
    [[kernel]] void t1_tq4_flash_decode_d64_impl<QT, PAGED, K_Q8>(                                  \
        device const QT*, device const uint*, device const half*, device const uint*,               \
        device const half*, device float*, constant T1Tq4DecodeParams&, device const uint*,         \
        device const uint*, device const uint*, uint3, uint, uint);

#define RX_T1_TQ4_WIDE(NAME, QT, D, PAGED, K_Q8)                                                    \
    template [[host_name(NAME)]]                                                                    \
    [[kernel]] void t1_tq4_flash_decode_wide_impl<QT, D, PAGED, K_Q8>(                              \
        device const QT*, device const uint*, device const half*, device const uint*,               \
        device const half*, device float*, constant T1Tq4DecodeParams&, device const uint*,         \
        device const uint*, device const uint*, uint3, uint, uint);

#define RX_T1_TQ4_FAMILY(PREFIX, DTAG, QT, PAGED, K_Q8)                                             \
    RX_T1_TQ4_D64(PREFIX "_d64_" #DTAG, QT, PAGED, K_Q8)                                            \
    RX_T1_TQ4_WIDE(PREFIX "_d128_" #DTAG, QT, 128, PAGED, K_Q8)                                     \
    RX_T1_TQ4_WIDE(PREFIX "_d256_" #DTAG, QT, 256, PAGED, K_Q8)                                     \
    RX_T1_TQ4_WIDE(PREFIX "_d512_" #DTAG, QT, 512, PAGED, K_Q8)

#define RX_T1_TQ4_ALL_MODES(DTAG, QT)                                                               \
    RX_T1_TQ4_FAMILY("t1_tq4_flash_decode", DTAG, QT, false, false)                                 \
    RX_T1_TQ4_FAMILY("t1_tq4_flash_decode_paged", DTAG, QT, true, false)                            \
    RX_T1_TQ4_FAMILY("t1_tq4_flash_decode_k8v4", DTAG, QT, false, true)                             \
    RX_T1_TQ4_FAMILY("t1_tq4_flash_decode_k8v4_paged", DTAG, QT, true, true)                        \
    template [[host_name("t1_tq4_flash_decode_reduce_" #DTAG)]]                                     \
    [[kernel]] void t1_tq4_flash_decode_reduce<QT>(                                                 \
        device const float*, device QT*, constant T1Tq4DecodeParams&, uint3, uint);

RX_T1_TQ4_ALL_MODES(f32, float)
RX_T1_TQ4_ALL_MODES(f16, half)
RX_T1_TQ4_ALL_MODES(bf16, bfloat)

kernel void t1_tq4_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0u) y[0] = sizeof(T1Tq4DecodeParams);
}
