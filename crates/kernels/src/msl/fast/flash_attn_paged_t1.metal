// A staged non-finite value must not enter MMA: a zero mask does not
// suppress NaN/Inf in P·V. Track the first affected key and recompute
// only the rows that can observe it, preserving earlier rows bitwise.
static inline half4 t1_fa_paged_finite(half4 x, uint k, threadgroup atomic_uint& tile_nonfinite) {
    const bool4 bad = (as_type<ushort4>(x) & ushort4(0x7c00u)) == ushort4(0x7c00u);
    if (any(bad)) {
        atomic_fetch_min_explicit(&tile_nonfinite, k, memory_order_relaxed);
        return select(x, half4(0.0h), bad);
    }
    return x;
}

template <uint ROWS>
static inline bool t1_fa_paged_addr(device const uint* table, constant T1PagedAttnParams& P,
                                    uint k0, uint gk, uint kv_h, thread ulong& addr) {
    const uint bs = P.block_size;
    const uint first = k0 / bs;
    uint blk, in_blk;
    if (first == (k0 + ROWS - 1u) / bs) {
        blk = first;
        in_blk = k0 % bs + gk - k0;
    } else {
        blk = gk / bs;
        in_blk = gk % bs;
    }
    if (blk >= P.max_blocks) return false;
    const uint phys = table[blk];
    if (phys >= P.num_blocks) return false;
    addr = t1_paged_row(phys, kv_h, in_blk, P);
    return true;
}

template <typename T, uint D, uint ROWS>
static inline void t1_fa_stage_paged(threadgroup half (*dst)[D + 8], device const T* src,
                                     device const uint* table, constant T1PagedAttnParams& P,
                                     uint k0, uint end, uint kv_h, uint tid,
                                     threadgroup atomic_uint& tile_nonfinite) {
    const uint r = tid / (128u / ROWS);
    const uint gk = k0 + r;
    ulong addr = 0ul;
    const bool ok = gk < end && t1_fa_paged_addr<ROWS>(table, P, k0, gk, kv_h, addr);
    for (uint c = (tid % (128u / ROWS)) * 4u; c < D; c += (128u / ROWS) * 4u) {
        const half4 x = ok ? t1_fa_load4(src + addr + c, P.vec4 != 0u) : half4(0.0h);
        *(threadgroup half4*)&dst[r][c] = t1_fa_paged_finite(x, gk, tile_nonfinite);
    }
}

template <typename QT, typename KVT, uint D>
static inline float t1_fa_paged_visible(device const QT* q, device const KVT* k, device const KVT* v,
                                       device const uint* table, constant T1PagedAttnParams& P,
                                       uint kv_h, uint end, uint col) {
    constexpr float LOG2E = 1.4426950408889634f;
    const float qnan = as_type<float>(0x7fc00000u);
    float m = 0.0f, l = 0.0f, o = 0.0f;
    bool has_key = false;
    for (uint j = 0; j < end; ++j) {
        const uint blk = j / P.block_size;
        if (blk >= P.max_blocks) break;
        const uint phys = table[blk];
        if (phys >= P.num_blocks) break;
        const ulong base = t1_paged_row(phys, kv_h, j % P.block_size, P);
        float dot_v = 0.0f;
        for (uint d = 0; d < D; ++d) {
            const float qv = t1_to_f32(q[d]);
            const float kv = t1_to_f32(k[base + d]);
            if (t1_paged_nan(qv) || t1_paged_nan(kv)) return qnan;
            dot_v = fma(qv, kv, dot_v);
        }
        const float score = dot_v * P.scale;
        if (t1_paged_nan(score) || (as_type<uint>(score) & 0x7fffffffu) >= 0x7f800000u) return qnan;
        const float vv = t1_to_f32(v[base + col]);
        if (t1_paged_nan(vv)) return qnan;
        const float next = has_key ? max(m, score) : score;
        const float a = has_key ? fast::exp2((m - next) * LOG2E) : 0.0f;
        const float prob = fast::exp2((score - next) * LOG2E);
        o = fma(prob, vv, o * a);
        l = l * a + prob;
        m = next;
        has_key = true;
    }
    return (!has_key || !(l > 0.0f) || t1_paged_nan(l) || t1_paged_nan(o)) ? qnan : o / l;
}

template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_flash_prefill_paged(
    device const QT*            Q [[buffer(0)]],
    device const KVT*           K [[buffer(1)]],
    device const KVT*           V [[buffer(2)]],
    device const uint*          Blocks [[buffer(3)]],
    device const uint*          SeqLens [[buffer(4)]],
    device const uint*          Offsets [[buffer(5)]],
    device QT*                  O [[buffer(6)]],
    constant T1PagedAttnParams& P [[buffer(7)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    constexpr uint KB = BC / 8;
    constexpr uint STRIDE = D + 8;
    constexpr uint DB = D / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f; // finite sentinel safe under math_mode(fast)

    const uint q0 = tg.x * BR;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    if (b >= P.b || q0 >= P.tq) return;

    const bool vec4 = P.vec4 != 0u;
    const uint kv_h = h / (P.h / P.hkv);
    const ulong q_base = (ulong(bh) * P.tq) * D;
    device const uint* table = Blocks + ulong(b) * P.max_blocks;
    const uint len = SeqLens[b], offset = Offsets[b];
    threadgroup atomic_uint tile_nonfinite;
    threadgroup atomic_uint q_nonfinite[BR];
    if (tid == 0u) atomic_store_explicit(&tile_nonfinite, len, memory_order_relaxed);
    if (tid < BR) atomic_store_explicit(&q_nonfinite[tid], 0xffffffffu, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    alignas(16) threadgroup half Qs[BR][STRIDE];
    alignas(16) threadgroup half KVs[BC][STRIDE];

    const uint qr = tid / 4u;
    const uint gq = q0 + qr;
    for (uint c = (tid % 4u) * 4u; c < D; c += 16u) {
        const half4 x = gq < P.tq ? t1_fa_load4(Q + q_base + ulong(gq) * D + c, vec4) : half4(0.0h);
        *(threadgroup half4*)&Qs[qr][c] = t1_fa_paged_finite(x, 0u, q_nonfinite[qr]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_r0 = sg_id * 8u;

    const ushort2 fc = t1_fa_frag_coord(ushort(lane));
    const uint fm = fc.x;
    const uint fn = fc.y;
    const uint gq_row = q0 + sg_r0 + fm; // the query row this lane's fragment elements belong to
    const float scale_log2 = P.scale * LOG2E;

    float m_row = NEG_LARGE; // running max in the scaled log2 domain
    float l_row = 0.0f;      // this lane's partial sum (reduced across the row's four lanes at the end)

    simdgroup_float8x8 o_acc[DB];
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    const uint k_end = uint(min(ulong(len), ulong(offset) + ulong(q_last) + 1ul));

    for (uint k0 = 0u; k0 < k_end; k0 += BC) {
        threadgroup_barrier(mem_flags::mem_threadgroup); // previous tile (or Q stage) consumed
        t1_fa_stage_paged<KVT, D, BC>(KVs, K, table, P, k0, k_end, kv_h, tid, tile_nonfinite);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[KB];
        _Pragma("unroll") for (uint j = 0; j < KB; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
            if ((db & 3u) == 0u) simdgroup_barrier(mem_flags::mem_none); // keep the compiler from hoisting every fragment load
            simdgroup_half8x8 mq;
            simdgroup_load(mq, &Qs[sg_r0][db * 8u], STRIDE);
            _Pragma("unroll") for (uint j = 0; j < KB; ++j) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, &KVs[j * 8u][db * 8u], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
            }
        }

        // Masked, scaled scores of this lane's fragment elements (`sv`) and their validity (`valid`) stay in
        // registers for the softmax. V reuses KVs, so the V tile is only written after every simdgroup has
        // finished reading K (barrier below).
        float sv[KB * 2u];
        bool valid[KB * 2u];
        float rmax = NEG_LARGE;
        const ulong q_abs = ulong(offset) + ulong(gq_row);
        _Pragma("unroll") for (uint j = 0; j < KB; ++j) {
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                const uint k_pos = k0 + j * 8u + fn + e;
                const bool ok = k_pos < k_end && gq_row < P.tq && ulong(k_pos) <= q_abs;
                const float v = ok ? s_acc[j].thread_elements()[e] * scale_log2 : NEG_LARGE;
                valid[j * 2u + e] = ok;
                sv[j * 2u + e] = v;
                rmax = max(rmax, v);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));

        float alpha = 1.0f;
        float new_m = m_row;
        if (rmax > NEG_LARGE) { // at least one valid key for this row in the tile
            new_m = max(m_row, rmax);
            alpha = (m_row > NEG_LARGE) ? fast::exp2(m_row - new_m) : 0.0f;
        }
        float psum = 0.0f;
        simdgroup_half8x8 mp[KB];
        _Pragma("unroll") for (uint j = 0; j < KB; ++j) {
            half2 ph;
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                const float p = valid[j * 2u + e] ? fast::exp2(sv[j * 2u + e] - new_m) : 0.0f;
                psum += p;
                ph[e] = half(p);
            }
            mp[j].thread_elements()[0] = ph[0];
            mp[j].thread_elements()[1] = ph[1];
        }
        l_row = l_row * alpha + psum;
        m_row = new_m;
        // Rescale O by diag(alpha) with a matrix multiply: writing accumulator elements through
        // thread_elements() is several times slower than the MMA it replaces. Skipped (uniformly)
        // when no row's running max moved, which is the common case after the first tiles.
        if (simd_any(alpha != 1.0f)) {
            simdgroup_float8x8 dg;
            dg.thread_elements()[0] = (fm == fn) ? alpha : 0.0f;
            dg.thread_elements()[1] = (fm == fn + 1u) ? alpha : 0.0f;
            const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
                simdgroup_multiply_accumulate(o_acc[db], dg, o_acc[db], zero);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // every simdgroup is done with the K tile
        t1_fa_stage_paged<KVT, D, BC>(KVs, V, table, P, k0, k_end, kv_h, tid, tile_nonfinite);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint j = 0; j < KB; ++j) {
            _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
                if ((db & 3u) == 0u) simdgroup_barrier(mem_flags::mem_none);
                simdgroup_half8x8 mv;
                simdgroup_load(mv, &KVs[j * 8u][db * 8u], STRIDE);
                simdgroup_multiply_accumulate(o_acc[db], mp[j], mv, o_acc[db]);
            }
        }
    }

    // Epilogue: reduce the row sum over the row's four lanes, normalise, store.
    l_row += simd_shuffle_xor(l_row, ushort(1));
    l_row += simd_shuffle_xor(l_row, ushort(8));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint visible = uint(min(ulong(len), ulong(offset) + ulong(gq_row) + 1ul));
    const bool scalar = atomic_load_explicit(&tile_nonfinite, memory_order_relaxed) < visible
        || atomic_load_explicit(&q_nonfinite[sg_r0 + fm], memory_order_relaxed) == 0u;
    const bool row_ok = visible != 0u && l_row > 0.0f && !t1_paged_nan(l_row);
    // Reuse KVs for per-simdgroup float output scratch after every simdgroup finishes reading V.
    // Within each scratch region, simdgroup barriers order stores, reads, and reuse by the next fragment.
    threadgroup float* cs = (threadgroup float*)&KVs[0][0] + sg_id * 64u;
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        simdgroup_store(o_acc[db], cs, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gq_row < P.tq) {
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                const uint col = db * 8u + fn + e;
                const ulong row = q_base + ulong(gq_row) * D;
                const float value = scalar
                    ? t1_fa_paged_visible<QT, KVT, D>(Q + row, K, V, table, P, kv_h, visible, col)
                    : (row_ok ? cs[fm * 8u + fn + e] / l_row : as_type<float>(0x7fc00000u));
                O[row + col] = t1_store_exact<QT>(value);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_PAGED_FLASH_INST(DTAG, QT, KVT, D)                                                         \
    template [[host_name("t1_attn_flash_prefill_paged_d" #D "_" #DTAG)]]                                 \
    [[kernel]] void t1_attn_flash_prefill_paged<QT, KVT, D>(                                             \
        device const QT*, device const KVT*, device const KVT*, device const uint*, \
        device const uint*, device const uint*, device QT*,                        \
        constant T1PagedAttnParams&, uint3, uint, uint, uint);

#define RX_T1_PAGED_FLASH_ALL_D(DTAG, QT, KVT)                                                           \
    RX_T1_PAGED_FLASH_INST(DTAG, QT, KVT, 64)                                                            \
    RX_T1_PAGED_FLASH_INST(DTAG, QT, KVT, 128)

RX_T1_PAGED_FLASH_ALL_D(f32, float, float)
RX_T1_PAGED_FLASH_ALL_D(f16, half, half)
RX_T1_PAGED_FLASH_ALL_D(bf16, bfloat, bfloat)
RX_T1_PAGED_FLASH_ALL_D(f32_kvf16, float, half)
RX_T1_PAGED_FLASH_ALL_D(f32_kvbf16, float, bfloat)
