template <typename QT, typename KVT, uint D, uint NSG_D>
[[kernel]] void t1_attn_flash_prefill_paged_wide(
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
    constexpr uint BR = 16;
    constexpr uint BC = 16u * NSG_D;          // keys per tile: 32 (D = 256) or 64 (D = 512)
    constexpr uint KT = 2;                    // key tiles (8 keys) of S per simdgroup: Q fragments are reused twice
    constexpr uint D_SUB = D / NSG_D;         // output dims per simdgroup
    constexpr uint DC = 64;                   // K chunk width (columns) and V chunk width
    constexpr uint DC_SUB = DC / NSG_D;       // dims per simdgroup per V step: 32 or 16
    constexpr uint Q_STRIDE = D + 8;
    constexpr uint KV_STRIDE = DC + 8;
    constexpr uint DB_SUB = D_SUB >> 3;       // 16 o_acc tiles per simdgroup
    constexpr uint NT = 64u * NSG_D;          // 128 (D = 256) or 256 (D = 512)
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint q0 = tg.x * BR;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    if (b >= P.b || q0 >= P.tq) return;

    const bool vec4 = P.vec4 != 0u;
    const uint kv_h = h / (P.h / P.hkv);
    const ulong q_base = ulong(bh) * P.tq * D;
    device const uint* table = Blocks + ulong(b) * P.max_blocks;
    const uint len = SeqLens[b], offset = Offsets[b];
    threadgroup atomic_uint tile_nonfinite;
    threadgroup atomic_uint q_nonfinite[BR];
    if (tid == 0u) atomic_store_explicit(&tile_nonfinite, len, memory_order_relaxed);
    if (tid < BR) atomic_store_explicit(&q_nonfinite[tid], 0xffffffffu, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg_id / NSG_D;   // 0..1 (8 Q rows each)
    const uint sg_g = sg_id % NSG_D;   // 0..NSG_D-1 (key tiles of S, output dims of P V)
    const uint sg_r0 = sg_m << 3;
    const uint d_off = sg_g * D_SUB;   // first output dim of this simdgroup
    const uint kv_d0 = sg_g * DC_SUB;  // its 32-column slice inside a V chunk

    alignas(16) threadgroup half Qs[BR][Q_STRIDE];
    alignas(16) threadgroup half Ps[BR][BC + 8];
    alignas(16) threadgroup half KVs[BC][KV_STRIDE];
    threadgroup float xs[2][NSG_D][8]; // per (row block, simdgroup, row): partial row max, later row sum

    // Stage Q [16, D] into half threadgroup memory, 4 elements per load.
    {
        constexpr uint Q_C4 = D >> 2;
        constexpr uint TH_PER_ROW = NT >> 4;  // 8 (D = 256) or 16 (D = 512)
        const uint qr = tid / TH_PER_ROW;
        const uint qc4 = tid % TH_PER_ROW;
        const uint gq = q0 + qr;
        const bool in_q = gq < P.tq;
        device const QT* qp = Q + q_base + ulong(gq) * D;
        _Pragma("unroll") for (uint c4 = qc4; c4 < Q_C4; c4 += TH_PER_ROW) {
            const uint c = c4 << 2;
            const half4 x = in_q ? t1_fa_load4<QT>(qp + c, vec4) : half4(0.0h);
            *(threadgroup half4*)&Qs[qr][c] = t1_fa_paged_finite(x, 0u, q_nonfinite[qr]);
        }
    }

    const ushort2 fc = t1_fa_frag_coord(ushort(lane));
    const uint fm = fc.x;
    const uint fn = fc.y;
    const uint gq_row = q0 + sg_r0 + fm; // the query row this lane's fragment elements belong to
    const float scale_log2 = P.scale * LOG2E;

    float m_row = NEG_LARGE; // running max in the scaled log2 domain
    float l_row = 0.0f;      // this lane's partial sum over its keys

    simdgroup_float8x8 o_acc[DB_SUB];
    _Pragma("unroll") for (uint db = 0; db < DB_SUB; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    const uint k_end = uint(min(ulong(len), ulong(offset) + ulong(q_last) + 1ul));

    // Cooperative K/V loader: BC rows, 4 threads per row.
    constexpr uint KV_TH_PER_ROW = NT / BC;
    const uint ld_r = tid / KV_TH_PER_ROW;
    const uint ld_c4 = tid % KV_TH_PER_ROW;

    threadgroup_barrier(mem_flags::mem_threadgroup); // Qs visible

    for (uint k0 = 0u; k0 < k_end; k0 += BC) {
        const uint gk = k0 + ld_r;
        ulong addr = 0ul;
        const bool in_k = gk < k_end && t1_fa_paged_addr<BC>(table, P, k0, gk, kv_h, addr);
        device const KVT* k_row = K + addr;

        simdgroup_float8x8 s_acc[KT];
        _Pragma("unroll") for (uint jj = 0; jj < KT; ++jj) {
            s_acc[jj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float sv[KT * 2u];
        bool valid[KT * 2u];
        for (uint d0 = 0u; d0 < D; d0 += DC) {
            _Pragma("unroll") for (uint c4 = ld_c4; c4 < DC / 4u; c4 += KV_TH_PER_ROW) {
                const uint c = c4 << 2;
                const half4 x = in_k ? t1_fa_load4<KVT>(k_row + d0 + c, vec4) : half4(0.0h);
                *(threadgroup half4*)&KVs[ld_r][c] = t1_fa_paged_finite(x, gk, tile_nonfinite);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // K chunk ready

            _Pragma("unroll") for (uint ds = 0u; ds < DC; ds += 8u) {
                simdgroup_half8x8 mq;
                simdgroup_load(mq, &Qs[sg_r0][d0 + ds], Q_STRIDE);
                _Pragma("unroll") for (uint jj = 0; jj < KT; ++jj) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, &KVs[(sg_g * KT + jj) << 3][ds], KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[jj], mq, mk, s_acc[jj]);
                }
            }
            if (d0 + DC >= D) { // scores complete: masked scaled values and this simdgroup's partial row max
                float rmax = NEG_LARGE;
                const ulong q_abs = ulong(offset) + ulong(gq_row);
                _Pragma("unroll") for (uint jj = 0; jj < KT; ++jj) {
                    _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                        const uint k_pos = k0 + ((sg_g * KT + jj) << 3) + fn + e;
                        const bool ok = k_pos < k_end && gq_row < P.tq && ulong(k_pos) <= q_abs;
                        const float v = ok ? s_acc[jj].thread_elements()[e] * scale_log2 : NEG_LARGE;
                        valid[jj * 2u + e] = ok;
                        sv[jj * 2u + e] = v;
                        rmax = max(rmax, v);
                    }
                }
                rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
                rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
                xs[sg_m][sg_g][fm] = rmax; // the barrier below publishes it
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // K chunk consumed (and row maxima visible)
        }

        float rmax = xs[sg_m][0][fm];
        _Pragma("unroll") for (uint g = 1; g < NSG_D; ++g) {
            rmax = max(rmax, xs[sg_m][g][fm]);
        }
        float alpha = 1.0f;
        float new_m = m_row;
        if (rmax > NEG_LARGE) { // at least one valid key for this row in the tile
            new_m = max(m_row, rmax);
            alpha = (m_row > NEG_LARGE) ? fast::exp2(m_row - new_m) : 0.0f;
        }
        float psum = 0.0f;
        _Pragma("unroll") for (uint jj = 0; jj < KT; ++jj) {
            half2 ph;
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                const float p = valid[jj * 2u + e] ? fast::exp2(sv[jj * 2u + e] - new_m) : 0.0f;
                ph[e] = half(p);
                psum += float(ph[e]); // the half-rounded P that P V uses, so numerator and denominator match
            }
            simdgroup_half8x8 mp;
            mp.thread_elements()[0] = ph[0];
            mp.thread_elements()[1] = ph[1];
            simdgroup_store(mp, &Ps[sg_r0][(sg_g * KT + jj) << 3], BC + 8); // visible after the V chunk barrier
        }
        l_row = l_row * alpha + psum;
        m_row = new_m;
        // Rescale O by diag(alpha) as a matrix multiply (see flash_attn_t1.metal); skipped when no row moved.
        if (simd_any(alpha != 1.0f)) {
            simdgroup_float8x8 dg;
            dg.thread_elements()[0] = (fm == fn) ? alpha : 0.0f;
            dg.thread_elements()[1] = (fm == fn + 1u) ? alpha : 0.0f;
            const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll") for (uint db = 0; db < DB_SUB; ++db) {
                simdgroup_multiply_accumulate(o_acc[db], dg, o_acc[db], zero);
            }
        }

        device const KVT* v_row = V + addr;
        for (uint d0 = 0u; d0 < D_SUB; d0 += DC_SUB) {
            _Pragma("unroll") for (uint g = 0u; g < NSG_D; ++g) {
                _Pragma("unroll") for (uint c4 = ld_c4; c4 < DC_SUB / 4u; c4 += KV_TH_PER_ROW) {
                    const uint c = c4 << 2;
                    const half4 x = in_k ? t1_fa_load4<KVT>(v_row + g * D_SUB + d0 + c, vec4) : half4(0.0h);
                    *(threadgroup half4*)&KVs[ld_r][(g * DC_SUB) + c] = t1_fa_paged_finite(x, gk, tile_nonfinite);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // V slice (and, first time, Ps) ready

            _Pragma("unroll") for (uint ks = 0u; ks < BC; ks += 8u) {
                simdgroup_half8x8 mp;
                simdgroup_load(mp, &Ps[sg_r0][ks], BC + 8);
                _Pragma("unroll") for (uint j = 0; j < (DC_SUB >> 3); ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, &KVs[ks][kv_d0 + (j << 3)], KV_STRIDE);
                    simdgroup_multiply_accumulate(o_acc[(d0 >> 3) + j], mp, mv, o_acc[(d0 >> 3) + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // KVs (and, last time, Ps / xs) consumed
        }
    }

    // Epilogue: row sum over the row's four lanes and the NSG_D simdgroups, normalise, store through KVs.
    l_row += simd_shuffle_xor(l_row, ushort(1));
    l_row += simd_shuffle_xor(l_row, ushort(8));
    xs[sg_m][sg_g][fm] = l_row;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l_tot = 0.0f;
    _Pragma("unroll") for (uint g = 0; g < NSG_D; ++g) {
        l_tot += xs[sg_m][g][fm];
    }
    const uint visible = uint(min(ulong(len), ulong(offset) + ulong(gq_row) + 1ul));
    const bool scalar = atomic_load_explicit(&tile_nonfinite, memory_order_relaxed) < visible
        || atomic_load_explicit(&q_nonfinite[sg_r0 + fm], memory_order_relaxed) == 0u;
    const bool row_ok = visible != 0u && l_tot > 0.0f && !t1_paged_nan(l_tot);
    threadgroup float* cs = (threadgroup float*)&KVs[0][0] + sg_id * 64u;
    _Pragma("unroll") for (uint db = 0; db < DB_SUB; ++db) {
        simdgroup_store(o_acc[db], cs, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gq_row < P.tq) {
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                const uint col = d_off + (db << 3) + fn + e;
                const ulong row = q_base + ulong(gq_row) * D;
                const float value = scalar
                    ? t1_fa_paged_visible<QT, KVT, D>(Q + row, K, V, table, P, kv_h, visible, col)
                    : (row_ok ? cs[fm * 8u + fn + e] / l_tot : as_type<float>(0x7fc00000u));
                O[row + col] = t1_store_exact<QT>(value);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_PAGED_FLASH_WIDE_INST(DTAG, QT, KVT, D, NSG_D)                                             \
    template [[host_name("t1_attn_flash_prefill_paged_d" #D "_" #DTAG)]]                                 \
    [[kernel]] void t1_attn_flash_prefill_paged_wide<QT, KVT, D, NSG_D>(                                 \
        device const QT*, device const KVT*, device const KVT*, device const uint*, \
        device const uint*, device const uint*, device QT*,                        \
        constant T1PagedAttnParams&, uint3, uint, uint, uint);

#define RX_T1_PAGED_FLASH_WIDE_ALL(DTAG, QT, KVT)                                                        \
    RX_T1_PAGED_FLASH_WIDE_INST(DTAG, QT, KVT, 256, 2)                                                   \
    RX_T1_PAGED_FLASH_WIDE_INST(DTAG, QT, KVT, 512, 4)

RX_T1_PAGED_FLASH_WIDE_ALL(f32, float, float)
RX_T1_PAGED_FLASH_WIDE_ALL(f16, half, half)
RX_T1_PAGED_FLASH_WIDE_ALL(bf16, bfloat, bfloat)
RX_T1_PAGED_FLASH_WIDE_ALL(f32_kvf16, float, half)
RX_T1_PAGED_FLASH_WIDE_ALL(f32_kvbf16, float, bfloat)
