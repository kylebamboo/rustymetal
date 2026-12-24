// Tier T1 `simdgroup_matrix` MLA decode attention (`ExecMode::Fast`, `tq in 1..=4`, `dk` and `dv` multiples of 64,
// `dk <= 576`, f16 latent, or bf16 latent on Apple9+). Depends on `struct T1MlaParams` and `t1_mla_is_nan` declared
// earlier in `mla_attn_t1.metal` (`FAST_SOURCES` order) and writes the same split partials (`[m, l, o[dv]]` per
// flattened `(h, qi)` row and split), so `t1_attn_mla_reduce` merges them unchanged.
//
// One threadgroup owns 8 contiguous `(h, qi)` rows (`r = h * tq + qi`, the M dimension of every 8x8 tile), one batch
// element and one split of the keys, dispatched over grid `(ceil(H * tq / 8), splits, B)` so row-groups share each
// latent split in SLC. Inside a threadgroup, simdgroup `s` owns a 64-column slice (`dk / 64` simdgroups), loads it
// from device memory with 16-byte lane loads (kept in registers across softmax), restages it through a private
// threadgroup tile and feeds it to the matrix unit as K (scores) and V (output). For causal `tq > 1`, Phase A runs
// the unmasked `simdgroup_matrix` loop over `[k_lo, min(k_hi, offset + 1))` (identical to `tq == 1`), stores `o_acc`
// to `partials`, and Phase B runs a post-store `<= 3`-key diagonal epilogue over `[max(k_lo, offset + 1), k_hi)`
// reusing freed `Sp` and `Dm` (0 B extra SRAM, 0 extra hot regs, exact causal NaN isolation).

#define MM_BK 32u      // keys per block (4 key tiles)
#define MM_KT 4u
#define MM_MAXSG 9u    // dk / 64 for dk <= 576

template <typename QT, typename KVT>
[[kernel]] void t1_attn_mla_decode_mm(
    device const QT*      Q        [[buffer(0)]],
    device const KVT*     KV_lat   [[buffer(1)]],
    device float*         partials [[buffer(2)]],
    constant T1MlaParams& P        [[buffer(3)]],
    uint3                 tg       [[threadgroup_position_in_grid]],
    uint                  sg_id    [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint BK = MM_BK;
    constexpr uint KT = MM_KT;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint row_group = tg.x;
    const uint sp = tg.y;
    const uint b = tg.z;
    const uint n_rows = P.h * P.tq;
    const uint r0 = row_group * 8u;
    if (sp >= P.splits || r0 >= n_rows || b >= P.b) return;
    const uint nr = min(8u, n_rows - r0);
    const uint nsg = P.dk >> 6;
    const uint nsgv = P.dv >> 6;

    const uint k_end = (P.causal != 0u)
        ? uint(min(ulong(P.tk), ulong(P.offset) + ulong(P.tq)))
        : P.tk;
    const uint chunk = (((k_end + P.splits - 1u) / P.splits) + (BK - 1u)) & ~(BK - 1u);
    const uint k_lo = sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(P.dv) + 2ul;
    const ulong row0 = ulong(b) * ulong(n_rows) + ulong(r0);
    device float* p_row0 = partials + (row0 * P.splits + sp) * part_stride;
    const ulong row_step = ulong(P.splits) * part_stride;

    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane < nr) {
            p_row0[ulong(lane) * row_step] = NEG_LARGE;
            p_row0[ulong(lane) * row_step + 1ul] = 0.0f;
        }
        return;
    }

    const uint k_common_hi = (P.causal != 0u && P.tq > 1u)
        ? uint(min(ulong(k_hi), ulong(P.offset) + 1ul))
        : k_hi;
    const uint k_diag_lo = max(k_lo, k_common_hi);

    alignas(16) threadgroup float Sp[2u * MM_MAXSG * 8u * BK]; // [chain][simdgroup][row][key] partial scores (flat)
    alignas(16) threadgroup float Pt[2u][8u * BK];             // [parity][row][key] probabilities
    alignas(16) threadgroup float Dm[2u][64];                  // [parity] diagonal of the rescale factors
    alignas(16) threadgroup KVT Kst[MM_MAXSG][8u * 72u];
    threadgroup float Mst[8];
    threadgroup float Lst[8];
    for (uint i = sg_id * 32u + lane; i < 128u; i += nsg * 32u) Dm[i >> 6][i & 63u] = 0.0f;
    if (sg_id == 0u && lane < 8u) {
        Mst[lane] = NEG_LARGE;
        Lst[lane] = 0.0f;
    }

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);                // key row of the 8x8 fragment this lane owns
    const uint pi = (((qid & 2u) * 2u) + (lane & 1u) * 2u) >> 1;    // 16-byte piece (8 columns) of a 32-column group
    threadgroup KVT* kst = &Kst[sg_id][0];
    const ulong qb = P.q_off + row0 * P.dk;

    // Q^T tiles for this simdgroup's 64-column slice (B operand: row = latent column, column = flattened row)
    simdgroup_float8x8 qt[8];
    if (k_lo < k_common_hi) {
        threadgroup float* qf = &Sp[0] + sg_id * 512u; // staging for the float query tile; Sp is idle until the barrier below
        for (uint e = lane; e < 8u * 64u; e += 32u) {
            const uint r = e >> 6;
            const uint c = e & 63u;
            qf[r * 64u + c] = (r < nr) ? t1_to_f32(Q[qb + ulong(r) * P.dk + sg_id * 64u + c]) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint j = 0; j < 8u; ++j) simdgroup_load(qt[j], qf + j * 8u, 64u, ulong2(0, 0), true);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint dk = P.dk;
    device const KVT* lane_col = KV_lat + P.kv_off + ulong(b) * P.kv_bs + ulong(sg_id) * 64ul + ulong(pi) * 8ul;

    simdgroup_float8x8 o_acc[8];
    _Pragma("unroll") for (uint j = 0; j < 8u; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const simdgroup_float8x8 zero8 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 raw[KT][2];
    bool first = true;
    uint par = 0u;
    for (uint k0 = k_lo; k0 < k_common_hi; k0 += BK) {
        _Pragma("unroll") for (uint kt = 0; kt < KT; ++kt) {
            const uint key = min(k0 + kt * 8u + fm, k_common_hi - 1u);
            device const KVT* rp = lane_col + ulong(key) * dk;
            raw[kt][0] = *reinterpret_cast<device const uint4*>(rp);
            raw[kt][1] = *reinterpret_cast<device const uint4*>(rp + 32u);
        }
        const uint nvalid = min(BK, k_common_hi - k0);

        _Pragma("unroll") for (uint kt = 0; kt < KT; ++kt) {
            *reinterpret_cast<threadgroup uint4*>(kst + fm * 72u + pi * 8u) = raw[kt][0];
            *reinterpret_cast<threadgroup uint4*>(kst + fm * 72u + 32u + pi * 8u) = raw[kt][1];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<KVT, 8, 8> a[8];
            _Pragma("unroll") for (uint j = 0; j < 8u; ++j) simdgroup_load(a[j], kst + j * 8u, 72u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 s0 = zero8;
            simdgroup_float8x8 s1 = zero8;
            _Pragma("unroll") for (uint j = 0; j < 8u; j += 2u) {
                simdgroup_multiply_accumulate(s0, a[j], qt[j], s0);
                simdgroup_multiply_accumulate(s1, a[j + 1u], qt[j + 1u], s1);
            }
            simdgroup_store(s0, &Sp[sg_id * 8u * BK + kt * 8u], BK, ulong2(0, 0), true);
            simdgroup_store(s1, &Sp[MM_MAXSG * 8u * BK + sg_id * 8u * BK + kt * 8u], BK, ulong2(0, 0), true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // softmax: simdgroup h (h < 8) owns head h, lane = key (a threadgroup with fewer than 8 simdgroups loops)
        for (uint h = sg_id; h < 8u; h += nsg) {
            const bool ok = lane < nvalid;
            float sc = 0.0f;
            float sc1 = 0.0f;
            _Pragma("unroll") for (uint s2 = 0; s2 < MM_MAXSG; ++s2) {
                if (s2 < nsg) {
                    sc += Sp[(s2 * 8u + h) * BK + lane];
                    sc1 += Sp[MM_MAXSG * 8u * BK + (s2 * 8u + h) * BK + lane];
                }
            }
            sc = ok ? (sc + sc1) * P.scale : NEG_LARGE;
            const float rmax = simd_max(sc);
            const float m_old = Mst[h];
            const float new_m = first ? rmax : max(m_old, rmax);
            const float al = first ? 0.0f : fast::exp2((m_old - new_m) * LOG2E);
            const float pv = ok ? fast::exp2((sc - new_m) * LOG2E) : 0.0f;
            const float rsum = simd_sum(pv);
            Pt[par][h * BK + lane] = pv;
            if (lane == 0u) {
                Lst[h] = first ? rsum : (Lst[h] * al + rsum);
                Mst[h] = new_m;
                Dm[par][h * 9u] = al;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id < nsgv) {
            if (!first) {
                bool need = false;
                _Pragma("unroll") for (uint r = 0; r < 8u; ++r) need = need || (Dm[par][r * 9u] != 1.0f);
                if (need) {
                    simdgroup_float8x8 dm;
                    simdgroup_load(dm, &Dm[par][0], 8);
                    _Pragma("unroll") for (uint j = 0; j < 8u; ++j) {
                        simdgroup_float8x8 t;
                        simdgroup_multiply_accumulate(t, dm, o_acc[j], zero8);
                        o_acc[j] = t;
                    }
                }
            }
            _Pragma("unroll") for (uint kt = 0; kt < KT; ++kt) {
                if (kt * 8u < nvalid) {
                    simdgroup_float8x8 pm;
                    simdgroup_load(pm, &Pt[par][kt * 8u], BK);
                    *reinterpret_cast<threadgroup uint4*>(kst + fm * 72u + pi * 8u) = raw[kt][0];
                    *reinterpret_cast<threadgroup uint4*>(kst + fm * 72u + 32u + pi * 8u) = raw[kt][1];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_matrix<KVT, 8, 8> a[8];
                    _Pragma("unroll") for (uint j = 0; j < 8u; ++j) simdgroup_load(a[j], kst + j * 8u, 72u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    _Pragma("unroll") for (uint j = 0; j < 8u; ++j) simdgroup_multiply_accumulate(o_acc[j], pm, a[j], o_acc[j]);
                }
            }
        }
        first = false;
        par ^= 1u;
    }

    // Store Phase A outputs before Phase B (`o_acc`, `raw`, `qt` are dead; `Sp` & `Dm` are free after barrier).
    if (!first && sg_id < nsgv) {
        threadgroup float* ot = &Sp[sg_id * 64u]; // every simdgroup is past its last Sp read (barrier above)
        _Pragma("unroll") for (uint j = 0; j < 8u; ++j) {
            simdgroup_store(o_acc[j], ot, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint r = e >> 3;
                if (r < nr) p_row0[ulong(r) * row_step + 2ul + sg_id * 64u + j * 8u + (e & 7u)] = ot[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Phase B: post-store `<= 3`-key causal diagonal epilogue (`k_diag_lo .. k_hi`, uniform across TG).
    // Masked causal keys never enter Q·K or P·V, preserving exact causal NaN isolation with 0 B extra SRAM.
    if (k_diag_lo < k_hi) {
        const float qnan = as_type<float>(0x7fc00000u);
        const ulong kv_base = P.kv_off + ulong(b) * P.kv_bs + ulong(sg_id) * 64ul;
        // Phase A stored o_acc to device `partials` under the 8x8 MMA lane map; Phase B reads
        // those slots from different lanes, so fence both device and threadgroup memory (MSL §6.9).
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (sg_id == 0u && lane < nr) {
            Dm[1][lane] = (!first) ? 1.0f : 0.0f;
        }
        for (uint kd = k_diag_lo; kd < k_hi; ++kd) {
            device const KVT* kv_sg = KV_lat + kv_base + ulong(kd) * ulong(dk);
            const float kv0 = t1_to_f32(kv_sg[lane]);
            const float kv1 = t1_to_f32(kv_sg[32u + lane]);
            const bool kv_nan = t1_mla_is_nan(kv0) || t1_mla_is_nan(kv1);
            for (uint lr = 0u; lr < nr; ++lr) {
                const uint qi = (r0 + lr) % P.tq;
                if (ulong(kd) < min(ulong(P.tk), ulong(P.offset) + ulong(qi) + 1ul)) {
                    device const QT* q_sg = Q + qb + ulong(lr) * ulong(dk) + ulong(sg_id) * 64ul;
                    const float q0 = t1_to_f32(q_sg[lane]);
                    const float q1 = t1_to_f32(q_sg[32u + lane]);
                    const float prod = fma(q0, kv0, q1 * kv1);
                    const float partial = simd_sum(prod);
                    const bool d_nan = simd_any(kv_nan || t1_mla_is_nan(q0) || t1_mla_is_nan(q1) || t1_mla_is_nan(prod) || t1_mla_is_nan(partial));
                    if (lane == 0u) {
                        Sp[sg_id * 8u + lr] = d_nan ? qnan : partial;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && lane < nr) {
                const uint lr = lane;
                const uint qi = (r0 + lr) % P.tq;
                if (ulong(kd) < min(ulong(P.tk), ulong(P.offset) + ulong(qi) + 1ul)) {
                    float sc = 0.0f;
                    bool any_nan = false;
                    for (uint s2 = 0u; s2 < nsg; ++s2) {
                        const float p = Sp[s2 * 8u + lr];
                        if (t1_mla_is_nan(p)) any_nan = true;
                        sc += p;
                    }
                    sc *= P.scale;
                    if (t1_mla_is_nan(sc)) any_nan = true;
                    const float m_old = Mst[lr];
                    const float l_old = Lst[lr];
                    const bool prev_nan = t1_mla_is_nan(m_old) || t1_mla_is_nan(l_old);
                    if (any_nan || prev_nan) {
                        Mst[lr] = qnan;
                        Lst[lr] = qnan;
                        Dm[0][lr] = 0.0f;
                        Dm[0][8u + lr] = qnan;
                        Dm[0][16u + lr] = 1.0f;
                        Dm[1][lr] = 1.0f;
                    } else {
                        const bool has_prev = (Dm[1][lr] != 0.0f);
                        const float new_m = has_prev ? max(m_old, sc) : sc;
                        const float al = has_prev ? fast::exp2((m_old - new_m) * LOG2E) : 0.0f;
                        const float pv = fast::exp2((sc - new_m) * LOG2E);
                        const bool step_nan = t1_mla_is_nan(new_m) || t1_mla_is_nan(al) || t1_mla_is_nan(pv);
                        Mst[lr] = step_nan ? qnan : new_m;
                        Lst[lr] = step_nan ? qnan : (has_prev ? (l_old * al + pv) : pv);
                        Dm[0][lr] = al;
                        Dm[0][8u + lr] = step_nan ? qnan : pv;
                        Dm[0][16u + lr] = has_prev ? 2.0f : 1.0f;
                        Dm[1][lr] = 1.0f;
                    }
                } else {
                    Dm[0][16u + lr] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id < nsgv) {
                for (uint lr = 0u; lr < nr; ++lr) {
                    const float mode = Dm[0][16u + lr];
                    if (mode != 0.0f) {
                        const float al = Dm[0][lr];
                        const float pv = Dm[0][8u + lr];
                        device float* dst = p_row0 + ulong(lr) * row_step + 2ul + ulong(sg_id) * 64ul;
                        if (mode > 1.5f) {
                            dst[lane] = fma(pv, kv0, dst[lane] * al);
                            dst[32u + lane] = fma(pv, kv1, dst[32u + lane] * al);
                        } else {
                            dst[lane] = pv * kv0;
                            dst[32u + lane] = pv * kv1;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_id == 0u && lane < nr) {
        p_row0[ulong(lane) * row_step] = Mst[lane];
        p_row0[ulong(lane) * row_step + 1ul] = Lst[lane];
    }
}

#define RX_T1_MLA_MM(TAG, QT, KVT)                                                                 \
    template [[host_name("t1_attn_mla_decode_mm_" #TAG)]]                                          \
    [[kernel]] void t1_attn_mla_decode_mm<QT, KVT>(                                                \
        device const QT*, device const KVT*, device float*, constant T1MlaParams&,                 \
        uint3, uint, uint);

RX_T1_MLA_MM(f16, half, half)
RX_T1_MLA_MM(f32_f16, float, half)
// A bf16 latent is staged as bfloat (never narrowed to half: half overflows above 65504 and flushes below 6e-8), which
// needs the native bfloat matrix of Apple9+; elsewhere these two are absent and the host keeps the scalar kernel.
#ifdef RX_T1_BF16_SIMDGROUP
RX_T1_MLA_MM(bf16, bfloat, bfloat)
RX_T1_MLA_MM(f32_bf16, float, bfloat)
#endif
