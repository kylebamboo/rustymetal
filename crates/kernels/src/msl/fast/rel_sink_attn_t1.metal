// Tier T1 simdgroup_matrix Inkling 2 relative-position + dynamic zero-sink Flash prefill
// (`ExecMode::Fast`, `Tq >= 16`, `D in {64, 128, 256}`).
// Mirrors `flash_attn_t1.metal` (`BR = 32, BC = 32, DC = 64`, `128` threads = 4 SGs) with:
//   - in-register `RT[b, h, gq, min(q_abs - k_pos, extent)]` bias added after `scale * Q.K`
//   - exact online dynamic zero-sink softmax via `m_row = 0.0f, l_row = 1.0f` initialization.

struct T1RelSinkParams {
    uint b, h, hkv, tq;
    uint tk, d, offset, window;
    uint extent, ring;
    float scale, _pad1;
    ulong kv_hs;
    ulong k_off;
    ulong v_off;
    ulong rt_off;
};


template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_rel_sink_prefill(
    device const QT*          Q  [[buffer(0)]],
    device const KVT*         K  [[buffer(1)]],
    device const KVT*         V  [[buffer(2)]],
    device const float*       RT [[buffer(3)]],
    device QT*                O  [[buffer(4)]],
    constant T1RelSinkParams& P  [[buffer(5)]],
    uint3                     tg [[threadgroup_position_in_grid]],
    uint                      tid [[thread_index_in_threadgroup]],
    uint                      sg_id [[simdgroup_index_in_threadgroup]],
    uint                      lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    constexpr uint DC = 64;
    constexpr uint Q_STRIDE = D + 8;
    constexpr uint KV_STRIDE = DC + 8;
    constexpr uint DB = D / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint q0 = tg.x * BR;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    if (b >= P.b || q0 >= P.tq) return;

    const uint kv_h = h / (P.h / P.hkv);
    const ulong q_base = (ulong(bh) * P.tq) * D;
    const ulong k_base = P.k_off + ulong(b * P.hkv + kv_h) * P.kv_hs;
    const ulong v_base = P.v_off + ulong(b * P.hkv + kv_h) * P.kv_hs;
    const ulong rt_stride = ulong(P.extent) + 1ul;
    const ulong rt_base = P.rt_off + (ulong(bh) * P.tq) * rt_stride;

    threadgroup half Qs[BR][Q_STRIDE];
    threadgroup half KVs[BC][KV_STRIDE];
    threadgroup float Ss[BR][BC];
    threadgroup half Ps[BR][BC + 8];

    for (uint idx = tid; idx < BR * D; idx += 128u) {
        const uint r = idx / D;
        const uint c = idx % D;
        const uint gq = q0 + r;
        Qs[r][c] = (gq < P.tq) ? half(t1_to_f32(Q[q_base + ulong(gq) * D + c])) : half(0.0h);
    }

    // Dynamic zero-sink initialization: implicit sink at score 0.0 with zero V contribution
    const uint sg_r0 = sg_id * 8u;
    float m_row[8];
    float l_row[8];
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
        m_row[r] = 0.0f;
        l_row[r] = 1.0f;
    }

    simdgroup_float8x8 o_acc[DB];
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    const uint k_end = min(P.tk, P.offset + q_last + 1u);
    uint k_start = 0u;
    if (P.window > 0u && P.offset + q0 + 1u > P.window) {
        k_start = (P.offset + q0 + 1u - P.window) & ~31u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = P.ring != 0u && P.tk > P.ring ? P.tk - P.ring : 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += BC) {
        const uint tile_first = max(k0, first);
        const uint tile_row = P.ring == 0u ? tile_first : tile_first % P.ring;
        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint gk = k0 + r;
                const uint row = tile_row + (gk - tile_first);
                const uint pk = P.ring != 0u && row >= P.ring ? row - P.ring : row;
                KVs[r][c] = (gk >= first && gk < P.tk) ? half(t1_to_f32(K[k_base + ulong(pk) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll") for (uint ds = 0; ds < DC; ds += 8u) {
                simdgroup_half8x8 mq;
                simdgroup_load(mq, &Qs[sg_r0][d0 + ds], Q_STRIDE);
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, &KVs[j * 8u][ds], KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(s_acc[j], &Ss[sg_r0][j * 8u], BC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float alpha[8];
        bool need_rescale = false;
        const uint k_pos = k0 + lane;
        const bool k_in = k_pos < P.tk;
        _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
            const uint gq = q0 + sg_r0 + r;
            bool valid = k_in && (gq < P.tq);
            uint q_abs = 0u;
            if (valid) {
                q_abs = P.offset + gq;
                valid = (k_pos <= q_abs);
                if (valid && P.window > 0u) {
                    valid = (k_pos + P.window > q_abs);
                }
            }
            const bool any_valid = simd_any(valid);
            if (!any_valid) {
                alpha[r] = 1.0f;
                Ps[sg_r0 + r][lane] = half(0.0h);
                continue;
            }
            float val = NEG_LARGE;
            if (valid) {
                const uint dist = min(q_abs - k_pos, P.extent);
                val = Ss[sg_r0 + r][lane] * P.scale + RT[rt_base + ulong(gq) * rt_stride + dist];
            }
            const float rmax = simd_max(val);
            const float new_m = max(m_row[r], rmax);
            const float a = fast::exp2((m_row[r] - new_m) * LOG2E);
            const float p = valid ? fast::exp2((val - new_m) * LOG2E) : 0.0f;
            const float rsum = simd_sum(p);
            l_row[r] = l_row[r] * a + rsum;
            m_row[r] = new_m;
            alpha[r] = a;
            if (a != 1.0f) {
                need_rescale = true;
            }
            Ps[sg_r0 + r][lane] = half(p);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            _Pragma("unroll") for (uint db = 0; db < DB; db += 4u) {
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(o_acc[db + j], &Ss[sg_r0][j * 8u], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint lr = 0; lr < 8u; ++lr) {
                    Ss[sg_r0 + lr][lane] *= alpha[lr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                    simdgroup_load(o_acc[db + j], &Ss[sg_r0][j * 8u], BC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint d0 = 0; d0 < D; d0 += DC) {
            for (uint idx = tid; idx < BC * DC; idx += 128u) {
                const uint r = idx / DC;
                const uint c = idx % DC;
                const uint gk = k0 + r;
                const uint row = tile_row + (gk - tile_first);
                const uint pk = P.ring != 0u && row >= P.ring ? row - P.ring : row;
                KVs[r][c] = (gk >= first && gk < P.tk) ? half(t1_to_f32(V[v_base + ulong(pk) * D + d0 + c])) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll") for (uint ks = 0; ks < BC; ks += 8u) {
                simdgroup_half8x8 mp;
                simdgroup_load(mp, &Ps[sg_r0][ks], BC + 8);
                _Pragma("unroll") for (uint j = 0; j < DC / 8u; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, &KVs[ks][j * 8u], KV_STRIDE);
                    simdgroup_multiply_accumulate(o_acc[(d0 / 8u) + j], mp, mv, o_acc[(d0 / 8u) + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        simdgroup_store(o_acc[db], &Ss[sg_r0][0], BC);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            const uint gq = q0 + sg_r0 + lr;
            if (gq < P.tq) {
                const float out_v = Ss[sg_r0 + lr][lc] / l_row[lr];
                O[q_base + ulong(gq) * D + db * 8u + lc] = t1_from_f32<QT>(out_v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_RELSINK_INST(DTAG, QT, KVT, D)                                                       \
    template [[host_name("t1_attn_rel_sink_prefill_d" #D "_" #DTAG)]]                              \
    [[kernel]] void t1_attn_rel_sink_prefill<QT, KVT, D>(                                          \
        device const QT*, device const KVT*, device const KVT*, device const float*,               \
        device QT*, constant T1RelSinkParams&, uint3, uint, uint, uint);

#define RX_T1_RELSINK_ALL_D(DTAG, QT, KVT)                                                         \
    RX_T1_RELSINK_INST(DTAG, QT, KVT, 64)                                                          \
    RX_T1_RELSINK_INST(DTAG, QT, KVT, 128)                                                         \
    RX_T1_RELSINK_INST(DTAG, QT, KVT, 256)

RX_T1_RELSINK_ALL_D(f32, float, float)
RX_T1_RELSINK_ALL_D(f16, half, half)
RX_T1_RELSINK_ALL_D(bf16, bfloat, bfloat)
RX_T1_RELSINK_ALL_D(f32_kvf16, float, half)
RX_T1_RELSINK_ALL_D(f32_kvbf16, float, bfloat)

// Decode (`Tq <= 4`): head-grouped `BK=2` register-blocked split-K (no K/V tile staging). Pass 1
// `t1_attn_rel_sink_decode_*` groups up to `G_BLK` query heads sharing `(b, kv_h, qi)` (`G_BLK = 8/4/2`
// for `D = 64/128/256`, keeping `G_BLK * EPT == 16` registers per thread and 8 KiB merge SRAM),
// hoists the loop-invariant `RT[extent]` tail, skips `o_sg` rescaling when `m_tile <= m_sg`, defers
// `V` loads until after `K` dot products, and writes per `(row, split)` partials in the exact layout
// consumed by untouched pass 2 `t1_attn_rel_sink_decode_reduce_*`.
template <typename KVT, uint D, uint G_BLK, bool RING>
inline __attribute__((always_inline)) void t1_rel_sink_grouped_keys(
    device const KVT* K, device const KVT* V, device const float* RT, constant T1RelSinkParams& P,
    uint k_lo, uint k_hi, uint q_abs, uint sg_id, uint lane, ulong k_base, ulong v_base,
    uint nh, bool head_lane, ulong my_rt_base, float my_rt_tail,
    thread float (*qv)[D / 32u], thread float (*o_sg)[D / 32u],
    thread float& my_m, thread float& my_l
) {
    constexpr uint EPT = D / 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;
    uint kp = k_lo + sg_id * 2u;
    uint row = RING ? kp % P.ring : 0u;
    const uint step = RING ? 8u % P.ring : 0u;
    for (; kp + 1u < k_hi; kp += 8u) {
        const uint pk = RING ? row : kp;
        const uint pk1 = RING && pk + 1u == P.ring ? 0u : pk + 1u;
        const vec<KVT, EPT> k0 = reinterpret_cast<device const vec<KVT, EPT>*>(K + k_base + ulong(pk) * D)[lane];
        const vec<KVT, EPT> k1 = reinterpret_cast<device const vec<KVT, EPT>*>(K + k_base + ulong(pk1) * D)[lane];
        const uint dist0 = q_abs - kp;
        const uint dist1 = dist0 - 1u;

        float my_s0 = NEG_LARGE;
        float my_s1 = NEG_LARGE;
        _Pragma("unroll") for (uint g = 0u; g < G_BLK; ++g) {
            if (g < nh) {
                float d0 = 0.0f;
                float d1 = 0.0f;
                _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                    d0 = fma(qv[g][i], float(k0[i]), d0);
                    d1 = fma(qv[g][i], float(k1[i]), d1);
                }
                const float sum0 = simd_sum(d0);
                const float sum1 = simd_sum(d1);
                if (lane == g) {
                    my_s0 = sum0;
                    my_s1 = sum1;
                }
            }
        }

        float my_a = 1.0f;
        float my_p0 = 0.0f;
        float my_p1 = 0.0f;
        ushort my_skip = 1u;
        if (head_lane) {
            const float b0 = (dist0 < P.extent) ? RT[my_rt_base + dist0] : my_rt_tail;
            const float b1 = (dist1 < P.extent) ? RT[my_rt_base + dist1] : my_rt_tail;
            const float s0 = my_s0 * P.scale + b0;
            const float s1 = my_s1 * P.scale + b1;
            const float m_tile = max(s0, s1);
            if (my_l > 0.0f && m_tile <= my_m) {
                my_p0 = fast::exp2((s0 - my_m) * LOG2E);
                my_p1 = fast::exp2((s1 - my_m) * LOG2E);
                my_l += my_p0 + my_p1;
            } else {
                my_skip = 0u;
                const float new_m = (my_l > 0.0f) ? max(my_m, m_tile) : m_tile;
                my_a = (my_l > 0.0f) ? fast::exp2((my_m - new_m) * LOG2E) : 0.0f;
                my_p0 = fast::exp2((s0 - new_m) * LOG2E);
                my_p1 = fast::exp2((s1 - new_m) * LOG2E);
                my_l = fma(my_l, my_a, my_p0 + my_p1);
                my_m = new_m;
            }
        }

        const vec<KVT, EPT> v0 = reinterpret_cast<device const vec<KVT, EPT>*>(V + v_base + ulong(pk) * D)[lane];
        const vec<KVT, EPT> v1 = reinterpret_cast<device const vec<KVT, EPT>*>(V + v_base + ulong(pk1) * D)[lane];

        _Pragma("unroll") for (uint g = 0u; g < G_BLK; ++g) {
            if (g < nh) {
                const float p0 = simd_shuffle(my_p0, ushort(g));
                const float p1 = simd_shuffle(my_p1, ushort(g));
                if (simd_shuffle(my_skip, ushort(g)) != 0u) {
                    _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                        o_sg[g][i] = fma(p1, float(v1[i]), fma(p0, float(v0[i]), o_sg[g][i]));
                    }
                } else {
                    const float a = simd_shuffle(my_a, ushort(g));
                    _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                        o_sg[g][i] = fma(p1, float(v1[i]), fma(p0, float(v0[i]), o_sg[g][i] * a));
                    }
                }
            }
        }
        if (RING) {
            row = row >= P.ring - step ? row - (P.ring - step) : row + step;
        }
    }

    if (kp < k_hi) {
        const uint pk = RING ? row : kp;
        const vec<KVT, EPT> kr = reinterpret_cast<device const vec<KVT, EPT>*>(K + k_base + ulong(pk) * D)[lane];
        const uint dist = q_abs - kp;
        float my_sc = NEG_LARGE;
        _Pragma("unroll") for (uint g = 0u; g < G_BLK; ++g) {
            if (g < nh) {
                float d = 0.0f;
                _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                    d = fma(qv[g][i], float(kr[i]), d);
                }
                const float sum = simd_sum(d);
                if (lane == g) {
                    my_sc = sum;
                }
            }
        }
        float my_a = 1.0f;
        float my_p = 0.0f;
        ushort my_skip = 1u;
        if (head_lane) {
            const float bias = (dist < P.extent) ? RT[my_rt_base + dist] : my_rt_tail;
            const float sc = my_sc * P.scale + bias;
            if (my_l > 0.0f && sc <= my_m) {
                my_p = fast::exp2((sc - my_m) * LOG2E);
                my_l += my_p;
            } else {
                my_skip = 0u;
                const float new_m = (my_l > 0.0f) ? max(my_m, sc) : sc;
                my_a = (my_l > 0.0f) ? fast::exp2((my_m - new_m) * LOG2E) : 0.0f;
                my_p = fast::exp2((sc - new_m) * LOG2E);
                my_l = fma(my_l, my_a, my_p);
                my_m = new_m;
            }
        }
        const vec<KVT, EPT> vr = reinterpret_cast<device const vec<KVT, EPT>*>(V + v_base + ulong(pk) * D)[lane];
        _Pragma("unroll") for (uint g = 0u; g < G_BLK; ++g) {
            if (g < nh) {
                const float p = simd_shuffle(my_p, ushort(g));
                if (simd_shuffle(my_skip, ushort(g)) != 0u) {
                    _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                        o_sg[g][i] = fma(p, float(vr[i]), o_sg[g][i]);
                    }
                } else {
                    const float a = simd_shuffle(my_a, ushort(g));
                    _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                        o_sg[g][i] = fma(p, float(vr[i]), o_sg[g][i] * a);
                    }
                }
            }
        }
    }
}

template <typename QT, typename KVT, uint D, uint G_BLK>
[[kernel]] void t1_attn_rel_sink_decode(
    device const QT*          Q        [[buffer(0)]],
    device const KVT*         K        [[buffer(1)]],
    device const KVT*         V        [[buffer(2)]],
    device const float*       RT       [[buffer(3)]],
    device float*             partials [[buffer(4)]],
    constant T1RelSinkParams& P        [[buffer(5)]],
    constant uint&            splits   [[buffer(6)]],
    uint3                     tg       [[threadgroup_position_in_grid]],
    uint                      sg_id    [[simdgroup_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]]
) {
    constexpr uint EPT = D / 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;

    const uint sp = tg.x;
    const uint grp = tg.y;
    const uint g_ratio = P.h / P.hkv;
    const uint g_tiles = (g_ratio + G_BLK - 1u) / G_BLK;
    const uint groups = P.b * P.hkv * P.tq * g_tiles;
    if (sp >= splits || grp >= groups) return;

    const uint qi = grp % P.tq;
    const uint t0 = grp / P.tq;
    const uint gt = t0 % g_tiles;
    const uint b_kv = t0 / g_tiles;
    const uint b = b_kv / P.hkv;
    const uint kv_h = b_kv % P.hkv;
    const uint g0 = gt * G_BLK;
    const uint nh = min(G_BLK, g_ratio - g0);
    const uint h0 = kv_h * g_ratio + g0;
    const uint row0 = (b * P.h + h0) * P.tq + qi;

    const uint q_abs = P.offset + qi;
    const uint k_end = min(P.tk, q_abs + 1u);
    const uint k_start = (P.window > 0u && q_abs + 1u > P.window) ? (q_abs + 1u - P.window) : 0u;
    const uint vis = (k_end > k_start) ? (k_end - k_start) : 0u;
    const uint chunk = (vis + splits - 1u) / splits;
    const uint k_lo = k_start + sp * chunk;
    const uint k_hi = min(k_end, k_lo + chunk);

    const ulong part_stride = ulong(D) + 2ul;
    if (k_lo >= k_hi) {
        if (sg_id == 0u && lane < nh) {
            device float* po = partials + ((ulong(row0) + ulong(lane) * ulong(P.tq)) * splits + sp) * part_stride;
            po[0] = NEG_LARGE;
            po[1] = 0.0f;
        }
        return;
    }

    const ulong kv_idx = ulong(b * P.hkv + kv_h);
    const ulong k_base = P.k_off + kv_idx * P.kv_hs;
    const ulong v_base = P.v_off + kv_idx * P.kv_hs;
    const ulong rt_stride = ulong(P.extent) + 1ul;

    float qv[G_BLK][EPT];
    float o_sg[G_BLK][EPT];
    _Pragma("unroll") for (uint g = 0u; g < G_BLK; ++g) {
        const bool active = (g < nh);
        const ulong q_base_g = (ulong(row0) + ulong(g) * ulong(P.tq)) * D;
        _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
            qv[g][i] = active ? t1_to_f32(Q[q_base_g + lane * EPT + i]) : 0.0f;
            o_sg[g][i] = 0.0f;
        }
    }

    // Lane `g` (`lane < G_BLK <= 8 < 32`) owns head `g`'s scalar softmax & hoisted `RT[extent]`
    // state so per-head scalars occupy 1 VGPR instead of `G_BLK` VGPRs (`kernelRegisterSpill=0` at `D=64, G_BLK=8`).
    const bool head_lane = (lane < nh);
    const ulong my_rt_base = head_lane
        ? (P.rt_off + (ulong(row0) + ulong(lane) * ulong(P.tq)) * rt_stride)
        : 0ul;
    float my_m = NEG_LARGE;
    float my_l = 0.0f;
    const float my_rt_tail = head_lane ? RT[my_rt_base + P.extent] : 0.0f;

    if (P.ring == 0u) {
        t1_rel_sink_grouped_keys<KVT, D, G_BLK, false>(K, V, RT, P, k_lo, k_hi, q_abs, sg_id, lane, k_base, v_base, nh, head_lane, my_rt_base, my_rt_tail, qv, o_sg, my_m, my_l);
    } else {
        t1_rel_sink_grouped_keys<KVT, D, G_BLK, true>(K, V, RT, P, k_lo, k_hi, q_abs, sg_id, lane, k_base, v_base, nh, head_lane, my_rt_base, my_rt_tail, qv, o_sg, my_m, my_l);
    }

    threadgroup float M_s[4][G_BLK];
    threadgroup float L_s[4][G_BLK];
    threadgroup float O_s[4][G_BLK * D];
    if (head_lane) {
        M_s[sg_id][lane] = my_m;
        L_s[sg_id][lane] = my_l;
    }
    _Pragma("unroll") for (uint g = 0u; g < G_BLK; ++g) {
        if (g < nh) {
            _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
                O_s[sg_id][g * D + lane * EPT + i] = o_sg[g][i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = sg_id; g < nh; g += 4u) {
        float m_tot = NEG_LARGE;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            if (L_s[s][g] > 0.0f) m_tot = max(m_tot, M_s[s][g]);
        }
        float w_s[4];
        float l_tot = 0.0f;
        _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
            w_s[s] = (L_s[s][g] > 0.0f) ? fast::exp2((M_s[s][g] - m_tot) * LOG2E) : 0.0f;
            l_tot += L_s[s][g] * w_s[s];
        }
        device float* po = partials + ((ulong(row0) + ulong(g) * ulong(P.tq)) * splits + sp) * part_stride;
        if (lane == 0u) {
            po[0] = m_tot;
            po[1] = l_tot;
        }
        _Pragma("unroll") for (uint i = 0u; i < EPT; ++i) {
            const uint dd = lane * EPT + i;
            float acc = 0.0f;
            _Pragma("unroll") for (uint s = 0u; s < 4u; ++s) {
                acc = fma(w_s[s], O_s[s][g * D + dd], acc);
            }
            po[2u + dd] = acc;
        }
    }
}

template <typename QT>
[[kernel]] void t1_attn_rel_sink_decode_reduce(
    device const float*       partials [[buffer(0)]],
    device QT*                O        [[buffer(1)]],
    constant T1RelSinkParams& P        [[buffer(2)]],
    constant uint&            splits   [[buffer(3)]],
    uint3                     tg       [[threadgroup_position_in_grid]],
    uint                      lane     [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    const uint d_idx = tg.x * 32u + lane;
    const uint row = tg.y;
    if (d_idx >= P.d || row >= P.b * P.h * P.tq) return;
    const ulong part_stride = ulong(P.d) + 2ul;
    const ulong base = ulong(row) * splits * part_stride;

    float m_tot = 0.0f; // the zero sink
    for (uint s = 0; s < splits; ++s) {
        const ulong po = base + ulong(s) * part_stride;
        if (partials[po + 1ul] > 0.0f) m_tot = max(m_tot, partials[po]);
    }
    float l_tot = fast::exp2((0.0f - m_tot) * LOG2E);
    float o_tot = 0.0f;
    for (uint s = 0; s < splits; ++s) {
        const ulong po = base + ulong(s) * part_stride;
        const float ls = partials[po + 1ul];
        if (ls > 0.0f) {
            const float w = fast::exp2((partials[po] - m_tot) * LOG2E);
            l_tot += ls * w;
            o_tot = fma(w, partials[po + 2ul + d_idx], o_tot);
        }
    }
    O[ulong(row) * P.d + d_idx] = t1_from_f32<QT>(o_tot / l_tot);
}

#define RX_T1_RELSINK_DEC_INST(DTAG, QT, KVT, D, G_BLK)                                            \
    template [[host_name("t1_attn_rel_sink_decode_d" #D "_" #DTAG)]]                               \
    [[kernel]] void t1_attn_rel_sink_decode<QT, KVT, D, G_BLK>(                                    \
        device const QT*, device const KVT*, device const KVT*, device const float*,               \
        device float*, constant T1RelSinkParams&, constant uint&, uint3, uint, uint);

#define RX_T1_RELSINK_DEC_ALL_D(DTAG, QT, KVT)                                                     \
    RX_T1_RELSINK_DEC_INST(DTAG, QT, KVT, 64, 8)                                                   \
    RX_T1_RELSINK_DEC_INST(DTAG, QT, KVT, 128, 4)                                                  \
    RX_T1_RELSINK_DEC_INST(DTAG, QT, KVT, 256, 2)

RX_T1_RELSINK_DEC_ALL_D(f32, float, float)
RX_T1_RELSINK_DEC_ALL_D(f16, half, half)
RX_T1_RELSINK_DEC_ALL_D(bf16, bfloat, bfloat)
RX_T1_RELSINK_DEC_ALL_D(f32_kvf16, float, half)
RX_T1_RELSINK_DEC_ALL_D(f32_kvbf16, float, bfloat)

#define RX_T1_RELSINK_RED(DTAG, QT)                                                                \
    template [[host_name("t1_attn_rel_sink_decode_reduce_" #DTAG)]]                                \
    [[kernel]] void t1_attn_rel_sink_decode_reduce<QT>(                                            \
        device const float*, device QT*, constant T1RelSinkParams&, constant uint&, uint3, uint);

RX_T1_RELSINK_RED(f32, float)
RX_T1_RELSINK_RED(f16, half)
RX_T1_RELSINK_RED(bf16, bfloat)
