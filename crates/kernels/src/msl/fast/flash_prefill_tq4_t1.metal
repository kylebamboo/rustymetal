// Each SIMD group owns an 8x8 score or value tile_id. Stream one H64
// channel tile at a time, staging K/V once per token tile for all query rows.
constant uint T1_SEAL_D_TILE = 64u;
constant uint T1_SEAL_K_TILE = 8u;

template <typename S, typename T, uint D, uint NT, uint KT>
static inline __attribute__((always_inline)) void t1_prefill_stage(
    threadgroup S* dst, device const T* dense, device const uint* codes,
    device const half* meta, ulong base, ulong end, uint kv, uint bits,
    bool packed, bool raw, uint tid, uint group, constant RxSealedAttn& p
) {
    constexpr uint G = D / 64u;
    for (uint i = tid; i < KT * (T1_SEAL_D_TILE / 4u); i += NT) {
        const ulong j = base + i / 16u;
        const uint sub = i % 16u;
        float4 value(0.0f);
        if (j < end) {
            if (packed) {
                const ulong row = ulong(kv) * p.capacity + j - 16ul;
                const ulong cell = row * t1_seal_groups(G, p.shared) + group;
                value = float(meta[cell]) * t1_seal_codes(codes + cell * (2u * bits), sub, bits);
            } else {
                value = t1_seal_load4(dense, t1_seal_dense_row(j, kv, raw, p) * D + group * 64u + sub * 4u);
            }
        }
        *reinterpret_cast<threadgroup vec<S, 4>*>(dst + 4u * i) = vec<S, 4>(value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename Q, typename S, uint D, uint BQ, uint NT>
static inline __attribute__((always_inline)) void t1_prefill_rotate_q(
    threadgroup S* dst, device const Q* q, device const float* wk, ulong row_base, uint rows,
    uint kv, uint tid, uint begin, uint groups, constant RxSealedAttn& p
) {
    const uint sub = tid % 16u;
    for (uint i = tid / 16u; i < BQ * groups; i += NT / 16u) {
        const uint r = i / groups, g = begin + i % groups;
        const float4 value = r < rows ? t1_seal_load4(q, (row_base + r) * D + g * 64u + sub * 4u) : float4(0.0f);
        const float4 folded = t1_seal_fold(value, wk, g, sub, D / 64u, p.shared);
        const uint kg = t1_seal_kgroup(g, D / 64u, p.shared);
        const float4 rotated = t1_seal_rotate(folded, sub, t1_seal_mask(p.layer, kv, kg, false), false);
        *reinterpret_cast<threadgroup vec<S, 4>*>(dst + i * 64u + sub * 4u) = vec<S, 4>(rotated);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename S, typename Q, typename T, uint D, uint BQ, uint SG, bool PACKED>
static inline __attribute__((always_inline)) void t1_prefill_qk(
    device const Q* q, device const S* query, device const T* dense, device const uint* codes, device const half* meta,
    threadgroup S* work, threadgroup S* qrot, threadgroup float* scores,
    ulong row_base, uint rows, uint block, uint end, uint kv, bool raw, uint sg,
    uint tid, uint fm, uint fn, constant RxSealedAttn& p
) {
    constexpr uint G = D / 64u;
    constexpr bool LOCAL_Q = D == 64u;
    constexpr uint K_TILE = sizeof(S) == 2u ? 16u : 8u;
    for (uint g = 0; g < G; ++g) {
        const uint kg = PACKED ? t1_seal_kgroup(g, G, p.shared) : g;
        for (uint k0 = 0; block + k0 < end; k0 += K_TILE) {
            t1_prefill_stage<S, T, D, SG * 32u, K_TILE>(work, dense, codes, meta, block + k0,
                end, kv, p.kb, PACKED, raw, tid, kg, p);
            constexpr uint KT = K_TILE / 8u;
            for (uint tile_id = sg; tile_id < (BQ / 8u) * KT; tile_id += SG) {
                const uint r0 = tile_id / KT * 8u, k = k0 + tile_id % KT * 8u;
                threadgroup float* dst = scores + r0 * 64u + k;
                simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if (g != 0u) simdgroup_load(sum, dst, 64u);
                #pragma clang loop unroll(disable)
                for (uint c = 0; c < 64u; c += 8u) {
                    simdgroup_matrix<S, 8, 8> kmat, qm;
                    simdgroup_load(kmat, work + tile_id % KT * 8u * 64u + c, 64u, ulong2(0, 0), true);
                    if (PACKED) {
                        if (LOCAL_Q) simdgroup_load(qm, qrot + r0 * D + g * 64u + c, D);
                        else {
                            const ulong at = (row_base + r0 + fm) * D + g * 64u + c + fn;
                            qm.thread_elements()[0] = r0 + fm < rows ? query[at] : S(0.0f);
                            qm.thread_elements()[1] = r0 + fm < rows ? query[at + 1ul] : S(0.0f);
                        }
                    } else {
                        const uint r = r0 + fm;
                        const ulong at = (row_base + r) * D + g * 64u + c + fn;
                        qm.thread_elements()[0] = r < rows ? S(q[at]) : S(0.0f);
                        qm.thread_elements()[1] = r < rows ? S(q[at + 1ul]) : S(0.0f);
                    }
                    simdgroup_multiply_accumulate(sum, qm, kmat, sum);
                }
                simdgroup_store(sum, dst, 64u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <typename S, bool PACKED>
static inline __attribute__((always_inline)) simdgroup_float8x8 t1_prefill_pv(
    simdgroup_float8x8 out, threadgroup const float* prob,
    threadgroup const S* values, uint fm, uint fn, uint key, uint visible_stop
) {
    simdgroup_matrix<S, 8, 8> v;
    simdgroup_load(v, values, 64u);
    if (!PACKED && simd_any(visible_stop < key + 8u) &&
        simd_any(!t1_seal_finite(float(v.thread_elements()[0])) || !t1_seal_finite(float(v.thread_elements()[1])))) {
        // Do not multiply a masked probability by a future non-finite value.
        float2 sum(out.thread_elements()[0], out.thread_elements()[1]);
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            if (key + k < visible_stop)
                sum += prob[fm * 64u + k] * float2(values[k * 64u + fn], values[k * 64u + fn + 1u]);
        }
        out.thread_elements()[0] = sum.x;
        out.thread_elements()[1] = sum.y;
    } else {
        simdgroup_matrix<S, 8, 8> p;
        p.thread_elements()[0] = S(prob[fm * 64u + fn]);
        p.thread_elements()[1] = S(prob[fm * 64u + fn + 1u]);
        simdgroup_multiply_accumulate(out, p, v, out);
    }
    return out;
}

template <typename S, typename T, uint D, uint BQ, uint SG, bool PACKED>
static inline __attribute__((always_inline)) void t1_prefill_value(
    device const T* dense, device const uint* codes, device const half* meta,
    threadgroup S* work, threadgroup const float* scores, threadgroup const float4* stats,
    uint block, uint end, uint kv, uint group, bool raw, uint sg, uint tid,
    uint fm, uint fn, constant RxSealedAttn& p
) {
    simdgroup_float8x8 sum0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 sum1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint r0 = sg / 8u * 8u, c0 = sg % 8u * 8u;
    const uint r1 = (sg + SG) / 8u * 8u, c1 = (sg + SG) % 8u * 8u;
    const uint stop0 = PACKED ? end : block + uint(stats[r0 + fm].w);
    const uint stop1 = PACKED || BQ <= SG ? end : block + uint(stats[r1 + fm].w);
    constexpr uint K_TILE = sizeof(S) == 2u ? 16u : 8u;
    for (uint k0 = 0; block + k0 < end; k0 += K_TILE) {
        t1_prefill_stage<S, T, D, SG * 32u, K_TILE>(work, dense, codes, meta, block + k0,
            end, kv, p.vb, PACKED, raw, tid, group, p);
        #pragma clang loop unroll(disable)
        for (uint k = 0; k < K_TILE; k += 8u) {
            sum0 = t1_prefill_pv<S, PACKED>(sum0, scores + r0 * 64u + k0 + k, work + k * 64u + c0,
                fm, fn, block + k0 + k, stop0);
            if (BQ > SG) sum1 = t1_prefill_pv<S, PACKED>(sum1, scores + r1 * 64u + k0 + k, work + k * 64u + c1,
                fm, fn, block + k0 + k, stop1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum0, reinterpret_cast<threadgroup float*>(work) + r0 * 64u + c0, 64u);
    if (BQ > SG) simdgroup_store(sum1, reinterpret_cast<threadgroup float*>(work) + r1 * 64u + c1, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename Q, typename T, typename S, uint D, uint BR, uint BQ, uint OG>
static inline void t1_sealed_prefill(
    device const Q* q, device const T* ks, device const uint* kq, device const half* km,
    device const half* kmean, device const T* kt, device const T* vs, device const uint* vq,
    device const half* vm, device const half* vmean, device const T* vt, device const float* rel,
    device Q* y, constant RxSealedAttn& p, device const T* fresh_k, device const T* fresh_v,
    device const float* wk, device const S* query,
    uint3 tg, uint sg, uint lane, threadgroup float* work, threadgroup S* qrot,
    threadgroup float* scores, threadgroup float4* stats, threadgroup float2* scales, threadgroup float2* dense_mem, threadgroup float2* rot_mem
) {
    constexpr uint G = D / 64u, SG = (BR / 8u) * G, NT = SG * 32u;
    const uint slots = p.h / p.hkv * p.tq, kv = tg.y, g = sg % G, tid = sg * 32u + lane;
    const uint fm = ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u);
    const uint fn = ((lane >> 3u) & 1u) * 4u + (lane & 1u) * 2u;
    const uint r0 = sg / G * 8u, qr = r0 + fm;
    const uint g0 = G == OG ? 0u : tg.z * OG;
    const uint vg = t1_seal_vgroup(g, G, p.shared), packed_d = t1_seal_groups(G, p.shared) * 64u;
    constexpr bool LOCAL_Q = D == 64u;
    for (uint wave = 0; wave < BR; wave += BQ) {
        const uint slot0 = tg.x * BR + wave;
        if (slot0 >= slots) break;
        const uint rows = min(BQ, slots - slot0);
        const ulong row_base = ulong(kv) * slots + slot0;
        uint first = p.offset + p.tq, last = p.offset;
        for (uint r = 0; r < rows; ++r) {
            const uint at = p.offset + (slot0 + r) % p.tq;
            first = min(first, at);
            last = max(last, at);
        }
        if (LOCAL_Q)
            t1_prefill_rotate_q<Q, S, D, BQ, NT>(qrot, q, wk, row_base, rows, kv, tid, 0u, G, p);
        if (tid < BQ) stats[tid] = float4(0.0f, p.rel_width != 0u ? 1.0f : 0.0f, 0.0f, 0.0f);
        for (uint i = tid; i < BQ * OG * 32u; i += NT) dense_mem[i] = rot_mem[i] = float2(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint block = 0u; block <= last; ) {
            const bool packed = block >= 16ul && block < 16ul + p.sealed;
            const bool fresh = packed && p.fresh_start != 0u && block >= p.fresh_start;
            const uint span = block == 0u ? 16u : 64u;
            const uint end = block + min(span, (last + 1u) - block);
            const ulong mean = packed ? (ulong(kv) * p.mean_capacity + (block - 16ul) / 64ul) * packed_d : 0ul;
            for (uint pass = 0u; pass < (fresh ? 2u : 1u); ++pass) {
                const bool raw = fresh && pass == 0u, use_packed = packed && !raw;
                if (fresh && (raw ? first + 1u >= end && end - block == span : end - block < span)) continue;
                if (use_packed)
                    t1_prefill_qk<S, Q, T, D, BQ, SG, true>(q, query, kt, kq, km, reinterpret_cast<threadgroup S*>(work),
                        qrot, scores, row_base, rows, block, end, kv, raw, sg, tid, fm, fn, p);
                else
                    t1_prefill_qk<float, Q, T, D, BQ, SG, false>(q, nullptr, raw ? fresh_k : block == 0ul ? ks : kt,
                        kq, km, work, work, scores, row_base, rows, block, end, kv, raw, sg, tid, fm, fn, p);
                for (uint r = sg; r < BQ; r += SG) {
                    const uint at = p.offset + (slot0 + r) % p.tq;
                    const ulong qrow = row_base + r;
                    const bool enabled = r < rows && block <= at && (!fresh || raw == (at + 1u - block < span));
                    const uint len = enabled ? uint(min(at + 1u, end) - block) : 0u;
                    float4 st = stats[r];
                    float bias = 0.0f;
                    if (use_packed && enabled) {
                        for (uint c = lane * 4u; c < D; c += 128u) {
                            const float4 qr0 = t1_seal_load4(q, qrow * D + c);
                            const uint kc = t1_seal_kgroup(c / 64u, G, p.shared) * 64u + c % 64u;
                            bias += dot(t1_seal_fold(qr0, wk, c / 64u, lane & 15u, G, p.shared),
                                t1_seal_load4(kmean, mean + kc));
                        }
                        bias = simd_sum(bias);
                    }
                    const bool v0 = lane < len, v1 = lane + 32u < len;
                    const float low = -3.402823466e+38f;
                    float x = low, z = low;
                    if (v0) {
                        x = p.scale * (scores[r * 64u + lane] + bias);
                        if (p.rel_width != 0u) x += rel[qrow * p.rel_width + min(at - block - lane, p.rel_width - 1u)];
                    }
                    if (v1) {
                        z = p.scale * (scores[r * 64u + lane + 32u] + bias);
                        if (p.rel_width != 0u) z += rel[qrow * p.rel_width + min(at - block - lane - 32u, p.rel_width - 1u)];
                    }
                    const bool bad = st.z != 0.0f || simd_any((v0 && !t1_seal_finite(x)) || (v1 && !t1_seal_finite(z)));
                    const float peak = simd_max(max(x, z));
                    const float next = st.y == 0.0f ? peak : max(st.x, peak);
                    const float a = len == 0u ? 1.0f : st.y == 0.0f ? 0.0f : t1_seal_alpha(st.x, next);
                    const float w0 = v0 && !bad ? t1_seal_alpha(x, next) : 0.0f;
                    const float w1 = v1 && !bad ? t1_seal_alpha(z, next) : 0.0f;
                    scores[r * 64u + lane] = w0;
                    scores[r * 64u + lane + 32u] = w1;
                    const float mass = simd_sum(w0 + w1);
                    if (lane == 0u) {
                        scales[r] = float2(a, mass);
                        stats[r] = len == 0u ? float4(st.xyz, 0.0f)
                            : float4(next, st.y * a + mass, float(bad), bad ? 0.0f : float(len));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint group = g0; group < g0 + OG; ++group) {
                    if (use_packed)
                        t1_prefill_value<S, T, D, BQ, SG, true>(vt, vq, vm, reinterpret_cast<threadgroup S*>(work),
                            scores, stats, block, end, kv, t1_seal_vgroup(group, G, p.shared), raw, sg, tid, fm, fn, p);
                    else
                        t1_prefill_value<float, T, D, BQ, SG, false>(raw ? fresh_v : block == 0ul ? vs : vt,
                            vq, vm, work, scores, stats, block, end, kv, group, raw, sg, tid, fm, fn, p);
                    if (g == group && qr < rows && stats[qr].w != 0.0f) {
                        const float2 sc = scales[qr];
                        #pragma unroll
                        for (uint i = 0; i < 8u; ++i) {
                            const uint c = i * 8u + fn;
                            const float2 v(work[qr * 64u + c], work[qr * 64u + c + 1u]);
                            const uint cell = (qr * OG + (g - g0)) * 32u + i * 4u + fn / 2u;
                            float2 dense = dense_mem[cell], rot = rot_mem[cell];
                            if (sc.x != 1.0f) {
                                dense *= sc.x;
                                rot *= sc.x;
                            }
                            if (use_packed) {
                                const ulong m = mean + vg * 64u + c;
                                dense += sc.y * float2(float(vmean[m]), float(vmean[m + 1ul]));
                                rot += v;
                            } else {
                                dense += v;
                            }
                            dense_mem[cell] = dense;
                            rot_mem[cell] = rot;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            block = end;
        }
        for (uint group = g0; group < g0 + OG; ++group) {
            if (g == group && qr < rows) {
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    const uint c = qr * 64u + i * 8u + fn;
                    const uint cell = (qr * OG + (g - g0)) * 32u + i * 4u + fn / 2u;
                    const float2 rt = rot_mem[cell];
                    work[c] = rt.x;
                    work[c + 1u] = rt.y;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < BQ * 16u; i += NT) {
                threadgroup float4& x = reinterpret_cast<threadgroup float4*>(work)[i];
                x = t1_seal_rotate(i / 16u < rows ? x : float4(0.0f), lane & 15u,
                    t1_seal_mask(p.layer, kv, t1_seal_vgroup(group, G, p.shared), p.shared == 0u), true);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g == group && qr < rows) {
                const float4 st = stats[qr];
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    const uint c = i * 8u + fn, from = qr * 64u + c;
                    const ulong at = (row_base + qr) * D + group * 64u + c;
                    const uint cell = (qr * OG + (g - g0)) * 32u + i * 4u + fn / 2u;
                    const float2 dense = dense_mem[cell];
                    const float2 out = st.z != 0.0f ? float2(as_type<float>(0x7fc00000u))
                        : (dense + float2(work[from], work[from + 1u])) / st.y;
                    t1_seal_store(y, rel, at, out.x, p.gated != 0u);
                    t1_seal_store(y, rel, at + 1ul, out.y, p.gated != 0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#ifdef RX_T1_BF16_SIMDGROUP
using T1SealBf16Stage = bfloat;
#else
using T1SealBf16Stage = half;
#endif
template <typename Q> struct T1SealStage { using type = Q; };
template <> struct T1SealStage<bfloat> { using type = T1SealBf16Stage; };

template <typename Q, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_sealed_qrot(
    device const Q* q [[buffer(0)]], device const float* wk [[buffer(1)]],
    device typename T1SealStage<Q>::type* dst [[buffer(2)]], constant RxSealedAttn& p [[buffer(3)]],
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    using Stage = typename T1SealStage<Q>::type;
    const uint row = i / (D / 4u);
    if (row >= p.h * p.tq) return;
    const uint g = i / 16u % (D / 64u), sub = lane & 15u;
    const uint kv = row / (p.tq * (p.h / p.hkv));
    const float4 folded = t1_seal_fold(t1_seal_load4(q, ulong(i) * 4ul), wk, g, sub, D / 64u, p.shared);
    const uint kg = t1_seal_kgroup(g, D / 64u, p.shared);
    const float4 rotated = t1_seal_rotate(folded, sub, t1_seal_mask(p.layer, kv, kg, false), false);
    *reinterpret_cast<device packed_vec<Stage, 4>*>(dst + ulong(i) * 4ul) = packed_vec<Stage, 4>(rotated);
}

#define RX_T1_SEALED_QROT(D, Q, S) \
template [[host_name("t1_tq4_sealed_qrot_d" #D "_" #S)]] kernel void t1_sealed_qrot<Q, D>( \
    device const Q*, device const float*, device T1SealStage<Q>::type*, constant RxSealedAttn&, uint, uint);
RX_T1_SEALED_QROT(128, half, f16)
RX_T1_SEALED_QROT(128, bfloat, bf16)
RX_T1_SEALED_QROT(128, float, f32)
RX_T1_SEALED_QROT(256, half, f16)
RX_T1_SEALED_QROT(256, bfloat, bf16)
RX_T1_SEALED_QROT(256, float, f32)
RX_T1_SEALED_QROT(512, half, f16)
RX_T1_SEALED_QROT(512, bfloat, bf16)
RX_T1_SEALED_QROT(512, float, f32)

#define RX_T1_SEALED_PREFILL(D, Q, T, S) \
[[kernel, max_total_threads_per_threadgroup(D == 128 || D == 512 ? 256 : 128)]] \
void t1_tq4_sealed_prefill_d##D##_##S(RX_T1_SEALED_ARGS(Q, T)) { \
    using Stage = T1SealStage<Q>::type; \
    constexpr uint BR = D <= 128 ? 32u : 8u; \
    constexpr uint BQ = 8u; \
    constexpr uint OG = D == 64 ? 1u : 2u; \
    constexpr bool LOCAL_Q = D == 64u; \
    constexpr uint W = BQ > T1_SEAL_K_TILE ? BQ : T1_SEAL_K_TILE; \
    threadgroup float4 work[W * 64u / 4u]; \
    threadgroup vec<Stage, 4> qrot[LOCAL_Q ? BQ * D / 4u : 1u]; \
    threadgroup float scores[BQ * 64u]; \
    threadgroup float4 stats[BQ]; \
    threadgroup float2 scales[BQ]; \
    threadgroup float2 dense_mem[BQ * OG * 32u]; \
    threadgroup float2 rot_mem[BQ * OG * 32u]; \
    t1_sealed_prefill<Q, T, Stage, D, BR, BQ, OG>(q, ks, kq, km, kmean, kt, vs, vq, vm, vmean, vt, \
        rel, y, p, fresh_k, fresh_v, wk, reinterpret_cast<device const Stage*>(part), \
        tg, sg, lane, reinterpret_cast<threadgroup float*>(work), \
        reinterpret_cast<threadgroup Stage*>(qrot), scores, stats, scales, dense_mem, rot_mem); \
}
RX_T1_SEALED_ALL(RX_T1_SEALED_PREFILL)
