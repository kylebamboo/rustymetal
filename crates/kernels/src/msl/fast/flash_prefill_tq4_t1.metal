// QK assigns eight query rows and one H64 channel group to each SIMD group.
// Score fragments reduce across H64 groups before the block softmax. PV assigns
// SIMD groups to output fragments so each group keeps one FP32 matrix live.
template <typename T, uint D, uint BR>
static inline void t1_seal_stage_kv(
    threadgroup float* stage, device const T* dense, device const uint* codes,
    device const half* meta, ulong base, ulong stop, uint kv, uint bits,
    bool packed, bool raw, uint tid, uint shard, constant RxSealedAttn& p
) {
    constexpr uint G = D / 64u, NT = BR / 8u * G * 32u;
    constexpr uint SD = D == 128u ? 64u : D >= 256u ? 128u : D;
    for (uint i = tid; i < 8u * SD / 4u; i += NT) {
        const ulong j = base + i / (SD / 4u);
        const uint c = shard * SD + i % (SD / 4u) * 4u;
        const uint g = c / 64u;
        float4 v(0.0f);
        if (j < stop) {
            if (packed) {
                const ulong row = ulong(kv) * p.capacity + j - 16ul;
                const ulong word = row * (D * bits / 32u) + g * (2u * bits);
                v = float(meta[row * G + g]) * t1_seal_codes(codes + word, (c % 64u) / 4u, bits);
            } else {
                v = t1_seal_load4(dense, t1_seal_dense_row(j, kv, raw, p) * D + c);
            }
        }
        *reinterpret_cast<threadgroup float4*>(stage + 4u * i) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline __attribute__((always_inline)) simdgroup_float8x8 t1_seal_pv(
    simdgroup_float8x8 out, simdgroup_float8x8 probabilities,
    threadgroup const float* values, uint stride, uint col, uint lane,
    ulong key, ulong visible_stop, bool causal
) {
    simdgroup_float8x8 v;
    simdgroup_load(v, values, stride);
    if (causal && simd_any(!t1_seal_finite(v.thread_elements()[0]) || !t1_seal_finite(v.thread_elements()[1]))) {
        // Masked probabilities cannot multiply a future non-finite V. Walk only
        // visible keys, keeping each non-finite value in its own output channel.
        float2 sum(out.thread_elements()[0], out.thread_elements()[1]);
        const uint row_lane = lane & ~9u;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            const ushort source = ushort(row_lane | ((k & 4u) << 1u) | ((k & 2u) >> 1u));
            const float weight = simd_shuffle(probabilities.thread_elements()[k & 1u], source);
            if (key + k < visible_stop) {
                sum += weight * float2(values[k * stride + col], values[k * stride + col + 1u]);
            }
        }
        out.thread_elements()[0] = sum.x;
        out.thread_elements()[1] = sum.y;
    } else {
        simdgroup_multiply_accumulate(out, probabilities, v, out);
    }
    return out;
}

static inline __attribute__((always_inline)) simdgroup_float8x8 t1_seal_rescale(simdgroup_float8x8 out, float alpha) {
    if (alpha != 1.0f) {
        out.thread_elements()[0] *= alpha;
        out.thread_elements()[1] *= alpha;
    }
    return out;
}

template <typename Q, typename T, uint D, uint BR>
static inline void t1_sealed_prefill(
    device const Q* q, device const T* ks, device const uint* kq, device const half* km,
    device const half* kmean, device const T* kt, device const T* vs, device const uint* vq,
    device const half* vm, device const half* vmean, device const T* vt, device const float* rel,
    device Q* y, constant RxSealedAttn& p, device const T* fresh_k, device const T* fresh_v,
    uint3 tg, uint sg, uint lane, threadgroup float* stage, threadgroup float* dense_mem,
    threadgroup float4* stats, threadgroup float2* scales
) {
    constexpr uint G = D / 64u, SG = BR / 8u * G, NT = SG * 32u;
    constexpr uint SD = D == 128u ? 64u : D >= 256u ? 128u : D;
    // Score and value tiles share the same SRAM. Process the D=128 query tile
    // in four row waves so its wide dispatch stays within the spill budget.
    constexpr uint BQ = D == 128u ? 8u : BR;
    constexpr uint KEEP = D == 64u ? 2u : D == 512u ? 1u : 0u, RAM = 8u - KEEP;
    threadgroup float* qb = stage + 8u * SD;
    threadgroup float* fragments = qb + BQ * SD;
    threadgroup float* scores = fragments + BQ / 8u * (SD / 64u) * 64u;
    const uint slots = p.h / p.hkv * p.tq;
    const uint slot0 = tg.x * BR, g = sg % G, kv = tg.y;
    const uint tile_rows = min(BR, slots - slot0), tid = sg * 32u + lane;
    const uint sub = lane & 15u;
    const uint fm = ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u);
    const uint fn = ((lane >> 3u) & 1u) * 4u + (lane & 1u) * 2u;
    const uint row0 = sg / G * 8u, qr = row0 + fm;
    const ulong row_base = ulong(kv) * slots + slot0, row = row_base + qr;
    const ulong pos = ulong(p.offset) + (slot0 + qr) % p.tq;
    const bool active = qr < tile_rows;
    constexpr uint PV_GROUPS = SD / 64u;
    constexpr uint PV_FRAGS = SG / (BQ / 8u * PV_GROUPS);
    const uint pv_row = sg / (PV_GROUPS * PV_FRAGS) * 8u;
    const uint pv_channel = sg / PV_FRAGS % PV_GROUPS * 64u;
    const uint pv_frag = sg % PV_FRAGS;

    ulong first = ulong(p.offset) + p.tq, last = p.offset;
    for (uint i = 0; i < tile_rows; ++i) {
        const ulong at = ulong(p.offset) + (slot0 + i) % p.tq;
        first = min(first, at);
        last = max(last, at);
    }

    simdgroup_float8x8 dense_regs[KEEP == 0u ? 1u : KEEP];
    #pragma unroll
    for (uint i = 0; i < KEEP; ++i) dense_regs[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint i = tid; i < BR * G * RAM * 8u; i += NT) dense_mem[i] = 0.0f;
    if (tid < BR) stats[tid] = float4(0.0f, p.rel_width != 0u ? 1.0f : 0.0f, 0.0f, 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ulong block = 0u; block <= last; ) {
        const bool packed = block >= 16ul && block < 16ul + p.sealed;
        const bool fresh = packed && p.fresh_start != 0u && block >= p.fresh_start;
        const bool sink = block == 0ul;
        const ulong stop = t1_seal_block_stop(block);
        const ulong end = min(stop, last + 1ul);
        const uint count = uint(end - block);
        const ulong mean = packed ? (ulong(kv) * p.mean_capacity + (block - 16ul) / 64ul) * D : 0ul;
        for (uint pass = 0u; pass < (fresh ? 2u : 1u); ++pass) {
            const bool raw = fresh && pass == 0u, use_packed = packed && !raw;
            if (fresh && (raw ? first + 1ul >= stop : last + 1ul < stop)) continue;
            const bool row_enabled = active && block <= pos && (!fresh || raw == (pos + 1ul < stop));
            for (uint wave = 0; wave < BR; wave += BQ) {
                for (uint i = tid; i < BQ * 64u; i += NT) scores[i] = 0.0f;
                const bool in_wave = row0 >= wave && row0 < wave + BQ;
                for (uint shard = 0; shard < D / SD; ++shard) {
                    if (use_packed) {
                        for (uint i = tid; i < BQ * SD / 4u; i += NT) {
                            const uint r = wave + i / (SD / 4u), col = i * 4u % SD + shard * SD;
                            const ulong at = ulong(p.offset) + (slot0 + r) % p.tq;
                            const bool visible = r < tile_rows && (!fresh || at + 1ul >= stop);
                            const float4 v = visible ? t1_seal_load4(q, (row_base + r) * D + col) : float4(0.0f);
                            *reinterpret_cast<threadgroup float4*>(qb + i * 4u) =
                                t1_seal_rotate(v, sub, t1_seal_mask(p.layer, kv, col / 64u, false), false);
                        }
                    }
                    const uint local = g * 64u % SD;
                    for (uint tile = 0; tile < count; tile += 32u) {
                        for (uint k = tile; k < min(tile + 32u, count); k += 8u) {
                            t1_seal_stage_kv<T, D, BR>(stage, raw ? fresh_k : (sink ? ks : kt), kq, km,
                                block + k, end, kv, p.kb, use_packed, raw, tid, shard, p);
                            if (in_wave && g * 64u / SD == shard) {
                                simdgroup_float8x8 score = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                #pragma clang loop unroll(disable)
                                for (uint i = 0; i < 8u; ++i) {
                                    simdgroup_float8x8 kmat, qm;
                                    simdgroup_load(kmat, stage + local + i * 8u, SD, ulong2(0, 0), true);
                                    if (use_packed) simdgroup_load(qm, qb + (row0 - wave) * SD + local + i * 8u, SD);
                                    else {
                                        const ulong at = row * D + g * 64u + i * 8u + fn;
                                        qm.thread_elements()[0] = row_enabled ? float(q[at]) : 0.0f;
                                        qm.thread_elements()[1] = row_enabled ? float(q[at + 1ul]) : 0.0f;
                                    }
                                    simdgroup_multiply_accumulate(score, qm, kmat, score);
                                }
                                simdgroup_store(score, fragments + ((row0 - wave) / 8u * (SD / 64u) + local / 64u) * 64u, 8u);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint i = tid; i < BQ * 8u; i += NT) {
                                float sum = 0.0f;
                                #pragma unroll
                                for (uint h64 = 0; h64 < SD / 64u; ++h64) {
                                    sum += fragments[(i / 64u * (SD / 64u) + h64) * 64u + i % 64u];
                                }
                                scores[i / 8u * 64u + k + i % 8u] += sum;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }

                for (uint r = wave + sg; r < wave + BQ; r += SG) {
                    const ulong at = ulong(p.offset) + (slot0 + r) % p.tq;
                    const ulong qrow = row_base + r;
                    const bool enabled = r < tile_rows && block <= at && (!fresh || raw == (at + 1ul < stop));
                    const uint len = enabled ? uint(min(at + 1ul, end) - block) : 0u;
                    float4 st = stats[r];
                    float bias = 0.0f;
                    if (use_packed && enabled) {
                        for (uint c = lane * 4u; c < D; c += 128u) {
                            bias += dot(t1_seal_load4(q, qrow * D + c), t1_seal_load4(kmean, mean + c));
                        }
                        bias = simd_sum(bias);
                    }
                    const bool valid0 = lane < len, valid1 = lane + 32u < len;
                    const float low = -3.402823466e+38f;
                    float x = low, z = low;
                    if (valid0) {
                        x = p.scale * (scores[(r - wave) * 64u + lane] + bias);
                        if (p.rel_width != 0u) x += rel[qrow * p.rel_width + min(at - block - lane, ulong(p.rel_width - 1u))];
                    }
                    if (valid1) {
                        z = p.scale * (scores[(r - wave) * 64u + lane + 32u] + bias);
                        if (p.rel_width != 0u) z += rel[qrow * p.rel_width + min(at - block - lane - 32ul, ulong(p.rel_width - 1u))];
                    }
                    const bool bad = st.z != 0.0f || simd_any((valid0 && !t1_seal_finite(x)) || (valid1 && !t1_seal_finite(z)));
                    const float peak = simd_max(max(x, z));
                    const float next = st.y == 0.0f ? peak : max(st.x, peak);
                    const float alpha = len == 0u ? 1.0f : (st.y == 0.0f ? 0.0f : t1_seal_alpha(st.x, next));
                    const float w0 = valid0 && !bad ? t1_seal_alpha(x, next) : 0.0f;
                    const float w1 = valid1 && !bad ? t1_seal_alpha(z, next) : 0.0f;
                    scores[(r - wave) * 64u + lane] = w0;
                    scores[(r - wave) * 64u + lane + 32u] = w1;
                    const float mass = simd_sum(w0 + w1);
                    if (lane == 0u) {
                        scales[r] = float2(alpha, mass);
                        if (len != 0u) stats[r] = float4(next, st.y * alpha + mass, float(bad), 0.0f);
                    }
                }

                // Reassign SIMD groups across value fragments to use every group in the wave.
                const uint pv_qr = wave + pv_row + fm;
                const ulong pv_pos = ulong(p.offset) + (slot0 + pv_qr) % p.tq;
                const bool pv_enabled = pv_qr < tile_rows && block <= pv_pos && (!fresh || raw == (pv_pos + 1ul < stop));
                for (uint shard = 0; shard < D / SD; ++shard) {
                    const uint local = g * 64u % SD;
                    const bool owner = in_wave && g * 64u / SD == shard;
                    #pragma clang loop unroll(disable)
                    for (uint frag = pv_frag; frag < 8u; frag += PV_FRAGS) {
                        simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        for (uint tile = 0; tile < count; tile += 32u) {
                            for (uint k = tile; k < min(tile + 32u, count); k += 8u) {
                                const ulong key = block + k;
                                t1_seal_stage_kv<T, D, BR>(stage, raw ? fresh_v : (sink ? vs : vt), vq, vm,
                                    key, end, kv, p.vb, use_packed, raw, tid, shard, p);
                                simdgroup_float8x8 prob;
                                simdgroup_load(prob, scores + pv_row * 64u + k, 64u);
                                const ulong value_stop = pv_enabled && stats[pv_qr].z == 0.0f ? min(end, pv_pos + 1ul) : key;
                                const bool causal = simd_any(value_stop < key + 8ul);
                                sum = t1_seal_pv(sum, prob, stage + pv_channel + frag * 8u,
                                    SD, fn, lane, key, value_stop, causal);
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                        simdgroup_store(sum, qb + pv_row * SD + pv_channel + frag * 8u, SD);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    // Finish the block's inverse transform before adding its
                    // contribution to the unrotated accumulator.
                    if (use_packed) {
                        for (uint i = tid; i < BQ * SD / 4u; i += NT) {
                            const uint h64 = (i * 4u % SD + shard * SD) / 64u;
                            threadgroup float4& v = *reinterpret_cast<threadgroup float4*>(qb + i * 4u);
                            v = t1_seal_rotate(v, sub, t1_seal_mask(p.layer, kv, h64, true), true);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (owner && row_enabled && stats[qr].z == 0.0f) {
                        const float2 sc = scales[qr];
                        #pragma unroll
                        for (uint i = 0; i < 8u; ++i) {
                            const uint c = g * 64u + i * 8u + fn;
                            const uint off = (qr - wave) * SD + local + i * 8u + fn;
                            float2 v(qb[off], qb[off + 1u]);
                            if (use_packed) v += sc.y * float2(float(vmean[mean + c]), float(vmean[mean + c + 1ul]));
                            if (i < KEEP) {
                                dense_regs[i] = t1_seal_rescale(dense_regs[i], sc.x);
                                dense_regs[i].thread_elements()[0] += v.x;
                                dense_regs[i].thread_elements()[1] += v.y;
                            } else {
                                const uint cell = (qr * G + g) * RAM * 8u + (i - KEEP) * 8u + fn;
                                float2 prev(dense_mem[cell], dense_mem[cell + 1u]);
                                if (sc.x != 1.0f) prev *= sc.x;
                                dense_mem[cell] = prev.x + v.x;
                                dense_mem[cell + 1u] = prev.y + v.y;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        block = stop;
    }

    if (active) {
        const float4 st = stats[qr];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint col = g * 64u + i * 8u + fn;
            const uint c = (qr * G + g) * RAM * 8u + (i - KEEP) * 8u + fn;
            const float2 v = i < KEEP ? float2(dense_regs[i].thread_elements()[0], dense_regs[i].thread_elements()[1])
                : float2(dense_mem[c], dense_mem[c + 1u]);
            const float2 out = st.z != 0.0f ? float2(as_type<float>(0x7fc00000u)) : v / st.y;
            t1_seal_store(y, rel, row * D + col, out.x, p.gated != 0u);
            t1_seal_store(y, rel, row * D + col + 1ul, out.y, p.gated != 0u);
        }
    }
}

#define RX_T1_SEALED_PREFILL(D, Q, T, S) \
[[kernel, max_total_threads_per_threadgroup(D == 128 || D == 512 ? 256 : 128)]] \
void t1_tq4_sealed_prefill_d##D##_##S(RX_T1_SEALED_ARGS(Q, T)) { \
    constexpr uint BR = D <= 128 ? 32u : 8u, SD = D == 128 ? 64u : D >= 256 ? 128u : D; \
    constexpr uint BQ = D == 128 ? 8u : BR; \
    constexpr uint KEEP = D == 64 ? 2u : D == 512 ? 1u : 0u; \
    constexpr uint WORK = 8u * SD + BQ * SD + (BQ / 8u * (SD / 64u) + BQ) * 64u; \
    threadgroup float4 stage[WORK / 4u]; \
    threadgroup float dense_mem[BR * (D / 64u) * (8u - KEEP) * 8u]; \
    threadgroup float4 stats[BR]; \
    threadgroup float2 scales[BR]; \
    t1_sealed_prefill<Q, T, D, BR>(q, ks, kq, km, kmean, kt, vs, vq, vm, vmean, vt, rel, y, p, fresh_k, fresh_v, tg, sg, lane, reinterpret_cast<threadgroup float*>(stage), dense_mem, stats, scales); \
}
RX_T1_SEALED_ALL(RX_T1_SEALED_PREFILL)
