// Slice 3 GPU sub16 summary sync and KV-head-shared per-head / GQA-LSE router kernels (Domain::SealedTq4Fast).
// Reuses helpers from flash_decode_sealed_tq4_t1.metal and flash_decode_dyadic_tq4_t1.metal.

struct RxDyadicSync {
    uint first_block, num_blocks, layer, kb, vb, capacity, mean_capacity;
};

struct RxDyadicSub16Route {
    uint gqa, blocks, capacity, k, pos, rgroup_size, tail_len;
    float scale;
};

struct RxDyadicPoolLse {
    uint hq, blocks, k, rgroup_size;
};

template <typename T, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_dyadic_sync_range(
    device const uint* kq [[buffer(0)]],
    device const half* km [[buffer(1)]],
    device const half* means_k [[buffer(2)]],
    device const uint* vq [[buffer(3)]],
    device const half* vm [[buffer(4)]],
    device const half* means_v [[buffer(5)]],
    device const uint* rope [[buffer(6)]],
    device half* sub16_out [[buffer(7)]],
    device float* moments_out [[buffer(8)]],
    device const RxDyadicSync& p [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float key[D];
    const uint g = tid / 16u, sub = tid % 16u, col = tid * 4u;
    const uint kv = tg.x, rel_b = tg.y, b = p.first_block + rel_b;
    const ulong row0 = ulong(kv) * p.capacity + ulong(b) * 64ul;
    const ulong mean = (ulong(kv) * p.mean_capacity + b) * D + col;
    const ulong ksign = t1_seal_mask(p.layer, kv, g, false);
    const float4 kc = t1_seal_load4(means_k, mean);
    float4 kmean(0.0f), km2(0.0f), vrot(0.0f);
    const ulong sub_base = (ulong(kv) * p.num_blocks + rel_b) * 4ul;
    #pragma clang loop unroll(disable)
    for (uint m = 0u; m < 4u; ++m) {
        float4 sub_rot(0.0f);
        #pragma clang loop unroll(disable)
        for (uint s = 0u; s < 16u; ++s) {
            const uint j = m * 16u + s;
            const float4 kr = t1_dyadic_unpack(kq, km, row0 + j, g, D / 64u, sub, p.kb);
            sub_rot += kr;
            const float4 post = t1_seal_rotate(kr, sub, ksign, true) + kc;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) key[col + c] = post[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float pos = -float(16ul + ulong(b) * 64ul + j);
            float4 pre;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint at = 2u * (col + c);
                const float theta = as_type<float>(rope[at + 1u]);
                pre[c] = theta == 0.0f ? post[c] : t1_dyadic_rotate(post[c], key[rope[at]], pos * theta);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float w = 1.0f / float(j + 1u);
            const float4 dk = pre - kmean;
            kmean = fma(float4(w), dk, kmean);
            km2 = fma(dk, pre - kmean, km2);
            const float4 vr = t1_dyadic_unpack(vq, vm, row0 + j, g, D / 64u, sub, p.vb);
            vrot = fma(float4(w), vr - vrot, vrot);
        }
        const float4 sub_mean = t1_seal_rotate(sub_rot * 0.0625f, sub, ksign, true) + kc;
        device half* sdst = sub16_out + (sub_base + m) * D + col;
        *reinterpret_cast<device packed_half4*>(sdst) = packed_half4(half4(sub_mean));
    }
    const float4 vmean = t1_seal_rotate(vrot, sub, t1_seal_mask(p.layer, kv, g, true), true)
        + t1_seal_load4(means_v, mean);
    device float* dst = moments_out + (ulong(kv) * p.num_blocks + rel_b) * (3ul * D) + col;
    *reinterpret_cast<device packed_float4*>(dst) = packed_float4(kmean);
    *reinterpret_cast<device packed_float4*>(dst + D) = packed_float4(km2);
    *reinterpret_cast<device packed_float4*>(dst + 2u * D) = packed_float4(vmean);
}

static inline void t1_dyadic_select_tile(
    threadgroup uint* scores,
    threadgroup ulong* top,
    threadgroup ulong* winners,
    uint first, uint count, uint k, uint tid, uint lane, uint sg
) {
    ulong best = 0ul;
    for (uint i = tid; i < count; i += 128u) {
        const uint s = scores[i];
        best = max(best, (ulong(s) << 32u) | ulong(~i));
    }
    for (uint n = 0u; n < min(count, k); ++n) {
        const uint key = uint(best >> 32u);
        const uint hi = simd_max(key);
        const uint lo = simd_max(key == hi ? uint(best) : 0u);
        if (lane == 0u) winners[sg] = (ulong(hi) << 32u) | lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong winner = max(max(winners[0], winners[1]), max(winners[2], winners[3]));
        const uint idx = ~uint(winner);
        if (tid == 0u) {
            const ulong entry = (winner & 0xffffffff00000000ul) | ulong(~(first + idx));
            if (entry > top[k - 1u]) {
                uint pos = k - 1u;
                while (pos > 0u && entry > top[pos - 1u]) {
                    top[pos] = top[pos - 1u];
                    --pos;
                }
                top[pos] = entry;
            }
        }
        if (best == winner) {
            scores[idx] = 0u;
            best = 0ul;
            for (uint i = tid; i < count; i += 128u) {
                const uint s = scores[i];
                if (s != 0u) best = max(best, (ulong(s) << 32u) | ulong(~i));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void t1_dyadic_write_sorted_ids(threadgroup const ulong* top, device uint* out, uint k) {
    for (uint i = 0u; i < 130u; ++i) out[i] = 0u;
    device uint* ids = out + 130u;
    for (uint i = 0u; i < k; ++i) {
        const uint id = ~uint(top[i]);
        uint pos = i;
        while (pos > 0u && id < ids[pos - 1u]) {
            ids[pos] = ids[pos - 1u];
            --pos;
        }
        ids[pos] = id;
    }
}

template <typename Q, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_dyadic_score_sub16_kv(
    device const Q* q_pre [[buffer(0)]],
    device const half* sub16 [[buffer(1)]],
    device const uint* rope [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    device const RxDyadicSub16Route& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint Q_CHUNK = 8u;
    constexpr uint BLOCKS_PER_TG = 64u;
    threadgroup float4 q_tg[Q_CHUNK * (D / 4u)];
    const uint kv = tg.x;
    const uint b0 = tg.y * BLOCKS_PER_TG;
    const uint b1 = min(b0 + BLOCKS_PER_TG, p.blocks);
    if (b0 >= b1) return;
    const float scale = p.scale;
    device const half* head_sub = sub16 + ulong(kv) * p.capacity * (4ul * D);
    for (uint q_off = 0u; q_off < p.gqa; q_off += Q_CHUNK) {
        const uint q_cnt = min(Q_CHUNK, p.gqa - q_off);
        if (tid < D / 4u) {
            for (uint q = 0u; q < q_cnt; ++q) {
                const uint qh = kv * p.gqa + q_off + q;
                q_tg[q * (D / 4u) + tid] = t1_dyadic_rope(q_pre + ulong(qh) * D, rope, tid * 4u, float(p.pos));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = b0 + sg; b < b1; b += 4u) {
            device const half* blk = head_sub + ulong(b) * (4ul * D);
            float best[Q_CHUNK];
            #pragma unroll
            for (uint q = 0u; q < Q_CHUNK; ++q) best[q] = -INFINITY;
            #pragma clang loop unroll(disable)
            for (uint m = 0u; m < 4u; ++m) {
                device const half* sub = blk + ulong(m) * D;
                float acc[Q_CHUNK];
                #pragma unroll
                for (uint q = 0u; q < Q_CHUNK; ++q) acc[q] = 0.0f;
                #pragma clang loop unroll(disable)
                for (uint c = lane * 4u; c < D; c += 128u) {
                    const float4 kv_vec = t1_seal_load4(sub, c);
                    const uint qcol = c / 4u;
                    #pragma unroll
                    for (uint q = 0u; q < Q_CHUNK; ++q) {
                        if (q < q_cnt) acc[q] += dot(q_tg[q * (D / 4u) + qcol], kv_vec);
                    }
                }
                #pragma unroll
                for (uint q = 0u; q < Q_CHUNK; ++q) {
                    if (q < q_cnt) {
                        const float s = simd_sum(acc[q]) * scale;
                        best[q] = max(best[q], s);
                    }
                }
            }
            if (lane == 0u) {
                #pragma unroll
                for (uint q = 0u; q < Q_CHUNK; ++q) {
                    if (q < q_cnt) {
                        const uint qh = kv * p.gqa + q_off + q;
                        scores_out[ulong(qh) * p.blocks + b] = best[q];
                    }
                }
            }
        }
        if (q_off + Q_CHUNK < p.gqa) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename Q, typename KV, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_dyadic_res_lse(
    device const Q* q_pre [[buffer(0)]],
    device const KV* ksinks [[buffer(1)]],
    device const KV* ktail [[buffer(2)]],
    device const uint* rope [[buffer(3)]],
    device const float* scores_in [[buffer(4)]],
    device float* lse_out [[buffer(5)]],
    device const RxDyadicSub16Route& p [[buffer(6)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 q_tg[D / 4u];
    threadgroup float res_scores[96];
    threadgroup float sg_acc[4];
    if (tid < D / 4u) {
        q_tg[tid] = t1_dyadic_rope(q_pre + ulong(qh) * D, rope, tid * 4u, float(p.pos));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint kv = qh / p.gqa;
    const float scale = p.scale;
    const uint res_n = 16u + p.tail_len;
    device const KV* sk = ksinks + ulong(kv) * (16ul * D);
    device const KV* tk = ktail + ulong(kv) * (80ul * D);
    for (uint r = sg; r < res_n; r += 4u) {
        device const KV* row = r < 16u ? (sk + ulong(r) * D) : (tk + ulong(r - 16u) * D);
        float d = 0.0f;
        for (uint c = lane * 4u; c < D; c += 128u) d += dot(q_tg[c / 4u], t1_seal_load4(row, c));
        const float s = simd_sum(d) * scale;
        if (lane == 0u) res_scores[r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint blocks = p.blocks;
    device const float* row_scores = scores_in + ulong(qh) * blocks;
    float local_max = tid < res_n ? res_scores[tid] : -INFINITY;
    for (uint b = tid; b < blocks; b += 128u) local_max = max(local_max, row_scores[b]);
    const float sm = simd_max(local_max);
    if (lane == 0u) sg_acc[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m_all = max(max(sg_acc[0], sg_acc[1]), max(sg_acc[2], sg_acc[3]));
    float local_sum = tid < res_n ? t1_seal_alpha(res_scores[tid], m_all) : 0.0f;
    for (uint b = tid; b < blocks; b += 128u) local_sum += t1_seal_alpha(row_scores[b], m_all);
    const float ss = simd_sum(local_sum);
    if (lane == 0u) sg_acc[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float total = sg_acc[0] + sg_acc[1] + sg_acc[2] + sg_acc[3];
        lse_out[qh] = m_all + fast::log(max(total, 1e-30f));
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_dyadic_pool_lse(
    device const float* scores_in [[buffer(0)]],
    device const float* lse_in [[buffer(1)]],
    device uint* routes [[buffer(2)]],
    device const RxDyadicPoolLse& p [[buffer(3)]],
    uint rgroup [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint scores[1792];
    threadgroup ulong top[128], winners[4];
    const uint blocks = p.blocks, k = p.k;
    device uint* out = routes + ulong(rgroup) * (130ul + k);
    if (k == blocks) {
        for (uint i = tid; i < 130u; i += 128u) out[i] = 0u;
        for (uint i = tid; i < k; i += 128u) out[130u + i] = i;
        return;
    }
    top[tid] = 0ul;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q0 = rgroup * p.rgroup_size;
    const uint q1 = min(q0 + p.rgroup_size, p.hq);
    for (uint first = 0u; first < blocks; first += 1792u) {
        const uint count = min(1792u, blocks - first);
        for (uint i = tid; i < count; i += 128u) {
            const uint b = first + i;
            float best = -INFINITY;
            if (p.rgroup_size == 1u) {
                best = scores_in[ulong(rgroup) * blocks + b];
            } else {
                for (uint qh = q0; qh < q1; ++qh) {
                    best = max(best, scores_in[ulong(qh) * blocks + b] - lse_in[qh]);
                }
            }
            scores[i] = max(t1_dyadic_score_key(best), 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t1_dyadic_select_tile(scores, top, winners, first, count, k, tid, lane, sg);
    }
    if (tid == 0u) t1_dyadic_write_sorted_ids(top, out, k);
}

#define RX_T1_DYADIC_SYNC(D, T, S) \
template [[host_name("t1_tq4_dyadic_sync_range_d" #D "_" #S)]] kernel void t1_tq4_dyadic_sync_range<T, D>( \
    device const uint*, device const half*, device const half*, device const uint*, device const half*, \
    device const half*, device const uint*, device half*, device float*, device const RxDyadicSync&, uint2, uint);
#define RX_T1_DYADIC_SYNC_TYPES(D) \
    RX_T1_DYADIC_SYNC(D, half, f16) \
    RX_T1_DYADIC_SYNC(D, bfloat, bf16)
RX_T1_DYADIC_SYNC_TYPES(64)
RX_T1_DYADIC_SYNC_TYPES(128)
RX_T1_DYADIC_SYNC_TYPES(256)
RX_T1_DYADIC_SYNC_TYPES(512)

#define RX_T1_DYADIC_SCORE_KV(D, Q, S) \
template [[host_name("t1_tq4_dyadic_score_sub16_kv_d" #D "_" #S)]] kernel void t1_tq4_dyadic_score_sub16_kv<Q, D>( \
    device const Q*, device const half*, device const uint*, device float*, device const RxDyadicSub16Route&, \
    uint2, uint, uint, uint);
#define RX_T1_DYADIC_SCORE_KV_TYPES(D) \
    RX_T1_DYADIC_SCORE_KV(D, half, f16) \
    RX_T1_DYADIC_SCORE_KV(D, bfloat, bf16) \
    RX_T1_DYADIC_SCORE_KV(D, float, f32)
RX_T1_DYADIC_SCORE_KV_TYPES(64)
RX_T1_DYADIC_SCORE_KV_TYPES(128)
RX_T1_DYADIC_SCORE_KV_TYPES(256)
RX_T1_DYADIC_SCORE_KV_TYPES(512)

#define RX_T1_DYADIC_RES_LSE(D, Q, KV, S) \
template [[host_name("t1_tq4_dyadic_res_lse_d" #D "_" #S)]] kernel void t1_tq4_dyadic_res_lse<Q, KV, D>( \
    device const Q*, device const KV*, device const KV*, device const uint*, device const float*, \
    device float*, device const RxDyadicSub16Route&, uint, uint, uint, uint);
#define RX_T1_DYADIC_RES_LSE_TYPES(D) \
    RX_T1_DYADIC_RES_LSE(D, half, half, f16) \
    RX_T1_DYADIC_RES_LSE(D, bfloat, bfloat, bf16) \
    RX_T1_DYADIC_RES_LSE(D, float, half, f32_kvf16) \
    RX_T1_DYADIC_RES_LSE(D, float, bfloat, f32_kvbf16)
RX_T1_DYADIC_RES_LSE_TYPES(64)
RX_T1_DYADIC_RES_LSE_TYPES(128)
RX_T1_DYADIC_RES_LSE_TYPES(256)
RX_T1_DYADIC_RES_LSE_TYPES(512)
