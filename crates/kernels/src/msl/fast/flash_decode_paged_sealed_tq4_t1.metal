// Each thread owns the same channel across all Welford levels. Positions need no
// storage: a dyadic node covers a contiguous run of logical token positions.
struct RxPagedDyadicState {
    uint blocks, heads, dim, start;
};

[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_paged_dyadic_header(
    device const float* keys [[buffer(0)]],
    device float* headers [[buffer(1)]],
    device const RxPagedDyadicState& p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float2 partial[128];
    const uint shard = tid / 32u, lane = tid % 32u;
    const uint col = tg.x * 32u + lane;
    device const float* x = keys + (ulong(tg.y) * 64ul + shard * 16u) * p.dim + col;
    float mean = 0.0f, m2 = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        const float k = x[ulong(j) * p.dim];
        const float delta = k - mean;
        mean = fma(1.0f / float(j + 1u), delta, mean);
        m2 = fma(delta, k - mean, m2);
    }
    partial[tid] = float2(mean, m2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shard == 0u) {
        const float2 a = partial[lane], b = partial[32u + lane];
        const float2 c = partial[64u + lane], d = partial[96u + lane];
        const float dx = b.x - a.x, dy = d.x - c.x;
        const float lo = fma(0.5f, dx, a.x), hi = fma(0.5f, dy, c.x);
        const float lo_m2 = fma(8.0f, dx * dx, a.y + b.y);
        const float hi_m2 = fma(8.0f, dy * dy, c.y + d.y);
        const float diff = hi - lo;
        const ulong at = ulong(tg.y) * 2ul * p.dim + col;
        headers[at] = fma(0.5f, diff, lo);
        headers[at + p.dim] = fma(16.0f, diff * diff, lo_m2 + hi_m2);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_paged_dyadic_fold(
    device const float* moment_hdr [[buffer(0)]],
    device const half* sealed_vmean [[buffer(1)]],
    device const uint* page_ids [[buffer(2)]],
    device float* forest [[buffer(3)]],
    device const RxPagedDyadicState& p [[buffer(4)]],
    device const float* previous [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint cached_pages[128];
    const uint col = 4u * tid;
    device float* tree = forest + ulong(head) * 16ul * 3ul * p.dim + col;
    if (p.start != 0u && col < p.dim) {
        for (uint level = 0u; level < 16u; ++level) {
            if ((p.start & (1u << level)) == 0u) continue;
            const ulong slot = ulong(level) * 3ul * p.dim;
            device const float* src = previous + ulong(head) * 16ul * 3ul * p.dim + col + slot;
            for (uint side = 0u; side < 3u; ++side) {
                *reinterpret_cast<device packed_float4*>(tree + slot + side * p.dim) =
                    packed_float4(t1_seal_load4(src, side * p.dim));
            }
        }
    }
    for (uint base = 0u; base < p.blocks; base += 128u) {
        const uint count = min(128u, p.blocks - base);
        if (tid < count) cached_pages[tid] = page_ids[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < p.dim) for (uint i = 0u; i < count; ++i) {
            const uint logical = p.start + base + i;
            const ulong page = ulong(cached_pages[i]) * p.heads + head;
            const ulong hdr = page * 2ul * p.dim + col;
            float4 mean = t1_seal_load4(moment_hdr, hdr);
            float4 m2 = t1_seal_load4(moment_hdr, hdr + p.dim);
            float4 value = t1_seal_load4(sealed_vmean, page * p.dim + col);
            uint level = 0u;
            // The set low bits in logical describe the older subtrees this leaf joins.
            for (uint carry = logical; (carry & 1u) != 0u; carry >>= 1u, ++level) {
                const ulong slot = ulong(level) * 3ul * p.dim;
                const float4 older = t1_seal_load4(tree, slot);
                const float4 delta = mean - older;
                mean = fma(float4(0.5f), delta, older);
                m2 = fma(float4(float(32u << level)), delta * delta, t1_seal_load4(tree, slot + p.dim) + m2);
                const float4 older_v = t1_seal_load4(tree, slot + 2ul * p.dim);
                value = fma(float4(0.5f), value - older_v, older_v);
            }
            device float* dst = tree + ulong(level) * 3ul * p.dim;
            *reinterpret_cast<device packed_float4*>(dst) = packed_float4(mean);
            *reinterpret_cast<device packed_float4*>(dst + p.dim) = packed_float4(m2);
            *reinterpret_cast<device packed_float4*>(dst + 2ul * p.dim) = packed_float4(value);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct RxPagedSealedAttn {
    uint tq, heads, offset, packed, layer, kb, vb, fresh_rows, gqa, dim;
    float scale;
    uint selected, delta_mode;
    float delta_max, tau_mass;
    uint splits, split_pages, page_flags_on;
};

#define RX_PAGED_SEALED_ARGS(Q, T) \
    device const Q* q [[buffer(0)]], device const uint* pages [[buffer(1)]], \
    device const uint* kq [[buffer(2)]], device const half* km [[buffer(3)]], device const half* mean_k [[buffer(4)]], \
    device const uint* vq [[buffer(5)]], device const half* vm [[buffer(6)]], device const half* mean_v [[buffer(7)]], \
    device const T* sink_k [[buffer(8)]], device const T* sink_v [[buffer(9)]], \
    device const T* tail_k [[buffer(10)]], device const T* tail_v [[buffer(11)]], \
    device const T* fresh_k [[buffer(12)]], device const T* fresh_v [[buffer(13)]], \
    device Q* y [[buffer(14)]], device const RxPagedSealedAttn& p [[buffer(15)]], \
    device const uint* ids [[buffer(16)]], device const float* headers [[buffer(17)]], \
    device const float* forest [[buffer(18)]], device const uint* rope [[buffer(19)]], device const Q* pre_q [[buffer(20)]], \
    device float* split_out [[buffer(21)]], device const uint* page_flags [[buffer(22)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

template <typename Q, uint D>
static inline void t1_paged_sealed_summary(
    device const Q* q, device const uint* ids, device const float* headers, device const half* mean_v,
    device const uint* pages, device const float* forest, device const uint* rope,
    device const RxPagedSealedAttn& p, uint kv, uint tid, thread RxDyadicAccum& acc,
    threadgroup float* partial, threadgroup float* pair_key
) {
    const uint col = 4u * (tid % (D / 4u));
    const float2 anchor(acc.m, acc.norm);
    uint first = 0u, i = 0u;
    for (int level = 15; level >= 0; --level) {
        const uint count = 1u << uint(level);
        if ((p.packed & count) == 0u) continue;
        const uint stop = first + count;
        const uint begin = i;
        while (i < p.selected && ids[i] < stop) ++i;
        const uint taken = i - begin;
        if (taken < count) {
            const ulong node = (ulong(kv) * 16ul + uint(level)) * 3ul * D + col;
            float4 key = t1_seal_load4(forest, node);
            float4 m2 = t1_seal_load4(forest, node + D);
            float4 value = t1_seal_load4(forest, node + 2u * D);
            const float kept = float(64u * (count - taken));
            const float center = float(16ul + ulong(first) * 64ul) + 32.0f * float(count) - 0.5f;
            float relative = float(p.offset) - center;
            if (taken != 0u) {
                float4 rk(0.0f), rv(0.0f), rm2(0.0f);
                float rp = 0.0f;
                for (uint j = begin; j < i; ++j) {
                    const uint page = ids[j];
                    const ulong cell = ulong(pages[page]) * p.heads + kv;
                    const ulong base = cell * 2ul * D + col;
                    const float n = float(j - begin);
                    const float w = 1.0f / (n + 1.0f);
                    const float4 diff = t1_seal_load4(headers, base) - rk;
                    rk = fma(float4(w), diff, rk);
                    rm2 = fma(float4(64.0f * n * w), diff * diff, rm2 + t1_seal_load4(headers, base + D));
                    const float4 v = t1_seal_load4(mean_v, cell * D + col);
                    rv = fma(float4(w), v - rv, rv);
                    const float midpoint = float(16ul + ulong(page) * 64ul) + 31.5f;
                    rp = fma(w, midpoint - rp, rp);
                }
                const float weight = float(taken) / float(count - taken);
                const float4 diff = key - rk;
                key = fma(float4(weight), diff, key);
                value = fma(float4(weight), value - rv, value);
                m2 = fma(float4(-64.0f * float(count) * weight), diff * diff, m2 - rm2);
                relative -= weight * (center - rp);
            }
            acc.bad |= !t1_dyadic_finite4(m2);
            m2 = max(m2, float4(0.0f)) / kept;
            if (p.delta_mode == 2u)
                *reinterpret_cast<threadgroup packed_float4*>(pair_key + col) = packed_float4(key);
            if (p.delta_mode == 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const uint at = 2u * (col + c);
                const float theta = as_type<float>(rope[at + 1u]);
                const float gamma = t1_dyadic_damping(kept, theta);
                if (p.delta_mode == 2u && theta != 0.0f) {
                    const float mate = pair_key[rope[at]];
                    m2[c] += (0.5f * max(1.0f - gamma * gamma, 0.0f)) * (key[c] * key[c] + mate * mate);
                }
                key[c] *= gamma;
            }
            if (p.delta_mode == 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
            const float4 qr = t1_dyadic_rope(q, rope, col, relative);
            const float dq = p.delta_mode == 0u ? 0.0f : t1_dyadic_tile_sum<D>(dot(qr * qr, m2), tid, partial);
            const float ds = t1_dyadic_tile_sum<D>(dot(qr, key), tid, partial);
            const float variance = 0.5f * p.scale * p.scale * dq;
            float correction = 0.0f;
            if (p.delta_mode == 1u) correction = clamp(variance, 0.0f, p.delta_max);
            if (p.delta_mode == 2u) {
                const float s1 = fma(ds, p.scale, fast::log(kept));
                const float ref = max(anchor.x, s1);
                const float term = t1_seal_alpha(s1, ref);
                const float weight = term / (anchor.y * t1_seal_alpha(anchor.x, ref) + term + 1e-20f);
                correction = variance * (weight / (weight + p.tau_mass));
            }
            acc.bad |= !t1_seal_finite(dq);
            acc.push(fma(p.scale, ds, correction), kept, value, float4(0.0f));
        }
        first = stop;
    }
}

// Every tile stays within one KV head. The time-major tiles share packed
// loads even when the final tile spans adjacent prefill positions.
template <typename Q, typename T, uint D, bool Sparse>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_paged_sealed_attend(RX_PAGED_SEALED_ARGS(Q, T)) {
    constexpr uint Features = D / 4u, Tile = 128u / Features, Chunk = Tile < 4u ? Tile : 4u;
    threadgroup float partial[4];
    threadgroup float pair_key[Sparse ? Tile * D : 1u];
    threadgroup float4 keys[Tile > 1u ? Features * Chunk : 1u];
    threadgroup float4 values[Tile > 1u ? Features * Chunk : 1u];
    threadgroup float4 means[Tile > 1u ? 2u * Features : 1u];
    const uint feature = tid % Features, col = feature * 4u, group = feature / 16u, sub = feature % 16u;
    const uint item = tg.x * Tile + tid / Features;
    const uint last = min(p.tq * p.gqa, (tg.x + 1u) * Tile) - 1u;
    const uint live = min(item, last), kv = tg.y, split = tg.z;
    const ulong row = ulong(kv * p.gqa + live % p.gqa) * p.tq + live / p.gqa;
    const ulong end = ulong(p.offset) + live / p.gqa + 1ul;
    const ulong tile_end = ulong(p.offset) + last / p.gqa + 1ul;
    const ulong body = end > 16ul ? end - 16ul : 0ul;
    const ulong complete_pages = body / 64ul;
    if (Sparse) ids += ulong(kv) * p.selected;
    const float4 query = t1_seal_load4(q, row * D + col);
    RxDyadicAccum acc = { float4(0.0f), float4(0.0f), 0.0f, 0.0f, !t1_dyadic_finite4(query) };
    if (split == 0u) {
        for (ulong pos = 0ul; pos < min(tile_end, 16ul); ++pos) {
            const ulong at = (ulong(kv) * 16ul + pos) * D + col;
            const float score = t1_dyadic_tile_sum<D>(dot(query, t1_seal_load4(sink_k, at)), tid, partial);
            if (pos < end) acc.push(p.scale * score, 1.0f, t1_seal_load4(sink_v, at), float4(0.0f));
        }
        const bool fresh = complete_pages < p.packed;
        // Lanes with an empty tail still execute the SIMD reduction. Read a
        // sink row as a safe placeholder and discard all of its contributions.
        const ulong start = fresh
            ? ulong(kv) * p.fresh_rows + (complete_pages + p.fresh_rows / 64u - p.packed) * 64ul
            : ulong(kv) * 64ul;
        const ulong tail = body % 64ul;
        const ulong first_end = ulong(p.offset) + (tg.x * Tile) / p.gqa + 1ul;
        const ulong first_body = max(16ul, first_end) - 16ul;
        const ulong last_body = max(16ul, tile_end) - 16ul;
        const ulong count = first_body / 64ul == last_body / 64ul ? last_body % 64ul : 63ul;
        for (ulong j = 0ul; j < count; ++j) {
            const bool visible = j < tail;
            const ulong at = visible ? (start + j) * D + col : col;
            const float4 key = t1_seal_load4(visible ? (fresh ? fresh_k : tail_k) : sink_k, at);
            const float score = t1_dyadic_tile_sum<D>(dot(query, key), tid, partial);
            if (visible) {
                const float4 value = t1_seal_load4(fresh ? fresh_v : tail_v, at);
                acc.push(p.scale * score, 1.0f, value, float4(0.0f));
            }
        }
        if (Sparse) t1_paged_sealed_summary<Q, D>(pre_q + row * D, ids, headers, mean_v, pages,
            forest, rope, p, kv, tid, acc, partial, pair_key + (tid / Features) * D);
    }
    const float4 qrot = t1_seal_rotate(query, sub, t1_seal_mask(p.layer, kv, group, false), false);
    const ulong read_pages = Sparse ? ulong(p.selected) : (max(tile_end, 16ul) - 16ul) / 64ul;
    const ulong first = p.splits == 1u || split == 0u ? 0ul : ulong(split - 1u) * p.split_pages;
    const ulong stop = p.splits == 1u ? read_pages : (split == 0u ? 0ul : min(read_pages, first + p.split_pages));
    for (ulong page = first; page < stop; ++page) {
        const ulong b = Sparse ? ulong(ids[page]) : page;
        const uint pid = pages[b];
        const uint vb = (p.page_flags_on != 0u && (page_flags[pid] & 1u) != 0u) ? 2u : p.vb;
        const ulong cell = ulong(pid) * p.heads + kv;
        float4 km4, vm4;
        if (Tile > 1u) {
            if (tid < Features) {
                means[tid] = t1_seal_load4(mean_k, cell * D + col);
                means[Features + tid] = t1_seal_load4(mean_v, cell * D + col);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            km4 = means[feature];
            vm4 = means[Features + feature];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            km4 = t1_seal_load4(mean_k, cell * D + col);
            vm4 = t1_seal_load4(mean_v, cell * D + col);
        }
        const float bias = t1_dyadic_tile_sum<D>(dot(query, km4), tid, partial);
        if (Tile > 1u) {
            for (uint j = 0u; j < 64u; j += Chunk) {
                if (tid < Features * Chunk) {
                    const ulong token = cell * 64ul + j + tid / Features;
                    keys[tid] = t1_dyadic_unpack(kq, km, token, group, D / 64u, sub, p.kb);
                    values[tid] = t1_seal_codes(vq + (token * (D / 64u) + group) * (2u * p.vb), sub, vb)
                        * float(vm[token * (D / 64u) + group]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint i = 0u; i < Chunk; ++i) {
                    const uint at = i * Features + feature;
                    const float score = t1_dyadic_tile_sum<D>(dot(qrot, keys[at]), tid, partial) + bias;
                    if (b < complete_pages) acc.push(p.scale * score, 1.0f, vm4, values[at]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint j = 0u; j < 64u; ++j) {
                const ulong token = cell * 64ul + j;
                const float4 key = t1_dyadic_unpack(kq, km, token, group, D / 64u, sub, p.kb);
                const float4 value = t1_seal_codes(vq + (token * (D / 64u) + group) * (2u * p.vb), sub, vb)
                    * float(vm[token * (D / 64u) + group]);
                const float score = t1_dyadic_tile_sum<D>(dot(qrot, key), tid, partial) + bias;
                acc.push(p.scale * score, 1.0f, vm4, value);
            }
        }
    }
    if (p.splits > 1u) {
        const bool bad = acc.bad || !t1_dyadic_finite4(acc.dense) || !t1_dyadic_finite4(acc.rotated);
        const bool poison = t1_dyadic_tile_sum<D>(float(bad), tid, partial) != 0.0f;
        if (item <= last) {
            device float* dst = split_out + (row * p.splits + split) * (2ul + 2ul * D);
            if (feature == 0u) {
                dst[0] = acc.m;
                dst[1] = poison ? as_type<float>(0x7fc00000u) : acc.norm;
            }
            *reinterpret_cast<device packed_float4*>(dst + 2u + col) = packed_float4(acc.dense);
            *reinterpret_cast<device packed_float4*>(dst + 2u + D + col) = packed_float4(acc.rotated);
        }
    } else {
        const float4 unrot = t1_seal_rotate(acc.rotated, sub, t1_seal_mask(p.layer, kv, group, true), true);
        const float4 value = (acc.dense + unrot) / acc.norm;
        const bool bad = acc.bad || !t1_dyadic_finite4(value);
        const bool poison = t1_dyadic_tile_sum<D>(float(bad), tid, partial) != 0.0f;
        if (item <= last) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                y[row * D + col + i] = t1_store_exact<Q>(poison ? as_type<float>(0x7fc00000u) : value[i]);
            }
        }
    }
}

#define RX_PAGED_SEALED_WIDTH(D, Q, T, S) \
    template [[host_name("t1_tq4_paged_sealed_attend_d" #D "_" #S)]] kernel void t1_tq4_paged_sealed_attend<Q, T, D, false>(RX_PAGED_SEALED_ARGS(Q, T)); \
    template [[host_name("t1_tq4_paged_sealed_sparse_d" #D "_" #S)]] kernel void t1_tq4_paged_sealed_attend<Q, T, D, true>(RX_PAGED_SEALED_ARGS(Q, T));
RX_T1_SEALED_ALL(RX_PAGED_SEALED_WIDTH)
#undef RX_PAGED_SEALED_ARGS
