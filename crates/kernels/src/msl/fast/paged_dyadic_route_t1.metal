// Compiled after flash_decode_dyadic_tq4_t1.metal, which owns the common H64 primitives.
template <typename Q, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_paged_dyadic_sign(
    device const Q* q [[buffer(0)]],
    device uint* signs [[buffer(1)]],
    constant uint* pi_mask [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint tiles = (D + 63u) / 64u, words = (D + 31u) / 32u;
    threadgroup float2 butterfly[32u * tiles];
    for (uint g = sg; g < tiles; g += 4u) {
        const uint col = 64u * g + 2u * lane;
        float2 x(0.0f);
        if (col < D) {
            const uint mask = pi_mask[col / 32u] >> (col % 32u);
            const ulong at = ulong(row) * D + col;
            if ((mask & 1u) == 0u) x.x = float(q[at]);
            if ((mask & 2u) == 0u && col + 1u < D) x.y = float(q[at + 1ul]);
        }
        butterfly[32u * g + lane] = t1_dyadic_h64(x, lane, t1_dyadic_splitmix64(g), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint full = D / 64u;
    if ((full & (full - 1u)) == 0u) {
        for (uint span = 32u; span < full * 32u; span <<= 1u) {
            for (uint i = tid; i < full * 16u; i += 128u) {
                const uint a = (i / span) * 2u * span + i % span;
                const float2 lo = butterfly[a], hi = butterfly[a + span];
                butterfly[a] = lo + hi;
                butterfly[a + span] = lo - hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint g = sg; g < tiles; g += 4u) {
        const float2 x = butterfly[32u * g + lane];
        const uint col = 64u * g + 2u * lane;
        const uint pair = uint(col < D) * t1_dyadic_sign(x.x)
            | (uint(col + 1u < D) * t1_dyadic_sign(x.y) << 1u);
        const uint shift = 2u * (lane % 16u);
        const uint lo = simd_or(lane < 16u ? pair << shift : 0u);
        const uint hi = simd_or(lane >= 16u ? pair << shift : 0u);
        if (lane == 0u) {
            const ulong at = ulong(row) * words + 2u * g;
            signs[at] = lo;
            if (2u * g + 1u < words) signs[at + 1ul] = hi;
        }
    }
}

struct RxPagedDyadicRoute {
    uint dim, blocks, k, gqa, heads;
    uint kappa, spill_flags, _pad;
};

[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_paged_dyadic_score(
    device const uint* q_bits [[buffer(0)]],
    device const uint* sketches [[buffer(1)]],
    device const uint* page_ids [[buffer(2)]],
    device uint* scratch [[buffer(3)]],
    device const RxPagedDyadicRoute& p [[buffer(4)]],
    device const uint* residency_bitmap [[buffer(5)]],
    device const float* lambda_per_layer [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (p.k >= p.blocks || p.k == 0u) return;
    threadgroup uint query_tile[128];
    device uint* keys = scratch + ulong(head) * p.blocks;
    const bool use_lru = (p.spill_flags & 1u) != 0u, emit_def = (p.spill_flags & 3u) == 3u;
    const float sqrt_d = use_lru ? precise::sqrt(float(p.dim)) : 1.0f, lam = use_lru ? lambda_per_layer[0] : 0.0f;
    device uint* raw_keys = scratch + ulong(p.heads + head) * p.blocks;
    const uint words = (p.dim + 31u) / 32u;
    device const uint* queries = q_bits + ulong(head) * p.gqa * words;
    for (uint base = 0u; base < p.blocks; base += 128u) {
        const uint logical = base + tid;
        uint best = p.dim;
        for (uint first = 0u; first < p.gqa; first += 8u) {
            const uint n = min(8u, p.gqa - first);
            if (tid < n * words) query_tile[tid] = queries[ulong(first) * words + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (logical < p.blocks) {
                device const uint* key = sketches + (ulong(page_ids[logical]) * p.heads + head) * words;
                for (uint g = 0u; g < n; ++g) {
                    uint distance = 0u;
                    for (uint w = 0u; w < words; ++w) distance += popcount(query_tile[g * words + w] ^ key[w]);
                    best = min(best, distance);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (logical < p.blocks) {
            if (use_lru) {
                const uint pid = page_ids[logical], res = (residency_bitmap[pid >> 5u] >> (pid & 31u)) & 1u;
                const float z = precise::divide(float(int(p.dim) - 2 * int(best)), sqrt_d);
                const float sc = fma(1.0f, z, res != 0u ? lam : 0.0f);
                const uint qsc = uint(clamp(rint(fma(1.0f, sc, 24.0f) * 512.0f), 0.0f, 65535.0f));
                keys[logical] = (qsc << 16u) | (logical & 0xffffu);
                if (emit_def) raw_keys[logical] = (((p.dim - best + 1u) << 16u) | (logical & 0xffffu)) | (res << 31u);
            } else { keys[logical] = ((p.dim - best) << 20u) | (logical & 0xfffffu); }
        }
    }
}

// One SIMD-wide decision per threshold bit. The logical ID makes every key unique.
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_paged_dyadic_route(
    device const uint* scratch [[buffer(0)]],
    device uint* selected [[buffer(1)]],
    device const RxPagedDyadicRoute& p [[buffer(2)]],
    device uint* deferred_prefetch_out [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint totals[4];
    device uint* out = selected + ulong(head) * p.k;
    const bool emit_def = (p.spill_flags & 3u) == 3u && p.kappa > 0u;
    if (p.k >= p.blocks || p.k == 0u) {
        for (uint i = tid; i < min(p.k, p.blocks); i += 128u) out[i] = i;
        if (emit_def) for (uint i = tid; i < p.kappa; i += 128u) deferred_prefetch_out[ulong(head) * p.kappa + i] = 0xffffffffu;
        return;
    }
    device const uint* keys = scratch + ulong(head) * p.blocks;
    uint threshold = 0u;
    const uint start_bit = ((p.spill_flags & 1u) != 0u) ? (1u << 31u) : (1u << 29u);
    for (uint bit = start_bit; bit != 0u; bit >>= 1u) {
        const uint candidate = threshold | bit;
        uint local = 0u;
        for (uint i = tid; i < p.blocks; i += 128u) local += uint(keys[i] >= candidate);
        const uint rank = simd_sum(local); if (lane == 0u) totals[sg] = rank;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint population = totals[0] + totals[1] + totals[2] + totals[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (population >= p.k) threshold = candidate;
    }
    device const uint* raw_keys = scratch + ulong(p.heads + head) * p.blocks;
    uint n = 0u, local_min_res = 0xffffffffu;
    for (uint base = 0u; base < p.blocks; base += 128u) {
        const uint i = base + tid, take = uint(i < p.blocks && keys[i] >= threshold);
        if (emit_def && take != 0u && (raw_keys[i] & 0x80000000u) != 0u) local_min_res = min(local_min_res, (raw_keys[i] & 0x7fffffffu) >> 16u);
        const uint count = simd_sum(take); if (lane == 0u) totals[sg] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint at = n + simd_prefix_exclusive_sum(take);
        for (uint g = 0u; g < sg; ++g) at += totals[g];
        if (take != 0u) out[at] = i;
        n += totals[0] + totals[1] + totals[2] + totals[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (emit_def) {
        const uint sg_min = simd_min(local_min_res); if (lane == 0u) totals[sg] = sg_min;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint min_res = min(min(totals[0], totals[1]), min(totals[2], totals[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uint* def_out = deferred_prefetch_out + ulong(head) * p.kappa;
        uint p_thresh = 0u, dn = 0u;
        for (uint bit = 1u << 25u; bit != 0u; bit >>= 1u) {
            uint local = 0u;
            for (uint i = tid; i < p.blocks; i += 128u) { const uint rk = raw_keys[i]; local += uint(keys[i] < threshold && (rk & 0x80000000u) == 0u && (rk >> 16u) >= min_res && rk >= (p_thresh | bit)); }
            const uint rank = simd_sum(local); if (lane == 0u) totals[sg] = rank;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (totals[0] + totals[1] + totals[2] + totals[3] >= p.kappa) p_thresh |= bit;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint base = 0u; base < p.blocks; base += 128u) {
            const uint i = base + tid, rk = i < p.blocks ? raw_keys[i] : 0u, take = uint(i < p.blocks && keys[i] < threshold && (rk & 0x80000000u) == 0u && (rk >> 16u) >= min_res && rk >= p_thresh);
            const uint count = simd_sum(take); if (lane == 0u) totals[sg] = count;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint at = dn + simd_prefix_exclusive_sum(take); for (uint g = 0u; g < sg; ++g) at += totals[g];
            if (take != 0u && at < p.kappa) def_out[at] = rk;
            dn += totals[0] + totals[1] + totals[2] + totals[3];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = dn + tid; i < p.kappa; i += 128u) def_out[i] = 0xffffffffu;
    }
}

#define RX_PAGED_DYADIC_SIGN(D, Q, S) \
template [[host_name("t1_tq4_paged_dyadic_sign_d" #D "_" #S)]] kernel void t1_tq4_paged_dyadic_sign<Q, D>( \
    device const Q*, device uint*, constant uint*, uint, uint, uint, uint);
#define RX_PAGED_DYADIC_SIGN_TYPES(D) \
    RX_PAGED_DYADIC_SIGN(D, half, f16) \
    RX_PAGED_DYADIC_SIGN(D, bfloat, bf16) \
    RX_PAGED_DYADIC_SIGN(D, float, f32)
RX_PAGED_DYADIC_SIGN_TYPES(64)
RX_PAGED_DYADIC_SIGN_TYPES(80)
RX_PAGED_DYADIC_SIGN_TYPES(128)
RX_PAGED_DYADIC_SIGN_TYPES(256)
RX_PAGED_DYADIC_SIGN_TYPES(512)
