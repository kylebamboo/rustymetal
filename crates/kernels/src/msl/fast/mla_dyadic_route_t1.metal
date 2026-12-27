// Classic absorbed MLA. One independent routing group per query-head tile.
struct RxMlaDyadic {
    uint heads, rows, blocks, budget, nodes, tile, splits;
    float scale;
    ulong kv_bs;
    uint tree_capacity, sketch_stride;
    ulong q_off, kv_off;
};

// Page sealing uses the same fixed nine-stage order as query sketches.
static inline void t1_md_walsh(threadgroup float* transform, uint tid) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stage = 0; stage < 9; ++stage) {
        const uint stride = 1u << stage, read = (stage & 1u) * 512u;
        for (uint d = tid; d < 512; d += 128) {
            const float a = transform[read + (d & ~stride)], b = transform[read + (d | stride)];
            transform[512u - read + d] = (d & stride) ? a - b : a + b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline uint t1_md_sign_word(threadgroup const float* transform, uint word_index) {
#pragma METAL fp math_mode(safe)
    uint word = 0;
    for (uint j = 0; j < 32; ++j) {
        const float x = transform[512u + word_index * 32u + j];
        if ((as_type<uint>(x) & 0x7fffffffu) < 0x7f800000u && x >= 0.0f) word |= 1u << j;
    }
    return word;
}

template <typename Q>
static inline void t1_md_query_signs(
    device const Q* q, device const uint* coeff, threadgroup uint* signs, uint lane
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    float word[16];
    bool bad = false;
    #pragma unroll
    for (uint w = 0; w < 16; ++w) {
        const uint bits = as_type<uint>(t1_to_f32(q[32u * w + lane]));
        bad |= (bits & 0x7fffffffu) >= 0x7f800000u;
        word[w] = as_type<float>(bits ^ (((coeff[w] >> lane) & 1u) << 31u));
    }
    const bool finite = !simd_any(bad);
    #pragma unroll
    for (uint stage = 0; stage < 5; ++stage) {
        const uint step = 1u << stage;
        #pragma unroll
        for (uint w = 0; w < 16; ++w) {
            const float other = simd_shuffle_xor(word[w], step);
            word[w] = lane & step ? other - word[w] : word[w] + other;
        }
    }
    #pragma unroll
    for (uint step = 1; step < 16; step <<= 1) {
        #pragma unroll
        for (uint w = 0; w < 16; ++w) {
            if (w & step) continue;
            const float a = word[w], b = word[w + step];
            word[w] = a + b;
            word[w + step] = a - b;
        }
    }
    #pragma unroll
    for (uint w = 0; w < 16; ++w) {
        const float x = word[w];
        const bool set = finite && (as_type<uint>(x) & 0x7fffffffu) < 0x7f800000u && x >= 0.0f;
        const uint mask = simd_or(set ? 1u << lane : 0u);
        if (lane == w) signs[w] = mask;
    }
}

static inline uint t1_md_prefix(uint n, uint tid, threadgroup uint* totals) {
    const uint group = tid / 32u;
    const uint sum = simd_prefix_inclusive_sum(n);
    if ((tid & 31u) == 31u) totals[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint i = 0; i < group; ++i) base += totals[i];
    return base + sum;
}

template <typename Q, uint TILE>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_route(
    device const Q* query [[buffer(0)]], device const uint* sketch [[buffer(1)]],
    device const uint* coeff [[buffer(2)]], device uint* keys [[buffer(3)]],
    device uint* out [[buffer(4)]], device const RxMlaDyadic& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    threadgroup uint signs[TILE][16];
    threadgroup atomic_uint histogram[513];
    threadgroup uint bucket_sums[4], tie_sums[4], selected_sums[4];
    threadgroup uint boundary, quota, cutoff;
    const uint head = tg.x * TILE;
    const uint count = min(TILE, p.heads - head);
    for (uint h = tid / 32u; h < count; h += 4u) {
        device const Q* q = query + p.q_off + (ulong(tg.y) * p.heads + head + h) * 576ul;
        t1_md_query_signs(q, coeff, signs[h], tid & 31u);
    }

    for (uint m = tid; m <= 512; m += 128) atomic_store_explicit(histogram + m, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tile_row = tg.y * ((p.heads + TILE - 1) / TILE) + tg.x;
    keys += ulong(tile_row) * p.blocks;
    sketch += ulong(tg.y) * p.tree_capacity * p.sketch_stride;
    const uint span = (p.blocks + 127u) / 128u;
    const uint begin = min(tid * span, p.blocks), end = min(begin + span, p.blocks);
    for (uint b = begin; b < end; ++b) {
        uint s[16];
        #pragma unroll
        for (uint w = 0; w < 16; ++w) s[w] = sketch[b * p.sketch_stride + w];
        uint best = 0;
        for (uint h = 0; h < count; ++h) {
            uint misses = 0;
            #pragma unroll
            for (uint w = 0; w < 16; ++w) misses += popcount(signs[h][w] ^ s[w]);
            best = max(best, 512u - misses);
        }
        keys[b] = (best << 20u) | b;
        atomic_fetch_add_explicit(histogram + best, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint high = 512u - 4u * tid;
    uint buckets[4];
    uint local_total = 0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        buckets[i] = atomic_load_explicit(histogram + high - i, memory_order_relaxed);
        local_total += buckets[i];
    }
    const uint through = t1_md_prefix(local_total, tid, bucket_sums);
    uint above = through - local_total;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        if (above < p.budget && p.budget <= above + buckets[i]) {
            boundary = high - i;
            quota = p.budget - above;
        }
        above += buckets[i];
    }
    // Bucket zero follows the 512 buckets covered by the parallel scan.
    if (tid == 127u && through < p.budget) {
        boundary = 0;
        quota = p.budget - through;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ties = 0, better = 0;
    for (uint j = begin; j < end; ++j) {
        const uint score = keys[j] >> 20u;
        ties += uint(score == boundary);
        better += uint(score > boundary);
    }
    const uint tie_prefix = t1_md_prefix(ties, tid, tie_sums);
    // Convert the forward prefix to the number of ties at larger physical IDs.
    const uint higher_ids = (tie_sums[0] + tie_sums[1] + tie_sums[2] + tie_sums[3]) - tie_prefix;
    const uint keep = min(ties, quota - min(quota, higher_ids));
    if (keep != 0 && higher_ids + keep == quota) {
        uint left = keep;
        for (uint j = end; j > begin; --j) {
            if ((keys[j - 1] >> 20u) == boundary && --left == 0) {
                cutoff = keys[j - 1];
                break;
            }
        }
    }
    const uint selected = better + keep;
    // The scan also publishes the single cutoff before any thread scatters.
    uint write = t1_md_prefix(selected, tid, selected_sums) - selected;
    out += ulong(tile_row) * p.budget;
    for (uint j = begin; j < end; ++j) {
        if (keys[j] >= cutoff) out[write++] = j;
    }
}

#define RX_MLA_ROUTE(Q, QT, TILE) \
    template [[host_name("t1_mla_dyadic_route_" #Q "_h" #TILE)]] \
    [[kernel]] void t1_mla_dyadic_route<QT, TILE>(device const QT*, device const uint*, device const uint*, \
        device uint*, device uint*, device const RxMlaDyadic&, uint2, uint);
RX_MLA_ROUTE(f32, float, 8)
RX_MLA_ROUTE(f32, float, 16)
RX_MLA_ROUTE(f16, half, 8)
RX_MLA_ROUTE(f16, half, 16)
RX_MLA_ROUTE(bf16, bfloat, 8)
RX_MLA_ROUTE(bf16, bfloat, 16)
#undef RX_MLA_ROUTE
