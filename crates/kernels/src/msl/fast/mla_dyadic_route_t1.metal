// Classic absorbed MLA. One independent routing group per query-head tile.
struct RxMlaDyadic {
    uint heads, rows, blocks, budget, nodes, tile, splits;
    float scale;
    ulong kv_bs;
};

template <typename Q, uint TILE>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_route(
    device const Q* query [[buffer(0)]], device const uint* sketch [[buffer(1)]],
    device const uint* coeff [[buffer(2)]], device uint* keys [[buffer(3)]],
    device uint* out [[buffer(4)]], constant RxMlaDyadic& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    threadgroup float transform[2][512];
    threadgroup uint signs[TILE][16];
    threadgroup atomic_uint histogram[513];
    const uint head = tg.x * TILE;
    const uint count = min(TILE, p.heads - head);
    for (uint h = 0; h < count; ++h) {
        device const Q* q = query + (ulong(tg.y) * p.heads + head + h) * 576ul;
        for (uint d = tid; d < 512; d += 128) {
            const uint sign = (coeff[d >> 5] >> (d & 31u)) & 1u;
            transform[0][d] = as_type<float>(as_type<uint>(t1_to_f32(q[d])) ^ (sign << 31u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stage = 0; stage < 9; ++stage) {
            const uint stride = 1u << stage, read = stage & 1u;
            for (uint d = tid; d < 512; d += 128) {
                const float a = transform[read][d & ~stride], b = transform[read][d | stride];
                transform[1u - read][d] = (d & stride) ? a - b : a + b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 16) {
            uint word = 0;
            for (uint j = 0; j < 32; ++j) {
                const float x = transform[1][tid * 32 + j];
                if ((as_type<uint>(x) & 0x7fffffffu) < 0x7f800000u && x >= 0.0f) word |= 1u << j;
            }
            signs[h][tid] = word;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint m = tid; m <= 512; m += 128) atomic_store_explicit(histogram + m, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tile_row = tg.y * ((p.heads + TILE - 1) / TILE) + tg.x;
    keys += ulong(tile_row) * p.blocks;
    sketch += ulong(tg.y) * p.blocks * 16ul;
    for (uint b = tid; b < p.blocks; b += 128) {
        uint best = 0;
        for (uint h = 0; h < count; ++h) {
            uint misses = 0;
            #pragma unroll
            for (uint w = 0; w < 16; ++w) misses += popcount(signs[h][w] ^ sketch[b * 16 + w]);
            best = max(best, 512u - misses);
        }
        keys[b] = (best << 20u) | b;
        atomic_fetch_add_explicit(histogram + best, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0) {
        uint needed = p.budget, boundary = 512;
        while (boundary > 0) {
            const uint bucket = atomic_load_explicit(histogram + boundary, memory_order_relaxed);
            if (bucket >= needed) break;
            needed -= bucket;
            --boundary;
        }
        uint cutoff = 0;
        for (uint j = p.blocks; j > 0; --j) {
            if (keys[j - 1] >> 20u == boundary && --needed == 0) {
                cutoff = keys[j - 1];
                break;
            }
        }
        uint write = 0;
        out += ulong(tile_row) * p.budget;
        for (uint j = 0; j < p.blocks; ++j) {
            if (keys[j] >= cutoff) out[write++] = j;
        }
    }
}

#define RX_MLA_ROUTE(Q, QT, TILE) \
    template [[host_name("t1_mla_dyadic_route_" #Q "_h" #TILE)]] \
    [[kernel]] void t1_mla_dyadic_route<QT, TILE>(device const QT*, device const uint*, device const uint*, \
        device uint*, device uint*, constant RxMlaDyadic&, uint2, uint);
RX_MLA_ROUTE(f32, float, 8)
RX_MLA_ROUTE(f32, float, 16)
RX_MLA_ROUTE(f16, half, 8)
RX_MLA_ROUTE(f16, half, 16)
RX_MLA_ROUTE(bf16, bfloat, 8)
RX_MLA_ROUTE(bf16, bfloat, 16)
#undef RX_MLA_ROUTE
