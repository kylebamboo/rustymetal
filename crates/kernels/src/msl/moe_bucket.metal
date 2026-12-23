// Deterministic expert-bucketing kernels (`moe_bucket` and `moe_bucket_sram`).
// Depends on `RxGatherParams` (moe.metal) and `rx_tg_excl_scan_u32` (sort.metal).
//
// Scratch layout (u32): [0] item count; items (expert, start, len) x max_items; order [R]
// (row ids grouped by expert, ascending within each); counts [E + 1] (bucket E: indices >= E);
// then RX_TG / 32 per-simdgroup histograms [E + 1] (working space); then 4 x
// MTLDispatchThreadgroupsIndirectArguments (`ind`, 12 u32s). One threadgroup of RX_TG threads;
// deterministic, no atomics. Simdgroup s owns the s-th contiguous range of rows and walks it 32
// rows at a time: a lane's rank among the step's lanes with the same bucket comes from 32 shuffles,
// and only the last such lane adds to the bucket's count, so every count and position is a plain
// sum. Then a prefix over the simdgroups per bucket, bucket starts and items are written, and each
// simdgroup places its rows in order.

static inline void rx_bucket_step(uint b, uint lane, thread uint& before, thread uint& same) {
    before = 0;
    same = 0;
    for (ushort j = 0; j < RX_SIMD; ++j) {
        if (simd_shuffle(b, j) == b) {
            ++same;
            before += j < lane ? 1u : 0u;
        }
    }
}

[[kernel]] void moe_bucket(device const uint* idx [[buffer(0)]],
                           device uint*       sc  [[buffer(1)]],
                           constant RxGatherParams& P [[buffer(2)]],
                           constant uint&     BM  [[buffer(3)]],
                           constant uint4&    gx  [[buffer(4)]],
                           uint tid  [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]]) {
    const uint R = P.t * P.kk, E = P.e, NB = E + 1u, NSG = RX_TG / RX_SIMD;
    device uint* items = sc + 1;
    device uint* order = items + 3u * P.max_items;
    device uint* cnt = order + R;
    device uint* hist = cnt + NB + sg * NB; // this simdgroup's counts, then its running starts
    device uint* ind = cnt + NB * (1u + NSG); // 4 x MTLDispatchThreadgroupsIndirectArguments
    const uint span = (R + NSG - 1u) / NSG, lo = min(sg * span, R), hi = min(lo + span, R);
    for (uint b = lane; b < NB; b += RX_SIMD) hist[b] = 0;
    simdgroup_barrier(mem_flags::mem_device);
    for (uint r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const uint r = r0 + lane;
        const uint b = r < hi ? min(idx[P.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi && before + 1u == same) hist[b] += same;
        simdgroup_barrier(mem_flags::mem_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint b = tid; b < NB; b += RX_TG) { // exclusive prefix over the simdgroups
        uint c = 0;
        for (uint s = 0; s < NSG; ++s) {
            const uint v = cnt[NB + s * NB + b];
            cnt[NB + s * NB + b] = c;
            c += v;
        }
        cnt[b] = c;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        uint off = 0, n = 0;
        for (uint b = 0; b <= E; ++b) {
            const uint c = cnt[b];
            for (uint s = 0; s < c; s += BM) {
                items[3u * n] = b;
                items[3u * n + 1u] = off + s;
                items[3u * n + 2u] = min(BM, c - s);
                ++n;
            }
            cnt[b] = off;
            off += c;
        }
        sc[0] = n;
        for (uint j = 0; j < 4u; ++j) {
            ind[3u * j + 0u] = gx[j];
            ind[3u * j + 1u] = n;
            ind[3u * j + 2u] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const uint r = r0 + lane;
        const uint b = r < hi ? min(idx[P.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi) order[cnt[b] + hist[b] + before] = r;
        simdgroup_barrier(mem_flags::mem_device);
        if (r < hi && before + 1u == same) hist[b] += same;
        simdgroup_barrier(mem_flags::mem_device);
    }
}

// Threadgroup-SRAM fast path of `moe_bucket` for `E <= RX_MOE_BUCKET_SRAM_MAX_E` (512):
// keeps `cnt[E+1]` and per-SG `hist[NSG][E+1]` in SRAM (~18.5 KiB for the single TG) and uses
// parallel `rx_tg_excl_scan_u32` over buckets instead of device-memory barriers + serial `tid==0`.
// Writes bit-for-bit identical `sc[0]`, `items`, `order`, `cnt` (read by `gather_matmul_dw`), and `ind`.
constant constexpr uint RX_MOE_BUCKET_SRAM_MAX_E = 512u;

[[kernel]] void moe_bucket_sram(device const uint* idx [[buffer(0)]],
                                device uint*       sc  [[buffer(1)]],
                                constant RxGatherParams& P [[buffer(2)]],
                                constant uint&     BM  [[buffer(3)]],
                                constant uint4&    gx  [[buffer(4)]],
                                uint tid  [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]]) {
    const uint R = P.t * P.kk, E = P.e, NB = E + 1u, NSG = RX_TG / RX_SIMD;
    if (E > RX_MOE_BUCKET_SRAM_MAX_E) return;
    threadgroup uint s_cnt[RX_MOE_BUCKET_SRAM_MAX_E + 1u];
    threadgroup uint s_hist[RX_TG / RX_SIMD][RX_MOE_BUCKET_SRAM_MAX_E + 1u];
    threadgroup uint sg_sums[RX_TG / RX_SIMD];
    device uint* items = sc + 1;
    device uint* order = items + 3u * P.max_items;
    device uint* cnt = order + R;
    device uint* ind = cnt + NB * (1u + NSG); // 4 x MTLDispatchThreadgroupsIndirectArguments
    const uint span = (R + NSG - 1u) / NSG, lo = min(sg * span, R), hi = min(lo + span, R);
    for (uint b = lane; b < NB; b += RX_SIMD) s_hist[sg][b] = 0u;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const uint r = r0 + lane;
        const uint b = r < hi ? min(idx[P.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi && before + 1u == same) s_hist[sg][b] += same;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < NB; b += RX_TG) { // exclusive prefix over the simdgroups
        uint c = 0u;
        for (uint s = 0u; s < NSG; ++s) {
            const uint v = s_hist[s][b];
            s_hist[s][b] = c;
            c += v;
        }
        s_cnt[b] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off_base = 0u, item_base = 0u;
    for (uint base = 0u; base < NB; base += RX_TG) {
        const uint b = base + tid;
        const uint c = b < NB ? s_cnt[b] : 0u;
        const uint tiles = (c == 0u) ? 0u : ((c - 1u) / BM + 1u);
        uint chunk_off = 0u, chunk_items = 0u;
        const uint off_b = off_base + rx_tg_excl_scan_u32(c, lane, sg, sg_sums, chunk_off);
        const uint item_b = item_base + rx_tg_excl_scan_u32(tiles, lane, sg, sg_sums, chunk_items);
        if (b < NB) {
            s_cnt[b] = off_b;
            cnt[b] = off_b;
            for (uint t = 0u; t < tiles; ++t) {
                const uint s = t * BM;
                const uint it = item_b + t;
                items[3u * it + 0u] = b;
                items[3u * it + 1u] = off_b + s;
                items[3u * it + 2u] = min(BM, c - s);
            }
        }
        off_base += chunk_off;
        item_base += chunk_items;
    }
    if (tid == 0u) {
        sc[0] = item_base;
        for (uint j = 0u; j < 4u; ++j) {
            ind[3u * j + 0u] = gx[j];
            ind[3u * j + 1u] = item_base;
            ind[3u * j + 2u] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r0 = lo; r0 < hi; r0 += RX_SIMD) {
        const uint r = r0 + lane;
        const uint b = r < hi ? min(idx[P.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        rx_bucket_step(b, lane, before, same);
        if (r < hi) order[s_cnt[b] + s_hist[sg][b] + before] = r;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r < hi && before + 1u == same) s_hist[sg][b] += same;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
