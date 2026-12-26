// Tier T1 deterministic dual-bucket MoE route partitioner (`Domain::FastMoe`, `ExecMode::Fast`).
// Partitions active MoE experts in ONE threadgroup (256T, 0 atomics, 0 CPU readback) into:
//   - Heavy (`offset 0`): `m_exp >= m_cross`, chunked into `bm_heavy`-row tiles.
//   - Tail (`offset tail_off_w`): `0 < m_exp < m_cross`, 1 item per cold expert.
//   - Indirect args (`offset ind_off_w`): 4 tail slots + 4 heavy slots (`(0,0,0)` when empty).

constant constexpr uint T1_PART_TG = 256u, T1_PART_SIMD = 32u, T1_PART_NSG = 8u, T1_PART_SRAM_MAX_E = 512u;

struct T1MoePartitionParams {
    uint rows, e, idx_off, bm_heavy, m_cross, max_heavy, max_tail, tail_off_w, ind_off_w, work_off_w;
};

static inline void t1_part_step(uint b, uint lane, thread uint& before, thread uint& same) {
    before = 0u; same = 0u;
    for (ushort j = 0; j < T1_PART_SIMD; ++j) if (simd_shuffle(b, j) == b) { ++same; before += (j < lane) ? 1u : 0u; }
}

static inline uint t1_part_excl_scan(
    uint v, uint lane, uint sg, threadgroup uint* sg_sums, thread uint& total
) {
    const uint p = simd_prefix_exclusive_sum(v);
    if (lane == T1_PART_SIMD - 1u) sg_sums[sg] = p + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint s = (lane < T1_PART_NSG) ? sg_sums[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(s);
        if (lane < T1_PART_NSG) sg_sums[lane] = sp;
        if (lane == T1_PART_NSG - 1u) sg_sums[T1_PART_NSG] = sp + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = sg_sums[T1_PART_NSG];
    return p + sg_sums[sg];
}

static inline void t1_part_write_ind(device uint* ind, uint4 gx, uint n_tail, uint n_heavy) {
    for (uint j = 0u; j < 4u; ++j) {
        const bool t_ok = (n_tail > 0u) && (gx[j] > 0u);
        ind[3u * j + 0u] = t_ok ? gx[j] : 0u;
        ind[3u * j + 1u] = t_ok ? n_tail : 0u;
        ind[3u * j + 2u] = t_ok ? 1u : 0u;
        const bool h_ok = (n_heavy > 0u) && (gx[j] > 0u);
        ind[12u + 3u * j + 0u] = h_ok ? gx[j] : 0u;
        ind[12u + 3u * j + 1u] = h_ok ? n_heavy : 0u;
        ind[12u + 3u * j + 2u] = h_ok ? 1u : 0u;
    }
}

[[kernel]] void t1_moe_route_partition_sram(
    device const uint* idx [[buffer(0)]], device uint* sc [[buffer(1)]],
    constant T1MoePartitionParams& Q [[buffer(2)]], constant uint4& gx [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint R = Q.rows, E = Q.e, NB = E + 1u;
    if (E > T1_PART_SRAM_MAX_E) return;
    threadgroup uint s_cnt[T1_PART_SRAM_MAX_E + 1u];
    threadgroup uint s_hist[T1_PART_NSG][T1_PART_SRAM_MAX_E + 1u];
    threadgroup uint sg_sums[T1_PART_NSG + 1u];

    device uint* h_items = sc + 1u;
    device uint* h_order = h_items + 3u * Q.max_heavy;
    device uint* tail_sc = sc + Q.tail_off_w;
    device uint* t_items = tail_sc + 1u;
    device uint* t_order = t_items + 3u * Q.max_tail;
    const uint span = (R + T1_PART_NSG - 1u) / T1_PART_NSG;
    const uint lo = min(sg * span, R), hi = min(lo + span, R);

    for (uint b = lane; b < NB; b += T1_PART_SIMD) s_hist[sg][b] = 0u;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r0 = lo; r0 < hi; r0 += T1_PART_SIMD) {
        const uint r = r0 + lane, b = (r < hi) ? min(idx[Q.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        t1_part_step(b, lane, before, same);
        if (r < hi && before + 1u == same) s_hist[sg][b] += same;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < NB; b += T1_PART_TG) {
        uint c = 0u;
        for (uint s = 0u; s < T1_PART_NSG; ++s) { const uint v = s_hist[s][b]; s_hist[s][b] = c; c += v; }
        s_cnt[b] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_off_b = 0u, t_it_b = 0u, h_off_b = 0u, h_it_b = 0u;
    for (uint base = 0u; base < NB; base += T1_PART_TG) {
        const uint b = base + tid, c = (b < NB) ? s_cnt[b] : 0u;
        const bool is_h = (c >= Q.m_cross), is_t = (c > 0u) && !is_h;
        uint ct_o = 0u, ct_i = 0u, ch_o = 0u, ch_i = 0u;
        const uint t_off = t_off_b + t1_part_excl_scan(is_t ? c : 0u, lane, sg, sg_sums, ct_o);
        const uint t_it = t_it_b + t1_part_excl_scan(is_t ? 1u : 0u, lane, sg, sg_sums, ct_i);
        const uint h_tiles = is_h ? ((c - 1u) / Q.bm_heavy + 1u) : 0u;
        const uint h_off = h_off_b + t1_part_excl_scan(is_h ? c : 0u, lane, sg, sg_sums, ch_o);
        const uint h_it = h_it_b + t1_part_excl_scan(h_tiles, lane, sg, sg_sums, ch_i);
        if (b < NB) {
            if (is_t) {
                s_cnt[b] = t_off;
                t_items[3u * t_it] = b; t_items[3u * t_it + 1u] = t_off; t_items[3u * t_it + 2u] = c;
            } else if (is_h) {
                s_cnt[b] = h_off | 0x80000000u;
                for (uint t = 0u; t < h_tiles; ++t) {
                    const uint s = t * Q.bm_heavy, it = h_it + t;
                    h_items[3u * it] = b; h_items[3u * it + 1u] = h_off + s;
                    h_items[3u * it + 2u] = min(Q.bm_heavy, c - s);
                }
            } else { s_cnt[b] = 0u; }
        }
        t_off_b += ct_o; t_it_b += ct_i; h_off_b += ch_o; h_it_b += ch_i;
    }
    if (tid == 0u) {
        sc[0] = h_it_b; tail_sc[0] = t_it_b;
        t1_part_write_ind(sc + Q.ind_off_w, gx, t_it_b, h_it_b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r0 = lo; r0 < hi; r0 += T1_PART_SIMD) {
        const uint r = r0 + lane, b = (r < hi) ? min(idx[Q.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        t1_part_step(b, lane, before, same);
        if (r < hi) {
            const uint tg_off = s_cnt[b], pos = (tg_off & 0x7fffffffu) + s_hist[sg][b] + before;
            if ((tg_off & 0x80000000u) != 0u) h_order[pos] = r; else t_order[pos] = r;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r < hi && before + 1u == same) s_hist[sg][b] += same;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[kernel]] void t1_moe_route_partition(
    device const uint* idx [[buffer(0)]], device uint* sc [[buffer(1)]],
    constant T1MoePartitionParams& Q [[buffer(2)]], constant uint4& gx [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint R = Q.rows, E = Q.e, NB = E + 1u;
    device uint* h_items = sc + 1u;
    device uint* h_order = h_items + 3u * Q.max_heavy;
    device uint* tail_sc = sc + Q.tail_off_w;
    device uint* t_items = tail_sc + 1u;
    device uint* t_order = t_items + 3u * Q.max_tail;
    device uint* cnt = sc + Q.work_off_w;
    device uint* hist = cnt + NB + sg * NB;
    const uint span = (R + T1_PART_NSG - 1u) / T1_PART_NSG;
    const uint lo = min(sg * span, R), hi = min(lo + span, R);

    for (uint b = lane; b < NB; b += T1_PART_SIMD) hist[b] = 0u;
    simdgroup_barrier(mem_flags::mem_device);
    for (uint r0 = lo; r0 < hi; r0 += T1_PART_SIMD) {
        const uint r = r0 + lane, b = (r < hi) ? min(idx[Q.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        t1_part_step(b, lane, before, same);
        if (r < hi && before + 1u == same) hist[b] += same;
        simdgroup_barrier(mem_flags::mem_device);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint b = tid; b < NB; b += T1_PART_TG) {
        uint c = 0u;
        for (uint s = 0u; s < T1_PART_NSG; ++s) { const uint v = cnt[NB + s * NB + b]; cnt[NB + s * NB + b] = c; c += v; }
        cnt[b] = c;
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        uint t_off = 0u, t_n = 0u, h_off = 0u, h_n = 0u;
        for (uint b = 0u; b < NB; ++b) {
            const uint c = cnt[b];
            if (c == 0u) { cnt[b] = 0u; }
            else if (c < Q.m_cross) {
                t_items[3u * t_n] = b; t_items[3u * t_n + 1u] = t_off; t_items[3u * t_n + 2u] = c;
                cnt[b] = t_off; t_off += c; ++t_n;
            } else {
                for (uint s = 0u; s < c; s += Q.bm_heavy) {
                    h_items[3u * h_n] = b; h_items[3u * h_n + 1u] = h_off + s;
                    h_items[3u * h_n + 2u] = min(Q.bm_heavy, c - s); ++h_n;
                }
                cnt[b] = h_off | 0x80000000u; h_off += c;
            }
        }
        sc[0] = h_n; tail_sc[0] = t_n;
        t1_part_write_ind(sc + Q.ind_off_w, gx, t_n, h_n);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint r0 = lo; r0 < hi; r0 += T1_PART_SIMD) {
        const uint r = r0 + lane, b = (r < hi) ? min(idx[Q.idx_off + r], E) : 0xffffffffu;
        uint before, same;
        t1_part_step(b, lane, before, same);
        if (r < hi) {
            const uint tg_off = cnt[b], pos = (tg_off & 0x7fffffffu) + hist[b] + before;
            if ((tg_off & 0x80000000u) != 0u) h_order[pos] = r; else t_order[pos] = r;
        }
        simdgroup_barrier(mem_flags::mem_device);
        if (r < hi && before + 1u == same) hist[b] += same;
        simdgroup_barrier(mem_flags::mem_device);
    }
}
