// Eight query heads, one SIMD group per 64 channels. Virtual pages are scheduling units;
// each sixteen-row slab loads two native eight-row tiles shared by both matrix products.
template <ushort EXP>
static inline bool t1_md_mm_finite(uint4 raw) {
    return !any((as_type<ushort4>(raw.xy) & EXP) == EXP) &&
           !any((as_type<ushort4>(raw.zw) & EXP) == EXP);
}

template <typename KVT>
static inline void t1_md_mm_stage(
    threadgroup KVT* kst, uint fm, uint piece, uint4 a, uint4 b
) {
    *reinterpret_cast<threadgroup uint4*>(kst + fm * 72u + piece * 8u) = a;
    *reinterpret_cast<threadgroup uint4*>(kst + fm * 72u + piece * 8u + 32u) = b;
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename QT, typename KVT, ushort EXP>
[[kernel, max_total_threads_per_threadgroup(288)]] void t1_mla_dyadic_mm(
    device const QT* q [[buffer(0)]], device const KVT* kv [[buffer(1)]],
    device const uint* route [[buffer(2)]], device float* partial [[buffer(3)]],
    device const RxMlaDyadic& params [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
    constexpr uint BK = 16u, KT = 2u;
    threadgroup RxMlaDyadic p;
    if (group == 0 && lane == 0) p = params;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint h0 = tg.x * 8u, heads = min(8u, p.heads - h0);
    const uint pages = p.budget + 2u, chunk = (pages + p.splits - 1u) / p.splits;
    const uint end = min(pages, (tg.y + 1u) * chunk);
    const uint tail = MD_SINK + p.blocks * MD_PAGE;
    const ulong row = ulong(tg.z) * p.heads + h0;
    const ulong tile_row = ulong(tg.z) * ((p.heads + p.tile - 1u) / p.tile) + h0 / p.tile;
    const device uint* ids = route + tile_row * p.budget;
    q += p.q_off + row * MD_WIDTH + group * 64u;
    kv += p.kv_off + ulong(tg.z) * p.kv_bs + group * 64u;
    partial += (row * p.splits + tg.y) * 516ul;
    const ulong row_step = ulong(p.splits) * 516ul;

    alignas(16) threadgroup KVT slab[9][8u * 72u];
    alignas(16) threadgroup float scores[9][8u * BK];
    alignas(16) threadgroup float probabilities[8u * BK];
    threadgroup float alpha[8];
    threadgroup uint poisoned[9];
    threadgroup KVT* kst = slab[group];
    threadgroup float* qst = reinterpret_cast<threadgroup float*>(kst);
    simdgroup_float8x8 qt[8];
    uint bad_heads = 0;
    #pragma unroll
    for (uint c = 0; c < 2; ++c) {
        #pragma unroll
        for (uint h = 0; h < 8; ++h) {
            const float x = h < heads ? t1_to_f32(q[h * MD_WIDTH + c * 32u + lane]) : 0.0f;
            const bool finite = t1_md_finite(x);
            bad_heads |= uint(!finite) << h;
            qst[h * 32u + lane] = finite ? x : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_load(qt[c * 4u + j], qst + j * 8u, 32u, ulong2(0, 0), true);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ushort2 frag = t1_fa_frag_coord(ushort(lane));
    const uint fm = frag.x;
    const uint piece = frag.y / 2u;
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 out[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) out[j] = zero;

    float peak = t1_md_empty_peak(), weight = 0.0f, anchor = t1_md_empty_peak();
    for (uint page = tg.y * chunk; page < end; ++page) {
        const bool is_anchor = page == 0 || page == pages - 1u;
        const uint base = page == 0 ? 0u : (page == pages - 1u ? tail : MD_SINK + ids[page - 1u] * MD_PAGE);
        const uint count = page == 0 ? MD_SINK : (page == pages - 1u ? p.rows - tail : MD_PAGE);
        for (uint start = 0; start < count; start += BK) {
            const uint nvalid = min(BK, count - start);
            uint4 raw[KT][2];
            #pragma unroll
            for (uint kt = 0; kt < KT; ++kt) {
                raw[kt][0] = raw[kt][1] = 0;
                const uint key = kt * 8u + fm;
                if (key < nvalid) {
                    device const KVT* at = kv + ulong(base + start + key) * MD_WIDTH + piece * 8u;
                    const uint4 a = *reinterpret_cast<device const uint4*>(at);
                    const uint4 b = *reinterpret_cast<device const uint4*>(at + 32u);
                    if (t1_md_mm_finite<EXP>(a) && t1_md_mm_finite<EXP>(b)) {
                        raw[kt][0] = a;
                        raw[kt][1] = b;
                    } else {
                        bad_heads |= 0xffu;
                    }
                }
            }

            // Finish QK with tile zero resident in kst, so only tile one is
            // still live in registers across softmax. PV consumes rows in order.
            #pragma unroll
            for (uint tile = KT; tile > 0; --tile) {
                const uint kt = tile - 1u;
                if (kt * 8u >= nvalid) continue;
                t1_md_mm_stage(kst, fm, piece, raw[kt][0], raw[kt][1]);
                simdgroup_float8x8 s0 = zero, s1 = zero;
                #pragma unroll
                for (uint j = 0; j < 8; j += 2) {
                    simdgroup_matrix<KVT, 8, 8> k;
                    simdgroup_load(k, kst + j * 8u, 72u);
                    simdgroup_multiply_accumulate(s0, k, qt[j], s0);
                    simdgroup_load(k, kst + (j + 1u) * 8u, 72u);
                    simdgroup_multiply_accumulate(s1, k, qt[j + 1], s1);
                }
                if (kt > 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
                s0.thread_elements()[0] += s1.thread_elements()[0];
                s0.thread_elements()[1] += s1.thread_elements()[1];
                simdgroup_store(s0, scores[group] + kt * 8u, BK, ulong2(0, 0), true);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (group < 8u) {
                const bool valid = group < heads && lane < nvalid;
                float score = t1_md_empty_peak();
                if (valid) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint sg = 0; sg < 9; ++sg) sum += scores[sg][group * BK + lane];
                    score = sum * p.scale;
                    if (!t1_md_finite(score)) {
                        bad_heads |= 1u << group;
                        score = t1_md_empty_peak();
                    }
                }
                const float slab_peak = simd_max(score);
                if (is_anchor) anchor = max(anchor, slab_peak);
                const float next_peak = max(peak, slab_peak);
                const float retain = weight == 0.0f ? 0.0f : t1_md_decay(next_peak - peak);
                const float prob = t1_md_finite(score) ? t1_md_decay(next_peak - score) : 0.0f;
                weight = fma(weight, retain, simd_sum(prob));
                peak = next_peak;
                if (lane < BK) probabilities[group * BK + lane] = prob;
                if (lane == 0) alpha[group] = retain;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (group < 8u) {
                const float retain = alpha[fm];
                const bool rescale = simd_any(retain != 1.0f);
                #pragma unroll
                for (uint kt = 0; kt < KT; ++kt) {
                    if (kt * 8u >= nvalid) continue;
                    simdgroup_float8x8 probs;
                    simdgroup_load(probs, probabilities + kt * 8u, BK);
                    if (kt > 0u) t1_md_mm_stage(kst, fm, piece, raw[kt][0], raw[kt][1]);
                    #pragma unroll
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_matrix<KVT, 8, 8> k;
                        simdgroup_load(k, kst + j * 8u, 72u);
                        // Rescale each head at its first PV use to avoid cross-head
                        // contamination and keep the fold within the register budget.
                        if (kt == 0u && rescale) {
                            out[j].thread_elements()[0] *= retain;
                            out[j].thread_elements()[1] *= retain;
                        }
                        simdgroup_multiply_accumulate(out[j], probs, k, out[j]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            // The next QK barrier orders the last probability reads before the next writes.
        }
    }

    if (group < 8u && fm < heads) {
        device float* dst = partial + fm * row_step + group * 64u + frag.y;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            *reinterpret_cast<device float2*>(dst + j * 8u) =
                float2(out[j].thread_elements()[0], out[j].thread_elements()[1]);
        }
    }
    const uint bad = simd_or(bad_heads);
    if (lane == 0) poisoned[group] = bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (group < heads && lane == 0) {
        uint all_bad = 0;
        #pragma unroll
        for (uint sg = 0; sg < 9; ++sg) all_bad |= poisoned[sg];
        device float* dst = partial + group * row_step;
        dst[512] = peak;
        dst[513] = weight;
        dst[514] = anchor;
        dst[515] = float((all_bad >> group) & 1u);
    }
}

#define RX_MD_MM(TAG, QT, KVT, EXP) \
    template [[host_name("t1_mla_dyadic_mm_" #TAG)]] \
    [[kernel]] void t1_mla_dyadic_mm<QT, KVT, EXP>(device const QT*, device const KVT*, device const uint*, \
        device float*, device const RxMlaDyadic&, uint3, uint, uint);
RX_MD_MM(f16, half, half, 0x7c00)
RX_MD_MM(f32_f16, float, half, 0x7c00)
#ifdef RX_T1_BF16_SIMDGROUP
RX_MD_MM(bf16, bfloat, bfloat, 0x7f80)
RX_MD_MM(f32_bf16, float, bfloat, 0x7f80)
#endif
#undef RX_MD_MM
