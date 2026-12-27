// Unquantised absorbed MLA. Only the 512 content channels enter the value accumulator.
constant uint MD_WIDTH = 576u, MD_VALUE = 512u, MD_MOMENT = 1154u;
constant float MD_TAU = 6.283185307179586f;
constant uint MD_AMP = 80u, MD_INTERLEAVED = 81u;
constant uint MD_POS = 1152u, MD_MASS = 1153u, MD_PAGE = 64u, MD_SINK = 16u;

static inline uint t1_md_lower(device const uint* ids, uint count, uint key) {
    uint lo = 0, hi = count;
    while (lo < hi) {
        const uint mid = lo + (hi - lo) / 2;
        if (ids[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline float2 t1_md_cycles(device const uint* coeff, uint j) {
    return as_type<float2>(uint2(coeff[16 + 2 * j], coeff[17 + 2 * j]));
}

static inline float t1_md_phase(float pos, float2 cycles) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    // Preserve the rounding residual of the high-part product.
    const float rounded = pos * cycles.x;
    const float correction = fma(pos, cycles.y, fma(pos, cycles.x, -rounded));
    return fract(fract(rounded) + correction) * MD_TAU;
}

static inline float t1_md_damp(float count, float harmonic, float2 cycles) {
    const float step = 0.5f * harmonic;
    const float span = count * step;
    const float angle = (span * (cycles.x + cycles.y)) * MD_TAU;
    return count <= 1.0f || abs(angle) < 5e-8f ? 1.0f :
        precise::sin(t1_md_phase(span, cycles)) / (count * precise::sin(t1_md_phase(step, cycles)));
}

static inline bool t1_md_finite(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) < 0x7f800000u;
}

static inline bool t1_md_finite4(float4 x) {
    return all((as_type<uint4>(x) & 0x7fffffffu) < 0x7f800000u);
}

static inline float t1_md_decay(float gap) {
    return gap > 88.0f ? 0.0f : fast::exp(-gap);
}

static inline float t1_md_empty_peak() {
    return as_type<float>(0xff800000u);
}

static inline uint2 t1_md_pair(uint j, bool interleaved) {
    return interleaved ? uint2(512u + 2u * j, 513u + 2u * j) : uint2(512u + j, 544u + j);
}

// Each record holds the leaf's moments and sketch, then one internal node.
constant uint MD_LEAF = 2u * MD_WIDTH, MD_PARENT = MD_LEAF + 16u;
constant uint MD_RECORD = MD_PARENT + MD_LEAF;

struct RxMlaSeal {
    ulong kv_bs;
    uint first, capacity, old_capacity;
};

// An internal node spanning [start, start + pages) lives after the leaf
// at start + pages/2 - 1. Every aligned span has a distinct midpoint.
static inline uint t1_md_node_offset(uint start, uint pages) {
    return pages == 1u ? start * MD_RECORD : (start + pages / 2u - 1u) * MD_RECORD + MD_PARENT;
}

template <typename F>
static inline void t1_md_welford(F x, float weight, thread F& mean, thread F& m2) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const F delta = x - mean;
    mean = fma(F(weight), delta, mean);
    m2 = fma(delta, x - mean, m2);
}

template <typename K>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_page_moments(
    device const K* kv [[buffer(0)]], device const uint* coeff [[buffer(1)]],
    device float* tree [[buffer(2)]], device const RxMlaSeal& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const uint page = p.first + tg.x, start = MD_SINK + page * MD_PAGE;
    kv += ulong(tg.y) * p.kv_bs + ulong(start) * MD_WIDTH;
    device float* leaf = tree + (ulong(tg.y) * p.capacity + page) * MD_RECORD;
    threadgroup float transform[1024];

    for (uint d = tid; d < MD_VALUE; d += 128) {
        float mean = 0.0f, m2 = 0.0f;
        for (uint r = 0; r < MD_PAGE; ++r) {
            t1_md_welford(t1_to_f32(kv[r * MD_WIDTH + d]), precise::divide(1.0f, float(r + 1)), mean, m2);
        }
        leaf[d] = mean;
        leaf[MD_WIDTH + d] = m2;
        const uint sign = (coeff[d >> 5] >> (d & 31u)) & 1u;
        transform[d] = as_type<float>(as_type<uint>(mean) ^ (sign << 31u));
    }

    if (tid < 32) {
        const uint2 ab = t1_md_pair(tid, coeff[MD_INTERLEAVED] != 0);
        const float2 cycles = t1_md_cycles(coeff, tid);
        const float amp = as_type<float>(coeff[MD_AMP]);
        float2 mean = float2(0.0f), m2 = float2(0.0f);
        for (uint r = 0; r < MD_PAGE; ++r) {
            const uint row = r * MD_WIDTH;
            const float2 raw = float2(t1_to_f32(kv[row + ab.x]), t1_to_f32(kv[row + ab.y]));
            const float phi = t1_md_phase(float(start + r), cycles);
            const float s = precise::sin(phi), c = precise::cos(phi);
            const float2 x = precise::divide(fma(float2(raw.y, -raw.x), float2(s), raw * c), float2(amp));
            t1_md_welford(x, precise::divide(1.0f, float(r + 1)), mean, m2);
        }
        leaf[ab.x] = mean.x;
        leaf[ab.y] = mean.y;
        leaf[MD_WIDTH + ab.x] = m2.x;
        leaf[MD_WIDTH + ab.y] = m2.y;
    }
    t1_md_walsh(transform, tid);
    if (tid < 16) reinterpret_cast<device uint*>(leaf)[MD_LEAF + tid] = t1_md_sign_word(transform, tid);
}

#define RX_MLA_SEAL(T, K) \
    template [[host_name("t1_mla_page_moments_" #T)]] \
    [[kernel]] void t1_mla_page_moments<K>(device const K*, device const uint*, device float*, \
        device const RxMlaSeal&, uint2, uint);
RX_MLA_SEAL(f32, float)
RX_MLA_SEAL(f16, half)
RX_MLA_SEAL(bf16, bfloat)
#undef RX_MLA_SEAL

[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_tree_copy(
    device const uint* old [[buffer(0)]], device uint* tree [[buffer(1)]], device const RxMlaSeal& params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Stage the common parameters once per threadgroup to avoid uniform spills.
    threadgroup RxMlaSeal p;
    if ((gid.x & 127u) == 0) p = params;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = p.first * MD_RECORD;
    if (gid.x < n) {
        tree[ulong(gid.y) * p.capacity * MD_RECORD + gid.x] = old[ulong(gid.y) * p.old_capacity * MD_RECORD + gid.x];
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_tree_merge(
    device float* tree [[buffer(0)]], device const uint4& params [[buffer(1)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

    threadgroup uint4 p;
    if (tid == 0) p = params;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pages = p.z, half_pages = pages / 2u, start = (p.x + tg.y) * pages;
    const uint d = tg.x * 32u + tid;
    tree += ulong(tg.z) * p.y * MD_RECORD;
    device const float* left = tree + t1_md_node_offset(start, half_pages);
    device const float* right = tree + t1_md_node_offset(start + half_pages, half_pages);
    device float* out = tree + t1_md_node_offset(start, pages);
    const float l = left[d], r = right[d], delta = l - r;
    out[d] = 0.5f * (l + r);
    out[MD_WIDTH + d] = fma(float(half_pages * (MD_PAGE / 2u)), delta * delta, left[MD_WIDTH + d] + right[MD_WIDTH + d]);
}

static inline void t1_md_rotary_factors(
    device float4* factors, device const uint* coeff, float pos, float mass, uint lane
) {
#pragma METAL fp math_mode(safe)
    const float2 cycles = t1_md_cycles(coeff, lane);
    const float phi = t1_md_phase(simd_broadcast(pos, 0), cycles);
    const float d = t1_md_damp(mass, 1.0f, cycles);
    const float ec = clamp(0.5f * (1.0f + t1_md_damp(mass, 2.0f, cycles)), 0.0f, 1.0f);
    factors[lane] = float4(precise::cos(phi), precise::sin(phi), d, ec);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_moments(
    device const float* tree [[buffer(0)]], device const uint* route [[buffer(1)]],
    device uint* residual [[buffer(2)]], device const RxMlaDyadic& p [[buffer(3)]],
    device const uint* coeff [[buffer(4)]], device float4* factors [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const uint tiles = (p.heads + p.tile - 1u) / p.tile;
    const uint node = tg.y % p.nodes, b = tg.z, tile = tg.y / p.nodes;
    uint remaining = p.blocks;
    for (uint i = 0; i < node; ++i) remaining ^= 1u << (31u - clz(remaining));
    const uint start = p.blocks - remaining, pages = 1u << (31u - clz(remaining));
    tree += ulong(b) * p.tree_capacity * MD_RECORD;
    device const float* whole = tree + t1_md_node_offset(start, pages);
    device const uint* ids = route + (ulong(b) * tiles + tile) * p.budget;
    const ulong record = (ulong(b) * tiles + tile) * p.nodes + node;
    device uint* out = residual + record * MD_MOMENT;
    const uint first = t1_md_lower(ids, p.budget, start), last = t1_md_lower(ids, p.budget, start + pages);
    const uint selected = last - first, kept = pages - selected;
    const uint d = tg.x * 32u + lane;
    if (d == 0 && group == 0) out[MD_MASS] = kept * MD_PAGE;
    if (kept == 0) return;
    const uint mass = kept * MD_PAGE;
    if (selected == 0) {
        if (group == 0) {
            out[d] = as_type<uint>(whole[d]);
            out[MD_WIDTH + d] = as_type<uint>(whole[MD_WIDTH + d]);
            if (tg.x == 0) {
                const float pos = float(MD_SINK + start * MD_PAGE) + float(mass - 1u) * 0.5f;
                if (lane == 0) out[MD_POS] = as_type<uint>(pos);
                t1_md_rotary_factors(factors + record * 32ul, coeff, pos, float(mass), lane);
            }
        }
        return;
    }

    // When most pages in a small node were selected, form the retained moments
    // directly so large selected values cannot cancel the retained variance.
    const bool forward = kept <= selected && kept <= 16u;
    threadgroup uint unselected[16];
    if (forward) {
        if (group == 0 && lane == 0) {
            uint page = start, i = 0;
            for (uint j = first; j < last; ++j) {
                const uint next = ids[j];
                while (page < next) unselected[i++] = page++;
                page = next + 1u;
            }
            while (page < start + pages) unselected[i++] = page++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sums[4][32];
    threadgroup uint positions[4];
    const uint n = forward ? kept : selected;
    float sum = 0.0f;
    uint position = 0;
    for (uint j = group; j < n; j += 4u) {
        const uint id = forward ? unselected[j] : ids[first + j];
        sum += tree[id * MD_RECORD + d];
        if (d == 0) position += id - start;
    }
    sums[group][lane] = sum;
    if (d == 0) positions[group] = position;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean_sum = (sums[0][lane] + sums[1][lane]) + (sums[2][lane] + sums[3][lane]);
    const float mean = forward ? precise::divide(mean_sum, float(n)) : mean_sum / float(n);
    if (tg.x == 0 && group == 0) {
        float pos = 0.0f;
        if (lane == 0) {
            const uint index_sum = (positions[0] + positions[1]) + (positions[2] + positions[3]);
            const uint kept_sum = forward ? index_sum : (pages * (pages - 1u)) / 2u - index_sum;
            const uint q_pages = kept_sum / kept;
            const uint r_pages = kept_sum - q_pages * kept;
            pos = fma(precise::divide(float(r_pages), float(kept)), float(MD_PAGE),
                float(MD_SINK + (start + q_pages) * MD_PAGE) + 31.5f);
            out[MD_POS] = as_type<uint>(pos);
        }
        t1_md_rotary_factors(factors + record * 32ul, coeff, pos, float(mass), lane);
    }

    float m2 = 0.0f;
    for (uint j = group; j < n; j += 4u) {
        const uint id = forward ? unselected[j] : ids[first + j];
        device const float* page = tree + id * MD_RECORD;
        const float delta = page[d] - mean;
        m2 += fma(float(MD_PAGE), delta * delta, page[MD_WIDTH + d]);
    }
    threadgroup float variances[4][32];
    variances[group][lane] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        m2 = (variances[0][lane] + variances[1][lane]) + (variances[2][lane] + variances[3][lane]);
        float kept_mean = mean;
        if (!forward) {
            const float ratio = float(selected) / float(kept);
            const float delta = whole[d] - mean;
            kept_mean = fma(ratio, delta, whole[d]);
            m2 = fma(-float(pages * MD_PAGE) * ratio, delta * delta, whole[MD_WIDTH + d] - m2);
        }
        out[d] = as_type<uint>(kept_mean);
        out[MD_WIDTH + d] = t1_md_finite(m2) ? as_type<uint>(max(0.0f, m2)) : 0x7fc00000u;
    }
}

struct RxMlaSparseAcc {
    float peak = t1_md_empty_peak();
    float weight = 0.0f;

    inline float2 factors(float score, float mass) {
        const float m = max(peak, score);
        const float old = weight == 0.0f ? 0.0f : t1_md_decay(m - peak);
        const float add = mass * t1_md_decay(m - score);
        weight = fma(weight, old, add);
        peak = m;
        return float2(old, add);
    }
};

template <typename K>
static inline float4 t1_md_load4(device const K* row, uint j, bool aligned) {
    if (aligned) return float4(reinterpret_cast<device const vec<K, 4>*>(row)[j]);
    const uint d = 4u * j;
    return float4(t1_to_f32(row[d]), t1_to_f32(row[d + 1]), t1_to_f32(row[d + 2]), t1_to_f32(row[d + 3])); // lint: allow-scalar-cast (unaligned view)
}

struct RxMlaExactStripe {
    RxMlaSparseAcc acc;
    float anchor = t1_md_empty_peak();
    float4 value[4] = {};
    bool input_bad;
};

template <typename K>
static inline void t1_md_exact_rows(
    device const K* kv, device const uint* ids, threadgroup const float4* query,
    threadgroup const RxMlaDyadic& p, uint lane, uint start, uint step, uint split,
    bool aligned, thread RxMlaExactStripe& exact
) {
#pragma METAL fp math_mode(safe)
    const uint tail = MD_SINK + p.blocks * MD_PAGE;
    const uint anchors = split == 0 ? MD_SINK + p.rows - tail : 0u;
    const uint chunk = (p.budget * MD_PAGE + p.splits - 1) / p.splits;
    const uint first = split * chunk, end = min(first + chunk, p.budget * MD_PAGE);
    for (uint i = start; i < anchors + end - first; i += step) {
        const uint selected = first + i - anchors;
        const uint r = i < MD_SINK && i < anchors ? i :
            (i < anchors ? tail + i - MD_SINK : MD_SINK + ids[selected / MD_PAGE] * MD_PAGE + selected % MD_PAGE);
        device const K* key = kv + ulong(r) * MD_WIDTH;
        float dot_q = 0.0f;
        float4 k[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint c = lane + j * 32u;
            k[j] = t1_md_load4(key, c, aligned);
            exact.input_bad |= !t1_md_finite4(k[j]);
            dot_q += dot(k[j], query[c]);
        }
        if (lane < 16) {
            const float4 rope = t1_md_load4(key, 128u + lane, aligned);
            exact.input_bad |= !t1_md_finite4(rope);
            dot_q += dot(rope, query[128u + lane]);
        }
        const float score = p.scale * simd_sum(dot_q);
        if (!t1_md_finite(score)) {
            exact.input_bad = true;
            continue;
        }
        if (i < anchors) exact.anchor = max(exact.anchor, score);
        const float2 f = exact.acc.factors(score, 1.0f);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) exact.value[j] = fma(k[j], f.y, exact.value[j] * f.x);
    }
}

template <typename Q, typename K>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_attn(
    device const Q* q [[buffer(0)]], device const K* kv [[buffer(1)]],
    device const uint* route [[buffer(2)]], device float* partial [[buffer(3)]],
    device const RxMlaDyadic& params [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
    threadgroup RxMlaDyadic p;
    threadgroup float4 query[144], values[4][128], stats[4];
    threadgroup bool stripe_bad[4];
    const uint stripe = group * 32u + lane;
    if (stripe == 0) p = params;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong row = ulong(tg.z) * p.heads + tg.x;
    q += p.q_off + row * MD_WIDTH;
    RxMlaExactStripe exact;
    exact.input_bad = false;
    for (uint j = stripe; j < 144; j += 128) {
        const float4 v = t1_md_load4(q, j, (p.q_off & 3ul) == 0);
        query[j] = v;
        exact.input_bad |= !t1_md_finite4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong kv_start = p.kv_off + ulong(tg.z) * p.kv_bs;
    kv += kv_start;
    const bool aligned = (kv_start & 3ul) == 0;
    const ulong tile_row = ulong(tg.z) * ((p.heads + p.tile - 1) / p.tile) + tg.x / p.tile;
    const device uint* ids = route + tile_row * p.budget;
    t1_md_exact_rows(kv, ids, query, p, lane, group, 4, tg.y, aligned, exact);
    for (uint j = 0; j < 4; ++j) values[group][lane + j * 32u] = exact.value[j];
    const bool group_bad = simd_any(exact.input_bad);
    if (lane == 0) stats[group] = float4(exact.acc.peak, exact.acc.weight, exact.anchor, float(group_bad));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* part = partial + (row * p.splits + tg.y) * 516ul;
    const float peak = max(max(stats[0].x, stats[1].x), max(stats[2].x, stats[3].x));
    const bool input_bad = stats[0].w || stats[1].w || stats[2].w || stats[3].w;
    float4 v = 0.0f;
    float weight = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        if (stats[i].y == 0.0f) continue;
        const float f = t1_md_decay(peak - stats[i].x);
        if (f > 0.0f) v = fma(values[i][stripe], f, v);
        weight = fma(stats[i].y, f, weight);
    }

    const bool overflow = simd_any(!t1_md_finite4(v));
    if (lane == 0) stripe_bad[group] = overflow;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!input_bad && (stripe_bad[0] || stripe_bad[1] || stripe_bad[2] || stripe_bad[3])) {
        // Regrouped finite rows can overflow before opposite signs cancel.
        // Replay the split in the original sinks, tail, selected-page order.
        if (group == 0) {
            RxMlaExactStripe replay;
            replay.input_bad = false;
            t1_md_exact_rows(kv, ids, query, p, lane, 0, 1, tg.y, aligned, replay);
            for (uint j = 0; j < 4; ++j) reinterpret_cast<device float4*>(part)[lane + j * 32u] = replay.value[j];
            if (lane == 0) {
                part[512] = replay.acc.peak;
                part[513] = replay.acc.weight;
                part[514] = replay.anchor;
                part[515] = 0.0f;
            }
        }
        return;
    }
    reinterpret_cast<device float4*>(part)[stripe] = v;
    if (stripe == 0) {
        part[512] = peak;
        part[513] = weight;
        part[514] = max(max(stats[0].z, stats[1].z), max(stats[2].z, stats[3].z));
        part[515] = float(input_bad);
    }
}

template <typename Q>
static inline float t1_md_summary_score(
    device const Q* q, device const uint* node, device const uint* coeff, float4 rotary, float mass, float scale, uint lane
) {
#pragma METAL fp math_mode(safe)
    float dot_q = 0.0f, variance = 0.0f;
    for (uint j = lane; j < MD_VALUE; j += 32) {
        const float x = t1_to_f32(q[j]);
        dot_q = fma(x, as_type<float>(node[j]), dot_q);
        variance = fma(x * x, as_type<float>(node[MD_WIDTH + j]) / mass, variance);
    }
    const uint2 ab = t1_md_pair(lane, coeff[MD_INTERLEAVED] != 0);
    const float c = rotary.x, s = rotary.y, d = rotary.z, ec = rotary.w;
    const float x = t1_to_f32(q[ab.x]), y = t1_to_f32(q[ab.y]), amp = as_type<float>(coeff[MD_AMP]);
    const float qa = amp * fma(y, s, x * c), qb = amp * fma(-x, s, y * c);
    const float a = as_type<float>(node[ab.x]), b = as_type<float>(node[ab.y]);
    const float es = 1.0f - ec;
    const float z = fma(qb, b, qa * a), ortho = fma(qb, a, -qa * b);
    dot_q = fma(d, z, dot_q);
    variance = fma(as_type<float>(node[MD_WIDTH + ab.x]) / mass, fma(qa * qa, ec, qb * qb * es), variance);
    variance = fma(as_type<float>(node[MD_WIDTH + ab.y]) / mass, fma(qb * qb, ec, qa * qa * es), variance);
    variance = fma(z * z, max(0.0f, ec - d * d), variance);
    variance = fma(ortho * ortho, es, variance);
    const float scaled_variance = (0.5f * (scale * scale)) * simd_sum(variance);
    const float dot = simd_sum(dot_q);
    return t1_md_finite(scaled_variance) ? fma(scale, dot, clamp(scaled_variance, 0.0f, 8.0f))
                                         : as_type<float>(0x7fc00000u);
}

template <typename Q>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_merge(
    device const Q* q [[buffer(0)]], device const uint* coeff [[buffer(1)]],
    device const uint* residual [[buffer(2)]], device const float* partial [[buffer(3)]],
    device vec<Q, 4>* y [[buffer(4)]], device const RxMlaDyadic& params [[buffer(5)]],
    device const float4* rotary [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
    threadgroup RxMlaDyadic p;
    threadgroup float4 exact;
    threadgroup float split_scale[192]; // Host caps the matrix schedule at 192 groups.
    threadgroup float2 summaries[16];
    threadgroup float denominator;
    threadgroup bool flags[4];
    const uint tid = group * 32u + lane;
    if (tid == 0) p = params;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong row = ulong(tg.y) * p.heads + tg.x;
    const uint tiles = (p.heads + p.tile - 1) / p.tile;
    const ulong record = (ulong(tg.y) * tiles + tg.x / p.tile) * p.nodes;
    q += p.q_off + row * MD_WIDTH;
    y += row * 128ul;
    partial += row * p.splits * 516ul;
    residual += record * MD_MOMENT;
    rotary += record * 32ul;

    if (group == 0) {
        float peak = t1_md_empty_peak(), anchor = t1_md_empty_peak();
        bool bad = false;
        for (uint i = lane; i < p.splits; i += 32u) {
            device const float* part = partial + i * 516u;
            if (part[513] != 0.0f) peak = max(peak, part[512]);
            anchor = max(anchor, part[514]);
            bad |= part[515] != 0.0f;
        }
        peak = simd_max(peak);
        anchor = simd_max(anchor);
        bad = simd_any(bad);
        float denom = 0.0f;
        for (uint i = lane; i < p.splits; i += 32u) {
            device const float* part = partial + i * 516u;
            const float f = part[513] == 0.0f ? 0.0f : t1_md_decay(peak - part[512]);
            split_scale[i] = f;
            denom = fma(f, part[513], denom);
        }
        denom = simd_sum(denom);
        if (lane == 0) exact = float4(peak, denom, anchor, float(bad));
    }
    for (uint i = group; i < p.nodes; i += 4u) {
        device const uint* node = residual + i * MD_MOMENT;
        const float mass = float(node[MD_MASS]);
        const float score = mass == 0.0f ? 0.0f : t1_md_summary_score(q, node, coeff, rotary[i * 32u + lane], mass, p.scale, lane);
        if (lane == 0) summaries[i] = float2(score, mass);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        RxMlaSparseAcc a;
        a.peak = exact.x;
        a.weight = exact.y;
        bool bad = exact.w != 0.0f;
        for (uint i = 0; i < p.nodes; ++i) {
            const float2 sm = summaries[i];
            const bool finite = t1_md_finite(sm.x);
            bad |= !finite;
            float2 f = float2(1.0f, 0.0f);
            if (finite && sm.y != 0.0f) {
                const float diff = sm.x - exact.z;
                const float w = t1_md_decay(abs(diff));
                const float gated = sm.y * (diff >= 0.0f ? 1.0f / fma(0.01f, w, 1.0f) : w / (w + 0.01f));
                if (gated != 0.0f) f = a.factors(sm.x, gated);
            }
            summaries[i] = f;
        }
        denominator = bad ? as_type<float>(0x7fc00000u) : a.weight;
    }
    float4 v = 0.0f;
    for (uint i = 0; i < p.splits; ++i) {
        const float f = split_scale[i];
        // Arithmetic overflow matters only if this split contributes to the numerator.
        if (f > 0.0f) v = fma(reinterpret_cast<device const float4*>(partial + i * 516u)[tid], f, v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < p.nodes; ++i) {
        const float2 f = summaries[i];
        if (f.y == 0.0f) continue;
        const auto words = reinterpret_cast<device const packed_uint4*>(residual + i * MD_MOMENT);
        v = fma(as_type<float4>(words[tid]), f.y, v * f.x);
    }
    v /= denominator;
    const bool bad = simd_any(!t1_md_finite4(v));
    if (lane == 0) flags[group] = bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flags[0] || flags[1] || flags[2] || flags[3]) v = float4(as_type<float>(0x7fc00000u));
    y[tid] = vec<Q, 4>(t1_store_exact<Q>(v[0]), t1_store_exact<Q>(v[1]), t1_store_exact<Q>(v[2]), t1_store_exact<Q>(v[3]));
}

#define RX_MD_ATTN(PAIR, Q, K) \
    template [[host_name("t1_mla_dyadic_attn_" #PAIR)]] \
    [[kernel]] void t1_mla_dyadic_attn<Q, K>(device const Q*, device const K*, \
        device const uint*, device float*, device const RxMlaDyadic&, uint3, uint, uint);
#define RX_MD_MERGE(T, Q) \
    template [[host_name("t1_mla_dyadic_merge_" #T)]] \
    [[kernel]] void t1_mla_dyadic_merge<Q>(device const Q*, device const uint*, device const uint*, \
        device const float*, device vec<Q, 4>*, device const RxMlaDyadic&, device const float4*, uint2, uint, uint);
RX_MD_ATTN(f32, float, float)
RX_MD_ATTN(f32_f16, float, half)
RX_MD_ATTN(f32_bf16, float, bfloat)
RX_MD_ATTN(f16, half, half)
RX_MD_ATTN(bf16, bfloat, bfloat)
RX_MD_MERGE(f32, float)
RX_MD_MERGE(f16, half)
RX_MD_MERGE(bf16, bfloat)
#undef RX_MD_ATTN
#undef RX_MD_MERGE
