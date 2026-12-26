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

static inline uint2 t1_md_pair(uint j, bool interleaved) {
    return interleaved ? uint2(512u + 2u * j, 513u + 2u * j) : uint2(512u + j, 544u + j);
}

template <typename K>
static inline float t1_md_unrotate(device const K* row, uint d, float pos, device const uint* coeff) {
#pragma METAL fp math_mode(safe)
    if (d < MD_VALUE) return t1_to_f32(row[d]);
    const uint r = d - MD_VALUE;
    const bool interleaved = coeff[MD_INTERLEAVED] != 0;
    const uint j = interleaved ? r / 2 : r % 32;
    const uint2 ab = t1_md_pair(j, interleaved);
    const float phi = t1_md_phase(pos, t1_md_cycles(coeff, j));
    const float s = precise::sin(phi), c = precise::cos(phi);
    const float x = t1_to_f32(row[ab.x]), y = t1_to_f32(row[ab.y]);
    return (d == ab.x ? fma(y, s, x * c) : fma(-x, s, y * c)) / as_type<float>(coeff[MD_AMP]);
}

template <typename K>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_moments(
    device const K* kv [[buffer(0)]], device const uint* coeff [[buffer(1)]],
    device const uint* forest [[buffer(2)]], device const uint* route [[buffer(3)]],
    device uint* residual [[buffer(4)]], constant RxMlaDyadic& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
    const uint tiles = (p.heads + p.tile - 1) / p.tile;
    device const uint* nodes = forest + ulong(tg.z) * p.nodes * MD_MOMENT;
    device const uint* node = nodes + tg.x * MD_MOMENT;
    device uint* out = residual + (ulong(tg.z * tiles + tg.y) * p.nodes + tg.x) * MD_MOMENT;
    device const uint* ids = route + ulong(tg.z * tiles + tg.y) * p.budget;
    threadgroup uint first, last, total, kept;
    if (tid == 0) {
        uint lo = 0;
        for (uint n = 0; n < tg.x; ++n) lo += nodes[n * MD_MOMENT + MD_MASS] / MD_PAGE;
        total = node[MD_MASS];
        first = t1_md_lower(ids, p.budget, lo);
        last = t1_md_lower(ids, p.budget, lo + total / MD_PAGE);
        kept = total - MD_PAGE * (last - first);
        out[MD_MASS] = kept;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kept == 0) return;
    if (first == last) {
        for (uint d = tid; d < MD_MASS; d += 128) out[d] = node[d];
        return;
    }
    const float ratio = float(total - kept) / float(kept);
    const float cross = float(total) * ratio;
    kv += ulong(tg.z) * p.kv_bs;
    for (uint d = tid; d <= MD_WIDTH; d += 128) {
        float mean = 0.0f, m2 = 0.0f;
        uint seen = 0;
        for (uint j = first; j < last; ++j) {
            const uint start = MD_SINK + ids[j] * MD_PAGE;
            for (uint r = start; r < start + MD_PAGE; ++r) {
                const float value = d == MD_WIDTH ? float(r) : t1_md_unrotate(kv + ulong(r) * MD_WIDTH, d, float(r), coeff);
                const float delta = value - mean;
                mean = fma(1.0f / float(++seen), delta, mean);
                m2 = fma(delta, value - mean, m2);
            }
        }
        const uint i = d == MD_WIDTH ? MD_POS : d;
        const float all = as_type<float>(node[i]);
        const float delta = all - mean;
        out[i] = as_type<uint>(fma(ratio, delta, all));
        if (d < MD_WIDTH) {
            const float kept_m2 = fma(-cross, delta * delta, as_type<float>(node[MD_WIDTH + d]) - m2);
            out[MD_WIDTH + d] = t1_md_finite(kept_m2) ? as_type<uint>(max(0.0f, kept_m2)) : 0x7fc00000u;
        }
    }
}

struct RxMlaSparseAcc {
    float peak = 0.0f;
    float weight = 0.0f;
    float4 v[4] = {};
    bool bad = false;

    inline void factors(float score, float mass, thread float& old_scale, thread float& new_scale) {
        if (!t1_md_finite(score)) {
            bad = true;
            old_scale = 1.0f;
            new_scale = 0.0f;
            return;
        }
        if (mass == 0.0f) {
            old_scale = 1.0f;
            new_scale = 0.0f;
            return;
        }
        if (weight == 0.0f) {
            peak = score;
            weight = mass;
            old_scale = 0.0f;
            new_scale = 1.0f;
            return;
        }
        const float m = max(peak, score);
        old_scale = t1_md_decay(m - peak);
        new_scale = t1_md_decay(m - score);
        weight = fma(weight, old_scale, mass * new_scale);
        peak = m;
    }
};

template <typename K>
static inline void t1_md_exact(
    device const vec<K, 4>* row, threadgroup const float4* q, float scale, uint lane,
    thread RxMlaSparseAcc& a
) {
#pragma METAL fp math_mode(safe)
    float score = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint j = lane + i * 32;
        score += dot(float4(row[j]), q[j]);
    }
    if (lane < 16) score += dot(float4(row[128 + lane]), q[128 + lane]);
    float old_scale, new_scale;
    a.factors(scale * simd_sum(score), 1.0f, old_scale, new_scale);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const float4 value = float4(row[lane + i * 32]);
        a.bad |= !t1_md_finite4(value);
        a.v[i] = fma(value, new_scale, a.v[i] * old_scale);
    }
}

template <typename Q, typename K>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_mla_dyadic_attn(
    device const vec<Q, 4>* q [[buffer(0)]], device const vec<K, 4>* kv [[buffer(1)]],
    device const uint* route [[buffer(2)]], device float* partial [[buffer(3)]],
    constant RxMlaDyadic& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.z * p.heads + tg.x;
    threadgroup float4 query[144];
    for (uint j = lane; j < 144; j += 32) query[j] = float4(q[ulong(row) * 144 + j]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    kv += ulong(tg.z) * (p.kv_bs / 4ul);
    RxMlaSparseAcc a;
    if (tg.y == 0) {
        for (uint r = 0; r < MD_SINK; ++r) t1_md_exact(kv + ulong(r) * 144ul, query, p.scale, lane, a);
        for (uint r = MD_SINK + p.blocks * MD_PAGE; r < p.rows; ++r) {
            t1_md_exact(kv + ulong(r) * 144ul, query, p.scale, lane, a);
        }
    }
    const float anchor = a.peak;
    const uint tile_row = tg.z * ((p.heads + p.tile - 1) / p.tile) + tg.x / p.tile;
    device const uint* ids = route + ulong(tile_row) * p.budget;
    const uint chunk = (p.budget * MD_PAGE + p.splits - 1) / p.splits;
    for (uint i = tg.y * chunk; i < min((tg.y + 1) * chunk, p.budget * MD_PAGE); ++i) {
        const uint r = MD_SINK + ids[i / MD_PAGE] * MD_PAGE + i % MD_PAGE;
        t1_md_exact(kv + ulong(r) * 144ul, query, p.scale, lane, a);
    }
    device float* part = partial + (ulong(row) * p.splits + tg.y) * 516ul;
    const bool bad = simd_any(a.bad);
    if (lane == 0) {
        part[512] = a.peak;
        part[513] = a.weight;
        part[514] = anchor;
        part[515] = float(bad);
    }
    for (uint i = 0; i < 4; ++i) {
        reinterpret_cast<device float4*>(part)[lane + i * 32] = a.v[i];
    }
}

template <typename Q>
static inline float t1_md_summary_score(
    device const Q* q, device const uint* node, device const uint* coeff, float mass, float scale, uint lane
) {
#pragma METAL fp math_mode(safe)
    float dot_q = 0.0f, variance = 0.0f;
    for (uint j = lane; j < MD_VALUE; j += 32) {
        const float x = t1_to_f32(q[j]);
        dot_q = fma(x, as_type<float>(node[j]), dot_q);
        variance = fma(x * x, as_type<float>(node[MD_WIDTH + j]) / mass, variance);
    }
    const uint2 ab = t1_md_pair(lane, coeff[MD_INTERLEAVED] != 0);
    const float2 cycles = t1_md_cycles(coeff, lane);
    const float phi = t1_md_phase(as_type<float>(node[MD_POS]), cycles);
    const float c = precise::cos(phi), s = precise::sin(phi);
    const float x = t1_to_f32(q[ab.x]), y = t1_to_f32(q[ab.y]), amp = as_type<float>(coeff[MD_AMP]);
    const float qa = amp * fma(y, s, x * c), qb = amp * fma(-x, s, y * c);
    const float a = as_type<float>(node[ab.x]), b = as_type<float>(node[ab.y]);
    const float d = t1_md_damp(mass, 1.0f, cycles);
    const float ec = clamp(0.5f * (1.0f + t1_md_damp(mass, 2.0f, cycles)), 0.0f, 1.0f);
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
    device vec<Q, 4>* y [[buffer(4)]], constant RxMlaDyadic& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
#pragma METAL fp math_mode(safe)
    const uint row = tg.y * p.heads + tg.x, tiles = (p.heads + p.tile - 1) / p.tile;
    q += ulong(row) * MD_WIDTH;
    y += ulong(row) * 128ul;
    partial += ulong(row) * p.splits * 516ul;
    residual += ulong(tg.y * tiles + tg.x / p.tile) * p.nodes * MD_MOMENT;
    const float anchor = partial[514];
    RxMlaSparseAcc a;
    for (uint i = 0; i < p.splits; ++i) {
        device const float* part = partial + i * 516;
        a.bad |= part[515] != 0.0f;
        if (part[513] == 0.0f) continue;
        float old_scale, new_scale;
        a.factors(part[512], part[513], old_scale, new_scale);
        for (uint j = 0; j < 4; ++j) {
            a.v[j] = fma(reinterpret_cast<device const float4*>(part)[lane + j * 32], new_scale, a.v[j] * old_scale);
        }
    }
    for (uint i = 0; i < p.nodes; ++i) {
        device const uint* node = residual + i * MD_MOMENT;
        const float mass = float(node[MD_MASS]);
        if (mass == 0.0f) continue;
        const float score = t1_md_summary_score(q, node, coeff, mass, p.scale, lane);
        if (!t1_md_finite(score)) {
            a.bad = true;
            continue;
        }
        const float diff = score - anchor;
        const float w = t1_md_decay(abs(diff));
        const float gated = mass * (diff >= 0.0f ? 1.0f / fma(0.01f, w, 1.0f) : w / (w + 0.01f));
        float old_scale, new_scale;
        a.factors(score, gated, old_scale, new_scale);
        for (uint j = 0; j < 4; ++j) {
            const float4 value = as_type<float4>(reinterpret_cast<device const packed_uint4*>(node)[lane + j * 32]);
            a.bad |= !t1_md_finite4(value);
            a.v[j] = fma(value, gated * new_scale, a.v[j] * old_scale);
        }
    }
    for (uint j = 0; j < 4; ++j) {
        a.v[j] /= a.weight;
        a.bad |= !t1_md_finite4(a.v[j]);
    }
    const bool bad = simd_any(a.bad);
    for (uint j = 0; j < 4; ++j) {
        const float4 v = bad ? float4(as_type<float>(0x7fc00000u)) : a.v[j];
        y[lane + j * 32] = vec<Q, 4>(t1_store_exact<Q>(v[0]), t1_store_exact<Q>(v[1]), t1_store_exact<Q>(v[2]), t1_store_exact<Q>(v[3]));
    }
}

#define RX_MD_MOMENTS(T, K) \
    template [[host_name("t1_mla_dyadic_moments_" #T)]] \
    [[kernel]] void t1_mla_dyadic_moments<K>(device const K*, device const uint*, device const uint*, \
        device const uint*, device uint*, constant RxMlaDyadic&, uint3, uint);
#define RX_MD_ATTN(PAIR, Q, K) \
    template [[host_name("t1_mla_dyadic_attn_" #PAIR)]] \
    [[kernel]] void t1_mla_dyadic_attn<Q, K>(device const vec<Q, 4>*, device const vec<K, 4>*, \
        device const uint*, device float*, constant RxMlaDyadic&, uint3, uint);
#define RX_MD_MERGE(T, Q) \
    template [[host_name("t1_mla_dyadic_merge_" #T)]] \
    [[kernel]] void t1_mla_dyadic_merge<Q>(device const Q*, device const uint*, device const uint*, \
        device const float*, device vec<Q, 4>*, constant RxMlaDyadic&, uint2, uint);
RX_MD_MOMENTS(f32, float)
RX_MD_MOMENTS(f16, half)
RX_MD_MOMENTS(bf16, bfloat)
RX_MD_ATTN(f32, float, float)
RX_MD_ATTN(f32_f16, float, half)
RX_MD_ATTN(f32_bf16, float, bfloat)
RX_MD_ATTN(f16, half, half)
RX_MD_ATTN(bf16, bfloat, bfloat)
RX_MD_MERGE(f32, float)
RX_MD_MERGE(f16, half)
RX_MD_MERGE(bf16, bfloat)
#undef RX_MD_MOMENTS
#undef RX_MD_ATTN
#undef RX_MD_MERGE
