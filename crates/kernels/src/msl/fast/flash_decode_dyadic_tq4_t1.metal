// Explicit single-row sparse decode over sealed Block-H64 K/V. Each thread owns
// two channels. All selected moments are private to a thread and are released
// at the end of their dyadic node.
struct RxDyadicAttn {
    uint gqa, offset, sealed, layer;
    float scale;
    uint kb, vb, capacity, mean_capacity;
};

template <uint D>
static inline float t1_dyadic_sum(float v, uint lane, uint sg, threadgroup float* partial) {
    const float sum = simd_sum(v);
    if (D == 64u) return sum;
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < D / 64u; ++g) total += partial[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

template <typename T>
static inline float2 t1_dyadic_load2(device const T* ptr, ulong at) {
    return float2(ptr[at], ptr[at + 1ul]);
}

static inline float2 t1_dyadic_h64(float2 x, uint lane, ulong mask, bool inverse) {
    const uint flip_bits = uint(mask >> (2u * lane));
    const uint2 signs = (uint2(flip_bits) >> uint2(0u, 1u)) << 31u;
    if (!inverse) x = as_type<float2>(as_type<uint2>(x) ^ signs);
    x = float2(x.x + x.y, x.x - x.y);
    #pragma unroll
    for (ushort step = 1; step < 32; step <<= 1) {
        const float2 peer = simd_shuffle_xor(x, step);
        x = (lane & step) == 0 ? x + peer : peer - x;
    }
    x *= 0.125f;
    return inverse ? as_type<float2>(as_type<uint2>(x) ^ signs) : x;
}

static inline float2 t1_dyadic_codes(device const uint* ptr, uint lane, uint bits) {
    const float4 codes = t1_seal_codes(ptr, lane / 2u, bits);
    return lane % 2u == 0u ? codes.xy : codes.zw;
}

static inline float t1_dyadic_dot(float2 a, float2 b) {
    return a.x * b.x + a.y * b.y;
}

static inline bool t1_dyadic_finite2(float2 x) {
    return t1_seal_finite(x.x) && t1_seal_finite(x.y);
}

static inline float t1_dyadic_rotate(float x, float mate, float phase) {
    return fma(mate, precise::sin(phase), x * precise::cos(phase));
}

static inline float t1_dyadic_damping(float mass, float theta) {
    const float phase = mass * theta;
    if (mass <= 1.0f || abs(phase) < 1.0e-7f) return 1.0f;
    return precise::sin(0.5f * phase) / (mass * precise::sin(0.5f * theta));
}

static inline void t1_dyadic_add(
    float score, float mass, float2 dense, float2 rotated, thread float& m, thread float& norm,
    threadgroup float2& o_dense, threadgroup float2& o_rot, thread bool& bad
) {
    const bool valid = t1_seal_finite(score);
    bad |= !valid || !t1_dyadic_finite2(dense) || !t1_dyadic_finite2(rotated);
    score = valid ? score : 0.0f;
    const float next = norm == 0.0f ? score : max(m, score);
    const float keep = norm == 0.0f ? 0.0f : t1_seal_alpha(m, next);
    const float w = mass * t1_seal_alpha(score, next);
    if (keep != 1.0f) {
        o_dense *= keep;
        o_rot *= keep;
    }
    o_dense = fma(float2(w), dense, o_dense);
    o_rot = fma(float2(w), rotated, o_rot);
    norm = fma(keep, norm, w);
    m = next;
}

template <typename T, uint D>
static inline void t1_dyadic_dense(
    device const T* k, device const T* v, ulong start, uint count, uint col, float2 q,
    float scale, uint lane, uint sg, threadgroup float* partial, thread float& m, thread float& norm,
    threadgroup float2& o_dense, threadgroup float2& o_rot, thread bool& bad
) {
    for (uint j = 0u; j < count; ++j) {
        const ulong at = (start + j) * D + col;
        const float2 kj = t1_dyadic_load2(k, at);
        const float2 vj = t1_dyadic_load2(v, at);
        const float score = scale * t1_dyadic_sum<D>(t1_dyadic_dot(q, kj), lane, sg, partial);
        t1_dyadic_add(score, 1.0f, vj, float2(0.0f), m, norm, o_dense, o_rot, bad);
    }
}

template <typename Q, typename T, uint D>
[[kernel, max_total_threads_per_threadgroup(D == 512u ? 256u : 128u)]] void t1_tq4_dyadic(
    device const Q* q [[buffer(0)]],
    device const T* ks [[buffer(1)]],
    device const uint* kq [[buffer(2)]],
    device const half* km [[buffer(3)]],
    device const half* means_k [[buffer(4)]],
    device const T* kt [[buffer(5)]],
    device const T* vs [[buffer(6)]],
    device const uint* vq [[buffer(7)]],
    device const half* vm [[buffer(8)]],
    device const half* means_v [[buffer(9)]],
    device const T* vt [[buffer(10)]],
    device const float* post [[buffer(11)]],
    device const uint* layout [[buffer(12)]],
    device const uint* route [[buffer(13)]],
    device const float* forest [[buffer(14)]],
    device Q* y [[buffer(15)]],
    constant RxDyadicAttn& p [[buffer(16)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[D / 64u];
    threadgroup float key[D];
    threadgroup float2 dense_acc[D / 2u], rot_acc[D / 2u];
    const uint sub = lane, g = sg;
    const uint col = 2u * tid, kv = row / p.gqa;
    const ulong kmask = t1_seal_mask(p.layer, kv, g, false);
    const ulong vmask = t1_seal_mask(p.layer, kv, g, true);
    const ulong qbase = ulong(row) * D;
    const float2 qp = t1_dyadic_load2(post, qbase + col);
    const float2 packed_q = t1_dyadic_h64(qp, sub, kmask, false);
    const device uint* pairs = route + 2u * col;
    const uint2 mate = uint2(pairs[0], pairs[2]);
    const float2 theta = as_type<float2>(uint2(pairs[1], pairs[3]));
    const uint nodes = layout[0], selected = layout[1];
    const float delta_max = as_type<float>(layout[2]);
    const device uint* spans = route + 2u * D;
    const device uint* ids = spans + 2u * nodes + ulong(kv) * selected;
    const device float* node = forest + ulong(kv) * nodes * (1ul + 3ul * D);
    const uint kw = D * p.kb / 32u, vw = D * p.vb / 32u;
    threadgroup float2& o_dense = dense_acc[tid];
    threadgroup float2& o_rot = rot_acc[tid];
    o_dense = o_rot = float2(0.0f);
    float m = 0.0f, norm = 0.0f;
    bool bad = !t1_dyadic_finite2(qp);
    const ulong end = ulong(p.offset) + 1ul;
    t1_dyadic_dense<T, D>(ks, vs, ulong(kv) * 16ul, uint(min(16ul, end)), col, qp,
        p.scale, lane, sg, partial, m, norm, o_dense, o_rot, bad);
    uint cursor = 0u;
    for (uint n = 0u; n < nodes; ++n, node += 1ul + 3ul * D) {
        const uint last = spans[2u * n] + spans[2u * n + 1u];
        const uint block_count = spans[2u * n + 1u];
        uint stop = cursor;
        while (stop < selected && ids[stop] < last) ++stop;
        const bool residual = stop - cursor < block_count;
        float2 kmean(0.0f), km2(0.0f), vrot(0.0f), vmean(0.0f);
        float pmean = 0.0f;
        uint taken = 0u;
        #pragma clang loop unroll(disable)
        for (; cursor < stop; ++cursor) {
            const ulong b = ids[cursor], block = 16ul + b * 64ul;
            const ulong mean_at = (ulong(kv) * p.mean_capacity + b) * D + col;
            const float2 kbmean = t1_dyadic_load2(means_k, mean_at);
            const float2 vbmean = t1_dyadic_load2(means_v, mean_at);
            const float center_score = t1_dyadic_sum<D>(t1_dyadic_dot(qp, kbmean), lane, sg, partial);
            #pragma clang loop unroll(disable)
            for (uint j = 0u; j < 64u; ++j) {
                const ulong at = ulong(kv) * p.capacity + b * 64ul + j;
                const float2 kr = t1_dyadic_codes(kq + at * kw + ulong(g) * (2u * p.kb), sub, p.kb)
                    * float(km[at * (D / 64u) + g]);
                const float2 vr = t1_dyadic_codes(vq + at * vw + ulong(g) * (2u * p.vb), sub, p.vb)
                    * float(vm[at * (D / 64u) + g]);
                const float score = p.scale * (center_score
                    + t1_dyadic_sum<D>(t1_dyadic_dot(packed_q, kr), lane, sg, partial));
                t1_dyadic_add(score, 1.0f, vbmean, vr, m, norm, o_dense, o_rot, bad);
                if (residual) {
                    const float2 post_k = t1_dyadic_h64(kr, sub, kmask, true) + kbmean;
                    key[col] = post_k.x;
                    key[col + 1u] = post_k.y;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const float pos = float(block + j);
                    float2 pre_k;
                    #pragma unroll
                    for (uint c = 0u; c < 2u; ++c) {
                        pre_k[c] = theta[c] == 0.0f ? post_k[c]
                            : t1_dyadic_rotate(post_k[c], key[mate[c]], -pos * theta[c]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const float w = 1.0f / float(++taken);
                    const float2 dk = pre_k - kmean;
                    kmean = fma(float2(w), dk, kmean);
                    km2 = fma(dk, pre_k - kmean, km2);
                    vrot = fma(float2(w), vr - vrot, vrot);
                    vmean = fma(float2(w), vbmean - vmean, vmean);
                    pmean = fma(w, pos - pmean, pmean);
                }
            }
        }
        if (!residual) continue;
        const float count = float(64u * block_count), kept = count - float(taken);
        const float2 full_m2 = t1_dyadic_load2(node, 1ul + 2ul * D + col);
        float2 residual_k = t1_dyadic_load2(node, 1ul + col);
        float2 residual_v = t1_dyadic_load2(node, 1ul + D + col);
        float2 rk_m2 = full_m2;
        float center = node[0];
        // Every lane streams the same selected rows for this node.
        if (taken != 0u) {
            const float weight = float(taken) / kept;
            const float2 delta = residual_k - kmean;
            const float2 removed_v = t1_dyadic_h64(vrot, sub, vmask, true) + vmean;
            residual_k = fma(float2(weight), delta, residual_k);
            rk_m2 = fma(float2(-count * weight), delta * delta, full_m2 - km2);
            residual_v = fma(float2(weight), residual_v - removed_v, residual_v);
            center = fma(weight, center - pmean, center);
        }
        rk_m2 = max(rk_m2, float2(0.0f));
        const float rel = float(p.offset) - center;
        const float2 q0 = t1_dyadic_load2(q, qbase + col);
        float2 rq, damped;
        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            rq[c] = theta[c] == 0.0f ? q0[c]
                : t1_dyadic_rotate(q0[c], float(q[qbase + mate[c]]), rel * theta[c]);
            damped[c] = residual_k[c] * t1_dyadic_damping(kept, theta[c]);
        }
        const float dq = t1_dyadic_sum<D>(t1_dyadic_dot(rq * rq, rk_m2), lane, sg, partial);
        const float dot = t1_dyadic_sum<D>(t1_dyadic_dot(rq, damped), lane, sg, partial);
        const float correction = clamp((0.5f * (p.scale * p.scale)) * (dq / kept), 0.0f, delta_max);
        bad |= !t1_dyadic_finite2(full_m2);
        t1_dyadic_add(fma(dot, p.scale, correction), kept, residual_v, float2(0.0f),
            m, norm, o_dense, o_rot, bad);
    }
    const uint tail = uint(end > 16ul + p.sealed ? end - 16ul - p.sealed : 0ul);
    t1_dyadic_dense<T, D>(kt, vt, ulong(kv) * 80ul, tail, col, qp, p.scale, lane, sg, partial,
        m, norm, o_dense, o_rot, bad);
    const float2 value = (o_dense + t1_dyadic_h64(o_rot, sub, vmask, true)) / norm;
    bad |= !t1_dyadic_finite2(value);
    const bool poison = t1_dyadic_sum<D>(bad ? 1.0f : 0.0f, lane, sg, partial) != 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 2u; ++c) {
        y[qbase + col + c] = t1_store_exact<Q>(poison ? as_type<float>(0x7fc00000u) : value[c]);
    }
}

#define RX_T1_DYADIC(D, Q, T, S) \
template [[host_name("t1_tq4_dyadic_d" #D "_" #S)]] kernel void t1_tq4_dyadic<Q, T, D>( \
    device const Q*, device const T*, device const uint*, device const half*, device const half*, \
    device const T*, device const T*, device const uint*, device const half*, device const half*, \
    device const T*, device const float*, device const uint*, device const uint*, device const float*, \
    device Q*, constant RxDyadicAttn&, uint, uint, uint, uint);

#define RX_T1_DYADIC_TYPES(D) \
    RX_T1_DYADIC(D, half, half, f16) \
    RX_T1_DYADIC(D, bfloat, bfloat, bf16) \
    RX_T1_DYADIC(D, float, half, f32_kvf16) \
    RX_T1_DYADIC(D, float, bfloat, f32_kvbf16)

RX_T1_DYADIC_TYPES(64)
RX_T1_DYADIC_TYPES(128)
RX_T1_DYADIC_TYPES(256)
RX_T1_DYADIC_TYPES(512)
