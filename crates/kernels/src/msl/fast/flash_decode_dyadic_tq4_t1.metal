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

static inline float2 t1_dyadic_codes2(device const uint* ptr, uint lane, uint bits) {
    if (bits == 4u) {
        const uint x = reinterpret_cast<device const uchar*>(ptr)[lane];
        return as_type<float2>(uint2(T1_SEAL_L4[x & 15u], T1_SEAL_L4[x >> 4u]));
    }
    if (bits == 2u) {
        const uint x = (ptr[lane / 8u] >> (4u * (lane % 8u))) & 15u;
        return as_type<float2>(uint2(T1_SEAL_L2[x & 3u], T1_SEAL_L2[x >> 2u]));
    }
    const uint bit = lane * 6u, word = bit / 32u, shift = bit % 32u;
    uint x = ptr[word] >> shift;
    // Lane 31 occupies bits 26..31 of word 5.
    if (shift > 26u) x |= ptr[word + 1u] << (32u - shift);
    return as_type<float2>(uint2(T1_SEAL_L3[x & 7u], T1_SEAL_L3[(x >> 3u) & 7u]));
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
    thread float2& o_dense, thread float2& o_rot, thread bool& bad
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
    thread float2& o_dense, thread float2& o_rot, thread bool& bad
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
    device const uint* rope [[buffer(11)]],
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
    const uint sub = lane, g = sg;
    const uint col = 2u * tid, kv = row / p.gqa;
    const ulong kmask = t1_seal_mask(p.layer, kv, g, false);
    const ulong vmask = t1_seal_mask(p.layer, kv, g, true);
    const ulong qbase = ulong(row) * D;
    const device uint* pairs = rope + 2u * col;
    const uint2 mate = uint2(pairs[0], pairs[2]);
    const float2 theta = as_type<float2>(uint2(pairs[1], pairs[3]));
    const float2 q0 = t1_dyadic_load2(q, qbase + col);
    float2 qp;
    #pragma unroll
    for (uint c = 0u; c < 2u; ++c) {
        qp[c] = theta[c] == 0.0f ? q0[c]
            : t1_dyadic_rotate(q0[c], float(q[qbase + mate[c]]), float(p.offset) * theta[c]);
    }
    const float2 packed_q = t1_dyadic_h64(qp, sub, kmask, false);
    const uint nodes = layout[0], selected = layout[1];
    const float delta_max = as_type<float>(layout[2]);
    const device uint* spans = layout + 3u;
    const device uint* ids = route + ulong(kv) * (130ul + selected) + 130ul;
    const device float* node = forest + ulong(kv) * nodes * (1ul + 3ul * D);
    const uint kw = D * p.kb / 32u, vw = D * p.vb / 32u;
    float2 o_dense(0.0f), o_rot(0.0f);
    float m = 0.0f, norm = 0.0f;
    bool bad = !t1_dyadic_finite2(q0) || !t1_dyadic_finite2(qp);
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
                const float2 kr = t1_dyadic_codes2(kq + at * kw + ulong(g) * (2u * p.kb), sub, p.kb)
                    * float(km[at * (D / 64u) + g]);
                const float2 vr = t1_dyadic_codes2(vq + at * vw + ulong(g) * (2u * p.vb), sub, p.vb)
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
    device const T*, device const uint*, device const uint*, device const uint*, device const float*, \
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

struct RxDyadicRoute {
    uint gqa, blocks, capacity, k, prev_stride;
    uint pi_mask[16];
};

static inline ulong t1_dyadic_splitmix64(ulong z) {
    z += 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31u);
}

static inline uint t1_dyadic_sign(float x) {
    const uint bits = as_type<uint>(x);
    return uint(t1_seal_finite(x) && ((bits >> 31u) == 0u || (bits & 0x7fffffffu) == 0u));
}

static inline bool t1_dyadic_recent(device const uint* prev, threadgroup const uint* bits, uint block) {
    if (block < 4096u) return (bits[block / 32u] & (1u << (block % 32u))) != 0u;
    for (uint i = 0u; i < prev[0]; ++i) {
        if (prev[2u + i] == block) return true;
    }
    return false;
}

static inline uint t1_dyadic_score_key(float score) {
    const uint bits = as_type<uint>(score);
    return bits ^ ((bits >> 31u) != 0u ? 0xffffffffu : 0x80000000u);
}

template <typename Q, uint D>
static inline void t1_dyadic_sign_tile(
    device const Q* q, constant RxDyadicRoute& p, uint head, uint qfirst, uint count,
    uint lane, uint sg, threadgroup uint* signs
) {
    // One SIMD group per H64 transform, with two channels per lane.
    for (uint work = sg; work < count * (D / 64u); work += 4u) {
        const uint g = work % (D / 64u), r = work / (D / 64u);
        const ulong row = ulong(head) * p.gqa + qfirst + r;
        const uint col = g * 64u + lane * 2u;
        const uint masked = p.pi_mask[col / 32u] >> (col % 32u);
        float2 x = t1_dyadic_load2(q, row * D + col);
        if ((masked & 1u) != 0u) x.x = 0.0f;
        if ((masked & 2u) != 0u) x.y = 0.0f;
        x = t1_dyadic_h64(x, lane, t1_dyadic_splitmix64(g), false);
        const uint pair = t1_dyadic_sign(x.x) | (t1_dyadic_sign(x.y) << 1u);
        const uint lo = simd_or(lane < 16u ? pair << (2u * (lane % 16u)) : 0u);
        const uint hi = simd_or(lane >= 16u ? pair << (2u * (lane % 16u)) : 0u);
        if (lane == 0u) {
            signs[r * (D / 32u) + 2u * g] = lo;
            signs[r * (D / 32u) + 2u * g + 1u] = hi;
        }
    }
}

static inline bool t1_dyadic_selected(device const uint* ids, uint k, uint id) {
    uint lo = 0u, hi = k;
    while (lo < hi) {
        const uint mid = lo + (hi - lo) / 2u;
        const uint x = ids[mid];
        if (x == id) return true;
        if (x < id) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

static inline void t1_dyadic_record(
    device const uint* prev, device uint* out, uint k, uint blocks, threadgroup const uint* recent_bits
) {
    device const uint* ids = out + 130u;
    const uint limit = min(min(k * 2u, blocks), 128u);
    const uint incoming = min(limit, k);
    uint hits = k == blocks && k != 0u ? prev[0] : 0u;
    if (k < blocks) {
        for (uint i = 0u; i < k; ++i) hits += uint(t1_dyadic_recent(prev, recent_bits, ids[i]));
    }
    uint first = limit - incoming;
    for (uint j = prev[0]; j > 0u && first > 0u; --j) {
        const uint id = prev[1u + j];
        if (!t1_dyadic_selected(ids, incoming, id)) out[2u + --first] = id;
    }
    const uint kept = limit - incoming - first;
    for (uint i = 0u; i < kept; ++i) out[2u + i] = out[2u + first + i];
    for (uint i = 0u; i < incoming; ++i) out[2u + kept + i] = ids[i];
    for (uint i = kept + incoming; i < 128u; ++i) out[2u + i] = 0u;
    const float pi = as_type<float>(prev[1]);
    out[0] = kept + incoming;
    out[1] = k == 0u ? prev[1] : as_type<uint>(fma(0.125f, precise::divide(float(hits), float(k)) - pi, pi));
}

template <typename Q, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_dyadic_route(
    device const Q* q [[buffer(0)]],
    device const uint* sketches [[buffer(1)]],
    device const uint* prior [[buffer(2)]],
    device uint* routes [[buffer(3)]],
    constant RxDyadicRoute& p [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint recent_bits[128], signs[16 * (D / 32u)], scores[2048];
    threadgroup ulong top[128], winners[4];
    device const uint* prev = prior + ulong(head) * p.prev_stride;
    device uint* out = routes + ulong(head) * (130ul + p.k);
    device uint* ids = out + 130u;
    if (p.k == p.blocks) {
        for (uint i = tid; i < p.k; i += 128u) ids[i] = i;
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) t1_dyadic_record(prev, out, p.k, p.blocks, recent_bits);
        return;
    }
    // Each lane owns one word of the 4096-bit membership table.
    uint recent = 0u;
    for (uint i = 0u; i < prev[0]; ++i) {
        const uint id = prev[2u + i];
        if (id / 32u == tid) recent |= 1u << (id % 32u);
    }
    recent_bits[tid] = recent;
    top[tid] = 0ul;
    const float bonus = float(D) * (0.25f * (1.0f - as_type<float>(prev[1])));
    const uint w = D / 32u;
    for (uint first = 0u; first < p.blocks; first += 2048u) {
        const uint count = min(2048u, p.blocks - first);
        for (uint i = tid; i < count; i += 128u) scores[i] = D;
        for (uint qfirst = 0u; qfirst < p.gqa; qfirst += 16u) {
            const uint queries = min(16u, p.gqa - qfirst);
            t1_dyadic_sign_tile<Q, D>(q, p, head, qfirst, queries, lane, sg, signs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < count; i += 128u) {
                device const uint* key = sketches + (ulong(head) * p.capacity + first + i) * w;
                uint distance = scores[i];
                for (uint r = 0u; r < queries; ++r) {
                    uint delta = 0u;
                    #pragma unroll
                    for (uint word = 0u; word < w; ++word) delta += popcount(key[word] ^ signs[r * w + word]);
                    distance = min(distance, delta);
                }
                scores[i] = distance;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        ulong best = 0ul;
        for (uint i = tid; i < count; i += 128u) {
            const uint id = first + i;
            const float agreement = float(int(D) - 2 * int(scores[i]));
            const float score = agreement + (t1_dyadic_recent(prev, recent_bits, id) ? bonus : 0.0f);
            scores[i] = t1_dyadic_score_key(score);
            best = max(best, (ulong(scores[i]) << 32u) | ulong(~i));
        }
        // Merge at most k winners from this chunk into the running top k.
        for (uint n = 0u; n < min(count, p.k); ++n) {
            const uint key = uint(best >> 32u);
            const uint hi = simd_max(key);
            const uint lo = simd_max(key == hi ? uint(best) : 0u);
            if (lane == 0u) winners[sg] = (ulong(hi) << 32u) | lo;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong winner = max(max(winners[0], winners[1]), max(winners[2], winners[3]));
            const uint idx = ~uint(winner);
            if (tid == 0u) {
                const ulong entry = (winner & 0xffffffff00000000ul) | ulong(~(first + idx));
                if (entry > top[p.k - 1u]) {
                    uint pos = p.k - 1u;
                    while (pos > 0u && entry > top[pos - 1u]) {
                        top[pos] = top[pos - 1u];
                        --pos;
                    }
                    top[pos] = entry;
                }
            }
            if (best == winner) {
                scores[idx] = 0u;
                best = 0ul;
                for (uint i = tid; i < count; i += 128u) {
                    const uint score = scores[i];
                    if (score != 0u) best = max(best, (ulong(score) << 32u) | ulong(~i));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        for (uint i = 0u; i < p.k; ++i) {
            const uint id = ~uint(top[i]);
            uint pos = i;
            while (pos > 0u && id < ids[pos - 1u]) {
                ids[pos] = ids[pos - 1u];
                --pos;
            }
            ids[pos] = id;
        }
        t1_dyadic_record(prev, out, p.k, p.blocks, recent_bits);
    }
}

#define RX_T1_DYADIC_ROUTE(D, Q, S) \
template [[host_name("t1_tq4_dyadic_route_d" #D "_" #S)]] kernel void t1_tq4_dyadic_route<Q, D>( \
    device const Q*, device const uint*, device const uint*, device uint*, constant RxDyadicRoute&, uint, uint, uint, uint);

#define RX_T1_DYADIC_ROUTE_TYPES(D) \
    RX_T1_DYADIC_ROUTE(D, half, f16) \
    RX_T1_DYADIC_ROUTE(D, bfloat, bf16) \
    RX_T1_DYADIC_ROUTE(D, float, f32)

RX_T1_DYADIC_ROUTE_TYPES(64)
RX_T1_DYADIC_ROUTE_TYPES(128)
RX_T1_DYADIC_ROUTE_TYPES(256)
RX_T1_DYADIC_ROUTE_TYPES(512)
