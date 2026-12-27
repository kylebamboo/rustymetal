struct RxDyadicAttn {
    uint gqa, offset, sealed, layer;
    float scale;
    uint kb, vb, capacity, mean_capacity, k, splits;
};
static inline bool t1_dyadic_finite4(float4 x) { return all((as_type<uint4>(x) & 0x7fffffffu) < 0x7f800000u); }
static inline float t1_dyadic_damping(float mass, float theta) {
    const float phase = mass * theta;
    if (mass <= 1.0f || abs(phase) < 1.0e-7f) return 1.0f;
    return precise::sin(0.5f * phase) / (mass * precise::sin(0.5f * theta));
}
static inline float t1_dyadic_rotate(float x, float mate, float phase) { return fma(mate, precise::sin(phase), x * precise::cos(phase)); }
template <typename Q>
static inline float4 t1_dyadic_rope(device const Q* q, device const uint* rope, uint col, float pos) {
    float4 value = t1_seal_load4(q, col);
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint at = 2u * (col + c);
        const float theta = as_type<float>(rope[at + 1u]);
        if (theta != 0.0f) value[c] = t1_dyadic_rotate(value[c], float(q[rope[at]]), pos * theta);
    }
    return value;
}
static inline float4 t1_dyadic_unpack(device const uint* q, device const half* meta,
    ulong row, uint g, uint groups, uint sub, uint bits) {
    return t1_seal_codes(q + (row * groups + g) * (2u * bits), sub, bits) * float(meta[row * groups + g]);
}
static inline device const uint* t1_dyadic_ids(device const uint* route, uint kv, uint k) { return route + ulong(kv) * (130ul + k) + 130ul; }
template <typename T, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_dyadic_block_moments(
    device const uint* kq [[buffer(2)]], device const half* km [[buffer(3)]],
    device const half* means_k [[buffer(4)]], device const uint* vq [[buffer(7)]],
    device const half* vm [[buffer(8)]], device const half* means_v [[buffer(9)]],
    device const uint* rope [[buffer(11)]], device const uint* route [[buffer(13)]],
    device const RxDyadicAttn& p [[buffer(16)]], device float* moments [[buffer(17)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float key[D];
    const uint g = tid / 16u, sub = tid % 16u, col = tid * 4u;
    const uint kv = tg.x, b = t1_dyadic_ids(route, kv, p.k)[tg.y];
    const ulong row0 = ulong(kv) * p.capacity + ulong(b) * 64ul;
    const ulong mean = (ulong(kv) * p.mean_capacity + b) * D + col;
    const ulong ksign = t1_seal_mask(p.layer, kv, g, false);
    const float4 kc = t1_seal_load4(means_k, mean);
    float4 kmean(0.0f), km2(0.0f), vrot(0.0f);
    #pragma clang loop unroll(disable)
    for (uint j = 0u; j < 64u; ++j) {
        const float4 kr = t1_dyadic_unpack(kq, km, row0 + j, g, D / 64u, sub, p.kb);
        const float4 post = t1_seal_rotate(kr, sub, ksign, true) + kc;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) key[col + c] = post[c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float pos = -float(16ul + ulong(b) * 64ul + j);
        float4 pre;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint at = 2u * (col + c);
            const float theta = as_type<float>(rope[at + 1u]);
            pre[c] = theta == 0.0f ? post[c] : t1_dyadic_rotate(post[c], key[rope[at]], pos * theta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float w = 1.0f / float(j + 1u);
        const float4 dk = pre - kmean;
        kmean = fma(float4(w), dk, kmean);
        km2 = fma(dk, pre - kmean, km2);
        const float4 vr = t1_dyadic_unpack(vq, vm, row0 + j, g, D / 64u, sub, p.vb);
        vrot = fma(float4(w), vr - vrot, vrot);
    }
    const float4 vmean = t1_seal_rotate(vrot, sub, t1_seal_mask(p.layer, kv, g, true), true)
        + t1_seal_load4(means_v, mean);
    device float* dst = moments + (ulong(kv) * p.k + tg.y) * (3ul * D) + col;
    *reinterpret_cast<device packed_float4*>(dst) = packed_float4(kmean);
    *reinterpret_cast<device packed_float4*>(dst + D) = packed_float4(km2);
    *reinterpret_cast<device packed_float4*>(dst + 2u * D) = packed_float4(vmean);
}
template <uint D>
__attribute__((always_inline)) static inline void t1_dyadic_residual(device const float* node, device const float* moments,
    uint first, uint stop, uint col, float count, float kept, thread float4& key,
    thread float4& m2, thread float4& val, thread bool& bad) {
    key = t1_seal_load4(node, 1ul + col);
    val = t1_seal_load4(node, 1ul + D + col);
    m2 = t1_seal_load4(node, 1ul + 2ul * D + col);
    bad |= !t1_dyadic_finite4(m2);
    if (first < stop) {
        float4 mk(0.0f), mv(0.0f), m2k(0.0f);
        for (uint j = first; j < stop; ++j) {
            const ulong src = ulong(j) * (3ul * D) + col;
            const float n = float(j - first);
            const float w = 1.0f / (n + 1.0f);
            const float4 dk = t1_seal_load4(moments, src) - mk;
            mk = fma(float4(w), dk, mk);
            m2k += t1_seal_load4(moments, src + D) + (64.0f * n * w) * (dk * dk);
            const float4 bv = t1_seal_load4(moments, src + 2u * D);
            mv = fma(float4(w), bv - mv, mv);
        }
        const float weight = (count - kept) / kept;
        const float4 delta = key - mk;
        key = fma(float4(weight), delta, key);
        val = fma(float4(weight), val - mv, val);
        m2 = fma(float4(-count * weight), delta * delta, m2 - m2k);
    }
    bad |= !t1_dyadic_finite4(m2);
    m2 = max(m2, float4(0.0f));
}
template <uint D>
static inline float t1_dyadic_tile_sum(float x, uint tid, threadgroup float* partial) {
    const float sum = t1_seal_sum<D>(x);
    if (D <= 128u) return sum;
    if (tid % 32u == 0u) partial[tid / 32u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < D / 128u; ++i) result += partial[tid / (D / 4u) * (D / 128u) + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

struct RxDyadicAccum {
    float4 dense, rotated;
    float m, norm;
    bool bad;

    __attribute__((always_inline)) void push(float score, float mass, float4 od, float4 orot) thread {
        const bool valid = t1_seal_finite(score);
        bad |= !valid || !t1_dyadic_finite4(od) || !t1_dyadic_finite4(orot);
        score = valid ? score : 0.0f;
        const float next = norm == 0.0f ? score : max(m, score);
        const float a = norm == 0.0f ? 0.0f : t1_seal_alpha(m, next);
        const float w = mass * t1_seal_alpha(score, next);
        dense = fma(float4(w), od, a * dense);
        rotated = fma(float4(w), orot, a * rotated);
        m = next;
        norm = fma(a, norm, w);
    }
};

template <uint D, typename T>
__attribute__((always_inline)) static inline void t1_dyadic_tile_dense(
    device const T* k, device const T* v, ulong row, uint tid, bool participate, float scale,
    float4 query, thread RxDyadicAccum& acc, threadgroup float* partial
) {
    const uint col = 4u * (tid % (D / 4u));
    const float4 key = t1_seal_load4(k, row * D + col);
    const float4 val = t1_seal_load4(v, row * D + col);
    if (participate)
        acc.push(scale * t1_dyadic_tile_sum<D>(dot(query, key), tid, partial), 1.0f, val, float4(0.0f));
}

template <typename Q, uint D>
__attribute__((always_inline)) static inline void t1_dyadic_tile_summary(
    device const Q* q, device const uint* rope, ulong row, device const float* node,
    device const float* moments, device const uint* ids, uint2 range, float count,
    device const uint* layout, float2 anchor, uint tid, bool participate, threadgroup const RxDyadicAttn& p,
    thread RxDyadicAccum& acc, threadgroup float* partial, threadgroup float* pair_key
) {
    const float taken = float(64u * (range.y - range.x)), kept = count - taken;
    float rel = float(p.offset) - node[0];
    if (range.x < range.y) {
        float center = 0.0f;
        for (uint j = range.x; j < range.y; ++j)
            center += (float(16ul + ulong(ids[j]) * 64ul) + 31.5f - center) / float(j - range.x + 1u);
        rel -= (taken / kept) * (node[0] - center);
    }
    const uint col = 4u * (tid % (D / 4u));
    float4 key, m2, val;
    bool bad = false;
    t1_dyadic_residual<D>(node, moments, range.x, range.y, col, count, kept, key, m2, val, bad);
    const uint mode = layout[3];
    if (mode == 2u && tid < D / 4u)
        *reinterpret_cast<threadgroup float4*>(pair_key + col) = key;
    if (mode == 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint at = 2u * (col + c);
        const float theta = as_type<float>(rope[at + 1u]);
        const float gamma = t1_dyadic_damping(kept, theta);
        if (mode == 2u) {
            m2[c] /= kept;
            if (theta != 0.0f) {
                const float mate = pair_key[rope[at]];
                m2[c] += (0.5f * max(1.0f - gamma * gamma, 0.0f)) * (key[c] * key[c] + mate * mate);
            }
        }
        key[c] *= gamma;
    }
    if (mode == 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (participate) {
        const float4 qr = t1_dyadic_rope(q + row * D, rope, col, rel);
        const float dq = mode == 0u ? 0.0f : t1_dyadic_tile_sum<D>(dot(qr * qr, m2), tid, partial);
        const float ds = t1_dyadic_tile_sum<D>(dot(qr, key), tid, partial);
        const float factor = 0.5f * (p.scale * p.scale);
        float correction = 0.0f;
        if (mode == 1u) correction = clamp(factor * (dq / kept), 0.0f, as_type<float>(layout[2]));
        if (mode == 2u) {
            const float s1 = fma(ds, p.scale, fast::log(kept));
            const float m_ref = max(anchor.x, s1);
            const float e_anc = anchor.y * t1_seal_alpha(anchor.x, m_ref);
            const float e_sum = t1_seal_alpha(s1, m_ref);
            const float w0 = e_sum / (e_anc + e_sum + 1e-20f);
            correction = (factor * dq) * (w0 / (w0 + as_type<float>(layout[4])));
        }
        acc.bad |= bad || !t1_seal_finite(dq);
        acc.push(fma(ds, p.scale, correction), kept, val, float4(0.0f));
    }
}
#define RX_DYADIC_ATTN_ARGS(Q, T) \
    device const Q* q [[buffer(0)]], device const T* ks [[buffer(1)]], \
    device const uint* kq [[buffer(2)]], device const half* km [[buffer(3)]], \
    device const half* means_k [[buffer(4)]], device const T* kt [[buffer(5)]], \
    device const T* vs [[buffer(6)]], device const uint* vq [[buffer(7)]], \
    device const half* vm [[buffer(8)]], device const half* means_v [[buffer(9)]], \
    device const T* vt [[buffer(10)]], device const uint* rope [[buffer(11)]], \
    device const uint* layout [[buffer(12)]], device const uint* route [[buffer(13)]], \
    device const float* forest [[buffer(14)]], device Q* y [[buffer(15)]], \
    device const RxDyadicAttn& p [[buffer(16)]], device const float* moments [[buffer(17)]], \
    device float* partial [[buffer(18)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <typename Q, typename T, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_dyadic_attend(RX_DYADIC_ATTN_ARGS(Q, T)) {
    constexpr uint TILE = D <= 128u ? 4u : D == 256u ? 2u : 1u;
    const uint tid = sg * 32u + lane, feature = tid % (D / 4u);
    const uint col = 4u * feature, g = feature / 16u, sub = lane & 15u, kv = tg.y;
    // One query per SIMD group at D <= 128, and multiple SIMD groups per wider query.
    const uint group = D == 64u ? sg : tid / (D / 4u);
    const uint slot = tg.x * TILE + group;
    // Keep device argument loads out of the loops without extending scalar live ranges.
    threadgroup RxDyadicAttn params;
    if (tid == 0u) {
        params = {p.gqa, p.offset, p.sealed, p.layer, p.scale,
            p.kb, p.vb, p.capacity, p.mean_capacity, p.k, p.splits};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool active = slot < params.gqa;
    // All SIMD groups participate in the wider reductions, even when a tile is partial.
    const bool participate = D >= 256u || active;
    const ulong row = ulong(kv) * params.gqa + min(slot, params.gqa - 1u);
    device const uint* ids = t1_dyadic_ids(route, kv, params.k);
    threadgroup float reduction[4];
    // The producing SIMD groups unpack K/V once and share scores and V with the tile.
    constexpr uint halves = D == 256u ? 2u : 1u;
    // Split zero uses the same storage for undamped summary key pairs.
    threadgroup float4 query_tile[TILE * (D / 4u)];
    threadgroup float4 value_tile[D < 512u ? D / 4u : 1u];
    threadgroup float scores[TILE * halves];
    RxDyadicAccum acc = {};
    float4 query = {};
    if (participate) {
        device const Q* src = q + (row) * D;
        query = t1_dyadic_rope(src, rope, col, float(params.offset));
        acc.bad = !t1_dyadic_finite4(t1_seal_load4(src, col)) || !t1_dyadic_finite4(query);
        if (tg.z != 0u) query = t1_seal_rotate(query, sub, t1_seal_mask(params.layer, kv, g, false), false);
    }
    if (tg.z == 0u) {
        const ulong end = ulong(params.offset) + 1ul;
        for (uint j = 0u; j < min(end, 16ul); ++j)
            t1_dyadic_tile_dense<D>(ks, vs, ulong(kv) * 16ul + j, tid, participate, params.scale, query, acc, reduction);
        const ulong tail = end > 16ul + params.sealed ? end - 16ul - params.sealed : 0ul;
        for (uint j = 0u; j < tail; ++j)
            t1_dyadic_tile_dense<D>(kt, vt, ulong(kv) * 80ul + j, tid, participate, params.scale, query, acc, reduction);
        const float2 anchor(acc.m, acc.norm);
        const uint nodes = params.k == params.sealed / 64u ? 0u : layout[0];
        uint cursor = 0u;
        for (uint n = 0u; n < nodes; ++n) {
            const uint count = layout[6u + 2u * n], last = layout[5u + 2u * n] + count;
            uint stop = cursor;
            while (stop < params.k && ids[stop] < last) ++stop;
            if (stop - cursor < count) {
                const device float* node = forest + (ulong(kv) * nodes + n) * (1ul + 3ul * D);
                const device float* selected = moments + ulong(kv) * params.k * (3ul * D);
                t1_dyadic_tile_summary<Q, D>(q, rope, row, node, selected, ids, uint2(cursor, stop),
                    float(64u * count), layout, anchor, tid, participate, params, acc, reduction,
                    reinterpret_cast<threadgroup float*>(query_tile));
            }
            cursor = stop;
        }
    } else {
        if (D < 512u) {
            if (D != 64u || lane < 16u) query_tile[group * (D / 4u) + feature] = query;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint kb = params.kb, vb = params.vb;
        const float scale = params.scale;
        const uint begin = uint(ulong(params.k) * (tg.z - 1u) / (params.splits - 1u));
        const uint stop = uint(ulong(params.k) * tg.z / (params.splits - 1u));
        for (uint b = begin; b < stop; ++b) {
            const uint id = ids[b];
            const ulong mean = (ulong(kv) * params.mean_capacity + id) * D + col;
            const ulong packed = ulong(kv) * params.capacity + ulong(id) * 64ul;
            const float4 kc = t1_seal_rotate(t1_seal_load4(means_k, mean), sub,
                t1_seal_mask(params.layer, kv, g, false), false);
            const float4 vc = t1_seal_load4(means_v, mean);
            float bias = {};
            if (participate)
                bias = t1_dyadic_tile_sum<D>(dot(query, kc), tid, reduction);
            #pragma clang loop unroll(disable)
            for (uint j = 0u; j < 64u; ++j) {
                if (D < 512u) {
                    if (group == 0u && (D != 64u || lane < 16u)) {
                        const float4 key = t1_dyadic_unpack(kq, km, packed + j, g, D / 64u, sub, kb);
                        value_tile[feature] = t1_dyadic_unpack(vq, vm, packed + j, g, D / 64u, sub, vb);
                        #pragma unroll
                        for (uint r = 0u; r < TILE; ++r) {
                            const float score = t1_seal_sum<D>(dot(query_tile[r * (D / 4u) + feature], key));
                            if (lane == 0u) scores[r * halves + sg] = score;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (participate) {
                        float score = scores[group * halves];
                        if (D == 256u) score += scores[2u * group + 1u];
                        acc.push(scale * (score + bias), 1.0f, vc, value_tile[feature]);
                    }
                } else {
                    const float4 key = t1_dyadic_unpack(kq, km, packed + j, g, D / 64u, sub, kb);
                    const float4 val = t1_dyadic_unpack(vq, vm, packed + j, g, D / 64u, sub, vb);
                    const float score = t1_dyadic_tile_sum<D>(dot(query, key), tid, reduction) + bias;
                    acc.push(scale * score, 1.0f, vc, val);
                }
                if (D < 512u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (participate) {
        float4 value(0.0f);
        if (params.splits == 1u) value = (acc.dense +
            t1_seal_rotate(acc.rotated, sub, t1_seal_mask(params.layer, kv, g, true), true)) / acc.norm;
        const bool bad = acc.bad || !t1_dyadic_finite4(acc.dense) ||
            !t1_dyadic_finite4(acc.rotated) || !t1_dyadic_finite4(value);
        const bool poison = t1_dyadic_tile_sum<D>(bad ? 1.0f : 0.0f, tid, reduction) != 0.0f;
        const bool write = active && (D != 64u || lane < 16u);
        if (write && params.splits > 1u) {
            device float* dst = partial + ((row) * params.splits + tg.z) * (2ul + 2ul * D);
            if (feature == 0u) {
                dst[0] = acc.m;
                dst[1] = poison ? as_type<float>(0x7fc00000u) : acc.norm;
            }
            *reinterpret_cast<device packed_float4*>(dst + 2ul + col) = packed_float4(acc.dense);
            *reinterpret_cast<device packed_float4*>(dst + 2ul + D + col) = packed_float4(acc.rotated);
        } else if (write) {
            if (poison) value = float4(as_type<float>(0x7fc00000u));
            #pragma unroll
            for (uint x = 0u; x < 4u; ++x) y[(row) * D + col + x] = t1_store_exact<Q>(value[x]);
        }
    }
}
#define RX_DYADIC_WIDTH(D, Q, T, S) RX_INSTANTIATE("t1_tq4_dyadic_attend_d" #D "_" #S, t1_tq4_dyadic_attend, Q, T, D)
#define RX_DYADIC_MOMENTS(D) \
    RX_INSTANTIATE("t1_tq4_dyadic_block_moments_d" #D "_f16", t1_tq4_dyadic_block_moments, half, D) \
    RX_INSTANTIATE("t1_tq4_dyadic_block_moments_d" #D "_bf16", t1_tq4_dyadic_block_moments, bfloat, D)
RX_T1_SEALED_ALL(RX_DYADIC_WIDTH)
RX_DYADIC_MOMENTS(64)
RX_DYADIC_MOMENTS(128)
RX_DYADIC_MOMENTS(256)
RX_DYADIC_MOMENTS(512)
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
    for (uint i = 0u; i < min(prev[0], 128u); ++i)
        if (prev[2u + i] == block) return true;
    return false;
}
static inline uint t1_dyadic_score_key(float score) {
    const uint bits = as_type<uint>(score);
    return bits ^ ((bits >> 31u) != 0u ? 0xffffffffu : 0x80000000u);
}
template <typename Q, uint D>
static inline void t1_dyadic_sign_tile(
    device const Q* q, threadgroup const uint* pi_mask, ulong query_base, uint count,
    uint lane, uint sg, threadgroup uint* signs, threadgroup float2* butterfly
) {
    for (uint r = 0u; r < count; ++r) {
      for (uint g = sg; g < D / 64u; g += 4u) {
        const ulong row = query_base + r;
        const uint col = g * 64u + lane * 2u;
        const uint masked = pi_mask[col / 32u] >> (col % 32u);
        const ulong at = row * D + col;
        float2 x = float2(q[at], q[at + 1ul]);
        if ((masked & 1u) != 0u) x.x = 0.0f;
        if ((masked & 2u) != 0u) x.y = 0.0f;
        butterfly[g * 32u + lane] = t1_dyadic_h64(x, lane, t1_dyadic_splitmix64(g), false);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint span = 32u; span < D / 2u; span <<= 1u) {
        for (uint i = 32u * sg + lane; i < D / 4u; i += 128u) {
            const uint a = (i / span) * 2u * span + i % span;
            const float2 lo = butterfly[a], hi = butterfly[a + span];
            butterfly[a] = lo + hi;
            butterfly[a + span] = lo - hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (uint g = sg; g < D / 64u; g += 4u) {
        const float2 x = butterfly[g * 32u + lane];
        const uint pair = t1_dyadic_sign(x.x) | (t1_dyadic_sign(x.y) << 1u);
        const uint lo = simd_or(lane < 16u ? pair << (2u * (lane % 16u)) : 0u);
        const uint hi = simd_or(lane >= 16u ? pair << (2u * (lane % 16u)) : 0u);
        if (lane == 0u) {
            signs[r * (D / 32u) + 2u * g] = lo;
            signs[r * (D / 32u) + 2u * g + 1u] = hi;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
static inline bool t1_dyadic_selected(device const uint* ids, uint k, uint id) {
    uint lo = 0u, hi = k;
    while (lo < hi) {
        const uint mid = lo + (hi - lo) / 2u;
        if (ids[mid] < id) lo = mid + 1u;
        else hi = mid;
    }
    return lo < k && ids[lo] == id;
}
static inline void t1_dyadic_record(
    device const uint* prev, device uint* out, uint k, uint blocks, threadgroup const uint* recent_bits
) {
    device const uint* ids = out + 130u;
    const uint limit = min(min(k * 2u, blocks), 128u);
    const uint incoming = min(limit, k);
    uint hits = k == blocks && k != 0u ? min(prev[0], 128u) : 0u;
    if (k < blocks) {
        for (uint i = 0u; i < k; ++i) hits += uint(t1_dyadic_recent(prev, recent_bits, ids[i]));
    }
    uint first = limit - incoming;
    for (uint j = min(prev[0], 128u); j > 0u && first > 0u; --j) {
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
    device const RxDyadicRoute& p [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint recent_bits[128], signs[16 * (D / 32u)], scores[1792];
    threadgroup uint pi_mask[D / 32u];
    threadgroup float2 butterfly[D / 2u];
    threadgroup ulong top[128], winners[4];
    const uint gqa = p.gqa, blocks = p.blocks, k = p.k;
    device const uint* prev = prior + ulong(head) * p.prev_stride;
    device uint* out = routes + ulong(head) * (130ul + k);
    device uint* ids = out + 130u;
    if (k == blocks) {
        for (uint i = tid; i < k; i += 128u) ids[i] = i;
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) t1_dyadic_record(prev, out, k, blocks, recent_bits);
        return;
    }
    uint recent = 0u;
    for (uint i = 0u; i < min(prev[0], 128u); ++i) {
        const uint id = prev[2u + i];
        if (id / 32u == tid) recent |= 1u << (id % 32u);
    }
    recent_bits[tid] = recent;
    top[tid] = 0ul;
    if (tid < D / 32u) pi_mask[tid] = p.pi_mask[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float bonus = float(D) * (0.25f * (1.0f - as_type<float>(prev[1])));
    const uint w = D / 32u;
    const ulong query_base = ulong(head) * gqa;
    device const uint* head_sketches = sketches + ulong(head) * p.capacity * w;
    for (uint first = 0u; first < blocks; first += 1792u) {
        const uint count = min(1792u, blocks - first);
        for (uint i = tid; i < count; i += 128u) scores[i] = D;
        for (uint qfirst = 0u; qfirst < gqa; qfirst += 16u) {
            const uint queries = min(16u, gqa - qfirst);
            t1_dyadic_sign_tile<Q, D>(q, pi_mask, query_base + qfirst, queries, lane, sg, signs, butterfly);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < count; i += 128u) {
                device const uint* key = head_sketches + (ulong(first) + i) * w;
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
        for (uint n = 0u; n < min(count, k); ++n) {
            const uint key = uint(best >> 32u);
            const uint hi = simd_max(key);
            const uint lo = simd_max(key == hi ? uint(best) : 0u);
            if (lane == 0u) winners[sg] = (ulong(hi) << 32u) | lo;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong winner = max(max(winners[0], winners[1]), max(winners[2], winners[3]));
            const uint idx = ~uint(winner);
            if (tid == 0u) {
                const ulong entry = (winner & 0xffffffff00000000ul) | ulong(~(first + idx));
                if (entry > top[k - 1u]) {
                    uint pos = k - 1u;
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
        for (uint i = 0u; i < k; ++i) {
            const uint id = ~uint(top[i]);
            uint pos = i;
            while (pos > 0u && id < ids[pos - 1u]) {
                ids[pos] = ids[pos - 1u];
                --pos;
            }
            ids[pos] = id;
        }
        t1_dyadic_record(prev, out, k, blocks, recent_bits);
    }
}
#define RX_T1_DYADIC_ROUTE(D, Q, S) \
template [[host_name("t1_tq4_dyadic_route_d" #D "_" #S)]] kernel void t1_tq4_dyadic_route<Q, D>( \
    device const Q*, device const uint*, device const uint*, device uint*, device const RxDyadicRoute&, uint, uint, uint, uint);
#define RX_T1_DYADIC_ROUTE_TYPES(D) \
    RX_T1_DYADIC_ROUTE(D, half, f16) \
    RX_T1_DYADIC_ROUTE(D, bfloat, bf16) \
    RX_T1_DYADIC_ROUTE(D, float, f32)
RX_T1_DYADIC_ROUTE_TYPES(64)
RX_T1_DYADIC_ROUTE_TYPES(128)
RX_T1_DYADIC_ROUTE_TYPES(256)
RX_T1_DYADIC_ROUTE_TYPES(512)
