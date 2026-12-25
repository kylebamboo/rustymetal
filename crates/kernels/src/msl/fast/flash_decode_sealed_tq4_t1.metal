// Sealed global KV. A SIMD group owns one query and holds two channels per lane
// per H64 group. All lanes participate in the dot and the H64 butterfly.

struct RxSealedAttn {
    uint h, tq, d, hkv, offset, sealed, layer;
    float scale;
    uint kb, vb, rel_width, capacity, mean_capacity, tile, gated, splits, split_rows, fresh_start;
};

constant uint T1_SEAL_C2[2] = {0x3d677c23u, 0x3e3fff2du};
constant uint T1_SEAL_C3[4] = {0x3cf99a82u, 0x3dc02b20u, 0x3e2a27e8u, 0x3e871fb9u};
constant uint T1_SEAL_C4[8] = {
    0x3c82689cu, 0x3d44f9cbu, 0x3da686c9u, 0x3dee909bu,
    0x3e1ea4ccu, 0x3e4ba0f2u, 0x3e817de8u, 0x3ea95e22u,
};

static inline float t1_seal_centroid(uint code, uint bits) {
    const uint n = 1u << (bits - 1u);
    const uint i = code >= n ? code - n : n - 1u - code;
    const uint v = bits == 4u ? T1_SEAL_C4[i] : (bits == 3u ? T1_SEAL_C3[i] : T1_SEAL_C2[i]);
    return as_type<float>(v ^ (code < n ? 0x80000000u : 0u));
}

template <typename Words>
static inline float2 t1_seal_codes(Words qs, uint col, uint bits, float scale) {
    const uint bit = col * bits;
    const uint w = bit / 32u;
    const uint shift = bit % 32u;
    uint code = qs[w] >> shift;
    if (shift + 2u * bits > 32u) code |= qs[w + 1u] << (32u - shift);
    const uint mask = (1u << bits) - 1u;
    return scale * float2(t1_seal_centroid(code & mask, bits), t1_seal_centroid((code >> bits) & mask, bits));
}

static inline ulong t1_seal_mask(uint layer, uint kv, uint group, bool value) {
    ulong z = (ulong(layer) << 32) | (ulong(kv) << 16) | (ulong(group) << 1) | ulong(value);
    z += 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

static inline float2 t1_seal_rotate(float2 x, uint lane, ulong mask, bool inverse) {
    const uint col = (lane & 15u) * 4u + (lane >> 4u) * 2u;
    const uint signs = uint(mask >> col);
    const uint2 flip = uint2(signs << 31u, (signs & 2u) << 30u);
    if (!inverse) x = as_type<float2>(as_type<uint2>(x) ^ flip);
    x = float2(x.x + x.y, x.x - x.y);
    float2 peer = simd_shuffle_xor(x, 16u);
    x = lane < 16u ? x + peer : peer - x;
    #pragma unroll
    for (uint step = 1u; step < 16u; step <<= 1u) {
        peer = simd_shuffle_xor(x, step);
        x = (lane & step) == 0u ? x + peer : peer - x;
    }
    x *= 0.125f;
    return inverse ? as_type<float2>(as_type<uint2>(x) ^ flip) : x;
}

template <typename T>
static inline float2 t1_seal_load(device const T* x, ulong at) {
    return float2(float(x[at]), float(x[at + 1ul]));
}

static inline bool t1_seal_finite(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) < 0x7f800000u;
}

static inline float t1_seal_exp(float x) {
    return fast::exp2(x * 1.4426950408889634f);
}

template <typename Q>
static inline void t1_seal_store(device Q* y, device const float* gate, ulong dst, float x, bool gated) {
    const Q rounded = t1_store_exact<Q>(x);
    y[dst] = gated
        ? t1_store_exact<Q>(float(rounded) * float(t1_store_exact<Q>(1.0f / (1.0f + t1_seal_exp(-gate[dst])))))
        : rounded;
}

template <typename Q, typename T, uint D, bool Prefill>
static inline void t1_sealed_attention(
    device const Q* q, device const T* ks, device const uint* kq, device const half* km,
    device const half* kmean, device const T* kt, device const T* vs, device const uint* vq,
    device const half* vm, device const half* vmean, device const T* vt, device const float* rel,
    device Q* y, constant RxSealedAttn& p, device float* partial, device const T* fresh_k,
    device const T* fresh_v, uint3 tg, uint sg, uint lane, threadgroup uint* keys,
    threadgroup float2* wide_queries, threadgroup float2* wide_dense
) {
    constexpr uint G = D / 64u;
    constexpr uint RT = D == 512u ? 2u : 4u;
    const uint slot = tg.x * RT + sg;
    const uint group = p.h / p.hkv;
    const bool active = slot < group * p.tq;
    const uint kv = tg.y;
    const uint pos = p.offset + slot % p.tq;
    const ulong row = (ulong(kv) * group + slot / p.tq) * p.tq + slot % p.tq;
    const uint channel = (lane & 15u) * 4u + (lane >> 4u) * 2u;

    // At D=512, stage rotated Q and keep the unrotated V sums in lane-private SRAM cells.
    float2 q_rot[D == 512u ? 1 : G], o_dense[D == 512u ? 1 : G], o_rot[G];
    const uint q_base = sg * (D / 2u);
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        const float2 q_unrot = active ? t1_seal_load(q, row * D + g * 64u + channel) : float2(0.0f);
        const float2 rot = t1_seal_rotate(q_unrot, lane, t1_seal_mask(p.layer, kv, g, false), false);
        if (D == 512u) wide_queries[q_base + lane + g * 32u] = rot;
        else q_rot[g] = rot;
        if (D == 512u) wide_dense[q_base + lane + g * 32u] = float2(0.0f);
        else o_dense[g] = float2(0.0f);
        o_rot[g] = float2(0.0f);
    }
    // Packed dots can read either lane half from the staged query.
    if (D == 512u) simdgroup_barrier(mem_flags::mem_threadgroup);
    float norm = p.rel_width != 0u && tg.z == 0u ? 1.0f : 0.0f;
    float m = 0.0f, mass = 0.0f, bias = 0.0f;
    bool bad = false;
    const ulong begin = Prefill || tg.z == 0u ? 0ul : 16ul + ulong(tg.z) * p.split_rows;
    const ulong end = Prefill || p.splits == 1u ? ulong(p.offset) + p.tq
        : min(ulong(p.offset) + p.tq, 16ul + (ulong(tg.z) + 1ul) * p.split_rows);
    const uint kw = D * p.kb / 32u;
    const uint vw = D * p.vb / 32u;

    for (ulong block = begin; block < end; ) {
        const bool packed = block >= 16ul && block < 16ul + p.sealed;
        const ulong stop = min(end, block + (block == 0ul ? 16ul : 64ul));
        const ulong mean = packed ? (ulong(kv) * p.mean_capacity + (block - 16ul) / 64ul) * D : 0ul;
        if (Prefill && packed) {
            const uint items = uint(stop - block) * kw;
            const ulong src = (ulong(kv) * p.capacity + block - 16ul) * kw;
            for (uint i = sg * 32u + lane; i < items; i += RT * 32u) keys[i] = kq[src + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const bool raw = packed && p.fresh_start != 0u && block >= p.fresh_start && ulong(pos) + 1ul < stop;
        const bool use_packed = packed && !raw;
        if (active && block <= pos && !bad) {
            if (use_packed) {
                float2 acc(0.0f);
                #pragma unroll
                for (uint g = 0; g < G; ++g) {
                    acc += t1_seal_load(q, row * D + g * 64u + channel) * t1_seal_load(kmean, mean + g * 64u + channel);
                }
                bias = simd_sum(acc.x + acc.y);
                mass = 0.0f;
            }
            for (ulong j = block; j < stop && j <= pos; ++j) {
                const ulong packed_row = use_packed ? ulong(kv) * p.capacity + j - 16ul : 0ul;
                const bool sink = j < 16ul;
                const ulong raw_rows = 16ul + p.sealed - p.fresh_start;
                const ulong dense_row = raw ? ulong(kv) * raw_rows + j - p.fresh_start
                    : (sink ? ulong(kv) * 16ul + j : ulong(kv) * 80ul + j - 16ul - p.sealed);
                float2 acc(0.0f);
                #pragma unroll
                for (uint g = 0; g < G; ++g) {
                    const uint c = g * 64u + channel;
                    if (use_packed) {
                        const uint peer = D == 512u ? lane ^ (uint(j & 1ul) * 16u) : lane;
                        const uint packed_col = g * 64u + (peer & 15u) * 4u + (peer >> 4u) * 2u;
                        const float scale = float(km[packed_row * G + g]);
                        const float2 key = Prefill ? t1_seal_codes(keys + (j - block) * kw, packed_col, p.kb, scale)
                            : t1_seal_codes(kq + packed_row * kw, packed_col, p.kb, scale);
                        acc += (D == 512u ? wide_queries[q_base + peer + g * 32u] : q_rot[g]) * key;
                    } else {
                        acc += t1_seal_load(q, row * D + c) * t1_seal_load(raw ? fresh_k : (sink ? ks : kt), dense_row * D + c);
                    }
                }
                float score = p.scale * (simd_sum(acc.x + acc.y) + (use_packed ? bias : 0.0f));
                if (p.rel_width != 0u) score += rel[row * p.rel_width + min(pos - uint(j), p.rel_width - 1u)];
                bad = !t1_seal_finite(score);
                if (bad) break;
                const float next = norm == 0.0f ? score : max(score, m);
                const float a = norm == 0.0f ? 0.0f : t1_seal_exp(m - next);
                const float w = t1_seal_exp(score - next);
                norm = norm * a + w;
                m = next;
                if (use_packed) mass = mass * a + w;
                if (D == 512u) {
                    // Stream the lane-private cells without unrolling them into registers.
                    const bool last = j + 1ul == stop || j == pos;
                    #pragma clang loop unroll(disable)
                    for (uint g = 0u; g < G; ++g) {
                        const uint c = g * 64u + channel;
                        const uint cell = q_base + lane + g * 32u;
                        float2 dense = wide_dense[cell] * a;
                        if (use_packed) {
                            if (last) dense += mass * t1_seal_load(vmean, mean + c);
                        } else {
                            dense += w * t1_seal_load(raw ? fresh_v : (sink ? vs : vt), dense_row * D + c);
                        }
                        wide_dense[cell] = dense;
                    }
                }
                #pragma unroll
                for (uint g = 0; g < G; ++g) {
                    const uint c = g * 64u + channel;
                    if (D != 512u) o_dense[g] *= a;
                    o_rot[g] *= a;
                    if (use_packed) {
                        const float scale = float(vm[packed_row * G + g]);
                        o_rot[g] += w * t1_seal_codes(vq + packed_row * vw, c, p.vb, scale);
                        if (D != 512u && (j + 1ul == stop || j == pos)) {
                            o_dense[g] += mass * t1_seal_load(vmean, mean + c);
                        }
                    } else if (D != 512u) {
                        o_dense[g] += w * t1_seal_load(raw ? fresh_v : (sink ? vs : vt), dense_row * D + c);
                    }
                }
            }
        }

        if (Prefill && packed) threadgroup_barrier(mem_flags::mem_threadgroup);
        block = stop;
    }
    if (!active) return;
    if (!Prefill && p.splits > 1u) {
        const ulong dst = (row * p.splits + tg.z) * (2ul + 2ul * D);
        if (lane == 0u) {
            partial[dst] = m;
            partial[dst + 1ul] = bad ? as_type<float>(0x7fc00000u) : norm;
        }
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            const ulong at = dst + 2ul + g * 64u + channel;
            const float2 dense = D == 512u ? wide_dense[q_base + lane + g * 32u] : o_dense[g];
            partial[at] = dense.x;
            partial[at + 1ul] = dense.y;
            partial[at + D] = o_rot[g].x;
            partial[at + D + 1ul] = o_rot[g].y;
        }
    } else {
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            const float2 rot = t1_seal_rotate(o_rot[g], lane, t1_seal_mask(p.layer, kv, g, true), true);
            const float2 dense = D == 512u ? wide_dense[q_base + lane + g * 32u] : o_dense[g];
            const float2 out = bad ? float2(as_type<float>(0x7fc00000u)) : (dense + rot) / norm;
            const ulong dst = row * D + g * 64u + channel;
            t1_seal_store(y, rel, dst, out.x, p.gated != 0u);
            t1_seal_store(y, rel, dst + 1ul, out.y, p.gated != 0u);
        }
    }
}

#define RX_T1_SEALED_ATTN(NAME, D, Q, T, S, PREFILL) \
[[kernel, max_total_threads_per_threadgroup(D == 512 ? 64 : 128)]] void NAME##_d##D##_##S( \
    device const Q* q [[buffer(0)]], device const T* ks [[buffer(1)]], \
    device const uint* kq [[buffer(2)]], device const half* km [[buffer(3)]], \
    device const half* kmean [[buffer(4)]], device const T* kt [[buffer(5)]], \
    device const T* vs [[buffer(6)]], device const uint* vq [[buffer(7)]], \
    device const half* vm [[buffer(8)]], device const half* vmean [[buffer(9)]], \
    device const T* vt [[buffer(10)]], device const float* rel [[buffer(11)]], \
    device Q* y [[buffer(12)]], constant RxSealedAttn& p [[buffer(13)]], \
    device float* part [[buffer(14)]], device const T* fresh_k [[buffer(15)]], \
    device const T* fresh_v [[buffer(16)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint keys[PREFILL ? 8 * D : 1]; \
    threadgroup float2 wide_queries[D == 512 ? D : 1]; \
    threadgroup float2 wide_dense[D == 512 ? D : 1]; \
    t1_sealed_attention<Q, T, D, PREFILL>(q, ks, kq, km, kmean, kt, vs, vq, vm, vmean, vt, rel, y, p, part, fresh_k, fresh_v, tg, sg, lane, keys, wide_queries, wide_dense); \
}

#define RX_T1_SEALED_WIDTH(NAME, D, PREFILL) \
    RX_T1_SEALED_ATTN(NAME, D, half, half, f16, PREFILL) \
    RX_T1_SEALED_ATTN(NAME, D, bfloat, bfloat, bf16, PREFILL) \
    RX_T1_SEALED_ATTN(NAME, D, float, half, f32_kvf16, PREFILL) \
    RX_T1_SEALED_ATTN(NAME, D, float, bfloat, f32_kvbf16, PREFILL)

#define RX_T1_SEALED_ALL(NAME, PREFILL) \
    RX_T1_SEALED_WIDTH(NAME, 64, PREFILL) \
    RX_T1_SEALED_WIDTH(NAME, 128, PREFILL) \
    RX_T1_SEALED_WIDTH(NAME, 256, PREFILL) \
    RX_T1_SEALED_WIDTH(NAME, 512, PREFILL)

RX_T1_SEALED_ALL(t1_tq4_sealed_decode, false)

template <typename Q, uint D>
[[kernel, max_total_threads_per_threadgroup(D == 512 ? 64 : 128)]] void t1_tq4_sealed_merge(
    device const float* partial [[buffer(0)]], device Q* y [[buffer(1)]],
    device const float* gate [[buffer(2)]], constant RxSealedAttn& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint RT = D == 512u ? 2u : 4u;
    constexpr uint G = D / 64u;
    const ulong row = ulong(tg) * RT + sg;
    if (row >= ulong(p.h) * p.tq) return;
    const uint channel = (lane & 15u) * 4u + (lane >> 4u) * 2u;
    const uint kv = uint(row / p.tq) / (p.h / p.hkv);
    float2 dense[G], rotated[G];
    #pragma unroll
    for (uint g = 0; g < G; ++g) dense[g] = rotated[g] = float2(0.0f);
    float norm = 0.0f, m = 0.0f;
    bool bad = false;
    for (uint i = 0u; i < p.splits; ++i) {
        const ulong src = (row * p.splits + i) * (2ul + 2ul * D);
        const float l = partial[src + 1ul];
        if (!t1_seal_finite(l)) {
            bad = true;
            break;
        }
        if (l == 0.0f) continue;
        const float pm = partial[src];
        const float next = norm == 0.0f ? pm : max(pm, m);
        const float a = norm == 0.0f ? 0.0f : t1_seal_exp(m - next);
        const float w = t1_seal_exp(pm - next);
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            const ulong at = src + 2ul + g * 64u + channel;
            dense[g] = a * dense[g] + w * t1_seal_load(partial, at);
            rotated[g] = a * rotated[g] + w * t1_seal_load(partial, at + D);
        }
        norm = a * norm + w * l;
        m = next;
    }
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        const float2 rot = t1_seal_rotate(rotated[g], lane, t1_seal_mask(p.layer, kv, g, true), true);
        const float2 out = bad ? float2(as_type<float>(0x7fc00000u)) : (dense[g] + rot) / norm;
        const ulong dst = row * D + g * 64u + channel;
        t1_seal_store(y, gate, dst, out.x, p.gated != 0u);
        t1_seal_store(y, gate, dst + 1ul, out.y, p.gated != 0u);
    }
}

#define RX_T1_SEALED_MERGE(D, Q, S) \
template [[host_name("t1_tq4_sealed_merge_d" #D "_" #S)]] kernel void t1_tq4_sealed_merge<Q, D>( \
    device const float*, device Q*, device const float*, constant RxSealedAttn&, uint, uint, uint);

#define RX_T1_SEALED_MERGES(D) \
    RX_T1_SEALED_MERGE(D, half, f16) \
    RX_T1_SEALED_MERGE(D, bfloat, bf16) \
    RX_T1_SEALED_MERGE(D, float, f32)

RX_T1_SEALED_MERGES(64)
RX_T1_SEALED_MERGES(128)
RX_T1_SEALED_MERGES(256)
RX_T1_SEALED_MERGES(512)
