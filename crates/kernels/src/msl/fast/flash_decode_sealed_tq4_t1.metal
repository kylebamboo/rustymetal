// Shared helpers for sealed Block-H64 decode and prefill.

struct RxSealedAttn {
    uint h, tq, d, hkv, offset, sealed, layer;
    float scale;
    uint kb, vb, rel_width, capacity, mean_capacity, tile, gated, splits, split_rows, fresh_start;
    uint shared;
};

constant uint T1_SEAL_L2[] = {0xbe3fff2du, 0xbd677c23u, 0x3d677c23u, 0x3e3fff2du};
constant uint T1_SEAL_L3[] = {
    0xbe871fb9u, 0xbe2a27e8u, 0xbdc02b20u, 0xbcf99a82u,
    0x3cf99a82u, 0x3dc02b20u, 0x3e2a27e8u, 0x3e871fb9u,
};
constant uint T1_SEAL_L4[] = {
    0xbea95e22u, 0xbe817de8u, 0xbe4ba0f2u, 0xbe1ea4ccu,
    0xbdee909bu, 0xbda686c9u, 0xbd44f9cbu, 0xbc82689cu,
    0x3c82689cu, 0x3d44f9cbu, 0x3da686c9u, 0x3dee909bu,
    0x3e1ea4ccu, 0x3e4ba0f2u, 0x3e817de8u, 0x3ea95e22u,
};

static inline float4 t1_seal_codes(device const uint* qs, uint sub, uint bits) {
    if (bits == 4u) {
        const uint x = reinterpret_cast<device const ushort*>(qs)[sub];
        return as_type<float4>(uint4(T1_SEAL_L4[x & 15u], T1_SEAL_L4[(x >> 4u) & 15u],
            T1_SEAL_L4[(x >> 8u) & 15u], T1_SEAL_L4[x >> 12u]));
    }
    if (bits == 2u) {
        const uint x = reinterpret_cast<device const uchar*>(qs)[sub];
        return as_type<float4>(uint4(T1_SEAL_L2[x & 3u], T1_SEAL_L2[(x >> 2u) & 3u],
            T1_SEAL_L2[(x >> 4u) & 3u], T1_SEAL_L2[x >> 6u]));
    }
    const uint bit = sub * 12u;
    const uint word = bit / 32u, shift = bit % 32u;
    uint x = qs[word] >> shift;
    // The last four channels occupy bits 20..31 of word 5.
    if (shift > 20u) x |= qs[word + 1u] << (32u - shift);
    return as_type<float4>(uint4(T1_SEAL_L3[x & 7u], T1_SEAL_L3[(x >> 3u) & 7u],
        T1_SEAL_L3[(x >> 6u) & 7u], T1_SEAL_L3[(x >> 9u) & 7u]));
}

static inline ulong t1_seal_mask(uint layer, uint kv, uint group, bool value) {
    ulong z = (ulong(layer) << 32) | (ulong(kv) << 16) | (ulong(group) << 1) | ulong(value);
    z += 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

static inline float4 t1_seal_rotate(float4 x, uint sub, ulong mask, bool inverse) {
    const uint signs = uint(mask >> (4u * sub));
    const uint4 flip = (uint4(signs) >> uint4(0u, 1u, 2u, 3u)) << 31u;
    if (!inverse) x = as_type<float4>(as_type<uint4>(x) ^ flip);
    x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    x = float4(x.xy + x.zw, x.xy - x.zw);
    #pragma unroll
    for (uint step = 1u; step < 16u; step <<= 1u) {
        const float4 peer = simd_shuffle_xor(x, ushort(step));
        x = (sub & step) == 0u ? x + peer : peer - x;
    }
    x *= 0.125f;
    return inverse ? as_type<float4>(as_type<uint4>(x) ^ flip) : x;
}

template <typename T>
static inline float4 t1_seal_load4(device const T* x, ulong at) {
    // Packed vectors allow a contiguous view with a scalar-aligned base offset.
    return float4(*reinterpret_cast<device const packed_vec<T, 4>*>(x + at));
}

static inline uint t1_seal_groups(uint groups, uint shared) {
    return groups + (shared == 0u ? 0u : 2u * (shared - 1u));
}

static inline bool t1_seal_common(uint g, uint groups, uint shared) {
    return shared != 0u && g % max(groups / 2u, 1u) >= shared - 1u;
}

static inline uint t1_seal_kgroup(uint g, uint groups, uint shared) {
    if (shared <= 1u) return g;
    const uint half_groups = groups / 2u, rotary = shared - 1u;
    const uint side = uint(g >= half_groups), local = g - side * half_groups;
    return local < rotary ? local + side * rotary : local + rotary + side * (half_groups - rotary);
}

static inline uint t1_seal_vgroup(uint g, uint groups, uint shared) {
    if (shared == 0u) return g;
    if (t1_seal_common(g, groups, shared)) return t1_seal_kgroup(g, groups, shared);
    return groups + (g < groups / 2u ? g : g - groups / 2u + shared - 1u);
}

static inline float4 t1_seal_fold(float4 q, device const float* wk, uint g, uint sub, uint groups, uint shared) {
    return t1_seal_common(g, groups, shared) ? q * t1_seal_load4(wk, g * 64u + sub * 4u) : q;
}

static inline bool t1_seal_finite(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) < 0x7f800000u;
}

static inline float t1_seal_exp(float x) {
    return fast::exp2(x * 1.4426950408889634f);
}

static inline float t1_seal_alpha(float before, float after) {
    return before == after ? 1.0f : t1_seal_exp(before - after);
}

template <typename Q>
static inline void t1_seal_store(device Q* y, device const float* gate, ulong dst, float x, bool gated) {
    const Q rounded = t1_store_exact<Q>(x);
    y[dst] = gated
        ? t1_store_exact<Q>(float(rounded) * float(t1_store_exact<Q>(1.0f / (1.0f + t1_seal_exp(-gate[dst])))))
        : rounded;
}

static inline ulong t1_seal_dense_row(ulong j, uint kv, bool raw, constant RxSealedAttn& p) {
    if (raw) return ulong(kv) * (16ul + p.sealed - p.fresh_start) + j - p.fresh_start;
    if (j < 16ul) return ulong(kv) * 16ul + j;
    return ulong(kv) * 80ul + j - 16ul - p.sealed;
}

static inline ulong t1_seal_dense_row(ulong j, uint kv, bool raw, device const RxSealedAttn& p) {
    if (raw) return ulong(kv) * (16ul + p.sealed - p.fresh_start) + j - p.fresh_start;
    if (j < 16ul) return ulong(kv) * 16ul + j;
    return ulong(kv) * 80ul + j - 16ul - p.sealed;
}

static inline ulong t1_seal_block_stop(ulong block) {
    return block + (block == 0ul ? 16ul : 64ul);
}

template <uint D>
static inline float t1_seal_sum(float x) {
    if (D != 64u) return simd_sum(x);
    #pragma unroll
    for (ushort step = 1; step < 16; step <<= 1) x += simd_shuffle_xor(x, step);
    return x;
}

template <typename Q, typename T, uint D, uint RT>
static inline void t1_sealed_decode(
    device const Q* q, device const T* ks, device const uint* kq, device const half* km,
    device const half* kmean, device const T* kt, device const T* vs, device const uint* vq,
    device const half* vm, device const half* vmean, device const T* vt, device const float* rel,
    device Q* y, device const RxSealedAttn& p, device float* partial, device const T* fresh_k,
    device const T* fresh_v, device const float* wk, uint3 tg, uint sg, uint lane, threadgroup float4* queries,
    threadgroup float4* dense, threadgroup float4* rotated, threadgroup float* scores,
    threadgroup float4* stats, threadgroup float2* scales
) {
    constexpr uint G = D / 64u, V4 = D == 64u ? 1u : D / 128u;
    constexpr uint workers = D == 64u ? 8u : 4u, cols = D / 4u;
    const uint half_sg = lane >> 4u, sub = lane & 15u;
    const uint worker = sg + (D == 64u ? half_sg * 4u : 0u);
    const uint kv = tg.y, slots = p.h / p.hkv * p.tq;
    const uint slot0 = tg.x * RT, nr = min(RT, slots - slot0);
    const ulong row0 = ulong(kv) * slots + slot0;
    const ulong begin = tg.z == 0u ? 0ul : 16ul + ulong(tg.z) * p.split_rows;
    ulong end = p.splits == 1u ? ulong(p.offset) + p.tq
        : min(ulong(p.offset) + p.tq, 16ul + (ulong(tg.z) + 1ul) * p.split_rows);
    ulong tile_stop = p.offset;
    for (uint r = 0; r < nr; ++r) tile_stop = max(tile_stop, ulong(p.offset) + (slot0 + r) % p.tq + 1ul);
    end = min(end, tile_stop);
    const uint packed_groups = t1_seal_groups(G, p.shared), packed_dim = packed_groups * 64u;
    if (sg < nr && lane == 0u) stats[sg] = float4(0.0f, p.rel_width != 0u && tg.z == 0u ? 1.0f : 0.0f, 0.0f, 0.0f);
    for (uint r = 0; r < nr; ++r) {
        #pragma unroll
        for (uint i = 0; i < V4; ++i) {
            const uint g = D == 64u ? 0u : 2u * i + half_sg, c = g * 16u + sub;
            if (worker == 0u) {
                const float4 qr = t1_seal_load4(q, (row0 + r) * D + c * 4u);
                queries[r * cols + c] = t1_seal_rotate(t1_seal_fold(qr, wk, g, sub, G, p.shared),
                    sub, t1_seal_mask(p.layer, kv, t1_seal_kgroup(g, G, p.shared), false), false);
            }
            const uint cell = (worker * RT + r) * cols + c;
            dense[cell] = rotated[cell] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ulong block = begin; block < end; ) {
        const bool packed = block >= 16ul && block < 16ul + p.sealed;
        const bool fresh = packed && p.fresh_start != 0u && block >= p.fresh_start;
        const bool sink = block == 0ul;
        const ulong stop = t1_seal_block_stop(block);
        const uint count = uint(min(end, stop) - block);
        const ulong mean = packed ? (ulong(kv) * p.mean_capacity + (block - 16ul) / 64ul) * packed_dim : 0ul;
        for (uint pass = 0; pass < (fresh ? 2u : 1u); ++pass) {
            const bool raw = fresh && pass == 0u, use_packed = packed && !raw;
            const auto pos = [&](uint r) { return ulong(p.offset) + (slot0 + r) % p.tq; };
            const auto enabled = [&](uint r) { return block <= pos(r) && (!fresh || raw == (pos(r) + 1ul < stop)); };
            bool any = false;
            float bias[RT];
            #pragma unroll
            for (uint r = 0; r < RT; ++r) {
                bias[r] = 0.0f;
                if (r < nr && enabled(r)) {
                    any = true;
                    if (use_packed) {
                        float f = 0.0f;
                        #pragma clang loop unroll(disable)
                        for (uint i = 0; i < V4; ++i) {
                            const uint g = D == 64u ? 0u : 2u * i + half_sg, c = g * 64u + sub * 4u;
                            const float4 qr = t1_seal_load4(q, (row0 + r) * D + c);
                            const uint kg = t1_seal_kgroup(g, G, p.shared);
                            f += dot(t1_seal_fold(qr, wk, g, sub, G, p.shared),
                                t1_seal_load4(kmean, mean + kg * 64u + sub * 4u));
                        }
                        bias[r] = t1_seal_sum<D>(f);
                    }
                }
            }
            if (!any) continue;
            // The key-parallel workers publish one score per visible key and query.
            for (uint j0 = 0; j0 < count; j0 += workers) {
                const uint k = j0 + worker;
                const ulong j = block + k;
                float d[RT] = {};
                #pragma clang loop unroll(disable)
                for (uint i = 0; i < V4; ++i) {
                    const uint g = D == 64u ? 0u : 2u * i + half_sg, c = g * 64u + sub * 4u;
                    float4 key(0.0f);
                    float sk = 1.0f;
                    if (k < count && use_packed) {
                        const ulong row = ulong(kv) * p.capacity + j - 16ul;
                        const ulong cell = row * packed_groups + t1_seal_kgroup(g, G, p.shared);
                        key = t1_seal_codes(kq + cell * (2u * p.kb), sub, p.kb);
                        sk = float(km[cell]);
                    } else if (k < count) {
                        const ulong row = t1_seal_dense_row(j, kv, raw, p);
                        key = t1_seal_load4(raw ? fresh_k : (sink ? ks : kt), row * D + c);
                    }
                    #pragma unroll
                    for (uint r = 0; r < RT; ++r) {
                        if (r < nr && enabled(r)) {
                            const float4 qr = use_packed ? queries[r * cols + c / 4u] : t1_seal_load4(q, (row0 + r) * D + c);
                            d[r] += sk * dot(qr, key);
                        }
                    }
                }
                #pragma unroll
                for (uint r = 0; r < RT; ++r) {
                    float score = p.scale * (t1_seal_sum<D>(d[r]) + bias[r]);
                    if (r < nr && sub == 0u && (D == 64u || half_sg == 0u) && k < count) {
                        if (j <= pos(r) && enabled(r)) {
                            if (p.rel_width != 0u) score += rel[(row0 + r) * p.rel_width + min(pos(r) - j, ulong(p.rel_width - 1u))];
                            scores[r * 64u + k] = score;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < nr && enabled(sg)) {
                const uint len = uint(min(ulong(count), pos(sg) + 1ul - block));
                const bool v0 = lane < len, v1 = lane + 32u < len;
                const float x = v0 ? scores[sg * 64u + lane] : 0.0f;
                const float yv = v1 ? scores[sg * 64u + lane + 32u] : 0.0f;
                float4 st = stats[sg];
                const bool bad = simd_any((v0 && !t1_seal_finite(x)) || (v1 && !t1_seal_finite(yv))) || st.z != 0.0f;
                const float low = -3.402823466e+38f;
                const float peak = simd_max(max(v0 ? x : low, v1 ? yv : low));
                const float next = st.y == 0.0f ? peak : max(st.x, peak);
                const float a = st.y == 0.0f ? 0.0f : t1_seal_alpha(st.x, next);
                const float wx = !bad && v0 ? t1_seal_alpha(x, next) : 0.0f;
                const float wy = !bad && v1 ? t1_seal_alpha(yv, next) : 0.0f;
                if (v0) scores[sg * 64u + lane] = wx;
                if (v1) scores[sg * 64u + lane + 32u] = wy;
                const float mass = simd_sum(wx + wy);
                if (lane == 0u) {
                    stats[sg] = float4(next, st.y * a + mass, float(bad), 0.0f);
                    scales[sg] = float2(a, mass);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < nr; ++r) {
                if (!enabled(r) || stats[r].z != 0.0f) continue;
                const float2 sc = scales[r];
                #pragma clang loop unroll(disable)
                for (uint i = 0; i < V4; ++i) {
                    const uint g = D == 64u ? 0u : 2u * i + half_sg, c = g * 64u + sub * 4u;
                    const uint cell = (worker * RT + r) * cols + c / 4u;
                    if (sc.x != 1.0f) {
                        dense[cell] *= sc.x;
                        rotated[cell] *= sc.x;
                    }
                    if (use_packed && worker == 0u) {
                        const uint vg = t1_seal_vgroup(g, G, p.shared);
                        dense[cell] += sc.y * t1_seal_load4(vmean, mean + vg * 64u + sub * 4u);
                    }
                }
            }
            // V is decoded once for every visible key and shared across the active rows.
            for (uint k = worker; k < count; k += workers) {
                const ulong j = block + k;
                #pragma clang loop unroll(disable)
                for (uint i = 0; i < V4; ++i) {
                    const uint g = D == 64u ? 0u : 2u * i + half_sg, c = g * 64u + sub * 4u;
                    float4 val;
                    float sv = 1.0f;
                    if (use_packed) {
                        const ulong row = ulong(kv) * p.capacity + j - 16ul;
                        const ulong cell = row * packed_groups + t1_seal_vgroup(g, G, p.shared);
                        val = t1_seal_codes(vq + cell * (2u * p.vb), sub, p.vb);
                        sv = float(vm[cell]);
                    } else {
                        const ulong row = t1_seal_dense_row(j, kv, raw, p);
                        val = t1_seal_load4(raw ? fresh_v : (sink ? vs : vt), row * D + c);
                    }
                    #pragma unroll
                    for (uint r = 0; r < RT; ++r) {
                        if (r < nr && j <= pos(r) && enabled(r) && stats[r].z == 0.0f) {
                            threadgroup float4* dst = use_packed ? rotated : dense;
                            const uint cell = (worker * RT + r) * cols + c / 4u;
                            dst[cell] += (scores[r * 64u + k] * sv) * val;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        block = stop;
    }
    if (worker == 0u) {
        for (uint r = 0; r < nr; ++r) {
            const float4 st = stats[r];
            const ulong row = row0 + r, dst = (row * p.splits + tg.z) * (2ul + 2ul * D);
            if (lane == 0u && p.splits > 1u) {
                partial[dst] = st.x;
                partial[dst + 1ul] = st.z != 0.0f ? as_type<float>(0x7fc00000u) : st.y;
            }
            #pragma unroll
            for (uint i = 0; i < V4; ++i) {
                const uint g = D == 64u ? 0u : 2u * i + half_sg, c = g * 64u + sub * 4u;
                float4 od(0.0f), orot(0.0f);
                for (uint w = 0; w < workers; ++w) {
                    const uint cell = (w * RT + r) * cols + c / 4u;
                    od += dense[cell];
                    orot += rotated[cell];
                }
                if (p.splits > 1u) {
                    *reinterpret_cast<device packed_float4*>(partial + dst + 2ul + c) = packed_float4(od);
                    *reinterpret_cast<device packed_float4*>(partial + dst + 2ul + D + c) = packed_float4(orot);
                } else {
                    const uint vg = t1_seal_vgroup(g, G, p.shared);
                    const float4 unr = t1_seal_rotate(orot, sub, t1_seal_mask(p.layer, kv, vg, p.shared == 0u), true);
                    const float4 out = st.z != 0.0f ? float4(as_type<float>(0x7fc00000u)) : (od + unr) / st.y;
                    #pragma unroll
                    for (uint e = 0; e < 4u; ++e) t1_seal_store(y, rel, row * D + c + e, out[e], p.gated != 0u);
                }
            }
        }
    }
}

#define RX_T1_SEALED_ARGS(Q, T) \
    device const Q* q [[buffer(0)]], device const T* ks [[buffer(1)]], \
    device const uint* kq [[buffer(2)]], device const half* km [[buffer(3)]], \
    device const half* kmean [[buffer(4)]], device const T* kt [[buffer(5)]], \
    device const T* vs [[buffer(6)]], device const uint* vq [[buffer(7)]], \
    device const half* vm [[buffer(8)]], device const half* vmean [[buffer(9)]], \
    device const T* vt [[buffer(10)]], device const float* rel [[buffer(11)]], \
    device Q* y [[buffer(12)]], constant RxSealedAttn& p [[buffer(13)]], \
    device float* part [[buffer(14)]], device const T* fresh_k [[buffer(15)]], \
    device const T* fresh_v [[buffer(16)]], device const float* wk [[buffer(17)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

#define RX_T1_SEALED_WIDTH(NAME, D) \
    NAME(D, half, half, f16) \
    NAME(D, bfloat, bfloat, bf16) \
    NAME(D, float, half, f32_kvf16) \
    NAME(D, float, bfloat, f32_kvbf16)

#define RX_T1_SEALED_ALL(NAME) \
    RX_T1_SEALED_WIDTH(NAME, 64) \
    RX_T1_SEALED_WIDTH(NAME, 128) \
    RX_T1_SEALED_WIDTH(NAME, 256) \
    RX_T1_SEALED_WIDTH(NAME, 512)

#define RX_T1_SEALED_DECODE_ARGS(Q, T) \
    device const Q* q [[buffer(0)]], device const T* ks [[buffer(1)]], \
    device const uint* kq [[buffer(2)]], device const half* km [[buffer(3)]], \
    device const half* kmean [[buffer(4)]], device const T* kt [[buffer(5)]], \
    device const T* vs [[buffer(6)]], device const uint* vq [[buffer(7)]], \
    device const half* vm [[buffer(8)]], device const half* vmean [[buffer(9)]], \
    device const T* vt [[buffer(10)]], device const float* rel [[buffer(11)]], \
    device Q* y [[buffer(12)]], device const RxSealedAttn& p [[buffer(13)]], \
    device float* part [[buffer(14)]], device const T* fresh_k [[buffer(15)]], \
    device const T* fresh_v [[buffer(16)]], device const float* wk [[buffer(17)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// The D=512 two-row schedule spills on the target GPU. Keep its single-row
// specialization in sync with select_sealed_dispatch.
#define RX_T1_SEALED_DECODE(D, Q, T, S) \
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_sealed_decode_d##D##_##S(RX_T1_SEALED_DECODE_ARGS(Q, T)) { \
    constexpr uint RT = D == 512 ? 1u : D == 256 ? 2u : 4u; \
    constexpr uint W = D == 64 ? 8u : 4u; \
    threadgroup float4 queries[RT * D / 4], dense[W * RT * D / 4], rotated[W * RT * D / 4]; \
    threadgroup float scores[RT * 64]; \
    threadgroup float4 stats[RT]; \
    threadgroup float2 scales[RT]; \
    t1_sealed_decode<Q, T, D, RT>(q, ks, kq, km, kmean, kt, vs, vq, vm, vmean, vt, rel, y, p, part, fresh_k, fresh_v, wk, tg, sg, lane, queries, dense, rotated, scores, stats, scales); \
}
RX_T1_SEALED_ALL(RX_T1_SEALED_DECODE)

// Single-token (p.tq == 1) D=128 f32/bf16 sealed decode with <= 6 KiB static SRAM.
// Simdgroup pairs (0,1) and (2,3) split packed-V keys across two queries each (rot0, rot1)
// so live register state stays spill-free across the K-dot and softmax phases.
[[kernel, max_total_threads_per_threadgroup(128)]]
void t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense(RX_T1_SEALED_DECODE_ARGS(float, bfloat)) {
    threadgroup float4 scratch[192], dense[4 * 32];
    threadgroup float4 stats[4];
    threadgroup float2 scales[4];
    threadgroup float bias[4];
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(scratch + 128);
    const uint half_sg = lane >> 4u, sub = lane & 15u;
    const uint kv = tg.y, slots = p.h / p.hkv;
    const uint slot0 = tg.x * 4u, nr = min(4u, slots - slot0);
    const ulong row0 = ulong(kv) * slots + slot0;
    const ulong begin = tg.z == 0u ? 0ul : 16ul + ulong(tg.z) * p.split_rows;
    const ulong pos = ulong(p.offset);
    const ulong end = p.splits == 1u ? pos + 1ul : min(pos + 1ul, 16ul + (ulong(tg.z) + 1ul) * p.split_rows);
    const uint packed_groups = t1_seal_groups(2u, p.shared), packed_dim = packed_groups * 64u;
    const uint kg = t1_seal_kgroup(half_sg, 2u, p.shared);
    const uint vg = t1_seal_vgroup(half_sg, 2u, p.shared);
    const uint qbase = sg & 2u;
    float4 rot0(0.0f), rot1(0.0f);
    dense[sg * 32u + lane] = float4(0.0f);
    if (sg < nr) {
        if (lane == 0u) stats[sg] = float4(0.0f, p.rel_width != 0u && tg.z == 0u ? 1.0f : 0.0f, 0.0f, 0.0f);
        const float4 qr = t1_seal_load4(q, (row0 + sg) * 128ul + lane * 4u);
        scratch[sg * 32u + lane] = t1_seal_rotate(
            t1_seal_fold(qr, wk, half_sg, sub, 2u, p.shared),
            sub, t1_seal_mask(p.layer, kv, kg, false), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ulong block = begin; block < end; ) {
        const bool packed = block >= 16ul && block < 16ul + p.sealed;
        const bool fresh = packed && p.fresh_start != 0u && block >= p.fresh_start;
        const bool sink = block == 0ul;
        const ulong stop = t1_seal_block_stop(block);
        const uint count = uint(min(end, stop) - block);
        const bool raw = fresh && (pos + 1ul < stop);
        const bool use_packed = packed && !raw;
        const ulong mean = packed ? (ulong(kv) * p.mean_capacity + (block - 16ul) / 64ul) * packed_dim : 0ul;
        if (use_packed) {
            if (sg < nr) {
                const float4 qr = t1_seal_load4(q, (row0 + sg) * 128ul + lane * 4u);
                const float b = simd_sum(dot(
                    t1_seal_fold(qr, wk, half_sg, sub, 2u, p.shared),
                    t1_seal_load4(kmean, mean + kg * 64u + sub * 4u)));
                if (lane == 0u) bias[sg] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(disable)
        for (uint k = sg; k < count; k += 4u) {
            const ulong j = block + k;
            float4 key;
            float sk = 1.0f;
            if (use_packed) {
                const ulong row = ulong(kv) * p.capacity + j - 16ul;
                const ulong cell = row * packed_groups + kg;
                key = t1_seal_codes(kq + cell * (2u * p.kb), sub, p.kb);
                sk = float(km[cell]);
            } else {
                const ulong row = t1_seal_dense_row(j, kv, raw, p);
                key = t1_seal_load4(raw ? fresh_k : (sink ? ks : kt), row * 128ul + lane * 4u);
            }
            #pragma clang loop unroll(disable)
            for (uint r = 0u; r < nr; ++r) {
                const float4 qr = use_packed ? scratch[r * 32u + lane] : t1_seal_load4(q, (row0 + r) * 128ul + lane * 4u);
                float score = p.scale * (simd_sum(sk * dot(qr, key)) + (use_packed ? bias[r] : 0.0f));
                if (lane == 0u) {
                    if (p.rel_width != 0u) score += rel[(row0 + r) * p.rel_width + min(pos - j, ulong(p.rel_width - 1u))];
                    scores[r * 64u + k] = score;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < nr) {
            const bool v0 = lane < count, v1 = lane + 32u < count;
            const float x = v0 ? scores[sg * 64u + lane] : 0.0f;
            const float yv = v1 ? scores[sg * 64u + lane + 32u] : 0.0f;
            const float4 st = stats[sg];
            const bool bad = simd_any((v0 && !t1_seal_finite(x)) || (v1 && !t1_seal_finite(yv))) || st.z != 0.0f;
            const float low = -3.402823466e+38f;
            const float peak = simd_max(max(v0 ? x : low, v1 ? yv : low));
            const float next = st.y == 0.0f ? peak : max(st.x, peak);
            const float a = st.y == 0.0f ? 0.0f : t1_seal_alpha(st.x, next);
            const float wx = !bad && v0 ? t1_seal_alpha(x, next) : 0.0f;
            const float wy = !bad && v1 ? t1_seal_alpha(yv, next) : 0.0f;
            if (v0) scores[sg * 64u + lane] = wx;
            if (v1) scores[sg * 64u + lane + 32u] = wy;
            const float mass = simd_sum(wx + wy);
            if (lane == 0u) {
                stats[sg] = float4(next, st.y * a + mass, float(bad), 0.0f);
                scales[sg] = float2(a, mass);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool a0 = qbase < nr && stats[qbase].z == 0.0f;
        const bool a1 = (qbase + 1u) < nr && stats[qbase + 1u].z == 0.0f;
        if (a0 && scales[qbase].x != 1.0f) rot0 *= scales[qbase].x;
        if (a1 && scales[qbase + 1u].x != 1.0f) rot1 *= scales[qbase + 1u].x;
        if (sg < nr && stats[sg].z == 0.0f) {
            const uint cell = sg * 32u + lane;
            const float2 sc = scales[sg];
            float4 acc = dense[cell];
            if (sc.x != 1.0f) acc *= sc.x;
            if (use_packed) {
                acc += sc.y * t1_seal_load4(vmean, mean + vg * 64u + sub * 4u);
            } else {
                device const bfloat* values = raw ? fresh_v : (sink ? vs : vt);
                #pragma clang loop unroll(disable)
                for (uint k = 0u; k < count; ++k) {
                    const ulong row = t1_seal_dense_row(block + k, kv, raw, p);
                    const float4 val = t1_seal_load4(values, row * 128ul + lane * 4u);
                    acc += scores[sg * 64u + k] * val;
                }
            }
            dense[cell] = acc;
        }
        if (use_packed && (a0 || a1)) {
            #pragma clang loop unroll(disable)
            for (uint k = sg & 1u; k < count; k += 2u) {
                const ulong row = ulong(kv) * p.capacity + block + k - 16ul;
                const ulong cell = row * packed_groups + vg;
                const float4 val = t1_seal_codes(vq + cell * (2u * p.vb), sub, p.vb);
                const float sv = float(vm[cell]);
                if (a0) rot0 += (scores[qbase * 64u + k] * sv) * val;
                if (a1) rot1 += (scores[(qbase + 1u) * 64u + k] * sv) * val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        block = stop;
    }
    scratch[(sg ^ 1u) * 32u + lane] = (sg & 1u) == 0u ? rot1 : rot0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < nr) {
        const float4 st = stats[sg];
        const ulong row = row0 + sg, dst = (row * p.splits + tg.z) * (2ul + 2ul * 128ul);
        if (lane == 0u && p.splits > 1u) {
            part[dst] = st.x;
            part[dst + 1ul] = st.z != 0.0f ? as_type<float>(0x7fc00000u) : st.y;
        }
        const float4 od = dense[sg * 32u + lane];
        const float4 orot = ((sg & 1u) == 0u ? rot0 : rot1) + scratch[sg * 32u + lane];
        if (p.splits > 1u) {
            *reinterpret_cast<device packed_float4*>(part + dst + 2ul + lane * 4u) = packed_float4(od);
            *reinterpret_cast<device packed_float4*>(part + dst + 2ul + 128ul + lane * 4u) = packed_float4(orot);
        } else {
            const float4 unr = t1_seal_rotate(orot, sub, t1_seal_mask(p.layer, kv, vg, p.shared == 0u), true);
            const float4 out = st.z != 0.0f ? float4(as_type<float>(0x7fc00000u)) : (od + unr) / st.y;
            #pragma unroll
            for (uint e = 0; e < 4u; ++e) t1_seal_store(y, rel, row * 128ul + lane * 4u + e, out[e], p.gated != 0u);
        }
    }
}

template <typename Q, uint D>
[[kernel, max_total_threads_per_threadgroup(128)]] void t1_tq4_sealed_merge(
    device const float* partial [[buffer(0)]], device Q* y [[buffer(1)]],
    device const float* gate [[buffer(2)]], constant RxSealedAttn& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint G = D / 64u, V4 = D == 64u ? 1u : D / 128u;
    const ulong row = ulong(tg) * 4u + sg;
    if (row >= ulong(p.h) * p.tq) return;
    const uint kv = uint(row / p.tq) / (p.h / p.hkv);
    const uint sub = lane & 15u, col = sub * 4u, half_sg = lane >> 4u;
    float4 dense[V4], rotated[V4];
    #pragma unroll
    for (uint i = 0; i < V4; ++i) dense[i] = rotated[i] = float4(0.0f);
    float norm = 0.0f, m = 0.0f;
    bool bad = false;
    for (uint split = 0; split < p.splits; ++split) {
        const ulong src = (row * p.splits + split) * (2ul + 2ul * D);
        const float l = partial[src + 1ul];
        if (!t1_seal_finite(l)) {
            bad = true;
            break;
        }
        if (l == 0.0f) continue;
        const float pm = partial[src];
        const float next = norm == 0.0f ? pm : max(pm, m);
        const float a = norm == 0.0f ? 0.0f : t1_seal_alpha(m, next);
        const float w = t1_seal_alpha(pm, next);
        #pragma unroll
        for (uint i = 0; i < V4; ++i) {
            const uint g = G == 1u ? 0u : 2u * i + half_sg;
            const ulong at = src + 2ul + g * 64u + col;
            if (a != 1.0f) {
                dense[i] *= a;
                rotated[i] *= a;
            }
            dense[i] += w * t1_seal_load4(partial, at);
            rotated[i] += w * t1_seal_load4(partial, at + D);
        }
        norm = a * norm + w * l;
        m = next;
    }
    #pragma unroll
    for (uint i = 0; i < V4; ++i) {
        const uint g = G == 1u ? 0u : 2u * i + half_sg;
        const uint vg = t1_seal_vgroup(g, G, p.shared);
        const float4 rot = t1_seal_rotate(rotated[i], sub, t1_seal_mask(p.layer, kv, vg, p.shared == 0u), true);
        const float4 out = bad ? float4(as_type<float>(0x7fc00000u)) : (dense[i] + rot) / norm;
        if (G != 1u || half_sg == 0u) {
            #pragma unroll
            for (uint e = 0; e < 4u; ++e) t1_seal_store(y, gate, row * D + g * 64u + col + e, out[e], p.gated != 0u);
        }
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
