// Sealed Block-H64 global KV. T2 safe arithmetic for CPU parity in all entry points.

struct RxSealDims { uint h, n, d; };
struct RxSealEncode { uint h, n, d, layer, is_v, bits; };
struct RxSealedAttn {
    uint h, tq, d, hkv, offset, sealed, layer;
    float scale;
    uint kb, vb, rel_width, capacity, mean_capacity, tile, gated, splits, split_rows, fresh_start;
};

constant uint SEAL_C2[2] = {0x3d677c23u, 0x3e3fff2du};
constant uint SEAL_T2[1] = {0x3df9de36u};
constant uint SEAL_C3[4] = {0x3cf99a82u, 0x3dc02b20u, 0x3e2a27e8u, 0x3e871fb9u};
constant uint SEAL_T3[3] = {0x3d7e91c0u, 0x3e051ebcu, 0x3e5c33adu};

static inline float seal_centroid(uint q, uint bits) {
    if (bits == 4u) return as_type<float>(TQ4_C_BITS[q]);
    const uint n = 1u << (bits - 1u);
    const uint i = q >= n ? q - n : n - 1u - q;
    const uint pos = bits == 2u ? SEAL_C2[i] : SEAL_C3[i];
    return as_type<float>(pos ^ (q >= n ? 0u : 0x80000000u));
}

static inline uint seal_quantize(float x, uint bits) {
    if (bits == 4u) return tq4_quantize_scalar(x);
    const float a = fabs(x);
    const uint n = 1u << (bits - 1u);
    uint idx = 0u;
    for (uint i = 0u; i < n - 1u; ++i) {
        const uint threshold = bits == 2u ? SEAL_T2[i] : SEAL_T3[i];
        idx += uint(a >= as_type<float>(threshold));
    }
    return x < 0.0f ? n - 1u - idx : n + idx;
}

template <typename T>
[[kernel]] void kv_tq4_seal_mean(
    device const typename T::bits* x [[buffer(0)]],
    device ushort* y [[buffer(1)]],
    constant RxSealDims& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= ulong(p.h) * (p.n / 64u) * p.d) return;
    const uint col = i % p.d;
    const ulong base = ulong(i / p.d) * 64ul * p.d + col;
    float sum = 0.0f;
    for (uint j = 0u; j < 64u; ++j) sum += T::load(x[base + ulong(j) * p.d]);
    const float mean = sum * 0.015625f;
    const ushort rounded = RxF16::store(mean);
    y[i] = isfinite(RxF16::load(rounded)) ? rounded : TQ4_CANONICAL_NAN_F16;
}

template <typename T>
[[kernel]] void kv_tq4_seal_encode(
    device const typename T::bits* x [[buffer(0)]],
    device const ushort* mean [[buffer(1)]],
    device uint* qs [[buffer(2)]],
    device ushort* meta [[buffer(3)]],
    constant RxSealEncode& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lt [[thread_position_in_threadgroup]]
) {
    const uint groups = p.d / 64u;
    const ulong i = ulong(tg) * 4ul + (lt >> 4u);
    if (i >= ulong(p.h) * p.n * groups) return;
    const uint sub = lt & 15u;
    const uint lane_base = lt & 16u;
    const ulong row = i / groups;
    const uint block = uint(i % groups);
    const uint head = uint(row / p.n);
    const uint token = uint(row % p.n);
    const ulong xi = i * 64ul + sub * 4u;
    const ulong mi = (ulong(head) * (p.n / 64u) + token / 64u) * p.d + block * 64u + sub * 4u;
    float4 delta;
    for (uint c = 0u; c < 4u; ++c) delta[c] = T::load(x[xi + c]) - RxF16::load(mean[mi + c]);
    const ulong mask = tq4_sign_mask(p.layer, head, block, p.is_v);
    const float4 rx = tq4_h64_forward(delta, mask, sub);
    const float sq = tq4_sub_sum16(tq4_pairwise_dot4(rx, rx));
    ushort scale = 0u;
    uint codes = 0u;
    if (!isfinite(sq)) {
        scale = TQ4_CANONICAL_NAN_F16;
    } else if (sq > TQ4_ZERO_NORM_EPS) {
        const float inv_norm = 1.0f / sqrt(sq);
        uint4 q;
        float4 c;
        for (uint z = 0u; z < 4u; ++z) {
            q[z] = seal_quantize(rx[z] * inv_norm, p.bits);
            c[z] = seal_centroid(q[z], p.bits);
        }
        const float num = tq4_sub_sum16(tq4_pairwise_dot4(rx, c));
        const float den = tq4_sub_sum16(tq4_pairwise_dot4(c, c));
        if (den > TQ4_ZERO_NORM_EPS && num != 0.0f) {
            scale = RxF16::store(num / den);
            if (isfinite(RxF16::load(scale))) {
                codes = q[0] | (q[1] << p.bits) | (q[2] << (2u * p.bits)) | (q[3] << (3u * p.bits));
            } else {
                scale = TQ4_CANONICAL_NAN_F16;
            }
        }
    }
    const uint words = 2u * p.bits;
    uint word = 0u;
    for (uint l = 0u; l < 16u; ++l) {
        const uint part = simd_shuffle(codes, lane_base + l);
        const int shift = int(l * 4u * p.bits) - int(sub * 32u);
        if (shift >= 0 && shift < 32) word |= part << uint(shift);
        if (shift < 0 && shift > -32) word |= part >> uint(-shift);
    }
    if (sub < words) qs[i * words + sub] = word;
    if (sub == 0u) meta[i] = scale;
}

static inline float seal_sign(float x, ulong mask, uint j) {
    return as_type<float>(as_type<uint>(x) ^ (uint((mask >> j) & 1ul) << 31u));
}

static inline void seal_rotate(thread float* x, uint d, uint layer, uint head, bool inverse) {
    for (uint k = 0u; k < d; k += 64u) {
        const ulong mask = tq4_sign_mask(layer, head, k / 64u, uint(inverse));
        if (!inverse) {
            for (uint c = 0u; c < 64u; ++c) x[k + c] = seal_sign(x[k + c], mask, c);
        }
        for (uint step = 1u; step < 64u; step *= 2u) {
            for (uint c = 0u; c < 64u; ++c) {
                if ((c & step) == 0u) {
                    const float a = x[k + c];
                    const float b = x[k + c + step];
                    x[k + c] = a + b;
                    x[k + c + step] = a - b;
                }
            }
        }
        for (uint c = 0u; c < 64u; ++c) {
            const float v = x[k + c] * 0.125f;
            x[k + c] = inverse ? seal_sign(v, mask, c) : v;
        }
    }
}

template <typename Words>
static inline float seal_decode(Words qs, ushort meta, ulong bit, uint bits) {
    const uint shift = uint(bit % 32ul);
    const ulong w = bit / 32ul;
    uint code = qs[w] >> shift;
    if (shift + bits > 32u) code |= qs[w + 1ul] << (32u - shift);
    code &= (1u << bits) - 1u;
    return canon(RxF16::load(meta) * seal_centroid(code, bits));
}

// One threadgroup owns an MQ tile. All lanes cooperate to read each KV row once.
// Active query lanes use a deterministic left-fold score. Inactive lanes still load.
template <typename Q, typename T, bool PREFILL>
static inline void sealed_attend_tile(
    device const typename Q::bits* q, device const typename T::bits* ks,
    device const uint* kq, device const ushort* km, device const ushort* kmean,
    device const typename T::bits* kt, device const typename T::bits* vs,
    device const uint* vq, device const ushort* vm, device const ushort* vmean,
    device const typename T::bits* vt, device const float* rel, device typename Q::bits* y,
    constant RxSealedAttn& p, uint3 tg, uint lane, device float* partial,
    device const typename T::bits* fresh_k, device const typename T::bits* fresh_v,
    threadgroup float* key, threadgroup float* value, threadgroup uint* packed_key,
    threadgroup float* raw_key, threadgroup float* raw_value
) {
    const uint count = p.h / p.hkv * p.tq;
    const uint tile_base = tg.x * p.tile;
    const uint i = tile_base + lane;
    const uint kv = tg.y;
    const bool active = lane < p.tile && i < count;
    const uint qr = i % p.tq;
    const uint pos = p.offset + qr;
    const ulong qrow = (ulong(kv * (p.h / p.hkv) + i / p.tq) * p.tq + qr);
    uint max_pos = p.offset;
    for (uint z = 0u; z < p.tile && tile_base + z < count; ++z) {
        const uint candidate = p.offset + (tile_base + z) % p.tq;
        max_pos = candidate > max_pos ? candidate : max_pos;
    }
    float rotated_q[512];
    float dense[512];
    float rotated[512];
    float norm = p.rel_width != 0u && tg.z == 0u ? 1.0f : 0.0f;
    float current_max = 0.0f, bias = 0.0f, block_mass = 0.0f;
    bool bad = false;
    if (active) {
        for (uint c = 0u; c < p.d; ++c) {
            rotated_q[c] = Q::load(q[qrow * p.d + c]);
            dense[c] = 0.0f;
            rotated[c] = 0.0f;
        }
        seal_rotate(rotated_q, p.d, p.layer, kv, false);
    }
    const uint start = tg.z == 0u ? 0u : 16u + tg.z * p.split_rows;
    const uint last = p.splits == 1u ? max_pos : min(max_pos, 15u + (tg.z + 1u) * p.split_rows);
    for (uint j = start; j <= last; ++j) {
        const bool packed = j >= 16u && j < 16u + p.sealed;
        const bool sink = j < 16u;
        const uint block = packed ? (j - 16u) / 64u : 0u;
        const bool has_raw = packed && p.fresh_start != 0u && j >= p.fresh_start;
        const bool use_raw = has_raw && pos + 1u < 16u + (block + 1u) * 64u;
        const ulong mean = (ulong(kv) * p.mean_capacity + block) * p.d;
        if (PREFILL && packed && ((j - 16u) % 64u == 0u)) {
            const uint words = 64u * p.d * p.kb / 32u;
            const ulong block_start = (ulong(kv) * p.capacity + j - 16u) * p.d * p.kb / 32ul;
            for (uint word = lane; word < words; word += 32u) packed_key[word] = kq[block_start + word];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint c = lane; c < p.d; c += 32u) {
            if (packed) {
                const ulong row = ulong(kv) * p.capacity + j - 16u;
                const ulong mi = row * (p.d / 64u) + c / 64u;
                const ulong bit = (row * p.d + c);
                if (PREFILL) {
                    const uint local_channel = ((j - 16u) % 64u) * p.d + c;
                    key[c] = seal_decode(packed_key, km[mi], ulong(local_channel) * p.kb, p.kb);
                } else {
                    key[c] = seal_decode(kq, km[mi], bit * p.kb, p.kb);
                }
                value[c] = seal_decode(vq, vm[mi], bit * p.vb, p.vb);
                if (has_raw) {
                    const uint fresh_rows = 16u + p.sealed - p.fresh_start;
                    const ulong at = (ulong(kv) * fresh_rows + j - p.fresh_start) * p.d + c;
                    raw_key[c] = T::load(fresh_k[at]);
                    raw_value[c] = T::load(fresh_v[at]);
                }
            } else if (sink) {
                const ulong at = (ulong(kv) * 16ul + j) * p.d + c;
                key[c] = T::load(ks[at]);
                value[c] = T::load(vs[at]);
            } else {
                const ulong at = (ulong(kv) * 80ul + j - 16u - p.sealed) * p.d + c;
                key[c] = T::load(kt[at]);
                value[c] = T::load(vt[at]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && j <= pos && !bad) {
            const bool use_packed = packed && !use_raw;
            if (use_packed && ((j - 16u) % 64u == 0u)) {
                bias = 0.0f;
                for (uint c = 0u; c < p.d; ++c) bias += Q::load(q[qrow * p.d + c]) * RxF16::load(kmean[mean + c]);
                block_mass = 0.0f;
            }
            float dot = 0.0f;
            for (uint c = 0u; c < p.d; ++c) {
                const float x = use_packed ? rotated_q[c] : Q::load(q[qrow * p.d + c]);
                dot += x * (use_raw ? raw_key[c] : key[c]);
            }
            float score = p.scale * (use_packed ? dot + bias : dot);
            if (p.rel_width != 0u) score += rel[qrow * p.rel_width + min(pos - j, p.rel_width - 1u)];
            bad = !isfinite(score);
            if (!bad) {
                const float next = norm == 0.0f || score > current_max ? score : current_max;
                const float a = norm == 0.0f ? 0.0f : rx_exp(current_max - next);
                const float w = rx_exp(score - next);
                norm = norm * a + w;
                current_max = next;
                for (uint c = 0u; c < p.d; ++c) {
                    dense[c] *= a;
                    rotated[c] *= a;
                    if (use_packed) rotated[c] += w * value[c];
                    else dense[c] += w * (use_raw ? raw_value[c] : value[c]);
                }
                if (use_packed) {
                    block_mass = block_mass * a + w;
                    if ((j + 1u - 16u) % 64u == 0u || j == pos) {
                        for (uint c = 0u; c < p.d; ++c) dense[c] += block_mass * RxF16::load(vmean[mean + c]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    if (p.splits > 1u) {
        const ulong dst = (qrow * p.splits + tg.z) * (2ul + 2ul * p.d);
        partial[dst] = current_max;
        partial[dst + 1ul] = bad ? as_type<float>(CANONICAL_NAN_F32) : norm;
        for (uint c = 0u; c < p.d; ++c) {
            partial[dst + 2ul + c] = dense[c];
            partial[dst + 2ul + p.d + c] = rotated[c];
        }
        return;
    }
    if (!bad) seal_rotate(rotated, p.d, p.layer, kv, true);
    for (uint c = 0u; c < p.d; ++c) {
        const float result = bad ? as_type<float>(CANONICAL_NAN_F32) : (dense[c] + rotated[c]) / norm;
        const ulong dest = qrow * p.d + c;
        const typename Q::bits stored = Q::store(canon(result));
        if (p.gated != 0u) {
            const float g = 1.0f / (1.0f + rx_exp(-rel[dest]));
            y[dest] = Q::store(canon(Q::load(stored) * Q::load(Q::store(g))));
        } else {
            y[dest] = stored;
        }
    }
}

#define RX_SEALED_ATTN(NAME, Q, T, S, PREFILL) \
kernel void NAME##_##S( \
    device const Q::bits* q [[buffer(0)]], device const T::bits* ks [[buffer(1)]], \
    device const uint* kq [[buffer(2)]], device const ushort* km [[buffer(3)]], \
    device const ushort* kmean [[buffer(4)]], device const T::bits* kt [[buffer(5)]], \
    device const T::bits* vs [[buffer(6)]], device const uint* vq [[buffer(7)]], \
    device const ushort* vm [[buffer(8)]], device const ushort* vmean [[buffer(9)]], \
    device const T::bits* vt [[buffer(10)]], device const float* rel [[buffer(11)]], \
    device Q::bits* y [[buffer(12)]], constant RxSealedAttn& p [[buffer(13)]], \
    device float* part [[buffer(14)]], device const T::bits* fresh_k [[buffer(15)]], \
    device const T::bits* fresh_v [[buffer(16)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint3 local_id [[thread_position_in_threadgroup]]) { \
    threadgroup float key[512], value[512], raw_key[512], raw_value[512]; \
    threadgroup uint packed_key[PREFILL ? 4096 : 1]; \
    sealed_attend_tile<Q,T,PREFILL>(q, ks, kq, km, kmean, kt, vs, vq, vm, vmean, vt, rel, y, p, tg, local_id.x, part, fresh_k, fresh_v, key, value, packed_key, raw_key, raw_value); \
}

#define RX_SEALED_ALL(NAME, PREFILL) \
    RX_SEALED_ATTN(NAME, RxF16, RxF16, f16, PREFILL) \
    RX_SEALED_ATTN(NAME, RxBF16, RxBF16, bf16, PREFILL) \
    RX_SEALED_ATTN(NAME, RxF32, RxF16, f32_kvf16, PREFILL) \
    RX_SEALED_ATTN(NAME, RxF32, RxBF16, f32_kvbf16, PREFILL)

#define RX_SEAL_CODEC(T, S) \
template [[host_name("kv_tq4_seal_mean_" #S)]] kernel void kv_tq4_seal_mean<T>( \
    device const T::bits*, device ushort*, constant RxSealDims&, uint); \
template [[host_name("kv_tq4_seal_encode_" #S)]] kernel void kv_tq4_seal_encode<T>( \
    device const T::bits*, device const ushort*, device uint*, device ushort*, constant RxSealEncode&, uint, uint);

#ifndef RX_GENERATED
RX_SEAL_CODEC(RxF16, f16)
RX_SEAL_CODEC(RxBF16, bf16)
RX_SEALED_ALL(kv_tq4_sealed_attention, false)
#endif
