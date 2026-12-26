// Dense paged split-K decode. Each simdgroup keeps its logical stride-four
// key order across physical page boundaries, including odd block sizes.
struct T1PagedAttnParams {
    uint b, h, hkv, tq, d, num_blocks, block_size, max_blocks, splits;
    float scale;
    uint vec4;
};

static inline ulong t1_paged_row(uint phys, uint kv_h, uint in_blk, constant T1PagedAttnParams& P) {
    return ((ulong(phys) * P.hkv + kv_h) * P.block_size + in_blk) * P.d;
}

static inline bool t1_paged_nan(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}

template <typename T, uint N>
static inline float t1_paged_load_dot(device const T* src, thread const float (&q)[N], uint lane, bool vec4) {
    float s = 0.0f;
    if (N >= 4u && vec4) {
        auto src4 = reinterpret_cast<device const vec<T, 4>*>(src);
        _Pragma("unroll") for (uint i = 0; i < N / 4u; ++i) {
            s += dot(float4(q[4u*i], q[4u*i+1u], q[4u*i+2u], q[4u*i+3u]), float4(src4[lane + 32u*i]));
        }
    } else {
        _Pragma("unroll") for (uint i = 0; i < N; ++i) {
            s = fma(q[i], t1_to_f32(src[lane + 32u*i]), s);
        }
    }
    return s;
}

template <typename QT, typename KVT, uint D>
[[kernel]] void t1_flash_decode_paged(
    device const QT* Q [[buffer(0)]],
    device const KVT* K [[buffer(1)]],
    device const KVT* V [[buffer(2)]],
    device const uint* Blocks [[buffer(3)]],
    device const uint* SeqLens [[buffer(4)]],
    device const uint* Offsets [[buffer(5)]],
    device QT* O [[buffer(6)]],
    constant T1PagedAttnParams& P [[buffer(7)]],
    device float* Partials [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint N = D / 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f;
    const float qnan = as_type<float>(0x7fc00000u);
    const uint row = tg.y, sp = tg.x;
    if (sp >= P.splits || row >= P.b * P.h * P.tq) return;
    const uint bh = row / P.tq, qi = row % P.tq;
    const uint b = bh / P.h, kv_h = (bh % P.h) / (P.h / P.hkv);
    const uint end = uint(min(ulong(SeqLens[b]), ulong(Offsets[b]) + qi + 1ul));
    const uint chunk = (end + P.splits - 1u) / P.splits;
    const uint lo = sp * chunk;
    const uint hi = min(end, lo + chunk);
    const ulong out_base = ulong(row) * D;
    const bool vec4 = N >= 4u && P.vec4 != 0u;
    device const uint* table = Blocks + ulong(b) * P.max_blocks;

    float q[N], o[N];
    if (vec4) {
        auto qptr = reinterpret_cast<device const vec<QT, 4>*>(Q + out_base);
        _Pragma("unroll") for (uint i = 0; i < N / 4u; ++i) {
            const float4 v = float4(qptr[lane + 32u*i]);
            _Pragma("unroll") for (uint e = 0; e < 4u; ++e) q[4u*i+e] = v[e];
        }
    } else {
        _Pragma("unroll") for (uint i = 0; i < N; ++i) q[i] = t1_to_f32(Q[out_base + lane + 32u*i]);
    }
    _Pragma("unroll") for (uint i = 0; i < N; ++i) o[i] = 0.0f;
    float m = NEG_LARGE, l = 0.0f;
    bool has_key = false, has_nan = false;

    uint key = lo + sg;
    if (key < hi) {
        uint block = key / P.block_size;
        uint within = key % P.block_size;
        while (key < hi) {
            if (block >= P.max_blocks) break;
            const uint phys = table[block];
            if (phys >= P.num_blocks) break;
            const uint span = min(P.block_size - within, hi - key);
            const ulong base = t1_paged_row(phys, kv_h, within, P);
            for (uint i = 0; i < span; i += 4u) {
                const ulong addr = base + ulong(i) * D;
                const float dot_v = t1_paged_load_dot(K + addr, q, lane, vec4);
                const bool d_nan = simd_any(t1_paged_nan(dot_v));
                const float score = simd_sum(dot_v) * P.scale;
                if (d_nan || (as_type<uint>(score) & 0x7fffffffu) >= 0x7f800000u) {
                    has_nan = true;
                    continue;
                }
                const float next = has_key ? max(m, score) : score;
                const float a = has_key ? fast::exp2((m - next) * LOG2E) : 0.0f;
                const float p = fast::exp2((score - next) * LOG2E);
                m = next;
                l = l * a + p;
                has_key = true;
                if (vec4) {
                    auto src = reinterpret_cast<device const vec<KVT, 4>*>(V + addr);
                    _Pragma("unroll") for (uint j = 0; j < N / 4u; ++j) {
                        const float4 v = float4(src[lane + 32u*j]);
                        _Pragma("unroll") for (uint e = 0; e < 4u; ++e) {
                            o[4u*j+e] = fma(p, v[e], o[4u*j+e] * a);
                        }
                    }
                } else {
                    _Pragma("unroll") for (uint j = 0; j < N; ++j) {
                        o[j] = fma(p, t1_to_f32(V[addr + lane + 32u*j]), o[j] * a);
                    }
                }
            }
            const uint advance = (span + 3u) & ~3u;
            key += advance;
            // Advancing by up to three positions past a boundary can skip
            // multiple physical pages when the block size is smaller than four.
            const ulong next_within = ulong(within) + advance;
            block += uint(next_within / P.block_size);
            within = uint(next_within % P.block_size);
        }
    }

    threadgroup uint flags[4];
    threadgroup float ms[4], ls[4], os[4][D];
    if (lane == 0u) {
        flags[sg] = (has_key ? 1u : 0u) | (has_nan ? 2u : 0u);
        ms[sg] = m;
        ls[sg] = l;
    }
    _Pragma("unroll") for (uint i = 0; i < N; ++i) {
        const uint col = vec4 ? lane * 4u + (i / 4u) * 128u + i % 4u : lane + i * 32u;
        os[sg][col] = o[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    uint seen = 0u;
    float top = NEG_LARGE, sum = 0.0f, weights[4];
    _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
        seen |= flags[s];
        if ((flags[s] & 1u) != 0u) top = max(top, ms[s]);
    }
    _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
        weights[s] = (flags[s] & 1u) != 0u ? fast::exp2((ms[s] - top) * LOG2E) : 0.0f;
        sum += ls[s] * weights[s];
    }
    const bool bad = (seen & 2u) != 0u || t1_paged_nan(sum);
    const ulong part = (ulong(row) * P.splits + sp) * (D + 2u);
    if (P.splits != 1u && lane == 0u) {
        Partials[part] = bad ? qnan : top;
        Partials[part + 1ul] = bad ? qnan : sum;
    }
    _Pragma("unroll") for (uint i = 0; i < N; ++i) {
        const uint col = lane + 32u*i;
        float value = 0.0f;
        _Pragma("unroll") for (uint s = 0; s < 4u; ++s) {
            if ((flags[s] & 1u) != 0u) value = fma(weights[s], os[s][col], value);
        }
        if (P.splits == 1u) {
            O[out_base + col] = t1_store_exact<QT>(bad || seen == 0u ? qnan : value / sum);
        } else {
            Partials[part + 2ul + col] = value;
        }
    }
}

#define RX_T1_PAGED_DECODE(D, TAG, Q, K) \
    RX_INSTANTIATE("t1_attn_flash_decode_paged_d" #D "_" #TAG, t1_flash_decode_paged, Q, K, D)
#define RX_T1_PAGED_DECODE_ALL(D) \
    RX_T1_PAGED_DECODE(D, f32, float, float) \
    RX_T1_PAGED_DECODE(D, f16, half, half) \
    RX_T1_PAGED_DECODE(D, bf16, bfloat, bfloat) \
    RX_T1_PAGED_DECODE(D, f32_kvf16, float, half) \
    RX_T1_PAGED_DECODE(D, f32_kvbf16, float, bfloat)
RX_T1_PAGED_DECODE_ALL(64)
RX_T1_PAGED_DECODE_ALL(128)
RX_T1_PAGED_DECODE_ALL(256)
RX_T1_PAGED_DECODE_ALL(512)

kernel void t1_attn_paged_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0u) y[0] = sizeof(T1PagedAttnParams);
}
