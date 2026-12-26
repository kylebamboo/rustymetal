// DeepSeek V4.1 CSA2: eight query heads share each staged K=V tile.
struct T1Csa2Params {
    uint h, tq, d, raw_rows, comp_rows, picks, offset, raw_start, window, splits;
    float scale;
};

constant uint CSA2_BG = 8;
constant uint CSA2_STRIDE = 520;
constant uint CSA2_THREADS = 256;
constant uint CSA2_NEG_INF = 0xff800000u;
constant uint CSA2_NAN = 0x7fc00000u;

inline bool t1_csa2_bad(float x) {
    const uint b = as_type<uint>(x);
    return b == 0x7f800000u || (b & 0x7fffffffu) > 0x7f800000u;
}

// The source tag keeps invalid/sentinel indices out of both the load and the softmax.
inline uint t1_csa2_row(device const uint* ids, constant T1Csa2Params& p,
                        uint token, uint start, uint raw_count, uint slot, uint end) {
    if (slot >= end) return 0xffffffffu;
    if (slot < raw_count) return start + slot;
    const uint id = ids[ulong(token) * p.picks + slot - raw_count];
    return id < p.comp_rows ? (id | 0x80000000u) : 0xffffffffu;
}

template <typename T, bool WIDE>
[[kernel]] void t1_attn_csa2(
    device const T* q [[buffer(0)]], device const T* raw [[buffer(1)]],
    device const float* sinks [[buffer(2)]], device const T* comp [[buffer(3)]],
    device const uint* ids [[buffer(4)]], device T* out [[buffer(5)]],
    device float* partial [[buffer(6)]], constant T1Csa2Params& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    // Full F32 tiles hold eight KVs and stream eight Q channels at a time. The
    // 16-bit path stages all Q channels and sixteen KVs. P uses F32 for both.
    constexpr uint BK = WIDE ? 8u : 16u;
    constexpr uint QS = WIDE ? 8u : CSA2_STRIDE;
    constexpr uint SCORE_PARTS = 8u / (BK / 8u);
    threadgroup T KVs[BK][CSA2_STRIDE];
    threadgroup T Qs[8][QS];
    threadgroup T Qparts[WIDE ? 8u : 1u][WIDE ? 64u : 1u];
    threadgroup float scores[8][64];
    threadgroup float weights[8][BK];
    threadgroup float alpha[8];
    threadgroup uint rows[BK];

    const uint head_base = tg.y * CSA2_BG;
    const uint head = head_base + sg;
    const uint token = tg.x;
    const uint raw_end = min(p.raw_rows, max(p.offset + token + 1u, p.raw_start) - p.raw_start);
    const uint abs_end = p.offset + token + 1u;
    const uint abs_start = abs_end - min(abs_end, p.window);
    const uint start = min(raw_end, max(abs_start, p.raw_start) - p.raw_start);
    const uint raw_count = raw_end - start;
    const uint slots = raw_count + p.picks;
    const uint chunk = (slots + p.splits - 1u) / p.splits;
    const uint lo = tg.z * chunk;
    const uint end = min(lo + chunk, slots);

    if (!WIDE) {
        for (uint i = tid; i < CSA2_BG * p.d; i += CSA2_THREADS) {
            const uint h = head_base + i / p.d;
            Qs[i / p.d][i % p.d] = h < p.h ? q[(ulong(token) * p.h + h) * p.d + i % p.d] : T(0);
        }
    }

    float acc[16] = {};
    const float sink = p.splits == 1u && head < p.h ? sinks[head] : as_type<float>(CSA2_NEG_INF);
    float m = sink;
    float l = p.splits == 1u ? 1.0f : 0.0f;
    bool bad = t1_csa2_bad(sink);
    bool seen = false;
    for (uint key = lo; key < end; key += BK) {
        if (tid < BK) rows[tid] = t1_csa2_row(ids, p, token, start, raw_count, key + tid, end);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * p.d; i += CSA2_THREADS) {
            const uint row = rows[i / p.d];
            const uint d = i % p.d;
            T value = T(0);
            if (row != 0xffffffffu) {
                value = (row & 0x80000000u) != 0u ? comp[ulong(row & 0x7fffffffu) * p.d + d]
                                                 : raw[ulong(row) * p.d + d];
            }
            KVs[i / p.d][d] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto score = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint part = sg % SCORE_PARTS;
        const uint key_part = sg / SCORE_PARTS;
        for (uint d = part * 8u; d < p.d; d += SCORE_PARTS * 8u) {
            simdgroup_matrix<T, 8, 8> mq, mk;
            if (WIDE) {
                for (uint i = lane; i < 64u; i += 32u) {
                    const uint h = head_base + i / 8u;
                    Qparts[sg][i] = h < p.h ? q[(ulong(token) * p.h + h) * p.d + d + i % 8u] : T(0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(mq, &Qparts[sg][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                simdgroup_load(mq, &Qs[0][d], QS);
            }
            simdgroup_load(mk, &KVs[key_part * 8u][d], CSA2_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(score, mq, mk, score);
        }
        simdgroup_store(score, &scores[sg][0], 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0u) {
            float logits[BK];
            float next_m = bad ? as_type<float>(CSA2_NEG_INF) : m;
            for (uint k = 0; k < BK; ++k) {
                float dot = 0.0f;
                for (uint i = 0; i < SCORE_PARTS; ++i) dot += scores[(k / 8u) * SCORE_PARTS + i][sg * 8u + k % 8u];
                const float logit = dot * p.scale;
                const bool valid = rows[k] != 0xffffffffu;
                seen |= valid;
                bad |= valid && t1_csa2_bad(logit);
                logits[k] = valid && !t1_csa2_bad(logit) ? logit : as_type<float>(CSA2_NEG_INF);
                next_m = max(next_m, logits[k]);
            }
            const float a = as_type<uint>(m) == CSA2_NEG_INF || t1_csa2_bad(m) ? 0.0f : fast::exp(m - next_m);
            l *= a;
            for (uint k = 0; k < BK; ++k) {
                const float w = as_type<uint>(logits[k]) == CSA2_NEG_INF ? 0.0f : fast::exp(logits[k] - next_m);
                weights[sg][k] = w;
                l += w;
            }
            m = next_m;
            alpha[sg] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint i = 0; i < 16u; ++i) {
            const uint d = i * 32u + lane;
            if (d < p.d) {
                float value = alpha[sg] * acc[i];
                for (uint k = 0; k < BK; ++k) value = fma(weights[sg][k], float(KVs[k][d]), value);
                acc[i] = value;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (head >= p.h) return;
    const ulong row = ulong(token) * p.h + head;
    m = simd_broadcast_first(m);
    l = simd_broadcast_first(l);
    bad = simd_broadcast_first(uint(bad)) != 0u;
    seen = simd_broadcast_first(uint(seen)) != 0u;
    device float* dst = partial + (row * p.splits + tg.z) * (p.d + 3u);
    if (p.splits != 1u && lane == 0u) {
        dst[0] = bad ? as_type<float>(CSA2_NAN) : m;
        dst[1] = l;
        dst[2] = float(seen);
    }
    for (uint i = 0, d = lane; d < p.d; ++i, d += 32u) {
        if (p.splits != 1u) {
            dst[d + 3u] = acc[i];
        } else {
            out[row * p.d + d] = t1_store_exact<T>(!seen ? 0.0f :
                (bad || l == 0.0f ? as_type<float>(CSA2_NAN) : acc[i] / l));
        }
    }
}

template <typename T>
[[kernel]] void t1_attn_csa2_reduce(
    device const float* partial [[buffer(0)]], device const float* sinks [[buffer(1)]],
    device T* out [[buffer(2)]], constant T1Csa2Params& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint d = tg.z * 32u + lane;
    if (d >= p.d) return;
    const ulong row = ulong(tg.x) * p.h + tg.y;
    const ulong stride = p.d + 3u;
    device const float* src = partial + row * p.splits * stride;
    const float sink = sinks[tg.y];
    bool bad = t1_csa2_bad(sink);
    bool seen = false;
    float m = bad ? as_type<float>(CSA2_NEG_INF) : sink;
    for (uint sp = 0; sp < p.splits; ++sp) {
        device const float* part = src + sp * stride;
        seen |= part[2] != 0.0f;
        const bool poison = t1_csa2_bad(part[0]);
        bad |= poison;
        if (!poison) m = max(m, part[0]);
    }
    float result = 0.0f;
    if (seen) {
        if (bad || as_type<uint>(m) == CSA2_NEG_INF) {
            result = as_type<float>(CSA2_NAN);
        } else {
            float denom = as_type<uint>(sink) == CSA2_NEG_INF ? 0.0f : fast::exp(sink - m);
            for (uint sp = 0; sp < p.splits; ++sp) {
                device const float* part = src + sp * stride;
                if (part[1] > 0.0f) {
                    const float weight = fast::exp(part[0] - m);
                    result = fma(weight, part[d + 3u], result);
                    denom = fma(weight, part[1], denom);
                }
            }
            result /= denom;
        }
    }
    out[row * p.d + d] = t1_store_exact<T>(result);
}

RX_INSTANTIATE("t1_attn_csa2_f32", t1_attn_csa2, float, true)
RX_INSTANTIATE("t1_attn_csa2_f16", t1_attn_csa2, half, false)
#ifdef RX_T1_BF16_SIMDGROUP
RX_INSTANTIATE("t1_attn_csa2_bf16", t1_attn_csa2, bfloat, false)
#endif
RX_INSTANTIATE("t1_attn_csa2_reduce_f32", t1_attn_csa2_reduce, float)
RX_INSTANTIATE("t1_attn_csa2_reduce_f16", t1_attn_csa2_reduce, half)
RX_INSTANTIATE("t1_attn_csa2_reduce_bf16", t1_attn_csa2_reduce, bfloat)
