RX_SEALED_ALL(t1_tq4_sealed_decode, false)

template <typename Q>
[[kernel]] void t1_tq4_sealed_merge(
    device const float* partial [[buffer(0)]], device typename Q::bits* y [[buffer(1)]],
    device const float* gate [[buffer(2)]], constant RxSealedAttn& p [[buffer(3)]],
    uint row [[thread_position_in_grid]]
) {
    float dense[512], rotated[512];
    float norm = 0.0f, m = 0.0f;
    bool bad = false;
    for (uint c = 0u; c < p.d; ++c) {
        dense[c] = 0.0f;
        rotated[c] = 0.0f;
    }
    for (uint i = 0u; i < p.splits; ++i) {
        const ulong src = (ulong(row) * p.splits + i) * (2ul + 2ul * p.d);
        const float l = partial[src + 1ul];
        if (!isfinite(l)) {
            bad = true;
            break;
        }
        if (l == 0.0f) continue;
        const float pm = partial[src];
        const float next = norm == 0.0f || pm > m ? pm : m;
        const float a = norm == 0.0f ? 0.0f : rx_exp(m - next);
        const float w = rx_exp(pm - next);
        for (uint c = 0u; c < p.d; ++c) {
            dense[c] = a * dense[c] + w * partial[src + 2ul + c];
            rotated[c] = a * rotated[c] + w * partial[src + 2ul + p.d + c];
        }
        norm = a * norm + w * l;
        m = next;
    }
    if (!bad) seal_rotate(rotated, p.d, p.layer, (row / p.tq) / (p.h / p.hkv), true);
    for (uint c = 0u; c < p.d; ++c) {
        const ulong dst = ulong(row) * p.d + c;
        const float result = bad ? as_type<float>(CANONICAL_NAN_F32) : (dense[c] + rotated[c]) / norm;
        const typename Q::bits stored = Q::store(canon(result));
        if (p.gated != 0u) {
            const float g = 1.0f / (1.0f + rx_exp(-gate[dst]));
            y[dst] = Q::store(canon(Q::load(stored) * Q::load(Q::store(g))));
        } else {
            y[dst] = stored;
        }
    }
}

#define RX_SEALED_MERGE(Q, S) \
template [[host_name("t1_tq4_sealed_merge_" #S)]] kernel void t1_tq4_sealed_merge<Q>( \
    device const float*, device Q::bits*, device const float*, constant RxSealedAttn&, uint);

RX_SEALED_MERGE(RxF16, f16)
RX_SEALED_MERGE(RxBF16, bf16)
RX_SEALED_MERGE(RxF32, f32)
#undef RX_SEALED_MERGE
