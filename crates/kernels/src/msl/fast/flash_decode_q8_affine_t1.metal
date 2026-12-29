// One FP32 query lane owns four contiguous values from one affine group.
// Keep the key bias outside the dot and accumulate the value bias alongside the weighted codes.
static inline float4 t1_decode_affine_q8_128(
    device const float* q, device const uint* keys, device const uint* values,
    uint first, uint end, uint lane, float scale, thread float& m, thread float& l
) {
    constexpr uint ROW_WORDS = 36u, PAYLOAD_WORDS = 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    const uint g = lane >> 4u;
    const uint scale_index = PAYLOAD_WORDS + 2u * g;
    const float4 q4 = float4(*reinterpret_cast<device const packed_vec<float, 4>*>(q + 4u * lane));
    const float q_sum = (q4.x + q4.y) + (q4.z + q4.w);
    float4 accum(0.0f);
    float bias_accum = 0.0f;
    for (uint kp = first; kp < end; kp += 4u) {
        device const uint* k = keys + ulong(kp) * ROW_WORDS;
        const float4 k4 = float4(as_type<uchar4>(k[lane]));
        const float ks = as_type<float>(k[scale_index]);
        const float kb = as_type<float>(k[scale_index + 1u]);
        const float score = simd_sum(fma(ks, dot(q4, k4), kb * q_sum)) * scale;
        const float new_m = l > 0.0f ? max(m, score) : score;
        const float a = l > 0.0f ? fast::exp2((m - new_m) * LOG2E) : 0.0f;
        const float p = fast::exp2((score - new_m) * LOG2E);
        l = l * a + p;
        m = new_m;
        device const uint* v = values + ulong(kp) * ROW_WORDS;
        const float4 v4 = float4(as_type<uchar4>(v[lane]));
        const float vs = as_type<float>(v[scale_index]);
        const float vb = as_type<float>(v[scale_index + 1u]);
        accum = fma(float4(p * vs), v4, accum * a);
        bias_accum = fma(p, vb, bias_accum * a);
    }
    return accum + bias_accum;
}
