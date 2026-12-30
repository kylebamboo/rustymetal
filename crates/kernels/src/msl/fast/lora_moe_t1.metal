// Fast decode bank with safe f32 arithmetic. Shrink emits one uint4 per
// route, including the packed B offset needed by expand.
struct RxLoraMoeParams {
    uint input_width;
    uint output_width;
    uint rank_max;
    uint heads;
    uint output_dtype; // 0=f32, 1=f16, 2=bf16
};

template<class WT>
kernel void rx_lora_moe_shrink(
    device const float* x [[buffer(0)]],
    device const typename WT::bits* a [[buffer(1)]],
    device const StepControlBlock& step [[buffer(2)]],
    device const uint4* heads [[buffer(3)]],
    device uint* h [[buffer(4)]],
    device uint4* routes [[buffer(5)]],
    constant RxLoraMoeParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint slot = gid.z, route = gid.y, rank = gid.x / 32u, lane = gid.x & 31u;
    uint id = slot * RX_MAX_SLOT_LORA_HEADS + route;
    if (rank == 0u && lane == 0u) routes[id] = uint4(0);
    if (step.magic != RX_STEP_CONTROL_MAGIC || (step.slots[slot].slot_flags & RX_SLOT_ACTIVE) == 0u) return;
    uint head = step.slots[slot].lora_head_idx[route];
    uint modality = (step.slots[slot].slot_flags >> RX_SLOT_MODALITY_SHIFT) & RX_MODALITY_ALL;
    if (head >= p.heads || (modality & step.head_modality_mask[head]) == 0u) return;
    uint4 meta = heads[head];
    float scale = as_type<float>(meta.w) * step.slots[slot].lora_head_scale[route];
    if (head == step.wsp_head_idx) {
        const uint flags = RX_WSP_FLAG_ENABLE | RX_WSP_FLAG_LOOP_ON;
        if ((step.wsp_flags & flags) != flags) return;
        scale *= step.wsp_scales[0];
    }
    if (scale == 0.0f || rank >= meta.z) return;
    uint hi = id * p.rank_max;
    device const float* xi = x + slot * p.input_width;
    device const typename WT::bits* ai = a + meta.x + rank * p.input_width;
    float dot = 0.0f;
    for (uint col = lane; col < p.input_width; col += 32u) {
        dot = fma(xi[col], WT::load(ai[col]), dot);
    }
    dot = dot + simd_shuffle_xor(dot, 16);
    dot = dot + simd_shuffle_xor(dot, 8);
    dot = dot + simd_shuffle_xor(dot, 4);
    dot = dot + simd_shuffle_xor(dot, 2);
    dot = dot + simd_shuffle_xor(dot, 1);
    if (lane == 0u) {
        h[hi + rank] = as_type<uint>(dot);
        if (rank == 0u) routes[id] = uint4(meta.y, hi, meta.z, as_type<uint>(scale));
    }
}
template<class WT>
kernel void rx_lora_moe_expand_add(
    device const typename WT::bits* b [[buffer(0)]],
    device const uint* hidden [[buffer(1)]],
    device const uint4* routes [[buffer(2)]],
    device const uchar* base [[buffer(3)]],
    device uchar* out [[buffer(4)]],
    constant RxLoraMoeParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    float delta = 0.0f;
    bool any = false;
    _Pragma("clang loop unroll(disable)") for (uint s = 0; s < 4; ++s) {
        uint4 m = routes[gid.y*4+s];
        float scale = as_type<float>(m.w);
        if (scale == 0.0f) continue;
        any = true;
        device const uint* h = hidden + m.y;
        float dot = 0.0f;
        for (uint k = 0; k < m.z; ++k) {
            dot = fma(as_type<float>(h[k]), WT::load(b[m.x + k * p.output_width + gid.x]), dot);
        }
        delta = fma(scale, dot, delta);
    }
    uint j = gid.y * p.output_width + gid.x;
    if (!any) {
        if (p.output_dtype == 0u) {
            reinterpret_cast<device uint*>(out)[j] = reinterpret_cast<device const uint*>(base)[j];
        } else {
            reinterpret_cast<device ushort*>(out)[j] = reinterpret_cast<device const ushort*>(base)[j];
        }
        return;
    }
    if (p.output_dtype == 0u) {
        device uint* y = reinterpret_cast<device uint*>(out);
        uint v = reinterpret_cast<device const uint*>(base)[j];
        y[j] = RxF32::store(RxF32::load(v) + delta);
    } else {
        device ushort* y = reinterpret_cast<device ushort*>(out);
        ushort v = reinterpret_cast<device const ushort*>(base)[j];
        if (p.output_dtype == 1u) {
            y[j] = RxF16::store(RxF16::load(v) + delta);
        } else {
            y[j] = RxBF16::store(RxBF16::load(v) + delta);
        }
    }
}
RX_INSTANTIATE("t1_lora_moe_shrink_f32", rx_lora_moe_shrink, RxF32)
RX_INSTANTIATE("t1_lora_moe_expand_add_f32", rx_lora_moe_expand_add, RxF32)
RX_INSTANTIATE("t1_lora_moe_shrink_bf16", rx_lora_moe_shrink, RxBF16)
RX_INSTANTIATE("t1_lora_moe_expand_add_bf16", rx_lora_moe_expand_add, RxBF16)
