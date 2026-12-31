#include "attention.cuh"

// Opt-in Flash oracle, reference::flash_attention. One block per query, the first
// warp evaluates scores at their absolute key lanes. PV chains retain key order.
template <class T>
RX_DEVICE void rx_flash(const typename T::bits *q, const typename T::bits *k, const typename T::bits *v,
                        typename T::bits *out, const RxAttnParams &p) {
    constexpr u32 block_keys = 32, segment_keys = 128;
    __shared__ struct {
        float probability[block_keys];
        float block_max;
        float denominator;
    } scratch;

    const u32 row = blockIdx.x;
    const u32 i = row % p.tq;
    const u32 h = (row / p.tq) % p.h;
    const u32 b = (row / p.tq) / p.h;
    const u32 hk = h / (p.h / p.hkv);
    const u64 kv = (u64(b) * p.hkv + hk) * p.kv_hs;
    const u32 t = threadIdx.x;
    q += u64(row) * p.d;
    k += kv;
    v += kv;
    out += u64(row) * p.d;
    float m = -rx_inf(), l = 0.0f;
    float o[2] = {};

    for (u64 segment = 0; segment < p.tk; segment += segment_keys) {
        float sm = -rx_inf(), sl = 0.0f;
        float so[2] = {};
        const u64 end = rx_imin(segment + segment_keys, u64(p.tk));
        for (u64 block = segment; block < end; block += block_keys) {
            u64 key = block + t;
            float score = -rx_inf();
            if (t < block_keys) {
                if (key < end && (p.masked == 0 || rx_attn_visible(i, u32(key), p))) {
                    score = rx_flush(rx_attn_score<T, T>(q, k, u32(key), i, p));
                }
                float maximum = rx_butterfly_max(score);
                if (t == 0) scratch.block_max = maximum;
            }
            __syncthreads();

            const float mb = scratch.block_max;
            if (mb != -rx_inf()) {
                const float nm = rx_max(sm, mb);
                const float a = rx_exp(rx_sub(sm, nm));
                if (t < block_keys) {
                    const float prob = key < end ? rx_exp(rx_sub(score, nm)) : 0.0f;
                    scratch.probability[t] = prob;
                    const float mass = rx_butterfly_sum(prob);
                    if (t == 0) sl = rx_fma(sl, a, mass);
                }
                __syncthreads();
                for (u32 dd = t, item = 0; dd < p.d; dd += RX_TG, ++item) {
                    float acc = rx_mul(so[item], a);
                    for (u64 j = block; j < end && j < block + block_keys; ++j) {
                        if (p.masked == 0 || rx_attn_visible(i, u32(j), p)) {
                            acc = rx_fma(scratch.probability[j - block], T::load(v[j * p.d + dd]), acc);
                        }
                    }
                    so[item] = acc;
                }
                sm = nm;
            }
            // Reuse the score and probability staging only after all consumers finish.
            __syncthreads();
        }
        if (sm != -rx_inf()) {
            const float nm = rx_max(m, sm);
            const float a = rx_exp(rx_sub(m, nm));
            const float c = rx_exp(rx_sub(sm, nm));
            if (t == 0) l = rx_fma(l, a, rx_mul(sl, c));
            for (u32 item = 0; item < 2; ++item)
                o[item] = rx_fma(o[item], a, rx_mul(so[item], c));
            m = nm;
        }
    }

    if (t == 0) scratch.denominator = l;
    __syncthreads();
    for (u32 dd = t, item = 0; dd < p.d; dd += RX_TG, ++item) {
        out[dd] = T::store(rx_div(o[item], scratch.denominator));
    }
}

#define RX_FLASH(DT, T)                                                                                                \
    RX_KERNEL void cuda_flash_##DT(const T::bits *q, const T::bits *k, const T::bits *v, T::bits *out,                 \
                                   RxAttnParams p) {                                                                   \
        rx_flash<T>(q, k, v, out, p);                                                                                  \
    }
RX_FLASH(f32, RxF32)
RX_FLASH(f16, RxF16)
RX_FLASH(bf16, RxBF16)
