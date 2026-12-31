#include "dtype.cuh"
// Rotary position embedding (rotation only). Twin of reference::rope::rotate.
// x is row-major [rows, T, D]; cos/sin are f32 tables [T, dims/2] computed on the host
// (owned f64 trig, identical on every OS). For each pair (x1, x2) with (c, s):
//   y1 = x1*c - x2*s,  y2 = x2*c + x1*s   (contraction off: every product rounded)
// Pairs: (i, i + dims/2) split-FxHalf, or (2i, 2i+1) traditional. Features >= dims pass through.

#define RX_WRAP_rope(NAME, T)                                                                                          \
    RX_KERNEL void NAME(const typename T::bits *x, typename T::bits *y, const float *cosb, const float *sinb,          \
                        const u32 tn, const u32 d, const u32 dims, const u32 trad, const u32 n, const u32 x_off,       \
                        const u32 c_off, const u32 s_off) {                                                            \
        rope<T>(x, y, cosb, sinb, tn, d, dims, trad, n, x_off, c_off, s_off, rx_tid());                                \
    }
template <typename T>
RX_DEVICE void rope(const typename T::bits *x, typename T::bits *y, const float *cosb, const float *sinb, const u32 &tn,
                    const u32 &d, const u32 &dims, const u32 &trad, const u32 &n, const u32 &x_off, const u32 &c_off,
                    const u32 &s_off, u64 i) {
    if (i >= n) return;
    u32 dd = u32(i % d);
    float xv = T::load(x[u64(x_off) + i]);
    if (dd >= dims) {
        y[i] = T::store(xv);
        return;
    }
    u32 t = u32((i / d) % tn);
    u32 half_ = dims / 2;
    u32 j, partner;
    bool first;
    if (trad != 0) {
        j = dd / 2;
        first = (dd % 2) == 0;
        partner = first ? dd + 1 : dd - 1;
    } else {
        first = dd < half_;
        j = first ? dd : dd - half_;
        partner = first ? dd + half_ : dd - half_;
    }
    float c = cosb[u64(c_off) + u64(t) * half_ + j];
    float s = sinb[u64(s_off) + u64(t) * half_ + j];
    float xp = T::load(x[u64(x_off) + i - dd + partner]);
    y[i] = T::store(first ? rx_sub(rx_mul(xv, c), rx_mul(xp, s)) : rx_add(rx_mul(xv, c), rx_mul(xp, s)));
}

RX_WRAP_rope(rope_f32, RxF32) RX_WRAP_rope(rope_f16, RxF16) RX_WRAP_rope(rope_bf16, RxBF16)
