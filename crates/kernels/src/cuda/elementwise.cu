#include "dtype.cuh"
#include "math.cuh"
// General strided elementwise kernels. Twin of crates/reference/src/elementwise.rs.
// Output is always contiguous; inputs carry arbitrary (incl. zero = broadcast) strides.
// Index decomposition is integer-exact; per element: load (exact) -> one f32 primitive
// with GPU semantics -> store (RNE + canonical NaN).

#define RX_MAX_DIMS 8

// Must match `kernels::Layout1::to_bytes`.
struct RxLayout1 {
    i64 a_strides[RX_MAX_DIMS];
    u32 shape[RX_MAX_DIMS];
    i64 a_off;
    u32 ndim;
    u32 n;
};

// Must match `kernels::Layout2::to_bytes`.
struct RxLayout2 {
    i64 a_strides[RX_MAX_DIMS];
    i64 b_strides[RX_MAX_DIMS];
    u32 shape[RX_MAX_DIMS];
    i64 a_off;
    i64 b_off;
    u32 ndim;
    u32 n;
};

// Must match `kernels::Layout3::to_bytes`.
struct RxLayout3 {
    i64 a_strides[RX_MAX_DIMS];
    i64 b_strides[RX_MAX_DIMS];
    i64 c_strides[RX_MAX_DIMS];
    u32 shape[RX_MAX_DIMS];
    i64 a_off;
    i64 b_off;
    i64 c_off;
    u32 ndim;
    u32 n;
};

static_assert(sizeof(RxLayout1) == 112 && alignof(RxLayout1) == 8);
static_assert(sizeof(RxLayout2) == 184 && alignof(RxLayout2) == 8);
static_assert(sizeof(RxLayout3) == 256 && alignof(RxLayout3) == 8);
static_assert(__builtin_offsetof(RxLayout1, a_off) == 96);
static_assert(__builtin_offsetof(RxLayout2, b_off) == 168);
static_assert(__builtin_offsetof(RxLayout3, c_off) == 240);

RX_DEVICE i64 rx_offset1(u32 i, const RxLayout1 &L) {
    i64 ia = L.a_off;
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        u32 c = i % L.shape[d];
        i /= L.shape[d];
        ia += i64(c) * L.a_strides[d];
    }
    return ia;
}

struct RxAdd {
    static RX_DEVICE float apply(float x, float z) { return rx_add(x, z); }
};
struct RxSub {
    static RX_DEVICE float apply(float x, float z) { return rx_sub(x, z); }
};
struct RxMul {
    static RX_DEVICE float apply(float x, float z) { return rx_mul(x, z); }
};
struct RxDiv {
    static RX_DEVICE float apply(float x, float z) { return rx_div(x, z); }
};
struct RxExp {
    static RX_DEVICE float apply(float x) { return rx_exp(x); }
};
// Selections on bit-flushed operands (docs/FP_CONTRACT.md "Sign, selection and comparison ops").
struct RxMaximum {
    static RX_DEVICE float apply(float x, float z) { return rx_max(rx_flush(x), rx_flush(z)); }
};
struct RxMinimum {
    static RX_DEVICE float apply(float x, float z) { return rx_min(rx_flush(x), rx_flush(z)); }
};
struct RxNeg {
    static RX_DEVICE float apply(float x) { return rx_as<float>(rx_as<u32>(x) ^ 0x80000000u); }
};
struct RxAbs {
    static RX_DEVICE float apply(float x) { return rx_as<float>(rx_as<u32>(x) & 0x7fffffffu); }
};
struct RxRelu {
    static RX_DEVICE float apply(float x) { return rx_max(rx_flush(x), 0.0f); }
};
struct RxLog {
    static RX_DEVICE float apply(float x) { return rx_log(x); }
};
struct RxSqrt {
    static RX_DEVICE float apply(float x) { return rx_sqrt(x); }
};
struct RxRsqrt {
    static RX_DEVICE float apply(float x) { return rx_rsqrt(x); }
};
struct RxEq {
    static RX_DEVICE bool apply(float a, float b) { return a == b; }
};
struct RxNe {
    static RX_DEVICE bool apply(float a, float b) { return a != b; }
};
struct RxLt {
    static RX_DEVICE bool apply(float a, float b) { return a < b; }
};
struct RxLe {
    static RX_DEVICE bool apply(float a, float b) { return a <= b; }
};
struct RxGt {
    static RX_DEVICE bool apply(float a, float b) { return a > b; }
};
struct RxGe {
    static RX_DEVICE bool apply(float a, float b) { return a >= b; }
};

// Comparison: flushed operands (bit manipulation), u32 0/1 output.
#define RX_WRAP_compare_strided(NAME, T, Op)                                                                           \
    RX_KERNEL void NAME(const typename T::bits *a, const typename T::bits *b, u32 *y, const RxLayout2 L) {             \
        compare_strided<T, Op>(a, b, y, L, rx_tid());                                                                  \
    }
template <typename T, typename Op>
RX_DEVICE void compare_strided(const typename T::bits *a, const typename T::bits *b, u32 *y, const RxLayout2 &L,
                               u64 i) {
    if (i >= L.n) return;
    i64 ia = L.a_off, ib = L.b_off;
    u32 idx = u32(i);
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        u32 c = idx % L.shape[d];
        idx /= L.shape[d];
        ia += i64(c) * L.a_strides[d];
        ib += i64(c) * L.b_strides[d];
    }
    y[i] = Op::apply(rx_flush(T::load(a[ia])), rx_flush(T::load(b[ib]))) ? 1u : 0u;
}

// where(cond, a, b): bit move of a or b (cond u32, non-zero = true); B = element bits.
#define RX_WRAP_where_strided(NAME, B)                                                                                 \
    RX_KERNEL void NAME(const u32 *c, const B *a, const B *b, B *y, const RxLayout3 L) {                               \
        where_strided<B>(c, a, b, y, L, rx_tid());                                                                     \
    }
template <typename B>
RX_DEVICE void where_strided(const u32 *c, const B *a, const B *b, B *y, const RxLayout3 &L, u64 i) {
    if (i >= L.n) return;
    i64 ia = L.a_off, ib = L.b_off, ic = L.c_off;
    u32 idx = u32(i);
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        u32 k = idx % L.shape[d];
        idx /= L.shape[d];
        ia += i64(k) * L.a_strides[d];
        ib += i64(k) * L.b_strides[d];
        ic += i64(k) * L.c_strides[d];
    }
    y[i] = c[ia] != 0u ? a[ib] : b[ic];
}
RX_WRAP_where_strided(where_strided_b32, u32) RX_WRAP_where_strided(where_strided_b16, u16)

#define RX_WRAP_binary_strided(NAME, T, Op)                                                                            \
    RX_KERNEL void NAME(const typename T::bits *a, const typename T::bits *b, typename T::bits *y,                     \
                        const RxLayout2 L) {                                                                           \
        binary_strided<T, Op>(a, b, y, L, rx_tid());                                                                   \
    }
    template <typename T, typename Op>
    RX_DEVICE void binary_strided(const typename T::bits *a, const typename T::bits *b, typename T::bits *y,
                                  const RxLayout2 &L, u64 i) {
    if (i >= L.n) return;
    i64 ia = L.a_off, ib = L.b_off;
    u32 idx = u32(i);
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        u32 c = idx % L.shape[d];
        idx /= L.shape[d];
        ia += i64(c) * L.a_strides[d];
        ib += i64(c) * L.b_strides[d];
    }
    y[i] = T::store(Op::apply(T::load(a[ia]), T::load(b[ib])));
}

#define RX_WRAP_unary_strided(NAME, T, Op)                                                                             \
    RX_KERNEL void NAME(const typename T::bits *a, typename T::bits *y, const RxLayout1 L) {                           \
        unary_strided<T, Op>(a, y, L, rx_tid());                                                                       \
    }
template <typename T, typename Op>
RX_DEVICE void unary_strided(const typename T::bits *a, typename T::bits *y, const RxLayout1 &L, u64 i) {
    if (i >= L.n) return;
    y[i] = T::store(Op::apply(T::load(a[rx_offset1(u32(i), L)])));
}

// dtype conversion: exact load, RNE store. No arithmetic, so no DAZ on the way.
#define RX_WRAP_cast_strided(NAME, TIn, TOut)                                                                          \
    RX_KERNEL void NAME(const typename TIn::bits *a, typename TOut::bits *y, const RxLayout1 L) {                      \
        cast_strided<TIn, TOut>(a, y, L, rx_tid());                                                                    \
    }
template <typename TIn, typename TOut>
RX_DEVICE void cast_strided(const typename TIn::bits *a, typename TOut::bits *y, const RxLayout1 &L, u64 i) {
    if (i >= L.n) return;
    y[i] = TOut::store(TIn::load(a[rx_offset1(u32(i), L)]));
}

// Materialise a strided view: raw bit move, by element width.
#define RX_WRAP_copy_strided(NAME, B)                                                                                  \
    RX_KERNEL void NAME(const B *a, B *y, const RxLayout1 L) { copy_strided<B>(a, y, L, rx_tid()); }
template <typename B> RX_DEVICE void copy_strided(const B *a, B *y, const RxLayout1 &L, u64 i) {
    if (i >= L.n) return;
    y[i] = a[rx_offset1(u32(i), L)];
}

#define RX_INST_FLOAT_OPS(TN, T)                                                                                       \
    RX_WRAP_binary_strided(add_strided_##TN, T, RxAdd) RX_WRAP_binary_strided(sub_strided_##TN, T, RxSub)              \
        RX_WRAP_binary_strided(mul_strided_##TN, T, RxMul) RX_WRAP_binary_strided(div_strided_##TN, T, RxDiv)          \
            RX_WRAP_unary_strided(exp_strided_##TN, T, RxExp)                                                          \
                RX_WRAP_binary_strided(maximum_strided_##TN, T, RxMaximum)                                             \
                    RX_WRAP_binary_strided(minimum_strided_##TN, T, RxMinimum)                                         \
                        RX_WRAP_unary_strided(neg_strided_##TN, T, RxNeg)                                              \
                            RX_WRAP_unary_strided(abs_strided_##TN, T, RxAbs)                                          \
                                RX_WRAP_unary_strided(relu_strided_##TN, T, RxRelu)                                    \
                                    RX_WRAP_unary_strided(log_strided_##TN, T, RxLog)                                  \
                                        RX_WRAP_unary_strided(sqrt_strided_##TN, T, RxSqrt)                            \
                                            RX_WRAP_unary_strided(rsqrt_strided_##TN, T, RxRsqrt)                      \
                                                RX_WRAP_compare_strided(eq_strided_##TN, T, RxEq)                      \
                                                    RX_WRAP_compare_strided(ne_strided_##TN, T, RxNe)                  \
                                                        RX_WRAP_compare_strided(lt_strided_##TN, T, RxLt)              \
                                                            RX_WRAP_compare_strided(le_strided_##TN, T, RxLe)          \
                                                                RX_WRAP_compare_strided(gt_strided_##TN, T, RxGt)      \
                                                                    RX_WRAP_compare_strided(ge_strided_##TN, T, RxGe)

RX_INST_FLOAT_OPS(f32, RxF32)
RX_INST_FLOAT_OPS(f16, RxF16)
RX_INST_FLOAT_OPS(bf16, RxBF16)

RX_WRAP_cast_strided(cast_strided_f32_f16, RxF32, RxF16) RX_WRAP_cast_strided(cast_strided_f32_bf16, RxF32, RxBF16)
    RX_WRAP_cast_strided(cast_strided_f16_f32, RxF16, RxF32) RX_WRAP_cast_strided(cast_strided_bf16_f32, RxBF16, RxF32)
        RX_WRAP_cast_strided(cast_strided_f16_bf16, RxF16, RxBF16)
            RX_WRAP_cast_strided(cast_strided_bf16_f16, RxBF16, RxF16)

                RX_WRAP_copy_strided(copy_strided_b32, u32) RX_WRAP_copy_strided(copy_strided_b16, u16)

// Reports the CUDA struct sizes so tests can check the Rust serialisation against the
// compiler, not against hand arithmetic.
#ifndef RX_GENERATED // library-only: generated (fused) kernels never call these
                    RX_KERNEL void layout_sizes(u32 *y, u32 n) {
    const u64 i = rx_tid();

    if (n != 0 && i == 0) {
        y[0] = u32(sizeof(RxLayout1));
        y[1] = u32(sizeof(RxLayout2));
        y[2] = u32(sizeof(RxLayout3));
    }
}
#endif

// ---- indexing ----

// Strided-destination bit copy (concatenate): y[out(i)] = a[in(i)], where the a_* fields of
// the layout describe the source view and the b_* fields the destination view.
#define RX_WRAP_copy_into(NAME, B)                                                                                     \
    RX_KERNEL void NAME(const B *a, B *y, const RxLayout2 L) { copy_into<B>(a, y, L, rx_tid()); }
template <typename B> RX_DEVICE void copy_into(const B *a, B *y, const RxLayout2 &L, u64 i) {
    if (i >= L.n) return;
    i64 ia = L.a_off, iy = L.b_off;
    u32 idx = u32(i);
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        u32 c = idx % L.shape[d];
        idx /= L.shape[d];
        ia += i64(c) * L.a_strides[d];
        iy += i64(c) * L.b_strides[d];
    }
    y[iy] = a[ia];
}

RX_WRAP_copy_into(copy_into_b32, u32) RX_WRAP_copy_into(copy_into_b16, u16)

// Row gather (embedding lookup): y[r, :] = table[idx[r], :] for a row-major [V, D] table.
// Out-of-range indices produce a row of `oob` (the dtype's canonical NaN) instead of reading
// out of bounds. Twin of reference::index::take_rows.
#define RX_WRAP_take_rows(NAME, B)                                                                                     \
    RX_KERNEL void NAME(const B *table, const u32 *idx, B *y, const u32 v, const u32 d, const u32 t_off,               \
                        const u32 i_off, const u32 oob, const u32 n) {                                                 \
        take_rows<B>(table, idx, y, v, d, t_off, i_off, oob, n, rx_tid());                                             \
    }
    template <typename B>
    RX_DEVICE void take_rows(const B *table, const u32 *idx, B *y, const u32 &v, const u32 &d, const u32 &t_off,
                             const u32 &i_off, const u32 &oob, const u32 &n, u64 i) {
    if (i >= n) return;
    u32 r = i / d, c = i % d;
    u32 row = idx[u64(i_off) + r];
    y[i] = row < v ? table[u64(t_off) + u64(row) * d + c] : B(oob);
}

RX_WRAP_take_rows(take_rows_b32, u32) RX_WRAP_take_rows(take_rows_b16, u16)

// Gather along the last axis: y[r] = x[r, idx[r]] (row-major [rows, v]); index >= v -> oob.
// Twin of reference::index::take_along_last.
#define RX_WRAP_take_along_last(NAME, B)                                                                               \
    RX_KERNEL void NAME(const B *x, const u32 *idx, B *y, const u32 v, const u32 x_off, const u32 i_off,               \
                        const u32 oob, const u32 n) {                                                                  \
        take_along_last<B>(x, idx, y, v, x_off, i_off, oob, n, rx_tid());                                              \
    }
    template <typename B>
    RX_DEVICE void take_along_last(const B *x, const u32 *idx, B *y, const u32 &v, const u32 &x_off, const u32 &i_off,
                                   const u32 &oob, const u32 &n, u64 r) {
    if (r >= n) return;
    u32 j = idx[u64(i_off) + r];
    y[r] = j < v ? x[x_off + u64(r) * v + j] : B(oob);
}
RX_WRAP_take_along_last(take_along_last_b32, u32) RX_WRAP_take_along_last(take_along_last_b16, u16)

// The VJP placement of take_along_last: y [rows, v] = 0 except y[r, idx[r]] = g[r].
#define RX_WRAP_scatter_along_last(NAME, B)                                                                            \
    RX_KERNEL void NAME(const B *g, const u32 *idx, B *y, const u32 v, const u32 g_off, const u32 i_off,               \
                        const u32 n) {                                                                                 \
        scatter_along_last<B>(g, idx, y, v, g_off, i_off, n, rx_tid());                                                \
    }
    template <typename B>
    RX_DEVICE void scatter_along_last(const B *g, const u32 *idx, B *y, const u32 &v, const u32 &g_off,
                                      const u32 &i_off, const u32 &n, u64 t) {
    if (t >= n) return;
    const u32 r = t / v, c = t % v;
    y[t] = idx[u64(i_off) + r] == c ? g[u64(g_off) + r] : B(0);
}
RX_WRAP_scatter_along_last(scatter_along_last_b32, u32) RX_WRAP_scatter_along_last(scatter_along_last_b16, u16)

// Row scatter-add, deterministic without atomics (twin of reference::index::scatter_add_rows).
// Links: sort the 64-bit keys (row << 32 | index) with a bitonic network (a fixed
// compare-exchange pattern: deterministic, O(n log^2 n)); the index in the key makes ties
// impossible, so each row's entries end up in index order. Then next[i] / first[i] come
// from adjacent sorted entries.
#ifndef RX_GENERATED // library-only: generated (fused) kernels never call these
    RX_KERNEL void scatter_keys(const u32 *idx, u64 *keys, const u32 i_off, const u32 n, const u32 npow2) {
    const u64 p = rx_tid();

    if (p >= npow2) return;
    keys[p] = p < n ? ((u64(idx[u64(i_off) + p]) << 32) | u64(p)) : ~u64(0);
}

RX_KERNEL void bitonic_step(u64 *keys, const u32 j, const u32 k, const u32 npow2) {
    const u64 t = rx_tid();

    if (t >= npow2) return;
    const u64 l = t ^ j;
    if (l <= t) return;
    const u64 a = keys[t], b = keys[l];
    const bool ascending = (t & k) == 0u;
    if (ascending ? (a > b) : (a < b)) {
        keys[t] = b;
        keys[l] = a;
    }
}

RX_KERNEL void scatter_links(const u64 *keys, u32 *next, u32 *first, const u32 n) {
    const u64 p = rx_tid();

    if (p >= n) return;
    const u32 row = u32(keys[p] >> 32), i = u32(keys[p]);
    next[i] = (p + 1 < n && u32(keys[p + 1] >> 32) == row) ? u32(keys[p + 1]) : n;
    first[i] = (p == 0u || u32(keys[p - 1] >> 32) != row) ? 1u : 0u;
}
#endif

// Pass 2 (after `out` holds a bit copy of base): one per (first occurrence i, column
// c) walks row idx[i]'s contributions in index order: acc = base, acc += src[j] in f32 (one
// rounding each), one store. Indices >= v are skipped.
#define RX_WRAP_scatter_add_rows(NAME, T)                                                                              \
    RX_KERNEL void NAME(const typename T::bits *src, const u32 *idx, const u32 *next, const u32 *first,                \
                        typename T::bits *out, const u32 v, const u32 d, const u32 n, const u32 s_off,                 \
                        const u32 i_off) {                                                                             \
        scatter_add_rows<T>(src, idx, next, first, out, v, d, n, s_off, i_off, rx_tid());                              \
    }
template <typename T>
RX_DEVICE void scatter_add_rows(const typename T::bits *src, const u32 *idx, const u32 *next, const u32 *first,
                                typename T::bits *out, const u32 &v, const u32 &d, const u32 &n, const u32 &s_off,
                                const u32 &i_off, u64 t) {
    if (t >= u64(n) * d) return;
    const u32 i = t / d, c = t % d;
    const u32 r = idx[u64(i_off) + i];
    if (first[i] == 0u || r >= v) return;
    const u64 o = u64(r) * d + c;
    float acc = T::load(out[o]);
    for (u32 j = i; j < n; j = next[j])
        acc = rx_add(acc, T::load(src[u64(s_off) + u64(j) * d + c]));
    out[o] = T::store(acc);
}
RX_WRAP_scatter_add_rows(scatter_add_rows_f32, RxF32) RX_WRAP_scatter_add_rows(scatter_add_rows_f16, RxF16)
    RX_WRAP_scatter_add_rows(scatter_add_rows_bf16, RxBF16)

    // Fused SwiGLU: exactly the graph astype(silu(astype(g, f32)) * astype(u, f32), T) with
    // silu(x) = x / (1 + exp(x * -1)), op for op, each intermediate stored as f32 (canonical
    // NaN). `neg_one` arrives at run time (-1.0) so the multiply cannot be rewritten as a sign
    // flip (which would differ under DAZ). Twin of reference::elementwise::swiglu_f32. Generated
    // fused kernels compute a SwiGLU member with the same function (`neg_one` from their layout).
    RX_DEVICE float rx_swiglu_f32(float g, float u, float neg_one) {
    const float gv = rx_canon(g), uv = rx_canon(u);
    const float neg = rx_canon(rx_mul(gv, neg_one));
    const float e = rx_exp(neg);
    const float d = rx_canon(rx_add(1.0f, e));
    const float sv = rx_canon(rx_div(gv, d));
    return rx_canon(rx_mul(sv, uv));
}

#define RX_WRAP_swiglu(NAME, T)                                                                                        \
    RX_KERNEL void NAME(const typename T::bits *g, const typename T::bits *u, typename T::bits *y, const u32 g_off,    \
                        const u32 u_off, const u32 n, const float neg_one) {                                           \
        swiglu<T>(g, u, y, g_off, u_off, n, neg_one, rx_tid());                                                        \
    }
template <typename T>
RX_DEVICE void swiglu(const typename T::bits *g, const typename T::bits *u, typename T::bits *y, const u32 &g_off,
                      const u32 &u_off, const u32 &n, const float &neg_one, u64 i) {
    if (i >= n) return;
    y[i] = T::store(rx_swiglu_f32(T::load(g[u64(g_off) + i]), T::load(u[u64(u_off) + i]), neg_one));
}

RX_WRAP_swiglu(swiglu_f32, RxF32) RX_WRAP_swiglu(swiglu_f16, RxF16) RX_WRAP_swiglu(swiglu_bf16, RxBF16)
