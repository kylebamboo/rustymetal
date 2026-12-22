// Tier T1 fast-path MSL prelude (`ExecMode::Fast`, default for production inference CLIs).
// Isolated under `crates/kernels/src/msl/fast/`; never included in T2 libraries or fused codegen.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(on)

#define RX_INSTANTIATE(NAME, FUNC, ...) \
    template [[host_name(NAME)]] [[kernel]] decltype(FUNC<__VA_ARGS__>) FUNC<__VA_ARGS__>;

// Lightweight conversion helpers for T1 kernels (no T2 rounding guarantees).
template <typename T> inline float t1_to_f32(T x) { return float(x); }
template <> inline float t1_to_f32<half>(half x) { return float(x); }
template <> inline float t1_to_f32<bfloat>(bfloat x) { return float(x); }

template <typename T> inline T t1_from_f32(float x) { return T(x); }
template <> inline half t1_from_f32<half>(float x) { return half(x); }
template <> inline bfloat t1_from_f32<bfloat>(float x) { return bfloat(x); }

// Bit-exact RNE + canonical-NaN store matching T2 elementwise store (`RxF32`, `RxF16`, `RxBF16`).
template <typename T> inline T t1_store_exact(float x);
template <> inline float t1_store_exact<float>(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ? as_type<float>(0x7fc00000u) : x;
}
template <> inline half t1_store_exact<half>(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ? as_type<half>(ushort(0x7e00u)) : half(x);
}
template <> inline bfloat t1_store_exact<bfloat>(float x) {
    const uint b = as_type<uint>(x);
    const ushort h = ((b & 0x7fffffffu) > 0x7f800000u)
        ? ushort(0x7fc0u)
        : ushort((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
    return as_type<bfloat>(h);
}

// Explicit `R_dt(acc)` boundary (`t1_from_f32<T>(acc)`) before f32 residual add + exact RNE store
// (`rx_f32_to_bf16` on BF16, `t1_store_exact<T>` on F16/F32) for strict 0-ULP fused == unfused Fast.
template <typename T>
static inline T t1_matmul_add_store(float acc, T res) {
    const T rounded = t1_from_f32<T>(acc);
    return t1_store_exact<T>(t1_to_f32(rounded) + t1_to_f32(res));
}
