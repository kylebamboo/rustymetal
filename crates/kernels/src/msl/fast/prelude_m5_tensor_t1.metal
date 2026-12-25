// Tier T1 Metal 4.0 tensor-ops MSL prelude (`Domain::FastM5Tensor`, `ExecMode::Fast`).
// Isolated under `crates/kernels/src/msl/fast/`; never included in T2 libraries or fused codegen.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#pragma METAL fp math_mode(safe)

#define RX_INSTANTIATE(NAME, FUNC, ...) \
    template [[host_name(NAME)]] [[kernel]] decltype(FUNC<__VA_ARGS__>) FUNC<__VA_ARGS__>;

template <typename T> inline float t1_to_f32(T x) { return float(x); }
template <> inline float t1_to_f32<half>(half x) { return float(x); }
template <> inline float t1_to_f32<bfloat>(bfloat x) { return float(x); }

template <typename T> inline T t1_from_f32(float x) { return T(x); }
template <> inline half t1_from_f32<half>(float x) { return half(x); }
template <> inline bfloat t1_from_f32<bfloat>(float x) { return bfloat(x); }
