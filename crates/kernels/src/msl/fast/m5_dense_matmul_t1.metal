// Tier T1 Metal 4.0 dense prefill GEMM (`Domain::FastM5Tensor`, `ExecMode::Fast`).
// Uses `mpp::tensor_ops::matmul2d` (`64 x 64 x dynamic_extent`, `execution_simdgroups<4>`,
// `relaxed_precision = false`, `mode::multiply`) over tile-anchored 64-bit `tensor_inline` views
// with 0 B extra threadgroup memory in the epilogue (`cT.store` for `float`, direct register
// drain for `half` / `bfloat`).
//
// Host preconditions enforced by `eval/fast_m5_tensor.rs`:
//   - Always dispatched with exact grid `(ceil(N/64), ceil(M/64), batch)` and 128 threads/TG.
//   - `M, N, K >= 32`, `M, N, K <= INT_MAX`, `batch >= 1`.
//   - `a_cs == 1`, `(b_cs == 1)` for `TRANS_B == false` (`nn`) or `(b_rs == 1)` for `TRANS_B == true` (`nt`).
//   - All offsets and strides non-negative and tile-anchored `i32` stride spans verified.
//   - Output buffer `C` is contiguous `[batch, M, N]` and does not alias `A` or `B`.

struct T1M5DenseParams {
    uint m, n, k, batch;
    long a_bs, a_rs, a_cs, a_off;
    long b_bs, b_rs, b_cs, b_off;
};

template <typename In, typename Out, bool TRANS_B>
kernel void t1_m5_dense_mm64_impl(
    device In* A [[buffer(0)]],
    device In* B [[buffer(1)]],
    device Out* __restrict C [[buffer(2)]],
    constant T1M5DenseParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;

    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    const uint bz = tgid.z;
    const uint m_rem = (m0 < p.m) ? min(BM, p.m - m0) : 0u;
    const uint n_rem = (n0 < p.n) ? min(BN, p.n - n0) : 0u;

    const ulong a_base = ulong(p.a_off) + ulong(bz) * ulong(p.a_bs);
    const ulong b_base = ulong(p.b_off) + ulong(bz) * ulong(p.b_bs);
    const ulong c_base = ulong(bz) * ulong(p.m) * ulong(p.n);

    // Tile-anchored 64-bit base pointers avoid `i32` offset overflow on large matrices.
    device In* a_ptr = A + a_base + ulong(m0) * ulong(p.a_rs);
    auto tA = tensor(
        a_ptr,
        dextents<int, 2>(int(p.k), int(m_rem)),
        array<int, 2>{1, int(p.a_rs)}
    );

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        static_cast<int>(metal::dynamic_extent),
        /*transpose_left=*/false,
        /*transpose_right=*/TRANS_B,
        /*relaxed_precision=*/false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    if constexpr (!TRANS_B) {
        device In* b_ptr = B + b_base + ulong(n0);
        auto tB = tensor(
            b_ptr,
            dextents<int, 2>(int(n_rem), int(p.k)),
            array<int, 2>{1, int(p.b_rs)}
        );
        auto cT = op.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(tA)>,
            remove_addrspace_t<decltype(tB)>,
            float
        >();
        op.run(tA, tB, cT);

        if constexpr (is_same_v<Out, float>) {
            device float* c_ptr = C + c_base + ulong(m0) * ulong(p.n) + ulong(n0);
            auto tC = tensor(
                c_ptr,
                dextents<int, 2>(int(n_rem), int(m_rem)),
                array<int, 2>{1, int(p.n)}
            );
            cT.store(tC);
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const auto idx = cT.get_multidimensional_index(i);
                    const uint r = m0 + uint(idx[1]);
                    const uint c = n0 + uint(idx[0]);
                    if (r < p.m && c < p.n) {
                        C[c_base + ulong(r) * ulong(p.n) + ulong(c)] = t1_from_f32<Out>(cT[i]);
                    }
                }
            }
        }
    } else {
        device In* b_ptr = B + b_base + ulong(n0) * ulong(p.b_cs);
        auto tB = tensor(
            b_ptr,
            dextents<int, 2>(int(p.k), int(n_rem)),
            array<int, 2>{1, int(p.b_cs)}
        );
        auto cT = op.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(tA)>,
            remove_addrspace_t<decltype(tB)>,
            float
        >();
        op.run(tA, tB, cT);

        if constexpr (is_same_v<Out, float>) {
            device float* c_ptr = C + c_base + ulong(m0) * ulong(p.n) + ulong(n0);
            auto tC = tensor(
                c_ptr,
                dextents<int, 2>(int(n_rem), int(m_rem)),
                array<int, 2>{1, int(p.n)}
            );
            cT.store(tC);
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const auto idx = cT.get_multidimensional_index(i);
                    const uint r = m0 + uint(idx[1]);
                    const uint c = n0 + uint(idx[0]);
                    if (r < p.m && c < p.n) {
                        C[c_base + ulong(r) * ulong(p.n) + ulong(c)] = t1_from_f32<Out>(cT[i]);
                    }
                }
            }
        }
    }
}

RX_INSTANTIATE("t1_m5_dense_mm64_nn_f16",      t1_m5_dense_mm64_impl, half,   half,   false)
RX_INSTANTIATE("t1_m5_dense_mm64_nn_f16_f32",  t1_m5_dense_mm64_impl, half,   float,  false)
RX_INSTANTIATE("t1_m5_dense_mm64_nn_bf16",     t1_m5_dense_mm64_impl, bfloat, bfloat, false)
RX_INSTANTIATE("t1_m5_dense_mm64_nn_bf16_f32", t1_m5_dense_mm64_impl, bfloat, float,  false)
RX_INSTANTIATE("t1_m5_dense_mm64_nn_f32",      t1_m5_dense_mm64_impl, float,  float,  false)

RX_INSTANTIATE("t1_m5_dense_mm64_nt_f16",      t1_m5_dense_mm64_impl, half,   half,   true)
RX_INSTANTIATE("t1_m5_dense_mm64_nt_f16_f32",  t1_m5_dense_mm64_impl, half,   float,  true)
RX_INSTANTIATE("t1_m5_dense_mm64_nt_bf16",     t1_m5_dense_mm64_impl, bfloat, bfloat, true)
RX_INSTANTIATE("t1_m5_dense_mm64_nt_bf16_f32", t1_m5_dense_mm64_impl, bfloat, float,  true)
RX_INSTANTIATE("t1_m5_dense_mm64_nt_f32",      t1_m5_dense_mm64_impl, float,  float,  true)
