//! Tensor-only Exact input-gradient helpers shared by `grad::rule` and op-level SAC replay
//! (`checkpoint::sac`), keeping `grad` free of any dependency on `nn`
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.6).

use crate::{Array, Dtype, Result};
use reference::gguf::GgufFormat;

/// Swap the last two axes of `x` (`ndim >= 2`).
pub(super) fn swap_last_two(x: &Array) -> Result<Array> {
    let n = x.ndim();
    let mut p: Vec<usize> = (0..n).collect();
    p.swap(n - 2, n - 1);
    x.try_transpose(&p)
}

/// Exact input gradient `dX = g @ W` for a dense projection `y = x @ W^T` (with frozen 2-D
/// `W: [out, in]`). Preserves `Linear::forward_with`'s mixed-precision `F32 -> 16-bit -> F32`
/// cast round-trip when `x_dtype == F32` and `W` is `F16` or `BF16`.
pub(crate) fn dense_matmul_vjp_input(
    x_shape: &[usize],
    x_dtype: Dtype,
    w: &Array,
    g: &Array,
) -> Result<Array> {
    let mixed = x_dtype == Dtype::F32 && matches!(w.dtype(), Dtype::F16 | Dtype::BF16);
    if mixed {
        let bt = swap_last_two(&w.try_t()?.try_astype(Dtype::F32)?)?;
        let raw = g.try_matmul(&bt)?.try_sum_to_shape(x_shape)?;
        raw.try_astype(w.dtype())?.try_astype(x_dtype)
    } else {
        let bt = swap_last_two(&w.try_t()?)?;
        g.try_matmul(&bt)?.try_sum_to_shape(x_shape)
    }
}

/// Exact input gradient `dX` for an MLX affine-quantized projection `y = x @ deq(W)^T`
/// (`docs/FP_CONTRACT_QMATMUL_T.md`).
pub(crate) fn qmatmul_vjp_input(
    x_shape: &[usize],
    wq: &Array,
    scales: &Array,
    biases: &Array,
    group: usize,
    bits: u32,
    g: &Array,
) -> Result<Array> {
    let dx = g.try_quantized_matmul_t(wq, scales, biases, group, bits)?;
    dx.try_sum_to_shape(x_shape)
}

/// Exact T2 input gradient `dX` for a GGUF block-quantized projection `y = x @ deq(W)^T`
/// (`docs/FP_CONTRACT_QMATMUL_T.md`, always Exact T2).
pub(crate) fn gguf_matmul_vjp_input(
    x_shape: &[usize],
    fmt: GgufFormat,
    qs: &Array,
    meta: &Array,
    g: &Array,
) -> Result<Array> {
    let dx = g.try_gguf_matmul_t(fmt, qs, meta)?;
    dx.try_sum_to_shape(x_shape)
}
