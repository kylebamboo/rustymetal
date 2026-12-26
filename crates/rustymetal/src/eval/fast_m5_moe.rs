//! Phase 2 Apple M5 (`GpuFamily::Apple10` + `GpuFamily::Metal4`) `W4A16` FP4 / ternary
//! `matmul2d` dispatch (`m5_fp4_mm_t1.metal`, `Domain::FastM5Tensor`, `ExecMode::Fast`).
//!
//! Covers:
//!   - Dense prefill (`M >= 16`): `t1_m5_fp4_mm32_{mxfp4,nvfp4,q2_0,tq1_0,tq2_0}_{f16,bf16,f32}`
//!   - Grouped MoE heavy bucket: `t1_m5_moe_fp4_mm32[_act]_{mxfp4,nvfp4,q2_0,tq1_0,tq2_0}_{f16,bf16,f32}`

use super::fast_m5_tensor::{
    M5TensorMode, acquire_pipeline, active_mode, buffers_may_alias, gguf_params_bytes,
    gguf_strides_i32_safe, record_m5_dispatch,
};
use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use crate::{Dtype, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams};
use reference::gguf::GgufFormat;
use std::sync::Arc;

const M5_FP4_TILE_M: usize = 32;
const M5_FP4_TILE_N: usize = 64;
const M5_FP4_ACT_TILE_N: usize = 32;
const M5_FP4_TG_THREADS: usize = 128;

/// Formats backed by Phase 2 Metal 4.0 `m5_fp4_mm_t1.metal` (`Domain::FastM5Tensor`).
#[inline]
pub(crate) const fn supports_m5_fp4_gguf(fmt: GgufFormat) -> bool {
    matches!(
        fmt,
        GgufFormat::MXFP4 | GgufFormat::NVFP4 | GgufFormat::Q2_0 | GgufFormat::TQ1_0 | GgufFormat::TQ2_0
    )
}

/// Try to encode an eligible dense prefill `Prim::FastGgufMatmul(fmt)` (`M >= 16`) for
/// `MXFP4` / `NVFP4` / `Q2_0` / `TQ1_0` / `TQ2_0` via Metal 4.0 `t1_m5_fp4_mm32_*`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_fp4_dense_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    p: &MatmulParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<Option<usize>> {
    let mode = active_mode(ctx.caps);
    if mode == M5TensorMode::Disabled {
        return Ok(None);
    }
    let blk = fmt.block_elems() as u32;
    if !supports_m5_fp4_gguf(fmt)
        || !matches!(node.dtype(), Dtype::F16 | Dtype::BF16 | Dtype::F32)
        || p.m < 16
        || p.n == 0
        || p.k < 32
        || !p.k.is_multiple_of(blk)
        || p.batch == 0
        || !node.is_row_major()
        || node.offset() != 0
        || !gguf_strides_i32_safe(p)
    {
        return Ok(None);
    }
    if buffers_may_alias(out.buffer(), ins[0].buffer())
        || buffers_may_alias(out.buffer(), ins[1].buffer())
        || buffers_may_alias(out.buffer(), ins[2].buffer())
    {
        return Ok(None);
    }
    let kname = format!("t1_m5_fp4_mm32_{}_{}", fmt.name(), node.dtype().name());
    let Some(pso) = acquire_pipeline(ctx, &kname, mode)? else {
        return Ok(None);
    };
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &gguf_params_bytes(p));
    let grid = MTLSize::new(
        (p.n as usize).div_ceil(M5_FP4_TILE_N),
        (p.m as usize).div_ceil(M5_FP4_TILE_M),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(grid, MTLSize::x(M5_FP4_TG_THREADS));
    record_m5_dispatch();
    Ok(Some(1))
}

#[inline]
fn moe_dims_safe(p: &GatherParams, fmt: GgufFormat) -> bool {
    let blk = fmt.block_elems() as u32;
    p.n > 0
        && p.k >= 32
        && p.k.is_multiple_of(blk)
        && p.n <= i32::MAX as u32
        && p.k <= i32::MAX as u32
        && p.e > 0
        && p.t > 0
        && p.kk > 0
}

#[inline]
fn dispatch_heavy_indirect(
    enc: &NodeEncoder<'_>,
    sc: &Storage,
    heavy_ind_off: usize,
    gx: [u32; 4],
    want_gx: usize,
    max_heavy: usize,
) {
    if let Some(slot) = gx.iter().position(|&g| g as usize == want_gx && g > 0) {
        enc.dispatch_threadgroups_indirect(
            sc.buffer(),
            heavy_ind_off + slot * 12,
            MTLSize::x(M5_FP4_TG_THREADS),
        );
    } else {
        enc.dispatch_threadgroups(
            MTLSize::new(want_gx, max_heavy, 1),
            MTLSize::x(M5_FP4_TG_THREADS),
        );
    }
}

/// Try to encode the heavy bucket (`m_exp >= m_cross`) of `Prim::FastGatherGgufMatmul(fmt)`
/// via Metal 4.0 `t1_m5_moe_fp4_mm32_{fmt}_{dt}` (`BN = 64`, `128` threads/TG).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_moe_heavy_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    dt: Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    sc: &Storage,
    heavy_ind_off: usize,
    gx: [u32; 4],
    p: &GatherParams,
    n: usize,
    max_heavy: usize,
) -> Result<bool> {
    let mode = active_mode(ctx.caps);
    if mode == M5TensorMode::Disabled
        || !supports_m5_fp4_gguf(fmt)
        || !matches!(dt, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        || p.aux != 0
        || !moe_dims_safe(p, fmt)
    {
        return Ok(false);
    }
    if buffers_may_alias(out.buffer(), ins[0].buffer())
        || buffers_may_alias(out.buffer(), ins[2].buffer())
        || buffers_may_alias(out.buffer(), ins[3].buffer())
        || buffers_may_alias(out.buffer(), sc.buffer())
    {
        return Ok(false);
    }
    let kname = format!("t1_m5_moe_fp4_mm32_{}_{}", fmt.name(), dt.name());
    let Some(pso) = acquire_pipeline(ctx, &kname, mode)? else {
        return Ok(false);
    };
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(7, sc.buffer(), 0);
    dispatch_heavy_indirect(enc, sc, heavy_ind_off, gx, n.div_ceil(M5_FP4_TILE_N), max_heavy);
    record_m5_dispatch();
    Ok(true)
}

/// Try to encode the heavy bucket (`m_exp >= m_cross`) of `Prim::FastGatherGgufAct { fmt, is_geglu }`
/// via Metal 4.0 `t1_m5_moe_fp4_mm32_act_{fmt}_{dt}` (`BN = 32`, `128` threads/TG).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_moe_heavy_act_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    dt: Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    sc: &Storage,
    heavy_ind_off: usize,
    gx: [u32; 4],
    p: &GatherParams,
    n: usize,
    max_heavy: usize,
) -> Result<bool> {
    let mode = active_mode(ctx.caps);
    if mode == M5TensorMode::Disabled
        || !supports_m5_fp4_gguf(fmt)
        || !matches!(dt, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        || p.aux > 1
        || !moe_dims_safe(p, fmt)
    {
        return Ok(false);
    }
    if buffers_may_alias(out.buffer(), ins[0].buffer())
        || buffers_may_alias(out.buffer(), ins[2].buffer())
        || buffers_may_alias(out.buffer(), ins[3].buffer())
        || buffers_may_alias(out.buffer(), ins[4].buffer())
        || buffers_may_alias(out.buffer(), ins[5].buffer())
        || buffers_may_alias(out.buffer(), sc.buffer())
    {
        return Ok(false);
    }
    let kname = format!("t1_m5_moe_fp4_mm32_act_{}_{}", fmt.name(), dt.name());
    let Some(pso) = acquire_pipeline(ctx, &kname, mode)? else {
        return Ok(false);
    };
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, sc.buffer(), 0);
    dispatch_heavy_indirect(enc, sc, heavy_ind_off, gx, n.div_ceil(M5_FP4_ACT_TILE_N), max_heavy);
    record_m5_dispatch();
    Ok(true)
}
