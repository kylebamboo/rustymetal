//! Tier T1 transposed GGUF `simdgroup_matrix` backward GEMM dispatch (`--fast-train` `dX = dY @ W`).
//! Dispatches `t1_gguf_mm_t_{q4_k,q4_0,mxfp4}_{bf16,f16,f32}` (`BM=32, BN_step=32, BK_out=64, NSG=4`,
//! `8,192 B` SRAM, zero transpose) for `Prim::FastGgufMatmulT`.

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use crate::Result;
use kernels::MatmulParams;
use kernels::metal::MTLSize;
use reference::gguf::GgufFormat;
use std::sync::Arc;

/// Formats backed by Tier T1 `t1_{gguf,moe_gguf}_mm_t_<fmt>_<dt>` `simdgroup_matrix` backward kernels.
pub(crate) const fn supports_t1_gguf_mm_t(fmt: GgufFormat) -> bool {
    matches!(fmt, GgufFormat::Q4K | GgufFormat::Q4_0 | GgufFormat::MXFP4)
}

const T1_MM_T_BM: usize = 32;
const T1_MM_T_BK_OUT: usize = 64;
const T1_MM_T_THREADS: usize = 128;

fn pack_t1_gguf_params(p: &MatmulParams) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..4].copy_from_slice(&p.m.to_ne_bytes());
    out[4..8].copy_from_slice(&p.n.to_ne_bytes());
    out[8..12].copy_from_slice(&p.k.to_ne_bytes());
    out[12..16].copy_from_slice(&p.batch.to_ne_bytes());
    out[16..24].copy_from_slice(&p.a_bs.to_ne_bytes());
    out[24..32].copy_from_slice(&p.a_rs.to_ne_bytes());
    out[32..40].copy_from_slice(&p.a_cs.to_ne_bytes());
    out[40..48].copy_from_slice(&p.a_off.to_ne_bytes());
    out
}

/// Try to encode `Prim::FastGgufMatmulT(fmt)` (`p.m = M`, `p.n = K_w` output cols, `p.k = N_w`
/// contraction length) via `t1_gguf_mm_t_<fmt>_<dt>`. Returns `Ok(true)` if encoded, or `Ok(false)`
/// to fall back cleanly to T2 `gguf_qmatmul_t`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_t_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    fmt: GgufFormat,
    p: &MatmulParams,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<bool> {
    if !ctx.caps.simdgroup_f16_f32
        || !supports_t1_gguf_mm_t(fmt)
        || p.m == 0
        || p.n == 0
        || p.batch == 0
        || !(p.n as usize).is_multiple_of(fmt.block_elems())
    {
        return Ok(false);
    }
    let kname = format!("t1_gguf_mm_t_{}_{}", fmt.name(), node.dtype().name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 1..3 {
        enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &pack_t1_gguf_params(p));
    let groups = MTLSize::new(
        (p.n as usize).div_ceil(T1_MM_T_BK_OUT),
        (p.m as usize).div_ceil(T1_MM_T_BM),
        p.batch as usize,
    );
    enc.dispatch_threadgroups(groups, MTLSize::x(T1_MM_T_THREADS));
    Ok(true)
}
