//! Tier T1 batched MoE `simdgroup_matrix` dispatch (`ExecMode::Fast`).
//! Consumes the existing deterministic `moe_bucket` tile list (`sc`) for `Prim::FastGatherMatmul`
//! and `Prim::FastGatherGgufMatmul`.

use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::fast_quant::supports_t1_fused_gguf;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams, THREADGROUP};
use std::sync::Arc;

/// Dispatch a bucketed T1 MoE kernel using GPU indirect args `{want_gx, n_active_items, 1}` when
/// `want_gx` matches one of the 4 slots written by `moe_bucket` (zero empty TGs, zero CPU sync),
/// falling back to a host-sized `max_items` grid otherwise.
fn dispatch_bucketed(
    enc: &crate::eval::NodeEncoder<'_>,
    sc: &Storage,
    ind_off: usize,
    gx: [u32; 4],
    want_gx: usize,
    max_items: usize,
    tg_threads: usize,
) {
    if let Some(slot) = gx.iter().position(|&g| g as usize == want_gx && g > 0) {
        enc.dispatch_threadgroups_indirect(sc.buffer(), ind_off + slot * 12, MTLSize::x(tg_threads));
    } else {
        enc.dispatch_threadgroups(MTLSize::new(want_gx, max_items, 1), MTLSize::x(tg_threads));
    }
}

/// Try to encode a bucketed T1 MoE matmul (`Prim::FastGatherMatmul` or `Prim::FastGatherGgufMatmul`)
/// using coalesced bucketed QMV (`t1_moe_gguf_bucket_qmv_*`) or hardware `simdgroup_matrix`
/// (`256` threads `64x64x64` or `128` threads `32x64x32`).
/// Returns `Ok(true)` if encoded, or `Ok(false)` to fall back to the T2 bucketed kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_bucketed(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    sc: &Storage,
    ind_off: usize,
    gx: [u32; 4],
    p: &mut GatherParams,
    n: usize,
    max_items: usize,
    small: bool,
) -> Result<bool> {
    if p.k == 0 {
        return Ok(false);
    }
    let (variant, tg_threads) = if small { ("mm32", 128usize) } else { ("mm64", 256usize) };
    match prim {
        Prim::FastGatherGgufMatmul(fmt) if supports_t1_fused_gguf(fmt) => {
            let rows = (p.t as usize) * (p.kk as usize);
            let sparse_qmv = rows <= (p.e as usize).saturating_mul(super::FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT)
                && (p.k as usize).is_multiple_of(32);
            if sparse_qmv {
                let kname = format!("t1_moe_gguf_bucket_qmv_{}_{}", fmt.name(), node.dtype().name());
                enc.set_pipeline(&*ctx.pipeline(&kname)?);
                enc.set_buffer(0, ins[0].buffer(), 0);
                for j in 2..4 {
                    enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
                }
                enc.set_buffer(3, ins[0].buffer(), 0);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_bytes(5, &p.to_bytes());
                enc.set_buffer(7, sc.buffer(), 0);
                dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
                return Ok(true);
            }
            if !ctx.caps.simdgroup_f16_f32 {
                return Ok(false);
            }
            let kname = format!("t1_moe_gguf_{variant}_{}_{}", fmt.name(), node.dtype().name());
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 2..4 {
                enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(64), max_items, tg_threads);
            Ok(true)
        }
        Prim::FastGatherMatmul if ctx.caps.simdgroup_f16_f32 => {
            let w = &inputs[2];
            let ws = w.strides();
            (p.w_es, p.w_ns, p.w_ks, p.w_off) = (ws[0] as i64, ws[1] as i64, ws[2] as i64, w.offset() as i64);
            let tag = crate::eval::matmul::dtype_tag(inputs[0].dtype(), node.dtype());
            let kname = format!("t1_moe_dense_{variant}_{tag}");
            enc.set_pipeline(&*ctx.pipeline(&kname)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[2].buffer(), 0);
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_buffer(7, sc.buffer(), 0);
            dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(64), max_items, tg_threads);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Static eligibility predicate for the pair-interleaved Q4_0 MoE decode kernels
/// (`t1_moe_gguf_q40_{qmv,act}_nr2_sg{2,4}_<dt>`, `msl/fast/moe_q40_t1.metal`):
/// `fmt == Q4_0`, unbucketed `rows < 32`, `K % 32 == 0`, non-OAI (`aux <= 1`), and 16-byte-aligned
/// contiguous activation rows (`vec<T, 4>` loads). Falls back deterministically to generic
/// `t1_moe_gguf_qmv[_act]` otherwise.
fn use_moe_q40_il(fmt: reference::gguf::GgufFormat, p: &GatherParams, k: usize, rows: usize) -> bool {
    fmt == reference::gguf::GgufFormat::Q4_0
        && rows < super::FAST_GATHER_BUCKET_MIN_ROWS
        && k.is_multiple_of(32)
        && p.aux <= 1
        && p.x_cs == 1
        && p.x_off % 4 == 0
        && (p.t <= 1 || p.x_ts % 4 == 0)
        && (p.kk <= 1 || p.x_js % 4 == 0)
}

/// Profile-label predicate mirroring [`use_moe_q40_il`] for `Prim::FastGatherGgufMatmul(Q4_0)` and
/// `Prim::FastGatherGgufAct { fmt: Q4_0, .. }`.
pub(crate) fn is_moe_q40_decode(x: &Array, w: &Array) -> bool {
    if x.ndim() != 3 || w.ndim() < 1 {
        return false;
    }
    let (t, kk, k) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let rows = t * kk;
    let e = w.shape()[0];
    let st = x.strides();
    !super::use_fast_bucketed_moe(rows, e)
        && rows < super::FAST_GATHER_BUCKET_MIN_ROWS
        && k > 0
        && k.is_multiple_of(32)
        && st[2] == 1
        && x.offset().is_multiple_of(4)
        && (t <= 1 || st[0] % 4 == 0)
        && (kk <= 1 || st[1] % 4 == 0)
}

/// Encode `Prim::FastGatherGgufMatmul(fmt)` decode rows (`rows < FAST_GATHER_BUCKET_MIN_ROWS`)
/// with `t1_moe_gguf_q40_qmv` (interleaved Q4_0) or generic `t1_moe_gguf_qmv` (`0` SRAM, `0` TG barriers).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_qmv(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    p: &GatherParams,
    n: usize,
    k: usize,
    rows: usize,
) -> Result<bool> {
    if !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Ok(false);
    }
    let (kname, cols, tg_threads) = if use_moe_q40_il(fmt, p, k, rows) {
        (format!("t1_moe_gguf_q40_qmv_nr2_sg2_{}", dt.name()), 4usize, 64usize)
    } else {
        (format!("t1_moe_gguf_qmv_{}_{}", fmt.name(), dt.name()), 8usize, 128usize)
    };
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, ins[0].buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(6, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(cols), rows, 1), MTLSize::x(tg_threads));
    Ok(true)
}

/// Resolve or build the `SMALL_TILE_M` `moe_bucket` scratch for bucketed QMV kernels.
#[allow(clippy::too_many_arguments)]
fn resolve_small_bucket<'a>(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    idx_buf: &Storage,
    bucket: super::MoeBucket<'a>,
    p: &mut GatherParams,
    rows: usize,
    e: usize,
    what: &str,
) -> Result<(&'a Storage, usize, [u32; 4], usize, usize)> {
    let bm = MatmulParams::SMALL_TILE_M;
    let max_items = rows.div_ceil(bm) + e + 1;
    if max_items > 65535 {
        return Err(Error::Unsupported(format!("{what} over {rows} rows and {e} experts: too many tiles")));
    }
    p.max_items = max_items as u32;
    let (sc, ind_off, gx, built) = match bucket {
        super::MoeBucket::Build { sc, ind_off, gx } => {
            enc.set_pipeline(&*ctx.pipeline("moe_bucket")?);
            enc.set_buffer(0, idx_buf.buffer(), 0);
            enc.set_buffer(1, sc.buffer(), 0);
            enc.set_bytes(2, &p.to_bytes());
            enc.set_value(3, bm as u32);
            enc.set_bytes(4, &super::gx_bytes(gx));
            enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
            (sc, ind_off, gx, 1usize)
        }
        super::MoeBucket::Reuse { sc, ind_off, gx } => (sc, ind_off, gx, 0usize),
        super::MoeBucket::None => {
            return Err(Error::Internal(format!("bucketed {what} without moe_bucket scratch")));
        }
    };
    Ok((sc, ind_off, gx, max_items, built))
}

/// Encode `Prim::FastGatherGgufAct { fmt, is_geglu }` using either indirect-dispatched bucketed
/// `t1_moe_gguf_bucket_qmv_act` (`rows >= 32`) or unbucketed `t1_moe_gguf_qmv_act` (`rows < 32`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_act(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    is_geglu: bool,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<Option<usize>> {
    if !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Ok(None);
    }
    p.aux = u32::from(is_geglu);
    if super::use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) =
            resolve_small_bucket(ctx, enc, &ins[1], bucket, p, rows, e, "gather_gguf_act")?;
        let kname = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        enc.set_buffer(8, ins[0].buffer(), 0);
        enc.set_buffer(9, ins[0].buffer(), 0);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(Some(built + 1));
    }
    if use_moe_q40_il(fmt, p, k, rows) {
        let kname = format!("t1_moe_gguf_q40_act_nr2_sg4_{}", dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, ins[1].buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
        return Ok(Some(1));
    }
    let kname = format!("t1_moe_gguf_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, ins[1].buffer(), 0);
    enc.set_buffer(8, ins[0].buffer(), 0);
    enc.set_buffer(9, ins[0].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(Some(1))
}

/// Encode `Prim::FastGatherGgufSwiGluOai` (fused gate + gate_bias + up + up_bias + clamped
/// `swiglu_oai`) using `t1_moe_gguf_bucket_qmv_act` or `t1_moe_gguf_qmv_act` with `aux = 2`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_oai(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    alpha_bits: u32,
    limit_bits: u32,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<usize> {
    if !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Err(Error::Unsupported("FastGatherGgufSwiGluOai requires T1 GGUF QMV support".into()));
    }
    p.aux = 2;
    p.w_ns = i64::from(alpha_bits);
    p.w_ks = i64::from(limit_bits);
    let gb_off = inputs[6].offset() * inputs[6].dtype().size();
    let ub_off = inputs[7].offset() * inputs[7].dtype().size();
    if super::use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) =
            resolve_small_bucket(ctx, enc, &ins[1], bucket, p, rows, e, "gather_gguf_swiglu_oai")?;
        let kname = format!("t1_moe_gguf_bucket_qmv_act_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        enc.set_buffer(8, ins[6].buffer(), gb_off);
        enc.set_buffer(9, ins[7].buffer(), ub_off);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(built + 1);
    }
    let kname = format!("t1_moe_gguf_qmv_act_{}_{}", fmt.name(), dt.name());
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
        enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p.to_bytes());
    enc.set_buffer(7, ins[1].buffer(), 0);
    enc.set_buffer(8, ins[6].buffer(), gb_off);
    enc.set_buffer(9, ins[7].buffer(), ub_off);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(8), rows, 1), MTLSize::x(128));
    Ok(1)
}

/// Encode `Prim::FastGatherGgufMatmulBias` (fused gathered GGUF matvec + expert bias) using
/// `t1_moe_gguf_bucket_qmv` or `t1_moe_gguf_qmv` with `aux = 1`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_qmv_bias(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    fmt: reference::gguf::GgufFormat,
    dt: crate::Dtype,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: super::MoeBucket<'_>,
    p: &mut GatherParams,
    n: usize,
    k: usize,
    e: usize,
    rows: usize,
) -> Result<usize> {
    if !supports_t1_fused_gguf(fmt) || !k.is_multiple_of(32) {
        return Err(Error::Unsupported("FastGatherGgufMatmulBias requires T1 GGUF QMV support".into()));
    }
    p.aux = 1;
    let b_off = inputs[4].offset() * inputs[4].dtype().size();
    if super::use_fast_bucketed_moe(rows, e) {
        let (sc, ind_off, gx, max_items, built) =
            resolve_small_bucket(ctx, enc, &ins[1], bucket, p, rows, e, "gather_gguf_matmul_bias")?;
        let kname = format!("t1_moe_gguf_bucket_qmv_{}_{}", fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, ins[0].buffer(), 0);
        for j in 2..4 {
            enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(3, ins[4].buffer(), b_off);
        enc.set_buffer(4, out.buffer(), 0);
        enc.set_bytes(5, &p.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        dispatch_bucketed(enc, sc, ind_off, gx, n.div_ceil(8), max_items, 128);
        return Ok(built + 1);
    }
    let (kname, cols, tg_threads) = if use_moe_q40_il(fmt, p, k, rows) {
        (format!("t1_moe_gguf_q40_qmv_nr2_sg2_{}", dt.name()), 4usize, 64usize)
    } else {
        (format!("t1_moe_gguf_qmv_{}_{}", fmt.name(), dt.name()), 8usize, 128usize)
    };
    enc.set_pipeline(&*ctx.pipeline(&kname)?);
    enc.set_buffer(0, ins[0].buffer(), 0);
    for j in 2..4 {
        enc.set_buffer(j - 1, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
    }
    enc.set_buffer(3, ins[4].buffer(), b_off);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p.to_bytes());
    enc.set_buffer(6, ins[1].buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(n.div_ceil(cols), rows, 1), MTLSize::x(tg_threads));
    Ok(1)
}

/// Static eligibility predicate for fused Fast-tier `route_v3` sigmoid top-k + combine
/// (`Prim::FastMoeRouteV3TopK` + `Prim::FastMoeCombineSigmoid`, `msl/fast/moe_route_t1.metal`,
/// `docs/FP_CONTRACT_LFM2.md` §5.2):
/// `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && n_group == 1 && sigmoid_routing && E <= 512 && top_k <= 16`.
pub(super) fn can_fast_route_v3_sigmoid(
    logits: &Array,
    top_k: usize,
    cfg: &super::V3RoutingConfig,
    exp_probs_b: Option<&Array>,
    dt: crate::Dtype,
    mm: crate::MatmulImpl,
    d: usize,
) -> bool {
    if mm != crate::MatmulImpl::Fast
        || logits.device() != crate::Device::Gpu
        || !crate::eval::fast_norm::fast_fusion_enabled()
        || cfg.n_group != 1
        || !cfg.sigmoid_routing
        || d == 0
    {
        return false;
    }
    let &[t, e] = logits.shape() else { return false };
    t > 0
        && (1..=16).contains(&top_k)
        && top_k <= e
        && e <= 512
        && dt.is_float()
        && (logits.dtype() == dt || logits.dtype() == crate::Dtype::F32)
        && exp_probs_b.is_none_or(|b| {
            b.dtype() == crate::Dtype::F32
                && (b.shape() == [e] || b.shape() == [1, e])
                && b.device() == logits.device()
        })
        && t.checked_mul(top_k)
            .and_then(|tk| tk.checked_mul(d))
            .is_some_and(|sz| u32::try_from(sz).is_ok())
}

fn prep_logits_rows(logits: &Array) -> Result<Array> {
    if logits.strides()[1] == 1
        && logits.strides()[0] >= 0
        && u32::try_from(logits.strides()[0]).is_ok()
    {
        Ok(logits.clone())
    } else {
        logits.try_contiguous()
    }
}

/// Build `Prim::FastMoeRouteV3TopK` (`U32 [T, top_k]`, ascending expert IDs).
pub(crate) fn try_fast_moe_route_v3_topk(
    logits: &Array,
    top_k: usize,
    exp_probs_b: Option<&Array>,
) -> Result<Array> {
    let &[t, e] = logits.shape() else {
        return Err(crate::array::invalid(format!(
            "fast_moe_route_v3_topk: expected [T, E], got {:?}",
            logits.shape()
        )));
    };
    let ok = t > 0
        && (1..=16).contains(&top_k)
        && top_k <= e
        && e <= 512
        && logits.dtype().is_float()
        && exp_probs_b.is_none_or(|b| {
            b.dtype() == crate::Dtype::F32
                && (b.shape() == [e] || b.shape() == [1, e])
                && b.device() == logits.device()
        });
    if !ok {
        return Err(crate::array::invalid(format!(
            "fast_moe_route_v3_topk: logits {:?} {:?}, top_k {top_k}",
            logits.shape(),
            logits.dtype()
        )));
    }
    let mut ins = vec![prep_logits_rows(logits)?];
    if let Some(bias) = exp_probs_b {
        ins.push(bias.try_contiguous()?);
    }
    Array::op(
        Prim::FastMoeRouteV3TopK { k: top_k as u32 },
        crate::Dtype::U32,
        vec![t, top_k],
        logits.device(),
        ins,
    )
}

/// Build `Prim::FastMoeCombineSigmoid` (`[T, D]`, zero intermediate `w` buffer).
pub(crate) fn try_fast_moe_combine_sigmoid(
    y: &Array,
    logits: &Array,
    idx: &Array,
    norm: bool,
    scale: f32,
) -> Result<Array> {
    let (&[t, top_k, d], &[lt, e]) = (y.shape(), logits.shape()) else {
        return Err(crate::array::invalid(format!(
            "fast_moe_combine_sigmoid: expected y [T, k, D] and logits [T, E], got {:?} and {:?}",
            y.shape(),
            logits.shape()
        )));
    };
    let ok = t > 0
        && d > 0
        && lt == t
        && (1..=16).contains(&top_k)
        && top_k <= e
        && e <= 512
        && y.dtype().is_float()
        && (logits.dtype() == y.dtype() || logits.dtype() == crate::Dtype::F32)
        && logits.device() == y.device()
        && idx.shape() == [t, top_k]
        && idx.dtype() == crate::Dtype::U32
        && idx.device() == y.device()
        && t.checked_mul(top_k)
            .and_then(|tk| tk.checked_mul(d))
            .is_some_and(|sz| u32::try_from(sz).is_ok());
    if !ok {
        return Err(crate::array::invalid(format!(
            "fast_moe_combine_sigmoid: y {:?} {:?}, logits {:?} {:?}, idx {:?} {:?}",
            y.shape(),
            y.dtype(),
            logits.shape(),
            logits.dtype(),
            idx.shape(),
            idx.dtype()
        )));
    }
    Array::op(
        Prim::FastMoeCombineSigmoid { norm, scale_bits: scale.to_bits() },
        y.dtype(),
        vec![t, d],
        y.device(),
        vec![y.try_contiguous()?, prep_logits_rows(logits)?, idx.try_contiguous()?],
    )
}

/// Lazy `MoeTrace.weights` graph built only when a caller explicitly requests `forward_traced_*`.
pub(super) fn lazy_v3_weights(
    logits: &Array,
    idx: &Array,
    norm: bool,
    scale: f32,
    dt: crate::Dtype,
) -> Result<Array> {
    let dev = logits.device();
    let probs = super::sigmoid(&logits.try_astype(crate::Dtype::F32)?, crate::Dtype::F32)?;
    let mut w = probs.try_gather_last(idx)?;
    if norm {
        let eps = Array::from_slice(&[1e-20f32], &[1], dev)?;
        let denom = w.try_sum_axes(&[-1], true)?.try_binary(&eps, crate::BinaryOp::Add)?;
        w = w.try_binary(&denom, crate::BinaryOp::Div)?;
    }
    if scale != 1.0 {
        let sc = Array::from_slice(&[scale], &[1], dev)?;
        w = w.try_binary(&sc, crate::BinaryOp::Mul)?;
    }
    w.try_astype(dt)
}

/// Encode `Prim::FastMoeRouteV3TopK` on GPU via `t1_moe_route_v3_topk_<lt>`.
pub(crate) fn encode_route_v3_topk_gpu(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    k: u32,
    _node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let logits = &inputs[0];
    let &[t, e] = logits.shape() else {
        return Err(Error::Internal("FastMoeRouteV3TopK requires 2-D logits".into()));
    };
    if t == 0 || k == 0 {
        return Ok(0);
    }
    let l_stride = if t <= 1 { e } else { logits.strides()[0] as usize };
    let has_bias = inputs.len() >= 2;
    let mut p = [0u8; 32];
    p[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(e as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&k.to_ne_bytes());
    p[12..16].copy_from_slice(&(l_stride as u32).to_ne_bytes());
    p[16..20].copy_from_slice(&u32::from(has_bias).to_ne_bytes());
    let pso = ctx.pipeline(&format!("t1_moe_route_v3_topk_{}", logits.dtype().name()))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), logits.offset() * logits.dtype().size());
    if has_bias {
        enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * inputs[1].dtype().size());
    } else {
        enc.set_buffer(1, ins[0].buffer(), 0);
    }
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &p);
    enc.dispatch_threadgroups(MTLSize::x(t.div_ceil(4)), MTLSize::x(128));
    Ok(1)
}

/// Encode `Prim::FastMoeCombineSigmoid` on GPU via `t1_moe_combine_sigmoid_<lt>_<dt>`.
pub(crate) fn encode_combine_sigmoid_gpu(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    (norm, scale_bits): (bool, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let (y, logits, idx) = (&inputs[0], &inputs[1], &inputs[2]);
    let (&[t, top_k, d], &[_, e]) = (y.shape(), logits.shape()) else {
        return Err(Error::Internal("FastMoeCombineSigmoid invalid input shapes".into()));
    };
    if t == 0 || d == 0 {
        return Ok(0);
    }
    let l_stride = if t <= 1 { e } else { logits.strides()[0] as usize };
    let has_scale = f32::from_bits(scale_bits) != 1.0f32;
    let mut p = [0u8; 32];
    p[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&(d as u32).to_ne_bytes());
    p[12..16].copy_from_slice(&(e as u32).to_ne_bytes());
    p[16..20].copy_from_slice(&(l_stride as u32).to_ne_bytes());
    p[20..24].copy_from_slice(&u32::from(norm).to_ne_bytes());
    p[24..28].copy_from_slice(&u32::from(has_scale).to_ne_bytes());
    p[28..32].copy_from_slice(&scale_bits.to_ne_bytes());
    let pso = ctx.pipeline(&format!(
        "t1_moe_combine_sigmoid_{}_{}",
        logits.dtype().name(),
        node.dtype().name()
    ))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), y.offset() * y.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), logits.offset() * logits.dtype().size());
    enc.set_buffer(2, ins[2].buffer(), idx.offset() * idx.dtype().size());
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &p);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(256), t, 1), MTLSize::x(256));
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{try_fast_moe_combine_sigmoid, try_fast_moe_route_v3_topk};
    use crate::{Array, Device, Error};

    #[test]
    fn fast_moe_v3_prims_refuse_cpu_and_autodiff_with_verbatim_strings() {
        let logits_cpu = Array::from_slice(&[0.1f32, 0.4, -0.2, 0.8], &[1, 4], Device::Cpu).unwrap();
        let bias_cpu = Array::from_slice(&[0.0f32; 4], &[4], Device::Cpu).unwrap();
        let idx_node = try_fast_moe_route_v3_topk(&logits_cpu, 2, Some(&bias_cpu)).unwrap();
        match idx_node.to_bits() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastMoeRouteV3TopK is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        let y_cpu = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
        let idx_cpu = Array::from_indices(&[1u32, 3], &[1, 2], Device::Cpu).unwrap();
        let comb_cpu = try_fast_moe_combine_sigmoid(&y_cpu, &logits_cpu, &idx_cpu, true, 1.0).unwrap();
        match comb_cpu.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastMoeCombineSigmoid is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        let logits_gpu = Array::from_slice(&[0.1f32, 0.4, -0.2, 0.8], &[1, 4], Device::Gpu).unwrap();
        let y_gpu = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
        let idx_gpu = Array::from_indices(&[1u32, 3], &[1, 2], Device::Gpu).unwrap();
        let err_comb = crate::grad::value_and_grad(
            |p| {
                try_fast_moe_combine_sigmoid(&p[0], &logits_gpu, &idx_gpu, true, 1.0)?
                    .try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&y_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err_comb, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected combine autodiff error: {err_comb:?}"
        );

        let err_route = crate::grad::value_and_grad(
            |p| {
                let idx = try_fast_moe_route_v3_topk(&p[0], 2, None)?;
                p[0].try_gather_last(&idx)?.try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&logits_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err_route, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected route autodiff error: {err_route:?}"
        );
    }

    #[test]
    fn is_moe_q40_decode_matches_use_moe_q40_il_and_qmv_refusal_strings() {
        use crate::array::Prim;
        use reference::gguf::GgufFormat;
        let w = Array::from_slice(&[0.0f32; 8], &[8, 1, 1], Device::Cpu).unwrap();
        let check = |x: &Array, want: bool| {
            let (t, kk, k, st) = (x.shape()[0], x.shape()[1], x.shape()[2], x.strides());
            let p = kernels::GatherParams {
                x_ts: st[0] as i64, x_js: st[1] as i64, x_cs: st[2] as i64, x_off: x.offset() as i64,
                t: t as u32, kk: kk as u32, k: k as u32, e: 8, ..Default::default()
            };
            let il = !super::super::use_fast_bucketed_moe(t * kk, 8)
                && k > 0 && super::use_moe_q40_il(GgufFormat::Q4_0, &p, k, t * kk);
            assert_eq!(super::is_moe_q40_decode(x, &w), want);
            assert_eq!(il, want);
        };
        check(&Array::from_slice(&[0.0f32; 512], &[1, 8, 64], Device::Cpu).unwrap(), true);
        check(&Array::from_slice(&[0.0f32; 1024], &[4, 4, 64], Device::Cpu).unwrap(), true);
        check(&Array::from_slice(&[0.0f32; 2048], &[4, 8, 64], Device::Cpu).unwrap(), false);
        check(&Array::from_slice(&[0.0f32; 130], &[1, 2, 65], Device::Cpu).unwrap().try_slice(2, 1, 65).unwrap(), false);
        check(&Array::from_slice(&[0.0f32; 192], &[1, 4, 48], Device::Cpu).unwrap(), false);
        check(&Array::from_slice(&[0.0f32; 512], &[1, 64, 8], Device::Cpu).unwrap().try_transpose(&[0, 2, 1]).unwrap(), false);
        assert!(!super::is_moe_q40_decode(&Array::from_slice(&[0.0f32; 64], &[1, 64], Device::Cpu).unwrap(), &w));
        let xg = Array::from_slice(&[0.0f32; 64], &[1, 1, 64], Device::Gpu).unwrap();
        let ig = Array::from_indices(&[0u32], &[1, 1], Device::Gpu).unwrap();
        let qg = Array::from_indices(&[0u32; 16], &[1, 1, 16], Device::Gpu).unwrap();
        let bg = Array::from_slice(&[0.0f32], &[1, 1], Device::Gpu).unwrap();
        let oai = Array::op(
            Prim::FastGatherGgufSwiGluOai { fmt: GgufFormat::TQ2_0, alpha_bits: 1.0f32.to_bits(), limit_bits: 7.0f32.to_bits() },
            crate::Dtype::F32, vec![1, 1, 1], Device::Gpu,
            vec![xg.clone(), ig.clone(), qg.clone(), qg.clone(), qg.clone(), qg.clone(), bg.clone(), bg.clone()],
        ).unwrap();
        assert!(matches!(oai.to_vec(), Err(Error::Unsupported(m)) if m == "FastGatherGgufSwiGluOai requires T1 GGUF QMV support"));
        let mb = Array::op(Prim::FastGatherGgufMatmulBias(GgufFormat::TQ2_0), crate::Dtype::F32, vec![1, 1, 1], Device::Gpu, vec![xg, ig, qg.clone(), qg, bg]).unwrap();
        assert!(matches!(mb.to_vec(), Err(Error::Unsupported(m)) if m == "FastGatherGgufMatmulBias requires T1 GGUF QMV support"));
    }
}
