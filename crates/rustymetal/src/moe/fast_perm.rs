//! Tier T1 permuted bucketed GGUF MoE prefill (`ExecMode::Fast`, Lock 3b, `msl/fast/moe_perm_t1.metal`).
//!
//! For layer-level `SparseMoe` and `Gemma4MoeBranch` prefill (`M >= 16`, `rows > E * 4`),
//! executes one composite graph node (`Prim::FastMoePermGguf`) without exposing permuted
//! intermediate tensors on standalone `FastGatherGgufAct` / `FastGatherGgufMatmul` ops and
//! without altering the T2-compatible `moe_bucket` / `moe_bucket_sram` scratch layout:
//!   1. Reuse or build `bm = 16` `moe_bucket` / `moe_bucket_sram` (`cnt = order + R` untouched).
//!   2. `t1_moe_perm_gather_<dt>`: gather `H [T, D]` once into bucket-contiguous `half`
//!      `X_perm [R, D]` and write `inv_perm[order[p]] = p` into a separate transient `U32 [R]` buffer.
//!   3. `t1_moe_gguf_mm16_act_perm_<fmt>`: contiguous `half4` reads -> `A_perm: half [R, I]`.
//!   4. `t1_moe_gguf_mm16_perm_<fmt>_<dt>`: contiguous `half4` reads -> `Y_perm: T [R, D]`
//!      (reusing `X_perm`'s transient buffer after the encoder's buffer barrier).
//!   5. `t1_moe_combine_perm_<dt>` or `t1_moe_combine_perm_sigmoid_<lt>_<dt>`: coalesced `inv_perm`
//!      weighted combine fusing `w_route * down_exps_scale` (Gemma 4) or v3 sigmoid weights + optional
//!      `+ sh` / `+ res`.

use super::{
    FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT, MoeBucket, MoeBucketSpec, fusable_experts,
    use_fast_bucketed_moe,
};
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::eval::fast_quant::supports_t1_fused_gguf;
use crate::{Device, Dtype, Error, GgufWeight, MatmulImpl, Result};
use kernels::metal::MTLSize;
use kernels::{GatherParams, MatmulParams, THREADGROUP};
use std::sync::Arc;

/// Minimum token count (`M = T`) for the permuted `X_perm -> A_perm -> Y_perm -> inv_perm` combine path.
pub(crate) const FAST_MOE_PERM_MIN_TOKENS: usize = 16;

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

/// Static eligibility predicate for `Prim::FastMoePermGguf` (`docs/fp-contract/moe.md`).
/// Keeps `mm_down == Exact` (Mistral Small 4), `reap_collect`, `sigmoid_pre_input` (Llama 4),
/// decode/small-batch (`M < 16` or `rows <= E * 4`), and CPU/non-Apple7 off the permuted path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn can_fast_moe_perm_gguf(
    h: &Array,
    idx: &Array,
    gate: &GgufWeight,
    up: &GgufWeight,
    down: &GgufWeight,
    mm: MatmulImpl,
    mm_down: MatmulImpl,
    down_scale: Option<&Array>,
    sh: Option<&Array>,
    res: Option<&Array>,
) -> bool {
    if mm != MatmulImpl::Fast
        || mm_down != MatmulImpl::Fast
        || h.device() != Device::Gpu
        || !crate::eval::fast_norm::fast_fusion_enabled()
        || !crate::context().ok().is_some_and(|c| c.caps.simdgroup_f16_f32)
    {
        return false;
    }
    let &[t, d] = h.shape() else { return false };
    let &[it, top_k] = idx.shape() else { return false };
    let &[e, im, gk] = gate.shape() else { return false };
    let &[de, dn, dk] = down.shape() else { return false };
    if t < FAST_MOE_PERM_MIN_TOKENS
        || it != t
        || top_k == 0
        || e == 0
        || de != e
        || gk != d
        || dn != d
        || dk != im
        || !h.dtype().is_float()
        || idx.dtype() != Dtype::U32
        || idx.device() != Device::Gpu
        || gate.device() != Device::Gpu
        || up.device() != Device::Gpu
        || down.device() != Device::Gpu
        || !fusable_experts(gate, up)
        || !supports_t1_fused_gguf(gate.format())
        || !supports_t1_fused_gguf(down.format())
        || d == 0
        || !d.is_multiple_of(32)
        || im == 0
        || !im.is_multiple_of(16)
    {
        return false;
    }
    let Some(rows) = t.checked_mul(top_k) else { return false };
    if !use_fast_bucketed_moe(rows, e)
        || rows <= e.saturating_mul(FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT)
        || rows.div_ceil(MatmulParams::T1_MOE_MM16_BM).saturating_add(e).saturating_add(1) > 65535
        || kernels::row_len(e).is_err()
    {
        return false;
    }
    let dt = h.dtype();
    u32::try_from(t).is_ok()
        && u32::try_from(top_k).is_ok()
        && u32::try_from(d).is_ok()
        && u32::try_from(im).is_ok()
        && u32::try_from(rows).is_ok()
        && e.checked_mul(gate.expert_stride_rows()).is_some_and(|r| u32::try_from(r).is_ok())
        && e.checked_mul(down.expert_stride_rows()).is_some_and(|r| u32::try_from(r).is_ok())
        && rows.checked_mul(d).and_then(|n| n.checked_mul(dt.size().max(2))).is_some()
        && rows.checked_mul(im).and_then(|n| n.checked_mul(2)).is_some()
        && down_scale.is_none_or(|ds| ds.ndim() == 1 && ds.size() == e && ds.dtype() == Dtype::F32 && ds.device() == Device::Gpu)
        && sh.is_none_or(|s| s.shape() == [t, d] && s.dtype() == dt && s.device() == Device::Gpu)
        && res.is_none_or(|r| r.shape() == [t, d] && r.dtype() == dt && r.device() == Device::Gpu)
}

/// Static eligibility predicate for `Gemma4MoeBranch` prefill (`gemma4/batch_decode.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemma4_perm_eligible(
    u: &Array,
    rows: usize,
    top_k: usize,
    d: usize,
    gate: &super::Experts,
    up: &super::Experts,
    down: &super::Experts,
    down_scale: Option<&Array>,
    mm: MatmulImpl,
    fast: bool,
) -> bool {
    if !fast
        || mm != MatmulImpl::Fast
        || u.device() != Device::Gpu
        || !u.dtype().is_float()
        || crate::prune::reap_collect::is_active()
        || !crate::eval::fast_norm::fast_fusion_enabled()
        || !crate::context().ok().is_some_and(|c| c.caps.simdgroup_f16_f32)
        || rows < FAST_MOE_PERM_MIN_TOKENS
        || top_k == 0
    {
        return false;
    }
    let (super::Experts::Gguf { w: g }, super::Experts::Gguf { w: u_w }, super::Experts::Gguf { w: dn }) =
        (gate, up, down)
    else {
        return false;
    };
    let &[e, im, gk] = g.shape() else { return false };
    let &[de, dn_out, dk] = dn.shape() else { return false };
    let Some(total_rows) = rows.checked_mul(top_k) else { return false };
    e > 0
        && de == e
        && gk == d
        && dn_out == d
        && dk == im
        && g.device() == Device::Gpu
        && u_w.device() == Device::Gpu
        && dn.device() == Device::Gpu
        && fusable_experts(g, u_w)
        && supports_t1_fused_gguf(g.format())
        && supports_t1_fused_gguf(dn.format())
        && d > 0
        && d.is_multiple_of(32)
        && im > 0
        && im.is_multiple_of(16)
        && use_fast_bucketed_moe(total_rows, e)
        && total_rows > e.saturating_mul(FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT)
        && total_rows.div_ceil(MatmulParams::T1_MOE_MM16_BM).saturating_add(e).saturating_add(1) <= 65535
        && kernels::row_len(e).is_ok()
        && u32::try_from(rows).is_ok()
        && u32::try_from(top_k).is_ok()
        && u32::try_from(d).is_ok()
        && u32::try_from(im).is_ok()
        && u32::try_from(total_rows).is_ok()
        && e.checked_mul(g.expert_stride_rows()).is_some_and(|r| u32::try_from(r).is_ok())
        && e.checked_mul(dn.expert_stride_rows()).is_some_and(|r| u32::try_from(r).is_ok())
        && total_rows.checked_mul(d).and_then(|n| n.checked_mul(u.dtype().size().max(2))).is_some()
        && total_rows.checked_mul(im).and_then(|n| n.checked_mul(2)).is_some()
        && down_scale.is_none_or(|ds| ds.ndim() == 1 && ds.size() == e && ds.dtype() == Dtype::F32 && ds.device() == Device::Gpu)
}

/// Bucket scratch spec for `Prim::FastMoePermGguf` (`bm = 16`, compatible with `FastGatherGgufAct`
/// indirect dispatch slots `[ceil(I/8), ceil(D/8), ceil(I/32), ceil(D/64)]`).
pub(super) fn bucket_spec_perm(inputs: &[Array]) -> Result<Option<MoeBucketSpec>> {
    let rows = inputs[1].shape()[0] * inputs[1].shape()[1];
    let d = inputs[0].shape()[1];
    let e = inputs[2].shape()[0];
    let im = inputs[2].shape()[1];
    let bm = MatmulParams::T1_MOE_MM16_BM;
    let max_items = rows.div_ceil(bm) + e + 1;
    if max_items > 65535 {
        return Err(Error::Unsupported(format!(
            "fast_moe_perm_gguf over {rows} rows and {e} experts: too many tiles"
        )));
    }
    let base_words = 1 + 3 * max_items + rows + (e + 1) * (1 + THREADGROUP / 32);
    let gx = [
        u32::try_from(im.div_ceil(8)).unwrap_or(0),
        u32::try_from(d.div_ceil(8)).unwrap_or(0),
        u32::try_from(im.div_ceil(MatmulParams::T1_MOE_MM16_ACT_BN)).unwrap_or(0),
        u32::try_from(d.div_ceil(MatmulParams::T1_MOE_MM16_BN)).unwrap_or(0),
    ];
    Ok(Some(MoeBucketSpec {
        rows,
        e,
        bm,
        bytes: (base_words + 12) * 4,
        ind_off: base_words * 4,
        gx,
        dual: None,
    }))
}

fn common_inputs(
    h: &Array,
    idx: &Array,
    gate: &GgufWeight,
    up: &GgufWeight,
    down: &GgufWeight,
) -> Result<(Vec<Array>, usize, usize, usize, usize)> {
    let &[t, d] = h.shape() else {
        return Err(invalid(format!("fast_moe_perm_gguf: h {:?} must be 2-D [T, D]", h.shape())));
    };
    let &[it, top_k] = idx.shape() else {
        return Err(invalid(format!("fast_moe_perm_gguf: idx {:?} must be 2-D [T, k]", idx.shape())));
    };
    let &[e, im, gk] = gate.shape() else {
        return Err(invalid(format!("fast_moe_perm_gguf: gate {:?} must be 3-D [E, I, D]", gate.shape())));
    };
    let &[de, dn, dk] = down.shape() else {
        return Err(invalid(format!("fast_moe_perm_gguf: down {:?} must be 3-D [E, D, I]", down.shape())));
    };
    let ok = h.dtype().is_float()
        && it == t
        && top_k > 0
        && idx.dtype() == Dtype::U32
        && idx.device() == h.device()
        && de == e
        && gk == d
        && dn == d
        && dk == im
        && gate.device() == h.device()
        && up.device() == h.device()
        && down.device() == h.device()
        && fusable_experts(gate, up)
        && supports_t1_fused_gguf(gate.format())
        && supports_t1_fused_gguf(down.format())
        && d > 0
        && d.is_multiple_of(32)
        && im > 0
        && im.is_multiple_of(16);
    if !ok {
        return Err(invalid(format!(
            "fast_moe_perm_gguf: invalid shapes/dtypes h={:?} {:?}, idx={:?} {:?}, gate={:?} {:?}, up={:?} {:?}, down={:?} {:?}",
            h.shape(),
            h.dtype(),
            idx.shape(),
            idx.dtype(),
            gate.shape(),
            gate.format(),
            up.shape(),
            up.format(),
            down.shape(),
            down.format(),
        )));
    }
    let (g_qs, g_meta) = gate.expert_planes()?;
    let (u_qs, u_meta) = up.expert_planes()?;
    let (d_qs, d_meta) = down.expert_planes()?;
    let ins = vec![h.try_contiguous()?, idx.try_contiguous()?, g_qs, g_meta, u_qs, u_meta, d_qs, d_meta];
    Ok((ins, t, top_k, d, e))
}

/// Build `Prim::FastMoePermGguf` with precomputed route weights `w_route [T, top_k]`
/// (standard softmax MoE and Gemma 4 with optional `down_exps_scale F32 [E]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fast_moe_perm_gguf_weighted(
    h: &Array,
    idx: &Array,
    gate: &GgufWeight,
    up: &GgufWeight,
    down: &GgufWeight,
    w_route: &Array,
    down_scale: Option<&Array>,
    sh: Option<&Array>,
    res: Option<&Array>,
    is_geglu: bool,
) -> Result<Array> {
    let (mut ins, t, top_k, d, e) = common_inputs(h, idx, gate, up, down)?;
    let dt = h.dtype();
    let dev = h.device();
    let ok = w_route.shape() == [t, top_k]
        && w_route.dtype() == dt
        && w_route.device() == dev
        && down_scale.is_none_or(|ds| ds.ndim() == 1 && ds.size() == e && ds.dtype() == Dtype::F32 && ds.device() == dev)
        && sh.is_none_or(|s| s.shape() == [t, d] && s.dtype() == dt && s.device() == dev)
        && res.is_none_or(|r| r.shape() == [t, d] && r.dtype() == dt && r.device() == dev);
    if !ok {
        return Err(invalid(format!(
            "fast_moe_perm_gguf_weighted: w_route {:?} {:?} mismatch for [T={t}, k={top_k}, D={d}, E={e}]",
            w_route.shape(),
            w_route.dtype(),
        )));
    }
    ins.push(w_route.try_contiguous()?);
    if let Some(ds) = down_scale {
        ins.push(ds.try_contiguous()?);
    }
    if let Some(s) = sh {
        ins.push(s.try_contiguous()?);
    }
    if let Some(r) = res {
        ins.push(r.try_contiguous()?);
    }
    Array::op(
        Prim::FastMoePermGguf {
            gate_up_fmt: gate.format(),
            down_fmt: down.format(),
            is_geglu,
            sigmoid_combine: false,
            norm_topk_prob: false,
            scale_bits: 1.0f32.to_bits(),
            has_down_scale: down_scale.is_some(),
            has_sh: sh.is_some(),
            has_res: res.is_some(),
        },
        dt,
        vec![t, d],
        dev,
        ins,
    )
}

/// Build `Prim::FastMoePermGguf` with fused v3 sigmoid weights-in-registers combine
/// (`LFM2-8B-A1B`, `GLM-4/5`, `DeepSeek-V3`, `Kimi`: zero intermediate `w` buffer, optional `+ sh` / `+ res`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fast_moe_perm_gguf_sigmoid(
    h: &Array,
    idx: &Array,
    gate: &GgufWeight,
    up: &GgufWeight,
    down: &GgufWeight,
    logits: &Array,
    norm_topk_prob: bool,
    scale: f32,
    sh: Option<&Array>,
    res: Option<&Array>,
    is_geglu: bool,
) -> Result<Array> {
    let (mut ins, t, top_k, d, e) = common_inputs(h, idx, gate, up, down)?;
    let dt = h.dtype();
    let dev = h.device();
    let ok = (1..=16).contains(&top_k)
        && e <= 512
        && logits.shape() == [t, e]
        && (logits.dtype() == dt || logits.dtype() == Dtype::F32)
        && logits.device() == dev
        && sh.is_none_or(|s| s.shape() == [t, d] && s.dtype() == dt && s.device() == dev)
        && res.is_none_or(|r| r.shape() == [t, d] && r.dtype() == dt && r.device() == dev);
    if !ok {
        return Err(invalid(format!(
            "fast_moe_perm_gguf_sigmoid: logits {:?} {:?} mismatch for [T={t}, k={top_k}, D={d}, E={e}]",
            logits.shape(),
            logits.dtype(),
        )));
    }
    ins.push(super::fast_route::prep_logits_rows(logits)?);
    if let Some(s) = sh {
        ins.push(s.try_contiguous()?);
    }
    if let Some(r) = res {
        ins.push(r.try_contiguous()?);
    }
    Array::op(
        Prim::FastMoePermGguf {
            gate_up_fmt: gate.format(),
            down_fmt: down.format(),
            is_geglu,
            sigmoid_combine: true,
            norm_topk_prob,
            scale_bits: scale.to_bits(),
            has_down_scale: false,
            has_sh: sh.is_some(),
            has_res: res.is_some(),
        },
        dt,
        vec![t, d],
        dev,
        ins,
    )
}

/// Encode `Prim::FastMoePermGguf` on GPU: `[moe_bucket] -> perm_gather -> mm16_act_perm -> mm16_perm -> combine_perm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    ctx: &kernels::Context,
    enc: &crate::eval::NodeEncoder<'_>,
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    bucket: MoeBucket<'_>,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let Prim::FastMoePermGguf {
        gate_up_fmt,
        down_fmt,
        is_geglu,
        sigmoid_combine,
        norm_topk_prob,
        scale_bits,
        has_down_scale,
        has_sh,
        has_res,
    } = prim
    else {
        return Err(Error::Internal(format!("{prim:?} is not FastMoePermGguf")));
    };
    if !ctx.caps.simdgroup_f16_f32 {
        return Err(Error::Unsupported(
            "FastMoePermGguf requires Apple7+ simdgroup_f16_f32".into(),
        ));
    }
    let dt = node.dtype();
    let (t, d) = (inputs[0].shape()[0], inputs[0].shape()[1]);
    let top_k = inputs[1].shape()[1];
    let (e, im) = (inputs[2].shape()[0], inputs[2].shape()[1]);
    let rows = t * top_k;
    if rows == 0 || d == 0 || im == 0 {
        return Ok(0);
    }

    let idx_off = u32_of(inputs[1].offset(), "fast_moe_perm idx offset")?;
    let mut p_gu = GatherParams {
        t: u32_of(t, "tokens")?,
        kk: u32_of(top_k, "top_k")?,
        n: u32_of(im, "gate_up N")?,
        k: u32_of(d, "gate_up K")?,
        e: u32_of(e, "experts")?,
        idx_off,
        w_es: super::dispatch::gguf_expert_rows(&inputs[2])?,
        aux: u32::from(is_geglu),
        ..GatherParams::default()
    };

    // 1. Build or reuse `bm = 16` `moe_bucket` / `moe_bucket_sram` (unmodified T2-safe layout).
    let (sc, ind_off, gx, max_items, built) = super::fast_dispatch::resolve_bucket(
        ctx,
        enc,
        &ins[1],
        bucket,
        &mut p_gu,
        rows,
        e,
        MatmulParams::T1_MOE_MM16_BM,
        "fast_moe_perm_gguf",
    )?;

    // Separate transient T1 scratch buffers (inv_perm never touches `sc`!).
    // `xy_perm` holds `X_perm: half [R, D]` in dispatches 2-3 and `Y_perm: T [R, D]` in dispatches 4-5.
    let inv_perm = Arc::new(Storage::alloc(rows * 4)?);
    let xy_perm = Arc::new(Storage::alloc(rows * d * dt.size().max(2))?);
    let a_perm = Arc::new(Storage::alloc(rows * im * 2)?);
    scratch.push(inv_perm.clone());
    scratch.push(xy_perm.clone());
    scratch.push(a_perm.clone());

    // 2. Gather `H [T, D]` into bucket-contiguous `X_perm: half [R, D]` and write `inv_perm[order[p]] = p`.
    {
        let vec4_ok = u32::from(d.is_multiple_of(4) && inputs[0].offset().is_multiple_of(4));
        let mut gp = [0u8; 32];
        gp[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        gp[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        gp[8..12].copy_from_slice(&(d as u32).to_ne_bytes());
        gp[12..16].copy_from_slice(&(max_items as u32).to_ne_bytes());
        gp[16..20].copy_from_slice(&vec4_ok.to_ne_bytes());
        let pso = ctx.pipeline(&format!("t1_moe_perm_gather_{}", dt.name()))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * dt.size());
        enc.set_buffer(1, sc.buffer(), 0);
        enc.set_buffer(2, xy_perm.buffer(), 0);
        enc.set_buffer(3, inv_perm.buffer(), 0);
        enc.set_bytes(4, &gp);
        enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(128));
    }

    // 3. Fused `gate + up + SwiGLU|GeGLU` (`X_perm: half` -> `A_perm: half`).
    {
        let kname = format!("t1_moe_gguf_mm16_act_perm_{}", gate_up_fmt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, xy_perm.buffer(), 0);
        for (slot, j) in [(1, 2), (2, 3), (3, 4), (4, 5)] {
            enc.set_buffer(slot, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
        }
        enc.set_buffer(5, a_perm.buffer(), 0);
        enc.set_bytes(6, &p_gu.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        super::fast_dispatch::dispatch_bucketed(
            enc,
            sc,
            ind_off,
            gx,
            im.div_ceil(MatmulParams::T1_MOE_MM16_ACT_BN),
            max_items,
            128,
        );
    }

    // 4. Down projection (`A_perm: half` -> `Y_perm: T`, reusing `xy_perm` after buffer barrier).
    {
        let p_dn = GatherParams {
            t: p_gu.t,
            kk: p_gu.kk,
            n: u32_of(d, "down N")?,
            k: u32_of(im, "down K")?,
            e: p_gu.e,
            idx_off,
            max_items: max_items as u32,
            w_es: super::dispatch::gguf_expert_rows(&inputs[6])?,
            ..GatherParams::default()
        };
        let kname = format!("t1_moe_gguf_mm16_perm_{}_{}", down_fmt.name(), dt.name());
        enc.set_pipeline(&*ctx.pipeline(&kname)?);
        enc.set_buffer(0, a_perm.buffer(), 0);
        enc.set_buffer(1, ins[6].buffer(), inputs[6].offset() * inputs[6].dtype().size());
        enc.set_buffer(2, ins[7].buffer(), inputs[7].offset() * inputs[7].dtype().size());
        enc.set_buffer(4, xy_perm.buffer(), 0);
        enc.set_bytes(5, &p_dn.to_bytes());
        enc.set_buffer(7, sc.buffer(), 0);
        super::fast_dispatch::dispatch_bucketed(
            enc,
            sc,
            ind_off,
            gx,
            d.div_ceil(MatmulParams::T1_MOE_MM16_BN),
            max_items,
            128,
        );
    }

    // 5. Coalesced `inv_perm` weighted combine (standard / Gemma 4 `down_exps_scale` or v3 sigmoid).
    let mut next_in = 9usize;
    let ds_slot = has_down_scale.then(|| {
        let s = next_in;
        next_in += 1;
        s
    });
    let sh_slot = has_sh.then(|| {
        let s = next_in;
        next_in += 1;
        s
    });
    let res_slot = has_res.then(|| {
        let s = next_in;
        next_in += 1;
        s
    });
    let sh_aligned4 = sh_slot.is_none_or(|s| inputs[s].offset().is_multiple_of(4));
    let res_aligned4 = res_slot.is_none_or(|s| inputs[s].offset().is_multiple_of(4));
    let vec4_ok = d.is_multiple_of(4) && sh_aligned4 && res_aligned4;
    let gx_comb = if vec4_ok { (d / 4).div_ceil(128) } else { d.div_ceil(128) };

    if sigmoid_combine {
        let logits = &inputs[8];
        let l_stride = if t <= 1 { e } else { logits.strides()[0] as usize };
        let has_scale = f32::from_bits(scale_bits) != 1.0f32;
        let mut cp = [0u8; 48];
        cp[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        cp[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        cp[8..12].copy_from_slice(&(d as u32).to_ne_bytes());
        cp[12..16].copy_from_slice(&(e as u32).to_ne_bytes());
        cp[16..20].copy_from_slice(&(l_stride as u32).to_ne_bytes());
        cp[20..24].copy_from_slice(&u32::from(norm_topk_prob).to_ne_bytes());
        cp[24..28].copy_from_slice(&u32::from(has_scale).to_ne_bytes());
        cp[28..32].copy_from_slice(&scale_bits.to_ne_bytes());
        cp[32..36].copy_from_slice(&u32::from(has_sh).to_ne_bytes());
        cp[36..40].copy_from_slice(&u32::from(has_res).to_ne_bytes());
        cp[40..44].copy_from_slice(&u32::from(vec4_ok).to_ne_bytes());
        let pso = ctx.pipeline(&format!(
            "t1_moe_combine_perm_sigmoid_{}_{}",
            logits.dtype().name(),
            dt.name()
        ))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, xy_perm.buffer(), 0);
        enc.set_buffer(1, inv_perm.buffer(), 0);
        enc.set_buffer(2, ins[8].buffer(), logits.offset() * logits.dtype().size());
        enc.set_buffer(3, ins[1].buffer(), inputs[1].offset() * 4);
        if let Some(s) = sh_slot {
            enc.set_buffer(4, ins[s].buffer(), inputs[s].offset() * dt.size());
        } else {
            enc.set_buffer(4, ins[0].buffer(), 0);
        }
        if let Some(s) = res_slot {
            enc.set_buffer(5, ins[s].buffer(), inputs[s].offset() * dt.size());
        } else {
            enc.set_buffer(5, ins[0].buffer(), 0);
        }
        enc.set_buffer(6, out.buffer(), 0);
        enc.set_bytes(7, &cp);
        enc.dispatch_threadgroups(MTLSize::new(gx_comb, t, 1), MTLSize::x(128));
    } else {
        let mut cp = [0u8; 32];
        cp[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        cp[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        cp[8..12].copy_from_slice(&(d as u32).to_ne_bytes());
        cp[12..16].copy_from_slice(&(e as u32).to_ne_bytes());
        cp[16..20].copy_from_slice(&u32::from(has_down_scale).to_ne_bytes());
        cp[20..24].copy_from_slice(&u32::from(has_sh).to_ne_bytes());
        cp[24..28].copy_from_slice(&u32::from(has_res).to_ne_bytes());
        cp[28..32].copy_from_slice(&u32::from(vec4_ok).to_ne_bytes());
        let pso = ctx.pipeline(&format!("t1_moe_combine_perm_{}", dt.name()))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, xy_perm.buffer(), 0);
        enc.set_buffer(1, inv_perm.buffer(), 0);
        enc.set_buffer(2, ins[8].buffer(), inputs[8].offset() * dt.size());
        enc.set_buffer(3, ins[1].buffer(), inputs[1].offset() * 4);
        if let Some(s) = ds_slot {
            enc.set_buffer(4, ins[s].buffer(), inputs[s].offset() * 4);
        } else {
            enc.set_buffer(4, ins[0].buffer(), 0);
        }
        if let Some(s) = sh_slot {
            enc.set_buffer(5, ins[s].buffer(), inputs[s].offset() * dt.size());
        } else {
            enc.set_buffer(5, ins[0].buffer(), 0);
        }
        if let Some(s) = res_slot {
            enc.set_buffer(6, ins[s].buffer(), inputs[s].offset() * dt.size());
        } else {
            enc.set_buffer(6, ins[0].buffer(), 0);
        }
        enc.set_buffer(7, out.buffer(), 0);
        enc.set_bytes(8, &cp);
        enc.dispatch_threadgroups(MTLSize::new(gx_comb, t, 1), MTLSize::x(128));
    }

    Ok(built + 4)
}

#[cfg(test)]
mod tests;
