//! Per-dispatch GPU profiling (diagnostics). When on, every node or fused region runs in its
//! own command buffer (slower, same bits) and its GPU time is attributed to a kernel-class
//! label (`alloc::kernel_profile`); with tracing also on (`alloc::set_kernel_trace`), it is
//! recorded in dispatch order with a detailed label (`alloc::kernel_trace`).

use super::{ATTN_DECODE_MAX_TQ, GPU_NANOS, GpuBatch, Resolved, flush, is_qmm_t_small};
use crate::array::{Array, Prim};
use kernels::metal::Result;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, PoisonError};

pub(crate) static PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Profile table: label -> (dispatching nodes, GPU seconds).
pub(crate) static PROFILE_TABLE: Mutex<Vec<(String, usize, f64)>> = Mutex::new(Vec::new());
/// Whether profiling also records the trace (it grows per dispatch until drained).
pub(crate) static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Profile trace: (detailed label, GPU seconds) per node or region, in dispatch order.
pub(crate) static PROFILE_TRACE: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());

pub(super) fn profile_on() -> bool {
    PROFILE.load(Relaxed)
}

/// Flush and attribute the batch's GPU time to `label` (and `detail` in the trace, if tracing).
pub(super) fn profile_flush(label: &str, detail: Option<String>, batch: &mut GpuBatch, resolved: &mut Resolved) -> Result<()> {
    let t0 = GPU_NANOS.load(Relaxed);
    flush(batch, resolved)?;
    let dt = GPU_NANOS.load(Relaxed).saturating_sub(t0) as f64 * 1e-9;
    let mut tab = PROFILE_TABLE.lock().unwrap_or_else(PoisonError::into_inner);
    match tab.iter_mut().find(|e| e.0 == label) {
        Some(e) => {
            e.1 += 1;
            e.2 += dt;
        }
        None => tab.push((label.to_string(), 1, dt)),
    }
    drop(tab);
    if let Some(detail) = detail {
        PROFILE_TRACE.lock().unwrap_or_else(PoisonError::into_inner).push((detail, dt));
    }
    Ok(())
}

/// Short name of a primitive (its variant name).
fn prim_name(p: Prim) -> String {
    let d = format!("{p:?}");
    match p {
        Prim::Binary(_) | Prim::Unary(_) | Prim::Compare(_) | Prim::Reduce(_) => d.replace(['(', ')'], ":"),
        _ => d.split([' ', '(', '{']).next().unwrap_or("?").to_string(),
    }
}

/// Detailed trace label of a node, if tracing: class, primitive, shape and dtype.
pub(super) fn node_detail(label: &str, prim: Prim, node: &Array) -> Option<String> {
    TRACE.load(Relaxed).then(|| format!("{label} {} {:?} {:?}", prim_name(prim), node.shape(), node.dtype()))
}

/// Detailed trace label of a fused region, if tracing: class, then each member's primitive.
pub(super) fn region_detail(label: &str, members: &[Array], prims: &[Prim]) -> Option<String> {
    if !TRACE.load(Relaxed) {
        return None;
    }
    let names: Vec<String> = prims.iter().map(|&p| prim_name(p)).collect();
    Some(format!("{label} {:?} [{}]", members.last().map(Array::shape).unwrap_or(&[]), names.join(" ")))
}

/// Whether `x` is one activation row of a multiple of 256 (the shapes `t1_gguf_q4k_*` / `_q5k_*` / `_q6k_*` take; a
/// misaligned view still falls back to the generic kernel, labelled the same).
fn q4k_decode(x: &Array) -> bool {
    x.ndim() > 0 && x.size() == x.shape()[x.ndim() - 1] && x.size().is_multiple_of(256)
}

/// Kernel-class label of a GPU node (profile mode).
pub(super) fn prim_label(ctx: &kernels::Context, prim: Prim, node: &Array, inputs: &[Array]) -> String {
    match prim {
        Prim::QMatmul { .. } => super::quant::affine_profile_label(&inputs[0], &inputs[1]).into(),
        Prim::QMatmulT { .. } | Prim::GgufMatmulT(_) => {
            let g = &inputs[0];
            if is_qmm_t_small(g.shape()[g.ndim() - 2]) { "qmatmul_t(small)".into() } else { "qmatmul_t".into() }
        }
        Prim::Matmul => super::matmul::label(ctx, inputs, node.dtype()),
        Prim::FastMatmul => super::fast_matmul::label(inputs, node.dtype()).into(),
        Prim::FastGgufMatmul(reference::gguf::GgufFormat::Q4K) if q4k_decode(&inputs[0]) => "t1_gguf_q4k_qmv".into(),
        Prim::FastGgufMatmul(reference::gguf::GgufFormat::Q5K) if q4k_decode(&inputs[0]) => "t1_gguf_q5k_qmv".into(),
        Prim::FastGgufMatmul(reference::gguf::GgufFormat::Q6K) if q4k_decode(&inputs[0]) => "t1_gguf_q6k_qmv".into(),
        Prim::FastGgufMatmul(_) => "t1_gguf_mm".into(),
        Prim::FastGgufAct { fmt, .. } => {
            let x = &inputs[0];
            let rows: usize = if x.ndim() >= 2 { x.shape()[..x.ndim() - 1].iter().product() } else { 0 };
            match super::fast_quant::fast_gguf_act_schedule(rows, ctx.caps.simdgroup_f16_f32) {
                Some(super::fast_quant::FastGgufActSchedule::Mm64) => "t1_gguf_mm64_act".into(),
                Some(super::fast_quant::FastGgufActSchedule::Mm16) => "t1_gguf_mm16_act".into(),
                Some(super::fast_quant::FastGgufActSchedule::Qmv) | None => match fmt {
                    reference::gguf::GgufFormat::Q4K if q4k_decode(x) => "t1_gguf_q4k_act".into(),
                    reference::gguf::GgufFormat::Q5K if q4k_decode(x) => "t1_gguf_q5k_act".into(),
                    reference::gguf::GgufFormat::Q6K if q4k_decode(x) => "t1_gguf_q6k_act".into(),
                    _ => "t1_gguf_qmv_act".into(),
                },
            }
        }
        Prim::FastGgufMatmulAdd(_) => "t1_gguf_qmv_add".into(),
        Prim::FastGatherMatmul => "t1_moe_mm".into(),
        Prim::FastGatherGgufMatmul(reference::gguf::GgufFormat::Q4_0)
            if crate::moe::is_moe_q40_decode(&inputs[0], &inputs[2]) =>
        {
            "t1_moe_gguf_q40_qmv".into()
        }
        Prim::FastGatherGgufMatmul(reference::gguf::GgufFormat::Q4K)
            if crate::moe::is_moe_q4k_decode(&inputs[0], &inputs[2], None) =>
        {
            "t1_moe_gguf_q4k_qmv".into()
        }
        Prim::FastGatherGgufMatmul(_) => "t1_moe_gguf_mm".into(),
        Prim::FastGatherGgufAct { fmt: reference::gguf::GgufFormat::Q4_0, .. }
            if crate::moe::is_moe_q40_decode(&inputs[0], &inputs[2]) =>
        {
            "t1_moe_gguf_q40_act".into()
        }
        Prim::FastGatherGgufAct { fmt: reference::gguf::GgufFormat::Q4K, .. }
            if crate::moe::is_moe_q4k_decode(&inputs[0], &inputs[2], Some(&inputs[4])) =>
        {
            "t1_moe_gguf_q4k_act".into()
        }
        Prim::FastGatherGgufAct { .. } => "t1_moe_gguf_qmv_act".into(),
        Prim::FastGatherGgufSwiGluOai { .. } => "t1_moe_gguf_qmv_oai".into(),
        Prim::FastGatherGgufMatmulBias(reference::gguf::GgufFormat::Q4K)
            if crate::moe::is_moe_q4k_decode(&inputs[0], &inputs[2], None) =>
        {
            "t1_moe_gguf_q4k_qmv".into()
        }
        Prim::FastGatherGgufMatmulBias(_) => "t1_moe_gguf_qmv_bias".into(),
        Prim::FastFlashAttention { .. } => if super::fast_attn::take_last_fallback() { "t1_flash_attn_t2_fallback" } else { "t1_flash_attn" }.into(),
        Prim::FastFlashDecodeBatch { .. } => "t1_flash_decode_batch".into(),
        Prim::FastRadixTrunkDecodeBatch { use_mma, .. } => {
            if use_mma { "t1_radix_trunk_mma".into() } else { "t1_radix_trunk_seg".into() }
        }
        Prim::FastKvAttentionPaged { .. } => super::fast_attn_paged::take_profile_label().into(),
        Prim::PagedSealedAttention(p) if p[11] != 0 => "t1_tq4_paged_sealed_sparse".into(),
        Prim::PagedSealedAttention(_) => "t1_tq4_paged_sealed_attend".into(),
        Prim::FastCsa2Attention { .. } => "t1_attn_csa2".into(),
        Prim::FastMhcSinkhornPost { dsv4: true, .. } => "t1_mhc_dsv4".into(),
        Prim::FastQsaAttention { .. } => "t1_qsa_attn".into(),
        Prim::FastRelSinkAttention { .. } => "t1_rel_sink_attn".into(),
        Prim::FastShortConv { .. } => "t1_shortconv".into(),
        Prim::FastLfm2ShortConv { .. } => "t1_lfm2_shortconv".into(),
        Prim::FastNormAddNorm { .. } => "t1_norm_add_norm".into(),
        Prim::FastAddRmsNorm { .. } => "t1_add_rms_norm".into(),
        Prim::FastMoeRouteV3TopK { .. } => "t1_moe_route_v3_topk".into(),
        Prim::FastMoeRouteSoftmax { .. } => "t1_moe_route_softmax".into(),
        Prim::FastMoeCombineSigmoid { has_sh, has_res, .. } => {
            if has_sh || has_res { "t1_moe_combine_sigmoid_add" } else { "t1_moe_combine_sigmoid" }.into()
        }
        Prim::FastMoePermGguf { .. } => "t1_moe_perm_gguf".into(),
        Prim::FastMoeCombineRmsNorm { .. } => "t1_moe_combine_rms_norm".into(),
        Prim::FastGemma4PostAttnNorms { .. } => "t1_gemma4_post_attn_norms".into(),
        Prim::FastGemma4PostFfnNorms { .. } => "t1_gemma4_post_ffn_norms".into(),
        Prim::FastFlashDecodeGated { .. } => "t1_flash_decode_gated".into(),
        Prim::KvSealedAttention(_) if inputs.len() == crate::kvcache::tq4::dyadic::route_ops::ROUTE_INPUT_COUNT => {
            "t1_tq4_dyadic_route".into()
        }
        Prim::KvSealedAttention(p)
            if p.rotary_half_plus_one == 0 && inputs.len() == crate::kvcache::tq4::dyadic::metal_ops::INPUT_COUNT => {
            "t1_tq4_dyadic_attend".into()
        }
        Prim::KvSealedAttention(p) if p.fast && inputs[0].shape()[2] > 16 => "t1_tq4_sealed_prefill".into(),
        Prim::KvSealedAttention(p) if p.fast => "t1_tq4_sealed_decode".into(),
        Prim::KvSealedAttention(_) => "kv_tq4_sealed_attention".into(),
        Prim::FastTq4FlashDecode { .. } => "t1_tq4_flash_decode".into(),
        Prim::FastTq4FlashDecodePaged { .. } => "t1_tq4_flash_decode_paged".into(),
        Prim::MlaAttention { .. } => "mla_attn".into(),
        Prim::FastMlaAttention { .. } if inputs.len() == 5 => "t1_mla_dyadic_attn".into(),
        Prim::FastMlaAttention { .. } => "t1_mla_attn".into(),
        Prim::FastMlaKvPrep { .. } => "t1_mla_kv_prep".into(),
        Prim::FastQkvRmsNormRope { .. } => "t1_qkv_rms_norm_rope".into(),
        Prim::FastMhcPreMix => "t1_mhc_pre".into(),
        Prim::FastMhcSinkhornPost { .. } => "t1_mhc_sinkhorn_post".into(),
        Prim::FastKda => "t1_kda".into(),
        Prim::SegMatmul => super::matmul::seg_label(inputs),
        Prim::Attention { .. } => {
            if inputs[0].shape().get(2).is_some_and(|&t| t <= ATTN_DECODE_MAX_TQ) { "attention(decode)".into() } else { "attention(prefill)".into() }
        }
        Prim::Binary(_) | Prim::Unary(_) | Prim::Compare(_) | Prim::Where | Prim::Cast | Prim::Copy => "elementwise".into(),
        p => prim_name(p),
    }
}

#[cfg(test)]
mod tests {
    use crate::alloc::{kernel_profile, kernel_trace, set_kernel_profile, set_kernel_trace};
    use crate::{Array, Device};

    /// Review finding: profiling recorded a formatted trace line per dispatch that only
    /// `kernel_trace` drained, so profiling without `--trace` grew without bound. Now the trace
    /// is recorded only while tracing is on, and toggling tracing clears it.
    #[test]
    fn profiling_without_trace_records_no_trace() {
        let _serial = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
        let step = || {
            let x = Array::from_slice(&[1.0, 2.0], &[2], Device::Gpu).unwrap();
            set_kernel_profile(true);
            (&x + &x).eval().unwrap();
            set_kernel_profile(false);
        };
        set_kernel_trace(false);
        step();
        assert!(!kernel_profile().is_empty(), "profiled");
        assert!(kernel_trace().is_empty(), "a trace without tracing");
        set_kernel_trace(true);
        step();
        assert!(!kernel_profile().is_empty());
        set_kernel_trace(false); // clears what was not drained
        assert!(kernel_trace().is_empty(), "toggling keeps the trace");
    }

    #[test]
    fn fast_gguf_act_profile_labels_match_row_schedule() {
        let ctx = crate::context().unwrap();
        let prim_q4k = crate::array::Prim::FastGgufAct {
            fmt: reference::gguf::GgufFormat::Q4K,
            is_geglu: false,
        };
        let node = Array::from_slice(&[0.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let mk_x = |m: usize| Array::from_slice(&vec![0.0f32; m * 256], &[m, 256], Device::Cpu).unwrap();
        assert_eq!(super::prim_label(ctx, prim_q4k, &node, &[mk_x(1)]), "t1_gguf_q4k_act");
        assert_eq!(super::prim_label(ctx, prim_q4k, &node, &[mk_x(4)]), "t1_gguf_qmv_act");
        if ctx.caps.simdgroup_f16_f32 {
            assert_eq!(super::prim_label(ctx, prim_q4k, &node, &[mk_x(5)]), "t1_gguf_mm16_act");
            assert_eq!(super::prim_label(ctx, prim_q4k, &node, &[mk_x(31)]), "t1_gguf_mm16_act");
            assert_eq!(super::prim_label(ctx, prim_q4k, &node, &[mk_x(32)]), "t1_gguf_mm64_act");
            assert_eq!(super::prim_label(ctx, prim_q4k, &node, &[mk_x(512)]), "t1_gguf_mm64_act");
        }
    }
}
