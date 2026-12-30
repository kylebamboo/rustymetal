//! Core architecture / format validation, quant-invariant `core_compat_sha256` derivation, and
//! symmetric router temperature / alignment helpers (`approved-spec.md` §§0, 3.1, 8.1;
//! `docs/FP_CONTRACT_EXTENT.md` §§1, 6).

use super::{CoreCompatMeta, core_compat_sha256};
use crate::moe::Experts;
use crate::nn::{ArchId, FeedForward, Linear, LlamaModel};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use reference::gguf::GgufFormat;

/// Canonical `extent.core_arch` tag for training (`Gemma 4`, `LFM2`, `Qwen4`).
pub fn extent_core_arch_tag(model: &LlamaModel) -> Result<&'static str> {
    match model.arch_id() {
        ArchId::Gemma4 => Ok("gemma4"),
        ArchId::Lfm2 => Ok("lfm2moe"),
        ArchId::Qwen4 => Ok("qwen4exp"),
        ArchId::NemotronH => Err(Error::Unsupported(
            "extent: REFUSED: extent training supports Gemma 4, LFM2, and Qwen4 Cores only (arch=nemotron_h_moe)".into(),
        )),
        other => Err(Error::Unsupported(format!(
            "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch={})",
            other.canonical_label()
        ))),
    }
}

/// Canonical `extent.core_arch` tag across all mountable sparse MoE decoder architectures
/// (used by `--allow-quant-transfer` `core_compat_sha256` matching).
pub(crate) fn mount_core_arch_tag(model: &LlamaModel) -> Result<&'static str> {
    match model.arch_id() {
        ArchId::Gemma4 => Ok("gemma4"),
        ArchId::Lfm2 => Ok("lfm2moe"),
        ArchId::Qwen4 => Ok("qwen4exp"),
        ArchId::DeepSeek2 => Ok("deepseek2"),
        ArchId::Glm5 => Ok("glm5next"),
        ArchId::NemotronH => Ok("nemotron_h_moe"),
        other => Err(Error::Unsupported(format!(
            "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch={})",
            other.canonical_label()
        ))),
    }
}

fn is_t2_backward_gguf_fmt(fmt: GgufFormat) -> bool {
    use GgufFormat as F;
    matches!(
        fmt,
        F::Q8_0 | F::Q4K | F::Q6K | F::Q5K | F::Q3K | F::Q2K | F::Q4_0 | F::Q4_1 | F::Q5_0
            | F::Q5_1 | F::IQ4NL | F::IQ4XS | F::MXFP4
    )
}

fn is_s2a_default_quant_fmt(fmt: GgufFormat) -> bool {
    matches!(fmt, GgufFormat::Q4K | GgufFormat::Q4_0 | GgufFormat::MXFP4)
}

/// Verify BF16 Core expert weights at every target layer (strict Slice 1 check).
pub fn verify_bf16_core_layers(model: &mut LlamaModel, target_layers: &[u32]) -> Result<()> {
    for &l_u32 in target_layers {
        let l = l_u32 as usize;
        let view = model.sparse_moe_layer_mut(l).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "extent init: layer {l} has no router (refusing extent on a dense block)"
            ))
        })?;
        for ex in [Some(&*view.up), Some(&*view.down), view.gate.as_deref()].into_iter().flatten() {
            match ex {
                Experts::Dense { w } if w.dtype() == Dtype::BF16 => {}
                other => {
                    let fmt = crate::moe::split::experts_format_label(other);
                    let hint = match other {
                        Experts::Gguf { w } if is_t2_backward_gguf_fmt(w.format()) => {
                            "; pass --allow-t2-quant-backward to enable T2 scalar backward"
                        }
                        _ => "",
                    };
                    return Err(Error::Unsupported(format!(
                        "extent: REFUSED: Slice 1 training requires BF16 Core weights (layer {l} is {fmt}){hint}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Verify trainable Core expert weights at every target layer (Slice 2a: `BF16` and `Q4_K`/`Q4_0`/
/// `MXFP4` unlocked by default; additional T2-supported GGUF formats unlocked with
/// `allow_t2_quant_backward`). Returns the first quantized Core format label if any layer is GGUF.
pub fn verify_trainable_core_layers(
    model: &mut LlamaModel,
    target_layers: &[u32],
    allow_t2_quant_backward: bool,
) -> Result<Option<String>> {
    let mut quant_fmt: Option<String> = None;
    for &l_u32 in target_layers {
        let l = l_u32 as usize;
        let view = model.sparse_moe_layer_mut(l).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "extent init: layer {l} has no router (refusing extent on a dense block)"
            ))
        })?;
        for ex in [Some(&*view.up), Some(&*view.down), view.gate.as_deref()].into_iter().flatten() {
            match ex {
                Experts::Dense { w } if w.dtype() == Dtype::BF16 => {}
                Experts::Gguf { w }
                    if is_s2a_default_quant_fmt(w.format())
                        || (allow_t2_quant_backward && is_t2_backward_gguf_fmt(w.format())) =>
                {
                    if quant_fmt.is_none() {
                        quant_fmt = Some(w.format().name().to_ascii_uppercase());
                    }
                }
                other => {
                    let fmt = crate::moe::split::experts_format_label(other);
                    let hint = match other {
                        Experts::Gguf { w } if is_t2_backward_gguf_fmt(w.format()) => {
                            "; pass --allow-t2-quant-backward to enable T2 scalar backward"
                        }
                        _ => "",
                    };
                    return Err(Error::Unsupported(format!(
                        "extent: REFUSED: Slice 1 training requires BF16 Core weights (layer {l} is {fmt}){hint}"
                    )));
                }
            }
        }
    }
    Ok(quant_fmt)
}

/// Quantized GGUF formats participating in backward across `l_start..N` and `lm_head`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BackwardQuantSummary {
    /// First quantized GGUF format found (T1-backed or T2-only).
    pub first_any: Option<GgufFormat>,
    /// First quantized GGUF format NOT backed by T1 `t1_{gguf,moe_gguf}_mm_t` (runs T2 scalar).
    pub first_non_t1: Option<GgufFormat>,
    /// True if at least one T1-backed quantized format (`Q4_K`/`Q4_0`/`MXFP4`) participates.
    pub has_t1: bool,
}

impl BackwardQuantSummary {
    fn record(&mut self, fmt: GgufFormat) {
        if self.first_any.is_none() {
            self.first_any = Some(fmt);
        }
        if is_s2a_default_quant_fmt(fmt) {
            self.has_t1 = true;
        } else if self.first_non_t1.is_none() {
            self.first_non_t1 = Some(fmt);
        }
    }

    fn record_linear(&mut self, lin: &Linear) {
        if let Linear::Gguf { w, .. } = lin {
            self.record(w.format());
        }
    }
}

/// Inspect all GGUF quantized formats participating in `l_start..N` or `lm_head` backward.
pub(crate) fn inspect_backward_quant_formats(
    model: &mut LlamaModel,
    l_start: usize,
) -> BackwardQuantSummary {
    let mut summary = BackwardQuantSummary::default();
    if let Ok(head) = model.try_head_linear() { summary.record_linear(head); }
    let n = if let Some(nh) = model.nemotron_h.as_deref() {
        if nh.config.lfm2.is_some() { nh.layers.len() / 2 } else { nh.layers.len() }
    } else {
        model.layers.len()
    };
    for l in l_start..n {
        if let Some(view) = model.sparse_moe_layer_mut(l) {
            for ex in [Some(&*view.up), Some(&*view.down), view.gate.as_deref()].into_iter().flatten() {
                if let Experts::Gguf { w } = ex {
                    summary.record(w.format());
                }
            }
            summary.record_linear(view.router);
        }
    }
    crate::nn::extent_forward::for_each_backward_linear_gguf(model, l_start, |fmt| summary.record(fmt));
    summary
}

/// Detect the first GGUF quantized format participating in `l_start..N` or `lm_head` backward.
pub fn detect_backward_quant_format(model: &mut LlamaModel, l_start: usize) -> Option<String> {
    inspect_backward_quant_formats(model, l_start)
        .first_any
        .map(|f| f.name().to_ascii_uppercase())
}

fn moe_routing_meta(m: &crate::moe::SparseMoe) -> (usize, String, usize, usize, usize) {
    let rk = if m.v3_routing.is_active() || m.exp_probs_b.is_some() {
        "sigmoid_v3"
    } else if m.norm_topk_prob {
        "softmax_norm"
    } else {
        "softmax"
    };
    (
        m.up.dims().0,
        rk.to_owned(),
        m.v3_routing.n_group.max(1),
        m.down.num_experts().max(1),
        m.top_k.max(1),
    )
}

/// Build quant-invariant [`CoreCompatMeta`] for `extent.core_compat_sha256` across all mountable
/// sparse MoE architectures (`gemma4`, `lfm2moe`, `qwen4exp`, `deepseek2`, `glm5next`,
/// `nemotron_h_moe`).
pub fn build_core_compat_meta(model: &LlamaModel, tok_sha256: &str) -> Result<CoreCompatMeta> {
    let arch = mount_core_arch_tag(model)?.to_owned();
    let (mut num_experts, mut top_k) = model.moe_geometry();
    let (
        num_layers,
        expert_inter,
        topology,
        num_kv_shared,
        is_swa_bits,
        hc_mult,
        ple_dim,
        routing_kind,
        n_group,
    ) = if let Some(g4) = model.gemma4.as_deref() {
        (
            model.layers.len(),
            g4.config.expert_intermediate_size,
            "split".to_owned(),
            g4.config.num_kv_shared_layers,
            g4.config.is_swa.iter().map(|&b| u8::from(b)).collect(),
            1,
            g4.config.hidden_size_per_layer_input,
            "softmax_norm".to_owned(),
            1,
        )
    } else if let Some(nh) = model.nemotron_h.as_deref() {
        let nl = if nh.config.lfm2.is_some() { nh.layers.len() / 2 } else { nh.layers.len() };
        let (inter, topo, rk, ng) = if let Some((ei, topo, rk, ng, ne, tk)) =
            crate::nn::extent_forward::nh_first_moe_compat(model)
        {
            if (num_experts, top_k) == (1, 1) {
                num_experts = ne;
                top_k = tk;
            }
            (ei, topo.to_owned(), rk.to_owned(), ng)
        } else {
            let inter = nh.config.ff.iter().copied().max().unwrap_or(model.config.intermediate_size);
            let topo = if nh.config.lfm2.is_some() { "split" } else { "up_down" };
            (inter, topo.to_owned(), "sigmoid_v3".to_owned(), 1)
        };
        (nl, inter, topo, 0, Vec::new(), 1, 0, rk, ng)
    } else if let Some(ds) = model.deepseek2.as_deref() {
        let (inter, rk, ng) = ds
            .layers
            .iter()
            .find_map(|b| match &b.mlp {
                FeedForward::Moe(m) => {
                    let (ei, rk, ng, ne, tk) = moe_routing_meta(m);
                    if (num_experts, top_k) == (1, 1) {
                        num_experts = ne;
                        top_k = tk;
                    }
                    Some((ei, rk, ng))
                }
                _ => None,
            })
            .unwrap_or((model.config.intermediate_size, "softmax".to_owned(), 1));
        (ds.layers.len(), inter, "split".to_owned(), 0, Vec::new(), 1, 0, rk, ng)
    } else if let Some(g5) = model.glm5.as_deref() {
        let (inter, rk, ng) = g5
            .layers
            .iter()
            .find_map(|b| match &b.mlp {
                FeedForward::Moe(m) => {
                    let (ei, rk, ng, ne, tk) = moe_routing_meta(m);
                    if (num_experts, top_k) == (1, 1) {
                        num_experts = ne;
                        top_k = tk;
                    }
                    Some((ei, rk, ng))
                }
                _ => None,
            })
            .unwrap_or((model.config.intermediate_size, "softmax".to_owned(), 1));
        (
            g5.layers.len(),
            inter,
            "split".to_owned(),
            0,
            Vec::new(),
            g5.config.hc_mult.max(1),
            0,
            rk,
            ng,
        )
    } else if let Some(q4) = model.qwen4.as_deref() {
        let (inter, rk, ng) = model
            .layers
            .iter()
            .find_map(|b| match &b.mlp {
                FeedForward::Moe(m) => {
                    let (ei, rk, ng, _, _) = moe_routing_meta(m);
                    Some((ei, rk, ng))
                }
                _ => None,
            })
            .unwrap_or((model.config.intermediate_size, "softmax".to_owned(), 1));
        (
            model.layers.len(),
            inter,
            "split".to_owned(),
            0,
            Vec::new(),
            q4.config.hc_count,
            q4.config.ple.as_ref().map_or(0, |p| p.n_heads() * p.head_dim),
            rk,
            ng,
        )
    } else {
        let (inter, rk, ng) = model
            .layers
            .iter()
            .find_map(|b| match &b.mlp {
                FeedForward::Moe(m) => {
                    let (ei, rk, ng, _, _) = moe_routing_meta(m);
                    Some((ei, rk, ng))
                }
                _ => None,
            })
            .unwrap_or((model.config.intermediate_size, "softmax".to_owned(), 1));
        (model.layers.len(), inter, "split".to_owned(), 0, Vec::new(), 1, 0, rk, ng)
    };
    Ok(CoreCompatMeta {
        arch,
        num_layers,
        hidden_size: model.config.hidden_size,
        expert_intermediate_size: expert_inter,
        num_experts,
        top_k,
        vocab_size: model.config.vocab_size,
        topology,
        routing_kind,
        n_group,
        num_kv_shared_layers: num_kv_shared,
        is_swa_bits,
        hc_mult,
        ple_dim,
        tokenizer_sha256: tok_sha256.to_owned(),
    })
}

/// Compute `extent.core_compat_sha256` directly from a loaded [`LlamaModel`].
pub fn model_core_compat_sha256(model: &LlamaModel) -> Result<String> {
    let tok_sha = crate::sha256::format_hex(&crate::sha256::sha256(
        format!("vocab={}", model.config.vocab_size).as_bytes(),
    ));
    Ok(core_compat_sha256(&build_core_compat_meta(model, &tok_sha)?))
}

/// Per-layer symmetric router logit temperature & orthogonal alignment transform (`s_l * R_l`)
/// applied identically to **both** base and extent `F32` router buffers in RAM at mount time
/// (`approved-spec.md` §8.1 `b1aa8b41` cross-link; `docs/FP_CONTRACT_EXTENT.md` §6).
///
/// Never scales `W_router_extent` alone by `s_l > 1`; concatenating `[W_base; W_ext]` and
/// `[b_base; b_ext]` first and transforming the combined resident `F32` buffer guarantees exact
/// logit temperature symmetry between base and extent experts by construction.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterSymmetryTransform {
    /// Positive finite scalar temperature scale `s_l > 0` applied to both base and extent routers.
    pub scale: f32,
    /// Optional row-major `[D, D]` orthogonal input alignment `R_l` (`W_tot' = s_l * (W_tot @ R_l^T)`).
    pub rotation_d_by_d: Option<Vec<f32>>,
}

impl Default for RouterSymmetryTransform {
    fn default() -> Self {
        Self { scale: 1.0_f32, rotation_d_by_d: None }
    }
}

impl RouterSymmetryTransform {
    pub fn validate(&self, d_model: usize) -> Result<()> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: invalid router symmetry scale {} (expected finite > 0)",
                self.scale
            )));
        }
        if let Some(ref rot) = self.rotation_d_by_d {
            let want = d_model.checked_mul(d_model).ok_or_else(|| Error::InvalidArgument("router rotation dims overflow".into()))?;
            if rot.len() != want || rot.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidArgument(format!(
                    "extent: REFUSED: invalid router rotation R_l (expected {want} finite f32 entries, got {})",
                    rot.len()
                )));
            }
        }
        Ok(())
    }

    /// Apply `s_l * R_l` symmetrically to the combined `[E_tot, D]` `F32` router weight and
    /// optional `[E_tot]` `F32` bias (`W' = s_l * (W @ R_l^T)`, `b' = s_l * b`).
    pub fn apply_symmetric_f32(&self, w_cat: &Array, b_cat: Option<&Array>) -> Result<(Array, Option<Array>)> {
        let &[e_tot, d] = w_cat.shape() else {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: router weight must be 2-D [E_tot, D], got {:?}",
                w_cat.shape()
            )));
        };
        if e_tot == 0 || d == 0 {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: router weight shape [{e_tot}, {d}] must be non-empty"
            )));
        }
        if let Some(b) = b_cat
            && b.shape() != [e_tot]
        {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: router bias shape {:?} != [{e_tot}]",
                b.shape()
            )));
        }
        self.validate(d)?;
        let dev = w_cat.device();
        let mut w = w_cat.try_astype(Dtype::F32)?;
        if let Some(ref rot) = self.rotation_d_by_d {
            let r_arr = Array::from_slice(rot, &[d, d], dev)?;
            w = w.try_matmul(&r_arr.try_t()?)?;
        }
        let mut b = b_cat.map(|x| x.try_astype(Dtype::F32)).transpose()?;
        if self.scale != 1.0_f32 {
            let s = Array::scalar(self.scale, dev)?;
            w = w.try_binary(&s, BinaryOp::Mul)?;
            if let Some(bv) = b {
                b = Some(bv.try_binary(&s, BinaryOp::Mul)?);
            }
        }
        Ok((w.try_contiguous()?, b.map(|x| x.try_contiguous()).transpose()?))
    }
}

/// Fold an orthogonal `[D, D]` alignment `R_l` **alone** (strictly unit scale `s_l = 1.0`, never
/// scaling `W_router_extent` by `s_l > 1`) into an open extent router weight `[ΔE, D]` at
/// `extent seal --target-core <gguf>` (`approved-spec.md` §8.1 `b1aa8b41` cross-link).
pub fn fold_router_rotation_only_f32(router_w: &Array, rotation_d_by_d: &[f32]) -> Result<Array> {
    let tf = RouterSymmetryTransform {
        scale: 1.0_f32,
        rotation_d_by_d: Some(rotation_d_by_d.to_vec()),
    };
    Ok(tf.apply_symmetric_f32(router_w, None)?.0)
}
