//! Surgical WSP [`EditOp`] definitions, T0 `f64` vector helpers, Gemma 4 post-norm pullback,
//! and exact single-`R_dt` host column rounding.

#[path = "ops_spine.rs"]
mod ops_spine;
pub(crate) use ops_spine::{GLM5_MHC_DIRECTIONAL_ERR, has_glm5_mhc};

use super::mutate::RawColumnBits;
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer};
use crate::{Array, Dtype, Error, Result};
use reference::ops::{add, div, mul, sqrt, sqrt_f64, sub};

/// Maximum norm-preserving rescaling multiplier (`n_old / n_new`) in [`compute_projected_col`],
/// preventing rounding-noise blowup on columns nearly collinear with the projected direction.
pub const NORM_PRESERVE_MAX_RATIO: f32 = 2.0;

/// Dense 2-D weight matrix target inside a decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ColumnTarget {
    /// Attention output projection `self_attn.o_proj` (`[D, H * head_dim]`).
    AttnOut,
    /// Gated DeltaNet linear-attention output projection `linear_attn.out_proj` (`[D, Hv * Dv]`).
    LinearAttnOut,
    /// Dense MLP down projection `mlp.down_proj` (`[D, I]`).
    DenseMlp,
    /// MoE shared-expert down projection `mlp.shared_expert.down_proj` (`[D, I_s]`).
    SharedExpert,
}

/// 3-D packed MoE down-projection target inside a decoder layer (`[E, D, I_e]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpertTarget {
    /// Standard `FeedForward::Moe` (`SparseMoe.down`, `[E, D, I_e]`).
    MoeDown,
    /// Gemma 4 `Gemma4MoeBranch.down_exps` (`[E, D, I_e]`).
    Gemma4MoeDown,
}

/// Canonical unique key of an editable weight tensor (or expert slice) for snapshot/dedup/reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetKey {
    AttnOut(usize),
    LinearAttnOut(usize),
    DenseMlp(usize),
    SharedExpert(usize),
    MoeDown(usize, usize),
    Gemma4MoeDown(usize, usize),
    Gemma4DownExpsScale(usize),
    PleTable(u16),
}

impl TargetKey {
    pub fn layer(self) -> usize {
        match self {
            TargetKey::AttnOut(l)
            | TargetKey::LinearAttnOut(l)
            | TargetKey::DenseMlp(l)
            | TargetKey::SharedExpert(l)
            | TargetKey::MoeDown(l, _)
            | TargetKey::Gemma4MoeDown(l, _)
            | TargetKey::Gemma4DownExpsScale(l) => l,
            TargetKey::PleTable(_) => 0,
        }
    }

    pub fn expert(self) -> Option<usize> {
        match self {
            TargetKey::MoeDown(_, e) | TargetKey::Gemma4MoeDown(_, e) => Some(e),
            _ => None,
        }
    }

    pub fn kind_name(self) -> &'static str {
        match self {
            TargetKey::AttnOut(_) => "attn_out",
            TargetKey::LinearAttnOut(_) => "linear_attn_out",
            TargetKey::DenseMlp(_) => "dense_mlp",
            TargetKey::SharedExpert(_) => "shared_expert",
            TargetKey::MoeDown(_, _) => "moe_down",
            TargetKey::Gemma4MoeDown(_, _) => "moe_down_parallel",
            TargetKey::Gemma4DownExpsScale(_) => "down_exps_scale",
            TargetKey::PleTable(_) => "ple_table",
        }
    }

    /// Canonical GGUF tensor name for downstream `verify-quant` column-SNR checks.
    pub fn gguf_tensor_name(self) -> String {
        match self {
            TargetKey::AttnOut(l) => format!("blk.{l}.attn_output.weight"),
            TargetKey::LinearAttnOut(l) => format!("blk.{l}.ssm_out.weight"),
            TargetKey::DenseMlp(l) => format!("blk.{l}.ffn_down.weight"),
            TargetKey::SharedExpert(l) => format!("blk.{l}.ffn_down_shexp.weight"),
            TargetKey::MoeDown(l, _) | TargetKey::Gemma4MoeDown(l, _) => format!("blk.{l}.ffn_down_exps.weight"),
            TargetKey::Gemma4DownExpsScale(l) => format!("blk.{l}.ffn_down_exps.scale"),
            TargetKey::PleTable(0) => "per_layer_token_embd.weight".to_string(),
            TargetKey::PleTable(id) => format!("blk.{id}.per_layer_token_embd.weight"),
        }
    }
}

/// Surgical weight-space edit operation applied transactionally via [`super::WeightEditSession`].
#[derive(Clone, Debug, PartialEq)]
pub enum EditOp {
    /// Left-project `cols` of a 2-D matrix along `dir_f32` (automatically pulled back through
    /// Gemma 4 post-norm gains when `model.gemma4.is_some()`).
    ProjectColumns {
        layer: usize,
        target: ColumnTarget,
        cols: Vec<usize>,
        dir_f32: Vec<f32>,
        alpha: f32,
        norm_preserving: bool,
    },
    /// Multiply `cols` of a 2-D matrix by scalar `scale` (`scale == 1.0` is an exact bit no-op).
    ScaleColumns {
        layer: usize,
        target: ColumnTarget,
        cols: Vec<usize>,
        scale: f32,
    },
    /// Scale all columns `[head * hd .. (head + 1) * hd)` of `o_proj` (uses per-layer `head_dim`
    /// on Gemma 4; refuses `Mixer::Linear`).
    ScaleAttentionHead {
        layer: usize,
        head: usize,
        scale: f32,
    },
    /// Add `alpha * u_f32 * v_f32[j]` to `cols[j]` (`v_f32.len() == cols.len()`).
    AddRank1 {
        layer: usize,
        target: ColumnTarget,
        cols: Vec<usize>,
        u_f32: Vec<f32>,
        v_f32: Vec<f32>,
        alpha: f32,
    },
    /// Left-project `cols` of expert `expert` in a 3-D `Experts::Dense` `[E, D, I_e]` stack.
    ProjectExpertColumns {
        layer: usize,
        target: ExpertTarget,
        expert: usize,
        cols: Vec<usize>,
        dir_f32: Vec<f32>,
        alpha: f32,
        norm_preserving: bool,
    },
    /// Multiply `cols` of expert `expert` in a 3-D `Experts::Dense` `[E, D, I_e]` stack by `scale`.
    ScaleExpertColumns {
        layer: usize,
        target: ExpertTarget,
        expert: usize,
        cols: Vec<usize>,
        scale: f32,
    },
    /// Multiply Gemma 4 `down_exps_scale[expert]` (`F32 [E]`) by `scale`. Undo stores exact
    /// `orig_bits: u32` so even `scale == 0.0` rolls back bit-identically.
    ScaleExpertScalar {
        layer: usize,
        expert: usize,
        scale: f32,
    },
    /// Batch-multiply Gemma 4 `down_exps_scale[e]` for multiple `(expert, scale)` pairs, refusing
    /// uniform scaling across all `E` experts (which `post_ffw_norm_2` cancels).
    ScaleExpertScalarsBatch {
        layer: usize,
        multipliers: Vec<(usize, f32)>,
    },
    /// Low-rank update `W[:, C] += U V^T` on a 2-D dense weight matrix (`1 <= rank <= 32`,
    /// single-`R_dt` host write-back). `cols: Some(C)` updates only sorted unique columns `C`
    /// leaving `j ∉ C` 0-ULP bit-identical; `cols: None` is opt-in full-width (`--dense-nullspace`).
    AddLowRank {
        layer: usize,
        target: ColumnTarget,
        cols: Option<Vec<u32>>,
        rank: usize,
        u_f64: Vec<f64>,
        v_f64: Vec<f64>,
    },
    /// Low-rank update `W[e, :, C] += U V^T` on one expert slice of a 3-D `Experts::Dense` stack
    /// (`1 <= rank <= 32`, single-`R_dt` host write-back).
    AddExpertLowRank {
        layer: usize,
        target: ExpertTarget,
        expert: usize,
        cols: Option<Vec<u32>>,
        rank: usize,
        u_f64: Vec<f64>,
        v_f64: Vec<f64>,
    },
    /// Non-destructive Copy-on-Read host overlay damping of sorted unique PLE rows (`edits.json` v3).
    DampPleRows {
        table_id: u16,
        rows: Vec<u64>,
        scale_f32_bits: u32,
        ple_shard_sha256: String,
    },
}

/// Returns `true` iff `name` refers to a routed MoE expert down-projection tensor/target
/// (excluding shared experts and `router.per_expert_scale`).
pub fn is_routed_expert_target_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.contains("shared_expert") || lower.contains("ffn_down_shexp") || lower.contains("per_expert_scale") {
        return false;
    }
    let has_expert_seg = lower.starts_with("experts.")
        || lower.contains(".experts.")
        || lower.starts_with("switch_mlp.")
        || lower.contains(".switch_mlp.")
        || lower.starts_with("moe.")
        || lower.contains(".moe.");
    let is_down_proj = lower.contains("down_proj") || lower.contains("down_exps");
    matches!(lower.as_str(), "moe_down" | "moe_down_parallel")
        || lower.contains(".moe_down.")
        || lower.contains(".moe_down_parallel.")
        || lower.contains("ffn_down_exps")
        || (has_expert_seg && is_down_proj)
}

/// Central runtime safe-target allow/denylist: freezes decay/conv (`a_log`, `dt_bias`, `beta_proj`,
/// `conv_weight`), MLA/DSA (`kv_a`, `q_a`, `w_uk`, `indexer.*`), `mHC` (`b_pre`, `b_post`, `b_res`),
/// and routed experts (`MoeDown`/`Gemma4MoeDown`) by default unless `allow_routed_experts` is `true`.
pub fn check_safe_target_name(name: &str, allow_routed_experts: bool) -> Result<()> {
    use super::edit_bundle::{SafeTargetClass, classify_edit_target};
    match classify_edit_target(name) {
        SafeTargetClass::Allowed(_) => Ok(()),
        SafeTargetClass::RefusedNotAllowlisted if allow_routed_experts && is_routed_expert_target_name(name) => Ok(()),
        _ => Err(Error::Unsupported(format!(
            "wsp: target {name} is frozen by default safe-target policy (decay/conv, MLA/DSA, mHC, or routed expert)"
        ))),
    }
}

/// Enforce the runtime safe-target policy on an [`EditOp`]: freezes routed MoE expert targets
/// (`MoeDown`/`Gemma4MoeDown`) unless `allow_routed_experts` is `true`.
pub fn check_safe_edit_op(op: &EditOp, allow_routed_experts: bool) -> Result<()> {
    let (layer, target, expert) = match op {
        EditOp::ProjectExpertColumns { layer, target, expert, .. }
        | EditOp::ScaleExpertColumns { layer, target, expert, .. }
        | EditOp::AddExpertLowRank { layer, target, expert, .. }
            if !allow_routed_experts => (*layer, *target, *expert),
        _ => return Ok(()),
    };
    let kind = match target {
        ExpertTarget::MoeDown => TargetKey::MoeDown(layer, expert).kind_name(),
        ExpertTarget::Gemma4MoeDown => TargetKey::Gemma4MoeDown(layer, expert).kind_name(),
    };
    Err(Error::Unsupported(format!(
        "wsp: target layer.{layer}.{kind}.expert.{expert} is frozen by default safe-target policy (decay/conv, MLA/DSA, mHC, or routed expert)"
    )))
}

/// Plain IEEE-754 `f64` ascending inner product (no FMA, T0 across machines).
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

/// Max-abs-scaled T0 Euclidean norm in `f64` using correctly rounded IEEE-754 sqrt via
/// `reference::ops::sqrt_f64`.
pub fn norm_f64(v: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return f64::NAN;
        }
        let a = x.abs();
        if a > scale {
            scale = a;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let inv = 1.0_f64 / scale;
    let mut sum_sq = 0.0_f64;
    for &x in v {
        let r = x * inv;
        sum_sq += r * r;
    }
    scale * sqrt_f64(sum_sq)
}

/// Normalize `v` to unit L2 norm in T0 `f64`, rejecting zero or non-finite vectors.
pub fn normalize_f64(v: &[f64]) -> Result<Vec<f64>> {
    let n = norm_f64(v);
    if !n.is_finite() || n == 0.0 {
        return Err(Error::InvalidArgument(
            "direction vector must be finite and non-zero".into(),
        ));
    }
    Ok(v.iter().map(|&x| x / n).collect())
}

/// Verbatim refusal for residual-direction pullback and MGS basis on Gemma 4 PLE models until
/// Stage B Jacobian pullback is implemented (`docs/FP_CONTRACT_WSP.md` §8).
pub(crate) const GEMMA4_PLE_DIRECTIONAL_ERR: &str = "wsp: residual-direction projection and MGS basis on Gemma 4 PLE models require Stage B Jacobian pullback (use DampPleRows, ScaleColumns, ScaleAttentionHead, or AddLowRank)";

/// Which post-norm gain chain applies to a Gemma 4 residual write (`gemma4.rs:335-431`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PullbackKind {
    AttnOut,
    DenseMlp,
    SharedExpert,
    Gemma4MoeDown,
    StandardMoeDown,
}

/// Read Gemma 4's optional `layer_output_scale` (`F32 [1]`) as `f64` (`1.0` when absent).
pub(crate) fn read_gemma4_layer_output_scale_f64(
    gl: &crate::gemma4::Gemma4LayerExtra,
    layer: usize,
) -> Result<f64> {
    match &gl.layer_output_scale {
        None => Ok(1.0_f64),
        Some(ls) => {
            let v = ls.try_astype(Dtype::F32)?.to_vec()?;
            if v.len() != 1 {
                return Err(Error::Internal(format!(
                    "Gemma 4 layer {layer} layer_output_scale len {} != 1",
                    v.len()
                )));
            }
            Ok(f64::from(v[0]))
        }
    }
}

/// Pull residual-stream direction `d_res` back through Gemma 4 post-norm gains (+ `layer_output_scale`)
/// or Inkling 2 static post-shortconv gains (`d_eff = normalize(d ⊙ g)`).
/// On linear-residual models, returns `normalize_f64(d_res)`.
pub(crate) fn effective_dir_f64(
    model: &LlamaModel,
    layer: usize,
    kind: PullbackKind,
    d_res: &[f64],
) -> Result<Vec<f64>> {
    let d_model = model.config.hidden_size;
    if d_res.len() != d_model {
        return Err(Error::InvalidArgument(format!(
            "direction length {} != hidden_size {d_model}",
            d_res.len()
        )));
    }
    if model.gemma4.is_some() && model.inkling2.is_some() {
        return Err(Error::Internal(
            "effective_dir_f64: gemma4 and inkling2 both set".into(),
        ));
    }
    if let Some(ink) = &model.inkling2 {
        let il = ink.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                ink.layers.len()
            ))
        })?;
        let conv = match kind {
            PullbackKind::AttnOut => &il.attn_post_conv,
            PullbackKind::StandardMoeDown => &il.ffn_post_conv,
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "effective_dir_f64: unsupported Inkling 2 target kind {kind:?}"
                )));
            }
        };
        let Some(tap_arr) = conv.taps.last() else {
            return Err(Error::InvalidArgument(
                "effective_dir_f64: Inkling 2 shortconv has no taps".into(),
            ));
        };
        let tap_last = tap_arr.try_astype(Dtype::F32)?.to_vec()?;
        if tap_last.len() != d_res.len() {
            return Err(Error::Internal(format!(
                "effective_dir_f64: Inkling 2 shortconv tap len {} != hidden_size {}",
                tap_last.len(),
                d_res.len()
            )));
        }
        let mut pulled = Vec::with_capacity(d_res.len());
        for (&d, &t) in d_res.iter().zip(&tap_last) {
            let g = 1.0_f64 + f64::from(t);
            pulled.push(d * g);
        }
        return normalize_f64(&pulled);
    }
    if ops_spine::has_glm5_mhc(model) {
        return Err(Error::Unsupported(ops_spine::GLM5_MHC_DIRECTIONAL_ERR.into()));
    }
    let Some(g4) = &model.gemma4 else { return normalize_f64(d_res); };
    if g4.ple.is_some() || g4.layers.iter().any(|l| l.ple.is_some()) {
        return Err(Error::Unsupported(GEMMA4_PLE_DIRECTIONAL_ERR.into()));
    }
    let gl = g4
        .layers
        .get(layer)
        .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of range")))?;

    let read_w = |a: &Array| -> Result<Vec<f64>> {
        let v = a.try_astype(Dtype::F32)?.to_vec()?;
        if v.len() != d_model {
            return Err(Error::Internal(format!(
                "Gemma 4 post-norm weight len {} != hidden_size {d_model}",
                v.len()
            )));
        }
        Ok(v.into_iter().map(f64::from).collect())
    };

    let gain: Vec<f64> = match kind {
        PullbackKind::AttnOut => read_w(&gl.post_attn_norm.weight)?,
        PullbackKind::DenseMlp => {
            let g_ffn = read_w(&gl.post_ffn_norm.weight)?;
            match &gl.moe {
                None => g_ffn,
                Some(moe) => {
                    let g1 = read_w(&moe.post_ffw_norm_1.weight)?;
                    g_ffn.iter().zip(&g1).map(|(&a, &b)| a * b).collect()
                }
            }
        }
        PullbackKind::Gemma4MoeDown => {
            let moe = gl.moe.as_ref().ok_or_else(|| {
                Error::InvalidArgument(format!("Gemma 4 layer {layer} has no MoE branch"))
            })?;
            let g_ffn = read_w(&gl.post_ffn_norm.weight)?;
            let g2 = read_w(&moe.post_ffw_norm_2.weight)?;
            g_ffn.iter().zip(&g2).map(|(&a, &b)| a * b).collect()
        }
        PullbackKind::SharedExpert | PullbackKind::StandardMoeDown => {
            return normalize_f64(d_res);
        }
    };

    let s_l = read_gemma4_layer_output_scale_f64(gl, layer)?;
    if !s_l.is_finite() || s_l == 0.0 {
        return Err(Error::InvalidArgument(format!(
            "effective_dir_f64: Gemma 4 layer {layer} has non-finite or zero layer_output_scale ({s_l})"
        )));
    }
    let pulled: Vec<f64> = d_res.iter().zip(&gain).map(|(&d, &g)| (d * g) * s_l).collect();
    normalize_f64(&pulled)
}

/// Resolve a 2-D dense weight array `(w, rows, in_features, key, pullback)` inside `model`.
pub(crate) fn resolve_column_target(
    model: &LlamaModel,
    layer: usize,
    target: ColumnTarget,
) -> Result<(&Array, usize, usize, TargetKey, PullbackKind)> {
    let (lin, key, pb) = if let Some(ink) = &model.inkling2 {
        let il = ink.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                ink.layers.len()
            ))
        })?;
        match target {
            ColumnTarget::AttnOut => (&il.o_proj, TargetKey::AttnOut(layer), PullbackKind::AttnOut),
            ColumnTarget::LinearAttnOut => return Err(Error::InvalidArgument(format!("layer {layer} Inkling 2 has no linear_attn.out_proj"))),
            ColumnTarget::DenseMlp => return Err(Error::InvalidArgument("--target dense refused: Inkling 2 has no FeedForward::Dense layers".into())),
            ColumnTarget::SharedExpert => return Err(Error::InvalidArgument(format!("layer {layer} Inkling 2 has no shared_expert"))),
        }
    } else if let Some(res) = ops_spine::resolve_specialized_column_target(model, layer, target) {
        res?
    } else {
        let blk = model.layers.get(layer).ok_or_else(|| {
            Error::InvalidArgument(format!("layer {layer} out of range for model with {} layers", model.layers.len()))
        })?;
        match target {
            ColumnTarget::AttnOut => {
                let Mixer::Attention(a) = &blk.mixer else {
                    return Err(Error::Unsupported(format!("layer {layer} is Mixer::Linear (no AttnOut o_proj)")));
                };
                (&a.o, TargetKey::AttnOut(layer), PullbackKind::AttnOut)
            }
            ColumnTarget::LinearAttnOut => {
                let Mixer::Linear(gdn) = &blk.mixer else {
                    return Err(Error::Unsupported(format!("layer {layer} is Mixer::Attention (no linear_attn.out_proj)")));
                };
                if gdn.out_tiled.is_some() {
                    return Err(Error::Unsupported(format!(
                        "wsp: linear_attn.out_proj on tiled GGUF layout (layer {layer}) is unsupported; requires untiled HF column order"
                    )));
                }
                (&gdn.out, TargetKey::LinearAttnOut(layer), PullbackKind::AttnOut)
            }
            ColumnTarget::DenseMlp => {
                let FeedForward::Dense(mlp) = &blk.mlp else {
                    return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Dense")));
                };
                (&mlp.down, TargetKey::DenseMlp(layer), PullbackKind::DenseMlp)
            }
            ColumnTarget::SharedExpert => {
                let FeedForward::Moe(moe) = &blk.mlp else {
                    return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Moe")));
                };
                let sh = moe.shared.as_ref().ok_or_else(|| {
                    Error::InvalidArgument(format!("layer {layer} MoE has no shared_expert"))
                })?;
                (&sh.mlp.down, TargetKey::SharedExpert(layer), PullbackKind::SharedExpert)
            }
        }
    };
    let Linear::Dense { w, bias } = lin else {
        return Err(Error::Unsupported(format!(
            "WSP edit on layer {layer} {target:?} requires Linear::Dense (quantised/GGUF refused)"
        )));
    };
    if let Some(b) = bias {
        let vals = b.try_astype(Dtype::F32)?.to_vec()?;
        if vals.iter().any(|&v| v != 0.0) {
            return Err(Error::Unsupported(format!(
                "WSP edit on layer {layer} {target:?} refused: non-zero Linear::Dense.bias is not yet supported"
            )));
        }
    }
    let &[rows, cols] = w.shape() else {
        return Err(Error::Internal(format!(
            "expected 2-D weight for layer {layer} {target:?}, got {:?}",
            w.shape()
        )));
    };
    Ok((w, rows, cols, key, pb))
}

/// Resolve a 3-D dense expert weight array `(w, num_experts, rows, in_features, key, pullback)`.
pub(crate) fn resolve_expert_target(
    model: &LlamaModel,
    layer: usize,
    target: ExpertTarget,
    expert: usize,
) -> Result<(&Array, usize, usize, usize, TargetKey, PullbackKind)> {
    let (ex, key, pb) = match target {
        ExpertTarget::MoeDown => {
            if let Some(ink) = &model.inkling2 {
                let il = ink.layers.get(layer).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "layer {layer} out of range for model with {} layers",
                        ink.layers.len()
                    ))
                })?;
                if !matches!(&il.moe.down, Experts::Dense { .. }) {
                    return Err(Error::Unsupported(format!(
                        "inkling2 wsp probe: --target moe requires dense float ffn_down_exps (layer {layer} is quantized or offloaded)"
                    )));
                }
                (&il.moe.down, TargetKey::MoeDown(layer, expert), PullbackKind::StandardMoeDown)
            } else {
                let ffn = super::detach::wsp_layer_ffn(model, layer).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "layer {layer} out of range for model with {} layers",
                        super::detach::wsp_num_layers(model)
                    ))
                })?;
                let FeedForward::Moe(moe) = ffn else {
                    return Err(Error::InvalidArgument(format!("layer {layer} is not FeedForward::Moe")));
                };
                (&moe.down, TargetKey::MoeDown(layer, expert), PullbackKind::StandardMoeDown)
            }
        }
        ExpertTarget::Gemma4MoeDown => {
            let g4 = model.gemma4.as_ref().ok_or_else(|| {
                Error::InvalidArgument("Gemma4MoeDown requires a Gemma 4 model".into())
            })?;
            let gl = g4
                .layers
                .get(layer)
                .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of range")))?;
            let moe = gl.moe.as_ref().ok_or_else(|| {
                Error::InvalidArgument(format!("Gemma 4 layer {layer} has no MoE branch"))
            })?;
            (&moe.down_exps, TargetKey::Gemma4MoeDown(layer, expert), PullbackKind::Gemma4MoeDown)
        }
    };
    if matches!(ex, Experts::Offloaded(_)) {
        return Err(Error::Unsupported(format!(
            "offload: WSP unsupported on unpinned offloaded layer {layer}; pin via --pin-moe-layers {layer} or use --offload none|engram"
        )));
    }
    let Experts::Dense { w } = ex else {
        return Err(Error::Unsupported(format!(
            "WSP edit on layer {layer} {target:?} requires Experts::Dense (quantised/GGUF refused)"
        )));
    };
    let &[num_e, rows, cols] = w.shape() else {
        return Err(Error::Internal(format!(
            "expected 3-D [E, D, I] expert weight, got {:?}",
            w.shape()
        )));
    };
    if expert >= num_e {
        return Err(Error::InvalidArgument(format!(
            "expert {expert} out of range for layer {layer} ({num_e} experts)"
        )));
    }
    Ok((w, num_e, rows, cols, key, pb))
}

/// Resolve Gemma 4 `down_exps_scale` (`F32 [E]`) and its on-disk source dtype at `layer`.
pub(crate) fn resolve_gemma4_down_exps_scale(
    model: &LlamaModel,
    layer: usize,
) -> Result<(&Array, usize, Dtype)> {
    let g4 = model.gemma4.as_ref().ok_or_else(|| {
        Error::Unsupported("ScaleExpertScalar requires a Gemma 4 model".into())
    })?;
    let gl = g4
        .layers
        .get(layer)
        .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of range")))?;
    let moe = gl.moe.as_ref().ok_or_else(|| {
        Error::InvalidArgument(format!("Gemma 4 layer {layer} has no MoE branch"))
    })?;
    let scale_arr = moe.down_exps_scale.as_ref().ok_or_else(|| {
        Error::Unsupported(format!("Gemma 4 layer {layer} has no down_exps_scale tensor"))
    })?;
    Ok((scale_arr, scale_arr.size(), moe.down_exps_scale_src_dtype))
}

/// Resolve any [`TargetKey`] to `(weight_array, expert_base, rows, in_features)` for pre-validated
/// transactional rollback.
pub(crate) fn resolve_target_slice(
    model: &LlamaModel,
    key: TargetKey,
) -> Result<(&Array, usize, usize, usize)> {
    match key {
        TargetKey::AttnOut(l) => { let (w, r, c, _, _) = resolve_column_target(model, l, ColumnTarget::AttnOut)?; Ok((w, 0, r, c)) }
        TargetKey::LinearAttnOut(l) => { let (w, r, c, _, _) = resolve_column_target(model, l, ColumnTarget::LinearAttnOut)?; Ok((w, 0, r, c)) }
        TargetKey::DenseMlp(l) => { let (w, r, c, _, _) = resolve_column_target(model, l, ColumnTarget::DenseMlp)?; Ok((w, 0, r, c)) }
        TargetKey::SharedExpert(l) => { let (w, r, c, _, _) = resolve_column_target(model, l, ColumnTarget::SharedExpert)?; Ok((w, 0, r, c)) }
        TargetKey::MoeDown(l, e) => { let (w, _, r, c, _, _) = resolve_expert_target(model, l, ExpertTarget::MoeDown, e)?; Ok((w, e * r * c, r, c)) }
        TargetKey::Gemma4MoeDown(l, e) => { let (w, _, r, c, _, _) = resolve_expert_target(model, l, ExpertTarget::Gemma4MoeDown, e)?; Ok((w, e * r * c, r, c)) }
        TargetKey::Gemma4DownExpsScale(l) => { let (w, n, _) = resolve_gemma4_down_exps_scale(model, l)?; Ok((w, 0, 1, n)) }
        TargetKey::PleTable(id) => Err(Error::Internal(format!(
            "resolve_target_slice called on host-only PleTable({id})"
        ))),
    }
}

/// Validate `cols`: non-empty, all `< in_features`, no duplicates.
pub(crate) fn validate_cols(cols: &[usize], in_features: usize) -> Result<()> {
    if cols.is_empty() {
        return Err(Error::InvalidArgument("cols must be non-empty".into()));
    }
    let mut seen = std::collections::HashSet::with_capacity(cols.len());
    for &c in cols {
        if c >= in_features {
            return Err(Error::InvalidArgument(format!(
                "column {c} out of range for in_features = {in_features}"
            )));
        }
        if !seen.insert(c) {
            return Err(Error::InvalidArgument(format!("duplicate column index {c}")));
        }
    }
    Ok(())
}

fn store_col_f32(dt: Dtype, vals: &[f32]) -> RawColumnBits {
    match dt.size() {
        4 => RawColumnBits::U32(vals.iter().map(|&v| dt.store(v)).collect()),
        _ => RawColumnBits::U16(vals.iter().map(|&v| dt.store(v) as u16).collect()),
    }
}

fn load_col_f32(dt: Dtype, raw: &RawColumnBits) -> Vec<f32> {
    match raw {
        RawColumnBits::U32(v) => v.iter().map(|&b| dt.load(b)).collect(),
        RawColumnBits::U16(v) => v.iter().map(|&b| dt.load(u32::from(b))).collect(),
    }
}

/// Exact single-`R_dt` column projection (`alpha == 0.0` returns `orig.clone()` bit-identically).
pub(crate) fn compute_projected_col(
    dt: Dtype,
    orig: &RawColumnBits,
    u_hat_f32: &[f32],
    alpha: f32,
    norm_preserving: bool,
    collinearity_floor: f32,
) -> RawColumnBits {
    if alpha == 0.0 {
        return orig.clone();
    }
    let w = load_col_f32(dt, orig);
    let mut dot = 0.0_f32;
    for (&u, &x) in u_hat_f32.iter().zip(&w) {
        dot = add(dot, mul(u, x));
    }
    let scaled = if alpha == 1.0 { dot } else { mul(alpha, dot) };
    let mut out = Vec::with_capacity(w.len());
    for (&u, &x) in u_hat_f32.iter().zip(&w) {
        out.push(sub(x, mul(u, scaled)));
    }
    if norm_preserving {
        let mut s_old = 0.0_f32;
        let mut s_new = 0.0_f32;
        for (&xo, &xn) in w.iter().zip(&out) {
            s_old = add(s_old, mul(xo, xo));
            s_new = add(s_new, mul(xn, xn));
        }
        let n_old = sqrt(s_old);
        let n_new = sqrt(s_new);
        if n_new >= mul(collinearity_floor, n_old)
            && n_new > 0.0
            && n_old.is_finite()
            && n_new.is_finite()
        {
            let ratio = div(n_old, n_new).min(NORM_PRESERVE_MAX_RATIO);
            for v in &mut out {
                *v = mul(*v, ratio);
            }
        }
    }
    store_col_f32(dt, &out)
}

/// Exact single-`R_dt` column scaling (`scale == 1.0` returns `orig.clone()` bit-identically).
pub(crate) fn compute_scaled_col(dt: Dtype, orig: &RawColumnBits, scale: f32) -> RawColumnBits {
    if scale == 1.0 {
        return orig.clone();
    }
    let w = load_col_f32(dt, orig);
    let out: Vec<f32> = w.into_iter().map(|x| mul(x, scale)).collect();
    store_col_f32(dt, &out)
}

/// Exact single-`R_dt` rank-1 update (`alpha == 0.0` returns `orig.clone()` bit-identically).
pub(crate) fn compute_rank1_col(
    dt: Dtype,
    orig: &RawColumnBits,
    u_f32: &[f32],
    v_col: f32,
    alpha: f32,
) -> RawColumnBits {
    if alpha == 0.0 {
        return orig.clone();
    }
    let w = load_col_f32(dt, orig);
    let av = mul(alpha, v_col);
    let mut out = Vec::with_capacity(w.len());
    for (&u, &x) in u_f32.iter().zip(&w) {
        out.push(add(x, mul(u, av)));
    }
    store_col_f32(dt, &out)
}
