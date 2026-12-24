//! Default safe-target allowlist and fail-closed denylist for WSP `edit.safetensors` bundles,
//! `wsp apply-edits`, and `wsp export`.
//!
//! Default safe spine targets:
//! - Attention output readout: `self_attn.o_proj`, `attn_output`, `o_proj`
//! - Dense MLP down-projection: `mlp.down_proj`, `ffn_down`
//! - MoE shared-expert down-projection: `mlp.shared_experts.down_proj`,
//!   `mlp.shared_expert.down_proj`, `ffn_down_shexp`
//! - Post-gate SSM / GDN readout: `ssm_out`, `linear_attn.out_proj`, `mixer.out_proj`,
//!   `shortconv.out_proj`, `mamba.out_proj`
//! - Post-gate KDA readout: `kda_out`, `linear_attn.o_proj`, `kda.o_proj`
//!
//! Explicitly refused (fail-closed unless explicitly overridden):
//! - Recurrent decay / conv gates: `a_log`, `dt_bias`, `beta_proj`, `conv_weight` (and aliases)
//! - MLA / DSA compression bottlenecks: `kv_a`, `q_a`, `w_uk`, `indexer.*`
//! - `mHC` Sinkhorn biases: `b_pre`, `b_post`, `b_res`

use super::super::ops::ColumnTarget;
use crate::{Error, Result};

/// Spine projection target inside a decoder layer supported by `edit.safetensors` and `wsp export`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EditModule {
    /// `self_attn.o_proj` / `attn_output` (`ColumnTarget::AttnOut`).
    AttnOut,
    /// `mlp.shared_experts.down_proj` / `mlp.shared_expert.down_proj` (`ColumnTarget::SharedExpert`).
    SharedExpert,
    /// `mlp.down_proj` / `ffn_down` (`ColumnTarget::DenseMlp`).
    DenseMlp,
    /// Post-gate SSM / GDN readout (`ssm_out` / `linear_attn.out_proj`).
    SsmOut,
    /// Post-gate KDA readout (`kda_out` / `linear_attn.o_proj`).
    KdaOut,
}

/// Classification result from [`classify_edit_target`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeTargetClass {
    /// Target is on the default safe spine allowlist.
    Allowed(EditModule),
    /// Refused recurrent decay or convolution gate (`a_log`, `dt_bias`, `beta_proj`, `conv_weight`).
    RefusedRecurrentDecayOrConv,
    /// Refused MLA or DSA compression bottleneck (`kv_a`, `q_a`, `w_uk`, `indexer.*`).
    RefusedMlaOrDsaBottleneck,
    /// Refused `mHC` Sinkhorn bias (`b_pre`, `b_post`, `b_res`).
    RefusedMhcSinkhornBias,
    /// Target is not on the default safe spine allowlist (fail-closed).
    RefusedNotAllowlisted,
}

impl EditModule {
    /// Canonical module suffix in `edit.safetensors` (`layer<N>.<module>.{P,Q}`).
    pub const fn hf_name(self) -> &'static str {
        match self {
            EditModule::AttnOut => "self_attn.o_proj",
            EditModule::SharedExpert => "mlp.shared_experts.down_proj",
            EditModule::DenseMlp => "mlp.down_proj",
            EditModule::SsmOut => "ssm_out",
            EditModule::KdaOut => "kda_out",
        }
    }

    /// Corresponding [`ColumnTarget`] for in-memory [`super::WeightEditSession`] warm-start.
    pub const fn column_target(self) -> Option<ColumnTarget> {
        match self {
            EditModule::AttnOut => Some(ColumnTarget::AttnOut),
            EditModule::SharedExpert => Some(ColumnTarget::SharedExpert),
            EditModule::DenseMlp => Some(ColumnTarget::DenseMlp),
            EditModule::SsmOut | EditModule::KdaOut => Some(ColumnTarget::LinearAttnOut),
        }
    }

    /// Construct from a [`ColumnTarget`].
    pub const fn from_column_target(target: ColumnTarget) -> Self {
        match target {
            ColumnTarget::AttnOut => EditModule::AttnOut,
            ColumnTarget::LinearAttnOut => EditModule::SsmOut,
            ColumnTarget::SharedExpert => EditModule::SharedExpert,
            ColumnTarget::DenseMlp => EditModule::DenseMlp,
        }
    }

    /// Canonical GGUF LoRA module stem (`blk.<N>.<stem>.weight.lora_{a,b}`).
    pub const fn gguf_lora_name(self) -> &'static str {
        match self {
            EditModule::AttnOut => "attn_output",
            EditModule::SharedExpert => "ffn_down_shexp",
            EditModule::DenseMlp => "ffn_down",
            EditModule::SsmOut => "ssm_out",
            EditModule::KdaOut => "kda_out",
        }
    }

    /// Canonical PEFT module path suffix (`layers.<N>.<peft_module>`).
    pub const fn peft_module_name(self, shared_plural: bool) -> &'static str {
        match self {
            EditModule::AttnOut => "self_attn.o_proj",
            EditModule::SharedExpert => {
                if shared_plural {
                    "mlp.shared_experts.down_proj"
                } else {
                    "mlp.shared_expert.down_proj"
                }
            }
            EditModule::DenseMlp => "mlp.down_proj",
            EditModule::SsmOut => "linear_attn.out_proj",
            EditModule::KdaOut => "linear_attn.o_proj",
        }
    }

    /// Parse a canonical or alias module name from `edit.safetensors` or a target spec.
    pub fn from_bundle_name(s: &str) -> Option<Self> {
        let trimmed = strip_layer_and_weight_wrapper(s);
        match trimmed {
            "self_attn.o_proj" | "attn_output" | "o_proj" | "mixer.o_proj" => Some(EditModule::AttnOut),
            "mlp.shared_experts.down_proj"
            | "mlp.shared_expert.down_proj"
            | "shared_experts.down_proj"
            | "shared_expert.down_proj"
            | "mixer.shared_experts.down_proj"
            | "ffn_down_shexp" => Some(EditModule::SharedExpert),
            "mlp.down_proj" | "down_proj" | "ffn_down" | "mixer.down_proj" | "feed_forward.w2" => Some(EditModule::DenseMlp),
            "ssm_out"
            | "linear_attn.out_proj"
            | "mixer.out_proj"
            | "shortconv.out_proj"
            | "conv.out_proj"
            | "mamba.out_proj" => Some(EditModule::SsmOut),
            "kda_out" | "linear_attn.o_proj" | "kda.o_proj" => Some(EditModule::KdaOut),
            _ => None,
        }
    }
}

fn strip_layer_and_weight_wrapper(raw: &str) -> &str {
    let mut s = raw.trim();
    if let Some(stripped) = s.strip_suffix(".weight") {
        s = stripped;
    }
    for prefix in ["model.language_model.layers.", "model.layers.", "backbone.layers.", "blk."] {
        if let Some(after) = s.strip_prefix(prefix)
            && let Some((num, rest)) = after.split_once('.')
            && !num.is_empty()
            && num.bytes().all(|b| b.is_ascii_digit())
        {
            s = rest;
            break;
        }
    }
    if let Some(after) = s.strip_prefix("layer")
        && let Some((num, rest)) = after.split_once('.')
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        s = rest;
    }
    s
}

/// Classify a module or tensor name against the default WSP safe-target allowlist & denylist.
pub fn classify_edit_target(name: &str) -> SafeTargetClass {
    let norm = strip_layer_and_weight_wrapper(name);
    let lower = norm.to_ascii_lowercase();
    let segments: Vec<&str> = lower.split('.').collect();

    // 1. Recurrent decay / conv gates (always checked before allowlist).
    if segments.iter().any(|&seg| {
        matches!(
            seg,
            "a_log"
                | "dt_bias"
                | "beta_proj"
                | "conv_weight"
                | "conv_w"
                | "conv1d"
                | "ssm_a"
                | "ssm_d"
                | "ssm_in"
                | "ssm_norm"
                | "ssm_dt"
                | "ssm_beta"
                | "ssm_conv1d"
                | "ssm_conv1d_q"
                | "ssm_conv1d_k"
                | "ssm_conv1d_v"
                | "in_proj"
                | "kda_a_log"
                | "kda_dt_bias"
                | "kda_beta"
                | "kda_conv1d"
                | "kda_f_a"
                | "kda_f_b"
                | "kda_g_a"
                | "kda_g_b"
                | "in_proj_a"
                | "in_proj_b"
                | "f_a_proj"
                | "f_b_proj"
                | "g_a_proj"
                | "g_b_proj"
        )
    }) || segments.last() == Some(&"conv")
        || (segments.last() == Some(&"d") && matches!(segments.first(), Some(&"mamba" | &"mixer")))
        || lower.contains("a_log")
        || lower.contains("dt_bias")
        || lower.contains("beta_proj")
        || lower.contains("conv_weight")
        || lower.contains("conv_w")
    {
        return SafeTargetClass::RefusedRecurrentDecayOrConv;
    }

    // 2. MLA / DSA compression bottlenecks.
    if segments.iter().any(|&seg| {
        matches!(
            seg,
            "kv_a"
                | "q_a"
                | "w_uk"
                | "w_uv"
                | "indexer"
                | "kv_a_proj_with_mqa"
                | "q_a_proj"
                | "attn_kv_a"
                | "attn_q_a"
                | "attn_k_b"
                | "attn_v_b"
                | "attn_kv_b"
                | "kv_a_layernorm"
                | "q_a_layernorm"
                | "ffn_latent_down"
                | "ffn_latent_up"
                | "fc1_latent_proj"
                | "fc2_latent_proj"
        )
    }) || lower.contains("indexer.")
        || lower.contains("indexer_")
        || lower.contains("kv_a")
        || lower.contains("q_a")
        || lower.contains("w_uk")
        || lower.contains("w_uv")
    {
        return SafeTargetClass::RefusedMlaOrDsaBottleneck;
    }

    // 3. mHC Sinkhorn biases.
    if segments.iter().any(|&seg| {
        matches!(seg, "b_pre" | "b_post" | "b_res" | "h_pre" | "h_post" | "h_res" | "mhc")
            || seg.ends_with("_mhc")
    }) || lower.contains("b_pre")
        || lower.contains("b_post")
        || lower.contains("b_res")
        || lower.contains("_mhc_")
    {
        return SafeTargetClass::RefusedMhcSinkhornBias;
    }

    // 4. Default safe spine allowlist.
    if let Some(m) = EditModule::from_bundle_name(norm) {
        return SafeTargetClass::Allowed(m);
    }

    SafeTargetClass::RefusedNotAllowlisted
}

/// Enforce the default WSP safe-target allowlist (fail-closed unless `allow_unsafe_override` is
/// `true`). Returns `Ok(Some(module))` for allowlisted targets, `Ok(None)` only when
/// `allow_unsafe_override` is `true` for a non-allowlisted target, and `Err(Error::Unsupported)`
/// with a specific class reason otherwise.
pub fn check_safe_edit_target(name: &str, allow_unsafe_override: bool) -> Result<Option<EditModule>> {
    match classify_edit_target(name) {
        SafeTargetClass::Allowed(m) => Ok(Some(m)),
        SafeTargetClass::RefusedRecurrentDecayOrConv if !allow_unsafe_override => {
            Err(Error::Unsupported(format!(
                "refusing recurrent decay/conv gate target {name:?} (frozen by default safe-target policy)"
            )))
        }
        SafeTargetClass::RefusedMlaOrDsaBottleneck if !allow_unsafe_override => {
            Err(Error::Unsupported(format!(
                "refusing MLA/DSA compression bottleneck target {name:?} (frozen by default safe-target policy)"
            )))
        }
        SafeTargetClass::RefusedMhcSinkhornBias if !allow_unsafe_override => {
            Err(Error::Unsupported(format!(
                "refusing mHC Sinkhorn bias target {name:?} (frozen by default safe-target policy)"
            )))
        }
        SafeTargetClass::RefusedNotAllowlisted if !allow_unsafe_override => {
            Err(Error::Unsupported(format!(
                "refusing target {name:?}: not in default safe-target allowlist (self_attn.o_proj, attn_output, mlp.down_proj, mlp.shared_experts.down_proj, ssm_out, kda_out)"
            )))
        }
        _ => Ok(None),
    }
}

/// Ordered candidate HF safetensors weight tensor names for `(layer, module)`.
pub(in crate::wsp::edit_bundle) fn candidate_weight_names(layer: usize, module: EditModule) -> Vec<String> {
    let prefixes = [
        format!("model.language_model.layers.{layer}"),
        format!("model.llm.layers.{layer}"),
        format!("model.layers.{layer}"),
    ];
    let suffixes: &[&str] = match module {
        EditModule::AttnOut => &["self_attn.o_proj.weight", "attn.wo_ud.weight", "attn_output.weight"],
        EditModule::SharedExpert => &[
            "mlp.shared_experts.down_proj.weight",
            "mlp.shared_expert.down_proj.weight",
        ],
        EditModule::DenseMlp => &["mlp.down_proj.weight"],
        EditModule::SsmOut => &[
            "linear_attn.out_proj.weight",
            "mixer.out_proj.weight",
            "shortconv.out_proj.weight",
            "mamba.out_proj.weight",
            "ssm_out.weight",
        ],
        EditModule::KdaOut => &[
            "linear_attn.o_proj.weight",
            "kda.o_proj.weight",
            "self_attn.o_proj.weight",
            "kda_out.weight",
        ],
    };
    let mut out = Vec::with_capacity(prefixes.len() * suffixes.len());
    for sfx in suffixes {
        for pfx in &prefixes {
            out.push(format!("{pfx}.{sfx}"));
        }
    }
    out
}

/// Ordered candidate GGUF tensor names for `(layer, module)`.
pub(in crate::wsp::edit_bundle) fn candidate_gguf_names(layer: usize, module: EditModule) -> Vec<String> {
    match module {
        EditModule::AttnOut => vec![format!("blk.{layer}.attn_output.weight")],
        EditModule::SharedExpert => vec![format!("blk.{layer}.ffn_down_shexp.weight")],
        EditModule::DenseMlp => vec![format!("blk.{layer}.ffn_down.weight")],
        EditModule::SsmOut => vec![
            format!("blk.{layer}.ssm_out.weight"),
            format!("blk.{layer}.shortconv.out_proj.weight"),
        ],
        EditModule::KdaOut => vec![
            format!("blk.{layer}.kda_out.weight"),
            format!("blk.{layer}.ssm_out.weight"),
            format!("blk.{layer}.attn_output.weight"),
        ],
    }
}
