//! Shared KV quantisation parsing and one-time load policy.

use crate::array::invalid;
use crate::kvcache::{KvCacheConfig, KvQuant};
use crate::nn::{ArchId, LlamaModel};
use crate::{Dtype, Result};

use super::super::store::ERR_TQ4_PROTECT_REQUIRES_TQ4;

/// Pinned refusal string when a draft-model or MTP cache receives `Tq4` / `TqK8V4`
/// (`approved-spec.md` §3).
pub const ERR_DRAFT_MTP_TQ4: &str =
    "kv_quant tq4: draft-model and MTP KV caches must remain unquantised (BF16/F16)";

/// Parse a KV quantisation as the CLI takes it (`--kv-quant`): `none` (unquantised: rows in the
/// store dtype, [`KvCacheConfig::store_dt`]), `auto`, `q8`, `q4`, `tq4`, `tq-k8v4`, `tq-k4v2`, or `tq-k3v2`.
/// Dtype names are refused here: the store dtype is `--kv-dtype` ([`crate::kvcache::parse_kv_dtype`]: bf16, f16, f32).
pub fn parse_kv_quant(s: &str) -> Result<Option<KvQuant>> {
    match s {
        "none" => Ok(None),
        "auto" => Ok(Some(KvQuant::Auto)),
        "q8" => Ok(Some(KvQuant::Q8)),
        "q4" => Ok(Some(KvQuant::Q4)),
        "tq4" => Ok(Some(KvQuant::Tq4)),
        "tq-k8v4" => Ok(Some(KvQuant::TqK8V4)),
        "tq-k4v2" => Ok(Some(KvQuant::TqK4V2)),
        "tq-k3v2" => Ok(Some(KvQuant::TqK3V2)),
        "bf16" | "f16" | "fp16" | "half" | "f32" | "fp32" | "float" => Err(invalid(format!(
            "KV storage {s:?}: not a quantisation; use \"none\" (unquantised; or auto, q8, q4, tq4, tq-k8v4, tq-k4v2, tq-k3v2), and choose the store dtype with --kv-dtype (bf16, the default under f32 activations; f16; f32, the activation dtype of f32-activation models)"
        ))),
        _ => Err(invalid(format!(
            "KV storage {s:?}: expected auto, none, q8, q4, tq4, tq-k8v4, tq-k4v2 or tq-k3v2"
        ))),
    }
}

/// Canonical CLI/API name for an optional [`KvQuant`].
pub fn kv_quant_name(q: Option<KvQuant>) -> String {
    match q {
        None => "none".into(),
        Some(KvQuant::Q8) => "q8".into(),
        Some(KvQuant::Q4) => "q4".into(),
        Some(KvQuant::Affine { bits, group }) => format!("q{bits}g{group}"),
        Some(KvQuant::Tq4 | KvQuant::SealedTq4) => "tq4".into(),
        Some(KvQuant::Auto) => "auto".into(),
        Some(KvQuant::TqK4V2) => "tq-k4v2".into(),
        Some(KvQuant::TqK3V2) => "tq-k3v2".into(),
        Some(KvQuant::TqK8V4) => "tq-k8v4".into(),
    }
}

/// Refuse explicit `--[no-]kv-tq4-protect-boundaries` / `"kv_tq4_protect_boundaries"` unless
/// `--kv-quant` is `tq4` or `tq-k8v4`.
pub fn validate_tq4_protect_flag(explicit: bool, quant: Option<KvQuant>) -> Result<()> {
    if explicit && !quant.is_some_and(|q| q.is_tq4()) {
        return Err(invalid(ERR_TQ4_PROTECT_REQUIRES_TQ4.into()));
    }
    Ok(())
}

/// Fail-closed guard for draft-model and MTP cache constructors on `Tq4`/`TqK8V4`.
pub(crate) fn reject_tq4_draft_or_mtp(cfg: &KvCacheConfig) -> Result<()> {
    if cfg.dyadic_sparse.is_some() || cfg.quant.is_some_and(|q| q.is_tq4() || q.is_sealed() || q == KvQuant::Auto) {
        return Err(invalid(ERR_DRAFT_MTP_TQ4.into()));
    }
    Ok(())
}

/// Resolve `cfg` against `model` before `new_cache_with`, `kv_estimate`, or `model_fingerprint`.
///
/// On compressed MLA latent models (`DeepSeek2`, `GLM-5`), `Tq4` and `TqK8V4` are auto-bypassed
/// (`quant = None`, keeping `store_dt` and avoiding the `store_dt(F32)` widening trap) and the
/// pinned `stderr` notice is returned.
pub fn resolve_kv_config(
    model: &crate::nn::LlamaModel,
    cfg: KvCacheConfig,
) -> (KvCacheConfig, Option<String>) {
    if model.arch_caps().kv.bypass_tq4_to_latent {
        let mode = match cfg.quant {
            Some(KvQuant::Tq4) => Some("tq4"),
            Some(KvQuant::TqK8V4) => Some("tq-k8v4"),
            _ => None,
        };
        if let Some(mode) = mode {
            let resolved = KvCacheConfig { quant: None, ..cfg };
            let store_dt = resolved.store_dt(model.activation_dtype()).name();
            let notice = format!(
                "preflight: note: --kv-quant {mode} bypassed on compressed MLA latent cache (keeping {store_dt} c_kv + k_rope)"
            );
            return (resolved, Some(notice));
        }
    }
    (cfg, None)
}

/// [`resolve_kv_config`] that prints the MLA bypass downgrade notice once to `stderr` via a
/// best-effort fallible single-line `check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS` write.
pub fn resolve_kv_config_with_notice(
    model: &crate::nn::LlamaModel,
    cfg: KvCacheConfig,
) -> KvCacheConfig {
    let (resolved, notice) = resolve_kv_config(model, cfg);
    if let Some(msg) = notice {
        let body = msg.strip_prefix("preflight: note: ").unwrap_or(msg.as_str());
        let clean: String = body
            .chars()
            .flat_map(|c| match c {
                '\r' => ['\\', 'r'].into_iter().take(2),
                '\n' => ['\\', 'n'].into_iter().take(2),
                other => [other, '\0'].into_iter().take(1),
            })
            .collect();
        let _ = std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!(
                "check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS: {clean} | fix: omit --kv-quant on MLA checkpoints or use dense bf16/f16\n"
            ),
        );
    }
    resolved
}

pub(crate) fn sealed_head_dim(model: &LlamaModel) -> usize {
    model.gemma4.as_ref().map_or(model.config.head_dim, |g| g.config.head_dim_global)
}

pub(crate) fn supports_sealed(model: &LlamaModel, cfg: &KvCacheConfig) -> bool {
    cfg.window.is_none()
        && cfg.store_dtype != Some(Dtype::F32)
        && model.config.sliding_window.is_none()
        && reference::tq4::check_head_dim(sealed_head_dim(model)).is_ok()
        && super::super::store::has_global_attention_slot(model)
        && matches!(
            model.arch_id(),
            ArchId::Standard
                | ArchId::Qwen35Hybrid
                | ArchId::MiniCpm5
                | ArchId::Gemma4
                | ArchId::MuseGlimmer
                | ArchId::Inkling2
        )
}

pub(crate) fn is_classic_mla(model: &LlamaModel) -> bool {
    (model.deepseek2.is_some() || model.glm5.is_some()) && model.deepseek41.is_none()
}

pub(crate) fn validate_csa2_kv_overrides(model: &LlamaModel, cfg: &KvCacheConfig) -> Result<()> {
    if model.deepseek41.is_some() {
        if cfg.quant.is_some() || cfg.window.is_some() {
            return Err(crate::Error::Unsupported(
                "deepseek41: CSA2 refuses --kv-window or --kv-quant cache overrides".into(),
            ));
        }
        if cfg.dyadic_sparse.is_some() {
            return Err(crate::Error::Unsupported("deepseek41: CSA2 refuses --kv-sparse-top-k".into()));
        }
    }
    Ok(())
}

pub(crate) fn validate_mla_sparse(model: &LlamaModel, cfg: &KvCacheConfig) -> Result<()> {
    if cfg.dyadic_sparse.is_some_and(|sparse| sparse.top_k == 0) {
        return Err(invalid("dyadic sparse top_k must be >= 1".into()));
    }
    if cfg.window.is_some() || cfg.quant.is_some() {
        return Err(crate::Error::Unsupported(
            "mla_append: sliding-window and quantized MLA latent caches are not yet supported".into(),
        ));
    }
    if model.exec_mode != crate::ExecMode::Fast || model.device != crate::Device::Gpu {
        return Err(crate::Error::Unsupported("dyadic sparse KV requires ExecMode::Fast".into()));
    }
    let glm = model.glm5.as_ref().map(|glm| &glm.config);
    if glm.is_some_and(|cfg| cfg.loop_cfg.is_some()) {
        return Err(crate::Error::Unsupported("dyadic sparse MLA does not support looped two-bank attention".into()));
    }
    if model.glm5.as_ref().is_some_and(|g| g.has_trained_dsa_indexer()) {
        return Err(crate::Error::Unsupported("dyadic sparse MLA does not support trained DSA indexer attention".into()));
    }
    let mla = model.deepseek2.as_ref().map(|ds| &ds.config).or_else(|| glm.map(|cfg| &cfg.mla));
    if mla.is_none_or(|cfg| cfg.kv_lora_rank != 512 || cfg.qk_rope_head_dim != 64) {
        return Err(crate::Error::Unsupported("dyadic sparse MLA requires a 512+64 latent cache".into()));
    }
    if !glm.is_some_and(|cfg| cfg.mla_nope)
        && matches!(model.config.rope_scaling, reference::rope::Scaling::Dynamic { .. })
    {
        return Err(crate::Error::Unsupported("dyadic sparse KV does not support dynamic NTK RoPE scaling".into()));
    }
    cfg.check_activation(model.activation_dtype())
}
