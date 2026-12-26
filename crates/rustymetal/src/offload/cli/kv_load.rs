//! Load-time quantisation policy and provenance.

use crate::kvcache::tq4::load::{is_classic_mla, supports_sealed, validate_mla_sparse};
use crate::kvcache::{KvCacheConfig, KvQuant, KvUse, kv_quant_name, resolve_kv_config_with_notice};
use crate::nn::LlamaModel;
use crate::preflight::autotune::{ArchTuneCaps, KvQuantCap, ModelByteInventory, solve_auto_kv};
use crate::{Device, Result};
use std::path::Path;

/// Concrete mode probed when checking a loaded model for persisted TQ4 tuning.
pub fn tq4_mode_for_model(model: &LlamaModel, cfg: &KvCacheConfig) -> KvQuant {
    if supports_sealed(model, cfg) { KvQuant::SealedTq4 } else { KvQuant::Tq4 }
}

/// Resolve the load-time policy against the requested concurrency and context.
pub fn resolve_kv_at_load(
    command: &str,
    model: &LlamaModel,
    cfg: KvCacheConfig,
    path: Option<&Path>,
    ctx: usize,
    slots: usize,
    tq4_protect_explicit: bool,
) -> Result<KvCacheConfig> {
    resolve_kv_at_load_for_paged(command, model, cfg, path, ctx, slots, tq4_protect_explicit, false)
}

/// Resolve the load-time policy against the requested concurrency, context, and `--paged-kv` mode.
///
/// When `paged_kv` is `true`, bypasses the automatic `Tq4 -> SealedTq4` upgrade on eligible models
/// so `PagedKvPool` keeps legacy `KvQuant::Tq4` / `KvQuant::TqK8V4` and honors
/// `tq4_protect_boundaries`, while refusing unsupported quant modes and `--kv-sparse-top-k`.
#[allow(clippy::too_many_arguments)]
pub fn resolve_kv_at_load_for_paged(
    command: &str,
    model: &LlamaModel,
    cfg: KvCacheConfig,
    path: Option<&Path>,
    ctx: usize,
    slots: usize,
    tq4_protect_explicit: bool,
    paged_kv: bool,
) -> Result<KvCacheConfig> {
    if paged_kv && cfg.dyadic_sparse.is_some() {
        return Err(crate::Error::InvalidArgument(
            "--paged-kv cannot be combined with --kv-sparse-top-k".into(),
        ));
    }
    if paged_kv
        && let Some(q) = cfg.quant
        && !matches!(q, KvQuant::Tq4 | KvQuant::TqK8V4)
    {
        return Err(crate::Error::InvalidArgument(
            "--paged-kv supports only --kv-quant none, tq4, or tq-k8v4".into(),
        ));
    }
    if paged_kv {
        return Ok(cfg);
    }
    if model.deepseek41.is_some() {
        if cfg.quant.is_some() || cfg.window.is_some() {
            return Err(crate::Error::Unsupported("deepseek41: CSA2 refuses --kv-window or --kv-quant cache overrides".into()));
        }
        if cfg.dyadic_sparse.is_some() {
            return Err(crate::Error::Unsupported("deepseek41: CSA2 refuses --kv-sparse-top-k".into()));
        }
    }
    if cfg.dyadic_sparse.is_some() {
        if is_classic_mla(model) {
            let resolved = resolve_kv_config_with_notice(model, cfg);
            validate_mla_sparse(model, &resolved)?;
            return Ok(resolved);
        }
        if matches!(cfg.quant, None | Some(KvQuant::TqK8V4)) {
            return Err(crate::Error::InvalidArgument(
                "--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2".into(),
            ));
        }
    }
    let sealed = supports_sealed(model, &cfg);
    if cfg.dyadic_sparse.is_some() && !sealed {
        return Err(crate::Error::Unsupported(
            "--kv-sparse-top-k requires a model supporting sealed KV".into(),
        ));
    }
    if cfg.quant != Some(KvQuant::Auto) {
        if cfg.quant == Some(KvQuant::Tq4) && sealed {
            if tq4_protect_explicit {
                return Err(crate::Error::InvalidArgument(
                    "--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4; sealed KV protects its 16 sinks and 80-row live tail in BF16/F16".into()
                ));
            }
            return Ok(KvCacheConfig {
                quant: Some(KvQuant::SealedTq4),
                ..cfg
            });
        }
        return Ok(resolve_kv_config_with_notice(model, cfg));
    }
    let none = KvCacheConfig { quant: None, ..cfg };
    let estimate = |q: Option<KvQuant>| {
        model
            .kv_estimate(
                ctx,
                ctx,
                &KvCacheConfig { quant: q, ..cfg },
                KvUse::MultiTurn,
            )
            .bytes as u64
    };
    let dense = estimate(None);
    let (quant, total) = if !sealed || slots == 0 {
        (None, dense.saturating_mul(slots as u64))
    } else {
        let mut inv = if let Some(path) = path.or(model.source_dir.as_deref()) {
            ModelByteInventory::from_path(path)?
        } else {
            ModelByteInventory {
                arch_caps: ArchTuneCaps {
                    kv_quant_cap: KvQuantCap::SealedTq4 {
                        supports_spec_verify: true,
                    },
                    ..Default::default()
                },
                num_layers: model.cache_layers(),
                f16_kv_bytes_per_token: dense.div_ceil(ctx.max(1) as u64),
                lm_head_read_bytes: model.base_weight_bytes() as u64,
                ..Default::default()
            }
        };
        inv.resident_weight_bytes = inv.resident_weight_bytes.max(model.weight_bytes() as u64);
        let facts = if model.device == Device::Cpu {
            crate::preflight::probe_cpu()
        } else {
            crate::preflight::probe()
        };
        solve_auto_kv(
            &inv,
            &facts,
            ctx,
            slots,
            [
                dense,
                estimate(Some(KvQuant::TqK4V2)),
                estimate(Some(KvQuant::TqK3V2)),
            ],
            crate::alloc::max_cached_bytes() as u64,
        )?
    };
    eprintln!(
        "{command}: --kv-quant auto resolved to {} (ctx={ctx}, slots={slots}, kv_est={:.2} MiB)",
        kv_quant_name(quant),
        total as f64 / (1u64 << 20) as f64
    );
    Ok(KvCacheConfig { quant, ..none })
}
