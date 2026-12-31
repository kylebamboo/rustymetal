//! Load-time quantisation policy and provenance, expressed strictly via [`KvModelTopology`],
//! [`GlobalKvBudget`], and roofline memory inventory (zero model-family string matching).

use crate::kvcache::topology::KvModelTopology;
use crate::kvcache::tq4::load::{
    is_classic_mla, resolve_kv_config_with_notice_to, supports_sealed, validate_csa2_kv_overrides,
    validate_mla_sparse,
};
use crate::kvcache::{KvCacheConfig, KvQuant, KvUse, kv_quant_name, resolve_kv_config_with_notice};
use crate::nn::LlamaModel;
use crate::preflight::autotune::{
    ArchTuneCaps, KvQuantCap, ModelByteInventory, solve_auto_kv, solve_auto_kv_conservative,
};
use crate::{Device, Error, Result};
use std::path::Path;

/// Resolve MLA TQ4/TqK8V4 bypass and emit the unified single-line `W_KV_MLA_BYPASS` downgrade
/// hook notice to `sink` through the shared re-entry-guarded emitter.
pub fn resolve_mla_bypass_with_hook_to<W: std::io::Write>(
    model: &LlamaModel,
    cfg: KvCacheConfig,
    sink: &mut W,
) -> KvCacheConfig {
    resolve_kv_config_with_notice_to(model, cfg, sink)
}

/// Resolve MLA TQ4/TqK8V4 bypass and emit the unified single-line `W_KV_MLA_BYPASS` downgrade
/// hook notice to `stderr` through the shared re-entry-guarded emitter.
pub fn resolve_mla_bypass_with_hook(model: &LlamaModel, cfg: KvCacheConfig) -> KvCacheConfig {
    resolve_kv_config_with_notice(model, cfg)
}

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

/// Resolve the load-time policy and return any `--kv-quant auto` provenance line instead of
/// printing it immediately (used by two-pass `--slots auto` sizing so startup logs once).
pub fn resolve_kv_at_load_with_notice(
    command: &str,
    model: &LlamaModel,
    cfg: KvCacheConfig,
    path: Option<&Path>,
    ctx: usize,
    slots: usize,
    tq4_protect_explicit: bool,
) -> Result<(KvCacheConfig, Option<String>)> {
    resolve_kv_impl(command, model, cfg, path, ctx, slots, tq4_protect_explicit, false)
}

/// Resolve the load-time policy against the requested concurrency, context, and `--paged-kv` mode.
///
/// Fast GPU paging resolves `tq4` to sealed pages. Exact paging retains legacy TQ4.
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
    let (resolved, notice) =
        resolve_kv_impl(command, model, cfg, path, ctx, slots, tq4_protect_explicit, paged_kv)?;
    if let Some(msg) = notice {
        eprintln!("{msg}");
    }
    Ok(resolved)
}

fn check_v2b(topo: &KvModelTopology, quant: Option<KvQuant>) -> Result<()> {
    if matches!(quant, Some(KvQuant::TqK4V2 | KvQuant::TqK3V2)) && !topo.allows_v2b() {
        let reason = if topo.has_shared_k_eq_v_global() {
            "kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported when global layers share K=V planes"
        } else if topo.has_latent_mla() {
            "kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported on compressed MLA latent KV caches"
        } else {
            "kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) requires global layers with independent K/V planes"
        };
        return Err(Error::Unsupported(reason.into()));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resolve_kv_impl(
    command: &str,
    model: &LlamaModel,
    cfg: KvCacheConfig,
    path: Option<&Path>,
    ctx: usize,
    slots: usize,
    tq4_protect_explicit: bool,
    paged_kv: bool,
) -> Result<(KvCacheConfig, Option<String>)> {
    if paged_kv {
        if model.llama4.is_some() {
            crate::kvcache::pool::check_llama4_paged_kv_model(model, &cfg)?;
            let resolved = if cfg.quant == Some(KvQuant::Auto) {
                KvCacheConfig { quant: None, ..cfg }
            } else {
                cfg
            };
            return Ok((resolved, None));
        }
        if let Some(g4) = &model.gemma4
            && g4.config.has_ple_or_kv_sharing()
        {
            return Err(Error::Unsupported(crate::kvcache::pool::ERR_GEMMA4_PLE_OR_KV_SHARING.into()));
        }
        let topo = KvModelTopology::from_model(model);
        check_v2b(&topo, cfg.quant)?;
        let cfg = if model.gemma4.is_some() {
            if cfg.dyadic_sparse.is_some() || cfg.quant.is_some_and(|q| q != KvQuant::Auto) {
                return Err(Error::Unsupported(crate::kvcache::pool::ERR_GEMMA4_DENSE_ONLY.into()));
            }
            if cfg.quant == Some(KvQuant::Auto) {
                KvCacheConfig { quant: None, ..cfg }
            } else {
                cfg
            }
        } else if model.muse.is_some() {
            crate::kvcache::pool::geom::check_and_resolve_muse_paged_kv(model, cfg)?
        } else {
            cfg
        };
        let fast = model.exec_mode == crate::ExecMode::Fast && model.device == Device::Gpu;
        crate::kvcache::tq4::paged_sealed::validate_mode(&cfg, fast)?;
        let quant = if fast && cfg.quant == Some(KvQuant::Tq4) {
            Some(KvQuant::SealedTq4)
        } else {
            cfg.quant
        };
        if quant.is_some_and(KvQuant::is_sealed) && tq4_protect_explicit {
            return Err(Error::InvalidArgument(
                "--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4".into(),
            ));
        }
        return Ok((KvCacheConfig { quant, ..cfg }, None));
    }
    validate_csa2_kv_overrides(model, &cfg)?;
    if cfg.dyadic_sparse.is_some() {
        if is_classic_mla(model) {
            let resolved = resolve_mla_bypass_with_hook(model, cfg);
            validate_mla_sparse(model, &resolved)?;
            return Ok((resolved, None));
        }
        if matches!(cfg.quant, None | Some(KvQuant::TqK8V4)) {
            return Err(Error::InvalidArgument(
                "--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2".into(),
            ));
        }
    }
    let topo = KvModelTopology::from_model(model);
    let sealed = supports_sealed(model, &cfg);
    if let Some(sparse) = cfg.dyadic_sparse {
        let sink_blocks = reference::tq4::SINK_ROWS.div_ceil(reference::tq4::SEAL_ROWS);
        let tail_blocks = reference::tq4::TAIL_ROWS.div_ceil(reference::tq4::SEAL_ROWS);
        if !sealed || !topo.allows_unsupervised_sparse(sparse.top_k, sink_blocks, tail_blocks) {
            return Err(Error::Unsupported(
                "--kv-sparse-top-k requires a model supporting sealed KV".into(),
            ));
        }
    }
    check_v2b(&topo, cfg.quant)?;
    if cfg.quant != Some(KvQuant::Auto) {
        if cfg.quant == Some(KvQuant::Tq4) && sealed {
            if tq4_protect_explicit {
                return Err(Error::InvalidArgument(
                    "--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4; sealed KV protects its 16 sinks and 80-row live tail in BF16/F16".into()
                ));
            }
            return Ok((KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..cfg }, None));
        }
        return Ok((resolve_mla_bypass_with_hook(model, cfg), None));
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
    let (quant, total) = if !sealed
        || slots == 0
        || topo.has_latent_mla()
        || topo.budget.global_kv_layers == 0
    {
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
        inv.resident_weight_bytes = inv.effective_resident_bytes(model.embed.is_host_offloaded(), model.mtp_head().is_none())
            .max(model.weight_bytes() as u64);
        let facts = if model.device == Device::Cpu {
            crate::preflight::probe_cpu()
        } else {
            crate::preflight::probe()
        };
        let max_cached = crate::alloc::max_cached_bytes() as u64;
        if topo.auto_kv_conservative() {
            solve_auto_kv_conservative(
                &inv,
                &facts,
                ctx,
                slots,
                [dense, estimate(Some(KvQuant::SealedTq4))],
                max_cached,
            )?
        } else {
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
                max_cached,
            )?
        }
    };
    let notice = auto_kv_notice(command, quant, ctx, slots, total);
    Ok((KvCacheConfig { quant, ..none }, Some(notice)))
}

pub(crate) fn auto_kv_notice(command: &str, quant: Option<KvQuant>, ctx: usize, slots: usize, total: u64) -> String {
    format!(
        "{command}: --kv-quant auto resolved to {} (ctx={ctx}, slots={slots}, kv_est={:.2} MiB)",
        kv_quant_name(quant),
        total as f64 / (1u64 << 20) as f64
    )
}
