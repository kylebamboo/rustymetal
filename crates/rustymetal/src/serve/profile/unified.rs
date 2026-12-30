//! Unified per-checkpoint profile resolution, bounded Fast GPU calibration adapter,
//! and explicit CLI override application shared across `serve`, `generate`, `bench`, and `tune`.
//!
//! Strictly structural: zero model-family string literals.

use super::{
    ExplicitServeFlags, ServeModelCapabilities, apply_resolved_serve_tune_profile,
    apply_tuned_serve_knobs, supports_flash_attention,
};
use crate::kvcache::topology::{KvModelTopology, KvSpanKind};
use crate::kvcache::{DyadicDeltaMode, DyadicSparseConfig, KvCacheConfig, KvQuant};
use crate::nn::{FeedForward, KvCache, Linear, LlamaModel, Projections};
use crate::offload::cli::{kv_sparse_delta_name, parse_kv_sparse_delta, tq4_mode_for_model};
use crate::preflight::autotune::calibrate::{
    CalibrationModel, KvProbeArm, REQUIRED_CONTEXT, SPARSE_TOP_K, ScheduleKind, ScheduleShape,
    calibrate_checkpoint, probe_schedules,
};
use crate::preflight::autotune::{
    AppliedServeTuneEntry, CheckpointProfileIdentity, ProfileSummary, TunedServeKnobs,
    UnifiedProfile, UnifiedProfileKnobs, UnifiedProfileMode, UnifiedProfileStore,
    apply_unified_profile_overrides, compute_checkpoint_fingerprint,
};
use crate::serve::ServeConfig;
use crate::serve::config::ExplicitServeOverrides;
use crate::tokenizer::Tokenizer;
use crate::{Array, AttnImpl, Device, Error, ExecMode, MatmulImpl, Result, T1Thresholds};
use reference::tq4::{SEAL_ROWS, SINK_ROWS, TAIL_ROWS};
use std::path::{Path, PathBuf};

const CALIBRATION_PROMPT: &str = "\
The quick brown fox jumps over the lazy dog while numerical kernels evaluate deterministic \
matrix products across bounded cache windows and verify stable attention weights across \
sequential decode steps with reproducible arithmetic precision.";

/// Live loaded-model adapter for the bounded Fast GPU checkpoint calibration protocol.
pub struct LiveCalibrationModel<'a> {
    model: &'a LlamaModel,
}

impl<'a> LiveCalibrationModel<'a> {
    pub fn new(model: &'a LlamaModel) -> Self {
        Self { model }
    }
}

impl CalibrationModel for LiveCalibrationModel<'_> {
    type Cache = KvCache;

    fn is_fast_gpu(&self) -> bool {
        self.model.device == Device::Gpu && self.model.exec_mode == ExecMode::Fast
    }

    fn schedules(&self) -> Result<(T1Thresholds, Option<usize>)> {
        let mut shapes = Vec::new();
        for layer in &self.model.layers {
            if let Some(a) = layer.attn() {
                shapes.extend(projections(&a.qkv).chain([&a.o]).filter_map(linear_shape));
            }
            match &layer.mlp {
                FeedForward::Dense(mlp) => {
                    shapes.extend(
                        projections(&mlp.gate_up)
                            .chain([&mlp.down])
                            .filter_map(linear_shape),
                    );
                    if let Projections::Fused {
                        layer: Linear::Gguf { w, .. },
                        sizes,
                    } = &mlp.gate_up
                        && sizes.len() == 2
                        && sizes[0] == sizes[1]
                    {
                        shapes.push(ScheduleShape {
                            kind: ScheduleKind::FusedAct,
                            format: format!("{:?}", w.format()),
                            n: sizes[0],
                            k: w.cols(),
                            run: Box::new(|x, _| x.try_fast_gguf_act(w, false)),
                        });
                    }
                }
                FeedForward::Moe(moe) => {
                    for expert in [&moe.gate, &moe.up, &moe.down] {
                        let planes = expert.arrays();
                        if planes.is_empty() {
                            continue;
                        }
                        let layout: Vec<_> =
                            planes.iter().map(|p| (p.dtype(), p.shape())).collect();
                        let (n, k) = expert.dims();
                        shapes.push(ScheduleShape {
                            kind: ScheduleKind::Expert {
                                count: expert.num_experts(),
                            },
                            format: format!("{:?}:{layout:?}", std::mem::discriminant(expert)),
                            n,
                            k,
                            run: Box::new(|x, ids| expert.forward_with(x, ids, MatmulImpl::Fast)),
                        });
                    }
                }
            }
        }
        shapes.extend(self.model.lm_head.iter().filter_map(linear_shape));
        probe_schedules(&shapes, self.model.activation_dtype())
    }

    fn supports(&self, arm: KvProbeArm) -> bool {
        let topology = KvModelTopology::from_model(self.model);
        match arm {
            KvProbeArm::Unquantised => true,
            KvProbeArm::Sealed => {
                topology.budget.global_kv_layers > 0
                    && !topology.has_latent_mla()
                    && self
                        .model
                        .max_position_embeddings
                        .is_none_or(|limit| limit >= REQUIRED_CONTEXT)
                    && tq4_mode_for_model(self.model, &probe_config(arm)) == KvQuant::SealedTq4
            }
            KvProbeArm::PhaseSmooth => sparse_probe_eligible(&topology),
        }
    }

    fn new_cache(&self, arm: KvProbeArm) -> Result<KvCache> {
        self.model.new_cache_with(probe_config(arm))
    }

    fn forward(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Array> {
        self.model.forward(tokens, cache, true)
    }
}

fn probe_config(arm: KvProbeArm) -> KvCacheConfig {
    let quant = match arm {
        KvProbeArm::Unquantised => None,
        KvProbeArm::Sealed | KvProbeArm::PhaseSmooth => Some(KvQuant::SealedTq4),
    };
    let dyadic_sparse = matches!(arm, KvProbeArm::PhaseSmooth).then(|| {
        DyadicSparseConfig::new(SPARSE_TOP_K).with_delta_mode(DyadicDeltaMode::PhaseSmooth)
    });
    KvCacheConfig {
        quant,
        dyadic_sparse,
        prefill_chunk: Some(SEAL_ROWS),
        ..Default::default()
    }
}

/// Structural check for whether all full-global layers support four-bit V and unsupervised
/// sparse routing without a trained indexer or shared `K = V` planes.
pub fn sparse_probe_eligible(topology: &KvModelTopology) -> bool {
    let sinks = SINK_ROWS.div_ceil(SEAL_ROWS);
    let tail = TAIL_ROWS.div_ceil(SEAL_ROWS);
    topology.budget.global_kv_layers > 0
        && topology.allows_unsupervised_sparse(SPARSE_TOP_K, sinks, tail)
        && topology
            .layers
            .iter()
            .filter(|layer| layer.span == KvSpanKind::FullGlobal)
            .all(|layer| {
                layer.allows_v2b() && !layer.bypasses_sparse_routing(SPARSE_TOP_K, sinks, tail)
            })
}

fn projections(p: &Projections) -> impl Iterator<Item = &Linear> {
    let (fused, grouped, separate) = match p {
        Projections::Fused { layer, .. } => (Some(layer), &[][..], &[][..]),
        Projections::Grouped { groups, .. } => (None, groups.as_slice(), &[][..]),
        Projections::Separate(parts) => (None, &[][..], parts.as_slice()),
    };
    fused
        .into_iter()
        .chain(grouped.iter().map(|(p, _)| p))
        .chain(separate)
}

fn linear_shape(linear: &Linear) -> Option<ScheduleShape<'_>> {
    let (kind, format) = match linear {
        Linear::Dense { w, .. } => (ScheduleKind::Dense, format!("{:?}", w.dtype())),
        Linear::Gguf { w, .. } => (ScheduleKind::Gguf, format!("{:?}", w.format())),
        Linear::Quantized { .. } => return None,
    };
    Some(ScheduleShape {
        kind,
        format,
        n: linear.out_features(),
        k: linear.in_features(),
        run: Box::new(|x, _| linear.forward_with(x, MatmulImpl::Fast)),
    })
}

/// Deterministic prompt tokens used to seed the bounded 16-step KV calibration probe.
pub fn calibration_seed_tokens(tok: Option<&Tokenizer>, vocab_size: usize) -> Vec<u32> {
    if let Some(tok) = tok {
        let encoded = tok.encode(CALIBRATION_PROMPT, true).unwrap_or_default();
        if encoded.len() >= 32 {
            return encoded;
        }
    }
    let v_mod = vocab_size.max(2) as u32;
    (0..128)
        .map(|i| (1 + ((i as u32).wrapping_mul(7919) % (v_mod - 1).max(1))) % v_mod)
        .collect()
}

/// Calibration trigger policy for runtime callers (`serve`, `generate`, `bench`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationTrigger {
    /// Read cache only; never block on a calibration probe on cache miss.
    CacheOnly,
    /// Calibrate on miss (best-effort on cache write failure; used by `--kv-quant auto`).
    BestEffortOnMiss,
    /// Calibrate on miss or forced `--recalibrate` (fail-closed on I/O or target error).
    Strict,
}

/// Resolve a unified checkpoint profile from `dir` (or `$XDG_CACHE_HOME/rustymetal/profiles`)
/// with strict zero-disk-I/O bypass whenever `!mode.enabled()`.
pub fn resolve_unified_profile_in(
    dir_override: Option<&Path>,
    model_path: &Path,
    model: &LlamaModel,
    tok: Option<&Tokenizer>,
    mode: UnifiedProfileMode,
    trigger: CalibrationTrigger,
) -> Result<Option<(UnifiedProfile, ProfileSummary)>> {
    if !mode.enabled() {
        return Ok(None);
    }
    let open = || -> Result<UnifiedProfileStore> {
        let dir = match dir_override {
            Some(d) => d.to_path_buf(),
            None => UnifiedProfileStore::default_dir().ok_or_else(|| {
                Error::Io("profile: cannot determine profiles path (set XDG_CACHE_HOME or HOME)".into())
            })?,
        };
        let facts = crate::preflight::probe();
        let identity = CheckpointProfileIdentity::current(&facts);
        let fingerprint = compute_checkpoint_fingerprint(model_path, &identity)?;
        Ok(UnifiedProfileStore::new(dir, fingerprint, identity))
    };

    if trigger == CalibrationTrigger::CacheOnly && !mode.recalibrate {
        let store = match open() {
            Ok(store) => store,
            Err(_) => return Ok(None),
        };
        let path = store.path();
        return match store.load_with_topology(mode, || ()) {
            Ok(Some((profile, ()))) => Ok(Some((profile, ProfileSummary::Hit(path)))),
            Ok(None) => Ok(None),
            Err(error) => {
                eprintln!("profile: ignoring {} ({error})", path.display());
                Ok(None)
            }
        };
    }

    let seed = || calibration_seed_tokens(tok, model.config.vocab_size);
    let result = UnifiedProfileStore::resolve(mode, open, || {
        let live = LiveCalibrationModel::new(model);
        let tokens = seed();
        calibrate_checkpoint(mode, &live, &tokens)?.ok_or_else(|| {
            Error::Unsupported("profile: checkpoint calibration requires Fast GPU execution".into())
        })
    });
    match (result, trigger) {
        (Ok(resolved), _) => Ok(resolved),
        (Err(error), CalibrationTrigger::BestEffortOnMiss) if !mode.recalibrate => {
            eprintln!("profile: ignoring calibration ({error})");
            Ok(None)
        }
        (Err(error), _) => Err(error),
    }
}

/// Resolve the unified cache's speculative depth from an already validated GGUF directory.
#[doc(hidden)]
pub fn apply_preopen_gguf_profile(
    header: Option<&crate::gguf::GgufHeaderPlan>,
    mode: UnifiedProfileMode,
    legacy: &mut AppliedServeTuneEntry,
) {
    let Some(header) = header.filter(|h| mode.enabled() && !mode.recalibrate && h.has_bundled_mtp()) else { return };
    if let Some(k) = read_preopen_profile(header.path(), Some(header), mode, &crate::preflight::probe())
        .and_then(|profile| profile.serve_knobs.spec_k)
    {
        legacy.serve_knobs.get_or_insert_with(TunedServeKnobs::default).spec_k = Some(k);
    }
}

pub(crate) fn read_preopen_profile(
    path: &Path, header: Option<&crate::gguf::GgufHeaderPlan>,
    mode: UnifiedProfileMode, facts: &crate::preflight::Facts,
) -> Option<UnifiedProfile> {
    if !mode.enabled() || mode.recalibrate {
        return None;
    }
    let dir = UnifiedProfileStore::default_dir().filter(|dir| dir.is_dir())?;
    let identity = CheckpointProfileIdentity::current(facts);
    let fingerprint = match header {
        Some(header) => crate::preflight::autotune::fingerprint_from_gguf_plan(header, &identity),
        None => compute_checkpoint_fingerprint(path, &identity),
    }.ok()?;
    let store = UnifiedProfileStore::new(dir, fingerprint, identity);
    store.load_with_topology(mode, || ()).ok().flatten().map(|(profile, ())| profile)
}

/// Apply a resolved [`UnifiedProfile`] onto single-model or router `serve` configuration using
/// [`apply_unified_profile_overrides`] so explicit CLI / `models-config` flags always win.
pub fn apply_unified_profile_to_serve(
    profile: &UnifiedProfile,
    model_path: &Path,
    model: &mut LlamaModel,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
) {
    use ExplicitServeOverrides as Explicit;
    cfg.t1_thresholds = profile.t1_thresholds;
    if cfg.embeddings_only || cfg.paged_kv {
        return;
    }
    let mask = cfg.explicit_tune_overrides;
    let caps = ServeModelCapabilities::for_model(model, model_path, cfg);

    // Apply non-UnifiedProfileKnobs fields (`spec_k`, `prefill_chunk`, `profile`, `pruned_draft_head`)
    // via the existing gated helper, masking out `kv_quant`/`slots`/`attn` which flow through
    // `apply_unified_profile_overrides` below.
    let aux_knobs = TunedServeKnobs {
        attn: None,
        kv_quant: None,
        slots: None,
        ..profile.serve_knobs.clone()
    };
    let _ = apply_tuned_serve_knobs(cfg, &aux_knobs, explicit, caps);

    let kv_quant_explicit = explicit.kv_quant
        || explicit.kv_dtype
        || explicit.low_mem
        || mask.contains(Explicit::KV_QUANT_EXPLICIT)
        || (mask.contains(Explicit::KV_QUANT) && !mask.contains(Explicit::KV_SPARSE_TOP_K));
    let explicit_kv_quant = if kv_quant_explicit {
        if cfg.kv_config.quant == Some(KvQuant::Auto)
            && !explicit.low_mem
            && profile.rejects_sealed_kv()
        {
            // Empirical KL probe rejected sealed TQ4 for this checkpoint: keep `--kv-quant auto` dense.
            Some(None)
        } else if cfg.kv_config.quant == Some(KvQuant::Tq4)
            && tq4_mode_for_model(model, &cfg.kv_config) == KvQuant::SealedTq4
        {
            Some(Some(KvQuant::SealedTq4))
        } else {
            Some(cfg.kv_config.quant)
        }
    } else {
        None
    };

    let explicit_knobs = UnifiedProfileKnobs {
        kv_quant: explicit_kv_quant,
        kv_sparse_top_k: if mask.contains(Explicit::KV_SPARSE_TOP_K) || explicit.low_mem {
            Some(cfg.kv_config.dyadic_sparse.map(|s| s.top_k))
        } else {
            None
        },
        kv_sparse_delta: if mask.contains(Explicit::KV_SPARSE_DELTA) {
            cfg.kv_config.dyadic_sparse.map(|s| kv_sparse_delta_name(s.delta_mode()))
        } else {
            None
        },
        attn: if mask.contains(Explicit::ATTN) || explicit.low_mem {
            Some(model.attn_impl)
        } else {
            None
        },
        slots: if explicit.slots || mask.contains(Explicit::SLOTS) || explicit.slots_auto || explicit.low_mem {
            Some(cfg.slots)
        } else {
            None
        },
    };
    let merged = apply_unified_profile_overrides(profile, explicit_knobs);

    let mtp_or_draft_active = explicit.draft_model || (caps.has_mtp && cfg.mtp_draft_k != Some(0));
    if !explicit.low_mem
        && !explicit.kv_dtype
        && let Some(q) = merged.kv_quant
    {
        match q {
            None if !kv_quant_explicit
                || (cfg.kv_config.quant == Some(KvQuant::Auto) && explicit_kv_quant == Some(None)) =>
            {
                cfg.kv_config.quant = None;
            }
            Some(KvQuant::SealedTq4)
                if !kv_quant_explicit
                    && caps.supports_tq4_kv
                    && !cfg.persist.context_shift
                    && cfg.kv_config.window.is_none()
                    && !mtp_or_draft_active =>
            {
                cfg.kv_config.quant = Some(tq4_mode_for_model(model, &cfg.kv_config));
            }
            _ => {}
        }
    }

    apply_merged_sparse(
        model,
        &mut cfg.kv_config,
        merged,
        mask.contains(Explicit::KV_SPARSE_TOP_K),
        mask.contains(Explicit::KV_SPARSE_DELTA),
        explicit.low_mem || cfg.persist.context_shift || mask.contains(Explicit::TQ4_BOUNDARIES) || mtp_or_draft_active,
    );

    if !explicit.slots
        && !mask.contains(Explicit::SLOTS)
        && !explicit.slots_auto
        && !explicit.low_mem
        && let Some(slots) = merged.slots
        && (!caps.requires_single_slot || slots == 1)
    {
        cfg.slots = slots;
    }

    if !mask.contains(Explicit::ATTN)
        && !explicit.low_mem
        && let Some(attn) = merged.attn
        && (attn == AttnImpl::Exact
            || supports_flash_attention(model, &crate::kvcache::resolve_kv_config(model, cfg.kv_config).0))
    {
        model.attn_impl = attn;
    }
}

/// Apply resolved sparse top-k and delta mode from `merged` onto `kv_config` without violating
/// explicit CLI overrides or structural topology guards.
pub fn apply_merged_sparse(
    model: &LlamaModel,
    kv_config: &mut KvCacheConfig,
    merged: UnifiedProfileKnobs,
    top_k_explicit: bool,
    delta_explicit: bool,
    block_auto_sparse: bool,
) {
    if !top_k_explicit
        && !block_auto_sparse
        && let Some(Some(top_k)) = merged.kv_sparse_top_k
        && kv_config.quant.is_some_and(|q| q.is_sealed() || q == KvQuant::Tq4)
        && kv_config.window.is_none()
        && sparse_probe_eligible(&KvModelTopology::from_model(model))
    {
        kv_config.dyadic_sparse = Some(DyadicSparseConfig::new(top_k));
    }
    if !delta_explicit
        && let Some(sparse) = kv_config.dyadic_sparse
        && let Some(delta_str) = merged.kv_sparse_delta
        && let Ok(mode) = parse_kv_sparse_delta(delta_str)
    {
        kv_config.dyadic_sparse = Some(sparse.with_delta_mode(mode));
    }
}

/// Apply unified profile (hit or requested calibration) for single-model `serve`, falling back
/// to legacy `tune_profile.json` only when no unified profile applies.
pub fn apply_serve_profile(
    legacy_profile_path: Option<&Path>,
    model_path: &Path,
    model: &mut LlamaModel,
    tok: Option<&Tokenizer>,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
) -> Result<Option<String>> {
    apply_serve_profile_in(None, legacy_profile_path, model_path, model, tok, cfg, explicit)
}

#[doc(hidden)]
pub fn apply_serve_profile_in(
    profiles_dir: Option<&Path>,
    legacy_profile_path: Option<&Path>,
    model_path: &Path,
    model: &mut LlamaModel,
    tok: Option<&Tokenizer>,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
) -> Result<Option<String>> {
    let mode = UnifiedProfileMode {
        exec_mode: model.exec_mode,
        device: model.device,
        no_tune_profile: cfg.no_tune_profile,
        recalibrate: cfg.recalibrate,
    };
    let trigger = if cfg.fuse_adapter.is_some() {
        CalibrationTrigger::CacheOnly
    } else if cfg.recalibrate || cfg.autotune {
        CalibrationTrigger::Strict
    } else if cfg.kv_config.quant == Some(KvQuant::Auto) && !cfg.embeddings_only && !cfg.paged_kv {
        CalibrationTrigger::BestEffortOnMiss
    } else {
        CalibrationTrigger::CacheOnly
    };
    if let Some((profile, summary)) =
        resolve_unified_profile_in(profiles_dir, model_path, model, tok, mode, trigger)?
    {
        apply_unified_profile_to_serve(&profile, model_path, model, cfg, explicit);
        return Ok(Some(summary.format(&profile)));
    }
    Ok(super::apply_serve_tune_profile_with_attn(
        legacy_profile_path,
        model_path,
        model,
        cfg,
        explicit,
    ))
}

/// Apply unified profile (hit or requested calibration) for router `serve`, falling back to the
/// pre-resolved legacy `tune_profile.json` entry when no unified profile applies.
pub fn apply_serve_unified_or_legacy(
    legacy: AppliedServeTuneEntry,
    model_path: &Path,
    model: &mut LlamaModel,
    tok: Option<&Tokenizer>,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
) -> Result<Option<String>> {
    apply_serve_unified_or_legacy_in(None, legacy, model_path, model, tok, cfg, explicit)
}

#[doc(hidden)]
pub fn apply_serve_unified_or_legacy_in(
    profiles_dir: Option<&Path>,
    legacy: AppliedServeTuneEntry,
    model_path: &Path,
    model: &mut LlamaModel,
    tok: Option<&Tokenizer>,
    cfg: &mut ServeConfig,
    explicit: ExplicitServeFlags,
) -> Result<Option<String>> {
    let mode = UnifiedProfileMode {
        exec_mode: model.exec_mode,
        device: model.device,
        no_tune_profile: cfg.no_tune_profile,
        recalibrate: cfg.recalibrate,
    };
    let trigger = if cfg.fuse_adapter.is_some() {
        CalibrationTrigger::CacheOnly
    } else if cfg.recalibrate || cfg.autotune {
        CalibrationTrigger::Strict
    } else if cfg.kv_config.quant == Some(KvQuant::Auto) && !cfg.embeddings_only && !cfg.paged_kv {
        CalibrationTrigger::BestEffortOnMiss
    } else {
        CalibrationTrigger::CacheOnly
    };
    if let Some((profile, summary)) =
        resolve_unified_profile_in(profiles_dir, model_path, model, tok, mode, trigger)?
    {
        apply_unified_profile_to_serve(&profile, model_path, model, cfg, explicit);
        return Ok(Some(summary.format(&profile)));
    }
    Ok(apply_resolved_serve_tune_profile(
        legacy, model_path, model, cfg, explicit,
    ))
}

/// Apply a resolved [`UnifiedProfile`] onto `generate` or `bench` KV + attention knobs using
/// [`apply_unified_profile_overrides`] so explicit CLI flags always win.
#[allow(clippy::too_many_arguments)]
pub fn apply_unified_profile_to_kv_and_attn(
    profile: &UnifiedProfile,
    model: &LlamaModel,
    kv: &mut KvCacheConfig,
    attn: &mut Option<AttnImpl>,
    kv_quant_explicit: bool,
    kv_sparse_top_k_explicit: bool,
    kv_sparse_delta_explicit: bool,
    attn_explicit: bool,
    low_mem: bool,
    block_tq4: bool,
    block_auto_sparse: bool,
) {
    let explicit_kv_quant = if kv_quant_explicit || low_mem {
        if kv.quant == Some(KvQuant::Auto)
            && !low_mem
            && profile.rejects_sealed_kv()
        {
            Some(None)
        } else if kv.quant == Some(KvQuant::Tq4)
            && tq4_mode_for_model(model, kv) == KvQuant::SealedTq4
        {
            Some(Some(KvQuant::SealedTq4))
        } else {
            Some(kv.quant)
        }
    } else {
        None
    };

    let explicit_knobs = UnifiedProfileKnobs {
        kv_quant: explicit_kv_quant,
        kv_sparse_top_k: if kv_sparse_top_k_explicit || low_mem || block_auto_sparse {
            Some(kv.dyadic_sparse.map(|s| s.top_k))
        } else {
            None
        },
        kv_sparse_delta: if kv_sparse_delta_explicit {
            kv.dyadic_sparse.map(|s| kv_sparse_delta_name(s.delta_mode()))
        } else {
            None
        },
        attn: if attn_explicit || low_mem { *attn } else { None },
        slots: None,
    };
    let merged = apply_unified_profile_overrides(profile, explicit_knobs);

    if !low_mem && let Some(q) = merged.kv_quant {
        match q {
            None if !kv_quant_explicit
                || (kv.quant == Some(KvQuant::Auto) && explicit_kv_quant == Some(None)) =>
            {
                kv.quant = None;
            }
            Some(KvQuant::SealedTq4) if !kv_quant_explicit && !block_tq4 => {
                let resolved_q = tq4_mode_for_model(model, kv);
                if kv.window.is_none()
                    && !model.arch_caps().kv.bypass_tq4_to_latent
                    && model
                        .new_cache_with(KvCacheConfig { quant: Some(resolved_q), ..*kv })
                        .is_ok()
                {
                    kv.quant = Some(resolved_q);
                }
            }
            _ => {}
        }
    }

    apply_merged_sparse(
        model,
        kv,
        merged,
        kv_sparse_top_k_explicit,
        kv_sparse_delta_explicit,
        low_mem || block_tq4 || block_auto_sparse,
    );

    if !attn_explicit
        && !low_mem
        && let Some(tuned) = merged.attn
        && (tuned == AttnImpl::Exact
            || supports_flash_attention(model, &crate::kvcache::resolve_kv_config(model, *kv).0))
    {
        *attn = Some(tuned);
    }
}

/// Optional profile directory resolution helper for tests and callers.
pub fn default_profiles_dir() -> Option<PathBuf> {
    UnifiedProfileStore::default_dir()
}

#[cfg(test)]
#[path = "unified_tests.rs"]
mod tests;
