//! Pre-load memory estimation (no weight mapping/allocation) and model bundle loading for the
//! multi-model router.

mod admission;
mod kv_est;
#[cfg(test)]
use admission::{estimate_model_bytes, estimate_model_bytes_for_budget};
pub(crate) use admission::{
    RouterAdmissionPlan, RouterGgufLoad, RouterPagedLoadReserve, emit_router_load_refusal,
    estimate_model_bytes_for_router_budget, prepare_model_admission,
    prepare_model_admission_with_header,
};

use super::engine::SharedScheduler;
use super::lora_set::load_bank_entries;
use super::router::{LoadedBundle, ModelEntryConfig};
use super::spec::check_draft_arch;
use super::watcher::DisconnectWatcher;
use crate::kvcache::{KvCacheConfig, KvUse};
use crate::nn::{Config, LlamaModel};
use crate::preflight::autotune::AppliedServeTuneEntry;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::path::Path;
use std::sync::Arc;

fn estimate_path_weight_bytes(path: &Path) -> Result<u64> {
    if path.is_file() {
        return crate::preflight::estimate_weight_bytes_with(path, crate::filemap::map_weight_files());
    }
    if path.is_dir() {
        let rd = std::fs::read_dir(path)
            .map_err(|e| Error::Io(format!("read_dir {}: {e}", path.display())))?;
        let any_st = rd
            .flatten()
            .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("safetensors"));
        if !any_st {
            return Err(Error::Format(format!(
                "no .safetensors weight files found in {}",
                path.display()
            )));
        }
        return crate::preflight::estimate_weight_bytes_with(path, crate::filemap::map_weight_files());
    }
    Err(Error::Io(format!("model path does not exist: {}", path.display())))
}

/// Sum of byte sizes of all `cfg.mmproj` files (all shards; 0 when empty); a missing file is an error.
pub(crate) fn mmproj_file_bytes(cfg: &ModelEntryConfig) -> Result<u64> {
    let mut total = 0u64;
    for p in &cfg.mmproj {
        total = total.saturating_add(estimate_path_weight_bytes(p)?);
    }
    Ok(total)
}

/// Count active modalities across `mmproj` files (defaults to `1` per file if header unreadable).
fn mmproj_modality_count(mmproj: &[std::path::PathBuf]) -> usize {
    mmproj
        .iter()
        .map(|p| {
            crate::mmproj::inspect_header(p)
                .map(|info| usize::from(info.has_vision) + usize::from(info.has_audio))
                .unwrap_or(1)
        })
        .sum::<usize>()
        .max(usize::from(!mmproj.is_empty()))
}

/// Bytes attached `--mmproj` projectors add: all shards of every file plus `DEFAULT_MEDIA_BUDGET`
/// (`256 MiB`) per modality; `0` for a model without media input.
fn mmproj_bytes_budget(has_media: bool, mmproj: &[std::path::PathBuf]) -> Result<u64> {
    if !has_media {
        return Ok(0);
    }
    let mut file = 0u64;
    for p in mmproj {
        file = file.saturating_add(estimate_path_weight_bytes(p)?);
    }
    let modalities = mmproj_modality_count(mmproj).max(1) as u64;
    Ok(file.saturating_add((crate::vision::DEFAULT_MEDIA_BUDGET as u64).saturating_mul(modalities)))
}

pub(super) use kv_est::contiguous_kv_bytes;
use kv_est::{array_sum, gemma4_gguf_kv_elems, gemma4_safetensors_kv_elems_per_token};

/// Exact per-token K + V byte estimate for a uniform GQA layer stack (accounting for `34 B / 64 dims`
/// TQ4 planes, asymmetric `TqK8V4`, and boundary-layer Q8 protection).
fn uniform_gqa_kv_bytes_per_token(layers: usize, kv_heads: usize, head_dim: usize, kv_cfg: &KvCacheConfig) -> u64 {
    let dt = crate::Dtype::BF16;
    let mut total = 0u64;
    for l in 0..layers {
        let lcfg = KvCacheConfig { quant: kv_cfg.layer_quant(l, layers), ..*kv_cfg };
        let (kb, vb) = lcfg.kv_row_bytes(head_dim, dt);
        total = total.saturating_add((kv_heads as u64).saturating_mul((kb + vb) as u64));
    }
    total
}

/// Convert total K + V elements/token (`elems`) into bytes/token for `kv_cfg`, respecting MLA
/// auto-bypass of TQ4/TqK8V4 (keeping `store_dt`) and `34 B / 64 dims` (`4.25 bpw`) TQ4 storage.
pub(crate) fn kv_bytes_per_token_for_elems(elems: u64, is_mla: bool, kv_cfg: &KvCacheConfig) -> u64 {
    if is_mla {
        let elem_bytes: u64 = if kv_cfg.store_dtype == Some(crate::Dtype::F32) { 4 } else { 2 };
        return elems.saturating_mul(elem_bytes);
    }
    match (kv_cfg.quant, kv_cfg.store_dtype) {
        (Some(q), _) if q.is_sealed() => match q.sealed_widths() {
            Some((k, v)) => elems.saturating_mul(k as u64 + v as u64 + 1) / 16,
            None => elems,
        },
        (Some(crate::kvcache::KvQuant::Tq4), _) => elems.saturating_mul(34) / 64,
        (Some(crate::kvcache::KvQuant::TqK8V4), _) => elems.saturating_mul(51) / 64,
        (Some(crate::kvcache::KvQuant::Affine { bits: 4, .. }), _) => elems.saturating_mul(36) / 64,
        (Some(_), _) => elems,
        (None, Some(crate::Dtype::F32)) => elems.saturating_mul(4),
        (None, _) => elems.saturating_mul(2),
    }
}

fn estimate_path_kv_bytes(path: &Path, ctx_size: usize, slots: usize, kv_cfg: &KvCacheConfig) -> u64 {
    estimate_path_kv_bytes_with_header(path, ctx_size, slots, kv_cfg, None)
}

fn estimate_path_kv_bytes_with_header(
    path: &Path, ctx_size: usize, slots: usize, kv_cfg: &KvCacheConfig,
    header: Option<&crate::gguf::Header>,
) -> u64 {
    let eff_ctx = kv_cfg
        .window
        .map_or(ctx_size, |w| w.saturating_add(kv_cfg.sinks).min(ctx_size)) as u64;
    // Safetensors directory: read `config.json` for exact layer / KV-head geometry.
    if path.is_dir()
        && let Ok(bytes) = std::fs::read(path.join("config.json"))
        && let Ok(j) = crate::json::parse_bytes(&bytes)
    {
        if let Some(elems) = gemma4_safetensors_kv_elems_per_token(&j) {
            let per_tok = kv_bytes_per_token_for_elems(elems, false, kv_cfg);
            return per_tok.saturating_mul(eff_ctx).saturating_mul(slots as u64);
        }
        let is_mla = j.get("kv_lora_rank").and_then(crate::json::Json::as_u64).is_some();
        if let Ok(c) = Config::from_json(&j) {
            let per_tok = if is_mla {
                let rank = j.get("kv_lora_rank").and_then(crate::json::Json::as_u64).unwrap_or(512);
                let rope = j.get("qk_rope_head_dim").and_then(crate::json::Json::as_u64).unwrap_or(64);
                kv_bytes_per_token_for_elems((c.num_layers as u64).saturating_mul(rank + rope), true, kv_cfg)
            } else {
                uniform_gqa_kv_bytes_per_token(c.num_layers, c.num_kv_heads, c.head_dim, kv_cfg)
            };
            return per_tok.saturating_mul(eff_ctx).saturating_mul(slots as u64);
        }
    }
    // GGUF: the KV geometry from the header (the file is mapped, never read into memory). The
    // fixed fallback only applies when the header lacks it.
    let per_tok = match header.map_or_else(|| gguf_kv_geometry(path), gguf_kv_geometry_from_header) {
        Some(GgufKvGeom { is_mla: false, uniform_gqa: Some((layers, kv_heads, head_dim)), .. }) => {
            uniform_gqa_kv_bytes_per_token(layers, kv_heads, head_dim, kv_cfg)
        }
        Some(g) => kv_bytes_per_token_for_elems(g.elems, g.is_mla, kv_cfg),
        None => kv_bytes_per_token_for_elems(16 * 1024, false, kv_cfg),
    };
    per_tok.saturating_mul(eff_ctx).saturating_mul(slots as u64)
}

struct GgufKvGeom {
    elems: u64,
    is_mla: bool,
    uniform_gqa: Option<(usize, usize, usize)>,
}

/// K plus V elements one token adds to the cache, summed over layers, from a GGUF header:
/// MLA models (`attention.kv_lora_rank`) cache `kv_lora_rank + rope dims` per layer; others
/// `kv_heads * (key_length + value_length)` per layer, with per-layer `head_count_kv` arrays
/// summed. `None` when the header lacks the geometry.
#[cfg_attr(not(test), allow(dead_code))]
fn gguf_kv_elems_per_token(path: &Path) -> Option<u64> {
    gguf_kv_geometry(path).map(|g| g.elems)
}

/// KV geometry from a GGUF header via plain reads (zero `mmap`, zero Metal init).
fn gguf_kv_geometry(path: &Path) -> Option<GgufKvGeom> {
    let h = crate::gguf::parse_header_from_file(path).ok()?;
    gguf_kv_geometry_from_header(&h)
}

fn gguf_kv_geometry_from_header(h: &crate::gguf::Header) -> Option<GgufKvGeom> {
    let hdr_get = |k: &str| h.metadata.iter().find(|(mk, _)| mk == k).map(|(_, v)| v);
    let arch = hdr_get("general.architecture")?.as_str()?.to_string();
    let get = |k: &str| hdr_get(&format!("{arch}.{k}"));
    let int = |k: &str| get(k).and_then(crate::gguf::Value::as_u64);
    // Nanbeige runs its `block_count` blocks `num_loops` times, each pass with its own KV slots
    let loops = if arch == "nanbeige" { int("num_loops").unwrap_or(1).max(1) } else { 1 };
    let layers = int("block_count")?.saturating_sub(int("nextn_predict_layers").unwrap_or(0)).saturating_mul(loops);
    if let Some(rank) = int("attention.kv_lora_rank") {
        let rope = int("rope.dimension_count").unwrap_or(64);
        // a per-layer `head_count_kv` array marks the layers that cache (Kimi-Linear: 0 is a KDA layer, whose state does not grow)
        let cached = match get("attention.head_count_kv").and_then(crate::gguf::Value::as_array).and_then(|a| a.to_u64s()) {
            Some(per_layer) => per_layer.iter().filter(|&&n| n > 0).count() as u64,
            None => layers,
        };
        return Some(GgufKvGeom {
            elems: cached.saturating_mul(rank.saturating_add(rope)),
            is_mla: true,
            uniform_gqa: None,
        });
    }
    let heads = int("attention.head_count")?;
    let key_len = int("attention.key_length").or_else(|| int("embedding_length").map(|d| d / heads.max(1)))?;
    let value_len = int("attention.value_length").unwrap_or(key_len);
    if arch == "gemma4" {
        let elems = gemma4_gguf_kv_elems(h, layers, heads, key_len, value_len)?;
        return Some(GgufKvGeom { elems, is_mla: false, uniform_gqa: None });
    }
    let (kv_heads_total, uniform_hkv) = match get("attention.head_count_kv") {
        None => (heads.saturating_mul(layers), Some(heads)),
        Some(v) => match (v.as_u64(), v.as_array()) {
            (Some(n), _) => (n.saturating_mul(layers), Some(n)),
            (None, Some(a)) => (array_sum(a)?, None),
            (None, None) => return None,
        },
    };
    let uniform = if key_len == value_len {
        uniform_hkv.and_then(|hkv| {
            Some((usize::try_from(layers).ok()?, usize::try_from(hkv).ok()?, usize::try_from(key_len).ok()?))
        })
    } else {
        None
    };
    Some(GgufKvGeom {
        elems: kv_heads_total.saturating_mul(key_len.saturating_add(value_len)),
        is_mla: false,
        uniform_gqa: uniform,
    })
}

impl ModelEntryConfig {
    /// Validate the configured draft source before inspecting target weights.
    #[doc(hidden)]
    pub fn validate_draft_startup(&self) -> Result<()> { super::spec_sidecar::validate_draft_startup(self) }

    /// Header-only pre-load validation for per-model `loop_passes` (and encoder refusal).
    #[doc(hidden)]
    pub fn validate_loop_passes_startup(&self) -> Result<()> {
        let (Some(p), Some(path)) = (self.serve.loop_passes, self.path.as_deref()) else { return Ok(()); };
        if crate::encoder::is_encoder_path(path) { return super::encoder::refuse_decoder_options(&self.serve); }
        crate::nn::precheck_loop_passes_path(path, p)
    }

    /// Header-only pre-load validation for per-model Gemma 4, Llama 4, and Nemotron-H paged KV.
    #[doc(hidden)]
    pub fn validate_paged_kv_startup(&self) -> Result<()> {
        match self.path.as_deref() {
            Some(path) => {
                let explicit_attn = self
                    .serve
                    .explicit_tune_overrides
                    .contains(super::config::ExplicitServeOverrides::ATTN)
                    .then_some(self.attn_impl);
                super::paged::validate_path_paged_kv_gemma4(path, &self.serve)?;
                super::paged::validate_path_paged_kv_muse_with(path, &self.serve, explicit_attn, self.f32_residual)?;
                super::paged::validate_path_paged_kv_llama4(
                    path, &self.serve, self.exec_mode, explicit_attn, self.f32_residual,
                )?;
                super::paged::validate_path_paged_kv_nemotron_h(
                    path, &self.serve, self.exec_mode, self.draft_path.is_some(), false, !self.mmproj.is_empty(),
                )
            }
            None => Ok(()),
        }
    }
}

/// Load a model + tokenizer (+ optional draft model) from disk and construct its [`LoadedBundle`].
pub(super) fn load_admitted_model_bundle(
    cfg: &ModelEntryConfig,
    plan: RouterAdmissionPlan,
    router: &Arc<super::Router>,
) -> Result<LoadedBundle> {
    let mut bundle = load_model_bundle(
        cfg, plan.tune, router.cfg.api_key.clone(), router.cfg.metrics,
        router.wake_hook(), router.watcher(), plan.load_reserve, plan.gguf, plan.auto_kv,
    )?;
    if let Some(selected) = plan.auto_kv {
        if bundle.kv_config.quant != selected.quant {
            return Err(Error::Unsupported("serve: loaded model cannot use the admitted Auto KV mode".into()));
        }
        let slots = bundle.serve_config.slots;
        let bytes = (selected.bytes / selected.slots.max(1) as u64).saturating_mul(slots as u64);
        eprintln!("{}", crate::offload::cli::auto_kv_notice("serve", selected.quant, bundle.serve_config.ctx_size, slots, bytes));
    }
    let extra = plan.load_reserve.map_or(0, |r| r.owned_embed_delta(&bundle.model));
    if plan.auto_kv.is_some() || extra > 0 {
        bundle.memory_bytes = plan.total_bytes.saturating_add(extra);
    }
    Ok(bundle)
}

#[allow(clippy::too_many_arguments)]
fn load_model_bundle(
    cfg: &ModelEntryConfig,
    tune: AppliedServeTuneEntry,
    api_key: Option<String>,
    metrics_enabled: bool,
    wake_hook: Arc<dyn Fn() + Send + Sync>,
    watcher: Option<Arc<DisconnectWatcher>>,
    load_reserve: Option<RouterPagedLoadReserve>,
    gguf_load: Option<RouterGgufLoad>,
    auto_kv: Option<admission::AdmittedAutoKv>,
) -> Result<LoadedBundle> {
    cfg.validate_draft_startup()?;
    cfg.validate_loop_passes_startup()?;
    cfg.validate_paged_kv_startup()?;
    let path = cfg.path.as_deref().ok_or_else(|| {
        Error::InvalidArgument(format!("model {:?} has no path configured", cfg.alias))
    })?;
    super::fuse_adapter::precheck_entry_fuse(cfg, path)?;
    super::paged::validate_path_paged_kv_gemma4(path, &cfg.serve)?;
    let explicit_attn = cfg
        .serve
        .explicit_tune_overrides
        .contains(super::config::ExplicitServeOverrides::ATTN)
        .then_some(cfg.attn_impl);
    super::paged::validate_path_paged_kv_muse_with(path, &cfg.serve, explicit_attn, cfg.f32_residual)?;
    let auto_sidecar = cfg.draft_path.as_deref().map(crate::mtp::sidecar::SidecarDraftHead::recognizes)
        .transpose()?.unwrap_or(false);
    if cfg.serve.fuse_adapter.is_some() && auto_sidecar {
        return Err(Error::InvalidArgument(super::fuse_adapter::FUSE_DRAFT_HEAD_ERR.into()));
    }
    let has_lora = (!cfg.serve.lora.is_empty() || cfg.serve.lora_init_without_apply)
        && cfg.serve.draft_head.is_none() && !auto_sidecar;
    if let Some(wp) = cfg.wsp_patch.as_deref() {
        super::wsp_mount::precheck_serve_wsp_patch(path, wp, &cfg.wsp_scales, cfg.wsp_allow_routed_experts, has_lora)?;
    } else if cfg.wsp_scales.is_any_set() {
        return Err(Error::InvalidArgument(crate::wsp::WSP_SCALES_REQUIRE_PATCH_CLI_ERR.into()));
    }
    let depth = super::profile::preopen_mtp_depth(&cfg.serve, &tune, cfg.draft_path.is_some(), false);
    let skip_mtp = gguf_load.as_ref().map_or(depth == Some(0), |p| p.placement.load.skip_mtp);
    let (kv_reserve, budget_override, planned_weight_bytes) = if let Some(res) = load_reserve {
        (Some(res.kv_bytes), res.budget_bytes, Some(res.planned_weight_bytes))
    } else if cfg.serve.paged_kv
        && !cfg.serve.embeddings_only
        && !crate::encoder::is_encoder_path(path)
    {
        let kv = admission::estimate_router_paged_kv_bytes(cfg, path)?;
        (Some(kv), None, None)
    } else {
        (None, None, None)
    };
    let (tok, mut model) = load_one(
        path, cfg.device, crate::gguf::GgufLoadOptions { f32_residual: cfg.f32_residual, skip_mtp },
        &cfg.offload, kv_reserve, budget_override, gguf_load.as_ref(),
    )?;
    super::spec_sidecar::attach_mtp_model(&mut model, &cfg.serve)?;
    let mounted_wsp = if let Some(wp) = cfg.wsp_patch.as_deref() {
        super::wsp_mount::apply_or_mount_wsp_patch(&mut model, Some(path), wp, &cfg.wsp_scales, cfg.wsp_allow_routed_experts, has_lora, skip_mtp)?
    } else {
        super::wsp_mount::MountedWspPatch { overlay: None, lowrank_tag: None }
    };
    let fused_summary = if let Some(dir) = cfg.serve.fuse_adapter.as_deref() {
        Some(super::fuse_adapter::apply_fuse_adapter(&mut model, dir)?)
    } else {
        None
    };
    if let Some(p) = cfg.serve.loop_passes { model.set_loop_passes(p)?; }
    model.matmul_impl = cfg.matmul_impl; model.exec_mode = cfg.exec_mode;
    model.attn_impl = super::profile::resolve_router_attn(&model, cfg.attn_impl, &cfg.serve);
    let mmproj_bytes = mmproj_file_bytes(cfg)?;
    if !cfg.mmproj.is_empty() {
        let meta = crate::mmproj::read_model_metadata(path, model.config.hidden_size);
        let classified = crate::mmproj::classify_and_validate_with_image_limits(&cfg.mmproj, &meta, cfg.allow_mmproj_mismatch, cfg.image_tokens)?;
        if let Some(vis) = classified.vision {
            crate::vision::attach(&mut model, &tok, &vis.path, cfg.exec_mode, cfg.image_tokens)?;
        }
        if let Some(aud) = classified.audio {
            crate::audio::attach(&mut model, &tok, &aud.path, cfg.exec_mode)?;
        }
    }
    let mut resolved = cfg.clone();
    resolved.serve.fused_adapter = fused_summary;
    if cfg.serve.mtp_model.is_none()
        && let Some(depth) = if skip_mtp { Some(0) } else { depth }
    {
        resolved.serve.mtp_draft_k = Some(depth);
        resolved.serve.explicit_tune_overrides.insert(super::config::ExplicitServeOverrides::SPEC_K);
    }
    let explicit = super::profile::ExplicitServeFlags {
        mtp: cfg.serve.mtp_model.is_some(),
        draft_model: cfg.draft_path.is_some() || cfg.serve.draft_head.is_some(),
        ..Default::default()
    };
    if let Some(notice) = super::profile::unified::apply_serve_unified_or_legacy(
        tune, path, &mut model, Some(&tok), &mut resolved.serve, explicit,
    )? {
        eprintln!("{notice}");
    }
    if let Some(selected) = auto_kv {
        resolved.serve.bind_admitted_auto_kv(selected.quant, selected.slots, selected.chunk)?;
    }
    let _thresholds = crate::T1ThresholdsGuard::new(resolved.serve.t1_thresholds)?;
    if auto_sidecar {
        resolved.serve.draft_head = resolved.draft_path.take();
    }
    let cfg = &resolved;
    let draft = match cfg.draft_path.as_deref() {
        Some(dp) => {
            let (dtok, mut dm) = load_one(
                dp, cfg.device, crate::gguf::GgufLoadOptions { f32_residual: cfg.f32_residual, skip_mtp: true },
                &crate::offload::OffloadOptions::default(), None, None, None,
            )?;
            let draft_kv = cfg.serve.kv_config.for_draft();
            dm.attn_impl = if model.attn_impl == crate::AttnImpl::Flash
                && !super::profile::supports_flash_attention(&dm, &draft_kv)
            {
                crate::AttnImpl::Exact
            } else {
                model.attn_impl
            };
            dm.matmul_impl = cfg.matmul_impl;
            dm.exec_mode = cfg.exec_mode;
            super::spec::check_draft_model(&model, &tok, &dm, Some(&dtok), draft_kv)?;
            Some(dm)
        }
        None => None,
    };
    build_loaded_bundle_with_wsp(
        cfg, model, draft, (tok, mmproj_bytes), mounted_wsp,
        api_key, metrics_enabled, wake_hook, watcher, planned_weight_bytes,
    )
}

fn load_one(
    path: &Path,
    device: crate::Device,
    load: crate::gguf::GgufLoadOptions,
    offload: &crate::offload::OffloadOptions,
    kv_reserve_bytes: Option<u64>,
    budget_override_bytes: Option<u64>,
    gguf_load: Option<&RouterGgufLoad>,
) -> Result<(Tokenizer, LlamaModel)> {
    let is_gguf = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let g = if let Some(plan) = gguf_load {
            crate::gguf::Gguf::open_planned(&plan.header, device, &plan.placement)?
        } else {
            crate::gguf::Gguf::open_with_options(path, device, load, offload, kv_reserve_bytes, budget_override_bytes)?
        };
        g.check_arch()?;
        let tok = Tokenizer::from_gguf(&g)?;
        let m = if let Some(plan) = gguf_load {
            g.load_planned_model(&plan.placement, offload)?
        } else {
            g.load_model_with_offload_and_kv_reserve(load, offload, kv_reserve_bytes, budget_override_bytes)?
        };
        Ok((tok, m))
    } else {
        let tok = Tokenizer::from_file(path.join("tokenizer.json"))?;
        let m = LlamaModel::load(path, device)?;
        Ok((tok, m))
    }
}

/// The entry's persistence config with `model_id` filled in when unset: persisted KV (slot files,
/// the disk prompt cache) is only valid for the same weights, so the identity covers the model
/// file and every startup adapter (with its scale); an in-memory model is identified by alias.
fn persist_for(
    cfg: &ModelEntryConfig,
    fused_adapter: Option<&super::fuse_adapter::FusedAdapterSummary>,
    wsp_patch_digest: Option<[u8; 32]>,
    lowrank_tag: Option<&str>,
) -> super::PersistConfig {
    let mut persist = cfg.serve.persist.clone();
    if persist.model_id.is_empty() {
        persist.model_id = match cfg.path.as_deref() {
            Some(p) => {
                let mut id = super::slot_store::file_identity(p);
                for l in &cfg.serve.lora {
                    id.push_str(&format!("+lora:{}@{}", super::slot_store::file_identity(Path::new(&l.path)), l.scale));
                }
                crate::mmproj::fold_mmproj_identities(&mut id, &cfg.mmproj);
                if let Some(mp) = cfg.serve.mtp_model.as_deref() {
                    id.push_str(&format!("+mtp:{}", super::slot_store::file_identity(mp)));
                }
                id
            }
            None => format!("in-memory:{}", cfg.alias),
        };
    }
    super::fuse_adapter::fold_fuse_adapter_identity(&mut persist.model_id, fused_adapter);
    if let Some(d) = wsp_patch_digest {
        let tag = format!(";wsp={}", crate::sha256::format_hex(&d));
        if !persist.model_id.contains(&tag) {
            persist.model_id.push_str(&tag);
        }
    }
    if let Some(tag) = lowrank_tag && !persist.model_id.contains(tag) {
        persist.model_id.push_str(tag);
    }
    if let Some(p) = cfg.serve.loop_passes {
        let tag = format!(";loop_passes={p}");
        if !persist.model_id.contains(&tag) { persist.model_id.push_str(&tag); }
    }
    persist
}

/// Build a [`LoadedBundle`] from an already-loaded [`LlamaModel`] + [`Tokenizer`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_loaded_bundle(
    cfg: &ModelEntryConfig,
    model: LlamaModel,
    draft: Option<LlamaModel>,
    (tok, mmproj_bytes): (Tokenizer, u64),
    api_key: Option<String>,
    metrics_enabled: bool,
    wake_hook: Arc<dyn Fn() + Send + Sync>,
    watcher: Option<Arc<DisconnectWatcher>>,
) -> Result<LoadedBundle> {
    let mounted = super::wsp_mount::MountedWspPatch { overlay: None, lowrank_tag: None };
    build_loaded_bundle_with_wsp(
        cfg, model, draft, (tok, mmproj_bytes), mounted, api_key, metrics_enabled, wake_hook, watcher, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_loaded_bundle_with_wsp(
    cfg: &ModelEntryConfig,
    mut model: LlamaModel,
    draft: Option<LlamaModel>,
    // the tokenizer and the size of the mmproj file(s), measured once by the caller (0 without one)
    (tok, mmproj_bytes): (Tokenizer, u64),
    mounted_wsp: super::wsp_mount::MountedWspPatch,
    api_key: Option<String>,
    metrics_enabled: bool,
    wake_hook: Arc<dyn Fn() + Send + Sync>,
    watcher: Option<Arc<DisconnectWatcher>>,
    planned_weight_bytes: Option<u64>,
) -> Result<LoadedBundle> {
    cfg.serve.validate()?;
    let mut serve_config = cfg.serve.clone();
    if let Some(dir) = serve_config.fuse_adapter.as_deref()
        && serve_config.fused_adapter.is_none()
    {
        if serve_config.draft_head.is_some() {
            return Err(Error::InvalidArgument(super::fuse_adapter::FUSE_DRAFT_HEAD_ERR.into()));
        }
        if serve_config.autotune || serve_config.recalibrate {
            return Err(Error::InvalidArgument(super::fuse_adapter::FUSE_AUTOTUNE_ERR.into()));
        }
        serve_config.fused_adapter = Some(super::fuse_adapter::apply_fuse_adapter(&mut model, dir)?);
    }
    if serve_config.no_tune_profile || model.exec_mode == crate::ExecMode::Exact || model.device == crate::Device::Cpu {
        serve_config.t1_thresholds = crate::T1Thresholds::DEFAULT;
    }
    let _thresholds = crate::T1ThresholdsGuard::new(serve_config.t1_thresholds)?;
    super::spec_sidecar::check_draft_embeddings(cfg, draft.is_some())?;
    let effective_slots = if cfg.serve.embeddings_only { 0 } else { cfg.serve.slots };
    if !cfg.serve.paged_kv && effective_slots > 1
        && model.arch_caps().depth.native_batch_decode == crate::nn::NativeBatchKind::SingleSlotOnly
    {
        return Err(Error::Unsupported(
            "Gemma 4 PLE / KV-sharing model requires --slots 1 in this build: batched shared-KV decode is not supported yet".into(),
        ));
    }
    let sidecar = cfg.serve.draft_head.as_deref().map(|path| {
        let digest = mounted_wsp.overlay.as_ref().and_then(|(key, _)| key.lowrank()).map(|(sha, _)| sha);
        super::spec_sidecar::load(path, &model, &tok, &cfg.serve, digest).map(Arc::new)
    }).transpose()?;
    let resolved_kv = super::paged::resolve_and_validate_loaded_kv(
        &model, &cfg.serve, cfg.path.as_deref(), effective_slots, draft.is_some(),
        !cfg.mmproj.is_empty() || model.media.is_some(),
    )?;
    if let Some(dm) = draft.as_ref() {
        check_draft_arch(&model, dm, resolved_kv.for_draft())?;
    }
    if cfg.serve.persist.context_shift
        && let Some(why) = crate::kvcache::context_shift_unsupported(&model, &resolved_kv)
    {
        return Err(Error::Unsupported(format!("--context-shift: {why}")));
    }
    if let Some(dir) = &cfg.serve.persist.slot_save_path {
        std::fs::create_dir_all(dir)
            .map_err(|e| Error::Io(format!("--slot-save-path {}: {e}", dir.display())))?;
    }
    let is_qwen4 = model.qwen4.is_some();
    let chat_render = Arc::new(cfg.serve.build_chat_render(&tok, is_qwen4)?);
    let sched = SharedScheduler::new_with_watcher(
        cfg.alias.clone(),
        cfg.serve.ctx_size,
        effective_slots,
        cfg.serve.default_max_tokens,
        cfg.serve.reasoning_split,
        api_key,
        is_qwen4,
        model.exec_mode,
        chat_render,
        watcher,
    );
    sched.set_embeddings_only(cfg.serve.embeddings_only);
    sched.set_nanbeige_depth(model.nanbeige.map(|schedule| schedule.loops));
    sched.set_paged_kv(cfg.serve.paged_kv);
    sched.set_paged_kv_test_blocks(cfg.serve.paged_kv_test_blocks);
    sched.set_max_position_embeddings(model.max_position_embeddings);
    sched.set_causal_embed_inputs_err(super::embed::causal_embed_inputs_refusal(&model));
    sched.set_default_embed_pooling(super::resolve_causal_default_pooling(cfg.serve.default_pooling, model.pooling_type)?);
    sched.set_kv_quant(resolved_kv.quant);
    sched.set_profile(cfg.serve.profile);
    sched.set_fused_adapter(serve_config.fused_adapter.clone());
    sched.metrics.set_enabled(metrics_enabled);
    sched.set_max_queue_depth(cfg.max_queue_depth);
    sched.set_wake_hook(wake_hook);
    sched.set_loop_guard(serve_config.loop_guard.clone());
    sched.set_persist(persist_for(cfg, serve_config.fused_adapter.as_ref(), model.wsp_patch_digest, mounted_wsp.lowrank_tag.as_deref()));
    sched.set_rewind_options(cfg.serve.effective_rewind_slots(), cfg.serve.effective_rewind_budget_mib());
    let model_dir = model
        .source_dir
        .as_deref()
        .or_else(|| cfg.path.as_deref().filter(|p| p.is_dir()));
    sched.set_sampling(super::sampling::ResolvedSamplingConfig::build(
        model.effective_sampling_arch(),
        model_dir,
        cfg.serve.arch_sampling_defaults,
        cfg.serve.sampling_defaults,
    ));
    super::media::attach_front(&sched, &model, &tok)?;
    if let Some((key, ov)) = mounted_wsp.overlay {
        super::wsp_mount::install_mounted_lowrank(&sched, &model, &cfg.serve, key, ov)?;
    } else if !cfg.serve.lora.is_empty() {
        if let Some(arch) = model.adapter_unsupported_arch() {
            return Err(Error::Unsupported(format!("--lora: LoRA adapters are not yet supported on {arch} models")));
        }
        if model.adapter.is_some() {
            return Err(Error::InvalidArgument(
                "serve: use either model.adapter or ServeConfig::lora (--lora), not both".into(),
            ));
        }
        let (entries, scales) =
            load_bank_entries(&model, &cfg.serve.lora, cfg.serve.lora_init_without_apply)?;
        sched.lora.install(entries, scales)?;
    }
    let media_modalities = if !cfg.mmproj.is_empty() {
        mmproj_modality_count(&cfg.mmproj) as u64
    } else if let Some(s) = model.media.as_deref() {
        (usize::from(s.has_vision()) + usize::from(s.has_audio())).max(1) as u64
    } else {
        0
    };
    let vision_bytes = if media_modalities > 0 {
        mmproj_bytes.saturating_add((crate::vision::DEFAULT_MEDIA_BUDGET as u64).saturating_mul(media_modalities))
    } else {
        0
    };
    let draft_weights = draft.as_ref().map_or(0, LlamaModel::weight_bytes)
        + sidecar.as_deref().map_or(0, crate::mtp::sidecar::SidecarDraftHead::weight_bytes);
    let draft_ring_bytes = sidecar.as_deref().map_or(0, crate::mtp::sidecar::SidecarDraftHead::kv_bytes_per_slot) as u64;
    let mtp_weights = match cfg.serve.mtp_model.as_deref() {
        Some(mp) if planned_weight_bytes.is_some() => estimate_path_weight_bytes(mp)?,
        _ => 0,
    };
    let base_weights = planned_weight_bytes
        .map(|p| p.saturating_add(mtp_weights))
        .unwrap_or(model.weight_bytes() as u64);
    let weight_bytes = base_weights
        .saturating_add(draft_weights as u64)
        .saturating_add(vision_bytes);
    if let Some(path) = cfg.path.as_deref() {
        let extra = (draft_weights as u64).saturating_add(draft_ring_bytes.saturating_mul(effective_slots as u64));
        serve_config.resolve_spec_headroom(path, &model, extra);
    }
    let kv_total = if cfg.serve.embeddings_only {
        0
    } else if cfg.serve.paged_kv {
        let (per_slot, block_size) = super::paged::paged_slot_geometry(cfg.serve.ctx_size, resolved_kv.quant);
        let nb = cfg.serve.paged_kv_test_blocks.unwrap_or_else(|| effective_slots.max(1).saturating_mul(per_slot));
        let radix_cap = super::profile::effective_radix_cap(cfg.serve.profile);
        (crate::kvcache::PagedKvPool::estimate_bucketed_bytes_for_model(&model, nb, block_size, &resolved_kv) as u64)
            .saturating_add(super::paged::paged_raw_bytes_for_ctx(&model, &resolved_kv, cfg.serve.ctx_size, effective_slots, radix_cap) as u64)
    } else {
        let kv_per_slot = model
            .kv_estimate(
                cfg.serve.ctx_size,
                cfg.serve.ctx_size,
                &resolved_kv,
                KvUse::MultiTurn,
            )
            .bytes as u64;
        let draft_kv_per_slot = draft.as_ref().map_or(0, |dm| {
            dm.kv_estimate(
                cfg.serve.ctx_size,
                cfg.serve.ctx_size,
                &resolved_kv.for_draft(),
                KvUse::MultiTurn,
            )
            .bytes as u64
        });
        kv_per_slot.saturating_add(draft_kv_per_slot).saturating_add(draft_ring_bytes).saturating_mul(cfg.serve.slots as u64)
    };
    let memory_bytes = cfg.estimated_bytes_override.unwrap_or_else(|| weight_bytes.saturating_add(kv_total));
    let pruned_draft_head = if cfg.serve.pruned_draft_head.is_enabled()
        && !cfg.serve.embeddings_only
        && draft.is_none()
        && sidecar.is_none()
        && cfg.serve.fuse_adapter.is_none()
        && cfg.serve.mtp_draft_k != Some(0)
    {
        let (head, warn) = crate::mtp::PrunedDraftHead::load_for_model(
            cfg.serve.pruned_draft_head,
            cfg.serve.pruned_draft_head_table.as_deref(),
            cfg.path.as_deref(),
            &model,
            &tok,
        )?;
        if let Some(w) = warn {
            eprintln!("{w}");
        }
        head.map(Arc::new)
    } else {
        None
    };
    Ok(LoadedBundle {
        model,
        draft,
        tok: Arc::new(tok),
        sched,
        kv_config: resolved_kv,
        serve_config,
        memory_bytes,
        norm_fixes: Vec::new(),
        pruned_draft_head,
        sidecar,
    })
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_host_embed;
#[cfg(test)]
mod tests_llama4;
#[cfg(test)]
mod tests_llama4_fixtures;
#[cfg(test)]
mod tests_llama4_router;
