//! Pre-load memory estimation (no weight mapping/allocation) and model bundle loading for the
//! multi-model router.

use super::engine::SharedScheduler;
use super::lora_set::load_bank_entries;
use super::router::{LoadedBundle, ModelEntryConfig};
use super::spec::check_draft_arch;
use super::watcher::DisconnectWatcher;
use crate::kvcache::{KvCacheConfig, KvUse};
use crate::nn::{Config, LlamaModel};
use crate::preflight::autotune::{AppliedServeTuneEntry, KvChoice, ModelByteInventory, resolve_checkpoint_tune_profile, solve_auto_kv};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::path::Path;
use std::sync::Arc;

/// Estimate total resident unified memory (`weights + slots * kv`) **without** mapping or
/// allocating model weights, so loads that exceed `memory_budget_bytes` are refused before
/// macOS starts swapping. Return the validated tune entry used for the reservation so the
/// loader applies the same settings even if the cache file changes during admission.
pub(crate) fn estimate_model_bytes(
    cfg: &ModelEntryConfig,
    profile_path: Option<&Path>,
) -> Result<(u64, AppliedServeTuneEntry)> {
    let Some(path) = cfg.path.as_deref() else {
        return Err(Error::InvalidArgument(format!(
            "model {:?} has no path configured for dynamic loading",
            cfg.alias
        )));
    };
    let tune = resolve_checkpoint_tune_profile(
        profile_path, path, cfg.serve.profile, cfg.exec_mode,
        cfg.device == crate::Device::Cpu, cfg.serve.no_tune_profile,
    );
    if let Some(ov) = cfg.estimated_bytes_override {
        return Ok((ov, tune));
    }
    let mut weight_bytes = estimate_path_weight_bytes(path)?;
    use crate::mtp::sidecar::SidecarDraftHead;
    let mut sidecar = cfg.serve.draft_head.as_deref();
    let mut draft = cfg.draft_path.as_deref();
    if let Some(p) = draft && SidecarDraftHead::recognizes(p)? {
        sidecar = draft.take();
    }
    if let Some(path) = sidecar {
        weight_bytes = weight_bytes.saturating_add(SidecarDraftHead::artifact_bytes(path)?);
    }
    if let Some(draft) = draft {
        weight_bytes = weight_bytes.saturating_add(estimate_path_weight_bytes(draft)?);
    }
    if let Some(mp) = cfg.serve.mtp_model.as_deref() {
        weight_bytes = weight_bytes.saturating_add(estimate_path_weight_bytes(mp)?);
    }
    weight_bytes = weight_bytes.saturating_add(mmproj_bytes_budget(!cfg.mmproj.is_empty(), &cfg.mmproj)?);
    let kv_bytes = if cfg.serve.embeddings_only || crate::encoder::is_encoder_path(path) {
        0
    } else if cfg.serve.paged_kv {
        let rounded_ctx = cfg.serve.ctx_size.div_ceil(crate::kvcache::KV_BLOCK_SIZE).max(1) * crate::kvcache::KV_BLOCK_SIZE;
        super::paged::estimate_path_paged_kv_bytes(path, cfg.serve.ctx_size, cfg.serve.slots, &cfg.serve.kv_config,
            cfg.exec_mode == crate::ExecMode::Fast && cfg.device == crate::Device::Gpu)
            .unwrap_or_else(|| estimate_path_kv_bytes(path, rounded_ctx, cfg.serve.slots, &cfg.serve.kv_config))
    } else {
        // Reserve for either the requested defaults or an applicable cached increase.
        // Keep the larger estimate when a tuned reduction depends on load-time capabilities.
        let (slots, kv_config) = tune_reservation(cfg, &tune);
        let mut total = if kv_config.quant == Some(crate::kvcache::KvQuant::Auto) {
            let inv = ModelByteInventory::from_path(path)?;
            let facts = if cfg.device == crate::Device::Cpu { crate::preflight::probe_cpu() } else { crate::preflight::probe() };
            let candidates = inv.auto_kv_candidates(cfg.serve.ctx_size, cfg.serve.prefill_chunk);
            if kv_config.store_dtype == Some(crate::Dtype::F32) {
                candidates[0].saturating_mul(2).saturating_mul(slots as u64)
            } else if kv_config.window.is_some() {
                candidates[0].saturating_mul(slots as u64)
            } else {
                solve_auto_kv(&inv, &facts, cfg.serve.ctx_size, slots, candidates, crate::alloc::max_cached_bytes() as u64)?.1
            }
        } else if let Some((k, v)) = kv_config.quant.and_then(crate::kvcache::KvQuant::sealed_widths) {
            crate::preflight::autotune::ModelByteInventory::from_path(path)?
                .sealed_kv_residency_bytes(cfg.serve.ctx_size, cfg.serve.prefill_chunk, k as u64 + v as u64)
                .saturating_mul(slots as u64)
        } else {
            estimate_path_kv_bytes(path, cfg.serve.ctx_size, slots, &kv_config)
        };
        if sidecar.is_some() {
            total = total.saturating_add((4 << 20) * slots as u64);
        }
        if let Some(draft) = draft {
            total = total.saturating_add(estimate_path_kv_bytes(draft, cfg.serve.ctx_size, slots, &kv_config.for_draft()));
        }
        total = total.saturating_add(super::spec_sidecar::mtp_model_kv_bytes(cfg, slots));
        total
    };
    Ok((weight_bytes.saturating_add(kv_bytes), tune))
}

fn tune_reservation(cfg: &ModelEntryConfig, entry: &AppliedServeTuneEntry) -> (usize, KvCacheConfig) {
    use super::config::ExplicitServeOverrides as Explicit;

    let mut kv = cfg.serve.kv_config;
    let mut slots = cfg.serve.slots;
    if let Some(knobs) = &entry.serve_knobs {
        let mask = cfg.serve.explicit_tune_overrides;
        if let Some(tuned) = knobs.slots && !mask.contains(Explicit::SLOTS) {
            slots = slots.max(tuned);
        }
        if knobs.kv_quant == Some(KvChoice::F16) && !mask.contains(Explicit::KV_QUANT) {
            kv.quant = None;
        }
    }
    (slots, kv)
}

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

fn gemma4_safetensors_kv_elems_per_token(root: &crate::json::Json) -> Option<u64> {
    let mt = root
        .get("model_type")
        .and_then(crate::json::Json::as_str)
        .or_else(|| root.get("text_config").and_then(|t| t.get("model_type")).and_then(crate::json::Json::as_str))?;
    if mt != "gemma4" && mt != "gemma4_text" {
        return None;
    }
    let t = crate::rope::text_config(root).ok()?;
    let int = |k: &str| t.get(k).and_then(crate::json::Json::as_u64);
    let num_layers = usize::try_from(int("num_hidden_layers")?).ok()?;
    let shared = usize::try_from(int("num_kv_shared_layers").unwrap_or(0)).ok()?;
    let donors = num_layers.saturating_sub(shared);
    let heads = int("num_attention_heads")?;
    let hkv_base = int("num_key_value_heads").unwrap_or(heads);
    let k_eq_v = t.get("attention_k_eq_v").and_then(crate::json::Json::as_bool).unwrap_or(false);
    let hkv_glo = int("num_global_key_value_heads").filter(|&n| n > 0).unwrap_or(hkv_base);
    let hd_swa = int("head_dim").or_else(|| int("hidden_size").map(|d| d / heads.max(1)))?;
    let hd_glo = int("global_head_dim").or_else(|| root.get("global_head_dim").and_then(crate::json::Json::as_u64)).unwrap_or(512);
    let mut is_swa: Vec<bool> = match t.get("layer_types").and_then(crate::json::Json::as_array) {
        Some(arr) if arr.len() == num_layers => arr.iter().map(|v| v.as_str() == Some("sliding_attention")).collect(),
        _ => (0..num_layers).map(|i| (i + 1) % 6 != 0).collect(),
    };
    if let Some(last) = is_swa.last_mut() {
        *last = false;
    }
    let mut elems = 0u64;
    for &swa in &is_swa[..donors] {
        let (hkv, hd) = if swa { (hkv_base, hd_swa) } else { (if k_eq_v { hkv_glo } else { hkv_base }, hd_glo) };
        elems = elems.saturating_add(hkv.saturating_mul(hd).saturating_mul(2));
    }
    Some(elems)
}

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
    let per_tok = match gguf_kv_geometry(path) {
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

/// KV geometry from a GGUF header without mapping weights.
fn gguf_kv_geometry(path: &Path) -> Option<GgufKvGeom> {
    let g = crate::gguf::Gguf::open_header_only(path, crate::Device::Cpu).ok()?;
    let arch = g.get("general.architecture")?.as_str()?.to_string();
    let get = |k: &str| g.get(&format!("{arch}.{k}"));
    let int = |k: &str| get(k).and_then(crate::gguf::Value::as_u64);
    // Nanbeige runs its `block_count` blocks `num_loops` times, each pass with its own KV slots
    let loops = if arch == "nanbeige" { int("num_loops").unwrap_or(1).max(1) } else { 1 };
    let layers = int("block_count")?.saturating_mul(loops);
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
        let n_layers = usize::try_from(layers).ok()?;
        let shared = usize::try_from(int("attention.shared_kv_layers").unwrap_or(0)).ok()?;
        let donors = n_layers.saturating_sub(shared);
        let key_swa = int("attention.key_length_swa").unwrap_or(key_len);
        let val_swa = int("attention.value_length_swa").unwrap_or(key_swa);
        let is_swa: Vec<bool> = match get("attention.sliding_window_pattern") {
            Some(v) if v.as_array().is_some() => v.as_array()?.as_bools()?.get(..n_layers)?.to_vec(),
            Some(v) => reference::muse::swa_pattern_from_period(n_layers, usize::try_from(v.as_u64()?).ok()?),
            None => reference::muse::swa_pattern_from_period(n_layers, 6),
        };
        let hkvs: Vec<u64> = match get("attention.head_count_kv") {
            None => vec![heads; n_layers],
            Some(v) => match (v.as_u64(), v.as_array()) {
                (Some(n), _) => vec![n; n_layers],
                (None, Some(a)) => a.to_u64s()?.get(..n_layers)?.to_vec(),
                (None, None) => return None,
            },
        };
        let mut elems = 0u64;
        for i in 0..donors {
            let kv_dim = if is_swa[i] { key_swa.saturating_add(val_swa) } else { key_len.saturating_add(value_len) };
            elems = elems.saturating_add(hkvs[i].saturating_mul(kv_dim));
        }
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

/// Sum of an integer GGUF array (negative entries count as 0).
fn array_sum(a: &crate::gguf::ArrayValue) -> Option<u64> {
    use crate::gguf::ArrayValue as A;
    let s: u64 = match a {
        A::U8(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U16(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U32(v) => v.iter().map(|&x| u64::from(x)).sum(),
        A::U64(v) => v.iter().sum(),
        A::I8(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I16(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I32(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        A::I64(v) => v.iter().map(|&x| u64::try_from(x).unwrap_or(0)).sum(),
        _ => return None,
    };
    Some(s)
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
}

/// Load a model + tokenizer (+ optional draft model) from disk and construct its [`LoadedBundle`].
pub(crate) fn load_model_bundle(
    cfg: &ModelEntryConfig,
    tune: AppliedServeTuneEntry,
    api_key: Option<String>,
    metrics_enabled: bool,
    wake_hook: Arc<dyn Fn() + Send + Sync>,
    watcher: Option<Arc<DisconnectWatcher>>,
) -> Result<LoadedBundle> {
    cfg.validate_draft_startup()?;
    cfg.validate_loop_passes_startup()?;
    let path = cfg.path.as_deref().ok_or_else(|| {
        Error::InvalidArgument(format!("model {:?} has no path configured", cfg.alias))
    })?;
    let auto_sidecar = cfg.draft_path.as_deref().map(crate::mtp::sidecar::SidecarDraftHead::recognizes)
        .transpose()?.unwrap_or(false);
    let has_lora = (!cfg.serve.lora.is_empty() || cfg.serve.lora_init_without_apply)
        && cfg.serve.draft_head.is_none() && !auto_sidecar;
    if let Some(wp) = cfg.wsp_patch.as_deref() {
        super::wsp_mount::precheck_serve_wsp_patch(path, wp, &cfg.wsp_scales, cfg.wsp_allow_routed_experts, has_lora)?;
    } else if cfg.wsp_scales.is_any_set() {
        return Err(Error::InvalidArgument(crate::wsp::WSP_SCALES_REQUIRE_PATCH_CLI_ERR.into()));
    }
    // MTP blocks are only loaded when MTP can run (not with `--mtp 0` or a draft model).
    let skip_mtp = cfg.serve.mtp_draft_k == Some(0) || cfg.draft_path.is_some() || cfg.serve.draft_head.is_some();
    let (tok, mut model) = load_one(path, cfg.device, cfg.f32_residual, skip_mtp)?;
    super::spec_sidecar::attach_mtp_model(&mut model, &cfg.serve)?;
    let mounted_wsp = if let Some(wp) = cfg.wsp_patch.as_deref() {
        super::wsp_mount::apply_or_mount_wsp_patch(&mut model, Some(path), wp, &cfg.wsp_scales, cfg.wsp_allow_routed_experts, has_lora, skip_mtp)?
    } else {
        super::wsp_mount::MountedWspPatch { overlay: None, lowrank_tag: None }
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
    let _thresholds = crate::T1ThresholdsGuard::new(resolved.serve.t1_thresholds)?;
    if auto_sidecar {
        resolved.serve.draft_head = resolved.draft_path.take();
    }
    let cfg = &resolved;
    let draft = match cfg.draft_path.as_deref() {
        Some(dp) => {
            let (dtok, mut dm) = load_one(dp, cfg.device, cfg.f32_residual, true)?;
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
        api_key, metrics_enabled, wake_hook, watcher,
    )
}

fn load_one(path: &Path, device: crate::Device, f32_residual: bool, skip_mtp: bool) -> Result<(Tokenizer, LlamaModel)> {
    let is_gguf = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let g = crate::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        let tok = Tokenizer::from_gguf(&g)?;
        let m = g.load_model_with(crate::gguf::GgufLoadOptions { f32_residual, skip_mtp })?;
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
        cfg, model, draft, (tok, mmproj_bytes), mounted, api_key, metrics_enabled, wake_hook, watcher,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_loaded_bundle_with_wsp(
    cfg: &ModelEntryConfig,
    model: LlamaModel,
    draft: Option<LlamaModel>,
    // the tokenizer and the size of the mmproj file(s), measured once by the caller (0 without one)
    (tok, mmproj_bytes): (Tokenizer, u64),
    mounted_wsp: super::wsp_mount::MountedWspPatch,
    api_key: Option<String>,
    metrics_enabled: bool,
    wake_hook: Arc<dyn Fn() + Send + Sync>,
    watcher: Option<Arc<DisconnectWatcher>>,
) -> Result<LoadedBundle> {
    cfg.serve.validate()?;
    let mut serve_config = cfg.serve.clone();
    if serve_config.no_tune_profile || model.exec_mode == crate::ExecMode::Exact || model.device == crate::Device::Cpu {
        serve_config.t1_thresholds = crate::T1Thresholds::DEFAULT;
    }
    let _thresholds = crate::T1ThresholdsGuard::new(serve_config.t1_thresholds)?;
    super::spec_sidecar::check_draft_embeddings(cfg, draft.is_some())?;
    let effective_slots = if cfg.serve.embeddings_only { 0 } else { cfg.serve.slots };
    if effective_slots > 1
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
    super::config::validate_paged_kv_config(
        &cfg.serve, model.attn_impl, model.exec_mode, model.device, draft.is_some(), false,
        !cfg.mmproj.is_empty() || model.media.is_some(),
    )?;
    let resolved_kv = crate::offload::cli::resolve_kv_at_load_for_paged(
        "serve", &model, cfg.serve.kv_config, cfg.path.as_deref(), cfg.serve.ctx_size, effective_slots,
        cfg.serve.explicit_tune_overrides.contains(super::config::ExplicitServeOverrides::TQ4_BOUNDARIES),
        cfg.serve.paged_kv,
    )?;
    super::paged::validate_paged_kv_model(&model, &cfg.serve, &resolved_kv)?;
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
    sched.set_paged_kv(cfg.serve.paged_kv);
    sched.set_paged_kv_test_blocks(cfg.serve.paged_kv_test_blocks);
    sched.set_max_position_embeddings(model.max_position_embeddings);
    sched.set_causal_embed_inputs_err(super::embed::causal_embed_inputs_refusal(&model));
    sched.set_default_embed_pooling(super::resolve_causal_default_pooling(cfg.serve.default_pooling, model.pooling_type)?);
    sched.set_kv_quant(resolved_kv.quant);
    sched.set_profile(cfg.serve.profile);
    sched.metrics.set_enabled(metrics_enabled);
    sched.set_max_queue_depth(cfg.max_queue_depth);
    sched.set_wake_hook(wake_hook);
    sched.set_persist(persist_for(cfg, model.wsp_patch_digest, mounted_wsp.lowrank_tag.as_deref()));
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
    let weight_bytes = ((model.weight_bytes() + draft_weights) as u64).saturating_add(vision_bytes);
    if let Some(path) = cfg.path.as_deref() {
        let extra = (draft_weights as u64).saturating_add(draft_ring_bytes.saturating_mul(effective_slots as u64));
        serve_config.resolve_spec_headroom(path, &model, extra);
    }
    let kv_total = if cfg.serve.embeddings_only {
        0
    } else if cfg.serve.paged_kv {
        let (per_slot, block_size) = super::paged::paged_slot_geometry(cfg.serve.ctx_size, resolved_kv.quant);
        let nb = cfg.serve.paged_kv_test_blocks.unwrap_or_else(|| effective_slots.max(1).saturating_mul(per_slot));
        (crate::kvcache::PagedKvPool::estimate_bucketed_bytes_for_model(&model, nb, block_size, &resolved_kv) as u64)
            .saturating_add(super::paged::paged_raw_bytes(&model, &resolved_kv, effective_slots, None) as u64)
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
