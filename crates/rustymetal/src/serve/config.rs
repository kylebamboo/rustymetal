//! Zero-crate JSON configuration loader (`--models-config models.json`) for the multi-model router.

mod json_io;

use super::profile::ServeProfile;
use super::router::{ModelEntryConfig, RouterConfig};
use super::{LoraSpec, ServeConfig};
use crate::json::{self, Json};
use crate::{AttnImpl, Device, Error, ExecMode, MatmulImpl, Result};
use json_io::{parse_model_mem_budget, opt_bool, opt_f32, opt_str, opt_u64, opt_usize, parse_bytes_json, parse_wsp_scale_json};
use std::path::{Path, PathBuf};

pub use super::paged::validate_paged_kv_config;
pub use json_io::validate_mtp_p_min;

/// Serving choices supplied explicitly by the command line or models config.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExplicitServeOverrides(u16);

impl ExplicitServeOverrides {
    pub const SLOTS: Self = Self(1 << 0);
    pub const PREFILL_CHUNK: Self = Self(1 << 1);
    pub const KV_QUANT: Self = Self(1 << 2);
    pub const SPEC_K: Self = Self(1 << 3);
    pub const PRUNED_DRAFT_HEAD: Self = Self(1 << 4);
    pub const ATTN: Self = Self(1 << 5);
    pub const SPEC_MAX_CTX: Self = Self(1 << 6);
    pub const PROFILE: Self = Self(1 << 7);
    pub const TQ4_BOUNDARIES: Self = Self(1 << 8);
    pub const PAGED_KV: Self = Self(1 << 9);
    pub const KV_SPARSE_TOP_K: Self = Self(1 << 10);
    pub const KV_SPARSE_DELTA: Self = Self(1 << 11);
    pub const KV_QUANT_EXPLICIT: Self = Self(1 << 12);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 == flag.0
    }

    pub fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    pub fn remove(&mut self, flag: Self) {
        self.0 &= !flag.0;
    }
}

/// Parsed multi-model router configuration file.
#[derive(Clone, Debug)]
pub struct LoadedRouterFile {
    pub router: RouterConfig,
    pub models: Vec<ModelEntryConfig>,
}

/// Parse `--pruned-draft-head <off|256|512|auto>`.
pub fn parse_pruned_draft_head(val: &str) -> Result<crate::mtp::PrunedDraftHeadMode> {
    crate::mtp::PrunedDraftHeadMode::parse(val)
}

/// Parse a binary byte size string (`123`, `64K`, `512M`, `48G`, `1T`).
pub fn parse_byte_size(s: &str) -> Option<u64> {
    crate::preflight::autotune::parse_byte_size(s)
}

/// Read and parse a `--models-config` JSON file.
pub fn load_router_config_file(path: &Path) -> Result<LoadedRouterFile> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Io(format!("read --models-config {}: {e}", path.display())))?;
    parse_router_config_json(&text)
}

/// Parse a router JSON configuration string.
pub fn parse_router_config_json(text: &str) -> Result<LoadedRouterFile> {
    let root = json::parse(text).map_err(|e| Error::Format(format!("invalid models config JSON: {e:?}")))?;
    for key in ["loop_guard", "loop_guard_close_ratio", "effort_elasticity", "effort_default"] {
        if root.get(key).is_some() {
            return Err(Error::InvalidArgument(format!(
                "{key:?} is a model field: set it under \"defaults\" or on a model"
            )));
        }
    }
    let mut router = RouterConfig::default();
    if let Some(h) = opt_str(&root, "host")? {
        router.host = h;
    }
    if let Some(p) = opt_usize(&root, "port")? {
        router.port = u16::try_from(p).map_err(|_| Error::InvalidArgument(format!("invalid port {p}")))?;
    }
    router.api_key = opt_str(&root, "api_key")?.filter(|k| !k.is_empty());
    if let Some(m) = opt_bool(&root, "metrics")? {
        router.metrics = m;
    }
    if let Some(d) = opt_str(&root, "default_model")? {
        router.default_model = Some(d);
    }
    if let Some(al) = opt_bool(&root, "auto_load")? {
        router.auto_load = al;
    }
    if let Some(mb) = root.get("memory_budget").filter(|v| !v.is_null()) {
        router.memory_budget_bytes = Some(parse_bytes_json(mb, "memory_budget")?);
    }
    if let Some(ms) = opt_usize(&root, "prefill_time_budget_ms")? {
        if ms == 0 {
            return Err(Error::InvalidArgument("--prefill-time-budget-ms must be >= 1".into()));
        }
        router.prefill_time_budget_ms = Some(u64::try_from(ms).unwrap_or(u64::MAX));
    }

    let mut base = ModelEntryConfig::from_serve("", None, ServeConfig::default());
    let mut base_tq4_protect = false;
    let (mut default_cpu, mut default_exact, mut default_guard) = (None, None, json_io::LoopGuardFields::default());
    if let Some(defs) = root.get("defaults").filter(|v| !v.is_null()) {
        if defs.get("mmproj").is_some_and(|v| !v.is_null()) {
            return Err(Error::InvalidArgument("\"mmproj\" is a per-model field: set it on each model, not under \"defaults\"".into()));
        }
        if defs.get("mtp_model").is_some_and(|v| !v.is_null()) {
            return Err(Error::InvalidArgument("\"mtp_model\" is a per-model field: set it on each model, not under \"defaults\"".into()));
        }
        if defs.get("fuse_adapter").is_some_and(|v| !v.is_null()) {
            return Err(Error::InvalidArgument("\"fuse_adapter\" is a per-model field: set it on each model, not under \"defaults\"".into()));
        }
        (default_cpu, default_exact, default_guard) = apply_model_fields(&mut base, defs, &mut base_tq4_protect, "defaults")?;
    }

    let arr = root
        .get("models")
        .and_then(Json::as_array)
        .ok_or_else(|| Error::InvalidArgument("models config requires a \"models\" array".into()))?;
    if arr.is_empty() {
        return Err(Error::InvalidArgument("\"models\" array must not be empty".into()));
    }

    let mut models = Vec::with_capacity(arr.len());
    let mut seen = std::collections::HashSet::new();
    let mut seen_spill_dirs = std::collections::HashSet::new();
    let base_has_spill_dir = base.serve.persist.kv_spill.spill_dir.is_some();
    for (idx, item) in arr.iter().enumerate() {
        let mut entry = base.clone();
        let mut own_tq4_protect = false;
        let own_spill_dir = item.get("kv_spill_dir").is_some_and(|v| !v.is_null());
        let scope = format!("models[{idx}]");
        let (cpu, exact, guard) = apply_model_fields(&mut entry, item, &mut own_tq4_protect, &scope)?;
        entry.serve.loop_guard = guard.resolve(default_guard, entry.serve.embeddings_only,
            item.get("embeddings").is_some_and(|v| !v.is_null()), &scope)?;
        let cpu = cpu.or(default_cpu).unwrap_or(false);
        let exact = exact.or(default_exact);
        if cpu && exact == Some(false) {
            return Err(Error::InvalidArgument(
                "cpu execution requires exact mode (cannot combine cpu: true with exact: false)".into(),
            ));
        }
        entry.device = if cpu { Device::Cpu } else { Device::Gpu };
        entry.exec_mode = if cpu || exact == Some(true) { ExecMode::Exact } else { ExecMode::Fast };
        let sparse = entry.serve.kv_config.dyadic_sparse.is_some();
        if !sparse && !entry.serve.kv_config.quant.is_some_and(|q| q.is_tq4()) {
            let bad_default = base_tq4_protect && !base.serve.kv_config.quant.is_some_and(|q| q.is_tq4());
            crate::kvcache::validate_tq4_protect_flag(own_tq4_protect || bad_default, entry.serve.kv_config.quant)?;
            entry.serve.kv_config.tq4_protect_boundaries = true;
        }
        let own_limits = ["image_min_tokens", "image_max_tokens"].iter().any(|k| item.get(k).is_some_and(|v| !v.is_null()));
        let own_wsp_routed = item.get("wsp_allow_routed_experts").is_some_and(|v| !v.is_null());
        let own_wsp_scales = ["wsp_scale", "wsp_loop_scale", "wsp_coda_scale", "wsp_mtp_scale"]
            .iter()
            .any(|k| item.get(k).is_some_and(|v| !v.is_null()));
        let path_str = opt_str(item, "path")?.ok_or_else(|| {
            Error::InvalidArgument(format!("models[{idx}] is missing required string \"path\""))
        })?;
        let p = PathBuf::from(&path_str);
        if let Some(fuse_path) = opt_str(item, "fuse_adapter")? {
            if fuse_path.is_empty() {
                return Err(Error::InvalidArgument(format!("models[{idx}]: \"fuse_adapter\" must not be empty")));
            }
            entry.serve.fuse_adapter = Some(PathBuf::from(fuse_path));
            entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::SPEC_K);
        }
        crate::offload::cli::validate_embed_cli(&entry.offload, !crate::filemap::map_weight_files(), cpu, entry.serve.fuse_adapter.is_some())
            .map_err(|msg| Error::InvalidArgument(msg.into()))?;
        if entry.serve.loop_guard.is_some() && crate::encoder::is_encoder_path(&p) {
            return Err(Error::InvalidArgument(format!(
                "models[{idx}]: {}", super::loop_guard::ENCODER_REFUSAL
            )));
        }
        let alias = opt_str(item, "alias")?.unwrap_or_else(|| default_alias_from_path(&p));
        if alias.is_empty() {
            return Err(Error::InvalidArgument(format!("models[{idx}] alias must not be empty")));
        }
        if !seen.insert(alias.clone()) {
            return Err(Error::InvalidArgument(format!("duplicate model alias {alias:?}")));
        }
        entry.alias = alias.clone();
        entry.serve.alias = alias;
        entry.path = Some(p);
        entry.serve.persist.kv_spill.scope_and_register_dir(&entry.alias, own_spill_dir, base_has_spill_dir, &mut seen_spill_dirs, idx)?;
        if let Some(mtp_path) = opt_str(item, "mtp_model")? {
            if mtp_path.is_empty() {
                return Err(Error::InvalidArgument(format!("models[{idx}]: \"mtp_model\" must not be empty")));
            }
            entry.serve.mtp_model = Some(PathBuf::from(mtp_path));
            entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::SPEC_K);
        }
        let mtp_p_min_set = |obj: &Json| obj.get("mtp_draft_p_min").is_some_and(|v| !v.is_null());
        validate_mtp_p_min(
            entry.serve.mtp_draft_k,
            mtp_p_min_set(item) || root.get("defaults").is_some_and(mtp_p_min_set),
        )
        .map_err(|msg| Error::InvalidArgument(msg.into()))?;
        if entry.mmproj.is_empty() {
            if own_limits {
                return Err(Error::InvalidArgument(format!("models[{idx}]: image_min_tokens / image_max_tokens need \"mmproj\"")));
            }
            // limits inherited from "defaults" only apply to models that have a projector
            entry.image_tokens = (None, None);
        } else {
            crate::mmproj::validate_image_token_limits(entry.image_tokens.0, entry.image_tokens.1)?;
        }
        if entry.wsp_patch.is_none() {
            if own_wsp_routed && entry.wsp_allow_routed_experts {
                return Err(Error::InvalidArgument(format!(
                    "models[{idx}]: \"wsp_allow_routed_experts\" requires \"wsp_patch\""
                )));
            }
            if own_wsp_scales {
                return Err(Error::InvalidArgument(format!(
                    "models[{idx}]: \"wsp_scale\" / \"wsp_loop_scale\" / \"wsp_coda_scale\" / \"wsp_mtp_scale\" require \"wsp_patch\""
                )));
            }
            // opt-ins inherited from "defaults" only apply to models that have a wsp_patch
            entry.wsp_allow_routed_experts = false;
            entry.wsp_scales = Default::default();
        } else if entry.wsp_scales.is_any_set() {
            let is_st = entry
                .wsp_patch
                .as_ref()
                .is_some_and(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors")));
            if !is_st {
                return Err(Error::InvalidArgument(
                    crate::wsp::WSP_SCALES_REQUIRE_SAFETENSORS_ERR.into(),
                ));
            }
        }
        let sidecar = entry.serve.draft_head.is_some();
        if entry.serve.mtp_model.is_some() {
            if entry.serve.mtp_draft_k == Some(0)
                || !entry.serve.lora.is_empty()
                || entry.draft_path.is_some()
                || sidecar
            {
                return Err(Error::InvalidArgument(format!(
                    "models[{idx}]: \"mtp_model\" cannot be combined with \"mtp_draft_k\": 0, \"lora\", \"draft_model\", or \"draft_head\""
                )));
            }
            if entry.serve.embeddings_only {
                return Err(Error::InvalidArgument(format!(
                    "models[{idx}]: \"embeddings\" cannot be combined with \"mtp_model\""
                )));
            }
        }
        if sidecar && (entry.draft_path.is_some() || entry.serve.mtp_draft_k.is_some_and(|k| k > 0)) {
            return Err(Error::InvalidArgument(format!("models[{idx}]: \"draft_head\" cannot be combined with \"mtp_draft_k\" (> 0) or \"draft_model\"")));
        }
        if sidecar && entry.serve.embeddings_only {
            return Err(Error::InvalidArgument(format!("models[{idx}]: \"embeddings\" cannot be combined with \"draft_head\"")));
        }
        if entry.serve.embeddings_only && entry.draft_path.is_some() {
            return Err(Error::InvalidArgument(format!(
                "models[{idx}]: \"embeddings\" cannot be combined with \"draft_model\""
            )));
        }
        if entry.serve.mtp_draft_k.is_some_and(|k| k > 0) && entry.draft_path.is_some() {
            return Err(Error::InvalidArgument(format!(
                "models[{idx}]: \"mtp_draft_k\" (> 0) cannot be combined with \"draft_model\" (choose one speculative decoder)"
            )));
        }
        super::fuse_adapter::validate_router_entry_conflicts(&entry, idx)?;
        if entry.serve.kv_config.sinks > 0 && entry.serve.kv_config.window.is_none() {
            return Err(Error::InvalidArgument(format!(
                "models[{idx}]: \"kv_sinks\" requires \"kv_window\""
            )));
        }
        let explicit = entry.serve.kv_config.quant.is_some_and(|q| q.is_tq4()) && (own_tq4_protect || base_tq4_protect);
        if explicit {
            entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::TQ4_BOUNDARIES);
        }
        if let Some(path) = entry.path.as_deref() {
            let explicit_attn = entry.serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN).then_some(entry.attn_impl);
            super::paged::validate_and_resolve_path_paged_kv_gemma4(path, &mut entry.serve)?;
            super::paged::validate_and_resolve_path_paged_kv_muse(path, &mut entry.serve, explicit_attn, entry.f32_residual)?;
            super::paged::validate_and_resolve_path_paged_kv_llama4(path, &mut entry.serve, entry.exec_mode, explicit_attn, entry.f32_residual)?;
            super::paged::validate_path_paged_kv_nemotron_h(
                path, &entry.serve, entry.exec_mode, entry.draft_path.is_some(), false, !entry.mmproj.is_empty(),
            )?;
        }
        validate_paged_kv_config(
            &entry.serve,
            entry.attn_impl,
            entry.exec_mode,
            entry.device,
            entry.draft_path.is_some(),
            false,
            !entry.mmproj.is_empty(),
        )?;
        crate::offload::cli::validate_kv_cli_flags(
            &entry.serve.kv_config,
            explicit || (sparse && (own_tq4_protect || base_tq4_protect)),
            entry.exec_mode == ExecMode::Exact || entry.device == Device::Cpu,
        ).map_err(|msg| Error::InvalidArgument(msg.into()))?;
        if sparse && entry.serve.embeddings_only {
            return Err(Error::InvalidArgument(crate::offload::cli::ERR_KV_SPARSE_EMBEDDINGS.into()));
        }
        entry.serve.validate()?;
        models.push(entry);
    }
    Ok(LoadedRouterFile { router, models })
}

/// Command-line flags that `rustymetal serve --models-config` applies on top of the file.
const MODELS_CONFIG_CLI_FLAGS: &[&str] = &[
    "--models-config",
    "--host",
    "-p",
    "--port",
    "--api-key",
    "--metrics",
    "--memory-budget",
    "--prefill-time-budget-ms",
    "--prefetch",
    "--no-mmap",
];

/// The `--models-config` model field a `rustymetal serve` flag corresponds to, if the file has one.
#[doc(hidden)]
fn models_config_field(flag: &str) -> Option<&'static str> {
    Some(match flag {
        "-m" | "--model" => "models[].path",
        "--alias" => "models[].alias",
        "-np" | "--slots" | "--parallel" => "slots",
        "-c" | "--ctx-size" => "ctx_size",
        "--prefill-chunk" => "prefill_chunk",
        "--coop-prefill-chunk" => "coop_prefill_chunk",
        "-n" | "--max-tokens" => "max_tokens",
        "--profile" => "profile",
        "--jinja" | "--no-jinja" => "jinja",
        "--chat-template" | "--chat-template-file" => "chat_template",
        "--chat-template-kwargs" => "chat_template_kwargs",
        "--reasoning-format" => "reasoning_format",
        "--reasoning-cache-policy" => "reasoning_cache_policy",
        "--sort-tools" => "sort_tools",
        "-md" | "--model-draft" | "--draft-model" => "draft_model",
        "--draft-head" => "draft_head",
        "--spec-max-ctx" => "spec_max_ctx",
        "-mm" | "--mmproj" => "mmproj",
        "--allow-mmproj-mismatch" => "allow_mmproj_mismatch",
        "--embeddings" | "--embedding" => "embeddings",
        "--loop-guard" => "loop_guard",
        "--loop-guard-close-ratio" => "loop_guard_close_ratio",
        "--effort-elasticity" => "effort_elasticity",
        "--effort-default" => "effort_default",
        "--pooling" => "pooling",
        "--image-min-tokens" => "image_min_tokens",
        "--image-max-tokens" => "image_max_tokens",
        "--kv-dtype" => "kv_dtype",
        "--kv-quant" => "kv_quant",
        "--kv-sparse-top-k" => "kv_sparse_top_k",
        "--kv-sparse-delta" => "kv_sparse_delta",
        "--kv-tq4-protect-boundaries" | "--no-kv-tq4-protect-boundaries" => "kv_tq4_protect_boundaries",
        "--kv-window" => "kv_window",
        "--kv-sinks" => "kv_sinks",
        "--paged-kv" => "paged_kv",
        "--kv-spill-dir" => "kv_spill_dir",
        "--kv-gpu-pages" => "kv_gpu_pages",
        "--kv-spill-kappa" => "kv_spill_kappa",
        "--spill-deterministic" | "--no-spill-deterministic" => "spill_deterministic",
        "--kv-spill-transcode-v2b" | "--no-kv-spill-transcode-v2b" => "kv_spill_transcode_v2b",
        "--attn" => "attn",
        "--matmul" => "matmul",
        "--fast" | "--exact" | "--t2" => "exact",
        "--no-tune-profile" | "--no-autotune" => "no_tune_profile",
        "--autotune" => "autotune",
        "--recalibrate" => "recalibrate",
        "--cpu" => "cpu",
        "--f32-residual" => "f32_residual",
        "--mtp" | "--no-mtp" => "mtp_draft_k",
        "--mtp-model" => "models[].mtp_model",
        "--mtp-p-min" => "mtp_draft_p_min",
        "--mtp-min-accept" => "mtp_min_accept",
        "--pruned-draft-head" => "pruned_draft_head",
        "--pruned-draft-head-table" => "pruned_draft_head_table",
        "--rewind-slots" => "rewind_slots",
        "--rewind-budget-mib" => "rewind_budget_mib",
        "--no-arch-sampling-defaults" => "arch_sampling_defaults",
        "--temp" | "--temperature" => "sampling_defaults.temperature",
        "--top-p" => "sampling_defaults.top_p",
        "--top-k" => "sampling_defaults.top_k",
        "--min-p" => "sampling_defaults.min_p",
        "--presence-penalty" | "--pres-penalty" => "sampling_defaults.presence_penalty",
        "--lora" | "--adapter" | "--lora-scaled" => "lora",
        "--fuse-adapter" => "models[].fuse_adapter",
        // Residency and TTL are standalone CLI options with no router-file field.
        "--vision-residency" | "--vision-idle-ttl" => return None,
        "--wsp-patch" => "wsp_patch",
        "--wsp-scale" => "wsp_scale",
        "--wsp-loop-scale" => "wsp_loop_scale",
        "--wsp-coda-scale" => "wsp_coda_scale",
        "--wsp-mtp-scale" => "wsp_mtp_scale",
        "--allow-routed-experts" => "wsp_allow_routed_experts",
        "--loop-passes" => "loop_passes",
        "--offload-embed" => "offload_embed",
        "--mem-budget" | "--mem-budget-mib" => "mem_budget",
        _ => return None,
    })
}

/// Refuse `rustymetal serve` command-line `flags` (names as typed, without `=value`) that
/// `--models-config` mode would not apply: only `--host`, `--port`, `--api-key`, `--metrics`,
/// `--memory-budget`, `--prefill-time-budget-ms`, `--prefetch` and `--no-mmap` override the file.
/// The error names each flag and its file field, if any.
pub fn check_models_config_cli_flags<'a>(flags: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let (mut seen, mut bad) = (Vec::new(), Vec::new());
    for flag in flags {
        if MODELS_CONFIG_CLI_FLAGS.contains(&flag) || seen.contains(&flag) {
            continue;
        }
        seen.push(flag);
        bad.push(match models_config_field(flag) {
            Some(field) if field.starts_with("models[]") => format!("{flag} (set \"{field}\" in the file)"),
            Some(field) => format!("{flag} (set \"{field}\" in the file, per model or under \"defaults\")"),
            None => format!("{flag} (no --models-config equivalent)"),
        });
    }
    if bad.is_empty() {
        return Ok(());
    }
    Err(Error::InvalidArgument(format!(
        "with --models-config only --host, --port, --api-key, --metrics, --memory-budget, --prefill-time-budget-ms, --prefetch and --no-mmap apply on the command line; \
         refusing {}",
        bad.join(", ")
    )))
}

/// A `-m` model spec: `[ALIAS=]PATH[,mmproj=PATH[,mmproj=PATH...]]` as `(alias, path, mmproj)`.
/// Repeated `,mmproj=` suffixes attach vision and/or audio projector GGUFs.
pub fn parse_model_spec(spec: &str) -> (Option<String>, String, Vec<String>) {
    let mut parts = spec.split(",mmproj=");
    let rest = parts.next().unwrap_or(spec);
    let mmproj: Vec<String> = parts
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .collect();
    match rest.split_once('=') {
        Some((a, p)) if !a.is_empty() && !p.is_empty() => (Some(a.to_string()), p.to_string(), mmproj),
        _ => (None, rest.to_string(), mmproj),
    }
}

fn default_alias_from_path(path: &Path) -> String {
    let raw = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("rustymetal");
    if let Some(pos) = raw.find("-00001-of-") {
        raw[..pos].to_string()
    } else {
        raw.to_string()
    }
}

fn apply_model_fields(
    entry: &mut ModelEntryConfig, obj: &Json, tq4_protect_explicit: &mut bool, scope: &str,
) -> Result<(Option<bool>, Option<bool>, json_io::LoopGuardFields)> {
    if let Some(v) = opt_usize(obj, "slots")? {
        entry.serve.slots = v;
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::SLOTS);
    }
    if let Some(v) = obj.get("offload_embed").filter(|x| !x.is_null()) {
        entry.offload.offload_embed = v.as_bool().ok_or_else(|| Error::InvalidArgument("offload_embed must be a bool".into()))?;
    }
    if let Some(v) = obj.get("mem_budget").filter(|x| !x.is_null()) {
        entry.offload.mem_budget_mib = Some(parse_model_mem_budget(v)?);
    }
    if let Some(v) = opt_usize(obj, "ctx_size")? {
        entry.serve.ctx_size = v;
    }
    if let Some(v) = opt_usize(obj, "prefill_chunk")? {
        entry.serve.prefill_chunk = v;
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::PREFILL_CHUNK);
    }
    if let Some(v) = opt_usize(obj, "coop_prefill_chunk")? {
        entry.serve.coop_prefill_chunk = Some(v);
    }
    if let Some(v) = opt_usize(obj, "max_tokens")? {
        entry.serve.default_max_tokens = v;
    }
    if let Some(v) = opt_usize(obj, "max_queue_depth")? {
        entry.max_queue_depth = v;
    }
    if let Some(v) = opt_usize(obj, "weight")? {
        entry.weight = u32::try_from(v.max(1)).unwrap_or(u32::MAX);
    }
    if let Some(v) = opt_bool(obj, "pinned")? {
        entry.pinned = v;
    }
    if let Some(v) = opt_bool(obj, "preload")? {
        entry.preload = v;
    }
    if let Some(v) = opt_bool(obj, "auto_load")? {
        entry.auto_load = Some(v);
    }
    if let Some(v) = opt_bool(obj, "jinja")? {
        entry.serve.jinja = v;
    }
    if let Some(v) = opt_str(obj, "reasoning_cache_policy")? {
        entry.serve.reasoning_cache_policy = v.parse()?;
    }
    if let Some(v) = opt_bool(obj, "sort_tools")? {
        entry.serve.sort_tools = v;
    }
    if let Some(v) = opt_str(obj, "chat_template")? {
        entry.serve.chat_template = Some(v);
    }
    if let Some(v) = opt_str(obj, "chat_template_kwargs")? {
        entry.serve.chat_template_kwargs = Some(v);
    }
    if let Some(v) = opt_str(obj, "draft_head")? {
        entry.serve.draft_head = Some(PathBuf::from(v));
    }
    if let Some(v) = opt_usize(obj, "spec_max_ctx")? {
        entry.serve.spec.max_ctx = v;
    }
    if let Some(v) = opt_usize(obj, "spec_max_slots")? {
        entry.serve.spec.max_slots = v;
    }
    if let Some(v) = opt_str(obj, "draft_model")? {
        entry.draft_path = Some(PathBuf::from(v));
    }
    if let Some(v) = opt_str(obj, "wsp_patch")? {
        entry.wsp_patch = Some(PathBuf::from(v));
    }
    if let Some(v) = opt_bool(obj, "wsp_allow_routed_experts")? {
        entry.wsp_allow_routed_experts = v;
    }
    if let Some(mm) = obj.get("mmproj").filter(|v| !v.is_null()) {
        if let Some(s) = mm.as_str() {
            entry.mmproj = vec![PathBuf::from(s)];
        } else if let Some(arr) = mm.as_array() {
            let mut list = Vec::with_capacity(arr.len());
            for (i, elem) in arr.iter().enumerate() {
                let s = elem.as_str().ok_or_else(|| {
                    Error::InvalidArgument(format!("\"mmproj\"[{i}] must be a string"))
                })?;
                list.push(PathBuf::from(s));
            }
            entry.mmproj = list;
        } else {
            return Err(Error::InvalidArgument("\"mmproj\" must be a string or array of strings".into()));
        }
    }
    if let Some(v) = opt_bool(obj, "allow_mmproj_mismatch")? {
        entry.allow_mmproj_mismatch = v;
    }
    if let Some(v) = opt_bool(obj, "embeddings")? {
        entry.serve.embeddings_only = v;
    }
    let guard = json_io::LoopGuardFields::read(obj.get("loop_guard"), obj.get("loop_guard_close_ratio"),
        obj.get("effort_elasticity"), obj.get("effort_default"))
        .map_err(|message| Error::InvalidArgument(format!("{scope}: {message}")))?;
    if let Some(v) = opt_str(obj, "pooling")? {
        entry.serve.default_pooling = if v.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(crate::bert::Pooling::parse(&v)?)
        };
    }
    if let Some(v) = opt_usize(obj, "image_min_tokens")? {
        entry.image_tokens.0 = Some(v);
    }
    if let Some(v) = opt_usize(obj, "image_max_tokens")? {
        entry.image_tokens.1 = Some(v);
    }
    if let Some(v) = opt_str(obj, "profile")? {
        entry.serve.profile = ServeProfile::parse(&v)?;
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::PROFILE);
    }
    if let Some(v) = opt_str(obj, "reasoning_format")? {
        entry.serve.reasoning_split = match v.as_str() {
            "deepseek" | "auto" => true,
            "none" => false,
            _ => return Err(Error::InvalidArgument(format!("invalid reasoning_format {v:?}"))),
        };
    }
    if let Some(v) = opt_str(obj, "kv_dtype")? {
        entry.serve.kv_config.store_dtype = crate::kvcache::parse_kv_dtype(&v)?;
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT.union(ExplicitServeOverrides::KV_QUANT_EXPLICIT));
    }
    if let Some(v) = opt_str(obj, "kv_quant")? {
        entry.serve.kv_config.quant = crate::kvcache::parse_kv_quant(&v)?;
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT.union(ExplicitServeOverrides::KV_QUANT_EXPLICIT));
    }
    if obj.get("kv_sparse_top_k").is_some() {
        use crate::offload::cli::ERR_KV_SPARSE_TOP_K;
        let top_k = opt_usize(obj, "kv_sparse_top_k")
            .map_err(|_| Error::InvalidArgument(ERR_KV_SPARSE_TOP_K.into()))?;
        let prev_delta = entry.serve.kv_config.dyadic_sparse.map(|s| s.delta_mode());
        entry.serve.kv_config.dyadic_sparse = match top_k {
            Some(0) => return Err(Error::InvalidArgument(ERR_KV_SPARSE_TOP_K.into())),
            Some(n) => Some(match prev_delta {
                Some(d) => crate::kvcache::DyadicSparseConfig::new(n).with_delta_mode(d),
                None => crate::kvcache::DyadicSparseConfig::new(n),
            }),
            None => {
                entry.serve.explicit_tune_overrides.remove(ExplicitServeOverrides::KV_SPARSE_DELTA);
                None
            }
        };
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT.union(ExplicitServeOverrides::KV_SPARSE_TOP_K));
    }
    if let Some(v) = opt_str(obj, "kv_sparse_delta")? {
        let mode = crate::offload::cli::parse_kv_sparse_delta(&v)
            .map_err(|msg| Error::InvalidArgument(msg.into()))?;
        let sparse = entry.serve.kv_config.dyadic_sparse.ok_or_else(|| {
            Error::InvalidArgument(crate::offload::cli::ERR_KV_SPARSE_DELTA_REQUIRES_TOP_K.into())
        })?;
        entry.serve.kv_config.dyadic_sparse = Some(sparse.with_delta_mode(mode));
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_SPARSE_DELTA);
    }
    if let Some(v) = opt_bool(obj, "kv_tq4_protect_boundaries")? {
        entry.serve.kv_config.tq4_protect_boundaries = v;
        *tq4_protect_explicit = true;
    }
    if let Some(v) = opt_usize(obj, "kv_window")? {
        entry.serve.kv_config.window = Some(v);
    }
    if let Some(v) = opt_usize(obj, "kv_sinks")? {
        entry.serve.kv_config.sinks = v;
    }
    if let Some(v) = opt_bool(obj, "paged_kv")? {
        entry.serve.paged_kv = v;
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::PAGED_KV);
    }
    if let Some(v) = opt_str(obj, "kv_spill_dir")? { entry.serve.persist.kv_spill.spill_dir = Some(PathBuf::from(v)); entry.serve.persist.kv_spill.explicit = true; }
    if let Some(v) = opt_usize(obj, "kv_gpu_pages")? { entry.serve.persist.kv_spill.gpu_pages = Some(v); entry.serve.persist.kv_spill.explicit = true; }
    if let Some(v) = opt_usize(obj, "kv_spill_kappa")? { entry.serve.persist.kv_spill.kappa = v; entry.serve.persist.kv_spill.explicit = true; }
    if let Some(v) = opt_bool(obj, "spill_deterministic")? { entry.serve.persist.kv_spill.deterministic = v; entry.serve.persist.kv_spill.explicit = true; }
    if let Some(v) = opt_bool(obj, "kv_spill_transcode_v2b")? { entry.serve.persist.kv_spill.transcode_v2b = v; entry.serve.persist.kv_spill.explicit = true; }
    if let Some(v) = opt_str(obj, "attn")? {
        if v == "auto" {
            entry.serve.explicit_tune_overrides.remove(ExplicitServeOverrides::ATTN);
            entry.attn_impl = AttnImpl::Exact;
        } else {
            entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::ATTN);
            entry.attn_impl = match v.as_str() {
                "exact" => AttnImpl::Exact,
                "flash" => AttnImpl::Flash,
                _ => return Err(Error::InvalidArgument(format!("invalid attn {v:?}"))),
            };
        }
    }
    if let Some(v) = opt_str(obj, "matmul")? {
        entry.matmul_impl = match v.as_str() {
            "exact" => MatmulImpl::Exact,
            "split-k" => MatmulImpl::SplitK,
            _ => return Err(Error::InvalidArgument(format!("invalid matmul {v:?}"))),
        };
    }
    let exact = opt_bool(obj, "exact")?;
    if let Some(v) = opt_bool(obj, "no_tune_profile")? {
        entry.serve.no_tune_profile = v;
    }
    if let Some(v) = opt_bool(obj, "autotune")? {
        entry.serve.autotune = v;
    }
    if let Some(v) = opt_bool(obj, "recalibrate")? {
        entry.serve.recalibrate = v;
    }
    let cpu = opt_bool(obj, "cpu")?;
    if let Some(v) = opt_bool(obj, "f32_residual")? {
        entry.f32_residual = v;
    }
    if let Some(v) = opt_usize(obj, "loop_passes")? {
        entry.serve.loop_passes = Some(v);
    }
    if let Some(v) = opt_usize(obj, "mtp_draft_k")? {
        entry.serve.mtp_draft_k = Some(v);
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::SPEC_K);
    }
    if let Some(v) = opt_f32(obj, "mtp_draft_p_min")? {
        entry.serve.mtp_draft_p_min = v;
    }
    if let Some(v) = opt_f32(obj, "mtp_min_accept")? {
        entry.serve.mtp_min_accept = v;
    }
    if let Some(raw) = obj.get("pruned_draft_head").filter(|v| !v.is_null()) {
        let s = if let Some(s) = raw.as_str() {
            s.to_string()
        } else if let Some(u) = raw.as_u64() {
            u.to_string()
        } else if let Some(f) = raw.as_f64() {
            f.to_string()
        } else if let Some(b) = raw.as_bool() {
            b.to_string()
        } else {
            return Err(Error::InvalidArgument(format!(
                "serve: --pruned-draft-head must be off, 256, 512, or auto, got \"{raw:?}\""
            )));
        };
        entry.serve.pruned_draft_head = parse_pruned_draft_head(&s)?;
        entry.serve.explicit_tune_overrides.insert(ExplicitServeOverrides::PRUNED_DRAFT_HEAD);
    }
    if let Some(v) = opt_str(obj, "pruned_draft_head_table")? {
        entry.serve.pruned_draft_head_table = Some(PathBuf::from(v));
    }
    if let Some(v) = opt_usize(obj, "rewind_slots")? {
        entry.serve.rewind_slots = Some(v);
    }
    if let Some(v) = opt_u64(obj, "rewind_budget_mib")? {
        entry.serve.rewind_budget_mib = Some(v);
    }
    if let Some(v) = opt_bool(obj, "arch_sampling_defaults")? {
        entry.serve.arch_sampling_defaults = v;
    }
    if let Some(sd) = obj.get("sampling_defaults").filter(|v| !v.is_null()) {
        super::sampling::apply_models_config_sampling_defaults(&mut entry.serve.sampling_defaults, sd)?;
    }
    if let Some(arr) = obj.get("lora").and_then(Json::as_array) {
        entry.serve.lora = json_io::parse_lora_specs(arr)?;
    }
    if let Some(v) = obj.get("wsp_scale").filter(|v| !v.is_null()) {
        entry.wsp_scales.scale = Some(parse_wsp_scale_json(v, "wsp-scale")?);
    }
    if let Some(v) = obj.get("wsp_loop_scale").filter(|v| !v.is_null()) {
        entry.wsp_scales.loop_scale = Some(parse_wsp_scale_json(v, "wsp-loop-scale")?);
    }
    if let Some(v) = obj.get("wsp_coda_scale").filter(|v| !v.is_null()) {
        entry.wsp_scales.coda_scale = Some(parse_wsp_scale_json(v, "wsp-coda-scale")?);
    }
    if let Some(v) = obj.get("wsp_mtp_scale").filter(|v| !v.is_null()) {
        entry.wsp_scales.mtp_scale = Some(parse_wsp_scale_json(v, "wsp-mtp-scale")?);
    }
    Ok((cpu, exact, guard))
}

#[cfg(test)]
mod tests;
