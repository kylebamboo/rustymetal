//! Load-time PEFT / Unsloth / rustymetal LoRA / DoRA adapter fusion for `rustymetal serve`
//! (`--fuse-adapter DIR` and router `"models[].fuse_adapter"`).
//!
//! Performs `< 5 ms` pre-load fail-closed validation (reusing `extent::{verify_no_symlink_dir,
//! open_nofollow_regular}` + `O_NOFOLLOW | O_NONBLOCK | O_DIRECTORY | O_CLOEXEC` with zero
//! `unsafe`, bidirectional encoder refusal, header-only quantized HF/GGUF refusal, and CLI/router
//! conflict checks), executes `LoraAdapter::load_into` + `merge_attached(model, None)` with
//! `LoraAdapter::detach_from` rollback on merge error, computes a domain-separated content SHA-256
//! summary for `GET /props`, and folds `;fuse_adapter=<sha256_16>` into `PersistConfig.model_id`.

#![forbid(unsafe_code)]

use super::ServeConfig;
use super::chat::json_quote;
use super::router::ModelEntryConfig;
use crate::extent::{open_nofollow_regular, verify_no_symlink_dir};
use crate::json::{self, Json};
use crate::lora::{CONFIG_FILE, LoraAdapter, WEIGHTS_FILE};
use crate::nn::LlamaModel;
use crate::offload::OffloadMode;
use crate::sha256::Sha256;
use crate::wsp::WspPatchKind;
use crate::{Device, Error, Result};
use kernels::metal::sys::{ERRNO_ELOOP, O_CLOEXEC, O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read as _, Seek as _, SeekFrom};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::Path;

/// Maximum accepted `adapter_config.json` byte size (`16 MiB`).
pub const MAX_ADAPTER_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

/// Verbatim refusal for `wsp-lowrank-edit-v1` combined with `--fuse-adapter`.
pub(crate) const FUSE_WSP_LOWRANK_ERR: &str =
    "serve: wsp-lowrank-edit-v1 --wsp-patch cannot be combined with --fuse-adapter in this build";

/// Verbatim refusal for `--fuse-adapter` on a bidirectional encoder checkpoint.
pub const FUSE_ENCODER_ERR: &str =
    "--fuse-adapter does not apply to a bidirectional encoder model";

/// Verbatim refusal for `--fuse-adapter` combined with `--autotune` or `--recalibrate`.
pub const FUSE_AUTOTUNE_ERR: &str =
    "--fuse-adapter cannot be combined with --autotune or --recalibrate";

/// Verbatim refusal for `--fuse-adapter` combined with `--draft-head`.
pub const FUSE_DRAFT_HEAD_ERR: &str =
    "--fuse-adapter cannot be combined with --draft-head";

/// Verified metadata and domain-separated content digest for a load-time fused PEFT adapter,
/// exposed optionally on `GET /props` (`"fused_adapter"`) and folded into `PersistConfig.model_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedAdapterSummary {
    pub path: String,
    pub peft_type: String,
    pub sha256: String,
    pub has_modules_to_save: bool,
    /// `fuse_adapter=<sha256[..16]>` KV persistence cache-invalidation tag.
    pub fingerprint_tag: String,
}

fn open_adapter_dir_nofollow(dir: &Path) -> Result<()> {
    let sm = std::fs::symlink_metadata(dir)
        .map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", dir.display())))?;
    if sm.file_type().is_symlink() {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-directory '{}'",
            dir.display()
        )));
    }
    if sm.file_type().is_file() {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter expects a PEFT adapter directory ({CONFIG_FILE} + {WEIGHTS_FILE}), got file '{}' (use --lora for GGUF LoRA files)",
            dir.display()
        )));
    }
    if !sm.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-directory '{}'",
            dir.display()
        )));
    }
    verify_no_symlink_dir(dir).map_err(|e| match e {
        Error::InvalidArgument(_) => Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-directory '{}'",
            dir.display()
        )),
        Error::Io(msg) => Error::Io(msg.replace("extent: ", "--fuse-adapter: ")),
        other => other,
    })?;
    let dir_f = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK | O_DIRECTORY | O_CLOEXEC)
        .open(dir)
        .map_err(|e| {
            if e.raw_os_error() == Some(ERRNO_ELOOP) || e.kind() == ErrorKind::NotADirectory {
                Error::InvalidArgument(format!(
                    "--fuse-adapter: refusing symlink or non-directory '{}'",
                    dir.display()
                ))
            } else {
                Error::Io(format!("--fuse-adapter: '{}': {e}", dir.display()))
            }
        })?;
    let dir_meta = dir_f
        .metadata()
        .map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", dir.display())))?;
    if !dir_meta.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-directory '{}'",
            dir.display()
        )));
    }
    Ok(())
}

/// Open a required regular file inside a verified adapter directory via
/// [`open_nofollow_regular`], preserving exact §2 pinned error strings.
fn open_adapter_regular_file(dir: &Path, file_name: &str) -> Result<File> {
    let path = dir.join(file_name);
    if let Err(e) = std::fs::symlink_metadata(&path)
        && e.kind() == ErrorKind::NotFound
    {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: missing {file_name} in '{}'",
            dir.display()
        )));
    }
    open_nofollow_regular(&path).map_err(|e| match e {
        Error::InvalidArgument(_) => Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-regular file '{}'",
            path.display()
        )),
        Error::Io(msg) if msg.contains("No such file") => Error::InvalidArgument(format!(
            "--fuse-adapter: missing {file_name} in '{}'",
            dir.display()
        )),
        Error::Io(msg) => Error::Io(msg.replace("extent: ", "--fuse-adapter: ")),
        other => other,
    })
}

fn validate_adapter_dir_files(dir: &Path) -> Result<(Vec<u8>, Json, File)> {
    open_adapter_dir_nofollow(dir)?;
    let cfg_path = dir.join(CONFIG_FILE);
    let cfg_f = open_adapter_regular_file(dir, CONFIG_FILE)?;
    let cfg_len = cfg_f
        .metadata()
        .map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", cfg_path.display())))?
        .len();
    if cfg_len > MAX_ADAPTER_CONFIG_BYTES {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: {CONFIG_FILE} in '{}' exceeds {MAX_ADAPTER_CONFIG_BYTES} bytes ({cfg_len} bytes)",
            dir.display()
        )));
    }
    let mut cfg_bytes = Vec::with_capacity(usize::try_from(cfg_len).unwrap_or(4096).min(64 * 1024));
    cfg_f
        .take(MAX_ADAPTER_CONFIG_BYTES.saturating_add(1))
        .read_to_end(&mut cfg_bytes)
        .map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", cfg_path.display())))?;
    if cfg_bytes.len() as u64 > MAX_ADAPTER_CONFIG_BYTES {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: {CONFIG_FILE} in '{}' exceeds {MAX_ADAPTER_CONFIG_BYTES} bytes",
            dir.display()
        )));
    }
    let parsed = json::parse_bytes(&cfg_bytes)
        .map_err(|e| Error::Format(format!("--fuse-adapter: invalid '{}': {e}", cfg_path.display())))?;
    if parsed.as_object().is_none() {
        return Err(Error::Format(format!(
            "--fuse-adapter: invalid '{}': expected a JSON object",
            cfg_path.display()
        )));
    }

    let weights_path = dir.join(WEIGHTS_FILE);
    let mut weights_f = open_adapter_regular_file(dir, WEIGHTS_FILE)?;
    let _hdr = crate::safetensors::parse_header_from_fd(&mut weights_f, &weights_path)?;
    Ok((cfg_bytes, parsed, weights_f))
}

/// Safe `< 5 ms` pre-load hygiene check for a PEFT adapter directory:
/// - rejects regular files (e.g. `.gguf`), symlinks, and non-directories;
/// - opens `adapter_config.json` (`<= 16 MiB`, valid JSON object) and `adapter_model.safetensors`
///   (header-only validation on the opened `O_NOFOLLOW` FD).
pub fn precheck_fuse_adapter_dir(dir: &Path) -> Result<()> {
    let _ = validate_adapter_dir_files(dir)?;
    Ok(())
}

/// Compute the domain-separated content SHA-256 and [`FusedAdapterSummary`] for `dir`:
/// `SHA256("rustymetal.fuse_adapter/1\0" || len_le64(cfg) || cfg || len_le64(st) || st)`.
pub fn compute_fused_adapter_summary(dir: &Path) -> Result<FusedAdapterSummary> {
    let (cfg_bytes, parsed, mut weights_f) = validate_adapter_dir_files(dir)?;
    let weights_path = dir.join(WEIGHTS_FILE);
    let st_len = weights_f
        .metadata()
        .map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", weights_path.display())))?
        .len();
    weights_f
        .seek(SeekFrom::Start(0))
        .map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", weights_path.display())))?;
    let mut h = Sha256::new();
    h.update(b"rustymetal.fuse_adapter/1\0");
    h.update_u64_le(cfg_bytes.len() as u64);
    h.update(&cfg_bytes);
    h.update_u64_le(st_len);
    let read_len = h
        .update_reader(&mut weights_f)
        .map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", weights_path.display())))?;
    if read_len != st_len {
        return Err(Error::Io(format!(
            "--fuse-adapter: '{}': size changed during read ({read_len} != {st_len})",
            weights_path.display()
        )));
    }
    let sha256 = h.finalize_hex();
    let peft_type = parsed
        .get("peft_type")
        .and_then(Json::as_str)
        .unwrap_or("LORA")
        .to_string();
    let has_modules_to_save = parsed
        .get("modules_to_save")
        .and_then(Json::as_array)
        .is_some_and(|a| !a.is_empty());
    let fingerprint_tag = format!("fuse_adapter={}", &sha256[..16]);
    Ok(FusedAdapterSummary {
        path: dir.display().to_string(),
        peft_type,
        sha256,
        has_modules_to_save,
        fingerprint_tag,
    })
}

fn config_declares_quant(j: &Json) -> bool {
    let has_q = |o: &Json| {
        o.get("quantization").is_some_and(|v| !v.is_null())
            || o.get("quantization_config").is_some_and(|v| !v.is_null())
    };
    has_q(j) || j.get("text_config").is_some_and(has_q)
}

fn is_inkling2_config(root: &Json) -> bool {
    let mt = |j: &Json| {
        j.get("model_type")
            .and_then(Json::as_str)
            .is_some_and(|m| m == "inkling2" || m.starts_with("inkling2_"))
    };
    let arch = |j: &Json| {
        j.get("architectures")
            .and_then(Json::as_array)
            .is_some_and(|a| a.iter().filter_map(Json::as_str).any(|s| s.starts_with("Inkling2")))
    };
    mt(root) || arch(root) || root.get("text_config").is_some_and(|t| mt(t) || arch(t))
}

fn hf_dir_is_quantized(dir: &Path) -> bool {
    if dir.join("hf_quant_config.json").is_file() {
        return true;
    }
    let Ok(raw) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(j) = json::parse_bytes(&raw) else {
        return false;
    };
    if config_declares_quant(&j) {
        return true;
    }
    if is_inkling2_config(&j)
        && let Ok(rd) = std::fs::read_dir(dir)
    {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors")
                && let Ok((_, tensors, _)) = crate::safetensors::parse_header_from_file(&p)
                && tensors.iter().any(|t| {
                    !t.name.starts_with("model.visual.")
                        && !t.name.starts_with("mtp.")
                        && matches!(t.dtype.as_str(), "U8" | "F8_E4M3")
                })
            {
                return true;
            }
        }
    }
    false
}

fn is_core_gguf_tensor(name: &str, block_count: Option<u64>) -> bool {
    if name.starts_with("v.")
        || name.starts_with("mm.")
        || name.starts_with("a.")
        || name.starts_with("visual.")
        || name.starts_with("mtp.")
        || name.starts_with("nextn.")
    {
        return false;
    }
    if let Some(rest) = name.strip_prefix("blk.")
        && let Some((idx_str, _)) = rest.split_once('.')
        && let Ok(idx) = idx_str.parse::<u64>()
        && let Some(bc) = block_count
        && idx >= bc
    {
        return false;
    }
    true
}

/// `< 5 ms` pre-load base-model check for `--fuse-adapter`: refuses bidirectional encoders,
/// quantized/mixed HF safetensors directories, and quantized GGUF checkpoints (header-only,
/// preserving dense BF16/F16/F32 GGUFs including Qwen4).
pub fn precheck_fuse_base_path(model_path: &Path) -> Result<()> {
    if !model_path.exists() {
        return Ok(());
    }
    if crate::encoder::is_encoder_path(model_path) {
        return Err(Error::InvalidArgument(FUSE_ENCODER_ERR.into()));
    }
    if model_path.is_dir() {
        if hf_dir_is_quantized(model_path) {
            return Err(Error::Unsupported(format!(
                "LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model ({} is quantised)",
                model_path.display()
            )));
        }
        return Ok(());
    }
    if model_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && model_path.is_file() {
        let g = crate::gguf::Gguf::open_header_only(model_path, Device::Cpu)?;
        let block_count = g
            .get("general.architecture")
            .and_then(crate::gguf::Value::as_str)
            .and_then(|arch| g.get(&format!("{arch}.block_count")))
            .and_then(crate::gguf::Value::as_u64);
        if let Some(t) = g
            .tensors()
            .iter()
            .find(|t| is_core_gguf_tensor(&t.name, block_count) && t.ty.dtype().is_none())
        {
            return Err(Error::Unsupported(format!(
                "LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model ({} is {:?})",
                t.name, t.ty
            )));
        }
    }
    Ok(())
}

/// Pre-bind / pre-load validation for single-model `rustymetal serve --fuse-adapter DIR`.
pub fn precheck_single_model_fuse(
    cfg: &ServeConfig,
    model_path: &Path,
    f32_residual: bool,
    offload_mode: OffloadMode,
    wsp_patch: Option<&Path>,
) -> Result<()> {
    let Some(dir) = cfg.fuse_adapter.as_deref() else {
        return Ok(());
    };
    if !cfg.lora.is_empty() || cfg.lora_init_without_apply {
        return Err(Error::InvalidArgument(
            "--fuse-adapter cannot be combined with --lora, --adapter, --lora-scaled, or --lora-init-without-apply (fuse merges one adapter into the weights at load); drop one of them".into(),
        ));
    }
    if cfg.mtp_draft_k.is_some_and(|k| k > 0) {
        return Err(Error::InvalidArgument(
            "--mtp cannot be combined with --fuse-adapter (MTP decoding does not run with a LoRA adapter); drop one of them".into(),
        ));
    }
    if cfg.draft_head.is_some() {
        return Err(Error::InvalidArgument(FUSE_DRAFT_HEAD_ERR.into()));
    }
    if cfg.autotune || cfg.recalibrate {
        return Err(Error::InvalidArgument(FUSE_AUTOTUNE_ERR.into()));
    }
    if f32_residual {
        return Err(Error::InvalidArgument(
            "--fuse-adapter cannot be combined with --f32-residual (LoRA merge is not supported on --f32-residual models)".into(),
        ));
    }
    if matches!(offload_mode, OffloadMode::Moe | OffloadMode::Layer) {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter cannot be combined with --offload {} (streaming offload is incompatible with dense adapter fusion)",
            offload_mode.as_str()
        )));
    }
    if let Some(wp) = wsp_patch
        && wp.is_file()
        && WspPatchKind::detect(wp)? == WspPatchKind::LowRankEditV1
    {
        return Err(Error::InvalidArgument(FUSE_WSP_LOWRANK_ERR.into()));
    }
    precheck_fuse_base_path(model_path)?;
    precheck_fuse_adapter_dir(dir)
}

/// Per-model `--models-config` conflict validation for `"models[].fuse_adapter"`.
pub(crate) fn validate_router_entry_conflicts(entry: &ModelEntryConfig, idx: usize) -> Result<()> {
    if entry.serve.fuse_adapter.is_none() {
        return Ok(());
    }
    if !entry.serve.lora.is_empty() || entry.serve.lora_init_without_apply {
        return Err(Error::InvalidArgument(format!(
            "models[{idx}]: \"fuse_adapter\" cannot be combined with \"lora\""
        )));
    }
    if entry.serve.mtp_draft_k.is_some_and(|k| k > 0) || entry.serve.mtp_model.is_some() {
        return Err(Error::InvalidArgument(format!(
            "models[{idx}]: \"fuse_adapter\" cannot be combined with \"mtp_draft_k\" (> 0) or \"mtp_model\""
        )));
    }
    if entry.serve.draft_head.is_some() {
        return Err(Error::InvalidArgument(format!(
            "models[{idx}]: \"fuse_adapter\" cannot be combined with \"draft_head\""
        )));
    }
    if entry.serve.autotune || entry.serve.recalibrate {
        return Err(Error::InvalidArgument(format!(
            "models[{idx}]: \"fuse_adapter\" cannot be combined with \"autotune\" or \"recalibrate\""
        )));
    }
    if entry.f32_residual {
        return Err(Error::InvalidArgument(format!(
            "models[{idx}]: \"fuse_adapter\" cannot be combined with \"f32_residual\""
        )));
    }
    if let Some(wp) = entry.wsp_patch.as_deref()
        && wp.is_file()
        && WspPatchKind::detect(wp).ok() == Some(WspPatchKind::LowRankEditV1)
    {
        return Err(Error::InvalidArgument(FUSE_WSP_LOWRANK_ERR.into()));
    }
    Ok(())
}

/// Per-entry pre-load validation used by router startup, `estimate_model_bytes`, and lazy `POST /models/load`.
pub(crate) fn precheck_entry_fuse(entry: &ModelEntryConfig, model_path: &Path) -> Result<()> {
    let Some(dir) = entry.serve.fuse_adapter.as_deref() else {
        return Ok(());
    };
    if entry.serve.draft_head.is_some() {
        return Err(Error::InvalidArgument(FUSE_DRAFT_HEAD_ERR.into()));
    }
    if entry.serve.autotune || entry.serve.recalibrate {
        return Err(Error::InvalidArgument(FUSE_AUTOTUNE_ERR.into()));
    }
    if let Some(wp) = entry.wsp_patch.as_deref()
        && wp.is_file()
        && WspPatchKind::detect(wp)? == WspPatchKind::LowRankEditV1
    {
        return Err(Error::InvalidArgument(FUSE_WSP_LOWRANK_ERR.into()));
    }
    precheck_fuse_base_path(model_path)?;
    precheck_fuse_adapter_dir(dir)
}

/// Validate `fuse_adapter` on every router `models[]` entry at startup (including `preload: false`).
pub fn validate_router_fuse_startup(entries: &[ModelEntryConfig]) -> Result<()> {
    for entry in entries {
        if let Some(path) = entry.path.as_deref() {
            precheck_entry_fuse(entry, path)?;
        } else if let Some(dir) = entry.serve.fuse_adapter.as_deref() {
            precheck_fuse_adapter_dir(dir)?;
        }
    }
    Ok(())
}

/// Fold `;fuse_adapter=<sha256[..16]>` into `PersistConfig.model_id` (idempotent).
pub fn fold_fuse_adapter_identity(model_id: &mut String, summary: Option<&FusedAdapterSummary>) {
    let Some(s) = summary else {
        return;
    };
    let tag = format!(";{}", s.fingerprint_tag);
    if !model_id.contains(&tag) {
        model_id.push_str(&tag);
    }
}

/// Format optional `,"fused_adapter":{...}` suffix for `GET /props` (empty when `None` for
/// byte-exact un-fused `/props`).
pub fn format_props_fuse_suffix(summary: Option<&FusedAdapterSummary>) -> String {
    let Some(s) = summary else {
        return String::new();
    };
    format!(
        ",\"fused_adapter\":{{\"path\":{},\"peft_type\":{},\"sha256\":{},\"has_modules_to_save\":{}}}",
        json_quote(&s.path),
        json_quote(&s.peft_type),
        json_quote(&s.sha256),
        s.has_modules_to_save
    )
}

/// Load a PEFT/Unsloth/rustymetal adapter directory into `model`, merge it into the dense float
/// base weights in native dtype (`model.adapter` left `None`), restoring `modules_to_save` via
/// [`LoraAdapter::detach_from`] on merge error, and return its [`FusedAdapterSummary`].
pub fn apply_fuse_adapter(model: &mut LlamaModel, dir: &Path) -> Result<FusedAdapterSummary> {
    let summary = compute_fused_adapter_summary(dir)?;
    LoraAdapter::load_into(dir, model)?;
    if let Err(err) = LoraAdapter::merge_attached(model, None) {
        let _ = LoraAdapter::detach_from(model);
        return Err(err);
    }
    Ok(summary)
}
