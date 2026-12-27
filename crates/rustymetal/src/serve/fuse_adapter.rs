//! Load-time PEFT / Unsloth / rustymetal LoRA / DoRA adapter fusion for `rustymetal serve`
//! (`--fuse-adapter DIR` and router `"models[].fuse_adapter"`).
//!
//! Performs `< 5 ms` pre-load fail-closed validation (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`
//! directory & file hygiene, bidirectional encoder refusal, header-only quantized HF/GGUF refusal,
//! and CLI/router conflict checks), executes `LoraAdapter::load_into` + `merge_attached(model, None)`
//! with `detach_from` rollback on merge error, and folds deterministic KV persistence identity into
//! `PersistConfig.model_id`.

#![forbid(unsafe_code)]

use super::ServeConfig;
use super::router::ModelEntryConfig;
use super::slot_store;
use crate::json::{self, Json};
use crate::lora::{CONFIG_FILE, LoraAdapter, WEIGHTS_FILE};
use crate::nn::LlamaModel;
use crate::offload::OffloadMode;
use crate::wsp::WspPatchKind;
use crate::{Device, Error, Result};
use kernels::metal::sys::{ERRNO_ELOOP, O_CLOEXEC, O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read as _};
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

/// Open a required regular file inside a verified adapter directory using `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`
/// and post-open `fstat` verification.
fn open_adapter_regular_file(dir: &Path, file_name: &str) -> Result<File> {
    let path = dir.join(file_name);
    let sm = std::fs::symlink_metadata(&path).map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            Error::InvalidArgument(format!("--fuse-adapter: missing {file_name} in '{}'", dir.display()))
        } else {
            Error::Io(format!("--fuse-adapter: '{}': {e}", path.display()))
        }
    })?;
    if sm.file_type().is_symlink() || !sm.file_type().is_file() {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-regular file '{}'",
            path.display()
        )));
    }
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        .open(&path)
        .map_err(|e| {
            if e.raw_os_error() == Some(ERRNO_ELOOP) {
                Error::InvalidArgument(format!(
                    "--fuse-adapter: refusing symlink or non-regular file '{}'",
                    path.display()
                ))
            } else if e.kind() == ErrorKind::NotFound {
                Error::InvalidArgument(format!("--fuse-adapter: missing {file_name} in '{}'", dir.display()))
            } else {
                Error::Io(format!("--fuse-adapter: '{}': {e}", path.display()))
            }
        })?;
    let fm = f.metadata().map_err(|e| Error::Io(format!("--fuse-adapter: '{}': {e}", path.display())))?;
    if !fm.is_file() {
        return Err(Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-regular file '{}'",
            path.display()
        )));
    }
    Ok(f)
}

/// Safe `< 5 ms` pre-load hygiene check for a PEFT adapter directory:
/// - rejects regular files (e.g. `.gguf`), symlinks, and non-directories (`O_NOFOLLOW | O_NONBLOCK | O_DIRECTORY | O_CLOEXEC`);
/// - opens `adapter_config.json` (`<= 16 MiB`, valid JSON object) and `adapter_model.safetensors`
///   (valid safetensors header) with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat`.
pub fn precheck_fuse_adapter_dir(dir: &Path) -> Result<()> {
    let sm = std::fs::symlink_metadata(dir).map_err(|e| {
        Error::Io(format!("--fuse-adapter: '{}': {e}", dir.display()))
    })?;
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
    Ok(())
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

/// Per-entry pre-load validation used by router startup and lazy `POST /models/load`.
pub(crate) fn precheck_entry_fuse(entry: &ModelEntryConfig, model_path: &Path) -> Result<()> {
    let Some(dir) = entry.serve.fuse_adapter.as_deref() else {
        return Ok(());
    };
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

/// Deterministic KV persistence salt for a fused PEFT adapter directory.
pub fn fuse_adapter_identity_salt(dir: &Path) -> String {
    format!(
        "+fuse:{}:{}",
        slot_store::file_identity(&dir.join(CONFIG_FILE)),
        slot_store::file_identity(&dir.join(WEIGHTS_FILE)),
    )
}

/// Fold `+fuse:<config_id>:<weights_id>` into `PersistConfig.model_id` (idempotent).
pub fn fold_fuse_adapter_identity(model_id: &mut String, dir: Option<&Path>) {
    let Some(dir) = dir else {
        return;
    };
    let salt = fuse_adapter_identity_salt(dir);
    if !model_id.contains(&salt) {
        model_id.push_str(&salt);
    }
}

/// Load a PEFT/Unsloth/rustymetal adapter directory into `model`, merge it into the dense float
/// base weights in native dtype (`model.adapter` left `None`), restoring `modules_to_save` on
/// merge error, and return its deterministic KV persistence identity salt.
pub fn apply_fuse_adapter(model: &mut LlamaModel, dir: &Path) -> Result<String> {
    precheck_fuse_adapter_dir(dir)?;
    LoraAdapter::load_into(dir, model)?;
    if let Err(err) = LoraAdapter::merge_attached(model, None) {
        let _ = LoraAdapter::detach_from(model);
        return Err(err);
    }
    Ok(fuse_adapter_identity_salt(dir))
}
