//! Shared CLI flag parsing and Slice 1 conflict validation for `--extent`, `--extent-dir`,
//! and `--mount-staging` across `rustymetal generate` and `rustymetal serve`.

use std::path::PathBuf;

/// CLI extent mounting options shared by `generate`, single-model `serve`, and `extent exam`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtentCliArgs {
    pub extents: Vec<PathBuf>,
    pub extent_dirs: Vec<PathBuf>,
    pub mount_staging: Option<PathBuf>,
    pub allow_quant_transfer: bool,
}

impl ExtentCliArgs {
    pub fn is_empty(&self) -> bool {
        self.extents.is_empty() && self.extent_dirs.is_empty() && self.mount_staging.is_none()
    }
}

/// Parse a boolean extent mount flag (`--allow-quant-transfer`). Returns `true` if recognized.
pub fn parse_extent_bool_flag(arg: &str, out: &mut ExtentCliArgs) -> bool {
    if arg == "--allow-quant-transfer" {
        out.allow_quant_transfer = true;
        true
    } else {
        false
    }
}

/// True for `--extent`, `--extent-dir`, and `--mount-staging`.
pub fn is_extent_flag(name: &str) -> bool {
    matches!(name, "--extent" | "--extent-dir" | "--mount-staging")
}

/// Parse one extent mount flag value into `out`.
pub fn parse_extent_flag(
    name: &str,
    val: String,
    out: &mut ExtentCliArgs,
) -> std::result::Result<(), String> {
    if val.is_empty() {
        return Err(format!("{name} needs a non-empty path"));
    }
    match name {
        "--extent" => out.extents.push(PathBuf::from(val)),
        "--extent-dir" => out.extent_dirs.push(PathBuf::from(val)),
        "--mount-staging" => {
            if out.mount_staging.is_some() {
                return Err("--mount-staging may be specified at most once".into());
            }
            out.mount_staging = Some(PathBuf::from(val));
        }
        _ => return Err(format!("unknown extent flag {name}")),
    }
    Ok(())
}

/// Validate Slice 1 `generate` flag conflicts (`exit 2` with verbatim pinned strings).
pub fn validate_generate_conflicts(
    args: &ExtentCliArgs,
    has_adapter: bool,
    has_fuse_adapter: bool,
    mtp_draft_k: Option<usize>,
    has_mtp_model: bool,
) -> std::result::Result<(), String> {
    if args.allow_quant_transfer && args.is_empty() {
        return Err("--allow-quant-transfer requires --extent, --extent-dir, or --mount-staging".into());
    }
    if args.is_empty() {
        return Ok(());
    }
    if has_adapter {
        return Err("--extent cannot be combined with --adapter in Slice 1".into());
    }
    if has_fuse_adapter {
        return Err("--extent cannot be combined with --fuse-adapter in Slice 1".into());
    }
    if mtp_draft_k.is_some_and(|k| k > 0) {
        return Err("--extent cannot be combined with --mtp in Slice 1".into());
    }
    if has_mtp_model {
        return Err("--extent cannot be combined with --mtp-model in Slice 1".into());
    }
    Ok(())
}

/// Validate Slice 1 `serve` flag conflicts (`exit 2` with verbatim pinned strings).
#[allow(clippy::too_many_arguments)]
pub fn validate_serve_conflicts(
    args: &ExtentCliArgs,
    has_models_config: bool,
    has_multi_models: bool,
    has_lora: bool,
    has_lora_init_without_apply: bool,
    has_fuse_adapter: bool,
    mtp_draft_k: Option<usize>,
    has_mtp_model: bool,
    slots: usize,
    slots_auto: bool,
) -> std::result::Result<(), String> {
    if args.allow_quant_transfer && args.is_empty() {
        return Err("--allow-quant-transfer requires --extent, --extent-dir, or --mount-staging".into());
    }
    if args.is_empty() {
        return Ok(());
    }
    if has_models_config {
        return Err("--extent cannot be combined with --models-config in Slice 1".into());
    }
    if has_multi_models {
        return Err("--extent cannot be combined with -m ALIAS=PATH in Slice 1".into());
    }
    if has_lora || has_lora_init_without_apply {
        return Err("--extent cannot be combined with --lora in Slice 1".into());
    }
    if has_fuse_adapter {
        return Err("--extent cannot be combined with --fuse-adapter in Slice 1".into());
    }
    if mtp_draft_k.is_some_and(|k| k > 0) {
        return Err("--extent cannot be combined with --mtp in Slice 1".into());
    }
    if has_mtp_model {
        return Err("--extent cannot be combined with --mtp-model in Slice 1".into());
    }
    if args.mount_staging.is_some() && (slots_auto || slots != 1) {
        let shown = if slots_auto {
            "auto".to_owned()
        } else {
            slots.to_string()
        };
        return Err(format!(
            "--mount-staging requires --slots 1 in Slice 1 (got --slots {shown})"
        ));
    }
    Ok(())
}
