//! Server-side `--wsp-patch` classification, pre-load validation, and non-mutating
//! `wsp-lowrank-edit-v1` mounting (extracted from `serve/loader.rs` to stay under the file-size cap).

use super::engine::SharedScheduler;
use super::lora_set::{AdapterSetKey, load_bank_entries};
use super::{PersistConfig, ServeConfig};
use crate::lora::LowRankOverlay;
use crate::nn::LlamaModel;
use crate::safetensors::parse_header_from_file;
use crate::wsp::{
    W0Identity, WSP_LOWRANK_LORA_MUTEX_ERR, WspPatchKind, WspScaleArgs,
    apply_wsp_patch_file_with_opts, check_wsp_patch_model_path, format_lowrank_cache_tag,
    load_lowrank_edit_overlay, validate_wsp_patch_and_scales,
};
use crate::{Error, Result};
use std::path::Path;

/// Outcome of applying or mounting a `--wsp-patch` onto a loaded server model.
pub(crate) struct MountedWspPatch {
    pub overlay: Option<(AdapterSetKey, LowRankOverlay)>,
    pub lowrank_tag: Option<String>,
}

/// Pre-load `< 5 ms` gate for `serve --wsp-patch`:
/// - Header-only detects `wsp-lowrank-edit-v1` vs generic `edit.safetensors` vs JSON.
/// - Enforces scale / `--allow-routed-experts` / `--lora` interaction rules.
/// - For `wsp-lowrank-edit-v1`, bypasses the dense-only `check_wsp_patch_model_path` gate and
///   validates `w0_sha256` against `W0Identity::from_safetensors_dir_header_only` on safetensors
///   directories before loading model weights.
pub fn precheck_serve_wsp_patch(
    model_path: &Path,
    patch_path: &Path,
    scales: &WspScaleArgs,
    allow_routed_experts: bool,
    has_lora: bool,
) -> Result<WspPatchKind> {
    let kind = WspPatchKind::detect(patch_path)?;
    validate_wsp_patch_and_scales(kind, scales, allow_routed_experts, has_lora)?;
    match kind {
        WspPatchKind::LowRankEditV1 => {
            if model_path.is_dir() {
                let want_w0 = W0Identity::from_safetensors_dir_header_only(model_path)?.w0_sha256;
                let (_data_start, _tensors, raw_meta) = parse_header_from_file(patch_path)?;
                if let Some((_, got_w0)) = raw_meta.iter().find(|(k, _)| k == "w0_sha256")
                    && !got_w0.is_empty()
                    && got_w0 != &want_w0
                {
                    return Err(Error::InvalidArgument(format!(
                        "wsp lowrank-edit: {} W0 digest mismatch (edit {got_w0}, loaded model {want_w0})",
                        patch_path.display()
                    )));
                }
            }
        }
        WspPatchKind::EditBundleSafetensors | WspPatchKind::Json => {
            check_wsp_patch_model_path(model_path)?;
        }
    }
    Ok(kind)
}

/// Apply an in-place JSON / generic `edit.safetensors` `--wsp-patch` OR mount a non-mutating
/// `wsp-lowrank-edit-v1` overlay onto `model`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_or_mount_wsp_patch(
    model: &mut LlamaModel,
    model_path: Option<&Path>,
    patch_path: &Path,
    scales: &WspScaleArgs,
    allow_routed_experts: bool,
    has_lora: bool,
    allow_missing_mtp: bool,
) -> Result<MountedWspPatch> {
    let kind = WspPatchKind::detect(patch_path)?;
    validate_wsp_patch_and_scales(kind, scales, allow_routed_experts, has_lora)?;
    if kind == WspPatchKind::LowRankEditV1 {
        if model.adapter.is_some() {
            return Err(Error::InvalidArgument(WSP_LOWRANK_LORA_MUTEX_ERR.into()));
        }
        let (ov, sha, bits) =
            load_lowrank_edit_overlay(model, model_path, patch_path, scales, allow_missing_mtp)?;
        let tag = format_lowrank_cache_tag(&sha, bits);
        let key = AdapterSetKey::from_lowrank(sha, bits);
        return Ok(MountedWspPatch {
            overlay: Some((key, ov)),
            lowrank_tag: Some(tag),
        });
    }
    let mp = model_path.ok_or_else(|| {
        Error::InvalidArgument(
            "in-memory model cannot apply in-place --wsp-patch without model_path".into(),
        )
    })?;
    let loop_layers = model
        .glm5
        .as_deref()
        .and_then(|g5| g5.config.loop_cfg.as_ref())
        .map(|lc| lc.loop_start..lc.loop_end);
    let region_scale = scales.resolve()?.as_edit_region_scale(loop_layers);
    apply_wsp_patch_file_with_opts(
        model,
        mp,
        patch_path,
        &region_scale,
        false,
        allow_routed_experts,
    )?;
    Ok(MountedWspPatch { overlay: None, lowrank_tag: None })
}

/// Mount a read-only `wsp-lowrank-edit-v1` overlay from `ServeConfig::wsp_patch` without mutating
/// `&LlamaModel` (used by `serve_with_listener_spec`).
pub(crate) fn mount_lowrank_overlay_readonly(
    model: &LlamaModel,
    model_path: Option<&Path>,
    patch_path: &Path,
    scales: &WspScaleArgs,
    has_lora: bool,
    allow_missing_mtp: bool,
) -> Result<(AdapterSetKey, LowRankOverlay, String)> {
    let kind = WspPatchKind::detect(patch_path)?;
    validate_wsp_patch_and_scales(kind, scales, false, has_lora)?;
    if kind != WspPatchKind::LowRankEditV1 {
        return Err(Error::InvalidArgument(
            "ServeConfig::wsp_patch only supports read-only wsp-lowrank-edit-v1 overlays (apply JSON / edit.safetensors patches onto &mut LlamaModel before serving)".into(),
        ));
    }
    if model.adapter.is_some() {
        return Err(Error::InvalidArgument(WSP_LOWRANK_LORA_MUTEX_ERR.into()));
    }
    let (ov, sha, bits) =
        load_lowrank_edit_overlay(model, model_path, patch_path, scales, allow_missing_mtp)?;
    let tag = format_lowrank_cache_tag(&sha, bits);
    let key = AdapterSetKey::from_lowrank(sha, bits);
    Ok((key, ov, tag))
}

/// Install either `cfg.wsp_patch` (read-only `wsp-lowrank-edit-v1` overlay) or `cfg.lora` into
/// `sched.lora`, folding any low-rank namespace tag into `persist.model_id`.
pub(crate) fn install_serve_adapters(
    sched: &SharedScheduler,
    model: &LlamaModel,
    cfg: &ServeConfig,
    persist: &mut PersistConfig,
    has_draft: bool,
) -> Result<()> {
    if let Some(ref wp) = cfg.wsp_patch {
        let has_lora = !cfg.lora.is_empty() || cfg.lora_init_without_apply;
        let allow_missing_mtp = cfg.mtp_draft_k == Some(0) || has_draft;
        let (key, ov, tag) =
            mount_lowrank_overlay_readonly(model, None, wp, &cfg.wsp_scales, has_lora, allow_missing_mtp)?;
        sched.lora.install_lowrank(key, ov)?;
        if !persist.model_id.contains(&tag) {
            persist.model_id.push_str(&tag);
        }
    } else if !cfg.lora.is_empty() {
        if let Some(arch) = model.adapter_unsupported_arch() {
            return Err(Error::Unsupported(format!("--lora: LoRA adapters are not yet supported on {arch} models")));
        }
        if model.adapter.is_some() {
            return Err(Error::InvalidArgument("serve: use either model.adapter or ServeConfig::lora (--lora), not both".into()));
        }
        let (entries, scales) = load_bank_entries(model, &cfg.lora, cfg.lora_init_without_apply)?;
        sched.lora.install(entries, scales)?;
    }
    Ok(())
}
