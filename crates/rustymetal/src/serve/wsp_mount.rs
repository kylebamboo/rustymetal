//! Server-side `--wsp-patch` classification, pre-load validation, and non-mutating
//! `wsp-lowrank-edit-v1` mounting (extracted from `serve/loader.rs` to stay under the file-size cap).

use super::engine::SharedScheduler;
use super::lora_set::{AdapterSetKey, load_bank_entries};
use super::{PersistConfig, ServeConfig};
use crate::lora::LowRankOverlay;
use crate::nn::LlamaModel;
use crate::safetensors::parse_header_from_file;
use crate::wsp::{
    W0Identity, WSP_LOWRANK_LORA_MUTEX_ERR, WSP_PATCH_UNSUPPORTED_MODEL_ERR, WspPatchKind,
    WspScaleArgs, apply_wsp_patch_file_with_opts, check_wsp_patch_model_path,
    format_lowrank_cache_tag, load_lowrank_edit_overlay, validate_wsp_patch_and_scales,
};
use crate::{Error, Result};
use std::path::Path;

/// Refusal when attempting to mount a `wsp-lowrank-edit-v1` overlay onto an already WSP-mutated
/// base model.
pub(crate) const WSP_LOWRANK_DIRTY_BASE_ERR: &str =
    "wsp lowrank-edit: cannot mount overlay onto a WSP-mutated base model";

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
    if crate::encoder::is_encoder_path(model_path) {
        return Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()));
    }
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
        if model.wsp_mutated() || model.wsp_patch_digest().is_some() {
            return Err(Error::InvalidArgument(WSP_LOWRANK_DIRTY_BASE_ERR.into()));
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
    if model.wsp_mutated() || model.wsp_patch_digest().is_some() {
        return Err(Error::InvalidArgument(WSP_LOWRANK_DIRTY_BASE_ERR.into()));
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
        let compose = cfg.draft_head.is_some() && has_lora;
        let allow_missing_mtp = cfg.mtp_draft_k == Some(0) || has_draft || cfg.draft_head.is_some();
        let (key, ov, tag) = mount_lowrank_overlay_readonly(
            model,
            cfg.wsp_model_path.as_deref(),
            wp,
            &cfg.wsp_scales,
            has_lora && !compose,
            allow_missing_mtp,
        )?;
        install_mounted_lowrank(sched, model, cfg, key, ov)?;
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

pub(super) fn install_mounted_lowrank(
    sched: &SharedScheduler, model: &LlamaModel, cfg: &ServeConfig, key: AdapterSetKey, overlay: LowRankOverlay,
) -> Result<()> {
    if cfg.draft_head.is_some() && !cfg.lora.is_empty() {
        let (entries, scales) = load_bank_entries(model, &cfg.lora, cfg.lora_init_without_apply)?;
        sched.lora.install_sidecar_lowrank(key, overlay, entries, scales)
    } else {
        sched.lora.install_lowrank(key, overlay)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::Module;
    use crate::serve::chat::render::ChatRenderConfig;
    use crate::tmp_path::TmpPath;
    use crate::wsp::{
        DiscoverRegion, EditModule, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata,
        LowRankEditTarget, LowRankEditV1, save_lowrank_edit_v1_atomic,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    fn write_test_edit(path: &Path, in_f: usize, out_f: usize) -> Result<()> {
        let mut map = BTreeMap::new();
        map.insert("layer0.self_attn.o_proj".into(), DiscoverRegion::Loop);
        let edit = LowRankEditV1 {
            meta: LowRankEditMetadata {
                format: LOWRANK_EDIT_FORMAT_VERSION.into(),
                w0_sha256: "a".repeat(64),
                rank: 2,
                targets: map,
                model_arch: "glm_loop".into(),
                exec_mode: "exact".into(),
                harmful_sha256: "b".repeat(64),
                benign_sha256: "c".repeat(64),
                tokenizer_sha256: "d".repeat(64),
            },
            targets: vec![LowRankEditTarget {
                name: "layer0.self_attn.o_proj".into(),
                layer: 0,
                module: EditModule::AttnOut,
                region: DiscoverRegion::Loop,
                out_features: out_f,
                in_features: in_f,
                rank: 2,
                p_f32: vec![0.25; out_f * 2],
                q_f32: vec![-0.5; in_f * 2],
            }],
        };
        save_lowrank_edit_v1_atomic(path, &edit, &[])
    }

    #[test]
    fn dirty_base_model_refuses_lowrank_overlay_before_loading_factors() -> Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/kimi_linear_tiny/model.gguf");
        let mut model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)?.load_model()?;
        let tmp = TmpPath::dir("wsp-mount-dirty", "case");
        let patch = tmp.join("bad_shape.safetensors");
        // Intentionally wrong shape (9999 x 9999): refusal must fire BEFORE factor validation.
        write_test_edit(&patch, 9999, 9999)?;

        for (mutated, digest) in [(true, None), (false, Some([0x11u8; 32])), (true, Some([0x22u8; 32]))] {
            model.wsp_mutated = mutated;
            model.wsp_patch_digest = digest;
            let err_ro = mount_lowrank_overlay_readonly(
                &model,
                Some(&fixture),
                &patch,
                &WspScaleArgs::default(),
                false,
                true,
            )
            .err()
            .ok_or_else(|| Error::Internal("expected dirty base refusal (readonly)".into()))?;
            assert!(
                matches!(&err_ro, Error::InvalidArgument(m) if m == WSP_LOWRANK_DIRTY_BASE_ERR),
                "mutated={mutated} digest={digest:?}: {err_ro:?}"
            );
            let err_ap = apply_or_mount_wsp_patch(
                &mut model,
                Some(&fixture),
                &patch,
                &WspScaleArgs::default(),
                false,
                false,
                true,
            )
            .err()
            .ok_or_else(|| Error::Internal("expected dirty base refusal (apply_or_mount)".into()))?;
            assert!(
                matches!(&err_ap, Error::InvalidArgument(m) if m == WSP_LOWRANK_DIRTY_BASE_ERR),
                "mutated={mutated} digest={digest:?}: {err_ap:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn install_serve_adapters_threads_gguf_model_path_and_folds_persist_tag() -> Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/kimi_linear_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)?.load_model()?;
        let (in_f, out_f) = Module::OutProj.dims_for_model(&model, 0);
        let tmp = TmpPath::dir("wsp-mount-install", "case");
        let patch = tmp.join("edit.safetensors");
        write_test_edit(&patch, in_f, out_f)?;

        let tok = crate::tokenizer::Tokenizer::from_json(&crate::json::parse(
            r#"{"version":"1.0","pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
        )?)?;
        let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
        let sched = SharedScheduler::new(
            "glm5".into(),
            64,
            1,
            16,
            false,
            None,
            false,
            crate::ExecMode::Exact,
            render,
        );
        let cfg = ServeConfig {
            wsp_patch: Some(patch.clone()),
            wsp_model_path: Some(fixture),
            wsp_scales: WspScaleArgs { scale: Some(0.5), ..Default::default() },
            ..Default::default()
        };
        let mut persist = PersistConfig { model_id: "base-id".into(), ..Default::default() };
        install_serve_adapters(&sched, &model, &cfg, &mut persist, false)?;
        let sha = crate::wsp::stream_file_sha256_bytes(&patch)?;
        let bits = cfg.wsp_scales.resolve()?.normalized_f32_bits()?;
        let slot_lora = sched.lora.static_slot_lora();
        assert!(slot_lora.adapter.is_some());
        assert_eq!(slot_lora.key, AdapterSetKey::from_lowrank(sha, bits));
        let want_tag = format_lowrank_cache_tag(&sha, bits);
        assert_eq!(persist.model_id, format!("base-id{want_tag}"));
        Ok(())
    }
}
