//! Read-only in-memory `--wsp-patch <edits.json|session.json|edit.safetensors>` overlay loader
//! (`docs/FP_CONTRACT_WSP.md` §11.3, §12.6).
//!
//! Runtime hot-load alignment: always extend existing `--wsp-patch` (with follow-up serve flags
//! `--wsp-scale` / `--wsp-loop-scale` / `--wsp-coda-scale`) rather than adding a competing
//! `--lowrank-edit` flag.

use super::atomic_io::{MAX_WSP_JSON_BYTES, read_bounded_file, read_bounded_utf8};
use super::edit_bundle::{EditRegionScale, parse_edit_bundle_safetensors};
use super::identity::MAX_W0_CONFIG_BYTES;
use super::mutate::detach_mapped_float_wsp_targets;
use super::report::{
    ParsedReplayOp, canonical_patch_digest, parse_edits_json_v2,
};
use super::report_replay::replay_parsed_ops;
use super::session::WeightEditSession;
use super::state::{ParsedSessionState, SESSION_JSON_FORMAT, check_w0_identity_match};
use crate::finetune::export::{is_inkling2_hf_config, is_quantized_or_mixed_hf_dir};
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::{Error, Result};
use std::path::Path;

/// Verbatim refusal for `--wsp-patch` on GGUF or non-Inkling-2 quantized checkpoints.
pub const WSP_PATCH_UNSUPPORTED_MODEL_ERR: &str =
    "--wsp-patch requires dense float F32/F16/BF16 safetensors (GGUF/quantized unsupported)";

/// Verbatim refusal for combining `--wsp-patch` and `--session-state` on `wsp edit`.
pub const WSP_PATCH_SESSION_MUTEX_ERR: &str = "--wsp-patch cannot combine with --session-state";

/// Verbatim refusal for combining `--wsp-patch` and `--save-merged` on `lora-train`.
pub const WSP_PATCH_SAVE_MERGED_ERR: &str =
    "--wsp-patch cannot be combined with --save-merged yet; export patched base via rustymetal wsp apply-edits first";

/// Summary returned by [`apply_wsp_patch_file`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WspPatchReport {
    pub ops_applied: usize,
    pub digest: Option<[u8; 32]>,
    pub from_session_state: bool,
}

fn is_gguf_ext(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Pre-load gate for `--wsp-patch`: allows dense float `F32`/`F16`/`BF16` safetensors directories
/// and Inkling 2 HF safetensors directories (`is_inkling2_hf_config`), and refuses GGUF files and
/// non-Inkling-2 quantized safetensors directories with [`WSP_PATCH_UNSUPPORTED_MODEL_ERR`].
pub fn check_wsp_patch_model_path(model_path: &Path) -> Result<()> {
    if is_gguf_ext(model_path) || !model_path.is_dir() {
        return Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()));
    }
    let cfg_path = model_path.join("config.json");
    if cfg_path.is_file()
        && let Ok(raw) = read_bounded_file(&cfg_path, MAX_W0_CONFIG_BYTES)
        && let Ok(root) = json::parse_bytes(&raw)
        && is_inkling2_hf_config(&root)
    {
        return Ok(());
    }
    if is_quantized_or_mixed_hf_dir(model_path) {
        return Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()));
    }
    Ok(())
}

fn is_session_json(root: &Json) -> bool {
    if root.get("format").and_then(Json::as_str) == Some(SESSION_JSON_FORMAT) {
        return true;
    }
    root.get("w0_identity").is_some()
        && root.get("schema_version").and_then(Json::as_u64).is_some()
}

fn is_safetensors_ext(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

/// Auto-detect `edit.safetensors`, `session.json` (`schema_version: 1`), or `edits.json`
/// (`schema_version: 2/3`) at `patch_path`, validate against `model` (and `model_path` headers),
/// apply onto `model` once in memory (installing no MGS basis, atomic rollback on error), and
/// record `model.wsp_mutated` + `model.wsp_patch_digest`.
pub fn apply_wsp_patch_file(
    model: &mut LlamaModel,
    model_path: &Path,
    patch_path: &Path,
) -> Result<WspPatchReport> {
    apply_wsp_patch_file_with_scale(
        model,
        model_path,
        patch_path,
        &EditRegionScale::default(),
        false,
    )
}

/// Like [`apply_wsp_patch_file`], with explicit [`EditRegionScale`] and `include_mtp` for
/// `.safetensors` low-rank edit bundles (extending `--wsp-patch` without adding `--lowrank-edit`).
pub fn apply_wsp_patch_file_with_scale(
    model: &mut LlamaModel,
    model_path: &Path,
    patch_path: &Path,
    region_scale: &EditRegionScale,
    include_mtp: bool,
) -> Result<WspPatchReport> {
    check_wsp_patch_model_path(model_path)?;
    if model.inkling2.is_none() && model.config.quantization.is_some() {
        return Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()));
    }
    if is_safetensors_ext(patch_path) {
        let bundle = parse_edit_bundle_safetensors(patch_path)?;
        detach_mapped_float_wsp_targets(model)?;
        let prev_mutated = model.wsp_mutated;
        let prev_digest = model.wsp_patch_digest;
        let mut session = WeightEditSession::new(model)?;
        let ops_applied = match session.apply_edit_bundle(model, &bundle, region_scale, include_mtp) {
            Ok(n) => n,
            Err(e) => {
                if !model.wsp_mutated {
                    model.wsp_mutated = prev_mutated;
                    model.wsp_patch_digest = prev_digest;
                } else if prev_mutated && model.wsp_patch_digest == prev_digest {
                    // Clean rollback onto an already-patched model preserved `prev_digest`.
                } else {
                    model.wsp_patch_digest = None;
                }
                return Err(e);
            }
        };
        let digest = if ops_applied > 0 {
            if prev_mutated {
                model.wsp_mutated = true;
                model.wsp_patch_digest = None;
                None
            } else {
                let d = canonical_patch_digest(&session.applied_ops, session.collinearity_floor());
                model.wsp_mutated = true;
                model.wsp_patch_digest = Some(d);
                Some(d)
            }
        } else {
            model.wsp_mutated = prev_mutated;
            model.wsp_patch_digest = prev_digest;
            None
        };
        return Ok(WspPatchReport {
            ops_applied,
            digest,
            from_session_state: false,
        });
    }
    let text = read_bounded_utf8(patch_path, MAX_WSP_JSON_BYTES)?;
    apply_wsp_patch_str(model, Some(model_path), &text)
}

/// Like [`apply_wsp_patch_file`], with explicit opt-in for routed MoE expert targets
/// (`MoeDown` / `Gemma4MoeDown`) when replaying JSON `edits.json` / `session.json` patches.
pub fn apply_wsp_patch_file_with_routed_experts(
    model: &mut LlamaModel,
    model_path: &Path,
    patch_path: &Path,
    allow_routed_experts: bool,
) -> Result<WspPatchReport> {
    if is_safetensors_ext(patch_path) {
        return apply_wsp_patch_file(model, model_path, patch_path);
    }
    check_wsp_patch_model_path(model_path)?;
    if model.inkling2.is_none() && model.config.quantization.is_some() {
        return Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()));
    }
    let text = read_bounded_utf8(patch_path, MAX_WSP_JSON_BYTES)?;
    apply_wsp_patch_str_with_routed_experts(model, Some(model_path), &text, allow_routed_experts)
}

/// Like [`apply_wsp_patch_file`], operating on an in-memory JSON string (`allow_routed_experts = false`).
pub fn apply_wsp_patch_str(
    model: &mut LlamaModel,
    src_dir: Option<&Path>,
    text: &str,
) -> Result<WspPatchReport> {
    apply_wsp_patch_str_with_routed_experts(model, src_dir, text, false)
}

/// Like [`apply_wsp_patch_str`], with explicit opt-in for routed MoE expert targets.
pub fn apply_wsp_patch_str_with_routed_experts(
    model: &mut LlamaModel,
    src_dir: Option<&Path>,
    text: &str,
    allow_routed_experts: bool,
) -> Result<WspPatchReport> {
    let root = json::parse(text)?;
    let (parsed_ops, collinearity_floor, from_session_state): (
        Vec<ParsedReplayOp>,
        Option<f64>,
        bool,
    ) = if is_session_json(&root) {
        let state = ParsedSessionState::parse_json(&root)?;
        check_w0_identity_match(model, &state.w0_identity)?;
        (state.ops, Some(state.collinearity_floor), true)
    } else {
        (parse_edits_json_v2(text)?, None, false)
    };

    let prev_mutated = model.wsp_mutated;
    let prev_digest = model.wsp_patch_digest;
    let session = match replay_parsed_ops(
        model,
        src_dir,
        &parsed_ops,
        collinearity_floor,
        allow_routed_experts,
    ) {
        Ok(s) => s,
        Err(e) => {
            // Preserve dirty/poisoned state if rollback failed inside `replay_parsed_ops`;
            // otherwise rollback already restored the prior state.
            if !model.wsp_mutated {
                model.wsp_mutated = prev_mutated;
                model.wsp_patch_digest = prev_digest;
            } else if prev_mutated && model.wsp_patch_digest == prev_digest {
                // Clean rollback onto an already-patched model preserved `prev_digest`.
            } else {
                model.wsp_patch_digest = None;
            }
            return Err(e);
        }
    };
    let ops_applied = session.applied_ops.len();
    let digest = if ops_applied > 0 {
        if prev_mutated {
            model.wsp_mutated = true;
            model.wsp_patch_digest = None;
            None
        } else {
            let d = canonical_patch_digest(&session.applied_ops, session.collinearity_floor());
            model.wsp_mutated = true;
            model.wsp_patch_digest = Some(d);
            Some(d)
        }
    } else {
        model.wsp_mutated = prev_mutated;
        model.wsp_patch_digest = prev_digest;
        None
    };
    Ok(WspPatchReport {
        ops_applied,
        digest,
        from_session_state,
    })
}
