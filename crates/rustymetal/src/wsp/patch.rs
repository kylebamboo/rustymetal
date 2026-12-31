//! Read-only in-memory `--wsp-patch <edits.json|session.json|edit.safetensors>` overlay loader
//! (`docs/FP_CONTRACT_WSP.md` §11.3, §12.6).
//!
//! Runtime hot-load alignment: always extend existing `--wsp-patch` (with serve flags
//! `--wsp-scale` / `--wsp-loop-scale` / `--wsp-coda-scale` / `--wsp-mtp-scale`).

use super::atomic_io::{MAX_WSP_JSON_BYTES, read_bounded_file, read_bounded_utf8};
use super::discover_format::LOWRANK_EDIT_FORMAT_VERSION;
use super::edit_bundle::{EditRegionScale, parse_edit_bundle_safetensors};
use super::identity::MAX_W0_CONFIG_BYTES;
use super::mutate::detach_mapped_float_wsp_targets_for;
use super::ops::ColumnTarget;
use super::report::{
    ParsedReplayOp, canonical_patch_digest, parse_edits_json_v2,
};
use super::report_replay::replay_parsed_ops;
use super::session::WeightEditSession;
use super::state::{ParsedSessionState, SESSION_JSON_FORMAT, check_w0_identity_match};
use super::state_ext::check_ple_identity_match;
use crate::finetune::export::{is_inkling2_hf_config, is_quantized_or_mixed_hf_dir};
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::safetensors::parse_header_from_file;
use crate::{Error, Result};
use std::ops::Range;
use std::path::Path;

/// Verbatim refusal for `--wsp-patch` on GGUF or non-Inkling-2 quantized checkpoints.
pub const WSP_PATCH_UNSUPPORTED_MODEL_ERR: &str =
    "--wsp-patch requires dense float F32/F16/BF16 safetensors (GGUF/quantized unsupported)";

/// Verbatim refusal for combining `--wsp-patch` and `--session-state` on `wsp edit`.
pub const WSP_PATCH_SESSION_MUTEX_ERR: &str = "--wsp-patch cannot combine with --session-state";

/// Verbatim refusal for combining `--wsp-patch` and `--save-merged` on `lora-train`.
pub const WSP_PATCH_SAVE_MERGED_ERR: &str =
    "--wsp-patch cannot be combined with --save-merged yet; export patched base via rustymetal wsp apply-edits first";

/// Verbatim refusal when `--wsp-*scale` is passed without `--wsp-patch` on the CLI.
pub const WSP_SCALES_REQUIRE_PATCH_CLI_ERR: &str =
    "serve: --wsp-scale / --wsp-loop-scale / --wsp-coda-scale / --wsp-mtp-scale require --wsp-patch";

/// Verbatim refusal when `--wsp-*scale` is passed with a JSON `--wsp-patch`.
pub const WSP_SCALES_REQUIRE_SAFETENSORS_ERR: &str =
    "serve: --wsp-scale / --wsp-loop-scale / --wsp-coda-scale / --wsp-mtp-scale require a .safetensors --wsp-patch bundle";

/// Verbatim refusal when `--allow-routed-experts` is passed with a `wsp-lowrank-edit-v1` bundle.
pub const WSP_ALLOW_ROUTED_LOWRANK_ERR: &str =
    "serve: --allow-routed-experts does not apply to wsp-lowrank-edit-v1 overlays";

/// Verbatim refusal when a `wsp-lowrank-edit-v1` `--wsp-patch` is combined with `--lora`.
pub const WSP_LOWRANK_LORA_MUTEX_ERR: &str =
    "serve: wsp-lowrank-edit-v1 --wsp-patch cannot be combined with --lora in this build";

/// Verbatim refusal when an in-place `--wsp-patch` caller receives a `wsp-lowrank-edit-v1` bundle.
pub const WSP_LOWRANK_INPLACE_REFUSED_ERR: &str =
    "wsp-lowrank-edit-v1 overlays require non-mutating M5 lora mount (supported on rustymetal serve; use rustymetal wsp apply-edits for offline shard patching)";

/// Header-classified `--wsp-patch` file format (`parse_header_from_file`, zero `mmap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WspPatchKind {
    LowRankEditV1,
    EditBundleSafetensors,
    Json,
}

impl WspPatchKind {
    /// Classify `path` without `mmap`ping tensor payloads.
    pub fn detect(path: &Path) -> Result<Self> {
        if !is_safetensors_ext(path) {
            return Ok(Self::Json);
        }
        let (_data_start, _tensors, raw_meta) = parse_header_from_file(path)?;
        if raw_meta
            .iter()
            .any(|(k, v)| k == "rustymetal.format" && v == LOWRANK_EDIT_FORMAT_VERSION)
        {
            Ok(Self::LowRankEditV1)
        } else {
            Ok(Self::EditBundleSafetensors)
        }
    }
}

/// Optional per-region scale overrides for `.safetensors` `--wsp-patch` bundles.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WspScaleArgs {
    pub scale: Option<f64>,
    pub loop_scale: Option<f64>,
    pub coda_scale: Option<f64>,
    pub mtp_scale: Option<f64>,
}

/// Resolved finite per-region scales (`loop`, `coda`, `mtp` default to `default_scale = 1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedWspScales {
    pub default_scale: f64,
    pub loop_scale: f64,
    pub coda_scale: f64,
    pub mtp_scale: f64,
}

/// Parse one `--wsp-scale` / `--wsp-loop-scale` / `--wsp-coda-scale` / `--wsp-mtp-scale` value,
/// refusing non-finite or unparseable input with the pinned diagnostic.
pub fn parse_wsp_scale_f64(flag: &str, raw: &str) -> Result<f64> {
    let name = flag.trim_start_matches('-');
    match raw.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(Error::InvalidArgument(format!(
            "serve: --{name} must be finite, got \"{raw}\""
        ))),
    }
}

impl WspScaleArgs {
    pub fn is_any_set(&self) -> bool {
        self.scale.is_some()
            || self.loop_scale.is_some()
            || self.coda_scale.is_some()
            || self.mtp_scale.is_some()
    }

    pub fn validate(&self) -> Result<()> {
        for (flag, val) in [
            ("wsp-scale", self.scale),
            ("wsp-loop-scale", self.loop_scale),
            ("wsp-coda-scale", self.coda_scale),
            ("wsp-mtp-scale", self.mtp_scale),
        ] {
            if let Some(v) = val
                && !v.is_finite()
            {
                return Err(Error::InvalidArgument(format!(
                    "serve: --{flag} must be finite, got \"{v}\""
                )));
            }
        }
        Ok(())
    }

    pub fn resolve(&self) -> Result<ResolvedWspScales> {
        self.validate()?;
        let base = self.scale.unwrap_or(1.0);
        Ok(ResolvedWspScales {
            default_scale: base,
            loop_scale: self.loop_scale.unwrap_or(base),
            coda_scale: self.coda_scale.unwrap_or(base),
            mtp_scale: self.mtp_scale.unwrap_or(base),
        })
    }
}

impl ResolvedWspScales {
    pub fn as_edit_region_scale(&self, loop_layers: Option<Range<usize>>) -> EditRegionScale {
        EditRegionScale {
            default_scale: self.default_scale,
            loop_layers,
            loop_scale: self.loop_scale,
            coda_scale: self.coda_scale,
            mtp_scale: self.mtp_scale,
        }
    }

    /// Narrow `(loop, coda, mtp)` scales to finite `f32`, refusing overflow to infinity.
    pub fn f32_gains(&self) -> Result<[f32; 3]> {
        let mut out = [0.0f32; 3];
        for (slot, (flag, val)) in out.iter_mut().zip([
            ("wsp-loop-scale", self.loop_scale),
            ("wsp-coda-scale", self.coda_scale),
            ("wsp-mtp-scale", self.mtp_scale),
        ]) {
            let f = val as f32;
            if !f.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "serve: --{flag} must be finite, got \"{val}\""
                )));
            }
            *slot = if f == 0.0 { 0.0 } else { f };
        }
        Ok(out)
    }

    /// Canonical `f32::to_bits()` for `(loop, coda, mtp)` with `-0.0` normalized to `+0.0`.
    pub fn normalized_f32_bits(&self) -> Result<[u32; 3]> {
        let [l, c, m] = self.f32_gains()?;
        Ok([l.to_bits(), c.to_bits(), m.to_bits()])
    }
}

/// Validate `--wsp-patch` kind against `--wsp-*scale`, `--allow-routed-experts`, and `--lora`.
pub fn validate_wsp_patch_and_scales(
    kind: WspPatchKind,
    scales: &WspScaleArgs,
    allow_routed_experts: bool,
    has_lora: bool,
) -> Result<()> {
    scales.validate()?;
    if kind == WspPatchKind::Json && scales.is_any_set() {
        return Err(Error::InvalidArgument(WSP_SCALES_REQUIRE_SAFETENSORS_ERR.into()));
    }
    if kind == WspPatchKind::LowRankEditV1 {
        scales.resolve()?.f32_gains()?;
        if allow_routed_experts {
            return Err(Error::InvalidArgument(WSP_ALLOW_ROUTED_LOWRANK_ERR.into()));
        }
        if has_lora {
            return Err(Error::InvalidArgument(WSP_LOWRANK_LORA_MUTEX_ERR.into()));
        }
    }
    Ok(())
}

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

/// Preflight an overlay, allowing JSON on a Qwen4 GGUF header.
/// The loaded model is checked for dense weights immediately before replay.
pub fn check_wsp_patch_path(
    model_path: &Path, patch_path: &Path, gguf_header: Option<&crate::gguf::Gguf>,
) -> Result<()> {
    if !is_gguf_ext(model_path) {
        return check_wsp_patch_model_path(model_path);
    }
    if !is_safetensors_ext(patch_path)
        && gguf_header.is_some_and(|g| g.model_config().is_ok_and(|c| c.qwen4.is_some()))
    {
        return Ok(());
    }
    Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()))
}

/// Preflight an overlay using a zero-mmap [`crate::gguf::GgufHeaderPlan`], allowing JSON on a
/// Qwen4 GGUF header without mapping any weight files.
pub fn check_wsp_patch_path_with_plan(
    model_path: &Path,
    patch_path: &Path,
    gguf_plan: Option<&crate::gguf::GgufHeaderPlan>,
) -> Result<()> {
    let view = gguf_plan.map(|p| p.metadata_view(crate::Device::Cpu));
    check_wsp_patch_path(model_path, patch_path, view.as_ref())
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
/// `.safetensors` low-rank edit bundles.
pub fn apply_wsp_patch_file_with_scale(
    model: &mut LlamaModel,
    model_path: &Path,
    patch_path: &Path,
    region_scale: &EditRegionScale,
    include_mtp: bool,
) -> Result<WspPatchReport> {
    apply_wsp_patch_file_with_opts(model, model_path, patch_path, region_scale, include_mtp, false)
}

/// Like [`apply_wsp_patch_file`], with explicit opt-in for routed MoE expert targets
/// (`MoeDown` / `Gemma4MoeDown`) when replaying JSON `edits.json` / `session.json` or `.safetensors`
/// edit bundles.
pub fn apply_wsp_patch_file_with_routed_experts(
    model: &mut LlamaModel,
    model_path: &Path,
    patch_path: &Path,
    allow_routed_experts: bool,
) -> Result<WspPatchReport> {
    apply_wsp_patch_file_with_opts(
        model,
        model_path,
        patch_path,
        &EditRegionScale::default(),
        false,
        allow_routed_experts,
    )
}

/// Full `--wsp-patch` loader supporting both `.safetensors` region scaling (`region_scale`,
/// `include_mtp`) and explicit opt-in for routed MoE expert targets (`allow_routed_experts`).
pub fn apply_wsp_patch_file_with_opts(
    model: &mut LlamaModel,
    model_path: &Path,
    patch_path: &Path,
    region_scale: &EditRegionScale,
    include_mtp: bool,
    allow_routed_experts: bool,
) -> Result<WspPatchReport> {
    apply_wsp_patch_file_with_policy(model, model_path, patch_path, region_scale, include_mtp, allow_routed_experts, false)
}

/// Apply an in-memory patch under the routed-experts-only target policy.
pub fn apply_wsp_routed_experts_only_patch(
    model: &mut LlamaModel, model_path: &Path, patch_path: &Path,
) -> Result<WspPatchReport> {
    apply_wsp_patch_file_with_policy(model, model_path, patch_path, &EditRegionScale::default(), false, true, true)
}

fn apply_wsp_patch_file_with_policy(
    model: &mut LlamaModel, model_path: &Path, patch_path: &Path,
    region_scale: &EditRegionScale, include_mtp: bool, allow_routed_experts: bool, routed_only: bool,
) -> Result<WspPatchReport> {
    if is_safetensors_ext(patch_path) && WspPatchKind::detect(patch_path)? == WspPatchKind::LowRankEditV1 {
        return Err(Error::Unsupported(WSP_LOWRANK_INPLACE_REFUSED_ERR.into()));
    }
    if is_gguf_ext(model_path) {
        if is_safetensors_ext(patch_path) || model.qwen4.is_none() {
            return Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()));
        }
        super::mutate::check_wsp_supported(model)?;
    } else {
        check_wsp_patch_model_path(model_path)?;
    }
    if model.inkling2.is_none() && model.config.quantization.is_some() {
        return Err(Error::Unsupported(WSP_PATCH_UNSUPPORTED_MODEL_ERR.into()));
    }
    if is_safetensors_ext(patch_path) {
        let bundle = parse_edit_bundle_safetensors(patch_path)?;
        let mut attn_layers: Vec<usize> = Vec::new();
        let mut moe_layers: Vec<usize> = Vec::new();
        for entry in &bundle.entries {
            match entry.module.column_target() {
                Some(ColumnTarget::AttnOut | ColumnTarget::LinearAttnOut) => {
                    if !attn_layers.contains(&entry.layer) {
                        attn_layers.push(entry.layer);
                    }
                }
                Some(ColumnTarget::DenseMlp | ColumnTarget::SharedExpert) => {
                    if !moe_layers.contains(&entry.layer) {
                        moe_layers.push(entry.layer);
                    }
                }
                None => {
                    if !attn_layers.contains(&entry.layer) {
                        attn_layers.push(entry.layer);
                    }
                    if !moe_layers.contains(&entry.layer) {
                        moe_layers.push(entry.layer);
                    }
                }
            }
        }
        if !attn_layers.is_empty() {
            detach_mapped_float_wsp_targets_for(model, Some(&attn_layers), true, false)?;
        }
        if !moe_layers.is_empty() {
            detach_mapped_float_wsp_targets_for(model, Some(&moe_layers), false, true)?;
        }
        let prev_mutated = model.wsp_mutated;
        let prev_digest = model.wsp_patch_digest;
        let mut session = WeightEditSession::new(model)?;
        session.set_allow_routed_experts(allow_routed_experts);
        session.set_routed_experts_only(routed_only);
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
    let src_dir = model.source_dir.clone();
    apply_wsp_patch_str_with_policy(model, src_dir.as_deref(), &text, allow_routed_experts, routed_only)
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
    apply_wsp_patch_str_with_policy(model, src_dir, text, allow_routed_experts, false)
}

fn apply_wsp_patch_str_with_policy(
    model: &mut LlamaModel, src_dir: Option<&Path>, text: &str, allow_routed_experts: bool, routed_only: bool,
) -> Result<WspPatchReport> {
    let root = json::parse(text)?;
    let (parsed_ops, collinearity_floor, from_session_state): (
        Vec<ParsedReplayOp>,
        Option<f64>,
        bool,
    ) = if is_session_json(&root) {
        let state = ParsedSessionState::parse_json(&root)?;
        check_w0_identity_match(model, &state.w0_identity)?;
        check_ple_identity_match(model, state.ple_identity.as_ref())?;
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
        routed_only,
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::super::ops::{check_safe_target_name, is_routed_expert_target_name};

    #[test]
    fn routed_expert_target_names_cover_gemma4_and_exclude_shared_and_hazards() {
        for name in [
            "layers.15.moe.down_proj.52",
            "model.language_model.layers.15.moe.down_exps.52",
            "moe.down_proj.0",
            "layers.15.experts.down_proj.52",
            "model.layers.15.mlp.experts.52.down_proj.weight",
            "blk.15.ffn_down_exps.weight",
            "layer.15.moe_down_parallel.expert.52",
        ] {
            assert!(is_routed_expert_target_name(name), "expected routed expert: {name}");
            assert!(check_safe_target_name(name, false).is_err(), "default must refuse: {name}");
            assert!(check_safe_target_name(name, true).is_ok(), "opt-in must allow: {name}");
        }

        for name in [
            "model.layers.15.mlp.shared_experts.down_proj.weight",
            "model.layers.15.mlp.shared_expert.down_proj.weight",
            "blk.15.ffn_down_shexp.weight",
            "model.language_model.layers.15.router.per_expert_scale",
            "model.layers.15.linear_attn.a_log",
            "model.layers.15.self_attn.indexer.wk.weight",
            "model.layers.15.mhc.b_res",
        ] {
            assert!(!is_routed_expert_target_name(name), "must not match routed expert: {name}");
        }

        // Structural hazards remain refused even with allow_routed_experts = true.
        for hazard in [
            "model.layers.15.linear_attn.a_log",
            "model.layers.15.self_attn.indexer.wk.weight",
            "model.layers.15.mhc.b_res",
        ] {
            assert!(check_safe_target_name(hazard, true).is_err(), "hazard must stay refused: {hazard}");
        }
    }

    #[test]
    fn lowrank_edit_v1_preload_detection_and_inplace_refusal() {
        use super::*;
        use crate::wsp::discover_format::{
            DiscoverRegion, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata, LowRankEditTarget,
            LowRankEditV1, save_lowrank_edit_v1_atomic,
        };
        use crate::wsp::edit_bundle::EditModule;
        use crate::tmp_path::TmpPath;
        use std::collections::BTreeMap;

        let tmp = TmpPath::dir("wsp-patch-detect", "case");
        let lr_path = tmp.join("lowrank.safetensors");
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
                out_features: 4,
                in_features: 4,
                rank: 2,
                p_f32: vec![0.25; 8],
                q_f32: vec![-0.5; 8],
            }],
        };
        save_lowrank_edit_v1_atomic(&lr_path, &edit, &[]).unwrap();
        assert_eq!(WspPatchKind::detect(&lr_path).unwrap(), WspPatchKind::LowRankEditV1);

        let generic_st = tmp.join("generic.safetensors");
        let raw = crate::safetensors::encode_raw_safetensors(
            &[("layer0.self_attn.o_proj.P", "F32", &[4, 2][..], &[0u8; 32][..])],
            &[("factor_layout", "dim_by_r")],
        )
        .unwrap();
        std::fs::write(&generic_st, raw).unwrap();
        assert_eq!(WspPatchKind::detect(&generic_st).unwrap(), WspPatchKind::EditBundleSafetensors);

        let json_p = tmp.join("edits.json");
        std::fs::write(&json_p, "{}").unwrap();
        assert_eq!(WspPatchKind::detect(&json_p).unwrap(), WspPatchKind::Json);

        // Scale parsing & matrix validation.
        assert_eq!(parse_wsp_scale_f64("wsp-scale", "0.5").unwrap(), 0.5);
        for raw in ["NaN", "inf", "-inf", "abc"] {
            let err = parse_wsp_scale_f64("wsp-loop-scale", raw).unwrap_err();
            let want = format!("serve: --wsp-loop-scale must be finite, got \"{raw}\"");
            assert!(matches!(err, Error::InvalidArgument(ref m) if m == &want), "{err:?}");
        }
        let s = WspScaleArgs { scale: Some(0.5), ..Default::default() };
        assert!(matches!(
            validate_wsp_patch_and_scales(WspPatchKind::Json, &s, false, false),
            Err(Error::InvalidArgument(ref m)) if m == WSP_SCALES_REQUIRE_SAFETENSORS_ERR
        ));
        assert!(matches!(
            validate_wsp_patch_and_scales(WspPatchKind::LowRankEditV1, &s, true, false),
            Err(Error::InvalidArgument(ref m)) if m == WSP_ALLOW_ROUTED_LOWRANK_ERR
        ));
        assert!(matches!(
            validate_wsp_patch_and_scales(WspPatchKind::LowRankEditV1, &s, false, true),
            Err(Error::InvalidArgument(ref m)) if m == WSP_LOWRANK_LORA_MUTEX_ERR
        ));
        let overflow_s = WspScaleArgs { scale: Some(1e40), ..Default::default() };
        assert!(matches!(
            validate_wsp_patch_and_scales(WspPatchKind::LowRankEditV1, &overflow_s, false, false),
            Err(Error::InvalidArgument(ref m)) if m.starts_with("serve: --") && m.contains("must be finite")
        ));

        // In-place apply_wsp_patch_file_with_opts refuses wsp-lowrank-edit-v1 with exact pinned string.
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
        let mut model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu).unwrap().load_model().unwrap();
        let err = apply_wsp_patch_file_with_opts(
            &mut model,
            &fixture,
            &lr_path,
            &EditRegionScale::default(),
            false,
            false,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref m) if m == WSP_LOWRANK_INPLACE_REFUSED_ERR),
            "got {err:?}"
        );
    }
}
