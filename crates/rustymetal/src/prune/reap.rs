//! `rustymetal.reap/1` JSON calibration schema, strict reader/writer (`<= 1 MiB`), and T0
//! deterministic expert selection (`docs/FP_CONTRACT_PRUNE.md` §§3–4).

use crate::gguf::{ArrayValue, Gguf, Value};
use crate::json::{self, Json};
use crate::{Error, Result};
use std::io::Read;
use std::path::Path;

/// Canonical schema version tag for REAP calibration artifacts.
pub const REAP_SCHEMA: &str = "rustymetal.reap/1";

/// Defensive hard size ceiling (`1,048,576` bytes = `1 MiB`) for `rustymetal.reap/1` JSON files.
pub const MAX_REAP_JSON_BYTES: usize = 1_048_576;

const KEY_G4_SINGLE_SCALE: &str = concat!("gemma4", "_single_scale");
const KEY_INK2_PASS_NORM: &str = concat!("inkling2", "_loop_pass_norm");

/// Token-level norm weighting applied during `reap-collect`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TokenWeight {
    #[default]
    None,
    PostNorm,
}

impl TokenWeight {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PostNorm => "post-norm",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "post-norm" => Some(Self::PostNorm),
            _ => None,
        }
    }
}

/// Expert scoring criterion used by `reap-slice`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ReapCriterion {
    /// Conditional mean contribution when routed: `wsum[e] / max(fire[e], 1)`.
    #[default]
    ReapMean,
    /// Total layer probability mass contribution: `wsum[e] / max(block.token_passes, 1)`.
    ReapMass,
}

impl ReapCriterion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReapMean => "reap-mean",
            Self::ReapMass => "reap-mass",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "reap-mean" => Some(Self::ReapMean),
            "reap-mass" => Some(Self::ReapMass),
            _ => None,
        }
    }
}

/// Model geometry recorded in a `rustymetal.reap/1` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReapModelMeta {
    pub arch: String,
    pub block_count: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub hidden_size: usize,
}

/// Criterion flags recorded during `reap-collect` and checked against the target checkpoint by
/// `reap-slice` (`E2.6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReapCriterionMeta {
    pub renormalize_router_weights: bool,
    pub gemma4_single_scale: bool,
    pub inkling2_loop_pass_norm: bool,
    pub nemotron_h_latent_norm: bool,
    pub token_weight: TokenWeight,
}

/// Columnar per-expert calibration accumulators for one MoE block.
#[derive(Clone, Debug, PartialEq)]
pub struct ReapBlock {
    pub token_passes: u64,
    pub fire: Vec<u64>,
    pub wsum: Vec<f64>,
}

impl ReapBlock {
    pub fn new_zeroed(expert_count: usize) -> Self {
        Self { token_passes: 0, fire: vec![0u64; expert_count], wsum: vec![0.0_f64; expert_count] }
    }
}

/// Parsed or collected `rustymetal.reap/1` calibration artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct ReapArtifact {
    pub schema: String,
    pub model: ReapModelMeta,
    pub total_tokens: u64,
    pub criterion_meta: ReapCriterionMeta,
    pub blocks: Vec<Option<ReapBlock>>,
}

/// Target model geometry & architecture flags discovered from a GGUF or HF Safetensors checkpoint
/// before `reap-slice` streams any output bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReapModelSpec {
    pub block_count: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub block_is_moe: Vec<bool>,
    pub n_group: usize,
    pub topk_group: usize,
    pub supports_grouped_selection: bool,
    pub is_gemma4: bool,
    pub is_inkling2_loop: bool,
    pub is_nemotron_h_latent: bool,
}

/// Verified per-block kept expert indices (`keep_indices` in strictly ascending expert ID order)
/// and effective `top_k` (`expert_used_count`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReapSelectionPlan {
    pub keep_experts: usize,
    pub eff_top_k: usize,
    pub keep_per_block: Vec<Option<Vec<usize>>>,
}

fn check_exact_keys(fields: &[(String, Json)], allowed: &[&str]) -> Result<()> {
    for (k, _) in fields {
        if !allowed.contains(&k.as_str()) {
            return Err(Error::Format(format!("reap-slice: REAP file has unknown field {k:?}")));
        }
    }
    for &req in allowed {
        if !fields.iter().any(|(k, _)| k == req) {
            return Err(Error::Format(format!("reap-slice: REAP file is missing field {req:?}")));
        }
    }
    Ok(())
}

fn need_usize(obj: &Json, key: &str) -> Result<usize> {
    obj.get(key)
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| {
            Error::Format(format!(
                "reap-slice: REAP field {key:?} must be a non-negative integer"
            ))
        })
}

fn need_bool(obj: &Json, key: &str) -> Result<bool> {
    obj.get(key).and_then(Json::as_bool).ok_or_else(|| {
        Error::Format(format!("reap-slice: REAP field {key:?} must be a boolean"))
    })
}

impl ReapArtifact {
    /// Serialize this artifact to compact UTF-8 JSON (with trailing newline), enforcing finite
    /// `f64` values and the `1,048,576`-byte ceiling (`E2.13`).
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        if self.schema != REAP_SCHEMA {
            return Err(Error::Format(format!(
                "reap-collect: invalid schema {:?} (expected {REAP_SCHEMA:?})",
                self.schema
            )));
        }
        let mut blocks_json = Vec::with_capacity(self.blocks.len());
        for (bi, blk_opt) in self.blocks.iter().enumerate() {
            match blk_opt {
                None => blocks_json.push(Json::Null),
                Some(blk) => {
                    if blk.fire.len() != self.model.expert_count
                        || blk.wsum.len() != self.model.expert_count
                    {
                        return Err(Error::Format(format!(
                            "reap-collect: block {bi} fire/wsum length mismatch with expert_count {}",
                            self.model.expert_count
                        )));
                    }
                    let fire_arr = blk.fire.iter().map(|&c| Json::from_u64(c)).collect();
                    let mut wsum_arr = Vec::with_capacity(blk.wsum.len());
                    for (ei, &w) in blk.wsum.iter().enumerate() {
                        let j = Json::from_f64(w).ok_or_else(|| {
                            Error::Format(format!(
                                "reap-collect: non-finite wsum ({w}) at block {bi} expert {ei}"
                            ))
                        })?;
                        wsum_arr.push(j);
                    }
                    blocks_json.push(Json::Object(vec![
                        ("token_passes".into(), Json::from_u64(blk.token_passes)),
                        ("fire".into(), Json::Array(fire_arr)),
                        ("wsum".into(), Json::Array(wsum_arr)),
                    ]));
                }
            }
        }
        let root = Json::Object(vec![
            ("schema".into(), Json::String(self.schema.clone())),
            (
                "model".into(),
                Json::Object(vec![
                    ("arch".into(), Json::String(self.model.arch.clone())),
                    ("block_count".into(), Json::from_u64(self.model.block_count as u64)),
                    ("expert_count".into(), Json::from_u64(self.model.expert_count as u64)),
                    (
                        "expert_used_count".into(),
                        Json::from_u64(self.model.expert_used_count as u64),
                    ),
                    ("hidden_size".into(), Json::from_u64(self.model.hidden_size as u64)),
                ]),
            ),
            ("total_tokens".into(), Json::from_u64(self.total_tokens)),
            (
                "criterion_meta".into(),
                Json::Object(vec![
                    (
                        "renormalize_router_weights".into(),
                        Json::Bool(self.criterion_meta.renormalize_router_weights),
                    ),
                    (
                        KEY_G4_SINGLE_SCALE.into(),
                        Json::Bool(self.criterion_meta.gemma4_single_scale),
                    ),
                    (
                        KEY_INK2_PASS_NORM.into(),
                        Json::Bool(self.criterion_meta.inkling2_loop_pass_norm),
                    ),
                    (
                        "nemotron_h_latent_norm".into(),
                        Json::Bool(self.criterion_meta.nemotron_h_latent_norm),
                    ),
                    (
                        "token_weight".into(),
                        Json::String(self.criterion_meta.token_weight.as_str().into()),
                    ),
                ]),
            ),
            ("blocks".into(), Json::Array(blocks_json)),
        ]);
        let mut s = root.to_json();
        s.push('\n');
        let bytes = s.into_bytes();
        if bytes.len() > MAX_REAP_JSON_BYTES {
            return Err(Error::Format(format!(
                "reap-collect: REAP artifact is {} bytes, over the {MAX_REAP_JSON_BYTES}-byte limit",
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    /// Read and strictly validate a `rustymetal.reap/1` file from disk, enforcing the `1 MiB`
    /// ceiling (`E2.1`) before allocating or parsing.
    pub fn from_file(path: &Path) -> Result<Self> {
        let meta =
            std::fs::metadata(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        if meta.len() > MAX_REAP_JSON_BYTES as u64 {
            return Err(Error::Format(format!(
                "reap-slice: REAP file {} is {} bytes, over the {MAX_REAP_JSON_BYTES}-byte limit",
                path.display(),
                meta.len()
            )));
        }
        let file =
            std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
        file.take((MAX_REAP_JSON_BYTES as u64) + 1)
            .read_to_end(&mut buf)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        if buf.len() > MAX_REAP_JSON_BYTES {
            return Err(Error::Format(format!(
                "reap-slice: REAP file {} is {} bytes, over the {MAX_REAP_JSON_BYTES}-byte limit",
                path.display(),
                meta.len().max(buf.len() as u64)
            )));
        }
        Self::from_json_bytes(&buf, Some(path))
    }

    /// Parse and strictly validate `rustymetal.reap/1` UTF-8 bytes (`E2.1`, `E2.2`, `E2.3`, `E2.14`).
    pub fn from_json_bytes(bytes: &[u8], display_path: Option<&Path>) -> Result<Self> {
        if bytes.len() > MAX_REAP_JSON_BYTES {
            let p = display_path.map_or_else(|| String::from("<memory>"), |p| p.display().to_string());
            return Err(Error::Format(format!(
                "reap-slice: REAP file {p} is {} bytes, over the {MAX_REAP_JSON_BYTES}-byte limit",
                bytes.len()
            )));
        }
        let root = json::parse_bytes(bytes).map_err(|e| {
            if e.message.starts_with("duplicate key ") {
                Error::Format(format!("reap-slice: REAP JSON contains {}", e.message))
            } else {
                Error::Format(format!("reap-slice: {e}"))
            }
        })?;
        let root_fields = root
            .as_object()
            .ok_or_else(|| Error::Format("reap-slice: REAP root must be a JSON object".into()))?;

        // E2.2: check schema presence and exact match first.
        match root.get("schema") {
            None => return Err(Error::Format("reap-slice: REAP file is missing schema".into())),
            Some(Json::String(s)) if s == REAP_SCHEMA => {}
            Some(Json::String(s)) => {
                return Err(Error::Format(format!(
                    "reap-slice: unsupported REAP schema {s:?} (expected {REAP_SCHEMA:?})"
                )));
            }
            Some(other) => {
                let raw = other.to_json();
                return Err(Error::Format(format!(
                    "reap-slice: unsupported REAP schema {raw:?} (expected {REAP_SCHEMA:?})"
                )));
            }
        }

        // E2.3: strict root key set.
        check_exact_keys(
            root_fields,
            &["schema", "model", "total_tokens", "criterion_meta", "blocks"],
        )?;

        let model_obj = root
            .get("model")
            .ok_or_else(|| Error::Format("reap-slice: REAP file is missing field \"model\"".into()))?;
        let model_fields = model_obj
            .as_object()
            .ok_or_else(|| Error::Format("reap-slice: REAP \"model\" must be an object".into()))?;
        check_exact_keys(
            model_fields,
            &[
                "arch",
                "block_count",
                "expert_count",
                "expert_used_count",
                "hidden_size",
            ],
        )?;
        let arch = model_obj
            .get("arch")
            .and_then(Json::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| Error::Format("reap-slice: REAP model.arch must be a non-empty string".into()))?
            .to_string();
        let block_count = need_usize(model_obj, "block_count")?;
        let expert_count = need_usize(model_obj, "expert_count")?;
        let expert_used_count = need_usize(model_obj, "expert_used_count")?;
        let hidden_size = need_usize(model_obj, "hidden_size")?;
        if expert_count == 0 {
            return Err(Error::Format(
                "reap-slice: REAP model.expert_count must be positive".into(),
            ));
        }

        let total_tokens = root.get("total_tokens").and_then(Json::as_u64).ok_or_else(|| {
            Error::Format("reap-slice: REAP total_tokens must be a non-negative integer".into())
        })?;
        if total_tokens == 0 {
            return Err(Error::Format("reap-slice: REAP file has total_tokens 0".into()));
        }

        let cm_obj = root.get("criterion_meta").ok_or_else(|| {
            Error::Format("reap-slice: REAP file is missing field \"criterion_meta\"".into())
        })?;
        let cm_fields = cm_obj.as_object().ok_or_else(|| {
            Error::Format("reap-slice: REAP \"criterion_meta\" must be an object".into())
        })?;
        check_exact_keys(
            cm_fields,
            &[
                "renormalize_router_weights",
                KEY_G4_SINGLE_SCALE,
                KEY_INK2_PASS_NORM,
                "nemotron_h_latent_norm",
                "token_weight",
            ],
        )?;
        let tw_raw = cm_obj
            .get("token_weight")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Format("reap-slice: criterion_meta.token_weight must be a string".into()))?;
        let token_weight = TokenWeight::parse(tw_raw).ok_or_else(|| {
            Error::Format(format!(
                "reap-slice: unsupported criterion_meta.token_weight {tw_raw:?}"
            ))
        })?;
        let criterion_meta = ReapCriterionMeta {
            renormalize_router_weights: need_bool(cm_obj, "renormalize_router_weights")?,
            gemma4_single_scale: need_bool(cm_obj, KEY_G4_SINGLE_SCALE)?,
            inkling2_loop_pass_norm: need_bool(cm_obj, KEY_INK2_PASS_NORM)?,
            nemotron_h_latent_norm: need_bool(cm_obj, "nemotron_h_latent_norm")?,
            token_weight,
        };

        let blocks_arr = root
            .get("blocks")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Format("reap-slice: REAP \"blocks\" must be an array".into()))?;
        if blocks_arr.len() != block_count {
            return Err(Error::Format(format!(
                "reap-slice: REAP blocks array length {} != REAP block_count {block_count}",
                blocks_arr.len()
            )));
        }
        let mut blocks = Vec::with_capacity(block_count);
        for (bi, entry) in blocks_arr.iter().enumerate() {
            if entry.is_null() {
                blocks.push(None);
                continue;
            }
            let b_fields = entry.as_object().ok_or_else(|| {
                Error::Format(format!("reap-slice: REAP blocks[{bi}] must be null or an object"))
            })?;
            check_exact_keys(b_fields, &["token_passes", "fire", "wsum"])?;
            let token_passes = entry
                .get("token_passes")
                .and_then(Json::as_u64)
                .ok_or_else(|| {
                    Error::Format(format!(
                        "reap-slice: REAP blocks[{bi}].token_passes must be a u64"
                    ))
                })?;
            let fire_json = entry
                .get("fire")
                .and_then(Json::as_array)
                .ok_or_else(|| Error::Format(format!("reap-slice: REAP blocks[{bi}].fire must be an array")))?;
            let wsum_json = entry
                .get("wsum")
                .and_then(Json::as_array)
                .ok_or_else(|| Error::Format(format!("reap-slice: REAP blocks[{bi}].wsum must be an array")))?;
            if fire_json.len() != expert_count || wsum_json.len() != expert_count {
                return Err(Error::Format(format!(
                    "reap-slice: REAP blocks[{bi}] fire/wsum lengths ({}/{}) != expert_count {expert_count}",
                    fire_json.len(),
                    wsum_json.len()
                )));
            }
            let mut fire = Vec::with_capacity(expert_count);
            for (ei, fv) in fire_json.iter().enumerate() {
                let c = fv.as_u64().ok_or_else(|| {
                    Error::Format(format!("reap-slice: REAP blocks[{bi}].fire[{ei}] must be a u64"))
                })?;
                fire.push(c);
            }
            let mut wsum = Vec::with_capacity(expert_count);
            for (ei, wv) in wsum_json.iter().enumerate() {
                let w = wv.as_f64().ok_or_else(|| {
                    Error::Format(format!(
                        "reap-slice: REAP blocks[{bi}].wsum[{ei}] must be a finite number"
                    ))
                })?;
                wsum.push(w);
            }
            blocks.push(Some(ReapBlock {
                token_passes,
                fire,
                wsum,
            }));
        }

        Ok(Self {
            schema: REAP_SCHEMA.into(),
            model: ReapModelMeta {
                arch,
                block_count,
                expert_count,
                expert_used_count,
                hidden_size,
            },
            total_tokens,
            criterion_meta,
            blocks,
        })
    }

    /// Verify block/expert dimensions (`E2.4`), dense-vs-MoE block topology (`E2.5`), and
    /// architecture-specific `criterion_meta` invariants (`E2.6`) against `spec`.
    pub fn validate_for_model(&self, spec: &ReapModelSpec) -> Result<()> {
        if self.model.block_count != spec.block_count {
            return Err(Error::Format(format!(
                "reap-slice: REAP block_count {} != model {}",
                self.model.block_count, spec.block_count
            )));
        }
        if self.model.expert_count != spec.expert_count {
            return Err(Error::Format(format!(
                "reap-slice: REAP expert_count {} != model {}",
                self.model.expert_count, spec.expert_count
            )));
        }
        if self.blocks.len() != spec.block_count || spec.block_is_moe.len() != spec.block_count {
            return Err(Error::Format(format!(
                "reap-slice: REAP blocks length {} != model {}",
                self.blocks.len(),
                spec.block_count
            )));
        }
        for (b, (reap_blk, &is_moe)) in self.blocks.iter().zip(&spec.block_is_moe).enumerate() {
            match (reap_blk.is_some(), is_moe) {
                (false, true) => {
                    return Err(Error::Format(format!(
                        "reap-slice: block {b} is null in REAP file but model block is MoE"
                    )));
                }
                (true, false) => {
                    return Err(Error::Format(format!(
                        "reap-slice: block {b} is present in REAP file but model block is dense"
                    )));
                }
                _ => {}
            }
        }
        let check_bool = |field: &str, got: bool, want: bool| -> Result<()> {
            if got != want {
                return Err(Error::Format(format!(
                    "reap-slice: criterion_meta.{field} is {got}, model requires {want}"
                )));
            }
            Ok(())
        };
        check_bool(
            "renormalize_router_weights",
            self.criterion_meta.renormalize_router_weights,
            true,
        )?;
        check_bool(KEY_G4_SINGLE_SCALE, self.criterion_meta.gemma4_single_scale, spec.is_gemma4)?;
        check_bool(
            KEY_INK2_PASS_NORM,
            self.criterion_meta.inkling2_loop_pass_norm,
            spec.is_inkling2_loop,
        )?;
        check_bool(
            "nemotron_h_latent_norm",
            self.criterion_meta.nemotron_h_latent_norm,
            spec.is_nemotron_h_latent,
        )?;
        if spec.is_inkling2_loop && self.criterion_meta.token_weight != TokenWeight::None {
            return Err(Error::Format(format!(
                "reap-slice: criterion_meta.token_weight is {:?}, model requires {:?}",
                self.criterion_meta.token_weight.as_str(),
                TokenWeight::None.as_str()
            )));
        }
        Ok(())
    }

    /// Validate `--keep-experts` / `--top-k` / `n_group` bounds (`E2.7–E2.9`) and compute the
    /// deterministic T0 per-block `keep_indices` in ascending expert ID order (`E2.16`).
    pub fn select_experts(
        &self,
        spec: &ReapModelSpec,
        keep_experts: usize,
        top_k_override: Option<usize>,
        criterion: ReapCriterion,
    ) -> Result<ReapSelectionPlan> {
        self.validate_for_model(spec)?;
        let e_tot = spec.expert_count;
        if keep_experts == 0 || keep_experts > e_tot {
            return Err(Error::InvalidArgument(format!("reap-slice: --keep-experts {keep_experts} is outside 1..={e_tot}")));
        }
        let n_group = spec.n_group.max(1);
        if n_group > 1 {
            if !spec.supports_grouped_selection {
                return Err(Error::Unsupported(
                    "reap-slice: grouped expert selection (n_group > 1) is only supported on DeepSeek2, Glm5Next, and KimiLinear".into(),
                ));
            }
            if !e_tot.is_multiple_of(n_group) {
                return Err(Error::Format(format!(
                    "reap-slice: model expert_count {e_tot} is not divisible by moe n_group {n_group}"
                )));
            }
            if !keep_experts.is_multiple_of(n_group) {
                return Err(Error::InvalidArgument(format!(
                    "reap-slice: --keep-experts {keep_experts} is not a multiple of moe n_group {n_group}"
                )));
            }
        }
        let max_k = if n_group > 1 {
            ((keep_experts / n_group).saturating_mul(spec.topk_group.max(1))).min(keep_experts)
        } else {
            keep_experts
        };
        let eff_top_k = top_k_override.unwrap_or(spec.expert_used_count);
        if eff_top_k == 0 || eff_top_k > max_k {
            return Err(Error::InvalidArgument(format!("reap-slice: --top-k {eff_top_k} is outside 1..={max_k}")));
        }

        let group_size = e_tot / n_group;
        let keep_per_group = keep_experts / n_group;
        let mut keep_per_block = Vec::with_capacity(spec.block_count);
        for (b, blk_opt) in self.blocks.iter().enumerate() {
            let Some(blk) = blk_opt else {
                keep_per_block.push(None);
                continue;
            };
            if blk.fire.len() != e_tot || blk.wsum.len() != e_tot {
                return Err(Error::Format(format!(
                    "reap-slice: block {b} fire/wsum length mismatch with expert_count {e_tot}"
                )));
            }
            let mut scores = Vec::with_capacity(e_tot);
            for e in 0..e_tot {
                let denom = match criterion {
                    ReapCriterion::ReapMean => blk.fire[e].max(1) as f64,
                    ReapCriterion::ReapMass => blk.token_passes.max(1) as f64,
                };
                let score = blk.wsum[e] / denom;
                if !score.is_finite() {
                    return Err(Error::Format(format!(
                        "reap-slice: criterion score is non-finite for block {b} expert {e}"
                    )));
                }
                scores.push(score);
            }
            let mut kept = Vec::with_capacity(keep_experts);
            for g in 0..n_group {
                let lo = g * group_size;
                let hi = lo + group_size;
                let mut cand: Vec<(usize, f64)> = (lo..hi).map(|e| (e, scores[e])).collect();
                cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                kept.extend(cand.into_iter().take(keep_per_group).map(|(e, _)| e));
            }
            kept.sort_unstable();
            keep_per_block.push(Some(kept));
        }

        Ok(ReapSelectionPlan { keep_experts, eff_top_k, keep_per_block })
    }

    /// Extend `blocks` with `None` up to `gguf_block_count` for GGUFs whose trailing
    /// `nextn_predict_layers` blocks are dense or had `nextn.*` tensors stripped.
    pub(crate) fn pad_trailing_dense_blocks(&mut self, gguf_block_count: usize) {
        if gguf_block_count > self.blocks.len() {
            self.blocks.resize(gguf_block_count, None);
            self.model.block_count = gguf_block_count;
        }
    }
}

pub(crate) fn parse_blk_prefix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (b_str, tail) = rest.split_once('.')?;
    let b = b_str.parse::<usize>().ok().filter(|&i| b_str == i.to_string())?;
    Some((b, tail))
}

pub(crate) fn gguf_usize_or_first(v: &Value) -> Option<usize> {
    if let Some(u) = v.as_u64() {
        return usize::try_from(u).ok();
    }
    v.as_array()
        .and_then(ArrayValue::to_u64s)
        .and_then(|vec| vec.into_iter().find(|&x| x > 0).or(Some(0)))
        .and_then(|u| usize::try_from(u).ok())
}

pub(crate) fn is_gguf_split_expert_stem(tn: &str) -> bool {
    tn.split_once('.').is_some_and(|(p, r)| {
        matches!(p, "ffn_gate" | "ffn_up" | "ffn_down" | "ffn_gate_up")
            && r.bytes().next().is_some_and(|c| c.is_ascii_digit())
    })
}

pub(crate) fn is_gguf_routed_moe_tail(tn: &str) -> bool {
    tn == "ffn_gate_inp.weight"
        || (!tn.contains("_shexp") && tn.contains("_exps."))
        || is_gguf_split_expert_stem(tn)
}

/// Inspect GGUF `{arch}.block_count` (`gguf_bc`) against `loaded_block_count`.
/// Fails closed (`Error::Unsupported`) if any unloaded trailing block `b in loaded_block_count..gguf_bc`
/// carries routed MoE tensors; otherwise returns `Ok(Some(gguf_bc))` when trailing `None` padding is needed.
pub(crate) fn check_gguf_trailing_blocks(g: &Gguf, loaded_block_count: usize) -> Result<Option<usize>> {
    let Some(arch) = g.get("general.architecture").and_then(Value::as_str) else {
        return Ok(None);
    };
    let Some(gguf_bc) = g.get(&format!("{arch}.block_count")).and_then(gguf_usize_or_first) else {
        return Ok(None);
    };
    if gguf_bc <= loaded_block_count {
        return Ok(None);
    }
    for t in g.tensors() {
        if let Some((b, tail)) = parse_blk_prefix(&t.name)
            && (loaded_block_count..gguf_bc).contains(&b)
            && is_gguf_routed_moe_tail(tail.strip_prefix("nextn.").unwrap_or(tail))
        {
            return Err(Error::Unsupported(format!(
                "reap-collect: GGUF trailing MTP block {b} carries unloaded MoE tensor {:?} and cannot be calibrated",
                t.name
            )));
        }
    }
    Ok(Some(gguf_bc))
}

/// Upfront pre-load refusal for GGUF architectures whose loader never instantiates `nextn_predict_layers`.
pub(crate) fn precheck_gguf_unloaded_mtp(g: &Gguf) -> Result<()> {
    let Some(arch) = g.get("general.architecture").and_then(Value::as_str) else {
        return Ok(());
    };
    if matches!(
        arch,
        "deepseek2" | "kimi_k2" | "mistral4" | "glm_moe_dsa" | "glm4_moe_lite" | "glm5next" | "glm5-next" | "qwen4exp" | "nemochonk"
    ) {
        return Ok(());
    }
    let mtp = g.get(&format!("{arch}.nextn_predict_layers")).and_then(gguf_usize_or_first).unwrap_or(0);
    let Some(bc) = g.get(&format!("{arch}.block_count")).and_then(gguf_usize_or_first) else {
        return Ok(());
    };
    if mtp > 0 && bc > mtp {
        let _ = check_gguf_trailing_blocks(g, bc - mtp)?;
    }
    Ok(())
}
