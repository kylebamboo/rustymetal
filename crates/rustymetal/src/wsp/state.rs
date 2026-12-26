//! 0-ULP `session.json` (`schema_version: 1`) serialization, validation, and atomic persistence
//! for [`WeightEditSession`] (`docs/FP_CONTRACT_WSP.md` §11.2).

use super::atomic_io::{MAX_WSP_JSON_BYTES, read_bounded_utf8, write_atomic_file};
use super::identity::W0Identity;
use super::low_rank::{decode_f64_hex, encode_f64_hex, ple_identity_of_model};
use super::ops::{TargetKey, dot_f64, norm_f64};
use super::report::{
    ParsedReplayOp, canonical_patch_digest, parse_ops_array, serialize_replay_op,
};
use super::report_replay::prevalidate_and_detach_ops;
use super::session::{TensorTarget, WeightEditSession};
use super::state_ext::{
    check_ple_identity_match, parse_committed_keys_json, serialize_committed_keys_json,
    validate_committed_keys_against_model,
};
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::ple_store::PleIdentity;
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const SESSION_JSON_FORMAT: &str = "rustymetal.wsp.session/1";
pub const SESSION_SCHEMA_VERSION: u64 = 1;
const MAX_BASIS_VECTORS_PER_TARGET: usize = 1024;
const MAX_SESSION_OPS: usize = 65_536;
const ORTHONORMAL_TOL: f64 = 1e-9;

/// Verbatim refusal when saving/loading session state on a model without a safetensors `W0Identity`.
pub const MISSING_W0_IDENTITY_ERR: &str =
    "WSP session state persistence requires a safetensors checkpoint loaded from disk (no W0 header digest)";

/// Verbatim refusal when loading session state onto an already-edited model.
pub const DIRTY_MODEL_LOAD_ERR: &str =
    "cannot load WSP session state onto an already-edited model; reload clean base W0 first";

/// Parsed and pre-lock-validated `session.json` (`schema_version: 1`).
#[derive(Clone, Debug)]
pub struct ParsedSessionState {
    pub w0_identity: W0Identity,
    pub ple_identity: Option<PleIdentity>,
    pub collinearity_floor: f64,
    pub protected_ffn_basis: BTreeMap<usize, Vec<Vec<f64>>>,
    pub committed_basis: BTreeMap<(usize, TensorTarget), Vec<Vec<f64>>>,
    pub committed_keys: BTreeMap<TargetKey, Vec<Vec<f64>>>,
    pub ops: Vec<ParsedReplayOp>,
}

fn bad_basis_hex(field: &str) -> Error {
    Error::Format(format!(
        "session.json {field}: expected 16-char lowercase hex finite orthonormal f64"
    ))
}

fn parse_basis_vec(arr: &Json, expected_len: usize, field: &str) -> Result<Vec<f64>> {
    let elems = arr.as_array().ok_or_else(|| bad_basis_hex(field))?;
    if elems.len() != expected_len {
        return Err(bad_basis_hex(field));
    }
    let mut out = Vec::with_capacity(expected_len);
    for e in elems {
        let v = decode_f64_hex(e).ok_or_else(|| bad_basis_hex(field))?;
        out.push(v);
    }
    Ok(out)
}

fn check_orthonormal_with(vecs: &[Vec<f64>], g: Option<&[f64]>, field: &str) -> Result<()> {
    let inner = |a: &[f64], b: &[f64]| -> f64 {
        match g {
            None => dot_f64(a, b),
            Some(gains) => {
                let mut s = 0.0_f64;
                for ((&x, &y), &gi) in a.iter().zip(b.iter()).zip(gains.iter()) {
                    s += (gi * x) * (gi * y);
                }
                s
            }
        }
    };
    let vnorm = |v: &[f64]| -> f64 {
        match g {
            None => norm_f64(v),
            Some(gains) => {
                let scaled: Vec<f64> = v.iter().zip(gains.iter()).map(|(&x, &gi)| gi * x).collect();
                norm_f64(&scaled)
            }
        }
    };

    for (i, vi) in vecs.iter().enumerate() {
        if let Some(gains) = g
            && vi.iter().zip(gains.iter()).any(|(&x, &gi)| gi == 0.0 && x != 0.0)
        {
            return Err(bad_basis_hex(field));
        }
        let n = vnorm(vi);
        if !n.is_finite() || (n - 1.0_f64).abs() > ORTHONORMAL_TOL {
            return Err(bad_basis_hex(field));
        }
        for vj in &vecs[..i] {
            let d = inner(vi, vj);
            if !d.is_finite() || d.abs() > ORTHONORMAL_TOL {
                return Err(bad_basis_hex(field));
            }
        }
    }
    Ok(())
}

fn num_experts_at_layer(model: &LlamaModel, layer: usize) -> Option<usize> {
    super::detach::wsp_num_experts_at_layer(model, layer)
}

impl ParsedSessionState {
    /// Read and validate a `session.json` (`schema_version: 1`) from disk (bounded `<= 256 MiB`).
    /// Performs JSON parsing and structural/hex/protected-orthonormality checks before any model
    /// lock is acquired.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = read_bounded_utf8(path, MAX_WSP_JSON_BYTES)?;
        Self::parse_str(&text)
    }

    /// Parse and validate a `session.json` (`schema_version: 1`) JSON string.
    pub fn parse_str(text: &str) -> Result<Self> {
        let root = json::parse(text)?;
        Self::parse_json(&root)
    }

    /// Parse and validate a pre-parsed [`Json`] document as `session.json` (`schema_version: 1`).
    pub(crate) fn parse_json(root: &Json) -> Result<Self> {
        if root.as_object().is_none() {
            return Err(Error::Format("session.json: root must be a JSON object".into()));
        }
        let ver = root
            .get("schema_version")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Format("session.json: missing field schema_version".into()))?;
        if ver != SESSION_SCHEMA_VERSION {
            return Err(Error::Unsupported(format!(
                "session.json schema_version {ver} is not supported; expected 1"
            )));
        }
        if let Some(fmt_v) = root.get("format") {
            let s = fmt_v
                .as_str()
                .ok_or_else(|| Error::Format("session.json: format must be a string".into()))?;
            if s != SESSION_JSON_FORMAT {
                return Err(Error::Format(format!(
                    "session.json: unsupported format {s:?}; expected {SESSION_JSON_FORMAT:?}"
                )));
            }
        }

        let w0_val = root
            .get("w0_identity")
            .ok_or_else(|| Error::Format("session.json: missing field w0_identity".into()))?;
        let w0_identity = W0Identity::from_json(w0_val)?;

        let floor_val = root.get("collinearity_floor_f64_bits_hex").ok_or_else(|| {
            Error::Format(
                "session.json: collinearity_floor_f64_bits_hex is non-finite or outside (0, 1]"
                    .into(),
            )
        })?;
        let collinearity_floor = decode_f64_hex(floor_val)
            .filter(|&f| f > 0.0 && f <= 1.0)
            .ok_or_else(|| {
                Error::Format(
                    "session.json: collinearity_floor_f64_bits_hex is non-finite or outside (0, 1]"
                        .into(),
                )
            })?;

        let d_model = w0_identity.hidden_size;
        let max_vecs = d_model.min(MAX_BASIS_VECTORS_PER_TARGET);

        let prot_obj = root
            .get("protected_ffn_basis")
            .and_then(Json::as_object)
            .ok_or_else(|| {
                Error::Format("session.json: protected_ffn_basis must be an object".into())
            })?;
        let mut protected_ffn_basis: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
        let mut seen_prot_layers = BTreeSet::new();
        for (k, v) in prot_obj {
            let layer: usize = k.parse().map_err(|_| {
                Error::Format(format!(
                    "session.json: protected_ffn_basis invalid layer key {k:?}"
                ))
            })?;
            if layer >= w0_identity.num_layers || !seen_prot_layers.insert(layer) {
                return Err(Error::Format(format!(
                    "session.json: protected_ffn_basis layer {layer} invalid or duplicate"
                )));
            }
            let arr = v
                .as_array()
                .ok_or_else(|| bad_basis_hex("protected_ffn_basis"))?;
            if arr.len() > max_vecs {
                return Err(bad_basis_hex("protected_ffn_basis"));
            }
            let mut vecs = Vec::with_capacity(arr.len());
            for item in arr {
                vecs.push(parse_basis_vec(item, d_model, "protected_ffn_basis")?);
            }
            check_orthonormal_with(&vecs, None, "protected_ffn_basis")?;
            if !vecs.is_empty() {
                protected_ffn_basis.insert(layer, vecs);
            }
        }

        let comm_arr = root
            .get("committed_basis")
            .and_then(Json::as_array)
            .ok_or_else(|| {
                Error::Format("session.json: committed_basis must be an array".into())
            })?;
        let mut committed_basis: BTreeMap<(usize, TensorTarget), Vec<Vec<f64>>> = BTreeMap::new();
        for item in comm_arr {
            if item.as_object().is_none() {
                return Err(Error::Format(
                    "session.json: committed_basis entry must be an object".into(),
                ));
            }
            let layer = item
                .get("layer")
                .and_then(Json::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    Error::Format("session.json: committed_basis entry missing integer layer".into())
                })?;
            if layer >= w0_identity.num_layers {
                return Err(Error::Format(format!(
                    "session.json: committed_basis layer {layer} out of range"
                )));
            }
            let tgt_str = item
                .get("target")
                .and_then(Json::as_str)
                .ok_or_else(|| {
                    Error::Format("session.json: committed_basis entry missing string target".into())
                })?;
            let expert_val = item.get("expert");
            let target = match tgt_str {
                "attn_out" => {
                    if expert_val.is_some_and(|v| !v.is_null()) {
                        return Err(Error::Format(
                            "session.json: committed_basis attn_out must have null expert".into(),
                        ));
                    }
                    TensorTarget::AttnOut
                }
                "shared_down" => {
                    if expert_val.is_some_and(|v| !v.is_null()) {
                        return Err(Error::Format(
                            "session.json: committed_basis shared_down must have null expert".into(),
                        ));
                    }
                    TensorTarget::SharedDown
                }
                "expert_down" => {
                    let e = expert_val
                        .and_then(Json::as_u64)
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            Error::Format(
                                "session.json: committed_basis expert_down requires integer expert"
                                    .into(),
                            )
                        })?;
                    TensorTarget::ExpertDown(e)
                }
                other => {
                    return Err(Error::Format(format!(
                        "session.json: committed_basis unknown target {other:?}"
                    )));
                }
            };
            if committed_basis.contains_key(&(layer, target)) {
                return Err(Error::Format(format!(
                    "session.json: duplicate committed_basis entry for layer {layer} {tgt_str}"
                )));
            }
            let vecs_arr = item
                .get("vectors_f64_bits_hex")
                .and_then(Json::as_array)
                .ok_or_else(|| bad_basis_hex("committed_basis"))?;
            if vecs_arr.len() > max_vecs {
                return Err(bad_basis_hex("committed_basis"));
            }
            let mut vecs = Vec::with_capacity(vecs_arr.len());
            for v in vecs_arr {
                vecs.push(parse_basis_vec(v, d_model, "committed_basis")?);
            }
            if !vecs.is_empty() {
                committed_basis.insert((layer, target), vecs);
            }
        }

        let ple_identity = match root.get("ple_identity") {
            None | Some(Json::Null) => None,
            Some(pv) => Some(PleIdentity::from_json(pv)?),
        };

        // `committed_keys` absent defaults to `[]`; non-array or malformed fails closed.
        let committed_keys = match root.get("committed_keys") {
            None => BTreeMap::new(),
            Some(ck) => parse_committed_keys_json(ck, w0_identity.num_layers)?,
        };

        let ops_arr = root
            .get("ops")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Format("session.json: ops must be an array".into()))?;
        if ops_arr.len() > MAX_SESSION_OPS {
            return Err(Error::Format(format!(
                "session.json: ops count {} exceeds maximum {MAX_SESSION_OPS}",
                ops_arr.len()
            )));
        }
        let ops = parse_ops_array(ops_arr, "session.json", true)?;

        Ok(Self {
            w0_identity,
            ple_identity,
            collinearity_floor,
            protected_ffn_basis,
            committed_basis,
            committed_keys,
            ops,
        })
    }
}

pub(crate) fn serialize_session_state_json(
    session: &WeightEditSession,
    model: &LlamaModel,
) -> Result<String> {
    session.verify_model(model)?;
    let open = session.open_snapshots();
    if open > 0 {
        return Err(Error::InvalidArgument(format!(
            "cannot save WSP session state while {open} uncommitted snapshot frame(s) are open; commit or rollback first"
        )));
    }
    let w0_id = model
        .w0_identity
        .as_ref()
        .ok_or_else(|| Error::Unsupported(MISSING_W0_IDENTITY_ERR.into()))?;

    let max_vecs = model.config.hidden_size.min(MAX_BASIS_VECTORS_PER_TARGET);
    for (&layer, vecs) in session.protected_ffn_basis_map() {
        if vecs.len() > max_vecs {
            return Err(Error::InvalidArgument(format!(
                "session.json: protected_ffn_basis at layer {layer} has {} vectors, exceeding maximum {max_vecs}",
                vecs.len()
            )));
        }
    }
    for (&(layer, target), vecs) in session.committed_basis_map() {
        if vecs.len() > max_vecs {
            return Err(Error::InvalidArgument(format!(
                "session.json: committed_basis at layer {layer} {target:?} has {} vectors, exceeding maximum {max_vecs}",
                vecs.len()
            )));
        }
    }
    if session.applied_ops.len() > MAX_SESSION_OPS {
        return Err(Error::InvalidArgument(format!(
            "session.json: ops count {} exceeds maximum {MAX_SESSION_OPS}",
            session.applied_ops.len()
        )));
    }

    let prot_fields: Vec<(String, Json)> = session
        .protected_ffn_basis_map()
        .iter()
        .filter(|(_, vecs)| !vecs.is_empty())
        .map(|(&layer, vecs)| {
            let arr = Json::Array(
                vecs.iter()
                    .map(|v| Json::Array(v.iter().map(|&x| encode_f64_hex(x)).collect()))
                    .collect(),
            );
            (layer.to_string(), arr)
        })
        .collect();

    let comm_items: Vec<Json> = session
        .committed_basis_map()
        .iter()
        .filter(|(_, vecs)| !vecs.is_empty())
        .map(|(&(layer, target), vecs)| {
            let (tgt_str, expert_json) = match target {
                TensorTarget::AttnOut => ("attn_out", Json::Null),
                TensorTarget::SharedDown => ("shared_down", Json::Null),
                TensorTarget::ExpertDown(e) => ("expert_down", Json::from_u64(e as u64)),
            };
            let vecs_json = Json::Array(
                vecs.iter()
                    .map(|v| Json::Array(v.iter().map(|&x| encode_f64_hex(x)).collect()))
                    .collect(),
            );
            Json::Object(vec![
                ("layer".into(), Json::from_u64(layer as u64)),
                ("target".into(), Json::String(tgt_str.into())),
                ("expert".into(), expert_json),
                ("vectors_f64_bits_hex".into(), vecs_json),
            ])
        })
        .collect();

    let (is_inkling2, is_lfm2) = (session.is_inkling2(), session.is_lfm2());
    let ops_json: Vec<Json> = session
        .applied
        .iter()
        .zip(&session.applied_ops)
        .map(|(a, op)| {
            serialize_replay_op(a, op, &session.decoder_prefix, session.moe_layout, is_inkling2, is_lfm2, session.shared_expert_plural_layers.contains(&a.target.layer()))
        })
        .collect();

    let committed_keys_json = serialize_committed_keys_json(session.committed_keys_map())?;
    let ple_id_json = ple_identity_of_model(model).map_or(Json::Null, |p| p.to_json());
    let root = Json::Object(vec![
        ("format".into(), Json::String(SESSION_JSON_FORMAT.into())),
        ("schema_version".into(), Json::from_u64(SESSION_SCHEMA_VERSION)),
        ("w0_identity".into(), w0_id.to_json()),
        ("ple_identity".into(), ple_id_json),
        (
            "collinearity_floor_f64_bits_hex".into(),
            encode_f64_hex(session.collinearity_floor()),
        ),
        ("protected_ffn_basis".into(), Json::Object(prot_fields)),
        ("committed_basis".into(), Json::Array(comm_items)),
        ("committed_keys".into(), committed_keys_json),
        ("ops".into(), Json::Array(ops_json)),
    ]);
    Ok(root.to_json())
}

fn save_session_state_with_limit(
    session: &WeightEditSession,
    model: &LlamaModel,
    path: &Path,
    active_inputs: &[&Path],
    max_json_bytes: u64,
) -> Result<()> {
    let text = serialize_session_state_json(session, model)?;
    if (text.len() as u64) > max_json_bytes {
        return Err(Error::InvalidArgument(format!(
            "WSP file {} exceeds maximum allowed size ({max_json_bytes} bytes)",
            path.display()
        )));
    }
    write_atomic_file(path, "session", text.as_bytes(), active_inputs)
}

pub(crate) fn save_session_state(
    session: &WeightEditSession,
    model: &LlamaModel,
    path: &Path,
    active_inputs: &[&Path],
) -> Result<()> {
    save_session_state_with_limit(session, model, path, active_inputs, MAX_WSP_JSON_BYTES)
}

pub(crate) fn check_w0_identity_match(
    model: &LlamaModel,
    expected: &W0Identity,
) -> Result<()> {
    let loaded = model
        .w0_identity
        .as_ref()
        .ok_or_else(|| Error::Unsupported(MISSING_W0_IDENTITY_ERR.into()))?;
    // PLE provenance is checked separately so differences report the bound shard digest.
    let base_expected = W0Identity { ple_identity: loaded.ple_identity.clone(), ..expected.clone() };
    if loaded != &base_expected {
        return Err(Error::InvalidArgument(format!(
            "WSP model identity mismatch: state expects W0 digest {}, loaded model has {}",
            expected.w0_sha256, loaded.w0_sha256
        )));
    }
    Ok(())
}

pub(crate) fn load_parsed_session_state(
    model: &mut LlamaModel,
    parsed: ParsedSessionState,
    allow_routed_experts: bool,
) -> Result<WeightEditSession> {
    load_session_state_with_policy(model, parsed, allow_routed_experts, false)
}

pub(super) fn load_session_state_with_policy(
    model: &mut LlamaModel, parsed: ParsedSessionState, allow_routed_experts: bool, routed_only: bool,
) -> Result<WeightEditSession> {
    if model.wsp_mutated {
        return Err(Error::InvalidArgument(DIRTY_MODEL_LOAD_ERR.into()));
    }
    check_w0_identity_match(model, &parsed.w0_identity)?;
    check_ple_identity_match(model, parsed.ple_identity.as_ref())?;
    super::mutate::check_wsp_supported(model)?;
    validate_committed_keys_against_model(model, &parsed.committed_keys)?;
    if model.gemma4.as_ref().is_some_and(|g4| g4.ple.is_some() || g4.layers.iter().any(|l| l.ple.is_some()))
        && (!parsed.protected_ffn_basis.is_empty() || !parsed.committed_basis.is_empty())
    {
        return Err(Error::Unsupported(super::ops::GEMMA4_PLE_DIRECTIONAL_ERR.into()));
    }
    if super::ops::has_glm5_mhc(model)
        && (!parsed.protected_ffn_basis.is_empty() || !parsed.committed_basis.is_empty())
    {
        return Err(Error::Unsupported(super::ops::GLM5_MHC_DIRECTIONAL_ERR.into()));
    }
    for entry in &parsed.ops {
        super::ops::check_safe_edit_op(&entry.op, allow_routed_experts)?;
        if routed_only {
            WeightEditSession::check_routed_only_op(&entry.op)?;
        }
    }

    let src_dir = model.source_dir.clone();
    prevalidate_and_detach_ops(model, src_dir.as_deref(), &parsed.ops)?;

    let mut session = WeightEditSession::with_collinearity_floor(model, parsed.collinearity_floor)?;
    if allow_routed_experts {
        session.set_allow_routed_experts(true);
    }

    session.set_routed_experts_only(routed_only);

    // Validate all basis entries against `model` (including exact pullback inner product) BEFORE
    // mutating any weights.
    for (&(layer, target), vecs) in &parsed.committed_basis {
        if let TensorTarget::ExpertDown(e) = target {
            let Some(num_e) = num_experts_at_layer(model, layer) else {
                return Err(Error::Format(format!(
                    "session.json: committed_basis expert_down at non-MoE layer {layer}"
                )));
            };
            if e >= num_e {
                return Err(Error::Format(format!(
                    "session.json: committed_basis expert {e} out of range for layer {layer} ({num_e} experts)"
                )));
            }
        }
        let g = session.pullback_gain(layer, target);
        check_orthonormal_with(vecs, g, "committed_basis")?;
    }

    session.snapshot();
    for entry in &parsed.ops {
        if let Err(e) = session.apply(model, &entry.op) {
            return match session.rollback(model) {
                Ok(_) => {
                    model.wsp_mutated = false;
                    model.wsp_patch_digest = None;
                    Err(e)
                }
                Err(rb_err) => {
                    model.wsp_mutated = true;
                    model.wsp_patch_digest = None;
                    model.wsp_edit_epoch = model.wsp_edit_epoch.wrapping_add(1);
                    Err(Error::Internal(format!(
                        "WSP session replay failed ({e}); rollback also failed ({rb_err}); model weights may be partially mutated"
                    )))
                }
            };
        }
    }
    let _ = session.commit();

    // Install exact `f64::from_bits` basis maps and committed keys without re-running MGS.
    session.install_restored_bases(parsed.protected_ffn_basis, parsed.committed_basis);
    session.install_restored_committed_keys(parsed.committed_keys);

    if !session.applied_ops.is_empty() {
        model.wsp_mutated = true;
        model.wsp_patch_digest = Some(canonical_patch_digest(
            &session.applied_ops,
            session.collinearity_floor(),
        ));
    }
    Ok(session)
}

impl WeightEditSession {
    /// Atomically persist `session.json` (`schema_version: 1`) to `path` (`open_snapshots() == 0`
    /// and safetensors `W0Identity` required).
    pub fn save_state(&self, model: &LlamaModel, path: impl AsRef<Path>) -> Result<()> {
        save_session_state(self, model, path.as_ref(), &[])
    }

    /// Like [`WeightEditSession::save_state`], additionally refusing destinations that alias any
    /// path in `active_inputs`.
    pub fn save_state_with_active_inputs(
        &self,
        model: &LlamaModel,
        path: impl AsRef<Path>,
        active_inputs: &[&Path],
    ) -> Result<()> {
        save_session_state(self, model, path.as_ref(), active_inputs)
    }

    /// Load `session.json` (`schema_version: 1`) from `path`, verify `W0Identity`, validate
    /// orthonormal bases, enforce default safe-target policy (`allow_routed_experts = false`),
    /// replay `ops[]` atomically, and restore MGS bases 0-ULP without re-MGS.
    pub fn load_state(model: &mut LlamaModel, path: impl AsRef<Path>) -> Result<Self> {
        let parsed = ParsedSessionState::from_file(path.as_ref())?;
        Self::load_parsed_state(model, parsed)
    }

    /// Like [`Self::load_state`], with explicit opt-in for routed MoE expert targets
    /// (`MoeDown` / `Gemma4MoeDown`) when `allow_routed_experts` is `true`.
    pub fn load_state_with_routed_experts(
        model: &mut LlamaModel,
        path: impl AsRef<Path>,
        allow_routed_experts: bool,
    ) -> Result<Self> {
        let parsed = ParsedSessionState::from_file(path.as_ref())?;
        Self::load_parsed_state_with_routed_experts(model, parsed, allow_routed_experts)
    }

    /// Resume a session from an already-parsed [`ParsedSessionState`] (`allow_routed_experts = false`).
    pub fn load_parsed_state(
        model: &mut LlamaModel,
        parsed: ParsedSessionState,
    ) -> Result<Self> {
        load_parsed_session_state(model, parsed, false)
    }

    /// Like [`Self::load_parsed_state`], with explicit opt-in for routed MoE expert targets.
    pub fn load_parsed_state_with_routed_experts(
        model: &mut LlamaModel,
        parsed: ParsedSessionState,
        allow_routed_experts: bool,
    ) -> Result<Self> {
        load_parsed_session_state(model, parsed, allow_routed_experts)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::wsp::ops::{ColumnTarget, EditOp};
    use crate::{Array, Device, Dtype, safetensors};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!(
            "rustymetal-wsp-state-ut-{}-{}-{n}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_tiny_dense(dir: &Path) {
        let (v, d, h, hkv, hd, f) = (8usize, 8usize, 2usize, 1usize, 4usize, 12usize);
        let cfg = format!(
            r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
            "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
            "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut arrs: Vec<(String, Array)> = Vec::new();
        let mut add = |name: &str, shape: &[usize], center: f32| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    center + (((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.2
                })
                .collect();
            arrs.push((
                name.to_string(),
                Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16),
            ));
        };
        add("model.embed_tokens.weight", &[v, d], 0.0);
        add("model.layers.0.self_attn.q_proj.weight", &[h * hd, d], 0.0);
        add("model.layers.0.self_attn.k_proj.weight", &[hkv * hd, d], 0.0);
        add("model.layers.0.self_attn.v_proj.weight", &[hkv * hd, d], 0.0);
        add("model.layers.0.self_attn.o_proj.weight", &[d, h * hd], 0.0);
        add("model.layers.0.self_attn.q_norm.weight", &[hd], 1.0);
        add("model.layers.0.self_attn.k_norm.weight", &[hd], 1.0);
        add("model.layers.0.mlp.gate_proj.weight", &[f, d], 0.0);
        add("model.layers.0.mlp.up_proj.weight", &[f, d], 0.0);
        add("model.layers.0.mlp.down_proj.weight", &[d, f], 0.0);
        add("model.layers.0.input_layernorm.weight", &[d], 1.0);
        add("model.layers.0.post_attention_layernorm.weight", &[d], 1.0);
        add("model.norm.weight", &[d], 1.0);
        let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
        safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    }

    #[test]
    fn save_state_enforces_reader_caps_and_preserves_existing_file() {
        let dir = temp_dir("caps");
        let model_dir = dir.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        write_tiny_dense(&model_dir);
        let model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();

        let state_path = dir.join("session.json");
        let sentinel = b"{\"sentinel\":\"preserve-me\"}";
        std::fs::write(&state_path, sentinel).unwrap();

        // 1. Exceeding per-target basis vector cap (`min(hidden_size=8, 1024) = 8`).
        let mut sess = WeightEditSession::new(&model).unwrap();
        let mut prot = BTreeMap::new();
        prot.insert(0usize, vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 9]);
        sess.install_restored_bases(prot, BTreeMap::new());
        let err = sess.save_state(&model, &state_path).unwrap_err().to_string();
        assert!(err.contains("exceeding maximum 8"), "unexpected basis cap error: {err}");
        assert_eq!(std::fs::read(&state_path).unwrap(), sentinel);

        // 2. Exceeding `MAX_SESSION_OPS` (`65_536`).
        let mut sess_ops = WeightEditSession::new(&model).unwrap();
        let dummy_op = EditOp::ScaleColumns {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: vec![0],
            scale: 1.0,
        };
        sess_ops.applied_ops = vec![dummy_op; MAX_SESSION_OPS + 1];
        let err = sess_ops.save_state(&model, &state_path).unwrap_err().to_string();
        assert!(err.contains("exceeds maximum 65536"), "unexpected ops cap error: {err}");
        assert_eq!(std::fs::read(&state_path).unwrap(), sentinel);

        // 3. Exceeding serialized JSON byte cap (`MAX_WSP_JSON_BYTES` path via `save_session_state_with_limit`).
        let sess_ok = WeightEditSession::new(&model).unwrap();
        let err = save_session_state_with_limit(&sess_ok, &model, &state_path, &[], 32)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds maximum allowed size (32 bytes)"), "unexpected size cap error: {err}");
        assert_eq!(std::fs::read(&state_path).unwrap(), sentinel);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
