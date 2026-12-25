//! `edit.safetensors` low-rank spine bundle interchange (`layer<N>.<module>.{P,Q}`), loop-aware
//! region scaling ([`EditRegionScale`]), transactional in-memory WSP warm-start
//! ([`WeightEditSession::apply_edit_bundle`]), and offline streaming APFS CoW shard patcher
//! ([`patch_safetensors_dir_from_edit_bundle`]).

#[path = "edit_bundle_export.rs"]
mod export;
#[path = "edit_bundle_io.rs"]
pub(super) mod io;
#[path = "edit_bundle_patch.rs"]
mod patch_dir;
#[path = "edit_bundle_source.rs"]
mod patch_source;
#[path = "edit_bundle_staging.rs"]
mod staging;
#[path = "edit_bundle_targets.rs"]
pub(super) mod targets;

pub use export::{
    ExportEditsOpts, ExportFormat, ExportSummary, export_edits_to_adapter,
};
pub use patch_dir::{
    EditBundlePatchReport, PatchEditBundleOpts, PatchedTensorReport, format_patch_manifest_json,
    format_patch_report_json, patch_safetensors_dir_from_edit_bundle,
};
pub use reference::mxfp8::{Mxfp8FeedbackAudit, Mxfp8FeedbackOpts};
pub use targets::{
    EditModule, SafeTargetClass, check_safe_edit_target, classify_edit_target,
};

use super::atomic_io::write_atomic_file;
use super::low_rank::MAX_LOW_RANK;
use super::ops::EditOp;
use super::session::WeightEditSession;
use crate::nn::LlamaModel;
use crate::safetensors::{
    encode_raw_safetensors, parse_header_from_file, read_tensor_bytes_unmapped,
};
use crate::{Error, Result};
use reference::fp::{bf16_to_f32, f32_to_bf16};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

/// Output floating-point dtype for exported adapter / edit bundle weights (`f32` or `bf16`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExportDtype {
    #[default]
    F32,
    Bf16,
}

impl ExportDtype {
    pub const fn safetensors_dtype(self) -> &'static str {
        match self {
            ExportDtype::F32 => "F32",
            ExportDtype::Bf16 => "BF16",
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            ExportDtype::F32 => "f32",
            ExportDtype::Bf16 => "bf16",
        }
    }
}

/// One validated rank-`r` factor pair `ΔW = P Q^T` (`P: [out_features, r]`, `Q: [in_features, r]`).
#[derive(Clone, Debug, PartialEq)]
pub struct EditBundleEntry {
    pub layer: usize,
    pub module: EditModule,
    pub out_features: usize,
    pub in_features: usize,
    pub rank: usize,
    /// Row-major `[out_features, rank]` left factor in `f64`.
    pub p_f64: Vec<f64>,
    /// Row-major `[in_features, rank]` right factor in `f64`.
    pub q_f64: Vec<f64>,
}

impl EditBundleEntry {
    fn is_valid_noop(&self, gain: f64) -> bool {
        let zero_delta = gain == 0.0
            || self.p_f64.iter().all(|&x| x == 0.0)
            || self.q_f64.iter().all(|&x| x == 0.0);
        zero_delta
            && self.rank > 0
            && self.out_features.checked_mul(self.rank) == Some(self.p_f64.len())
            && self.in_features.checked_mul(self.rank) == Some(self.q_f64.len())
            && self.p_f64.iter().chain(&self.q_f64).all(|x| x.is_finite())
    }

    /// Canonical prefix `layer<N>.<module>`.
    pub fn bundle_key(&self) -> String {
        format!("layer{}.{}", self.layer, self.module.hf_name())
    }
}

/// Parsed, strictly validated `edit.safetensors` bundle (entries sorted by `(layer, module)`).
#[derive(Clone, Debug, PartialEq)]
pub struct EditBundle {
    pub entries: Vec<EditBundleEntry>,
    pub metadata: Vec<(String, String)>,
}

/// Loop-aware per-region gain schedule applied to bundle factors (`P_scaled = gain * P`).
///
/// Prevents flat gain overshoot across looped double-pass layers vs. single-pass coda / MTP layers.
#[derive(Clone, Debug, PartialEq)]
pub struct EditRegionScale {
    /// Gain for prelude layers (`layer < loop_layers.start`) or all non-MTP layers when
    /// `loop_layers` is `None`.
    pub default_scale: f64,
    /// Optional contiguous range of looped double-pass layers (e.g., `Some(26..54)` on GLM-5.4).
    pub loop_layers: Option<Range<usize>>,
    /// Gain for layers inside `loop_layers`.
    pub loop_scale: f64,
    /// Gain for post-loop single-pass coda layers (`loop_layers.end <= layer < num_hidden_layers`).
    pub coda_scale: f64,
    /// Gain for MTP block layers (`layer >= num_hidden_layers`, e.g., `layer78` on GLM-5.4).
    pub mtp_scale: f64,
}

impl Default for EditRegionScale {
    fn default() -> Self {
        Self {
            default_scale: 1.0,
            loop_layers: None,
            loop_scale: 1.0,
            coda_scale: 1.0,
            mtp_scale: 1.0,
        }
    }
}

impl EditRegionScale {
    /// Validate that all configured gains are finite and `loop_layers` (if set) is ordered.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("default_scale", self.default_scale),
            ("loop_scale", self.loop_scale),
            ("coda_scale", self.coda_scale),
            ("mtp_scale", self.mtp_scale),
        ] {
            if !val.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "EditRegionScale: {name} must be finite, got {val}"
                )));
            }
        }
        if let Some(r) = &self.loop_layers
            && r.start > r.end
        {
            return Err(Error::InvalidArgument(format!(
                "EditRegionScale: invalid loop_layers range {}..{}",
                r.start, r.end
            )));
        }
        Ok(())
    }

    /// Resolve the scalar gain for `layer` given optional `num_hidden_layers` (identifying MTP
    /// blocks at `layer >= num_hidden_layers`).
    pub fn scale_for_layer(&self, layer: usize, num_hidden_layers: Option<usize>) -> Result<f64> {
        self.validate()?;
        if num_hidden_layers.is_some_and(|n| layer >= n) {
            return Ok(self.mtp_scale);
        }
        if let Some(r) = &self.loop_layers {
            if r.contains(&layer) {
                return Ok(self.loop_scale);
            }
            if layer >= r.end {
                return Ok(self.coda_scale);
            }
        }
        Ok(self.default_scale)
    }
}

fn parse_bundle_tensor_key(name: &str) -> Result<(usize, EditModule, bool)> {
    let rest = name.strip_prefix("layer").ok_or_else(|| {
        Error::Format(format!(
            "edit bundle: invalid tensor key {name:?} (expected `layer<N>.<module>.{{P,Q}}`)"
        ))
    })?;
    let (layer_str, after_layer) = rest.split_once('.').ok_or_else(|| {
        Error::Format(format!(
            "edit bundle: invalid tensor key {name:?} (missing module after layer index)"
        ))
    })?;
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::Format(format!(
            "edit bundle: invalid layer index {layer_str:?} in key {name:?}"
        )));
    }
    let layer: usize = layer_str.parse().map_err(|_| {
        Error::Format(format!("edit bundle: layer index overflow in key {name:?}"))
    })?;
    let (module_str, side) = after_layer.rsplit_once('.').ok_or_else(|| {
        Error::Format(format!(
            "edit bundle: invalid tensor key {name:?} (missing `.P` or `.Q` suffix)"
        ))
    })?;
    let is_p = match side {
        "P" => true,
        "Q" => false,
        other => {
            return Err(Error::Format(format!(
                "edit bundle: invalid factor suffix {other:?} in key {name:?} (expected `P` or `Q`)"
            )));
        }
    };
    let module = check_safe_edit_target(module_str, false)?
        .ok_or_else(|| Error::Format(format!("edit bundle: unknown module {module_str:?} in key {name:?}")))?;
    Ok((layer, module, is_p))
}

fn decode_factor_f64(key: &str, dtype: &str, raw: &[u8]) -> Result<Vec<f64>> {
    match dtype {
        "F32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Format(format!("edit bundle: {key:?} F32 byte length not multiple of 4")));
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for &chunk in raw.as_chunks::<4>().0 {
                let v = f64::from(f32::from_le_bytes(chunk));
                if !v.is_finite() {
                    return Err(Error::Format(format!("edit bundle: non-finite value in {key:?}")));
                }
                out.push(v);
            }
            Ok(out)
        }
        "BF16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Format(format!("edit bundle: {key:?} BF16 byte length not multiple of 2")));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &chunk in raw.as_chunks::<2>().0 {
                let v = f64::from(bf16_to_f32(u16::from_le_bytes(chunk)));
                if !v.is_finite() {
                    return Err(Error::Format(format!("edit bundle: non-finite value in {key:?}")));
                }
                out.push(v);
            }
            Ok(out)
        }
        other => Err(Error::Format(format!(
            "edit bundle: unsupported factor dtype {other:?} for {key:?} (expected F32 or BF16)"
        ))),
    }
}

fn transpose_r_by_dim(vals: &[f64], rank: usize, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim * rank];
    for a in 0..rank {
        let src_row = &vals[a * dim..(a + 1) * dim];
        for d in 0..dim {
            out[d * rank + a] = src_row[d];
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FactorLayoutHint {
    DimByR,
    RByDim,
}

fn parse_factor_layout_hint(metadata: &[(String, String)]) -> Result<Option<FactorLayoutHint>> {
    for (k, v) in metadata {
        if k == "factor_layout" {
            return match v.as_str() {
                "dim_by_r" => Ok(Some(FactorLayoutHint::DimByR)),
                "r_by_dim" => Ok(Some(FactorLayoutHint::RByDim)),
                other => Err(Error::Format(format!(
                    "edit bundle: invalid __metadata__.factor_layout {other:?} (expected \"dim_by_r\" or \"r_by_dim\")"
                ))),
            };
        }
    }
    Ok(None)
}

/// Parse and strictly validate an `edit.safetensors` bundle using unmapped file I/O (zero GPU init).
pub fn parse_edit_bundle_safetensors(path: &Path) -> Result<EditBundle> {
    let (data_start, tensors, metadata) = parse_header_from_file(path)?;
    let layout_hint = parse_factor_layout_hint(&metadata)?;
    type RawFactor = (Vec<usize>, Vec<f64>);
    let mut pairs: BTreeMap<(usize, EditModule), (Option<RawFactor>, Option<RawFactor>)> =
        BTreeMap::new();

    for info in &tensors {
        let (layer, module, is_p) = parse_bundle_tensor_key(&info.name)?;
        if info.shape.len() != 2 || info.shape[0] == 0 || info.shape[1] == 0 {
            return Err(Error::Format(format!(
                "edit bundle: {:?} must be a non-empty 2-D tensor, got shape {:?}",
                info.name, info.shape
            )));
        }
        let raw = read_tensor_bytes_unmapped(path, data_start, info)?;
        let vals = decode_factor_f64(&info.name, &info.dtype, &raw)?;
        let slot = pairs.entry((layer, module)).or_default();
        if is_p {
            if slot.0.replace((info.shape.clone(), vals)).is_some() {
                return Err(Error::Format(format!("edit bundle: duplicate key {:?}", info.name)));
            }
        } else if slot.1.replace((info.shape.clone(), vals)).is_some() {
            return Err(Error::Format(format!("edit bundle: duplicate key {:?}", info.name)));
        }
    }

    if pairs.is_empty() {
        return Err(Error::Format(format!(
            "edit bundle {} contains no factor pairs",
            path.display()
        )));
    }

    let mut entries = Vec::with_capacity(pairs.len());
    for ((layer, module), (p_opt, q_opt)) in pairs {
        let prefix = format!("layer{layer}.{}", module.hf_name());
        let (p_shape, p_raw) = p_opt.ok_or_else(|| {
            Error::Format(format!("edit bundle: unpaired {prefix}.Q missing matching {prefix}.P"))
        })?;
        let (q_shape, q_raw) = q_opt.ok_or_else(|| {
            Error::Format(format!("edit bundle: unpaired {prefix}.P missing matching {prefix}.Q"))
        })?;

        let axis1_match = p_shape[1] == q_shape[1];
        let axis0_match = p_shape[0] == q_shape[0];
        let axis1_valid = axis1_match && (1..=MAX_LOW_RANK).contains(&p_shape[1]);
        let axis0_valid = axis0_match && (1..=MAX_LOW_RANK).contains(&p_shape[0]);

        let use_transposed = match layout_hint {
            Some(FactorLayoutHint::DimByR) => {
                if !axis1_match {
                    return Err(Error::Format(format!(
                        "edit bundle: {prefix} P shape {p_shape:?} and Q shape {q_shape:?} do not share rank under factor_layout=\"dim_by_r\""
                    )));
                }
                if !axis1_valid {
                    return Err(Error::Format(format!(
                        "edit bundle: {prefix} rank {} must be in 1..={MAX_LOW_RANK}",
                        p_shape[1]
                    )));
                }
                false
            }
            Some(FactorLayoutHint::RByDim) => {
                if !axis0_match {
                    return Err(Error::Format(format!(
                        "edit bundle: {prefix} P shape {p_shape:?} and Q shape {q_shape:?} do not share rank under factor_layout=\"r_by_dim\""
                    )));
                }
                if !axis0_valid {
                    return Err(Error::Format(format!(
                        "edit bundle: {prefix} rank {} must be in 1..={MAX_LOW_RANK}",
                        p_shape[0]
                    )));
                }
                true
            }
            None => match (axis1_valid, axis0_valid) {
                (true, false) => false,
                (false, true) => true,
                (true, true) => {
                    return Err(Error::Format(format!(
                        "edit bundle: {prefix} ambiguous factor shapes P={p_shape:?} Q={q_shape:?} with both shared axes in 1..={MAX_LOW_RANK}; set __metadata__.factor_layout to \"dim_by_r\" or \"r_by_dim\""
                    )));
                }
                (false, false) => {
                    if axis1_match || axis0_match {
                        let bad_r = match (axis1_match, axis0_match) {
                            (true, true) => p_shape[1].min(p_shape[0]),
                            (true, false) => p_shape[1],
                            (false, true) => p_shape[0],
                            (false, false) => unreachable!(),
                        };
                        return Err(Error::Format(format!(
                            "edit bundle: {prefix} rank {bad_r} must be in 1..={MAX_LOW_RANK}"
                        )));
                    }
                    return Err(Error::Format(format!(
                        "edit bundle: {prefix} P shape {p_shape:?} and Q shape {q_shape:?} do not share rank"
                    )));
                }
            },
        };

        let (out_features, in_features, rank, p_f64, q_f64) = if !use_transposed {
            (p_shape[0], q_shape[0], p_shape[1], p_raw, q_raw)
        } else {
            let r = p_shape[0];
            let p_norm = transpose_r_by_dim(&p_raw, r, p_shape[1]);
            let q_norm = transpose_r_by_dim(&q_raw, r, q_shape[1]);
            (p_shape[1], q_shape[1], r, p_norm, q_norm)
        };

        entries.push(EditBundleEntry {
            layer,
            module,
            out_features,
            in_features,
            rank,
            p_f64,
            q_f64,
        });
    }

    Ok(EditBundle { entries, metadata })
}

/// Atomically serialize `entries` and optional `__metadata__` into an `edit.safetensors` file
/// (encoded as `F32` `[dim, r]` factors via [`write_atomic_file`], zero GPU init).
pub fn save_edit_bundle_safetensors(
    path: &Path,
    entries: &[EditBundleEntry],
    metadata: &[(&str, &str)],
) -> Result<()> {
    save_edit_bundle_safetensors_with_dtype(path, entries, ExportDtype::F32, metadata)
}

/// Atomically serialize `entries` and optional `__metadata__` into an `edit.safetensors` file
/// with explicit factor [`ExportDtype`] (`F32` or `Bf16`, zero GPU init).
pub fn save_edit_bundle_safetensors_with_dtype(
    path: &Path,
    entries: &[EditBundleEntry],
    dtype: ExportDtype,
    metadata: &[(&str, &str)],
) -> Result<()> {
    save_edit_bundle_safetensors_with_dtype_and_inputs(path, entries, dtype, metadata, &[])
}

pub(in crate::wsp::edit_bundle) fn save_edit_bundle_safetensors_with_dtype_and_inputs(
    path: &Path,
    entries: &[EditBundleEntry],
    dtype: ExportDtype,
    metadata: &[(&str, &str)],
    active_inputs: &[&Path],
) -> Result<()> {
    if entries.is_empty() {
        return Err(Error::InvalidArgument("save_edit_bundle_safetensors: entries must be non-empty".into()));
    }
    let mut seen = BTreeMap::new();
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(entries.len() * 2);

    let encode_vals = |vals: &[f64], label: &str| -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(vals.len() * if dtype == ExportDtype::F32 { 4 } else { 2 });
        for &v in vals {
            let vf = v as f32;
            if !v.is_finite() || !vf.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "save_edit_bundle_safetensors: non-finite value in {label}"
                )));
            }
            match dtype {
                ExportDtype::F32 => bytes.extend_from_slice(&vf.to_le_bytes()),
                ExportDtype::Bf16 => {
                    let bits = f32_to_bf16(vf);
                    if !bf16_to_f32(bits).is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "save_edit_bundle_safetensors: non-finite BF16 value in {label}"
                        )));
                    }
                    bytes.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        Ok(bytes)
    };

    for e in entries {
        if e.rank == 0 || e.rank > MAX_LOW_RANK {
            return Err(Error::InvalidArgument(format!(
                "save_edit_bundle_safetensors: {} rank {} must be in 1..={MAX_LOW_RANK}",
                e.bundle_key(),
                e.rank
            )));
        }
        if e.out_features == 0 || e.in_features == 0 {
            return Err(Error::InvalidArgument(format!(
                "save_edit_bundle_safetensors: {} dimensions must be non-zero",
                e.bundle_key()
            )));
        }
        if e.out_features.checked_mul(e.rank) != Some(e.p_f64.len()) {
            return Err(Error::InvalidArgument(format!(
                "save_edit_bundle_safetensors: {}.P length {} != {} * {}",
                e.bundle_key(),
                e.p_f64.len(),
                e.out_features,
                e.rank
            )));
        }
        if e.in_features.checked_mul(e.rank) != Some(e.q_f64.len()) {
            return Err(Error::InvalidArgument(format!(
                "save_edit_bundle_safetensors: {}.Q length {} != {} * {}",
                e.bundle_key(),
                e.q_f64.len(),
                e.in_features,
                e.rank
            )));
        }
        if seen.insert((e.layer, e.module), ()).is_some() {
            return Err(Error::InvalidArgument(format!(
                "save_edit_bundle_safetensors: duplicate entry {}",
                e.bundle_key()
            )));
        }
        let prefix = e.bundle_key();
        let p_bytes = encode_vals(&e.p_f64, &format!("{prefix}.P"))?;
        let q_bytes = encode_vals(&e.q_f64, &format!("{prefix}.Q"))?;
        owned.push((format!("{prefix}.P"), vec![e.out_features, e.rank], p_bytes));
        owned.push((format!("{prefix}.Q"), vec![e.in_features, e.rank], q_bytes));
    }

    let mut has_layout_meta = false;
    let mut meta_out: Vec<(&str, &str)> = Vec::with_capacity(metadata.len() + 1);
    for &(k, v) in metadata {
        if k == "factor_layout" {
            if v != "dim_by_r" {
                return Err(Error::InvalidArgument(format!(
                    "save_edit_bundle_safetensors: contradictory factor_layout metadata {v:?} (writer always emits canonical \"dim_by_r\")"
                )));
            }
            has_layout_meta = true;
        }
        meta_out.push((k, v));
    }
    if !has_layout_meta {
        meta_out.push(("factor_layout", "dim_by_r"));
    }

    let st_dtype = dtype.safetensors_dtype();
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(name, shape, bytes)| (name.as_str(), st_dtype, shape.as_slice(), bytes.as_slice()))
        .collect();
    let encoded = encode_raw_safetensors(&refs, &meta_out)?;
    write_atomic_file(path, "edit-bundle", &encoded, active_inputs)
}

impl WeightEditSession {
    /// Transactionally apply a parsed [`EditBundle`] scaled by `region_scale` into a live
    /// [`LlamaModel`] via [`EditOp::AddLowRank`].
    ///
    /// Wraps all factor applications in a nested snapshot frame so any validation, dimension,
    /// `routed_experts_only`, or `MAX_UNDO_SLICE_BYTES` error unwinds cleanly to the exact
    /// pre-call state. When invoked inside an outer [`Self::snapshot`] frame, calling
    /// [`Self::rollback`] on the outer frame restores every edited weight `0-ULP` bit-identically.
    pub fn apply_edit_bundle(
        &mut self,
        model: &mut LlamaModel,
        bundle: &EditBundle,
        region_scale: &EditRegionScale,
        include_mtp: bool,
    ) -> Result<usize> {
        region_scale.validate()?;
        if bundle.entries.is_empty() {
            return Err(Error::InvalidArgument(
                "apply_edit_bundle: edit bundle contains no entries".into(),
            ));
        }
        let num_layers = super::detach::wsp_num_layers(model);
        self.snapshot();
        let mut applied = 0usize;
        let res: Result<()> = (|| {
            for entry in &bundle.entries {
                if entry.layer >= num_layers {
                    if !include_mtp {
                        continue;
                    }
                    return Err(Error::Unsupported(format!(
                        "apply_edit_bundle: MTP layer {} is outside in-memory {num_layers}-layer model",
                        entry.layer
                    )));
                }
                let gain = region_scale.scale_for_layer(entry.layer, Some(num_layers))?;
                if gain == 0.0 {
                    continue;
                }
                let mut u_f64 = Vec::with_capacity(entry.p_f64.len());
                for &v in &entry.p_f64 {
                    let scaled = v * gain;
                    if !scaled.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "apply_edit_bundle: non-finite scaled factor for {}",
                            entry.bundle_key()
                        )));
                    }
                    u_f64.push(scaled);
                }
                let target = entry.module.column_target().ok_or_else(|| {
                    Error::Unsupported(format!(
                        "apply_edit_bundle: in-memory WeightEditSession does not yet support module {:?}",
                        entry.module.hf_name()
                    ))
                })?;
                let op = EditOp::AddLowRank {
                    layer: entry.layer,
                    target,
                    cols: None,
                    rank: entry.rank,
                    u_f64,
                    v_f64: entry.q_f64.clone(),
                };
                self.apply(model, &op)?;
                applied += 1;
            }
            Ok(())
        })();
        if let Err(e) = res {
            return match self.rollback(model) {
                Ok(_) => Err(e),
                Err(rb_err) => {
                    model.wsp_mutated = true;
                    model.wsp_patch_digest = None;
                    model.wsp_edit_epoch = model.wsp_edit_epoch.wrapping_add(1);
                    Err(Error::Internal(format!(
                        "apply_edit_bundle failed ({e}); rollback also failed ({rb_err}); model weights may be partially mutated"
                    )))
                }
            };
        }
        self.commit();
        Ok(applied)
    }
}
