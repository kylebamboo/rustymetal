//! GGUF v3 `adapter.type = "moe_extent"` (`schema_version = 1`) writer and fail-closed validator
//! (`approved-spec.md` §3.1–3.2).
//!
//! CRITICAL: Always writes via [`GgufWriter::new`] (`general.alignment = 256u32`). NEVER uses
//! `GgufWriter::new_padded`, which collapses trailing `1` dims on `ΔE = 1` experts/routers.

use super::{
    is_valid_extent_id, is_valid_sha256_hex, open_nofollow_regular, read_exact_at_file,
    sha256_open_file, staging::atomic_write_file,
};
use crate::gguf::{self, ArrayValue, GgmlType, Header, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const EXTENT_SCHEMA_VERSION: u32 = 1;
pub const EXTENT_ALIGNMENT: u32 = 256;
pub const MAX_INDEX_CARD_BYTES: usize = 16 * 1024;
pub const MAX_ANCHOR_PROBES_BYTES: usize = 64 * 1024;
pub const ANCHOR_PROBE_COUNT: usize = 16;

/// Allowed `extent.core_arch` tags (`approved-spec.md` §3.1).
pub const ALLOWED_CORE_ARCHES: &[&str] = &[
    "gemma4",
    "lfm2moe",
    "qwen4exp",
    "deepseek2",
    "glm5next",
    "nemotron_h_moe",
];

/// Validated metadata of a sealed `.extent.gguf` v1 sidecar.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtentMetadata {
    pub schema_version: u32,
    pub id: String,
    pub core_arch: String,
    pub core_fingerprint_sha256: String,
    pub core_compat_sha256: String,
    pub target_layers: Vec<u32>,
    pub experts_added_per_layer: Vec<u32>,
    pub doc_count: u32,
    pub doc_sha256s: Vec<String>,
    pub index_card: String,
    pub anchor_probes: Vec<String>,
    pub exam_score_at_seal: f32,
    pub quant_policy: String,
    pub imatrix_used: bool,
    pub compacted_from: Option<Vec<String>>,
}

/// Allowlisted tensor roles inside `.extent.gguf` (`approved-spec.md` §3.2).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExtentTensorKind {
    RouterWeight,
    RouterBias,
    DownExpsScale,
    ExpProbsBias,
    GateExps,
    UpExps,
    DownExps,
    GateUpExps,
}

impl ExtentTensorKind {
    pub const fn expected_ndim(self) -> usize {
        match self {
            Self::RouterBias | Self::DownExpsScale | Self::ExpProbsBias => 1,
            Self::RouterWeight => 2,
            Self::GateExps | Self::UpExps | Self::DownExps | Self::GateUpExps => 3,
        }
    }

    pub const fn is_f32_control(self) -> bool {
        matches!(
            self,
            Self::RouterWeight | Self::RouterBias | Self::DownExpsScale | Self::ExpProbsBias
        )
    }

    pub fn tensor_name(self, layer: u32) -> String {
        let suffix = match self {
            Self::RouterWeight => "ffn_gate_inp.extent.weight",
            Self::RouterBias => "ffn_gate_inp.extent.bias",
            Self::DownExpsScale => "ffn_down_exps.extent.scale",
            Self::ExpProbsBias => "exp_probs_b.extent.bias",
            Self::GateExps => "ffn_gate_exps.extent.weight",
            Self::UpExps => "ffn_up_exps.extent.weight",
            Self::DownExps => "ffn_down_exps.extent.weight",
            Self::GateUpExps => "ffn_gate_up_exps.extent.weight",
        };
        format!("blk.{layer}.{suffix}")
    }
}

/// Parse an allowlisted extent tensor name `blk.{L}.<suffix>` into `(layer, kind)`.
pub fn parse_extent_tensor_name(name: &str) -> Option<(u32, ExtentTensorKind)> {
    let rest = name.strip_prefix("blk.")?;
    let (l_str, suffix) = rest.split_once('.')?;
    let layer: u32 = l_str.parse().ok()?;
    if l_str != layer.to_string() {
        return None;
    }
    let kind = match suffix {
        "ffn_gate_inp.extent.weight" => ExtentTensorKind::RouterWeight,
        "ffn_gate_inp.extent.bias" => ExtentTensorKind::RouterBias,
        "ffn_down_exps.extent.scale" => ExtentTensorKind::DownExpsScale,
        "exp_probs_b.extent.bias" => ExtentTensorKind::ExpProbsBias,
        "ffn_gate_exps.extent.weight" => ExtentTensorKind::GateExps,
        "ffn_up_exps.extent.weight" => ExtentTensorKind::UpExps,
        "ffn_down_exps.extent.weight" => ExtentTensorKind::DownExps,
        "ffn_gate_up_exps.extent.weight" => ExtentTensorKind::GateUpExps,
        _ => return None,
    };
    Some((layer, kind))
}

/// One tensor payload to serialize into `.extent.gguf` (`dims` are ggml innermost-first `ne`).
#[derive(Clone, Debug)]
pub struct ExtentTensorPayload {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// Validated tensor directory entry from [`inspect_extent_gguf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedExtentTensor {
    pub name: String,
    pub layer: u32,
    pub kind: ExtentTensorKind,
    pub ty: GgmlType,
    /// ggml innermost-first `ne`.
    pub dims: Vec<usize>,
    /// Absolute byte offset within the `.extent.gguf` file (`data_start + offset`).
    pub file_offset: u64,
    pub nbytes: usize,
}

/// Header-only parsed & validated `.extent.gguf` descriptor (header FD already closed).
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedExtentHeader {
    pub meta: ExtentMetadata,
    pub alignment: usize,
    pub data_start: usize,
    pub file_len: u64,
    pub file_sha256: String,
    pub tensors: Vec<ParsedExtentTensor>,
}

fn invalid_extent(path: &Path, reason: impl AsRef<str>) -> Error {
    Error::Format(format!(
        "extent: REFUSED: invalid extent '{}': {}",
        path.display(),
        reason.as_ref()
    ))
}

fn validate_metadata(meta: &ExtentMetadata) -> std::result::Result<(), String> {
    if meta.schema_version != EXTENT_SCHEMA_VERSION {
        return Err(format!(
            "unsupported extent.schema_version {} (expected {EXTENT_SCHEMA_VERSION})",
            meta.schema_version
        ));
    }
    if !is_valid_extent_id(&meta.id) {
        return Err(format!("invalid extent.id {:?} (expected [a-z0-9_-]{{1,64}})", meta.id));
    }
    if !ALLOWED_CORE_ARCHES.contains(&meta.core_arch.as_str()) {
        return Err(format!("unsupported extent.core_arch {:?}", meta.core_arch));
    }
    if !is_valid_sha256_hex(&meta.core_fingerprint_sha256) {
        return Err("extent.core_fingerprint_sha256 must be 64 lowercase hex chars".into());
    }
    if !is_valid_sha256_hex(&meta.core_compat_sha256) {
        return Err("extent.core_compat_sha256 must be 64 lowercase hex chars".into());
    }
    if meta.target_layers.is_empty() {
        return Err("extent.target_layers must not be empty".into());
    }
    for w in meta.target_layers.windows(2) {
        if w[1] <= w[0] {
            return Err("extent.target_layers must be strictly ascending".into());
        }
    }
    if meta.experts_added_per_layer.len() != meta.target_layers.len() {
        return Err(format!(
            "extent.experts_added_per_layer len {} != target_layers len {}",
            meta.experts_added_per_layer.len(),
            meta.target_layers.len()
        ));
    }
    for (&l, &de) in meta.target_layers.iter().zip(&meta.experts_added_per_layer) {
        if de == 0 || usize::try_from(de).is_err() || de as usize > crate::moe::MAX_EXPERTS {
            return Err(format!(
                "invalid experts_added_per_layer {de} at layer {l} (must be in 1..={})",
                crate::moe::MAX_EXPERTS
            ));
        }
    }
    if meta.doc_sha256s.len() != meta.doc_count as usize {
        return Err(format!(
            "extent.doc_count {} != doc_sha256s.len() {}",
            meta.doc_count,
            meta.doc_sha256s.len()
        ));
    }
    let mut seen_docs = BTreeSet::new();
    for d in &meta.doc_sha256s {
        if !is_valid_sha256_hex(d) {
            return Err(format!("invalid extent.doc_sha256s entry {d:?}"));
        }
        if !seen_docs.insert(d.as_str()) {
            return Err(format!("duplicate doc_sha256 {d} inside extent metadata"));
        }
    }
    if meta.index_card.len() > MAX_INDEX_CARD_BYTES {
        return Err(format!(
            "extent.index_card {} B exceeds {MAX_INDEX_CARD_BYTES} B limit",
            meta.index_card.len()
        ));
    }
    if meta.anchor_probes.len() != ANCHOR_PROBE_COUNT {
        return Err(format!(
            "extent.anchor_probes len {} != {ANCHOR_PROBE_COUNT}",
            meta.anchor_probes.len()
        ));
    }
    let probe_bytes: usize = meta.anchor_probes.iter().map(String::len).sum();
    if probe_bytes > MAX_ANCHOR_PROBES_BYTES {
        return Err(format!(
            "extent.anchor_probes total {probe_bytes} B exceeds {MAX_ANCHOR_PROBES_BYTES} B limit"
        ));
    }
    if !meta.exam_score_at_seal.is_finite() || !(0.0..=1.0).contains(&meta.exam_score_at_seal) {
        return Err(format!(
            "extent.exam_score_at_seal {} must be finite in [0, 1]",
            meta.exam_score_at_seal
        ));
    }
    if meta.quant_policy.is_empty() {
        return Err("extent.quant_policy must not be empty".into());
    }
    Ok(())
}

fn validate_tensor_decl(
    name: &str,
    ty: GgmlType,
    dims: &[usize],
    layer_deltas: &BTreeMap<u32, usize>,
) -> std::result::Result<(u32, ExtentTensorKind), String> {
    if ty == GgmlType::NVFP4 {
        return Err("NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into());
    }
    let (layer, kind) = parse_extent_tensor_name(name)
        .ok_or_else(|| format!("tensor {name:?} is outside the moe_extent allowlist"))?;
    let &delta_e = layer_deltas
        .get(&layer)
        .ok_or_else(|| format!("tensor {name:?} targets layer {layer} not in extent.target_layers"))?;
    if dims.len() != kind.expected_ndim() {
        return Err(format!(
            "tensor {name:?} collapsed or wrong dims {dims:?} (expected {}D; use GgufWriter::new)",
            kind.expected_ndim()
        ));
    }
    if dims.contains(&0) {
        return Err(format!("tensor {name:?} has zero dimension in {dims:?}"));
    }
    if dims.last().copied() != Some(delta_e) {
        return Err(format!(
            "tensor {name:?} outer dim {:?} != experts_added_per_layer {delta_e} at layer {layer}",
            dims.last()
        ));
    }
    if kind.is_f32_control() {
        if ty != GgmlType::F32 {
            return Err(format!(
                "control tensor {name:?} must be F32, got {}",
                ty.name()
            ));
        }
    } else if crate::offload::OffloadWeightFormat::from_ggml_type(ty).is_none() {
        return Err(format!(
            "expert tensor {name:?} has unsupported dtype {}",
            ty.name()
        ));
    }
    if ty.type_size() == 0 || !dims[0].is_multiple_of(ty.block_size()) {
        return Err(format!(
            "tensor {name:?} row_len {} not multiple of {} block {}",
            dims[0],
            ty.name(),
            ty.block_size()
        ));
    }
    Ok((layer, kind))
}

fn check_f32_bytes_finite(name: &str, bytes: &[u8]) -> std::result::Result<(), String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("F32 tensor {name:?} byte length {} not multiple of 4", bytes.len()));
    }
    for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err(format!("F32 tensor {name:?} contains non-finite value {v} at element {i}"));
        }
    }
    Ok(())
}

/// Write a validated GGUF v3 `.extent.gguf` file atomically using [`GgufWriter::new`]
/// (`general.alignment = 256u32`, NEVER `new_padded`).
pub fn write_extent_gguf(
    path: &Path,
    meta: &ExtentMetadata,
    tensors: &[ExtentTensorPayload],
) -> Result<String> {
    if let Err(reason) = validate_metadata(meta) {
        return Err(invalid_extent(path, reason));
    }
    let layer_deltas: BTreeMap<u32, usize> = meta
        .target_layers
        .iter()
        .zip(&meta.experts_added_per_layer)
        .map(|(&l, &de)| (l, de as usize))
        .collect();
    let mut specs = Vec::with_capacity(tensors.len());
    let mut per_layer_kinds: BTreeMap<u32, BTreeSet<ExtentTensorKind>> = BTreeMap::new();
    for t in tensors {
        if t.ty == GgmlType::NVFP4 {
            return Err(Error::Unsupported(
                "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
            ));
        }
        let (layer, kind) = validate_tensor_decl(&t.name, t.ty, &t.dims, &layer_deltas)
            .map_err(|r| invalid_extent(path, r))?;
        let spec = TensorSpec {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
        };
        let want = spec.nbytes()?;
        if t.bytes.len() != want {
            return Err(invalid_extent(
                path,
                format!("tensor {:?} byte length {} != expected {want}", t.name, t.bytes.len()),
            ));
        }
        if kind.is_f32_control() {
            check_f32_bytes_finite(&t.name, &t.bytes).map_err(|r| invalid_extent(path, r))?;
        }
        if !per_layer_kinds.entry(layer).or_default().insert(kind) {
            return Err(invalid_extent(
                path,
                format!("duplicate tensor {:?} for layer {layer}", t.name),
            ));
        }
        specs.push(spec);
    }
    for &l in &meta.target_layers {
        let kinds = per_layer_kinds.get(&l);
        if !kinds.is_some_and(|s| s.contains(&ExtentTensorKind::RouterWeight)) {
            return Err(invalid_extent(
                path,
                format!("missing required blk.{l}.ffn_gate_inp.extent.weight"),
            ));
        }
        if !kinds.is_some_and(|s| s.contains(&ExtentTensorKind::DownExps)) {
            return Err(invalid_extent(
                path,
                format!("missing required blk.{l}.ffn_down_exps.extent.weight"),
            ));
        }
        let has_gu = kinds.is_some_and(|s| s.contains(&ExtentTensorKind::GateUpExps));
        let has_up = kinds.is_some_and(|s| s.contains(&ExtentTensorKind::UpExps));
        let has_gate = kinds.is_some_and(|s| s.contains(&ExtentTensorKind::GateExps));
        if has_gu == has_up {
            return Err(invalid_extent(
                path,
                format!("layer {l} must provide exactly one of ffn_gate_up_exps or ffn_up_exps"),
            ));
        }
        if has_gu && has_gate {
            return Err(invalid_extent(
                path,
                format!("layer {l} cannot provide both ffn_gate_up_exps and ffn_gate_exps"),
            ));
        }
    }

    let mut kv: Vec<(String, Value)> = vec![
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("moe_extent".into())),
        ("general.alignment".into(), Value::U32(EXTENT_ALIGNMENT)),
        ("general.quantization_version".into(), Value::U32(2)),
        ("extent.schema_version".into(), Value::U32(meta.schema_version)),
        ("extent.id".into(), Value::String(meta.id.clone())),
        ("extent.core_arch".into(), Value::String(meta.core_arch.clone())),
        (
            "extent.core_fingerprint_sha256".into(),
            Value::String(meta.core_fingerprint_sha256.clone()),
        ),
        (
            "extent.core_compat_sha256".into(),
            Value::String(meta.core_compat_sha256.clone()),
        ),
        (
            "extent.target_layers".into(),
            Value::Array(ArrayValue::U32(meta.target_layers.clone())),
        ),
        (
            "extent.experts_added_per_layer".into(),
            Value::Array(ArrayValue::U32(meta.experts_added_per_layer.clone())),
        ),
        ("extent.doc_count".into(), Value::U32(meta.doc_count)),
        (
            "extent.doc_sha256s".into(),
            Value::Array(ArrayValue::String(meta.doc_sha256s.clone())),
        ),
        ("extent.index_card".into(), Value::String(meta.index_card.clone())),
        (
            "extent.anchor_probes".into(),
            Value::Array(ArrayValue::String(meta.anchor_probes.clone())),
        ),
        (
            "extent.exam_score_at_seal".into(),
            Value::F32(meta.exam_score_at_seal),
        ),
        ("extent.quant_policy".into(), Value::String(meta.quant_policy.clone())),
        ("extent.imatrix_used".into(), Value::Bool(meta.imatrix_used)),
    ];
    if let Some(ref cf) = meta.compacted_from {
        kv.push((
            "extent.compacted_from".into(),
            Value::Array(ArrayValue::String(cf.clone())),
        ));
    }

    let mut buf = Vec::new();
    let mut writer = GgufWriter::new(&mut buf, &kv, specs)?;
    for t in tensors {
        writer.write_tensor(&t.bytes)?;
    }
    writer.finish()?;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| super::unsafe_path_err(path))?;
    atomic_write_file(parent, fname, &buf)?;
    let digest = crate::sha256::format_hex(&crate::sha256::sha256(&buf));
    Ok(digest)
}

fn meta_get<'a>(h: &'a Header, key: &str) -> Option<&'a Value> {
    h.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn parse_metadata(h: &Header) -> std::result::Result<ExtentMetadata, String> {
    if h.version != 3 {
        return Err(format!("expected GGUF version 3, got {}", h.version));
    }
    if !h.alignment.is_power_of_two() || !(32..=65536).contains(&h.alignment) {
        return Err(format!(
            "general.alignment {} must be pow2 in 32..=65536",
            h.alignment
        ));
    }
    for (k, _) in &h.metadata {
        if k.starts_with("prism.hadamard.") {
            return Err("Hadamard-folded weights (prism.hadamard.*) unsupported".into());
        }
    }
    let req_str = |k: &str| -> std::result::Result<String, String> {
        meta_get(h, k)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| format!("missing string metadata {k:?}"))
    };
    if req_str("general.type").ok().as_deref() != Some("adapter")
        || req_str("adapter.type").ok().as_deref() != Some("moe_extent")
    {
        return Err(
            "not a GGUF MoE extent (general.type=\"adapter\", adapter.type=\"moe_extent\")".into(),
        );
    }
    let req_u32 = |k: &str| -> std::result::Result<u32, String> {
        match meta_get(h, k) {
            Some(Value::U32(v)) => Ok(*v),
            _ => Err(format!("missing u32 metadata {k:?}")),
        }
    };
    let req_u32_arr = |k: &str| -> std::result::Result<Vec<u32>, String> {
        match meta_get(h, k) {
            Some(Value::Array(ArrayValue::U32(v))) => Ok(v.clone()),
            _ => Err(format!("missing u32[] metadata {k:?}")),
        }
    };
    let req_str_arr = |k: &str| -> std::result::Result<Vec<String>, String> {
        match meta_get(h, k) {
            Some(Value::Array(ArrayValue::String(v))) => Ok(v.clone()),
            _ => Err(format!("missing string[] metadata {k:?}")),
        }
    };
    let exam_score_at_seal = match meta_get(h, "extent.exam_score_at_seal") {
        Some(Value::F32(v)) => *v,
        _ => return Err("missing f32 metadata \"extent.exam_score_at_seal\"".into()),
    };
    let imatrix_used = match meta_get(h, "extent.imatrix_used") {
        Some(Value::Bool(v)) => *v,
        _ => return Err("missing bool metadata \"extent.imatrix_used\"".into()),
    };
    let compacted_from = match meta_get(h, "extent.compacted_from") {
        None => None,
        Some(Value::Array(ArrayValue::String(v))) => Some(v.clone()),
        Some(_) => return Err("extent.compacted_from must be string[]".into()),
    };
    let meta = ExtentMetadata {
        schema_version: req_u32("extent.schema_version")?,
        id: req_str("extent.id")?,
        core_arch: req_str("extent.core_arch")?,
        core_fingerprint_sha256: req_str("extent.core_fingerprint_sha256")?,
        core_compat_sha256: req_str("extent.core_compat_sha256")?,
        target_layers: req_u32_arr("extent.target_layers")?,
        experts_added_per_layer: req_u32_arr("extent.experts_added_per_layer")?,
        doc_count: req_u32("extent.doc_count")?,
        doc_sha256s: req_str_arr("extent.doc_sha256s")?,
        index_card: req_str("extent.index_card")?,
        anchor_probes: req_str_arr("extent.anchor_probes")?,
        exam_score_at_seal,
        quant_policy: req_str("extent.quant_policy")?,
        imatrix_used,
        compacted_from,
    };
    validate_metadata(&meta)?;
    Ok(meta)
}

/// Inspect and strictly validate an `.extent.gguf` file without mapping it; closes the header FD
/// before returning (so mounted extents never leak header FDs under macOS `RLIMIT_NOFILE=256`).
pub fn inspect_extent_gguf(path: &Path) -> Result<ParsedExtentHeader> {
    let mut f = open_nofollow_regular(path)?;
    let (header, file_len) = gguf::parse_header_from_open_file(&mut f, path)
        .map_err(|e| invalid_extent(path, e.to_string()))?;
    let meta = parse_metadata(&header).map_err(|r| invalid_extent(path, r))?;
    let layer_deltas: BTreeMap<u32, usize> = meta
        .target_layers
        .iter()
        .zip(&meta.experts_added_per_layer)
        .map(|(&l, &de)| (l, de as usize))
        .collect();

    let mut tensors = Vec::with_capacity(header.tensors.len());
    let mut per_layer_kinds: BTreeMap<u32, BTreeSet<ExtentTensorKind>> = BTreeMap::new();
    let mut scratch = Vec::new();
    for t in &header.tensors {
        if t.ty == GgmlType::NVFP4 {
            return Err(Error::Unsupported(
                "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
            ));
        }
        let (layer, kind) = validate_tensor_decl(&t.name, t.ty, &t.dims, &layer_deltas)
            .map_err(|r| invalid_extent(path, r))?;
        let file_offset = u64::try_from(header.data_start)
            .ok()
            .and_then(|ds| ds.checked_add(u64::try_from(t.offset).ok()?))
            .ok_or_else(|| invalid_extent(path, format!("offset overflow on {:?}", t.name)))?;
        if file_offset.checked_add(t.nbytes as u64).is_none_or(|e| e > file_len) {
            return Err(invalid_extent(
                path,
                format!("tensor {:?} extends past EOF ({file_len})", t.name),
            ));
        }
        if kind.is_f32_control() {
            scratch.resize(t.nbytes, 0);
            read_exact_at_file(&mut f, file_offset, &mut scratch, path)?;
            check_f32_bytes_finite(&t.name, &scratch).map_err(|r| invalid_extent(path, r))?;
        }
        if !per_layer_kinds.entry(layer).or_default().insert(kind) {
            return Err(invalid_extent(
                path,
                format!("duplicate tensor {:?} for layer {layer}", t.name),
            ));
        }
        tensors.push(ParsedExtentTensor {
            name: t.name.clone(),
            layer,
            kind,
            ty: t.ty,
            dims: t.dims.clone(),
            file_offset,
            nbytes: t.nbytes,
        });
    }
    for &l in &meta.target_layers {
        let kinds = per_layer_kinds.get(&l);
        if !kinds.is_some_and(|s| s.contains(&ExtentTensorKind::RouterWeight)) {
            return Err(invalid_extent(
                path,
                format!("missing required blk.{l}.ffn_gate_inp.extent.weight"),
            ));
        }
        if !kinds.is_some_and(|s| s.contains(&ExtentTensorKind::DownExps)) {
            return Err(invalid_extent(
                path,
                format!("missing required blk.{l}.ffn_down_exps.extent.weight"),
            ));
        }
        let has_gu = kinds.is_some_and(|s| s.contains(&ExtentTensorKind::GateUpExps));
        let has_up = kinds.is_some_and(|s| s.contains(&ExtentTensorKind::UpExps));
        let has_gate = kinds.is_some_and(|s| s.contains(&ExtentTensorKind::GateExps));
        if has_gu == has_up {
            return Err(invalid_extent(
                path,
                format!("layer {l} must provide exactly one of ffn_gate_up_exps or ffn_up_exps"),
            ));
        }
        if has_gu && has_gate {
            return Err(invalid_extent(
                path,
                format!("layer {l} cannot provide both ffn_gate_up_exps and ffn_gate_exps"),
            ));
        }
    }
    let (file_sha256, hashed_len) = sha256_open_file(&mut f, path)?;
    if hashed_len != file_len {
        return Err(invalid_extent(
            path,
            format!("file size changed during inspection ({hashed_len} != {file_len})"),
        ));
    }
    drop(f);
    Ok(ParsedExtentHeader {
        meta,
        alignment: header.alignment,
        data_start: header.data_start,
        file_len,
        file_sha256,
        tensors,
    })
}
