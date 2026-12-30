//! External `--ple`/`--shard`/`--engram` GGUF shard resolution, absent PLE-only split checking,
//! and precomputed Engram compressed-vocabulary metadata parsing.

#![deny(unsafe_code)]

use super::addressing::HashedNgramConfig;
use crate::gguf::{ArrayValue, GgmlType, Gguf, TensorInfo, Value};
use crate::offload::{OffloadOptions, OffloadWeightFormat};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DEFAULT_ENGRAM_MULTIPLIERS: [u64; 9] = [
    0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb,
    0xd6e8_feb8_6659_fd93, 0xa076_1d64_78bd_642f, 0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3, 0x5899_65cc_7537_4cc3, 0x1d8e_4e27_c47d_124f,
];

/// Validated byte-range and format descriptor for one PLE or Engram table (`table_id: u16`).
#[derive(Clone, Debug, PartialEq)]
pub struct PleTensorDescriptor {
    pub table_id: u16,
    pub tensor_name: String,
    pub shard_path: PathBuf,
    pub data_offset: u64,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub format: OffloadWeightFormat,
    pub scale: Option<f32>,
    pub has_scale_tensor: bool,
}

impl PleTensorDescriptor {
    pub fn table_bytes(&self) -> u64 { (self.rows as u64).saturating_mul(self.row_bytes as u64) }
}

/// Return `Some(table_id)` when `name` is a PLE tensor (`per_layer_token_embd.{weight,scale}` or `blk.{id}.*`).
pub fn ple_only_tensor_table_id(name: &str) -> Option<u16> {
    if matches!(name, "per_layer_token_embd.weight" | "per_layer_token_embd.scale") { return Some(0); }
    let (idx, rest) = name.strip_prefix("blk.")?.split_once('.')?;
    let id = idx.parse::<u16>().ok().filter(|&i| idx == i.to_string())?;
    matches!(rest, "per_layer_token_embd.weight" | "per_layer_token_embd.scale").then_some(id)
}

/// True when `name` is a PLE or Engram lookup table tensor (or its `.scale`).
pub fn is_ple_table_tensor_name(name: &str) -> bool {
    if ple_only_tensor_table_id(name).is_some() || matches!(name, "engram.token_embd.weight" | "engram.token_embd.scale") {
        return true;
    }
    if let Some((idx, rest)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) && idx.parse::<u16>().is_ok_and(|i| idx == i.to_string()) {
        return matches!(rest, "engram.token_embd.weight" | "engram.token_embd.scale");
    }
    false
}

fn table_id_for_kind(name: &str, is_ple: bool) -> Option<(u16, String)> {
    match (is_ple, name) {
        (true, "per_layer_token_embd.weight") => Some((0, "per_layer_token_embd.scale".into())),
        (false, "engram.token_embd.weight") => Some((0, "engram.token_embd.scale".into())),
        _ => {
            let (idx, rest) = name.strip_prefix("blk.")?.split_once('.')?;
            let id = idx.parse::<u16>().ok().filter(|&i| idx == i.to_string())?;
            match (is_ple, rest) {
                (true, "per_layer_token_embd.weight") => Some((id, format!("blk.{id}.per_layer_token_embd.scale"))),
                (false, "engram.token_embd.weight") => Some((id, format!("blk.{id}.engram.token_embd.scale"))),
                _ => None,
            }
        }
    }
}

/// Validate optional `*.scale` (`finite F32 [1]`) via 4-byte `pread`; refuse missing `NVFP4` `.scale`; default `F8_E4M3` to `1.0_f32`.
pub fn validate_ple_scale(g: &Gguf, scale_name: &str, weight_ty: GgmlType) -> Result<Option<f32>> {
    match g.info(scale_name) {
        Some(st) => {
            if st.ty != GgmlType::F32 || st.shape() != [1] {
                return Err(Error::Format(format!("{scale_name} must be finite F32 [1], got {:?} {}", st.shape(), st.ty.name())));
            }
            let (_, shard_path, abs_off) = g.tensor_file_offset(scale_name)?;
            let f = std::fs::File::open(shard_path).map_err(|e| Error::Io(format!("{}: {e}", shard_path.display())))?;
            let mut buf = [0u8; 4];
            kernels::metal::sys::fs::read_exact_at(&f, &mut buf, abs_off as u64).map_err(|e| Error::Io(format!("{}: {e}", shard_path.display())))?;
            let sc = f32::from_le_bytes(buf);
            if !sc.is_finite() {
                return Err(Error::Format(format!("{scale_name} must be finite F32 [1], got {:?} {}", st.shape(), st.ty.name())));
            }
            Ok(Some(sc))
        }
        None if weight_ty == GgmlType::F8_E4M3 => Ok(Some(1.0_f32)),
        None if weight_ty == GgmlType::NVFP4 => {
            let wn = scale_name.strip_suffix(".scale").map_or_else(|| scale_name.to_string(), |b| format!("{b}.weight"));
            Err(Error::Unsupported(format!("GGUF tensor {wn:?} is NVFP4 and needs its weight scale tensor {scale_name:?}, which the file lacks (re-convert the model)")))
        }
        None => Ok(None),
    }
}

/// Build a validated [`PleTensorDescriptor`] from `g` for `tensor_name` (`table_id`).
pub fn descriptor_from_gguf(g: &Gguf, table_id: u16, tensor_name: &str, scale_name: &str) -> Result<PleTensorDescriptor> {
    descriptor_from_gguf_with_inherited_scale(g, table_id, tensor_name, scale_name, None)
}

fn descriptor_from_gguf_with_inherited_scale(g: &Gguf, table_id: u16, tensor_name: &str, scale_name: &str, inherited_scale: Option<f32>) -> Result<PleTensorDescriptor> {
    let (t, shard_path, abs_off) = g.tensor_file_offset(tensor_name)?;
    if t.dims.len() != 2 { return Err(Error::Format(format!("{tensor_name} must be 2-D, got ggml dims {:?}", t.dims))); }
    let (cols, rows) = (t.dims[0], t.dims[1]);
    let format = OffloadWeightFormat::from_ggml_type(t.ty).ok_or_else(|| Error::Unsupported(format!("GGUF tensor {tensor_name:?} is {}: supported quantised types are {}", t.ty.name(), crate::gguf::SUPPORTED_QUANT)))?;
    let row_bytes = format.row_bytes(cols).filter(|_| rows > 0).ok_or_else(|| Error::Format(format!("{tensor_name} dimensions [{rows}, {cols}] invalid for {} (block size {})", t.ty.name(), t.ty.block_size())))?;
    let end = rows.checked_mul(row_bytes).and_then(|tb| abs_off.checked_add(tb)).ok_or_else(|| Error::Format(format!("{tensor_name} byte range overflow")))?;
    let file_len = std::fs::metadata(shard_path).map_err(|e| Error::Io(format!("{}: {e}", shard_path.display())))?.len();
    if (end as u64) > file_len { return Err(Error::Format(format!("{}: {tensor_name} ends at {end} past file size {file_len}", shard_path.display()))); }
    let has_scale_tensor = g.info(scale_name).is_some();
    let scale = if !has_scale_tensor && let Some(sc) = inherited_scale { Some(sc) } else { validate_ple_scale(g, scale_name, t.ty)? };
    Ok(PleTensorDescriptor { table_id, tensor_name: tensor_name.into(), shard_path: shard_path.to_path_buf(), data_offset: abs_off as u64, rows, cols, row_bytes, format, scale, has_scale_tensor })
}

fn open_override_header(path: &Path, flag: &str) -> Result<Gguf> {
    Gguf::open_external_header(path).map_err(|err| match err {
        Error::Io(message) => Error::Io(format!("{flag}: {message}")),
        Error::Format(message) => Error::Format(format!("{flag}: {message}")),
        other => other,
    })
}

/// Resolve all `--ple` / `--shard` / `--engram` overrides into `BTreeMap<u16, PleTensorDescriptor>` via header-only opens.
pub fn resolve_external_overrides(opts: &OffloadOptions, backbone: Option<&Gguf>) -> Result<BTreeMap<u16, PleTensorDescriptor>> {
    let mut map = BTreeMap::new();
    for (path, is_ple) in opts.ple_shards().into_iter().map(|p| (p, true)).chain(opts.engram_shards().into_iter().map(|p| (p, false))) {
        let flag = if is_ple { "--ple" } else { "--engram" };
        let g = open_override_header(path, flag)?;
        let mut found_any = false;
        for t in g.tensors() {
            let Some((tid, scale_name)) = table_id_for_kind(&t.name, is_ple) else { continue };
            let mut inherited_sc = None;
            if let Some(bg) = backbone && bg.info(&scale_name).is_some() {
                if g.info(&scale_name).is_some() {
                    return Err(Error::Format(format!("{flag} shard {}: {scale_name} F32 [1] given in both the model and the {flag} shard", path.display())));
                }
                let bg_sc = validate_ple_scale(bg, &scale_name, t.ty)?;
                if bg.info(&t.name).is_none() { inherited_sc = bg_sc; }
            }
            map.insert(tid, descriptor_from_gguf_with_inherited_scale(&g, tid, &t.name, &scale_name, inherited_sc)?);
            found_any = true;
        }
        if !found_any {
            let req = if is_ple { "per_layer_token_embd.weight" } else { "engram.token_embd.weight" };
            return Err(Error::InvalidArgument(format!("offload: {flag} shard has no {req} ({flag} shard {}: missing tensor {req:?})", path.display())));
        }
    }
    Ok(map)
}

/// Fail-closed check for an absent numbered GGUF split when `--ple` is active.
pub fn validate_absent_ple_split(first_missing_1based: usize, split_count: usize, split_total: Option<usize>, found_tensors: &[TensorInfo], overrides: &BTreeMap<u16, PleTensorDescriptor>) -> Result<()> {
    let names = overrides.values().map(|d| (d.tensor_name.as_str(), d.has_scale_tensor));
    validate_absent_ple_split_names(first_missing_1based, split_count, split_total, found_tensors, names)
}

type PleOverrideNames = BTreeMap<u16, (String, bool)>;

pub(crate) fn read_ple_override_names(opts: &OffloadOptions) -> Result<(PleOverrideNames, u64)> {
    let mut names = BTreeMap::new();
    let mut bytes = BTreeMap::new();
    for path in opts.ple_shards() {
        let g = open_override_header(path, "--ple")?;
        let mut found = false;
        for tensor in g.tensors() {
            if let Some((id, scale)) = table_id_for_kind(&tensor.name, true) {
                found = true;
                names.insert(id, (tensor.name.clone(), g.info(&scale).is_some()));
                bytes.insert(id, tensor.nbytes as u64);
            }
        }
        if !found {
            return Err(Error::InvalidArgument(format!(
                "offload: --ple shard has no per_layer_token_embd.weight (--ple shard {}: missing tensor \"per_layer_token_embd.weight\")",
                path.display(),
            )));
        }
    }
    Ok((names, bytes.into_values().fold(0, u64::saturating_add)))
}

pub(crate) fn validate_absent_ple_split_names<'a>(
    first_missing_1based: usize, split_count: usize, split_total: Option<usize>,
    found_tensors: &[TensorInfo], names: impl Iterator<Item = (&'a str, bool)>,
) -> Result<()> {
    let mut ov = 0usize;
    for (name, has_scale) in names {
        if !found_tensors.iter().any(|t| t.name == name) { ov += 1; }
        if has_scale && let Some(sn) = name.strip_suffix(".weight").map(|b| format!("{b}.scale"))
            && !found_tensors.iter().any(|t| t.name == sn)
        {
            ov += 1;
        }
    }
    let Some(want) = split_total else {
        return Err(Error::Format(format!("GGUF split {first_missing_1based}/{split_count} missing non-PLE tensors (expected 0, found {}, overridden_ple={ov})", found_tensors.len())));
    };
    if found_tensors.len() > want || want - found_tensors.len() > ov {
        return Err(Error::Format(format!("GGUF split {first_missing_1based}/{split_count} missing non-PLE tensors (expected {want}, found {}, overridden_ple={ov})", found_tensors.len())));
    }
    Ok(())
}

/// Parse and validate the Engram GGUF metadata schema (`engram.*`), refusing missing `engram.vocab_map`.
pub fn parse_engram_metadata(g: &Gguf, table_id: u16) -> Result<(HashedNgramConfig, usize)> {
    let vocab_val = g.get("engram.vocab_map").ok_or_else(|| Error::Format("engram: missing compressed-vocab table \"engram.vocab_map\"; refusing to guess a Unicode normalisation".into()))?;
    let need_u64 = |key: &str| g.get(key).ok_or_else(|| Error::Format(format!("engram: missing metadata key \"{key}\"")))?.as_u64().ok_or_else(|| Error::Format(format!("engram: \"{key}\" must be u64")));
    let vmax = u32::try_from(need_u64("engram.token_vocab_size")?).ok().filter(|&x| x > 0).ok_or_else(|| Error::Format("engram: invalid engram.token_vocab_size".into()))?;
    let ngram_size = usize::try_from(need_u64("engram.ngram_size")?).unwrap_or(0);
    let heads_per_ngram = usize::try_from(need_u64("engram.heads_per_ngram")?).unwrap_or(0);
    let emb_len = usize::try_from(need_u64("engram.embedding_length")?).unwrap_or(0);
    let need_arr = |key: &str| g.get(key).ok_or_else(|| Error::Format(format!("engram: missing metadata key \"{key}\"")))?.as_array().and_then(ArrayValue::to_u64s).ok_or_else(|| Error::Format(format!("engram: \"{key}\" must be u64 array")));
    let (head_vocab_sizes, head_offsets) = (need_arr("engram.head_vocab_sizes")?, need_arr("engram.head_offsets")?);
    let vocab_map: Vec<u32> = match vocab_val.as_array() {
        Some(ArrayValue::U32(v)) => v.clone(),
        Some(a) => a.to_u64s().and_then(|u| u.into_iter().map(|x| u32::try_from(x).ok()).collect()).ok_or_else(|| Error::Format("engram: \"engram.vocab_map\" must be u32 array".into()))?,
        None => return Err(Error::Format("engram: \"engram.vocab_map\" must be u32 array".into())),
    };
    for (tid, &v) in vocab_map.iter().enumerate() {
        if v != u32::MAX && v >= vmax {
            return Err(Error::Format(format!("engram: \"engram.vocab_map\"[{tid}] = {v} >= compressed vocab size {vmax}")));
        }
    }
    let multipliers = g.get("engram.layer_multipliers").and_then(Value::as_array).and_then(ArrayValue::to_u64s)
        .unwrap_or_else(|| DEFAULT_ENGRAM_MULTIPLIERS[..ngram_size.min(DEFAULT_ENGRAM_MULTIPLIERS.len())].to_vec());
    Ok((HashedNgramConfig { table_id, ngram_size, heads_per_ngram, compressed_vocab_size: vmax, compression_map: vocab_map, multipliers, head_offsets, head_vocab_sizes }, emb_len))
}
