//! Safetensors shard header parser (`File::read_exact`, zero Metal mappings), source index
//! discovery, and patch validation for [`super::save_patched_safetensors`].

use super::super::writer::INDEX_FILE;
use super::{PatchSource, PatchTensor};
use crate::alloc::Storage;
use crate::json::{self, Json};
use crate::safetensors::keys;
use crate::{Dtype, Error, Result};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct ShardTensorInfo {
    pub(crate) name: String,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) begin: usize,
    pub(crate) end: usize,
}

pub(crate) struct ParsedShardHeader {
    pub(super) data_start: usize,
    pub(crate) tensors: Vec<ShardTensorInfo>,
    pub(super) by_name: HashMap<String, usize>,
    pub(crate) metadata: Vec<(String, String)>,
}

pub(super) struct ValidatedPatch {
    pub(super) storage: Arc<Storage>,
    pub(super) start_byte: usize,
    pub(super) byte_len: usize,
}

pub(super) struct SourcePlan {
    pub(super) indexed: bool,
    pub(super) shards: Vec<String>,
    /// `tensor_name -> shard_name` (populated when `indexed` or `shards.len() > 1`).
    pub(super) weight_map: Vec<(String, String)>,
    pub(super) all_tensor_names: HashSet<String>,
    pub(super) total_size: u64,
    pub(super) total_parameters: Option<u64>,
    pub(super) parsed_headers: HashMap<String, ParsedShardHeader>,
}

fn dtype_st_name(dt: Dtype) -> &'static str {
    match dt {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::U32 => "U32",
    }
}

fn format_dtype_size(name: &str) -> Option<usize> {
    Some(match name {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "I64" | "U64" | "F64" => 8,
        _ => return None,
    })
}

pub(crate) fn is_weight_file(name: &str) -> bool {
    name.starts_with("model") && name.ends_with(".safetensors")
}

pub(crate) fn bad_weight_map_shard_name(name: &str) -> bool {
    name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.starts_with('.')
}

/// Verbatim refusal string for patched safetensors export (`--save-checkpoint` / dir-out
/// `apply-edits`) on quantized or mixed-precision HF checkpoints (`approved-spec`).
pub const MIXED_HF_SAVE_CHECKPOINT_ERR: &str = "--save-checkpoint is not supported on quantized/mixed HF checkpoints; use edits.json with --wsp-patch or convert via hf-to-gguf --outtype bf16 --text-only and export with --save-gguf";

/// Returns `true` iff `root` (a parsed HF `config.json`) declares an Inkling 2 / Inkling 2 Loop
/// model (`inkling2{,_loop,_text,_loop_text}` or `architectures` matching `Inkling2{,Loop}For*`).
pub fn is_inkling2_hf_config(root: &Json) -> bool {
    let mt_match = |j: &Json| {
        j.get("model_type").and_then(Json::as_str).is_some_and(|m| {
            matches!(m, "inkling2" | "inkling2_loop" | "inkling2_text" | "inkling2_loop_text")
        })
    };
    let arch_match = |j: &Json| {
        j.get("architectures").and_then(Json::as_array).is_some_and(|arr| {
            arr.iter().filter_map(Json::as_str).any(|a| {
                a.starts_with("Inkling2For") || a.starts_with("Inkling2LoopFor")
            })
        })
    };
    mt_match(root)
        || arch_match(root)
        || root
            .get("text_config")
            .is_some_and(|t| mt_match(t) || arch_match(t))
}

fn config_declares_quant(j: &Json) -> bool {
    let has_q = |o: &Json| {
        o.get("quantization").is_some_and(|v| !v.is_null())
            || o.get("quantization_config").is_some_and(|v| !v.is_null())
    };
    has_q(j) || j.get("text_config").is_some_and(has_q)
}

fn dir_has_quantized_inkling2_tensors(src_dir: &Path) -> bool {
    let index_path = src_dir.join(INDEX_FILE);
    let shard_paths: Vec<std::path::PathBuf> = if index_path.is_file() {
        let Ok(raw) = crate::filemap::read_model_input_bounded(&index_path, crate::filemap::MAX_HF_INDEX_BYTES)
        else {
            return false;
        };
        let Ok(j) = json::parse_bytes(&raw) else { return false };
        let Some(map_obj) = j.get("weight_map").and_then(Json::as_object) else { return false };
        let mut names: Vec<String> = map_obj
            .iter()
            .filter_map(|(_, v)| v.as_str().map(str::to_string))
            .filter(|n| !bad_weight_map_shard_name(n))
            .collect();
        names.sort();
        names.dedup();
        names.into_iter().map(|n| src_dir.join(n)).collect()
    } else if src_dir.join("model.safetensors").is_file() {
        vec![src_dir.join("model.safetensors")]
    } else {
        let Ok(rd) = std::fs::read_dir(src_dir) else { return false };
        let mut v: Vec<_> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                is_weight_file(n)
            })
            .collect();
        v.sort();
        v
    };
    for sp in shard_paths {
        if let Ok(hdr) = parse_shard_header(&sp)
            && hdr.tensors.iter().any(|t| {
                !t.name.starts_with("model.visual.")
                    && !t.name.starts_with("mtp.")
                    && matches!(t.dtype.as_str(), "U8" | "F8_E4M3")
            })
        {
            return true;
        }
    }
    false
}

/// Returns `true` iff `src_dir` is a quantized or mixed-precision HF safetensors directory
/// (`quantization` / `quantization_config` in `config.json`, `hf_quant_config.json`, or
/// quantized non-visual/non-MTP Inkling 2 `U8` / `F8_E4M3` tensors in shard headers).
pub fn is_quantized_or_mixed_hf_dir(src_dir: &Path) -> bool {
    if src_dir.join("hf_quant_config.json").is_file() {
        return true;
    }
    if let Ok(cfg_bytes) = crate::filemap::read_model_input_bounded(&src_dir.join("config.json"), 16 << 20)
        && let Ok(j) = json::parse_bytes(&cfg_bytes)
    {
        if config_declares_quant(&j) {
            return true;
        }
        if is_inkling2_hf_config(&j) && dir_has_quantized_inkling2_tensors(src_dir) {
            return true;
        }
    }
    false
}

fn check_src_not_quantised(src_dir: &Path) -> Result<()> {
    if is_quantized_or_mixed_hf_dir(src_dir) {
        return Err(Error::Unsupported(MIXED_HF_SAVE_CHECKPOINT_ERR.into()));
    }
    Ok(())
}

/// Read and strictly validate ONLY the JSON header of a `.safetensors` file (`<= 100 MiB`),
/// allocating zero Metal buffers or `FileImage` mappings (`--no-mmap` safe).
pub(crate) fn parse_shard_header(path: &Path) -> Result<ParsedShardHeader> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let fmt = |m: String| Error::Format(format!("{}: {m}", path.display()));
    let mut file = crate::filemap::open_file_nonblocking(path).map_err(io)?;
    let md = file.metadata().map_err(io)?;
    if !md.is_file() {
        return Err(Error::InvalidArgument(format!("{}: expected a regular file", path.display())));
    }
    let file_len_u64 = md.len();
    let file_len = usize::try_from(file_len_u64)
        .map_err(|_| fmt("file larger than address space".into()))?;
    if file_len < 8 {
        return Err(fmt("file shorter than the 8-byte header length".into()));
    }
    let mut n8 = [0u8; 8];
    file.read_exact(&mut n8).map_err(io)?;
    let n = usize::try_from(u64::from_le_bytes(n8))
        .map_err(|_| fmt("header length overflows".into()))?;
    if n > crate::safetensors::MAX_HEADER_BYTES {
        return Err(fmt(format!(
            "header of {n} bytes exceeds {}",
            crate::safetensors::MAX_HEADER_BYTES
        )));
    }
    let data_start = 8usize
        .checked_add(n)
        .filter(|&e| e <= file_len)
        .ok_or_else(|| fmt("header extends past the end of the file".into()))?;
    let mut head = vec![0u8; n];
    file.read_exact(&mut head).map_err(io)?;
    if head.first() != Some(&b'{') {
        return Err(fmt("header does not start with `{`".into()));
    }
    let j = json::parse_bytes(&head).map_err(|e| fmt(format!("header: {e}")))?;
    drop(head);
    let data_len = file_len - data_start;
    let obj = j.as_object().ok_or_else(|| fmt("header is not an object".into()))?;
    let mut tensors = Vec::with_capacity(obj.len());
    let mut metadata = Vec::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            let mobj = v
                .as_object()
                .ok_or_else(|| fmt("__metadata__ is not an object".into()))?;
            for (k, mv) in mobj {
                let s = mv
                    .as_str()
                    .ok_or_else(|| fmt(format!("__metadata__.{k} is not a string")))?;
                metadata.push((k.clone(), s.to_string()));
            }
            continue;
        }
        let fields = v
            .as_object()
            .ok_or_else(|| fmt(format!("{name}: entry is not an object")))?;
        if let Some((k, _)) = fields
            .iter()
            .find(|(k, _)| !matches!(k.as_str(), "dtype" | "shape" | keys::DATA_OFFSETS))
        {
            return Err(fmt(format!("{name}: unknown field {k:?}")));
        }
        let dtype = v
            .get("dtype")
            .and_then(Json::as_str)
            .ok_or_else(|| fmt(format!("{name}: missing dtype")))?
            .to_string();
        let esize = format_dtype_size(&dtype)
            .ok_or_else(|| fmt(format!("{name}: unknown dtype {dtype:?}")))?;
        let as_usize = |x: &Json| x.as_u64().and_then(|u| usize::try_from(u).ok());
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Json::as_array)
            .ok_or_else(|| fmt(format!("{name}: missing shape")))?
            .iter()
            .map(|d| {
                as_usize(d).ok_or_else(|| {
                    fmt(format!("{name}: shape entries must be non-negative integers"))
                })
            })
            .collect::<Result<_>>()?;
        let offs = v
            .get(keys::DATA_OFFSETS)
            .and_then(Json::as_array)
            .ok_or_else(|| fmt(format!("{name}: missing data_offsets")))?;
        let [b, e] = offs else {
            return Err(fmt(format!("{name}: data_offsets must have two entries")));
        };
        let (Some(begin), Some(end)) = (as_usize(b), as_usize(e)) else {
            return Err(fmt(format!(
                "{name}: data_offsets must be non-negative integers"
            )));
        };
        if begin > end || end > data_len {
            return Err(fmt(format!(
                "{name}: data_offsets [{begin}, {end}) outside the data section of {data_len} bytes"
            )));
        }
        let bytes = shape
            .iter()
            .try_fold(esize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| fmt(format!("{name}: size overflows")))?;
        if bytes != end - begin {
            return Err(fmt(format!(
                "{name}: {dtype} {shape:?} is {bytes} bytes but data_offsets span {}",
                end - begin
            )));
        }
        tensors.push(ShardTensorInfo { name: name.clone(), dtype, shape, begin, end });
    }
    let mut spans: Vec<(usize, usize, &str)> = tensors
        .iter()
        .filter(|t| t.end > t.begin)
        .map(|t| (t.begin, t.end, t.name.as_str()))
        .collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(fmt(format!("tensors {:?} and {:?} overlap", w[0].2, w[1].2)));
        }
    }
    let by_name = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    Ok(ParsedShardHeader { data_start, tensors, by_name, metadata })
}

pub(super) fn validate_patch_inner(
    patch: &PatchTensor,
    src_info: &ShardTensorInfo,
    require_ready_row_major: bool,
) -> Result<Option<ValidatedPatch>> {
    let array = match &patch.source {
        PatchSource::Whole(a) | PatchSource::Slice { array: a, .. } => a,
    };
    if !array.dtype().is_float() {
        return Err(Error::InvalidArgument(format!(
            "save_patched_safetensors: modified tensor {:?} must be a materialized row-major float array (got non-float dtype {:?})",
            patch.name,
            array.dtype()
        )));
    }
    let storage = if require_ready_row_major {
        let Some(st) = array.storage() else {
            return Err(Error::InvalidArgument(format!(
                "save_patched_safetensors: modified tensor {:?} must be a materialized row-major float array (got pending unmaterialized array)",
                patch.name
            )));
        };
        if !array.is_row_major() {
            return Err(Error::InvalidArgument(format!(
                "save_patched_safetensors: modified tensor {:?} must be a materialized row-major float array (got non-row-major strides {:?} for shape {:?})",
                patch.name,
                array.strides(),
                array.shape()
            )));
        }
        Some(st)
    } else {
        None
    };

    let got_dt = dtype_st_name(array.dtype());
    let (got_shape, start_elem, elem_len) = match &patch.source {
        PatchSource::Whole(_) => (array.shape().to_vec(), array.offset(), array.size()),
        PatchSource::Slice { elem_offset, len, .. } => {
            if elem_offset
                .checked_add(*len)
                .is_none_or(|end| end > array.size())
            {
                return Err(Error::InvalidArgument(format!(
                    "save_patched_safetensors: modified tensor {:?} slice [{elem_offset}..+{len}) exceeds array size {}",
                    patch.name,
                    array.size()
                )));
            }
            let derived = if array.ndim() == src_info.shape.len() + 1 {
                let plane = array.shape()[1..]
                    .iter()
                    .copied()
                    .try_fold(1usize, usize::checked_mul);
                if plane == Some(*len) {
                    array.shape()[1..].to_vec()
                } else {
                    vec![*len]
                }
            } else if array.ndim() == src_info.shape.len() && array.ndim() >= 1 {
                let tail = array.shape()[1..]
                    .iter()
                    .copied()
                    .try_fold(1usize, usize::checked_mul);
                if let Some(te) = tail
                    && te > 0
                    && len.is_multiple_of(te)
                    && elem_offset.is_multiple_of(te)
                {
                    let mut s = Vec::with_capacity(array.ndim());
                    s.push(*len / te);
                    s.extend_from_slice(&array.shape()[1..]);
                    s
                } else {
                    vec![*len]
                }
            } else {
                vec![*len]
            };
            let start = array.offset().checked_add(*elem_offset).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "save_patched_safetensors: modified tensor {:?} element offset overflow",
                    patch.name
                ))
            })?;
            (derived, start, *len)
        }
    };

    if got_dt != src_info.dtype || got_shape != src_info.shape {
        return Err(Error::InvalidArgument(format!(
            "save_patched_safetensors: modified tensor {:?} has {got_dt} {got_shape:?} but the source tensor has {} {:?}; patched export requires identical dtype and shape (use the full checkpoint export for dtype conversion)",
            patch.name, src_info.dtype, src_info.shape
        )));
    }

    let esize = array.dtype().size();
    let start_byte = start_elem.checked_mul(esize).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "save_patched_safetensors: modified tensor {:?} byte offset overflow",
            patch.name
        ))
    })?;
    let byte_len = elem_len.checked_mul(esize).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "save_patched_safetensors: modified tensor {:?} byte length overflow",
            patch.name
        ))
    })?;
    if byte_len != src_info.end - src_info.begin {
        return Err(Error::InvalidArgument(format!(
            "save_patched_safetensors: modified tensor {:?} byte length {byte_len} != source {}",
            patch.name,
            src_info.end - src_info.begin
        )));
    }
    if let Some(storage) = storage {
        if start_byte
            .checked_add(byte_len)
            .is_none_or(|end| end > storage.buffer().len())
        {
            return Err(Error::InvalidArgument(format!(
                "save_patched_safetensors: modified tensor {:?} storage range out of bounds",
                patch.name
            )));
        }
        return Ok(Some(ValidatedPatch { storage, start_byte, byte_len }));
    }
    Ok(None)
}

pub(super) fn discover_source(src_dir: &Path, patches: &[PatchTensor]) -> Result<SourcePlan> {
    discover_source_inner(src_dir, patches, true)
}

fn discover_source_inner(
    src_dir: &Path,
    patches: &[PatchTensor],
    check_quant: bool,
) -> Result<SourcePlan> {
    if check_quant {
        check_src_not_quantised(src_dir)?;
    }
    let mut seen_patches = HashSet::with_capacity(patches.len());
    for p in patches {
        if !seen_patches.insert(p.name.as_str()) {
            return Err(Error::InvalidArgument(format!(
                "save_patched_safetensors: duplicate modified tensor {:?}",
                p.name
            )));
        }
    }

    let index_path = src_dir.join(INDEX_FILE);
    if index_path.exists() {
        let raw = std::fs::read(&index_path)
            .map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
        let j = json::parse_bytes(&raw)?;
        let map_obj = j
            .get("weight_map")
            .and_then(Json::as_object)
            .ok_or_else(|| Error::Format("index without weight_map".into()))?;
        let mut weight_map = Vec::with_capacity(map_obj.len());
        let mut tensor_to_shard = HashMap::with_capacity(map_obj.len());
        let mut shards = Vec::new();
        for (tname, fval) in map_obj {
            let fname = fval
                .as_str()
                .ok_or_else(|| Error::Format("weight_map value".into()))?;
            if bad_weight_map_shard_name(fname) {
                return Err(Error::Format(format!("weight_map file name {fname:?}")));
            }
            weight_map.push((tname.clone(), fname.to_string()));
            tensor_to_shard.insert(tname.clone(), fname.to_string());
            shards.push(fname.to_string());
        }
        shards.sort();
        shards.dedup();
        if shards.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "no .safetensors files in {}",
                src_dir.display()
            )));
        }
        for fname in &shards {
            let sp = src_dir.join(fname);
            if !sp.is_file() {
                return Err(Error::Io(format!("{}: missing source shard", sp.display())));
            }
        }
        let mut touched_shards = HashSet::new();
        for p in patches {
            let Some(sf) = tensor_to_shard.get(&p.name) else {
                return Err(Error::InvalidArgument(format!(
                    "save_patched_safetensors: modified tensor {:?} is not present in the source checkpoint index {:?}",
                    p.name, index_path
                )));
            };
            touched_shards.insert(sf.clone());
        }
        let meta = j.get("metadata");
        let total_parameters =
            meta.and_then(|m| m.get("total_parameters")).and_then(Json::as_u64);
        let mut total_size_opt = meta.and_then(|m| m.get("total_size")).and_then(Json::as_u64);

        let mut parsed_headers = HashMap::new();
        for fname in &shards {
            if touched_shards.contains(fname) || total_size_opt.is_none() {
                let hdr = parse_shard_header(&src_dir.join(fname))?;
                parsed_headers.insert(fname.clone(), hdr);
            }
        }
        let total_size = match total_size_opt.take() {
            Some(ts) => ts,
            None => parsed_headers
                .values()
                .flat_map(|h| &h.tensors)
                .fold(0u64, |acc, t| acc.saturating_add((t.end - t.begin) as u64)),
        };
        let all_tensor_names = tensor_to_shard.into_keys().collect();
        return Ok(SourcePlan {
            indexed: true,
            shards,
            weight_map,
            all_tensor_names,
            total_size,
            total_parameters,
            parsed_headers,
        });
    }

    let mut shard_paths = if src_dir.join("model.safetensors").exists() {
        vec![src_dir.join("model.safetensors")]
    } else {
        std::fs::read_dir(src_dir)
            .map_err(|e| Error::Io(format!("{}: {e}", src_dir.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                is_weight_file(n)
            })
            .collect()
    };
    shard_paths.sort();
    if shard_paths.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "no .safetensors files in {}",
            src_dir.display()
        )));
    }
    let mut shards = Vec::with_capacity(shard_paths.len());
    let mut parsed_headers = HashMap::with_capacity(shard_paths.len());
    let mut all_tensor_names = HashSet::new();
    let mut weight_map = Vec::new();
    let mut total_size = 0u64;
    let need_headers = shard_paths.len() > 1 || !patches.is_empty();
    for sp in &shard_paths {
        let fname = sp
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| Error::Format(format!("non-UTF-8 shard name {sp:?}")))?
            .to_string();
        if need_headers {
            let hdr = parse_shard_header(sp)?;
            for t in &hdr.tensors {
                if !all_tensor_names.insert(t.name.clone()) {
                    return Err(Error::Format(format!(
                        "tensor {:?} appears in more than one file",
                        t.name
                    )));
                }
                total_size = total_size.saturating_add((t.end - t.begin) as u64);
                weight_map.push((t.name.clone(), fname.clone()));
            }
            parsed_headers.insert(fname.clone(), hdr);
        }
        shards.push(fname);
    }
    if shards.len() > 1 {
        for p in patches {
            if !all_tensor_names.contains(&p.name) {
                return Err(Error::InvalidArgument(format!(
                    "save_patched_safetensors: modified tensor {:?} is not present in source shard {:?}",
                    p.name, shard_paths[0]
                )));
            }
        }
    }
    Ok(SourcePlan {
        indexed: shards.len() > 1,
        shards,
        weight_map,
        all_tensor_names,
        total_size,
        total_parameters: None,
        parsed_headers,
    })
}

/// Read all tensor names present in `src_dir` (from `model.safetensors.index.json` or `.safetensors`
/// headers via `File::read_exact`, allocating zero Metal buffers or file mappings).
pub(crate) fn read_patched_source_tensor_names(src_dir: &Path) -> Result<HashSet<String>> {
    if !src_dir.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "{} is not a model directory",
            src_dir.display()
        )));
    }
    let plan = discover_source_inner(src_dir, &[], false)?;
    if !plan.all_tensor_names.is_empty() {
        return Ok(plan.all_tensor_names);
    }
    let mut names = HashSet::new();
    for fname in &plan.shards {
        let hdr = parse_shard_header(&src_dir.join(fname))?;
        for t in hdr.tensors {
            names.insert(t.name);
        }
    }
    Ok(names)
}

/// Look up the on-disk safetensors dtype string (e.g. `"BF16"`, `"F16"`, `"F32"`) of a single
/// `tensor_name` in `src_dir` by reading only `model.safetensors.index.json` (when present) and
/// the single owning shard's JSON header (`File::read_exact`, zero `Weights::open_dir`, zero
/// Metal buffers or file mappings, `--no-mmap` safe). Returns `Ok(None)` if `tensor_name` is not
/// present in the index or shard headers.
pub(crate) fn read_patched_source_tensor_dtype(
    src_dir: &Path,
    tensor_name: &str,
) -> Result<Option<String>> {
    if !src_dir.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "{} is not a model directory",
            src_dir.display()
        )));
    }
    let index_path = src_dir.join(INDEX_FILE);
    if index_path.exists() {
        let raw = std::fs::read(&index_path)
            .map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
        let j = json::parse_bytes(&raw)?;
        let map_obj = j
            .get("weight_map")
            .and_then(Json::as_object)
            .ok_or_else(|| Error::Format("index without weight_map".into()))?;
        let Some((_, fval)) = map_obj.iter().rfind(|(tname, _)| tname == tensor_name) else {
            return Ok(None);
        };
        let shard_fname = fval
            .as_str()
            .ok_or_else(|| Error::Format("weight_map value".into()))?;
        if bad_weight_map_shard_name(shard_fname) {
            return Err(Error::Format(format!("weight_map file name {shard_fname:?}")));
        }
        let shard_path = src_dir.join(shard_fname);
        if !shard_path.is_file() {
            return Err(Error::Io(format!("{}: missing source shard", shard_path.display())));
        }
        let hdr = parse_shard_header(&shard_path)?;
        return Ok(hdr.by_name.get(tensor_name).map(|&i| hdr.tensors[i].dtype.clone()));
    }

    let mut shard_paths = if src_dir.join("model.safetensors").exists() {
        vec![src_dir.join("model.safetensors")]
    } else {
        std::fs::read_dir(src_dir)
            .map_err(|e| Error::Io(format!("{}: {e}", src_dir.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                is_weight_file(n)
            })
            .collect()
    };
    shard_paths.sort();
    for sp in &shard_paths {
        let hdr = parse_shard_header(sp)?;
        if let Some(&i) = hdr.by_name.get(tensor_name) {
            return Ok(Some(hdr.tensors[i].dtype.clone()));
        }
    }
    Ok(None)
}

pub(super) fn check_out_dir_no_extra_tensors(
    out_dir: &Path,
    src_names: &HashSet<String>,
) -> Result<()> {
    if !out_dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?
    {
        let entry = entry.map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let p = entry.path();
        if is_weight_file(s) && p.is_file() {
            let hdr = parse_shard_header(&p)?;
            if let Some(extra) = hdr.tensors.iter().find(|t| !src_names.contains(&t.name)) {
                return Err(Error::Unsupported(format!(
                    "{}: existing shard contains un-exported tensor {:?}; refusing to overwrite directory (save to a new directory instead)",
                    p.display(),
                    extra.name
                )));
            }
        }
    }
    Ok(())
}
