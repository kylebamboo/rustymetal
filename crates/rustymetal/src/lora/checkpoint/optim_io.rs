//! Owned, zero-mmap `optimizer_state.safetensors` reader with `O_NOFOLLOW`, SHA-256 verification,
//! strict header/metadata/size checks, and finite/non-negative `m`/`v` validation.

use super::fs::{hash_file_from_start, open_safe_regular_file};
use super::schema::{OPTIMIZER_STATE_FORMAT, OPTIMIZER_STATE_VERSION, TrainerState};
use crate::lora::OPTIMIZER_STATE_FILE;
use crate::optim::OptimizerKind;
use crate::safetensors::{MAX_HEADER_BYTES, TensorInfo, parse_header, parse_header_from_fd};
use crate::{Array, Device, Error, Result};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

fn torn(dir: &Path, expected: &str, actual: &str) -> Error {
    let e16 = &expected[..expected.len().min(16)];
    let a16 = &actual[..actual.len().min(16)];
    Error::Format(format!(
        "lora checkpoint: torn at '{}': '{}' sha256 mismatch ({e16}!={a16})",
        dir.display(),
        OPTIMIZER_STATE_FILE
    ))
}

/// Check the generation and kind from the bounded header for CLI refusal classification.
pub(super) fn header_matches_generation(dir: &Path, state: &TrainerState) -> bool {
    let path = dir.join(OPTIMIZER_STATE_FILE);
    let Ok(mut file) = open_safe_regular_file(&path) else { return false };
    let Ok((_, _, metadata)) = parse_header_from_fd(&mut file, &path) else { return false };
    let value = |key| metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
    value("format") == Some(OPTIMIZER_STATE_FORMAT)
        && value("version") == Some(OPTIMIZER_STATE_VERSION)
        && value("checkpoint_id") == Some(state.checkpoint_id.as_str())
        && value("optimizer_kind").unwrap_or(OptimizerKind::AdamW.as_str()) == state.optimizer_kind
}

/// Open `dir/optimizer_state.safetensors` with `O_NOFOLLOW`, verify its SHA-256, exact file length,
/// strict `__metadata__`, exact tensor manifest, and finite `m` / finite `v >= 0`, returning owned
/// `F32` [`Array`]s on `device` (preserving `-0.0`, zero mmap views, zero 2x GPU allocation).
#[allow(clippy::too_many_arguments)]
pub(super) fn load_optimizer_state(
    dir: &Path,
    expected_sha256: &str,
    expected_checkpoint_id: &str,
    expected_completed_steps: u32,
    param_names: &[String],
    param_shapes: &[Vec<usize>],
    device: Device,
    kind: OptimizerKind,
) -> Result<(Vec<Array>, Vec<Array>)> {
    let riemannion = kind == OptimizerKind::Riemannion;
    let prefixes: &[(bool, &str)] = if riemannion { &[(false, "m.")] } else { &[(false, "m."), (true, "v.")] };
    let path = dir.join(OPTIMIZER_STATE_FILE);
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut file = open_safe_regular_file(&path)?;

    let actual_sha = hash_file_from_start(&mut file, &path)?;
    if actual_sha != expected_sha256 {
        return Err(torn(dir, expected_sha256, &actual_sha));
    }

    let total_len = usize::try_from(file.metadata().map_err(io)?.len())
        .map_err(|_| Error::Format(format!("{OPTIMIZER_STATE_FILE}: file length overflows usize")))?;
    file.seek(SeekFrom::Start(0)).map_err(io)?;
    let mut n8 = [0u8; 8];
    file.read_exact(&mut n8).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Format(format!("{OPTIMIZER_STATE_FILE}: file shorter than 8-byte header length"))
        } else {
            io(e)
        }
    })?;
    let header_len = usize::try_from(u64::from_le_bytes(n8))
        .map_err(|_| Error::Format(format!("{OPTIMIZER_STATE_FILE}: header length overflows")))?;
    if header_len > MAX_HEADER_BYTES {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: header of {header_len} bytes exceeds {MAX_HEADER_BYTES}"
        )));
    }
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|&e| e <= total_len)
        .ok_or_else(|| Error::Format(format!("{OPTIMIZER_STATE_FILE}: header extends past EOF")))?;
    let mut head_buf = vec![0u8; data_start];
    head_buf[..8].copy_from_slice(&n8);
    file.read_exact(&mut head_buf[8..]).map_err(io)?;
    let (parsed_start, tensors, metadata) =
        parse_header(&head_buf, total_len).map_err(|m| Error::Format(format!("{OPTIMIZER_STATE_FILE}: {m}")))?;
    if parsed_start != data_start {
        return Err(Error::Format(format!("{OPTIMIZER_STATE_FILE}: header start mismatch")));
    }

    // Exact file length: one F32 buffer per factor for Riemannion, two for AdamW.
    let mut expected_data_bytes = 0usize;
    for (k, shape) in param_shapes.iter().enumerate() {
        let elems = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Format(format!("{OPTIMIZER_STATE_FILE}: param {k} element count overflows")))?;
        let pair_bytes = elems
            .checked_mul(4 * prefixes.len())
            .ok_or_else(|| Error::Format(format!("{OPTIMIZER_STATE_FILE}: param {k} byte size overflows")))?;
        expected_data_bytes = expected_data_bytes
            .checked_add(pair_bytes)
            .ok_or_else(|| Error::Format(format!("{OPTIMIZER_STATE_FILE}: total byte size overflows")))?;
    }
    let expected_total = data_start
        .checked_add(expected_data_bytes)
        .ok_or_else(|| Error::Format(format!("{OPTIMIZER_STATE_FILE}: total file size overflows")))?;
    if total_len != expected_total {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: file size {total_len} != expected {expected_total} (data_start {data_start} + {expected_data_bytes})"
        )));
    }

    // AdamW has five metadata keys. Riemannion also requires optimizer_kind.
    const META_KEYS: &[&str] = &["format", "version", "checkpoint_id", "completed_steps", "param_count"];
    let mut meta_map: HashMap<&str, &str> = HashMap::with_capacity(metadata.len());
    for (k, v) in &metadata {
        if !(META_KEYS.contains(&k.as_str()) || riemannion && k == "optimizer_kind") {
            return Err(Error::Format(format!("{OPTIMIZER_STATE_FILE}: unknown __metadata__ key {k:?}")));
        }
        if meta_map.insert(k.as_str(), v.as_str()).is_some() {
            return Err(Error::Format(format!("{OPTIMIZER_STATE_FILE}: duplicate __metadata__ key {k:?}")));
        }
    }
    for &req in META_KEYS {
        if !meta_map.contains_key(req) {
            return Err(Error::Format(format!("{OPTIMIZER_STATE_FILE}: missing __metadata__ key {req:?}")));
        }
    }
    if riemannion && meta_map.get("optimizer_kind").copied() != Some(kind.as_str()) {
        return Err(Error::Format(format!("{OPTIMIZER_STATE_FILE}: invalid or missing __metadata__ optimizer_kind")));
    }
    if meta_map.get("format").copied() != Some(OPTIMIZER_STATE_FORMAT) {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: invalid format {:?} (expected {OPTIMIZER_STATE_FORMAT:?})",
            meta_map.get("format")
        )));
    }
    if meta_map.get("version").copied() != Some(OPTIMIZER_STATE_VERSION) {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: invalid version {:?} (expected {OPTIMIZER_STATE_VERSION:?})",
            meta_map.get("version")
        )));
    }
    if meta_map.get("checkpoint_id").copied() != Some(expected_checkpoint_id) {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: checkpoint_id mismatch ({:?} != {expected_checkpoint_id:?})",
            meta_map.get("checkpoint_id")
        )));
    }
    let want_steps = expected_completed_steps.to_string();
    if meta_map.get("completed_steps").copied() != Some(want_steps.as_str()) {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: completed_steps mismatch ({:?} != {want_steps:?})",
            meta_map.get("completed_steps")
        )));
    }
    let want_count = param_names.len().to_string();
    if meta_map.get("param_count").copied() != Some(want_count.as_str()) {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: param_count mismatch ({:?} != {want_count:?})",
            meta_map.get("param_count")
        )));
    }

    let expected_tensors = param_names
        .len()
        .checked_mul(prefixes.len())
        .ok_or_else(|| Error::Format(format!("{OPTIMIZER_STATE_FILE}: tensor count overflows")))?;
    if tensors.len() != expected_tensors {
        return Err(Error::Format(format!(
            "{OPTIMIZER_STATE_FILE}: expected {expected_tensors} tensors, found {}",
            tensors.len()
        )));
    }

    let by_name: HashMap<&str, &TensorInfo> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut m_out = Vec::with_capacity(param_names.len());
    let mut v_out = if riemannion { Vec::new() } else { Vec::with_capacity(param_names.len()) };
    let mut raw_buf = Vec::<u8>::new();
    let mut f32_buf = Vec::<f32>::new();

    for (k, (name, shape)) in param_names.iter().zip(param_shapes).enumerate() {
        for &(is_v, prefix) in prefixes {
            let tname = format!("{prefix}{name}");
            let info = by_name.get(tname.as_str()).ok_or_else(|| {
                Error::Format(format!("{OPTIMIZER_STATE_FILE}: missing tensor {tname:?} at param {k}"))
            })?;
            if info.dtype != "F32" {
                return Err(Error::Format(format!(
                    "{OPTIMIZER_STATE_FILE}: tensor {tname:?} has dtype {}, expected F32",
                    info.dtype
                )));
            }
            if info.shape != *shape {
                return Err(Error::Format(format!(
                    "{OPTIMIZER_STATE_FILE}: tensor {tname:?} has shape {:?}, expected {shape:?}",
                    info.shape
                )));
            }
            let nbytes = info.end - info.begin;
            let nelems = nbytes / 4;
            raw_buf.resize(nbytes, 0);
            let abs_off = u64::try_from(data_start + info.begin)
                .map_err(|_| Error::Format(format!("{OPTIMIZER_STATE_FILE}: offset overflows u64")))?;
            file.seek(SeekFrom::Start(abs_off)).map_err(io)?;
            file.read_exact(&mut raw_buf).map_err(io)?;

            f32_buf.clear();
            f32_buf.reserve(nelems);
            for (i, chunk) in raw_buf.as_chunks::<4>().0.iter().enumerate() {
                let val = f32::from_le_bytes(*chunk);
                let ok = if is_v { val.is_finite() && val >= 0.0 } else { val.is_finite() };
                if !ok {
                    return Err(Error::Format(format!(
                        "{OPTIMIZER_STATE_FILE}: '{tname}' invalid {val} at {i}"
                    )));
                }
                f32_buf.push(val);
            }
            let arr = Array::from_slice(&f32_buf, shape, device)?;
            if is_v {
                v_out.push(arr);
            } else {
                m_out.push(arr);
            }
        }
    }

    Ok((m_out, v_out))
}
