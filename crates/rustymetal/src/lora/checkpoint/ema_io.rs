//! Streaming, zero-mmap `ema_state.safetensors` payload framer, pre-mapping verifier, and owned
//! `F32` shadow loader (`docs/FP_CONTRACT_LORA_RESUME.md` §2.4).

use super::ema_schema::{
    EMA_META_KEY_CHECKPOINT_ID, EMA_META_KEY_COMPLETED_STEPS, EMA_META_KEY_FORMAT,
    EMA_META_KEY_PARAM_COUNT, EMA_META_KEY_UPDATES, EMA_META_KEY_VERSION, EMA_META_KEYS,
    EMA_PAYLOAD_DOMAIN, EMA_STATE_FORMAT, EMA_STATE_VERSION, EmaCheckpointState,
};
use super::fs::open_safe_regular_file;
use super::schema::TrainerState;
use crate::lora::{EMA_STATE_FILE, EmaConfig, EmaState};
use crate::safetensors::{MAX_HEADER_BYTES, TensorInfo, parse_header};
use crate::sha256::Sha256;
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Fixed chunk size (64 KiB, multiple of 4 bytes) for streaming pre-mapping payload validation.
pub(super) const VERIFY_CHUNK_BYTES: usize = 64 * 1024;

pub(super) fn begin_payload_hash(tensor_count: usize) -> Sha256 {
    let mut h = Sha256::new();
    h.update_len_prefixed(EMA_PAYLOAD_DOMAIN);
    h.update_u64_le(tensor_count as u64);
    h
}

pub(super) fn hash_tensor_frame_header(h: &mut Sha256, canon_name: &str, shape: &[usize], byte_len: usize) {
    h.update_len_prefixed(canon_name.as_bytes());
    h.update_u64_le(shape.len() as u64);
    for &d in shape {
        h.update_u64_le(d as u64);
    }
    h.update_u64_le(byte_len as u64);
}

/// Compute the non-circular `ema_payload_sha256` directly from evaluated shadow `Array`s in
/// canonical manifest order (`param_names` WITHOUT `e.` prefix), streaming one tensor at a time
/// without copying the full payload or depending on safetensors `__metadata__`.
pub(super) fn compute_ema_payload_sha256(
    param_names: &[String],
    shadows: &[Array],
) -> Result<String> {
    if param_names.len() != shadows.len() {
        return Err(Error::InvalidArgument(format!(
            "ema checkpoint: param_names len {} != shadows len {}",
            param_names.len(),
            shadows.len()
        )));
    }
    let mut h = begin_payload_hash(param_names.len());
    let mut f32_buf = Vec::<f32>::new();
    let mut le_buf = Vec::<u8>::with_capacity(VERIFY_CHUNK_BYTES);
    for (k, (name, arr)) in param_names.iter().zip(shadows).enumerate() {
        if arr.dtype() != Dtype::F32 {
            return Err(Error::InvalidArgument(format!(
                "ema checkpoint: shadow {k} ({name}) must have dtype F32, got {:?}",
                arr.dtype()
            )));
        }
        let byte_len = arr
            .size()
            .checked_mul(4)
            .ok_or_else(|| Error::Format(format!("{EMA_STATE_FILE}: shadow {k} byte length overflows")))?;
        hash_tensor_frame_header(&mut h, name, arr.shape(), byte_len);
        arr.read_f32_into(&mut f32_buf)?;
        if f32_buf.len() != arr.size() {
            return Err(Error::Internal(format!(
                "ema checkpoint: shadow {k} ({name}) read length {} != {}",
                f32_buf.len(),
                arr.size()
            )));
        }
        for (chunk_idx, chunk) in f32_buf.chunks(VERIFY_CHUNK_BYTES / 4).enumerate() {
            le_buf.clear();
            for (i, &v) in chunk.iter().enumerate() {
                if !v.is_finite() {
                    let flat = chunk_idx * (VERIFY_CHUNK_BYTES / 4) + i;
                    return Err(Error::Format(format!(
                        "{EMA_STATE_FILE}: 'e.{name}' non-finite value {v} at index {flat}"
                    )));
                }
                le_buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            h.update(&le_buf);
        }
    }
    Ok(h.finalize_hex())
}

struct VerifiedEmaFile {
    file: File,
    data_start: usize,
    tensors: Vec<TensorInfo>,
}

fn open_and_validate_header(
    dir: &Path,
    expected_checkpoint_id: &str,
    expected_completed_steps: u32,
    ema_meta: &EmaCheckpointState,
    param_names: &[&str],
    param_shapes: &[&[usize]],
) -> Result<VerifiedEmaFile> {
    let path = dir.join(EMA_STATE_FILE);
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut file = open_safe_regular_file(&path)?;

    let total_len = usize::try_from(file.metadata().map_err(io)?.len())
        .map_err(|_| Error::Format(format!("{EMA_STATE_FILE}: file length overflows usize")))?;
    file.seek(SeekFrom::Start(0)).map_err(io)?;
    let mut n8 = [0u8; 8];
    file.read_exact(&mut n8).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Format(format!("{EMA_STATE_FILE}: file shorter than 8-byte header length"))
        } else {
            io(e)
        }
    })?;
    let header_len = usize::try_from(u64::from_le_bytes(n8))
        .map_err(|_| Error::Format(format!("{EMA_STATE_FILE}: header length overflows")))?;
    if header_len > MAX_HEADER_BYTES {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: header of {header_len} bytes exceeds {MAX_HEADER_BYTES}"
        )));
    }
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|&e| e <= total_len)
        .ok_or_else(|| Error::Format(format!("{EMA_STATE_FILE}: header extends past EOF")))?;
    let mut head_buf = vec![0u8; data_start];
    head_buf[..8].copy_from_slice(&n8);
    file.read_exact(&mut head_buf[8..]).map_err(io)?;
    let (parsed_start, tensors, metadata) =
        parse_header(&head_buf, total_len).map_err(|m| Error::Format(format!("{EMA_STATE_FILE}: {m}")))?;
    if parsed_start != data_start {
        return Err(Error::Format(format!("{EMA_STATE_FILE}: header start mismatch")));
    }

    // Strict 6-key __metadata__ verification (no extras, duplicates, or missing keys).
    let mut meta_map: HashMap<&str, &str> = HashMap::with_capacity(metadata.len());
    for (k, v) in &metadata {
        if !EMA_META_KEYS.contains(&k.as_str()) {
            return Err(Error::Format(format!("{EMA_STATE_FILE}: unknown __metadata__ key {k:?}")));
        }
        if meta_map.insert(k.as_str(), v.as_str()).is_some() {
            return Err(Error::Format(format!("{EMA_STATE_FILE}: duplicate __metadata__ key {k:?}")));
        }
    }
    for req in EMA_META_KEYS {
        if !meta_map.contains_key(req) {
            return Err(Error::Format(format!("{EMA_STATE_FILE}: missing __metadata__ key {req:?}")));
        }
    }
    if meta_map.get(EMA_META_KEY_FORMAT).copied() != Some(EMA_STATE_FORMAT) {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: invalid format {:?} (expected {EMA_STATE_FORMAT:?})",
            meta_map.get(EMA_META_KEY_FORMAT)
        )));
    }
    if meta_map.get(EMA_META_KEY_VERSION).copied() != Some(EMA_STATE_VERSION) {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: invalid version {:?} (expected {EMA_STATE_VERSION:?})",
            meta_map.get(EMA_META_KEY_VERSION)
        )));
    }
    if meta_map.get(EMA_META_KEY_CHECKPOINT_ID).copied() != Some(expected_checkpoint_id) {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: checkpoint_id mismatch ({:?} != {expected_checkpoint_id:?})",
            meta_map.get(EMA_META_KEY_CHECKPOINT_ID)
        )));
    }
    let want_steps = expected_completed_steps.to_string();
    if meta_map.get(EMA_META_KEY_COMPLETED_STEPS).copied() != Some(want_steps.as_str()) {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: completed_steps mismatch ({:?} != {want_steps:?})",
            meta_map.get(EMA_META_KEY_COMPLETED_STEPS)
        )));
    }
    let want_updates = ema_meta.updates.to_string();
    if meta_map.get(EMA_META_KEY_UPDATES).copied() != Some(want_updates.as_str()) {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: ema_updates mismatch ({:?} != {want_updates:?})",
            meta_map.get(EMA_META_KEY_UPDATES)
        )));
    }
    let want_count = param_names.len().to_string();
    if meta_map.get(EMA_META_KEY_PARAM_COUNT).copied() != Some(want_count.as_str()) {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: param_count mismatch ({:?} != {want_count:?})",
            meta_map.get(EMA_META_KEY_PARAM_COUNT)
        )));
    }

    if tensors.len() != param_names.len() {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: expected {} tensors, found {}",
            param_names.len(),
            tensors.len()
        )));
    }

    // Exact canonical order, F32 dtype, shape, contiguous offsets, and exact total file length.
    let mut expected_offset = 0usize;
    for (k, ((info, &name), &shape)) in tensors
        .iter()
        .zip(param_names)
        .zip(param_shapes)
        .enumerate()
    {
        let want_name = format!("e.{name}");
        if info.name != want_name {
            return Err(Error::Format(format!(
                "{EMA_STATE_FILE}: tensor {k} name {:?} != expected {want_name:?}",
                info.name
            )));
        }
        if info.dtype != "F32" {
            return Err(Error::Format(format!(
                "{EMA_STATE_FILE}: tensor {want_name:?} has dtype {}, expected F32",
                info.dtype
            )));
        }
        if info.shape != shape {
            return Err(Error::Format(format!(
                "{EMA_STATE_FILE}: tensor {want_name:?} has shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        let elems = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Format(format!("{EMA_STATE_FILE}: tensor {k} element count overflows")))?;
        let nbytes = elems
            .checked_mul(4)
            .ok_or_else(|| Error::Format(format!("{EMA_STATE_FILE}: tensor {k} byte length overflows")))?;
        let expected_end = expected_offset
            .checked_add(nbytes)
            .ok_or_else(|| Error::Format(format!("{EMA_STATE_FILE}: total data byte size overflows")))?;
        if info.begin != expected_offset || info.end != expected_end {
            return Err(Error::Format(format!(
                "{EMA_STATE_FILE}: tensor {want_name:?} offsets [{}, {}) != expected [{expected_offset}, {expected_end})",
                info.begin, info.end
            )));
        }
        expected_offset = expected_end;
    }
    let expected_total = data_start
        .checked_add(expected_offset)
        .ok_or_else(|| Error::Format(format!("{EMA_STATE_FILE}: total file size overflows")))?;
    if total_len != expected_total {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: file size {total_len} != expected {expected_total} (data_start {data_start} + {expected_offset})"
        )));
    }

    Ok(VerifiedEmaFile {
        file,
        data_start,
        tensors,
    })
}

/// Bounded pre-mapping verification of `dir/ema_state.safetensors` against `state` (`O_NOFOLLOW |
/// O_NONBLOCK`, fixed-size chunk reads, zero `Array`/GPU allocations, zero mmap).
pub(crate) fn verify_ema_state_file(dir: &Path, state: &TrainerState) -> Result<()> {
    let Some(ema_meta) = &state.ema else {
        return Ok(());
    };
    let names: Vec<&str> = state.params.iter().map(|p| p.name.as_str()).collect();
    let shapes: Vec<&[usize]> = state.params.iter().map(|p| p.shape.as_slice()).collect();
    let mut vf = open_and_validate_header(
        dir,
        &state.checkpoint_id,
        state.completed_steps,
        ema_meta,
        &names,
        &shapes,
    )?;

    let path = dir.join(EMA_STATE_FILE);
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut h = begin_payload_hash(names.len());
    let mut buf = vec![0u8; VERIFY_CHUNK_BYTES];
    let start_off = u64::try_from(vf.data_start)
        .map_err(|_| Error::Format(format!("{EMA_STATE_FILE}: data_start overflows u64")))?;
    vf.file.seek(SeekFrom::Start(start_off)).map_err(io)?;

    for ((info, &name), &shape) in vf.tensors.iter().zip(&names).zip(&shapes) {
        let mut rem = info.end - info.begin;
        hash_tensor_frame_header(&mut h, name, shape, rem);
        let mut elem_idx = 0usize;
        while rem > 0 {
            let take = rem.min(VERIFY_CHUNK_BYTES);
            let slice = &mut buf[..take];
            vf.file.read_exact(slice).map_err(io)?;
            for word in slice.as_chunks::<4>().0 {
                let val = f32::from_le_bytes(*word);
                if !val.is_finite() {
                    return Err(Error::Format(format!(
                        "{EMA_STATE_FILE}: 'e.{name}' invalid {val} at {elem_idx}"
                    )));
                }
                elem_idx += 1;
            }
            h.update(slice);
            rem -= take;
        }
    }

    // Confirm EOF (no trailing growth mid-read).
    let mut tail = [0u8; 1];
    if vf.file.read(&mut tail).map_err(io)? != 0 {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: unexpected trailing bytes past declared payload"
        )));
    }
    let actual_sha = h.finalize_hex();
    if actual_sha != ema_meta.ema_payload_sha256 {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: ema_payload_sha256 mismatch ({} != {})",
            &actual_sha[..16],
            &ema_meta.ema_payload_sha256[..16]
        )));
    }
    Ok(())
}

/// Stream-verify and load `dir/ema_state.safetensors` from a single `O_NOFOLLOW | O_NONBLOCK`
/// file descriptor into owned `F32` [`Array`]s on `device` (preserving `-0.0`, zero mmap),
/// withholding [`EmaState`] construction until the final payload digest and EOF check succeed.
pub(super) fn load_ema_state(
    dir: &Path,
    state: &TrainerState,
    param_names: &[String],
    param_shapes: &[Vec<usize>],
    masters: &[Array],
    device: Device,
) -> Result<EmaState> {
    let ema_meta = state
        .ema
        .as_ref()
        .ok_or_else(|| Error::Format("ema load called on non-EMA TrainerState".into()))?;
    let names: Vec<&str> = param_names.iter().map(String::as_str).collect();
    let shapes: Vec<&[usize]> = param_shapes.iter().map(Vec::as_slice).collect();
    let mut vf = open_and_validate_header(
        dir,
        &state.checkpoint_id,
        state.completed_steps,
        ema_meta,
        &names,
        &shapes,
    )?;

    let path = dir.join(EMA_STATE_FILE);
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut h = begin_payload_hash(names.len());
    let start_off = u64::try_from(vf.data_start)
        .map_err(|_| Error::Format(format!("{EMA_STATE_FILE}: data_start overflows u64")))?;
    vf.file.seek(SeekFrom::Start(start_off)).map_err(io)?;

    let mut shadows = Vec::with_capacity(names.len());
    let mut raw_buf = Vec::<u8>::new();
    let mut f32_buf = Vec::<f32>::new();

    for ((info, &name), &shape) in vf.tensors.iter().zip(&names).zip(&shapes) {
        let nbytes = info.end - info.begin;
        let nelems = nbytes / 4;
        hash_tensor_frame_header(&mut h, name, shape, nbytes);
        raw_buf.resize(nbytes, 0);
        vf.file.read_exact(&mut raw_buf).map_err(io)?;
        h.update(&raw_buf);

        f32_buf.clear();
        f32_buf.reserve(nelems);
        for (i, chunk) in raw_buf.as_chunks::<4>().0.iter().enumerate() {
            let val = f32::from_le_bytes(*chunk);
            if !val.is_finite() {
                return Err(Error::Format(format!(
                    "{EMA_STATE_FILE}: 'e.{name}' invalid {val} at {i}"
                )));
            }
            f32_buf.push(val);
        }
        shadows.push(Array::from_slice(&f32_buf, shape, device)?);
    }

    let mut tail = [0u8; 1];
    if vf.file.read(&mut tail).map_err(io)? != 0 {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: unexpected trailing bytes past declared payload"
        )));
    }
    let actual_sha = h.finalize_hex();
    if actual_sha != ema_meta.ema_payload_sha256 {
        return Err(Error::Format(format!(
            "{EMA_STATE_FILE}: ema_payload_sha256 mismatch ({} != {})",
            &actual_sha[..16],
            &ema_meta.ema_payload_sha256[..16]
        )));
    }

    let config = EmaConfig::from_bits(ema_meta.decay_bits, ema_meta.start_step)?;
    EmaState::from_restored(config, ema_meta.updates, shadows, masters)
}
