//! Fail-closed, 0-ULP reference NLL cache (`*.safetensors`) for DPO.
//!
//! Stores per-pair reference negative log-likelihood sums `ref_nll_w` and `ref_nll_l` (`F32 [N]`)
//! plus per-pair tokenization digests `pair_sha256` (`U32 [N, 8]`) alongside full streaming
//! SHA-256 provenance metadata (`format = "rustymetal.dpo-ref-nll"`, `version = "1"`).
//! Any key, schema, version, dtype, shape, finiteness, or digest mismatch fails closed without
//! silent recompute, live fallback, or overwrite.

use super::{PreferenceBatch, PreferenceLossKind, PreferencePair, RefPolicyMode, policy_pair_nll_sums};
use crate::nn::LlamaModel;
use crate::safetensors::{self, SafeTensors};
use crate::{Array, Device, Dtype, Error, Result};
use reference::rope::Scaling;
use std::collections::HashMap;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

mod key;
pub(crate) use key::{single_gguf_model_digests, strict_model_and_tokenizer_sha256};

use key::{validate_pi_ref, words_to_hex};
pub use key::{
    FORMAT, InitAdapterSnapshot, NONE_SHA256, PI_REF_BASE, PI_REF_INIT_ADAPTER, RefCacheKey, VERSION,
    delimiters_sha256, init_adapter_sha256, model_and_tokenizer_sha256, pair_digest, pair_digest_words,
};

const REQUIRED_META_KEYS: [&str; 13] = [
    "format",
    "version",
    "num_pairs",
    "dataset_sha256",
    "pairs_sha256",
    "delimiters_sha256",
    "tokenizer_sha256",
    "base_model_sha256",
    "init_adapter_sha256",
    "wsp_patch_sha256",
    "pad_id",
    "pi_ref",
    "compute_device",
];

const REQUIRED_TENSORS: [&str; 3] = ["ref_nll_w", "ref_nll_l", "pair_sha256"];

/// Content-addressed default cache path `<out_dir>/ref_nlls_<data_sha16>_<ref_sha16>.safetensors`.
pub fn auto_ref_cache_path(out_dir: &Path, key: &RefCacheKey) -> PathBuf {
    out_dir.join(format!("ref_nlls_{}_{}.safetensors", key.data_sha16(), key.ref_anchor_sha16()))
}

/// Fail-closed preflight guard at the SFT -> DPO boundary: refuse `--init-adapter` on
/// `dpo-train --loss dpo` unless either `--ref-from-init-adapter` or explicit `--allow-base-ref`
/// is supplied (and reject conflicting or out-of-scope combinations).
pub fn check_dpo_init_adapter_anchor(
    loss_kind: PreferenceLossKind,
    has_init_adapter: bool,
    ref_from_init_adapter: bool,
    allow_base_ref: bool,
) -> Result<()> {
    super::ref_eligibility::check_init_adapter_anchor(
        loss_kind, has_init_adapter, ref_from_init_adapter, allow_base_ref,
    )
}

/// Reject scheduled padded batches whose Dynamic NTK RoPE differs from the singleton cache pass.
pub fn check_cached_dynamic_ntk_schedule(
    model: &LlamaModel,
    pairs: &[PreferencePair],
    batch: usize,
    accum: usize,
    steps: usize,
) -> Result<()> {
    let Scaling::Dynamic { max_position_embeddings, .. } = model.config.rope_scaling else {
        return Ok(());
    };
    let n = pairs.len();
    if batch <= 1 || steps == 0 || accum == 0 || n <= 1 {
        return Ok(());
    }

    let widths = |tokens: fn(&PreferencePair) -> &[u32]| {
        pairs.iter().map(|p| tokens(p).len().saturating_sub(1)).collect::<Vec<_>>()
    };
    for (side, widths) in [
        ("chosen", widths(|p| &p.chosen_tokens)),
        ("rejected", widths(|p| &p.rejected_tokens)),
    ] {
        // A ragged window crossing the cutoff has an adjacent change involving an above-cutoff
        // width. Count those changes with a circular prefix sum for O(1) checks per offset.
        let mut prefix = Vec::with_capacity(n + 1);
        let mut count = 0;
        prefix.push(count);
        for (&a, &b) in widths.iter().zip(widths.iter().cycle().skip(1)) {
            count += usize::from(a != b && a.max(b) as f64 > max_position_embeddings);
            prefix.push(count);
        }

        let window = batch.min(n);
        let mut start = 0;
        for micro in 0..steps.saturating_mul(accum) {
            let end = start + window - 1;
            let changes = if end < n {
                prefix[end] - prefix[start]
            } else {
                (prefix[n] - prefix[start]) + prefix[end - n]
            };
            if changes != 0 {
                let first = widths[start];
                let (min_w, max_w) = widths.iter().cycle().skip(start).take(window)
                    .fold((first, first), |(lo, hi), &w| (lo.min(w), hi.max(w)));
                return Err(Error::Unsupported(format!(
                    "--cache-ref-logprobs with Dynamic NTK: step {}, micro-batch {}, {side} widths \
                     {min_w}..={max_w} exceed max_position_embeddings={max_position_embeddings} \
                     in a ragged batch. Use --batch 1",
                    micro / accum, micro % accum,
                )));
            }
            start = (start + batch % n) % n;
            if start == 0 {
                break; // The deterministic schedule now repeats the same offsets.
            }
        }
    }
    Ok(())
}

/// Evaluate frozen base-model reference NLL sums `(ref_nll_w, ref_nll_l)` (`F32 [N]` each) over
/// `pairs` (`DetachedRefGuard`, `pi_ref = base`, `no_grad`, 0-ULP).
pub fn compute_ref_nlls(model: &mut LlamaModel, pairs: &[PreferencePair], pad_id: u32) -> Result<(Array, Array)> {
    compute_ref_nlls_with_mode(model, pairs, pad_id, RefPolicyMode::BaseDetached)
}

/// Evaluate and materialize frozen reference NLL sums one pair at a time.
/// For the attached mode, call after installing the init adapter and before training.
pub fn compute_ref_nlls_with_mode(
    model: &mut LlamaModel,
    pairs: &[PreferencePair],
    pad_id: u32,
    mode: RefPolicyMode,
) -> Result<(Array, Array)> {
    if pairs.is_empty() {
        return Err(Error::InvalidArgument("cannot compute reference NLLs for an empty preference dataset".into()));
    }
    let n = pairs.len();
    let mut rw_vals = Vec::with_capacity(n);
    let mut rl_vals = Vec::with_capacity(n);
    for (i, p) in pairs.iter().enumerate() {
        let batch = PreferenceBatch::new(vec![p.clone()], pad_id)?;
        let (rw, rl) = policy_pair_nll_sums(model, &batch, mode)?;
        let wb = rw.to_bits()?;
        let lb = rl.to_bits()?;
        if wb.len() != 1 || lb.len() != 1 {
            return Err(Error::Internal(format!("policy_pair_nll_sums returned unexpected lengths ({}, {})", wb.len(), lb.len())));
        }
        let w = f32::from_bits(wb[0]);
        let l = f32::from_bits(lb[0]);
        if !w.is_finite() || !l.is_finite() {
            return Err(Error::Format(format!("computed non-finite reference NLL at pair {i} (ref_nll_w={w}, ref_nll_l={l})")));
        }
        rw_vals.push(w);
        rl_vals.push(l);
    }
    let dev = model.device;
    Ok((Array::from_slice(&rw_vals, &[n], dev)?, Array::from_slice(&rl_vals, &[n], dev)?))
}

fn validate_ref_array_for_save(name: &str, arr: &Array, expected_len: usize) -> Result<()> {
    if arr.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("ref cache tensor {name:?} must be F32, got {:?}", arr.dtype())));
    }
    if arr.shape() != [expected_len] {
        return Err(Error::InvalidArgument(format!("ref cache tensor {name:?} must have shape [{expected_len}], got {:?}", arr.shape())));
    }
    let vals = arr.to_vec()?;
    if let Some((i, &v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(Error::InvalidArgument(format!("ref cache tensor {name:?} contains non-finite value {v} at index {i}")));
    }
    Ok(())
}

/// Atomically write `(ref_w, ref_l)` and `key` metadata + `pair_sha256` to `path` by syncing a
/// sibling `<file>.tmp.<pid>` file before renaming it over `path`. The parent directory must
/// already exist. On a write, sync, or rename error, attempt to remove the temporary file.
pub fn save_ref_cache_atomic(
    path: &Path,
    ref_w: &Array,
    ref_l: &Array,
    key: &RefCacheKey,
    compute_device: Device,
) -> Result<()> {
    save_ref_cache_atomic_with_sync(path, ref_w, ref_l, key, compute_device, |tmp| {
        let io = |e| Error::Io(format!("{}: {e}", tmp.display()));
        let file = kernels::metal::sys::fs::OpenNofollowOptions::new()
            .read(true)
            .write(true)
            .open(tmp)
            .map_err(io)?;
        file.sync_all().map_err(io)
    })
}

fn save_ref_cache_atomic_with_sync(
    path: &Path,
    ref_w: &Array,
    ref_l: &Array,
    key: &RefCacheKey,
    compute_device: Device,
    sync_tmp: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    if key.num_pairs == 0 {
        return Err(Error::InvalidArgument("cannot save DPO ref cache with 0 pairs".into()));
    }
    key.validate_ref_mode()?;
    if key.pair_words.len() != key.num_pairs.saturating_mul(8) {
        return Err(Error::InvalidArgument(format!(
            "pair_sha256 words length {} != {} * 8",
            key.pair_words.len(),
            key.num_pairs
        )));
    }
    validate_ref_array_for_save("ref_nll_w", ref_w, key.num_pairs)?;
    validate_ref_array_for_save("ref_nll_l", ref_l, key.num_pairs)?;

    let file_name = path
        .file_name()
        .ok_or_else(|| Error::InvalidArgument(format!("{}: cache path must name a file", path.display())))?;
    if path.is_dir() {
        return Err(Error::Io(format!("{}: path is a directory", path.display())));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.is_dir()
    {
        return Err(Error::Io(format!("{}: parent directory {} does not exist", path.display(), parent.display())));
    }

    let pair_arr = Array::from_indices(&key.pair_words, &[key.num_pairs, 8], Device::Cpu)?;
    let num_pairs_s = key.num_pairs.to_string();
    let pad_id_s = key.pad_id.to_string();
    let dev_s = format!("{compute_device:?}");
    let metadata = [
        ("format", FORMAT),
        ("version", VERSION),
        ("num_pairs", num_pairs_s.as_str()),
        ("dataset_sha256", key.dataset_sha256.as_str()),
        ("pairs_sha256", key.pairs_sha256.as_str()),
        ("delimiters_sha256", key.delimiters_sha256.as_str()),
        ("tokenizer_sha256", key.tokenizer_sha256.as_str()),
        ("base_model_sha256", key.base_model_sha256.as_str()),
        ("init_adapter_sha256", key.init_adapter_sha256.as_str()),
        ("wsp_patch_sha256", key.wsp_patch_sha256.as_str()),
        ("pad_id", pad_id_s.as_str()),
        ("pi_ref", key.pi_ref.as_str()),
        ("compute_device", dev_s.as_str()),
    ];

    let mut tmp_name = file_name.to_os_string();
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);

    let res = (|| -> Result<()> {
        safetensors::save(&tmp, &[("ref_nll_w", ref_w), ("ref_nll_l", ref_l), ("pair_sha256", &pair_arr)], &metadata)?;
        sync_tmp(&tmp)?;
        std::fs::rename(&tmp, path)
            .map_err(|e| kernels::metal::sys::fs::format_replace_io_err(path, e))?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

fn prefix16(s: &str) -> &str {
    s.char_indices().nth(16).map_or(s, |(i, _)| &s[..i])
}

fn prefix_err(pfx: &str, e: Error) -> Error {
    match e {
        Error::InvalidArgument(m) => Error::InvalidArgument(format!("{pfx}{m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{pfx}{m}")),
        Error::Format(m) => Error::Format(format!("{pfx}{m}")),
        Error::Io(m) => Error::Io(format!("{pfx}{m}")),
        Error::Internal(m) => Error::Internal(format!("{pfx}{m}")),
        other => other,
    }
}

fn read_f32_tensor(st: &SafeTensors, name: &str, n: usize, pfx: &str) -> Result<Vec<f32>> {
    let raw = st.raw_bytes(name).map_err(|e| prefix_err(pfx, e))?;
    if raw.len() != n * 4 {
        return Err(Error::Format(format!("{pfx}tensor {name:?} byte length {} != {}", raw.len(), n * 4)));
    }
    let mut vals = Vec::with_capacity(n);
    for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err(Error::Format(format!("{pfx}tensor {name:?} contains non-finite value {v} at index {i}")));
        }
        vals.push(v);
    }
    Ok(vals)
}

/// Validate the bounded cache header and pair identities by streaming file I/O.
/// A subsequent load revalidates the key and checks the NLL payloads.
pub fn validate_ref_cache_header(path: &Path, key: &RefCacheKey) -> Result<()> {
    let pfx = format!("--cache-ref-logprobs {}: ", path.display());
    check_expected_key(key, &pfx)?;
    let io = |e: std::io::Error| Error::Io(format!("{pfx}{e}"));
    let mut file = safetensors::open_header_file(path).map_err(io)?;
    let (data_start, tensors, metadata) = safetensors::parse_header_from_fd(&mut file, path)
        .map_err(|e| prefix_err(&pfx, e))?;
    let pair = check_cache_header(&metadata, &tensors, key, &pfx)?;
    // Safetensors bounds every tensor offset by the observed file length.
    file.seek(SeekFrom::Start((data_start + pair.begin) as u64)).map_err(io)?;
    check_pair_words(BufReader::new(file), key, &pfx)
}

fn check_expected_key(key: &RefCacheKey, pfx: &str) -> Result<()> {
    if key.num_pairs == 0 {
        return Err(Error::InvalidArgument(format!("{pfx}dataset has 0 preference pairs")));
    }
    key.validate_ref_mode().map_err(|e| prefix_err(pfx, e))?;
    if key.pair_words.len() != key.num_pairs.saturating_mul(8) {
        return Err(Error::InvalidArgument(format!(
            "{pfx}pair_sha256 words length {} != {} * 8",
            key.pair_words.len(),
            key.num_pairs
        )));
    }
    Ok(())
}

fn check_cache_header<'a>(
    metadata: &[(String, String)],
    tensors: &'a [safetensors::TensorInfo],
    key: &RefCacheKey,
    pfx: &str,
) -> Result<&'a safetensors::TensorInfo> {
    let mut meta: HashMap<&str, &str> = HashMap::with_capacity(metadata.len());
    for (k, v) in metadata {
        if !REQUIRED_META_KEYS.contains(&k.as_str()) {
            return Err(Error::Format(format!("{pfx}unexpected metadata key {k:?}")));
        }
        if meta.insert(k.as_str(), v.as_str()).is_some() {
            return Err(Error::Format(format!("{pfx}duplicate metadata key {k:?}")));
        }
    }
    let req = |name: &str| -> Result<&str> {
        meta.get(name)
            .copied()
            .ok_or_else(|| Error::Format(format!("{pfx}missing required metadata key {name:?}")))
    };

    let fmt = req("format")?;
    if fmt != FORMAT {
        return Err(Error::Format(format!("{pfx}unexpected format {fmt:?} (expected {FORMAT:?})")));
    }
    let ver = req("version")?;
    if ver != VERSION {
        return Err(Error::Unsupported(format!("{pfx}schema version {ver:?} is not supported (expected version {VERSION:?})")));
    }
    let pi_ref = req("pi_ref")?;
    validate_pi_ref(pi_ref).map_err(|e| prefix_err(pfx, e))?;
    let compute_device = req("compute_device")?;
    if compute_device.is_empty() {
        return Err(Error::Format(format!("{pfx}empty metadata key \"compute_device\"")));
    }

    let num_pairs_s = req("num_pairs")?;
    let cached_n: usize = num_pairs_s
        .parse()
        .map_err(|_| Error::Format(format!("{pfx}invalid metadata key \"num_pairs\" value {num_pairs_s:?}")))?;
    if cached_n != key.num_pairs {
        return Err(Error::InvalidArgument(format!(
            "{pfx}cache has {cached_n} pair(s) but the dataset has {} pair(s) (field num_pairs)",
            key.num_pairs
        )));
    }

    let pad_s = req("pad_id")?;
    let cached_pad: u32 = pad_s
        .parse()
        .map_err(|_| Error::Format(format!("{pfx}invalid metadata key \"pad_id\" value {pad_s:?}")))?;
    if cached_pad != key.pad_id {
        return Err(Error::InvalidArgument(format!(
            "{pfx}cache key mismatch on pad_id (cached {cached_pad}, current {}); delete the file or pass --rewrite-ref-logprobs to regenerate",
            key.pad_id
        )));
    }

    for (field, want) in [
        ("pi_ref", key.pi_ref.as_str()),
        ("base_model_sha256", key.base_model_sha256.as_str()),
        ("init_adapter_sha256", key.init_adapter_sha256.as_str()),
        ("wsp_patch_sha256", key.wsp_patch_sha256.as_str()),
        ("tokenizer_sha256", key.tokenizer_sha256.as_str()),
        ("delimiters_sha256", key.delimiters_sha256.as_str()),
        ("dataset_sha256", key.dataset_sha256.as_str()),
        ("pairs_sha256", key.pairs_sha256.as_str()),
    ] {
        let got = req(field)?;
        if got != want {
            return Err(Error::InvalidArgument(format!(
                "{pfx}cache key mismatch on {field} (cached {}, current {}); delete the file or pass --rewrite-ref-logprobs to regenerate",
                prefix16(got),
                prefix16(want)
            )));
        }
    }

    for info in tensors {
        if !REQUIRED_TENSORS.contains(&info.name.as_str()) {
            return Err(Error::Format(format!("{pfx}unexpected extra tensor {:?}", info.name)));
        }
    }
    let n = key.num_pairs;
    let info = |name: &str| {
        tensors.iter().find(|t| t.name == name)
            .ok_or_else(|| Error::Format(format!("{pfx}missing required tensor {name:?}")))
    };
    let pair = info("pair_sha256")?;
    check_tensor_info(pair, "U32", &[n, 8], pfx)?;
    for name in ["ref_nll_w", "ref_nll_l"] {
        check_tensor_info(info(name)?, "F32", &[n], pfx)?;
    }
    Ok(pair)
}

fn check_tensor_info(info: &safetensors::TensorInfo, dtype: &str, shape: &[usize], pfx: &str) -> Result<()> {
    let name = &info.name;
    if info.dtype != dtype {
        return Err(Error::Format(format!("{pfx}tensor {name:?} has dtype {} (expected {dtype})", info.dtype)));
    }
    if info.shape != shape {
        return Err(Error::Format(format!("{pfx}tensor {name:?} has shape {:?} (expected {shape:?})", info.shape)));
    }
    Ok(())
}

fn check_pair_words(mut payload: impl Read, key: &RefCacheKey, pfx: &str) -> Result<()> {
    let mut raw = [0_u8; 32];
    for (i, want_row) in key.pair_words.as_chunks::<8>().0.iter().enumerate() {
        payload.read_exact(&mut raw).map_err(|e| Error::Io(format!("{pfx}pair_sha256: {e}")))?;
        let got_row: [u32; 8] = std::array::from_fn(|i| {
            u32::from_le_bytes(raw.as_chunks::<4>().0[i])
        });
        if &got_row != want_row {
            let got_hex = words_to_hex(&got_row);
            let want_hex = words_to_hex(want_row);
            return Err(Error::InvalidArgument(format!(
                "{pfx}cache key mismatch on pair_sha256[{i}] (cached {}, current {}); delete the file or pass --rewrite-ref-logprobs to regenerate",
                prefix16(&got_hex),
                prefix16(&want_hex)
            )));
        }
    }
    Ok(())
}

/// Fail-closed load and full verification of a DPO reference NLL cache file.
/// Returns owned `(ref_nll_w, ref_nll_l)` (`F32 [N]` on `device`). Never recomputes or falls back.
pub fn load_ref_cache(path: &Path, key: &RefCacheKey, device: Device) -> Result<(Array, Array)> {
    let pfx = format!("--cache-ref-logprobs {}: ", path.display());
    check_expected_key(key, &pfx)?;
    let st = SafeTensors::open(path, Device::Cpu).map_err(|e| prefix_err(&pfx, e))?;
    let pair = check_cache_header(st.metadata(), st.tensors(), key, &pfx)?;
    check_pair_words(st.raw_slice(&pair.name).map_err(|e| prefix_err(&pfx, e))?, key, &pfx)?;

    let n = key.num_pairs;
    let rw_vals = read_f32_tensor(&st, "ref_nll_w", n, &pfx)?;
    let rl_vals = read_f32_tensor(&st, "ref_nll_l", n, &pfx)?;
    Ok((Array::from_slice(&rw_vals, &[n], device)?, Array::from_slice(&rl_vals, &[n], device)?))
}

#[cfg(test)]
mod tests;
