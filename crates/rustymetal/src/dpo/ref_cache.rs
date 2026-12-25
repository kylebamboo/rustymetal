//! Fail-closed, 0-ULP reference NLL cache (`*.safetensors`) for DPO (`pi_ref = base`).
//!
//! Stores per-pair reference negative log-likelihood sums `ref_nll_w` and `ref_nll_l` (`F32 [N]`)
//! plus per-pair tokenization digests `pair_sha256` (`U32 [N, 8]`) alongside full streaming
//! SHA-256 provenance metadata (`format = "rustymetal.dpo-ref-nll"`, `version = "1"`, `pi_ref = "base"`).
//! Any key, schema, version, dtype, shape, finiteness, or digest mismatch fails closed without
//! silent recompute, live fallback, or overwrite.

use super::chat::ChatDelimiters;
use super::{PreferenceBatch, PreferencePair, ref_pair_nll_sums};
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::safetensors::{self, SafeTensors};
use crate::sha256::{STREAM_CHUNK_BYTES, Sha256, format_hex};
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

/// Pinned `__metadata__.format` string.
pub const FORMAT: &str = "rustymetal.dpo-ref-nll";
/// Pinned `__metadata__.version` string.
pub const VERSION: &str = "1";
/// Pinned `__metadata__.pi_ref` string for Slice 1 (`DetachedRefGuard` base reference).
pub const PI_REF_BASE: &str = "base";
/// Sentinel for `init_adapter_sha256` when no `--init-adapter` is supplied.
pub const NONE_SHA256: &str = "none";

const REQUIRED_META_KEYS: [&str; 12] = [
    "format",
    "version",
    "num_pairs",
    "dataset_sha256",
    "pairs_sha256",
    "delimiters_sha256",
    "tokenizer_sha256",
    "base_model_sha256",
    "init_adapter_sha256",
    "pad_id",
    "pi_ref",
    "compute_device",
];

const REQUIRED_TENSORS: [&str; 3] = ["ref_nll_w", "ref_nll_l", "pair_sha256"];

/// Complete fail-closed provenance key for a DPO reference NLL cache file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefCacheKey {
    pub num_pairs: usize,
    pub dataset_sha256: String,
    pub pairs_sha256: String,
    pub delimiters_sha256: String,
    pub tokenizer_sha256: String,
    pub base_model_sha256: String,
    pub init_adapter_sha256: String,
    pub pad_id: u32,
    pub pi_ref: String,
    /// Flat `[N, 8]` little-endian `u32` words of each pair's canonical SHA-256 digest.
    pub pair_words: Vec<u32>,
}

impl RefCacheKey {
    /// Build a complete cache key from tokenized `pairs`, delimiter config, model path (HF
    /// safetensors dir or `.gguf`), optional `--init-adapter` dir, and `pad_id`.
    /// Streams all files in 1 MiB chunks; content-only (no path or mtime).
    pub fn from_model_path(
        pairs: &[PreferencePair],
        delimiters: &ChatDelimiters,
        raw_mode: bool,
        model_path: &Path,
        init_adapter: Option<&Path>,
        pad_id: u32,
    ) -> Result<Self> {
        let (base_model_sha256, tokenizer_sha256) = model_and_tokenizer_sha256(model_path)?;
        let init_adapter_sha256 = init_adapter_sha256(init_adapter)?;
        Self::from_parts(
            pairs,
            delimiters,
            raw_mode,
            tokenizer_sha256,
            base_model_sha256,
            init_adapter_sha256,
            pad_id,
        )
    }

    /// Build a cache key from precomputed model/tokenizer/adapter hashes (useful for synthetic
    /// in-memory fixtures and unit tests).
    pub fn from_parts(
        pairs: &[PreferencePair],
        delimiters: &ChatDelimiters,
        raw_mode: bool,
        tokenizer_sha256: String,
        base_model_sha256: String,
        init_adapter_sha256: String,
        pad_id: u32,
    ) -> Result<Self> {
        if pairs.is_empty() {
            return Err(Error::InvalidArgument("cannot build DPO ref cache key for an empty preference dataset".into()));
        }
        let delimiters_sha256 = delimiters_sha256(delimiters, raw_mode);
        let (pairs_sha256, pair_words) = hash_pairs(pairs);
        let dataset_sha256 = hash_dataset(pairs, &delimiters_sha256, &tokenizer_sha256, &pairs_sha256);
        Ok(RefCacheKey {
            num_pairs: pairs.len(),
            dataset_sha256,
            pairs_sha256,
            delimiters_sha256,
            tokenizer_sha256,
            base_model_sha256,
            init_adapter_sha256,
            pad_id,
            pi_ref: PI_REF_BASE.to_string(),
            pair_words,
        })
    }

    /// 16-hex short fingerprint of the combined key for compact stderr logging (never leaks tokens).
    pub fn short_id(&self) -> String {
        let mut h = Sha256::new();
        h.update_len_prefixed(b"rustymetal.dpo-ref-nll.key-id.v1");
        h.update_u64_le(self.num_pairs as u64);
        for s in [
            self.dataset_sha256.as_str(),
            self.pairs_sha256.as_str(),
            self.delimiters_sha256.as_str(),
            self.tokenizer_sha256.as_str(),
            self.base_model_sha256.as_str(),
            self.init_adapter_sha256.as_str(),
            self.pi_ref.as_str(),
        ] {
            h.update_len_prefixed(s.as_bytes());
        }
        h.update_u32_le(self.pad_id);
        let hex = h.finalize_hex();
        hex[..16].to_string()
    }
}

/// Domain-tagged, length-prefixed SHA-256 digest of a single tokenized [`PreferencePair`].
pub fn pair_digest(pair: &PreferencePair) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.dpo-ref-nll.pair.v1");
    h.update_u64_le(pair.prompt_len as u64);
    h.update_u64_le(pair.chosen_tokens.len() as u64);
    for &t in &pair.chosen_tokens {
        h.update_u32_le(t);
    }
    h.update_u64_le(pair.rejected_tokens.len() as u64);
    for &t in &pair.rejected_tokens {
        h.update_u32_le(t);
    }
    h.finalize()
}

/// Eight little-endian `u32` words representing [`pair_digest`].
pub fn pair_digest_words(pair: &PreferencePair) -> [u32; 8] {
    digest_to_words(&pair_digest(pair))
}

fn digest_to_words(d: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (dst, chunk) in out.iter_mut().zip(d.as_chunks::<4>().0) {
        *dst = u32::from_le_bytes(*chunk);
    }
    out
}

fn words_to_hex(words: &[u32]) -> String {
    let mut bytes = [0u8; 32];
    for (dst, &w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words.iter().take(8)) {
        *dst = w.to_le_bytes();
    }
    format_hex(&bytes)
}

fn hash_pairs(pairs: &[PreferencePair]) -> (String, Vec<u32>) {
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.dpo-ref-nll.pairs.v1");
    h.update_u64_le(pairs.len() as u64);
    let mut words = Vec::with_capacity(pairs.len() * 8);
    for p in pairs {
        let d = pair_digest(p);
        h.update(&d);
        words.extend_from_slice(&digest_to_words(&d));
    }
    (h.finalize_hex(), words)
}

fn hash_dataset(
    pairs: &[PreferencePair],
    delimiters_sha256: &str,
    tokenizer_sha256: &str,
    pairs_sha256: &str,
) -> String {
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.dpo-ref-nll.v1");
    h.update_u64_le(pairs.len() as u64);
    for p in pairs {
        h.update_u64_le(p.prompt_len as u64);
        h.update_u64_le(p.chosen_tokens.len() as u64);
        for &t in &p.chosen_tokens {
            h.update_u32_le(t);
        }
        h.update_u64_le(p.rejected_tokens.len() as u64);
        for &t in &p.rejected_tokens {
            h.update_u32_le(t);
        }
    }
    h.update_len_prefixed(delimiters_sha256.as_bytes());
    h.update_len_prefixed(tokenizer_sha256.as_bytes());
    h.update_len_prefixed(pairs_sha256.as_bytes());
    h.finalize_hex()
}

/// Domain-tagged, length-prefixed SHA-256 of delimiter mode (`"raw"` vs `"chat"`) and strings.
pub fn delimiters_sha256(delimiters: &ChatDelimiters, raw_mode: bool) -> String {
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.dpo-ref-nll.delimiters.v1");
    h.update_len_prefixed(if raw_mode { b"raw" } else { b"chat" });
    h.update_len_prefixed(delimiters.user_open.as_bytes());
    h.update_len_prefixed(delimiters.assistant_open.as_bytes());
    h.update_len_prefixed(delimiters.turn_close.as_bytes());
    h.finalize_hex()
}

fn select_dir_weight_files(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let index_path = dir.join("model.safetensors.index.json");
    let mut from_index = None;
    if index_path.exists() {
        let text = std::fs::read(&index_path).map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
        let j = json::parse_bytes(&text)?;
        let map = j
            .get("weight_map")
            .and_then(Json::as_object)
            .ok_or_else(|| Error::Format("index without weight_map".into()))?;
        let mut names: Vec<String> = map
            .iter()
            .map(|(_, f)| f.as_str().map(str::to_string).ok_or_else(|| Error::Format("weight_map value".into())))
            .collect::<Result<_>>()?;
        names.sort_unstable();
        names.dedup();
        if let Some(bad) = names.iter().find(|n| n.contains('/') || n.contains('\\') || n.starts_with('.')) {
            return Err(Error::Format(format!("weight_map file name {bad:?}")));
        }
        let entries: Vec<(String, PathBuf)> = names.into_iter().map(|n| (n.clone(), dir.join(&n))).collect();
        if entries.iter().all(|(_, p)| p.exists()) {
            from_index = Some(entries);
        }
    }
    let mut entries = match from_index {
        Some(e) => e,
        None if dir.join("model.safetensors").exists() => {
            vec![("model.safetensors".to_string(), dir.join("model.safetensors"))]
        }
        None => {
            let mut found = Vec::new();
            for entry in std::fs::read_dir(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))? {
                let Ok(entry) = entry else { continue };
                let p = entry.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with("model") && name.ends_with(".safetensors") {
                    found.push((name.to_string(), p));
                }
            }
            found
        }
    };
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    if entries.is_empty() {
        return Err(Error::InvalidArgument(format!("no .safetensors files in {}", dir.display())));
    }
    Ok(entries)
}

fn file_len(path: &Path) -> Result<u64> {
    let meta = std::fs::metadata(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(Error::Io(format!("{}: expected a regular file", path.display())));
    }
    Ok(meta.len())
}

fn stream_framed_file(h: &mut Sha256, rel_name: &str, path: &Path) -> Result<()> {
    let expected = file_len(path)?;
    h.update_len_prefixed(rel_name.as_bytes());
    h.update_u64_le(expected);
    let read = h.update_file(path)?;
    if read != expected {
        return Err(Error::Io(format!(
            "{}: file size changed during hashing (expected {expected} bytes, read {read})",
            path.display()
        )));
    }
    Ok(())
}

fn stream_framed_file_dual(h1: &mut Sha256, h2: &mut Sha256, rel_name: &str, path: &Path) -> Result<()> {
    let expected = file_len(path)?;
    for h in [&mut *h1, &mut *h2] {
        h.update_len_prefixed(rel_name.as_bytes());
        h.update_u64_le(expected);
    }
    let mut file = std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let mut chunk = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                h1.update(&chunk[..n]);
                h2.update(&chunk[..n]);
                total = total.wrapping_add(n as u64);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", path.display()))),
        }
    }
    if total != expected {
        return Err(Error::Io(format!(
            "{}: file size changed during hashing (expected {expected} bytes, read {total})",
            path.display()
        )));
    }
    Ok(())
}

/// Stream-hash the base model and tokenizer (content-only, no path or mtime) in `Weights::open_dir`
/// selection order for HF directories, or a single streaming pass for `.gguf` files.
pub fn model_and_tokenizer_sha256(model_path: &Path) -> Result<(String, String)> {
    if model_path.extension().is_some_and(|e| e == "gguf") {
        let expected = file_len(model_path)?;
        let mut fh = Sha256::new();
        let read = fh.update_file(model_path)?;
        if read != expected {
            return Err(Error::Io(format!(
                "{}: file size changed during hashing (expected {expected} bytes, read {read})",
                model_path.display()
            )));
        }
        let file_digest = fh.finalize();
        let mut bm = Sha256::new();
        bm.update_len_prefixed(b"rustymetal.dpo-ref-nll.base-model.gguf.v1");
        bm.update_u64_le(expected);
        bm.update(&file_digest);
        let mut tk = Sha256::new();
        tk.update_len_prefixed(b"rustymetal.dpo-ref-nll.tokenizer.gguf.v1");
        tk.update_u64_le(expected);
        tk.update(&file_digest);
        return Ok((bm.finalize_hex(), tk.finalize_hex()));
    }
    if !model_path.is_dir() {
        return Err(Error::Io(format!("{}: expected a model directory or .gguf file", model_path.display())));
    }
    let weights = select_dir_weight_files(model_path)?;
    let mut bm = Sha256::new();
    bm.update_len_prefixed(b"rustymetal.dpo-ref-nll.base-model.dir.v1");
    bm.update_u64_le((2 + weights.len()) as u64);
    stream_framed_file(&mut bm, "config.json", &model_path.join("config.json"))?;

    let mut tk = Sha256::new();
    tk.update_len_prefixed(b"rustymetal.dpo-ref-nll.tokenizer.v1");
    stream_framed_file_dual(&mut bm, &mut tk, "tokenizer.json", &model_path.join("tokenizer.json"))?;

    for (rel_name, p) in &weights {
        stream_framed_file(&mut bm, rel_name, p)?;
    }
    Ok((bm.finalize_hex(), tk.finalize_hex()))
}

/// Stream-hash `--init-adapter` (`adapter_config.json`, `adapter_model.safetensors`), or `"none"`.
pub fn init_adapter_sha256(init_adapter: Option<&Path>) -> Result<String> {
    let Some(dir) = init_adapter else {
        return Ok(NONE_SHA256.to_string());
    };
    if !dir.is_dir() {
        return Err(Error::Io(format!("{}: expected an adapter directory", dir.display())));
    }
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.dpo-ref-nll.init-adapter.v1");
    h.update_u64_le(2);
    for rel_name in ["adapter_config.json", "adapter_model.safetensors"] {
        stream_framed_file(&mut h, rel_name, &dir.join(rel_name))?;
    }
    Ok(h.finalize_hex())
}

/// Evaluate frozen base-model reference NLL sums `(ref_nll_w, ref_nll_l)` (`F32 [N]` each) over
/// `pairs` using [`ref_pair_nll_sums`] (`DetachedRefGuard`, `pi_ref = base`, `no_grad`, 0-ULP).
pub fn compute_ref_nlls(model: &mut LlamaModel, pairs: &[PreferencePair], pad_id: u32) -> Result<(Array, Array)> {
    if pairs.is_empty() {
        return Err(Error::InvalidArgument("cannot compute reference NLLs for an empty preference dataset".into()));
    }
    let n = pairs.len();
    let mut rw_vals = Vec::with_capacity(n);
    let mut rl_vals = Vec::with_capacity(n);
    for (i, p) in pairs.iter().enumerate() {
        let batch = PreferenceBatch::new(vec![p.clone()], pad_id)?;
        let (rw, rl) = ref_pair_nll_sums(model, &batch)?;
        let wb = rw.to_bits()?;
        let lb = rl.to_bits()?;
        if wb.len() != 1 || lb.len() != 1 {
            return Err(Error::Internal(format!("ref_pair_nll_sums returned unexpected lengths ({}, {})", wb.len(), lb.len())));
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
        let file = std::fs::File::open(tmp).map_err(io)?;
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
    if key.pi_ref != PI_REF_BASE {
        return Err(Error::Unsupported(format!("pi_ref {:?} is not supported (expected {PI_REF_BASE:?})", key.pi_ref)));
    }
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
        std::fs::rename(&tmp, path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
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
    let info = st.info(name).ok_or_else(|| Error::Format(format!("{pfx}missing required tensor {name:?}")))?;
    if info.dtype != "F32" {
        return Err(Error::Format(format!("{pfx}tensor {name:?} has dtype {} (expected F32)", info.dtype)));
    }
    if info.shape != [n] {
        return Err(Error::Format(format!("{pfx}tensor {name:?} has shape {:?} (expected [{n}])", info.shape)));
    }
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

/// Fail-closed load and full verification of a DPO reference NLL cache file.
/// Returns owned `(ref_nll_w, ref_nll_l)` (`F32 [N]` on `device`). Never recomputes or falls back.
pub fn load_ref_cache(path: &Path, key: &RefCacheKey, device: Device) -> Result<(Array, Array)> {
    let pfx = format!("--cache-ref-logprobs {}: ", path.display());
    if key.num_pairs == 0 {
        return Err(Error::InvalidArgument(format!("{pfx}dataset has 0 preference pairs")));
    }
    if key.pi_ref != PI_REF_BASE {
        return Err(Error::Unsupported(format!("{pfx}pi_ref {:?} is not supported (expected {PI_REF_BASE:?})", key.pi_ref)));
    }
    if key.pair_words.len() != key.num_pairs.saturating_mul(8) {
        return Err(Error::InvalidArgument(format!(
            "{pfx}pair_sha256 words length {} != {} * 8",
            key.pair_words.len(),
            key.num_pairs
        )));
    }
    let st = SafeTensors::open(path, Device::Cpu).map_err(|e| prefix_err(&pfx, e))?;

    let mut meta: HashMap<&str, &str> = HashMap::with_capacity(st.metadata().len());
    for (k, v) in st.metadata() {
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
    if pi_ref != PI_REF_BASE {
        return Err(Error::Unsupported(format!("{pfx}pi_ref {pi_ref:?} is not supported (expected {PI_REF_BASE:?})")));
    }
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
        ("base_model_sha256", key.base_model_sha256.as_str()),
        ("init_adapter_sha256", key.init_adapter_sha256.as_str()),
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

    for info in st.tensors() {
        if !REQUIRED_TENSORS.contains(&info.name.as_str()) {
            return Err(Error::Format(format!("{pfx}unexpected extra tensor {:?}", info.name)));
        }
    }
    for name in REQUIRED_TENSORS {
        if st.info(name).is_none() {
            return Err(Error::Format(format!("{pfx}missing required tensor {name:?}")));
        }
    }

    let n = key.num_pairs;
    let p_info = st.info("pair_sha256").ok_or_else(|| Error::Format(format!("{pfx}missing required tensor \"pair_sha256\"")))?;
    if p_info.dtype != "U32" {
        return Err(Error::Format(format!("{pfx}tensor \"pair_sha256\" has dtype {} (expected U32)", p_info.dtype)));
    }
    if p_info.shape != [n, 8] {
        return Err(Error::Format(format!("{pfx}tensor \"pair_sha256\" has shape {:?} (expected [{n}, 8])", p_info.shape)));
    }
    let p_raw = st.raw_bytes("pair_sha256").map_err(|e| prefix_err(&pfx, e))?;
    if p_raw.len() != n * 8 * 4 {
        return Err(Error::Format(format!("{pfx}tensor \"pair_sha256\" byte length {} != {}", p_raw.len(), n * 8 * 4)));
    }
    let got_words: Vec<u32> = p_raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    for i in 0..n {
        let got_row = &got_words[i * 8..(i + 1) * 8];
        let want_row = &key.pair_words[i * 8..(i + 1) * 8];
        if got_row != want_row {
            let got_hex = words_to_hex(got_row);
            let want_hex = words_to_hex(want_row);
            return Err(Error::InvalidArgument(format!(
                "{pfx}cache key mismatch on pair_sha256[{i}] (cached {}, current {}); delete the file or pass --rewrite-ref-logprobs to regenerate",
                prefix16(&got_hex),
                prefix16(&want_hex)
            )));
        }
    }

    let rw_vals = read_f32_tensor(&st, "ref_nll_w", n, &pfx)?;
    let rl_vals = read_f32_tensor(&st, "ref_nll_l", n, &pfx)?;
    Ok((Array::from_slice(&rw_vals, &[n], device)?, Array::from_slice(&rl_vals, &[n], device)?))
}

#[cfg(test)]
mod tests;
