//! Reference NLL cache provenance and content digests.

use super::super::chat::ChatDelimiters;
use super::super::{PreferencePair, RefPolicyMode};
use crate::json::{self, Json};
use crate::sha256::{STREAM_CHUNK_BYTES, Sha256, format_hex};
use crate::{Error, Result};
use kernels::metal::sys::fs::create_dir_private;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Pinned `__metadata__.format` string.
pub const FORMAT: &str = "rustymetal.dpo-ref-nll";
/// Pinned `__metadata__.version` string.
pub const VERSION: &str = "1";
/// Pinned `__metadata__.pi_ref` string for the detached base reference.
pub const PI_REF_BASE: &str = "base";
/// Pinned `__metadata__.pi_ref` string for the attached init-adapter reference.
pub const PI_REF_INIT_ADAPTER: &str = "init_adapter";
/// Sentinel for an absent init adapter or WSP patch.
pub const NONE_SHA256: &str = "none";

const INIT_ADAPTER_FILES: [&str; 2] = ["adapter_config.json", "adapter_model.safetensors"];

/// Private, temporary copy of the exact init-adapter files bound to a cache key.
#[derive(Debug)]
pub struct InitAdapterSnapshot {
    path: PathBuf,
    sha256: String,
}

impl InitAdapterSnapshot {
    /// Capture and verify the adapter files before loading the adapter from [`Self::path`].
    pub fn capture(dir: &Path) -> Result<Self> {
        Self::capture_inner(
            dir,
            #[cfg(test)]
            |_| {},
        )
    }

    pub(super) fn capture_inner(
        dir: &Path,
        #[cfg(test)] after_config_copy: impl FnOnce(&Path),
    ) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let before_sha = init_adapter_sha256(Some(dir))?;
        let tmp = std::env::temp_dir();
        let path = loop {
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = tmp.join(format!("rustymetal-dpo-init-{}-{seq}", std::process::id()));
            match create_dir_private(&path, false) {
                Ok(()) => break path,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(Error::Io(format!("{}: {e}", path.display()))),
            }
        };
        let mut snapshot = Self { path, sha256: String::new() };
        let copy = |name| {
            let src = dir.join(name);
            std::fs::copy(&src, snapshot.path.join(name))
                .map_err(|e| Error::Io(format!("{}: cannot snapshot init adapter: {e}", src.display())))
        };
        let [config, weights] = INIT_ADAPTER_FILES;
        copy(config)?;
        #[cfg(test)]
        after_config_copy(snapshot.path());
        copy(weights)?;
        snapshot.sha256 = init_adapter_sha256(Some(snapshot.path()))?;
        if snapshot.sha256 != before_sha {
            return Err(Error::Io(format!("{}: init adapter changed during snapshot capture", dir.display())));
        }
        Ok(snapshot)
    }

    /// Directory containing the copied adapter config and weights, valid until drop.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Content digest of the copied adapter files.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

impl Drop for InitAdapterSnapshot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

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
    pub wsp_patch_sha256: String,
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

    /// Select the reference policy. The attached mode requires an init-adapter digest.
    pub fn with_ref_mode(mut self, mode: RefPolicyMode) -> Result<Self> {
        self.pi_ref = match mode {
            RefPolicyMode::BaseDetached => PI_REF_BASE,
            RefPolicyMode::AttachedInitAdapter => PI_REF_INIT_ADAPTER,
        }
        .to_string();
        self.validate_ref_mode()?;
        Ok(self)
    }

    /// Bind the content SHA-256 of the applied WSP patch or session file.
    pub fn with_wsp_patch_sha256(mut self, digest: String) -> Self {
        self.wsp_patch_sha256 = digest;
        self
    }

    pub(super) fn validate_ref_mode(&self) -> Result<()> {
        validate_pi_ref(&self.pi_ref)?;
        if self.pi_ref == PI_REF_INIT_ADAPTER
            && (self.init_adapter_sha256.is_empty() || self.init_adapter_sha256 == NONE_SHA256)
        {
            return Err(Error::InvalidArgument("pi_ref init_adapter requires an init_adapter_sha256 digest".into()));
        }
        if self.wsp_patch_sha256.is_empty() {
            return Err(Error::InvalidArgument("wsp_patch_sha256 must be a digest or \"none\"".into()));
        }
        Ok(())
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
            wsp_patch_sha256: NONE_SHA256.to_string(),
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
            self.wsp_patch_sha256.as_str(),
            self.pi_ref.as_str(),
        ] {
            h.update_len_prefixed(s.as_bytes());
        }
        h.update_u32_le(self.pad_id);
        let hex = h.finalize_hex();
        hex[..16].to_string()
    }

    /// 16-hex content digest prefix of the tokenized dataset (`dataset_sha256`).
    pub fn data_sha16(&self) -> &str {
        &self.dataset_sha256[..self.dataset_sha256.len().min(16)]
    }

    /// 16-hex content digest of the reference anchor (`pi_ref`, base model, init adapter, WSP patch, `pad_id`).
    pub fn ref_anchor_sha16(&self) -> String {
        let mut h = Sha256::new();
        h.update_len_prefixed(b"rustymetal.dpo-ref-nll.ref-anchor.v1");
        for s in [
            self.pi_ref.as_str(),
            self.base_model_sha256.as_str(),
            self.init_adapter_sha256.as_str(),
            self.wsp_patch_sha256.as_str(),
        ] {
            h.update_len_prefixed(s.as_bytes());
        }
        h.update_u32_le(self.pad_id);
        h.finalize_hex()[..16].to_string()
    }
}

pub(super) fn validate_pi_ref(pi_ref: &str) -> Result<()> {
    if !matches!(pi_ref, PI_REF_BASE | PI_REF_INIT_ADAPTER) {
        return Err(Error::Unsupported(format!(
            "pi_ref {pi_ref:?} is not supported (expected {PI_REF_BASE:?} or {PI_REF_INIT_ADAPTER:?})"
        )));
    }
    Ok(())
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

pub(super) fn words_to_hex(words: &[u32]) -> String {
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
        let text = crate::filemap::read_model_input_bounded(&index_path, crate::filemap::MAX_HF_INDEX_BYTES).map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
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

fn stream_model_file(
    hashes: &mut [&mut Sha256],
    rel_name: &str,
    path: &Path,
    open: &impl Fn(&Path) -> Result<std::fs::File>,
) -> Result<()> {
    let mut file = open(path)?;
    let io = |err| Error::Io(format!("{}: {err}", path.display()));
    let meta = file.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(Error::Io(format!("{}: expected a regular file", path.display())));
    }
    let expected = meta.len();
    for h in hashes.iter_mut() {
        h.update_len_prefixed(rel_name.as_bytes());
        h.update_u64_le(expected);
    }
    let mut reader = (&mut file).take(expected.saturating_add(1));
    let mut chunk = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                for hash in hashes.iter_mut() {
                    hash.update(&chunk[..n]);
                }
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
        return Ok(single_gguf_model_digests(expected, &fh.finalize()));
    }
    hf_model_digests(model_path, |path| {
        file_len(path)?;
        std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))
    })
}

pub(crate) fn single_gguf_model_digests(len: u64, digest: &[u8; 32]) -> (String, String) {
    let mut bm = Sha256::new();
    bm.update_len_prefixed(b"rustymetal.dpo-ref-nll.base-model.gguf.v1");
    bm.update_u64_le(len);
    bm.update(digest);
    let mut tk = Sha256::new();
    tk.update_len_prefixed(b"rustymetal.dpo-ref-nll.tokenizer.gguf.v1");
    tk.update_u64_le(len);
    tk.update(digest);
    (bm.finalize_hex(), tk.finalize_hex())
}

pub(crate) fn strict_model_and_tokenizer_sha256(path: &Path) -> Result<(String, String)> {
    hf_model_digests(path, |path| {
        crate::filemap::open_model_input(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))
    })
}

fn hf_model_digests(
    model_path: &Path,
    open: impl Fn(&Path) -> Result<std::fs::File>,
) -> Result<(String, String)> {
    if !model_path.is_dir() {
        return Err(Error::Io(format!("{}: expected a model directory or .gguf file", model_path.display())));
    }
    let weights = select_dir_weight_files(model_path)?;
    let mut bm = Sha256::new();
    bm.update_len_prefixed(b"rustymetal.dpo-ref-nll.base-model.dir.v1");
    bm.update_u64_le((2 + weights.len()) as u64);
    stream_model_file(&mut [&mut bm], "config.json", &model_path.join("config.json"), &open)?;

    let mut tk = Sha256::new();
    tk.update_len_prefixed(b"rustymetal.dpo-ref-nll.tokenizer.v1");
    stream_model_file(&mut [&mut bm, &mut tk], "tokenizer.json", &model_path.join("tokenizer.json"), &open)?;
    for (rel_name, p) in &weights {
        stream_model_file(&mut [&mut bm], rel_name, p, &open)?;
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
    for rel_name in INIT_ADAPTER_FILES {
        stream_framed_file(&mut h, rel_name, &dir.join(rel_name))?;
    }
    Ok(h.finalize_hex())
}
