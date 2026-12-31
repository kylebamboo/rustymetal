//! Isolated content-addressed Fast PTX disk cache (`RXCF` v1).
//!
//! Strictly separated from T2 `ExecMode::Exact`'s `PtxCache` (`RXCU` v1) by both key domain and
//! directory namespace (`fast-v1/`). Refuses CUBINs on disk, length-frames every input dimension
//! (including headers and compiler binary identity), and distinguishes corrupt framing (miss +
//! self-heal) from validly framed semantic mismatches (`E_CUDA_SM_TARGET`).

use super::{Sha256, TMP_SEQ, TempFileGuard, hex_encode, open_dir_nofollow, sha256};
use crate::cuda::caps::CudaMmaFamily;
use crate::cuda::compile::{CompiledArtifact, CompiledArtifactKind};
use crate::sys::fs::{OpenNofollowOptions, create_dir_private, open_nofollow};
use crate::sys::{rename_exclusive_at, unlink_at};
use crate::{Error, Result};
use std::ffi::CString;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

/// Magic bytes for isolated Fast PTX cache envelopes.
pub const FAST_CACHE_MAGIC: [u8; 4] = *b"RXCF";
/// Current Fast cache envelope version.
pub const FAST_CACHE_VERSION: u32 = 1;
/// Fixed header byte size of an `RXCF` v1 envelope (`magic + ver + meta_len + meta_sha + payload_len + payload_sha`).
pub const FAST_CACHE_FIXED_HEADER_BYTES: usize = 4 + 4 + 4 + 32 + 8 + 32;
/// Maximum serialized metadata byte size permitted in a Fast PTX cache envelope.
pub const MAX_FAST_CACHE_META_BYTES: usize = 64 * 1024;
/// Maximum PTX payload byte size permitted in a Fast PTX cache envelope (32 MiB).
pub const MAX_FAST_CACHE_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;
/// Maximum total `RXCF` envelope byte size read from or written to disk.
pub const MAX_FAST_CACHE_ENVELOPE_BYTES: usize =
    FAST_CACHE_FIXED_HEADER_BYTES + MAX_FAST_CACHE_META_BYTES + MAX_FAST_CACHE_PAYLOAD_BYTES;
const KEY_DOMAIN_FAST: &[u8] = b"rustymetal-cuda-fast-ptx-cache-v1\0";

fn family_tag(family: CudaMmaFamily) -> &'static str {
    match family {
        CudaMmaFamily::WarpMmaSync => "warp_mma_sync",
        CudaMmaFamily::Wgmma => "wgmma",
        CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta: 256 } => "tcgen05_tmem256",
        CudaMmaFamily::Tcgen05Tmem { .. } => "tcgen05_tmem_other",
    }
}

/// Complete length-framed input tuple for deriving a [`FastPtxCacheKey`].
#[derive(Clone, Debug)]
pub struct FastPtxCacheKeyInput<'a> {
    pub effective_source: &'a [u8],
    pub effective_headers: &'a [(&'a str, &'a [u8])],
    pub tier: &'a str,
    pub variant: &'a str,
    pub full_target_suffix: &'a str,
    pub family: CudaMmaFamily,
    pub entry_symbol: &'a str,
    pub abi_revision: u32,
    pub ordered_flags: &'a [String],
    pub compiler_version: (i32, i32),
    pub compiler_identity: &'a str,
    pub image_kind: CompiledArtifactKind,
}

/// Metadata stored inside each `RXCF` v1 envelope and verified against the lookup key on every hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastCacheMetadata {
    pub key_digest: [u8; 32],
    pub tier: String,
    pub variant: String,
    pub full_target_suffix: String,
    pub family_tag: String,
    pub entry_symbol: String,
    pub abi_revision: u32,
    pub compiler_version: (i32, i32),
    pub compiler_identity: String,
    pub image_kind: CompiledArtifactKind,
}

/// Collision-resistant key for the isolated Fast PTX cache.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FastPtxCacheKey {
    digest: [u8; 32],
    metadata: FastCacheMetadata,
}

impl core::hash::Hash for FastCacheMetadata {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.key_digest.hash(state);
        self.image_kind.hash(state);
    }
}

impl FastPtxCacheKey {
    /// Derive a Fast cache key length-framing every dimension that affects compiled output.
    pub fn compute(input: &FastPtxCacheKeyInput<'_>) -> Self {
        let ftag = family_tag(input.family);
        let mut h = Sha256::new();
        h.update(KEY_DOMAIN_FAST);
        h.update(&[input.image_kind.tag()]);
        h.update_len_prefixed(input.tier.as_bytes());
        h.update_len_prefixed(input.variant.as_bytes());
        h.update_len_prefixed(input.full_target_suffix.as_bytes());
        h.update_len_prefixed(ftag.as_bytes());
        h.update_len_prefixed(input.entry_symbol.as_bytes());
        h.update(&input.abi_revision.to_le_bytes());
        h.update(&input.compiler_version.0.to_le_bytes());
        h.update(&input.compiler_version.1.to_le_bytes());
        h.update_len_prefixed(input.compiler_identity.as_bytes());
        h.update(&(input.ordered_flags.len() as u64).to_le_bytes());
        for flag in input.ordered_flags {
            h.update_len_prefixed(flag.as_bytes());
        }
        h.update(&(input.effective_headers.len() as u64).to_le_bytes());
        for &(name, bytes) in input.effective_headers {
            h.update_len_prefixed(name.as_bytes());
            h.update_len_prefixed(bytes);
        }
        h.update_len_prefixed(input.effective_source);
        let digest = h.finalize();
        let metadata = FastCacheMetadata {
            key_digest: digest,
            tier: input.tier.to_string(),
            variant: input.variant.to_string(),
            full_target_suffix: input.full_target_suffix.to_string(),
            family_tag: ftag.to_string(),
            entry_symbol: input.entry_symbol.to_string(),
            abi_revision: input.abi_revision,
            compiler_version: input.compiler_version,
            compiler_identity: input.compiler_identity.to_string(),
            image_kind: input.image_kind,
        };
        Self { digest, metadata }
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub fn digest_hex(&self) -> String {
        hex_encode(&self.digest)
    }

    pub fn metadata(&self) -> &FastCacheMetadata {
        &self.metadata
    }

    pub fn file_name(&self) -> String {
        format!("{}.fast.rxcf", self.digest_hex())
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if buf.len().saturating_sub(*pos) < 4 {
        return Err(Error::Format("Fast cache envelope truncated (u32)".into()));
    }
    let v = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_str(buf: &[u8], pos: &mut usize) -> Result<String> {
    let len = read_u32(buf, pos)? as usize;
    if buf.len().saturating_sub(*pos) < len {
        return Err(Error::Format("Fast cache envelope truncated (string)".into()));
    }
    let s = core::str::from_utf8(&buf[*pos..*pos + len])
        .map_err(|_| Error::Format("Fast cache metadata contains invalid UTF-8".into()))?;
    *pos += len;
    Ok(s.to_string())
}

/// Compute the exact serialized metadata byte length of `meta` using checked arithmetic.
pub fn fast_metadata_encoded_len(meta: &FastCacheMetadata) -> Option<usize> {
    // 32 (key_digest) + 1 (kind) + 4 (abi_rev) + 4 (cmaj) + 4 (cmin) + 6 * 4 (u32 str lens)
    let mut total: usize = 32 + 1 + 4 + 4 + 4 + 6 * 4;
    for s in [
        meta.tier.as_str(),
        meta.variant.as_str(),
        meta.full_target_suffix.as_str(),
        meta.family_tag.as_str(),
        meta.entry_symbol.as_str(),
        meta.compiler_identity.as_str(),
    ] {
        let _ = u32::try_from(s.len()).ok()?;
        total = total.checked_add(s.len())?;
    }
    Some(total)
}

/// Encode a Fast cache envelope binding full metadata + payload digest.
pub fn encode_fast_entry(meta: &FastCacheMetadata, payload: &[u8]) -> Vec<u8> {
    let mut meta_buf = Vec::new();
    meta_buf.extend_from_slice(&meta.key_digest);
    meta_buf.push(meta.image_kind.tag());
    meta_buf.extend_from_slice(&meta.abi_revision.to_le_bytes());
    meta_buf.extend_from_slice(&meta.compiler_version.0.to_le_bytes());
    meta_buf.extend_from_slice(&meta.compiler_version.1.to_le_bytes());
    push_str(&mut meta_buf, &meta.tier);
    push_str(&mut meta_buf, &meta.variant);
    push_str(&mut meta_buf, &meta.full_target_suffix);
    push_str(&mut meta_buf, &meta.family_tag);
    push_str(&mut meta_buf, &meta.entry_symbol);
    push_str(&mut meta_buf, &meta.compiler_identity);

    let meta_hash = sha256(&meta_buf);
    let payload_hash = sha256(payload);
    let mut out = Vec::with_capacity(4 + 4 + 4 + 32 + 8 + 32 + meta_buf.len() + payload.len());
    out.extend_from_slice(&FAST_CACHE_MAGIC);
    out.extend_from_slice(&FAST_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&(meta_buf.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta_hash);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload_hash);
    out.extend_from_slice(&meta_buf);
    out.extend_from_slice(payload);
    out
}

/// Decode and integrity-check a Fast cache envelope without semantic key matching.
pub fn decode_fast_entry(bytes: &[u8]) -> Result<(FastCacheMetadata, Vec<u8>)> {
    const FIXED: usize = FAST_CACHE_FIXED_HEADER_BYTES;
    if bytes.len() > MAX_FAST_CACHE_ENVELOPE_BYTES {
        return Err(Error::Format(format!(
            "Fast cache envelope exceeds {MAX_FAST_CACHE_ENVELOPE_BYTES}-byte limit"
        )));
    }
    if bytes.len() < FIXED {
        return Err(Error::Format("Fast cache envelope truncated".into()));
    }
    if bytes[0..4] != FAST_CACHE_MAGIC {
        return Err(Error::Format("Fast cache envelope invalid magic".into()));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != FAST_CACHE_VERSION {
        return Err(Error::Format(format!("unsupported Fast cache version {version}")));
    }
    let meta_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if meta_len > MAX_FAST_CACHE_META_BYTES {
        return Err(Error::Format(format!(
            "Fast cache metadata length {meta_len} exceeds {MAX_FAST_CACHE_META_BYTES}-byte limit"
        )));
    }
    let expected_meta_hash = &bytes[12..44];
    let payload_len = u64::from_le_bytes([
        bytes[44], bytes[45], bytes[46], bytes[47], bytes[48], bytes[49], bytes[50], bytes[51],
    ]);
    if payload_len > MAX_FAST_CACHE_PAYLOAD_BYTES as u64 {
        return Err(Error::Format(format!(
            "Fast cache payload length {payload_len} exceeds {MAX_FAST_CACHE_PAYLOAD_BYTES}-byte limit"
        )));
    }
    let expected_payload_hash = &bytes[52..84];
    let meta_end = FIXED
        .checked_add(meta_len)
        .ok_or_else(|| Error::Format("Fast cache metadata length overflow".into()))?;
    let total_end = usize::try_from(payload_len)
        .ok()
        .and_then(|p| meta_end.checked_add(p))
        .ok_or_else(|| Error::Format("Fast cache payload length overflow".into()))?;
    if total_end != bytes.len() {
        return Err(Error::Format("Fast cache envelope length mismatch".into()));
    }
    let meta_slice = &bytes[FIXED..meta_end];
    let payload_slice = &bytes[meta_end..total_end];
    if sha256(meta_slice) != expected_meta_hash {
        return Err(Error::Format("Fast cache metadata SHA-256 mismatch".into()));
    }
    if sha256(payload_slice) != expected_payload_hash {
        return Err(Error::Format("Fast cache payload SHA-256 mismatch".into()));
    }
    if meta_slice.len() < 32 + 1 + 4 + 8 {
        return Err(Error::Format("Fast cache metadata block truncated".into()));
    }
    let mut key_digest = [0u8; 32];
    key_digest.copy_from_slice(&meta_slice[0..32]);
    let mut pos = 32usize;
    let kind = CompiledArtifactKind::from_tag(meta_slice[pos])
        .ok_or_else(|| Error::Format("invalid Fast cache artifact kind".into()))?;
    pos += 1;
    let abi_revision = read_u32(meta_slice, &mut pos)?;
    let cmaj = read_u32(meta_slice, &mut pos)? as i32;
    let cmin = read_u32(meta_slice, &mut pos)? as i32;
    let tier = read_str(meta_slice, &mut pos)?;
    let variant = read_str(meta_slice, &mut pos)?;
    let full_target_suffix = read_str(meta_slice, &mut pos)?;
    let family_tag = read_str(meta_slice, &mut pos)?;
    let entry_symbol = read_str(meta_slice, &mut pos)?;
    let compiler_identity = read_str(meta_slice, &mut pos)?;
    if pos != meta_slice.len() {
        return Err(Error::Format("Fast cache metadata has trailing bytes".into()));
    }
    Ok((
        FastCacheMetadata {
            key_digest,
            tier,
            variant,
            full_target_suffix,
            family_tag,
            entry_symbol,
            abi_revision,
            compiler_version: (cmaj, cmin),
            compiler_identity,
            image_kind: kind,
        },
        payload_slice.to_vec(),
    ))
}

/// Lookup outcome for [`FastPtxCache::get`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FastCacheLookup {
    Miss,
    Hit(CompiledArtifact),
    /// Framing/checksum corruption (safe to treat as a miss and self-heal).
    Corrupted(String),
    /// Validly framed envelope whose metadata/kind conflicts with the requested key (fail closed).
    SemanticMismatch(String),
}

/// Persistent atomic, symlink-safe disk cache dedicated exclusively to Fast PTX artifacts.
#[derive(Clone, Debug)]
pub struct FastPtxCache {
    dir: PathBuf,
}

impl FastPtxCache {
    /// Open or create a dedicated Fast cache directory (`0o700`, rejecting symlinks).
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        if dir.as_os_str().is_empty() {
            return Err(Error::InvalidArgument("Fast CUDA cache directory path is empty".into()));
        }
        match fs::symlink_metadata(&dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(Error::Io(format!(
                        "refusing symlink as Fast CUDA cache directory: {}",
                        dir.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(Error::Io(format!(
                        "Fast CUDA cache path is not a directory: {}",
                        dir.display()
                    )));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                create_dir_private(&dir, true).map_err(|e| {
                    Error::Io(format!("create Fast CUDA cache dir {}: {e}", dir.display()))
                })?;
            }
            Err(e) => {
                return Err(Error::Io(format!("stat Fast CUDA cache dir {}: {e}", dir.display())));
            }
        }
        let _verified = open_dir_nofollow(&dir)?;
        Ok(Self { dir })
    }

    /// Open the default isolated Fast cache subdirectory (`<cuda-cache>/fast-v1`), if resolved.
    pub fn open_default() -> Option<Self> {
        super::PtxCache::default_dir()
            .map(|root| root.join("fast-v1"))
            .and_then(|d| Self::open(d).ok())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Look up `key`, refusing CUBINs and distinguishing corrupt framing from semantic mismatch.
    pub fn get(&self, key: &FastPtxCacheKey) -> Result<FastCacheLookup> {
        if key.metadata.image_kind != CompiledArtifactKind::Ptx {
            return Ok(FastCacheLookup::SemanticMismatch(
                "CUBIN artifacts are refused in the Fast PTX disk cache".into(),
            ));
        }
        let path = self.dir.join(key.file_name());
        let file = match open_nofollow(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(FastCacheLookup::Miss),
            Err(e) => return Err(Error::Io(format!("open Fast cache entry {}: {e}", path.display()))),
        };
        let mut raw = Vec::new();
        let read_cap = (MAX_FAST_CACHE_ENVELOPE_BYTES as u64) + 1;
        file.take(read_cap)
            .read_to_end(&mut raw)
            .map_err(|e| Error::Io(format!("read Fast cache entry {}: {e}", path.display())))?;
        if raw.len() > MAX_FAST_CACHE_ENVELOPE_BYTES {
            return Ok(FastCacheLookup::Corrupted(format!(
                "Fast cache entry exceeds {MAX_FAST_CACHE_ENVELOPE_BYTES}-byte envelope limit"
            )));
        }
        let (meta, bytes) = match decode_fast_entry(&raw) {
            Ok(parsed) => parsed,
            Err(Error::Format(msg)) => return Ok(FastCacheLookup::Corrupted(msg)),
            Err(e) => return Err(e),
        };
        if meta.image_kind != CompiledArtifactKind::Ptx {
            return Ok(FastCacheLookup::SemanticMismatch(format!(
                "Fast PTX cache entry has disallowed image kind {:?}",
                meta.image_kind
            )));
        }
        if meta != key.metadata {
            return Ok(FastCacheLookup::SemanticMismatch(format!(
                "Fast cache metadata mismatch: got target={} variant={} tier={} abi={}",
                meta.full_target_suffix, meta.variant, meta.tier, meta.abi_revision
            )));
        }
        Ok(FastCacheLookup::Hit(CompiledArtifact {
            kind: meta.image_kind,
            bytes,
            log: String::new(),
        }))
    }

    /// Remove a corrupt cache entry before self-healing publication.
    pub fn remove_corrupt(&self, key: &FastPtxCacheKey) {
        if let Ok(dir_fd) = open_dir_nofollow(&self.dir)
            && let Ok(c_name) = CString::new(key.file_name())
        {
            let _ = unlink_at(&dir_fd, &c_name);
        }
    }

    /// Atomically publish validated PTX bytes under `key`. Concurrent losing writers succeed
    /// idempotently (`Ok(false)`) and keep their validated local bytes.
    pub fn put(&self, key: &FastPtxCacheKey, payload: &[u8]) -> Result<bool> {
        if key.metadata.image_kind != CompiledArtifactKind::Ptx {
            return Err(Error::InvalidArgument(
                "Fast PTX disk cache refuses non-PTX artifacts".into(),
            ));
        }
        let meta_len = fast_metadata_encoded_len(&key.metadata).ok_or_else(|| {
            Error::InvalidArgument("Fast PTX cache metadata length overflow".into())
        })?;
        if meta_len > MAX_FAST_CACHE_META_BYTES {
            return Err(Error::InvalidArgument(format!(
                "Fast PTX cache metadata ({meta_len} B) exceeds {MAX_FAST_CACHE_META_BYTES}-byte limit"
            )));
        }
        if payload.len() > MAX_FAST_CACHE_PAYLOAD_BYTES {
            return Err(Error::InvalidArgument(format!(
                "Fast PTX payload ({} B) exceeds {MAX_FAST_CACHE_PAYLOAD_BYTES}-byte cache limit",
                payload.len()
            )));
        }
        let encoded = encode_fast_entry(&key.metadata, payload);
        if encoded.len() > MAX_FAST_CACHE_ENVELOPE_BYTES {
            return Err(Error::InvalidArgument(format!(
                "Fast PTX cache envelope ({} B) exceeds {MAX_FAST_CACHE_ENVELOPE_BYTES}-byte limit",
                encoded.len()
            )));
        }
        let dir_fd = open_dir_nofollow(&self.dir)?;
        let final_name = key.file_name();
        let c_final = CString::new(final_name.as_str())
            .map_err(|_| Error::InvalidArgument("Fast cache filename contains NUL".into()))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".tmp-fast-{}-{seq}.rxcf", std::process::id());
        let c_tmp = CString::new(tmp_name.as_str())
            .map_err(|_| Error::InvalidArgument("Fast temp filename contains NUL".into()))?;
        let tmp_path = self.dir.join(&tmp_name);

        let mut tmp_file = OpenNofollowOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| Error::Io(format!("create Fast temp file {}: {e}", tmp_path.display())))?;
        let mut guard = TempFileGuard { dir_fd: &dir_fd, name: c_tmp, armed: true };
        tmp_file
            .write_all(&encoded)
            .and_then(|()| tmp_file.sync_all())
            .map_err(|e| Error::Io(format!("write Fast temp file {}: {e}", tmp_path.display())))?;
        drop(tmp_file);

        match rename_exclusive_at(&dir_fd, &guard.name, &dir_fd, &c_final) {
            Ok(()) => {
                guard.armed = false;
                Ok(true)
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(Error::Io(format!("rename Fast cache entry {final_name}: {e}"))),
        }
    }
}
