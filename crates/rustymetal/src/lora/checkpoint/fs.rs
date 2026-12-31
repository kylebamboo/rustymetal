//! Zero-`unsafe` POSIX filesystem guards and streaming 4-file atomic staging for LoRA trainer
//! checkpoints (`docs/FP_CONTRACT_LORA_RESUME.md`).

use crate::json::{self, Json};
use crate::lora::{CONFIG_FILE, LoraAdapter, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use crate::safetensors::{MAX_HEADER_BYTES, dtype_name};
use crate::sha256::Sha256;
use crate::{Array, Error, Result};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum JSON file size read for `trainer_state.json` / `adapter_config.json` (16 MiB).
pub const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Streaming `BufWriter` buffer size (`<= 8 MiB`, eliminating 2x host-RAM spikes).
const STREAM_BUF_BYTES: usize = 4 * 1024 * 1024;
/// Maximum collision retries when generating unique staged temp filenames or directories.
pub(super) const MAX_STAGING_NAME_RETRIES: usize = 64;

use kernels::metal::sys::fs::{
    OpenNofollowOptions, file_id, is_nofollow_err, open_dir_nofollow, open_nofollow,
    path_file_id_nofollow, rename_replacing, sync_dir_file,
};

static STAGED_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) fn unsafe_dir(path: &Path) -> Error {
    Error::InvalidArgument(format!("lora checkpoint: REFUSED: unsafe directory or symlink at '{}'", path.display()))
}

pub(super) fn unsafe_file(path: &Path) -> Error {
    Error::InvalidArgument(format!("lora checkpoint: REFUSED: unsafe file or symlink at '{}'", path.display()))
}

pub(super) fn io_err(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

/// Lexically normalize a directory path by stripping redundant trailing `/` and non-leading `.`
/// segments while preserving `..`, leading `.`, and `/`, so POSIX `lstat` / `O_NOFOLLOW` inspect
/// the final component itself instead of traversing a symlinked directory via trailing `/` or `/.`.
pub(super) fn normalize_lexical_path(path: &Path) -> PathBuf {
    PathBuf::from_iter(path.components())
}

/// Open an existing real directory (`O_NOFOLLOW`, verified `is_dir()`) and flush directory metadata.
pub(super) fn sync_dir(dir: &Path) -> Result<()> {
    let dir = normalize_lexical_path(dir);
    ensure_safe_existing_dir(&dir)?;
    let dir_fd = open_dir_nofollow(&dir).map_err(|e| {
        if is_nofollow_err(&e) { unsafe_dir(&dir) } else { io_err(&dir, e) }
    })?;
    let fmd = dir_fd.metadata().map_err(|e| io_err(&dir, e))?;
    if !fmd.is_dir() {
        return Err(unsafe_dir(&dir));
    }
    sync_dir_file(&dir_fd).map_err(|e| io_err(&dir, e))
}

/// Verify an existing directory is a real directory (not a symlink or non-directory).
pub(super) fn ensure_safe_existing_dir(dir: &Path) -> Result<()> {
    let dir = normalize_lexical_path(dir);
    let md = std::fs::symlink_metadata(&dir).map_err(|e| io_err(&dir, e))?;
    if md.file_type().is_symlink() || !md.is_dir() {
        return Err(unsafe_dir(&dir));
    }
    Ok(())
}

/// Require a complete checkpoint directory for training resume.
pub(super) fn check_required_files(dir: &Path) -> Result<()> {
    for file in [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, CONFIG_FILE, WEIGHTS_FILE] {
        let path = dir.join(file);
        match std::fs::symlink_metadata(&path) {
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_file() {
                    return Err(unsafe_file(&path));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::Io(format!(
                    "--resume: missing {file} in {} (use --init-adapter {} for fresh AdamW)",
                    dir.display(),
                    dir.display()
                )));
            }
            Err(e) => return Err(io_err(&path, e)),
        }
    }
    Ok(())
}

/// Ensure an output directory exists and is a real directory (never following a symlinked target).
pub(super) fn ensure_safe_output_dir(dir: &Path) -> Result<()> {
    let dir = normalize_lexical_path(dir);
    match std::fs::symlink_metadata(&dir) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_dir() {
                return Err(unsafe_dir(&dir));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(&dir).map_err(|ce| io_err(&dir, ce))?;
            ensure_safe_existing_dir(&dir)
        }
        Err(e) => Err(io_err(&dir, e)),
    }
}

/// Verify that if `path` exists, it is a regular file (never a symlink, FIFO, device, or directory).
pub(super) fn ensure_safe_target_file(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_file() {
                return Err(unsafe_file(path));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_err(path, e)),
    }
}

/// Open an existing regular file with `symlink_metadata` pre-check + `O_NOFOLLOW` + `fstat` re-check.
/// Refuses symlinks, FIFOs, sockets, devices, and directories without blocking.
pub(super) fn open_safe_regular_file(path: &Path) -> Result<File> {
    let md = std::fs::symlink_metadata(path).map_err(|e| io_err(path, e))?;
    if md.file_type().is_symlink() || !md.is_file() {
        return Err(unsafe_file(path));
    }
    let file = open_nofollow(path).map_err(|e| {
        if is_nofollow_err(&e) {
            // ELOOP / reparse refusal from O_NOFOLLOW race
            unsafe_file(path)
        } else {
            io_err(path, e)
        }
    })?;
    let fmd = file.metadata().map_err(|e| io_err(path, e))?;
    if !fmd.is_file() {
        return Err(unsafe_file(path));
    }
    Ok(file)
}

/// Read a regular file with `O_NOFOLLOW` and a hard `max_bytes` cap (`MAX_JSON_BYTES` = 16 MiB).
pub(super) fn read_capped_regular_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let file = open_safe_regular_file(path)?;
    let len = file.metadata().map_err(|e| io_err(path, e))?.len();
    if len > max_bytes as u64 {
        return Err(Error::Format(format!(
            "lora checkpoint: '{}' size {len} exceeds maximum {max_bytes} bytes",
            path.display()
        )));
    }
    let mut buf = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    let mut limited = file.take((max_bytes as u64).saturating_add(1));
    limited.read_to_end(&mut buf).map_err(|e| io_err(path, e))?;
    if buf.len() > max_bytes {
        return Err(Error::Format(format!(
            "lora checkpoint: '{}' size {} exceeds maximum {max_bytes} bytes",
            path.display(),
            buf.len()
        )));
    }
    Ok(buf)
}

/// Stream-hash an opened regular file from its current offset (rewinds first) and return its
/// lowercase 64-hex SHA-256 digest.
pub(super) fn hash_file_from_start(file: &mut File, path: &Path) -> Result<String> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0)).map_err(|e| io_err(path, e))?;
    let mut h = Sha256::new();
    h.update_reader(file).map_err(|e| io_err(path, e))?;
    Ok(h.finalize_hex())
}

/// Open a regular file safely (`O_NOFOLLOW`) and stream-hash its full contents.
pub(super) fn hash_safe_regular_file(path: &Path) -> Result<String> {
    let mut f = open_safe_regular_file(path)?;
    hash_file_from_start(&mut f, path)
}

/// Safely unlink stale trainer sidecars (and ownership-verified managed `<dir>/ema/` exports)
/// when writing PEFT-only output into an existing checkpoint directory. Pre-validates all targets
/// before removing any file and preserves unowned `<dir>/ema/` directories untouched.
pub fn unlink_stale_sidecars(dir: &Path) -> Result<()> {
    let dir = normalize_lexical_path(dir);
    ensure_safe_existing_dir(&dir)?;
    let prior_status = super::ema_provenance::probe_prior_ema_export_status(&dir)?;
    let retirement = super::ema_export::PlannedEmaRetirement::plan(&prior_status, true, true);
    retirement.verify_ready(&dir)?;
    let sidecars = [
        crate::lora::TRAINER_STATE_FILE,
        crate::lora::OPTIMIZER_STATE_FILE,
        crate::lora::EMA_STATE_FILE,
        crate::lora::NB_LORA_STATE_FILE,
    ];
    for name in sidecars {
        ensure_safe_target_file(&dir.join(name))?;
    }
    retirement.execute(&dir)?;
    remove_nb_sidecar(&dir)?;
    for name in [crate::lora::TRAINER_STATE_FILE, crate::lora::OPTIMIZER_STATE_FILE] {
        let p = dir.join(name);
        match std::fs::symlink_metadata(&p) {
            Ok(_) => std::fs::remove_file(&p).map_err(|e| io_err(&p, e))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err(&p, e)),
        }
    }
    sync_dir(&dir)
}

pub(super) fn remove_nb_sidecar(dir: &Path) -> Result<()> {
    let path = dir.join(crate::lora::NB_LORA_STATE_FILE);
    ensure_safe_target_file(&path)?;
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_err(&path, e)),
    }
}

fn tag8(name: &str) -> String {
    crate::sha256::sha256(name.as_bytes())[..4].iter().map(|b| format!("{b:02x}")).collect()
}

fn rand16() -> String {
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// RAII staged temporary file (`.rmx-ckpt-<tag8>-<rand16>-<pid>-<seq>.partial`) bound to its
/// creator's `(dev, ino)` via an open descriptor. Uncommitted drops remove only if `still_ours()`.
pub(super) struct StagedGuard {
    target: PathBuf,
    partial: PathBuf,
    file: File,
    committed: bool,
}

impl StagedGuard {
    pub(super) fn create(dir: &Path, target_name: &str) -> Result<Self> {
        let target = dir.join(target_name);
        ensure_safe_target_file(&target)?;
        let tag = tag8(target_name);
        let rand = rand16();
        let pid = std::process::id();
        for _ in 0..MAX_STAGING_NAME_RETRIES {
            let seq = STAGED_SEQ.fetch_add(1, Ordering::Relaxed);
            let partial = dir.join(format!(".rmx-ckpt-{tag}-{rand}-{pid}-{seq}.partial"));
            match OpenNofollowOptions::new().write(true).create_new(true).open(&partial) {
                Ok(file) => return Ok(StagedGuard { target, partial, file, committed: false }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_err(&partial, e)),
            }
        }
        Err(Error::Io(format!("{}: no free staged checkpoint name", dir.display())))
    }

    pub(super) fn partial_path(&self) -> &Path {
        &self.partial
    }

    pub(super) fn try_clone_file(&self) -> Result<File> {
        self.file.try_clone().map_err(|e| io_err(&self.partial, e))
    }

    pub(super) fn still_ours(&self) -> bool {
        match (file_id(&self.file), path_file_id_nofollow(&self.partial)) {
            (Ok(open), Ok(path)) => open == path,
            _ => false,
        }
    }

    /// Write raw bytes, compute SHA-256 incrementally, flush, and `sync_all()`.
    pub(super) fn write_bytes_and_sync(&mut self, bytes: &[u8]) -> Result<String> {
        let f = self.file.try_clone().map_err(|e| io_err(&self.partial, e))?;
        let mut w = HashingBufWriter::new(f);
        w.write_all(bytes).map_err(|e| io_err(&self.partial, e))?;
        let (f, digest) = w.finish().map_err(|e| io_err(&self.partial, e))?;
        f.sync_all().map_err(|e| io_err(&self.partial, e))?;
        Ok(digest)
    }

    /// Stream a safetensors file (`BufWriter <= 8 MiB` + incremental `Sha256`) one tensor at a
    /// time, eliminating the 2x host-RAM spike of `safetensors::save`, then `sync_all()`.
    pub(super) fn write_safetensors_and_sync(&mut self, tensors: &[(&str, &Array)], metadata: &[(&str, &str)]) -> Result<String> {
        let mut header: Vec<(String, Json)> = Vec::with_capacity(tensors.len() + usize::from(!metadata.is_empty()));
        if !metadata.is_empty() {
            let m = metadata.iter().map(|(k, v)| (k.to_string(), Json::String(v.to_string()))).collect();
            header.push(("__metadata__".to_string(), Json::Object(m)));
        }
        let mut offset = 0usize;
        for (name, a) in tensors {
            if *name == "__metadata__" {
                return Err(Error::InvalidArgument("tensor name __metadata__ is reserved".into()));
            }
            let esize = a.dtype().size();
            let n_bytes = a
                .size()
                .checked_mul(esize)
                .ok_or_else(|| Error::Format(format!("safetensors: tensor {name:?} byte size overflows")))?;
            let end = offset
                .checked_add(n_bytes)
                .ok_or_else(|| Error::Format(format!("safetensors: total byte offset overflows at {name:?}")))?;
            let entry = vec![
                ("dtype".to_string(), Json::String(dtype_name(a.dtype()).into())),
                ("shape".to_string(), Json::Array(a.shape().iter().map(|&d| Json::from_u64(d as u64)).collect())),
                ("data_offsets".to_string(), Json::Array(vec![Json::from_u64(offset as u64), Json::from_u64(end as u64)])),
            ];
            header.push((name.to_string(), Json::Object(entry)));
            offset = end;
        }
        let mut h_bytes = Json::Object(header).to_json().into_bytes();
        // Reject duplicate tensor names before writing any bytes.
        json::parse_bytes(&h_bytes).map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
        h_bytes.resize(h_bytes.len().div_ceil(8) * 8, b' ');
        if h_bytes.len() > MAX_HEADER_BYTES {
            return Err(Error::Format(format!("safetensors header of {} bytes exceeds {MAX_HEADER_BYTES}", h_bytes.len())));
        }

        let f = self.file.try_clone().map_err(|e| io_err(&self.partial, e))?;
        let mut w = HashingBufWriter::new(f);
        w.write_all(&(h_bytes.len() as u64).to_le_bytes()).map_err(|e| io_err(&self.partial, e))?;
        w.write_all(&h_bytes).map_err(|e| io_err(&self.partial, e))?;

        let mut scratch = Vec::<u8>::with_capacity(65_536 * 4);
        for (_, a) in tensors {
            let bits = a.to_bits()?;
            let esize = a.dtype().size();
            for chunk in bits.chunks(65_536) {
                scratch.clear();
                match esize {
                    4 => {
                        for &b in chunk {
                            scratch.extend_from_slice(&b.to_le_bytes());
                        }
                    }
                    _ => {
                        for &b in chunk {
                            scratch.extend_from_slice(&(b as u16).to_le_bytes());
                        }
                    }
                }
                w.write_all(&scratch).map_err(|e| io_err(&self.partial, e))?;
            }
        }
        let (f, digest) = w.finish().map_err(|e| io_err(&self.partial, e))?;
        f.sync_all().map_err(|e| io_err(&self.partial, e))?;
        Ok(digest)
    }
}

impl Drop for StagedGuard {
    fn drop(&mut self) {
        if !self.committed && self.still_ours() {
            let _ = std::fs::remove_file(&self.partial);
        }
    }
}

/// Verify all staged files are still owned by this process and targets are safe, without renaming.
pub(super) fn verify_staged_files_ready(dir: &Path, staged: &mut [StagedGuard]) -> Result<()> {
    ensure_safe_existing_dir(dir)?;
    for s in staged {
        if !s.still_ours() {
            s.committed = true; // do not remove someone else's replacement
            return Err(Error::Io(format!(
                "lora checkpoint: staged '{}' replaced pre-commit; unchanged",
                s.partial.display()
            )));
        }
        ensure_safe_target_file(&s.target)?;
    }
    Ok(())
}

/// Rename a single verified staged file atomically (re-verifying ownership first).
pub(super) fn rename_one_staged(s: &mut StagedGuard) -> Result<()> {
    if !s.still_ours() {
        s.committed = true;
        return Err(Error::Io(format!(
            "lora checkpoint: staged '{}' replaced pre-commit; unchanged",
            s.partial.display()
        )));
    }
    rename_replacing(&s.partial, &s.target)?;
    s.committed = true;
    Ok(())
}

/// Verify all staged files are still owned by this process and targets are safe, then atomically
/// rename them in the caller-supplied order and `sync_all()` the directory.
pub(super) fn commit_staged_files(dir: &Path, mut staged: Vec<StagedGuard>) -> Result<()> {
    verify_staged_files_ready(dir, &mut staged)?;
    for s in &mut staged {
        rename_one_staged(s)?;
    }
    sync_dir(dir)
}

/// Verify `name` is a single normal filename component (no `/`, `\`, `.`, `..`, or empty string).
pub(super) fn validate_single_filename(name: &str) -> Result<()> {
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) if !name.contains('/') && !name.contains('\\') => Ok(()),
        _ => Err(Error::InvalidArgument(format!(
            "lora checkpoint: filename must be a single path component, got {name:?}"
        ))),
    }
}

/// Atomically write `bytes` into `dir/filename` via `O_NOFOLLOW | create_new` staging, `(dev, ino)`
/// ownership verification, `sync_all()`, atomic rename, and parent directory `sync_all()`.
pub fn write_atomic_file_checked(dir: &Path, filename: &str, bytes: &[u8]) -> Result<()> {
    validate_single_filename(filename)?;
    let dir = normalize_lexical_path(dir);
    ensure_safe_output_dir(&dir)?;
    let mut staged = StagedGuard::create(&dir, filename)?;
    let _ = staged.write_bytes_and_sync(bytes)?;
    commit_staged_files(&dir, vec![staged])
}

/// Streaming, zero-`unsafe`, `O_NOFOLLOW` atomic 2-file PEFT save (`adapter_model.safetensors`
/// -> `adapter_config.json` -> `dir.sync_all()`), safe for `--init-adapter DIR --out DIR`.
pub fn save_peft_atomic(dir: &Path, adapter: &LoraAdapter, peft_experts: bool) -> Result<()> {
    let dir = normalize_lexical_path(dir);
    ensure_safe_output_dir(&dir)?;
    let (peft_tensors, cfg_text) = adapter.peft_tensors_and_config(peft_experts)?;
    let mut staged_model = StagedGuard::create(&dir, WEIGHTS_FILE)?;
    let peft_refs: Vec<(&str, &Array)> = peft_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    let _ = staged_model.write_safetensors_and_sync(&peft_refs, &[("format", "pt")])?;
    let mut staged_cfg = StagedGuard::create(&dir, CONFIG_FILE)?;
    let _ = staged_cfg.write_bytes_and_sync(cfg_text.as_bytes())?;
    commit_staged_files(&dir, vec![staged_model, staged_cfg])
}

/// Atomic 2-file PEFT save combined with fail-closed stale trainer/EMA sidecar and managed
/// `<dir>/ema/` retirement. Pre-validates ALL stale cleanup targets (including pinned live
/// `<dir>/ema/` provenance) strictly BEFORE staging or touching live PEFT files, and re-validates
/// strictly BEFORE the first live rename so unsafe sidecars leave prior live files untouched.
pub fn save_peft_atomic_and_unlink_stale(
    dir: &Path,
    adapter: &LoraAdapter,
    peft_experts: bool,
) -> Result<()> {
    let dir = normalize_lexical_path(dir);
    ensure_safe_output_dir(&dir)?;
    let prior_status = super::ema_provenance::probe_prior_ema_export_status(&dir)?;
    let retirement = super::ema_export::PlannedEmaRetirement::plan(&prior_status, true, true);
    let check_stale_targets = || -> Result<()> {
        retirement.verify_ready(&dir)?;
        for name in [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE, crate::lora::EMA_STATE_FILE, crate::lora::NB_LORA_STATE_FILE] {
            ensure_safe_target_file(&dir.join(name))?;
        }
        Ok(())
    };
    check_stale_targets()?;

    let (peft_tensors, cfg_text) = adapter.peft_tensors_and_config(peft_experts)?;
    let mut staged_model = StagedGuard::create(&dir, WEIGHTS_FILE)?;
    let peft_refs: Vec<(&str, &Array)> = peft_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    let _ = staged_model.write_safetensors_and_sync(&peft_refs, &[("format", "pt")])?;
    let mut staged_cfg = StagedGuard::create(&dir, CONFIG_FILE)?;
    let _ = staged_cfg.write_bytes_and_sync(cfg_text.as_bytes())?;
    drop(peft_refs);
    drop(peft_tensors);

    let mut staged = [staged_model, staged_cfg];
    verify_staged_files_ready(&dir, &mut staged)?;
    check_stale_targets()?;

    for s in &mut staged {
        rename_one_staged(s)?;
    }
    retirement.execute(&dir)?;
    remove_nb_sidecar(&dir)?;
    for name in [TRAINER_STATE_FILE, OPTIMIZER_STATE_FILE] {
        let p = dir.join(name);
        ensure_safe_target_file(&p)?;
        match std::fs::symlink_metadata(&p) {
            Ok(_) => std::fs::remove_file(&p).map_err(|e| io_err(&p, e))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err(&p, e)),
        }
    }
    sync_dir(&dir)
}

struct HashingBufWriter {
    inner: BufWriter<File>,
    hasher: Sha256,
}

impl HashingBufWriter {
    fn new(file: File) -> Self {
        HashingBufWriter {
            inner: BufWriter::with_capacity(STREAM_BUF_BYTES, file),
            hasher: Sha256::new(),
        }
    }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.hasher.update(buf);
        self.inner.write_all(buf)
    }

    fn finish(mut self) -> std::io::Result<(File, String)> {
        self.inner.flush()?;
        let file = self.inner.into_inner().map_err(|e| e.into_error())?;
        Ok((file, self.hasher.finalize_hex()))
    }
}
