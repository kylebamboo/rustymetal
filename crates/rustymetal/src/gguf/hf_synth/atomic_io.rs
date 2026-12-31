//! Atomic no-follow batch publication for synthesized HF/MLX metadata and tokenizer files.
//!
//! Uses C2b `kernels::metal::sys::{fs, rename_exclusive_at, unlink_at}` exclusively so
//! `crates/rustymetal` remains `#![deny(unsafe_code)]` with zero `std::os::{unix,fd}` imports.

use crate::{Error, Result};
use kernels::metal::sys::{self, fs};
use std::collections::HashSet;
use std::ffi::CString;
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
const MAX_TEMP_CREATE_ATTEMPTS: usize = 64;

/// Test-only deterministic failure injection points for [`write_atomic_batch_nofollow_hooked`].
#[cfg(test)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AtomicFault {
    /// Externally substitute the newly created temp file right before initial `fs::file_id`
    /// fails, verifying handle close, zero `unlink_at`, and preservation of the replacement.
    InitialFileIdAfterSwap,
    /// Inject an I/O error during `write_all` on the first staged file.
    Write,
    /// Inject an I/O error during `sync_all` on the first staged file.
    Sync,
    /// Externally replace the first staged temp path after staging but before publishing.
    SwapTempBeforePublish,
    /// Externally replace the staged temp path at `idx` immediately before its rename.
    SwapTempBeforeRename(usize),
}

/// RAII cleanup guard for one staged temporary file.
///
/// Always closes its open handle before guarded cleanup and unlinks ONLY when both the directory
/// identity and the temporary file identity still match what this process created.
struct StagedTempGuard<'a> {
    dir_fd: &'a File,
    dir_path: PathBuf,
    dir_id: fs::FileId,
    tmp_name: CString,
    tmp_path: PathBuf,
    tmp_id: fs::FileId,
    file: Option<File>,
    armed: bool,
}

impl Drop for StagedTempGuard<'_> {
    fn drop(&mut self) {
        // Always close the open handle first (mandatory on Windows, clean on Unix).
        drop(self.file.take());
        if !self.armed {
            return;
        }
        let dir_matches = fs::path_file_id_nofollow(&self.dir_path).ok() == Some(self.dir_id);
        let tmp_matches = fs::path_file_id_nofollow(&self.tmp_path).ok() == Some(self.tmp_id);
        if dir_matches && tmp_matches {
            let _ = sys::unlink_at(self.dir_fd, &self.tmp_name);
        }
    }
}

struct StagedEntry<'a> {
    file_name: String,
    dst_cstr: CString,
    dst_path: PathBuf,
    guard: StagedTempGuard<'a>,
}

fn validate_single_component(name: &str) -> Result<CString> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(Error::InvalidArgument(format!(
            "gguf hf-synth: invalid output file name {name:?}"
        )));
    }
    CString::new(name.as_bytes()).map_err(|_| {
        Error::InvalidArgument(format!("gguf hf-synth: invalid output file name {name:?}"))
    })
}

fn check_target_path(path: &Path, overwrite: bool) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Ok(md) if md.file_type().is_symlink() || !md.is_file() => Err(Error::InvalidArgument(
            format!("gguf hf-synth: refusing non-regular or symlink target {}", path.display()),
        )),
        Ok(_) if !overwrite => Err(Error::InvalidArgument(format!(
            "gguf hf-synth: output file already exists: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(e) => Err(Error::Io(format!("{}: {e}", path.display()))),
    }
}

fn check_forbidden_sidecars(dir: &Path, forbidden_sidecars: &[&str]) -> Result<()> {
    for &sidecar in forbidden_sidecars {
        let p = dir.join(sidecar);
        match std::fs::symlink_metadata(&p) {
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Ok(_) => {
                return Err(Error::InvalidArgument(format!(
                    "gguf hf-synth: incompatible existing sidecar {sidecar:?} in {} (use a fresh output directory or remove stale sidecar)",
                    dir.display()
                )));
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", p.display()))),
        }
    }
    Ok(())
}

fn create_exclusive_temp(dir: &Path, file_name: &str) -> Result<(CString, PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_str = format!(".{file_name}.tmp.{pid}.{seq}");
        let tmp_cstr = validate_single_component(&tmp_str)?;
        let tmp_path = dir.join(&tmp_str);
        match fs::OpenNofollowOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_cstr, tmp_path, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(Error::Io(format!(
                    "gguf hf-synth: create staged temp {}: {e}",
                    tmp_path.display()
                )));
            }
        }
    }
    Err(Error::Io(format!(
        "gguf hf-synth: exhausted temp file attempts for {file_name:?} in {}",
        dir.display()
    )))
}

fn sync_dir_best_effort(dir: &Path, dir_fd: &File) -> Result<()> {
    match fs::sync_dir_file(dir_fd) {
        Ok(()) => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::PermissionDenied | ErrorKind::InvalidInput | ErrorKind::Unsupported
            ) || fs::is_clone_fallback_err(&e) =>
        {
            Ok(())
        }
        Err(e) => Err(Error::Io(format!("{}: {e}", dir.display()))),
    }
}

fn dir_mismatch_err(dir: &Path, published: &[String]) -> Error {
    if published.is_empty() {
        Error::Io(format!(
            "gguf hf-synth: output directory {} changed before commit; output unchanged",
            dir.display()
        ))
    } else {
        Error::Io(format!(
            "gguf hf-synth: output directory {} changed before commit after publishing [{}]; remaining outputs unchanged",
            dir.display(),
            published.join(", ")
        ))
    }
}

fn temp_replaced_err(tmp_path: &Path, published: &[String]) -> Error {
    if published.is_empty() {
        Error::Io(format!(
            "gguf hf-synth: staged temp file {} was replaced before commit; output unchanged",
            tmp_path.display()
        ))
    } else {
        Error::Io(format!(
            "gguf hf-synth: staged temp file {} was replaced before commit after publishing [{}]; remaining outputs unchanged",
            tmp_path.display(),
            published.join(", ")
        ))
    }
}

fn with_published_context(err: Error, published: &[String]) -> Error {
    if published.is_empty() {
        return err;
    }
    let suffix = format!(
        " (after publishing [{}]; remaining outputs unchanged)",
        published.join(", ")
    );
    match err {
        Error::InvalidArgument(m) => Error::InvalidArgument(format!("{m}{suffix}")),
        Error::Io(m) => Error::Io(format!("{m}{suffix}")),
        Error::Format(m) => Error::Format(format!("{m}{suffix}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{m}{suffix}")),
        other => other,
    }
}

#[cfg(test)]
fn swap_path_with_foreign(path: &Path, payload: &[u8]) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::write(path, payload);
}

/// Atomically stage and publish `files` into `dir` without following symlinks, refusing any
/// incompatible existing sidecar in `forbidden_sidecars` before writing.
pub(crate) fn write_atomic_batch_nofollow(
    dir: &Path,
    files: &[(&str, &[u8])],
    forbidden_sidecars: &[&str],
    overwrite: bool,
) -> Result<()> {
    write_atomic_batch_nofollow_hooked(
        dir,
        files,
        forbidden_sidecars,
        overwrite,
        #[cfg(test)]
        None,
    )
}

pub(crate) fn write_atomic_batch_nofollow_hooked(
    dir: &Path,
    files: &[(&str, &[u8])],
    forbidden_sidecars: &[&str],
    overwrite: bool,
    #[cfg(test)] fault: Option<AtomicFault>,
) -> Result<()> {
    // 1. Validate component names and deduplicate planned target names.
    let mut seen = HashSet::with_capacity(files.len());
    let mut validated: Vec<(&str, CString, &[u8])> = Vec::with_capacity(files.len());
    for &(name, bytes) in files {
        let cstr = validate_single_component(name)?;
        if !seen.insert(name) {
            return Err(Error::InvalidArgument(format!(
                "gguf hf-synth: duplicate output file {name:?}"
            )));
        }
        validated.push((name, cstr, bytes));
    }
    for &sidecar in forbidden_sidecars {
        let _ = validate_single_component(sidecar)?;
    }

    // 2. Bind output directory without following symlinks.
    match std::fs::symlink_metadata(dir) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_dir() {
                return Err(Error::InvalidArgument(format!(
                    "gguf hf-synth: output path {} must be a real directory (not a symlink or file)",
                    dir.display()
                )));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            std::fs::create_dir_all(dir)
                .map_err(|err| Error::Io(format!("{}: {err}", dir.display())))?;
        }
        Err(e) => return Err(Error::Io(format!("{}: {e}", dir.display()))),
    }
    let dir_fd = fs::open_dir_nofollow(dir)
        .map_err(|e| Error::Io(format!("gguf hf-synth: open output dir {}: {e}", dir.display())))?;
    let dir_id = fs::file_id(&dir_fd)
        .map_err(|e| Error::Io(format!("gguf hf-synth: stat output dir {}: {e}", dir.display())))?;
    if fs::path_file_id_nofollow(dir).ok() != Some(dir_id) {
        return Err(dir_mismatch_err(dir, &[]));
    }

    // 3. Preflight sidecar exclusivity and destination targets before staging anything.
    check_forbidden_sidecars(dir, forbidden_sidecars)?;
    for &(name, _, _) in &validated {
        check_target_path(&dir.join(name), overwrite)?;
    }

    // 4. Stage and fsync all files with immediate StagedTempGuard arming.
    let mut staged: Vec<StagedEntry<'_>> = Vec::with_capacity(validated.len());
    for (file_name, dst_cstr, bytes) in validated {
        if fs::path_file_id_nofollow(dir).ok() != Some(dir_id) {
            return Err(dir_mismatch_err(dir, &[]));
        }
        let (tmp_name, tmp_path, file) = create_exclusive_temp(dir, file_name)?;

        let init_id_res = {
            #[cfg(test)]
            if staged.is_empty() && matches!(fault, Some(AtomicFault::InitialFileIdAfterSwap)) {
                swap_path_with_foreign(&tmp_path, b"foreign-temp-initial");
                Err(std::io::Error::other("injected initial file_id failure"))
            } else {
                fs::file_id(&file)
            }
            #[cfg(not(test))]
            {
                fs::file_id(&file)
            }
        };
        let tmp_id = match init_id_res {
            Ok(id) => id,
            Err(e) => {
                // Identity unproven: close handle and NEVER call unlink_at.
                drop(file);
                return Err(Error::Io(format!(
                    "gguf hf-synth: failed to query staged temp identity for {} (possible leftover temp file left untouched): {e}",
                    tmp_path.display()
                )));
            }
        };

        let mut guard = StagedTempGuard {
            dir_fd: &dir_fd,
            dir_path: dir.to_path_buf(),
            dir_id,
            tmp_name,
            tmp_path,
            tmp_id,
            file: Some(file),
            armed: true,
        };

        if let Some(f) = guard.file.as_mut() {
            let write_res = {
                #[cfg(test)]
                if staged.is_empty() && matches!(fault, Some(AtomicFault::Write)) {
                    Err(std::io::Error::other("injected write_all failure"))
                } else {
                    f.write_all(bytes)
                }
                #[cfg(not(test))]
                {
                    f.write_all(bytes)
                }
            };
            write_res.map_err(|e| Error::Io(format!("{}: {e}", guard.tmp_path.display())))?;

            let sync_res = {
                #[cfg(test)]
                if staged.is_empty() && matches!(fault, Some(AtomicFault::Sync)) {
                    Err(std::io::Error::other("injected sync_all failure"))
                } else {
                    f.sync_all()
                }
                #[cfg(not(test))]
                {
                    f.sync_all()
                }
            };
            sync_res.map_err(|e| Error::Io(format!("{}: {e}", guard.tmp_path.display())))?;

            guard.tmp_id = fs::file_id(f)
                .map_err(|e| Error::Io(format!("{}: {e}", guard.tmp_path.display())))?;
        }
        // Explicitly close handle before publication.
        drop(guard.file.take());

        staged.push(StagedEntry {
            file_name: file_name.to_string(),
            dst_cstr,
            dst_path: dir.join(file_name),
            guard,
        });
    }

    // 5. Revalidate directory and forbidden sidecars before entering publish loop.
    #[cfg(test)]
    if matches!(fault, Some(AtomicFault::SwapTempBeforePublish))
        && let Some(first) = staged.first()
    {
        swap_path_with_foreign(&first.guard.tmp_path, b"foreign-before-publish");
    }
    if fs::path_file_id_nofollow(dir).ok() != Some(dir_id) {
        return Err(dir_mismatch_err(dir, &[]));
    }
    check_forbidden_sidecars(dir, forbidden_sidecars)?;

    // 6. Per-file identity recheck immediately before EACH rename.
    let mut published: Vec<String> = Vec::with_capacity(staged.len());
    for entry in &mut staged {
        #[cfg(test)]
        if matches!(fault, Some(AtomicFault::SwapTempBeforeRename(target)) if target == published.len())
        {
            swap_path_with_foreign(&entry.guard.tmp_path, b"foreign-before-rename");
        }
        if fs::path_file_id_nofollow(dir).ok() != Some(dir_id) {
            return Err(dir_mismatch_err(dir, &published));
        }
        if fs::path_file_id_nofollow(&entry.guard.tmp_path).ok() != Some(entry.guard.tmp_id) {
            // Preserve the external replacement untouched and never publish it.
            entry.guard.armed = false;
            return Err(temp_replaced_err(&entry.guard.tmp_path, &published));
        }
        check_target_path(&entry.dst_path, overwrite)
            .map_err(|e| with_published_context(e, &published))?;

        if overwrite {
            fs::rename_replacing(&entry.guard.tmp_path, &entry.dst_path)
                .map_err(|e| with_published_context(e, &published))?;
        } else if let Err(e) =
            sys::rename_exclusive_at(&dir_fd, &entry.guard.tmp_name, &dir_fd, &entry.dst_cstr)
        {
            let err = if e.kind() == ErrorKind::AlreadyExists {
                Error::InvalidArgument(format!(
                    "gguf hf-synth: output file already exists: {}",
                    entry.dst_path.display()
                ))
            } else {
                fs::format_replace_io_err(&entry.dst_path, e)
            };
            return Err(with_published_context(err, &published));
        }
        entry.guard.armed = false;
        published.push(entry.file_name.clone());
    }

    sync_dir_best_effort(dir, &dir_fd)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tmp_path::TmpPath;

    fn ok<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> T {
        r.unwrap_or_else(|e| panic!("unexpected error: {e}"))
    }

    fn list_tmps(d: &Path) -> Vec<String> {
        ok(std::fs::read_dir(d))
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect()
    }

    #[test]
    fn atomic_io_fault_ordering_ownership_and_guard_invariants() {
        // 1. InitialFileIdAfterSwap: handle closed, NO unlink_at, substituted temp survives untouched.
        {
            let dir = TmpPath::dir("rmx_synth_io", "init_file_id_swap");
            ok(std::fs::write(dir.join("a.json"), b"orig-a"));
            let err = write_atomic_batch_nofollow_hooked(
                &dir,
                &[("a.json", b"new-a"), ("b.json", b"new-b")],
                &[],
                true,
                Some(AtomicFault::InitialFileIdAfterSwap),
            )
            .err()
            .unwrap_or_else(|| panic!("expected Io error"));
            assert!(matches!(err, Error::Io(ref m) if m.contains("possible leftover temp file")));
            assert_eq!(ok(std::fs::read(dir.join("a.json"))), b"orig-a");
            assert!(!dir.join("b.json").exists());
            let tmps = list_tmps(&dir);
            assert_eq!(tmps.len(), 1, "substituted temp must survive untouched: {tmps:?}");
            assert_eq!(ok(std::fs::read(dir.join(&tmps[0]))), b"foreign-temp-initial");
        }

        // 2. Write & Sync failures: destinations intact, zero owned .tmp leftovers.
        for (tag, fault) in [("write", AtomicFault::Write), ("sync", AtomicFault::Sync)] {
            let dir = TmpPath::dir("rmx_synth_io", tag);
            ok(std::fs::write(dir.join("a.json"), b"keep-a"));
            let err = write_atomic_batch_nofollow_hooked(
                &dir,
                &[("a.json", b"new-a"), ("b.json", b"new-b")],
                &[],
                true,
                Some(fault),
            )
            .err()
            .unwrap_or_else(|| panic!("expected Io error for {tag}"));
            assert!(matches!(err, Error::Io(_)));
            assert_eq!(ok(std::fs::read(dir.join("a.json"))), b"keep-a");
            assert!(!dir.join("b.json").exists());
            assert!(list_tmps(&dir).is_empty(), "{tag}: zero owned .tmp leftovers allowed");
        }

        // 3. SwapTempBeforePublish: refuses with "output unchanged", external replacement survives,
        //    other owned temp cleaned up.
        {
            let dir = TmpPath::dir("rmx_synth_io", "swap_before_pub");
            ok(std::fs::write(dir.join("a.json"), b"keep-a"));
            let err = write_atomic_batch_nofollow_hooked(
                &dir,
                &[("a.json", b"new-a"), ("b.json", b"new-b")],
                &[],
                true,
                Some(AtomicFault::SwapTempBeforePublish),
            )
            .err()
            .unwrap_or_else(|| panic!("expected Io error"));
            assert!(matches!(err, Error::Io(ref m) if m.contains("output unchanged")));
            assert_eq!(ok(std::fs::read(dir.join("a.json"))), b"keep-a");
            assert!(!dir.join("b.json").exists());
            let tmps = list_tmps(&dir);
            assert_eq!(tmps.len(), 1, "only foreign replacement should remain: {tmps:?}");
            assert_eq!(ok(std::fs::read(dir.join(&tmps[0]))), b"foreign-before-publish");
        }

        // 4. SwapTempBeforeRename(1): file A publishes, temp B replaced before B's rename ->
        //    B refused with accurate report naming A (NEVER "output unchanged"), B's dest & foreign
        //    replacement both survive untouched, A remains published!
        for (tag, overwrite) in [("swap_rename_excl", false), ("swap_rename_repl", true)] {
            let dir = TmpPath::dir("rmx_synth_io", tag);
            if overwrite {
                ok(std::fs::write(dir.join("a.json"), b"old-a"));
                ok(std::fs::write(dir.join("b.json"), b"old-b"));
            }
            let err = write_atomic_batch_nofollow_hooked(
                &dir,
                &[("a.json", b"new-a"), ("b.json", b"new-b")],
                &[],
                overwrite,
                Some(AtomicFault::SwapTempBeforeRename(1)),
            )
            .err()
            .unwrap_or_else(|| panic!("expected Io error for {tag}"));
            let Error::Io(msg) = err else { panic!("expected Io") };
            assert!(msg.contains("after publishing [a.json]"), "{tag}: bad msg {msg}");
            assert!(!msg.contains("output unchanged"), "{tag}: must not claim output unchanged: {msg}");
            assert_eq!(ok(std::fs::read(dir.join("a.json"))), b"new-a");
            if overwrite {
                assert_eq!(ok(std::fs::read(dir.join("b.json"))), b"old-b");
            } else {
                assert!(!dir.join("b.json").exists());
            }
            let tmps = list_tmps(&dir);
            assert_eq!(tmps.len(), 1, "{tag}: foreign B replacement must survive: {tmps:?}");
            assert_eq!(ok(std::fs::read(dir.join(&tmps[0]))), b"foreign-before-rename");
        }

        // 5. Symlink dir / symlink destination / !overwrite occupied destination refusal.
        {
            let base = TmpPath::dir("rmx_synth_io", "symlink_and_excl");
            let real = base.join("real");
            ok(std::fs::create_dir(&real));
            let link_dir = base.join("link_dir");
            ok(kernels::metal::sys::fs::create_symlink(&real, &link_dir));
            let err_dir = write_atomic_batch_nofollow_hooked(&link_dir, &[("a.json", b"{}")], &[], true, None)
                .err()
                .unwrap_or_else(|| panic!("expected symlink dir refusal"));
            assert!(matches!(err_dir, Error::InvalidArgument(_)));

            let target_file = real.join("target.json");
            ok(std::fs::write(&target_file, b"keep"));
            let link_file = real.join("a.json");
            ok(kernels::metal::sys::fs::create_symlink(&target_file, &link_file));
            let err_sym = write_atomic_batch_nofollow_hooked(&real, &[("a.json", b"new")], &[], true, None)
                .err()
                .unwrap_or_else(|| panic!("expected symlink dst refusal"));
            assert!(matches!(err_sym, Error::InvalidArgument(_)));
            assert_eq!(ok(std::fs::read(&target_file)), b"keep");

            let err_excl = write_atomic_batch_nofollow_hooked(&real, &[("target.json", b"new")], &[], false, None)
                .err()
                .unwrap_or_else(|| panic!("expected occupied dst refusal"));
            assert!(matches!(err_excl, Error::InvalidArgument(_)));
            assert_eq!(ok(std::fs::read(&target_file)), b"keep");
            assert!(list_tmps(&real).is_empty());
        }
    }
}
