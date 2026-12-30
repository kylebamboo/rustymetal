//! Source-descriptor staging and rollback for checkpoint publication.

use super::io::{STREAM_CHUNK_BYTES, random_hex_16, sync_staged_file};
use crate::wsp::atomic_io::sync_parent_dir_with;
use crate::{Error, Result};
use kernels::metal::sys::fs::{
    OpenNofollowOptions, ensure_writable, file_id, is_clone_fallback_err, is_nofollow_err,
    open_dir_nofollow, read_at,
};
use kernels::metal::sys::{
    clone_file_exclusive, create_dir_at_private, open_dir_at_nofollow, remove_empty_dir_at,
    rename_exclusive_at, unlink_at,
};
use std::collections::BTreeSet;
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn stream_copy_exclusive(
    reader: &File,
    canon_src_file: &Path,
    dst_path: &Path,
    copy_buf: &mut [u8],
) -> Result<PathBuf> {
    let dst_file = OpenNofollowOptions::new()
        .write(true)
        .create_new(true)
        .open(dst_path)
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    let mut writer = BufWriter::with_capacity(STREAM_CHUNK_BYTES, dst_file);
    let mut offset = 0;
    loop {
        let n = match read_at(reader, copy_buf, offset) {
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            result => result,
        }
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", canon_src_file.display())))?;
        if n == 0 {
            break;
        }
        offset += n as u64;
        writer
            .write_all(&copy_buf[..n])
            .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    }
    writer
        .flush()
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    writer
        .get_ref()
        .sync_all()
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    Ok(dst_path.to_path_buf())
}

pub(super) fn stage_file_cow_or_copy(
    canon_src_file: &Path,
    stage_dir: &Path,
    stage_dir_fd: &File,
    rel_name: &str,
    writable: bool,
    force_copy: bool,
    copy_buf: &mut [u8],
) -> Result<PathBuf> {
    let src_file = crate::filemap::open_file_nonblocking(canon_src_file)
        .map_err(|e| Error::Io(format!("{}: {e}", canon_src_file.display())))?;
    let src_md = src_file
        .metadata()
        .map_err(|e| Error::Io(format!("{}: {e}", canon_src_file.display())))?;
    if !src_md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "{}: expected regular file",
            canon_src_file.display()
        )));
    }
    stage_fd_cow_or_copy(
        &src_file,
        canon_src_file,
        (stage_dir, stage_dir_fd),
        rel_name,
        writable,
        force_copy,
        copy_buf,
    )
}

pub(super) fn stage_fd_cow_or_copy(
    src_file: &File,
    src_path: &Path,
    (stage_dir, stage_dir_fd): (&Path, &File),
    rel_name: &str,
    writable: bool,
    force_copy: bool,
    copy_buf: &mut [u8],
) -> Result<PathBuf> {
    let dst_path = stage_dir.join(rel_name);
    if force_copy {
        return stream_copy_exclusive(src_file, src_path, &dst_path, copy_buf);
    }
    let c_fname = CString::new(rel_name.as_bytes()).map_err(|e| {
        Error::InvalidArgument(format!("invalid staged filename {rel_name:?}: {e}"))
    })?;
    match clone_file_exclusive(src_file, stage_dir_fd, &c_fname) {
        Ok(()) => {
            let md = std::fs::symlink_metadata(&dst_path)
                .map_err(|e| Error::Io(format!("{}: {e}", dst_path.display())))?;
            if !md.file_type().is_file() || md.file_type().is_symlink() {
                return Err(Error::Io(format!(
                    "{}: cloned path is not a regular file",
                    dst_path.display()
                )));
            }
            if writable {
                ensure_writable(&dst_path)
                    .map_err(|e| Error::Io(format!("{}: {e}", dst_path.display())))?;
            } else {
                sync_staged_file(&dst_path, false)?;
            }
            Ok(dst_path)
        }
        Err(e) => {
            eprintln!("{}", cow_copy_warning(src_path, &dst_path, &e)?);
            stream_copy_exclusive(src_file, src_path, &dst_path, copy_buf)
        }
    }
}

fn cow_copy_warning(src: &Path, staged: &Path, err: &std::io::Error) -> Result<String> {
    if is_clone_fallback_err(err) {
        Ok(format!(
            "warning: wsp: APFS CoW clone unavailable for {} ({err}); falling back to streaming copy",
            src.display()
        ))
    } else {
        Err(Error::Io(format!("{}: {err}", staged.display())))
    }
}

#[cfg(test)]
#[test]
fn cow_clone_fallback_errno_allowlist_and_terminal_errors() {
    let src = Path::new("model/shard.safetensors");
    let staged = Path::new("stage/shard.safetensors");
    for kind in [ErrorKind::Unsupported, ErrorKind::PermissionDenied] {
        let err = std::io::Error::new(kind, "unavailable");
        assert!(cow_copy_warning(src, staged, &err).is_ok());
    }
    #[cfg(unix)]
    {
        use kernels::metal::sys::{ERRNO_ENOSYS, ERRNO_ENOTSUP};
        for errno in [1, 13, 18, 22, ERRNO_ENOTSUP, ERRNO_ENOSYS] {
            let err = std::io::Error::from_raw_os_error(errno);
            assert_eq!(
                cow_copy_warning(src, staged, &err).ok(),
                Some(format!(
                    "warning: wsp: APFS CoW clone unavailable for model/shard.safetensors ({err}); falling back to streaming copy"
                ))
            );
        }
    }
    for errno in [5, 28] {
        // EIO, ENOSPC.
        let err = std::io::Error::from_raw_os_error(errno);
        assert!(matches!(
            cow_copy_warning(src, staged, &err),
            Err(Error::Io(message)) if message == format!("stage/shard.safetensors: {err}")
        ));
    }
}

pub(super) fn sync_publication(
    parent: &Path,
    publish_target: &Path,
    stage_id: (u64, u64),
    _stage_dir_fd: &File,
    staged_names: &BTreeSet<String>,
    sync: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<()> {
    sync_publication_with(parent, publish_target, stage_id, staged_names, sync, |_, _| {})
}

enum RollbackBoundary {
    Capture,
    Restore,
    BeforeRemoveCaptured,
}

fn sync_publication_with(
    parent: &Path,
    publish_target: &Path,
    stage_id: (u64, u64),
    staged_names: &BTreeSet<String>,
    sync: impl FnOnce(&Path) -> io::Result<()>,
    on_boundary: impl FnMut(RollbackBoundary, &Path),
) -> Result<()> {
    let original = match sync_parent_dir_with(parent, sync) {
        Ok(_) => return Ok(()),
        Err(Error::Io(original)) => original,
        Err(other) => return Err(other),
    };
    match rollback_publication(parent, publish_target, stage_id, staged_names, on_boundary) {
        Ok(()) => Err(Error::Io(original)),
        Err(detail) => Err(Error::Io(format!(
            "{original}; rollback refused or failed for {}: {detail}",
            publish_target.display()
        ))),
    }
}

fn rollback_publication(
    parent: &Path,
    publish_target: &Path,
    stage_id: (u64, u64),
    staged_names: &BTreeSet<String>,
    mut on_boundary: impl FnMut(RollbackBoundary, &Path),
) -> std::result::Result<(), String> {
    const IDENTITY_CHANGED: &str = "published directory identity changed";
    let leaf_name = publish_target.file_name().ok_or("invalid publication target name")?;
    let leaf_name = CString::new(leaf_name.as_encoded_bytes()).map_err(|err| err.to_string())?;
    let parent_fd = open_dir_nofollow(parent)
        .map_err(|err| format!("{}: {err}", parent.display()))?;
    match open_dir_at_nofollow(&parent_fd, &leaf_name) {
        Ok(dir) => {
            if !matches_directory(&dir, stage_id).map_err(|err| err.to_string())? {
                return Err(IDENTITY_CHANGED.into());
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) if err.kind() == ErrorKind::NotADirectory || is_nofollow_err(&err) => {
            return Err(IDENTITY_CHANGED.into());
        }
        Err(err) => return Err(err.to_string()),
    }

    let (rollback_name, rollback_fd, rollback_id) =
        create_rollback_dir(parent, &parent_fd).map_err(|err| err.to_string())?;
    let rollback_dir = parent.join(rollback_name.to_string_lossy().as_ref());
    let captured = rollback_dir.join("target");
    on_boundary(RollbackBoundary::Capture, &rollback_dir);
    // Keep both directory descriptors open through capture, restore, and cleanup.
    let result = match rename_exclusive_at(&parent_fd, &leaf_name, &rollback_fd, c"target") {
        Ok(()) => match open_dir_at_nofollow(&rollback_fd, c"target") {
            Ok(dir) if matches_directory(&dir, stage_id).unwrap_or(false) => {
                on_boundary(RollbackBoundary::BeforeRemoveCaptured, &rollback_dir);
                remove_captured(&rollback_fd, dir, &captured, staged_names)
            }
            _ => {
                on_boundary(RollbackBoundary::Restore, &rollback_dir);
                if rename_exclusive_at(&rollback_fd, c"target", &parent_fd, &leaf_name).is_err() {
                    return Err(format!("{IDENTITY_CHANGED} (preserved at {})", captured.display()));
                }
                Err(IDENTITY_CHANGED.into())
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.to_string()),
    };
    match cleanup_rollback_dir(&parent_fd, &rollback_name, rollback_id) {
        Ok(()) => result,
        Err(err) => {
            let cleanup = format!("cleanup of {} failed: {err}", rollback_dir.display());
            Err(match result {
                Ok(()) => cleanup,
                Err(detail) => format!("{detail}; {cleanup}"),
            })
        }
    }
}

fn matches_directory(dir: &File, id: (u64, u64)) -> io::Result<bool> {
    let md = dir.metadata()?;
    let fid = file_id(dir)?;
    Ok(md.is_dir() && (fid.dev, fid.ino) == id)
}

fn remove_captured(
    rollback_fd: &File,
    captured_fd: File,
    captured: &Path,
    staged_names: &BTreeSet<String>,
) -> std::result::Result<(), String> {
    let mut first_error = None;
    for name in staged_names {
        let result = CString::new(name.as_bytes())
            .map_err(io::Error::from)
            .and_then(|entry| unlink_at(&captured_fd, &entry));
        if let Err(err) = result
            && err.kind() != ErrorKind::NotFound
        {
            first_error.get_or_insert_with(|| format!("{}: {err}", captured.join(name).display()));
        }
    }
    drop(captured_fd);
    if let Err(err) = remove_empty_dir_at(rollback_fd, c"target") {
        first_error.get_or_insert_with(|| format!("{}: {err}", captured.display()));
    }
    first_error.map_or(Ok(()), Err)
}

fn cleanup_rollback_dir(parent_fd: &File, name: &CStr, id: (u64, u64)) -> io::Result<()> {
    match open_dir_at_nofollow(parent_fd, name) {
        Ok(dir) if matches_directory(&dir, id).unwrap_or(false) => {
            // The checked name can move again. This operation only removes an empty directory.
            remove_empty_dir_at(parent_fd, name)
        }
        _ => Err(io::Error::other("rollback directory identity changed")),
    }
}

fn create_rollback_dir(parent: &Path, parent_fd: &File) -> io::Result<(CString, File, (u64, u64))> {
    static ROLLBACK_SEQ: AtomicU64 = AtomicU64::new(0);
    let rand = random_hex_16();
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = ROLLBACK_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!(".rxwsp-eb-rollback-{rand}-{pid}-{seq}.tmp");
        let component = CString::new(name.as_bytes())?;
        let path = parent.join(name);
        let context = |err: io::Error| io::Error::new(err.kind(), format!("{}: {err}", path.display()));
        match create_dir_at_private(parent_fd, &component) {
            Ok(()) => {
                let dir = open_dir_at_nofollow(parent_fd, &component).map_err(context)?;
                let md = dir.metadata().map_err(context)?;
                let fid = file_id(&dir).map_err(context)?;
                #[cfg(unix)]
                let private_ok = kernels::metal::sys::fs::permissions_mode(&md) & 0o077 == 0;
                #[cfg(not(unix))]
                let private_ok = true;
                if md.is_dir() && private_ok {
                    return Ok((component, dir, (fid.dev, fid.ino)));
                }
                return Err(io::Error::other(format!("{}: rollback directory is not private", path.display())));
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => return Err(context(err)),
        }
    }
    Err(io::Error::new(
        ErrorKind::AlreadyExists,
        format!("{}: no free temporary rollback directory name", parent.display()),
    ))
}

#[cfg(test)]
mod rollback_tests {
    use super::*;
    use crate::tmp_path::TmpPath;
    use std::fs;

    #[test]
    fn sync_publication_restores_foreign_directory_captured_after_identity_check() -> io::Result<()> {
        check_concurrent_replacement(false)
    }

    #[test]
    fn sync_publication_preserves_captured_directory_if_restore_destination_reoccupied() -> io::Result<()> {
        check_concurrent_replacement(true)
    }

    #[test]
    fn sync_publication_cleans_captured_stage_through_fds_after_rollback_directory_swap() -> io::Result<()> {
        let parent = TmpPath::dir("wsp-rollback", "rollback-directory-race");
        let target = parent.join("output");
        let moved = parent.join("original-rollback");
        let staged_names = BTreeSet::from([
            "model.safetensors".into(), "tokenizer.json".into(), "report.json".into(),
        ]);
        fs::create_dir(&target)?;
        for name in &staged_names {
            fs::write(target.join(name), b"staged")?;
        }
        let stage_fd = open_dir_nofollow(&target)?;
        let fid = file_id(&stage_fd)?;
        let sync_err = io::Error::from_raw_os_error(5);
        let original = format!("{}: {sync_err}", parent.display());
        let mut replacement = None;
        let result = sync_publication_with(
            &parent, &target, (fid.dev, fid.ino), &staged_names, |_| Err(sync_err),
            |boundary, rollback_dir| {
                if matches!(boundary, RollbackBoundary::BeforeRemoveCaptured) {
                    replacement = Some(rollback_dir.to_path_buf());
                    assert!(fs::rename(rollback_dir, &moved).is_ok());
                    assert!(fs::create_dir_all(rollback_dir.join("target")).is_ok());
                    assert!(fs::write(rollback_dir.join("target/foreign_payload"), b"foreign").is_ok());
                    // A staged name in the replacement must survive too.
                    assert!(fs::write(rollback_dir.join("target/report.json"), b"foreign report").is_ok());
                }
            },
        );
        let replacement = replacement.ok_or_else(|| io::Error::other("capture hook did not run"))?;
        assert_eq!(fs::read(replacement.join("target/foreign_payload"))?, b"foreign");
        assert_eq!(fs::read(replacement.join("target/report.json"))?, b"foreign report");
        assert!(fs::read_dir(&moved)?.next().is_none());
        assert!(!target.exists());
        drop(stage_fd);
        let expected = format!(
            "{original}; rollback refused or failed for {}: cleanup of {} failed: rollback directory identity changed",
            target.display(), replacement.display()
        );
        assert!(matches!(result, Err(Error::Io(message)) if message == expected));
        Ok(())
    }

    #[test]
    fn sync_publication_leaves_unlisted_entries_in_captured_stage() -> io::Result<()> {
        let parent = TmpPath::dir("wsp-rollback", "unlisted-entry");
        let target = parent.join("output");
        fs::create_dir(&target)?;
        fs::write(target.join("known"), b"staged")?;
        fs::write(target.join("unlisted"), b"keep")?;
        let stage_fd = open_dir_nofollow(&target)?;
        let fid = file_id(&stage_fd)?;
        let names = BTreeSet::from(["known".into(), "missing".into()]);
        let sync_err = io::Error::from_raw_os_error(5);
        let original = format!("{}: {sync_err}", parent.display());
        let mut rollback = None;
        let result = sync_publication_with(
            &parent, &target, (fid.dev, fid.ino), &names, |_| Err(sync_err),
            |boundary, rollback_dir| {
                if matches!(boundary, RollbackBoundary::BeforeRemoveCaptured) {
                    rollback = Some(rollback_dir.to_path_buf());
                }
            },
        );
        let rollback = rollback.ok_or_else(|| io::Error::other("capture hook did not run"))?;
        let captured = rollback.join("target");
        assert_eq!(fs::read(captured.join("unlisted"))?, b"keep");
        assert!(!captured.join("known").exists());
        assert!(!target.exists());
        drop(stage_fd);
        let prefix = format!(
            "{original}; rollback refused or failed for {}: {}:",
            target.display(), captured.display()
        );
        assert!(matches!(result, Err(Error::Io(message)) if message.starts_with(&prefix)));
        Ok(())
    }

    fn check_concurrent_replacement(reoccupy: bool) -> io::Result<()> {
        let parent = TmpPath::dir("wsp-rollback", "capture-race");
        let target = parent.join("output");
        let moved = parent.join("original-stage");
        fs::create_dir(&target)?;
        fs::write(target.join("staged"), b"staged")?;
        let stage_fd = open_dir_nofollow(&target)?;
        let fid = file_id(&stage_fd)?;
        let stage_id = (fid.dev, fid.ino);
        let sync_err = io::Error::from_raw_os_error(5);
        let original = format!("{}: {sync_err}", parent.display());

        let result = sync_publication_with(
            &parent,
            &target,
            stage_id,
            &BTreeSet::from(["staged".into()]),
            |_| Err(sync_err),
            |boundary, _| match boundary {
                RollbackBoundary::Capture => {
                    assert!(fs::rename(&target, &moved).is_ok());
                    assert!(fs::create_dir(&target).is_ok());
                    assert!(fs::write(target.join("payload"), b"captured foreign").is_ok());
                }
                RollbackBoundary::Restore if reoccupy => {
                    assert!(!target.exists());
                    assert!(fs::create_dir(&target).is_ok());
                    assert!(fs::write(target.join("payload"), b"new foreign").is_ok());
                }
                _ => {}
            },
        );
        drop(stage_fd);

        assert_eq!(fs::read(moved.join("staged"))?, b"staged");
        let mut rollback_dirs = Vec::new();
        for entry in fs::read_dir(&*parent)? {
            let entry = entry?;
            if entry.file_name().as_encoded_bytes().starts_with(b".rxwsp-eb-rollback-") {
                rollback_dirs.push(entry.path());
            }
        }
        let prefix = format!(
            "{original}; rollback refused or failed for {}: published directory identity changed",
            target.display()
        );
        if reoccupy {
            assert_eq!(rollback_dirs.len(), 1);
            #[cfg(unix)]
            assert_eq!(
                kernels::metal::sys::fs::permissions_mode(&fs::symlink_metadata(&rollback_dirs[0])?) & 0o777,
                0o700
            );
            let captured = rollback_dirs[0].join("target");
            assert_eq!(fs::read(captured.join("payload"))?, b"captured foreign");
            assert_eq!(fs::read(target.join("payload"))?, b"new foreign");
            let expected = format!("{prefix} (preserved at {})", captured.display());
            assert!(matches!(result, Err(Error::Io(message)) if message == expected));
        } else {
            assert!(rollback_dirs.is_empty());
            assert_eq!(fs::read(target.join("payload"))?, b"captured foreign");
            assert!(matches!(result, Err(Error::Io(message)) if message == prefix));
        }
        Ok(())
    }
}
