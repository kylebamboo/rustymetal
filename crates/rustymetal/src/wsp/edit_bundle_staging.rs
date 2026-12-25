//! Source-descriptor staging and rollback for checkpoint publication.

use super::io::{STREAM_CHUNK_BYTES, random_hex_16, sync_staged_file};
use crate::wsp::atomic_io::sync_parent_dir_with;
use crate::{Error, Result};
use kernels::metal::sys::{
    ERRNO_ENOSYS, ERRNO_ENOTSUP, O_NOFOLLOW, clone_file_exclusive, rename_exclusive,
};
use std::ffi::CString;
use std::fs::{self, DirBuilder, File, Metadata, OpenOptions, Permissions};
use std::io::{self, BufWriter, ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn stream_copy_exclusive(
    reader: &File,
    canon_src_file: &Path,
    dst_path: &Path,
    copy_buf: &mut [u8],
) -> Result<PathBuf> {
    let dst_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(O_NOFOLLOW)
        .open(dst_path)
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    let mut writer = BufWriter::with_capacity(STREAM_CHUNK_BYTES, dst_file);
    let mut offset = 0;
    loop {
        let n = match reader.read_at(copy_buf, offset) {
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
                let mode = md.permissions().mode();
                if mode & 0o200 == 0 {
                    std::fs::set_permissions(&dst_path, Permissions::from_mode(mode | 0o200))
                        .map_err(|e| Error::Io(format!("{}: {e}", dst_path.display())))?;
                }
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
    if matches!(
        err.raw_os_error(),
        Some(1 | 13 | 18 | 22) | Some(ERRNO_ENOTSUP) | Some(ERRNO_ENOSYS)
    ) {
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
    for errno in [1, 13, 18, 22, ERRNO_ENOTSUP, ERRNO_ENOSYS] {
        let err = std::io::Error::from_raw_os_error(errno);
        assert_eq!(
            cow_copy_warning(src, staged, &err).ok(),
            Some(format!(
                "warning: wsp: APFS CoW clone unavailable for model/shard.safetensors ({err}); falling back to streaming copy"
            ))
        );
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
    sync: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<()> {
    sync_publication_with(parent, publish_target, stage_id, sync, |_| {})
}

enum RollbackBoundary {
    BeforeCapture,
    BeforeRestore,
}

fn sync_publication_with(
    parent: &Path,
    publish_target: &Path,
    stage_id: (u64, u64),
    sync: impl FnOnce(&Path) -> io::Result<()>,
    on_boundary: impl FnMut(RollbackBoundary),
) -> Result<()> {
    let original = match sync_parent_dir_with(parent, sync) {
        Ok(_) => return Ok(()),
        Err(Error::Io(original)) => original,
        Err(other) => return Err(other),
    };
    match rollback_publication(parent, publish_target, stage_id, on_boundary) {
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
    mut on_boundary: impl FnMut(RollbackBoundary),
) -> std::result::Result<(), String> {
    const IDENTITY_CHANGED: &str = "published directory identity changed";
    match fs::symlink_metadata(publish_target) {
        Ok(md) if matches_stage_directory(&md, stage_id) => {}
        Ok(_) => return Err(IDENTITY_CHANGED.into()),
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err.to_string()),
    }

    let rollback_dir = create_rollback_dir(parent).map_err(|err| err.to_string())?;
    let captured = rollback_dir.join("target");
    on_boundary(RollbackBoundary::BeforeCapture);
    let result = match rename_exclusive(publish_target, &captured) {
        // Both rename destinations are exclusive. Only delete after verifying the
        // captured entry under the private rollback directory.
        Ok(()) if fs::symlink_metadata(&captured).is_ok_and(|md| matches_stage_directory(&md, stage_id)) => {
            fs::remove_dir_all(&captured).map_err(|err| format!("{}: {err}", captured.display()))
        }
        Ok(()) => {
            on_boundary(RollbackBoundary::BeforeRestore);
            if rename_exclusive(&captured, publish_target).is_err() {
                return Err(format!("{IDENTITY_CHANGED} (preserved at {})", captured.display()));
            }
            Err(IDENTITY_CHANGED.into())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.to_string()),
    };
    match fs::remove_dir(&rollback_dir) {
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

fn matches_stage_directory(md: &Metadata, stage_id: (u64, u64)) -> bool {
    md.is_dir() && !md.file_type().is_symlink() && (md.dev(), md.ino()) == stage_id
}

fn create_rollback_dir(parent: &Path) -> io::Result<PathBuf> {
    static ROLLBACK_SEQ: AtomicU64 = AtomicU64::new(0);
    let rand = random_hex_16();
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = ROLLBACK_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".rxwsp-eb-rollback-{rand}-{pid}-{seq}.tmp"));
        match DirBuilder::new().mode(0o700).create(&path) {
            Ok(()) => {
                let md = fs::symlink_metadata(&path)?;
                if md.is_dir() && !md.file_type().is_symlink() && md.mode() & 0o077 == 0 {
                    return Ok(path);
                }
                return Err(io::Error::other(format!("{}: rollback directory is not private", path.display())));
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => return Err(io::Error::new(err.kind(), format!("{}: {err}", path.display()))),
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

    #[test]
    fn sync_publication_restores_foreign_directory_captured_after_identity_check() -> io::Result<()> {
        check_concurrent_replacement(false)
    }

    #[test]
    fn sync_publication_preserves_captured_directory_if_restore_destination_reoccupied() -> io::Result<()> {
        check_concurrent_replacement(true)
    }

    fn check_concurrent_replacement(reoccupy: bool) -> io::Result<()> {
        let parent = TmpPath::dir("wsp-rollback", "capture-race");
        let target = parent.join("output");
        let moved = parent.join("original-stage");
        fs::create_dir(&target)?;
        fs::write(target.join("staged"), b"staged")?;
        let stage_fd = File::open(&target)?;
        let md = stage_fd.metadata()?;
        let stage_id = (md.dev(), md.ino());
        let sync_err = io::Error::from_raw_os_error(5);
        let original = format!("{}: {sync_err}", parent.display());

        let result = sync_publication_with(
            &parent,
            &target,
            stage_id,
            |_| Err(sync_err),
            |boundary| match boundary {
                RollbackBoundary::BeforeCapture => {
                    assert!(fs::rename(&target, &moved).is_ok());
                    assert!(fs::create_dir(&target).is_ok());
                    assert!(fs::write(target.join("payload"), b"captured foreign").is_ok());
                }
                RollbackBoundary::BeforeRestore if reoccupy => {
                    assert!(!target.exists());
                    assert!(fs::create_dir(&target).is_ok());
                    assert!(fs::write(target.join("payload"), b"new foreign").is_ok());
                }
                RollbackBoundary::BeforeRestore => {}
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
            assert_eq!(fs::symlink_metadata(&rollback_dirs[0])?.mode() & 0o777, 0o700);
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
