//! Source-descriptor staging and rollback for checkpoint publication.

use super::io::{STREAM_CHUNK_BYTES, sync_staged_file};
use crate::wsp::atomic_io::sync_parent_dir_with;
use crate::{Error, Result};
use kernels::metal::sys::{ERRNO_ENOSYS, ERRNO_ENOTSUP, O_NOFOLLOW, clone_file_exclusive};
use std::ffi::CString;
use std::fs::{File, OpenOptions, Permissions};
use std::io::{BufWriter, ErrorKind, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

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
    sync: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<()> {
    let original = match sync_parent_dir_with(parent, sync) {
        Ok(_) => return Ok(()),
        Err(Error::Io(original)) => original,
        Err(other) => return Err(other),
    };
    let rollback = match std::fs::symlink_metadata(publish_target) {
        Ok(md) if md.is_dir() && (md.dev(), md.ino()) == stage_id => {
            std::fs::remove_dir_all(publish_target)
                .err()
                .map(|err| err.to_string())
        }
        Ok(_) => Some("published directory identity changed".into()),
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => Some(err.to_string()),
    };
    if let Some(detail) = rollback {
        return Err(Error::Io(format!(
            "{original}; rollback refused or failed for {}: {detail}",
            publish_target.display()
        )));
    }
    Err(Error::Io(original))
}
