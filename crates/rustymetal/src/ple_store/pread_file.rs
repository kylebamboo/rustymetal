//! Dedicated `PreadFile` compatibility backing and cross-OS policy-aware PLE scatter opener
//! (consuming `kernels::metal::sys::scatter` without duplicating OS control calls).

#![deny(unsafe_code)]

use super::RandomAccessBlob;
use crate::{Error, Result};
use kernels::metal::sys::scatter::ScatterReadBackend;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(target_os = "macos")]
use kernels::metal::sys::scatter::{
    DarwinCacheCause, DarwinCacheOp, DarwinCachePolicy, DarwinScatterOpenError,
    open_darwin_scatter_backend,
};

/// Enable `F_NOCACHE` independently when `(engram_table_bytes as u128) * 2 > (system_free_ram_bytes as u128)`.
pub const fn should_enable_ple_f_nocache(engram_table_bytes: u64, system_free_ram_bytes: u64) -> bool {
    (engram_table_bytes as u128) * 2 > (system_free_ram_bytes as u128)
}

/// Shared warning formatter matching `docs/FP_CONTRACT_SSD_OFFLOAD.md` §5.
pub(crate) fn format_nocache_warning(path: &Path, reason: &str) -> String {
    format!(
        "warning: offload: F_NOCACHE unavailable for {} ({reason}); continuing with OS page cache",
        path.display()
    )
}

pub fn try_enable_nocache(file: &File, path: &Path) -> (bool, Option<String>) {
    match kernels::metal::sys::set_file_nocache(file, true) {
        Ok(()) => (true, None),
        Err(e) => {
            let reason = match e {
                Error::Io(m) => m,
                other => other.to_string(),
            };
            (false, Some(format_nocache_warning(path, &reason)))
        }
    }
}

/// Select the Darwin cache policy for `StreamedPleStore::open_with_nocache`.
#[cfg(target_os = "macos")]
pub(crate) const fn select_darwin_cache_policy(
    total_table_bytes: u64,
    system_free_ram_bytes: u64,
    require: bool,
) -> DarwinCachePolicy {
    if require {
        DarwinCachePolicy::Required
    } else if should_enable_ple_f_nocache(total_table_bytes, system_free_ram_bytes) {
        DarwinCachePolicy::Preferred
    } else {
        DarwinCachePolicy::Disabled
    }
}

/// Map a Darwin scatter open outcome to `(backend, optional_warning)` or `Error::Io` per the
/// 3-mode policy contract (`Disabled | Preferred | Required`), preserving failing shard path,
/// operation (`F_NOCACHE` vs `F_RDAHEAD`), and original OS error text.
#[cfg(target_os = "macos")]
pub(crate) fn map_darwin_scatter_open_result(
    res: std::result::Result<
        (Box<dyn ScatterReadBackend>, Option<DarwinCacheCause>),
        DarwinScatterOpenError,
    >,
) -> Result<(Box<dyn ScatterReadBackend>, Option<String>)> {
    match res {
        Ok((backend, None)) => Ok((backend, None)),
        Ok((backend, Some(cause))) => {
            let reason = match cause.op {
                DarwinCacheOp::NoCache => cause.error.to_string(),
                DarwinCacheOp::ReadAhead => format!("F_RDAHEAD: {}", cause.error),
            };
            Ok((backend, Some(format_nocache_warning(&cause.path, &reason))))
        }
        Err(DarwinScatterOpenError::CacheControlRefused(cause)) => match cause.op {
            DarwinCacheOp::NoCache => Err(Error::Io(cause.error.to_string())),
            DarwinCacheOp::ReadAhead => Err(Error::Io(format!(
                "F_RDAHEAD refused for {}: {}",
                cause.path.display(),
                cause.error
            ))),
        },
        Err(DarwinScatterOpenError::Io(err)) => Err(Error::Io(err.to_string())),
    }
}

/// Resolve a symlink leaf path once so HuggingFace/external shard symlinks (`alias.gguf -> blob`)
/// open cleanly through `O_NOFOLLOW` scatter backends while preserving regular-file verification.
fn resolve_shard_symlink(path: &Path) -> Result<PathBuf> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => std::fs::canonicalize(path)
            .map_err(|e| Error::Io(format!("offload: external shard {}: {e}", path.display()))),
        _ => Ok(path.to_path_buf()),
    }
}

/// Open the cross-OS [`ScatterReadBackend`] for `shard_paths`, applying the Darwin 3-mode cache
/// policy on macOS and emitting any optional fallback warning once to `stderr`.
pub(crate) fn open_ple_scatter_backend(
    shard_paths: &[PathBuf],
    total_table_bytes: u64,
    system_free_ram_bytes: u64,
    require: bool,
) -> Result<Box<dyn ScatterReadBackend>> {
    let resolved: Vec<PathBuf> = shard_paths
        .iter()
        .map(|p| resolve_shard_symlink(p))
        .collect::<Result<Vec<_>>>()?;
    #[cfg(target_os = "macos")]
    {
        let policy = select_darwin_cache_policy(total_table_bytes, system_free_ram_bytes, require);
        let (backend, warn) =
            map_darwin_scatter_open_result(open_darwin_scatter_backend(&resolved, policy))?;
        if let Some(w) = warn {
            eprintln!("{w}");
        }
        Ok(backend)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (total_table_bytes, system_free_ram_bytes, require);
        kernels::metal::sys::scatter::open_scatter_backend(&resolved)
            .map_err(|e| Error::Io(e.to_string()))
    }
}

/// Dedicated streaming file handle (opened separately from `mmap`; skips `"rustymetal-ple-warm"`).
pub struct PreadFile {
    file: Arc<File>,
    path: PathBuf,
    f_nocache: bool,
}

impl PreadFile {
    pub fn open(path: &Path, engram_table_bytes: u64, system_free_ram_bytes: u64) -> Result<Self> {
        Self::open_with_nocache(
            path,
            should_enable_ple_f_nocache(engram_table_bytes, system_free_ram_bytes),
            false,
        )
    }

    /// Wrap an already-opened regular file (e.g. opened with `O_NOFOLLOW | O_CLOEXEC`) as a `PreadFile`.
    pub fn from_open_file(
        file: File,
        path: PathBuf,
        engram_table_bytes: u64,
        system_free_ram_bytes: u64,
    ) -> Result<Self> {
        Self::from_file_with_nocache(
            file,
            path,
            should_enable_ple_f_nocache(engram_table_bytes, system_free_ram_bytes),
            false,
        )
    }

    pub(super) fn open_with_nocache(path: &Path, prefer: bool, require: bool) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("offload: external shard {}: {e}", path.display())))?;
        Self::from_file_with_nocache(file, path.to_path_buf(), prefer, require)
    }

    fn from_file_with_nocache(
        file: File,
        path: PathBuf,
        prefer: bool,
        require: bool,
    ) -> Result<Self> {
        let f_nocache = if require {
            kernels::metal::sys::set_file_nocache(&file, true)?;
            true
        } else if prefer {
            let (ok, warn) = try_enable_nocache(&file, &path);
            if let Some(w) = warn {
                eprintln!("{w}");
            }
            ok
        } else {
            false
        };
        Ok(Self { file: Arc::new(file), path, f_nocache })
    }

    pub const fn f_nocache(&self) -> bool {
        self.f_nocache
    }
}

impl RandomAccessBlob for PreadFile {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        kernels::metal::sys::fs::read_exact_at(&self.file, dst, offset).map_err(|e| {
            Error::Io(if e.kind() == std::io::ErrorKind::UnexpectedEof {
                format!(
                    "offload: external shard {}: truncated read at offset {offset} (expected {} bytes)",
                    self.path.display(),
                    dst.len()
                )
            } else {
                format!("offload: external shard {}: {e}", self.path.display())
            })
        })
    }

    fn byte_len(&self) -> Option<u64> {
        self.file.metadata().ok().map(|m| m.len())
    }
}
