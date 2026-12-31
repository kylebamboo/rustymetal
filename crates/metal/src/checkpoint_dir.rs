//! Pinned checkpoint directory confinement (`kernels::metal::sys::fs::CheckpointDir`).
//!
//! Opens a checkpoint directory once without following symlinks/reparse points and performs all
//! child opens (`open_regular`, `open_child_dir`) and bounded directory enumeration relative to
//! that pinned kernel handle so path replacement or symlink/junction swaps cannot escape the root.

use std::fs::File;
use std::io::{self, ErrorKind};
use std::path::Path;

#[cfg(unix)]
#[path = "checkpoint_dir_unix.rs"]
mod imp;

#[cfg(windows)]
#[path = "checkpoint_dir_windows.rs"]
mod imp;

/// Classified entry kind from bounded non-following directory enumeration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DirEntryKind {
    RegularFile,
    Directory,
    Symlink,
    Other,
}

/// One entry returned by [`CheckpointDir::read_entries`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntryInfo {
    pub name: String,
    pub kind: DirEntryKind,
}

/// Validate a single relative path component for checkpoint-confined lookup.
///
/// Rejects empty strings, `.`, `..`, `/`, `\`, `:` (drive/ADS), and interior NUL bytes.
pub fn validate_single_component(name: &str) -> io::Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
    {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("invalid checkpoint path component {name:?}"),
        ));
    }
    Ok(())
}

/// Owned handle to a pinned, non-symlink/non-reparse checkpoint directory.
#[derive(Debug)]
pub struct CheckpointDir {
    dir: File,
}

impl CheckpointDir {
    /// Pin `path` as an existing non-symlink/non-reparse directory.
    pub fn open(path: &Path) -> io::Result<Self> {
        let dir = crate::fs_ops::open_dir_nofollow(path)?;
        Ok(Self { dir })
    }

    /// Open a direct child regular file relative to this pinned directory without following links
    /// or blocking on FIFOs. Refuses symlinks, reparse points, directories, FIFOs, and special files.
    pub fn open_regular(&self, name: &str) -> io::Result<File> {
        validate_single_component(name)?;
        imp::open_regular_at(&self.dir, name)
    }

    /// Open a direct child directory relative to this pinned directory without following links.
    pub fn open_child_dir(&self, name: &str) -> io::Result<Self> {
        validate_single_component(name)?;
        let dir = imp::open_child_dir_at(&self.dir, name)?;
        Ok(Self { dir })
    }

    /// Enumerate direct entries of this pinned directory up to `max_entries` (excluding `.`/`..`),
    /// classifying entry kinds without following symlinks and returning entries sorted by `name`.
    /// Fails closed with `InvalidData` if the directory contains more than `max_entries` entries.
    pub fn read_entries(&self, max_entries: usize) -> io::Result<Vec<DirEntryInfo>> {
        imp::read_entries_at(&self.dir, max_entries)
    }
}
