//! Zero-GPU, zero-`mmap` streaming safetensors reader ([`DiskSafeTensors`]).
//!
//! Opens safetensors files via `kernels::metal::sys::fs::open_read_nonblock`, parses only the JSON
//! header into memory, and serves arbitrary `[begin..end)` payload slices via positioned
//! `read_exact_at` I/O. Safe on unpadded MLX shards (`data_start % 8 != 0`) without full-shard
//! host copies or Metal device initialisation.

use super::{TensorInfo, parse_header_from_fd};
use crate::{Error, Result};
use kernels::metal::sys::fs::{self, FileId};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// An opened safetensors file backed by positioned file I/O (zero `mmap`, zero GPU context).
pub struct DiskSafeTensors {
    path: PathBuf,
    file: File,
    file_id: FileId,
    data_start: usize,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    metadata: Vec<(String, String)>,
}

impl DiskSafeTensors {
    /// Open `path` and validate its header without creating any memory mapping or GPU context.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let mut file = fs::open_read_nonblock(p)
            .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
        let (data_start, tensors, metadata) = parse_header_from_fd(&mut file, p)?;
        let file_id = fs::file_id(&file)
            .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
        let by_name = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Ok(Self {
            path: p.to_path_buf(),
            file,
            file_id,
            data_start,
            tensors,
            by_name,
            metadata,
        })
    }

    /// Backing file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Stable `(dev, ino)` identity of the opened descriptor.
    pub fn file_id(&self) -> FileId {
        self.file_id
    }

    /// Byte offset where the tensor data section begins.
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    /// Header entries in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Tensor names in file order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    /// Header metadata for tensor `name`.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// `__metadata__` entries in file order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// Read `dst.len()` bytes of tensor `name` starting at tensor-relative byte offset `rel_begin`.
    pub fn read_range_into(&self, name: &str, rel_begin: usize, dst: &mut [u8]) -> Result<()> {
        let t = self
            .info(name)
            .ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        let span = t.end.checked_sub(t.begin).ok_or_else(|| {
            Error::Format(format!(
                "{}: invalid data_offsets for {:?}",
                self.path.display(),
                t.name
            ))
        })?;
        let rel_end = rel_begin.checked_add(dst.len()).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{}: tensor {:?} range [{rel_begin}, +{}) overflows usize",
                self.path.display(),
                t.name,
                dst.len()
            ))
        })?;
        if rel_end > span {
            return Err(Error::InvalidArgument(format!(
                "{}: tensor {:?} range [{rel_begin}, {rel_end}) exceeds tensor length {span}",
                self.path.display(),
                t.name
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let file_off = self
            .data_start
            .checked_add(t.begin)
            .and_then(|o| o.checked_add(rel_begin))
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: file offset overflow for {:?}",
                    self.path.display(),
                    t.name
                ))
            })?;
        fs::read_exact_at(&self.file, dst, file_off).map_err(|e| {
            Error::Io(format!(
                "{}: reading {:?} at {file_off}: {e}",
                self.path.display(),
                t.name
            ))
        })
    }

    /// Allocate and read `len` bytes of tensor `name` starting at tensor-relative offset `rel_begin`.
    pub fn read_range(&self, name: &str, rel_begin: usize, len: usize) -> Result<Vec<u8>> {
        let t = self
            .info(name)
            .ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        let span = t.end.checked_sub(t.begin).ok_or_else(|| {
            Error::Format(format!(
                "{}: invalid data_offsets for {:?}",
                self.path.display(),
                t.name
            ))
        })?;
        let rel_end = rel_begin.checked_add(len).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{}: tensor {:?} range [{rel_begin}, +{len}) overflows usize",
                self.path.display(),
                t.name
            ))
        })?;
        if rel_end > span {
            return Err(Error::InvalidArgument(format!(
                "{}: tensor {:?} range [{rel_begin}, {rel_end}) exceeds tensor length {span}",
                self.path.display(),
                t.name
            )));
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            self.read_range_into(name, rel_begin, &mut buf)?;
        }
        Ok(buf)
    }

    /// Read all raw payload bytes of tensor `name`.
    pub fn raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let t = self
            .info(name)
            .ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        let span = t.end.checked_sub(t.begin).ok_or_else(|| {
            Error::Format(format!(
                "{}: invalid data_offsets for {:?}",
                self.path.display(),
                t.name
            ))
        })?;
        self.read_range(name, 0, span)
    }

    /// Stream tensor `name` in ascending slabs of at most `max_slab_bytes` bytes using one buffer.
    pub fn visit_slabs(
        &self,
        name: &str,
        max_slab_bytes: usize,
        visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        if max_slab_bytes == 0 {
            return Err(Error::InvalidArgument(
                "DiskSafeTensors::visit_slabs: max_slab_bytes must be > 0".into(),
            ));
        }
        let t = self
            .info(name)
            .ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        let span = t.end.checked_sub(t.begin).ok_or_else(|| {
            Error::Format(format!(
                "{}: invalid data_offsets for {:?}",
                self.path.display(),
                t.name
            ))
        })?;
        let mut buf = vec![0u8; max_slab_bytes.min(span)];
        let mut off = 0usize;
        while off < span {
            let take = (span - off).min(buf.len());
            self.read_range_into(name, off, &mut buf[..take])?;
            visit(&buf[..take])?;
            off += take;
        }
        Ok(())
    }
}
