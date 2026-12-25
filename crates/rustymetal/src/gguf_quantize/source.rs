//! What the quantiser reads: [`QuantSource`], implemented by an opened GGUF file ([`Gguf`]) and by
//! a Hugging Face safetensors directory converted on the fly ([`HfSource`]).
//!
//! An [`HfSource`] presents exactly what [`crate::hf_to_gguf::convert_hf_dir`] would write (the
//! same metadata, tensor directory and tensor bytes), including bounded expert slabs. Quantising
//! it gives the same bytes as converting to GGUF first, without the intermediate file.

use crate::gguf::{DEFAULT_ALIGNMENT, Gguf, Header, TensorInfo, Value, parse_header_from_open_file};
use crate::gguf_write::TensorSpec;
use crate::hf_to_gguf::nemochonk::{NemoChonkSource, is_nemochonk_dir};
use crate::hf_to_gguf::{Conversion, ConvertOptions, input_files};
use crate::{Error, Result};
use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};

/// A model to quantise: metadata, a tensor directory, and each tensor's bytes on demand.
pub trait QuantSource {
    /// Key/value metadata in file order.
    fn metadata(&self) -> &[(String, Value)];

    /// Metadata value of `key`.
    fn get(&self, key: &str) -> Option<&Value> {
        self.metadata().iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The tensors in file order (the quantiser writes them in [`super::reference_order`]).
    fn tensors(&self) -> &[TensorInfo];

    /// The bytes of `tensors()[i]` in its type, as a GGUF file stores them. The quantiser reads
    /// each tensor once; a file-backed source may drop its resident pages afterwards.
    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>>;

    /// Visit a tensor's bytes in ascending row order. Streaming 3-D expert sources emit at
    /// most `slab_rows` complete rows at a time. The default preserves whole-tensor sources.
    fn visit_tensor_slabs(
        &self, i: usize, _slab_rows: usize, visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        visit(&self.tensor_bytes(i)?)
    }

    /// The files the source reads from: the output must not be one of them.
    fn input_files(&self) -> Vec<PathBuf>;
}

impl QuantSource for Gguf {
    fn metadata(&self) -> &[(String, Value)] {
        &self.header().metadata
    }

    fn get(&self, key: &str) -> Option<&Value> {
        Gguf::get(self, key)
    }

    fn tensors(&self) -> &[TensorInfo] {
        Gguf::tensors(self)
    }

    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        let t = Gguf::tensors(self).get(i).ok_or_else(|| crate::Error::InvalidArgument(format!("no tensor {i}")))?;
        let raw = self.raw_bytes(&t.name)?;
        // read once: drop the resident file pages so the resident set does not grow with the model
        self.release_tensor_bytes(&t.name, t.offset, t.offset + t.nbytes)?;
        Ok(raw)
    }

    fn visit_tensor_slabs(
        &self, i: usize, slab_rows: usize, visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let t = self.tensors().get(i).ok_or_else(|| crate::Error::InvalidArgument(format!("no tensor {i}")))?;
        let slab = slab_rows.saturating_mul(t.row_bytes().max(1));
        if slab == 0 {
            return Err(crate::Error::InvalidArgument("quantize: empty tensor slab".into()));
        }
        let end = t.offset + t.nbytes;
        let mut start = t.offset;
        while start < end {
            let next = start.saturating_add(slab).min(end);
            let result = visit(self.tensor_slice(&t.name, start, next)?);
            self.release_tensor_bytes(&t.name, start, next)?;
            result?;
            start = next;
        }
        Ok(())
    }

    fn input_files(&self) -> Vec<PathBuf> {
        self.shard_paths().map(Path::to_path_buf).collect()
    }
}

/// Disk quantization needs only the directory and positioned reads, with no Metal buffers.
pub(super) struct DiskGguf {
    header: Header,
    files: Vec<(PathBuf, File)>,
    locations: Vec<(usize, usize)>,
}

impl DiskGguf {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let open = |path: &Path| {
            crate::filemap::open_file_nonblocking(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))
        };
        let mut file = open(path)?;
        let (header, _) = parse_header_from_open_file(&mut file, path)?;
        if header.tensors.is_empty() || header.metadata.iter().any(|(k, _)| k.starts_with("split.")) {
            // Reuse the split-set validator. Only its headers are touched and no Metal views are created.
            let split = Gguf::open_external_header(path)?;
            let paths: Vec<_> = split.shard_paths().map(Path::to_path_buf).collect();
            let locations = split.tensors().iter().map(|t| {
                let (_, shard, start) = split.tensor_file_offset(&t.name)?;
                let index = paths.iter().position(|p| p == shard)
                    .ok_or_else(|| Error::Internal(format!("missing GGUF shard {}", shard.display())))?;
                Ok((index, start))
            }).collect::<Result<_>>()?;
            let files = paths.into_iter().map(|path| Ok((path.clone(), open(&path)?))).collect::<Result<_>>()?;
            return Ok(Self { header: split.header().clone(), files, locations });
        }
        let locations = header.tensors.iter().map(|t| (0, header.data_start + t.offset)).collect();
        Ok(Self { header, files: vec![(path.to_path_buf(), file)], locations })
    }
}

impl QuantSource for DiskGguf {
    fn metadata(&self) -> &[(String, Value)] {
        &self.header.metadata
    }

    fn tensors(&self) -> &[TensorInfo] {
        &self.header.tensors
    }

    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.visit_tensor_slabs(i, usize::MAX, &mut |slab| {
            bytes.extend_from_slice(slab);
            Ok(())
        })?;
        Ok(bytes)
    }

    fn visit_tensor_slabs(
        &self, i: usize, slab_rows: usize, visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let t = self.tensors().get(i).ok_or_else(|| Error::InvalidArgument(format!("no tensor {i}")))?;
        if slab_rows == 0 {
            return Err(Error::InvalidArgument("quantize: empty tensor slab".into()));
        }
        let (shard, start) = self.locations[i];
        let (path, file) = &self.files[shard];
        let slab = slab_rows.saturating_mul(t.row_bytes().max(1)).min(t.nbytes);
        let mut buf = vec![0; slab];
        let mut offset = 0;
        while offset < t.nbytes {
            let chunk = &mut buf[..slab.min(t.nbytes - offset)];
            let pos = start + offset;
            file.read_exact_at(chunk, pos as u64)
                .map_err(|e| Error::Io(format!("{}: reading {:?} at {pos}: {e}", path.display(), t.name)))?;
            visit(chunk)?;
            offset += chunk.len();
        }
        Ok(())
    }

    fn input_files(&self) -> Vec<PathBuf> {
        self.files.iter().map(|(path, _)| path.clone()).collect()
    }
}

/// A Hugging Face safetensors directory as the GGUF [`crate::hf_to_gguf::convert_hf_dir`] would
/// write with the same [`ConvertOptions`], converted one tensor at a time when read.
pub struct HfSource {
    conversion: HfPlan,
    tensors: Vec<TensorInfo>,
    inputs: Vec<PathBuf>,
}

enum HfPlan {
    Standard(Box<Conversion>),
    NemoChonk(NemoChonkSource),
}

impl HfSource {
    /// Plan the conversion of `dir` (config, tokenizer and tensor directory; no tensor data is
    /// read yet). Refuses what the converter refuses.
    pub fn open(dir: &Path, opts: &ConvertOptions) -> Result<HfSource> {
        let conversion = if opts.ple_export != crate::gguf_write::PleExportMode::PleOnly && is_nemochonk_dir(dir)? {
            HfPlan::NemoChonk(NemoChonkSource::open(dir, opts)?)
        } else {
            HfPlan::Standard(Box::new(Conversion::plan(dir, opts)?))
        };
        let planned = match &conversion {
            HfPlan::Standard(p) => &p.tensors,
            HfPlan::NemoChonk(p) => &p.planned,
        };
        let mut offset = 0;
        let mut tensors = Vec::with_capacity(planned.len());
        for t in planned {
            let nbytes = TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }.nbytes()?;
            tensors.push(TensorInfo { name: t.name.clone(), ty: t.ty, dims: t.dims.clone(), offset, nbytes });
            offset += nbytes.next_multiple_of(DEFAULT_ALIGNMENT);
        }
        Ok(HfSource { conversion, tensors, inputs: input_files(dir)? })
    }
}

impl QuantSource for HfSource {
    fn metadata(&self) -> &[(String, Value)] {
        match &self.conversion {
            HfPlan::Standard(p) => &p.metadata,
            HfPlan::NemoChonk(p) => &p.metadata,
        }
    }

    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        match &self.conversion {
            HfPlan::Standard(p) => p.tensor_bytes(i),
            HfPlan::NemoChonk(p) => {
                let mut bytes = Vec::new();
                p.visit_tensor_slabs(i, usize::MAX, &mut |slab| {
                    bytes.extend_from_slice(slab);
                    Ok(())
                })?;
                Ok(bytes)
            }
        }
    }

    fn visit_tensor_slabs(
        &self, i: usize, slab_rows: usize, visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        match &self.conversion {
            HfPlan::Standard(p) => p.visit_tensor_slabs(i, slab_rows, visit),
            HfPlan::NemoChonk(p) => p.visit_tensor_slabs(i, slab_rows, visit),
        }
    }

    fn input_files(&self) -> Vec<PathBuf> {
        self.inputs.clone()
    }
}
