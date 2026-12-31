//! GGUF writer (version 3, little-endian): the inverse of [`crate::gguf::parse_header`].
//!
//! Layout (GGUF reference `ggml/docs/gguf.md`): magic `GGUF`, version (u32 3), tensor count and
//! metadata count (u64), the key/value pairs (u64-length-prefixed UTF-8 key, u32 value tag,
//! value), the tensor infos (name, u32 dimension count, u64 dims innermost first, u32 ggml type,
//! u64 offset), zero padding to the alignment, then the data section. Every tensor's offset is a
//! multiple of the alignment (`general.alignment` if present, else 32), and each tensor's data is
//! followed by zero padding to the alignment, as the GGUF reference's `gguf_write_to_file` does.
//!
//! Metadata values are written with exactly the type tag they carry ([`Value`] keeps the file's
//! tag), so a key read from one file and written to another keeps its type.
//!
//! [`GgufWriter`] streams: the header is written up front (sizes follow from types and dims),
//! then each tensor's bytes in directory order. Every mistake (unknown order, wrong size, bad
//! shape, duplicate names or keys, a non-UTF-8-safe value) is an `Error`, never a panic.

use crate::gguf::{ArrayValue, DEFAULT_ALIGNMENT, GgmlType, MAX_DEPTH, MAX_DIMS, Value};
use crate::{Error, Result};
use std::collections::HashSet;
use std::io::Write;

mod replace;
pub use replace::{check_output, clear_interrupt, install_interrupt_handler, reraise_interrupt_signal, request_interrupt};
pub(crate) use replace::{InterruptScope, ReplacingFile, check_interrupt};

/// Universal `<= 64 MiB` streaming slab budget shared across GGUF/safetensors conversion
/// and quantization paths.
pub(crate) const SLAB_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Verbatim diagnostic for a tensor whose minimum streaming unit exceeds [`SLAB_BUDGET_BYTES`].
pub(crate) fn slab_budget_exceeded(name: &str, bytes: u128) -> Error {
    Error::Unsupported(format!(
        "quantize: row of {bytes} bytes exceeds 64 MiB slab budget for \"{name}\""
    ))
}

/// Compute aligned streaming slab row count within [`SLAB_BUDGET_BYTES`], refusing any tensor
/// whose minimum streaming unit (`min_rows * row_budget`) exceeds the cap.
pub(crate) fn slab_rows_for_budget(
    name: &str,
    row_budget: u128,
    min_rows: usize,
    total_rows: usize,
) -> Result<usize> {
    let min_rows = min_rows.max(1);
    let row_budget = row_budget.max(1);
    let min_unit = (min_rows as u128).saturating_mul(row_budget);
    if min_unit > SLAB_BUDGET_BYTES as u128 {
        return Err(slab_budget_exceeded(name, min_unit));
    }
    if total_rows == 0 {
        return Ok(1);
    }
    let fit = (SLAB_BUDGET_BYTES as u128 / row_budget) as usize;
    let aligned = (fit / min_rows) * min_rows;
    Ok(aligned.max(min_rows).min(total_rows))
}

/// One tensor of the directory: name, ggml type and dims (innermost first, as in the file).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<usize>,
}

impl TensorSpec {
    /// Bytes of data: `dims[0] / block_size * type_size * dims[1..]`.
    pub fn nbytes(&self) -> Result<usize> {
        let bad = |m: String| Error::InvalidArgument(format!("GGUF tensor {:?}: {m}", self.name));
        if !(1..=MAX_DIMS).contains(&self.dims.len()) {
            return Err(bad(format!("{} dimensions (1 to {MAX_DIMS} supported)", self.dims.len())));
        }
        for &d in &self.dims {
            if d > i64::MAX as usize {
                return Err(bad(format!("dimension {d} out of range")));
            }
        }
        if self.ty.type_size() == 0 || !self.dims[0].is_multiple_of(self.ty.block_size()) {
            return Err(bad(format!("row length {} is not a multiple of the {} block size {}", self.dims[0], self.ty.name(), self.ty.block_size())));
        }
        // Match the reader's logical size check even when an empty axis makes the payload empty.
        self.dims
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d.max(1)))
            .ok_or_else(|| bad("size overflows".into()))?;
        self.dims[1..]
            .iter()
            .try_fold((self.dims[0] / self.ty.block_size()).checked_mul(self.ty.type_size()), |a, &d| a.map(|a| a.checked_mul(d)))
            .flatten()
            .ok_or_else(|| bad("size overflows".into()))
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// The file's value tag of a value (0 u8 ... 12 f64).
pub fn value_tag(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn array_tag(a: &ArrayValue) -> u32 {
    match a {
        ArrayValue::U8(_) => 0,
        ArrayValue::I8(_) => 1,
        ArrayValue::U16(_) => 2,
        ArrayValue::I16(_) => 3,
        ArrayValue::U32(_) => 4,
        ArrayValue::I32(_) => 5,
        ArrayValue::F32(_) => 6,
        ArrayValue::Bool(_) => 7,
        ArrayValue::String(_) => 8,
        ArrayValue::Array(_) => 9,
        ArrayValue::U64(_) => 10,
        ArrayValue::I64(_) => 11,
        ArrayValue::F64(_) => 12,
    }
}

fn put_value(out: &mut Vec<u8>, v: &Value) -> std::result::Result<(), String> {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.extend(x.to_le_bytes()),
        Value::U16(x) => out.extend(x.to_le_bytes()),
        Value::I16(x) => out.extend(x.to_le_bytes()),
        Value::U32(x) => out.extend(x.to_le_bytes()),
        Value::I32(x) => out.extend(x.to_le_bytes()),
        Value::F32(x) => out.extend(x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::String(s) => put_str(out, s),
        Value::Array(a) => put_array(out, a, 1)?,
        Value::U64(x) => out.extend(x.to_le_bytes()),
        Value::I64(x) => out.extend(x.to_le_bytes()),
        Value::F64(x) => out.extend(x.to_le_bytes()),
    }
    Ok(())
}

/// Element tag, u64 count, elements (nested arrays recursively, as the reader expects).
fn put_array(out: &mut Vec<u8>, a: &ArrayValue, depth: usize) -> std::result::Result<(), String> {
    if depth > MAX_DEPTH {
        return Err(format!("arrays nested deeper than {MAX_DEPTH}"));
    }
    out.extend(array_tag(a).to_le_bytes());
    out.extend((a.len() as u64).to_le_bytes());
    match a {
        ArrayValue::U8(v) => out.extend(v),
        ArrayValue::I8(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::U16(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::I16(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::U32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::I32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::F32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::Bool(v) => out.extend(v.iter().map(|&b| b as u8)),
        ArrayValue::String(v) => v.iter().for_each(|s| put_str(out, s)),
        ArrayValue::Array(v) => {
            for inner in v {
                put_array(out, inner, depth + 1)?;
            }
        }
        ArrayValue::U64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::I64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
        ArrayValue::F64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
    }
    Ok(())
}

/// The alignment a metadata list declares: `general.alignment` (a u32 power of two) or 32.
pub fn alignment_of(metadata: &[(String, Value)]) -> Result<usize> {
    match metadata.iter().find(|(k, _)| k == "general.alignment") {
        None => Ok(DEFAULT_ALIGNMENT),
        Some((_, Value::U32(a))) if a.is_power_of_two() => Ok(*a as usize),
        Some((_, v)) => Err(Error::InvalidArgument(format!("general.alignment must be a u32 power of two, got {v:?}"))),
    }
}

/// Each tensor's (offset within the data section, nbytes).
pub type Layout = Vec<(usize, usize)>;

/// Header bytes (everything before the data section, padding included) and the [`Layout`]
/// for a file with this metadata and tensor directory.
pub fn header_bytes(metadata: &[(String, Value)], tensors: &[TensorSpec]) -> Result<(Vec<u8>, Layout)> {
    let align = alignment_of(metadata)?;
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((metadata.len() as u64).to_le_bytes());
    let mut keys = HashSet::with_capacity(metadata.len());
    for (k, v) in metadata {
        if !keys.insert(k.as_str()) {
            return Err(Error::InvalidArgument(format!("duplicate metadata key {k:?}")));
        }
        put_str(&mut out, k);
        out.extend(value_tag(v).to_le_bytes());
        put_value(&mut out, v).map_err(|e| Error::InvalidArgument(format!("metadata {k:?}: {e}")))?;
    }
    let mut names = HashSet::with_capacity(tensors.len());
    let mut layout = Vec::with_capacity(tensors.len());
    let mut offset = 0usize;
    for t in tensors {
        if !names.insert(t.name.as_str()) {
            return Err(Error::InvalidArgument(format!("duplicate tensor name {:?}", t.name)));
        }
        let nbytes = t.nbytes()?;
        layout.push((offset, nbytes));
        put_str(&mut out, &t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|&d| out.extend((d as u64).to_le_bytes()));
        out.extend(t.ty.id().to_le_bytes());
        out.extend((offset as u64).to_le_bytes());
        offset = offset
            .checked_add(nbytes)
            .and_then(|o| o.checked_next_multiple_of(align))
            .ok_or_else(|| Error::InvalidArgument("GGUF data section size overflows".into()))?;
    }
    out.resize(out.len().next_multiple_of(align), 0);
    Ok((out, layout))
}

fn io(e: std::io::Error) -> Error {
    Error::Io(format!("GGUF write: {e}"))
}

/// A streaming GGUF writer: [`GgufWriter::new`] writes the header, then
/// [`GgufWriter::write_tensor`] is called once per tensor in directory order, then
/// [`GgufWriter::finish`].
/// Ending a tensor before its declared byte count or encountering a tensor I/O error disables
/// further writes.
pub struct GgufWriter<W: Write> {
    out: W,
    tensors: Vec<TensorSpec>,
    layout: Layout,
    align: usize,
    next: usize,
    /// Active chunked tensor write `(expected_nbytes, bytes_written)`.
    active: Option<(usize, usize)>,
    poisoned: bool,
}

impl<W: Write> GgufWriter<W> {
    /// Validate the metadata and directory and write the header (with its padding).
    pub fn new(mut out: W, metadata: &[(String, Value)], tensors: Vec<TensorSpec>) -> Result<GgufWriter<W>> {
        let align = alignment_of(metadata)?;
        let (header, layout) = header_bytes(metadata, &tensors)?;
        out.write_all(&header).map_err(io)?;
        Ok(GgufWriter { out, tensors, layout, align, next: 0, active: None, poisoned: false })
    }

    /// [`GgufWriter::new`] with every tensor's dimensions padded with 1s to [`MAX_DIMS`], as
    /// llama.cpp 1.2.0 (ggml 1.3.0) writes them; the reader drops the padding of a file whose tensors
    /// all have 4 dims.
    pub fn new_padded(out: W, metadata: &[(String, Value)], mut tensors: Vec<TensorSpec>) -> Result<GgufWriter<W>> {
        for t in &mut tensors {
            if t.dims.len() < MAX_DIMS {
                t.dims.resize(MAX_DIMS, 1);
            }
        }
        GgufWriter::new(out, metadata, tensors)
    }

    /// The next tensor still to be written, if any.
    pub fn next_tensor(&self) -> Option<&TensorSpec> {
        self.tensors.get(self.next)
    }

    fn check_poisoned(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::InvalidArgument("GGUF write: writer is poisoned after a failed tensor write".into()));
        }
        Ok(())
    }

    fn write_tensor_bytes(&mut self, data: &[u8]) -> Result<()> {
        self.out.write_all(data).map_err(|error| {
            self.poisoned = true;
            io(error)
        })
    }

    /// Write zero padding up to the file's `general.alignment` without heap allocation.
    fn write_pad(&mut self, mut pad: usize) -> Result<()> {
        const ZEROS: [u8; 4096] = [0u8; 4096];
        while pad > 0 {
            let chunk = pad.min(ZEROS.len());
            self.write_tensor_bytes(&ZEROS[..chunk])?;
            pad -= chunk;
        }
        Ok(())
    }

    /// Write the next tensor's bytes (exactly its `nbytes`), then zero padding to the alignment.
    pub fn write_tensor(&mut self, data: &[u8]) -> Result<()> {
        self.write_tensor_slices(&[data])
    }

    /// Begin streaming the next tensor's payload in bounded chunks via [`Self::write_tensor_chunk`]
    /// followed by [`Self::end_tensor`]. Returns the tensor's exact expected byte length.
    pub fn begin_tensor(&mut self) -> Result<usize> {
        self.check_poisoned()?;
        if self.active.is_some() {
            return Err(Error::InvalidArgument("GGUF write: previous chunked tensor was not ended".into()));
        }
        if self.next >= self.tensors.len() {
            return Err(Error::InvalidArgument("GGUF write: every tensor is already written".into()));
        }
        let (_, nbytes) = self.layout[self.next];
        self.active = Some((nbytes, 0));
        Ok(nbytes)
    }

    /// Append a chunk of bytes to the tensor started by [`Self::begin_tensor`].
    pub fn write_tensor_chunk(&mut self, data: &[u8]) -> Result<()> {
        self.check_poisoned()?;
        let Some((expected, written)) = self.active else {
            return Err(Error::InvalidArgument("GGUF write: write_tensor_chunk called without begin_tensor".into()));
        };
        let next_written = written
            .checked_add(data.len())
            .ok_or_else(|| Error::InvalidArgument("GGUF write: tensor chunk length overflows".into()))?;
        if next_written > expected {
            let name = &self.tensors[self.next].name;
            return Err(Error::InvalidArgument(format!(
                "GGUF tensor {name:?}: chunk write ({next_written} bytes) exceeds expected {expected}"
            )));
        }
        if !data.is_empty() {
            self.write_tensor_bytes(data)?;
        }
        self.active = Some((expected, next_written));
        Ok(())
    }

    /// Finish the tensor started by [`Self::begin_tensor`], verifying exact byte count and writing
    /// zero padding up to `general.alignment`.
    pub fn end_tensor(&mut self) -> Result<()> {
        self.check_poisoned()?;
        let Some((expected, written)) = self.active.take() else {
            return Err(Error::InvalidArgument("GGUF write: end_tensor called without begin_tensor".into()));
        };
        if written != expected {
            self.poisoned = true;
            let t = &self.tensors[self.next];
            return Err(Error::InvalidArgument(format!(
                "GGUF tensor {:?} ({} {:?}): {written} bytes written, expected {expected}",
                t.name,
                t.ty.name(),
                t.dims
            )));
        }
        let pad = expected.next_multiple_of(self.align) - expected;
        self.write_pad(pad)?;
        self.next += 1;
        Ok(())
    }

    /// Stream the next tensor's raw payload across zero-copy `slices` (whose byte lengths must sum
    /// to `nbytes`), followed by zero padding to `general.alignment` without intermediate buffers.
    pub fn write_tensor_slices(&mut self, slices: &[&[u8]]) -> Result<()> {
        self.check_poisoned()?;
        if self.active.is_some() {
            return Err(Error::InvalidArgument("GGUF write: previous chunked tensor was not ended".into()));
        }
        let t = self
            .tensors
            .get(self.next)
            .ok_or_else(|| Error::InvalidArgument("GGUF write: every tensor is already written".into()))?;
        let (_, nbytes) = self.layout[self.next];
        let total = slices
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
            .ok_or_else(|| Error::InvalidArgument(format!("GGUF tensor {:?}: slice length overflows", t.name)))?;
        if total != nbytes {
            return Err(Error::InvalidArgument(format!(
                "GGUF tensor {:?} ({} {:?}): {total} bytes, expected {nbytes}",
                t.name,
                t.ty.name(),
                t.dims
            )));
        }
        for s in slices {
            if !s.is_empty() {
                self.write_tensor_bytes(s)?;
            }
        }
        let pad = nbytes.next_multiple_of(self.align) - nbytes;
        self.write_pad(pad)?;
        self.next += 1;
        Ok(())
    }

    /// Check that every tensor was written, flush, and return the sink.
    pub fn finish(mut self) -> Result<W> {
        if self.active.is_some() {
            return Err(Error::InvalidArgument("GGUF write: chunked tensor was not ended before finish".into()));
        }
        if let Some(t) = self.tensors.get(self.next) {
            return Err(Error::InvalidArgument(format!("GGUF write: tensor {:?} and {} more not written", t.name, self.tensors.len() - self.next - 1)));
        }
        self.check_poisoned()?;
        self.out.flush().map_err(io)?;
        Ok(self.out)
    }
}

/// PLE / Engram export partition filter (`--no-ple` / `--ple-only`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PleExportMode {
    #[default]
    All,
    NoPle,
    PleOnly,
}

/// True for PLE / Engram table & companion scale tensors (`per_layer_token_embd.{weight,scale}`,
/// `engram.*.{weight,scale}`).
pub fn is_ple_table_tensor(name: &str) -> bool {
    crate::ple_store::is_ple_table_tensor_name(name)
}

/// Export an existing GGUF model (or split set) into `output` under `mode` (`--no-ple` / `--ple-only`),
/// stripping `split.*` metadata (and `tokenizer.*` metadata under `PleOnly`). Returns tensors written.
pub fn export_gguf_ple_split(src: &crate::gguf::Gguf, output: &std::path::Path, mode: PleExportMode) -> Result<usize> {
    let _end = InterruptScope::enter();
    let out = ReplacingFile::create(output)?;
    if src.shard_paths().any(|p| std::fs::canonicalize(p).is_ok_and(|p| p == out.target())) {
        return Err(Error::InvalidArgument(format!("output {} is one of the input files", output.display())));
    }
    let keep = |name: &str| match mode {
        PleExportMode::All => true,
        PleExportMode::NoPle => !is_ple_table_tensor(name),
        PleExportMode::PleOnly => is_ple_table_tensor(name),
    };
    let indices: Vec<usize> = src
        .tensors()
        .iter()
        .enumerate()
        .filter_map(|(i, t)| keep(&t.name).then_some(i))
        .collect();
    if mode == PleExportMode::PleOnly && indices.is_empty() {
        return Err(Error::InvalidArgument(
            "GGUF export --ple-only: input contains no PLE table tensors".into(),
        ));
    }
    let md: Vec<(String, Value)> = src
        .header()
        .metadata
        .iter()
        .filter(|(k, _)| {
            !matches!(k.as_str(), "split.no" | "split.count" | "split.tensors.count")
                && !(mode == PleExportMode::PleOnly && k.starts_with("tokenizer."))
        })
        .cloned()
        .collect();
    let specs: Vec<TensorSpec> = indices
        .iter()
        .map(|&i| {
            let t = &src.tensors()[i];
            TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }
        })
        .collect();
    let count = specs.len();
    out.finish(|file| {
        let mut w = GgufWriter::new(std::io::BufWriter::new(file), &md, specs)?;
        for &i in &indices {
            check_interrupt()?;
            let t = &src.tensors()[i];
            let raw = src.raw_bytes(&t.name)?;
            src.release_tensor_bytes(&t.name, t.offset, t.offset + t.nbytes)?;
            w.write_tensor(&raw)?;
        }
        w.finish()?;
        Ok(())
    })?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::parse_header;

    fn md() -> Vec<(String, Value)> {
        vec![
            ("general.architecture".into(), Value::String("qwen3".into())),
            ("a.u8".into(), Value::U8(7)),
            ("a.i8".into(), Value::I8(-7)),
            ("a.u16".into(), Value::U16(700)),
            ("a.i16".into(), Value::I16(-700)),
            ("a.u32".into(), Value::U32(7_000_000)),
            ("a.i32".into(), Value::I32(-7)),
            ("a.f32".into(), Value::F32(f32::from_bits(0x7fc0_1234))), // NaN payload kept
            ("a.bool".into(), Value::Bool(true)),
            ("a.u64".into(), Value::U64(u64::MAX)),
            ("a.i64".into(), Value::I64(i64::MIN)),
            ("a.f64".into(), Value::F64(-0.0)),
            ("a.strs".into(), Value::Array(ArrayValue::String(vec!["x".into(), "".into(), "é".into()]))),
            ("a.nested".into(), Value::Array(ArrayValue::Array(vec![ArrayValue::I32(vec![1, -2]), ArrayValue::U8(vec![]), ArrayValue::Array(vec![ArrayValue::Bool(vec![false, true])])]))),
            ("a.empty".into(), Value::Array(ArrayValue::F64(vec![]))),
        ]
    }

    fn specs() -> Vec<TensorSpec> {
        vec![
            TensorSpec { name: "a".into(), ty: GgmlType::F32, dims: vec![3] },
            TensorSpec { name: "b".into(), ty: GgmlType::Q8_0, dims: vec![64, 2] },
            TensorSpec { name: "c".into(), ty: GgmlType::Q6_K, dims: vec![256, 1, 1] },
        ]
    }

    fn write(metadata: &[(String, Value)]) -> Vec<u8> {
        let mut w = GgufWriter::new(Vec::new(), metadata, specs()).unwrap();
        for (i, n) in [12usize, 136, 210].into_iter().enumerate() {
            w.write_tensor(&vec![i as u8 + 1; n]).unwrap();
        }
        w.finish().unwrap()
    }

    #[test]
    fn padded_headers_write_four_dims_and_read_back_canonical() {
        let mut w = GgufWriter::new_padded(Vec::new(), &md(), specs()).unwrap();
        for t in specs() {
            w.write_tensor(&vec![0u8; t.nbytes().unwrap()]).unwrap();
        }
        let file = w.finish().unwrap();
        let plain = write(&md());
        let h = parse_header(&file).unwrap();
        assert_eq!(h.tensors.iter().map(|t| t.dims.clone()).collect::<Vec<_>>(), [vec![3], vec![64, 2], vec![256]]);
        // each tensor info: u64 name length, name, u32 n_dims = 4, four u64 dims
        for (name, dims) in [("a", [3u64, 1, 1, 1]), ("b", [64, 2, 1, 1]), ("c", [256, 1, 1, 1])] {
            let mut info = (name.len() as u64).to_le_bytes().to_vec();
            info.extend(name.as_bytes());
            info.extend(4u32.to_le_bytes());
            dims.iter().for_each(|d| info.extend(d.to_le_bytes()));
            assert!(file.windows(info.len()).any(|w| w == info), "{name}");
        }
        // the data section keeps its size
        assert_eq!(file.len() - h.data_start, plain.len() - parse_header(&plain).unwrap().data_start);
    }

    #[test]
    fn round_trips_through_the_reader() {
        for align in [None, Some(1u32), Some(64)] {
            let mut m = md();
            if let Some(a) = align {
                m.push(("general.alignment".into(), Value::U32(a)));
            }
            let file = write(&m);
            let h = parse_header(&file).unwrap();
            let a = align.unwrap_or(32) as usize;
            assert_eq!((h.version, h.alignment), (3, a));
            // values and their type tags survive (NaN payload compared as bits)
            assert_eq!(h.metadata.len(), m.len());
            for ((k1, v1), (k2, v2)) in h.metadata.iter().zip(&m) {
                assert_eq!(k1, k2);
                assert_eq!(value_tag(v1), value_tag(v2), "{k1}");
                match (v1, v2) {
                    (Value::F32(x), Value::F32(y)) => assert_eq!(x.to_bits(), y.to_bits()),
                    _ => assert_eq!(v1, v2),
                }
            }
            let got: Vec<TensorSpec> = h.tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
            // a file that wrote its real dims reads them back as written: "c" stays [256, 1, 1]
            assert_eq!(got, specs());
            assert_eq!(h.data_start % a, 0);
            for (i, t) in h.tensors.iter().enumerate() {
                assert_eq!(t.offset % a, 0);
                assert!(file[h.data_start + t.offset..][..t.nbytes].iter().all(|&b| b == i as u8 + 1));
            }
            // every tensor (the last included) is padded to the alignment
            assert_eq!((file.len() - h.data_start) % a, 0);
        }
    }

    #[test]
    fn mistakes_are_errors() {
        let m = md();
        let mut w = GgufWriter::new(Vec::new(), &m, specs()).unwrap();
        assert!(w.write_tensor(&[0; 11]).is_err()); // wrong size
        w.write_tensor(&[0; 12]).unwrap();
        assert!(GgufWriter::new(Vec::new(), &m, specs()).unwrap().finish().is_err()); // missing tensors
        let mut dup = m.clone();
        dup.push(("a.u8".into(), Value::U8(1)));
        assert!(GgufWriter::new(Vec::new(), &dup, specs()).is_err());
        let mut bad = specs();
        bad[2].name = "a".into();
        assert!(GgufWriter::new(Vec::new(), &m, bad).is_err());
        let bad = vec![TensorSpec { name: "q".into(), ty: GgmlType::Q4_K, dims: vec![100, 2] }];
        assert!(GgufWriter::new(Vec::new(), &m, bad).is_err());
        let bad = vec![TensorSpec { name: "q".into(), ty: GgmlType::F32, dims: vec![1; 5] }];
        assert!(GgufWriter::new(Vec::new(), &m, bad).is_err());
        let mut al = m.clone();
        al.push(("general.alignment".into(), Value::U32(48)));
        assert!(GgufWriter::new(Vec::new(), &al, specs()).is_err());
        let mut al = m;
        al.push(("general.alignment".into(), Value::U64(32))); // must be u32
        assert!(GgufWriter::new(Vec::new(), &al, specs()).is_err());
        let mut w = GgufWriter::new(Vec::new(), &[], vec![]).unwrap();
        assert!(w.write_tensor(&[]).is_err());
        let file = w.finish().unwrap();
        assert_eq!(parse_header(&file).unwrap().tensors.len(), 0);
    }

    #[test]
    fn write_tensor_slices_matches_contiguous_and_preserves_16k_alignment() {
        for align in [None, Some(64u32), Some(16384u32)] {
            let mut m = md();
            if let Some(a) = align {
                m.push(("general.alignment".into(), Value::U32(a)));
            }
            let sp = vec![
                TensorSpec { name: "exps".into(), ty: GgmlType::Q8_0, dims: vec![32, 2, 2] },
                TensorSpec { name: "bias".into(), ty: GgmlType::F32, dims: vec![2] },
            ];
            let chunk0: Vec<u8> = (0..68u8).collect();
            let chunk1: Vec<u8> = (100..168u8).collect();
            let mut full_exps = chunk0.clone();
            full_exps.extend_from_slice(&chunk1);
            let b0 = 1.5f32.to_le_bytes();
            let b1 = (-2.25f32).to_le_bytes();
            let mut full_bias = Vec::from(b0);
            full_bias.extend_from_slice(&b1);

            let mut w_contig = GgufWriter::new(Vec::new(), &m, sp.clone()).unwrap();
            w_contig.write_tensor(&full_exps).unwrap();
            w_contig.write_tensor(&full_bias).unwrap();
            let expected = w_contig.finish().unwrap();

            let mut w_sliced = GgufWriter::new(Vec::new(), &m, sp).unwrap();
            assert!(w_sliced.write_tensor_slices(&[&chunk0[..67], &chunk1]).is_err());
            w_sliced.write_tensor_slices(&[&chunk0, &[], &chunk1]).unwrap();
            w_sliced.write_tensor_slices(&[&b0, &b1]).unwrap();
            let got = w_sliced.finish().unwrap();

            assert_eq!(got, expected, "align={align:?}");
            let h = parse_header(&got).unwrap();
            assert_eq!(h.alignment, align.unwrap_or(32) as usize);
            assert_eq!(h.data_start % h.alignment, 0);
            for t in &h.tensors {
                assert_eq!(t.offset % h.alignment, 0);
            }
        }
    }
}
