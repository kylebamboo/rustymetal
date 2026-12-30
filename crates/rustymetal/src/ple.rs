//! Shared host-only memory-mapped or NVMe-streamed Per-Layer Embedding table ([`PleTable`]).
//!
//! Used by Qwen4 (`per_layer_token_embd.weight` N-gram hashed lookup, `docs/FP_CONTRACT_QWEN4.md` §4,
//! `docs/FP_CONTRACT_SSD_OFFLOAD.md`) and Gemma 4 (`embed_tokens_per_layer.weight` /
//! `per_layer_token_embd.weight` raw token lookup, `docs/FP_CONTRACT_GEMMA4.md` §2.4 & §3.5).
//! Kept strictly in hardware write-protected host virtual memory (`ReadOnlyMap`, `0 B` Metal
//! `MTLBuffer` allocation) or streamed via `PlePrefetchPool` + `PleRowCache2Q`, and decoded on
//! demand on the host via `crates/reference`.

#![deny(unsafe_code)]

#[path = "ple_overlay.rs"]
mod ple_overlay;

use crate::filemap::{FileImage, PleSource};
use crate::gguf::GgmlType;
use crate::offload::OffloadWeightFormat;
pub(crate) use crate::ple_store::{MAX_RESIDENT_PLE_BYTES, resident_ple_error};
use crate::ple_store::{PleTensorDescriptor, RowKey, StreamedPleStore, hash_ple_shard_header};
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::ReadOnlyMap;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

static NEXT_PLE_OVERLAY_ID: AtomicU64 = AtomicU64::new(1);

fn next_overlay_id() -> u64 {
    NEXT_PLE_OVERLAY_ID.fetch_add(1, Ordering::Relaxed)
}

/// Minimum gathered rows to fan out across host worker threads.
const PAR_PLE_MIN_ROWS: usize = 16;
/// Upper bound on concurrent host worker threads for `PleTable` gather (QD=16 NVMe sweet spot).
const PAR_PLE_MAX_THREADS: usize = 16;
/// Minimum table size (`64 MiB`) and chunk size (`32 MiB`) for background clean page-cache warmup.
const PLE_WARMUP_MIN_BYTES: usize = 64 << 20;
const PLE_WARMUP_CHUNK_BYTES: usize = 32 << 20;

#[derive(Clone)]
enum PleBytes {
    Mapped(Arc<ReadOnlyMap>),
    Owned(Arc<Box<[u8]>>),
}

impl PleBytes {
    fn as_bytes(&self) -> &[u8] {
        match self {
            PleBytes::Mapped(m) => m.as_bytes(),
            PleBytes::Owned(b) => b,
        }
    }

    fn advise_willneed(&self, byte_offset: usize, byte_len: usize) {
        if let PleBytes::Mapped(m) = self {
            m.advise_willneed(byte_offset, byte_len);
        }
    }
}

#[derive(Clone)]
enum PleBacking {
    HostMap {
        data: PleBytes,
        offset: usize,
        fmt: OffloadWeightFormat,
        scale: Option<f32>,
        warm_done: Arc<AtomicBool>,
    },
    Streamed(Arc<Mutex<StreamedPleStore>>),
    Dense(Arc<[f32]>),
}

/// RAII ticket owning an in-flight [`StreamedPleStore`] batch across Layers `0..l_ple`.
///
/// Holds the store `MutexGuard` while the 4 background `PlePrefetchPool` workers (which lock only
/// `PoolShared`) perform `pread` + dequant concurrently, serializing concurrent `&PleTable` callers
/// cleanly without spurious `BatchAlreadyInFlight` failures. Cancels and drains on early `Drop`.
pub struct PleStepTicket<'a>(Option<MutexGuard<'a, StreamedPleStore>>);

impl PleStepTicket<'_> {
    /// Join the in-flight prefetch batch and assemble the `[B, T, H_ple * D_ple]` `Array` on `dev`.
    pub fn finish(mut self, dev: Device) -> Result<Array> {
        let mut g = self
            .0
            .take()
            .ok_or_else(|| Error::Internal("PleStepTicket already consumed".into()))?;
        g.finish_step(dev)
    }
}

impl Drop for PleStepTicket<'_> {
    fn drop(&mut self) {
        if let Some(mut g) = self.0.take() {
            g.cancel_and_drain();
        }
    }
}

/// Memory-mapped, NVMe-streamed, or host-owned / in-memory test per-layer token embedding table,
/// sliced per call on the host so multi-GiB tables (`5.250 GiB` Gemma 4 E4B, `~20 GiB` Qwen4) never
/// exceed `Array`'s 32-bit element bound or allocate a Metal `MTLBuffer`.
#[derive(Clone)]
pub struct PleTable {
    backing: PleBacking,
    rows: usize,
    cols: usize,
    overlay_id: u64,
    overlay: Arc<Mutex<(u64, BTreeMap<RowKey, f32>)>>,
    shard_header_sha256: Option<String>,
}

/// Verbatim stderr warning emitted when `mmap` was requested (`map_weight_files() == true`) but
/// unavailable for a PLE table, falling back to a single host slice read (**W1**).
pub fn ple_mmap_fallback_warning(path: &Path, bytes: usize) -> String {
    format!(
        "warning: {}: PLE table mmap unavailable; reading {bytes} bytes into host memory",
        path.display()
    )
}

#[inline]
fn decode_mapped_row(
    dst: &mut [f32],
    src: &[u8],
    fmt: OffloadWeightFormat,
    scale: Option<f32>,
) -> Result<()> {
    fmt.decode_row_f32(dst, src, scale)
}

fn read_table_bytes(path: &Path, file: &mut std::fs::File, offset: usize, table_bytes: usize) -> Result<Arc<Box<[u8]>>> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    file.seek(SeekFrom::Start(offset as u64)).map_err(io)?;
    let mut buf = vec![0u8; table_bytes];
    file.read_exact(&mut buf).map_err(io)?;
    Ok(Arc::new(buf.into_boxed_slice()))
}

fn validate_ple_dims(rows: usize, cols: usize, ty: GgmlType, scale: Option<f32>) -> Result<(OffloadWeightFormat, usize)> {
    let bs = ty.block_size();
    if rows == 0 || cols == 0 || bs == 0 || !cols.is_multiple_of(bs) {
        return Err(Error::Format(format!(
            "per_layer_token_embd dimensions [{rows}, {cols}] invalid for {} (block size {bs})",
            ty.name()
        )));
    }
    let fmt = OffloadWeightFormat::from_ggml_type(ty)
        .ok_or_else(|| Error::Unsupported(format!("GGUF per_layer_token_embd type {}", ty.name())))?;
    if ty == GgmlType::NVFP4 && scale.is_none() {
        return Err(Error::Unsupported(
            "GGUF tensor \"per_layer_token_embd.weight\" is NVFP4 and needs its weight scale tensor \"per_layer_token_embd.scale\", which the file lacks (re-convert the model)".into(),
        ));
    }
    let rb = fmt
        .row_bytes(cols)
        .ok_or_else(|| Error::Format("per_layer_token_embd row_bytes overflow".into()))?;
    let tb = rows
        .checked_mul(rb)
        .ok_or_else(|| Error::Format("per_layer_token_embd byte range overflow".into()))?;
    Ok((fmt, tb))
}

fn maybe_spawn_warmup(data: &PleBytes, offset: usize, table_bytes: usize, warm_done: &Arc<AtomicBool>, allow_warmup: bool) {
    if !allow_warmup {
        return;
    }
    let end = offset.saturating_add(table_bytes);
    if let PleBytes::Mapped(map_arc) = data
        && table_bytes >= PLE_WARMUP_MIN_BYTES
        && kernels::metal::sys::physical_memory().is_some_and(|ram| ram >= (table_bytes as u64).saturating_mul(3))
    {
        let weak = Arc::downgrade(map_arc);
        let done_bg = Arc::clone(warm_done);
        let _ = std::thread::Builder::new().name("rustymetal-ple-warm".into()).spawn(move || {
            let mut pos = offset;
            while pos < end {
                let Some(map) = weak.upgrade() else { return };
                let chunk = (end - pos).min(PLE_WARMUP_CHUNK_BYTES);
                map.advise_willneed(pos, chunk);
                let slice = &map.as_bytes()[pos..pos + chunk];
                let mut acc = 0u8;
                let mut p = 0usize;
                while p < slice.len() {
                    acc ^= slice[p];
                    p += kernels::metal::PAGE_SIZE;
                }
                std::hint::black_box(acc);
                pos += chunk;
            }
            done_bg.store(true, Ordering::Release);
        });
    }
}

fn upload_ple_f32(mut vals: Vec<f32>, shape: &[usize], dt: Dtype, dev: Device) -> Result<Array> {
    match dt {
        Dtype::F32 => {
            for v in &mut vals {
                *v = reference::fp::canon(*v);
            }
            Array::from_slice(&vals, shape, dev)
        }
        Dtype::F16 | Dtype::BF16 => {
            let rdt = if dt == Dtype::F16 {
                reference::dtype::Dtype::F16
            } else {
                reference::dtype::Dtype::BF16
            };
            let bits: Vec<u16> = vals.into_iter().map(|v| rdt.store(v) as u16).collect();
            Array::from_bits16(&bits, shape, dt, dev)
        }
        _ => Err(Error::InvalidArgument(format!("PLE gather requires float dtype, got {dt:?}"))),
    }
}

impl PleTable {
    /// Construct a host-only [`PleTable`] sharing `img`'s existing [`ReadOnlyMap`] (zero extra
    /// `File::open` / `mmap`, zero Metal `MTLBuffer`) or taking its single pre-sliced host buffer
    /// under `--no-mmap` / `mmap` fallback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_file_image(
        path: &Path,
        img: &FileImage,
        begin: usize,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        scale: Option<f32>,
        allow_warmup: bool,
    ) -> Result<PleTable> {
        let (fmt, table_bytes) = validate_ple_dims(rows, cols, ty, scale)?;
        let end = begin
            .checked_add(table_bytes)
            .ok_or_else(|| Error::Format("per_layer_token_embd byte range overflow".into()))?;
        let (src, mmap_fallback) = img.ple_source(begin, end)?;
        if mmap_fallback {
            eprintln!("{}", ple_mmap_fallback_warning(path, table_bytes));
        }
        let (data, stored_offset) = match src {
            PleSource::Mapped(m, off) => (PleBytes::Mapped(m), off),
            PleSource::Owned(b) => (PleBytes::Owned(b), 0),
        };
        let is_owned = matches!(data, PleBytes::Owned(_));
        let shard_header_sha256 = hash_ple_shard_header(path, begin as u64).ok();
        let warm_done = Arc::new(AtomicBool::new(is_owned || !allow_warmup));
        maybe_spawn_warmup(&data, stored_offset, table_bytes, &warm_done, allow_warmup);
        Ok(PleTable {
            backing: PleBacking::HostMap { data, offset: stored_offset, fmt, scale, warm_done },
            rows,
            cols,
            overlay_id: next_overlay_id(),
            overlay: Arc::new(Mutex::new((0, BTreeMap::new()))),
            shard_header_sha256,
        })
    }

    /// Open a demand-paged read-only host mapping of `path` pointing at `per_layer_token_embd.weight`.
    pub fn from_mapped_file(
        path: &Path,
        offset: usize,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        scale: Option<f32>,
    ) -> Result<PleTable> {
        let (_, table_bytes) = validate_ple_dims(rows, cols, ty, scale)?;
        let end = offset
            .checked_add(table_bytes)
            .ok_or_else(|| Error::Format("per_layer_token_embd byte range overflow".into()))?;
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let file = std::fs::File::open(path).map_err(io)?;
        Self::from_file_with_policy(
            path,
            file,
            offset,
            end,
            table_bytes,
            rows,
            cols,
            ty,
            scale,
            crate::filemap::map_weight_files(),
            false,
            true,
        )
    }

    /// Open an NVMe-streamed [`PleTable`] backed by [`StreamedPleStore`] (`PlePrefetchPool` +
    /// bounded active-dtype `PleRowCache2Q`, zero `mmap`, zero `"rustymetal-ple-warm"` thread).
    pub fn from_streamed_descriptor(
        desc: PleTensorDescriptor,
        cache_cap_bytes: usize,
        dt: Dtype,
        system_free_ram_bytes: u64,
    ) -> Result<PleTable> {
        Self::from_streamed_descriptor_with_nocache(desc, cache_cap_bytes, dt, system_free_ram_bytes, false)
    }

    pub(crate) fn from_streamed_descriptor_with_nocache(
        desc: PleTensorDescriptor,
        cache_cap_bytes: usize,
        dt: Dtype,
        system_free_ram_bytes: u64,
        require_nocache: bool,
    ) -> Result<PleTable> {
        let (rows, cols) = (desc.rows, desc.cols);
        let shard_header_sha256 = hash_ple_shard_header(&desc.shard_path, desc.data_offset).ok();
        let mut descs = BTreeMap::new();
        descs.insert(desc.table_id, desc);
        let store = StreamedPleStore::open_with_nocache(descs, cache_cap_bytes, dt, system_free_ram_bytes, require_nocache)?;
        Ok(PleTable {
            backing: PleBacking::Streamed(Arc::new(Mutex::new(store))),
            rows,
            cols,
            overlay_id: next_overlay_id(),
            overlay: Arc::new(Mutex::new((0, BTreeMap::new()))),
            shard_header_sha256,
        })
    }

    /// Test hook exercising the `mmap`-unavailable fallback (**W1** + `Owned` slice read).
    #[doc(hidden)]
    pub fn open_forced_mmap_fallback(
        path: &Path,
        offset: usize,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        scale: Option<f32>,
    ) -> Result<(PleTable, String)> {
        let (_, table_bytes) = validate_ple_dims(rows, cols, ty, scale)?;
        let end = offset
            .checked_add(table_bytes)
            .ok_or_else(|| Error::Format("per_layer_token_embd byte range overflow".into()))?;
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let file = std::fs::File::open(path).map_err(io)?;
        let warn = ple_mmap_fallback_warning(path, table_bytes);
        let tbl = Self::from_file_with_policy(
            path, file, offset, end, table_bytes, rows, cols, ty, scale, true, true, false,
        )?;
        Ok((tbl, warn))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_file_with_policy(
        path: &Path,
        mut file: std::fs::File,
        offset: usize,
        end: usize,
        table_bytes: usize,
        rows: usize,
        cols: usize,
        ty: GgmlType,
        scale: Option<f32>,
        allow_mmap: bool,
        force_mmap_unsupported: bool,
        allow_warmup: bool,
    ) -> Result<PleTable> {
        let (fmt, _) = validate_ple_dims(rows, cols, ty, scale)?;
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let file_len = usize::try_from(file.metadata().map_err(io)?.len())
            .map_err(|_| Error::Unsupported(format!("{}: file larger than the address space", path.display())))?;
        if end > file_len {
            return Err(Error::Format(format!(
                "{}: per_layer_token_embd ends at {end} past file size {file_len}",
                path.display()
            )));
        }
        let map_res = if force_mmap_unsupported {
            Err(Error::Unsupported("forced PLE mmap fallback".into()))
        } else {
            ReadOnlyMap::map_file(&file)
        };
        let (data, stored_offset) = if allow_mmap {
            match map_res {
                Ok(m) => {
                    if end > m.as_bytes().len() {
                        return Err(Error::Format(format!(
                            "{}: per_layer_token_embd ends at {end} past file size {}",
                            path.display(),
                            m.as_bytes().len()
                        )));
                    }
                    (PleBytes::Mapped(Arc::new(m)), offset)
                }
                Err(Error::InvalidArgument(m)) => return Err(Error::Format(format!("{}: {m}", path.display()))),
                Err(Error::Unsupported(_)) => {
                    eprintln!("{}", ple_mmap_fallback_warning(path, table_bytes));
                    (PleBytes::Owned(read_table_bytes(path, &mut file, offset, table_bytes)?), 0)
                }
                Err(e) => return Err(e),
            }
        } else {
            (PleBytes::Owned(read_table_bytes(path, &mut file, offset, table_bytes)?), 0)
        };
        let is_owned = matches!(data, PleBytes::Owned(_));
        let shard_header_sha256 = hash_ple_shard_header(path, offset as u64).ok();
        let warm_done = Arc::new(AtomicBool::new(is_owned || !allow_warmup));
        maybe_spawn_warmup(&data, stored_offset, table_bytes, &warm_done, allow_warmup);
        Ok(PleTable {
            backing: PleBacking::HostMap { data, offset: stored_offset, fmt, scale, warm_done },
            rows,
            cols,
            overlay_id: next_overlay_id(),
            overlay: Arc::new(Mutex::new((0, BTreeMap::new()))),
            shard_header_sha256,
        })
    }

    /// Construct a host `f32` table `[rows, cols]` (for unit and synthetic parity tests).
    pub fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Result<PleTable> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(Error::InvalidArgument(format!(
                "PleTable::from_f32: {} values != {rows}x{cols}",
                data.len()
            )));
        }
        Ok(PleTable {
            backing: PleBacking::Dense(Arc::<[f32]>::from(data)),
            rows,
            cols,
            overlay_id: next_overlay_id(),
            overlay: Arc::new(Mutex::new((0, BTreeMap::new()))),
            shard_header_sha256: None,
        })
    }

    /// Process-unique monotonic identifier of this table's Copy-on-Read overlay (preserved across
    /// `PleTable::clone` since clones share the same overlay, distinct across independent loads).
    pub(crate) fn overlay_id(&self) -> u64 {
        self.overlay_id
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Whether this table is backed by a demand-paged read-only file mapping (`0 B` owned RAM).
    pub fn is_mapped(&self) -> bool {
        matches!(&self.backing, PleBacking::HostMap { data: PleBytes::Mapped(_), .. })
    }

    /// Whether this table is backed by an NVMe-streamed [`StreamedPleStore`] (`pread` + 2Q cache).
    pub fn is_streamed(&self) -> bool {
        matches!(&self.backing, PleBacking::Streamed(_))
    }

    /// Anonymous host heap bytes owned by this table (`0` when `mmap`'d or streamed; full table
    /// byte size under `--no-mmap` or `mmap` fallback). Never backed by a Metal `MTLBuffer`.
    pub fn host_owned_bytes(&self) -> usize {
        match &self.backing {
            PleBacking::HostMap { data: PleBytes::Mapped(_), .. } | PleBacking::Streamed(_) => 0,
            PleBacking::HostMap { data: PleBytes::Owned(b), .. } => b.len(),
            PleBacking::Dense(v) => v.len().saturating_mul(size_of::<f32>()),
        }
    }

    /// Virtual bytes covered by the read-only host mapping (`0` when owned in host memory or streamed).
    pub fn mapped_bytes(&self) -> usize {
        match &self.backing {
            PleBacking::HostMap { data: PleBytes::Mapped(_), fmt, .. } => {
                (self.cols / fmt.block_elems()).saturating_mul(fmt.block_bytes()).saturating_mul(self.rows)
            }
            _ => 0,
        }
    }

    /// Gather raw token rows `[B, T, num_layers, d_ple]` in `dt` on `dev` for Gemma 4 Stage A
    /// (`docs/FP_CONTRACT_GEMMA4.md` §3.5.1). Out-of-range (`(tok as i32) < 0` or `tok >= rows`)
    /// and multimodal placeholder tokens (`vision::media::is_media(tok)`) emit `+0.0` in `dt`
    /// with zero table gather and zero `madvise` / slice indexing.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_tokens(
        &self,
        tokens: &[u32],
        b: usize,
        num_layers: usize,
        d_ple: usize,
        scale: Option<f32>,
        dt: Dtype,
        dev: Device,
    ) -> Result<Array> {
        if b == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(b) {
            return Err(Error::InvalidArgument(format!(
                "PleTable::gather_tokens: tokens len {} must be positive and divisible by batch {b}",
                tokens.len()
            )));
        }
        if num_layers.checked_mul(d_ple) != Some(self.cols) {
            return Err(Error::Format(format!(
                "Gemma 4 PLE table cols {} != num_layers ({num_layers}) * d_ple ({d_ple})",
                self.cols
            )));
        }
        let t = tokens.len() / b;
        let total = tokens.len();
        let cols = self.cols;
        let n_elems = total
            .checked_mul(cols)
            .ok_or_else(|| Error::InvalidArgument("PLE gather size overflow".into()))?;
        let mut vals = vec![0.0f32; n_elems];
        let rows = self.rows;
        let valid_row = |tok: u32| -> Option<usize> {
            ((tok as i32) >= 0 && !crate::vision::media::is_media(tok) && (tok as usize) < rows)
                .then_some(tok as usize)
        };
        match &self.backing {
            PleBacking::Dense(data) => {
                for (ri, &tok) in tokens.iter().enumerate() {
                    if let Some(r) = valid_row(tok) {
                        let dst = &mut vals[ri * cols..(ri + 1) * cols];
                        dst.copy_from_slice(&data[r * cols..(r + 1) * cols]);
                        if let Some(sc) = scale {
                            for v in dst.iter_mut() {
                                *v = reference::ops::mul(*v, sc);
                            }
                        }
                    }
                }
            }
            PleBacking::Streamed(_) => {
                return Err(Error::Unsupported(
                    "Gemma 4 streamed PLE gather_tokens is not wired in this build".into(),
                ));
            }
            PleBacking::HostMap { data, offset, fmt, scale: tbl_scale, warm_done } => {
                let bytes = data.as_bytes();
                let rb = (cols / fmt.block_elems()) * fmt.block_bytes();
                let (off, fmt_v, sc_v) = (*offset, *fmt, scale.or(*tbl_scale));
                if !warm_done.load(Ordering::Relaxed) {
                    for &tok in tokens {
                        if let Some(r) = valid_row(tok) {
                            data.advise_willneed(off + r * rb, rb);
                        }
                    }
                }
                let threads = if total >= PAR_PLE_MIN_ROWS {
                    std::thread::available_parallelism()
                        .map_or(4, |p| p.get().clamp(1, PAR_PLE_MAX_THREADS))
                        .min(total)
                } else {
                    1
                };
                if threads <= 1 {
                    for (ri, &tok) in tokens.iter().enumerate() {
                        if let Some(r) = valid_row(tok) {
                            let s = &bytes[off + r * rb..off + (r + 1) * rb];
                            decode_mapped_row(&mut vals[ri * cols..(ri + 1) * cols], s, fmt_v, sc_v)?;
                        }
                    }
                } else {
                    let rows_per_chunk = total.div_ceil(threads).max(1);
                    std::thread::scope(|scope| -> Result<()> {
                        let mut handles = Vec::with_capacity(threads);
                        for (ci, out_chunk) in vals.chunks_mut(rows_per_chunk * cols).enumerate() {
                            let lo = ci * rows_per_chunk;
                            let toks = &tokens[lo..(lo + rows_per_chunk).min(total)];
                            handles.push(scope.spawn(move || -> Result<()> {
                                for (local_i, &tok) in toks.iter().enumerate() {
                                    if let Some(r) = valid_row(tok) {
                                        let s = &bytes[off + r * rb..off + (r + 1) * rb];
                                        decode_mapped_row(
                                            &mut out_chunk[local_i * cols..(local_i + 1) * cols],
                                            s,
                                            fmt_v,
                                            sc_v,
                                        )?;
                                    }
                                }
                                Ok(())
                            }));
                        }
                        let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
                        for j in joined {
                            j.map_err(|_| Error::Internal("PLE gather worker thread panicked".into()))??;
                        }
                        Ok(())
                    })?;
                }
            }
        }
        self.apply_host_overlay_to_tokens(tokens, &mut vals);
        upload_ple_f32(vals, &[total, cols], dt, dev)?.try_reshape(&[b, t, num_layers, d_ple])
    }

    fn hash_validated_rows(
        &self,
        prev: &[u32],
        tokens: &[u32],
        b: usize,
        cfg: &crate::qwen4::PleConfig,
    ) -> Result<(usize, Vec<usize>)> {
        if b == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(b) {
            return Err(Error::InvalidArgument(format!(
                "PleTable::gather: tokens len {} must be positive and divisible by batch {b}",
                tokens.len()
            )));
        }
        if cfg.head_dim != self.cols {
            return Err(Error::Format(format!("PLE head_dim {} != table cols {}", cfg.head_dim, self.cols)));
        }
        cfg.validate(self.rows)?;
        let t = tokens.len() / b;
        let row_ids = reference::qwen4::ple_ngram_rows(
            prev,
            tokens,
            b,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            cfg.eos_token_id,
            &cfg.layer_multipliers,
            &cfg.head_offsets,
            &cfg.head_vocab_sizes,
        );
        if let Some(&bad) = row_ids.iter().find(|&&r| r >= self.rows) {
            return Err(Error::Format(format!("PLE N-gram row {bad} >= table rows {}", self.rows)));
        }
        Ok((t, row_ids))
    }

    /// Submit an asynchronous step-entry prefetch on a streamed [`PleTable`] across Layers `0..l_ple`.
    /// Returns `Ok(None)` when the table is resident (`HostMap` / `Dense`).
    pub fn submit_step<'a>(
        &'a self,
        prev: &[u32],
        tokens: &[u32],
        b: usize,
        cfg: &crate::qwen4::PleConfig,
        dt: Dtype,
    ) -> Result<Option<PleStepTicket<'a>>> {
        let PleBacking::Streamed(m) = &self.backing else { return Ok(None) };
        let (t, row_ids) = self.hash_validated_rows(prev, tokens, b, cfg)?;
        let reqs: Vec<(u16, Option<u64>)> = row_ids.into_iter().map(|r| (0u16, Some(r as u64))).collect();
        let mut guard = m.lock().unwrap_or_else(PoisonError::into_inner);
        guard.submit_step(&reqs, b, t, cfg.n_heads() * self.cols, dt)?;
        Ok(Some(PleStepTicket(Some(guard))))
    }

    /// Hash N-grams and gather/dequantise `[B, T, H_ple * D_ple]` in `dt` on `dev`
    /// (`docs/FP_CONTRACT_QWEN4.md` §4.1–4.2).
    pub fn gather(
        &self,
        prev: &[u32],
        tokens: &[u32],
        b: usize,
        cfg: &crate::qwen4::PleConfig,
        dt: Dtype,
        dev: Device,
    ) -> Result<Array> {
        if let Some(tkt) = self.submit_step(prev, tokens, b, cfg, dt)? {
            return tkt.finish(dev);
        }
        let (t, row_ids) = self.hash_validated_rows(prev, tokens, b, cfg)?;
        self.gather_rows(&row_ids, dt, dev)?.try_reshape(&[b, t, cfg.n_heads() * self.cols])
    }

    pub(crate) fn gather_rows(&self, row_ids: &[usize], dt: Dtype, dev: Device) -> Result<Array> {
        if let Some(&row) = row_ids.iter().find(|&&row| row >= self.rows) {
            return Err(Error::Format(format!("PLE N-gram row {row} >= table rows {}", self.rows)));
        }
        let total = row_ids.len();
        let cols = self.cols;
        let n_elems = total
            .checked_mul(cols)
            .ok_or_else(|| Error::InvalidArgument("PLE gather size overflow".into()))?;
        let mut vals = vec![0.0f32; n_elems];
        match &self.backing {
            PleBacking::Dense(data) => {
                for (ri, &r) in row_ids.iter().enumerate() {
                    vals[ri * cols..(ri + 1) * cols].copy_from_slice(&data[r * cols..(r + 1) * cols]);
                }
            }
            PleBacking::Streamed(_) => {
                return Err(Error::Internal("streamed PLE handled by submit_step".into()));
            }
            PleBacking::HostMap { data, offset, fmt, scale, warm_done } => {
                let bytes = data.as_bytes();
                let rb = (cols / fmt.block_elems()) * fmt.block_bytes();
                let (off, fmt_v, sc_v) = (*offset, *fmt, *scale);
                if !warm_done.load(Ordering::Relaxed) {
                    for &r in row_ids {
                        data.advise_willneed(off + r * rb, rb);
                    }
                }
                let threads = if total >= PAR_PLE_MIN_ROWS {
                    std::thread::available_parallelism()
                        .map_or(4, |p| p.get().clamp(1, PAR_PLE_MAX_THREADS))
                        .min(total)
                } else {
                    1
                };
                if threads <= 1 {
                    for (ri, &r) in row_ids.iter().enumerate() {
                        let s = &bytes[off + r * rb..off + (r + 1) * rb];
                        decode_mapped_row(&mut vals[ri * cols..(ri + 1) * cols], s, fmt_v, sc_v)?;
                    }
                } else {
                    let rows_per_chunk = total.div_ceil(threads).max(1);
                    std::thread::scope(|scope| -> Result<()> {
                        let mut handles = Vec::with_capacity(threads);
                        for (ci, out_chunk) in vals.chunks_mut(rows_per_chunk * cols).enumerate() {
                            let lo = ci * rows_per_chunk;
                            let ids = &row_ids[lo..(lo + rows_per_chunk).min(total)];
                            handles.push(scope.spawn(move || -> Result<()> {
                                for (local_i, &r) in ids.iter().enumerate() {
                                    let s = &bytes[off + r * rb..off + (r + 1) * rb];
                                    decode_mapped_row(
                                        &mut out_chunk[local_i * cols..(local_i + 1) * cols],
                                        s,
                                        fmt_v,
                                        sc_v,
                                    )?;
                                }
                                Ok(())
                            }));
                        }
                        let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
                        for j in joined {
                            j.map_err(|_| Error::Internal("PLE gather worker thread panicked".into()))??;
                        }
                        Ok(())
                    })?;
                }
            }
        }
        self.apply_host_overlay_to_rows(row_ids, &mut vals);
        upload_ple_f32(vals, &[total, cols], dt, dev)
    }
}
