//! Zero-`mmap`, `F_NOCACHE`, 2-slot double-buffered safetensors streaming ring for WSP passes.
//!
//! Parses shard headers via [`crate::safetensors::parse_header_from_fd`] (zero `mmap`,
//! supporting `"F8_E8M0"` / `"F8_E4M3"`), opens ONE dedicated regular [`std::fs::File`] per shard
//! (never `try_clone()` an `mmap` fd), validates `checked_add(data_start, t.end) <= fstat.len()`
//! and `slot_bytes <= max_buffer_length()`, caps the idle Metal pool (`maybe_cap_wsp_metal_pool`),
//! clears prefill scratch (`clear_prefill_scratch_force`), enforces `effective_wired_limit`
//! preflight, allocates 2 `Unpooled` slots outside `POOL`, and recycles Slot `L % 2` ONLY after
//! `eval` + dropping all `Array` views + `Arc::into_inner` (`strong_count == 1`).

use crate::alloc::{self, Storage};
use crate::json::{self, Json};
use crate::preflight::{self, Facts, Level, Need};
use crate::safetensors::{TensorInfo, parse_header_from_fd};
use crate::wsp::atomic_io::read_bounded_file;
use crate::wsp::identity::MAX_W0_INDEX_BYTES;
use crate::wsp::{maybe_cap_wsp_metal_pool, metal_wired_headroom_bytes};
use crate::{Array, Device, Error, Result};
use kernels::metal::sys::fs::{FileStamp, file_stamp, path_file_stamp, read_exact_at};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

/// Alignment of each tensor slice inside a ring slot buffer (`>= 64 B`; buffers are `16 KiB` aligned).
pub const SLOT_TENSOR_ALIGN: usize = 64;
/// Number of alternating unpooled Metal slots (`L % 2` double buffering).
pub const RING_SLOTS: usize = 2;

/// Attempt to enable Darwin `F_NOCACHE` on a dedicated regular shard file handle.
/// On failure (including Linux `Err(Unsupported("F_NOCACHE is macOS-only"))`), returns
/// `(false, Some(warning))` with the pinned stderr warning string so callers warn once per run.
pub fn try_enable_wsp_nocache(file: &File, path: &Path) -> (bool, Option<String>) {
    match kernels::metal::sys::set_file_nocache(file, true) {
        Ok(()) => (true, None),
        Err(e) => {
            let reason = match e {
                Error::Io(m) | Error::Unsupported(m) => m,
                other => other.to_string(),
            };
            (false, Some(format!(
                "warning: wsp: F_NOCACHE unavailable for {} ({reason}); continuing with OS page cache",
                path.display()
            )))
        }
    }
}

/// Format the pinned truncated-read `Error::Io` string for a streamed shard.
pub fn truncated_read_error(path: &Path, offset: u64, len: usize) -> Error {
    Error::Io(format!("wsp: stream shard {}: truncated read at offset {offset} (expected {len} bytes)", path.display()))
}

/// Validate `slot_bytes <= max_bytes` with the pinned `Error::InvalidArgument` string.
pub fn check_slot_buffer_limit(slot_bytes: usize, max_bytes: usize) -> Result<()> {
    if slot_bytes > max_bytes {
        return Err(Error::InvalidArgument(format!(
            "wsp: ring slot size {slot_bytes} exceeds device max_buffer_length ({max_bytes})"
        )));
    }
    Ok(())
}

/// Enforce [`crate::preflight::assess`] wired-limit & physical-RAM preflight for a streaming ring.
pub fn check_stream_preflight(need: &Need, facts: &Facts, skip: bool) -> Result<()> {
    let report = preflight::assess(need, facts);
    match report.level {
        Level::Pass => Ok(()),
        Level::Warn => { eprint!("{}", preflight::render(&report)); Ok(()) }
        Level::Refuse if skip => { eprint!("{}", preflight::override_line(&report)); Ok(()) }
        Level::Refuse => {
            let rendered = preflight::render(&report);
            eprint!("{rendered}");
            Err(Error::Unsupported(rendered))
        }
    }
}

fn is_bad_shard_name(name: &str) -> bool {
    name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\')
        || name.contains('\0') || Path::new(name).is_absolute()
}

pub(crate) fn discover_shard_filenames(dir: &Path) -> Result<Vec<String>> {
    let index_path = dir.join("model.safetensors.index.json");
    let index = index_path.exists().then(|| read_bounded_file(&index_path, MAX_W0_INDEX_BYTES)).transpose()?;
    discover_shard_filenames_from_snapshot(dir, index.as_deref())
}

pub(super) fn discover_shard_filenames_from_snapshot(dir: &Path, index: Option<&[u8]>) -> Result<Vec<String>> {
    if !dir.is_dir() {
        return Err(Error::InvalidArgument(format!("{} is not a model directory", dir.display())));
    }
    if let Some(raw) = index {
        let j = json::parse_bytes(raw)?;
        let map_obj = j.get("weight_map").and_then(Json::as_object)
            .ok_or_else(|| Error::Format("index without weight_map".into()))?;
        let mut shards: Vec<String> = Vec::with_capacity(map_obj.len());
        for (_, fval) in map_obj {
            let fname = fval.as_str().ok_or_else(|| Error::Format("weight_map value".into()))?;
            if is_bad_shard_name(fname) {
                return Err(Error::Format(format!("weight_map file name {fname:?}")));
            }
            shards.push(fname.to_string());
        }
        shards.sort();
        shards.dedup();
        if !shards.is_empty() && shards.iter().all(|f| dir.join(f).is_file()) {
            return Ok(shards);
        }
    }
    if dir.join("model.safetensors").is_file() {
        return Ok(vec![String::from("model.safetensors")]);
    }
    let mut shards: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            let name = e.file_name().to_str()?.to_string();
            (name.ends_with(".safetensors") && p.is_file()).then_some(name)
        })
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(Error::InvalidArgument(format!("no .safetensors files in {}", dir.display())));
    }
    Ok(shards)
}

pub(super) fn same_file_stamp(a: &FileStamp, b: &FileStamp) -> bool {
    a == b
}

fn shard_changed(path: &Path) -> Error {
    Error::InvalidArgument(format!("wsp tune-loop: checkpoint shard changed: {}", path.display()))
}

struct OpenedShard { path: PathBuf, file: File, f_nocache: bool, file_len: u64, initial: FileStamp, metadata: Vec<(String, String)> }

/// Byte location and header metadata of one tensor inside a [`ShardCatalog`].
#[derive(Clone, Debug)]
pub struct CatalogTensor {
    pub shard_idx: usize,
    pub file_offset: u64,
    pub byte_len: usize,
    pub info: TensorInfo,
}

/// Zero-`mmap`, dedicated-fd catalog of all safetensors shards in a directory (or explicit list).
pub struct ShardCatalog {
    shards: Vec<OpenedShard>,
    tensors: BTreeMap<String, CatalogTensor>,
    first_nocache_warning: Option<String>,
}

impl ShardCatalog {
    /// Open all safetensors shards in `dir` with dedicated regular `File::open` handles and
    /// `F_NOCACHE` (warning at most once per run on stderr if unavailable).
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let names = discover_shard_filenames(dir)?;
        Self::open_paths(&names.into_iter().map(|n| dir.join(n)).collect::<Vec<_>>())
    }

    /// Open an explicit list of safetensors shard paths with zero `mmap`.
    pub fn open_paths(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(Error::InvalidArgument("wsp: stream catalog requires at least one shard".into()));
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = BTreeMap::new();
        let mut first_nocache_warning: Option<String> = None;

        for (shard_idx, path) in paths.iter().enumerate() {
            let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
            // Dedicated regular File::open (never try_clone() an mmap descriptor).
            let mut file = crate::filemap::open_file_nonblocking(path).map_err(io)?;
            let md = file.metadata().map_err(io)?;
            if !md.is_file() {
                return Err(Error::InvalidArgument(format!("{}: expected a regular shard file", path.display())));
            }
            let initial = file_stamp(&file).map_err(io)?;
            let file_len = md.len();
            let (data_start, infos, metadata) = parse_header_from_fd(&mut file, path)?;
            let data_start_u64 = u64::try_from(data_start)
                .map_err(|_| Error::Format(format!("{}: data_start overflows u64", path.display())))?;

            for info in infos {
                let end_u64 = u64::try_from(info.end)
                    .map_err(|_| Error::Format(format!("{}: tensor {:?} end overflows u64", path.display(), info.name)))?;
                let abs_end = data_start_u64.checked_add(end_u64)
                    .ok_or_else(|| Error::Format(format!("{}: tensor {:?} offset overflow", path.display(), info.name)))?;
                if abs_end > file_len {
                    return Err(Error::Format(format!(
                        "{}: tensor {:?} ends at {abs_end} past file length {file_len}", path.display(), info.name
                    )));
                }
                let begin_u64 = u64::try_from(info.begin)
                    .map_err(|_| Error::Format(format!("{}: tensor {:?} begin overflows u64", path.display(), info.name)))?;
                let file_offset = data_start_u64.checked_add(begin_u64)
                    .ok_or_else(|| Error::Format(format!("{}: tensor {:?} offset overflow", path.display(), info.name)))?;
                let byte_len = info.end.checked_sub(info.begin)
                    .ok_or_else(|| Error::Format(format!("{}: tensor {:?} invalid offsets", path.display(), info.name)))?;
                if tensors.contains_key(&info.name) {
                    return Err(Error::Format(format!("{}: duplicate tensor {:?} across shards", path.display(), info.name)));
                }
                tensors.insert(info.name.clone(), CatalogTensor { shard_idx, file_offset, byte_len, info });
            }

            let (f_nocache, warn) = try_enable_wsp_nocache(&file, path);
            if let Some(w) = warn && first_nocache_warning.is_none() {
                eprintln!("{w}");
                first_nocache_warning = Some(w);
            }
            shards.push(OpenedShard { path: path.clone(), file, f_nocache, file_len, initial, metadata });
        }

        Ok(Self { shards, tensors, first_nocache_warning })
    }

    pub(super) fn verify_paths_unchanged(&self) -> Result<()> {
        for shard in &self.shards {
            let current = path_file_stamp(&shard.path)
                .map_err(|e| Error::Io(format!("{}: {e}", shard.path.display())))?;
            if !same_file_stamp(&current, &shard.initial) {
                return Err(shard_changed(&shard.path));
            }
        }
        Ok(())
    }

    pub(super) fn verify_open_shards_unchanged(&self) -> Result<()> {
        for shard in &self.shards {
            let current = file_stamp(&shard.file)
                .map_err(|e| Error::Io(format!("{}: {e}", shard.path.display())))?;
            if !same_file_stamp(&current, &shard.initial) {
                return Err(shard_changed(&shard.path));
            }
        }
        Ok(())
    }

    pub(super) fn shard_file(&self, shard_idx: usize) -> &File {
        &self.shards[shard_idx].file
    }

    pub(super) fn shard_metadata(&self, i: usize) -> &[(String, String)] {
        &self.shards[i].metadata
    }

    pub(super) fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let ct = self.get(name).ok_or_else(|| Error::Format(format!("wsp: missing tensor {name:?}")))?;
        let shard = &self.shards[ct.shard_idx];
        let mut buf = vec![0; ct.byte_len];
        read_exact_at(&shard.file, &mut buf, ct.file_offset).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                truncated_read_error(&shard.path, ct.file_offset, ct.byte_len)
            } else {
                Error::Io(format!("{}: {e}", shard.path.display()))
            }
        })?;
        Ok(buf)
    }

    pub fn shard_count(&self) -> usize { self.shards.len() }
    pub fn shard_path(&self, shard_idx: usize) -> Option<&Path> { self.shards.get(shard_idx).map(|s| s.path.as_path()) }
    pub fn shard_f_nocache(&self, shard_idx: usize) -> Option<bool> { self.shards.get(shard_idx).map(|s| s.f_nocache) }
    pub fn shard_file_len(&self, shard_idx: usize) -> Option<u64> { self.shards.get(shard_idx).map(|s| s.file_len) }
    pub fn first_nocache_warning(&self) -> Option<&str> { self.first_nocache_warning.as_deref() }
    pub fn get(&self, name: &str) -> Option<&CatalogTensor> { self.tensors.get(name) }
    pub fn contains(&self, name: &str) -> bool { self.tensors.contains_key(name) }
    pub fn names(&self) -> impl Iterator<Item = &str> { self.tensors.keys().map(String::as_str) }

    /// Build a 64-byte-aligned [`LayerLoadPlan`] for the named tensors.
    pub fn plan_layer(&self, layer_idx: usize, names: &[String]) -> Result<LayerLoadPlan> {
        let mut planned = Vec::with_capacity(names.len());
        let mut cursor = 0usize;
        for name in names {
            let ct = self.tensors.get(name)
                .ok_or_else(|| Error::InvalidArgument(format!("wsp: stream catalog missing tensor {name:?}")))?;
            let dst_offset = cursor.checked_add(SLOT_TENSOR_ALIGN - 1)
                .map(|v| v & !(SLOT_TENSOR_ALIGN - 1))
                .ok_or_else(|| Error::InvalidArgument("wsp: layer slot byte offset overflow".into()))?;
            let next = dst_offset.checked_add(ct.byte_len)
                .ok_or_else(|| Error::InvalidArgument("wsp: layer slot byte size overflow".into()))?;
            planned.push(PlannedSlotTensor {
                name: name.clone(), shard_idx: ct.shard_idx, file_offset: ct.file_offset,
                dst_offset, byte_len: ct.byte_len, info: ct.info.clone(),
            });
            cursor = next;
        }
        Ok(LayerLoadPlan { layer_idx, tensors: planned, total_bytes: cursor })
    }

    /// Read a single tensor directly into a fresh unpooled `Array` via `pread` (zero `mmap`).
    pub fn read_array_unmapped(&self, name: &str, device: Device) -> Result<Array> {
        let ct = self.tensors.get(name)
            .ok_or_else(|| Error::InvalidArgument(format!("wsp: stream catalog missing tensor {name:?}")))?;
        let dt = ct.info.rustymetal_dtype()
            .ok_or_else(|| Error::Unsupported(format!("tensor {name:?} has unsupported dtype {}", ct.info.dtype)))?;
        let shard = &self.shards[ct.shard_idx];
        let mut storage = Storage::alloc_unpooled(ct.byte_len.max(1))?;
        storage.read_exact_from_file_at(0, &shard.file, ct.file_offset, ct.byte_len)
            .map_err(|e| map_pread_error(e, &shard.path, ct.file_offset, ct.byte_len))?;
        Array::from_storage(Arc::new(storage), dt, &ct.info.shape, 0, device)
    }
}

/// One tensor scheduled to be read into a ring slot at 64-byte-aligned `dst_offset`.
#[derive(Clone, Debug)]
pub struct PlannedSlotTensor {
    pub name: String,
    pub shard_idx: usize,
    pub file_offset: u64,
    pub dst_offset: usize,
    pub byte_len: usize,
    pub info: TensorInfo,
}

/// All tensors belonging to one streamed layer (or group) packed into one ring slot.
#[derive(Clone, Debug)]
pub struct LayerLoadPlan {
    pub layer_idx: usize,
    pub tensors: Vec<PlannedSlotTensor>,
    pub total_bytes: usize,
}

/// Configuration for [`StreamRing::open`].
#[derive(Clone, Debug)]
pub struct StreamRingConfig {
    pub device: Device,
    pub slot_bytes: usize,
    pub extra_resident_bytes: u64,
    pub activation_bytes: u64,
    pub skip_preflight: bool,
    pub preflight_facts: Option<Facts>,
    pub max_buffer_limit: Option<usize>,
}

impl StreamRingConfig {
    pub fn new(device: Device, slot_bytes: usize) -> Self {
        Self {
            device, slot_bytes, extra_resident_bytes: 0, activation_bytes: 0,
            skip_preflight: false, preflight_facts: None, max_buffer_limit: None,
        }
    }
}

fn map_pread_error(err: Error, path: &Path, offset: u64, len: usize) -> Error {
    match err {
        Error::Io(ref msg) if msg.starts_with("unexpected EOF") => truncated_read_error(path, offset, len),
        Error::Io(msg) => Error::Io(format!("wsp: stream shard {}: {msg}", path.display())),
        other => other,
    }
}

/// One loaded ring slot leased to the consumer until all [`Array`] views are dropped and
/// [`StreamRing::recycle`] reclaims the unique `Storage` via `Arc::into_inner`.
pub struct RingLease {
    slot_id: usize,
    plan: LayerLoadPlan,
    index: BTreeMap<String, usize>,
    storage: Arc<Storage>,
    device: Device,
    spine_formats: Option<Arc<BTreeMap<String, super::tune_loop_quant::Format>>>,
}

impl RingLease {
    pub fn slot_id(&self) -> usize { self.slot_id }
    pub fn layer_idx(&self) -> usize { self.plan.layer_idx }
    pub fn contains(&self, name: &str) -> bool { self.index.contains_key(name) }
    pub fn info(&self, name: &str) -> Option<&TensorInfo> { self.index.get(name).map(|&i| &self.plan.tensors[i].info) }
    pub fn storage_strong_count(&self) -> usize { Arc::strong_count(&self.storage) }

    pub(super) fn set_spine_formats(&mut self, formats: &Arc<BTreeMap<String, super::tune_loop_quant::Format>>) {
        self.spine_formats = Some(Arc::clone(formats));
    }

    /// Zero-copy [`Array`] view into this slot's unpooled Metal `Storage` (aligned to 64 B).
    pub fn array(&self, name: &str) -> Result<Array> {
        let &i = self.index.get(name).ok_or_else(|| {
            Error::InvalidArgument(format!("wsp: ring slot {} (layer {}) has no tensor {name:?}", self.slot_id, self.plan.layer_idx))
        })?;
        let t = &self.plan.tensors[i];
        if let Some(format) = self.spine_formats.as_ref().and_then(|f| f.get(name)) {
            return format.decode_lease(self, name, &t.info.shape, self.device);
        }
        let dt = t.info.rustymetal_dtype()
            .ok_or_else(|| Error::Unsupported(format!("tensor {name:?} has unsupported dtype {}", t.info.dtype)))?;
        if !t.dst_offset.is_multiple_of(dt.size()) {
            return Err(Error::Internal(format!("wsp: unaligned ring tensor {name:?} offset {} for {:?}", t.dst_offset, dt)));
        }
        Array::from_storage(Arc::clone(&self.storage), dt, &t.info.shape, t.dst_offset / dt.size(), self.device)
    }

    /// Copy raw payload bytes of `name` out of the slot buffer (for `F8_E4M3`, `F8_E8M0`, `U8`, etc.).
    pub fn raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let &i = self.index.get(name).ok_or_else(|| {
            Error::InvalidArgument(format!("wsp: ring slot {} (layer {}) has no tensor {name:?}", self.slot_id, self.plan.layer_idx))
        })?;
        let t = &self.plan.tensors[i];
        self.storage.buffer().to_vec::<u8>(t.dst_offset, t.byte_len)
    }
}

struct LoadedSlot { slot_id: usize, plan: LayerLoadPlan, storage: Storage }

struct RingShared {
    shutdown: bool,
    worker_alive: bool,
    worker_panicked: bool,
    in_progress: bool,
    panic_on_layer: Option<usize>,
    pending_jobs: VecDeque<LayerLoadPlan>,
    free_slots: VecDeque<(usize, Storage)>,
    ready: VecDeque<Result<LoadedSlot>>,
}

struct WorkerExitGuard<'a>(&'a (Mutex<RingShared>, Condvar, Condvar));
impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        st.worker_alive = false;
        if std::thread::panicking() { st.worker_panicked = true; }
        self.0.2.notify_all();
    }
}

struct JobPanicGuard<'a> { shared: &'a (Mutex<RingShared>, Condvar, Condvar), armed: bool }
impl Drop for JobPanicGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.worker_panicked = true;
            st.in_progress = false;
            st.pending_jobs.clear();
            self.shared.2.notify_all();
        }
    }
}

/// 2-slot `F_NOCACHE` double-buffered streaming ring with dedicated background `pread` worker.
pub struct StreamRing {
    catalog: Arc<ShardCatalog>,
    device: Device,
    slot_bytes: usize,
    shared: Arc<(Mutex<RingShared>, Condvar, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl StreamRing {
    /// Enforce buffer limit, cap Metal pool + clear prefill scratch, run wired-limit preflight,
    /// allocate 2 `Unpooled` slots outside `POOL`, and start the background `pread` worker.
    pub fn open(catalog: Arc<ShardCatalog>, cfg: StreamRingConfig) -> Result<Self> {
        Self::check_config(&cfg)?;
        Self::open_checked(catalog, cfg)
    }

    pub(super) fn check_config(cfg: &StreamRingConfig) -> Result<()> {
        let slot_bytes = cfg.slot_bytes.max(1);
        let max_bytes = match cfg.max_buffer_limit {
            Some(m) => m,
            None => crate::context()?.max_buffer_length,
        };
        check_slot_buffer_limit(slot_bytes, max_bytes)?;

        if let Some(warn) = maybe_cap_wsp_metal_pool(metal_wired_headroom_bytes(), cfg.device) {
            eprintln!("{warn}");
        }
        alloc::clear_prefill_scratch_force();

        let slot_bucket = alloc::bucket(slot_bytes);
        if cfg.max_buffer_limit.is_none() {
            check_slot_buffer_limit(slot_bucket, max_bytes)?;
        }

        let need = Need {
            base_weight_bytes: cfg.extra_resident_bytes.saturating_add((RING_SLOTS as u64).saturating_mul(slot_bucket as u64)),
            trainable_state_bytes: 0,
            activation_bytes: cfg.activation_bytes,
            pool_bytes: alloc::max_cached_bytes() as u64,
        };
        let facts = match &cfg.preflight_facts {
            Some(f) => f.clone(),
            None if cfg.device == Device::Cpu => preflight::probe_cpu(),
            None => preflight::probe(),
        };
        check_stream_preflight(&need, &facts, cfg.skip_preflight)
    }

    pub(super) fn open_checked(catalog: Arc<ShardCatalog>, cfg: StreamRingConfig) -> Result<Self> {
        let slot_bytes = cfg.slot_bytes.max(1);
        let mut free_slots = VecDeque::with_capacity(RING_SLOTS);
        for slot_id in 0..RING_SLOTS {
            free_slots.push_back((slot_id, Storage::alloc_unpooled(slot_bytes)?));
        }

        let shared = Arc::new((
            Mutex::new(RingShared {
                shutdown: false, worker_alive: true, worker_panicked: false, in_progress: false,
                panic_on_layer: None, pending_jobs: VecDeque::new(), free_slots, ready: VecDeque::new(),
            }),
            Condvar::new(),
            Condvar::new(),
        ));

        let (sh, cat) = (Arc::clone(&shared), Arc::clone(&catalog));
        let handle = std::thread::Builder::new()
            .name("rmx-wsp-ring".to_string())
            .spawn(move || {
                let _exit = WorkerExitGuard(&sh);
                loop {
                    let (plan, slot_id, mut storage, panic_now) = {
                        let mut st = sh.0.lock().unwrap_or_else(PoisonError::into_inner);
                        while !st.shutdown && (st.pending_jobs.is_empty() || st.free_slots.is_empty()) {
                            st = sh.1.wait(st).unwrap_or_else(PoisonError::into_inner);
                        }
                        if st.shutdown { return; }
                        let Some(plan) = st.pending_jobs.pop_front() else { continue };
                        let Some((slot_id, storage)) = st.free_slots.pop_front() else {
                            st.pending_jobs.push_front(plan);
                            continue;
                        };
                        let panic_now = st.panic_on_layer == Some(plan.layer_idx);
                        st.in_progress = true;
                        (plan, slot_id, storage, panic_now)
                    };
                    let mut jg = JobPanicGuard { shared: &sh, armed: true };
                    if panic_now {
                        drop(storage);
                        panic!("injected wsp stream ring worker panic on layer {}", plan.layer_idx);
                    }
                    let mut load_err: Option<Error> = None;
                    for t in &plan.tensors {
                        let Some(shard) = cat.shards.get(t.shard_idx) else {
                            load_err = Some(Error::InvalidArgument(format!(
                                "wsp: layer {} tensor {:?} shard_idx {} out of range ({})",
                                plan.layer_idx,
                                t.name,
                                t.shard_idx,
                                cat.shards.len()
                            )));
                            break;
                        };
                        if let Err(e) = storage.read_exact_from_file_at(t.dst_offset, &shard.file, t.file_offset, t.byte_len) {
                            load_err = Some(map_pread_error(e, &shard.path, t.file_offset, t.byte_len));
                            break;
                        }
                    }
                    let mut st = sh.0.lock().unwrap_or_else(PoisonError::into_inner);
                    st.in_progress = false;
                    jg.armed = false;
                    match load_err {
                        None => st.ready.push_back(Ok(LoadedSlot { slot_id, plan, storage })),
                        Some(err) => {
                            st.free_slots.push_back((slot_id, storage));
                            st.ready.push_back(Err(err));
                        }
                    }
                    sh.2.notify_all();
                }
            })
            .map_err(|e| Error::Io(format!("wsp: spawn stream ring worker: {e}")))?;

        Ok(Self { catalog, device: cfg.device, slot_bytes, shared, worker: Some(handle) })
    }

    pub fn catalog(&self) -> &Arc<ShardCatalog> { &self.catalog }
    pub fn slot_bytes(&self) -> usize { self.slot_bytes }

    #[doc(hidden)]
    pub fn inject_worker_panic_on_layer(&mut self, layer_idx: usize) {
        self.shared.0.lock().unwrap_or_else(PoisonError::into_inner).panic_on_layer = Some(layer_idx);
    }

    pub fn submit(&mut self, plan: LayerLoadPlan) -> Result<()> {
        if plan.total_bytes > self.slot_bytes {
            return Err(Error::InvalidArgument(format!(
                "wsp: layer {} requires {} bytes, exceeding ring slot capacity {}",
                plan.layer_idx, plan.total_bytes, self.slot_bytes
            )));
        }
        let n_shards = self.catalog.shard_count();
        for t in &plan.tensors {
            if t.shard_idx >= n_shards {
                return Err(Error::InvalidArgument(format!(
                    "wsp: layer {} tensor {:?} shard_idx {} out of range ({n_shards})",
                    plan.layer_idx, t.name, t.shard_idx
                )));
            }
            if t.dst_offset.checked_add(t.byte_len).is_none_or(|end| end > self.slot_bytes) {
                return Err(Error::InvalidArgument(format!(
                    "wsp: layer {} tensor {:?} range [{}, +{}) exceeds ring slot capacity {}",
                    plan.layer_idx, t.name, t.dst_offset, t.byte_len, self.slot_bytes
                )));
            }
            if t.file_offset.checked_add(t.byte_len as u64).is_none() {
                return Err(Error::InvalidArgument(format!(
                    "wsp: layer {} tensor {:?} file offset {} + {} overflows u64",
                    plan.layer_idx, t.name, t.file_offset, t.byte_len
                )));
            }
        }
        let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        if st.worker_panicked || !st.worker_alive {
            return Err(Error::Internal("wsp: stream ring worker panicked".into()));
        }
        st.pending_jobs.push_back(plan);
        self.shared.1.notify_all();
        Ok(())
    }

    pub fn acquire(&mut self) -> Result<RingLease> {
        let loaded = {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(item) = st.ready.pop_front() { break item; }
                if st.worker_panicked || !st.worker_alive {
                    return Err(Error::Internal("wsp: stream ring worker panicked".into()));
                }
                if !st.in_progress && st.pending_jobs.is_empty() {
                    return Err(Error::InvalidArgument("wsp: stream ring acquire called with no submitted layers".into()));
                }
                st = self.shared.2.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
        }?;
        let index = loaded.plan.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(RingLease { slot_id: loaded.slot_id, plan: loaded.plan, index, storage: Arc::new(loaded.storage), device: self.device, spine_formats: None })
    }

    /// Recycle `lease` ONLY after all [`Array`] views and GPU references have dropped (`Arc::into_inner`).
    pub fn recycle(&mut self, lease: RingLease) -> Result<()> {
        let slot_id = lease.slot_id;
        let storage = Arc::into_inner(lease.storage).ok_or_else(|| {
            Error::Internal(format!(
                "wsp: cannot recycle ring slot {slot_id} (layer {}) while Array views or GPU references remain alive",
                lease.plan.layer_idx
            ))
        })?;
        let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        st.free_slots.push_back((slot_id, storage));
        self.shared.1.notify_all();
        Ok(())
    }

    /// Evaluate `eval_roots` (`commit_and_wait`) and then recycle `lease` via [`Self::recycle`].
    pub fn recycle_after_eval(&mut self, lease: RingLease, eval_roots: &[&Array]) -> Result<()> {
        if !eval_roots.is_empty() { crate::eval(eval_roots)?; }
        self.recycle(lease)
    }
}

impl Drop for StreamRing {
    fn drop(&mut self) {
        {
            let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            st.shutdown = true;
            st.pending_jobs.clear();
            self.shared.1.notify_all();
        }
        if let Some(h) = self.worker.take() { let _ = h.join(); }
        let mut st = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        st.ready.clear();
        st.free_slots.clear();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn nocache_warning_and_slot_and_wired_limit_strings_exact() {
        #[cfg(unix)]
        {
            let (reader, _writer) = std::io::pipe().unwrap();
            let pipe_file = File::from(std::os::fd::OwnedFd::from(reader));
            let (ok, warn) = try_enable_wsp_nocache(&pipe_file, Path::new("/tmp/shard-00001.safetensors"));
            assert!(!ok);
            let msg = warn.expect("expected warning on pipe fd");
            assert!(
                msg.starts_with("warning: wsp: F_NOCACHE unavailable for /tmp/shard-00001.safetensors (")
                    && msg.ends_with("); continuing with OS page cache"),
                "unexpected F_NOCACHE warning: {msg}"
            );
        }

        let slot_err = check_slot_buffer_limit(5_000_000_000, 4_294_967_296).unwrap_err();
        assert_eq!(
            slot_err.to_string(),
            "invalid argument: wsp: ring slot size 5000000000 exceeds device max_buffer_length (4294967296)"
        );

        let trunc = truncated_read_error(Path::new("/tmp/s.safetensors"), 128, 4096);
        assert_eq!(
            trunc.to_string(),
            "I/O error: wsp: stream shard /tmp/s.safetensors: truncated read at offset 128 (expected 4096 bytes)"
        );

        let facts = Facts {
            gpu: "Apple M3 Ultra".into(), recommended_working_set: 64u64 << 30,
            physical_memory: Some(96u64 << 30), wired_limit_mb: Some(0), wired_limit_bytes: None,
            reclaimable_bytes: Some(80u64 << 30), gpu_processes: Vec::new(), peer_scan_restricted: false, cpu: false,
        };
        let need = Need { base_weight_bytes: 76u64 << 30, trainable_state_bytes: 0, activation_bytes: 0, pool_bytes: 512u64 << 20 };
        let err = check_stream_preflight(&need, &facts, false).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("preflight: REFUSED:"), "missing REFUSED: {text}");
        assert!(text.contains("sudo sysctl iogpu.wired_limit_mb=86016"), "missing wired_limit_mb=86016: {text}");
    }
}
