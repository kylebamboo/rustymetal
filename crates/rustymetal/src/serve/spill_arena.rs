//! Two-tier (unwired host + 1 MiB-aligned `F_NOCACHE` NVMe slab) KV page spill arena,
//! zero-re-rotation `SealedTq4 -> TqK4V2` transcoding, deterministic step-barrier async prefetch,
//! and `X-RustyMetal-Kv-Spill` request telemetry (`docs/fp-contract/kvcache.md`).

use crate::kvcache::tq4::paged_sealed::lru_dual::{DEFAULT_KAPPA, DualLruConfig, DualStepDecision, PagePinTable, SeqDualLru};
use crate::kvcache::tq4::paged_sealed::seal_tx::RawSealedPage;
use crate::{Error, Result};
use reference::fp::{CANONICAL_NAN_F16, f16_to_f32, f32_to_f16};
use reference::ops::{add, div, mul};
use reference::tq4::{CodeWidth, QS_WORDS_PER_BLOCK, lut_c};
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

pub const SLAB_ALIGN_BYTES: usize = 1024 * 1024;
pub const SLAB_FILE_BYTES: usize = 16 * SLAB_ALIGN_BYTES;
pub const MAX_OPEN_SLAB_FDS: usize = 32;
const RECORD_MAGIC: u32 = 0x5258_5350;
const RECORD_HDR_BYTES: usize = 16;
const T2_THRESH_BITS: u32 = 0x3df9_de36;
const C2_POS_BITS: [u32; 2] = [0x3d67_7c23, 0x3e3f_ff2d];
static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSpillConfig {
    pub spill_dir: Option<PathBuf>,
    pub gpu_pages: Option<usize>,
    pub kappa: usize,
    pub deterministic: bool,
    pub transcode_v2b: bool,
    pub explicit: bool,
}

impl Default for KvSpillConfig {
    fn default() -> Self {
        Self { spill_dir: None, gpu_pages: None, kappa: DEFAULT_KAPPA, deterministic: true, transcode_v2b: true, explicit: false }
    }
}

impl KvSpillConfig {
    pub fn enabled(&self) -> bool { self.spill_dir.is_some() || self.gpu_pages.is_some() }

    pub fn validate(&self, paged_kv: bool, sealed_fast_gpu: bool) -> Result<()> {
        if self.spill_dir.as_ref().is_some_and(|d| d.as_os_str().is_empty()) {
            return Err(Error::InvalidArgument("--kv-spill-dir must not be empty".into()));
        }
        if self.gpu_pages == Some(0) { return Err(Error::InvalidArgument("--kv-gpu-pages must be >= 1".into())); }
        if self.kappa == 0 { return Err(Error::InvalidArgument("--kv-spill-kappa must be >= 1".into())); }
        if (self.enabled() || self.explicit) && (!paged_kv || !sealed_fast_gpu) {
            return Err(Error::InvalidArgument(
                "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV quantization (tq4, tq-k4v2, or tq-k3v2 on Fast GPU)".into(),
            ));
        }
        if self.explicit && !self.enabled() {
            return Err(Error::InvalidArgument(
                "KV spill modifiers (--kv-spill-kappa, --[no-]spill-deterministic, --[no-]kv-spill-transcode-v2b) require --kv-spill-dir or --kv-gpu-pages".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn scope_and_register_dir(
        &mut self,
        alias: &str,
        own_spill_dir: bool,
        base_has_dir: bool,
        seen: &mut std::collections::HashSet<PathBuf>,
        idx: usize,
    ) -> Result<()> {
        if !own_spill_dir && base_has_dir
            && let Some(dir) = &mut self.spill_dir
            && !dir.as_os_str().is_empty()
        {
            *dir = dir.join(alias);
        }
        if let Some(dir) = &self.spill_dir
            && !dir.as_os_str().is_empty()
            && !seen.insert(dir.clone())
        {
            return Err(Error::InvalidArgument(format!(
                "models[{idx}]: duplicate kv_spill_dir {dir:?} across models"
            )));
        }
        Ok(())
    }
}

pub use super::ctx_shift::{RequestSpillState, SpillTelemetry};

/// One `(global_layer_idx, page_id)` sealed 64-token payload (`72*D*H` B hot `K4V4`, `56*D*H` B cold `K4V2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedPagePayload {
    pub k_plane: Vec<u8>,
    pub v_qs: Vec<u32>,
    pub v_meta: Vec<u16>,
    pub v_mean: Vec<u16>,
    pub v_width: CodeWidth,
    pub head_dim: usize,
    pub heads: usize,
    pub is_keqv_shared: bool,
}

impl From<RawSealedPage> for SealedPagePayload {
    fn from(p: RawSealedPage) -> Self {
        Self {
            k_plane: p.k_plane, v_qs: p.v_qs, v_meta: p.v_meta, v_mean: p.v_mean,
            v_width: p.v_width, head_dim: p.head_dim, heads: p.heads, is_keqv_shared: p.is_keqv_shared,
        }
    }
}

impl SealedPagePayload {
    pub fn byte_len(&self) -> usize { self.k_plane.len() + self.v_qs.len() * 4 + self.v_meta.len() * 2 + self.v_mean.len() * 2 }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        out.extend_from_slice(&self.k_plane);
        for &w in &self.v_qs { out.extend_from_slice(&w.to_le_bytes()); }
        for &m in &self.v_meta { out.extend_from_slice(&m.to_le_bytes()); }
        for &m in &self.v_mean { out.extend_from_slice(&m.to_le_bytes()); }
        out
    }
}

/// Zero-re-rotation `SealedTq4` (`72*D`) -> `TqK4V2` (`56*D`) down-tiering on already-rotated `V` residuals.
pub fn transcode_v4_to_v2(page: &SealedPagePayload) -> Result<SealedPagePayload> {
    if page.is_keqv_shared || page.v_width != CodeWidth::Four { return Ok(page.clone()); }
    let blocks = page.v_meta.len();
    let expected_qs = blocks.checked_mul(QS_WORDS_PER_BLOCK)
        .ok_or_else(|| Error::InvalidArgument("transcode_v4_to_v2: v_meta length overflow".into()))?;
    if page.v_qs.len() != expected_qs {
        return Err(Error::InvalidArgument(format!(
            "transcode_v4_to_v2: v_qs len {} != v_meta.len() * {} ({expected_qs})",
            page.v_qs.len(), QS_WORDS_PER_BLOCK
        )));
    }
    let thresh = f32::from_bits(T2_THRESH_BITS);
    let (mut v2_qs, mut v2_meta) = (Vec::with_capacity(blocks * 4), Vec::with_capacity(blocks));
    for blk in 0..blocks {
        let (sigma4, s4) = (page.v_meta[blk], f16_to_f32(page.v_meta[blk]));
        if sigma4 == 0x0000 || sigma4 == 0x8000 || !s4.is_finite() {
            v2_qs.extend_from_slice(&[0u32; 4]);
            v2_meta.push(if sigma4 == 0x0000 || sigma4 == 0x8000 { 0x0000 } else { CANONICAL_NAN_F16 });
            continue;
        }
        let mut w4 = [0u32; QS_WORDS_PER_BLOCK];
        w4.copy_from_slice(&page.v_qs[blk * QS_WORDS_PER_BLOCK..(blk + 1) * QS_WORDS_PER_BLOCK]);
        let codes4 = CodeWidth::Four.unpack(&w4);
        let (mut codes2, mut num, mut den) = ([0u32; 64], 0.0f32, 0.0f32);
        for (i, slot) in codes2.iter_mut().enumerate() {
            let c4 = lut_c(codes4[i] as usize);
            let bin = usize::from(f32::from_bits(c4.to_bits() & 0x7fff_ffff) >= thresh);
            let q2 = if c4 < 0.0 { (1 - bin) as u32 } else { (2 + bin) as u32 };
            *slot = q2;
            let c2 = if q2 >= 2 { f32::from_bits(C2_POS_BITS[q2 as usize - 2]) }
                else { f32::from_bits(C2_POS_BITS[1 - q2 as usize] ^ 0x8000_0000) };
            num = add(num, mul(c4, c2));
            den = add(den, mul(c2, c2));
        }
        let (packed, sigma2) = (CodeWidth::Two.pack(&codes2), f32_to_f16(mul(s4, div(num, den))));
        let s2 = f16_to_f32(sigma2);
        if !s2.is_finite() || s2 == 0.0 {
            v2_qs.extend_from_slice(&[0u32; 4]);
            v2_meta.push(if s2 == 0.0 { 0x0000 } else { CANONICAL_NAN_F16 });
        } else {
            v2_qs.extend_from_slice(&packed[..4]);
            v2_meta.push(sigma2);
        }
    }
    Ok(SealedPagePayload {
        k_plane: page.k_plane.clone(), v_qs: v2_qs, v_meta: v2_meta, v_mean: page.v_mean.clone(),
        v_width: CodeWidth::Two, head_dim: page.head_dim, heads: page.heads, is_keqv_shared: false,
    })
}

#[derive(Clone, Debug)]
pub struct StagedPage { pub layer: usize, pub page_id: u32, pub generation: u32, pub v_width: CodeWidth, pub payload: Vec<u8> }
struct SlabFile { path: PathBuf, file: Option<Arc<File>>, cursor: usize, live_entries: usize }
enum Location { Host(Box<[u8]>), Nvme { slab_id: u64, offset: u64, len: usize } }
struct Entry { generation: u32, v_width: CodeWidth, loc: Location }
type PrefetchKey = (Option<usize>, u64);
struct PrefetchJob { stream: Option<usize>, step_id: u64, reqs: Vec<(usize, u32, u32)> }
enum ReadPlan { Host(CodeWidth, Vec<u8>), Nvme(CodeWidth, Arc<File>, u64, usize) }
#[derive(Default)]
struct StagingState {
    completed_steps: HashMap<PrefetchKey, Vec<StagedPage>>,
    in_flight: HashMap<PrefetchKey, usize>,
    retired_step: HashMap<Option<usize>, u64>,
    shutting_down: bool,
}

impl StagingState {
    fn should_discard(&self, (stream, step_id): PrefetchKey) -> bool {
        self.shutting_down || self.retired_step.get(&stream).is_some_and(|&r| step_id <= r)
    }

    fn advance_watermark(&mut self, stream: Option<usize>, step_id: u64) {
        let retired = self.retired_step.entry(stream).or_insert(step_id);
        *retired = (*retired).max(step_id);
    }

    fn finish_job(&mut self, key: PrefetchKey) {
        if let Some(rem) = self.in_flight.get_mut(&key) {
            *rem = rem.saturating_sub(1);
            if *rem == 0 {
                self.in_flight.remove(&key);
            }
        }
    }
}

struct ArenaInner {
    arena_id: u64, spill_dir: Option<PathBuf>, transcode_v2b: bool, deterministic: bool,
    entries: HashMap<(usize, u32), Entry>, generations: HashMap<u32, u32>,
    slabs: HashMap<u64, SlabFile>, active_slab: Option<u64>, next_slab_id: u64, live_bytes: usize,
    open_fds: VecDeque<u64>, retired_fds: Vec<Weak<File>>,
    slab_file_bytes: usize,
}

impl ArenaInner {
    fn reclaim_slab(&mut self, slab_id: u64) {
        if self.active_slab == Some(slab_id) { self.active_slab = None; }
        if let Some(s) = self.slabs.remove(&slab_id) {
            self.open_fds.retain(|&id| id != slab_id);
            if let Some(file) = s.file && Arc::strong_count(&file) > 1 {
                self.retired_fds.push(Arc::downgrade(&file));
            }
            let _ = std::fs::remove_file(&s.path);
        }
    }

    fn slab_fd(&mut self, id: u64, create: bool) -> Result<Arc<File>> {
        self.retired_fds.retain(|file| file.strong_count() > 0);
        if self.slabs.get(&id).is_some_and(|s| s.file.is_none()) {
            if self.open_fds.len() + self.retired_fds.len() == MAX_OPEN_SLAB_FDS {
                // One reader and one writer can lease descriptors at a time.
                let lru = self.open_fds.iter().copied().find(|id| {
                    self.slabs.get(id).and_then(|s| s.file.as_ref())
                        .is_some_and(|f| Arc::strong_count(f) == 1)
                }).ok_or_else(|| Error::Internal("kv spill descriptor cache exhausted".into()))?;
                self.open_fds.retain(|&id| id != lru);
                if let Some(s) = self.slabs.get_mut(&lru) { s.file = None; }
            }
            let s = self.slabs.get_mut(&id).ok_or_else(|| Error::Internal("missing active slab".into()))?;
            let action = if create { "create" } else { "open" };
            let file = OpenOptions::new().read(true).write(true).create_new(create).open(&s.path)
                .map_err(|e| Error::Io(format!("{action} slab {}: {e}", s.path.display())))?;
            let _ = kernels::metal::sys::set_file_nocache(&file, true);
            s.file = Some(Arc::new(file));
        }
        let file = self.slabs.get(&id).and_then(|s| s.file.clone())
            .ok_or_else(|| Error::Internal("missing active slab".into()))?;
        self.open_fds.retain(|&open| open != id);
        self.open_fds.push_back(id);
        Ok(file)
    }

    fn open_new_slab(&mut self) -> Result<u64> {
        let dir = self.spill_dir.as_ref().ok_or_else(|| Error::Internal("missing spill_dir".into()))?;
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("kv spill dir {}: {e}", dir.display())))?;
        let id = self.next_slab_id;
        self.next_slab_id = self.next_slab_id.wrapping_add(1);
        let path = dir.join(format!("kv_spill_slab_p{}_a{}_{id:06}.bin", std::process::id(), self.arena_id));
        self.slabs.insert(id, SlabFile { path, file: None, cursor: 0, live_entries: 0 });
        if let Err(e) = self.slab_fd(id, true) {
            self.slabs.remove(&id);
            return Err(e);
        }
        self.active_slab = Some(id);
        Ok(id)
    }

    fn release_record(&mut self, slab_id: u64) {
        if let Some(s) = self.slabs.get_mut(&slab_id) {
            s.live_entries -= 1;
            if s.live_entries == 0 { self.reclaim_slab(slab_id); }
        }
    }

    fn remove_entry(&mut self, key: (usize, u32)) {
        let Some(old) = self.entries.remove(&key) else { return };
        match old.loc {
            Location::Host(b) => self.live_bytes = self.live_bytes.saturating_sub(b.len()),
            Location::Nvme { slab_id, len, .. } => {
                self.live_bytes = self.live_bytes.saturating_sub(len);
                self.release_record(slab_id);
            }
        }
    }

    fn plan_read(&mut self, layer: usize, page_id: u32, expected_gen: u32) -> Option<ReadPlan> {
        if self.generations.get(&page_id).copied().unwrap_or(0) != expected_gen { return None; }
        let e = self.entries.get(&(layer, page_id))?;
        if e.generation != expected_gen { return None; }
        let vw = e.v_width;
        match e.loc {
            Location::Host(ref buf) => Some(ReadPlan::Host(vw, buf.to_vec())),
            Location::Nvme { slab_id, offset, len } => {
                Some(ReadPlan::Nvme(vw, self.slab_fd(slab_id, false).ok()?, offset, len))
            }
        }
    }

    fn invalidate_page(&mut self, page_id: u32) -> u32 {
        let g = self.generations.entry(page_id).or_insert(0);
        *g = g.wrapping_add(1);
        let new_gen = *g;
        for k in self.entries.keys().copied().filter(|&(_, p)| p == page_id).collect::<Vec<_>>() { self.remove_entry(k); }
        new_gen
    }
}

fn execute_read_plan(inner: &Mutex<ArenaInner>, read_gate: &Mutex<()>, layer: usize, page_id: u32, expected_gen: u32) -> Option<StagedPage> {
    let _reader = read_gate.lock().unwrap_or_else(|e| e.into_inner());
    let plan = inner.lock().unwrap_or_else(|e| e.into_inner()).plan_read(layer, page_id, expected_gen)?;
    let (v_width, payload) = match plan {
        ReadPlan::Host(vw, buf) => (vw, buf),
        ReadPlan::Nvme(vw, file, offset, len) => {
            let mut raw = vec![0u8; RECORD_HDR_BYTES + len];
            io_at(&file, offset, &mut raw, false).ok()?;
            let magic = u32::from_le_bytes(raw[0..4].try_into().ok()?);
            let pid = u32::from_le_bytes(raw[4..8].try_into().ok()?);
            let rec_gen = u32::from_le_bytes(raw[8..12].try_into().ok()?);
            if magic != RECORD_MAGIC || pid != page_id || rec_gen != expected_gen || raw[12] != vw as u8 { return None; }
            (vw, raw[RECORD_HDR_BYTES..].to_vec())
        }
    };
    let generation = inner.lock().unwrap_or_else(|e| e.into_inner()).generations.get(&page_id).copied().unwrap_or(0);
    (generation == expected_gen).then_some(StagedPage { layer, page_id, generation, v_width, payload })
}

pub struct SpillArena {
    inner: Arc<Mutex<ArenaInner>>,
    read_gate: Arc<Mutex<()>>,
    write_gate: Mutex<()>,
    staging: Arc<(Mutex<StagingState>, Condvar)>,
    tx: Option<mpsc::Sender<PrefetchJob>>,
    worker: Option<JoinHandle<()>>,
    test_jitter_us: Arc<AtomicU64>,
}

impl SpillArena {
    pub fn new(cfg: &KvSpillConfig) -> Result<Self> {
        Self::with_slab_capacity(cfg, SLAB_FILE_BYTES)
    }

    #[doc(hidden)]
    pub fn with_slab_capacity(cfg: &KvSpillConfig, slab_file_bytes: usize) -> Result<Self> {
        let inner = Arc::new(Mutex::new(ArenaInner {
            arena_id: NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed),
            spill_dir: cfg.spill_dir.clone(), transcode_v2b: cfg.transcode_v2b, deterministic: cfg.deterministic,
            entries: HashMap::new(), generations: HashMap::new(), slabs: HashMap::new(),
            active_slab: None, next_slab_id: 1, live_bytes: 0, slab_file_bytes,
            open_fds: VecDeque::new(), retired_fds: Vec::new(),
        }));
        let staging = Arc::new((Mutex::new(StagingState::default()), Condvar::new()));
        let test_jitter_us = Arc::new(AtomicU64::new(0));
        let (tx, rx) = mpsc::channel::<PrefetchJob>();
        let read_gate = Arc::new(Mutex::new(()));
        let worker_read_gate = Arc::clone(&read_gate);
        let (wi, ws, wj) = (Arc::clone(&inner), Arc::clone(&staging), Arc::clone(&test_jitter_us));
        let worker = std::thread::Builder::new().name("rmx-kv-spill".into()).spawn(move || {
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            while let Ok(job) = rx.recv() {
                let key = (job.stream, job.step_id);
                let (lock, cv) = &*ws;
                let mut out = Vec::with_capacity(job.reqs.len());
                for (layer, pid, expected_gen) in job.reqs {
                    if lock.lock().unwrap_or_else(|e| e.into_inner()).should_discard(key) {
                        break;
                    }
                    let max_us = wj.load(Ordering::Relaxed);
                    if max_us > 0 {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        std::thread::sleep(Duration::from_micros(rng % (max_us + 1)));
                        if lock.lock().unwrap_or_else(|e| e.into_inner()).should_discard(key) {
                            break;
                        }
                    }
                    if let Some(staged) = execute_read_plan(&wi, &worker_read_gate, layer, pid, expected_gen) { out.push(staged); }
                }
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                if !st.should_discard(key) {
                    st.completed_steps.entry(key).or_default().extend(out);
                }
                st.finish_job(key);
                cv.notify_all();
            }
        }).map_err(|e| Error::Io(format!("spawn kv spill worker: {e}")))?;
        Ok(Self { inner, read_gate, write_gate: Mutex::new(()), staging, tx: Some(tx), worker: Some(worker), test_jitter_us })
    }

    pub fn set_test_jitter_us(&self, max_us: u64) { self.test_jitter_us.store(max_us, Ordering::Relaxed); }
    pub fn live_bytes(&self) -> usize { self.inner.lock().unwrap_or_else(|e| e.into_inner()).live_bytes }
    pub fn slab_count(&self) -> usize { self.inner.lock().unwrap_or_else(|e| e.into_inner()).slabs.len() }
    pub fn open_fd_count(&self) -> usize {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.retired_fds.retain(|file| file.strong_count() > 0);
        st.open_fds.len() + st.retired_fds.len()
    }

    pub fn generation(&self, page_id: u32) -> u32 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).generations.get(&page_id).copied().unwrap_or(0) }
    pub fn has_page(&self, layer: usize, page_id: u32, expected_gen: u32) -> bool {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.entries.get(&(layer, page_id)).is_some_and(|e| e.generation == expected_gen)
    }
    pub fn invalidation_hook(&self) -> Arc<dyn Fn(u32) + Send + Sync> {
        let inner = Arc::clone(&self.inner);
        Arc::new(move |pid| { let _ = inner.lock().unwrap_or_else(|e| e.into_inner()).invalidate_page(pid); })
    }

    pub fn spill_page(&self, layer: usize, page_id: u32, generation: u32, payload: &SealedPagePayload) -> Result<(CodeWidth, usize, bool)> {
        let do_transcode = self.inner.lock().unwrap_or_else(|e| e.into_inner()).transcode_v2b;
        let can_transcode = do_transcode && !payload.is_keqv_shared && payload.v_width == CodeWidth::Four;
        let stored = if can_transcode { transcode_v4_to_v2(payload)? } else { payload.clone() };
        let bytes = stored.serialize();
        let len = bytes.len();
        let _writer = self.write_gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let need = RECORD_HDR_BYTES + len;
        if st.spill_dir.is_some() && need > st.slab_file_bytes {
            return Err(Error::InvalidArgument("kv spill record exceeds slab file capacity".into()));
        }
        let prev_gen = *st.generations.entry(page_id).or_insert(generation);
        if generation < prev_gen { return Err(Error::InvalidArgument("stale page generation rejected on spill".into())); }
        if generation > prev_gen {
            st.generations.insert(page_id, generation);
            let stale: Vec<_> = st.entries.iter().filter(|&(&(_, p), e)| p == page_id && e.generation < generation).map(|(&k, _)| k).collect();
            for k in stale { st.remove_entry(k); }
        }
        let loc = if st.spill_dir.is_some() {
            let slab_id = match st.active_slab {
                Some(id) if st.slabs.get(&id).is_some_and(|s| s.cursor + need <= st.slab_file_bytes) => id,
                _ => st.open_new_slab()?,
            };
            let file = st.slab_fd(slab_id, false)?;
            let s = st.slabs.get_mut(&slab_id).ok_or_else(|| Error::Internal("missing active slab".into()))?;
            let off = s.cursor as u64;
            s.cursor += need;
            s.live_entries += 1; // Reserve the record across pwrite, including concurrent invalidation.
            drop(st);
            let mut rec = Vec::with_capacity(need);
            rec.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
            rec.extend_from_slice(&page_id.to_le_bytes());
            rec.extend_from_slice(&generation.to_le_bytes());
            rec.extend_from_slice(&[stored.v_width as u8, 0, 0, 0]);
            rec.extend_from_slice(&bytes);
            let write_result = io_at(&file, off, &mut rec, true);
            drop(file);
            st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let committed = write_result.and_then(|()| {
                if st.generations.get(&page_id).copied() != Some(generation) {
                    return Err(Error::InvalidArgument("stale page generation rejected on spill".into()));
                }
                Ok(())
            });
            if let Err(e) = committed {
                if let Some(s) = st.slabs.get_mut(&slab_id) { s.cursor = off as usize; }
                st.release_record(slab_id);
                return Err(e);
            }
            Location::Nvme { slab_id, offset: off, len }
        } else { Location::Host(bytes.into_boxed_slice()) };
        st.remove_entry((layer, page_id));
        st.live_bytes = st.live_bytes.saturating_add(len);
        st.entries.insert((layer, page_id), Entry { generation, v_width: stored.v_width, loc });
        Ok((stored.v_width, len, can_transcode))
    }

    pub fn read_page(&self, layer: usize, page_id: u32, expected_gen: u32) -> Option<StagedPage> {
        execute_read_plan(&self.inner, &self.read_gate, layer, page_id, expected_gen)
    }
    pub fn invalidate_page(&self, page_id: u32) -> u32 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).invalidate_page(page_id) }

    pub fn dispatch_prefetch(&self, step_id: u64, reqs: Vec<(usize, u32, u32)>) {
        self.dispatch_prefetch_on(None, step_id, reqs);
    }

    /// Queue page reads on the slot's independent step sequence.
    pub fn dispatch_slot_prefetch(&self, slot_id: usize, step_id: u64, reqs: Vec<(usize, u32, u32)>) {
        self.dispatch_prefetch_on(Some(slot_id), step_id, reqs);
    }

    fn dispatch_prefetch_on(&self, stream: Option<usize>, step_id: u64, reqs: Vec<(usize, u32, u32)>) {
        if reqs.is_empty() { return; }
        if let Some(tx) = &self.tx {
            let (lock, cv) = &*self.staging;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            let key = (stream, step_id);
            if st.should_discard(key) { return; }
            *st.in_flight.entry(key).or_insert(0) += 1;
            if tx.send(PrefetchJob { stream, step_id, reqs }).is_err() {
                st.finish_job(key);
                cv.notify_all();
            }
        }
    }

    pub fn await_step_barrier(&self, step_id: u64) -> Vec<StagedPage> {
        self.await_step_barrier_on(None, step_id)
    }

    /// Take this step's staged pages and retire it and all earlier steps for this slot.
    pub fn await_slot_step_barrier(&self, slot_id: usize, step_id: u64) -> Vec<StagedPage> {
        self.await_step_barrier_on(Some(slot_id), step_id)
    }

    fn await_step_barrier_on(&self, stream: Option<usize>, step_id: u64) -> Vec<StagedPage> {
        let deterministic = self.inner.lock().unwrap_or_else(|e| e.into_inner()).deterministic;
        let (lock, cv) = &*self.staging;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        let key = (stream, step_id);
        while deterministic && st.in_flight.contains_key(&key) {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.advance_watermark(stream, step_id);
        let mut pages = st.completed_steps.remove(&key).unwrap_or_default();
        st.completed_steps.retain(|&(s, k), _| s != stream || k > step_id);
        drop(st);
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        pages.retain(|p| inner.generations.get(&p.page_id).copied().unwrap_or(0) == p.generation);
        pages
    }
    pub(crate) fn cancel_slot_prefetch(&self, slot_id: usize, step_id: u64) {
        self.cancel_prefetch_on(Some(slot_id), step_id);
    }

    fn cancel_prefetch_on(&self, stream: Option<usize>, step_id: u64) {
        let mut st = self.staging.0.lock().unwrap_or_else(|e| e.into_inner());
        st.advance_watermark(stream, step_id);
        st.completed_steps.retain(|&(s, k), _| s != stream || k > step_id);
    }

}

impl Drop for SpillArena {
    fn drop(&mut self) {
        {
            let mut st = self.staging.0.lock().unwrap_or_else(|e| e.into_inner());
            st.shutting_down = true;
        }
        self.tx.take();
        if let Some(h) = self.worker.take() { let _ = h.join(); }
        let slabs: Vec<_> = self.inner.lock().unwrap_or_else(|e| e.into_inner()).slabs.drain().map(|(_, s)| s).collect();
        for s in slabs { drop(s.file); let _ = std::fs::remove_file(&s.path); }
    }
}

pub(crate) struct PendingSpillStep {
    pub step_id: u64,
    pub page_ids: Vec<u32>,
    pub decisions: Vec<Option<DualStepDecision>>,
}

#[derive(Default)]
pub(crate) struct SpillStepCounts {
    pub page_ins: u64,
    pub page_outs: u64,
    pub transcoded: u64,
}

pub(crate) struct SpillRouteScratch {
    pub route: crate::kvcache::pool::PagedSpillRouteLayer,
    pub bitmap: Vec<u32>,
    pub selected: Vec<u32>,
    pub deferred: Vec<u32>,
}

#[derive(Default)]
pub(crate) struct SpillSlotScratch {
    pub pending: Option<PendingSpillStep>,
    pub counts: SpillStepCounts,
    pub routes: Vec<Option<SpillRouteScratch>>,
}

pub struct PagedSpillRuntime {
    pub arena: SpillArena,
    pub cfg: KvSpillConfig,
    pub pins: PagePinTable,
    pub slots: Vec<SeqDualLru>,
    pub step_id: u64,
    pub(crate) scratch: Vec<SpillSlotScratch>,
}

impl PagedSpillRuntime {
    pub fn new(num_slots: usize, num_layers: usize, cfg: KvSpillConfig) -> Result<Self> {
        let arena = SpillArena::new(&cfg)?;
        let pins = PagePinTable::default();
        let lru = DualLruConfig { gpu_pages: cfg.gpu_pages.unwrap_or(64).max(1), kappa: cfg.kappa, deterministic: cfg.deterministic, ..DualLruConfig::default() };
        let slots = (0..num_slots).map(|_| SeqDualLru::new_with_pins(num_layers, lru, pins.clone())).collect::<Result<Vec<_>>>()?;
        let scratch = (0..num_slots).map(|_| SpillSlotScratch::default()).collect();
        Ok(Self { arena, cfg, pins, slots, step_id: 0, scratch })
    }

    pub(crate) fn cancel_slot_prefetch(&mut self, slot_id: usize) {
        if let Some(scratch) = self.scratch.get_mut(slot_id)
            && let Some(pending) = scratch.pending.take()
        {
            self.arena.cancel_slot_prefetch(slot_id, pending.step_id);
        }
    }

    pub fn reset_slot(&mut self, slot_id: usize) {
        self.cancel_slot_prefetch(slot_id);
        if let Some(s) = self.slots.get_mut(slot_id) {
            s.reset_all();
            self.scratch[slot_id].counts = SpillStepCounts::default();
        }
    }

    pub fn truncate_stateless(&mut self, slot_id: usize, live: &[u32]) {
        self.cancel_slot_prefetch(slot_id);
        if let Some(slot) = self.slots.get_mut(slot_id) {
            slot.retain_pages(live);
            slot.reset_pi();
        }
    }
}

fn io_at(file: &File, mut offset: u64, mut buf: &mut [u8], write: bool) -> Result<()> {
    while !buf.is_empty() {
        let res = if write {
            kernels::metal::sys::fs::write_at(file, buf, offset)
        } else {
            kernels::metal::sys::fs::read_at(file, buf, offset)
        };
        match res {
            Ok(0) => return Err(Error::Io("kv spill io returned 0 bytes".into())),
            Ok(n) => { buf = &mut buf[n..]; offset += n as u64; }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(format!("kv spill io: {e}"))),
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn with_interrupt_shutdown<T: Send>(
    run: impl FnOnce(std::sync::mpsc::Sender<T>) -> Result<(T, Result<()>)>,
    shutdown: impl FnOnce(&T) + Send,
) -> Result<(T, Result<()>)> {
    use std::sync::mpsc::{RecvTimeoutError, channel};
    use std::time::Duration;

    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = channel();
        let (stop_tx, stop_rx) = channel::<()>();
        scope.spawn(move || {
            if let Ok(handle) = ready_rx.recv() {
                while !kernels::metal::sys::interrupt_requested() {
                    if stop_rx.recv_timeout(Duration::from_millis(20)) != Err(RecvTimeoutError::Timeout) {
                        return;
                    }
                }
                shutdown(&handle);
            }
        });
        let result = run(ready_tx);
        drop(stop_tx);
        result
    })
}

// Bind and report the same listener as the regular blocking router entry point,
// while exposing its shutdown handle to the CLI's signal watcher.
#[doc(hidden)]
pub fn serve_spilling_router(
    cfg: super::RouterConfig, models: Vec<super::ModelEntryConfig>, headers: super::RouterEmbedHeaders,
    ready: std::sync::mpsc::Sender<super::RouterShutdownHandle>,
) -> Result<(super::RouterShutdownHandle, Result<()>)> {
    super::router::check_unique_aliases(&models)?;
    cfg.validate()?;
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = std::net::TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("bind {bind_addr}: {e}")))?;
    let local = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    eprintln!(
        "rustymetal serve (router) listening on http://{local} (models={}, memory_budget={:.2} GiB, auto_load={})",
        models.len(), cfg.resolved_memory_budget() as f64 / (1u64 << 30) as f64, cfg.auto_load,
    );
    super::router_serve::serve_router_with_checked_listener(listener, cfg, models, Some(ready), headers)
}
