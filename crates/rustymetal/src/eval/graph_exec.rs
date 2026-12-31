//! Production engine/runner-owned [`DecodeGraphExecutor`] and two-phase zero-allocation CUDA
//! graph capture (`eval_capture_graph`).
//!
//! Phase A (outside `CaptureGuard` / `CAPTURE_NO_ALLOC`): topologically orders nodes, pre-allocates
//! fixed non-recyclable output storages, and warms pipelines.
//! Phase B (inside `CaptureGuard` + `CAPTURE_NO_ALLOC` + `ArenaLoraScratchGuard`): declares all
//! arena & indirect KV resources on the encoder (sealing them into `GraphRetained`), encodes all
//! dispatches with zero host/device allocations, commits, instantiates `CudaGraphExec`, and caches
//! by [`CaptureKey`] + `address_fingerprint`.

use super::cuda_graph::{
    CaptureDecision, CaptureKey, DecodeEligibilityInput, DecodeGraphCache, GraphBoundaryReason,
    GraphCacheStats, classify_decode_step, cuda_graph_decode_enabled,
    require_cuda_fast_graph_kernels,
};
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
use super::decode_arena::ArenaLoraScratchGuard;
use super::decode_arena::{DecodeArena, DecodeArenaConfig};
use crate::alloc::Storage;
use crate::{Array, Device, Error, Result};
use kernels::step_control::StepControlBlock;
use std::sync::Arc;

/// Map power-of-two bucket (`1, 2, 4, 8, 16`) to slot index `0..5`.
fn bucket_slot(bucket: usize) -> Result<usize> {
    match bucket {
        1 => Ok(0),
        2 => Ok(1),
        4 => Ok(2),
        8 => Ok(3),
        16 => Ok(4),
        _ => Err(Error::InvalidArgument(format!(
            "decode arena: bucket {bucket} must be a power of two in 1..=16"
        ))),
    }
}

/// Captured decode graph executable paired with its fixed non-recyclable root outputs and
/// co-retained indirect KV targets.
pub struct CapturedDecodePlan {
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    exec: kernels::metal::cuda::CudaGraphExec,
    pub output_storages: Vec<Arc<Storage>>,
    _kv_targets: Vec<Arc<Storage>>,
    pub captured_dispatches: usize,
}

/// Two-phase zero-allocation CUDA stream capture over an evaluated `Array` root slice.
///
/// - **Phase A (outside `CaptureGuard` / `CAPTURE_NO_ALLOC`):** orders pending nodes, pre-allocates
///   fixed non-recyclable outputs, resolves EVERY `Arc<ComputePipeline>` and inline param block
///   into `Vec<PreparedCaptureOp>`, and explicitly refuses any unsupported primitive.
/// - **Phase B (inside `CaptureGuard` + `CAPTURE_NO_ALLOC`):** enrolls every arena & indirect KV
///   backing into `GraphRetained` via `open.pin_capture_resource(...)`, then iterates
///   `&prepared_ops` with zero `format!`, zero `String`, zero `ctx.pipeline(...)`, and zero heap
///   allocations.
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub fn eval_capture_graph(roots: &[&Array], arena: &DecodeArena) -> Result<CapturedDecodePlan> {
    use kernels::metal::cuda::CaptureMode;

    require_cuda_fast_graph_kernels()?;
    let ctx = crate::context()?;
    let (prepared_ops, output_storages) =
        super::graph_capture_ops::prepare_capture_plan(ctx, roots, arena)?;

    // Phase B (inside CaptureGuard + CAPTURE_NO_ALLOC): zero allocations, zero pipeline lookups!
    let guard = ctx.queue.begin_capture(CaptureMode::ThreadLocal)?;
    let open = super::schedule::OpenBatch::new_for_capture(ctx)?;
    arena.for_each_retained_storage(|s| open.pin_capture_resource(s.buffer()))?;
    let mut expected_dispatches = 0usize;
    let mut actual_dispatches = 0usize;
    for op in &prepared_ops {
        let enc = open.node_encoder_for_capture()?;
        expected_dispatches += op.encode_phase_b(&enc);
        actual_dispatches += enc.dispatch_count();
    }
    open.finish_capture()?;
    if actual_dispatches == 0 || actual_dispatches != expected_dispatches {
        drop(guard);
        return Err(Error::Internal(format!(
            "cuda_graph: captured {actual_dispatches} dispatches (expected non-zero {expected_dispatches})"
        )));
    }
    let graph = guard.end_capture()?;
    let exec = graph.instantiate()?;
    drop(graph);

    Ok(CapturedDecodePlan {
        exec,
        output_storages,
        _kv_targets: arena.retained_kv_targets().to_vec(),
        captured_dispatches: actual_dispatches,
    })
}

/// Engine/runner-owned `[B, 1]` CUDA graph capture & replay executor.
///
/// Owns per-bucket [`DecodeArena`] instances, the 8-entry [`DecodeGraphCache`], `kv_epoch` /
/// `bank_gen` invalidation state, and safe drain-before-retire coordination whenever indirect KV
/// targets change or executables are evicted.
pub struct DecodeGraphExecutor {
    model_id: u64,
    // Declared BEFORE `arenas` so `Drop` drains/destroys cached `CudaGraphExec` handles
    // (via fast `cuEventSynchronize`) strictly before arena pinned/device buffers.
    cache: DecodeGraphCache<CapturedDecodePlan>,
    arenas: [Option<DecodeArena>; 5],
    kv_epoch: u64,
    bank_gen: u64,
    last_kv_fingerprint: Option<u64>,
    forced_capture: bool,
    total_launches: u64,
}

impl DecodeGraphExecutor {
    /// Construct a production executor (gracefully runs eager decode when Fast/SCB CUDA kernels
    /// are unavailable).
    pub fn new(model_id: u64) -> Self {
        Self {
            model_id,
            cache: DecodeGraphCache::new(),
            arenas: Default::default(),
            kv_epoch: 0,
            bank_gen: 0,
            last_kv_fingerprint: None,
            forced_capture: false,
            total_launches: 0,
        }
    }

    /// Construct a strict executor that fails closed with `Error::Unsupported` if Fast/SCB CUDA
    /// kernels are unavailable on a capture-eligible tick (used by forced-capture callers/tests).
    pub fn new_forced(model_id: u64) -> Self {
        Self { forced_capture: true, ..Self::new(model_id) }
    }

    pub fn is_forced_capture(&self) -> bool {
        self.forced_capture
    }

    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    pub fn kv_epoch(&self) -> u64 {
        self.kv_epoch
    }

    pub fn bank_gen(&self) -> u64 {
        self.bank_gen
    }

    pub fn stats(&self) -> GraphCacheStats {
        self.cache.stats()
    }

    pub fn total_launches(&self) -> u64 {
        self.total_launches
    }

    pub fn cached_exec_count(&self) -> usize {
        self.cache.len()
    }

    /// Returns `true` iff live CUDA graph capture is actually available (CUDA backend + landed
    /// Fast/SCB CUDA kernels).
    pub fn is_live_capture_available(&self) -> bool {
        cuda_graph_decode_enabled()
    }

    /// Compute a stable FNV-1a address fingerprint over live KV target storages.
    pub fn kv_storages_fingerprint(targets: &[Arc<Storage>]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for s in targets {
            let addr = s.checked_gpu_address().unwrap_or(0);
            let id = if addr != 0 { addr } else { Arc::as_ptr(s) as u64 };
            h ^= id;
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= s.byte_len() as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Observe live KV storage fingerprint and return `true` iff addresses changed since the last
    /// observed tick (first observation records the baseline and returns `false`).
    pub fn observe_kv_fingerprint(&mut self, live_fp: u64) -> bool {
        let changed = self.last_kv_fingerprint.is_some_and(|prev| prev != live_fp);
        self.last_kv_fingerprint = Some(live_fp);
        changed
    }

    /// Classify one decode tick, applying `H5`–`H11` / `LoopGuard` / dynamic NTK boundaries,
    /// bumping `kv_epoch` and draining stale executables on address-changing boundaries, and
    /// enforcing real Fast/SCB CUDA kernel availability before permitting capture.
    pub fn plan_tick(&mut self, input: &DecodeEligibilityInput) -> Result<CaptureDecision> {
        let decision = classify_decode_step(input)?;
        let should_bump = input.kv_address_changed
            || matches!(decision, CaptureDecision::Uncaptured { bump_kv_epoch: true, .. });
        if should_bump {
            self.kv_epoch = self.kv_epoch.wrapping_add(1);
            let _ = self.cache.retire_stale_kv_epoch(self.model_id, self.kv_epoch, drop);
        }
        match decision {
            CaptureDecision::Captured { .. } => {
                if !self.is_live_capture_available() {
                    if self.forced_capture {
                        require_cuda_fast_graph_kernels()?;
                    }
                    self.cache.record_boundary();
                    return Ok(CaptureDecision::Uncaptured {
                        reason: GraphBoundaryReason::CaptureDisabled,
                        bump_kv_epoch: false,
                    });
                }
                Ok(decision)
            }
            CaptureDecision::Uncaptured { .. } => {
                self.cache.record_boundary();
                Ok(decision)
            }
        }
    }

    /// Synchronize active LoRA bank generation, draining and retiring stale executables if changed.
    pub fn sync_bank_gen(&mut self, live_bank_gen: u64) -> usize {
        if live_bank_gen == self.bank_gen {
            return 0;
        }
        self.bank_gen = live_bank_gen;
        self.cache.retire_stale_bank_gen(self.model_id, live_bank_gen, drop)
    }

    /// Ensure an arena exists for `cfg.bucket` (matching `cfg`); drains/retires cached executables
    /// strictly before replacing an incompatible arena.
    pub fn ensure_arena(&mut self, cfg: DecodeArenaConfig, device: Device) -> Result<&mut DecodeArena> {
        let idx = bucket_slot(cfg.bucket)?;
        let needs_new = self.arenas[idx].as_ref().is_none_or(|a| a.config != cfg);
        if needs_new {
            self.cache.clear_with(drop);
            self.arenas[idx] = Some(DecodeArena::new(cfg, device)?);
        }
        self.arenas[idx]
            .as_mut()
            .ok_or_else(|| Error::Internal("decode arena slot unexpectedly empty".into()))
    }

    /// Enroll indirect KV targets for `bucket`, draining/retiring all cached executables strictly
    /// BEFORE dropping or replacing the arena's previous `retained_kv_targets`.
    pub fn enroll_kv_targets(&mut self, bucket: usize, targets: Vec<Arc<Storage>>) -> Result<u64> {
        let idx = bucket_slot(bucket)?;
        let cache = &mut self.cache;
        let arena = self.arenas[idx].as_mut().ok_or_else(|| {
            Error::InvalidArgument(format!("decode arena not initialized for bucket {bucket}"))
        })?;
        arena.enroll_kv_targets_with_retire(targets, || cache.clear_with(drop))
    }

    /// Drain and retire all cached executables.
    pub fn clear(&mut self) {
        self.cache.clear_with(drop);
    }

    /// Collect the evaluated backing [`Storage`] handles from a slice of KV cache arrays for
    /// indirect-KV enrollment into [`Self::enroll_kv_targets`].
    pub fn collect_kv_storages(arrays: &[&Array]) -> Vec<Arc<Storage>> {
        arrays.iter().filter_map(|a| a.storage()).collect()
    }

    /// Launch one captured `[bucket, 1]` decode step asynchronously on CUDA (returning without
    /// calling `ctx.queue.synchronize()` so pending early-`Drop` can be exercised directly):
    /// 1. Requires landed Fast/SCB CUDA kernels.
    /// 2. Ensures arena & enrolls indirect KV targets (draining old execs if addresses changed).
    /// 3. Stages `d_scb` (`stage_step_control_on_queue`) AND dynamic tables (`stage_tables`) on
    ///    BOTH cache hit and cache miss.
    /// 4. On cache hit: launches cached `CudaGraphExec` inside `enter_capture_no_alloc()` (0 allocs).
    /// 5. On cache miss: builds roots under `ArenaLoraScratchGuard`, captures via
    ///    `eval_capture_graph`, launches, and inserts into `DecodeGraphCache`.
    /// 6. Invokes `on_step_commit` **exactly once** after launch succeeds (never on error).
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_captured_roots_async(
        &mut self,
        key: CaptureKey,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
        arena_cfg: DecodeArenaConfig,
        kv_targets: Vec<Arc<Storage>>,
        mut stage_tables: impl FnMut(&mut DecodeArena) -> Result<()>,
        build_roots: impl FnOnce(&DecodeArena) -> Result<Vec<Array>>,
        on_step_commit: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<Arc<Storage>>> {
        require_cuda_fast_graph_kernels()?;
        let _ = self.ensure_arena(arena_cfg, Device::Gpu)?;
        let fp = self.enroll_kv_targets(key.bucket, kv_targets)?;
        let idx = bucket_slot(key.bucket)?;
        let ctx = crate::context()?;
        {
            let arena = self.arenas[idx]
                .as_mut()
                .ok_or_else(|| Error::Internal("decode arena missing".into()))?;
            let _ = arena.stage_step_control_on_queue(scb, scratch_sink_block, &ctx.queue)?;
            stage_tables(arena)?;
        }
        if let Some(plan) = self.cache.get_or_retire_stale(key, fp, drop) {
            let _no_alloc = kernels::metal::enter_capture_no_alloc();
            plan.exec.launch(&ctx.queue)?;
            drop(_no_alloc);
            self.total_launches += 1;
            let outputs = plan.output_storages.clone();
            on_step_commit()?;
            return Ok(outputs);
        }
        let arena = self.arenas[idx]
            .as_ref()
            .ok_or_else(|| Error::Internal("decode arena missing".into()))?;
        let roots = {
            let _scratch = ArenaLoraScratchGuard::enter_opt(arena.lora_scratch.clone());
            build_roots(arena)?
        };
        let root_refs: Vec<&Array> = roots.iter().collect();
        let plan = eval_capture_graph(&root_refs, arena)?;
        let outputs = plan.output_storages.clone();
        plan.exec.launch(&ctx.queue)?;
        self.total_launches += 1;
        self.cache.insert(key, fp, plan, drop);
        on_step_commit()?;
        Ok(outputs)
    }

    /// Synchronous wrapper around [`Self::execute_captured_roots_async`] waiting on `ctx.queue`.
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_captured_roots(
        &mut self,
        key: CaptureKey,
        scb: &StepControlBlock,
        scratch_sink_block: u32,
        arena_cfg: DecodeArenaConfig,
        kv_targets: Vec<Arc<Storage>>,
        stage_tables: impl FnMut(&mut DecodeArena) -> Result<()>,
        build_roots: impl FnOnce(&DecodeArena) -> Result<Vec<Array>>,
        on_step_commit: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<Arc<Storage>>> {
        let outputs = self.execute_captured_roots_async(
            key,
            scb,
            scratch_sink_block,
            arena_cfg,
            kv_targets,
            stage_tables,
            build_roots,
            on_step_commit,
        )?;
        crate::context()?.queue.synchronize()?;
        Ok(outputs)
    }

    /// Non-CUDA async stub failing closed with explicit `Error::Unsupported`.
    #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_captured_roots_async(
        &mut self,
        _key: CaptureKey,
        _scb: &StepControlBlock,
        _scratch_sink_block: u32,
        _arena_cfg: DecodeArenaConfig,
        _kv_targets: Vec<Arc<Storage>>,
        _stage_tables: impl FnMut(&mut DecodeArena) -> Result<()>,
        _build_roots: impl FnOnce(&DecodeArena) -> Result<Vec<Array>>,
        _on_step_commit: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<Arc<Storage>>> {
        require_cuda_fast_graph_kernels().map(|()| Vec::new())
    }

    /// Non-CUDA sync stub failing closed with explicit `Error::Unsupported`.
    #[cfg(not(all(not(target_os = "macos"), feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_captured_roots(
        &mut self,
        _key: CaptureKey,
        _scb: &StepControlBlock,
        _scratch_sink_block: u32,
        _arena_cfg: DecodeArenaConfig,
        _kv_targets: Vec<Arc<Storage>>,
        _stage_tables: impl FnMut(&mut DecodeArena) -> Result<()>,
        _build_roots: impl FnOnce(&DecodeArena) -> Result<Vec<Array>>,
        _on_step_commit: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<Arc<Storage>>> {
        require_cuda_fast_graph_kernels().map(|()| Vec::new())
    }
}
