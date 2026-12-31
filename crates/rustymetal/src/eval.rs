//! Graph evaluation.
//!
//! Phase-1 rules:
//! - Topologically order all pending nodes reachable from the roots (depth-first, then
//!   grouped by dependency level within windows: `order::ordered`).
//! - GPU nodes are encoded into concurrent compute encoders with a memory barrier wherever a
//!   node depends on (or overwrites) a buffer touched since the last barrier, and between the
//!   dispatches of one node (`OpenBatch::order`, `NodeEncoder`): each dispatch reads exactly
//!   what it would on a serial encoder, while independent nodes may overlap.
//! - GPU nodes are encoded one dispatch per node into command buffers of at most
//!   SUBMIT_DISPATCHES dispatches, each committed without waiting as soon as it is full, so
//!   the GPU starts while the host still encodes (Metal runs a queue's command buffers in
//!   commit order and tracks the resources between them). The host waits only at a flush:
//!   at the end, before a CPU node, or when the work since the last flush exceeds
//!   BATCH_MAX_BYTES / BATCH_MAX_DISPATCHES (bounded memory).
//! - Before a CPU node runs, the pending GPU batch is committed and awaited (the CPU
//!   reads the same unified-memory buffers).
//! - A node becomes `Ready` only after the command buffer that computed it (and every one
//!   before it) completed successfully, so a failed eval leaves the graph pending (and
//!   re-evaluable).
//! - Inputs (and therefore their buffers) stay alive until that point; only then can
//!   their storage return to the pool.
//! - Error paths drop the open batch; `metal::ComputeEncoder`'s Drop ends the encoder and the
//!   uncommitted command buffer is discarded. Committed ones are waited for before their
//!   inputs are released.
//! - One autorelease pool per eval.

use crate::alloc::Storage;
use crate::array::{Array, Device, Node, Prim, State};
use kernels::metal::{Error, Result, autorelease_pool};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
mod argmax;
mod argsort;
mod attention;
pub(crate) mod cuda_exact;
pub mod cuda_graph;
pub mod decode_arena;
#[cfg(any(all(not(target_os = "macos"), feature = "cuda"), test))]
pub(crate) mod graph_capture_ops;
pub(crate) mod graph_exec;
pub(crate) mod fast_attn_batch;
pub(crate) mod fast_radix_trunk;
mod cpu;
pub(crate) mod cpu_attention;
#[cfg(test)]
mod dispatch_tests;
pub(crate) mod fast_attn;
mod fast_attn_paged;
pub(crate) mod fast_csa2;
pub(crate) mod fast_attn_mq;
pub(crate) mod fast_rel_sink;
pub(crate) mod fast_norm;
pub(crate) mod fast_qkv_rope;
pub(crate) mod fast_shortconv;
pub(crate) mod fast_m5_moe;
pub(crate) mod fast_m5_tensor;
pub(crate) mod fast_matmul;
pub(crate) mod fast_quant;
pub(crate) mod fast_quant_t;
mod gpu;
mod lora_moe;
pub(crate) mod head_topk;
pub(crate) mod matmul;
mod order;
pub(crate) mod params;
mod plan;
pub mod profile;
pub(crate) mod qsa_select;
pub(crate) mod quant;
#[cfg(test)]
mod quant_tests;
mod region;
#[cfg(test)]
mod region_tests;
mod schedule;
pub(crate) mod t1_thresholds;
pub(crate) mod timeline;

pub(crate) use kernels::step_control;
pub(crate) use attention::{
    ATTN_CHUNK_ROWS, PV_TILE_FORCE, decode_cap as attention_decode_cap,
    decode_pass_rows as attention_decode_pass_rows, scratch_bound as attention_scratch_bound,
};
pub(crate) use argsort::encode_bitonic_u64;
use cpu::{bits_of, run_cpu};
use gpu::encode_gpu;
pub(crate) use order::Positions;
pub(crate) use params::{attn_params, matmul_params};
use params::{ATTN_DECODE_MAX_TQ, ATTN_PREFILL_MIN_TK};
use plan::{ReadyRegion, RegionRun, RegionSpec};
pub(crate) use plan::clear_plan_cache;
pub use plan::{plan_cache_stats, plan_cache_thread_stats};
pub use t1_thresholds::{
    T1Thresholds, T1ThresholdsGuard, active_t1_thresholds, reset_active_t1_thresholds, set_active_t1_thresholds,
    thresholds_for_mode,
};
use profile::{profile_flush, profile_on};
pub(crate) use quant::{is_qmm_t_small, qmv_threads};
use region::run_region;
pub(crate) use schedule::{
    BARRIERS, COMMAND_BUFFERS, DISPATCHES, GPU_NANOS, IN_PLACE_WRITES, NodeEncoder, SCRATCH_CAP_FORCE,
};
use schedule::{BATCH_MAX_BYTES, BATCH_MAX_DISPATCHES, GpuBatch, SCRATCH_CAP, SUBMIT_DISPATCHES, count};
#[cfg(test)]
use reference::elementwise::BinaryOp;
#[cfg(test)]
pub(crate) use schedule::{LOCAL_COMMAND_BUFFERS, LOCAL_COUNTS};

type Resolved = HashMap<*const Node, Arc<Storage>, order::PtrHash>;

/// Evaluate every array in `roots` (and everything they depend on).
pub fn eval(roots: &[&Array]) -> Result<()> {
    eval_with(roots, EvalOptions::default())
}

/// How [`eval_with`] schedules work. Never changes results: fused and unfused evaluation
/// are bit-identical by construction (docs/FP_CONTRACT.md).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EvalOptions {
    /// Fuse connected elementwise regions into generated kernels (one dispatch per region).
    pub fuse: bool,
}

impl Default for EvalOptions {
    fn default() -> Self {
        EvalOptions { fuse: !cfg!(all(any(target_os = "linux", target_os = "windows"), feature = "cuda")) }
    }
}

/// [`eval`] with explicit scheduling options.
pub fn eval_with(roots: &[&Array], opts: EvalOptions) -> Result<()> {
    eval_in(None, roots, opts)
}

/// Handle to an already-committed Metal command-buffer batch (`eval_submit`). Calling
/// [`EvalTicket::wait`] blocks until the GPU finishes and commits every node to `State::Ready`.
/// Dropping a ticket without calling `wait` still awaits in-flight GPU work before releasing
/// buffers (via `GpuBatch`'s `InFlight::drop`).
pub(crate) struct EvalTicket {
    batch: GpuBatch,
    resolved: Resolved,
}

#[allow(dead_code)]
impl EvalTicket {
    pub(crate) fn wait(mut self) -> Result<()> {
        autorelease_pool(|| {
            flush(&mut self.batch, &mut self.resolved)?;
            timeline::mark("flushed");
            Ok(())
        })
    }
}

/// Encode and commit `roots` to the Metal command queue without blocking for GPU completion.
/// Call [`EvalTicket::wait`] before reading results on the CPU or reusing donated buffers.
#[allow(dead_code)]
pub(crate) fn eval_submit(roots: &[&Array]) -> Result<EvalTicket> {
    timeline::mark("eval");
    let (order, pos) = order::ordered(roots);
    timeline::mark("ordered");
    if order.is_empty() {
        return Ok(EvalTicket { batch: GpuBatch::new(), resolved: HashMap::default() });
    }
    let roots: HashSet<*const Node> = roots.iter().map(|r| r.ptr_id()).collect();
    autorelease_pool(|| run_submit(None, order, &pos, &roots, EvalOptions::default(), SUBMIT_DISPATCHES))
}

/// [`eval_with`] on `ctx`'s kernels (`None`: the process context).
pub(crate) fn eval_in(ctx: Option<&kernels::Context>, roots: &[&Array], opts: EvalOptions) -> Result<()> {
    eval_in_with_submit(ctx, roots, opts, SUBMIT_DISPATCHES)
}

/// Evaluate `roots` without mid-graph `SUBMIT_DISPATCHES` command-buffer splits, keeping
/// `BATCH_MAX_BYTES` and `BATCH_MAX_DISPATCHES` flush caps intact. Bit-identical to [`eval`].
pub(crate) fn eval_single_cb(roots: &[&Array]) -> Result<()> {
    eval_in_with_submit(None, roots, EvalOptions::default(), BATCH_MAX_DISPATCHES)
}

fn eval_in_with_submit(
    ctx: Option<&kernels::Context>,
    roots: &[&Array],
    opts: EvalOptions,
    submit_dispatches: usize,
) -> Result<()> {
    timeline::mark("eval");
    let (order, pos) = order::ordered(roots);
    timeline::mark("ordered");
    if order.is_empty() {
        return Ok(());
    }
    let roots: HashSet<*const Node> = roots.iter().map(|r| r.ptr_id()).collect();
    autorelease_pool(|| {
        let mut ticket = run_submit(ctx, order, &pos, &roots, opts, submit_dispatches)?;
        flush(&mut ticket.batch, &mut ticket.resolved)?;
        timeline::mark("flushed");
        Ok(())
    })
}

/// Unevaluated nodes reachable from `roots`, counted per primitive kind (diagnostics, e.g.
/// to see what a graph is made of before fusing it). Sorted by count, descending.
pub fn graph_stats(roots: &[&Array]) -> Vec<(String, usize)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for a in order::topo_order(roots) {
        if let Some((prim, _)) = a.pending() {
            let name = match prim {
                Prim::Binary(op) => format!("Binary({op:?})"),
                Prim::Unary(op) => format!("Unary({op:?})"),
                Prim::Reduce(op) => format!("Reduce({op:?})"),
                Prim::Compare(_) => "Compare".into(),
                p => format!("{p:?}").split(['{', '(']).next().unwrap_or("?").trim().to_string(),
            };
            *counts.entry(name).or_default() += 1;
        }
    }
    let mut v: Vec<(String, usize)> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

pub(super) fn storage_of(a: &Array, resolved: &Resolved) -> Result<Arc<Storage>> {
    a.storage()
        .or_else(|| resolved.get(&a.ptr_id()).cloned())
        .ok_or_else(|| Error::Internal("input used before it was evaluated".into()))
}

#[cfg(test)]
thread_local! {
    /// Unit-test override of the mapped-window pin byte budget (`None`: live `75%` wired ceiling).
    static TEST_PIN_BUDGET: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Effective Metal wired-memory ceiling in bytes (`iogpu.wired_limit_mb << 20` when `> 0`, else
/// `recommendedMaxWorkingSetSize`; `None` when both are unavailable/zero), matching `preflight`.
/// Cached once per process to avoid per-`eval` `sysctlbyname` and Objective-C queries.
fn effective_wired_limit(ctx: &kernels::Context) -> Option<u64> {
    static WIRED_LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *WIRED_LIMIT.get_or_init(|| {
        kernels::metal::sys::sysctl_u64(c"iogpu.wired_limit_mb")
            .filter(|&mb| mb > 0)
            .and_then(|mb| mb.checked_mul(1 << 20))
            .or_else(|| {
                let w = ctx.device.recommended_max_working_set_size();
                (w > 0).then_some(w)
            })
    })
}

/// Inline linear-dedup cap before [`collect_pinned_mapped_with_budget`] allocates a [`HashSet`].
const PINNED_LINEAR_DEDUP_MAX: usize = 16;

/// Pure mapped-window collector: deduplicates `Storage::is_mapped_file()` storages on ready nodes
/// in `order` and external inputs of pending nodes in `order` (skipping internal pending edges in
/// `pos`) by `Arc::as_ptr`, early-exiting on `total_bytes > budget_bytes` and returning `windows`
/// only when `>= 2` distinct windows fit within `budget_bytes`.
fn collect_pinned_mapped_with_budget(
    order: &[Array],
    pos: &order::Positions,
    budget_bytes: u64,
) -> Vec<Arc<Storage>> {
    if budget_bytes == 0 {
        return Vec::new();
    }
    let mut windows: Vec<Arc<Storage>> = Vec::new();
    let mut seen: Option<HashSet<usize, order::PtrHash>> = None;
    let mut total_bytes: u64 = 0;
    let mut record = |st: &Arc<Storage>| -> bool {
        if !st.is_mapped_file() {
            return true;
        }
        let ptr = Arc::as_ptr(st) as usize;
        if let Some(set) = &mut seen {
            if !set.insert(ptr) {
                return true;
            }
        } else if windows.iter().any(|w| Arc::as_ptr(w) as usize == ptr) {
            return true;
        }
        total_bytes = total_bytes.saturating_add(st.buffer().len() as u64);
        if total_bytes > budget_bytes {
            return false;
        }
        windows.push(st.clone());
        if windows.len() > PINNED_LINEAR_DEDUP_MAX && seen.is_none() {
            let mut set = HashSet::with_capacity_and_hasher(
                PINNED_LINEAR_DEDUP_MAX * 2,
                order::PtrHash::default(),
            );
            for w in &windows {
                set.insert(Arc::as_ptr(w) as usize);
            }
            seen = Some(set);
        }
        true
    };
    for node in order {
        let node_id = node.ptr_id();
        match &*node.0.state() {
            State::Ready(st) => {
                if !record(st) {
                    return Vec::new();
                }
            }
            State::Pending { inputs, .. } => {
                for i in inputs {
                    let id = i.ptr_id();
                    if id == node_id || pos.contains_key(&id) {
                        continue;
                    }
                    if let State::Ready(st) = &*i.0.state()
                        && !record(st)
                    {
                        return Vec::new();
                    }
                }
            }
        }
    }
    if windows.len() >= 2 {
        windows
    } else {
        Vec::new()
    }
}

/// Mapped weight windows to pin read-only across every command buffer of this `eval`: skipped in
/// per-dispatch profile mode, when `< 2` mapped `HostMem` windows are live process-wide, or when
/// `< 2` reachable windows or above `75%` of [`effective_wired_limit`].
fn collect_pinned_mapped(
    ctx: &kernels::Context,
    order: &[Array],
    pos: &order::Positions,
) -> Vec<Arc<Storage>> {
    if profile_on()
        || kernels::metal::HOSTMEM_MAPPED_LIVE.load(std::sync::atomic::Ordering::Relaxed) < 2
    {
        return Vec::new();
    }
    #[cfg(test)]
    if let Some(budget) = TEST_PIN_BUDGET.with(std::cell::Cell::get) {
        return collect_pinned_mapped_with_budget(order, pos, budget);
    }
    let Some(limit) = effective_wired_limit(ctx) else {
        return Vec::new();
    };
    let budget = ((u128::from(limit) * 3) / 4) as u64;
    collect_pinned_mapped_with_budget(order, pos, budget)
}

fn run_submit(
    ctx: Option<&kernels::Context>,
    order: Vec<Array>,
    pos: &order::Positions,
    roots: &HashSet<*const Node>,
    opts: EvalOptions,
    submit_dispatches: usize,
) -> Result<EvalTicket> {
    let ctx = match ctx { Some(c) => c, None => crate::context()? };
    let t1 = active_t1_thresholds();
    // Storage for nodes computed during this eval but not yet committed to Ready.
    let mut resolved: Resolved = HashMap::default();
    let mut donated_pools: HashSet<*const Storage> = HashSet::new();
    let mut batch = GpuBatch::new();
    batch.pinned_mapped = collect_pinned_mapped(ctx, &order, pos);

    // Fusion plan (`plan::regions`): regions run as one generated dispatch at their first member
    let (region_of, mut regions) = if opts.fuse && !kernels::CUDA_BACKEND
    {
        plan::regions(ctx, &order, pos, roots)?
    } else {
        (vec![None; order.len()], vec![])
    };
    #[cfg(test)]
    region_tests::before_dispatch(&regions);

    timeline::mark("planned");
    // Consume `order` so each node is held only by its consumers (and the batch) once
    // processed; that is what lets mid-eval flushes free intermediates.
    for (idx, node) in order.into_iter().enumerate() {
        let (prim, inputs) = match &*node.0.state() {
            State::Pending { prim, inputs } => (*prim, inputs.clone()),
            State::Ready(_) => continue,
        };
        let prim = if kernels::CUDA_BACKEND && node.device() == Device::Gpu {
            cuda_exact::exact_prim(prim)?
        } else {
            prim
        };
        if let Some(r) = region_of[idx] {
            if let Some(region) = regions[r].take() {
                run_region(ctx, &mut batch, &mut resolved, &region)?;
                if profile_on() {
                    let label = match region.spec.head {
                        Some((_, h)) => format!("fused+{h:?}"),
                        None => "fused elementwise".to_string(),
                    };
                    let detail = profile::region_detail(&label, &region.members, &region.prims);
                    profile_flush(&label, detail, &mut batch, &mut resolved)?;
                }
                if batch.bytes >= BATCH_MAX_BYTES || batch.dispatches >= BATCH_MAX_DISPATCHES {
                    flush_oldest(&mut batch, &mut resolved)?;
                }
                batch.maybe_submit(submit_dispatches);
            }
            let _ = (prim, inputs);
            continue; // computed by its region
        }

        if matches!(prim, Prim::View | Prim::MlaDyadicReady) {
            // Read the source's state once. Share its committed storage if ready, or
            // this eval's pending storage otherwise. A seal-dependent view commits
            // only when both its source and the associated metadata have completed.
            let ready = inputs[0].storage();
            let commit_now = ready.is_some() && inputs.get(1).is_none_or(Array::is_evaluated);
            let storage = ready.or_else(|| resolved.get(&inputs[0].ptr_id()).cloned())
                .ok_or_else(|| Error::Internal("view source used before it was evaluated".into()))?;
            resolved.insert(node.ptr_id(), storage);
            if commit_now {
                commit(&node, &mut resolved)?;
            } else {
                batch.nodes.push(node);
            }
            continue;
        }

        let ins = inputs.iter().map(|i| storage_of(i, &resolved)).collect::<Result<Vec<_>>>()?;
        let out_bytes = node.size() * node.dtype().size();
        match node.device() {
            Device::Gpu => {
                // write_slice may take over dest's buffer if nothing else can observe it:
                // holders = the op's input list + `inputs` here; storage holders = dest's
                // Ready state + `ins` here (any view, other array or pending GPU use adds more)
                // (a donation must be idempotent: a failed eval's nodes stay pending and may run
                // again. write_slice is; an in-place GatedDeltaRule would apply its tokens twice)
                let donate = match prim {
                    Prim::PagedKvWrite { .. } | Prim::PagedKvCopyBlock { .. } => {
                        let pool_ptr = Arc::as_ptr(&ins[0]);
                        let shape_ok = inputs[0].offset() == 0 && inputs[0].is_row_major();
                        let node_refs = Arc::strong_count(&inputs[0].0);
                        if donated_pools.contains(&pool_ptr) {
                            let unaliased = match &*inputs[0].0.state() {
                                State::Pending { .. } => node_refs <= 3,
                                State::Ready(_) => node_refs == 2,
                            };
                            shape_ok && unaliased
                        } else {
                            let ready_unaliased = matches!(
                                &*inputs[0].0.state(),
                                State::Ready(st) if Arc::strong_count(st) == 2 && !st.is_immutable_backing()
                            );
                            if shape_ok && !batch.binds(&ins[0]) && node_refs <= 3 && ready_unaliased {
                                donated_pools.insert(pool_ptr);
                                true
                            } else {
                                false
                            }
                        }
                    }
                    Prim::MlaDyadicSeal { first, .. } if first != 0 && inputs[0].shape() == node.shape() => {
                        inputs[0].donatable(2, 2) && !batch.binds(&ins[0])
                    }
                    Prim::WriteSlice { .. } => !kernels::CUDA_BACKEND && inputs[0].donatable(2, 2) && !batch.binds(&ins[0]),
                    _ => false,
                };
                let out = if donate {
                    IN_PLACE_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    ins[0].clone()
                } else {
                    Arc::new(Storage::alloc(out_bytes)?)
                };
                // Multi-row exact-attention prefill reuses one `(scores, bound)` buffer pair
                // across all layers of the eval (and across chunks via `PREFILL_SCRATCH`), so a
                // 1–4 GiB score scratch neither triggers a 256 MiB batch flush on every layer nor
                // reallocates/evicts from the buffer pool.
                let resident = match prim {
                    Prim::Attention { scale_bits, mask }
                        if !kernels::CUDA_BACKEND && node.size() > 0 && inputs[0].shape()[2] > ATTN_DECODE_MAX_TQ && inputs[1].shape()[2] >= ATTN_PREFILL_MIN_TK =>
                    {
                        let (want_sc, want_bd) = attention::prefill_scratch_bytes(ctx, &node, &inputs, scale_bits, mask)?;
                        let (need_sc, need_bd) = (crate::alloc::bucket(want_sc), crate::alloc::bucket(want_bd));
                        if let Some((sc, bd)) = &batch.prefill_scratch
                            && (sc.buffer().len() < need_sc || bd.buffer().len() < need_bd)
                        {
                            let busy = batch.binds(sc) || batch.binds(bd);
                            if busy {
                                flush(&mut batch, &mut resolved)?;
                            }
                            batch.prefill_scratch = None; // return old buffer before growing
                        }
                        if batch.prefill_scratch.is_none() {
                            let sc = Arc::new(Storage::alloc_prefill_scratch(want_sc)?);
                            let bd = Arc::new(Storage::alloc(want_bd)?);
                            batch.prefill_scratch = Some((sc, bd));
                        }
                        batch.prefill_scratch.clone()
                    }
                    _ => None,
                };
                let dequant = match quant::gguf_prefill_dequant_bytes(prim, &node, &inputs) {
                    Some(want_deq) if node.size() > 0 => {
                        let need_deq = crate::alloc::bucket(want_deq);
                        if let Some(sc) = &batch.dequant_scratch
                            && sc.buffer().len() < need_deq
                        {
                            if batch.binds(sc) {
                                flush(&mut batch, &mut resolved)?;
                            }
                            batch.dequant_scratch = None;
                        }
                        if batch.dequant_scratch.is_none() {
                            batch.dequant_scratch = Some(Arc::new(Storage::alloc(want_deq)?));
                        }
                        batch.dequant_scratch.clone()
                    }
                    _ => None,
                };
                // Bucketed MoE gathers (`gate`, `up`, `down`, and MoE backward VJPs) over
                // the same `idx` tensor share one deterministic `moe_bucket` dispatch + buffer.
                let moe_bucket = match if node.size() > 0 { crate::moe::bucket_spec_with_caps(prim, &node, &inputs, ctx.caps, t1)? } else { None } {
                    Some(spec) => {
                        let idx_off = inputs[1].offset();
                        let dual_k = spec.dual.map_or(0, |d| d.m_cross);
                        let found = batch
                            .moe_buckets
                            .iter()
                            .find(|((st, off, r, ex, b, dm), _)| {
                                Arc::ptr_eq(st, &ins[1]) && (*off, *r, *ex, *b, *dm) == (idx_off, spec.rows, spec.e, spec.bm, dual_k)
                            })
                            .map(|(_, (sc, ind_off, gx, dual))| (sc.clone(), *ind_off, *gx, *dual));
                        match found {
                            Some((sc, ind_off, gx, dual)) => Some((sc, ind_off, gx, dual, false)),
                            None => {
                                let sc = Arc::new(Storage::alloc(spec.bytes)?);
                                batch.moe_buckets.push((
                                    (ins[1].clone(), idx_off, spec.rows, spec.e, spec.bm, dual_k),
                                    (sc.clone(), spec.ind_off, spec.gx, spec.dual),
                                ));
                                Some((sc, spec.ind_off, spec.gx, spec.dual, true))
                            }
                        }
                    }
                    None => None,
                };
                batch.ensure_open(ctx)?;
                let held = batch.keep_alive.len();
                if let Some(open) = &mut batch.open {
                    let mut reads: Vec<&Storage> = ins.iter().map(|s| &**s).collect();
                    let mut writes: Vec<&Storage> = vec![&*out];
                    if let Some((sc, bd)) = &resident {
                        writes.push(&**sc);
                        writes.push(&**bd);
                    }
                    if let Some(sc) = &dequant {
                        writes.push(&**sc);
                    }
                    let mb_arg = match &moe_bucket {
                        Some((sc, _, gx, Some(layout), true)) => {
                            writes.push(&**sc);
                            crate::moe::MoeBucket::DualBuild { sc, layout: *layout, gx: *gx }
                        }
                        Some((sc, _, gx, Some(layout), false)) => {
                            reads.push(&**sc);
                            crate::moe::MoeBucket::DualReuse { sc, layout: *layout, gx: *gx }
                        }
                        Some((sc, ind_off, gx, None, true)) => {
                            writes.push(&**sc);
                            crate::moe::MoeBucket::Build { sc, ind_off: *ind_off, gx: *gx }
                        }
                        Some((sc, ind_off, gx, None, false)) => {
                            reads.push(&**sc);
                            crate::moe::MoeBucket::Reuse { sc, ind_off: *ind_off, gx: *gx }
                        }
                        None => crate::moe::MoeBucket::None,
                    };
                    open.order(&reads, &writes)?;
                    let enc = open.node_encoder()?;
                    let res_refs = resident.as_ref().map(|(sc, bd)| (&**sc, &**bd));
                    let deq_ref = dequant.as_deref();
                    #[cfg(test)]
                    crate::moe::before_bucket_encode(mb_arg)?;
                    let claimed = encode_gpu((ctx, &enc), prim, &node, &inputs, &ins, &out, res_refs, deq_ref, mb_arg, t1, &mut batch.keep_alive)?;
                    let k = enc.dispatch_count();
                    #[cfg(test)]
                    crate::moe::after_bucket_encode(mb_arg, k);
                    if k != claimed {
                        return Err(Error::Internal(format!("{prim:?}: encoded {k} dispatches but reported {claimed}")));
                    }
                    let mut declared = reads;
                    declared.extend_from_slice(&writes);
                    enc.check_bindings(&declared, &batch.keep_alive[held..])?;
                    batch.dispatches += k;
                    batch.open_dispatches += k;
                    count(k, 0);
                    if k != 0 && let Some(registration) = &mut open.registration {
                        registration.record([(&node, prim)]);
                    }
                }
                // memory this node added to the batch: its output unless donated (no new
                // buffer), plus any non-resident scratch the encoder allocated
                let scratch: usize = batch.keep_alive[held..].iter().map(|s| s.buffer().len()).sum();
                let mb_new = moe_bucket.as_ref().map_or(0, |(sc, _, _, _, built)| if *built { sc.buffer().len() } else { 0 });
                let nb = if donate { 0 } else { out_bytes } + scratch + mb_new;
                batch.bytes += nb;
                batch.open_bytes += nb;
                if let Some((sc, bd)) = resident {
                    batch.keep_alive.push(sc);
                    batch.keep_alive.push(bd);
                }
                if let Some(sc) = dequant {
                    batch.keep_alive.push(sc);
                }
                if let Some((sc, _, _, _, _)) = moe_bucket {
                    batch.keep_alive.push(sc);
                }
                resolved.insert(node.ptr_id(), out);
                batch.keep_alive.extend(ins);
                let label = profile_on().then(|| profile::prim_label(ctx, prim, &node, &inputs));
                let detail = label.as_ref().map(|l| profile::node_detail(l, prim, &node));
                batch.nodes.push(node);
                if let (Some(label), Some(detail)) = (label, detail) {
                    profile_flush(&label, detail, &mut batch, &mut resolved)?;
                }
                if batch.bytes >= BATCH_MAX_BYTES || batch.dispatches >= BATCH_MAX_DISPATCHES {
                    flush_oldest(&mut batch, &mut resolved)?;
                }
                batch.maybe_submit(submit_dispatches);
            }
            Device::Cpu => {
                flush(&mut batch, &mut resolved)?;
                let mut out = Storage::alloc(out_bytes)?;
                run_cpu(prim, &node, &inputs, &ins, &mut out)?;
                resolved.insert(node.ptr_id(), Arc::new(out));
                commit(&node, &mut resolved)?;
            }
        }
    }
    timeline::mark("encoded");
    batch.submit();
    Ok(EvalTicket { batch, resolved })
}

fn commit(node: &Array, resolved: &mut Resolved) -> Result<()> {
    let s = resolved.remove(&node.ptr_id()).ok_or_else(|| Error::Internal("committing an unresolved node".into()))?;
    let mut state = node.0.state();
    // Another thread may have evaluated the same node concurrently; results are identical
    // by determinism, so keep the first committed storage (views may already share it).
    if matches!(*state, State::Pending { .. }) {
        // Replacing the state drops the node's inputs: their buffers can now be reused.
        *state = State::Ready(s);
    }
    Ok(())
}

/// Pipelined backpressure flush: waits ONLY on the oldest committed command buffer, and only while a
/// newer one is queued behind it, so its intermediate buffers return to the pool while the GPU keeps running.
fn flush_oldest(batch: &mut GpuBatch, resolved: &mut Resolved) -> Result<()> {
    kernels::metal::check_capture_no_alloc()?;
    while batch.bytes >= BATCH_MAX_BYTES || batch.dispatches >= BATCH_MAX_DISPATCHES {
        // Wait for the oldest command buffer only while a newer one stays queued behind it: waiting
        // for the only one drains the GPU, and its successor then pays the driver's scheduling
        // latency (15 to 50 ms per command buffer at 4096 prefill tokens, 0.5 s of a 3.1 s
        // forward). The open command buffer joins the queue once it holds a quarter of the byte
        // limit (or at SUBMIT_DISPATCHES). Worst case with node-sized outputs: the waited-for buffer
        // (up to the limit plus the node that crossed it), the queued one and the open one are alive
        // together, about twice the limit (measured 384 MiB for 96 MiB nodes,
        // tests/flush_pipeline.rs); `kvcache::estimate` counts that (`EVAL_FLUSH_BYTES`).
        if batch.open_bytes >= BATCH_MAX_BYTES / 4 || batch.open_dispatches >= BATCH_MAX_DISPATCHES {
            batch.submit();
        }
        if batch.inflight.len() < 2 {
            break;
        }
        let mut f = batch.inflight.remove(0);
        batch.bytes = batch.bytes.saturating_sub(f.bytes);
        batch.dispatches = batch.dispatches.saturating_sub(f.dispatches);
        f.wait()?;
        for n in std::mem::take(&mut f.nodes) {
            commit(&n, resolved)?;
        }
    }
    if batch.open.is_none() {
        match batch.inflight.last_mut() {
            // views recorded since the last submit (no dispatch of their own) read buffers that the
            // newest queued command buffer may still be writing: they become Ready when it is waited
            // for, instead of holding their large input storages unaccounted until the next flush
            Some(last) => last.nodes.extend(std::mem::take(&mut batch.nodes)),
            None => {
                for n in std::mem::take(&mut batch.nodes) {
                    commit(&n, resolved)?;
                }
                batch.bytes = 0;
                batch.dispatches = 0;
                batch.keep_alive.clear();
            }
        }
    }
    Ok(())
}

/// Commit the open command buffer, wait for every one in flight (in commit order), and make
/// their nodes Ready. After a GPU error, the failed buffer's nodes and every later one's stay
/// pending (later work may have read its results); all are still waited for before their
/// inputs are released.
fn flush(batch: &mut GpuBatch, resolved: &mut Resolved) -> Result<f64> {
    let mut seconds = 0.0;
    batch.submit();
    batch.bytes = 0;
    batch.dispatches = 0;
    for mut f in std::mem::take(&mut batch.inflight) {
        seconds += f.wait()?; // on error, the remaining entries drop here: each waits first
        for n in std::mem::take(&mut f.nodes) {
            commit(&n, resolved)?;
        }
        // GPU work done: f's inputs may return to the pool
    }
    // views recorded while no command buffer was open (their sources' buffers were waited
    // for above): no dispatch of their own
    for n in std::mem::take(&mut batch.nodes) {
        commit(&n, resolved)?;
    }
    batch.keep_alive.clear();
    Ok(seconds)
}

#[cfg(test)]
mod plan_cache_tests;
#[cfg(test)]
mod mapped_pin_tests;
