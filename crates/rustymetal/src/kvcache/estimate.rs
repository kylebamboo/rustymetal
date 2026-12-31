//! KV memory accounting: [`estimate`] and [`check_memory`] (docs/inference.md, "KV cache").
//!
//! Every term follows a code path: the stores ([`KvCacheConfig::rows_at`]), the old buffers a
//! growth keeps alive until eval's next batch flush, what a chunked call keeps for its
//! rollback (`KvCache::begin_chunk`: saved ring rows on the GPU, the whole stores on the CPU),
//! and the multi-row attention temporaries of the layers alive before a flush releases them
//! (`ceil(256 MiB / per layer) + 1` layers, at most every layer).

use super::{KV_MIN_CAPACITY, KV_GROWTH_STEP, KvCacheConfig, KvQuant, block_rows};
use crate::{Device, Dtype, Error, Result};
use kernels::metal::PAGE_SIZE;

/// Bytes of outputs eval can hold before the inputs they consumed are released. Eval's batch flush
/// (`BATCH_MAX_BYTES`, 256 MiB, in eval.rs) starts once the outputs since the last flush reach
/// that, but it waits for the oldest command buffer only while a newer one is queued behind it: the
/// waited-for buffer (up to the limit), the queued one and the open one (submitted at a quarter of
/// the limit, plus the node that crossed it) are all alive, so with node-sized outputs the real
/// worst case is about twice the limit. Counted as two limits; a release comes up to three command
/// buffers later than a single-limit count says.
const EVAL_FLUSH_BYTES: usize = 2 * (256 << 20);

/// Physical rows of a model-defined SWA ring, including rollback slack and 64-row alignment.
pub fn swa_ring_rows(window: usize, prefill_chunk: Option<usize>) -> usize {
    window.saturating_add(prefill_chunk.unwrap_or(0).max(1024)).saturating_add(63) & !63
}

/// The model dimensions a KV estimate needs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvDims {
    pub layers: usize,
    /// Query heads (the multi-row window schedule's scores have one row per query head).
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Activation dtype.
    pub dt: Dtype,
    /// The model's device: the CPU stream keeps a chunked call's rollback state differently
    /// (and allocates no GPU attention scratch).
    pub device: Device,
    /// The attention implementation (`LlamaModel::attn_impl`): flash attention allocates no
    /// score scratch.
    pub attn: crate::AttnImpl,
}

impl KvDims {
    pub(crate) fn flash(layers: usize, heads: usize, kv_heads: usize, head_dim: usize, dt: Dtype, device: Device) -> Self {
        Self { layers, heads, kv_heads, head_dim, dt, device, attn: crate::AttnImpl::Flash }
    }
}

/// How a cache is used after its first call: whether [`estimate`] must allow for the
/// rollback copies of a later chunked call.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvUse {
    /// One prompt call, then single-token decode steps (`generate`, `bench_long`): no later
    /// call runs as several chunks, so no rollback copies.
    PromptThenDecode,
    /// Later calls of any length (multi-turn chat): a later chunked call saves ring rows.
    MultiTurn,
}

/// KV memory of a model at a context length in a mode (see [`estimate`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvEstimate {
    /// K + V bytes per cached token, all layers (one stored row each).
    pub bytes_per_token: usize,
    /// Storage rows reserved per layer at that context.
    pub rows: usize,
    /// K + V bytes reserved, all layers (each store a page-rounded buffer).
    pub bytes: usize,
    /// Old buffers alive while the cache grows to `rows`: 0 if the first call already
    /// allocates them. A growth replaces each layer's K and V store by a larger one; the old
    /// store is released at eval's next batch flush (256 MiB of outputs), so at most
    /// `ceil(256 MiB / new store)` old stores (of at most the previous capacity) are alive
    /// together, and never more than every layer's two.
    pub growth_bytes: usize,
    /// Window mode with [`KvUse::MultiTurn`]: the ring rows a later chunked call (more than
    /// `chunk` tokens) saves so a failure can be rolled back: rows still visible when the
    /// call starts that its chunks overwrite, at most `min(W - 1, (context - S - chunk -
    /// 1) / 2, context - prompt - chunk - 1)` per layer, saved as one buffer per layer and
    /// chunk (each rounded up to a 16 KiB page). On the CPU stream (which never writes in
    /// place) the call instead holds the stores it started from whole, until it commits or
    /// rolls back: exactly the K and V stores of every layer at its start, as allocated
    /// (page-rounded), the largest at the latest start, `context - chunk - 1` tokens, i.e.
    /// `rows_at(context - chunk - 1)` rows. When the call grows the stores, the grown-out-of
    /// buffers are these (kept for the call, not freed at a flush). 0 in full mode (rows
    /// below the length are never rewritten) and with [`KvUse::PromptThenDecode`].
    pub checkpoint_bytes: usize,
    /// Temporaries of the multi-row (prefill) KV attention beyond the stores: exact attention
    /// only (flash reads the stores, packed rows included: 0). Per layer: full
    /// quantised mode dequantises every cached row of the layer to dense K and V; window mode
    /// gathers the call's key range (at most `S + W + chunk - 1` rows, dequantised when
    /// quantised) and runs the scores and probabilities in blocks (two blocks of at most
    /// 128 MiB, or of one query row when a row is larger). A layer's temporaries are released
    /// at eval's next batch flush (256 MiB of outputs) after its attention, so the next
    /// layers' overlap them: `ceil(256 MiB / per layer) + 1` layers, at most every layer.
    /// A 16-bit store (docs/FP_CONTRACT_KV_DTYPE.md) adds per layer, in every mode and flash
    /// included, a call's new K and V rows rounded to it (the conversion buffers; a chunk's
    /// rows, or the prompt's without a chunk) and, in exact window mode only, the gathered
    /// range in the store dtype before its f32 widening.
    pub transient_bytes: usize,
    /// Full and quantised-full modes: the attention nodes' own buffers. Exact attention on the
    /// GPU: the score scratch of its schedule (`eval/attention.rs`; per node a bounded block,
    /// `s` at a call's query rows and key count). A node's scratch counts towards eval's batch
    /// flush (256 MiB) and is released by it: equal nodes (one evaluation) leave
    /// `min(ceil(256 MiB / s), layers) · s` alive, any nodes of at most `s` at most
    /// `s + min(256 MiB, (layers - 1) · s)`. Flash attention on the GPU (where it runs:
    /// docs/FP_CONTRACT_FLASH_KV.md; a refused combination is counted as exact,
    /// conservatively): its split decode's segment partials, likewise; it has no dense or
    /// gathered temporaries (one node reads the stores, packed rows included).
    /// The CPU stream: one node's copies of q, k, v (stored bits and f32) and its output rows,
    /// K and V over the stores' capacity. 0 for exact window mode (its blocks are in
    /// `transient_bytes`); flash window mode counts its decode partials over the sink and
    /// window segments, or the CPU stream's copies. `check_memory` reports this as "attention
    /// buffers".
    pub attention_scratch_bytes: usize,
    /// `bytes + growth_bytes + checkpoint_bytes + transient_bytes + attention_scratch_bytes`:
    /// what [`check_memory`] counts.
    pub peak_bytes: usize,
}

/// Rows of the growth step below `rows` (the capacity a cache of `rows` rows grew from), or 0
/// if `rows` is the first allocation's size.
pub(crate) fn rows_before_growth(rows: usize) -> usize {
    if rows <= KV_MIN_CAPACITY {
        0
    } else if rows <= KV_GROWTH_STEP {
        (rows - 1).next_power_of_two() / 2
    } else {
        (rows - 1) / KV_GROWTH_STEP * KV_GROWTH_STEP
    }
}

/// KV bytes of model `m` for a cache whose first forward call has `prompt` tokens and which
/// then reaches `context` tokens, in mode `cfg`. Full mode reserves
/// [`KvCacheConfig::rows_at`] rows; window mode at most `S + W + chunk`. The peak adds the
/// growth overlap, the rollback copies of a chunked call and the prefill attention
/// temporaries (see [`KvEstimate`]); `usage` says whether later chunked calls happen.
pub fn estimate(m: &KvDims, prompt: usize, context: usize, cfg: &KvCacheConfig, usage: KvUse) -> KvEstimate {
    estimate_reserved(m, prompt, context, 0, cfg, usage)
}

/// Per-side `(qs_or_single_row_bytes, meta_row_bytes)` for one layer and side (`is_v`), where
/// `meta_row_bytes == 0` means a single backing buffer and `meta_row_bytes > 0` means split-plane
/// SoA `(qs: U32, meta: F16)` (`34 B / 64 dims` = `4.25 bpw`).
fn side_plane_row_bytes(q: Option<KvQuant>, is_v: bool, head_dim: usize, cfg: &KvCacheConfig, dt: Dtype) -> (usize, usize) {
    match q {
        Some(KvQuant::Tq4) => ((head_dim / 8) * 4, (head_dim / 64) * 2),
        Some(KvQuant::TqK8V4) if is_v => ((head_dim / 8) * 4, (head_dim / 64) * 2),
        Some(KvQuant::TqK8V4) => (KvQuant::Q8.row_words(head_dim, dt) * 4, 0),
        Some(other) => (other.row_words(head_dim, dt) * 4, 0),
        None => (head_dim * cfg.store_dt(dt).size(), 0),
    }
}

/// Page-rounded allocation bytes for one side (`K` or `V`) of layer `l` at `rows`.
fn side_bucketed_bytes(m: &KvDims, cfg: &KvCacheConfig, l: usize, is_v: bool, rows: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    let q = cfg.layer_quant(l, m.layers);
    let (main_rb, meta_rb) = side_plane_row_bytes(q, is_v, m.head_dim, cfg, m.dt);
    let main_b = crate::alloc::bucket(m.kv_heads.saturating_mul(rows).saturating_mul(main_rb));
    if meta_rb == 0 {
        main_b
    } else {
        let meta_b = crate::alloc::bucket(m.kv_heads.saturating_mul(rows).saturating_mul(meta_rb));
        main_b.saturating_add(meta_b)
    }
}

/// Total K + V page-rounded store bytes across all `m.layers` at `rows`.
fn total_bucketed_bytes(m: &KvDims, cfg: &KvCacheConfig, rows: usize) -> usize {
    if rows == 0 || m.layers == 0 {
        return 0;
    }
    (0..m.layers).fold(0usize, |acc, l| {
        acc.saturating_add(side_bucketed_bytes(m, cfg, l, false, rows))
            .saturating_add(side_bucketed_bytes(m, cfg, l, true, rows))
    })
}

/// Total K + V bytes per cached token across all `m.layers` (accounting for boundary-layer Q8
/// protection and split-plane `f16 meta` on TQ4 / TqK8V4).
fn total_bytes_per_token(m: &KvDims, cfg: &KvCacheConfig) -> usize {
    (0..m.layers).fold(0usize, |acc, l| {
        let q = cfg.layer_quant(l, m.layers);
        let (k0, k1) = side_plane_row_bytes(q, false, m.head_dim, cfg, m.dt);
        let (v0, v1) = side_plane_row_bytes(q, true, m.head_dim, cfg, m.dt);
        let row_bytes = k0.saturating_add(k1).saturating_add(v0).saturating_add(v1);
        acc.saturating_add(m.kv_heads.saturating_mul(row_bytes))
    })
}

/// [`estimate`] for a cache that [`KvCache::reserve`](crate::kvcache::KvCache::reserve)s `reserve` tokens before its
/// first append (0: no hint): the stores are allocated for `max(first call, reserve)` tokens, so a reserve of
/// `context` or more leaves no growth overlap, and `rows` / `bytes` follow `max(context, reserve)`. Only stores
/// that are sized by `KvCache::rows_at` honour a hint (see `LlamaModel::kv_estimate_reserved`).
pub fn estimate_reserved(m: &KvDims, prompt: usize, context: usize, reserve: usize, cfg: &KvCacheConfig, usage: KvUse) -> KvEstimate {
    if let Some((k, v)) = cfg.quant.and_then(KvQuant::sealed_widths) {
        return super::tq4::sealed::estimate(m, prompt, context, reserve, cfg, usage, [k, v]);
    }
    if cfg.quant == Some(KvQuant::Auto) {
        return estimate_reserved(m, prompt, context, reserve, &KvCacheConfig { quant: None, ..*cfg }, usage);
    }
    let is_tq4 = cfg.quant.is_some_and(|q| q.is_tq4());
    let per_row = cfg.row_bytes(m.head_dim, m.dt);
    let bytes_per_token = total_bytes_per_token(m, cfg);
    let rows = cfg.rows_at(context.max(reserve));
    let store = |r: usize| m.kv_heads.saturating_mul(r).saturating_mul(per_row);
    // each backing plane (K/V single store, or SoA `qs` + `meta` on TQ4) is page-rounded
    let bytes = total_bucketed_bytes(m, cfg, rows);
    // the first call allocates rows_at(its tokens) (a chunked one: its first chunk) directly
    let first = cfg.chunk().map_or(prompt, |c| prompt.min(c)).clamp(1, context.max(1));
    let growth_bytes = if cfg.rows_at(first.max(reserve)) < rows {
        let prev = rows_before_growth(rows);
        if is_tq4 {
            let mut sides = Vec::with_capacity(2 * m.layers);
            for l in 0..m.layers {
                let q = cfg.layer_quant(l, m.layers);
                for is_v in [false, true] {
                    let (a, b) = side_plane_row_bytes(q, is_v, m.head_dim, cfg, m.dt);
                    let rb = a.saturating_add(b);
                    sides.push((
                        m.kv_heads.saturating_mul(rows).saturating_mul(rb),
                        m.kv_heads.saturating_mul(prev).saturating_mul(rb),
                    ));
                }
            }
            let (mut lo, mut acc_new, mut acc_old, mut best) = (0usize, 0usize, 0usize, 0usize);
            for &(nb, ob) in &sides {
                acc_new = acc_new.saturating_add(nb);
                acc_old = acc_old.saturating_add(ob);
                best = best.max(acc_old);
                while acc_new >= EVAL_FLUSH_BYTES && lo < sides.len() {
                    acc_new = acc_new.saturating_sub(sides[lo].0);
                    acc_old = acc_old.saturating_sub(sides[lo].1);
                    lo += 1;
                }
            }
            best
        } else {
            let alive = EVAL_FLUSH_BYTES.div_ceil(store(rows).max(1)).min(2 * m.layers);
            alive.saturating_mul(store(prev))
        }
    } else {
        0
    };
    let c = cfg.chunk().unwrap_or(context);
    let checkpoint_bytes = match (cfg.window, usage) {
        // a later chunked call (more than `chunk` tokens) onto a cache holding the prompt
        (Some(_), KvUse::MultiTurn) if m.device == Device::Cpu => match context.checked_sub(c + 1) {
            Some(start) if start >= prompt.max(1) => total_bucketed_bytes(m, cfg, cfg.rows_at(start.max(reserve))),
            _ => 0,
        },
        (Some(w), KvUse::MultiTurn) => {
            let lim = context.saturating_sub(cfg.sinks + c + 1) / 2;
            let saved = w.saturating_sub(1).min(lim).min(context.saturating_sub(prompt).saturating_sub(c + 1));
            // one buffer per layer and chunk that saves (the rows can straddle one more chunk)
            let buffers = if saved == 0 { 0 } else { m.layers.saturating_mul(saved.div_ceil(c.max(1)) + 1) };
            bytes_per_token.saturating_mul(saved).saturating_add(buffers.saturating_mul(PAGE_SIZE))
        }
        _ => 0,
    };
    // dense K + V rows of one layer
    let dense = |n: usize| 2usize.saturating_mul(m.kv_heads).saturating_mul(n).saturating_mul(m.head_dim * m.dt.size());
    // ... and in a 16-bit store's dtype (0 without one: no conversion)
    let sdt = cfg.store_dt(m.dt);
    let narrow = |n: usize| if sdt == m.dt { 0 } else { 2usize.saturating_mul(m.kv_heads).saturating_mul(n).saturating_mul(m.head_dim * sdt.size()) };
    let call = if usage == KvUse::PromptThenDecode { c.min(prompt) } else { c.min(context) }.max(1);
    // flash where it runs (crate::flash::kv_supported): one node reading the stores
    let flash = m.attn == crate::AttnImpl::Flash && crate::flash::kv_supported(cfg.window.is_some(), cfg.quant).is_ok();
    let transient_bytes = if is_tq4 {
        // Fused TQ4 attention reads `(qs, meta)` directly (0 dense dequant transient); only
        // boundary-protected Q8 layers dequantise under non-flash Exact attention.
        if flash || cfg.max_rows().is_some() {
            0
        } else {
            let n_prot = (0..m.layers).filter(|&l| cfg.layer_quant(l, m.layers) == Some(KvQuant::Q8)).count();
            if n_prot == 0 {
                0
            } else {
                let per = dense(context);
                let alive = (EVAL_FLUSH_BYTES.div_ceil(per.max(1)) + 1).min(n_prot);
                per.saturating_mul(alive)
            }
        }
    } else {
        // a 16-bit store's conversion buffers in every mode, flash included
        let per_layer = narrow(call).saturating_add(match (cfg.max_rows(), cfg.quant) {
            (None, None) => 0, // attention reads the stores directly
            _ if flash => 0,   // flash reads the stores (packed rows included) directly
            (None, Some(_)) => dense(context),
            (Some(mr), quant) => {
                let keys = context.min(mr - 1);
                // the packed gather (quantised), its dense copy, a scores and a probabilities block
                let packed = if quant.is_some() { 2usize.saturating_mul(store(keys)) } else { 0 };
                let (t, row) = (c.min(context).max(1), m.heads.saturating_mul(keys).saturating_mul(m.dt.size()));
                let block = block_rows(row, t).saturating_mul(row);
                dense(keys).saturating_add(packed).saturating_add(narrow(keys)).saturating_add(2usize.saturating_mul(block))
            }
        });
        let layers = if per_layer == 0 { 0 } else { (EVAL_FLUSH_BYTES.div_ceil(per_layer) + 1).min(m.layers) };
        per_layer.saturating_mul(layers)
    };
    let attention_scratch_bytes = if cfg.max_rows().is_some() && !flash {
        0 // exact window mode: the multi-row schedule's blocks are in transient_bytes
    } else {
        let win = cfg.window.map(|w| (cfg.sinks, w));
        attention_scratch(m, prompt, context, c, rows, flash, usage, win, sdt)
    };
    let peak_bytes = bytes.saturating_add(growth_bytes).saturating_add(checkpoint_bytes).saturating_add(transient_bytes).saturating_add(attention_scratch_bytes);
    KvEstimate { bytes_per_token, rows, bytes, growth_bytes, checkpoint_bytes, transient_bytes, attention_scratch_bytes, peak_bytes }
}

/// [`KvEstimate::attention_scratch_bytes`] in full and quantised-full modes and flash window
/// mode; `c` is the chunk, `capacity` the stores' rows at `context`, `flash` whether flash
/// attention runs, `win` the (sinks, window) of window mode, `sdt` the dtype of stored K and V
/// values (a 16-bit store's, or the activation dtype).
#[allow(clippy::too_many_arguments)]
fn attention_scratch(m: &KvDims, prompt: usize, context: usize, c: usize, capacity: usize, flash: bool, usage: KvUse, win: Option<(usize, usize)>, sdt: Dtype) -> usize {
    let (step, prompt) = (c.max(1), prompt.max(1));
    // the decode steps' (one row) or the later calls' (up to a chunk) query rows
    let later_rows = if usage == KvUse::PromptThenDecode { 1 } else { c.min(context).max(1) };
    if m.device == Device::Cpu {
        // the CPU stream, one node at a time (exact and flash alike): q's rows and the output
        // rows (f32 / u32), K and V gathered to f32, and the stored bits it gathers them from (a
        // u32 per element, plus a u16 copy for 16-bit dtypes) over a store's whole span: up to
        // every KV head's `capacity` rows (a head-strided view of the store; a quantised cache's
        // decode dequantises every stored row). Conservatively at `capacity` keys throughout.
        let bits = |dt: Dtype| 4 + if dt.size() < 4 { 2 } else { 0 };
        let kv = m.kv_heads.saturating_mul(capacity).saturating_mul(m.head_dim);
        let q = m.heads.saturating_mul(step.min(prompt).max(later_rows)).saturating_mul(m.head_dim);
        return q.saturating_mul(2 * 4 + bits(m.dt)).saturating_add(kv.saturating_mul(2 * 4 + bits(sdt)));
    }
    // A node's scratch counts towards eval's batch flush, which releases it: the nodes before
    // the last one since a flush hold less than EVAL_FLUSH_BYTES. Within one evaluation every
    // attention node has the same shapes, so `alive_eq(s)` nodes of `s` bytes (at most one per
    // layer) are alive. That is not monotonic in `s`: below EVAL_FLUSH_BYTES it is at most
    // `alive_any(s)`, sound for any sizes <= s and nondecreasing.
    let alive_eq = |s: usize| if s == 0 { 0 } else { EVAL_FLUSH_BYTES.div_ceil(s).min(m.layers).saturating_mul(s) };
    let alive_any = |s: usize| s.saturating_add(EVAL_FLUSH_BYTES.min(m.layers.saturating_sub(1).saturating_mul(s)));
    if flash {
        // flash attention (a refused combination is counted as exact): only its split decode
        // (at most 4 rows over more than one segment of keys) allocates, the segment partials
        // (m, l, o[D]) in f32 (flash.rs): a prompt of at most 4 rows or a chunked prompt's
        // short last chunk, then decode steps or later calls
        let partials = |tq: usize, tk: usize| {
            let seg = reference::flash_attention::SEGMENT;
            // window mode dispatches only the sink and window segments (flash::kv_segments): at
            // most ceil(S / 128) and the segments of W + tq - 1 positions, one more if unaligned
            let segments = tk.div_ceil(seg).min(win.map_or(usize::MAX, |(s, w)| s.div_ceil(seg) + (w + tq).div_ceil(seg) + 1));
            if tq == 0 || tq > 4 || segments <= 1 { 0 } else { crate::alloc::bucket(m.heads.saturating_mul(tq).saturating_mul(segments).saturating_mul((m.head_dim + 2) * 4)) }
        };
        let prompt_calls = partials(prompt.min(step), prompt).max(partials(prompt % step, prompt));
        return alive_any(prompt_calls.max(partials(later_rows.min(4), context)));
    }
    // Exact attention: multi-row prefill calls (`tq > 4`) share one resident `(scores, bound)`
    // scratch pair across all layers of the eval (and across chunks via `PREFILL_SCRATCH`), while
    // decode calls (`tq <= 4`) allocate pooled per-node scratch bounded by `alive_eq` / `alive_any`.
    const DECODE_MAX_TQ: usize = 4;
    let max_buffer = crate::context().map_or(usize::MAX, |ctx| ctx.max_buffer_length);
    let bound = |tq: usize, tk: usize| crate::eval::attention_scratch_bound(m.heads, tq.max(1), tk.max(1), m.dt.size(), max_buffer);
    let one_resident = |s: usize| if m.layers == 0 { 0 } else { s };
    // full chunks j = 0 .. n: `step` rows over (j + 1) · step keys; then `rest` rows
    let (n, rest) = (prompt / step, prompt % step);
    let full = |j: usize| bound(step, (j + 1).saturating_mul(step));
    let full_peak = if n == 0 {
        0
    } else if step > DECODE_MAX_TQ {
        one_resident(full(n - 1)) // monotonic in keys, one resident scratch across all layers
    } else {
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if full(mid) < EVAL_FLUSH_BYTES { lo = mid + 1 } else { hi = mid }
        }
        let below = if lo > 0 { alive_any(full(lo - 1)) } else { 0 };
        below.max(alive_eq(full(n - 1)))
    };
    let partial = if rest == 0 {
        0
    } else if rest > DECODE_MAX_TQ {
        one_resident(bound(rest, prompt))
    } else {
        alive_eq(bound(rest, prompt))
    };
    let later_decode = alive_any(bound(later_rows.min(DECODE_MAX_TQ), context));
    let later_prefill = if later_rows > DECODE_MAX_TQ { one_resident(bound(later_rows, context)) } else { 0 };
    full_peak.max(partial).max(later_decode).max(later_prefill)
}

/// Fraction of Metal's recommended working set that weights plus KV may use.
pub const WORKING_SET_FRACTION: f64 = 0.9;

/// Refuse a context whose peak KV estimate ([`KvEstimate::peak_bytes`]: stores, growth
/// overlap, rollback copies, prefill temporaries) plus `weight_bytes` exceeds
/// [`WORKING_SET_FRACTION`] of the device's recommended working set (or of physical memory,
/// if smaller). Returns the limit.
pub fn check_memory(weight_bytes: usize, kv: &KvEstimate) -> Result<u64> {
    let info = crate::device_info()?;
    let mut limit = (info.recommended_working_set as f64 * WORKING_SET_FRACTION) as u64;
    if let Some(p) = info.physical_memory {
        limit = limit.min((p as f64 * WORKING_SET_FRACTION) as u64);
    }
    let want = u128::from(weight_bytes as u64) + u128::from(kv.peak_bytes as u64);
    if want > u128::from(limit) {
        let gb = |b: u64| b as f64 / 1e9;
        return Err(Error::Unsupported(format!(
            "weights {:.1} GB + KV cache {:.1} GB at peak ({:.1} GB stored, {:.1} GB while growing, {:.1} GB rollback copies, {:.1} GB prefill temporaries, {:.1} GB attention buffers; {} rows/layer, {} bytes/token) exceed {:.0}% of the recommended working set ({:.1} GB): use a window, KV quantisation or a shorter context",
            gb(weight_bytes as u64),
            gb(kv.peak_bytes as u64),
            gb(kv.bytes as u64),
            gb(kv.growth_bytes as u64),
            gb(kv.checkpoint_bytes as u64),
            gb(kv.transient_bytes as u64),
            gb(kv.attention_scratch_bytes as u64),
            kv.rows,
            kv.bytes_per_token,
            WORKING_SET_FRACTION * 100.0,
            gb(limit)
        )));
    }
    Ok(limit)
}

/// Memory accounting for [`KvCache::shrink_to`](super::KvCache::shrink_to) /
/// [`KvCache::shrink_to_fit`](super::KvCache::shrink_to_fit) (`docs/COMPACTION.md` milestone 3).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShrinkEstimate {
    /// Storage rows kept per layer after clamping `target_rows` to `[min_keep, cap]`.
    pub keep_rows: usize,
    /// Total K + V store bytes across all layers before shrinking (page-rounded).
    pub bytes_before: usize,
    /// Total K + V store bytes across all layers after shrinking (page-rounded).
    pub bytes_after: usize,
    /// Net Metal bytes returned past `POOL` (`bytes_before - bytes_after`).
    pub released_bytes: usize,
    /// Peak owned KV bytes during the layer-by-layer shrink: `bytes_before` + one layer's
    /// new K and V stores + the shared `U32 [Hkv * keep_rows]` gather index buffer.
    pub peak_bytes: usize,
}

/// Estimate bytes before/after, released bytes, and peak owned memory for shrinking a standard
/// K/V cache (`m` / `cfg`) of `len` tokens and `cap` reserved rows per layer
/// ([`KvCache::capacity`](super::KvCache::capacity)) toward `target_rows` (`0` for `shrink_to_fit`).
///
/// Assumes uniform `cap` across all `m.layers` attention layers (conservatively over-counts after
/// a partial shrink failure that left mixed per-layer capacities).
pub fn shrink_estimate(
    m: &KvDims,
    len: usize,
    cap: usize,
    target_rows: usize,
    cfg: &KvCacheConfig,
) -> ShrinkEstimate {
    let min_keep = match cfg.max_rows() {
        Some(mr) => len.min(mr),
        None => len,
    };
    let keep_rows = target_rows.max(min_keep).min(cap);
    let bytes_before = total_bucketed_bytes(m, cfg, cap);
    if m.layers == 0 || keep_rows >= cap {
        return ShrinkEstimate {
            keep_rows: cap,
            bytes_before,
            bytes_after: bytes_before,
            released_bytes: 0,
            peak_bytes: bytes_before,
        };
    }
    if keep_rows == 0 {
        return ShrinkEstimate {
            keep_rows: 0,
            bytes_before,
            bytes_after: 0,
            released_bytes: bytes_before,
            peak_bytes: bytes_before,
        };
    }
    let bytes_after = total_bucketed_bytes(m, cfg, keep_rows);
    let released_bytes = bytes_before.saturating_sub(bytes_after);
    let max_layer_after = (0..m.layers)
        .map(|l| side_bucketed_bytes(m, cfg, l, false, keep_rows).saturating_add(side_bucketed_bytes(m, cfg, l, true, keep_rows)))
        .max()
        .unwrap_or(0);
    let idx_bytes = crate::alloc::bucket(m.kv_heads.saturating_mul(keep_rows).saturating_mul(4));
    let peak_bytes = bytes_before
        .saturating_add(max_layer_after)
        .saturating_add(idx_bytes);
    ShrinkEstimate { keep_rows, bytes_before, bytes_after, released_bytes, peak_bytes }
}

/// Peak owned KV bytes during [`KvCache::shrink_to`](super::KvCache::shrink_to) /
/// [`KvCache::shrink_to_fit`](super::KvCache::shrink_to_fit) (shorthand for
/// [`shrink_estimate`]`(...).peak_bytes`).
pub fn shrink_peak_bytes(
    m: &KvDims,
    len: usize,
    cap: usize,
    target_rows: usize,
    cfg: &KvCacheConfig,
) -> usize {
    shrink_estimate(m, len, cap, target_rows, cfg).peak_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_dims(layers: usize) -> KvDims {
        KvDims {
            layers,
            heads: 4,
            kv_heads: 2,
            head_dim: 64,
            dt: Dtype::BF16,
            device: Device::Gpu,
            attn: crate::AttnImpl::Exact,
        }
    }

    #[test]
    fn shrink_estimate_early_return_branches() {
        let cfg = KvCacheConfig::default();

        // Branch 1: `m.layers == 0` -> zero bytes before/after/released/peak, `keep_rows == cap`
        let zero_layers = shrink_estimate(&sample_dims(0), 100, 256, 0, &cfg);
        assert_eq!(
            zero_layers,
            ShrinkEstimate {
                keep_rows: 256,
                bytes_before: 0,
                bytes_after: 0,
                released_bytes: 0,
                peak_bytes: 0,
            }
        );
        assert_eq!(shrink_peak_bytes(&sample_dims(0), 100, 256, 0, &cfg), 0);

        // Branch 2: `keep_rows >= cap` (`target_rows >= cap` or wrapped `min_keep >= cap`) -> no-op
        let dims = sample_dims(2);
        let expected_before = 4 * crate::alloc::bucket(2 * 256 * 64 * 2);
        for target in [256usize, 257, 1024] {
            let est = shrink_estimate(&dims, 100, 256, target, &cfg);
            assert_eq!(
                est,
                ShrinkEstimate {
                    keep_rows: 256,
                    bytes_before: expected_before,
                    bytes_after: expected_before,
                    released_bytes: 0,
                    peak_bytes: expected_before,
                }
            );
            assert_eq!(shrink_peak_bytes(&dims, 100, 256, target, &cfg), expected_before);
        }
        let wcfg = KvCacheConfig { window: Some(32), sinks: 4, prefill_chunk: Some(16), ..Default::default() };
        let w_cap = wcfg.max_rows().unwrap_or(0);
        let w_before = 4 * crate::alloc::bucket(2 * w_cap * 64 * 2);
        let wrapped = shrink_estimate(&dims, 80, w_cap, 0, &wcfg);
        assert_eq!(
            wrapped,
            ShrinkEstimate {
                keep_rows: w_cap,
                bytes_before: w_before,
                bytes_after: w_before,
                released_bytes: 0,
                peak_bytes: w_before,
            }
        );

        // Branch 3: `keep_rows == 0` with `cap > 0` -> drops reserved stores without gather/new buffers
        let empty = shrink_estimate(&dims, 0, 256, 0, &cfg);
        assert_eq!(
            empty,
            ShrinkEstimate {
                keep_rows: 0,
                bytes_before: expected_before,
                bytes_after: 0,
                released_bytes: expected_before,
                peak_bytes: expected_before,
            }
        );
        assert_eq!(shrink_peak_bytes(&dims, 0, 256, 0, &cfg), expected_before);
    }

    #[test]
    fn tq4_and_tq_k8v4_accounting_with_boundary_protection() {
        let dims_8b = KvDims {
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            dt: Dtype::BF16,
            device: Device::Gpu,
            attn: crate::AttnImpl::Flash,
        };
        let bf16 = estimate(&dims_8b, 1024, 131_072, &KvCacheConfig::default(), KvUse::PromptThenDecode);
        let q8 = estimate(
            &dims_8b,
            1024,
            131_072,
            &KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
            KvUse::PromptThenDecode,
        );
        let tq4_unprot = estimate(
            &dims_8b,
            1024,
            131_072,
            &KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: false, ..Default::default() },
            KvUse::PromptThenDecode,
        );
        let tq4_prot = estimate(
            &dims_8b,
            1024,
            131_072,
            &KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() },
            KvUse::PromptThenDecode,
        );
        let k8v4_prot = estimate(
            &dims_8b,
            1024,
            131_072,
            &KvCacheConfig { quant: Some(KvQuant::TqK8V4), tq4_protect_boundaries: true, ..Default::default() },
            KvUse::PromptThenDecode,
        );

        // Exact per-token bytes matching 34 B / 64 dims (4.25 bpw, 3.76x vs BF16) + 2L Q8 boundary protection
        assert_eq!(bf16.bytes_per_token, 36 * 8 * 512); // 144.000 KiB/tok
        assert_eq!(q8.bytes_per_token, 36 * 8 * 272); // 76.500 KiB/tok
        assert_eq!(tq4_unprot.bytes_per_token, 36 * 8 * 136); // 38.250 KiB/tok (3.7647x vs BF16)
        assert_eq!(tq4_prot.bytes_per_token, 2 * 8 * 272 + 34 * 8 * 136); // 40.375 KiB/tok
        assert_eq!(k8v4_prot.bytes_per_token, 2 * 8 * 272 + 34 * 8 * 204); // 58.4375 KiB/tok
        assert_eq!(tq4_unprot.transient_bytes, 0);
        assert_eq!(tq4_prot.transient_bytes, 0);
        assert_eq!(k8v4_prot.transient_bytes, 0);

        // Split-plane SoA `bucket(qs) + bucket(meta)` per side on TQ4 vs single-plane Q8 on boundary layers
        let rows = tq4_prot.rows;
        let q8_side = crate::alloc::bucket(8 * rows * 136);
        let tq4_side = crate::alloc::bucket(8 * rows * 64) + crate::alloc::bucket(8 * rows * 4);
        assert_eq!(tq4_prot.bytes, 2 * 2 * q8_side + 34 * 2 * tq4_side);
        assert_eq!(k8v4_prot.bytes, 2 * 2 * q8_side + 34 * (q8_side + tq4_side));
        assert_eq!(tq4_unprot.bytes, 36 * 2 * tq4_side);

        // 32B (64L): 62L TQ4 + 2L Q8 = 70.125 KiB/tok
        let dims_32b = KvDims { layers: 64, ..dims_8b };
        let tq4_32b = estimate(
            &dims_32b,
            1024,
            131_072,
            &KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() },
            KvUse::PromptThenDecode,
        );
        assert_eq!(tq4_32b.bytes_per_token, 71_808); // 70.125 * 1024

        // Non-flash Exact attention: fused TQ4 has 0 transient when unprotected, and only 2L Q8 when protected
        let dims_exact = KvDims { attn: crate::AttnImpl::Exact, ..dims_8b };
        let ex_unprot = estimate(
            &dims_exact,
            512,
            4096,
            &KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: false, ..Default::default() },
            KvUse::PromptThenDecode,
        );
        let ex_prot = estimate(
            &dims_exact,
            512,
            4096,
            &KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() },
            KvUse::PromptThenDecode,
        );
        assert_eq!(ex_unprot.transient_bytes, 0);
        assert_eq!(ex_prot.transient_bytes, 2 * 2 * 8 * 4096 * 128 * 2);

        // Edge cases: 0, 1, 2 layers with boundary protection
        for (l, want_tok) in [(0usize, 0usize), (1, 8 * 272), (2, 2 * 8 * 272)] {
            let d = KvDims { layers: l, ..dims_8b };
            let e = estimate(
                &d,
                16,
                256,
                &KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() },
                KvUse::PromptThenDecode,
            );
            assert_eq!(e.bytes_per_token, want_tok, "layers={l}");
        }
    }
}
