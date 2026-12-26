//! KV cache modes (docs/FP_CONTRACT.md "KV cache modes"): the per-layer key/value cache of
//! [`crate::nn::LlamaModel`], with opt-in modes that are different models from the default:
//!
//! - **full** (default): every position is kept; buffers double from 256 rows.
//! - **window W with S sinks**: query p sees positions `j < S` and `p - j < W`; keys keep the
//!   RoPE position they were written with. Storage is bounded (`S + W + chunk` rows per layer)
//!   and evicted rows are reused as a ring.
//! - **quantised** (8-bit; 4-bit as an experiment): each (token, KV head) row is quantised on
//!   write with MLX's affine scheme in groups of 64 (or 32); attention is defined over the
//!   dequantised cache.
//! - **store dtype** (f32 activations): K/V rounded to bf16 (the default) or f16 on write,
//!   widened on read; `store_dtype` f32 opts out (docs/FP_CONTRACT_KV_DTYPE.md).
//!
//! Each mode is exact GPU == CPU under its own definition. [`estimate`] gives the cache's
//! memory for a model, context and mode; [`check_memory`] refuses a context that would not fit.
//!
//! ```ignore
//! let cfg = KvCacheConfig { window: Some(32768), sinks: 4, quant: Some(KvQuant::Q8), ..Default::default() };
//! let mut cache = model.new_cache_with(cfg)?;
//! let logits = model.forward(&prompt, &mut cache, true)?; // long prompts run in chunks
//! ```

#[cfg(test)]
use crate::alloc::Storage;
use crate::array::Array;
use crate::{AttnMask, Dtype, Error, Result};
pub use reference::kvcache::{Layout as KvLayout, Quant as KvQuant};

mod checkpoint;
pub(crate) mod deepseek41;
mod commit;
mod encode;
pub(crate) use encode::encode_gpu;
pub use checkpoint::checkpoints_taken;
#[doc(hidden)]
pub use checkpoint::KvSharedPrefix;
pub(crate) use checkpoint::{KvPrefixSnapshot, KvSpecSteps};
mod estimate;
mod mm;
mod ops;
mod paged_ops;
mod pool_alloc;
pub(crate) use paged_ops::{encode_gpu as encode_gpu_paged, run_cpu as run_cpu_paged};
pub(crate) mod persist;
pub mod rewind;
pub(crate) mod shared_trunk;
mod shift;
mod shrink;
pub(crate) use shared_trunk::{
    LayerTrunkView, MIN_RADIX_TRUNK_LEN, SharedKvTrunk, TrunkGroupKey, next_radix_trunk_owner_id,
    radix_trunk_resident_bytes, radix_trunk_resident_bytes_for_owner,
};
pub(crate) use shift::context_shift_unsupported;
pub mod pool;
pub use pool::{BlockAllocator, KV_BLOCK_SIZE, PagedKvPool, PagedSeq, PagedWriteTx, SeqBlocks};
pub(crate) use ops::run_cpu;
pub(crate) mod store;
pub(crate) use store::{kernel_dt, operand_ok, reject_tq4_draft_or_mtp};
pub use store::{
    ERR_DRAFT_MTP_TQ4, ERR_TQ4_PROTECT_REQUIRES_TQ4, check_flash_kv, kv_quant_name, parse_kv_dtype,
    parse_kv_quant, resolve_kv_config, resolve_kv_config_with_notice, validate_tq4_protect_flag,
};
pub(crate) mod tq4;
pub use tq4::KvPlane;
pub use tq4::dyadic::{DyadicLayerState, DyadicRope, DyadicSparseConfig};
pub(crate) use tq4::{KvLayer, encode_gpu as encode_gpu_tq4, run_cpu as run_cpu_tq4};
pub use estimate::{
    KvDims, KvEstimate, KvUse, ShrinkEstimate, WORKING_SET_FRACTION, check_memory, estimate,
    estimate_reserved, shrink_estimate, shrink_peak_bytes, swa_ring_rows,
};
pub(crate) use estimate::rows_before_growth;

/// Smallest cache capacity, in tokens.
const KV_MIN_CAPACITY: usize = 256;

/// Rows from which the cache grows by this many rows instead of doubling. A growth copies every layer's
/// K and V once, so its stall is proportional to the cache; with 4096-row steps a 32k cache copies about
/// 40 ms of rows once per 4096 tokens (a doubling copied the whole cache into a zero-filled twice-as-large
/// one: 0.8 s at 32k, 2x the memory transiently), and a 128k cache no longer reserves 256k rows.
pub const KV_GROWTH_STEP: usize = 4096;

/// Tokens per forward call in window mode when no `prefill_chunk` is given.
pub const DEFAULT_WINDOW_CHUNK: usize = 512;

/// Bytes of one block of the multi-row (window-mode) schedule's dot products
/// [1, Hkv, G·rows, keys] in the dtype: a call's query rows run in blocks of at most this many
/// score bytes (the probabilities have the same size). Rows are independent, so only the
/// schedule changes, never a bit.
pub(crate) const KV_PREFILL_SCRATCH: usize = 128 << 20;

/// Query rows per KV-attention dispatch, and per block of the multi-row window schedule, when
/// nonzero (tests: forces several dispatches / blocks); 0 = every query row in one dispatch
/// (its head rows in passes under the decode cap) / sized by KV_PREFILL_SCRATCH. Only the
/// schedule changes, never a bit.
static QUERY_CHUNK_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Force the query rows per KV-attention dispatch and per multi-row window block (0 restores
/// the default). A schedule knob for tests: results are identical for every value.
pub fn set_query_chunk_rows(rows: usize) {
    QUERY_CHUNK_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
}

static FLASH_EVERY_SEGMENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// While the returned guard lives, flash attention over a KV cache runs every key segment
/// instead of only those holding a key some query row sees (docs/FP_CONTRACT_FLASH_KV.md).
/// Guards nest (the knob is on while any lives). A process-wide schedule knob for tests: the
/// skipped segments change nothing, so results are identical either way.
#[doc(hidden)]
#[must_use = "the knob is off once the guard drops"]
pub fn flash_every_segment_for_tests() -> FlashEverySegment {
    FLASH_EVERY_SEGMENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FlashEverySegment(())
}

/// Guard of [`flash_every_segment_for_tests`].
#[doc(hidden)]
#[must_use = "the knob is off once the guard drops"]
pub struct FlashEverySegment(());

impl Drop for FlashEverySegment {
    fn drop(&mut self) {
        FLASH_EVERY_SEGMENT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn flash_every_segment() -> bool {
    FLASH_EVERY_SEGMENT.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// Storage row runs of positions `a .. b` through `layout`'s map, in position order:
/// (first row, rows). At most three runs (sinks, the ring to its end, the ring from its
/// start); one without a ring.
fn row_runs(layout: KvLayout, a: usize, b: usize) -> Vec<(usize, usize)> {
    let (s, r) = (layout.sinks as usize, layout.ring as usize);
    let mut runs = vec![];
    let mut pos = a;
    while pos < b {
        let row = layout.row(pos);
        let end = if r == 0 {
            b
        } else if pos < s {
            b.min(s)
        } else {
            b.min(pos + (s + r - row))
        };
        runs.push((row, end - pos));
        pos = end;
    }
    runs
}

/// Query rows per block of the multi-row window schedule: scores of `row_bytes` per query row
/// (all heads) within KV_PREFILL_SCRATCH, at least 1, at most `t`.
fn block_rows(row_bytes: usize, t: usize) -> usize {
    (KV_PREFILL_SCRATCH / row_bytes.max(1)).clamp(1, t.max(1))
}

/// [`block_rows`], or the rows forced by [`set_query_chunk_rows`].
fn prefill_block_rows(row_bytes: usize, t: usize) -> usize {
    match QUERY_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => block_rows(row_bytes, t),
        forced => forced.clamp(1, t),
    }
}

/// The storage layout of a model-defined cache slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerLayout {
    Full,
    SwaRing { window: u32, ring: u32 },
}

/// How a [`KvCache`] stores and exposes keys and values.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Sliding window W: query p sees keys with `p - j < W` (plus the sinks). `None`: every key.
    pub window: Option<usize>,
    /// Attention sinks: the first `sinks` positions stay visible forever (needs a window).
    pub sinks: usize,
    /// Quantised storage; `None`: rows in the store dtype ([`KvCacheConfig::store_dt`]).
    pub quant: Option<KvQuant>,
    /// K/V store dtype ([`KvCacheConfig::store_dt`]): `None` is bf16 for an unquantised cache
    /// under f32 activations, else the activation dtype; `Some(F32)` the f32 cache; `Some(F16)`.
    /// A 16-bit store never with `quant` (docs/FP_CONTRACT_KV_DTYPE.md).
    pub store_dtype: Option<Dtype>,
    /// Most tokens one forward call processes; longer calls run as chunks of this size (bounded
    /// activation memory). `None`: unchunked in full mode, [`DEFAULT_WINDOW_CHUNK`] in window mode.
    pub prefill_chunk: Option<usize>,
    /// Protect boundary full-attention layers (`min F`, `max F`) with `KvQuant::Q8` when using
    /// `Tq4` or `TqK8V4` (default `true`).
    pub tq4_protect_boundaries: bool,
    /// Opt-in settings for the CPU Dyadic-Welford reference substrate.
    pub dyadic_sparse: Option<DyadicSparseConfig>,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            window: None,
            sinks: 0,
            quant: None,
            store_dtype: None,
            prefill_chunk: None,
            tq4_protect_boundaries: true,
            dyadic_sparse: None,
        }
    }
}

/// Per-layer keys and values of the tokens processed so far, in the mode of its
/// [`KvCacheConfig`]. Each layer keeps K and V in buffers [1, Hkv, rows, D] (packed U32 rows for
/// affine Q8/Q4, or SoA `(qs: U32, meta: F16)` planes for TQ4).
pub struct KvCache {
    config: KvCacheConfig,
    pub(crate) dyadic: Option<Box<tq4::dyadic::DyadicCache>>,
    layer_layouts: Vec<LayerLayout>,
    // Highest pre-rewind cursor whose writes may still have evicted ring rows.
    ring_highwater: usize,
    layers: Vec<Option<KvLayer>>,
    shared_trunk: Option<std::sync::Arc<SharedKvTrunk>>,
    trunk_len: usize,
    radix_owner_id: u64,
    logical_views: std::sync::OnceLock<Vec<std::sync::OnceLock<Option<KvLayer>>>>,
    pub(crate) allow_shared_trunk: bool,
    tq4_boundary: (usize, usize),
    /// Linear-attention layers' recurrent states (`crate::linear`; `None` for attention layers
    /// and before the first token). Constant size, whatever the mode or context.
    pub(crate) linear: NewLinear,
    /// Qwen4 QSA raw indexer keys per layer (`[1, cap, idx_dim]` f32 on QSA layers).
    pub(crate) qwen4_idx_k: Vec<Option<Array>>,
    /// Qwen4 QSA finalized normed + RoPE-rotated block pool keys (`[1, 1, pool_cap, idx_dim]` f32).
    pub(crate) qwen4_idx_pool: Vec<Option<Array>>,
    /// Qwen4 PLE dilated conv history per layer (`[1, hist, hc_dim]` on the PLE layer).
    pub(crate) qwen4_ple_conv: Vec<Option<Array>>,
    /// Up to `ngram_size - 1` most recent cached token IDs for Qwen4 PLE hashing.
    pub(crate) qwen4_prev_tokens: Vec<u32>,
    /// Inkling 2 per-slot shortconv histories (`[1, K_conv - 1, C_total]` in `f32`).
    pub(crate) inkling2_conv: Vec<Option<Array>>,
    /// Per-layer compressed MLA latent KV stores (`[1, 1, cap, d_c + d_r]`).
    pub(crate) mla_kv: Vec<Option<Array>>,
    pub(crate) deepseek41: Option<deepseek41::DeepSeek41KvState>,
    /// When `true` (`rustymetal serve` / `--mtp`), `qwen4::forward_hidden` records the post-block
    /// multi-stream residual `res_hc` (`[1, T, H_c, D]`) in `qwen4_last_res_hc` for MTP drafting.
    pub(crate) qwen4_capture_res_hc: bool,
    pub(crate) qwen4_last_res_hc: Option<Array>,
    pub(crate) in_spec_verify: bool,
    pub(crate) capture_spec_steps: bool,
    pub(crate) spec_steps: Option<checkpoint::KvSpecSteps>,
    pub(crate) len: usize,
    /// Tokens the cache is expected to reach ([`KvCache::reserve`]); 0: no hint. Stores are allocated for
    /// `max(needed, reserve)` tokens' rows, so a known final length never grows them.
    reserve: usize,
    /// Multi-axis RoPE positions `(t, h, w)` of rows `0 .. len` once an image entered this cache
    /// (docs/VISION.md §5.2); empty while every row is text at position = row. Entries at or past
    /// `len` are stale (left by a rollback) and are overwritten by the next commit.
    pub(crate) mm_pos: std::sync::Arc<Vec<[u32; 3]>>,
    /// Set when a failed chunked forward could not be rolled back: every later forward is
    /// refused (a retry would otherwise append at wrong positions).
    pub(crate) poisoned: bool,
}

/// Per-layer (K, V) stores produced by one forward, committed only if it succeeds.
pub(crate) type NewKv = Vec<Option<KvLayer>>;
/// Per-layer recurrent states produced by one forward (linear-attention layers).
pub(crate) type NewLinear = Vec<Option<crate::linear::LinearState>>;

pub(crate) struct KvGraphUndo {
    layers: NewKv,
    shared_trunk: Option<std::sync::Arc<SharedKvTrunk>>,
    trunk_len: usize,
    linear: NewLinear,
    qwen4_idx_k: Vec<Option<Array>>,
    qwen4_idx_pool: Vec<Option<Array>>,
    qwen4_ple_conv: Vec<Option<Array>>,
    qwen4_prev_tokens: Vec<u32>,
    inkling2_conv: Vec<Option<Array>>,
    mla_kv: Vec<Option<Array>>,
    deepseek41: Option<deepseek41::DeepSeek41KvState>,
    spec_steps: Option<checkpoint::KvSpecSteps>,
    pub(crate) len: usize,
}

impl KvCache {
    /// An empty cache for `layers` layers (checked against the model in `LlamaModel::new_cache_with`).
    pub(crate) fn new(layers: usize, config: KvCacheConfig) -> KvCache {
        KvCache {
            config,
            dyadic: None,
            layer_layouts: vec![LayerLayout::Full; layers],
            ring_highwater: 0,
            layers: (0..layers).map(|_| None).collect(),
            shared_trunk: None,
            trunk_len: 0,
            radix_owner_id: 0,
            logical_views: std::sync::OnceLock::new(),
            allow_shared_trunk: true,
            tq4_boundary: (0, layers.saturating_sub(1)),
            linear: (0..layers).map(|_| None).collect(),
            qwen4_idx_k: (0..layers).map(|_| None).collect(),
            qwen4_idx_pool: (0..layers).map(|_| None).collect(),
            qwen4_ple_conv: (0..layers).map(|_| None).collect(),
            qwen4_prev_tokens: Vec::new(),
            inkling2_conv: (0..layers).map(|_| None).collect(),
            mla_kv: (0..layers).map(|_| None).collect(),
            deepseek41: None,
            qwen4_capture_res_hc: false,
            qwen4_last_res_hc: None,
            in_spec_verify: false,
            capture_spec_steps: false,
            spec_steps: None,
            len: 0,
            reserve: 0,
            mm_pos: Default::default(),
            poisoned: false,
        }
    }

    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    /// Enable or disable capturing the post-block hidden residual for MTP drafting.
    #[inline]
    pub fn set_mtp_capture(&mut self, enable: bool) {
        self.qwen4_capture_res_hc = enable;
    }

    /// Whether post-block hidden residual capture is currently enabled for MTP drafting.
    #[inline]
    pub fn mtp_capture_enabled(&self) -> bool {
        self.qwen4_capture_res_hc
    }

    /// Stash the captured post-block hidden residual for MTP drafting.
    #[inline]
    pub(crate) fn set_mtp_hidden(&mut self, hidden: Array) {
        self.qwen4_last_res_hc = Some(hidden);
    }

    /// Take the captured post-block hidden residual (if any) from the last forward pass.
    #[inline]
    pub fn take_mtp_hidden(&mut self) -> Option<Array> {
        self.qwen4_last_res_hc.take()
    }

    /// Hint that the cache will hold `tokens` tokens (prompt plus the tokens to generate): the K/V stores (and MLA
    /// latent stores) are allocated for that many rows (window mode: up to its ring) on the next append instead of
    /// growing step by step, so the first decode step after a prompt that fills the capacity no longer reallocates
    /// and copies the whole cache. The hint is per request: each call replaces the last (0 clears it), and
    /// forgetting the cache, rewinding it to 0, restoring a zero-length prefix or importing a shared prefix clear it.
    /// [`KvCache::shrink_to`] and [`KvCache::shrink_to_fit`] also clear the hint when `config().rows_at(reserve)`
    /// exceeds the shrunk target row count.
    /// It changes no stored value (rows past the length are never read). Stores that size themselves (Qwen4's QSA
    /// indexer and MTP caches) ignore it ([`crate::nn::LlamaModel::reserve_kv`]). Memory:
    /// [`crate::kvcache::estimate_reserved`].
    pub fn reserve(&mut self, tokens: usize) {
        self.reserve = tokens;
    }

    pub(crate) fn reserve_hint(&self) -> usize {
        self.reserve
    }

    /// Storage rows per layer for a cache that must hold `need` tokens: [`KvCacheConfig::rows_at`] of the
    /// larger of `need` and the [`KvCache::reserve`] hint.
    pub(crate) fn rows_at(&self, need: usize) -> usize {
        self.config.rows_at(need.max(self.reserve))
    }

    /// Tokens cached (positions written so far, including evicted ones).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    #[cfg(test)]
    pub(crate) fn clear_layer_for_test(&mut self, i: usize) {
        self.layers[i] = None;
    }

    /// Rows of storage currently reserved per layer (largest layer capacity if a partial shrink failed).
    pub fn capacity(&self) -> usize {
        if self.deepseek41.is_some() { return self.len; }
        let tail_cap = self.layers.iter().flatten().map(|(k, _)| k.rows()).max().unwrap_or(0);
        if self.shared_trunk.is_some() {
            return self.trunk_len.saturating_add(tail_cap);
        }
        if tail_cap > 0 {
            tail_cap
        } else {
            self.mla_kv.iter().flatten().map(|z| z.shape()[2]).max().unwrap_or(0)
        }
    }

    /// Bytes of the buffers the cache holds: every layer's K and V stores (including any shared
    /// trunk, deduplicated by storage buffer) and the linear layers' states, each page-rounded.
    pub fn bytes(&self) -> usize {
        self.add_unique_bytes(&mut std::collections::HashSet::new())
    }

    /// Layer `i`'s recurrent state, if it is a linear-attention layer that has seen tokens.
    pub fn linear_state(&self, i: usize) -> Option<&crate::linear::LinearState> {
        self.linear.get(i).and_then(Option::as_ref)
    }

    /// Layer `i`'s DSA indexer keys and KPool (`None` on layers that did not run an indexer).
    #[doc(hidden)]
    pub fn index_stores(&self, layer: usize) -> (Option<&Array>, Option<&Array>) {
        (
            self.qwen4_idx_k.get(layer).and_then(Option::as_ref),
            self.qwen4_idx_pool.get(layer).and_then(Option::as_ref),
        )
    }

    /// The stores of every layer (to evaluate them, e.g. between prefill chunks).
    #[doc(hidden)]
    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::with_capacity(self.layers.len() * 4);
        out.extend(self.deepseek41.iter().flat_map(deepseek41::DeepSeek41KvState::arrays));
        for (k, v) in self.layers.iter().flatten() {
            k.push_arrays(&mut out);
            v.push_arrays(&mut out);
        }
        out.extend(self.linear.iter().flatten().flat_map(|s| [&s.conv, &s.s]));
        out.extend(self.qwen4_idx_k.iter().flatten().chain(self.qwen4_idx_pool.iter().flatten()).chain(self.qwen4_ple_conv.iter().flatten()));
        out.extend(self.inkling2_conv.iter().flatten().chain(self.mla_kv.iter().flatten()));
        out.extend(self.spec_steps.iter().filter(|sp| sp.lazy_keep.is_empty()).flat_map(|sp| sp.linear.iter().flatten().flatten()).flat_map(|s| [&s.conv, &s.s]));
        out.extend(self.spec_steps.iter().flat_map(|sp| sp.lazy_keep.iter()));
        out.extend(self.spec_steps.iter().flat_map(|sp| sp.qwen4_ple_conv.iter().flatten().flatten()));
        out
    }

    /// Layer `layer`'s raw single-plane K and V stores (`None` before first forward or for split TQ4).
    /// When a `SharedKvTrunk` is active, returns the logical full `[trunk, tail]` view covering `0..len`.
    pub fn stores(&self, layer: usize) -> Option<(&Array, &Array)> {
        let (k, v) = self.planes(layer)?;
        Some((k.as_single()?, v.as_single()?))
    }

    /// Layer `layer`'s `(K, V)` planes (`Single` or split `Tq4 { qs, meta }`), or `None` if empty.
    /// When a `SharedKvTrunk` is active, returns the logical full `[trunk, tail]` view covering `0..len`.
    pub fn planes(&self, layer: usize) -> Option<(&KvPlane, &KvPlane)> {
        if self.shared_trunk.is_some() {
            return self.logical_shared_planes(layer);
        }
        self.layers.get(layer)?.as_ref().map(|(k, v)| (k, v))
    }

    pub(crate) fn layer_ref(&self, layer: usize) -> Option<&KvLayer> {
        self.layers.get(layer)?.as_ref()
    }

    /// First and last attention layer indices protected as Q8 when TQ4 boundary protection is active.
    pub fn tq4_boundary(&self) -> (usize, usize) {
        self.tq4_boundary
    }

    #[cfg(test)]
    pub(crate) fn set_tq4_boundary_for_test(&mut self, boundary: (usize, usize)) {
        self.tq4_boundary = boundary;
    }

    /// Effective quantisation mode for layer `i` under an explicit `(first, last)` protected boundary.
    pub(crate) fn effective_layer_quant_for_boundary(&self, i: usize, boundary: (usize, usize)) -> Option<KvQuant> {
        match self.config.quant {
            Some(q) if q.is_sealed() && !matches!(self.layer_layouts.get(i), Some(LayerLayout::Full)) => None,
            Some(q) if q.is_tq4() && self.config.tq4_protect_boundaries && !self.layers.is_empty() && (i == boundary.0 || i == boundary.1) => Some(KvQuant::Q8),
            other => other,
        }
    }

    /// Effective quantisation mode for layer `i` (applies TQ4 boundary protection `{min F, max F}` -> `Q8`).
    pub(crate) fn effective_layer_quant(&self, i: usize) -> Option<KvQuant> {
        self.effective_layer_quant_for_boundary(i, self.tq4_boundary)
    }

    #[cfg(test)]
    pub(crate) fn attend(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, attn: crate::AttnImpl) -> Result<(Array, KvLayer)> {
        self.attend_window_mode(i, q, k, v, scale, 0, attn, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_mode(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, attn: crate::AttnImpl, fast_attn: bool) -> Result<(Array, KvLayer)> {
        self.attend_window_mode(i, q, k, v, scale, 0, attn, fast_attn)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_window(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, layer_window: u32, attn: crate::AttnImpl) -> Result<(Array, KvLayer)> {
        self.attend_window_mode(i, q, k, v, scale, layer_window, attn, false)
    }

    pub(crate) fn append_kv_layer(&self, i: usize, k: &Array, v: &Array) -> Result<KvLayer> {
        if let Some(quant) = self.effective_layer_quant(i) {
            if quant.is_sealed() {
                return tq4::sealed::append(self, i, quant, k, v);
            }
            if quant.is_tq4() {
                return tq4::append_kv_tq4(self, i, quant, k, v);
            }
        }
        let (kb, vb) = self.append_kv_raw(i, k, v)?;
        Ok((KvPlane::Single(kb), KvPlane::Single(vb)))
    }

    /// A decode-size call (`t <= 4` rows) no longer needs the prefill scratch: free it before attending.
    fn release_prefill_scratch(t: usize) {
        if t <= 4 {
            crate::alloc::clear_prefill_scratch();
        }
    }

    /// [`KvCache::attend_window_mode`] for one decode row in the Fast tier with the attention gate folded in: the
    /// gated output `[B, 1, H * D]` (see `Array::try_fast_flash_decode_gated`) and the new cache, or `None`
    /// (nothing appended) when the call is not a full-precision single-row decode, so the caller takes the ungated path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_gated_decode(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, layer_window: u32, attn: crate::AttnImpl, gate: &Array) -> Result<Option<(Array, KvLayer)>> {
        let cfg = &self.config;
        let (offset, t, d) = (self.len, k.shape()[2], k.shape()[3]);
        if t == 1 && q.shape()[0] == 1 && q.device() == crate::Device::Gpu
            && self.effective_layer_quant(i).is_some_and(KvQuant::is_sealed)
        {
            let planes = self.append_kv_layer(i, k, v)?;
            let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = &planes else {
                return Err(Error::Internal("expected sealed KV planes".into()));
            };
            let o = tq4::sealed::attend_gated(q, k, v, u32_of(i, "kv_source_layer")?, offset, scale, gate)?;
            return Ok(Some((o, planes)));
        }
        if self.shared_trunk.is_some() || t != 1 || q.shape()[0] != 1 || cfg.window.is_some() || cfg.quant.is_some() || self.poisoned || q.device() != crate::Device::Gpu || !matches!(d, 64 | 128 | 256 | 512) {
            return Ok(None);
        }
        Self::release_prefill_scratch(t);
        let need = offset + t;
        crate::eval::fast_attn::check_t1_logical_endpoint(need as u64)?;
        let (kb, vb) = self.append_kv_raw(i, k, v)?;
        let ring = self.slot_layout(i).ring;
        if ring > 0 && need > ring as usize {
            let mask = AttnMask::Causal { offset: u32_of(offset, "context")?, window: layer_window };
            let o = Array::try_fast_flash_decode_gated_ring(q, &kb, &vb, gate, scale, mask, ring)?;
            return Ok(Some((o, (KvPlane::Single(kb), KvPlane::Single(vb)))));
        }
        let w0 = match (layer_window as usize, attn) {
            (w, crate::AttnImpl::Exact) if w > 0 => (offset + 1).saturating_sub(w) & !255,
            (w, crate::AttnImpl::Flash) if w > 0 => (offset + 1).saturating_sub(w) & !127,
            _ => 0,
        };
        let mask = AttnMask::Causal { offset: u32_of(offset - w0, "context")?, window: layer_window };
        let ks = self.layer_rows(i, &kb, w0, need)?;
        let vs = self.layer_rows(i, &vb, w0, need)?;
        let o = Array::try_fast_flash_decode_gated(q, &ks, &vs, gate, scale, mask)?;
        Ok(Some((o, (KvPlane::Single(kb), KvPlane::Single(vb)))))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_window_mode(&self, i: usize, q: &Array, k: &Array, v: &Array, scale: f32, layer_window: u32, attn: crate::AttnImpl, fast_attn: bool) -> Result<(Array, KvLayer)> {
        let t = k.shape()[2];
        self.check_attend_preconditions(t, layer_window, attn)?;
        Self::release_prefill_scratch(t);
        let (kb, vb) = self.append_kv_layer(i, k, v)?;
        let o = self.attend_over_stores(u32_of(i, "kv_source_layer")?, q, &kb, &vb, t, scale, layer_window, attn, fast_attn)?;
        Ok((o, (kb, vb)))
    }

    /// Read-only attention over post-append donor `(kb, vb)` stores from the current forward pass
    /// (`docs/FP_CONTRACT_GEMMA4.md` §3.5.3): zero append, zero cursor advance.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_readonly(&self, kv_source_layer: u32, q: &Array, kb: &KvPlane, vb: &KvPlane, t: usize, scale: f32, layer_window: u32, attn: crate::AttnImpl, fast_attn: bool) -> Result<Array> {
        self.check_attend_preconditions(t, layer_window, attn)?;
        self.attend_over_stores(kv_source_layer, q, kb, vb, t, scale, layer_window, attn, fast_attn)
    }

    fn check_attend_preconditions(&self, t: usize, layer_window: u32, attn: crate::AttnImpl) -> Result<()> {
        let cfg = &self.config;
        if cfg.quant.is_some_and(|q| q.is_tq4()) && (layer_window > 0 || cfg.window.is_some()) {
            return Err(Error::Unsupported(tq4::ERR_SWA_WINDOW_SHIFT.into()));
        }
        if layer_window > 0 && (cfg.window.is_some() || cfg.quant.is_some_and(|q| !q.is_sealed())) {
            return Err(Error::Unsupported("per-layer sliding-window attention does not support --kv-window or --kv-quant cache overrides".into()));
        }
        if self.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
        if attn == crate::AttnImpl::Flash && !cfg.quant.is_some_and(KvQuant::is_sealed) {
            crate::flash::kv_supported(cfg.window.is_some(), cfg.quant)?;
        }
        if let Some(c) = cfg.chunk() && cfg.window.is_some() && t > c {
            return Err(Error::Internal(format!("window-mode forward of {t} tokens exceeds the chunk of {c}")));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_over_stores(&self, kv_source_layer: u32, q: &Array, kb: &KvPlane, vb: &KvPlane, t: usize, scale: f32, layer_window: u32, attn: crate::AttnImpl, fast_attn: bool) -> Result<Array> {
        self.check_dyadic_forward(fast_attn)?;
        if fast_attn {
            crate::eval::fast_attn::check_t1_logical_endpoint(self.len as u64 + t as u64)?;
        }
        if let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (kb, vb) {
            return tq4::sealed::attend(q, k, v, kv_source_layer, self.len, scale, fast_attn, None);
        }
        if kb.is_tq4() || vb.is_tq4() {
            return tq4::attend_tq4_stores(q, kb, vb, kv_source_layer, self.len, t, scale, attn, fast_attn);
        }
        let (Some(kb), Some(vb)) = (kb.as_single(), vb.as_single()) else {
            return Err(Error::Internal("expected single KV planes".into()));
        };
        if self.shared_trunk.is_some() {
            return self.attend_over_shared_trunk(kv_source_layer as usize, q, kb, vb, t, scale, layer_window, attn, fast_attn);
        }
        let (cfg, offset) = (&self.config, self.len);
        let lq = self.effective_layer_quant(kv_source_layer as usize);
        let (need, hkv, layout) = (offset + t, kb.shape()[1], self.slot_layout(kv_source_layer as usize));
        let d = q.shape()[3];
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let o = match (cfg.window, lq) {
            (None, None) => {
                let use_t1_prefill = fast_attn && t >= crate::eval::fast_attn::T1_FLASH_MIN_TQ && matches!(d, 64 | 128 | 256 | 512);
                let use_t1_decode_splitk = fast_attn && t <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ && matches!(d, 64 | 128 | 256 | 512);
                let use_t1 = use_t1_prefill || use_t1_decode_splitk;
                if use_t1 && q.device() == crate::Device::Gpu && layout.ring > 0 && need > layout.ring as usize {
                    let mask = AttnMask::Causal { offset: off32, window: layer_window };
                    return Array::try_fast_flash_attention_ring(q, kb, vb, scale, mask, layout.ring);
                }
                if layout.ring > 0 && need > layout.ring as usize
                    && attn == crate::AttnImpl::Flash
                {
                    return Array::try_kv_attention_with(q, kb, vb, scale, off32, layout, None, attn);
                }
                let w0 = match (layer_window as usize, attn) {
                    (w, crate::AttnImpl::Exact) if w > 0 => (offset + 1).saturating_sub(w) & !255,
                    (w, crate::AttnImpl::Flash) if w > 0 => (offset + 1).saturating_sub(w) & !127,
                    _ => 0,
                };
                let sub_off = u32_of(offset - w0, "context")?;
                let ks = self.layer_rows(kv_source_layer as usize, kb, w0, need)?;
                let vs = self.layer_rows(kv_source_layer as usize, vb, w0, need)?;
                let mask = AttnMask::Causal { offset: sub_off, window: layer_window };
                if use_t1 {
                    Array::try_fast_flash_attention(q, &ks, &vs, scale, mask)?
                } else {
                    attn.attend(q, &ks, &vs, scale, mask)?
                }
            }
            // T1 FlashDecoding directly over packed KvQuant::Q8 rows (GPU only, zero dequant copy)
            (None, Some(KvQuant::Q8))
                if fast_attn
                    && q.device() == crate::Device::Gpu
                    && t <= crate::eval::fast_attn::T1_DECODE_SPLITK_MAX_TQ
                    && matches!(d, 64 | 128 | 256 | 512) =>
            {
                let ks = kb.try_slice(2, 0, need)?;
                let vs = vb.try_slice(2, 0, need)?;
                Array::try_fast_flash_attention_q8(q, &ks, &vs, scale, AttnMask::Causal { offset: off32, window: layer_window })?
            }
            // flash over the 8-bit cache: one node reading the packed rows, any T
            (None, Some(qz)) if attn == crate::AttnImpl::Flash => Array::try_kv_attention_with(q, kb, vb, scale, off32, layout, Some(qz), attn)?,
            (None, Some(qz)) if t > 1 => {
                // multi-row calls: attention over the dequantised rows (T1 flash prefill when fast)
                let dk = Array::try_kv_dequantize(&kb.try_slice(2, 0, need)?, d, qz, q.dtype())?;
                let dv = Array::try_kv_dequantize(&vb.try_slice(2, 0, need)?, d, qz, q.dtype())?;
                let mask = AttnMask::Causal { offset: off32, window: layer_window };
                if fast_attn && t >= crate::eval::fast_attn::T1_FLASH_MIN_TQ && matches!(d, 64 | 128 | 256 | 512) {
                    Array::try_fast_flash_attention(q, &dk, &dv, scale, mask)?
                } else {
                    Array::try_attention(q, &dk, &dv, scale, mask)?
                }
            }
            // flash over the window (+ sinks) cache: one node, any T (docs/FP_CONTRACT_FLASH_KV.md)
            (Some(_), None) if attn == crate::AttnImpl::Flash => Array::try_kv_attention_with(q, kb, vb, scale, off32, layout, None, attn)?,
            (Some(_), quant) if t > 1 => {
                let (s, first, last) = (layout.sinks as usize, layout.visible(offset), need - 1);
                let su = s.min(need);
                let wl = first.w0.max(s);
                let gather = |store: &Array| -> Result<Array> {
                    let mut parts = vec![];
                    if su > 0 {
                        parts.push(store.try_slice(2, 0, su)?);
                    }
                    for (row, n) in row_runs(layout, wl, last + 1) {
                        parts.push(store.try_slice(2, row, row + n)?);
                    }
                    let refs: Vec<&Array> = parts.iter().collect();
                    let rows = if refs.len() == 1 { parts[0].clone() } else { Array::try_concatenate(&refs, 2)? };
                    match quant {
                        Some(qz) => Array::try_kv_dequantize(&rows, d, qz, q.dtype()),
                        None => store::widened(&rows, q.dtype()),
                    }
                };
                let (ku, vu) = (gather(kb)?, gather(vb)?);
                let kt = ku.try_transpose(&[0, 1, 3, 2])?;
                let g = q.shape()[1] / hkv;
                let flat = KvLayout { ring: 0, ..layout };
                let shift = u32::try_from(wl - su).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
                let block = prefill_block_rows(hkv * g * ku.shape()[2] * q.dtype().size(), t);
                let mut outs = vec![];
                for i0 in (0..t).step_by(block) {
                    let tb = block.min(t - i0);
                    let qb = if tb == t { q.try_contiguous()? } else { q.try_slice(2, i0, i0 + tb)?.try_contiguous()? };
                    let dots = qb.try_reshape(&[1, hkv, g * tb, d])?.try_matmul(&kt)?;
                    let off = u32::try_from(offset + i0).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
                    outs.push(Array::try_kv_attention_dots(&dots, &vu, scale, off, tb, flat, shift)?);
                }
                let refs: Vec<&Array> = outs.iter().collect();
                if refs.len() == 1 { outs.swap_remove(0) } else { Array::try_concatenate(&refs, 2)? }
            }
            (_, quant) => Array::try_kv_attention(q, kb, vb, scale, off32, layout, quant)?,
        };
        Ok(o)
    }
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")))
}

#[cfg(test)]
mod tests;
