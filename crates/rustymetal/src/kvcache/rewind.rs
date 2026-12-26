#![forbid(unsafe_code)]
//! Pageable host-memory turn-boundary rewind ring for recurrent/hybrid [`KvCache`]s.
//!
//! Stores inactive recurrent state snapshots (`LinearState`, `qwen4_ple_conv`, `qwen4_prev_tokens`,
//! `inkling2_conv`, and optional `mtp_last_hc <= 32 KiB`) in pageable host `Box<[u8]>` buffers
//! (`0 B` wired Metal RAM for inactive entries, zero KV or MTP KV handles held). Capture runs
//! `try_contiguous` + `eval` + `buffer().to_vec::<u8>` and restore allocates fresh pooled
//! `Storage::alloc` + `s.write` + `Array::from_storage` after atomic pre-mutation validation.

use super::persist::StateHash;
use super::{KvCache, KvCacheConfig};
use crate::alloc::Storage;
use crate::array::Array;
use crate::linear::LinearState;
use crate::nn::LlamaModel;
use crate::{Device, Dtype, Error, Result};
use std::collections::VecDeque;
use std::sync::Arc;

/// Maximum byte size of an optional `mtp_last_hc` blob stored in a [`TurnCheckpoint`] (`32 KiB`).
pub const MTP_LAST_HC_MAX_BYTES: usize = 32 * 1024;

/// Pageable host-memory tensor snapshot (`0 B` wired Metal RAM).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTensorBlob {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Box<[u8]>,
}

impl HostTensorBlob {
    /// Capture an [`Array`] into a pageable host `Box<[u8]>` after evaluating it contiguously.
    pub fn capture(a: &Array) -> Result<Self> {
        let es = a.dtype().size();
        let nbytes = a.size().checked_mul(es).ok_or_else(|| Error::InvalidArgument("rewind snapshot tensor byte size overflow".into()))?;
        if nbytes == 0 {
            return Ok(Self { dtype: a.dtype(), shape: a.shape().to_vec(), bytes: Box::new([]) });
        }
        let c = a.try_contiguous()?;
        crate::eval(&[&c])?;
        Self::from_evaluated_contiguous(&c)
    }

    fn from_evaluated_contiguous(c: &Array) -> Result<Self> {
        let es = c.dtype().size();
        let nbytes = c.size().checked_mul(es).ok_or_else(|| Error::InvalidArgument("rewind snapshot tensor byte size overflow".into()))?;
        if nbytes == 0 {
            return Ok(Self { dtype: c.dtype(), shape: c.shape().to_vec(), bytes: Box::new([]) });
        }
        let st = c.storage().ok_or_else(|| Error::Internal("rewind snapshot: evaluated array without storage".into()))?;
        let off = c.offset().checked_mul(es).ok_or_else(|| Error::InvalidArgument("rewind snapshot offset overflow".into()))?;
        let bytes = st.buffer().to_vec::<u8>(off, nbytes)?.into_boxed_slice();
        Ok(Self { dtype: c.dtype(), shape: c.shape().to_vec(), bytes })
    }

    /// Expected payload byte count from `(dtype, shape)`, or `None` on overflow.
    pub fn expected_bytes(&self) -> Option<usize> {
        self.shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))?.checked_mul(self.dtype.size())
    }

    /// True iff `bytes.len()` matches `(dtype, shape)`.
    pub fn validate_self(&self) -> bool {
        self.expected_bytes() == Some(self.bytes.len())
    }

    /// True iff `(dtype, shape, bytes.len())` match the live cache tensor.
    pub fn validate_against(&self, expected_dtype: Dtype, expected_shape: &[usize]) -> bool {
        self.dtype == expected_dtype && self.shape.as_slice() == expected_shape && self.validate_self()
    }

    /// Materialise this host blob into a fresh pooled [`Storage`] (never mutating live buffers).
    pub fn restore(&self, device: Device) -> Result<Array> {
        if !self.validate_self() {
            return Err(Error::InvalidArgument("rewind snapshot blob byte length does not match dtype and shape".into()));
        }
        let es = self.dtype.size();
        let mut s = Storage::alloc(self.bytes.len().max(es))?;
        if !self.bytes.is_empty() {
            s.write(0, &self.bytes)?;
        }
        Array::from_storage(Arc::new(s), self.dtype, &self.shape, 0, device)
    }
}

/// Pageable host-memory tensor pair for one linear-attention or SWA slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearBlob {
    pub conv: HostTensorBlob,
    pub s: HostTensorBlob,
}

/// Deterministic 1-byte tag encoding `(kv_cfg.quant, kv_cfg.store_dtype)`.
pub fn kv_quant_tag(cfg: &KvCacheConfig) -> u8 {
    let q = match cfg.quant {
        None => 0u8,
        Some(super::KvQuant::Affine { bits, group }) => match (bits, group) {
            (8, 64) => 1,
            (8, 32) => 2,
            (4, 64) => 3,
            (4, 32) => 4,
            (8, _) => 5,
            (4, _) => 6,
            _ => 7,
        },
        Some(super::KvQuant::Tq4) => 8,
        Some(super::KvQuant::TqK8V4) => 9,
        Some(super::KvQuant::SealedTq4) => 10,
        Some(super::KvQuant::TqK4V2) => 11,
        Some(super::KvQuant::TqK3V2) => 12,
        Some(super::KvQuant::Auto) => 13,
    };
    let dt = match cfg.store_dtype {
        None => 0u8,
        Some(Dtype::F32) => 1,
        Some(Dtype::F16) => 2,
        Some(Dtype::BF16) => 3,
        Some(Dtype::U32) => 4,
    };
    (dt << 4) | q
}

/// Deterministic 64-bit hash over a token slice (fast pre-filter only; never sole match criterion).
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h = StateHash::new();
    h.update(&(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.digest()
}

/// Deterministic 64-bit model + KV configuration fingerprint for rewind validation.
pub fn compute_arch_fingerprint(model: &LlamaModel, kv: &KvCacheConfig) -> u64 {
    let c = &model.config;
    let mut h = StateHash::new();
    let flags: u32 = u32::from(model.qwen4.is_some())
        | (u32::from(model.llama4.is_some()) << 1)
        | (u32::from(model.inkling2.is_some()) << 2)
        | (u32::from(model.muse.is_some()) << 3)
        | (u32::from(model.gemma4.is_some()) << 4)
        | (u32::from(model.deepseek2.is_some()) << 5)
        | (u32::from(model.glm5.is_some()) << 6)
        | (u32::from(model.gpt_oss.is_some()) << 7)
        | (u32::from(model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_none())) << 8)
        | (u32::from(model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_some())) << 9)
        | (u32::from(model.nanbeige.is_some()) << 10)
        | (u32::from(c.hybrid.is_some()) << 11)
        | (u32::from(c.moe.is_some()) << 12)
        | (u32::from(model.nemochonk.is_some()) << 13)
        | (u32::from(model.deepseek41.is_some()) << 14);
    for v in [
        u64::from(flags), c.num_layers as u64, model.cache_layers() as u64, c.hidden_size as u64,
        c.num_heads as u64, c.num_kv_heads as u64, c.head_dim as u64, c.intermediate_size as u64,
        c.vocab_size as u64, c.rope_theta.to_bits(), model.activation_dtype().size() as u64,
        u64::from(kv_quant_tag(kv)), kv.window.unwrap_or(0) as u64, kv.sinks as u64,
        c.sliding_window.unwrap_or(0) as u64,
    ] {
        h.update(&v.to_le_bytes());
    }
    if let Some(nc) = &model.nemochonk {
        let (g, d) = (&nc.config.gdp, &nc.config.dsa);
        for v in [g.num_heads, g.k_head_dim, g.v_head_dim, g.conv_kernel, d.head_dim, nc.config.blocks.len()] {
            h.update(&(v as u64).to_le_bytes());
        }
        for b in &nc.config.blocks {
            h.update(&[u8::from(b.is_gdp)]);
        }
    }
    h.update(model.activation_dtype().name().as_bytes());
    h.digest()
}

/// Bitmask (`i % 64`) of layers in `cache` that currently hold any recurrent/conv state.
pub fn cache_recurrent_layer_mask(cache: &KvCache) -> u64 {
    let mut mask = 0u64;
    for i in 0..cache.layers.len() {
        let has = cache.linear.get(i).is_some_and(Option::is_some)
            || cache.qwen4_ple_conv.get(i).is_some_and(Option::is_some)
            || cache.inkling2_conv.get(i).is_some_and(Option::is_some);
        if has {
            mask |= 1u64 << (i & 63);
        }
    }
    mask
}

/// Exact pinned rejection reasons for atomic checkpoint restoration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RestoreRejectReason {
    ArchFingerprintMismatch,
    KvQuantTagMismatch,
    PartialLayerOrShapeMismatch,
    StaleCacheGen,
    PrefixTokenMismatch,
    CachePoisonedOrShorter,
}

impl RestoreRejectReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArchFingerprintMismatch => "arch_fingerprint mismatch",
            Self::KvQuantTagMismatch => "kv_quant_tag mismatch",
            Self::PartialLayerOrShapeMismatch => "partial-layer or shape mismatch",
            Self::StaleCacheGen => "stale cache_gen",
            Self::PrefixTokenMismatch => "prefix token mismatch",
            Self::CachePoisonedOrShorter => "cache poisoned or shorter than checkpoint",
        }
    }
}

/// Pageable host-memory checkpoint of a recurrent [`KvCache`] at an exact token prefix boundary.
/// Owns any SWA rows as pageable bytes and holds no device KV handles.
#[derive(Clone, Debug)]
pub struct TurnCheckpoint {
    pub arch_fingerprint: u64,
    pub kv_quant_tag: u8,
    pub layer_count: usize,
    pub layer_mask: u64,
    pub token_len: usize,
    pub mm_pos: Arc<Vec<[u32; 3]>>,
    pub first_media_pos: Option<usize>,
    pub prefix_hash: u64,
    pub tokens: Arc<[u32]>,
    pub host_bytes: usize,
    /// Per-slot tensor pair: recurrent conv/state on linear slots, or K/V rows on SWA slots.
    pub linear: Vec<Option<LinearBlob>>,
    pub qwen4_ple_conv: Vec<Option<HostTensorBlob>>,
    pub qwen4_prev_tokens: Vec<u32>,
    pub inkling2_conv: Vec<Option<HostTensorBlob>>,
    pub mtp_last_hc: Option<HostTensorBlob>,
}

impl TurnCheckpoint {
    /// Compute total pageable host bytes owned by this checkpoint.
    pub fn compute_host_bytes(&self) -> usize {
        let mut total = 0usize;
        for st in self.linear.iter().flatten() {
            total = total.saturating_add(st.conv.bytes.len()).saturating_add(st.s.bytes.len());
        }
        for b in self.qwen4_ple_conv.iter().flatten().chain(self.inkling2_conv.iter().flatten()).chain(self.mtp_last_hc.iter()) {
            total = total.saturating_add(b.bytes.len());
        }
        total
            .saturating_add(self.tokens.len().saturating_mul(4))
            .saturating_add(self.qwen4_prev_tokens.len().saturating_mul(4))
            .saturating_add(self.mm_pos.len().saturating_mul(12))
    }
}

/// Capture a pageable host [`TurnCheckpoint`] at `cache.len()` (`tokens.len() == cache.len()`).
/// Copies SWA rows and recurrent state without retaining oversized parent buffers.
pub fn capture_turn_checkpoint(
    cache: &KvCache,
    tokens: &[u32],
    mtp_last_hc: Option<&Array>,
    arch_fingerprint: u64,
    expected_kv_quant_tag: u8,
) -> Result<TurnCheckpoint> {
    if cache.deepseek41.is_some() {
        return Err(Error::Unsupported("deepseek41: turn rewind checkpointing unsupported (Slice 1)".into()));
    }
    if !cache.has_recurrent_state() && !cache.has_swa_rings() {
        return Err(Error::Unsupported("turn rewind checkpoint requires a cache with recurrent state or SWA rings".into()));
    }
    if tokens.len() != cache.len {
        return Err(Error::InvalidArgument(format!("turn rewind checkpoint token len {} != cache len {}", tokens.len(), cache.len)));
    }
    cache.verify_prefix_stores(tokens.len())?;

    let n = cache.layers.len();
    let lin_contig: Vec<Option<(Array, Array)>> = cache
        .linear
        .iter()
        .map(|st| st.as_ref().map(|s| Ok::<_, Error>((s.conv.try_contiguous()?, s.s.try_contiguous()?))).transpose())
        .collect::<Result<_>>()?;
    let ple_contig: Vec<Option<Array>> = cache.qwen4_ple_conv.iter().map(|a| a.as_ref().map(Array::try_contiguous).transpose()).collect::<Result<_>>()?;
    let ink_contig: Vec<Option<Array>> = cache.inkling2_conv.iter().map(|a| a.as_ref().map(Array::try_contiguous).transpose()).collect::<Result<_>>()?;
    let hc_contig: Option<Array> = match mtp_last_hc {
        Some(hc)
            if (matches!(hc.shape(), [1, 1, d] if *d > 0) || matches!(hc.shape(), [1, 1, s, d] if *s > 0 && *d > 0))
                && hc.size().saturating_mul(hc.dtype().size()) <= MTP_LAST_HC_MAX_BYTES =>
        {
            Some(hc.try_contiguous()?)
        }
        _ => None,
    };

    {
        let mut roots: Vec<&Array> = lin_contig.iter().flatten().flat_map(|(c, s)| [c, s]).collect();
        roots.extend(ple_contig.iter().flatten());
        roots.extend(ink_contig.iter().flatten());
        roots.extend(hc_contig.iter());
        if !roots.is_empty() {
            crate::eval(&roots)?;
        }
    }

    let mut linear: Vec<Option<LinearBlob>> = lin_contig
        .iter()
        .map(|p| {
            p.as_ref()
                .map(|(c, s)| Ok::<_, Error>(LinearBlob {
                    conv: HostTensorBlob::from_evaluated_contiguous(c)?,
                    s: HostTensorBlob::from_evaluated_contiguous(s)?,
                }))
                .transpose()
        })
        .collect::<Result<_>>()?;
    for (i, blob) in linear.iter_mut().enumerate() {
        if cache.slot_layout(i).ring > 0 && cache.len > 0 {
            *blob = Some(cache.capture_swa_pair(i)?);
        }
    }
    let qwen4_ple_conv: Vec<Option<HostTensorBlob>> =
        ple_contig.iter().map(|a| a.as_ref().map(HostTensorBlob::from_evaluated_contiguous).transpose()).collect::<Result<_>>()?;
    let inkling2_conv: Vec<Option<HostTensorBlob>> =
        ink_contig.iter().map(|a| a.as_ref().map(HostTensorBlob::from_evaluated_contiguous).transpose()).collect::<Result<_>>()?;
    let mtp_blob = hc_contig.as_ref().map(HostTensorBlob::from_evaluated_contiguous).transpose()?;

    let mut cp = TurnCheckpoint {
        arch_fingerprint,
        kv_quant_tag: expected_kv_quant_tag,
        layer_count: n,
        layer_mask: cache_recurrent_layer_mask(cache),
        token_len: tokens.len(),
        mm_pos: cache.mm_prefix(tokens.len()),
        first_media_pos: cache.first_media_prefix(tokens.len()),
        prefix_hash: hash_tokens(tokens),
        tokens: Arc::from(tokens),
        host_bytes: 0,
        linear,
        qwen4_ple_conv,
        qwen4_prev_tokens: cache.qwen4_prev_tokens.clone(),
        inkling2_conv,
        mtp_last_hc: mtp_blob,
    };
    cp.host_bytes = cp.compute_host_bytes();
    Ok(cp)
}

/// Validate `cp` atomically against `cache` and restore recurrent states via fresh pooled
/// `Storage::alloc` + `s.write` + `Array::from_storage`. On any error, `cache` is untouched.
pub fn restore_checkpoint_into_cache(
    cache: &mut KvCache,
    cp: &TurnCheckpoint,
    expected_arch_fp: u64,
    expected_kv_quant_tag: u8,
    device: Device,
) -> std::result::Result<Option<Array>, RestoreRejectReason> {
    if cp.arch_fingerprint != expected_arch_fp {
        return Err(RestoreRejectReason::ArchFingerprintMismatch);
    }
    if cp.kv_quant_tag != expected_kv_quant_tag || kv_quant_tag(&cache.config) != expected_kv_quant_tag {
        return Err(RestoreRejectReason::KvQuantTagMismatch);
    }
    if cache.deepseek41.is_some() {
        return Err(RestoreRejectReason::PartialLayerOrShapeMismatch);
    }
    if cache.poisoned || cache.config.window.is_some() || cp.token_len > cache.len || cache.verify_prefix_stores_with_ring_restore(cp.token_len, true).is_err() {
        return Err(RestoreRejectReason::CachePoisonedOrShorter);
    }
    let n = cache.layers.len();
    if cp.layer_count != n || cp.linear.len() != n || cp.qwen4_ple_conv.len() != n || cp.inkling2_conv.len() != n {
        return Err(RestoreRejectReason::PartialLayerOrShapeMismatch);
    }
    if cp.token_len > 0 && cp.layer_mask != cache_recurrent_layer_mask(cache) {
        return Err(RestoreRejectReason::PartialLayerOrShapeMismatch);
    }
    for i in 0..n {
        let lin_ok = if cache.slot_layout(i).ring > 0 && cp.token_len > 0 {
            cache.valid_swa_pair(i, cp.token_len, cp.linear[i].as_ref())
        } else { match (&cache.linear[i], &cp.linear[i]) {
            (Some(cur), Some(b)) => b.conv.validate_against(cur.conv.dtype(), cur.conv.shape()) && b.s.validate_against(cur.s.dtype(), cur.s.shape()),
            (None, None) => true,
            _ => false,
        } };
        let ple_ok = match (&cache.qwen4_ple_conv[i], &cp.qwen4_ple_conv[i]) {
            (Some(cur), Some(b)) => b.validate_against(cur.dtype(), cur.shape()),
            (None, None) => true,
            _ => false,
        };
        let ink_ok = match (&cache.inkling2_conv[i], &cp.inkling2_conv[i]) {
            (Some(cur), Some(b)) => b.validate_against(cur.dtype(), cur.shape()),
            (None, None) => true,
            _ => false,
        };
        if !lin_ok || !ple_ok || !ink_ok {
            return Err(RestoreRejectReason::PartialLayerOrShapeMismatch);
        }
    }
    if let Some(ref hc) = cp.mtp_last_hc
        && (!hc.validate_self() || hc.bytes.len() > MTP_LAST_HC_MAX_BYTES)
    {
        return Err(RestoreRejectReason::PartialLayerOrShapeMismatch);
    }
    if crate::eval(&cache.arrays()).is_err() {
        return Err(RestoreRejectReason::CachePoisonedOrShorter);
    }

    // Materialise all restored arrays BEFORE mutating `cache` so allocation failures remain atomic.
    let map_err = |_| RestoreRejectReason::PartialLayerOrShapeMismatch;
    let new_linear: Vec<Option<LinearState>> = cp
        .linear
        .iter().enumerate().map(|(i, o)| if cache.slot_layout(i).ring > 0 { None } else { o.as_ref() })
        .map(|o| o.map(|b| Ok(LinearState { conv: b.conv.restore(device).map_err(map_err)?, s: b.s.restore(device).map_err(map_err)? })).transpose())
        .collect::<std::result::Result<_, _>>()?;
    let new_ple: Vec<Option<Array>> = cp.qwen4_ple_conv.iter().map(|o| o.as_ref().map(|b| b.restore(device).map_err(map_err)).transpose()).collect::<std::result::Result<_, _>>()?;
    let new_ink: Vec<Option<Array>> = cp.inkling2_conv.iter().map(|o| o.as_ref().map(|b| b.restore(device).map_err(map_err)).transpose()).collect::<std::result::Result<_, _>>()?;
    let new_mtp_hc = cp.mtp_last_hc.as_ref().map(|b| b.restore(device).map_err(map_err)).transpose()?;

    let (swa_layers, ring_highwater) = cache.restore_swa_pairs(cp.token_len, &cp.linear, device).map_err(map_err)?;
    cache.rewind_shared_trunk(cp.token_len);
    if cp.token_len == 0 {
        cache.reserve = 0;
        cache.layers.iter_mut().for_each(|l| *l = None);
        cache.qwen4_idx_k.iter_mut().for_each(|l| *l = None);
        cache.qwen4_idx_pool.iter_mut().for_each(|l| *l = None);
        cache.mla_kv.iter_mut().for_each(|l| *l = None);
    }
    for (i, layer) in swa_layers {
        cache.layers[i] = Some(layer);
    }
    cache.ring_highwater = ring_highwater;
    cache.linear = new_linear;
    cache.qwen4_ple_conv = new_ple;
    cache.qwen4_prev_tokens = cp.qwen4_prev_tokens.clone();
    cache.inkling2_conv = new_ink;
    cache.spec_steps = None;
    cache.capture_spec_steps = false;
    cache.qwen4_last_res_hc = None;
    cache.rewind_sealed_planes(cp.token_len);
    cache.len = cp.token_len;
    cache.mm_pos = cp.mm_pos.clone();
    cache.first_media_pos = cp.first_media_pos;
    cache.mm_trim();
    Ok(new_mtp_hc)
}

/// Outcome of inserting a checkpoint into [`TurnRewindRing`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RingInsertOutcome {
    Inserted { budget_evicted: usize, total_evicted: usize, live_bytes: usize },
    DroppedOversized { size_bytes: usize, budget_bytes: usize },
    Disabled,
}

/// 1 pinned prefix anchor + bounded FIFO turn-end ring in pageable host memory.
#[derive(Clone, Debug)]
pub struct TurnRewindRing {
    pinned_anchor: Option<Arc<TurnCheckpoint>>,
    recent_turns: VecDeque<Arc<TurnCheckpoint>>,
    max_recent_slots: usize,
    max_host_bytes: usize,
    live_host_bytes: usize,
}

impl TurnRewindRing {
    pub fn new(max_recent_slots: usize, max_host_bytes: usize) -> Self {
        Self { pinned_anchor: None, recent_turns: VecDeque::new(), max_recent_slots, max_host_bytes, live_host_bytes: 0 }
    }

    pub fn is_enabled(&self) -> bool { self.max_recent_slots > 0 && self.max_host_bytes > 0 }
    pub fn is_empty(&self) -> bool { self.pinned_anchor.is_none() && self.recent_turns.is_empty() }
    pub fn pinned_anchor(&self) -> Option<&Arc<TurnCheckpoint>> { self.pinned_anchor.as_ref() }
    pub fn recent_turns(&self) -> &VecDeque<Arc<TurnCheckpoint>> { &self.recent_turns }
    pub fn recent_len(&self) -> usize { self.recent_turns.len() }
    pub fn max_recent_slots(&self) -> usize { self.max_recent_slots }
    pub fn max_host_bytes(&self) -> usize { self.max_host_bytes }
    pub fn live_host_bytes(&self) -> usize { self.live_host_bytes }
    pub fn anchor_bytes(&self) -> usize { self.pinned_anchor.as_ref().map_or(0, |a| a.host_bytes) }
    pub fn anchor_tokens(&self) -> usize { self.pinned_anchor.as_ref().map_or(0, |a| a.token_len) }

    /// Clear all stored checkpoints, returning the number of host bytes freed.
    pub fn clear(&mut self) -> usize {
        let freed = self.live_host_bytes;
        self.pinned_anchor = None;
        self.recent_turns.clear();
        self.live_host_bytes = 0;
        freed
    }

    /// Evict the oldest entry from `recent_turns` (FIFO). Returns bytes freed, or `None` if empty.
    pub fn evict_oldest_recent(&mut self) -> Option<usize> {
        let old = self.recent_turns.pop_front()?;
        self.live_host_bytes = self.live_host_bytes.saturating_sub(old.host_bytes);
        Some(old.host_bytes)
    }

    /// Evict the pinned anchor (used only under global peer eviction pressure).
    pub fn evict_pinned_anchor(&mut self) -> Option<usize> {
        let old = self.pinned_anchor.take()?;
        self.live_host_bytes = self.live_host_bytes.saturating_sub(old.host_bytes);
        Some(old.host_bytes)
    }

    /// Insert `cp` either as the pinned prefix anchor (`pin_as_anchor == true`) or onto the FIFO
    /// `recent_turns` ring (`pin_as_anchor == false`), enforcing Lock 1 budget semantics.
    pub fn insert(&mut self, cp: Arc<TurnCheckpoint>, pin_as_anchor: bool) -> RingInsertOutcome {
        if !self.is_enabled() {
            return RingInsertOutcome::Disabled;
        }
        let new_bytes = cp.host_bytes;
        if pin_as_anchor {
            // Lock 1: check `new_bytes <= max_host_bytes` BEFORE dropping `prev_anchor`.
            if new_bytes > self.max_host_bytes {
                return RingInsertOutcome::DroppedOversized { size_bytes: new_bytes, budget_bytes: self.max_host_bytes };
            }
            let mut effective_live = self.live_host_bytes.saturating_sub(self.anchor_bytes());
            let mut budget_evicted = 0usize;
            while effective_live.saturating_add(new_bytes) > self.max_host_bytes {
                let Some(old) = self.recent_turns.pop_front() else { break };
                effective_live = effective_live.saturating_sub(old.host_bytes);
                budget_evicted += 1;
            }
            self.pinned_anchor = Some(cp);
            self.live_host_bytes = effective_live.saturating_add(new_bytes);
            return RingInsertOutcome::Inserted { budget_evicted, total_evicted: budget_evicted, live_bytes: self.live_host_bytes };
        }
        if new_bytes > self.max_host_bytes || self.anchor_bytes().saturating_add(new_bytes) > self.max_host_bytes {
            return RingInsertOutcome::DroppedOversized { size_bytes: new_bytes, budget_bytes: self.max_host_bytes };
        }
        if self.recent_turns.back().is_some_and(|b| b.tokens == cp.tokens)
            && let Some(prev) = self.recent_turns.pop_back()
        {
            self.live_host_bytes = self.live_host_bytes.saturating_sub(prev.host_bytes);
        }
        let (mut slot_evicted, mut budget_evicted) = (0usize, 0usize);
        while self.recent_turns.len() >= self.max_recent_slots {
            let Some(old) = self.recent_turns.pop_front() else { break };
            self.live_host_bytes = self.live_host_bytes.saturating_sub(old.host_bytes);
            slot_evicted += 1;
        }
        while self.live_host_bytes.saturating_add(new_bytes) > self.max_host_bytes {
            let Some(old) = self.recent_turns.pop_front() else { break };
            self.live_host_bytes = self.live_host_bytes.saturating_sub(old.host_bytes);
            budget_evicted += 1;
        }
        self.recent_turns.push_back(cp);
        self.live_host_bytes = self.live_host_bytes.saturating_add(new_bytes);
        RingInsertOutcome::Inserted { budget_evicted, total_evicted: slot_evicted + budget_evicted, live_bytes: self.live_host_bytes }
    }

    /// Lock 2: fast pre-filter by 64-bit `prefix_hash` + REQUIRED exact `&[u32]` prefix equality
    /// (`cached_tokens.starts_with(&c.tokens) && prompt_tokens.starts_with(&c.tokens)`) BEFORE
    /// `.max_by_key(|c| c.token_len)`.
    pub fn best_rewind_match(
        &self,
        cached_tokens: &[u32],
        prompt_tokens: &[u32],
        max_reuse: usize,
        cache_len: usize,
    ) -> Option<Arc<TurnCheckpoint>> {
        self.pinned_anchor
            .iter()
            .chain(self.recent_turns.iter())
            .filter(|c| {
                c.token_len > 0
                    && c.token_len <= max_reuse
                    && c.token_len <= cache_len
                    && c.token_len <= prompt_tokens.len()
                    && c.tokens.len() == c.token_len
                    && hash_tokens(&prompt_tokens[..c.token_len]) == c.prefix_hash
                    && cached_tokens.starts_with(&c.tokens)
                    && prompt_tokens.starts_with(&c.tokens)
            })
            .max_by_key(|c| c.token_len)
            .cloned()
    }

    /// Prune any checkpoint extending past `new_len` or diverging from `cached_tokens`, returning
    /// the host bytes freed.
    pub fn prune_after_rewind(&mut self, cached_tokens: &[u32], new_len: usize) -> usize {
        let mut freed = 0usize;
        if let Some(a) = self.pinned_anchor.as_ref()
            && (a.token_len > new_len || !cached_tokens.starts_with(&a.tokens))
        {
            freed = freed.saturating_add(a.host_bytes);
            self.pinned_anchor = None;
        }
        self.recent_turns.retain(|c| {
            let keep = c.token_len <= new_len && cached_tokens.starts_with(&c.tokens);
            if !keep {
                freed = freed.saturating_add(c.host_bytes);
            }
            keep
        });
        self.live_host_bytes = self.live_host_bytes.saturating_sub(freed);
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_cp(tokens: &[u32], host_bytes: usize, hash_override: Option<u64>) -> Arc<TurnCheckpoint> {
        Arc::new(TurnCheckpoint {
            arch_fingerprint: 0xAA,
            kv_quant_tag: 0,
            layer_count: 1,
            layer_mask: 1,
            token_len: tokens.len(),
            mm_pos: Default::default(),
            first_media_pos: None,
            prefix_hash: hash_override.unwrap_or_else(|| hash_tokens(tokens)),
            tokens: Arc::from(tokens),
            host_bytes,
            linear: vec![None],
            qwen4_ple_conv: vec![None],
            qwen4_prev_tokens: Vec::new(),
            inkling2_conv: vec![None],
            mtp_last_hc: None,
        })
    }

    #[test]
    fn deepseek41_turn_checkpoint_capture_is_unsupported() {
        let mut cache = KvCache::new(1, KvCacheConfig::default());
        cache.deepseek41 = Some(super::super::deepseek41::DeepSeek41KvState::new(1));
        assert!(matches!(
            capture_turn_checkpoint(&cache, &[], None, 0xAA, 0),
            Err(Error::Unsupported(ref msg)) if msg == "deepseek41: turn rewind checkpointing unsupported (Slice 1)"
        ));
    }

    #[test]
    fn deepseek41_turn_checkpoint_restore_is_atomic_on_rejection() {
        let mut cache = KvCache::new(1, KvCacheConfig::default());
        cache.len = 3;
        let mut cp = fake_cp(&[1], 0, None).as_ref().clone();
        cp.layer_mask = 0;
        // This empty checkpoint passed the generic restore checks before the architecture guard.
        assert!(restore_checkpoint_into_cache(&mut cache, &cp, 0xAA, 0, Device::Cpu).is_ok());
        assert_eq!(cache.len(), 1);

        cache.len = 3;
        let mut state = super::super::deepseek41::DeepSeek41KvState::new(1);
        state.prev = vec![2, 3];
        cache.deepseek41 = Some(state);
        assert!(matches!(
            restore_checkpoint_into_cache(&mut cache, &cp, 0xAA, 0, Device::Cpu),
            Err(RestoreRejectReason::PartialLayerOrShapeMismatch)
        ));
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.deepseek41.as_ref().map(|s| s.prev.as_slice()), Some([2, 3].as_slice()));
    }

    #[test]
    fn anchor_replace_no_spurious_evict() {
        let mut ring = TurnRewindRing::new(4, 100);
        assert_eq!(ring.insert(fake_cp(&[1, 2, 3], 40, None), true), RingInsertOutcome::Inserted { budget_evicted: 0, total_evicted: 0, live_bytes: 40 });
        assert_eq!(ring.insert(fake_cp(&[1, 2, 3, 4], 25, None), false), RingInsertOutcome::Inserted { budget_evicted: 0, total_evicted: 0, live_bytes: 65 });
        assert_eq!(ring.insert(fake_cp(&[1, 2, 3, 4, 5], 25, None), false), RingInsertOutcome::Inserted { budget_evicted: 0, total_evicted: 0, live_bytes: 90 });

        // Replace anchor (45 B): effective_live = 90 - 40 = 50; 50 + 45 = 95 <= 100 => 0 evictions.
        assert_eq!(ring.insert(fake_cp(&[1, 2, 3, 99], 45, None), true), RingInsertOutcome::Inserted { budget_evicted: 0, total_evicted: 0, live_bytes: 95 });
        assert_eq!((ring.recent_len(), ring.anchor_tokens()), (2, 4));

        // Oversized anchor candidate (120 B > 100 B) preserves live anchor and both turns.
        assert_eq!(ring.insert(fake_cp(&[1, 2, 3, 99, 100], 120, None), true), RingInsertOutcome::DroppedOversized { size_bytes: 120, budget_bytes: 100 });
        assert_eq!((ring.anchor_tokens(), ring.anchor_bytes(), ring.recent_len(), ring.live_host_bytes()), (4, 45, 2, 95));
    }

    #[test]
    fn longer_mismatch_does_not_mask_ancestor() {
        let mut ring = TurnRewindRing::new(4, 1024);
        let target_prompt = [10u32, 20, 30, 40, 50, 60];
        let colliding_hash = hash_tokens(&target_prompt[..5]);
        ring.insert(fake_cp(&[10, 20, 30], 16, None), true);
        ring.insert(fake_cp(&[10, 20, 30, 99, 100, 101], 16, None), false);
        ring.insert(fake_cp(&[10, 20, 30, 77, 88], 16, Some(colliding_hash)), false);

        for cached in [&[10u32, 20, 30, 99, 100, 101][..], &[10, 20, 30, 77, 88, 89][..]] {
            let hit = ring.best_rewind_match(cached, &target_prompt, target_prompt.len() - 1, cached.len()).expect("ancestor must match");
            assert_eq!((hit.token_len, &*hit.tokens), (3, &[10, 20, 30][..]));
        }
    }

    #[test]
    fn best_rewind_match_skips_candidates_longer_than_prompt_without_panic() {
        let mut ring = TurnRewindRing::new(4, 1024);
        let cached = [1u32, 2, 3, 4, 5, 6];
        ring.insert(fake_cp(&[1, 2, 3, 4, 5], 16, None), false);

        // Oversized candidate (`token_len == 5 > prompt_tokens.len() == 2`) with `max_reuse > prompt_tokens.len()`
        // must be skipped silently without slicing OOB.
        assert!(ring.best_rewind_match(&cached, &[1, 2], 10, 10).is_none());

        // With both oversized (`token_len == 5`) and shorter matching (`token_len == 1`, `token_len == 2`)
        // candidates present, select the longest valid checkpoint.
        ring.insert(fake_cp(&[1], 16, None), false);
        ring.insert(fake_cp(&[1, 2], 16, None), false);
        let hit = ring
            .best_rewind_match(&cached, &[1, 2], 10, 10)
            .expect("longest valid candidate must match");
        assert_eq!((hit.token_len, &*hit.tokens), (2, &[1, 2][..]));
    }

    #[test]
    fn atomic_restore_rejects_mismatches_without_mutating_cache() {
        let cfg = KvCacheConfig::default();
        let mut cache = KvCache::new(2, cfg);
        let conv = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2], Device::Cpu).unwrap();
        let state = Array::from_slice(&[5.0f32, 6.0, 7.0, 8.0], &[1, 1, 2, 2], Device::Cpu).unwrap();
        crate::eval(&[&conv, &state]).unwrap();
        cache.linear[0] = Some(LinearState { conv: conv.clone(), s: state.clone() });
        cache.len = 4;
        let cp = capture_turn_checkpoint(&cache, &[1, 2, 3, 4], None, 0x1234, kv_quant_tag(&cfg)).unwrap();

        let conv2 = Array::from_slice(&[10.0f32, 20.0, 30.0, 40.0], &[1, 2, 2], Device::Cpu).unwrap();
        let state2 = Array::from_slice(&[50.0f32, 60.0, 70.0, 80.0], &[1, 1, 2, 2], Device::Cpu).unwrap();
        crate::eval(&[&conv2, &state2]).unwrap();
        cache.linear[0] = Some(LinearState { conv: conv2.clone(), s: state2.clone() });
        cache.len = 6;
        let check_untouched = |c: &KvCache| {
            assert_eq!(c.len(), 6);
            assert_eq!(c.linear[0].as_ref().unwrap().conv.to_bits().unwrap(), conv2.to_bits().unwrap());
            assert_eq!(c.linear[0].as_ref().unwrap().s.to_bits().unwrap(), state2.to_bits().unwrap());
        };

        assert_eq!(restore_checkpoint_into_cache(&mut cache, &cp, 0x9999, kv_quant_tag(&cfg), Device::Cpu).unwrap_err(), RestoreRejectReason::ArchFingerprintMismatch);
        check_untouched(&cache);
        assert_eq!(restore_checkpoint_into_cache(&mut cache, &cp, 0x1234, kv_quant_tag(&cfg) ^ 1, Device::Cpu).unwrap_err(), RestoreRejectReason::KvQuantTagMismatch);
        check_untouched(&cache);
        let mut bad_shape = cp.clone();
        bad_shape.linear[0].as_mut().unwrap().conv.shape = vec![1, 4, 1];
        assert_eq!(restore_checkpoint_into_cache(&mut cache, &bad_shape, 0x1234, kv_quant_tag(&cfg), Device::Cpu).unwrap_err(), RestoreRejectReason::PartialLayerOrShapeMismatch);
        check_untouched(&cache);
        let mut bad_mask = cp.clone();
        bad_mask.layer_mask = 0b11;
        assert_eq!(restore_checkpoint_into_cache(&mut cache, &bad_mask, 0x1234, kv_quant_tag(&cfg), Device::Cpu).unwrap_err(), RestoreRejectReason::PartialLayerOrShapeMismatch);
        check_untouched(&cache);
        let mut too_long = cp.clone();
        too_long.token_len = 8;
        assert_eq!(restore_checkpoint_into_cache(&mut cache, &too_long, 0x1234, kv_quant_tag(&cfg), Device::Cpu).unwrap_err(), RestoreRejectReason::CachePoisonedOrShorter);
        check_untouched(&cache);
        cache.poisoned = true;
        assert_eq!(restore_checkpoint_into_cache(&mut cache, &cp, 0x1234, kv_quant_tag(&cfg), Device::Cpu).unwrap_err(), RestoreRejectReason::CachePoisonedOrShorter);
        check_untouched(&cache);
        cache.poisoned = false;

        assert!(restore_checkpoint_into_cache(&mut cache, &cp, 0x1234, kv_quant_tag(&cfg), Device::Cpu).is_ok());
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.linear[0].as_ref().unwrap().conv.to_bits().unwrap(), conv.to_bits().unwrap());
        assert_eq!(cache.linear[0].as_ref().unwrap().s.to_bits().unwrap(), state.to_bits().unwrap());
    }
}
