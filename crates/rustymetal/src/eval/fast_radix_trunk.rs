//! Split-K Radix-Trunk MMA + Segment + Merge GPU attention (`Prim::FastRadixTrunkDecodeBatch`,
//! `ExecMode::Fast`, native-`F16` full-cache GQA `D in {64, 128, 256}`, Q in `{F16, F32}`).
//!
//! Decoupled from `crate::serve` (respecting the `M7 serve` layering boundary): exposes
//! crate-internal `AtomicU64` counters read by `serve/metrics.rs`.

use super::NodeEncoder;
use super::fast_attn::flash_decode_splits;
use super::fast_attn_batch::MAX_FLASH_DECODE_BATCH;
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::kvcache::MIN_RADIX_TRUNK_LEN;
use crate::layout::kv_head_stride;
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const ERR_INVALID_INPUTS: &str = "FastRadixTrunkDecodeBatch invalid slot/trunk inputs";

static RADIX_TRUNK_MMA_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static RADIX_TRUNK_QUERIES_BATCHED: AtomicU64 = AtomicU64::new(0);
static RADIX_TRUNK_KV_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);
static RADIX_TRUNK_SEG_FALLBACK_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static OWNER_STATS: OnceLock<Mutex<HashMap<u64, RadixTrunkStats>>> = OnceLock::new();

fn owner_stats_map() -> &'static Mutex<HashMap<u64, RadixTrunkStats>> {
    OWNER_STATS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Crate-internal counters exported to `serve/metrics.rs` without importing `serve`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RadixTrunkStats {
    pub(crate) mma_dispatches: u64,
    pub(crate) queries_batched: u64,
    pub(crate) kv_bytes_saved: u64,
}

pub(crate) fn radix_trunk_stats() -> RadixTrunkStats {
    RadixTrunkStats {
        mma_dispatches: RADIX_TRUNK_MMA_DISPATCHES.load(Ordering::Relaxed),
        queries_batched: RADIX_TRUNK_QUERIES_BATCHED.load(Ordering::Relaxed),
        kv_bytes_saved: RADIX_TRUNK_KV_BYTES_SAVED.load(Ordering::Relaxed),
    }
}

pub(crate) fn radix_trunk_stats_for_owner(owner_id: u64) -> RadixTrunkStats {
    if owner_id == 0 {
        return RadixTrunkStats::default();
    }
    let guard = owner_stats_map().lock().unwrap_or_else(|e| e.into_inner());
    guard.get(&owner_id).copied().unwrap_or_default()
}

pub(crate) fn drop_radix_trunk_owner_stats(owner_id: u64) {
    if owner_id == 0 {
        return;
    }
    let mut guard = owner_stats_map().lock().unwrap_or_else(|e| e.into_inner());
    guard.remove(&owner_id);
}

/// Snapshot `(mma_dispatches, queries_batched, kv_bytes_saved, resident_bytes)` for tests/telemetry.
#[doc(hidden)]
pub fn radix_trunk_stats_snapshot() -> (u64, u64, u64, u64) {
    let s = radix_trunk_stats();
    (s.mma_dispatches, s.queries_batched, s.kv_bytes_saved, crate::kvcache::radix_trunk_resident_bytes())
}

/// Process-wide count of zero-copy 2-segment Split-K fallback (`use_mma == false`) dispatches.
#[doc(hidden)]
pub fn radix_trunk_seg_fallback_dispatches() -> u64 {
    RADIX_TRUNK_SEG_FALLBACK_DISPATCHES.load(Ordering::Relaxed)
}

fn bounds_err(msg: impl Into<String>) -> Error {
    Error::Internal(format!("RadixTrunkMma bounds/address check failed: {}", msg.into()))
}

impl Array {
    /// Build a `Prim::FastRadixTrunkDecodeBatch` graph node attending queries `q [1, H, M_tot, D]`
    /// against one shared native-`F16` KV trunk `(trunk_k, trunk_v)` plus `B` per-slot private
    /// tails `(tail_ks[s], tail_vs[s])`.
    ///
    /// Every trunk and tail `Array` is passed as an explicit `Prim` input so `OpenBatch::order`
    /// and `batch.keep_alive` protect all Metal buffers across async command buffers.
    /// Returns `[1, M_tot, H * D]`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_radix_trunk_decode_batch(
        q: &Array,
        meta: &Array,
        trunk_k: &Array,
        trunk_v: &Array,
        tail_ks: &[Array],
        tail_vs: &[Array],
        scale: f32,
        trunk_len: usize,
        max_tail_vis: u32,
        use_mma: bool,
    ) -> Result<Array> {
        Self::try_fast_radix_trunk_decode_batch_owned(
            q, meta, trunk_k, trunk_v, tail_ks, tail_vs, scale, trunk_len, max_tail_vis, use_mma, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_fast_radix_trunk_decode_batch_owned(
        q: &Array,
        meta: &Array,
        trunk_k: &Array,
        trunk_v: &Array,
        tail_ks: &[Array],
        tail_vs: &[Array],
        scale: f32,
        trunk_len: usize,
        max_tail_vis: u32,
        use_mma: bool,
        owner_id: u64,
    ) -> Result<Array> {
        let b = tail_ks.len();
        if b == 0 || b > MAX_FLASH_DECODE_BATCH || tail_vs.len() != b {
            return Err(Error::InvalidArgument(ERR_INVALID_INPUTS.into()));
        }
        if q.ndim() != 4 || q.shape()[0] != 1 {
            return Err(Error::InvalidArgument(ERR_INVALID_INPUTS.into()));
        }
        let (h, m_tot, d) = (q.shape()[1], q.shape()[2], q.shape()[3]);
        if h == 0
            || m_tot == 0
            || !matches!(d, 64 | 128 | 256)
            || !matches!(q.dtype(), Dtype::F16 | Dtype::F32)
        {
            return Err(Error::InvalidArgument(ERR_INVALID_INPUTS.into()));
        }
        let dev = q.device();
        if meta.ndim() != 2
            || meta.dtype() != Dtype::U32
            || meta.shape() != [m_tot, 4]
            || meta.device() != dev
            || !meta.is_evaluated()
            || !meta.is_row_major()
        {
            return Err(Error::InvalidArgument(ERR_INVALID_INPUTS.into()));
        }
        if trunk_k.ndim() != 4
            || trunk_v.ndim() != 4
            || trunk_k.shape()[0] != 1
            || trunk_v.shape()[0] != 1
            || trunk_k.shape()[1] != trunk_v.shape()[1]
            || trunk_k.shape()[3] != d
            || trunk_v.shape()[3] != d
            || trunk_k.dtype() != Dtype::F16
            || trunk_v.dtype() != Dtype::F16
            || trunk_k.device() != dev
            || trunk_v.device() != dev
            || trunk_len > trunk_k.shape()[2]
            || trunk_len > trunk_v.shape()[2]
        {
            return Err(Error::InvalidArgument(ERR_INVALID_INPUTS.into()));
        }
        let hkv = trunk_k.shape()[1];
        if hkv == 0 || !h.is_multiple_of(hkv) {
            return Err(Error::InvalidArgument(ERR_INVALID_INPUTS.into()));
        }
        let trunk_len_u32 =
            u32::try_from(trunk_len).map_err(|_| Error::InvalidArgument(ERR_INVALID_INPUTS.into()))?;
        let mut inputs = Vec::with_capacity(4 + 2 * b);
        inputs.push(q.try_contiguous()?);
        // Bind the exact already-evaluated, row-major `meta` snapshot validated on host during encode.
        inputs.push(meta.clone());
        inputs.push(trunk_k.clone());
        inputs.push(trunk_v.clone());
        for (tk, tv) in tail_ks.iter().zip(tail_vs) {
            if tk.ndim() != 4
                || tv.ndim() != 4
                || tk.shape()[0] != 1
                || tv.shape()[0] != 1
                || tk.shape()[1] != hkv
                || tv.shape()[1] != hkv
                || tk.shape()[3] != d
                || tv.shape()[3] != d
                || tk.dtype() != Dtype::F16
                || tv.dtype() != Dtype::F16
                || tk.device() != dev
                || tv.device() != dev
            {
                return Err(Error::InvalidArgument(ERR_INVALID_INPUTS.into()));
            }
        }
        inputs.extend(tail_ks.iter().cloned());
        inputs.extend(tail_vs.iter().cloned());
        Array::op(
            Prim::FastRadixTrunkDecodeBatch {
                scale_bits: scale.to_bits(),
                num_slots: b as u16,
                trunk_len: trunk_len_u32,
                max_tail_vis,
                use_mma,
                owner_id,
            },
            q.dtype(),
            vec![1, m_tot, h * d],
            dev,
            inputs,
        )
    }
}

fn build_tail_kv_tables(
    ks: &[Array],
    k_stors: &[Arc<Storage>],
    vs: &[Array],
    v_stors: &[Arc<Storage>],
    slot_tail_ends: &[usize],
    enc: &NodeEncoder<'_>,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let b = ks.len();
    let mut k_ptrs = Vec::with_capacity(b * 8);
    let mut v_ptrs = Vec::with_capacity(b * 8);
    let mut kv_hs_bytes = Vec::with_capacity(b * 8);
    for (s, (((ka, ks_s), va), vs_s)) in ks.iter().zip(k_stors).zip(vs).zip(v_stors).enumerate() {
        let need_rows = slot_tail_ends[s];
        if need_rows > ka.shape()[2] || need_rows > va.shape()[2] {
            return Err(bounds_err(format!(
                "slot {s} tail_end {need_rows} exceeds tail store rows ({}, {})",
                ka.shape()[2],
                va.shape()[2]
            )));
        }
        if ka.shape()[2] == 0 || va.shape()[2] == 0 {
            k_ptrs.extend_from_slice(&0u64.to_ne_bytes());
            v_ptrs.extend_from_slice(&0u64.to_ne_bytes());
            kv_hs_bytes.extend_from_slice(&0u64.to_ne_bytes());
            continue;
        }
        let Some(k_hs) = kv_head_stride(ka.shape(), ka.strides()) else {
            return Err(bounds_err(format!("slot {s} tail K is not head-strided")));
        };
        if kv_head_stride(va.shape(), va.strides()) != Some(k_hs) {
            return Err(bounds_err(format!("slot {s} tail K/V head stride mismatch")));
        }
        enc.use_resource(ks_s.buffer(), false);
        enc.use_resource(vs_s.buffer(), false);
        let k_off = ka
            .offset()
            .checked_mul(ka.dtype().size())
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| bounds_err(format!("slot {s} tail K offset overflow")))?;
        let v_off = va
            .offset()
            .checked_mul(va.dtype().size())
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| bounds_err(format!("slot {s} tail V offset overflow")))?;
        let k_addr = ks_s
            .buffer()
            .gpu_address()
            .checked_add(k_off)
            .ok_or_else(|| bounds_err(format!("slot {s} tail K gpuAddress overflow")))?;
        let v_addr = vs_s
            .buffer()
            .gpu_address()
            .checked_add(v_off)
            .ok_or_else(|| bounds_err(format!("slot {s} tail V gpuAddress overflow")))?;
        k_ptrs.extend_from_slice(&k_addr.to_ne_bytes());
        v_ptrs.extend_from_slice(&v_addr.to_ne_bytes());
        kv_hs_bytes.extend_from_slice(&(k_hs as u64).to_ne_bytes());
    }
    Ok((k_ptrs, v_ptrs, kv_hs_bytes))
}

/// Static deterministic Split-K count along `trunk_len` for `t1_attn_radix_trunk_mm`
/// (`docs/developing.md` static rule, zero runtime autotuning):
/// targets `>= 64` threadgroups across `hkv * g_tiles` (clamped to `[1, 16]`), enforces a floor
/// of `2` splits once `trunk_len >= 512` to keep multi-GPU-core occupancy high on long trunks,
/// and caps at `ceil(trunk_len / 32).clamp(1, 32)` so every split spans at least one `BC = 32` tile.
fn trunk_mma_splits(trunk_len: usize, hkv: usize, g_tiles: usize) -> usize {
    let max_splits = trunk_len.div_ceil(32).clamp(1, 32);
    let base_tgs = hkv.saturating_mul(g_tiles).max(1);
    let target = 64usize.div_ceil(base_tgs).clamp(1, 16);
    let floor = if trunk_len >= 512 { 2 } else { 1 };
    target.max(floor).min(max_splits)
}

#[allow(clippy::too_many_arguments)]
fn pack_params(
    h: u32,
    hkv: u32,
    m_tot: u32,
    d: u32,
    trunk_len: u32,
    trunk_splits: u32,
    splits_total: u32,
    seg_splits: u32,
    split_base: u32,
    seg_mode: u32,
    vec4: bool,
    num_slots: u16,
    scale_bits: u32,
    q_off: u64,
    trunk_kv_hs: u64,
    trunk_k_off: u64,
    trunk_v_off: u64,
) -> [u8; 88] {
    let mut fp = [0u8; 88];
    fp[0..4].copy_from_slice(&h.to_ne_bytes());
    fp[4..8].copy_from_slice(&hkv.to_ne_bytes());
    fp[8..12].copy_from_slice(&m_tot.to_ne_bytes());
    fp[12..16].copy_from_slice(&d.to_ne_bytes());
    fp[16..20].copy_from_slice(&trunk_len.to_ne_bytes());
    fp[20..24].copy_from_slice(&trunk_splits.to_ne_bytes());
    fp[24..28].copy_from_slice(&splits_total.to_ne_bytes());
    fp[28..32].copy_from_slice(&seg_splits.to_ne_bytes());
    fp[32..36].copy_from_slice(&split_base.to_ne_bytes());
    fp[36..40].copy_from_slice(&seg_mode.to_ne_bytes());
    fp[40..44].copy_from_slice(&u32::from(vec4).to_ne_bytes());
    fp[44..48].copy_from_slice(&u32::from(num_slots).to_ne_bytes());
    fp[48..52].copy_from_slice(&scale_bits.to_ne_bytes());
    // fp[52..56] = _pad (0)
    fp[56..64].copy_from_slice(&q_off.to_ne_bytes());
    fp[64..72].copy_from_slice(&trunk_kv_hs.to_ne_bytes());
    fp[72..80].copy_from_slice(&trunk_k_off.to_ne_bytes());
    fp[80..88].copy_from_slice(&trunk_v_off.to_ne_bytes());
    fp
}

/// Encode `Prim::FastRadixTrunkDecodeBatch` on GPU in 2–3 dispatches:
/// - MMA mode (`use_mma == true`): `t1_attn_radix_trunk_mm` + optional `t1_attn_radix_trunk_seg`
///   (tails) + `t1_attn_radix_trunk_merge`.
/// - 2-segment Split-K fallback (`use_mma == false`): `t1_attn_radix_trunk_seg` (trunk) +
///   optional `t1_attn_radix_trunk_seg` (tails) + `t1_attn_radix_trunk_merge`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_radix_trunk_decode_batch_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    num_slots: u16,
    trunk_len: u32,
    max_tail_vis: u32,
    use_mma: bool,
    owner_id: u64,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let b = num_slots as usize;
    if b == 0 || b > MAX_FLASH_DECODE_BATCH || inputs.len() != 4 + 2 * b {
        return Err(bounds_err(format!("invalid slot count {b} for {} inputs", inputs.len())));
    }
    let q = &inputs[0];
    let meta = &inputs[1];
    let trunk_k = &inputs[2];
    let trunk_v = &inputs[3];
    let &[1, h, m_tot, d] = q.shape() else {
        return Err(bounds_err(format!("expected Q [1, H, M_tot, D], got {:?}", q.shape())));
    };
    if !matches!(d, 64 | 128 | 256) || !matches!(node.dtype(), Dtype::F16 | Dtype::F32) {
        return Err(bounds_err(format!("unsupported head_dim={d} or q_dtype={:?}", node.dtype())));
    }
    let hkv = trunk_k.shape()[1];
    if hkv == 0 || !h.is_multiple_of(hkv) {
        return Err(bounds_err(format!("invalid H={h} Hkv={hkv}")));
    }
    let gqa = h / hkv;
    let g_total = m_tot.checked_mul(gqa).ok_or_else(|| bounds_err("G overflow"))?;
    let trunk_len_us = trunk_len as usize;
    if trunk_len_us > trunk_k.shape()[2] || trunk_len_us > trunk_v.shape()[2] {
        return Err(bounds_err(format!(
            "trunk_len {trunk_len_us} exceeds trunk store rows ({}, {})",
            trunk_k.shape()[2],
            trunk_v.shape()[2]
        )));
    }
    let Some(trunk_kv_hs) = kv_head_stride(trunk_k.shape(), trunk_k.strides()) else {
        return Err(bounds_err("trunk K is not head-strided"));
    };
    if kv_head_stride(trunk_v.shape(), trunk_v.strides()) != Some(trunk_kv_hs) {
        return Err(bounds_err("trunk K/V head stride mismatch"));
    }

    // Checked trunk addresses & residency registration (`use_resource` before `gpu_address`).
    enc.use_resource(ins[2].buffer(), false);
    enc.use_resource(ins[3].buffer(), false);
    let tk_byte_off = trunk_k
        .offset()
        .checked_mul(trunk_k.dtype().size())
        .and_then(|o| u64::try_from(o).ok())
        .ok_or_else(|| bounds_err("trunk K offset overflow"))?;
    let tv_byte_off = trunk_v
        .offset()
        .checked_mul(trunk_v.dtype().size())
        .and_then(|o| u64::try_from(o).ok())
        .ok_or_else(|| bounds_err("trunk V offset overflow"))?;
    ins[2]
        .buffer()
        .gpu_address()
        .checked_add(tk_byte_off)
        .ok_or_else(|| bounds_err("trunk K gpuAddress overflow"))?;
    ins[3]
        .buffer()
        .gpu_address()
        .checked_add(tv_byte_off)
        .ok_or_else(|| bounds_err("trunk V gpuAddress overflow"))?;

    // Host-validate every query row in `meta [M_tot, 4]`: `(s_idx, k_start, k_end, t_len)`.
    if !meta.is_evaluated() || !meta.is_row_major() {
        return Err(bounds_err("meta must be evaluated and row-major"));
    }
    let meta_lo = meta.offset();
    let meta_hi = meta_lo.checked_add(m_tot.checked_mul(4).ok_or_else(|| bounds_err("meta len overflow"))?)
        .ok_or_else(|| bounds_err("meta range overflow"))?;
    let meta_vals = ins[1].read_bits_range(Dtype::U32, meta_lo, meta_hi)?;
    let mut slot_tail_ends = vec![0usize; b];
    let mut actual_max_tail_vis = 0u32;
    for m in 0..m_tot {
        let s_idx = meta_vals[m * 4] as usize;
        let k_start = meta_vals[m * 4 + 1];
        let k_end = meta_vals[m * 4 + 2];
        let t_len = meta_vals[m * 4 + 3];
        if s_idx >= b {
            return Err(bounds_err(format!("meta row {m} s_idx={s_idx} >= num_slots={b}")));
        }
        if t_len != trunk_len {
            return Err(bounds_err(format!("meta row {m} t_len={t_len} != trunk_len={trunk_len}")));
        }
        if use_mma && (k_start != 0 || k_end < trunk_len || trunk_len_us < MIN_RADIX_TRUNK_LEN || g_total < 16) {
            return Err(bounds_err(format!(
                "MMA preconditions violated on row {m}: k_start={k_start} k_end={k_end} trunk_len={trunk_len} G={g_total}"
            )));
        }
        if k_end > trunk_len {
            let tail_end = (k_end - trunk_len) as usize;
            slot_tail_ends[s_idx] = slot_tail_ends[s_idx].max(tail_end);
            let tail_vis = k_end.saturating_sub(trunk_len.max(k_start));
            actual_max_tail_vis = actual_max_tail_vis.max(tail_vis);
        }
    }

    let (tail_k_ptrs, tail_v_ptrs, tail_hs_bytes) = build_tail_kv_tables(
        &inputs[4..4 + b],
        &ins[4..4 + b],
        &inputs[4 + b..],
        &ins[4 + b..],
        &slot_tail_ends,
        enc,
    )?;

    let rows = m_tot.checked_mul(h).ok_or_else(|| bounds_err("rows overflow"))?;
    let _ = u32::try_from(rows).map_err(|_| bounds_err("rows exceeds u32::MAX"))?;
    let h_u32 = u32::try_from(h).map_err(|_| bounds_err("h exceeds u32::MAX"))?;
    let hkv_u32 = u32::try_from(hkv).map_err(|_| bounds_err("hkv exceeds u32::MAX"))?;
    let m_tot_u32 = u32::try_from(m_tot).map_err(|_| bounds_err("m_tot exceeds u32::MAX"))?;
    let d_u32 = u32::try_from(d).map_err(|_| bounds_err("d exceeds u32::MAX"))?;
    let eff_tail_vis = actual_max_tail_vis.max(max_tail_vis);
    let g_tiles = g_total.div_ceil(16);
    let trunk_splits = if trunk_len_us == 0 {
        0
    } else if use_mma {
        trunk_mma_splits(trunk_len_us, hkv, g_tiles)
    } else {
        flash_decode_splits(trunk_len_us, rows, d).max(1)
    };
    let tail_splits = if eff_tail_vis == 0 {
        0
    } else {
        flash_decode_splits(eff_tail_vis as usize, rows, d).max(1)
    };
    let splits_total = trunk_splits
        .checked_add(tail_splits)
        .ok_or_else(|| bounds_err("splits_total overflow"))?
        .max(1);
    let trunk_splits_u32 = u32::try_from(trunk_splits).map_err(|_| bounds_err("trunk_splits exceeds u32::MAX"))?;
    let splits_total_u32 = u32::try_from(splits_total).map_err(|_| bounds_err("splits_total exceeds u32::MAX"))?;

    let part_stride = d.checked_add(2).ok_or_else(|| bounds_err("part_stride overflow"))?;
    let scratch_bytes = rows
        .checked_mul(splits_total)
        .and_then(|n| n.checked_mul(part_stride))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| bounds_err("partials scratch bytes overflow"))?;
    let partials = Arc::new(Storage::alloc(scratch_bytes)?);

    let vec4 = q.offset().is_multiple_of(4)
        && trunk_k.offset().is_multiple_of(4)
        && trunk_v.offset().is_multiple_of(4)
        && trunk_kv_hs.is_multiple_of(4);
    let dt = crate::kvcache::kernel_dt(node.dtype(), Dtype::F16);
    let q_dt = node.dtype().name();
    let meta_byte_off = meta
        .offset()
        .checked_mul(4)
        .ok_or_else(|| bounds_err("meta byte offset overflow"))?;

    let mut dispatches = 0usize;
    if trunk_splits > 0 {
        let fp = pack_params(
            h_u32, hkv_u32, m_tot_u32, d_u32, trunk_len, trunk_splits_u32, splits_total_u32, trunk_splits_u32, 0, 0,
            vec4, num_slots, scale_bits, q.offset() as u64, trunk_kv_hs as u64, trunk_k.offset() as u64, trunk_v.offset() as u64,
        );
        if use_mma {
            let mm_pso = ctx.pipeline(&format!("t1_attn_radix_trunk_mm_d{d}_{dt}"))?;
            enc.set_pipeline(&mm_pso);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[2].buffer(), 0);
            enc.set_buffer(2, ins[3].buffer(), 0);
            enc.set_buffer(3, partials.buffer(), 0);
            enc.set_bytes(4, &fp);
            enc.dispatch_threadgroups(MTLSize::new(trunk_splits, hkv, g_tiles), MTLSize::x(64 * (d / 64)));
        } else {
            let seg_pso = ctx.pipeline(&format!("t1_attn_radix_trunk_seg_d{d}_{dt}"))?;
            enc.set_pipeline(&seg_pso);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[2].buffer(), 0);
            enc.set_buffer(2, ins[3].buffer(), 0);
            enc.set_bytes(3, &tail_k_ptrs);
            enc.set_bytes(4, &tail_v_ptrs);
            enc.set_bytes(5, &tail_hs_bytes);
            enc.set_buffer(6, ins[1].buffer(), meta_byte_off);
            enc.set_buffer(7, partials.buffer(), 0);
            enc.set_bytes(8, &fp);
            enc.dispatch_threadgroups(MTLSize::new(trunk_splits, rows, 1), MTLSize::x(128));
        }
        dispatches += 1;
    }

    if tail_splits > 0 || (trunk_splits == 0 && tail_splits == 0) {
        let seg_splits = tail_splits.max(1);
        let seg_splits_u32 = u32::try_from(seg_splits).map_err(|_| bounds_err("seg_splits exceeds u32::MAX"))?;
        let fp = pack_params(
            h_u32, hkv_u32, m_tot_u32, d_u32, trunk_len, trunk_splits_u32, splits_total_u32, seg_splits_u32,
            trunk_splits_u32, 1, vec4, num_slots, scale_bits, q.offset() as u64, trunk_kv_hs as u64,
            trunk_k.offset() as u64, trunk_v.offset() as u64,
        );
        let seg_pso = ctx.pipeline(&format!("t1_attn_radix_trunk_seg_d{d}_{dt}"))?;
        enc.set_pipeline(&seg_pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[2].buffer(), 0);
        enc.set_buffer(2, ins[3].buffer(), 0);
        enc.set_bytes(3, &tail_k_ptrs);
        enc.set_bytes(4, &tail_v_ptrs);
        enc.set_bytes(5, &tail_hs_bytes);
        enc.set_buffer(6, ins[1].buffer(), meta_byte_off);
        enc.set_buffer(7, partials.buffer(), 0);
        enc.set_bytes(8, &fp);
        enc.dispatch_threadgroups(MTLSize::new(seg_splits, rows, 1), MTLSize::x(128));
        dispatches += 1;
    }

    let fp_merge = pack_params(
        h_u32, hkv_u32, m_tot_u32, d_u32, trunk_len, trunk_splits_u32, splits_total_u32, 0, 0, 0, vec4, num_slots,
        scale_bits, q.offset() as u64, trunk_kv_hs as u64, trunk_k.offset() as u64, trunk_v.offset() as u64,
    );
    let merge_pso = ctx.pipeline(&format!("t1_attn_radix_trunk_merge_{q_dt}"))?;
    enc.set_pipeline(&merge_pso);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &fp_merge);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));
    dispatches += 1;

    scratch.push(partials);

    if use_mma {
        // `(B - 1) * trunk_bytes` estimate of shared-trunk KV read bytes avoided by batching `B` slots.
        let kv_bytes_per_slot = 2u64
            .saturating_mul(hkv as u64)
            .saturating_mul(trunk_len as u64)
            .saturating_mul(d as u64)
            .saturating_mul(2u64);
        let saved_est = kv_bytes_per_slot.saturating_mul((b as u64).saturating_sub(1));
        let q_batched = g_total as u64;
        RADIX_TRUNK_MMA_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        RADIX_TRUNK_QUERIES_BATCHED.fetch_add(q_batched, Ordering::Relaxed);
        RADIX_TRUNK_KV_BYTES_SAVED.fetch_add(saved_est, Ordering::Relaxed);
        if owner_id != 0 {
            let mut guard = owner_stats_map().lock().unwrap_or_else(|e| e.into_inner());
            let st = guard.entry(owner_id).or_default();
            st.mma_dispatches = st.mma_dispatches.saturating_add(1);
            st.queries_batched = st.queries_batched.saturating_add(q_batched);
            st.kv_bytes_saved = st.kv_bytes_saved.saturating_add(saved_est);
        }
    } else {
        RADIX_TRUNK_SEG_FALLBACK_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }

    Ok(dispatches)
}

#[cfg(test)]
mod tests {
    use super::trunk_mma_splits;

    #[test]
    fn trunk_mma_splits_static_rule_locked() {
        // Short trunks (128 tokens = 4 tiles of BC=32): capped at max_splits=4.
        assert_eq!(trunk_mma_splits(128, 2, 1), 4);
        assert_eq!(trunk_mma_splits(128, 8, 4), 2);
        assert_eq!(trunk_mma_splits(128, 8, 8), 1);
        // Medium trunks (512 tokens = 16 tiles): floor=2 even when base_tgs >= 64.
        assert_eq!(trunk_mma_splits(512, 8, 1), 8);
        assert_eq!(trunk_mma_splits(512, 8, 2), 4);
        assert_eq!(trunk_mma_splits(512, 8, 8), 2);
        // Long trunks (2048..8192 tokens): target clamped to <= 16, floor=2.
        assert_eq!(trunk_mma_splits(2048, 2, 1), 16);
        assert_eq!(trunk_mma_splits(2048, 8, 2), 4);
        assert_eq!(trunk_mma_splits(8192, 8, 4), 2);
        assert_eq!(trunk_mma_splits(8192, 8, 16), 2);
    }
}
