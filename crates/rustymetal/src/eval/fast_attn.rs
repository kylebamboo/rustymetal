//! Tier T1 `simdgroup_matrix` Flash Attention prefill (`D in {64, 72, 128, 256, 512}`) and
//! split-K decode P·V (`Tq <= 15`, or `Tq <= 16` when prefill grid `< 64` TGs) dispatch (`ExecMode::Fast`).

use super::NodeEncoder;
use super::params::{T1_FLASH_MIN_TQ as PARAMS_FLASH_MIN_TQ, T1FlashAttnParams};
use crate::alloc::Storage;
use crate::array::{Array, AttnMask};
use crate::layout::kv_head_stride;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Minimum query sequence length (`Tq`) for T1 `simdgroup_matrix` flash prefill.
pub(crate) const T1_FLASH_MIN_TQ: usize = PARAMS_FLASH_MIN_TQ;
/// Maximum query sequence length (`Tq`) for T1 split-K decode P·V.
pub(crate) use super::params::T1_DECODE_SPLITK_MAX_TQ;

struct T1FlashAttnAsymParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    tk: u32,
    dk: u32,
    dv: u32,
    offset: u32,
    causal: u32,
    window: u32,
    scale: f32,
    k_hs: u64,
    v_hs: u64,
    k_off: u64,
    v_off: u64,
}

impl T1FlashAttnAsymParams {
    fn to_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.dk.to_ne_bytes());
        out[24..28].copy_from_slice(&self.dv.to_ne_bytes());
        out[28..32].copy_from_slice(&self.offset.to_ne_bytes());
        out[32..36].copy_from_slice(&self.causal.to_ne_bytes());
        out[36..40].copy_from_slice(&self.window.to_ne_bytes());
        out[40..44].copy_from_slice(&self.scale.to_ne_bytes());
        out[48..56].copy_from_slice(&self.k_hs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.v_hs.to_ne_bytes());
        out[64..72].copy_from_slice(&self.k_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.v_off.to_ne_bytes());
        out
    }
}

pub(super) struct T1FlashDecodeParams {
    pub(super) b: u32,
    pub(super) h: u32,
    pub(super) hkv: u32,
    pub(super) tq: u32,
    pub(super) tk: u32,
    pub(super) d: u32,
    pub(super) offset: u32,
    pub(super) window: u32,
    pub(super) causal: u32,
    pub(super) splits: u32,
    pub(super) row_words: u32,
    pub(super) group: u32,
    pub(super) scale: f32,
    pub(super) direct_out: u32,
    pub(super) kv_hs: u64,
    pub(super) k_off: u64,
    pub(super) v_off: u64,
    pub(super) q_off: u64,
}

impl T1FlashDecodeParams {
    pub(super) fn to_bytes(&self) -> [u8; 88] {
        let mut out = [0u8; 88];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.d.to_ne_bytes());
        out[24..28].copy_from_slice(&self.offset.to_ne_bytes());
        out[28..32].copy_from_slice(&self.window.to_ne_bytes());
        out[32..36].copy_from_slice(&self.causal.to_ne_bytes());
        out[36..40].copy_from_slice(&self.splits.to_ne_bytes());
        out[40..44].copy_from_slice(&self.row_words.to_ne_bytes());
        out[44..48].copy_from_slice(&self.group.to_ne_bytes());
        out[48..52].copy_from_slice(&self.scale.to_ne_bytes());
        out[52..56].copy_from_slice(&self.direct_out.to_ne_bytes());
        out[56..64].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[64..72].copy_from_slice(&self.k_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.v_off.to_ne_bytes());
        out[80..88].copy_from_slice(&self.q_off.to_ne_bytes());
        out
    }
}

/// Split-K decode and asymmetric (`DK=192, DV=128`) T1 kernels implement only full/causal
/// masks, so `AttnMask::BidirectionalWindow` is never dispatched to them.
fn bidirectional_refused() -> Error {
    Error::Internal("FastFlashAttention decode/asymmetric kernel got AttnMask::BidirectionalWindow".into())
}

// Leave room for rounded-up tile and split-K increments in T1 shader counters.
pub(crate) const T1_LOGICAL_ENDPOINT_MAX: u64 = u32::MAX as u64 - 1024;

pub(crate) fn check_t1_logical_endpoint(endpoint: u64) -> Result<()> {
    if endpoint > T1_LOGICAL_ENDPOINT_MAX {
        return Err(Error::Unsupported(format!(
            "attention logical endpoint {endpoint} exceeds T1 limit {T1_LOGICAL_ENDPOINT_MAX}"
        )));
    }
    Ok(())
}

/// Deterministic Split-K split count for `t1_attn_flash_decode*` given a target TG count
/// (`[128..=512]`, default `256`): retains at least `min_keys` keys/split (`16` when
/// `d == 512 && rows <= 16`, `64` otherwise) and split cap `1..=32`.
#[inline]
pub(crate) fn flash_decode_splits_with(vis_est: usize, rows: usize, d: usize, target_tgs: usize) -> usize {
    let min_keys = if d == 512 && rows <= 16 { 16 } else { 64 };
    (vis_est / min_keys).clamp(1, target_tgs.div_ceil(rows.max(1)).clamp(2, 32))
}

/// Deterministic Split-K split count for `t1_attn_flash_decode*` using active Tier T1 thresholds.
#[inline]
pub(crate) fn flash_decode_splits(vis_est: usize, rows: usize, d: usize) -> usize {
    flash_decode_splits_with(
        vis_est,
        rows,
        d,
        super::t1_thresholds::active_t1_thresholds().flash_decode_splitk_target_tgs,
    )
}

/// 1- or 2-dispatch register-resident Split-K FlashDecoding for both dense KV (`BF16`/`F16`/`F32`)
/// and packed `KvQuant::Q8` (`U32`) across all `D in {64, 128, 256, 512}`, with zero `P_scores`
/// global scratch buffer. When `!gated && splits == 1`, writes `O` directly in 1 dispatch (0 partials).
#[allow(clippy::too_many_arguments)]
fn encode_flash_decode(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    (mask, ring): (AttnMask, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
    gated: bool,
) -> Result<usize> {
    record_fallback(false);
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let (qs, ks) = (q.shape(), k.shape());
    let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (hkv, tk) = (ks[1], ks[2]);
    let is_q8 = k.dtype() == crate::Dtype::U32;

    let Some(kv_hs) = kv_head_stride(k.shape(), k.strides()).filter(|&ks_| kv_head_stride(v.shape(), v.strides()) == Some(ks_)) else {
        if is_q8 {
            return Err(Error::Internal("FastFlashAttention Q8 K/V not head-strided".into()));
        }
        if gated {
            return Err(Error::Internal("gated decode attention needs head-strided K/V (refused at op construction)".into()));
        }
        record_fallback(true);
        if ring > 0 {
            return crate::kvcache::encode_gpu((ctx, enc), flash_ring_prim(scale_bits, mask, ring)?, node, inputs, ins, out, scratch);
        }
        return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
    };
    let (causal, offset, window) = match mask {
        AttnMask::None => (0u32, 0u32, 0u32),
        AttnMask::Causal { offset, window } => (1u32, offset, window),
        AttnMask::BidirectionalWindow { .. } => return Err(bidirectional_refused()),
    };
    let tk = if ring == 0 { tk } else { offset as usize + tq };
    if let Some(n) = super::fast_attn_mq::try_encode_flash_decode_mq(
        ctx, enc, scale_bits, (causal, offset, window, ring), node, inputs, ins, out, scratch, kv_hs, gated,
    )? {
        return Ok(n);
    }
    let rows = b * h * tq;
    let vis_est = if window > 0 { tk.min(window as usize) } else { tk };
    let splits = flash_decode_splits(vis_est, rows, d);
    let direct_out = !gated && splits == 1;

    let (row_words, group, dec_kname) = if is_q8 {
        let grp = crate::kvcache::KvQuant::Q8.affine_params().map_or(64, |(_, g)| g);
        (
            ks[3] as u32,
            grp,
            format!("t1_attn_flash_decode_q8_d{d}_{}", node.dtype().name()),
        )
    } else {
        let dt = crate::kvcache::kernel_dt(node.dtype(), k.dtype());
        (d as u32, ring, format!("t1_attn_flash_decode_d{d}_{dt}"))
    };

    let fp = T1FlashDecodeParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        tk: tk as u32,
        d: d as u32,
        offset,
        window,
        causal,
        splits: splits as u32,
        row_words,
        group,
        scale: f32::from_bits(scale_bits),
        direct_out: u32::from(direct_out),
        kv_hs: kv_hs as u64,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        q_off: q.offset() as u64,
    };
    let fp_bytes = fp.to_bytes();

    let dec_pso = ctx.pipeline(&dec_kname)?;
    if direct_out {
        enc.set_pipeline(&dec_pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, ins[2].buffer(), 0);
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &fp_bytes);
        enc.set_buffer(5, out.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(1, rows, 1), MTLSize::x(128));
        return Ok(1);
    }

    let part_stride = d + 2;
    let partials = Arc::new(Storage::alloc(rows * splits * part_stride * 4)?);
    let red_pso = ctx.pipeline(&format!("t1_attn_flash_decode_reduce{}_{}", if gated { "_gated" } else { "" }, node.dtype().name()))?;

    enc.set_pipeline(&dec_pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, partials.buffer(), 0);
    enc.set_bytes(4, &fp_bytes);
    enc.set_buffer(5, out.buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(splits, rows, 1), MTLSize::x(128));

    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &fp_bytes);
    if gated {
        enc.set_buffer(3, ins[3].buffer(), inputs[3].offset() * inputs[3].dtype().size());
    }
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));

    scratch.push(partials);
    Ok(2)
}

thread_local! {
    static LAST_FAST_ATTN_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn record_fallback(fell_back: bool) { LAST_FAST_ATTN_FALLBACK.with(|c| c.set(fell_back)); }
/// Whether the most recent `fast_attn::encode_gpu` call on this thread fell back to Tier-2.
pub(super) fn take_last_fallback() -> bool { LAST_FAST_ATTN_FALLBACK.with(|c| c.replace(false)) }

pub(super) fn flash_ring_prim(scale_bits: u32, mask: AttnMask, ring: u32) -> Result<crate::array::Prim> {
    let AttnMask::Causal { offset, window } = mask else {
        return Err(Error::Internal("FastFlashAttention ring requires a causal window".into()));
    };
    let layout = crate::kvcache::KvLayout { sinks: 0, window, ring };
    Ok(crate::array::Prim::KvAttention { scale_bits, offset, layout, quant: None, flash: true })
}

/// Encode `Prim::FastFlashAttention` on GPU:
/// - Prefill (`Tq >= 16`, `D in {64, 72, 128, 256, 512}`): `t1_attn_flash_prefill_d{D}_{dt}`
/// - Decode (`Tq <= 15`, or `Tq <= 16` with prefill grid `< 64` TGs, `D in {64, 128, 256, 512}`,
///   dense `Tk >= 1` or packed `KvQuant::Q8`):
///   2-dispatch register-resident `t1_attn_flash_decode` + `t1_attn_flash_decode_reduce`
/// - Otherwise falls back cleanly to T2 `flash::encode_gpu` (`D <= 512`, every D this node takes: the
///   CPU stream's `flash::run_cpu` bits) or `attention::encode_decode`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    (mask, ring): (AttnMask, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    record_fallback(false);
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
    let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (hkv, tk, dv) = (ks[1], ks[2], vs[3]);
    let is_q8 = k.dtype() == crate::Dtype::U32;

    if !is_q8 && dv != d {
        if !ctx.caps.simdgroup_f16_f32 || d != 192 || dv != 128 {
            return Err(Error::Unsupported(format!(
                "asymmetric FastFlashAttention requires simdgroup_f16_f32 and DK=192, DV=128, got DK={d}, DV={dv}"
            )));
        }
        let k_hs = kv_head_stride(ks, k.strides()).unwrap_or(tk * d) as u64;
        let v_hs = kv_head_stride(vs, v.strides()).unwrap_or(tk * dv) as u64;
        if ((q.offset() | k.offset() | v.offset() | k_hs as usize | v_hs as usize) & 3) != 0 {
            return Err(Error::Unsupported(
                "asymmetric FastFlashAttention requires 4-element aligned Q/K/V offsets and head strides".into(),
            ));
        }
        let (causal, offset, window) = match mask {
            AttnMask::None => (0u32, 0u32, 0u32),
            AttnMask::Causal { offset, window } => (1u32, offset, window),
            AttnMask::BidirectionalWindow { .. } => return Err(bidirectional_refused()),
        };
        let params = T1FlashAttnAsymParams {
            b: b as u32,
            h: h as u32,
            hkv: hkv as u32,
            tq: tq as u32,
            tk: tk as u32,
            dk: d as u32,
            dv: dv as u32,
            offset,
            causal,
            window,
            scale: f32::from_bits(scale_bits),
            k_hs,
            v_hs,
            k_off: k.offset() as u64,
            v_off: v.offset() as u64,
        };
        let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());
        let kname = format!("t1_attn_flash_prefill_dk192_dv128_{dtag}");
        let pso = ctx.pipeline(&kname)?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, ins[2].buffer(), 0);
        enc.set_buffer(3, out.buffer(), 0);
        enc.set_bytes(4, &params.to_bytes());
        enc.dispatch_threadgroups(MTLSize::new(tq.div_ceil(32), b * h, 1), MTLSize::x(128));
        return Ok(1);
    }

    let is_bi_window = matches!(mask, AttnMask::BidirectionalWindow { .. });
    let br = if d >= 256 { 16 } else { 32 };
    let prefill_tgs = tq.div_ceil(br).saturating_mul(b).saturating_mul(h);
    let small_tq_decode = (1..=T1_FLASH_MIN_TQ).contains(&tq)
        && (is_q8 || tk > 0)
        && prefill_tgs < 64;
    if !is_bi_window
        && (super::params::use_t1_flash_decode(tq, tk, is_q8) || small_tq_decode)
        && matches!(d, 64 | 128 | 256 | 512)
    {
        return encode_flash_decode(ctx, enc, scale_bits, (mask, ring), node, inputs, ins, out, scratch, false);
    }

    // Exact bidirectional attention returns positive zero for an empty key sequence.
    if (is_bi_window && tk == 0)
        || !ctx.caps.simdgroup_f16_f32
        || !super::params::use_t1_flash_prefill(tq)
        || !matches!(d, 64 | 72 | 128 | 256 | 512)
    {
        record_fallback(true);
        if ring > 0 {
            return crate::kvcache::encode_gpu((ctx, enc), flash_ring_prim(scale_bits, mask, ring)?, node, inputs, ins, out, scratch);
        }
        if !is_bi_window && d <= crate::flash::MAX_D {
            let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
            return crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch);
        }
        return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
    }

    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs)) if ks == vs => {
            ks as u64
        }
        _ => {
            record_fallback(true);
            if ring > 0 {
                return crate::kvcache::encode_gpu((ctx, enc), flash_ring_prim(scale_bits, mask, ring)?, node, inputs, ins, out, scratch);
            }
            if !is_bi_window && d <= crate::flash::MAX_D {
                let p = super::attn_params(q, k, node.dtype(), scale_bits, mask)?;
                return crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch);
            }
            return super::attention::encode_decode((ctx, enc), node, inputs, ins, out, scratch, scale_bits, mask);
        }
    };
    let (mask_mode, offset, window) = match mask {
        AttnMask::None => (0u32, 0u32, 0u32),
        AttnMask::Causal { offset, window } => (1u32, offset, window),
        AttnMask::BidirectionalWindow { half_window } => (2u32, 0u32, half_window),
    };
    let params = T1FlashAttnParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        tk: if ring == 0 { tk as u32 } else { offset + tq as u32 },
        d: d as u32,
        offset,
        window,
        mask_mode,
        vec4: u32::from(((q.offset() | k.offset() | v.offset() | kv_hs as usize) & 3) == 0),
        scale: f32::from_bits(scale_bits),
        ring,
        kv_hs,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
    };
    let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());
    let kname = format!("t1_attn_flash_prefill_d{d}_{dtag}");
    let pso = ctx.pipeline(&kname)?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &params.to_bytes());
    let br = if d >= 256 { 16 } else { 32 };
    let tg_threads = if d == 512 { 256 } else { 128 };
    let grid = MTLSize::new(tq.div_ceil(br), b * h, 1);
    enc.dispatch_threadgroups(grid, MTLSize::x(tg_threads));
    Ok(1)
}

struct T1QsaAttnParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    d: u32,
    max_keys: u32,
    cap: u32,
    n_splits: u32,
    scale: f32,
    kv_hs: u64,
    k_off: u64,
    v_off: u64,
    idx_off: u64,
    cnt_off: u64,
}

impl T1QsaAttnParams {
    fn to_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.d.to_ne_bytes());
        out[20..24].copy_from_slice(&self.max_keys.to_ne_bytes());
        out[24..28].copy_from_slice(&self.cap.to_ne_bytes());
        out[28..32].copy_from_slice(&self.n_splits.to_ne_bytes());
        out[32..36].copy_from_slice(&self.scale.to_ne_bytes());
        // 36..40: _pad2
        out[40..48].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[48..56].copy_from_slice(&self.k_off.to_ne_bytes());
        out[56..64].copy_from_slice(&self.v_off.to_ne_bytes());
        out[64..72].copy_from_slice(&self.idx_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.cnt_off.to_ne_bytes());
        out
    }
}

/// Encode `Prim::FastQsaAttention` on GPU via `t1_attn_qsa[_splitk]_d{64,128,256}_{dt}`,
/// falling back to T2 `qwen4::encode_qsa_gpu` when `D` is unsupported or `K`/`V` layouts differ.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q, k, v, key_idx, counts) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("FastQsaAttention Q is not 4-D".into()));
    };
    let &[_, hkv, cap, _] = k.shape() else {
        return Err(Error::Internal("FastQsaAttention K is not 4-D".into()));
    };
    let max_keys = key_idx.shape()[2];

    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs))
            if ks == vs
                && ctx.caps.simdgroup_f16_f32
                && matches!(d, 64 | 128 | 256)
                && ((q.offset() | k.offset() | v.offset() | ks) & 3) == 0 =>
        {
            ks as u64
        }
        _ => return crate::qwen4::encode_qsa_gpu((ctx, enc), scale_bits, node, inputs, ins, out, scratch),
    };

    let g = h / hkv;
    let base_tgs = tq.saturating_mul(b).saturating_mul(hkv).saturating_mul(g.div_ceil(8));
    // The NemoChonk DSA kernel review (§3) calls for one BC=16 tile minimum
    // at low occupancy. 16Q/1KV decode with 2048 keys uses 128 TGs.
    let (min_keys, max_splits) = if base_tgs <= 4 { (16, 64) } else { (64, 32) };
    let max_useful_splits = (max_keys / min_keys).clamp(1, max_splits);
    let n_splits = if base_tgs < 256 && max_useful_splits > 1 {
        256usize.div_ceil(base_tgs.max(1)).min(max_useful_splits).clamp(2, max_splits)
    } else {
        1
    };

    let params = T1QsaAttnParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        d: d as u32,
        max_keys: max_keys as u32,
        cap: cap as u32,
        n_splits: n_splits as u32,
        scale: f32::from_bits(scale_bits),
        kv_hs,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        idx_off: key_idx.offset() as u64,
        cnt_off: counts.offset() as u64,
    };
    let p_bytes = params.to_bytes();
    let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());

    if n_splits == 1 {
        let pso = ctx.pipeline(&format!("t1_attn_qsa_d{d}_{dtag}"))?;
        enc.set_pipeline(&pso);
        enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, ins[2].buffer(), 0);
        enc.set_buffer(3, ins[3].buffer(), 0);
        enc.set_buffer(4, ins[4].buffer(), 0);
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &p_bytes);
        enc.dispatch_threadgroups(MTLSize::new(tq, b * hkv, g.div_ceil(8)), MTLSize::x(128));
        return Ok(1);
    }

    let rows = b * h * tq;
    let o_part = Arc::new(Storage::alloc(rows * n_splits * d * 4)?);
    let ml_part = Arc::new(Storage::alloc(rows * n_splits * 8)?);

    let sk_pso = ctx.pipeline(&format!("t1_attn_qsa_splitk_d{d}_{dtag}"))?;
    enc.set_pipeline(&sk_pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, ins[3].buffer(), 0);
    enc.set_buffer(4, ins[4].buffer(), 0);
    enc.set_buffer(5, o_part.buffer(), 0);
    enc.set_buffer(6, ml_part.buffer(), 0);
    enc.set_bytes(7, &p_bytes);
    enc.dispatch_threadgroups(MTLSize::new(tq * n_splits, b * hkv, g.div_ceil(8)), MTLSize::x(128));

    let red_pso = ctx.pipeline(&format!("t1_attn_qsa_reduce_{}", q.dtype().name()))?;
    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, o_part.buffer(), 0);
    enc.set_buffer(1, ml_part.buffer(), 0);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &p_bytes);
    enc.dispatch_threadgroups(MTLSize::new(tq, b * h, 1), MTLSize::x(d));

    scratch.push(o_part);
    scratch.push(ml_part);
    Ok(2)
}

#[repr(C)]
struct T1ShortConvParams {
    b: u32,
    t: u32,
    c: u32,
    k: u32,
    h_kv: u32,
    has_dyn: u32,
    scale: f32,
    _pad: u32,
}

impl T1ShortConvParams {
    fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let words = [self.b, self.t, self.c, self.k, self.h_kv, self.has_dyn, self.scale.to_bits(), self._pad];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

/// Encode `Prim::FastShortConv` on GPU via `t1_attn_shortconv_{f32,f16,bf16}`.
pub(crate) fn encode_shortconv_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (k, h_kv, scale_bits): (u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let &[b, t, c] = node.shape() else {
        return Err(Error::Internal("FastShortConv output is not 3-D".into()));
    };
    let has_dyn = u32::from(inputs.len() >= 4);
    let params = T1ShortConvParams {
        b: b as u32,
        t: t as u32,
        c: c as u32,
        k,
        h_kv,
        has_dyn,
        scale: f32::from_bits(scale_bits),
        _pad: 0,
    };
    let pso = ctx.pipeline(&format!("t1_attn_shortconv_{}", node.dtype().name()))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), inputs[0].offset() * inputs[0].dtype().size());
    enc.set_buffer(1, ins[1].buffer(), inputs[1].offset() * inputs[1].dtype().size());
    enc.set_buffer(2, ins[2].buffer(), inputs[2].offset() * inputs[2].dtype().size());
    let dyn_idx = if has_dyn != 0 { 3 } else { 0 };
    enc.set_buffer(3, ins[dyn_idx].buffer(), inputs[dyn_idx].offset() * inputs[dyn_idx].dtype().size());
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &params.to_bytes());
    let total = b * t * c;
    if total == 0 {
        return Ok(0);
    }
    enc.dispatch_threadgroups(MTLSize::x(total.div_ceil(256)), MTLSize::x(256));
    Ok(1)
}

/// Encode `Prim::FastFlashDecodeGated`: the split-K decode of `encode_flash_decode` with the gate folded into the reduce.
/// Anything the decode kernels cannot take is an error, never an ungated result (the op is built only for shapes they take).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_flash_decode_gated(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    (mask, ring): (AttnMask, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    if inputs.len() != 4 || inputs[0].shape()[2] != 1 || !matches!(inputs[0].shape()[3], 64 | 128 | 256 | 512) || inputs[1].dtype() == crate::Dtype::U32 {
        return Err(Error::Unsupported("gated decode attention needs one query row, D in {64, 128, 256, 512} and dense K/V".into()));
    }
    encode_flash_decode(ctx, enc, scale_bits, (mask, ring), node, inputs, ins, out, scratch, true)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crate::array::{AttnMask, Prim};
    use crate::{Array, Device, Dtype, Error};

    #[test]
    fn fast_flash_decode_gated_and_asym_refusal_strings_and_determinism() {
        let scale_bits = 0.125f32.to_bits();
        let mask = AttnMask::Causal { offset: 15, window: 0 };
        let q1 = Array::from_slice(&[0.25f32; 2 * 64], &[1, 2, 1, 64], Device::Gpu).unwrap();
        let k1 = Array::from_slice(&[0.125f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
        let v1 = Array::from_slice(&[0.5f32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
        let g1 = Array::from_slice(&[0.3f32; 2 * 64], &[1, 1, 128], Device::Gpu).unwrap();

        let want_gated_err = "gated decode attention needs one query row, D in {64, 128, 256, 512} and dense K/V";
        let q_tq2 = Array::from_slice(&[0.25f32; 4 * 64], &[1, 2, 2, 64], Device::Gpu).unwrap();
        let g_tq2 = Array::from_slice(&[0.3f32; 4 * 64], &[1, 2, 128], Device::Gpu).unwrap();
        let bad_tq = Array::op(Prim::FastFlashDecodeGated { scale_bits, mask, ring: 0 }, Dtype::F32, vec![1, 2, 128], Device::Gpu, vec![q_tq2, k1.clone(), v1.clone(), g_tq2]).unwrap();
        assert!(matches!(bad_tq.to_vec(), Err(Error::Unsupported(m)) if m == want_gated_err));

        let q_d32 = Array::from_slice(&[0.25f32; 2 * 32], &[1, 2, 1, 32], Device::Gpu).unwrap();
        let k_d32 = Array::from_slice(&[0.125f32; 16 * 32], &[1, 1, 16, 32], Device::Gpu).unwrap();
        let g_d32 = Array::from_slice(&[0.3f32; 2 * 32], &[1, 1, 64], Device::Gpu).unwrap();
        let bad_d = Array::op(Prim::FastFlashDecodeGated { scale_bits, mask, ring: 0 }, Dtype::F32, vec![1, 1, 64], Device::Gpu, vec![q_d32, k_d32.clone(), k_d32, g_d32]).unwrap();
        assert!(matches!(bad_d.to_vec(), Err(Error::Unsupported(m)) if m == want_gated_err));

        let k_u32 = Array::from_indices(&[0u32; 16 * 64], &[1, 1, 16, 64], Device::Gpu).unwrap();
        let bad_u32 = Array::op(Prim::FastFlashDecodeGated { scale_bits, mask, ring: 0 }, Dtype::F32, vec![1, 1, 128], Device::Gpu, vec![q1.clone(), k_u32.clone(), k_u32, g1.clone()]).unwrap();
        assert!(matches!(bad_u32.to_vec(), Err(Error::Unsupported(m)) if m == want_gated_err));

        let k_unstrided = Array::from_slice(&[0.125f32; 16 * 64], &[1, 1, 64, 16], Device::Gpu).unwrap().try_transpose(&[0, 1, 3, 2]).unwrap();
        let bad_hs = Array::op(Prim::FastFlashDecodeGated { scale_bits, mask, ring: 0 }, Dtype::F32, vec![1, 1, 128], Device::Gpu, vec![q1.clone(), k_unstrided, v1.clone(), g1.clone()]).unwrap();
        assert!(matches!(bad_hs.to_vec(), Err(Error::Internal(m)) if m == "gated decode attention needs head-strided K/V (refused at op construction)"));

        let q_asym_bad = Array::from_slice(&[0.1f32; 128], &[1, 1, 1, 128], Device::Gpu).unwrap();
        let v_asym_bad = Array::from_slice(&[0.1f32; 64], &[1, 1, 1, 64], Device::Gpu).unwrap();
        let bad_asym = Array::op(Prim::FastFlashAttention { scale_bits, mask: AttnMask::None, ring: 0 }, Dtype::F32, vec![1, 1, 1, 64], Device::Gpu, vec![q_asym_bad.clone(), q_asym_bad, v_asym_bad]).unwrap();
        assert!(matches!(bad_asym.to_vec(), Err(Error::Unsupported(m)) if m == "asymmetric FastFlashAttention requires simdgroup_f16_f32 and DK=192, DV=128, got DK=128, DV=64"));

        let q_mis = Array::from_slice(&[0.1f32; 193], &[193], Device::Gpu).unwrap().try_slice(0, 1, 193).unwrap().try_reshape(&[1, 1, 1, 192]).unwrap();
        let k_192 = Array::from_slice(&[0.1f32; 192], &[1, 1, 1, 192], Device::Gpu).unwrap();
        let v_128 = Array::from_slice(&[0.1f32; 128], &[1, 1, 1, 128], Device::Gpu).unwrap();
        let bad_align = Array::op(Prim::FastFlashAttention { scale_bits, mask: AttnMask::None, ring: 0 }, Dtype::F32, vec![1, 1, 1, 128], Device::Gpu, vec![q_mis, k_192, v_128]).unwrap();
        assert!(matches!(bad_align.to_vec(), Err(Error::Unsupported(m)) if m == "asymmetric FastFlashAttention requires 4-element aligned Q/K/V offsets and head strides"));

        let dec1 = Array::try_fast_flash_attention(&q1, &k1, &v1, 0.125, mask).unwrap();
        let dec2 = Array::try_fast_flash_attention(&q1, &k1, &v1, 0.125, mask).unwrap();
        assert_eq!(dec1.to_bits().unwrap(), dec2.to_bits().unwrap());

        let fg1 = Array::try_fast_flash_decode_gated(&q1, &k1, &v1, &g1, 0.125, mask).unwrap();
        let fg2 = Array::try_fast_flash_decode_gated(&q1, &k1, &v1, &g1, 0.125, mask).unwrap();
        assert_eq!(fg1.to_bits().unwrap(), fg2.to_bits().unwrap());
    }

    #[test]
    fn flash_decode_splits_writes_directly_at_target_occupancy() {
        assert_eq!(super::flash_decode_splits_with(4096, 255, 128, 256), 2);
        assert_eq!(super::flash_decode_splits_with(4096, 256, 128, 256), 2);
        assert_eq!(super::flash_decode_splits_with(4096, 257, 128, 256), 2);
        assert_eq!(super::flash_decode_splits_with(127, 257, 128, 256), 1);
    }

    #[test]
    fn flash_decode_splits_uses_16_floor_only_for_d512_and_rows_le_16() {
        let _lock = crate::eval::t1_thresholds::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::eval::t1_thresholds::reset_active_t1_thresholds();
        assert_eq!(super::flash_decode_splits(15, 8, 512), 1);
        assert_eq!(super::flash_decode_splits(16, 8, 512), 1);
        assert_eq!(super::flash_decode_splits(31, 8, 512), 1);
        assert_eq!(super::flash_decode_splits(32, 8, 512), 2);
        assert_eq!(super::flash_decode_splits(64, 8, 512), 4);
        assert_eq!(super::flash_decode_splits(512, 8, 512), 32);
        assert_eq!(super::flash_decode_splits(64, 16, 512), 4);
        assert_eq!(super::flash_decode_splits(64, 17, 512), 1);
        assert_eq!(super::flash_decode_splits(128, 17, 512), 2);
        assert_eq!(super::flash_decode_splits(64, 8, 256), 1);
        assert_eq!(super::flash_decode_splits(128, 8, 256), 2);
    }
}
