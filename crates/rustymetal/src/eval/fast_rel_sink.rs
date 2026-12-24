//! Tier T1 Inkling 2 / gpt-oss relative-position + zero-sink attention (`ExecMode::Fast`): the tile
//! prefill (`Tq >= 16`) and the split-K decode (`Tq <= 4`), both `D in {64, 128, 256}`.

use super::NodeEncoder;
use super::fast_attn::T1_FLASH_MIN_TQ;
use crate::alloc::Storage;
use crate::array::Array;
use crate::layout::{is_row_major, kv_head_stride};
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Largest `Tq` of the split-K decode kernel.
const REL_DECODE_MAX_TQ: usize = 4;

/// Minimum threadgroup count (`groups * grouped_splits`) required before selecting the
/// head-grouped (`G_BLK = 8/4/2`) split-K decode kernel over the row-granular (`G_BLK = 1`)
/// kernel. Matches the 3.2-wave occupancy floor on an 80-core Apple M3 Ultra (see
/// `fast_attn.rs` `encode_flash_decode`).
///
/// Measured on Apple M3 Ultra (`gpt-oss-20b-MXFP4`, `h=64, hkv=8, D=64`, `bench_decode --trace`):
/// - `ctx=64` (`vis=64`): `HeadGrouped` yields 8 TGs (34.9 us/node) vs `RowGranular` 64 TGs
///   (22.1 us/node).
/// - SWA-128 (`vis=128`, 12/24 layers): `HeadGrouped` yields 16 TGs (30.7–30.9 us/node) vs
///   `RowGranular` 128 TGs (19.3 us/node).
/// - `ctx=8192` full-attention (`vis=8192`, 512 TGs >= 256): `HeadGrouped` wins 122.1 vs
///   159.0 us/node (-23.2%).
const REL_DECODE_GROUPED_MIN_TGS: usize = 256;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RelSinkDecodeKind {
    RowGranular,
    HeadGrouped,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct RelSinkDecodePlan {
    kind: RelSinkDecodeKind,
    splits: usize,
    grid_y: usize,
}

fn choose_rel_sink_decode_plan(
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    d: usize,
    vis: usize,
) -> RelSinkDecodePlan {
    let rows = b * h * tq;
    let g_ratio = h / hkv;
    let g_blk = match d {
        64 => 8usize,
        128 => 4usize,
        _ => 2usize,
    };
    let g_tiles = g_ratio.div_ceil(g_blk);
    let groups = b * hkv * tq * g_tiles;
    let grouped_splits = (vis / 64).clamp(1, 512usize.div_ceil(groups.max(1)).clamp(2, 64));
    if g_ratio > 1 && groups * grouped_splits >= REL_DECODE_GROUPED_MIN_TGS {
        RelSinkDecodePlan {
            kind: RelSinkDecodeKind::HeadGrouped,
            splits: grouped_splits,
            grid_y: groups,
        }
    } else {
        let row_splits = (vis / 64).clamp(1, 1024usize.div_ceil(rows.max(1)).clamp(2, 32));
        RelSinkDecodePlan {
            kind: RelSinkDecodeKind::RowGranular,
            splits: row_splits,
            grid_y: rows,
        }
    }
}

struct T1RelSinkParams {
    b: u32,
    h: u32,
    hkv: u32,
    tq: u32,
    tk: u32,
    d: u32,
    offset: u32,
    window: u32,
    extent: u32,
    ring: u32,
    scale: f32,
    kv_hs: u64,
    k_off: u64,
    v_off: u64,
    rt_off: u64,
}

impl T1RelSinkParams {
    fn to_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..4].copy_from_slice(&self.b.to_ne_bytes());
        out[4..8].copy_from_slice(&self.h.to_ne_bytes());
        out[8..12].copy_from_slice(&self.hkv.to_ne_bytes());
        out[12..16].copy_from_slice(&self.tq.to_ne_bytes());
        out[16..20].copy_from_slice(&self.tk.to_ne_bytes());
        out[20..24].copy_from_slice(&self.d.to_ne_bytes());
        out[24..28].copy_from_slice(&self.offset.to_ne_bytes());
        out[28..32].copy_from_slice(&self.window.to_ne_bytes());
        out[32..36].copy_from_slice(&self.extent.to_ne_bytes());
        out[36..40].copy_from_slice(&self.ring.to_ne_bytes());
        out[40..44].copy_from_slice(&self.scale.to_ne_bytes());
        // 44..48: _pad1
        out[48..56].copy_from_slice(&self.kv_hs.to_ne_bytes());
        out[56..64].copy_from_slice(&self.k_off.to_ne_bytes());
        out[64..72].copy_from_slice(&self.v_off.to_ne_bytes());
        out[72..80].copy_from_slice(&self.rt_off.to_ne_bytes());
        out
    }
}

/// Encode `Prim::FastRelSinkAttention` on GPU via `t1_attn_rel_sink_prefill_d{64,128,256}_{dt}`
/// when `Tq >= 16` (`simdgroup_f16_f32`), or the dual-path split-K decode
/// (`t1_attn_rel_sink_decode_d{D}_{dt}` head-grouped when `g_ratio > 1` and
/// `groups * grouped_splits >= REL_DECODE_GROUPED_MIN_TGS`, else row-granular
/// `t1_attn_rel_sink_decode_row_d{D}_{dt}`) + `_reduce` when `Tq <= 4` (`D in {64, 128, 256}`,
/// K/V head-strided and `EPT = D / 32` element aligned for `vec<KVT, EPT>` loads: 2/4/8 elements
/// for D=64/128/256; only uses `simd_sum`, no `simdgroup_f16_f32` required), else the T2
/// `inkling2::encode_rel_sink_gpu`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rel_sink_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (tk, offset, window, extent): (u32, u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q, k, v, rt) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
    let &[b, h, tq, d] = q.shape() else {
        return Err(Error::Internal("FastRelSinkAttention Q is not 4-D".into()));
    };
    let &[_, hkv, _, _] = k.shape() else {
        return Err(Error::Internal("FastRelSinkAttention K is not 4-D".into()));
    };

    // Decode loads `vec<KVT, EPT>` where `EPT = D / 32` (2 for D=64, 4 for D=128, 8 for D=256),
    // requiring `EPT`-element alignment on `k_off`, `v_off`, and `kv_hs`. Prefill uses scalar
    // global loads + `simdgroup_half8x8`, so it needs `simdgroup_f16_f32` but no vector alignment.
    let ept = d / 32;
    let kv_hs = match (kv_head_stride(k.shape(), k.strides()), kv_head_stride(v.shape(), v.strides())) {
        (Some(ks), Some(vs))
            if ks == vs
                && is_row_major(q.shape(), q.strides())
                && is_row_major(rt.shape(), rt.strides())
                && matches!(d, 64 | 128 | 256)
                && hkv > 0
                && h.is_multiple_of(hkv)
                && ((tq >= T1_FLASH_MIN_TQ && ctx.caps.simdgroup_f16_f32)
                    || (tq <= REL_DECODE_MAX_TQ
                        && k.offset().is_multiple_of(ept)
                        && v.offset().is_multiple_of(ept)
                        && ks.is_multiple_of(ept))) =>
        {
            ks as u64
        }
        _ => {
            return crate::inkling2::encode_rel_sink_gpu(
                (ctx, enc),
                (tk, offset, window, extent),
                node,
                inputs,
                ins,
                out,
                scratch,
            );
        }
    };

    let params = T1RelSinkParams {
        b: b as u32,
        h: h as u32,
        hkv: hkv as u32,
        tq: tq as u32,
        tk,
        d: d as u32,
        offset,
        window,
        extent,
        ring: crate::inkling2::rel_sink_ring(tk, k),
        scale: reference::ops::rsqrt(d as f32),
        kv_hs,
        k_off: k.offset() as u64,
        v_off: v.offset() as u64,
        rt_off: rt.offset() as u64,
    };
    let dtag = crate::kvcache::kernel_dt(q.dtype(), k.dtype());
    if tq <= REL_DECODE_MAX_TQ {
        return encode_decode(ctx, enc, (&params, &dtag), (b * h * tq, tk as usize), node, ins, inputs, out, scratch);
    }
    let pso = ctx.pipeline(&format!("t1_attn_rel_sink_prefill_d{d}_{dtag}"))?;
    enc.set_pipeline(&pso);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, ins[3].buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &params.to_bytes());
    let grid = MTLSize::new(tq.div_ceil(32), b * h, 1);
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}

/// The two split-K decode dispatches: partial (max, sum, weighted V) per (row, split), then the merge with the zero sink.
#[allow(clippy::too_many_arguments)]
fn encode_decode(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (params, dtag): (&T1RelSinkParams, &str),
    (rows, tk): (usize, usize),
    node: &Array,
    ins: &[Arc<Storage>],
    inputs: &[Array],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let d = params.d as usize;
    let b = params.b as usize;
    let h = params.h as usize;
    let hkv = params.hkv as usize;
    let tq = params.tq as usize;
    let tk_eff = tk.min((params.offset as usize).saturating_add(tq));
    let vis = if params.window > 0 { tk_eff.min(params.window as usize) } else { tk_eff };
    let plan = choose_rel_sink_decode_plan(b, h, hkv, tq, d, vis);
    let splits = plan.splits;
    let partials = Arc::new(Storage::alloc(rows * splits * (d + 2) * 4)?);
    let bytes = params.to_bytes();
    let splits32 = splits as u32;
    let q = &inputs[0];
    let dec_name = match plan.kind {
        RelSinkDecodeKind::RowGranular => format!("t1_attn_rel_sink_decode_row_d{d}_{dtag}"),
        RelSinkDecodeKind::HeadGrouped => format!("t1_attn_rel_sink_decode_d{d}_{dtag}"),
    };
    enc.set_pipeline(&*ctx.pipeline(&dec_name)?);
    enc.set_buffer(0, ins[0].buffer(), q.offset() * q.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), 0);
    enc.set_buffer(2, ins[2].buffer(), 0);
    enc.set_buffer(3, ins[3].buffer(), 0);
    enc.set_buffer(4, partials.buffer(), 0);
    enc.set_bytes(5, &bytes);
    enc.set_bytes(6, &splits32.to_ne_bytes());
    enc.dispatch_threadgroups(MTLSize::new(splits, plan.grid_y, 1), MTLSize::x(128));
    enc.set_pipeline(&*ctx.pipeline(&format!("t1_attn_rel_sink_decode_reduce_{}", node.dtype().name()))?);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &bytes);
    enc.set_bytes(3, &splits32.to_ne_bytes());
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));
    scratch.push(partials);
    Ok(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_rel_sink_decode_plan_gpt_oss_boundaries() {
        // gpt-oss-20b: b=1, h=64, hkv=8, tq=1, d=64 (g_ratio=8, g_blk=8, groups=8, rows=64).
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 1),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 1, grid_y: 64 }
        );
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 64),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 1, grid_y: 64 }
        );
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 128),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 2, grid_y: 64 }
        );
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 1024),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 16, grid_y: 64 }
        );
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 1984),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 16, grid_y: 64 }
        );
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 2048),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::HeadGrouped, splits: 32, grid_y: 8 }
        );
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 4096),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::HeadGrouped, splits: 64, grid_y: 8 }
        );
        assert_eq!(
            choose_rel_sink_decode_plan(1, 64, 8, 1, 64, 8192),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::HeadGrouped, splits: 64, grid_y: 8 }
        );
    }

    #[test]
    fn choose_rel_sink_decode_plan_mha_always_row_granular() {
        // g_ratio == 1 must stay RowGranular even at long context (vis=8192).
        for d in [64usize, 128, 256] {
            assert_eq!(
                choose_rel_sink_decode_plan(1, 8, 8, 1, d, 8192),
                RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 32, grid_y: 8 }
            );
            assert_eq!(
                choose_rel_sink_decode_plan(1, 64, 64, 1, d, 8192),
                RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 16, grid_y: 64 }
            );
        }
    }

    #[test]
    fn choose_rel_sink_decode_plan_d128_and_d256_crossovers() {
        // D=128 (g_blk=4): h=24, hkv=4 -> g_ratio=6, g_tiles=2, groups=8.
        // vis=1984 -> grouped_splits=31 -> 248 TGs < 256 -> RowGranular (splits=31, grid_y=24).
        assert_eq!(
            choose_rel_sink_decode_plan(1, 24, 4, 1, 128, 1984),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 31, grid_y: 24 }
        );
        // vis=2048 -> grouped_splits=32 -> 256 TGs >= 256 -> HeadGrouped (splits=32, grid_y=8).
        assert_eq!(
            choose_rel_sink_decode_plan(1, 24, 4, 1, 128, 2048),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::HeadGrouped, splits: 32, grid_y: 8 }
        );

        // D=256 (g_blk=2): h=12, hkv=4 -> g_ratio=3, g_tiles=2, groups=8.
        // vis=1984 -> grouped_splits=31 -> 248 TGs < 256 -> RowGranular (splits=31, grid_y=12).
        assert_eq!(
            choose_rel_sink_decode_plan(1, 12, 4, 1, 256, 1984),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::RowGranular, splits: 31, grid_y: 12 }
        );
        // vis=2048 -> grouped_splits=32 -> 256 TGs >= 256 -> HeadGrouped (splits=32, grid_y=8).
        assert_eq!(
            choose_rel_sink_decode_plan(1, 12, 4, 1, 256, 2048),
            RelSinkDecodePlan { kind: RelSinkDecodeKind::HeadGrouped, splits: 32, grid_y: 8 }
        );
    }
}
