//! Unit tests of `moe`: the kernel-selection rules.

use super::*;
use crate::Device;
use reference::gguf::GgufFormat;

fn prim(a: &Array) -> Option<Prim> {
    a.pending().map(|(p, _)| p)
}

/// The kernel-selection rules: routing is always the two fused nodes; gate + up of GGUF
/// experts is one fused node exactly for decode rows (T * slots <= GATHER_QMV_MAX_ROWS)
/// with one format, else swiglu over two gathered matmuls (bits: tests/moe_ops.rs,
/// tests/gguf_moe/ops.rs).
#[test]
fn selection_rules() -> Result<()> {
    let (idx, w) = route(&Array::from_slice(&[0.0; 32], &[4, 8], Device::Cpu)?, 2, true, Dtype::F32)?;
    assert_eq!((prim(&idx), prim(&w)), (Some(Prim::RouteTopK { k: 2 }), Some(Prim::RouteWeights { norm: true })));
    let (e, n, k) = (2, 4, 32);
    let q8 = |f: GgufFormat| GgufWeight::from_blocks(&vec![0u8; e * n * f.block_bytes()], f, &[e, n, k], Device::Cpu);
    let (a, b) = (q8(GgufFormat::Q8_0)?, q8(GgufFormat::Q4_0)?);
    for (t, s, same, fused) in [(1, 8, true, true), (4, 8, true, true), (33, 1, true, false), (5, 8, true, false), (1, 8, false, false)] {
        let x = Array::from_slice(&vec![0.0; t * s * k], &[t, s, k], Device::Cpu)?;
        let ix = Array::from_indices(&vec![0; t * s], &[t, s], Device::Cpu)?;
        let y = x.try_gather_gguf_swiglu(&ix, &a, if same { &a } else { &b })?;
        assert_eq!(prim(&y), Some(if fused { Prim::GatherGgufSwiGlu(GgufFormat::Q8_0) } else { Prim::SwiGlu }), "T {t} s {s}");
    }
    // MLX-affine quantised MoE gate + up follows the identical decode-row rule
    let (wq4, sc4, bi4) = (
        Array::from_indices(&vec![0u32; e * n * (k * 4 / 32)], &[e, n, k * 4 / 32], Device::Cpu)?,
        Array::from_slice(&vec![1.0; e * n], &[e, n, 1], Device::Cpu)?,
        Array::from_slice(&vec![0.0; e * n], &[e, n, 1], Device::Cpu)?,
    );
    let wq8 = Array::from_indices(&vec![0u32; e * n * (k * 8 / 32)], &[e, n, k * 8 / 32], Device::Cpu)?;
    for (t, s, same, fused) in [(1, 8, true, true), (4, 8, true, true), (33, 1, true, false), (5, 8, true, false), (1, 8, false, false)] {
        let x = Array::from_slice(&vec![0.0; t * s * k], &[t, s, k], Device::Cpu)?;
        let ix = Array::from_indices(&vec![0; t * s], &[t, s], Device::Cpu)?;
        let up = if same { (&wq4, &sc4, &bi4, 32, 4) } else { (&wq8, &sc4, &bi4, 32, 8) };
        let y = x.try_gather_q_swiglu(&ix, (&wq4, &sc4, &bi4, 32, 4), up)?;
        assert_eq!(prim(&y), Some(if fused { Prim::GatherQSwiGlu { group: 32, bits: 4 } } else { Prim::SwiGlu }), "MLX T {t} s {s}");
    }
    // Same-format 2-D GGUF linear projections stack in `Linear::fuse`, mixed formats stay separate,
    // and stacked outputs match separate projections bit-for-bit in decode (M=1) and prefill (M=8).
    let raw_a: Vec<u8> = (0..4 * GgufFormat::Q8_0.block_bytes()).map(|i| (i * 17 + 3) as u8).collect();
    let raw_b: Vec<u8> = (0..6 * GgufFormat::Q8_0.block_bytes()).map(|i| (i * 29 + 7) as u8).collect();
    let raw_c: Vec<u8> = (0..4 * GgufFormat::Q4_0.block_bytes()).map(|i| (i * 13 + 1) as u8).collect();
    for dev in [Device::Gpu, Device::Cpu] {
        let la = crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_a, GgufFormat::Q8_0, &[4, 32], dev)?, bias: None };
        let lb = crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_b, GgufFormat::Q8_0, &[6, 32], dev)?, bias: None };
        let lc = crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_c, GgufFormat::Q4_0, &[4, 32], dev)?, bias: None };
        assert!(crate::nn::Linear::fuse(&[&la, &lc])?.is_none(), "mixed GGUF formats stay separate");
        let stacked = crate::nn::Projections::new(vec![la, lb])?;
        assert!(matches!(stacked, crate::nn::Projections::Fused { .. }), "same-format GGUF stacks");
        let sep = crate::nn::Projections::Separate(vec![
            crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_a, GgufFormat::Q8_0, &[4, 32], dev)?, bias: None },
            crate::nn::Linear::Gguf { w: GgufWeight::from_blocks(&raw_b, GgufFormat::Q8_0, &[6, 32], dev)?, bias: None },
        ]);
        for m in [1usize, 8] {
            let xv: Vec<f32> = (0..m * 32).map(|i| ((i * 7) % 19) as f32 * 0.125 - 1.0).collect();
            let x = Array::from_slice(&xv, &[m, 32], dev)?;
            let yf = stacked.forward(&x)?;
            let ys = sep.forward(&x)?;
            assert_eq!((yf[0].to_bits()?, yf[1].to_bits()?), (ys[0].to_bits()?, ys[1].to_bits()?), "GGUF fuse M {m} {dev:?}");
        }
    }
    Ok(())
}

/// Three bucketed prefill `GatherQMatmul` projections (`gate`, `up`, `down`) sharing one `idx`
/// run `moe_bucket` once instead of 3 times: 1 `moe_bucket` + 3 `gather_qmatmul` + 1 `swiglu` = 5
/// dispatches on this thread (instead of 7).
#[test]
fn shared_moe_bucket_runs_once_per_layer() -> Result<()> {
    let (e, n, k, tp, sp) = (4usize, 64usize, 64usize, 10usize, 4usize);
    let xp = Array::from_slice(&vec![0.25f32; tp * sp * k], &[tp, sp, k], Device::Gpu)?;
    let idx: Vec<u32> = (0..tp * sp).map(|i| ((i * 3) % e) as u32).collect();
    let ixp = Array::from_indices(&idx, &[tp, sp], Device::Gpu)?;
    let mk = |rows: usize, cols: usize| -> Result<(Array, Array, Array)> {
        let wq = Array::from_indices(&vec![0x1234_5678u32; e * rows * (cols * 4 / 32)], &[e, rows, cols * 4 / 32], Device::Gpu)?;
        let sc = Array::from_slice(&vec![0.125f32; e * rows * (cols / 32)], &[e, rows, cols / 32], Device::Gpu)?;
        let bi = Array::from_slice(&vec![0.0f32; e * rows * (cols / 32)], &[e, rows, cols / 32], Device::Gpu)?;
        Ok((wq, sc, bi))
    };
    let (gw, gs, gb) = mk(n, k)?;
    let (uw, us, ub) = mk(n, k)?;
    let (dw, ds, db) = mk(k, n)?;
    crate::eval(&[&xp, &ixp, &gw, &gs, &gb, &uw, &us, &ub, &dw, &ds, &db])?;
    let gate = xp.try_gather_qmatmul(&ixp, &gw, &gs, &gb, 32, 4)?;
    let up = xp.try_gather_qmatmul(&ixp, &uw, &us, &ub, 32, 4)?;
    let y = Array::try_swiglu(&gate, &up)?.try_gather_qmatmul(&ixp, &dw, &ds, &db, 32, 4)?;
    let d0 = crate::eval::LOCAL_COUNTS.with(|c| c.get().0);
    crate::eval_with(&[&y], crate::EvalOptions { fuse: false })?;
    let used = crate::eval::LOCAL_COUNTS.with(|c| c.get().0) - d0;
    assert_eq!(used, 5, "3 prefill GatherQMatmuls on one idx must share 1 moe_bucket (got {used})");
    Ok(())
}

/// Fused T1 `mm16_act` (`gate+up+SwiGLU`) + `mm16` (`down`) on the same `idx` (LFM2 `E=32, top_k=4`,
/// `rows/E = 16 <= 32`) share one `bm = 16` `moe_bucket`: 1 `moe_bucket` + 1 `mm16_act` + 1 `mm16` = 3 dispatches.
#[test]
fn shared_moe_bucket_mm16_act_and_down_runs_in_three_dispatches() -> Result<()> {
    let (e, d, im, t, sp) = (32usize, 128usize, 96usize, 128usize, 4usize);
    let xp = Array::from_slice(&vec![0.25f32; t * sp * d], &[t, sp, d], Device::Gpu)?;
    let idx: Vec<u32> = (0..t * sp).map(|i| ((i * 7 + 1) % e) as u32).collect();
    let ixp = Array::from_indices(&idx, &[t, sp], Device::Gpu)?;
    let mk = |n: usize, k: usize| -> Result<GgufWeight> {
        let raw = vec![0u8; e * n * (k / GgufFormat::Q4_0.block_elems()) * GgufFormat::Q4_0.block_bytes()];
        GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n, k], Device::Gpu)
    };
    let (wg, wu, wd) = (mk(im, d)?, mk(im, d)?, mk(d, im)?);
    crate::eval(&[&xp, &ixp])?;
    let act = xp.try_fast_gather_gguf_swiglu(&ixp, &wg, &wu)?;
    let y = act.try_fast_gather_gguf_matmul(&ixp, &wd)?;
    let d0 = crate::eval::LOCAL_COUNTS.with(|c| c.get().0);
    crate::eval_with(&[&y], crate::EvalOptions { fuse: false })?;
    let used = crate::eval::LOCAL_COUNTS.with(|c| c.get().0) - d0;
    assert_eq!(used, 5, "dual-bucket act + down on one idx must share 1 route partition (1 + 2 + 2 = 5, got {used})");
    Ok(())
}

/// Locks `t1_moe_gguf_mm16` (`bm == T1_MOE_MM16_BM == 16`, `rows <= E * 32`), `t1_moe_gguf_mm32`
/// (`bm == SMALL_TILE_M == 32`, `E * 32 < rows <= E * 256`), and `t1_moe_gguf_mm64`
/// (`bm == TILE_M == 64`, `rows > E * 256`) bucketed tile selection, plus `FastGatherGgufAct`
/// (`bm == 16`, `gx = [ceil(N/8), ceil(K/8), ceil(N/32), ceil(K/64)]`, lifted above `E * 4`).
#[test]
fn t1_moe_gguf_mm_tile_selection_matches_rows_per_expert_threshold() -> Result<()> {
    let cases: &[(GgufFormat, usize, usize, usize, usize, usize)] = &[
        // Ordinary K = 512, E = 2: rows=48 -> mm16 (<= E*32=64), rows=200 -> mm32 (<= E*256=512), rows=520 -> mm64
        (GgufFormat::Q5K, 2, 71, 512, 48, MatmulParams::T1_MOE_MM16_BM),
        (GgufFormat::Q5K, 2, 71, 512, 200, MatmulParams::SMALL_TILE_M),
        (GgufFormat::Q5K, 2, 71, 512, 520, MatmulParams::TILE_M),
        (GgufFormat::NVFP4, 2, 71, 512, 520, MatmulParams::TILE_M),
        (GgufFormat::Q2_0, 2, 71, 512, 520, MatmulParams::TILE_M),
        // Odd-K (K % 64 == 32), E = 3: rows=48 -> mm16 (<= E*32=96), rows=200 -> mm32 (<= E*256=768), rows=770 -> mm64
        (GgufFormat::Q8_0, 3, 35, 32, 48, MatmulParams::T1_MOE_MM16_BM),
        (GgufFormat::Q8_0, 3, 35, 32, 200, MatmulParams::SMALL_TILE_M),
        (GgufFormat::Q8_0, 3, 35, 32, 770, MatmulParams::TILE_M),
        (GgufFormat::Q4_0, 3, 35, 96, 48, MatmulParams::T1_MOE_MM16_BM),
        (GgufFormat::Q4_0, 3, 35, 96, 770, MatmulParams::TILE_M),
        (GgufFormat::MXFP4, 3, 35, 160, 770, MatmulParams::TILE_M),
        (GgufFormat::MXFP4, 3, 35, 224, 770, MatmulParams::TILE_M),
    ];
    for &(fmt, e, n, k, rows, want_bm) in cases {
        let x = Array::from_slice(&vec![0.0f32; rows * k], &[rows, 1, k], Device::Cpu)?;
        let idx = Array::from_indices(&vec![0u32; rows], &[rows, 1], Device::Cpu)?;
        let raw = vec![0u8; e * n * (k / fmt.block_elems()) * fmt.block_bytes()];
        let w = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Cpu)?;
        let y = x.try_fast_gather_gguf_matmul(&idx, &w)?;
        let Some((prim, inputs)) = y.pending() else {
            return Err(Error::Internal("pending FastGatherGgufMatmul node".into()));
        };
        let Some(spec) = bucket_spec(prim, &y, &inputs, true, crate::T1Thresholds::DEFAULT)? else {
            return Err(Error::Internal("expected bucketed MoE schedule".into()));
        };
        assert_eq!(spec.bm, want_bm, "fmt={fmt:?} E={e} N={n} K={k} rows={rows}");
        assert!(
            rows > e * FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT,
            "must select mm16/mm32/mm64, not bucket_qmv"
        );
        // Without simdgroup_f16_f32 and rows > E*4, FastGatherGgufMatmul falls back to T2 (bm=32|64, never 16).
        let Some(no_sg) = bucket_spec(prim, &y, &inputs, false, crate::T1Thresholds::DEFAULT)? else {
            return Err(Error::Internal("expected T2 fallback bucket spec".into()));
        };
        let want_t2 = if rows <= e * GATHER_SMALL_ROWS_PER_EXPERT {
            MatmulParams::SMALL_TILE_M
        } else {
            MatmulParams::TILE_M
        };
        assert_eq!(no_sg.bm, want_t2, "no-simdgroup fallback must not emit bm=16");
    }

    // Lock FastGatherGgufAct (SwiGLU & GeGLU): lifted above E*4, bm == 16, gx == [ceil(N/8), ceil(K/8), ceil(N/32), ceil(K/64)].
    let (e, n, k, rows) = (32usize, 1792usize, 2048usize, 2048usize); // LFM2-8B-A1B pp512 (rows/E = 64)
    let x = Array::from_slice(&vec![0.0f32; rows * k], &[512, 4, k], Device::Cpu)?;
    let idx = Array::from_indices(&vec![0u32; rows], &[512, 4], Device::Cpu)?;
    let raw = vec![0u8; e * n * (k / GgufFormat::Q4_0.block_elems()) * GgufFormat::Q4_0.block_bytes()];
    let wg = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n, k], Device::Cpu)?;
    for (is_geglu, act) in [
        (false, x.try_fast_gather_gguf_swiglu(&idx, &wg, &wg)?),
        (true, x.try_gather_gguf_geglu(&idx, &wg, &wg, crate::MatmulImpl::Fast)?),
    ] {
        let Some((prim, inputs)) = act.pending() else {
            return Err(Error::Internal("expected pending FastGatherGgufAct".into()));
        };
        assert_eq!(prim, Prim::FastGatherGgufAct { fmt: GgufFormat::Q4_0, is_geglu });
        let Some(spec) = bucket_spec(prim, &act, &inputs, true, crate::T1Thresholds::DEFAULT)? else {
            return Err(Error::Internal("expected bucketed FastGatherGgufAct".into()));
        };
        assert_eq!(spec.bm, MatmulParams::T1_MOE_MM16_BM);
        assert_eq!(
            spec.gx,
            [
                n.div_ceil(8) as u32,
                k.div_ceil(8) as u32,
                n.div_ceil(32) as u32,
                k.div_ceil(64) as u32,
            ]
        );
    }
    Ok(())
}

/// Locks the approved `use_fast_bucketed_moe` (`rows >= 32`) decode carve-out and all four
/// `FastGatherGgufAct` dispatch regimes (`docs/fp-contract/moe.md`):
/// (a) bucketed `rows <= E * 4` -> `BucketQmv`,
/// (b) `E * 4 < rows < 32` (and `rows <= E * 4 < 32` / sparse MTP) -> `DirectQmv` (`bucket_spec == None`),
/// (c) bucketed `rows >= 32 && rows > E * 4 && simdgroup_f16_f32` -> `Mm16Act`,
/// (d) `!simdgroup_f16_f32` no-cap fallback -> `BucketQmv` (never `Mm16Act`).
#[test]
fn fast_gather_gguf_act_decode_carveout_and_cap_boundaries() -> Result<()> {
    use super::fast_dispatch::{FastActSchedule, fast_act_schedule};

    let (n, k) = (64usize, 96usize);
    let cases: &[(usize, usize, bool, FastActSchedule, bool)] = &[
        // (e, rows, has_simdgroup_f16, want_sched, want_bucket)
        // (a) rows <= E * 4 with rows >= 32 -> BucketQmv (independent of cap)
        (8, 32, true, FastActSchedule::BucketQmv, true),
        (8, 32, false, FastActSchedule::BucketQmv, true),
        (16, 64, true, FastActSchedule::BucketQmv, true),
        // (b) Approved decode carve-out: E * 4 < rows < 32 stays DirectQmv with bucket_spec == None
        (2, 8, true, FastActSchedule::DirectQmv, false),   // rows == E * 4 < 32
        (2, 9, true, FastActSchedule::DirectQmv, false),   // E * 4 + 1 < 32
        (2, 16, true, FastActSchedule::DirectQmv, false),  // E = 2, rows = 16 > E * 4, < 32
        (2, 16, false, FastActSchedule::DirectQmv, false), // no-cap control
        (2, 31, true, FastActSchedule::DirectQmv, false),  // boundary just below 32
        (256, 32, true, FastActSchedule::DirectQmv, false), // sparse MTP: rows <= 48 && rows * 4 < E
        // (c) rows >= 32 && rows > E * 4 with simdgroup_f16_f32 -> Mm16Act
        (2, 32, true, FastActSchedule::Mm16Act, true),
        (8, 33, true, FastActSchedule::Mm16Act, true),     // E * 4 + 1 >= 32
        (32, 256, true, FastActSchedule::Mm16Act, true),
        // (d) !simdgroup_f16_f32 no-cap fallback on bucketed rows > E * 4 -> BucketQmv
        (2, 32, false, FastActSchedule::BucketQmv, true),
        (8, 33, false, FastActSchedule::BucketQmv, true),
        (32, 256, false, FastActSchedule::BucketQmv, true),
    ];

    for &(e, rows, cap, want_sched, want_bucket) in cases {
        assert_eq!(
            fast_act_schedule(rows, e, cap, crate::T1Thresholds::DEFAULT),
            want_sched,
            "E={e} rows={rows} cap={cap}"
        );
        let x = Array::from_slice(&vec![0.0f32; rows * k], &[rows, 1, k], Device::Cpu)?;
        let idx = Array::from_indices(&vec![0u32; rows], &[rows, 1], Device::Cpu)?;
        let raw = vec![0u8; e * n * (k / GgufFormat::Q4_0.block_elems()) * GgufFormat::Q4_0.block_bytes()];
        let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n, k], Device::Cpu)?;
        for (is_geglu, act) in [
            (false, x.try_fast_gather_gguf_swiglu(&idx, &w, &w)?),
            (true, x.try_gather_gguf_geglu(&idx, &w, &w, crate::MatmulImpl::Fast)?),
        ] {
            let Some((prim, inputs)) = act.pending() else {
                return Err(Error::Internal("expected pending FastGatherGgufAct".into()));
            };
            assert_eq!(prim, Prim::FastGatherGgufAct { fmt: GgufFormat::Q4_0, is_geglu });
            let spec = bucket_spec(prim, &act, &inputs, cap, crate::T1Thresholds::DEFAULT)?;
            assert_eq!(
                spec.is_some(),
                want_bucket,
                "E={e} rows={rows} cap={cap} geglu={is_geglu}"
            );
            if let Some(s) = spec {
                assert_eq!(s.bm, MatmulParams::T1_MOE_MM16_BM);
                assert_eq!(
                    s.gx,
                    [
                        n.div_ceil(8) as u32,
                        k.div_ceil(8) as u32,
                        n.div_ceil(32) as u32,
                        k.div_ceil(64) as u32,
                    ]
                );
            }
        }
    }
    Ok(())
}

/// Locks `GATHER_MM16_ROWS_PER_EXPERT == 32` at the `gpt-oss-20b-MXFP4` shape
/// (`E=32, N=2880, K=2880`): `rows=1024` (`rows/E = 32`) -> `bm = 16`, while `rows=1025` and
/// `rows=2048` (`pp512`, `rows/E = 64`) -> `bm = 32` (`t1_moe_gguf_mm32`, `gx = [360, 360, 45, 45]`).
/// Also checks `E=2` `MXFP4` boundaries (`rows=48` `mm16`, `rows=65, 160` `mm32`, `rows=520` `mm64`).
#[test]
fn gpt_oss_mxfp4_tile_selection_locks_mm16_at_32_and_mm32_at_64_rows_per_expert() -> Result<()> {
    let (e, n, k) = (32usize, 2880usize, 2880usize);
    let qs = Array::scalar(0.0f32, Device::Cpu)?.try_broadcast_to(&[e, n, k / 8])?;
    let mt = Array::scalar(0.0f32, Device::Cpu)?.try_broadcast_to(&[e, n, k / 32])?;
    let prim = Prim::FastGatherGgufMatmul(GgufFormat::MXFP4);
    for (t, slots, want_bm) in [
        (256usize, 4usize, MatmulParams::T1_MOE_MM16_BM), // rows=1024 == E*32 -> mm16
        (1025, 1, MatmulParams::SMALL_TILE_M),            // rows=1025 == E*32+1 -> mm32
        (512, 4, MatmulParams::SMALL_TILE_M),             // rows=2048 == E*64 (gpt-oss pp512) -> mm32
    ] {
        let x = Array::scalar(0.0f32, Device::Cpu)?.try_broadcast_to(&[t, slots, k])?;
        let idx = Array::from_indices(&[0u32], &[1, 1], Device::Cpu)?.try_broadcast_to(&[t, slots])?;
        let inputs = vec![x, idx, qs.clone(), mt.clone()];
        let node = Array::op(prim, Dtype::F16, vec![t, slots, n], Device::Cpu, inputs.clone())?;
        let Some(spec) = bucket_spec(prim, &node, &inputs, true, crate::T1Thresholds::DEFAULT)? else {
            return Err(Error::Internal("expected bucketed MXFP4 spec".into()));
        };
        assert_eq!(spec.bm, want_bm, "E={e} rows={}", t * slots);
        assert_eq!(spec.gx, [360, 360, 45, 45], "gpt-oss N=2880 K=2880 gx");
        let Some(no_sg) = bucket_spec(prim, &node, &inputs, false, crate::T1Thresholds::DEFAULT)? else {
            return Err(Error::Internal("expected T2 fallback spec".into()));
        };
        assert_eq!(no_sg.bm, MatmulParams::SMALL_TILE_M, "no-simdgroup fallback must not emit bm=16");
    }

    // E=2 MXFP4 boundaries including rows=160 (`moe_mm32`)
    let (e2, n2, k2) = (2usize, 71usize, 512usize);
    let raw = vec![0u8; e2 * n2 * (k2 / GgufFormat::MXFP4.block_elems()) * GgufFormat::MXFP4.block_bytes()];
    let w2 = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[e2, n2, k2], Device::Cpu)?;
    for (rows, want_bm) in [
        (48usize, MatmulParams::T1_MOE_MM16_BM),
        (65, MatmulParams::SMALL_TILE_M),
        (160, MatmulParams::SMALL_TILE_M),
        (520, MatmulParams::TILE_M),
    ] {
        let x = Array::from_slice(&vec![0.0f32; rows * k2], &[rows, 1, k2], Device::Cpu)?;
        let idx = Array::from_indices(&vec![0u32; rows], &[rows, 1], Device::Cpu)?;
        let y = x.try_fast_gather_gguf_matmul(&idx, &w2)?;
        let Some((p, ins)) = y.pending() else {
            return Err(Error::Internal("pending FastGatherGgufMatmul".into()));
        };
        let Some(spec) = bucket_spec(p, &y, &ins, true, crate::T1Thresholds::DEFAULT)? else {
            return Err(Error::Internal("expected bucketed spec".into()));
        };
        assert_eq!(spec.bm, want_bm, "MXFP4 E=2 rows={rows}");
    }
    Ok(())
}

fn synthetic_mxfp4_blocks(rng: &mut reference::rng::Rng, n_rows: usize, k: usize) -> Result<Vec<u8>> {
    let w_f32: Vec<f32> = (0..n_rows * k).map(|_| rng.uniform(-0.7, 0.7)).collect();
    let mut out = crate::gguf_quantize::encode(crate::gguf::GgmlType::MXFP4, &w_f32, k, 1, None)?;
    let bsz = GgufFormat::MXFP4.block_bytes();
    let n_blocks = out.len() / bsz;
    for bi in 0..n_blocks {
        let blk = &mut out[bi * bsz..(bi + 1) * bsz];
        // Inject e=0 and e=1 subnormal-underflow scales and nibble 0x8 (+0.0h) alongside quantized blocks.
        match bi % 37 {
            0 => blk[0] = 0u8,
            1 => blk[0] = 1u8,
            _ => {}
        }
        if bi % 19 == 0 {
            blk[1] = 0x80;
        }
    }
    Ok(out)
}

fn assert_mxfp4_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite got={g} (want={w})");
        let diff = (g - w).abs();
        assert!(
            diff <= abs_tol + rel_tol * w.abs(),
            "{label}[{i}]: got={g} want={w} diff={diff} (abs_tol={abs_tol} rel_tol={rel_tol})"
        );
    }
}

/// Verifies T1 `t1_moe_gguf_mm32_mxfp4_*` vs T2 `Exact` parity and repeat determinism at:
/// 1. `rows/E = 64` (`E=32, T=512, slots=4 -> rows=2048`, `gpt-oss-20b-MXFP4` `pp512` ratio)
///    across `K in {96, 128}` (`K % 64 == 32` odd tail + even `st.e1` cache) and `{F32, F16, BF16}`.
/// 2. `E=2, rows=160` (`E*32 < 160 <= E*256`, `moe_mm32` coverage) across `K in {96, 512}`,
///    `{F32, F16, BF16}`, plus T2 `Exact` GPU == CPU `0-ULP` check.
#[test]
fn t1_mxfp4_moe_mm32_parity_at_gpt_oss_ratio_and_e2_rows160() -> Result<()> {
    let mut rng = reference::rng::Rng::new(0x0554_2048);
    let configs: &[(usize, usize, usize, usize, usize, bool)] = &[
        // (e, t, slots, n, k, check_t2_cpu)
        (32, 512, 4, 71, 96, false),
        (32, 512, 4, 71, 128, false),
        (2, 160, 1, 71, 96, true),
        (2, 160, 1, 71, 512, false),
    ];
    for &(e, t, slots, n, k, check_t2_cpu) in configs {
        let rows = t * slots;
        let raw = synthetic_mxfp4_blocks(&mut rng, e * n, k)?;
        let w_gpu = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[e, n, k], Device::Gpu)?;
        let xv: Vec<f32> = (0..rows * k).map(|_| rng.uniform(-0.35, 0.35)).collect();
        let idx_v: Vec<u32> = (0..rows).map(|r| ((r * 7 + r / 5) % e) as u32).collect();
        let idx_gpu = Array::from_indices(&idx_v, &[t, slots], Device::Gpu)?;
        let x_f32 = Array::from_slice(&xv, &[t, slots, k], Device::Gpu)?;

        for (dt, abs_tol, rel_tol) in [
            (Dtype::F32, 1.5e-2f32, 5e-3f32),
            (Dtype::F16, 1.5e-2f32, 5e-3f32),
            (Dtype::BF16, 3.5e-2f32, 2.5e-2f32),
        ] {
            let x = x_f32.try_astype(dt)?;
            let fast = x.try_fast_gather_gguf_matmul(&idx_gpu, &w_gpu)?;
            if let Some((prim, ins)) = fast.pending() {
                let Some(spec) = bucket_spec(prim, &fast, &ins, true, crate::T1Thresholds::DEFAULT)? else {
                    return Err(Error::Internal("expected bucketed MXFP4 moe_mm32".into()));
                };
                assert_eq!(spec.bm, MatmulParams::SMALL_TILE_M, "E={e} rows={rows} K={k} must select mm32");
            }
            let fast2 = x.try_fast_gather_gguf_matmul(&idx_gpu, &w_gpu)?;
            let exact = x.try_gather_gguf_matmul(&idx_gpu, &w_gpu)?;
            assert_eq!(
                fast.to_bits()?,
                fast2.to_bits()?,
                "T1 MXFP4 moe_mm32 repeat determinism E={e} rows={rows} K={k} {dt:?}"
            );
            let got = fast.try_astype(Dtype::F32)?.to_vec()?;
            let want = exact.try_astype(Dtype::F32)?.to_vec()?;
            assert_mxfp4_close(&got, &want, abs_tol, rel_tol, &format!("MXFP4 moe_mm32 E={e} rows={rows} K={k} {dt:?}"));

            if check_t2_cpu && dt == Dtype::F32 {
                let w_cpu = GgufWeight::from_blocks(&raw, GgufFormat::MXFP4, &[e, n, k], Device::Cpu)?;
                let x_cpu = Array::from_slice(&xv, &[t, slots, k], Device::Cpu)?;
                let idx_cpu = Array::from_indices(&idx_v, &[t, slots], Device::Cpu)?;
                let exact_cpu = x_cpu.try_gather_gguf_matmul(&idx_cpu, &w_cpu)?;
                assert_eq!(exact.to_bits()?, exact_cpu.to_bits()?, "T2 Exact MXFP4 GPU==CPU 0-ULP");
            }
        }
    }
    Ok(())
}

/// Exhaustive `256 x 16 = 4,096`-pair `(e, nib)` `0-ULP` staged-`half` bit-equality verification
/// (host oracle + real Metal GPU `T1DeqTile<T1GgufMXFP4, 64u|32u>` under `CompileOptions::fast_t1()`)
/// proving `half(T1_MXFP4[nib] * t1_mxfp4_scale_half(e))` matches `half((T1_MXFP4[nib] * b) * a)`
/// bit-for-bit across all 256 exponents and all 16 E2M1 nibbles, explicitly pinning `0x0000`
/// (`+0.0h` for nib `0x0`, `0x8`, and `e < 2, kv > 0`) and `0x8000` (`-0.0h` for `e < 2, kv < 0`).
#[test]
fn t1_mxfp4_staged_half_exhaustive_4096_pairs_zero_ulp() -> Result<()> {
    const LUT: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
        0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
    ];
    let mut host_bits = [[0u16; 16]; 256];
    let (mut pos_zero_checked, mut neg_zero_checked) = (0usize, 0usize);
    for e in 0u32..=255 {
        let scale_half = if e < 2 { 0.0f32 } else { f32::from_bits((e - 1) << 23) };
        let (a, b) = if e < 2 {
            (f32::from_bits((e + 63) << 23), f32::from_bits(63 << 23))
        } else {
            (f32::from_bits((e - 1) << 23), 1.0f32)
        };
        for nib in 0usize..16 {
            let kv = LUT[nib];
            let new_h = reference::fp::f32_to_f16(kv * scale_half);
            let old_h = reference::fp::f32_to_f16((kv * b) * a);
            assert_eq!(new_h, old_h, "host e={e} nib={nib}: new=0x{new_h:04x} old=0x{old_h:04x}");
            if nib == 0 || nib == 8 || (e < 2 && nib <= 7) {
                assert_eq!(new_h, 0x0000u16, "e={e} nib={nib} must stage +0.0h (0x0000)");
                pos_zero_checked += 1;
            } else if e < 2 && nib >= 9 {
                assert_eq!(new_h, 0x8000u16, "e={e} nib={nib} must stage -0.0h (0x8000)");
                neg_zero_checked += 1;
            }
            host_bits[e as usize][nib] = new_h;
        }
    }
    assert_eq!(pos_zero_checked, 256 * 2 + 2 * 7);
    assert_eq!(neg_zero_checked, 2 * 7);

    // GPU probe: run actual `T1DeqTile<T1GgufMXFP4, 64u|32u>` vs `T1GgufMXFP4::seg + deq_word_half4`
    // across N=256 rows x K=96 (3 blocks of 32: blk0=e, blk1=e^1 [st.e1 cache], blk2=(e+1)&0xff [odd tail]).
    let ctx = kernels::Context::new()?;
    let mut src = String::new();
    src.push_str(include_str!("../../../kernels/src/msl/fast/prelude_t1.metal"));
    src.push('\n');
    src.push_str(include_str!("../../../kernels/src/msl/fast/gguf_policies_t1.metal"));
    src.push('\n');
    src.push_str(include_str!("../../../kernels/src/msl/fast/gguf_fp4_t1.metal"));
    src.push('\n');
    src.push_str(include_str!("../../../kernels/src/msl/fast/gguf_deq_tile_t1.metal"));
    src.push_str(
        r#"
template <uint BK>
[[kernel]] void probe_mxfp4_exhaustive(
    device const uint* QS [[buffer(0)]],
    device const uint* MT [[buffer(1)]],
    device ushort* out_tile [[buffer(2)]],
    device ushort* out_table [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint col = tg.x;
    if (col >= N) return;
    constexpr uint NT = BK / 16u;
    threadgroup half bs_tile[BK];
    threadgroup half bs_table[BK];
    typename T1DeqTile<T1GgufMXFP4, BK>::State st;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        if (tid < NT) {
            T1DeqTile<T1GgufMXFP4, BK>::step(QS, MT, ulong(col), true, k0, tid, K, st, bs_tile);
            const uint dst = tid << 4u;
            const uint k_seg = k0 + dst;
            if (k_seg < K) {
                const T1GgufMXFP4::Meta seg_m = T1GgufMXFP4::seg(MT, ulong(col), k_seg, K);
                const ulong wi = T1QL<T1GgufMXFP4>::at(ulong(col), k_seg, K);
                uint ws[2];
                t1_load_seg_words_shared<T1GgufMXFP4, 2u>(QS, wi, ws);
                for (uint jj = 0u; jj < 2u; ++jj) {
                    const T1GgufMXFP4::Meta mw = T1GgufMXFP4::word(seg_m, jj);
                    T1GgufMXFP4::deq_word_half4(ws[jj], mw, bs_table + dst + jj * 8u);
                }
            } else {
                t1_zero_half16(bs_table + dst);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < NT) {
            const uint dst = tid << 4u;
            const uint k_seg = k0 + dst;
            if (k_seg < K) {
                for (uint i = 0u; i < 16u; ++i) {
                    const uint g = col * K + k_seg + i;
                    out_tile[g] = as_type<ushort>(bs_tile[dst + i]);
                    out_table[g] = as_type<ushort>(bs_table[dst + i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("probe_mxfp4_ex_bk64")]] [[kernel]] void probe_mxfp4_exhaustive<64u>(
    device const uint*, device const uint*, device ushort*, device ushort*, constant uint&, constant uint&, uint3, uint);
template [[host_name("probe_mxfp4_ex_bk32")]] [[kernel]] void probe_mxfp4_exhaustive<32u>(
    device const uint*, device const uint*, device ushort*, device ushort*, constant uint&, constant uint&, uint3, uint);
"#,
    );
    let lib = ctx.library_from(&src, &kernels::metal::CompileOptions::fast_t1()?)?;
    let (n, k) = (256usize, 96usize);
    let mut qs = vec![0u32; n * (k / 8)];
    let mut mt = vec![0u16; n * (k / 32)];
    for row in 0..n {
        mt[row * 3] = row as u16;
        mt[row * 3 + 1] = (row ^ 1) as u16;
        mt[row * 3 + 2] = ((row + 1) & 0xff) as u16;
        for w in 0..(k / 8) {
            let mut word = 0u32;
            for lane in 0..8usize {
                let nib = ((w * 8 + lane) & 0xf) as u32;
                word |= nib << (4 * lane);
            }
            qs[row * (k / 8) + w] = word;
        }
    }
    let qs_buf = ctx.buffer(&qs)?;
    let mt_buf = ctx.buffer(&mt)?;
    for (kname, bk) in [("probe_mxfp4_ex_bk64", 64usize), ("probe_mxfp4_ex_bk32", 32usize)] {
        let pso = ctx.device.new_compute_pipeline(&lib.function(kname)?)?;
        let out_tile = ctx.empty::<u16>(n * k)?;
        let out_table = ctx.empty::<u16>(n * k)?;
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &qs_buf, 0);
            enc.set_buffer(1, &mt_buf, 0);
            enc.set_buffer(2, &out_tile, 0);
            enc.set_buffer(3, &out_table, 0);
            enc.set_value(4, n as u32);
            enc.set_value(5, k as u32);
            enc.dispatch_threadgroups(kernels::metal::MTLSize::x(n), kernels::metal::MTLSize::x(bk / 16));
            Ok(())
        })?;
        let got_tile = out_tile.to_vec::<u16>(0, n * k)?;
        let got_table = out_table.to_vec::<u16>(0, n * k)?;
        assert_eq!(got_tile, got_table, "{kname}: GPU T1DeqTile must match two-factor T1GgufMXFP4 table 0-ULP");
        for row in 0..n {
            for col_k in 0..k {
                let e = mt[row * 3 + col_k / 32] as usize;
                let nib = col_k & 0xf;
                let got = got_tile[row * k + col_k];
                let want = host_bits[e][nib];
                assert_eq!(
                    got, want,
                    "{kname} row={row} k={col_k} e={e} nib={nib}: got=0x{got:04x} want=0x{want:04x}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn tuned_moe_cutover_matches_bucket_scratch_and_preserves_exact_bits() -> Result<()> {
    use super::fast_dispatch::{FastActSchedule, fast_act_schedule};
    use crate::{T1Thresholds, T1ThresholdsGuard};

    let fmt = GgufFormat::Q4_0;
    let (e, n, k, rows) = (2, 32, 32, 8);
    let x_data = vec![0.25; rows * k];
    let indices = vec![0; rows];
    let mut raw = Vec::new();
    for _ in 0..e * n {
        raw.extend_from_slice(&0x3800u16.to_le_bytes());
        raw.extend_from_slice(&[0x99; 16]);
    }
    let arrays = |dev| -> Result<_> {
        Ok((
            Array::from_slice(&x_data, &[rows, 1, k], dev)?,
            Array::from_indices(&indices, &[rows, 1], dev)?,
            GgufWeight::from_blocks(&raw, fmt, &[e, n, k], dev)?,
        ))
    };
    let (xc, ic, wc) = arrays(Device::Cpu)?;
    let want = xc.try_gather_gguf_matmul(&ic, &wc)?.to_bits()?;
    let (x, idx, w) = arrays(Device::Gpu)?;
    for min_rows in [4, 8, 16, 32] {
        let _guard = T1ThresholdsGuard::new(T1Thresholds { t1_moe_mm_min_rows: min_rows, ..T1Thresholds::DEFAULT })?;
        let act = x.try_fast_gather_gguf_swiglu(&idx, &w, &w)?;
        let (p, inputs) = act.pending().ok_or_else(|| Error::Internal("expected pending FastGatherGgufAct".into()))?;
        let want_bucket = rows >= min_rows;
        assert_eq!(bucket_spec(p, &act, &inputs, true, crate::active_t1_thresholds())?.is_some(), want_bucket);
        assert_eq!(fast_act_schedule(rows, e, true, crate::active_t1_thresholds()), if want_bucket { FastActSchedule::BucketQmv } else { FastActSchedule::DirectQmv });
        assert_eq!(fast_act_schedule(rows, 256, true, crate::T1Thresholds::DEFAULT), FastActSchedule::DirectQmv);
        assert_eq!(x.try_gather_gguf_matmul(&idx, &w)?.to_bits()?, want, "Exact, 0-ULP");
        assert_eq!(x.try_fast_gather_gguf_matmul(&idx, &w)?.to_bits()?, want, "exactly representable T1 fixture");
        assert!(act.to_vec()?.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

thread_local! {
    // Only the regression test's eval observes and intervenes in bucket dispatch.
    static BUCKET_DISPATCHES: std::cell::RefCell<Option<Vec<(bool, usize)>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn before_bucket_encode(bucket: MoeBucket<'_>) -> Result<()> {
    if matches!(bucket, MoeBucket::Build { .. } | MoeBucket::DualBuild { .. })
        && BUCKET_DISPATCHES.with(|trace| trace.borrow().is_some())
    {
        crate::set_active_t1_thresholds(crate::T1Thresholds { t1_moe_mm_min_rows: 32, ..crate::T1Thresholds::DEFAULT })?;
    }
    Ok(())
}

pub(crate) fn after_bucket_encode(bucket: MoeBucket<'_>, dispatches: usize) {
    if !matches!(bucket, MoeBucket::None) {
        BUCKET_DISPATCHES.with(|trace| {
            if let Some(trace) = trace.borrow_mut().as_mut() {
                trace.push((matches!(bucket, MoeBucket::Build { .. } | MoeBucket::DualBuild { .. }), dispatches));
            }
        });
    }
}

#[test]
fn gpu_eval_builds_bucket_before_reuse_after_global_cutoff_update() -> Result<()> {
    let _lock = crate::eval::t1_thresholds::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct RestoreThresholds(crate::T1Thresholds);
    impl Drop for RestoreThresholds {
        fn drop(&mut self) {
            let _ = crate::set_active_t1_thresholds(self.0);
        }
    }
    let _restore = RestoreThresholds(crate::active_t1_thresholds());
    // Use adjacent cutoffs so unrelated decode shapes keep their default schedule.
    let (rows, e, n, k) = (31, 8, 32, 32);
    let x = Array::from_slice(&vec![0.25; rows * k], &[rows, 1, k], Device::Gpu)?;
    let indices: Vec<u32> = (0..rows as u32).map(|row| row % 2).collect();
    let idx = Array::from_indices(&indices, &[rows, 1], Device::Gpu)?;
    let mut raw = Vec::new();
    for expert in 0..e {
        let nibble = if expert % 2 == 0 { 0x99 } else { 0xaa };
        for _ in 0..n {
            raw.extend_from_slice(&0x3800u16.to_le_bytes());
            raw.extend_from_slice(&[nibble; 16]);
        }
    }
    let weight = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n, k], Device::Gpu)?;
    let want = x.try_gather_gguf_matmul(&idx, &weight)?.to_bits()?;
    let a = x.try_fast_gather_gguf_matmul(&idx, &weight)?;
    let b = x.try_fast_gather_gguf_matmul(&idx, &weight)?;
    crate::set_active_t1_thresholds(crate::T1Thresholds { t1_moe_mm_min_rows: 31, ..crate::T1Thresholds::DEFAULT })?;
    BUCKET_DISPATCHES.with(|trace| *trace.borrow_mut() = Some(Vec::new()));
    let result = crate::eval(&[&a, &b]);
    let trace = BUCKET_DISPATCHES.with(|trace| trace.borrow_mut().take());
    result?;
    assert_eq!(crate::active_t1_thresholds().t1_moe_mm_min_rows, 32);
    assert_eq!(trace.as_deref(), Some(&[(true, 3), (false, 2)][..]), "DualBuild (partition+tail+heavy) must precede DualReuse");
    assert_eq!(a.to_bits()?, want, "bucket producer output, 0 ULP");
    assert_eq!(b.to_bits()?, want, "bucket consumer output, 0 ULP");
    Ok(())
}

#[test]
fn crossover_m_cross_static_rules_apple10_vs_apple7_9_and_t1_override() -> Result<()> {
    use super::crossover::{
        M_CROSS_APPLE7_9_DEFAULT, M_CROSS_APPLE10_DEFAULT, dual_bucket_layout, resolve_m_cross,
    };
    use crate::{M5TensorOverrideGuard, T1Thresholds};
    let apple10 = kernels::GpuCaps { simdgroup_f16_f32: true, simdgroup_bf16: true, metal4: true, metal4_tensor: true };
    let apple9 = kernels::GpuCaps { simdgroup_f16_f32: true, simdgroup_bf16: true, metal4: true, metal4_tensor: false };
    let no_sg = kernels::GpuCaps { simdgroup_f16_f32: false, simdgroup_bf16: false, metal4: false, metal4_tensor: false };

    {
        let _default_m5 = M5TensorOverrideGuard::with_flags(false, false);
        assert_eq!(resolve_m_cross(apple10, T1Thresholds::DEFAULT), M_CROSS_APPLE10_DEFAULT);
        assert_eq!(resolve_m_cross(apple9, T1Thresholds::DEFAULT), M_CROSS_APPLE7_9_DEFAULT);
    }
    {
        let _kill = M5TensorOverrideGuard::disable();
        assert_eq!(resolve_m_cross(apple10, T1Thresholds::DEFAULT), M_CROSS_APPLE7_9_DEFAULT);
    }
    for custom in [4usize, 6, 8, 16, 31] {
        let t1 = T1Thresholds { t1_moe_mm_min_rows: custom, ..T1Thresholds::DEFAULT };
        assert_eq!(resolve_m_cross(apple10, t1), custom);
        assert_eq!(resolve_m_cross(apple9, t1), custom);
    }

    // Layout checks: E=512 (SRAM, 0 work words) vs E=513 (device fallback) and overflow/cap guards.
    let l512 = dual_bucket_layout(64, 512, 16, 8)?;
    let l513 = dual_bucket_layout(64, 513, 16, 8)?;
    assert_eq!(l512.bytes, l512.work_off_w * 4);
    assert!(l513.bytes > l513.work_off_w * 4);
    assert!(dual_bucket_layout(1usize << 31, 8, 16, 8).is_err());
    assert!(dual_bucket_layout(65536 * 16, 8, 16, 8).is_err());

    // bucket_spec_with_caps selects dual-bucket with m_cross=4 on Apple10, 8 on Apple9, and None on T2/no_sg.
    let (e, n, k, rows) = (8usize, 64usize, 64usize, 32usize);
    let x = Array::from_slice(&vec![0.0f32; rows * k], &[rows, 1, k], Device::Cpu)?;
    let idx = Array::from_indices(&vec![0u32; rows], &[rows, 1], Device::Cpu)?;
    let raw = vec![0u8; e * n * (k / GgufFormat::Q4_0.block_elems()) * GgufFormat::Q4_0.block_bytes()];
    let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, n, k], Device::Cpu)?;
    let fast_y = x.try_fast_gather_gguf_matmul(&idx, &w)?;
    let (fp, fins) = fast_y.pending().ok_or_else(|| Error::Internal("pending fast gather".into()))?;
    {
        let _default_m5 = M5TensorOverrideGuard::with_flags(false, false);
        let s10 = bucket_spec_with_caps(fp, &fast_y, &fins, apple10, T1Thresholds::DEFAULT)?.unwrap();
        let s9 = bucket_spec_with_caps(fp, &fast_y, &fins, apple9, T1Thresholds::DEFAULT)?.unwrap();
        let s_nosg = bucket_spec_with_caps(fp, &fast_y, &fins, no_sg, T1Thresholds::DEFAULT)?.unwrap();
        assert_eq!(s10.dual.map(|d| d.m_cross), Some(4));
        assert_eq!(s9.dual.map(|d| d.m_cross), Some(8));
        assert!(s_nosg.dual.is_none());
    }
    let exact_y = x.try_gather_gguf_matmul(&idx, &w)?;
    let (ep, eins) = exact_y.pending().ok_or_else(|| Error::Internal("pending exact gather".into()))?;
    assert!(bucket_spec_with_caps(ep, &exact_y, &eins, apple10, T1Thresholds::DEFAULT)?.is_none());
    Ok(())
}

#[test]
fn cuda_gguf_dummy_slots_are_contiguous() {
    for (tiled, existing, expected) in [
        (false, &[0, 1, 2, 4, 5, 6][..], 7),
        (true, &[0, 1, 2, 4, 5, 7][..], 8),
    ] {
        let mut complete = existing.to_vec();
        complete.extend_from_slice(super::dispatch::cuda_gguf_dummy_slots(tiled));
        complete.sort_unstable();
        assert_eq!(complete, (0..expected).collect::<Vec<_>>());
    }
}
