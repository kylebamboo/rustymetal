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
/// `rows/E = 16 <= 64`) share one `bm = 16` `moe_bucket`: 1 `moe_bucket` + 1 `mm16_act` + 1 `mm16` = 3 dispatches.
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
    assert_eq!(used, 3, "mm16_act + mm16 down on one idx must share 1 moe_bucket (got {used})");
    Ok(())
}

/// Locks `t1_moe_gguf_mm16` (`bm == T1_MOE_MM16_BM == 16`, `rows <= E * 64`), `t1_moe_gguf_mm32`
/// (`bm == SMALL_TILE_M == 32`, `E * 64 < rows <= E * 256`), and `t1_moe_gguf_mm64`
/// (`bm == TILE_M == 64`, `rows > E * 256`) bucketed tile selection, plus `FastGatherGgufAct`
/// (`bm == 16`, `gx = [ceil(N/8), ceil(K/8), ceil(N/32), ceil(K/64)]`, lifted above `E * 4`).
#[test]
fn t1_moe_gguf_mm_tile_selection_matches_rows_per_expert_threshold() -> Result<()> {
    let cases: &[(GgufFormat, usize, usize, usize, usize, usize)] = &[
        // Ordinary K = 512, E = 2: rows=48 -> mm16 (<= E*64=128), rows=200 -> mm32 (<= E*256=512), rows=520 -> mm64
        (GgufFormat::Q5K, 2, 71, 512, 48, MatmulParams::T1_MOE_MM16_BM),
        (GgufFormat::Q5K, 2, 71, 512, 200, MatmulParams::SMALL_TILE_M),
        (GgufFormat::Q5K, 2, 71, 512, 520, MatmulParams::TILE_M),
        (GgufFormat::NVFP4, 2, 71, 512, 520, MatmulParams::TILE_M),
        (GgufFormat::Q2_0, 2, 71, 512, 520, MatmulParams::TILE_M),
        // Odd-K (K % 64 == 32), E = 3: rows=48 -> mm16 (<= E*64=192), rows=200 -> mm32 (<= E*256=768), rows=770 -> mm64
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
        let Some(spec) = bucket_spec(prim, &y, &inputs, true)? else {
            return Err(Error::Internal("expected bucketed MoE schedule".into()));
        };
        assert_eq!(spec.bm, want_bm, "fmt={fmt:?} E={e} N={n} K={k} rows={rows}");
        assert!(
            rows > e * FAST_GATHER_BUCKET_QMV_MAX_PER_EXPERT,
            "must select mm16/mm32/mm64, not bucket_qmv"
        );
        // Without simdgroup_f16_f32 and rows > E*4, FastGatherGgufMatmul falls back to T2 (bm=32|64, never 16).
        let Some(no_sg) = bucket_spec(prim, &y, &inputs, false)? else {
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
        let Some(spec) = bucket_spec(prim, &act, &inputs, true)? else {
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
            fast_act_schedule(rows, e, cap),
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
            let spec = bucket_spec(prim, &act, &inputs, cap)?;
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
