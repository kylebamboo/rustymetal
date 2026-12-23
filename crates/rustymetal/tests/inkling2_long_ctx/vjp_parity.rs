//! RelSinkAttention VJP T1 (T=1405 global overflow), T2 (multi-tile 0-ULP equivalence),
//! and T3 (clamped bucket 256-lane tree order) tests.

use super::*;
use rustymetal::inkling2::unfused_rel_sink_attention;

/// Helper: run `grad::vjp` of `try_rel_sink_attention` or `unfused_rel_sink_attention` and return
/// `(dQ, dK, dV, d_rel_table)` raw bit vectors.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_rel_sink_vjp_bits(
    dev: Device,
    dt: Dtype,
    use_fused: bool,
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    cap: usize,
    d: usize,
    offset: u32,
    window: u32,
    extent: usize,
    strided_kv: bool,
    q_raw: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    rt_raw: &[f32],
    cot_raw: &[f32],
) -> Result<Vec<Vec<u32>>> {
    let q = Array::from_slice(q_raw, &[b, h, tq, d], dev)?.try_astype(dt)?;
    let (k, v) = if strided_kv {
        let extra = 7usize;
        let big_cap = cap + extra;
        let mut kb = vec![1.25f32; b * hkv * big_cap * d];
        let mut vb = vec![-0.75f32; b * hkv * big_cap * d];
        for bi in 0..b {
            for hi in 0..hkv {
                for ti in 0..cap {
                    let src = ((bi * hkv + hi) * cap + ti) * d;
                    let dst = ((bi * hkv + hi) * big_cap + ti) * d;
                    kb[dst..dst + d].copy_from_slice(&k_raw[src..src + d]);
                    vb[dst..dst + d].copy_from_slice(&v_raw[src..src + d]);
                }
            }
        }
        let k_big = Array::from_slice(&kb, &[b, hkv, big_cap, d], dev)?.try_astype(dt)?;
        let v_big = Array::from_slice(&vb, &[b, hkv, big_cap, d], dev)?.try_astype(dt)?;
        (k_big.try_slice(2, 0, cap)?, v_big.try_slice(2, 0, cap)?)
    } else {
        (
            Array::from_slice(k_raw, &[b, hkv, cap, d], dev)?.try_astype(dt)?,
            Array::from_slice(v_raw, &[b, hkv, cap, d], dev)?.try_astype(dt)?,
        )
    };
    let rt = Array::from_slice(rt_raw, &[b, h, tq, extent + 1], dev)?;
    let cot = Array::from_slice(cot_raw, &[b, h, tq, d], dev)?.try_astype(dt)?;
    let (_, gs) = rustymetal::grad::vjp(
        |p| {
            let y = if use_fused {
                try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], tk, offset, window, extent)?
            } else {
                unfused_rel_sink_attention(
                    &p[0],
                    &p[1],
                    &p[2],
                    &p[3],
                    tk,
                    offset,
                    window,
                    extent as u32,
                )?
            };
            Ok(vec![y])
        },
        &[q, k, v, rt],
        &[cot],
    )?;
    gs.into_iter().map(|g| g.to_bits()).collect()
}

/// T1 (`T=1405` global overflow regression): pre-fix `Prim::GatherLast` VJP overflowed `2^32 - 1`
/// elements (`[4215000, 1025]`); chunked `rel_sink_attention_vjp` stays finite and 0-ULP GPU == CPU
/// with zero leaked storage.
#[test]
fn rel_sink_attention_vjp_t1405_global_overflow_regression() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();
    let (b, h, hkv, d, tq, tk, offset, window, extent) =
        (1usize, 24usize, 8usize, 16usize, 1405usize, 1405usize, 0u32, 0u32, 1024usize);
    let q_raw = synth_vals(b * h * tq * d, 14051, 0.4);
    let k_raw = synth_vals(b * hkv * tk * d, 14052, 0.4);
    let v_raw = synth_vals(b * hkv * tk * d, 14053, 0.4);
    let rt_raw = synth_vals(b * h * tq * (extent + 1), 14054, 0.3);
    let cot_raw = synth_vals(b * h * tq * d, 14055, 0.5);

    {
        let gpu_bits = run_rel_sink_vjp_bits(
            Device::Gpu,
            Dtype::F32,
            true,
            b,
            h,
            hkv,
            tq,
            tk,
            tk,
            d,
            offset,
            window,
            extent,
            false,
            &q_raw,
            &k_raw,
            &v_raw,
            &rt_raw,
            &cot_raw,
        )?;
        let cpu_bits = run_rel_sink_vjp_bits(
            Device::Cpu,
            Dtype::F32,
            true,
            b,
            h,
            hkv,
            tq,
            tk,
            tk,
            d,
            offset,
            window,
            extent,
            false,
            &q_raw,
            &k_raw,
            &v_raw,
            &rt_raw,
            &cot_raw,
        )?;
        assert_eq!(gpu_bits.len(), 4);
        let want_lens = [b * h * tq * d, b * hkv * tk * d, b * hkv * tk * d, b * h * tq * (extent + 1)];
        for (i, (gb, cb)) in gpu_bits.iter().zip(&cpu_bits).enumerate() {
            assert_eq!(gb.len(), want_lens[i], "T1 grad[{i}] len mismatch");
            assert!(
                gb.iter().all(|&bits| f32::from_bits(bits).is_finite()),
                "T1 grad[{i}] contains non-finite value"
            );
            assert!(
                gb.iter().any(|&bits| bits != 0),
                "T1 grad[{i}] unexpectedly all zeros"
            );
            assert_eq!(gb, cb, "T1 grad[{i}] GPU != CPU 0-ULP");
        }
    }
    alloc::clear_cache();
    assert_eq!(alloc::live_bytes(), 0, "T1 live_bytes leaked");
    assert_eq!(alloc::owned_bytes(), 0, "T1 owned_bytes leaked");
    assert_eq!(alloc::cached_bytes(), 0, "T1 cached_bytes leaked");
    Ok(())
}

fn bits_are_finite(bits: &[u32], dt: Dtype) -> bool {
    match dt {
        Dtype::F32 => bits.iter().all(|&b| f32::from_bits(b).is_finite()),
        Dtype::BF16 => bits.iter().all(|&b| f32::from_bits(b << 16).is_finite()),
        Dtype::F16 => bits.iter().all(|&b| (b & 0x7c00) != 0x7c00),
        _ => true,
    }
}

/// T2 (multi-tile 0-ULP equivalence & ragged tail NaN lock): `tq in {128, 129, 260, 300}`
/// (explicitly exercising `T = 300 -> 128 + 128 + 44` ragged tail tile) across SWA, global,
/// `tk != tq` (including `tq=300, tk=200` with non-zero tail cotangents on out-of-bounds /
/// fully-masked tail queries, plus empty trailing tiles), GQA (`h=4, hkv=2`) & MHA (`gq=1`),
/// F32 & BF16, and `cap > tk` head-strided KV stores: asserts finite outputs (zero `0 * -inf`
/// NaN leaks) and 0-ULP cross-tile `d_rel_table` / `dQ` / `dK` / `dV` bit equality
/// (`chunked GPU == unfused GPU == chunked CPU`).
#[test]
fn rel_sink_attention_vjp_multitile_zero_ulp_equivalence() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    struct Case {
        name: &'static str,
        b: usize,
        h: usize,
        hkv: usize,
        tq: usize,
        tk: usize,
        cap: usize,
        d: usize,
        offset: u32,
        window: u32,
        extent: usize,
        strided_kv: bool,
    }
    let cases = [
        // (a) SWA across 256-lane boundary, tq=128 (single tile), tq=129 (2 tiles), tq=300 (128+128+44)
        Case { name: "swa_128_gqa", b: 1, h: 4, hkv: 2, tq: 128, tk: 300, cap: 337, d: 16, offset: 294, window: 29, extent: 29, strided_kv: true },
        Case { name: "swa_129_gqa", b: 1, h: 4, hkv: 2, tq: 129, tk: 300, cap: 337, d: 16, offset: 294, window: 29, extent: 29, strided_kv: false },
        Case { name: "swa_300_mha", b: 1, h: 2, hkv: 2, tq: 300, tk: 300, cap: 320, d: 16, offset: 294, window: 29, extent: 29, strided_kv: true },
        // (b) Global with offset > 0 and clamped bucket active, including T=300 -> 128+128+44 ragged tail
        Case { name: "global_129_gqa", b: 1, h: 4, hkv: 2, tq: 129, tk: 179, cap: 200, d: 16, offset: 50, window: 0, extent: 64, strided_kv: true },
        Case { name: "global_260_gqa", b: 1, h: 4, hkv: 2, tq: 260, tk: 310, cap: 340, d: 16, offset: 50, window: 0, extent: 64, strided_kv: false },
        Case { name: "global_300_gqa", b: 1, h: 4, hkv: 2, tq: 300, tk: 300, cap: 320, d: 16, offset: 50, window: 0, extent: 64, strided_kv: true },
        // (c) tk != tq both ways: explicit tq=300, tk=200 (128+128+44) with non-zero tail cotangents
        //     where SWA tail queries q>=229 (tile 1 tail + entire ragged tile 2) are fully `-inf`
        //     masked inside non-empty `sub_tk=200` tiles (zero `0 * -inf` NaN leak), plus empty tiles.
        Case { name: "swa_300_200_ragged_tail_masked", b: 1, h: 4, hkv: 2, tq: 300, tk: 200, cap: 224, d: 16, offset: 0, window: 29, extent: 29, strided_kv: true },
        Case { name: "global_300_200_ragged_tail", b: 1, h: 4, hkv: 2, tq: 300, tk: 200, cap: 224, d: 16, offset: 0, window: 0, extent: 64, strided_kv: false },
        Case { name: "swa_empty_trailing_tiles", b: 1, h: 4, hkv: 2, tq: 300, tk: 100, cap: 128, d: 16, offset: 200, window: 29, extent: 29, strided_kv: true },
        Case { name: "global_tk_lt_tq", b: 2, h: 2, hkv: 2, tq: 260, tk: 10, cap: 20, d: 16, offset: 0, window: 0, extent: 8, strided_kv: false },
        Case { name: "global_tk_gt_tq", b: 1, h: 4, hkv: 2, tq: 129, tk: 300, cap: 320, d: 16, offset: 0, window: 0, extent: 64, strided_kv: false },
    ];

    for (ci, c) in cases.iter().enumerate() {
        let seed = 20_000 + (ci as u64) * 100;
        let q_raw = synth_vals(c.b * c.h * c.tq * c.d, seed + 1, 0.7);
        let k_raw = synth_vals(c.b * c.hkv * c.cap * c.d, seed + 2, 0.7);
        let v_raw = synth_vals(c.b * c.hkv * c.cap * c.d, seed + 3, 0.7);
        let rt_raw = synth_vals(c.b * c.h * c.tq * (c.extent + 1), seed + 4, 0.6);
        let mut cot_raw = synth_vals(c.b * c.h * c.tq * c.d, seed + 5, 0.5);
        // Guarantee strictly non-zero tail cotangents on out-of-bounds / ragged tail queries.
        if c.tq > c.tk {
            for bi in 0..c.b {
                for hi in 0..c.h {
                    for qi in c.tk..c.tq {
                        let row = ((bi * c.h + hi) * c.tq + qi) * c.d;
                        for dd in 0..c.d {
                            if cot_raw[row + dd].abs() < 1e-2 {
                                cot_raw[row + dd] = 0.25;
                            }
                        }
                    }
                }
            }
        }

        for dt in [Dtype::F32, Dtype::BF16] {
            let g_chunked = run_rel_sink_vjp_bits(
                Device::Gpu, dt, true, c.b, c.h, c.hkv, c.tq, c.tk, c.cap, c.d, c.offset, c.window,
                c.extent, c.strided_kv, &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
            )?;
            let g_unfused = run_rel_sink_vjp_bits(
                Device::Gpu, dt, false, c.b, c.h, c.hkv, c.tq, c.tk, c.cap, c.d, c.offset, c.window,
                c.extent, c.strided_kv, &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
            )?;
            let c_chunked = run_rel_sink_vjp_bits(
                Device::Cpu, dt, true, c.b, c.h, c.hkv, c.tq, c.tk, c.cap, c.d, c.offset, c.window,
                c.extent, c.strided_kv, &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
            )?;
            for idx in 0..4 {
                let out_dt = if idx == 3 { Dtype::F32 } else { dt };
                assert!(
                    bits_are_finite(&g_chunked[idx], out_dt),
                    "T2 {} ({dt:?}) grad[{idx}] contains non-finite value (NaN/Inf)",
                    c.name
                );
                assert_eq!(
                    g_chunked[idx], g_unfused[idx],
                    "T2 {} ({dt:?}) grad[{idx}] chunked GPU != unfused GPU",
                    c.name
                );
                assert_eq!(
                    g_chunked[idx], c_chunked[idx],
                    "T2 {} ({dt:?}) grad[{idx}] chunked GPU != chunked CPU",
                    c.name
                );
            }
            // Lock non-vacuous cross-tile `d_rel_table` across all 3 tiles (128 + 128 + 44)
            // for global T=300 cases (both unique and clamped bucket `extent`).
            if c.name == "global_300_gqa" || c.name == "global_300_200_ragged_tail" {
                let rt_w = c.extent + 1;
                for (tile_idx, range) in [(0usize, 0usize..128usize), (1, 128..256), (2, 256..300)] {
                    let any_nz = range.clone().any(|qi| {
                        let base = qi * rt_w;
                        g_chunked[3][base..base + rt_w].iter().any(|&b| b != 0)
                    });
                    assert!(
                        any_nz,
                        "T2 {} ({dt:?}) d_rel_table tile {tile_idx} ({range:?}) unexpectedly all zeros",
                        c.name
                    );
                }
            }
            // For `swa_300_200_ragged_tail_masked`, tail queries q in 229..300 have every key
            // masked (`-inf`) inside non-empty `sub_tk=200` tiles: assert exact `+0.0` (zero NaN).
            if c.name == "swa_300_200_ragged_tail_masked" {
                let rt_w = c.extent + 1;
                for hi in 0..c.h {
                    for qi in 229..c.tq {
                        let q_base = (hi * c.tq + qi) * c.d;
                        assert!(
                            g_chunked[0][q_base..q_base + c.d].iter().all(|&b| b == 0),
                            "T2 {} ({dt:?}) masked tail dQ h={hi} q={qi} not +0.0",
                            c.name
                        );
                        let rt_base = (hi * c.tq + qi) * rt_w;
                        assert!(
                            g_chunked[3][rt_base..rt_base + rt_w].iter().all(|&b| b == 0),
                            "T2 {} ({dt:?}) masked tail d_rel_table h={hi} q={qi} not +0.0",
                            c.name
                        );
                    }
                }
            }
            // Verify padded `[tk..cap)` tail in dK/dV is exact `+0.0`.
            if c.cap > c.tk {
                for gkv_idx in [1usize, 2usize] {
                    for bi in 0..c.b {
                        for hi in 0..c.hkv {
                            for ti in c.tk..c.cap {
                                let base = ((bi * c.hkv + hi) * c.cap + ti) * c.d;
                                for dd in 0..c.d {
                                    assert_eq!(
                                        g_chunked[gkv_idx][base + dd], 0,
                                        "T2 {} ({dt:?}) grad[{gkv_idx}] pad slot {ti} non-zero",
                                        c.name
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// T3 (clamped bucket order): direct `vjp` of `rt.try_gather_last(idx)` with `sub_tk >= 3` (incl.
/// `sub_tk = 300` crossing the 256-lane tree) and all `idx == extent`: full-`sub_tk` masked
/// `sum_axes(-1)` bits match legacy `Prim::GatherLast` VJP (`grad.rs:366-374`) 0-ULP on GPU & CPU.
#[test]
fn rel_sink_attention_vjp_clamped_bucket_tree_order() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (b, h, sq, ext) = (1usize, 3usize, 4usize, 16usize);
    for sub_tk in [3usize, 5usize, 300usize] {
        let rt_raw = synth_vals(b * h * sq * (ext + 1), 30_000 + sub_tk as u64, 0.5);
        let ds_raw = synth_vals(b * h * sq * sub_tk, 31_000 + sub_tk as u64, 1.3);
        let idx_all_ext = vec![ext as u32; b * h * sq * sub_tk];

        for dev in [Device::Gpu, Device::Cpu] {
            let rt = Array::from_slice(&rt_raw, &[b, h, sq, ext + 1], dev)?;
            let idx = Array::from_indices(&idx_all_ext, &[b, h, sq, sub_tk], dev)?;
            let ds = Array::from_slice(&ds_raw, &[b, h, sq, sub_tk], dev)?;
            let (_, legacy) = rustymetal::grad::vjp(
                |p| Ok(vec![p[0].try_gather_last(&idx)?]),
                &[rt],
                std::slice::from_ref(&ds),
            )?;
            let legacy_ext_bits = legacy[0].try_slice(-1, ext, ext + 1)?.to_bits()?;

            // Full-`sub_tk` masked sum (exact 256-lane tree) + `+0.0`.
            let zero = Array::scalar(0.0, dev)?;
            let ones = Array::from_indices(&vec![1u32; b * h * sq * sub_tk], &[b, h, sq, sub_tk], dev)?;
            let masked_ext_bits = Array::try_where(&ones, &ds, &zero)?
                .try_sum_axes(&[-1], true)?
                .try_binary(&zero, BinaryOp::Add)?
                .to_bits()?;
            assert_eq!(
                masked_ext_bits, legacy_ext_bits,
                "T3 clamped bucket order mismatch (sub_tk={sub_tk}, dev={dev:?})"
            );
        }
    }
    Ok(())
}
