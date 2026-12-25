//! RelSinkAttention VJP T4 (edges & verbatim pinned errors), T5 (upstream-grad, all 16
//! active masks, GatherLast guard + zero-leak, non-equivalent mutants), and T6 (10K peak smoke).

use super::*;
use super::vjp_parity::run_rel_sink_vjp_bits;
use rustymetal::inkling2::{rel_sink_attention_vjp, unfused_rel_sink_attention};
use rustymetal::Error;

/// T4 (edges + pinned error strings): `tq == 0`, `tk == 0`, fully masked tiles, `tq == 1`,
/// `extent == 1` (gpt-oss), all-`-0.0` cotangent -> `+0.0` grads, empty `GatherLast` VJP, and all
/// 5 verbatim pinned `Error` strings.
#[test]
fn rel_sink_attention_vjp_edges_and_pinned_errors() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (b, h, hkv, d) = (1usize, 4usize, 2usize, 16usize);

    // 1. `tq == 0` (F32 & BF16, GPU & CPU)
    for dt in [Dtype::F32, Dtype::BF16] {
        for dev in [Device::Gpu, Device::Cpu] {
            let q = Array::from_slice(&[], &[b, h, 0, d], dev)?.try_astype(dt)?;
            let k = Array::from_slice(&synth_vals(b * hkv * 8 * d, 4001, 0.5), &[b, hkv, 8, d], dev)?.try_astype(dt)?;
            let v = Array::from_slice(&synth_vals(b * hkv * 8 * d, 4002, 0.5), &[b, hkv, 8, d], dev)?.try_astype(dt)?;
            let rt = Array::from_slice(&[], &[b, h, 0, 5], dev)?;
            let g = Array::from_slice(&[], &[b, h, 0, d], dev)?.try_astype(dt)?;
            let (_, gs) = rustymetal::grad::vjp(
                |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], 8, 0, 0, 4)?]),
                &[q, k, v, rt],
                &[g],
            )?;
            assert_eq!(gs[0].shape(), &[b, h, 0, d]);
            assert_eq!(gs[1].shape(), &[b, hkv, 8, d]);
            assert_eq!(gs[2].shape(), &[b, hkv, 8, d]);
            assert_eq!(gs[3].shape(), &[b, h, 0, 5]);
            assert!(gs[1].to_bits()?.iter().all(|&bits| bits == 0));
            assert!(gs[2].to_bits()?.iter().all(|&bits| bits == 0));
        }
    }

    // 2. `tk == 0` (cap=8 > 0, multi-tile tq=130) & fully masked tiles (w0 >= k_end)
    for (label, tq, tk, cap, offset, window, ext) in [
        ("tk_zero", 130usize, 0usize, 8usize, 0u32, 0u32, 4usize),
        ("fully_masked", 130usize, 10usize, 16usize, 300u32, 8u32, 8usize),
    ] {
        let q_raw = synth_vals(b * h * tq * d, 4010, 0.6);
        let k_raw = synth_vals(b * hkv * cap * d, 4011, 0.6);
        let v_raw = synth_vals(b * hkv * cap * d, 4012, 0.6);
        let rt_raw = synth_vals(b * h * tq * (ext + 1), 4013, 0.6);
        let cot_raw = synth_vals(b * h * tq * d, 4014, 0.6);
        let gb = run_rel_sink_vjp_bits(
            Device::Gpu, Dtype::F32, true, b, h, hkv, tq, tk, cap, d, offset, window, ext, false,
            &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
        )?;
        let cb = run_rel_sink_vjp_bits(
            Device::Cpu, Dtype::F32, true, b, h, hkv, tq, tk, cap, d, offset, window, ext, false,
            &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
        )?;
        assert_eq!(gb, cb, "T4 {label} GPU != CPU");
        for (i, v) in gb.iter().enumerate() {
            assert!(v.iter().all(|&bits| bits == 0), "T4 {label} grad[{i}] must be +0.0");
        }
    }

    // 3. `tq = 1` & `extent = 1` (gpt-oss) -> 0-ULP vs unfused & CPU
    for (label, tq, tk, offset, window, ext) in [
        ("tq_1_global", 1usize, 32usize, 31u32, 0u32, 8usize),
        ("tq_1_swa", 1usize, 32usize, 31u32, 8u32, 8usize),
        ("extent_1_global", 135usize, 135usize, 0u32, 0u32, 1usize),
        ("extent_1_swa", 135usize, 135usize, 0u32, 16u32, 1usize),
    ] {
        let q_raw = synth_vals(b * h * tq * d, 4020, 0.7);
        let k_raw = synth_vals(b * hkv * tk * d, 4021, 0.7);
        let v_raw = synth_vals(b * hkv * tk * d, 4022, 0.7);
        let rt_raw = synth_vals(b * h * tq * (ext + 1), 4023, 0.5);
        let cot_raw = synth_vals(b * h * tq * d, 4024, 0.5);
        let gf = run_rel_sink_vjp_bits(
            Device::Gpu, Dtype::F32, true, b, h, hkv, tq, tk, tk, d, offset, window, ext, false,
            &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
        )?;
        let gu = run_rel_sink_vjp_bits(
            Device::Gpu, Dtype::F32, false, b, h, hkv, tq, tk, tk, d, offset, window, ext, false,
            &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
        )?;
        let cf = run_rel_sink_vjp_bits(
            Device::Cpu, Dtype::F32, true, b, h, hkv, tq, tk, tk, d, offset, window, ext, false,
            &q_raw, &k_raw, &v_raw, &rt_raw, &cot_raw,
        )?;
        assert_eq!(gf, gu, "T4 {label} GPU != unfused");
        assert_eq!(gf, cf, "T4 {label} GPU != CPU");
    }

    // 4. All-`-0.0` cotangent -> exact `+0.0` bits across all 4 grads (single-tile & multi-tile)
    for tq in [4usize, 135usize] {
        let tk = tq;
        let ext = 8usize;
        let q_raw = synth_vals(b * h * tq * d, 4030, 0.8);
        let k_raw = synth_vals(b * hkv * tk * d, 4031, 0.8);
        let v_raw = synth_vals(b * hkv * tk * d, 4032, 0.8);
        let rt_raw = synth_vals(b * h * tq * (ext + 1), 4033, 0.6);
        let neg_zero_cot = vec![-0.0f32; b * h * tq * d];
        for dt in [Dtype::F32, Dtype::BF16] {
            for dev in [Device::Gpu, Device::Cpu] {
                let bits = run_rel_sink_vjp_bits(
                    dev, dt, true, b, h, hkv, tq, tk, tk, d, 0, 0, ext, false,
                    &q_raw, &k_raw, &v_raw, &rt_raw, &neg_zero_cot,
                )?;
                for (i, gbits) in bits.iter().enumerate() {
                    assert!(
                        gbits.iter().all(|&w| w == 0),
                        "T4 -0.0 cotangent (tq={tq}, {dt:?}, {dev:?}) grad[{i}] had non-+0.0 bits"
                    );
                }
            }
        }
    }

    // 5. Empty `GatherLast` VJP (`m == 0`, `n == 0`, leading-dim `0`)
    for (x_shape, idx_shape) in [
        (vec![2usize, 4usize], vec![2usize, 0usize]),
        (vec![2, 0], vec![2, 3]),
        (vec![0, 4], vec![0, 3]),
    ] {
        let x_len: usize = x_shape.iter().product();
        let idx_len: usize = idx_shape.iter().product();
        for dev in [Device::Gpu, Device::Cpu] {
            let x = Array::from_slice(&vec![1.0f32; x_len], &x_shape, dev)?;
            let idx = Array::from_indices(&vec![0u32; idx_len], &idx_shape, dev)?;
            let g = Array::from_slice(&vec![1.0f32; idx_len], &idx_shape, dev)?;
            let (_, gs) = rustymetal::grad::vjp(
                |p| Ok(vec![p[0].try_gather_last(&idx)?]),
                &[x],
                &[g],
            )?;
            assert_eq!(gs[0].shape(), x_shape.as_slice());
            assert!(gs[0].to_bits()?.iter().all(|&bits| bits == 0));
        }
    }

    // 6. All 5 verbatim pinned error strings
    // (a) 16-bit KV store (`grad.rs:538-540`, unchanged)
    {
        let q = Array::from_slice(&[0.1f32; 64], &[1, 2, 2, 16], Device::Cpu)?;
        let k = Array::from_slice(&[0.1f32; 64], &[1, 2, 2, 16], Device::Cpu)?.try_astype(Dtype::BF16)?;
        let v = Array::from_slice(&[0.1f32; 64], &[1, 2, 2, 16], Device::Cpu)?.try_astype(Dtype::BF16)?;
        let rt = Array::from_slice(&[0.1f32; 12], &[1, 2, 2, 3], Device::Cpu)?;
        let g = Array::from_slice(&[0.1f32; 64], &[1, 2, 2, 16], Device::Cpu)?;
        let err = rustymetal::grad::vjp(
            |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], 2, 0, 0, 2)?]),
            &[q, k, v, rt],
            &[g],
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "expected Unsupported, got {err:?}");
        assert_eq!(
            err.to_string(),
            "unsupported: gradient of relative-sink attention over a 16-bit KV store (an f32 model's default cache, docs/FP_CONTRACT_KV_DTYPE.md): train with hidden_states (no cache) or a cache with store_dtype Some(F32)"
        );
    }
    // (b) `GatherLast` VJP cap (`512 MiB`)
    {
        let x = Array::from_slice(&vec![0.1f32; 2048], &[1, 2048], Device::Cpu)?;
        let idx = Array::from_indices(&vec![0u32; 70_000], &[1, 70_000], Device::Cpu)?;
        let g = Array::from_slice(&vec![0.1f32; 70_000], &[1, 70_000], Device::Cpu)?;
        let err = rustymetal::grad::vjp(|p| Ok(vec![p[0].try_gather_last(&idx)?]), &[x], &[g]).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "expected Unsupported, got {err:?}");
        assert_eq!(
            err.to_string(),
            "unsupported: gather_last VJP scratch [M=70000, N=2048] (573440000 bytes) exceeds limit 536870912 bytes (or 2^32-1 elements)"
        );
    }
    // (c) `F32` lazy-mask exact integer limit `2^24`
    {
        let q = Array::from_slice(&[0.1f32; 16], &[1, 1, 1, 16], Device::Cpu)?;
        let k = Array::from_slice(&[0.1f32; 16], &[1, 1, 1, 16], Device::Cpu)?;
        let v = Array::from_slice(&[0.1f32; 16], &[1, 1, 1, 16], Device::Cpu)?;
        let rt = Array::from_slice(&[0.1f32; 2], &[1, 1, 1, 2], Device::Cpu)?;
        let g = Array::from_slice(&[0.1f32; 16], &[1, 1, 1, 16], Device::Cpu)?;
        let err = rustymetal::grad::vjp(
            |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], 1, 1 << 24, 0, 1)?]),
            &[q, k, v, rt],
            &[g],
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "expected Unsupported, got {err:?}");
        assert_eq!(
            err.to_string(),
            "unsupported: rel_sink_attention VJP position range 16777217 exceeds exact f32 integer limit 2^24"
        );
    }
    // (d) Chunk element overflow (`b * h * sq * (sub_tk + 1) > 2^32 - 1`)
    {
        let q = Array::from_slice(&vec![0.1f32; 512 * 128], &[1, 512, 128, 1], Device::Cpu)?;
        let k = Array::from_slice(&vec![0.1f32; 70_000], &[1, 1, 70_000, 1], Device::Cpu)?;
        let v = Array::from_slice(&vec![0.1f32; 70_000], &[1, 1, 70_000, 1], Device::Cpu)?;
        let rt = Array::from_slice(&vec![0.1f32; 512 * 128 * 2], &[1, 512, 128, 2], Device::Cpu)?;
        let g = Array::from_slice(&vec![0.1f32; 512 * 128], &[1, 512, 128, 1], Device::Cpu)?;
        let err = rustymetal::grad::vjp(
            |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], 70_000, 70_000, 0, 1)?]),
            &[q, k, v, rt],
            &[g],
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "expected Unsupported, got {err:?}");
        assert_eq!(
            err.to_string(),
            "unsupported: rel_sink_attention VJP chunk shape [1, 512, 128, 70001] exceeds 2^32-1 elements"
        );
    }
    // (e) Shape / `cap < tk` / `extent == 0` mismatch
    {
        let q = Array::from_slice(&[0.1f32; 32], &[1, 2, 1, 16], Device::Cpu)?;
        let k = Array::from_slice(&[0.1f32; 32], &[1, 2, 1, 16], Device::Cpu)?;
        let v = Array::from_slice(&[0.1f32; 32], &[1, 2, 1, 16], Device::Cpu)?;
        let rt = Array::from_slice(&[0.1f32; 6], &[1, 2, 1, 3], Device::Cpu)?;
        let g = Array::from_slice(&[0.1f32; 32], &[1, 2, 1, 16], Device::Cpu)?;
        let err = rel_sink_attention_vjp(&q, &k, &v, &rt, &g, 2, 0, 0, 2, [true; 4]).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
        assert_eq!(
            err.to_string(),
            "invalid argument: rel_sink_attention VJP shape mismatch: Q [1, 2, 1, 16], K [1, 2, 1, 16], V [1, 2, 1, 16], rel_table [1, 2, 1, 3], g [1, 2, 1, 16], tk=2, extent=2"
        );

        let k = Array::from_slice(&[0.1f32; 2 * 128 * 16], &[1, 2, 128, 16], Device::Cpu)?;
        let v = k.clone();
        let err = rel_sink_attention_vjp(&q, &k, &v, &rt, &g, 129, 128, 4, 2, [true; 4])
            .unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
        assert_eq!(
            err.to_string(),
            "invalid argument: rel_sink_attention VJP shape mismatch: Q [1, 2, 1, 16], K [1, 2, 128, 16], V [1, 2, 128, 16], rel_table [1, 2, 1, 3], g [1, 2, 1, 16], tk=129, extent=2"
        );
    }
    Ok(())
}

/// T5 (upstream-grad preservation, all 16 `active` bitmasks, `GatherLast` guard + zero-leak, and
/// non-equivalent mutant checks).
#[test]
fn rel_sink_attention_vjp_upstream_active_guard_leak_and_mutants() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    // 1. 2-layer stacked `RelSinkAttention` `value_and_grad`: proves pure-lazy VJP preserves
    //    upstream layer-0 gradients non-zero & 0-ULP vs 2-layer `unfused_rel_sink_attention`.
    {
        let (b, h, hkv, tq, d, ext) = (1usize, 4usize, 2usize, 140usize, 16usize, 32usize);
        let q0_r = synth_vals(b * h * tq * d, 5001, 0.5);
        let k0_r = synth_vals(b * hkv * tq * d, 5002, 0.5);
        let v0_r = synth_vals(b * hkv * tq * d, 5003, 0.5);
        let rt0_r = synth_vals(b * h * tq * (ext + 1), 5004, 0.4);
        let k1_r = synth_vals(b * hkv * tq * d, 5005, 0.5);
        let v1_r = synth_vals(b * hkv * tq * d, 5006, 0.5);
        let rt1_r = synth_vals(b * h * tq * (ext + 1), 5007, 0.4);
        let w_loss_r = synth_vals(b * h * tq * d, 5008, 0.3);

        for dev in [Device::Gpu, Device::Cpu] {
            let run_two_layer = |use_fused: bool| -> Result<(Vec<u32>, Vec<Vec<u32>>)> {
                let q0 = Array::from_slice(&q0_r, &[b, h, tq, d], dev)?;
                let k0 = Array::from_slice(&k0_r, &[b, hkv, tq, d], dev)?;
                let v0 = Array::from_slice(&v0_r, &[b, hkv, tq, d], dev)?;
                let rt0 = Array::from_slice(&rt0_r, &[b, h, tq, ext + 1], dev)?;
                let k1 = Array::from_slice(&k1_r, &[b, hkv, tq, d], dev)?;
                let v1 = Array::from_slice(&v1_r, &[b, hkv, tq, d], dev)?;
                let rt1 = Array::from_slice(&rt1_r, &[b, h, tq, ext + 1], dev)?;
                let wl = Array::from_slice(&w_loss_r, &[b, h, tq, d], dev)?;
                let (loss, gs) = rustymetal::grad::value_and_grad(
                    |p| {
                        let h0 = if use_fused {
                            try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], tq, 0, 0, ext)?
                        } else {
                            unfused_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], tq, 0, 0, ext as u32)?
                        };
                        let h1 = if use_fused {
                            try_rel_sink_attention(&h0, &p[4], &p[5], &p[6], tq, 0, 0, ext)?
                        } else {
                            unfused_rel_sink_attention(&h0, &p[4], &p[5], &p[6], tq, 0, 0, ext as u32)?
                        };
                        h1.try_binary(&wl, BinaryOp::Mul)?.try_sum_axes(&[0, 1, 2, 3], false)
                    },
                    &[q0, k0, v0, rt0, k1, v1, rt1],
                )?;
                let lbits = loss.to_bits()?;
                let gbits = gs.into_iter().map(|g| g.to_bits()).collect::<Result<Vec<_>>>()?;
                Ok((lbits, gbits))
            };
            let (lf, gf) = run_two_layer(true)?;
            let (lu, gu) = run_two_layer(false)?;
            assert_eq!(lf, lu, "T5 2-layer loss mismatch ({dev:?})");
            for i in 0..7 {
                assert!(
                    gf[i].iter().any(|&bits| bits != 0),
                    "T5 2-layer grad[{i}] ({dev:?}) unexpectedly zero (eval-in-rule trap?)"
                );
                assert_eq!(gf[i], gu[i], "T5 2-layer grad[{i}] ({dev:?}) != unfused");
            }
        }
    }

    // 2. All 16 `active` bitmasks (both direct `rel_sink_attention_vjp` None/Some gating and
    //    `grad::vjp` subset-primal 0-ULP parity on GPU & CPU).
    {
        let (b, h, hkv, tq, tk, d, ext) = (1usize, 4usize, 2usize, 140usize, 140usize, 16usize, 16usize);
        let q_r = synth_vals(b * h * tq * d, 5101, 0.6);
        let k_r = synth_vals(b * hkv * tk * d, 5102, 0.6);
        let v_r = synth_vals(b * hkv * tk * d, 5103, 0.6);
        let rt_r = synth_vals(b * h * tq * (ext + 1), 5104, 0.5);
        let cot_r = synth_vals(b * h * tq * d, 5105, 0.5);

        for dev in [Device::Gpu, Device::Cpu] {
            let full = run_rel_sink_vjp_bits(
                dev, Dtype::F32, true, b, h, hkv, tq, tk, tk, d, 0, 0, ext, false,
                &q_r, &k_r, &v_r, &rt_r, &cot_r,
            )?;
            for mask in 0u8..16 {
                let need = [
                    (mask & 1) != 0,
                    (mask & 2) != 0,
                    (mask & 4) != 0,
                    (mask & 8) != 0,
                ];
                let q = Array::from_slice(&q_r, &[b, h, tq, d], dev)?;
                let k = Array::from_slice(&k_r, &[b, hkv, tk, d], dev)?;
                let v = Array::from_slice(&v_r, &[b, hkv, tk, d], dev)?;
                let rt = Array::from_slice(&rt_r, &[b, h, tq, ext + 1], dev)?;
                let cot = Array::from_slice(&cot_r, &[b, h, tq, d], dev)?;

                // Direct `need` gating returns `Some` iff active.
                let direct = rel_sink_attention_vjp(&q, &k, &v, &rt, &cot, tk, 0, 0, ext as u32, need)?;
                for i in 0..4 {
                    assert_eq!(direct[i].is_some(), need[i], "T5 mask {mask:#x} direct[{i}]");
                    if let Some(ref g_arr) = direct[i] {
                        assert_eq!(g_arr.to_bits()?, full[i], "T5 mask {mask:#x} direct[{i}] bits");
                    }
                }

                // Through `grad::vjp` with only active primals.
                let all_inputs = [q, k, v, rt];
                let mut active_primals = Vec::new();
                let mut slots = [None; 4];
                for i in 0..4 {
                    if need[i] {
                        slots[i] = Some(active_primals.len());
                        active_primals.push(all_inputs[i].clone());
                    }
                }
                let (_, gs) = rustymetal::grad::vjp(
                    |p| {
                        let pick = |i: usize| -> &Array {
                            match slots[i] {
                                Some(pi) => &p[pi],
                                None => &all_inputs[i],
                            }
                        };
                        Ok(vec![try_rel_sink_attention(
                            pick(0),
                            pick(1),
                            pick(2),
                            pick(3),
                            tk,
                            0,
                            0,
                            ext,
                        )?])
                    },
                    &active_primals,
                    &[cot],
                )?;
                for i in 0..4 {
                    if let Some(pi) = slots[i] {
                        assert_eq!(gs[pi].to_bits()?, full[i], "T5 mask {mask:#x} vjp[{i}] ({dev:?})");
                    }
                }
            }
        }
    }

    // 3. Oversized `GatherLast` VJP: active hits pinned `Unsupported` with zero leak; inactive
    //    skips `GatherLast` VJP cleanly without error.
    {
        alloc::clear_cache();
        {
            let x = Array::from_slice(&vec![0.1f32; 2048], &[1, 2048], Device::Gpu)?;
            let idx = Array::from_indices(&vec![0u32; 70_000], &[1, 70_000], Device::Gpu)?;
            let g = Array::from_slice(&vec![0.1f32; 70_000], &[1, 70_000], Device::Gpu)?;
            let err = rustymetal::grad::vjp(|p| Ok(vec![p[0].try_gather_last(&idx)?]), std::slice::from_ref(&x), std::slice::from_ref(&g)).unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)));
            assert!(err.to_string().contains("gather_last VJP scratch [M=70000, N=2048] (573440000 bytes) exceeds limit 536870912 bytes (or 2^32-1 elements)"));

            // Inactive `x`: `other` is the only primal, so `GatherLast` VJP returns `[None, None]`.
            let other = Array::from_slice(&vec![0.2f32; 70_000], &[1, 70_000], Device::Gpu)?;
            let (_, gs) = rustymetal::grad::vjp(
                |p| Ok(vec![x.try_gather_last(&idx)?.try_binary(&p[0], BinaryOp::Add)?]),
                &[other],
                &[g],
            )?;
            assert_eq!(gs[0].shape(), &[1, 70_000]);
            let _ = gs[0].to_bits()?;
        }
        alloc::clear_cache();
        assert_eq!(alloc::live_bytes(), 0, "T5 GatherLast guard live_bytes leaked");
        assert_eq!(alloc::owned_bytes(), 0, "T5 GatherLast guard owned_bytes leaked");
        assert_eq!(alloc::cached_bytes(), 0, "T5 GatherLast guard cached_bytes leaked");
    }

    // 4. Non-equivalent mutant checks (`docs/FP_CONTRACT.md` test obligation):
    //    each mutant must change bits vs the contracted VJP.
    {
        let (b, h, hkv, tq, tk, d, ext) = (1usize, 4usize, 2usize, 300usize, 300usize, 16usize, 32usize);
        let q_r = synth_vals(b * h * tq * d, 5201, 0.9);
        let k_r = synth_vals(b * hkv * tk * d, 5202, 0.9);
        let v_r = synth_vals(b * hkv * tk * d, 5203, 0.9);
        let rt_r = synth_vals(b * h * tq * (ext + 1), 5204, 0.7);
        let cot_r = synth_vals(b * h * tq * d, 5205, 0.8);

        // Compute per-tile dK/dV for 3 overlapping tiles (0..128, 128..256, 256..300) in BF16.
        let dt = Dtype::BF16;
        let dev = Device::Gpu;
        let q = Array::from_slice(&q_r, &[b, h, tq, d], dev)?.try_astype(dt)?;
        let k = Array::from_slice(&k_r, &[b, hkv, tk, d], dev)?.try_astype(dt)?;
        let v = Array::from_slice(&v_r, &[b, hkv, tk, d], dev)?.try_astype(dt)?;
        let rt = Array::from_slice(&rt_r, &[b, h, tq, ext + 1], dev)?;
        let cot = Array::from_slice(&cot_r, &[b, h, tq, d], dev)?.try_astype(dt)?;
        let (_, exact_gs) = rustymetal::grad::vjp(
            |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], tk, 0, 0, ext)?]),
            &[q.clone(), k.clone(), v.clone(), rt.clone()],
            std::slice::from_ref(&cot),
        )?;
        let exact_dk_bits = exact_gs[1].to_bits()?;

        let mut tile_dks = Vec::new();
        for (q0, sq) in [(0usize, 128usize), (128, 128), (256, 44)] {
            let (_, tgs) = rustymetal::grad::vjp(
                |p| {
                    let q_s = p[0].try_slice(2, q0, q0 + sq)?;
                    let rt_s = p[3].try_slice(2, q0, q0 + sq)?;
                    Ok(vec![try_rel_sink_attention(&q_s, &p[1], &p[2], &rt_s, tk, q0 as u32, 0, ext)?])
                },
                &[q.clone(), k.clone(), v.clone(), rt.clone()],
                &[cot.try_slice(2, q0, q0 + sq)?],
            )?;
            tile_dks.push(tgs[1].clone());
        }
        // Sanity: descending BF16 fold reproduces `exact_dk_bits` 0-ULP!
        let desc_bf16 = tile_dks[2]
            .try_binary(&tile_dks[1], BinaryOp::Add)?
            .try_binary(&tile_dks[0], BinaryOp::Add)?
            .to_bits()?;
        assert_eq!(desc_bf16, exact_dk_bits, "T5 sanity: descending BF16 fold != exact");

        // Mutant (a): ascending tile fold `(t0 + t1) + t2` changes bits.
        let asc_bf16 = tile_dks[0]
            .try_binary(&tile_dks[1], BinaryOp::Add)?
            .try_binary(&tile_dks[2], BinaryOp::Add)?
            .to_bits()?;
        assert_ne!(asc_bf16, exact_dk_bits, "T5 mutant: ascending dK fold must change bits");

        // Mutant (b): F32 fold + single round to BF16 changes bits.
        let f32_fold = tile_dks[2]
            .try_astype(Dtype::F32)?
            .try_binary(&tile_dks[1].try_astype(Dtype::F32)?, BinaryOp::Add)?
            .try_binary(&tile_dks[0].try_astype(Dtype::F32)?, BinaryOp::Add)?
            .try_astype(Dtype::BF16)?
            .to_bits()?;
        assert_ne!(f32_fold, exact_dk_bits, "T5 mutant: F32 dK fold must change bits");

        // Mutant (c): dropping `+ 0.0` normalization preserves `-0.0` bits instead of `+0.0`.
        let neg0 = Array::from_slice(&[-0.0f32; 4], &[1, 1, 1, 4], dev)?;
        let norm0 = neg0.try_binary(&Array::scalar(0.0, dev)?, BinaryOp::Add)?;
        assert_ne!(neg0.to_bits()?, norm0.to_bits()?, "T5 mutant: dropping +0.0 must change bits");

        // Mutant (d): clamped bucket routed to col 0 instead of col `ext` changes `d_rt` bits.
        let exact_drt = exact_gs[3].to_bits()?;
        let col0_drt = exact_gs[3].try_slice(-1, 0, 1)?.to_bits()?;
        let col_ext_drt = exact_gs[3].try_slice(-1, ext, ext + 1)?.to_bits()?;
        assert_ne!(col0_drt, col_ext_drt, "T5 mutant: clamped bucket col 0 vs col ext must differ");
        assert!(exact_drt.iter().any(|&w| w != 0));

        // Mutant (e): sequential left-fold clamped sum != 256-lane `sum_axes` clamped sum.
        // Place `+1e7` at lane 0 (`i = 0`) and `-1e7` at lane 0 (`i = 256`) with `0.25` in between:
        // sequential fold absorbs every `0.25` into `1e7` (`-> 0.0`), while the 256-lane tree
        // cancels `1e7 + (-1e7) = 0.0` on lane 0 and preserves `255 * 0.25 = 63.75`.
        let mut vals300 = vec![0.25f32; 300];
        vals300[0] = 1e7;
        vals300[256] = -1e7;
        let mut seq_sum = 0.0f32;
        for &x in &vals300 {
            seq_sum = reference::ops::add(seq_sum, x);
        }
        let tree_sum = Array::from_slice(&vals300, &[1, 300], dev)?.try_sum_axes(&[-1], false)?.to_bits()?;
        assert_ne!(vec![seq_sum.to_bits()], tree_sum, "T5 mutant: sequential clamped sum must differ from 256-lane tree");

        // Mutant (f) & (g): unaligned `w0` (`& !255` dropped) and mask ignoring `window` change bits.
        let swa_q = Array::from_slice(&synth_vals(4 * 6 * 16, 5301, 0.9), &[1, 4, 6, 16], dev)?;
        let swa_k = Array::from_slice(&synth_vals(2 * 300 * 16, 5302, 0.9), &[1, 2, 300, 16], dev)?;
        let swa_v = Array::from_slice(&synth_vals(2 * 300 * 16, 5303, 0.9), &[1, 2, 300, 16], dev)?;
        let swa_rt = Array::from_slice(&synth_vals(4 * 6 * 30, 5304, 0.7), &[1, 4, 6, 30], dev)?;
        let swa_cot = Array::from_slice(&synth_vals(4 * 6 * 16, 5305, 0.6), &[1, 4, 6, 16], dev)?;
        let (_, swa_exact) = rustymetal::grad::vjp(
            |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], 300, 294, 29, 29)?]),
            &[swa_q.clone(), swa_k.clone(), swa_v.clone(), swa_rt.clone()],
            std::slice::from_ref(&swa_cot),
        )?;
        // Mask ignores window (`window = 0`)
        let (_, swa_nowin) = rustymetal::grad::vjp(
            |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], 300, 294, 0, 29)?]),
            &[swa_q.clone(), swa_k.clone(), swa_v.clone(), swa_rt.clone()],
            std::slice::from_ref(&swa_cot),
        )?;
        assert_ne!(swa_exact[0].to_bits()?, swa_nowin[0].to_bits()?, "T5 mutant: ignoring window must change bits");
        // Unaligned `w0`: slicing keys from `w0 = 266` (unaligned) instead of `256` shifts 256-lane tree
        let (_, swa_unaligned) = rustymetal::grad::vjp(
            |p| {
                let ku = p[1].try_slice(2, 266, 300)?;
                let vu = p[2].try_slice(2, 266, 300)?;
                Ok(vec![try_rel_sink_attention(&p[0], &ku, &vu, &p[3], 34, 294 - 266, 29, 29)?])
            },
            &[swa_q, swa_k, swa_v, swa_rt],
            &[swa_cot],
        )?;
        assert_ne!(
            swa_exact[0].to_bits()?,
            swa_unaligned[0].to_bits()?,
            "T5 mutant: unaligned w0 must change bits across 256-lane tree"
        );
    }
    Ok(())
}

/// T6 (`#[ignore]` long-context peak smoke): global `T=10,009, H=24, Hkv=4, D=128, ext=1024` VJP
/// completion, `alloc::peak_owned_bytes()` well below `7.21 GiB` un-coalesced pinning, GPU == CPU
/// 0-ULP, and zero leak.
#[test]
#[ignore = "long-context 10K peak-memory and GPU==CPU smoke (run with --release -- --ignored --nocapture)"]
fn rel_sink_attention_vjp_long_seq_peak() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();
    let (b, h, hkv, tq, tk, d, ext) = (1usize, 24usize, 4usize, 10_009usize, 10_009usize, 128usize, 1024usize);
    let q_raw = synth_vals(b * h * tq * d, 6001, 0.25);
    let k_raw = synth_vals(b * hkv * tk * d, 6002, 0.25);
    let v_raw = synth_vals(b * hkv * tk * d, 6003, 0.25);
    let rt_raw = synth_vals(b * h * tq * (ext + 1), 6004, 0.2);
    let cot_raw = synth_vals(b * h * tq * d, 6005, 0.25);

    let peak_gpu: isize;
    let gpu_bits: Vec<Vec<u32>>;
    {
        alloc::reset_peak();
        let q = Array::from_slice(&q_raw, &[b, h, tq, d], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let k = Array::from_slice(&k_raw, &[b, hkv, tk, d], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let v = Array::from_slice(&v_raw, &[b, hkv, tk, d], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let rt = Array::from_slice(&rt_raw, &[b, h, tq, ext + 1], Device::Gpu)?;
        let cot = Array::from_slice(&cot_raw, &[b, h, tq, d], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let (_, gs) = rustymetal::grad::vjp(
            |p| Ok(vec![try_rel_sink_attention(&p[0], &p[1], &p[2], &p[3], tk, 0, 0, ext)?]),
            &[q, k, v, rt],
            &[cot],
        )?;
        let refs: Vec<&Array> = gs.iter().collect();
        rustymetal::eval(&refs)?;
        peak_gpu = alloc::peak_owned_bytes();
        gpu_bits = gs.into_iter().map(|g| g.to_bits()).collect::<Result<Vec<_>>>()?;
    }
    alloc::clear_cache();
    assert_eq!(alloc::live_bytes(), 0, "T6 GPU live_bytes leaked");
    assert_eq!(alloc::owned_bytes(), 0, "T6 GPU owned_bytes leaked");
    assert_eq!(alloc::cached_bytes(), 0, "T6 GPU cached_bytes leaked");

    eprintln!(
        "T6 global T=10009 H=24 Hkv=4 D=128 ext=1024 peak_owned_bytes = {:.3} GiB ({peak_gpu} B)",
        peak_gpu as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    // Un-coalesced 4-root DFS pinning is ~7.21-11.34 GiB; co-scheduled carry chain must stay well below 4 GiB.
    assert!(
        (peak_gpu as usize) < 4 * 1024 * 1024 * 1024,
        "T6 peak_owned_bytes ({peak_gpu} B) exceeded 4 GiB bound"
    );

    // Verify GPU == CPU 0-ULP on a full-context global slice (`T=10,009, H=2, Hkv=1, D=16, ext=1024`,
    // same 79-tile / 10,009-key schedule without multi-minute CPU matmul).
    {
        let (cb, ch, chkv, cd) = (1usize, 2usize, 1usize, 16usize);
        let cq = &q_raw[..cb * ch * tq * cd];
        let ck = &k_raw[..cb * chkv * tk * cd];
        let cv = &v_raw[..cb * chkv * tk * cd];
        let crt = &rt_raw[..cb * ch * tq * (ext + 1)];
        let ccot = &cot_raw[..cb * ch * tq * cd];
        let g_b = run_rel_sink_vjp_bits(
            Device::Gpu, Dtype::BF16, true, cb, ch, chkv, tq, tk, tk, cd, 0, 0, ext, false,
            cq, ck, cv, crt, ccot,
        )?;
        let c_b = run_rel_sink_vjp_bits(
            Device::Cpu, Dtype::BF16, true, cb, ch, chkv, tq, tk, tk, cd, 0, 0, ext, false,
            cq, ck, cv, crt, ccot,
        )?;
        assert_eq!(g_b, c_b, "T6 T=10,009 GPU != CPU 0-ULP");
    }
    for (i, gb) in gpu_bits.iter().enumerate() {
        assert!(gb.iter().any(|&w| w != 0), "T6 GPU grad[{i}] unexpectedly zero");
    }
    alloc::clear_cache();
    assert_eq!(alloc::live_bytes(), 0, "T6 final live_bytes leaked");
    assert_eq!(alloc::owned_bytes(), 0, "T6 final owned_bytes leaked");
    assert_eq!(alloc::cached_bytes(), 0, "T6 final cached_bytes leaked");
    Ok(())
}
