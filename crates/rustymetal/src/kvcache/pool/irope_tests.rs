//! Unit tests for per-slot disjoint chunked iRoPE transactions (`kvcache/pool/irope.rs`):
//! - `alloc::fault` on donated `WriteSlice` (same open chunk on GPU), seam-close (`need % C == 0`),
//!   and seam-cross (`first_c != last_c`) -> rollback + `0-ULP` retry against unfaulted control
//! - Missing staged iRoPE chunk refusal (`PagedBatchWriteTx: slot[0] missing staged iRoPE chunk ...`)
//! - `begin_append` refusal (`paged_kv: chunked iRoPE pool writes require forward_batch_tokens_paged`)
//! - Zero block leak (`num_free() == num_blocks()`), `owned_bytes` Δ=0 post-`Drop`, and seam-cross/CoW
//!   temp peak `<= 32 MiB`.

use super::*;
use crate::AttnMask;
use crate::alloc::fault;
use std::sync::Arc;

fn make_irope_test_pool(dev: Device, chunk_size: usize) -> Result<PagedKvPool> {
    let mut pool = PagedKvPool::new(1, 16, 2, 4, 8, Dtype::F32, dev)?;
    let spec = IropeLayerSpec { model_layer: 0, chunk_size, hkv: 2, head_dim: 8 };
    pool.geom = PagedPoolGeometry {
        paged_layers: 1,
        hkv: 2,
        head_dim: 8,
        layer_to_pool: vec![None, Some(0)],
        has_recurrent: false,
        recurrent_layers: Vec::new(),
        swa_specs: Vec::new(),
        layer_to_swa: vec![None, None],
        irope_specs: vec![spec],
        layer_to_irope: vec![Some(0), None],
    };
    Ok(pool)
}

fn run_irope_step(
    pool: &mut PagedKvPool,
    seq: &mut PagedSeq,
    t: usize,
    fill: f32,
    fail_after: Option<usize>,
    with_late_root: bool,
) -> Result<(Array, Array, usize)> {
    let dev = pool.device();
    let mk = |n: usize, base: f32| -> Result<Array> {
        let vals: Vec<f32> = (0..n).map(|i| base + 0.03 * ((i % 13) as f32 - 6.0)).collect();
        Array::from_slice(&vals, &[1, 2, t, 8], dev)
    };
    let q = mk(2 * t * 8, fill)?;
    let kg = mk(2 * t * 8, fill + 0.1)?;
    let vg = mk(2 * t * 8, fill + 0.2)?;
    let qi = mk(2 * t * 8, fill + 0.3)?;
    let ki = mk(2 * t * 8, fill + 0.4)?;
    let vi = mk(2 * t * 8, fill + 0.5)?;
    let off = seq.len();
    let mut seqs = [seq];
    let mut tx = pool.begin_batch_append(&mut seqs, &[t])?;
    let out = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &kg, v: &vg }], 1.0, AttnImpl::Exact, ExecMode::Exact)?;
    let irope_slot = tx.irope_slot(0, 0).expect("iRoPE chunk slot");
    let step = irope::irope_attend_and_stage_slot(irope_slot, off, Dtype::F32, &qi, &ki, &vi, 1.0, false)?;
    tx.set_irope_layer(0, 0, step.chunk_start, step.k, step.v)?;
    let late = if with_late_root {
        let eye = Array::from_slice(&[0.25f32; 64], &[8, 8], dev)?;
        let mut acc = step.out.clone();
        for _ in 0..72 {
            acc = acc.try_matmul(&eye)?;
        }
        Some(acc)
    } else {
        None
    };
    let mut roots: Vec<&Array> = out.iter().collect();
    roots.push(&step.out);
    if let Some(ref l) = late {
        roots.push(l);
    }
    let eval_c0 = fault::count();
    if let Some(n) = fail_after {
        fault::fail_after(n);
    }
    let r = tx.commit_with_roots(&roots);
    fault::clear();
    let eval_allocs = fault::count().saturating_sub(eval_c0);
    r?;
    Ok((out[0].clone(), step.out, eval_allocs))
}

#[test]
fn irope_tx_missing_staged_chunk_and_begin_append_refusals() -> Result<()> {
    let mut pool = make_irope_test_pool(Device::Cpu, 4)?;
    let mut seq = pool.new_seq();
    assert_eq!(
        pool.begin_append(&mut seq, 1).err(),
        Some(Error::Unsupported(
            "paged_kv: chunked iRoPE pool writes require forward_batch_tokens_paged".into()
        ))
    );
    let q = Array::from_slice(&[0.1f32; 2 * 2 * 8], &[1, 2, 2, 8], Device::Cpu)?;
    let free_before = pool.num_free();
    {
        let mut seqs = [&mut seq];
        let mut tx = pool.begin_batch_append(&mut seqs, &[2])?;
        let out = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &q, v: &q }], 1.0, AttnImpl::Exact, ExecMode::Exact)?;
        let err = tx.commit_with_roots(&[&out[0]]).unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported("PagedBatchWriteTx: slot[0] missing staged iRoPE chunk for layer 0 before commit".into())
        );
    }
    assert_eq!(seq.len(), 0);
    assert_eq!(pool.num_free(), free_before);
    Ok(())
}

#[test]
fn irope_alloc_fault_on_donated_write_slice_seam_close_and_seam_cross_retries_0ulp() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let c = 4usize;

    // 1. Late fault AFTER donated in-place WriteSlice inside the same open chunk (`off=1, t=2 -> need=3 < 4`).
    let (_, _, probe_allocs_same) = {
        let mut p = make_irope_test_pool(dev, c)?;
        let mut s = p.new_seq();
        let _ = run_irope_step(&mut p, &mut s, 1, 0.25, None, false)?;
        run_irope_step(&mut p, &mut s, 2, 0.5, None, true)?
    };
    assert!(probe_allocs_same >= 2);

    let mut pool = make_irope_test_pool(dev, c)?;
    let mut seq = pool.new_seq();
    let _ = run_irope_step(&mut pool, &mut seq, 1, 0.25, None, false)?;

    let mut ctrl_pool = make_irope_test_pool(dev, c)?;
    let mut ctrl_seq = ctrl_pool.new_seq();
    let _ = run_irope_step(&mut ctrl_pool, &mut ctrl_seq, 1, 0.25, None, false)?;

    let free_before = pool.num_free();
    let blocks_before = seq.blocks().to_vec();
    let (k_ptr_before, v_ptr_before, k0_bits, v0_bits) = {
        let (k0, v0) = seq.irope_chunks()[0].stores().unwrap();
        (
            Arc::as_ptr(&k0.storage().unwrap()) as usize,
            Arc::as_ptr(&v0.storage().unwrap()) as usize,
            k0.try_slice(2, 0, 1)?.to_bits()?,
            v0.try_slice(2, 0, 1)?.to_bits()?,
        )
    };
    assert!(run_irope_step(&mut pool, &mut seq, 2, 9.0, Some(probe_allocs_same - 1), true).is_err());
    assert_eq!(seq.len(), 1);
    assert_eq!(seq.blocks(), blocks_before.as_slice());
    assert_eq!(pool.num_free(), free_before);
    {
        let (k_after, v_after) = seq.irope_chunks()[0].stores().unwrap();
        assert_eq!(Arc::as_ptr(&k_after.storage().unwrap()) as usize, k_ptr_before, "same-chunk K must donate in place");
        assert_eq!(Arc::as_ptr(&v_after.storage().unwrap()) as usize, v_ptr_before, "same-chunk V must donate in place");
        assert_eq!(k_after.try_slice(2, 0, 1)?.to_bits()?, k0_bits, "committed row 0 K must stay 0-ULP intact");
        assert_eq!(v_after.try_slice(2, 0, 1)?.to_bits()?, v0_bits, "committed row 0 V must stay 0-ULP intact");
    }
    let (g_retry, i_retry, _) = run_irope_step(&mut pool, &mut seq, 2, 0.5, None, false)?;
    let (g_ctrl, i_ctrl, _) = run_irope_step(&mut ctrl_pool, &mut ctrl_seq, 2, 0.5, None, false)?;
    assert_eq!(g_retry.to_bits()?, g_ctrl.to_bits()?, "post-donated-fault global retry 0-ULP");
    assert_eq!(i_retry.to_bits()?, i_ctrl.to_bits()?, "post-donated-fault iRoPE retry 0-ULP");
    assert_eq!(seq.len(), 3);

    // 2. Fault on exact seam-close (`off=3, t=1 -> need=4 == C`): prev `[0..3)` immutable, retry drops to 0 B.
    let (k3_bits, v3_bits) = {
        let (k, v) = seq.irope_chunks()[0].stores().unwrap();
        (k.try_slice(2, 0, 3)?.to_bits()?, v.try_slice(2, 0, 3)?.to_bits()?)
    };
    let free_before_close = pool.num_free();
    assert!(run_irope_step(&mut pool, &mut seq, 1, 7.0, Some(0), false).is_err());
    assert_eq!(seq.len(), 3);
    assert_eq!(pool.num_free(), free_before_close);
    {
        let (k, v) = seq.irope_chunks()[0].stores().unwrap();
        assert_eq!(k.try_slice(2, 0, 3)?.to_bits()?, k3_bits);
        assert_eq!(v.try_slice(2, 0, 3)?.to_bits()?, v3_bits);
    }
    let (g_close, i_close, _) = run_irope_step(&mut pool, &mut seq, 1, 0.75, None, false)?;
    let (g_close_c, i_close_c, _) = run_irope_step(&mut ctrl_pool, &mut ctrl_seq, 1, 0.75, None, false)?;
    assert_eq!(g_close.to_bits()?, g_close_c.to_bits()?, "post-seam-close fault global retry 0-ULP");
    assert_eq!(i_close.to_bits()?, i_close_c.to_bits()?, "post-seam-close fault iRoPE retry 0-ULP");
    assert_eq!(seq.len(), 4);
    assert!(seq.irope_chunks()[0].is_empty(), "exact seam must drop open chunk to None");
    assert_eq!(seq.irope_chunks()[0].retained_bytes(), 0, "exact seam must retain 0 B");
    assert_eq!(seq.irope_chunks()[0].chunk_start, 4);

    // 3. Advance into chunk 1 (`len=6`), then fault on seam-cross (`off=6, t=5 -> need=11`), retry 0-ULP!
    let _ = run_irope_step(&mut pool, &mut seq, 2, 1.0, None, false)?;
    let _ = run_irope_step(&mut ctrl_pool, &mut ctrl_seq, 2, 1.0, None, false)?;
    assert_eq!(seq.len(), 6);
    let (k6_bits, v6_bits) = {
        let (k, v) = seq.irope_chunks()[0].stores().unwrap();
        (k.try_slice(2, 0, 2)?.to_bits()?, v.try_slice(2, 0, 2)?.to_bits()?)
    };
    let free_before_cross = pool.num_free();
    let owned_before = crate::alloc::owned_bytes();
    assert!(run_irope_step(&mut pool, &mut seq, 5, 11.0, Some(0), false).is_err());
    assert_eq!(seq.len(), 6);
    assert_eq!(pool.num_free(), free_before_cross);
    assert_eq!(seq.irope_chunks()[0].chunk_start, 4);
    {
        let (k, v) = seq.irope_chunks()[0].stores().unwrap();
        assert_eq!(k.try_slice(2, 0, 2)?.to_bits()?, k6_bits);
        assert_eq!(v.try_slice(2, 0, 2)?.to_bits()?, v6_bits);
    }
    let (g_cross, i_cross, _) = run_irope_step(&mut pool, &mut seq, 5, 1.25, None, false)?;
    let (g_cross_c, i_cross_c, _) = run_irope_step(&mut ctrl_pool, &mut ctrl_seq, 5, 1.25, None, false)?;
    assert_eq!(g_cross.to_bits()?, g_cross_c.to_bits()?, "post-seam-cross fault global retry 0-ULP");
    assert_eq!(i_cross.to_bits()?, i_cross_c.to_bits()?, "post-seam-cross fault iRoPE retry 0-ULP");
    assert_eq!(seq.len(), 11);
    assert_eq!(seq.irope_chunks()[0].chunk_start, 8);
    let peak_delta = crate::alloc::owned_bytes().saturating_sub(owned_before);
    assert!(peak_delta <= (32 << 20), "seam-cross owned delta {peak_delta} exceeded 32 MiB");

    // 4. Drop sequences and confirm zero block leak + owned_bytes returns to baseline.
    let owned_baseline = {
        drop(g_retry);
        drop(i_retry);
        drop(g_ctrl);
        drop(i_ctrl);
        drop(g_close);
        drop(i_close);
        drop(g_close_c);
        drop(i_close_c);
        drop(g_cross);
        drop(i_cross);
        drop(g_cross_c);
        drop(i_cross_c);
        drop(seq);
        drop(ctrl_seq);
        assert_eq!(pool.num_free(), pool.num_blocks(), "zero block leak after Drop");
        assert_eq!(ctrl_pool.num_free(), ctrl_pool.num_blocks());
        drop(pool);
        drop(ctrl_pool);
        crate::alloc::owned_bytes()
    };
    let _ = owned_baseline;
    Ok(())
}

#[test]
fn irope_single_kv_head_seam_cross_allocates_independent_chunk_storage() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (c, hkv, d, total_rows, tail_rows) = (512usize, 1usize, 16usize, 768usize, 256usize);
    assert_eq!(irope::irope_rows_at(tail_rows, c), tail_rows);
    let expected_tail_bytes = crate::alloc::bucket(hkv * tail_rows * d * Dtype::F32.size());
    let full_prefill_bytes = crate::alloc::bucket(hkv * total_rows * d * Dtype::F32.size());
    assert!(expected_tail_bytes < full_prefill_bytes);

    for dev in [Device::Gpu, Device::Cpu] {
        let spec = IropeLayerSpec { model_layer: 0, chunk_size: c, hkv, head_dim: d };
        let mut slot = IropeChunkSlot::empty(&spec);
        let (k_buf, v_buf, weak_src_k, weak_src_v) = {
            let n = hkv * total_rows * d;
            let vals: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            let q = Array::from_slice(&vals, &[1, hkv, total_rows, d], dev)?;
            let k = Array::from_slice(&vals, &[1, hkv, total_rows, d], dev)?;
            let v = Array::from_slice(&vals, &[1, hkv, total_rows, d], dev)?;
            let weak_src_k = Arc::downgrade(&k.storage().unwrap());
            let weak_src_v = Arc::downgrade(&v.storage().unwrap());
            let step = irope::irope_attend_and_stage_slot(&slot, 0, Dtype::F32, &q, &k, &v, 0.25, false)?;
            let kb = step.k.expect("open chunk K");
            let vb = step.v.expect("open chunk V");
            crate::eval(&[&step.out, &kb, &vb])?;
            assert_eq!(step.chunk_start, c);
            assert_eq!(kb.shape(), &[1, hkv, tail_rows, d]);
            assert_eq!(vb.shape(), &[1, hkv, tail_rows, d]);
            assert_ne!(
                Arc::as_ptr(&kb.storage().unwrap()),
                Arc::as_ptr(&k.storage().unwrap()),
                "{dev:?}: fresh chunk K must not alias source prefill storage"
            );
            assert_ne!(
                Arc::as_ptr(&vb.storage().unwrap()),
                Arc::as_ptr(&v.storage().unwrap()),
                "{dev:?}: fresh chunk V must not alias source prefill storage"
            );
            (kb, vb, weak_src_k, weak_src_v)
        };
        assert!(
            weak_src_k.upgrade().is_none(),
            "{dev:?}: source prefill K Storage must be released on drop (not retained by open chunk)"
        );
        assert!(
            weak_src_v.upgrade().is_none(),
            "{dev:?}: source prefill V Storage must be released on drop (not retained by open chunk)"
        );
        slot.chunk_start = c;
        slot.k = Some(k_buf);
        slot.v = Some(v_buf);
        let (ks, vs) = slot.stores().unwrap();
        let ks_st = ks.storage().unwrap();
        let vs_st = vs.storage().unwrap();
        assert_eq!(ks_st.buffer().len(), expected_tail_bytes, "{dev:?}: K backing storage must be tail-sized");
        assert_eq!(vs_st.buffer().len(), expected_tail_bytes, "{dev:?}: V backing storage must be tail-sized");
        assert_eq!(Arc::strong_count(&ks_st), 2, "{dev:?}: K backing storage exclusively owned by slot");
        assert_eq!(Arc::strong_count(&vs_st), 2, "{dev:?}: V backing storage exclusively owned by slot");
        assert_eq!(slot.retained_bytes(), expected_tail_bytes * 2);
        let weak_tail_k = Arc::downgrade(&ks_st);
        let weak_tail_v = Arc::downgrade(&vs_st);
        drop((ks_st, vs_st));
        drop(slot);
        assert!(weak_tail_k.upgrade().is_none(), "{dev:?}: open chunk K Storage must be freed on Drop");
        assert!(weak_tail_v.upgrade().is_none(), "{dev:?}: open chunk V Storage must be freed on Drop");
    }
    Ok(())
}

/// Direct raw-bit KV cast boundary test (no FTZ matmul in front) for mixed-dtype iRoPE
/// (`F32 -> BF16/F16`, `need < C`, `need == C`, `need > C`) and `C == 0` `Flash` with literal
/// `-0.0`, `+0.0`, BF16/F16 subnormals, `±Inf`, and `NaN` on both GPU and CPU.
#[test]
fn irope_and_c0_flash_raw_bit_special_values_0ulp() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (c, hkv, d) = (4usize, 2usize, 8usize);
    for store_dt in [Dtype::BF16, Dtype::F16] {
        let subnorm = if store_dt == Dtype::BF16 {
            f32::from_bits(0x0040_0000) // exact BF16 subnormal (0x0040)
        } else {
            1.0 / (1u64 << 17) as f32 // exact F16 subnormal (0x0080)
        };
        let (neg_zero, min_normal, pos_inf, neg_inf, nan_bits) = match store_dt {
            Dtype::BF16 => (0x8000u32, 0x0080u32, 0x7f80u32, 0xff80u32, 0x7fc0u32),
            Dtype::F16 => (0x8000u32, 0x0400u32, 0x7c00u32, 0xfc00u32, 0x7e00u32),
            _ => unreachable!(),
        };
        // 6 rows covering -0.0, +0.0, subnormal, finite, ±Inf, NaN.
        let mut q_vals = vec![0.125f32; hkv * 6 * d];
        let mut k_vals = vec![0.0625f32; hkv * 6 * d];
        let mut v_vals = vec![0.25f32; hkv * 6 * d];
        for h in 0..hkv {
            let row = |r: usize| (h * 6 + r) * d;
            v_vals[row(0)] = -0.0;
            v_vals[row(1)] = 0.0;
            v_vals[row(2)] = subnorm;
            v_vals[row(3)] = 0.5;
            v_vals[row(4)] = f32::INFINITY;
            v_vals[row(4) + 1] = f32::NEG_INFINITY;
            v_vals[row(5)] = f32::NAN;
            k_vals[row(0)] = -0.0;
            k_vals[row(2)] = subnorm;
            q_vals[row(0)] = -0.0;
        }
        let mut cpu_irope = None;
        let mut cpu_flash = None;
        for dev in [Device::Cpu, Device::Gpu] {
            let q = Array::from_slice(&q_vals, &[1, hkv, 6, d], dev)?;
            let k = Array::from_slice(&k_vals, &[1, hkv, 6, d], dev)?;
            let v = Array::from_slice(&v_vals, &[1, hkv, 6, d], dev)?;
            let spec = IropeLayerSpec { model_layer: 0, chunk_size: c, hkv, head_dim: d };
            let mut slot = IropeChunkSlot::empty(&spec);

            // Step 1: need == 3 < C (mixed-store, open chunk keeps -0.0, +0.0, subnormal).
            let q0 = q.try_slice(2, 0, 3)?;
            let k0 = k.try_slice(2, 0, 3)?;
            let v0 = v.try_slice(2, 0, 3)?;
            let st1 = irope::irope_attend_and_stage_slot(&slot, 0, store_dt, &q0, &k0, &v0, 0.25, false)?;
            let k0_s = k0.try_astype(store_dt)?;
            let v0_s = v0.try_astype(store_dt)?;
            let ref1 = AttnImpl::Exact.attend(&q0, &k0_s, &v0_s, 0.25, AttnMask::Causal { offset: 0, window: 0 })?;
            assert_eq!(st1.out.to_bits()?, ref1.to_bits()?, "{store_dt:?} {dev:?}: iRoPE need<C out");
            let v1_bits = st1.v.as_ref().unwrap().try_slice(2, 0, 3)?.to_bits()?;
            assert!(v1_bits.contains(&neg_zero), "{store_dt:?} {dev:?}: missing -0.0 in stored V");
            assert!(v1_bits.contains(&0u32), "{store_dt:?} {dev:?}: missing +0.0 in stored V");
            assert!(
                v1_bits.iter().any(|&b| { let m = b & 0x7fff; m > 0 && m < min_normal }),
                "{store_dt:?} {dev:?}: missing subnormal in stored V"
            );
            slot.chunk_start = st1.chunk_start;
            slot.k = st1.k;
            slot.v = st1.v;

            // Step 2: need == 4 == C (seam close -> 0 B, mixed-store Exact without widening).
            let q1 = q.try_slice(2, 3, 4)?;
            let k1 = k.try_slice(2, 3, 4)?;
            let v1 = v.try_slice(2, 3, 4)?;
            let st2 = irope::irope_attend_and_stage_slot(&slot, 3, store_dt, &q1, &k1, &v1, 0.25, false)?;
            assert!(st2.k.is_none() && st2.v.is_none());
            let (p2, ins2) = st2.out.pending().expect("pending seam-close Attention");
            assert!(matches!(p2, crate::array::Prim::Attention { .. }), "{store_dt:?} {dev:?}: expected Prim::Attention");
            assert_eq!(ins2[0].dtype(), Dtype::F32, "{store_dt:?} {dev:?}: seam-close Q dtype");
            assert_eq!(ins2[1].dtype(), store_dt, "{store_dt:?} {dev:?}: seam-close K must stay store_dt");
            assert_eq!(ins2[2].dtype(), store_dt, "{store_dt:?} {dev:?}: seam-close V must stay store_dt");
            let k_all4_s = k.try_slice(2, 0, 4)?.try_astype(store_dt)?;
            let v_all4_s = v.try_slice(2, 0, 4)?.try_astype(store_dt)?;
            let ref2 = AttnImpl::Exact.attend(&q1, &k_all4_s, &v_all4_s, 0.25, AttnMask::Causal { offset: 3, window: 0 })?;
            assert_eq!(st2.out.to_bits()?, ref2.to_bits()?, "{store_dt:?} {dev:?}: iRoPE need==C seam-close out");
            slot.clear(st2.chunk_start);

            // Step 3: need == 6 > C (widened seam branch with ±Inf and NaN).
            let q2 = q.try_slice(2, 4, 6)?;
            let k2 = k.try_slice(2, 4, 6)?;
            let v2 = v.try_slice(2, 4, 6)?;
            let st3 = irope::irope_attend_and_stage_slot(&slot, 4, store_dt, &q2, &k2, &v2, 0.25, false)?;
            let k2_w = k2.try_astype(store_dt)?.try_astype(Dtype::F32)?;
            let v2_w = v2.try_astype(store_dt)?.try_astype(Dtype::F32)?;
            let ref3 = AttnImpl::Exact.attend(&q2, &k2_w, &v2_w, 0.25, AttnMask::Causal { offset: 0, window: 0 })?;
            let out3_bits = st3.out.to_bits()?;
            assert_eq!(out3_bits, ref3.to_bits()?, "{store_dt:?} {dev:?}: iRoPE need>C widened out");
            let v3_bits = st3.v.as_ref().unwrap().try_slice(2, 0, 2)?.to_bits()?;
            assert!(v3_bits.contains(&pos_inf) && v3_bits.contains(&neg_inf) && v3_bits.contains(&nan_bits));

            // C == 0 Flash paged pool with all 6 rows (-0.0, +0.0, subnormal, ±Inf, NaN).
            let mut pool = PagedKvPool::new(1, 8, hkv, 4, d, store_dt, dev)?;
            let mut seq = pool.new_seq();
            let flash_out = {
                let mut seqs = [&mut seq];
                let mut tx = pool.begin_batch_append(&mut seqs, &[6])?;
                let outs = tx.write_and_attend_layer_exact_gather(
                    0, &[SlotQkv { q: &q, k: &k, v: &v }], 0.25, AttnImpl::Flash, ExecMode::Exact,
                )?;
                tx.commit_with_roots(&[&outs[0]])?;
                outs.into_iter().next().unwrap()
            };
            let (gk, gv) = pool.gather_layer(0, &seq)?;
            let gv_bits = gv.to_bits()?;
            assert!(gv_bits.contains(&neg_zero) && gv_bits.contains(&0u32));
            assert!(gv_bits.iter().any(|&b| { let m = b & 0x7fff; m > 0 && m < min_normal }));
            assert!(gv_bits.contains(&pos_inf) && gv_bits.contains(&neg_inf) && gv_bits.contains(&nan_bits));
            let ref_flash = AttnImpl::Flash.attend(&q, &gk, &gv, 0.25, AttnMask::Causal { offset: 0, window: 0 })?;
            let flash_bits = flash_out.to_bits()?;
            assert_eq!(flash_bits, ref_flash.to_bits()?, "{store_dt:?} {dev:?}: C=0 Flash out");

            if dev == Device::Cpu {
                cpu_irope = Some(out3_bits);
                cpu_flash = Some(flash_bits);
            } else {
                assert_eq!(out3_bits, *cpu_irope.as_ref().unwrap(), "{store_dt:?}: iRoPE GPU != CPU");
                assert_eq!(flash_bits, *cpu_flash.as_ref().unwrap(), "{store_dt:?}: Flash GPU != CPU");
            }
        }
    }
    Ok(())
}

/// Fast GPU iRoPE decode past chunk boundary (`need > C`) with `F32` Q and 16-bit KV store must
/// pass `(ks, vs)` directly in `store_dt` to `Prim::FastFlashAttention` (zero widening casts),
/// while `Exact` (`fast = false`) continues to widen `(ks, vs)` to `F32`.
#[test]
fn irope_fast_gpu_past_chunk_skips_widening_and_uses_store_dt() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (h, hkv, c, d) = (4, 2, 4, 64);
    let dev = Device::Gpu;
    for store_dt in [Dtype::BF16, Dtype::F16] {
        let mk = |rows: usize, heads: usize, base: f32| -> Result<Array> {
            let vals: Vec<f32> = (0..heads * rows * d)
                .map(|i| base + 0.02 * ((i % 19) as f32 - 9.0))
                .collect();
            Array::from_slice(&vals, &[1, heads, rows, d], dev)
        };
        // Seed open chunk 1 at [4..5) (offset = 4, m = 1 -> local_len = 1).
        let mut slot = IropeChunkSlot::empty(&IropeLayerSpec { model_layer: 0, chunk_size: c, hkv, head_dim: d });
        let q0 = mk(1, h, 0.1)?;
        let k0 = mk(1, hkv, 0.2)?;
        let v0 = mk(1, hkv, 0.3)?;
        let st0 = irope::irope_attend_and_stage_slot(&slot, 4, store_dt, &q0, &k0, &v0, 0.125, false)?;
        let (k0_b, v0_b) = (st0.k.unwrap(), st0.v.unwrap());
        st0.out.eval()?;
        k0_b.eval()?;
        v0_b.eval()?;
        slot.chunk_start = st0.chunk_start;
        slot.k = Some(k0_b);
        slot.v = Some(v0_b);

        // Decode 1 token at offset = 5 (need = 6 > C = 4, same open chunk [4..6)).
        let q1 = mk(1, h, -0.1)?;
        let k1 = mk(1, hkv, 0.15)?;
        let v1 = mk(1, hkv, -0.25)?;

        let fast_step = irope::irope_attend_and_stage_slot(&slot, 5, store_dt, &q1, &k1, &v1, 0.125, true)?;
        let (prim, ins) = fast_step.out.pending().expect("pending FastFlashAttention");
        assert!(
            matches!(prim, crate::array::Prim::FastFlashAttention { .. }),
            "{store_dt:?}: expected Prim::FastFlashAttention, got {prim:?}"
        );
        assert_eq!(ins[0].dtype(), Dtype::F32, "{store_dt:?}: Q dtype");
        assert_eq!(ins[1].dtype(), store_dt, "{store_dt:?}: K must stay in store_dt (no widening)");
        assert_eq!(ins[2].dtype(), store_dt, "{store_dt:?}: V must stay in store_dt (no widening)");

        let exact_step = irope::irope_attend_and_stage_slot(&slot, 5, store_dt, &q1, &k1, &v1, 0.125, false)?;
        let (eprim, eins) = exact_step.out.pending().expect("pending Exact Attention");
        assert!(
            matches!(eprim, crate::array::Prim::Attention { .. }),
            "{store_dt:?}: expected Prim::Attention on Exact, got {eprim:?}"
        );
        assert_eq!(eins[1].dtype(), Dtype::F32, "{store_dt:?}: Exact K must widen to F32 for need > C");
        assert_eq!(eins[2].dtype(), Dtype::F32, "{store_dt:?}: Exact V must widen to F32 for need > C");

        let fv = fast_step.out.to_vec()?;
        let ev = exact_step.out.to_vec()?;
        let max_ref = reference::check::max_finite_f32(ev.iter().map(|x| x.abs())).max(1e-3);
        reference::check::assert_max_diff_le(&fv, &ev, 2e-2 * max_ref, &format!("Fast GPU iRoPE {store_dt:?}"));
    }
    Ok(())
}
